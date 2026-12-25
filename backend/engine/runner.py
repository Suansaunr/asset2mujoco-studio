"""DAG Pipeline Runner: topological execution + dynamic Scene Fan-Out & Barrier Join."""
from __future__ import annotations

import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..node_store import ProjectStore, sanitize
from ..processors.demo_assets import generate_demo_glb
from ..processors.mesh_processor import process_mesh_stage
from ..processors.mjcf_builder import build_multi_object_mjcf
from ..providers.image_provider import generate_image_unified, prepare_image_for_3d
from ..providers.prompt_provider import decompose_scene_with_llm, optimize_prompt_with_llm
from ..providers.tripo_provider import generate_glb_via_tripo_v3
from .cache import ContentHashCache, compute_fingerprint
from .dag import DAGGraph, NodeSpec
from .scheduler import HeterogeneousScheduler, PoolKind

BroadcastFn = Callable[[dict[str, Any]], Awaitable[None]]
LogFn = Callable[[str, str, str | None, str | None], None]


class DAGPipelineRunner:
    """Executes static DAG graphs AND dynamic multi-object Scene Fan-Out pipelines."""

    def __init__(
        self,
        store: ProjectStore,
        broadcast: BroadcastFn,
        log: LogFn,
        pre_gpu_hook: Callable[[str], Awaitable[None]] | None = None,
        *,
        api_limit: int = 4,
        cpu_limit: int = 2,
        gpu_limit: int = 1,
    ) -> None:
        self.store = store
        self.broadcast = broadcast
        self.log = log
        self.pre_gpu_hook = pre_gpu_hook
        self.api_limit = api_limit
        self.cpu_limit = cpu_limit
        self.gpu_limit = gpu_limit
        self._cancel_flags: dict[str, asyncio.Event] = {}

    def cancel(self, job_id: str) -> bool:
        ev = self._cancel_flags.get(job_id)
        if ev:
            ev.set()
            return True
        return False

    def _new_scheduler(self, job_id: str) -> HeterogeneousScheduler:
        async def _emit_pools(stats: dict[str, dict[str, int]]) -> None:
            await self.broadcast({"type": "dag_pool_stats", "job_id": job_id, "pools": stats})

        return HeterogeneousScheduler(
            api_limit=self.api_limit,
            cpu_limit=self.cpu_limit,
            gpu_limit=self.gpu_limit,
            pre_gpu_hook=self.pre_gpu_hook,
            on_stats=_emit_pools,
        )

    async def _emit_node_status(
        self,
        job_id: str,
        node_id: str,
        status: str,
        *,
        pool: PoolKind | None = None,
        elapsed_ms: int | None = None,
        fingerprint: str | None = None,
        detail: str = "",
    ) -> None:
        await self.broadcast(
            {
                "type": "dag_node_status",
                "job_id": job_id,
                "node_id": node_id,
                "status": status,  # queued | running | cached | done | failed | skipped
                "pool": pool,
                "elapsed_ms": elapsed_ms,
                "fingerprint": fingerprint,
                "detail": detail,
            }
        )

    # ---------- Static / Graph-Wide Topological DAG Execution ----------

    async def run_graph(
        self,
        job_id: str,
        graph_raw: dict[str, Any],
        *,
        target_node_id: str | None = None,
        force_rerun: bool = False,
        allow_paid_tripo: bool = False,
        barrier_policy: str = "skip_failed",  # skip_failed | fail_fast
    ) -> dict[str, Any]:
        dag = DAGGraph.from_dict(graph_raw)
        subset = dag.ancestors_of([target_node_id]) if target_node_id else set(dag.nodes.keys())
        # Skip export nodes during generic Run DAG unless explicitly targeted
        if not target_node_id:
            subset = {nid for nid in subset if dag.nodes[nid].type != "dual_export"}

        levels = dag.topological_levels(subset)
        cancel_ev = asyncio.Event()
        self._cancel_flags[job_id] = cancel_ev
        scheduler = self._new_scheduler(job_id)

        t0 = time.perf_counter()
        fingerprints: dict[str, str] = {}
        results: dict[str, dict[str, Any]] = {}
        failed_nodes: set[str] = set()

        await self.broadcast(
            {
                "type": "dag_started",
                "job_id": job_id,
                "mode": "graph",
                "levels": levels,
                "total_nodes": sum(len(lv) for lv in levels),
            }
        )
        self.log("info", f"[DAG Engine] Topological order ready: {len(levels)} waves, {sum(len(lv) for lv in levels)} nodes.", job_id, None)

        try:
            for wave_idx, wave in enumerate(levels, start=1):
                if cancel_ev.is_set():
                    self.log("warn", "[DAG Engine] Execution cancelled by user.", job_id, None)
                    break

                async def _exec_one(nid: str) -> None:
                    node = dag.nodes[nid]
                    parents = dag.parents(nid)
                    failed_parents = [p for p in parents if p in failed_nodes]

                    # Barrier check for multi-input MuJoCo vs strict single-input nodes
                    if failed_parents:
                        if node.type == "mujoco_sim" and barrier_policy == "skip_failed" and len(failed_parents) < len(parents):
                            self.log("warn", f"[{nid}] Barrier skipping failed branches: {failed_parents}", job_id, nid)
                        else:
                            failed_nodes.add(nid)
                            results[nid] = {"status": "skipped", "reason": f"upstream failed: {failed_parents}"}
                            await self._emit_node_status(job_id, nid, "skipped", detail=f"上游失败: {', '.join(failed_parents)}")
                            return

                    pool = scheduler.pool_for_node(node.type, node.data)
                    await self._emit_node_status(job_id, nid, "queued", pool=pool)
                    nt0 = time.perf_counter()
                    try:
                        async with scheduler.run_in_pool(pool, reason=f"DAG node {nid}"):
                            if cancel_ev.is_set():
                                results[nid] = {"status": "skipped", "reason": "cancelled"}
                                await self._emit_node_status(job_id, nid, "skipped", pool=pool, detail="已取消")
                                return
                            await self._emit_node_status(job_id, nid, "running", pool=pool)
                            status, fp, detail = await self._execute_graph_node(
                                job_id,
                                dag,
                                node,
                                fingerprints,
                                failed_nodes,
                                force_rerun=force_rerun,
                                allow_paid_tripo=allow_paid_tripo,
                            )
                            fingerprints[nid] = fp
                            ms = int((time.perf_counter() - nt0) * 1000)
                            results[nid] = {"status": status, "pool": pool, "elapsed_ms": ms, "fingerprint": fp, "detail": detail}
                            await self._emit_node_status(job_id, nid, status, pool=pool, elapsed_ms=ms, fingerprint=fp, detail=detail)
                    except Exception as exc:
                        failed_nodes.add(nid)
                        ms = int((time.perf_counter() - nt0) * 1000)
                        results[nid] = {"status": "failed", "pool": pool, "elapsed_ms": ms, "error": str(exc)}
                        self.log("error", f"[{nid}] DAG node failed: {exc}", job_id, nid)
                        await self._emit_node_status(job_id, nid, "failed", pool=pool, elapsed_ms=ms, detail=str(exc))
                        if barrier_policy == "fail_fast":
                            cancel_ev.set()

                await asyncio.gather(*(_exec_one(nid) for nid in wave))

        finally:
            self._cancel_flags.pop(job_id, None)

        total_ms = int((time.perf_counter() - t0) * 1000)
        summary = {
            "ok": len(failed_nodes) == 0 and not cancel_ev.is_set(),
            "total_ms": total_ms,
            "levels": levels,
            "cached_count": sum(1 for r in results.values() if r.get("status") == "cached"),
            "done_count": sum(1 for r in results.values() if r.get("status") == "done"),
            "failed_count": len(failed_nodes),
            "results": results,
        }
        await self.broadcast({"type": "dag_finished", "job_id": job_id, "summary": summary})
        self.log(
            "ok" if summary["ok"] else "warn",
            f"[DAG Engine] Finished in {total_ms / 1000:.2f}s (done={summary['done_count']}, cached={summary['cached_count']}, failed={summary['failed_count']}).",
            job_id,
            None,
        )
        return summary

    async def _execute_graph_node(
        self,
        job_id: str,
        dag: DAGGraph,
        node: NodeSpec,
        fingerprints: dict[str, str],
        failed_nodes: set[str],
        *,
        force_rerun: bool,
        allow_paid_tripo: bool,
    ) -> tuple[str, str, str]:
        nid = node.id
        st = self.store.load_node_state(job_id, nid)
        up_fps = {p: fingerprints.get(p, self.store.load_node_state(job_id, p).get("cache_fingerprint", "")) for p in dag.parents(nid)}

        if node.type == "prompt_opt":
            idea = st.get("idea") or node.data.get("idea") or ""
            mode = st.get("mode") or node.data.get("mode") or "single"
            fp = compute_fingerprint("prompt_opt", {"idea": idea, "mode": mode, "pos": st.get("positive_prompt", "")})
            if st.get("positive_prompt") and not force_rerun:
                if st.get("cache_fingerprint") != fp:
                    st["cache_fingerprint"] = fp
                    self.store.save_node_state(job_id, nid, st)
                return "cached", fp, "复用已有提示词"
            if not idea:
                return "done", fp, "空提示词跳过"
            res = await optimize_prompt_with_llm(idea, bool(st.get("multiview")), log=lambda l, m: self.log(l, f"[{nid}] {m}", job_id, nid))
            st_new = {"kind": "prompt", "idea": idea, "cache_fingerprint": fp, **res}
            self.store.save_node_state(job_id, nid, st_new)
            await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": nid, "state": st_new})
            return "done", fp, res.get("provider", "LLM")

        if node.type == "image_gen":
            mode = str(node.data.get("mode") or "banana_manual")
            prompt_parents = dag.parents(nid, "prompt")
            ref_parents = dag.parents(nid, "ref_image")
            pst = self.store.load_node_state(job_id, prompt_parents[0]) if prompt_parents else {}
            pos = pst.get("positive_prompt") or pst.get("idea") or ""
            neg = pst.get("negative_prompt") or ""

            # Resolve optional I2I reference image
            ref_path: Path | None = None
            if ref_parents:
                rst = self.store.load_node_state(job_id, ref_parents[0])
                if rst.get("image_file"):
                    ref_path = self.store.node_dir(job_id, ref_parents[0]) / rst["image_file"]
            elif st.get("ref_image_file"):
                cand = self.store.node_dir(job_id, nid) / st["ref_image_file"]
                if cand.exists():
                    ref_path = cand

            ndir = self.store.node_dir(job_id, nid)
            existing_img = (ndir / st["image_file"]) if st.get("image_file") else None

            if mode == "banana_manual":
                fp = compute_fingerprint("image_gen", {"mode": "banana_manual"}, input_files=[existing_img] if existing_img else [])
                if existing_img and existing_img.exists():
                    st["cache_fingerprint"] = fp
                    self.store.save_node_state(job_id, nid, st)
                    return "cached", fp, f"手动图就绪 ({existing_img.name})"
                raise RuntimeError("Banana 手动模式尚未贴图，请先 Ctrl+V 粘贴或切换云端/示例生图模式。")

            params = {
                "mode": mode,
                "prompt": pos,
                "neg": neg,
                "strength": float(node.data.get("strength", 0.60) or 0.60),
                "size": int(node.data.get("size", 1024) or 1024),
                "model": node.data.get("model") or "",
                "auto_crop": bool(node.data.get("auto_crop", True)),
            }
            fp = compute_fingerprint("image_gen", params, upstream_fingerprints=up_fps, input_files=[ref_path] if ref_path else [])
            if ContentHashCache.is_hit(st, fp, [existing_img] if existing_img else [], force_rerun=force_rerun):
                return "cached", fp, f"命中指纹缓存 ({fp[:8]})"

            if not pos and mode != "demo_mock":
                raise RuntimeError("上游提示词为空，无法生成图像。")

            ts = datetime.now().strftime("%H%M%S")
            raw_path = ndir / f"dag_{mode}_{ts}.png"
            info = await generate_image_unified(
                mode,
                pos or "ceramic mug",
                raw_path,
                negative_prompt=neg,
                ref_image_path=ref_path,
                strength=params["strength"],
                model=params["model"] or None,
                size=params["size"],
                log=lambda l, m: self.log(l, f"[{nid}] {m}", job_id, nid),
            )
            final_path = raw_path
            if params["auto_crop"]:
                final_path = ndir / f"prepared_{ts}.png"
                await asyncio.to_thread(prepare_image_for_3d, raw_path, final_path)

            hist = list(st.get("history") or [])
            hist.insert(0, {"file": final_path.name, "url": self.store.file_url(job_id, final_path), "mode": info.get("mode", mode), "ts": ts})
            st_new = {
                **st,
                "kind": "image",
                "source": info.get("mode", mode),
                "meta": info,
                "raw_file": raw_path.name,
                "image_file": final_path.name,
                "image_url": self.store.file_url(job_id, final_path),
                "raw_url": self.store.file_url(job_id, raw_path),
                "history": hist[:8],
                "cache_fingerprint": fp,
            }
            self.store.save_node_state(job_id, nid, st_new)
            await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": nid, "state": st_new})
            return "done", fp, f"{info.get('mode')} ({info.get('task', 't2i')})"

        if node.type == "tripo_mesh":
            mode = str(node.data.get("mode") or "demo_preset")
            preset = str(node.data.get("preset") or "ceramic_mug")
            img_parents = dag.parents(nid, "image")
            img_path: Path | None = None
            if img_parents:
                ist = self.store.load_node_state(job_id, img_parents[0])
                if ist.get("image_file"):
                    img_path = self.store.node_dir(job_id, img_parents[0]) / ist["image_file"]

            ndir = self.store.node_dir(job_id, nid)
            existing_glb = (ndir / st["mesh_file"]) if st.get("mesh_file") else None
            params = {
                "mode": mode,
                "preset": preset,
                "model_version": node.data.get("model_version") or "",
                "pbr": bool(node.data.get("pbr", True)),
                "quad": bool(node.data.get("quad", False)),
            }
            fp = compute_fingerprint("tripo_mesh", params, upstream_fingerprints=up_fps, input_files=[img_path] if (mode == "tripo_v3" and img_path) else [])
            if ContentHashCache.is_hit(st, fp, [existing_glb] if existing_glb else [], force_rerun=force_rerun):
                return "cached", fp, f"命中缓存 · 免扣积分 ({fp[:8]})"

            ts = datetime.now().strftime("%H%M%S")
            if mode == "tripo_v3":
                if not allow_paid_tripo:
                    raise RuntimeError("已开启安全保护：请在 Run DAG 中勾选「允许调用计费 Tripo API」，或将节点切为示例模型。")
                if not img_path or not img_path.exists():
                    raise RuntimeError("缺少上游图片输入，无法提交 Tripo v3。")
                out_glb = ndir / f"tripo_{ts}.glb"

                def _save_tid(tid: str) -> None:
                    cur = self.store.load_node_state(job_id, nid)
                    cur["pending_task_id"] = tid
                    self.store.save_node_state(job_id, nid, cur)

                res = await generate_glb_via_tripo_v3(
                    img_path,
                    out_glb,
                    model_version=params["model_version"] or None,
                    pbr=params["pbr"],
                    quad=params["quad"],
                    on_task_created=_save_tid,
                )
                st_new = {
                    "kind": "mesh",
                    "provider": "tripo_v3",
                    "label": node.data.get("label") or f"Tripo ({res['task_id'][:8]})",
                    "task_id": res["task_id"],
                    "pending_task_id": None,
                    "mesh_file": out_glb.name,
                    "mesh_url": self.store.file_url(job_id, out_glb),
                    "bytes": res["bytes"],
                    "cache_fingerprint": fp,
                }
            else:
                out_glb = ndir / f"{preset}_{ts}.glb"
                info = await asyncio.to_thread(generate_demo_glb, preset, out_glb)
                st_new = {
                    "kind": "mesh",
                    "provider": "demo_preset",
                    "preset": preset,
                    "label": node.data.get("label") or info["label"].split("(")[0].strip(),
                    "mesh_file": out_glb.name,
                    "mesh_url": self.store.file_url(job_id, out_glb),
                    "vertices": info["vertices"],
                    "triangles": info["triangles"],
                    "cache_fingerprint": fp,
                }

            self.store.save_node_state(job_id, nid, st_new)
            await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": nid, "state": st_new})
            return "done", fp, st_new["mesh_file"]

        if node.type == "blender_process":
            mesh_parents = dag.parents(nid, "mesh")
            if not mesh_parents:
                raise RuntimeError("未连接上游 03 网格节点。")
            src_st = self.store.load_node_state(job_id, mesh_parents[0])
            mesh_file = src_st.get("mesh_file")
            if not mesh_file:
                raise RuntimeError("上游网格节点尚未输出 .glb。")
            input_mesh = self.store.node_dir(job_id, mesh_parents[0]) / mesh_file
            cfg = dict(st.get("config") or node.data.get("config") or {
                "axis_mode": "keep",
                "target_height": 0.14,
                "snap_bottom": True,
                "decimate_ratio": 1.0,
                "use_coacd": True,
                "coacd_threshold": 0.08,
                "render_preview": True,
            })
            bl_dir = self.store.node_dir(job_id, nid)
            fp = compute_fingerprint("blender_process", cfg, upstream_fingerprints=up_fps, input_files=[input_mesh])
            if ContentHashCache.is_hit(st, fp, [bl_dir / "normalized.glb", bl_dir / "visual.obj"], force_rerun=force_rerun):
                return "cached", fp, f"命中 Blender/CoACD 缓存 ({fp[:8]})"

            stats = await asyncio.to_thread(
                process_mesh_stage,
                input_mesh,
                bl_dir,
                cfg,
                lambda lvl, m: self.log(lvl, f"[{nid}] {m}", job_id, nid),
            )
            col_urls = [{"name": f.name, "url": self.store.file_url(job_id, f)} for f in sorted((bl_dir / "collisions").glob("*.stl"))]
            st_new = {
                "kind": "blender",
                "label": src_st.get("label") or Path(mesh_file).stem,
                "source_mesh_node_id": mesh_parents[0],
                "source_mesh_file": mesh_file,
                "config": cfg,
                "stats": stats,
                "preview_glb_url": self.store.file_url(job_id, bl_dir / "normalized.glb"),
                "blender_render_url": self.store.file_url(job_id, bl_dir / "blender_render.png") if (bl_dir / "blender_render.png").exists() else None,
                "has_blend": (bl_dir / "asset.blend").exists(),
                "collisions": col_urls,
                "cache_fingerprint": fp,
            }
            self.store.save_node_state(job_id, nid, st_new)
            await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": nid, "state": st_new})
            return "done", fp, f"{stats.get('triangles', 0)} tris · {stats.get('collision_count', 0)} hulls"

        if node.type == "mujoco_sim":
            asset_parents = [p for p in dag.parents(nid, "assets") if p not in failed_nodes]
            if not asset_parents:
                raise RuntimeError("没有可用的上游 Blender 物体进入 MuJoCo 汇聚节点。")

            obj_props = dict(node.data.get("objProps") or {})
            objects_input: list[dict[str, Any]] = []
            # Smart default non-overlapping placement if objProps doesn't define a branch yet
            for idx, pid in enumerate(asset_parents):
                bst = self.store.load_node_state(job_id, pid)
                if not bst.get("stats"):
                    continue
                saved_p = obj_props.get(pid) or {}
                default_pos = [round((idx - (len(asset_parents) - 1) / 2) * 0.24, 3), 0.0, 0.24]
                objects_input.append({
                    "source_node_id": pid,
                    "label": bst.get("label") or pid,
                    "blender_dir": self.store.node_dir(job_id, pid),
                    "stats": bst.get("stats") or {},
                    "pos": saved_p.get("pos") or default_pos,
                    "fixed": bool(saved_p.get("fixed", False)),
                    "mass": float(saved_p.get("mass", 0.35)),
                    "friction": float(saved_p.get("friction", 0.85)),
                })

            mj_dir = self.store.node_dir(job_id, nid)
            fp = compute_fingerprint(
                "mujoco_sim",
                {"objects": [{k: v for k, v in o.items() if k != "blender_dir"} for o in objects_input]},
                upstream_fingerprints=up_fps,
            )
            if ContentHashCache.is_hit(st, fp, [mj_dir / "model.xml"], force_rerun=force_rerun):
                return "cached", fp, f"场景未变 · 复用 model.xml ({len(objects_input)} 物体)"

            _, manifest = await asyncio.to_thread(
                build_multi_object_mjcf,
                f"scene_{nid}",
                objects_input,
                mj_dir,
                {"gravity": -9.81, "timestep": 0.002, "floor_friction": 0.85},
            )
            st_new = {
                "kind": "mujoco",
                "model_xml_url": self.store.file_url(job_id, mj_dir / "model.xml"),
                "manifest": manifest,
                "verify": st.get("verify") or {},
                "cache_fingerprint": fp,
            }
            self.store.save_node_state(job_id, nid, st_new)
            await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": nid, "state": st_new})
            return "done", fp, f"汇聚 {len(objects_input)} 个物体 -> model.xml"

        return "done", compute_fingerprint(node.type, {}), "ok"

    # ---------- Dynamic Scene Fan-Out + Barrier Join ----------

    async def run_scene_fanout(
        self,
        job_id: str,
        prompt_node_id: str,
        items: list[dict[str, Any]],
        *,
        image_mode: str = "demo_mock",  # demo_mock | cloud_api | dashscope_qwen | volcengine_seedream | gemini_banana | comfyui
        mesh_mode: str = "demo_preset",  # demo_preset | tripo_v3
        target_mujoco_node_id: str | None = None,
        barrier_policy: str = "skip_failed",
        force_rerun: bool = False,
    ) -> dict[str, Any]:
        """Dynamically fans out N objects from a 01 Scene Prompt into parallel branches,
        respecting heterogeneous resource pools & horizontal per-object incremental cache,
        then joins surviving objects at the Barrier into a unified 05 MuJoCo scene.
        """
        enabled_items = [it for it in items if it.get("enabled", True)]
        if not enabled_items:
            raise ValueError("场景物体清单为空，请至少勾选 1 个物体。")

        graph_raw = self.store.load_graph(job_id) or {"nodes": [], "edges": []}
        nodes_by_id = {n["id"]: n for n in graph_raw.get("nodes", [])}
        edges: list[dict[str, Any]] = list(graph_raw.get("edges", []))

        # Find or create target MuJoCo node
        mj_id = target_mujoco_node_id
        if not mj_id or mj_id not in nodes_by_id:
            for n in graph_raw.get("nodes", []):
                if n.get("type") == "mujoco_sim":
                    mj_id = n["id"]
                    break
        if not mj_id:
            mj_id = "n_mj_1"
            nodes_by_id[mj_id] = {
                "id": mj_id, "type": "mujoco_sim", "x": 1520, "y": 40, "width": 380,
                "data": {"title": "05 · MuJoCo 场景预览", "engine": "win", "nworld": 1, "autostart": True, "objProps": {}},
            }

        # Ensure deterministic fan-out node IDs so horizontal cache hits work across repeated runs!
        p_node = nodes_by_id.get(prompt_node_id) or {"x": 20, "y": 100}
        base_x = float(p_node.get("x", 20))
        prev_node_ids = set(nodes_by_id.keys())
        prev_edge_keys = {(e.get("fromNode"), e.get("fromPort"), e.get("toNode"), e.get("toPort")) for e in edges}

        # Place fan-out branches cleanly BELOW any pre-existing non-fanout branches so nodes never overlap!
        existing_bottom_y = float(p_node.get("y", 40))
        has_non_fo = False
        for nid_k, n_obj in nodes_by_id.items():
            if nid_k.startswith("fo_") or nid_k in (prompt_node_id, mj_id) or n_obj.get("type") == "dual_export":
                continue
            if n_obj.get("type") in ("image_gen", "tripo_mesh", "blender_process"):
                has_non_fo = True
                est_h = 540 if n_obj.get("type") == "blender_process" else 460
                existing_bottom_y = max(existing_bottom_y, float(n_obj.get("y", 40)) + est_h)
        start_y = (existing_bottom_y + 60) if has_non_fo else float(p_node.get("y", 40))

        def _ensure_edge(fn: str, fp: str, tn: str, tp: str, dt: str) -> None:
            for e in edges:
                if e.get("fromNode") == fn and e.get("fromPort") == fp and e.get("toNode") == tn and e.get("toPort") == tp:
                    return
            edges.append({"fromNode": fn, "fromPort": fp, "toNode": tn, "toPort": tp, "dtype": dt})

        branch_specs: list[dict[str, Any]] = []
        for idx, item in enumerate(enabled_items):
            slug = sanitize(str(item.get("id") or f"obj_{idx + 1}"))[:22]
            img_id = f"fo_img_{slug}"
            tripo_id = f"fo_3d_{slug}"
            bl_id = f"fo_bl_{slug}"
            row_y = start_y + idx * 560

            nodes_by_id[img_id] = {
                "id": img_id, "type": "image_gen", "x": base_x + 380, "y": row_y + 30, "width": 332,
                "data": {"title": f"02 · 图 ({item.get('name', slug)})", "mode": image_mode, "auto_crop": True},
            }
            nodes_by_id[tripo_id] = {
                "id": tripo_id, "type": "tripo_mesh", "x": base_x + 760, "y": row_y + 40, "width": 296,
                "data": {
                    "title": f"03 · 3D ({item.get('name', slug)})",
                    "mode": mesh_mode,
                    "preset": item.get("demo_preset") or "ceramic_mug",
                    "label": item.get("name") or slug,
                },
            }
            nodes_by_id[bl_id] = {
                "id": bl_id, "type": "blender_process", "x": base_x + 1110, "y": row_y, "width": 356,
                "data": {
                    "title": f"04 · Blender ({item.get('name', slug)})",
                    "shading": "material",
                    "config": {
                        "axis_mode": "keep",
                        "target_height": float(item.get("suggested_height_m", 0.14) or 0.14),
                        "snap_bottom": True,
                        "decimate_ratio": 1.0,
                        "use_coacd": True,
                        "coacd_threshold": 0.08,
                        "render_preview": True,
                    },
                },
            }
            _ensure_edge(prompt_node_id, "prompt", img_id, "prompt", "prompt")
            _ensure_edge(img_id, "image", tripo_id, "image", "image")
            _ensure_edge(tripo_id, "mesh", bl_id, "mesh", "mesh")
            _ensure_edge(bl_id, "asset", mj_id, "assets", "asset")

            branch_specs.append({"item": item, "slug": slug, "img_id": img_id, "tripo_id": tripo_id, "bl_id": bl_id})

        # Reposition MuJoCo & Export nodes nicely to the right with generous gap (respecting widened Studio width!)
        mj_x = base_x + 1530
        mj_w = max(float(nodes_by_id[mj_id].get("width") or 382), 420.0)
        nodes_by_id[mj_id]["x"] = mj_x
        nodes_by_id[mj_id]["y"] = max(40.0, start_y * 0.5)
        for n in nodes_by_id.values():
            if n.get("type") == "dual_export":
                n["x"] = mj_x + mj_w + 70
                n["y"] = nodes_by_id[mj_id]["y"] + 80

        new_edge_keys = {(e.get("fromNode"), e.get("fromPort"), e.get("toNode"), e.get("toPort")) for e in edges}
        topology_changed = (set(nodes_by_id.keys()) != prev_node_ids) or (new_edge_keys != prev_edge_keys)

        updated_graph = {
            **graph_raw,
            "nodes": list(nodes_by_id.values()),
            "edges": edges,
        }
        self.store.save_graph(job_id, updated_graph)
        if topology_changed:
            await self.broadcast({"type": "graph_reloaded", "job_id": job_id, "graph": updated_graph})
            await asyncio.sleep(0.15)

        cancel_ev = asyncio.Event()
        self._cancel_flags[job_id] = cancel_ev
        scheduler = self._new_scheduler(job_id)
        t0 = time.perf_counter()

        await self.broadcast(
            {
                "type": "dag_started",
                "job_id": job_id,
                "mode": "fanout",
                "total_items": len(branch_specs),
                "barrier_policy": barrier_policy,
            }
        )
        self.log(
            "info",
            f"[Fan-Out] Dynamically spawning {len(branch_specs)} parallel object pipelines (img={image_mode}, 3d={mesh_mode}, barrier={barrier_policy})...",
            job_id,
            prompt_node_id,
        )

        branch_results: list[dict[str, Any]] = []
        img_pool: PoolKind = "gpu" if image_mode in ("local_diffusers", "comfyui") else "api"
        mesh_pool: PoolKind = "api" if mesh_mode == "tripo_v3" else "cpu"

        async def _run_single_branch(spec: dict[str, Any]) -> dict[str, Any]:
            item = spec["item"]
            img_id, tripo_id, bl_id = spec["img_id"], spec["tripo_id"], spec["bl_id"]
            label = str(item.get("name") or spec["slug"])
            pos_prompt = str(item.get("positive_prompt") or label)
            neg_prompt = str(item.get("negative_prompt") or "")
            preset = str(item.get("demo_preset") or "ceramic_mug")

            try:
                # Step A: Image Generation (API or GPU pool) + Horizontal Cache
                await self._emit_node_status(job_id, img_id, "queued", pool=img_pool)
                img_dir = self.store.node_dir(job_id, img_id)
                img_st = self.store.load_node_state(job_id, img_id)
                img_fp = compute_fingerprint("fanout_image", {"mode": image_mode, "prompt": pos_prompt, "neg": neg_prompt, "preset": preset})
                existing_img = (img_dir / img_st["image_file"]) if img_st.get("image_file") else None

                if ContentHashCache.is_hit(img_st, img_fp, [existing_img] if existing_img else [], force_rerun=force_rerun):
                    img_path = existing_img
                    await self._emit_node_status(job_id, img_id, "cached", pool=img_pool, fingerprint=img_fp, detail="横向缓存命中")
                else:
                    it0 = time.perf_counter()
                    async with scheduler.run_in_pool(img_pool, reason=f"Fan-out image {label}"):
                        if cancel_ev.is_set():
                            raise RuntimeError("Cancelled")
                        await self._emit_node_status(job_id, img_id, "running", pool=img_pool)
                        ts = datetime.now().strftime("%H%M%S")
                        raw_p = img_dir / f"fo_{image_mode}_{ts}.png"
                        info = await generate_image_unified(
                            image_mode, pos_prompt, raw_p, negative_prompt=neg_prompt, demo_preset=preset,
                            log=lambda l, m: self.log(l, f"[{img_id}] {m}", job_id, img_id),
                        )
                        img_path = img_dir / f"prepared_{ts}.png"
                        await asyncio.to_thread(prepare_image_for_3d, raw_p, img_path)
                        img_st_new = {
                            "kind": "image", "source": info.get("mode", image_mode), "meta": info,
                            "raw_file": raw_p.name, "image_file": img_path.name,
                            "image_url": self.store.file_url(job_id, img_path),
                            "raw_url": self.store.file_url(job_id, raw_p),
                            "cache_fingerprint": img_fp,
                        }
                        self.store.save_node_state(job_id, img_id, img_st_new)
                        await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": img_id, "state": img_st_new})
                    await self._emit_node_status(job_id, img_id, "done", pool=img_pool, elapsed_ms=int((time.perf_counter() - it0) * 1000), fingerprint=img_fp)

                # Step B: Image-to-3D (API or CPU pool) + Horizontal Cache
                await self._emit_node_status(job_id, tripo_id, "queued", pool=mesh_pool)
                m_dir = self.store.node_dir(job_id, tripo_id)
                m_st = self.store.load_node_state(job_id, tripo_id)
                m_fp = compute_fingerprint("fanout_3d", {"mode": mesh_mode, "preset": preset}, upstream_fingerprints={"img": img_fp})
                existing_glb = (m_dir / m_st["mesh_file"]) if m_st.get("mesh_file") else None

                if ContentHashCache.is_hit(m_st, m_fp, [existing_glb] if existing_glb else [], force_rerun=force_rerun):
                    glb_path = existing_glb
                    await self._emit_node_status(job_id, tripo_id, "cached", pool=mesh_pool, fingerprint=m_fp, detail="免扣积分缓存")
                else:
                    mt0 = time.perf_counter()
                    async with scheduler.run_in_pool(mesh_pool, reason=f"Fan-out 3D {label}"):
                        if cancel_ev.is_set():
                            raise RuntimeError("Cancelled")
                        await self._emit_node_status(job_id, tripo_id, "running", pool=mesh_pool)
                        ts = datetime.now().strftime("%H%M%S")
                        if mesh_mode == "tripo_v3":
                            glb_path = m_dir / f"tripo_{ts}.glb"
                            res = await generate_glb_via_tripo_v3(img_path, glb_path)
                            m_st_new = {
                                "kind": "mesh", "provider": "tripo_v3", "label": label, "task_id": res["task_id"],
                                "mesh_file": glb_path.name, "mesh_url": self.store.file_url(job_id, glb_path),
                                "bytes": res["bytes"], "cache_fingerprint": m_fp,
                            }
                        else:
                            glb_path = m_dir / f"{preset}_{ts}.glb"
                            info = await asyncio.to_thread(generate_demo_glb, preset, glb_path)
                            m_st_new = {
                                "kind": "mesh", "provider": "demo_preset", "preset": preset, "label": label,
                                "mesh_file": glb_path.name, "mesh_url": self.store.file_url(job_id, glb_path),
                                "vertices": info["vertices"], "triangles": info["triangles"], "cache_fingerprint": m_fp,
                            }
                        self.store.save_node_state(job_id, tripo_id, m_st_new)
                        await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": tripo_id, "state": m_st_new})
                    await self._emit_node_status(job_id, tripo_id, "done", pool=mesh_pool, elapsed_ms=int((time.perf_counter() - mt0) * 1000), fingerprint=m_fp)

                # Step C: Headless Blender 5.2 + CoACD (CPU pool) + Horizontal Cache
                await self._emit_node_status(job_id, bl_id, "queued", pool="cpu")
                bl_dir = self.store.node_dir(job_id, bl_id)
                bl_st = self.store.load_node_state(job_id, bl_id)
                bl_cfg = {
                    "axis_mode": "keep",
                    "target_height": float(item.get("suggested_height_m", 0.14) or 0.14),
                    "snap_bottom": True,
                    "decimate_ratio": 1.0,
                    "use_coacd": True,
                    "coacd_threshold": 0.08,
                    "render_preview": True,
                }
                bl_fp = compute_fingerprint("fanout_blender", bl_cfg, upstream_fingerprints={"mesh": m_fp})
                if ContentHashCache.is_hit(bl_st, bl_fp, [bl_dir / "normalized.glb", bl_dir / "visual.obj"], force_rerun=force_rerun):
                    stats = bl_st.get("stats") or {}
                    await self._emit_node_status(job_id, bl_id, "cached", pool="cpu", fingerprint=bl_fp, detail="横向缓存命中")
                    cached_bl = True
                else:
                    bt0 = time.perf_counter()
                    async with scheduler.run_in_pool("cpu", reason=f"Blender+CoACD {label}"):
                        if cancel_ev.is_set():
                            raise RuntimeError("Cancelled")
                        await self._emit_node_status(job_id, bl_id, "running", pool="cpu")
                        stats = await asyncio.to_thread(
                            process_mesh_stage, glb_path, bl_dir, bl_cfg,
                            lambda lvl, m: self.log(lvl, f"[{bl_id}] {m}", job_id, bl_id),
                        )
                        col_urls = [{"name": f.name, "url": self.store.file_url(job_id, f)} for f in sorted((bl_dir / "collisions").glob("*.stl"))]
                        bl_st_new = {
                            "kind": "blender", "label": label, "source_mesh_node_id": tripo_id,
                            "source_mesh_file": glb_path.name, "config": bl_cfg, "stats": stats,
                            "preview_glb_url": self.store.file_url(job_id, bl_dir / "normalized.glb"),
                            "blender_render_url": self.store.file_url(job_id, bl_dir / "blender_render.png") if (bl_dir / "blender_render.png").exists() else None,
                            "has_blend": (bl_dir / "asset.blend").exists(), "collisions": col_urls,
                            "cache_fingerprint": bl_fp,
                        }
                        self.store.save_node_state(job_id, bl_id, bl_st_new)
                        await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": bl_id, "state": bl_st_new})
                    await self._emit_node_status(job_id, bl_id, "done", pool="cpu", elapsed_ms=int((time.perf_counter() - bt0) * 1000), fingerprint=bl_fp)
                    cached_bl = False

                return {
                    "ok": True, "label": label, "bl_id": bl_id, "bl_dir": bl_dir, "stats": stats,
                    "item": item, "cached": cached_bl, "fingerprint": bl_fp,
                }
            except Exception as exc:
                self.log("error", f"[Fan-Out:{label}] Branch failed: {exc}", job_id, bl_id)
                await self._emit_node_status(job_id, bl_id, "failed", detail=str(exc))
                if barrier_policy == "fail_fast":
                    cancel_ev.set()
                return {"ok": False, "label": label, "bl_id": bl_id, "error": str(exc)}

        try:
            branch_results = await asyncio.gather(*(_run_single_branch(sp) for sp in branch_specs))

            # ---------- BARRIER JOIN -> 05 · MuJoCo Scene ----------
            succeeded = [r for r in branch_results if r.get("ok")]
            failed = [r for r in branch_results if not r.get("ok")]

            if failed and barrier_policy == "fail_fast":
                raise RuntimeError(f"Barrier fail_fast triggered: {len(failed)} branch(es) failed.")
            if not succeeded:
                raise RuntimeError("所有并行分支均失败，无法组装 MuJoCo 场景。")

            await self._emit_node_status(job_id, mj_id, "running", pool="cpu", detail=f"汇聚栅栏通过 ({len(succeeded)}/{len(branch_specs)})")
            # Smart placement: base objects at z=0, on_surface objects stacked cleanly above base height!
            base_top_z = 0.0
            for r in succeeded:
                if r["item"].get("placement_hint") == "base" or r["item"].get("fixed"):
                    h = float((r["stats"].get("size") or [0.14, 0.14, 0.14])[2])
                    base_top_z = max(base_top_z, h)

            surface_idx = 0
            beside_idx = 0
            mj_objects: list[dict[str, Any]] = []
            obj_props_map: dict[str, Any] = dict(nodes_by_id[mj_id].get("data", {}).get("objProps") or {})

            for r in succeeded:
                it = r["item"]
                hint = it.get("placement_hint") or ("base" if it.get("fixed") else "on_surface")
                if hint == "base":
                    pos = [0.0, 0.0, 0.0]
                elif hint == "on_surface" and base_top_z > 0:
                    x_off = round((surface_idx - 0.5) * 0.09, 3) if len(succeeded) > 2 else 0.0
                    pos = [x_off, 0.0, round(base_top_z + 0.04, 3)]
                    surface_idx += 1
                else:
                    beside_idx += 1
                    pos = [round(0.24 * (1 if beside_idx % 2 else -1), 3), round(0.12 * ((beside_idx - 1) // 2), 3), 0.12]

                spec_obj = {
                    "source_node_id": r["bl_id"],
                    "label": r["label"],
                    "blender_dir": r["bl_dir"],
                    "stats": r["stats"],
                    "pos": pos,
                    "fixed": bool(it.get("fixed", False)),
                    "mass": float(it.get("suggested_mass_kg", 0.35)),
                    "friction": float(it.get("suggested_friction", 0.85)),
                }
                mj_objects.append(spec_obj)
                obj_props_map[r["bl_id"]] = {
                    "pos": pos, "fixed": spec_obj["fixed"], "mass": spec_obj["mass"], "friction": spec_obj["friction"]
                }

            nodes_by_id[mj_id].setdefault("data", {})["objProps"] = obj_props_map
            self.store.save_graph(job_id, {**updated_graph, "nodes": list(nodes_by_id.values())})

            mj_dir = self.store.node_dir(job_id, mj_id)
            _, manifest = await asyncio.to_thread(
                build_multi_object_mjcf,
                f"fanout_scene_{mj_id}",
                mj_objects,
                mj_dir,
                {"gravity": -9.81, "timestep": 0.002, "floor_friction": 0.85},
            )
            mj_st_new = {
                "kind": "mujoco",
                "model_xml_url": self.store.file_url(job_id, mj_dir / "model.xml"),
                "manifest": manifest,
                "verify": {},
                "cache_fingerprint": compute_fingerprint("mujoco_fanout", {"branches": [r["fingerprint"] for r in succeeded]}),
            }
            self.store.save_node_state(job_id, mj_id, mj_st_new)
            await self.broadcast({"type": "node_updated", "job_id": job_id, "node_id": mj_id, "state": mj_st_new})
            await self._emit_node_status(job_id, mj_id, "done", pool="cpu", detail=f"汇聚 {len(succeeded)} 个物体完成")
        finally:
            self._cancel_flags.pop(job_id, None)

        total_ms = int((time.perf_counter() - t0) * 1000)
        summary = {
            "ok": True,
            "mode": "fanout",
            "total_ms": total_ms,
            "succeeded": len([r for r in branch_results if r.get("ok")]),
            "failed": len([r for r in branch_results if not r.get("ok")]),
            "cached_branches": len([r for r in branch_results if r.get("cached")]),
            "mujoco_node_id": mj_id,
            "branches": [{k: v for k, v in r.items() if k not in ("bl_dir", "stats", "item")} for r in branch_results],
        }
        p_st = self.store.load_node_state(job_id, prompt_node_id)
        p_st["notes"] = f"✅ 并发展开完成：成功 {summary['succeeded']} 个，缓存跳过 {summary['cached_branches']} 个，耗时 {total_ms / 1000:.2f}s"
        self.store.save_node_state(job_id, prompt_node_id, p_st)
        await self.broadcast({"type": "dag_finished", "job_id": job_id, "summary": summary})
        self.log(
            "ok",
            f"[Fan-Out Barrier] Assembled {summary['succeeded']}/{len(branch_specs)} objects into {mj_id} in {total_ms / 1000:.2f}s (cached={summary['cached_branches']}).",
            job_id,
            mj_id,
        )
        return summary
