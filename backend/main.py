"""Asset2MuJoCo Studio v2 Backend:
True Per-Node DAG Storage · Multi-Object MuJoCo Scenes · DeepSeek Prompt · Multi-Source Image · Tripo v3 API
"""
from __future__ import annotations

import asyncio
import base64
import json
import shutil
import struct
import subprocess
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import websockets
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import (
    BACKEND_DIR,
    DEFAULT_WSL_DISTRO,
    DEFAULT_WSL_PYTHON,
    FRONTEND_DIR,
    INBOX_DIR,
    JOBS_DIR,
    WIN_MUJOCO_PYTHON,
    detect_blender,
    get_environment_status,
    win_to_wsl_path,
)
from .engine.dag import CycleDetectedError, DAGGraph
from .engine.runner import DAGPipelineRunner
from .exporter import build_zip_bundle, export_to_windows, export_to_wsl
from .node_store import ProjectStore, sanitize
from .processors.demo_assets import PRESETS, generate_demo_glb, generate_demo_reference_image
from .processors.mesh_processor import process_mesh_stage
from .processors.mjcf_builder import build_multi_object_mjcf
from .providers.connectivity import fetch_llm_models, test_image_connection, test_llm_connection, test_tripo_connection
from .providers.image_provider import I2I_PRESETS, generate_image_unified, prepare_image_for_3d
from .providers.prompt_provider import decompose_scene_with_llm, optimize_prompt_with_llm
from .providers.tripo_provider import generate_glb_via_tripo_v3, resume_tripo_v3_task
from .secrets_store import PROVIDER_PRESETS, get_masked_secrets, save_secrets

store = ProjectStore()


class EventHub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.history: list[dict[str, Any]] = []

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "log":
            self.history.append(payload)
            if len(self.history) > 200:
                self.history = self.history[-200:]
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def send_sync(self, payload: dict[str, Any]) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.loop)

    def log_sync(self, level: str, message: str, job_id: str | None = None, node_id: str | None = None) -> None:
        entry = {
            "type": "log",
            "ts": datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "job_id": job_id,
            "node_id": node_id,
            "message": message,
        }
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(entry), self.loop)
        else:
            self.history.append(entry)


hub = EventHub()
active_inbox_target: dict[str, str | None] = {"job_id": None, "node_id": "n_img_1"}

# Track active GPU (WSL2 Warp) stream so RTX 4060 8GB VRAM never runs two CUDA processes concurrently
active_gpu_procs: dict[str, tuple[subprocess.Popen, WebSocket]] = {}

# Active Official MuJoCo 4.2.0 Studio subprocess (proxied same-origin on /studio-frame + /ui + /state + /model)
STUDIO_PORT = 8811
active_studio: dict[str, Any] = {"proc": None, "job_id": None, "node_id": None, "target": None, "port": STUDIO_PORT}
studio_http_client: httpx.AsyncClient | None = None
studio_start_lock = asyncio.Lock()


def get_studio_http_client() -> httpx.AsyncClient:
    global studio_http_client
    if studio_http_client is None or studio_http_client.is_closed:
        studio_http_client = httpx.AsyncClient(
            timeout=30.0,
            trust_env=False,
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
        )
    return studio_http_client


def stop_studio_process() -> None:
    proc = active_studio.get("proc")
    active_studio["proc"] = None
    active_studio["job_id"] = None
    active_studio["node_id"] = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


async def stop_all_gpu_streams(reason: str = "VRAM guard") -> None:
    for key, (proc, ws) in list(active_gpu_procs.items()):
        active_gpu_procs.pop(key, None)
        hub.log_sync("warn", f"[VRAM Guard] Stopping GPU stream '{key}' ({reason})")
        try:
            if proc.poll() is None:
                if proc.stdin:
                    proc.stdin.write('{"cmd":"quit"}\n')
                    proc.stdin.flush()
                proc.terminate()
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass


async def inbox_watcher() -> None:
    """Watches workspace/inbox and imports images into the active Image node."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    while True:
        try:
            files = [f for f in INBOX_DIR.iterdir() if f.is_file() and f.suffix.lower() in exts]
            if files:
                jid = active_inbox_target.get("job_id")
                nid = active_inbox_target.get("node_id") or "n_img_1"
                if jid:
                    ndir = store.node_dir(jid, nid)
                    for f in files:
                        ts = datetime.now().strftime("%H%M%S")
                        raw_dst = ndir / f"inbox_{ts}_{f.name}"
                        shutil.move(str(f), str(raw_dst))
                        prep_dst = ndir / "prepared.png"
                        await asyncio.to_thread(prepare_image_for_3d, raw_dst, prep_dst)
                        st = store.load_node_state(jid, nid)
                        st.update({
                            "kind": "image",
                            "raw_file": raw_dst.name,
                            "image_file": prep_dst.name,
                            "image_url": store.file_url(jid, prep_dst),
                            "raw_url": store.file_url(jid, raw_dst),
                            "source": "inbox",
                        })
                        store.save_node_state(jid, nid, st)
                        hub.log_sync("ok", f"[Inbox] Imported {f.name} -> {nid}", jid, nid)
                        await hub.broadcast({"type": "node_updated", "job_id": jid, "node_id": nid, "state": st})
        except Exception as exc:
            hub.log_sync("warn", f"Inbox watcher: {exc}")
        await asyncio.sleep(1.2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    hub.bind_loop(asyncio.get_running_loop())
    task = asyncio.create_task(inbox_watcher())
    hub.log_sync("info", "Studio v2 backend ready (Per-Node Multi-Object DAG + DeepSeek + Tripo v3 + Dual MuJoCo 4.2).")
    try:
        yield
    finally:
        task.cancel()
        await stop_all_gpu_streams("server shutdown")
        stop_studio_process()


app = FastAPI(title="Asset2MuJoCo Studio v3", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

dag_runner = DAGPipelineRunner(
    store=store,
    broadcast=hub.broadcast,
    log=hub.log_sync,
    pre_gpu_hook=stop_all_gpu_streams,
    api_limit=4,
    cpu_limit=2,
    gpu_limit=1,
)


@app.middleware("http")
async def add_cross_origin_isolation_headers(request: Request, call_next):
    """Enable SharedArrayBuffer so Official MuJoCo 4.2 Studio pthread WASM runs inside node iframes."""
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


# ---------- Schemas ----------

class CreateProjectReq(BaseModel):
    name: str = "New Scene"


class PromptOptimizeReq(BaseModel):
    idea: str
    multiview: bool = False
    style_hint: str = "realistic PBR product"
    transparent_bg: bool = True
    model: str | None = None


class PromptDecomposeReq(BaseModel):
    scene_idea: str
    max_objects: int = 3
    style_hint: str = "realistic PBR product"
    transparent_bg: bool = True
    demo: bool = False
    model: str | None = None


class PromptSaveReq(BaseModel):
    mode: str = "single"
    idea: str = ""
    positive_prompt: str = ""
    negative_prompt: str = ""
    multiview: bool = False
    scene_summary: str = ""
    scene_items: list[dict[str, Any]] | None = None


class SecretTestReq(BaseModel):
    service: str  # llm | image | tripo
    overrides: dict[str, Any] | None = None


class ImagePasteReq(BaseModel):
    data_url: str
    filename: str = "banana.png"
    auto_crop: bool = True


class ImageHistorySelectReq(BaseModel):
    file: str


class ImageGenReq(BaseModel):
    mode: str = "cloud_api"  # cloud_api | dashscope_qwen | volcengine_seedream | gemini_banana | openai_compat | comfyui | local_diffusers | demo_mock
    prompt: str
    negative_prompt: str = ""
    model: str | None = None
    endpoint_url: str | None = None
    steps: int = 8
    size: int = 1024
    auto_crop: bool = True
    use_i2i: bool = False
    source_ref_node_id: str | None = None
    strength: float = 0.60
    i2i_preset: str = ""
    demo_preset: str = "ceramic_mug"


class TripoRunReq(BaseModel):
    mode: str = "demo_preset"  # tripo_v3 | demo_preset
    preset: str = "ceramic_mug"
    source_image_node_id: str | None = None
    model_version: str | None = None
    pbr: bool = True
    quad: bool = False


class TripoResumeReq(BaseModel):
    task_id: str | None = None


class DAGValidateReq(BaseModel):
    graph: dict[str, Any] | None = None


class DAGRunReq(BaseModel):
    graph: dict[str, Any] | None = None
    target_node_id: str | None = None
    force_rerun: bool = False
    allow_paid_tripo: bool = False
    barrier_policy: str = "skip_failed"


class DAGFanoutReq(BaseModel):
    prompt_node_id: str
    items: list[dict[str, Any]]
    image_mode: str = "demo_mock"
    mesh_mode: str = "demo_preset"
    target_mujoco_node_id: str | None = None
    barrier_policy: str = "skip_failed"
    force_rerun: bool = False


class BlenderProcessReq(BaseModel):
    source_mesh_node_id: str | None = None
    axis_mode: str = "keep"
    target_height: float = 0.14
    snap_bottom: bool = True
    decimate_ratio: float = 1.0
    use_coacd: bool = True
    coacd_threshold: float = 0.08
    render_preview: bool = True


class SceneObjectSpec(BaseModel):
    source_node_id: str
    label: str = "Object"
    pos: list[float] = [0.0, 0.0, 0.25]
    fixed: bool = False
    mass: float = 0.35
    friction: float = 0.85


class MujocoBuildReq(BaseModel):
    objects: list[SceneObjectSpec]
    gravity: float = -9.81
    timestep: float = 0.002
    floor_friction: float = 0.85


class VerifyReq(BaseModel):
    target: str = "win"
    nworld: int = 64


class ExportReq(BaseModel):
    source_mujoco_node_id: str
    bundle_name: str | None = None
    to_windows: bool = True
    to_wsl: bool = True
    win_root: str | None = None
    wsl_root: str | None = None
    verify_wsl: bool = True


# ---------- Environment & Secrets ----------

@app.get("/api/env")
async def api_env():
    env = await asyncio.to_thread(get_environment_status)
    env["demo_presets"] = [{"id": k, "label": v[0]} for k, v in PRESETS.items()]
    env["provider_presets"] = PROVIDER_PRESETS
    env["i2i_presets"] = I2I_PRESETS
    env["secrets"] = get_masked_secrets()
    return env


@app.get("/api/secrets")
async def api_get_secrets():
    return get_masked_secrets()


@app.post("/api/secrets")
async def api_save_secrets(payload: dict[str, Any]):
    masked = save_secrets(payload)
    hub.log_sync("ok", "[Settings] Saved local API keys & endpoints to workspace/secrets.json")
    return masked


@app.post("/api/secrets/test")
async def api_test_secrets(req: SecretTestReq):
    svc = (req.service or "").strip().lower()
    if svc == "llm":
        res = await test_llm_connection(req.overrides)
    elif svc == "image":
        res = await test_image_connection(req.overrides)
    elif svc == "tripo":
        res = await test_tripo_connection(req.overrides)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown service: {req.service}")
    hub.log_sync("ok" if res.get("ok") else "warn", f"[API Test:{svc}] {res.get('message')}")
    return res


@app.post("/api/secrets/models")
async def api_fetch_models(req: SecretTestReq):
    res = await fetch_llm_models(req.overrides)
    hub.log_sync("ok" if res.get("ok") else "warn", f"[Models] {res.get('message')}")
    return res


# ---------- Projects & Graph ----------

@app.get("/api/jobs")
async def api_list_projects():
    return {"jobs": store.list_projects()}


@app.post("/api/jobs")
async def api_create_project(req: CreateProjectReq):
    meta = store.create_project(req.name)
    active_inbox_target["job_id"] = meta["job_id"]
    hub.log_sync("info", f"Created project: {meta['job_id']}", meta["job_id"])
    return store.get_project_snapshot(meta["job_id"])


@app.post("/api/jobs/bootstrap-demo")
async def api_bootstrap_demo():
    """Creates (or returns latest v2) starter project with 1 clean object chain ready for immediate play."""
    existing = [j for j in store.list_projects() if j.get("version", 1) >= 2]
    if existing:
        jid = existing[0]["job_id"]
        active_inbox_target["job_id"] = jid
        return store.get_project_snapshot(jid)

    meta = store.create_project("Mug & Scene Studio")
    jid = meta["job_id"]
    active_inbox_target["job_id"] = jid
    active_inbox_target["node_id"] = "n_img_1"

    def _init_demo() -> None:
        # Node 01: Prompt
        p_st = {
            "kind": "prompt",
            "idea": "一个橙白釉面陶瓷马克杯，带C形把手",
            "positive_prompt": "Clean 3/4 studio product photograph of an orange-and-cream glazed ceramic coffee mug with a curved C-shaped handle, centered single isolated rigid object on pure transparent background, soft even diffuse studio lighting, no shadows, crisp silhouette for 3D reconstruction.",
            "negative_prompt": "blurry, cropped, cast shadows, busy background, multiple objects, steam, liquid, watermark",
            "notes": "点击「DeepSeek 优化」可用你的 DeepSeek API 实时改写任意中文想法。",
        }
        store.save_node_state(jid, "n_prompt_1", p_st)

        # Node 02: Image
        img_dir = store.node_dir(jid, "n_img_1")
        ref_png = img_dir / "ceramic_mug_ref.png"
        generate_demo_reference_image("ceramic_mug", ref_png)
        store.save_node_state(jid, "n_img_1", {
            "kind": "image",
            "source": "demo",
            "image_file": ref_png.name,
            "image_url": store.file_url(jid, ref_png),
        })

        # Node 03: Tripo Mesh
        mesh_dir = store.node_dir(jid, "n_tripo_1")
        raw_glb = mesh_dir / "ceramic_mug.glb"
        info = generate_demo_glb("ceramic_mug", raw_glb)
        store.save_node_state(jid, "n_tripo_1", {
            "kind": "mesh",
            "provider": "demo_preset",
            "preset": "ceramic_mug",
            "label": info["label"],
            "mesh_file": raw_glb.name,
            "mesh_url": store.file_url(jid, raw_glb),
            "vertices": info["vertices"],
            "triangles": info["triangles"],
        })

        # Node 04: Blender 5.2 + CoACD
        bl_dir = store.node_dir(jid, "n_bl_1")
        bl_cfg = {
            "axis_mode": "keep",
            "target_height": 0.14,
            "snap_bottom": True,
            "decimate_ratio": 1.0,
            "use_coacd": True,
            "coacd_threshold": 0.08,
            "render_preview": True,
        }
        stats = process_mesh_stage(
            raw_glb, bl_dir, bl_cfg,
            log=lambda lvl, m: hub.log_sync(lvl, m, jid, "n_bl_1"),
        )
        col_urls = [
            {"name": f.name, "url": store.file_url(jid, f)}
            for f in sorted((bl_dir / "collisions").glob("*.stl"))
        ]
        bl_state = {
            "kind": "blender",
            "label": "Ceramic Mug",
            "config": bl_cfg,
            "stats": stats,
            "preview_glb_url": store.file_url(jid, bl_dir / "normalized.glb"),
            "blender_render_url": store.file_url(jid, bl_dir / "blender_render.png") if (bl_dir / "blender_render.png").exists() else None,
            "has_blend": (bl_dir / "asset.blend").exists(),
            "collisions": col_urls,
        }
        store.save_node_state(jid, "n_bl_1", bl_state)

        # Node 05: MuJoCo Scene (single object ready, ready to accept more objects!)
        mj_dir = store.node_dir(jid, "n_mj_1")
        _, manifest = build_multi_object_mjcf(
            "studio_scene",
            [{
                "source_node_id": "n_bl_1",
                "label": "Ceramic Mug",
                "blender_dir": bl_dir,
                "stats": stats,
                "pos": [0.0, 0.0, 0.26],
                "fixed": False,
                "mass": 0.35,
                "friction": 0.85,
            }],
            mj_dir,
            {"gravity": -9.81, "timestep": 0.002, "floor_friction": 0.85},
        )
        store.save_node_state(jid, "n_mj_1", {
            "kind": "mujoco",
            "model_xml_url": store.file_url(jid, mj_dir / "model.xml"),
            "manifest": manifest,
            "verify": {},
        })
        hub.log_sync("ok", "[Demo v2] Starter node chain ready! Click '+ Add Object Branch' to test multi-object stacking.", jid)

    await asyncio.to_thread(_init_demo)
    return store.get_project_snapshot(jid)


@app.get("/api/jobs/{job_id}")
async def api_get_project(job_id: str):
    try:
        active_inbox_target["job_id"] = job_id
        return store.get_project_snapshot(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/jobs/{job_id}/graph")
async def api_save_graph(job_id: str, payload: dict[str, Any]):
    store.save_graph(job_id, payload)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/inbox-target/{node_id}")
async def api_set_inbox_target(job_id: str, node_id: str):
    active_inbox_target["job_id"] = job_id
    active_inbox_target["node_id"] = node_id
    return {"ok": True, "target": active_inbox_target}


# ---------- Node 01: Prompt Optimizer & Scene Decomposer ----------

@app.post("/api/jobs/{job_id}/nodes/{node_id}/prompt/optimize")
async def api_node_prompt_optimize(job_id: str, node_id: str, req: PromptOptimizeReq):
    hub.log_sync("info", f"[{node_id}] Calling LLM API to optimize prompt...", job_id, node_id)
    try:
        res = await optimize_prompt_with_llm(
            req.idea,
            req.multiview,
            req.style_hint,
            req.transparent_bg,
            model_override=req.model,
            log=lambda l, m: hub.log_sync(l, f"[{node_id}] {m}", job_id, node_id),
        )
    except Exception as exc:
        hub.log_sync("error", f"[{node_id}] {exc}", job_id, node_id)
        raise HTTPException(status_code=400, detail=str(exc))

    prev = store.load_node_state(job_id, node_id)
    st = {
        **prev,
        "kind": "prompt",
        "mode": "single",
        "idea": req.idea,
        "multiview": req.multiview,
        **res,
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Prompt optimized via {res['provider']} ({res.get('latency_ms', 0)}ms)", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/prompt/decompose")
async def api_node_prompt_decompose(job_id: str, node_id: str, req: PromptDecomposeReq):
    hub.log_sync(
        "info",
        f"[{node_id}] {'Offline Demo' if req.demo else 'LLM'} scene decomposition ({req.max_objects} objects)...",
        job_id,
        node_id,
    )
    try:
        res = await decompose_scene_with_llm(
            req.scene_idea,
            max_objects=req.max_objects,
            style_hint=req.style_hint,
            transparent_bg=req.transparent_bg,
            demo=req.demo,
            model_override=req.model,
            log=lambda l, m: hub.log_sync(l, f"[{node_id}] {m}", job_id, node_id),
        )
    except Exception as exc:
        hub.log_sync("error", f"[{node_id}] {exc}", job_id, node_id)
        raise HTTPException(status_code=400, detail=str(exc))

    prev = store.load_node_state(job_id, node_id)
    st = {
        **prev,
        "kind": "prompt",
        "mode": "scene",
        "idea": req.scene_idea,
        **res,
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Scene decomposed into {len(res.get('scene_items') or [])} objects.", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/prompt/save")
async def api_node_prompt_save(job_id: str, node_id: str, req: PromptSaveReq):
    st = store.load_node_state(job_id, node_id)
    st.update({
        "kind": "prompt",
        "mode": req.mode,
        "idea": req.idea,
        "positive_prompt": req.positive_prompt,
        "negative_prompt": req.negative_prompt,
        "multiview": req.multiview,
    })
    if req.scene_summary:
        st["scene_summary"] = req.scene_summary
    if req.scene_items is not None:
        st["scene_items"] = req.scene_items
    store.save_node_state(job_id, node_id, st)
    return st


# ---------- Node 02: Multi-Source Image Node (T2I + I2I + History) ----------

def _push_image_history(st: dict[str, Any], file_name: str, url: str, source: str, ts: str) -> list[dict[str, Any]]:
    hist = [h for h in (st.get("history") or []) if h.get("file") != file_name]
    hist.insert(0, {"file": file_name, "url": url, "source": source, "ts": ts})
    return hist[:8]


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/paste")
async def api_node_image_paste(job_id: str, node_id: str, req: ImagePasteReq):
    ndir = store.node_dir(job_id, node_id)
    b64 = req.data_url.split(",", 1)[1] if "," in req.data_url else req.data_url
    raw = base64.b64decode(b64)
    ts = datetime.now().strftime("%H%M%S")
    raw_path = ndir / f"banana_{ts}.png"
    raw_path.write_bytes(raw)

    final_path = raw_path
    if req.auto_crop:
        final_path = ndir / f"prepared_{ts}.png"
        await asyncio.to_thread(prepare_image_for_3d, raw_path, final_path)

    prev = store.load_node_state(job_id, node_id)
    url = store.file_url(job_id, final_path)
    st = {
        **prev,
        "kind": "image",
        "source": "banana_paste",
        "raw_file": raw_path.name,
        "image_file": final_path.name,
        "image_url": url,
        "raw_url": store.file_url(job_id, raw_path),
        "history": _push_image_history(prev, final_path.name, url, "banana_paste", ts),
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Saved pasted image ({final_path.name})", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/upload")
async def api_node_image_upload(job_id: str, node_id: str, file: UploadFile = File(...), auto_crop: bool = True):
    ndir = store.node_dir(job_id, node_id)
    ts = datetime.now().strftime("%H%M%S")
    raw_path = ndir / f"upload_{ts}_{Path(file.filename or 'img.png').name}"
    raw_path.write_bytes(await file.read())

    final_path = raw_path
    if auto_crop:
        final_path = ndir / f"prepared_{ts}.png"
        await asyncio.to_thread(prepare_image_for_3d, raw_path, final_path)

    prev = store.load_node_state(job_id, node_id)
    url = store.file_url(job_id, final_path)
    st = {
        **prev,
        "kind": "image",
        "source": "upload",
        "raw_file": raw_path.name,
        "image_file": final_path.name,
        "image_url": url,
        "raw_url": store.file_url(job_id, raw_path),
        "history": _push_image_history(prev, final_path.name, url, "upload", ts),
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Uploaded image ({raw_path.name})", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/ref-upload")
async def api_node_image_ref_upload(job_id: str, node_id: str, file: UploadFile = File(...)):
    ndir = store.node_dir(job_id, node_id)
    ts = datetime.now().strftime("%H%M%S")
    ref_path = ndir / f"ref_{ts}_{Path(file.filename or 'ref.png').name}"
    ref_path.write_bytes(await file.read())
    st = store.load_node_state(job_id, node_id)
    st.update({
        "kind": "image",
        "ref_image_file": ref_path.name,
        "ref_image_url": store.file_url(job_id, ref_path),
    })
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Uploaded I2I reference image ({ref_path.name})", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/ref-paste")
async def api_node_image_ref_paste(job_id: str, node_id: str, req: ImagePasteReq):
    ndir = store.node_dir(job_id, node_id)
    b64 = req.data_url.split(",", 1)[1] if "," in req.data_url else req.data_url
    ts = datetime.now().strftime("%H%M%S")
    ref_path = ndir / f"ref_{ts}.png"
    ref_path.write_bytes(base64.b64decode(b64))
    st = store.load_node_state(job_id, node_id)
    st.update({
        "kind": "image",
        "ref_image_file": ref_path.name,
        "ref_image_url": store.file_url(job_id, ref_path),
    })
    store.save_node_state(job_id, node_id, st)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/ref-clear")
async def api_node_image_ref_clear(job_id: str, node_id: str):
    st = store.load_node_state(job_id, node_id)
    st.pop("ref_image_file", None)
    st.pop("ref_image_url", None)
    store.save_node_state(job_id, node_id, st)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/select-history")
async def api_node_image_select_history(job_id: str, node_id: str, req: ImageHistorySelectReq):
    ndir = store.node_dir(job_id, node_id)
    target = ndir / Path(req.file).name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"历史图片不存在: {req.file}")
    st = store.load_node_state(job_id, node_id)
    st["image_file"] = target.name
    st["image_url"] = store.file_url(job_id, target)
    store.save_node_state(job_id, node_id, st)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/image/generate")
async def api_node_image_generate(job_id: str, node_id: str, req: ImageGenReq):
    if req.mode in ("local_diffusers", "comfyui"):
        await stop_all_gpu_streams("freeing RTX 4060 VRAM for local image generation")

    ndir = store.node_dir(job_id, node_id)
    prev = store.load_node_state(job_id, node_id)
    ref_path: Path | None = None
    if req.use_i2i:
        if req.source_ref_node_id:
            rst = store.load_node_state(job_id, req.source_ref_node_id)
            if rst.get("image_file"):
                cand = store.node_dir(job_id, req.source_ref_node_id) / rst["image_file"]
                if cand.exists():
                    ref_path = cand
        if ref_path is None and prev.get("ref_image_file"):
            cand = ndir / prev["ref_image_file"]
            if cand.exists():
                ref_path = cand
        if ref_path is None and prev.get("image_file"):
            cand = ndir / prev["image_file"]
            if cand.exists():
                ref_path = cand
        if ref_path is None:
            raise HTTPException(status_code=400, detail="图生图模式需要先上传参考图，或将上游图片节点连入 Ref Image 端口。")

    final_prompt = req.prompt.strip()
    if req.use_i2i and req.i2i_preset:
        preset_map = {p["id"]: p for p in I2I_PRESETS}
        p_info = preset_map.get(req.i2i_preset)
        if p_info:
            final_prompt = f"{final_prompt}. {p_info['suffix']}".strip(". ")

    ts = datetime.now().strftime("%H%M%S")
    raw_path = ndir / f"gen_{req.mode}_{ts}.png"
    log = lambda lvl, msg: hub.log_sync(lvl, msg, job_id, node_id)

    try:
        info = await generate_image_unified(
            req.mode,
            final_prompt,
            raw_path,
            negative_prompt=req.negative_prompt,
            ref_image_path=ref_path,
            strength=req.strength,
            model=req.model,
            endpoint_url=req.endpoint_url,
            steps=req.steps,
            size=req.size,
            demo_preset=req.demo_preset,
            log=log,
        )
    except Exception as exc:
        hub.log_sync("error", f"[{node_id}] {exc}", job_id, node_id)
        raise HTTPException(status_code=400, detail=str(exc))

    final_path = raw_path
    if req.auto_crop:
        final_path = ndir / f"prepared_{ts}.png"
        await asyncio.to_thread(prepare_image_for_3d, raw_path, final_path)

    url = store.file_url(job_id, final_path)
    st = {
        **prev,
        "kind": "image",
        "source": info.get("mode", req.mode),
        "meta": info,
        "raw_file": raw_path.name,
        "image_file": final_path.name,
        "image_url": url,
        "raw_url": store.file_url(job_id, raw_path),
        "history": _push_image_history(prev, final_path.name, url, info.get("mode", req.mode), ts),
    }
    store.save_node_state(job_id, node_id, st)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


# ---------- Node 03: Tripo 3D (Real v3 API / Resume / Demo Preset / Local Upload) ----------

@app.post("/api/jobs/{job_id}/nodes/{node_id}/tripo/run")
async def api_node_tripo_run(job_id: str, node_id: str, req: TripoRunReq):
    ndir = store.node_dir(job_id, node_id)

    if req.mode == "tripo_v3":
        if not req.source_image_node_id:
            raise HTTPException(status_code=400, detail="请先将上游 02 生图节点连接到此 Tripo 节点的 Image 端口。")
        img_st = store.load_node_state(job_id, req.source_image_node_id)
        img_file = img_st.get("image_file")
        if not img_file:
            raise HTTPException(status_code=400, detail=f"上游生图节点 '{req.source_image_node_id}' 还没有图片。")
        img_path = store.node_dir(job_id, req.source_image_node_id) / img_file
        ts = datetime.now().strftime("%H%M%S")
        out_glb = ndir / f"tripo_{ts}.glb"

        def on_prog(pct: int, msg: str) -> None:
            hub.log_sync("info", f"[{node_id}] {msg}", job_id, node_id)
            hub.send_sync({"type": "node_progress", "job_id": job_id, "node_id": node_id, "progress": pct, "message": msg})

        def on_tid(tid: str) -> None:
            cur = store.load_node_state(job_id, node_id)
            cur["pending_task_id"] = tid
            store.save_node_state(job_id, node_id, cur)

        try:
            res = await generate_glb_via_tripo_v3(
                img_path,
                out_glb,
                model_version=req.model_version,
                pbr=req.pbr,
                quad=req.quad,
                on_progress=on_prog,
                on_task_created=on_tid,
            )
        except Exception as exc:
            hub.log_sync("error", f"[{node_id}] {exc}", job_id, node_id)
            raise HTTPException(status_code=400, detail=str(exc))

        st = {
            "kind": "mesh",
            "provider": "tripo_v3",
            "label": f"Tripo ({res['task_id'][:8]})",
            "task_id": res["task_id"],
            "pending_task_id": None,
            "model": res["model"],
            "mesh_file": out_glb.name,
            "mesh_url": store.file_url(job_id, out_glb),
            "bytes": res["bytes"],
        }
        store.save_node_state(job_id, node_id, st)
        hub.log_sync("ok", f"[{node_id}] Tripo v3 finished -> {out_glb.name}", job_id, node_id)
        await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
        return st

    # Demo preset (0 credits, instant procedural non-convex mesh)
    ts = datetime.now().strftime("%H%M%S")
    out_glb = ndir / f"{req.preset}_{ts}.glb"
    info = await asyncio.to_thread(generate_demo_glb, req.preset, out_glb)
    st = {
        "kind": "mesh",
        "provider": "demo_preset",
        "preset": req.preset,
        "label": info["label"].split("(")[0].strip(),
        "mesh_file": out_glb.name,
        "mesh_url": store.file_url(job_id, out_glb),
        "vertices": info["vertices"],
        "triangles": info["triangles"],
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Generated demo mesh: {info['label']} ({info['triangles']} tris)", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/tripo/resume")
async def api_node_tripo_resume(job_id: str, node_id: str, req: TripoResumeReq):
    cur = store.load_node_state(job_id, node_id)
    tid = (req.task_id or cur.get("pending_task_id") or cur.get("task_id") or "").strip()
    if not tid:
        raise HTTPException(status_code=400, detail="没有可断点续拉的 Tripo task_id。")

    ndir = store.node_dir(job_id, node_id)
    ts = datetime.now().strftime("%H%M%S")
    out_glb = ndir / f"tripo_resume_{ts}.glb"

    def on_prog(pct: int, msg: str) -> None:
        hub.log_sync("info", f"[{node_id}] {msg}", job_id, node_id)
        hub.send_sync({"type": "node_progress", "job_id": job_id, "node_id": node_id, "progress": pct, "message": msg})

    try:
        res = await resume_tripo_v3_task(tid, out_glb, on_progress=on_prog)
    except Exception as exc:
        hub.log_sync("error", f"[{node_id}] Resume failed: {exc}", job_id, node_id)
        raise HTTPException(status_code=400, detail=str(exc))

    st = {
        "kind": "mesh",
        "provider": "tripo_v3",
        "label": f"Tripo ({tid[:8]})",
        "task_id": tid,
        "pending_task_id": None,
        "mesh_file": out_glb.name,
        "mesh_url": store.file_url(job_id, out_glb),
        "bytes": res["bytes"],
    }
    store.save_node_state(job_id, node_id, st)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


# ---------- DAG Engine Endpoints (Validate / Topological Run / Dynamic Fan-Out / Cancel) ----------

@app.post("/api/jobs/{job_id}/dag/validate")
async def api_dag_validate(job_id: str, req: DAGValidateReq):
    g_raw = req.graph or store.load_graph(job_id)
    if not g_raw:
        raise HTTPException(status_code=400, detail="当前项目尚未保存图结构。")
    try:
        dag = DAGGraph.from_dict(g_raw)
        levels = dag.topological_levels()
    except CycleDetectedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "levels": levels, "total_nodes": sum(len(lv) for lv in levels)}


@app.post("/api/jobs/{job_id}/dag/run")
async def api_dag_run(job_id: str, req: DAGRunReq):
    g_raw = req.graph or store.load_graph(job_id)
    if not g_raw:
        raise HTTPException(status_code=400, detail="当前项目尚未保存图结构。")
    if req.graph:
        store.save_graph(job_id, req.graph)
    try:
        return await dag_runner.run_graph(
            job_id,
            g_raw,
            target_node_id=req.target_node_id,
            force_rerun=req.force_rerun,
            allow_paid_tripo=req.allow_paid_tripo,
            barrier_policy=req.barrier_policy,
        )
    except CycleDetectedError as exc:
        hub.log_sync("error", f"[DAG] {exc}", job_id, None)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        hub.log_sync("error", f"[DAG] {exc}", job_id, None)
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/jobs/{job_id}/dag/fanout")
async def api_dag_fanout(job_id: str, req: DAGFanoutReq):
    try:
        return await dag_runner.run_scene_fanout(
            job_id,
            req.prompt_node_id,
            req.items,
            image_mode=req.image_mode,
            mesh_mode=req.mesh_mode,
            target_mujoco_node_id=req.target_mujoco_node_id,
            barrier_policy=req.barrier_policy,
            force_rerun=req.force_rerun,
        )
    except Exception as exc:
        hub.log_sync("error", f"[Fan-Out] {exc}", job_id, req.prompt_node_id)
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/jobs/{job_id}/dag/cancel")
async def api_dag_cancel(job_id: str):
    cancelled = dag_runner.cancel(job_id)
    if cancelled:
        hub.log_sync("warn", "[DAG] Cancellation signal sent.", job_id, None)
    return {"ok": True, "cancelled": cancelled}


@app.post("/api/jobs/{job_id}/nodes/{node_id}/tripo/upload")
async def api_node_tripo_upload(job_id: str, node_id: str, file: UploadFile = File(...)):
    ndir = store.node_dir(job_id, node_id)
    fname = Path(file.filename or "mesh.glb").name
    out = ndir / fname
    out.write_bytes(await file.read())
    st = {
        "kind": "mesh",
        "provider": "local_upload",
        "label": Path(fname).stem,
        "mesh_file": fname,
        "mesh_url": store.file_url(job_id, out),
        "bytes": out.stat().st_size,
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Uploaded local mesh: {fname} ({out.stat().st_size // 1024} KB)", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


# ---------- Node 04: Blender 5.2 + CoACD (Per-Node Isolated!) ----------

@app.post("/api/jobs/{job_id}/nodes/{node_id}/blender/process")
async def api_node_blender_process(job_id: str, node_id: str, req: BlenderProcessReq):
    if not req.source_mesh_node_id:
        raise HTTPException(status_code=400, detail="请先将上游 03 Tripo/Mesh 节点连入此 Blender 节点。")
    src_st = store.load_node_state(job_id, req.source_mesh_node_id)
    mesh_file = src_st.get("mesh_file")
    if not mesh_file:
        raise HTTPException(status_code=400, detail=f"上游节点 '{req.source_mesh_node_id}' 还没有输出网格文件。")
    input_mesh = store.node_dir(job_id, req.source_mesh_node_id) / mesh_file
    if not input_mesh.exists():
        raise HTTPException(status_code=404, detail=f"找不到输入网格: {input_mesh.name}")

    bl_dir = store.node_dir(job_id, node_id)
    cfg = req.model_dump(exclude={"source_mesh_node_id"})

    stats = await asyncio.to_thread(
        process_mesh_stage,
        input_mesh,
        bl_dir,
        cfg,
        lambda lvl, m: hub.log_sync(lvl, f"[{node_id}] {m}", job_id, node_id),
    )

    col_urls = [
        {"name": f.name, "url": store.file_url(job_id, f)}
        for f in sorted((bl_dir / "collisions").glob("*.stl"))
    ]
    st = {
        "kind": "blender",
        "label": src_st.get("label") or Path(mesh_file).stem,
        "source_mesh_node_id": req.source_mesh_node_id,
        "source_mesh_file": mesh_file,
        "config": cfg,
        "stats": stats,
        "preview_glb_url": store.file_url(job_id, bl_dir / "normalized.glb"),
        "blender_render_url": store.file_url(job_id, bl_dir / "blender_render.png") if (bl_dir / "blender_render.png").exists() else None,
        "has_blend": (bl_dir / "asset.blend").exists(),
        "collisions": col_urls,
    }
    store.save_node_state(job_id, node_id, st)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/blender/open-gui")
async def api_node_open_blender(job_id: str, node_id: str):
    blender_exe = detect_blender()
    if not blender_exe:
        raise HTTPException(status_code=400, detail="Blender not found.")
    blend_file = store.node_dir(job_id, node_id) / "asset.blend"
    if not blend_file.exists():
        raise HTTPException(status_code=400, detail="Run Blender Process on this node first.")
    subprocess.Popen([blender_exe, str(blend_file)])
    hub.log_sync("info", f"[{node_id}] Opened {blend_file.name} in local Blender 5.2.", job_id, node_id)
    return {"ok": True}


# ---------- Node 05: Multi-Object MuJoCo Scene (Per-Node Isolated!) ----------

@app.post("/api/jobs/{job_id}/nodes/{node_id}/mujoco/build")
async def api_node_mujoco_build(job_id: str, node_id: str, req: MujocoBuildReq):
    mj_dir = store.node_dir(job_id, node_id)
    specs = []
    for obj in req.objects:
        bl_st = store.load_node_state(job_id, obj.source_node_id)
        bl_dir = store.node_dir(job_id, obj.source_node_id)
        if not (bl_dir / "visual.obj").exists():
            raise HTTPException(status_code=400, detail=f"上游 Blender 节点 '{obj.source_node_id}' 尚未运行处理。")
        specs.append({
            "source_node_id": obj.source_node_id,
            "label": obj.label or bl_st.get("label") or obj.source_node_id,
            "blender_dir": bl_dir,
            "stats": bl_st.get("stats", {}),
            "pos": obj.pos,
            "fixed": obj.fixed,
            "mass": obj.mass,
            "friction": obj.friction,
        })

    model_path, manifest = await asyncio.to_thread(
        build_multi_object_mjcf,
        f"{job_id}_{node_id}",
        specs,
        mj_dir,
        {"gravity": req.gravity, "timestep": req.timestep, "floor_friction": req.floor_friction},
    )
    prev = store.load_node_state(job_id, node_id)
    st = {
        "kind": "mujoco",
        "model_xml_url": store.file_url(job_id, model_path),
        "manifest": manifest,
        "verify": prev.get("verify", {}),
        "win_offscreen_url": prev.get("win_offscreen_url"),
    }
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok", f"[{node_id}] Built multi-object scene.xml ({len(specs)} object(s))", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return st


@app.post("/api/jobs/{job_id}/nodes/{node_id}/mujoco/verify")
async def api_node_mujoco_verify(job_id: str, node_id: str, req: VerifyReq):
    mj_dir = store.node_dir(job_id, node_id)
    xml_path = mj_dir / "model.xml"
    if not xml_path.exists():
        raise HTTPException(status_code=400, detail="Scene model.xml not built yet.")

    if req.target == "win":
        worker = BACKEND_DIR / "workers" / "mujoco_win_worker.py"
        out_png = mj_dir / "win_offscreen.png"
        hub.log_sync("info", f"[{node_id}] Running Windows MuJoCo 4.2.0 scene verify...", job_id, node_id)
        cmd = [str(WIN_MUJOCO_PYTHON), str(worker), "--mode", "verify", "--xml", str(xml_path), "--out-png", str(out_png)]
    else:
        await stop_all_gpu_streams("freeing VRAM for WSL2 Warp verification")
        worker = BACKEND_DIR / "workers" / "mujoco_wsl_worker.py"
        hub.log_sync("info", f"[{node_id}] Running WSL2 Warp 4.2.0 GPU verify (nworld={req.nworld})...", job_id, node_id)
        cmd = [
            "wsl", "-d", DEFAULT_WSL_DISTRO, "--",
            DEFAULT_WSL_PYTHON, win_to_wsl_path(worker),
            "--mode", "verify", "--xml", win_to_wsl_path(xml_path), "--nworld", str(req.nworld),
        ]

    res = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=90)
    parsed = None
    for line in res.stdout.splitlines():
        try:
            obj = json.loads(line)
            if obj.get("type") == "verify_result":
                parsed = obj["result"]
        except Exception:
            pass
    if parsed is None:
        err = (res.stderr or res.stdout or "Verify failed")[-500:]
        hub.log_sync("error", f"[{node_id}] Verify failed: {err}", job_id, node_id)
        raise HTTPException(status_code=500, detail=err)

    st = store.load_node_state(job_id, node_id)
    st.setdefault("verify", {})[req.target] = parsed
    if req.target == "win" and (mj_dir / "win_offscreen.png").exists():
        st["win_offscreen_url"] = store.file_url(job_id, mj_dir / "win_offscreen.png")
    store.save_node_state(job_id, node_id, st)
    hub.log_sync("ok" if parsed.get("ok") else "error", f"[{node_id}] Verify {req.target}: OK={parsed.get('ok')}", job_id, node_id)
    await hub.broadcast({"type": "node_updated", "job_id": job_id, "node_id": node_id, "state": st})
    return {"result": parsed, "state": st}


@app.post("/api/jobs/{job_id}/nodes/{node_id}/mujoco/open-viewer")
async def api_node_open_viewer(job_id: str, node_id: str, target: str = "win"):
    xml_path = store.node_dir(job_id, node_id) / "model.xml"
    if not xml_path.exists():
        raise HTTPException(status_code=400, detail="Scene model.xml not built yet.")
    if target == "wsl":
        worker = win_to_wsl_path(BACKEND_DIR / "workers" / "mujoco_wsl_worker.py")
        subprocess.Popen(["wsl", "-d", DEFAULT_WSL_DISTRO, "--", DEFAULT_WSL_PYTHON, worker, "--mode", "viewer", "--xml", win_to_wsl_path(xml_path)])
    else:
        worker = BACKEND_DIR / "workers" / "mujoco_win_worker.py"
        subprocess.Popen([str(WIN_MUJOCO_PYTHON), str(worker), "--mode", "viewer", "--xml", str(xml_path)])
    hub.log_sync("info", f"[{node_id}] Launched native {target} MuJoCo viewer.", job_id, node_id)
    return {"ok": True}


# ---------- Official MuJoCo 4.2.0 Studio Launcher & Same-Origin Proxy ----------

@app.post("/api/jobs/{job_id}/nodes/{node_id}/mujoco/studio/start")
async def api_start_mujoco_studio(job_id: str, node_id: str, target: str = "win"):
    async with studio_start_lock:
        return await _start_mujoco_studio_locked(job_id, node_id, target)


async def _start_mujoco_studio_locked(job_id: str, node_id: str, target: str = "win"):
    xml_path = store.node_dir(job_id, node_id) / "model.xml"
    if not xml_path.exists():
        raise HTTPException(status_code=400, detail="Scene model.xml not built yet. Rebuild Scene first.")

    # Reuse if already running for the exact same node & target
    cur_proc = active_studio.get("proc")
    if (
        cur_proc is not None
        and cur_proc.poll() is None
        and active_studio.get("job_id") == job_id
        and active_studio.get("node_id") == node_id
        and active_studio.get("target") == target
    ):
        return {
            "ok": True,
            "iframe_url": f"/studio-frame?t={int(datetime.now().timestamp() * 1000)}",
            "direct_url": f"http://127.0.0.1:{STUDIO_PORT}/",
            "target": target,
        }

    stop_studio_process()
    worker = BACKEND_DIR / "workers" / "mujoco_studio_worker.py"

    if target == "wsl":
        cmd = [
            "wsl", "-d", DEFAULT_WSL_DISTRO, "--",
            DEFAULT_WSL_PYTHON, win_to_wsl_path(worker),
            "--xml", win_to_wsl_path(xml_path),
            "--port", str(STUDIO_PORT),
            "--public",
        ]
    else:
        cmd = [
            str(WIN_MUJOCO_PYTHON), str(worker),
            "--xml", str(xml_path),
            "--port", str(STUDIO_PORT),
        ]

    hub.log_sync("info", f"[{node_id}] Starting Official MuJoCo 4.2 Studio ({target}) on port {STUDIO_PORT}...", job_id, node_id)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    active_studio.update({"proc": proc, "job_id": job_id, "node_id": node_id, "target": target, "port": STUDIO_PORT})

    # Wait until mujoco-studio HTTP server responds (bypass system proxy for 127.0.0.1!)
    ready = False
    async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
        for _ in range(40):
            if proc.poll() is not None:
                err = proc.stderr.read()[-400:] if proc.stderr else "Process exited early"
                stop_studio_process()
                raise HTTPException(status_code=500, detail=f"MuJoCo Studio failed to start: {err}")
            try:
                r = await client.get(f"http://127.0.0.1:{STUDIO_PORT}/")
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            await asyncio.sleep(0.25)

    if not ready:
        stop_studio_process()
        raise HTTPException(status_code=504, detail="Timed out waiting for Official MuJoCo Studio web server.")

    hub.log_sync("ok", f"[{node_id}] Official MuJoCo 4.2 Studio ready ({target})!", job_id, node_id)
    return {
        "ok": True,
        "iframe_url": f"/studio-frame?t={int(datetime.now().timestamp() * 1000)}",
        "direct_url": f"http://127.0.0.1:{STUDIO_PORT}/",
        "target": target,
    }


@app.post("/api/mujoco/studio/stop")
async def api_stop_mujoco_studio():
    stop_studio_process()
    hub.log_sync("info", "[MuJoCo Studio] Stopped embedded studio process.")
    return {"ok": True}


async def _proxy_studio_http(upstream_path: str, request: Request) -> Response:
    proc = active_studio.get("proc")
    if proc is None or proc.poll() is not None:
        raise HTTPException(status_code=503, detail="Official MuJoCo Studio is not running.")
    qs = f"?{request.url.query}" if request.url.query else ""
    url = f"http://127.0.0.1:{STUDIO_PORT}{upstream_path}{qs}"
    client = get_studio_http_client()
    try:
        resp = await client.get(url)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"MuJoCo Studio upstream restarting: {exc}")
    ct = resp.headers.get("content-type", "application/octet-stream")
    headers = {}
    if "cache-control" in resp.headers:
        headers["Cache-Control"] = resp.headers["cache-control"]
    return Response(content=resp.content, status_code=resp.status_code, media_type=ct, headers=headers)


@app.get("/studio-frame")
async def proxy_studio_index(request: Request):
    return await _proxy_studio_http("/", request)


@app.get("/web_client.js")
async def proxy_studio_js(request: Request):
    return await _proxy_studio_http("/web_client.js", request)


@app.get("/web_client.wasm")
async def proxy_studio_wasm(request: Request):
    return await _proxy_studio_http("/web_client.wasm", request)


@app.get("/model")
async def proxy_studio_model(request: Request):
    return await _proxy_studio_http("/model", request)


@app.get("/assets/{rest:path}")
async def proxy_studio_assets(rest: str, request: Request):
    return await _proxy_studio_http(f"/assets/{rest}", request)


async def _proxy_studio_ws(websocket: WebSocket, upstream_path: str) -> None:
    await websocket.accept()
    proc = active_studio.get("proc")
    if proc is None or proc.poll() is not None:
        await websocket.close(code=1013)
        return
    qs = f"?{websocket.url.query}" if websocket.url.query else ""
    uri = f"ws://127.0.0.1:{STUDIO_PORT}{upstream_path}{qs}"
    try:
        async with websockets.connect(uri, max_size=64 * 1024 * 1024, proxy=None) as upstream:
            async def client_to_up() -> None:
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if msg.get("bytes") is not None:
                            await upstream.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await upstream.send(msg["text"])
                except WebSocketDisconnect:
                    pass

            async def up_to_client() -> None:
                try:
                    async for data in upstream:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(data)
                except Exception:
                    pass

            t1 = asyncio.create_task(client_to_up())
            t2 = asyncio.create_task(up_to_client())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                try:
                    t.result()
                except Exception:
                    pass
    except Exception:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.websocket("/ui")
async def ws_studio_ui(websocket: WebSocket):
    await _proxy_studio_ws(websocket, "/ui")


@app.websocket("/state")
async def ws_studio_state(websocket: WebSocket):
    await _proxy_studio_ws(websocket, "/state")


@app.websocket("/drop")
async def ws_studio_drop(websocket: WebSocket):
    await _proxy_studio_ws(websocket, "/drop")


# ---------- Mode #2: Native MuJoCo OpenGL Offscreen Live Stream WebSocket ----------

@app.websocket("/ws/native-sim/{job_id}/{node_id}")
async def ws_native_sim_node(websocket: WebSocket, job_id: str, node_id: str, width: int = 480, height: int = 320):
    await websocket.accept()
    xml_path = store.node_dir(job_id, node_id) / "model.xml"
    if not xml_path.exists():
        await websocket.send_text(json.dumps({"type": "error", "message": "model.xml not built yet."}))
        await websocket.close()
        return

    w = max(240, min(int(width), 800))
    h = max(160, min(int(height), 600))
    worker = BACKEND_DIR / "workers" / "mujoco_win_worker.py"
    cmd = [
        str(WIN_MUJOCO_PYTHON), str(worker),
        "--mode", "native_stream", "--xml", str(xml_path),
        "--width", str(w), "--height", str(h),
    ]
    hub.log_sync("info", f"[{node_id}] Starting Native MuJoCo OpenGL render stream ({w}x{h})...", job_id, node_id)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=4)

    def read_exact(stream, n: int) -> bytes | None:
        chunks = bytearray()
        while len(chunks) < n:
            part = stream.read(n - len(chunks))
            if not part:
                return None
            chunks.extend(part)
        return bytes(chunks)

    def binary_pump() -> None:
        assert proc.stdout is not None
        try:
            while True:
                magic = read_exact(proc.stdout, 4)
                if magic != b"MJFR":
                    break
                hdr = read_exact(proc.stdout, 4)
                if not hdr:
                    break
                (meta_len,) = struct.unpack("<I", hdr)
                meta_bytes = read_exact(proc.stdout, meta_len)
                if not meta_bytes:
                    break
                rhdr = read_exact(proc.stdout, 4)
                if not rhdr:
                    break
                (rgba_len,) = struct.unpack("<I", rhdr)
                rgba_bytes = read_exact(proc.stdout, rgba_len)
                if not rgba_bytes:
                    break

                # Pack as [4B u32 meta_len][meta JSON][RGBA]
                frame_blob = struct.pack("<I", meta_len) + meta_bytes + rgba_bytes

                def _put(item=frame_blob):
                    if out_q.full():
                        try:
                            out_q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    try:
                        out_q.put_nowait(item)
                    except asyncio.QueueFull:
                        pass

                loop.call_soon_threadsafe(_put)
        finally:
            loop.call_soon_threadsafe(out_q.put_nowait, None)

    threading.Thread(target=binary_pump, daemon=True).start()

    async def sender() -> None:
        while True:
            blob = await out_q.get()
            if blob is None:
                break
            await websocket.send_bytes(blob)

    async def receiver() -> None:
        try:
            while True:
                raw = await websocket.receive_text()
                if proc.stdin and proc.poll() is None:
                    try:
                        proc.stdin.write((raw.strip() + "\n").encode("utf-8"))
                        proc.stdin.flush()
                    except Exception:
                        break
        except WebSocketDisconnect:
            pass

    t1 = asyncio.create_task(sender())
    t2 = asyncio.create_task(receiver())
    try:
        done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            try:
                t.result()
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                proc.terminate()
        hub.log_sync("info", f"[{node_id}] Stopped Native MuJoCo OpenGL stream.", job_id, node_id)


# ---------- Node 06: Dual-Side Export ----------

@app.post("/api/jobs/{job_id}/nodes/{node_id}/export")
async def api_node_export(job_id: str, node_id: str, req: ExportReq):
    mj_dir = store.node_dir(job_id, req.source_mujoco_node_id)
    if not (mj_dir / "model.xml").exists():
        raise HTTPException(status_code=400, detail="Connected MuJoCo node has no built scene.xml yet.")

    bname = sanitize(req.bundle_name or f"{job_id}_{req.source_mujoco_node_id}")
    results = []
    if req.to_windows:
        r = await asyncio.to_thread(export_to_windows, bname, mj_dir, req.win_root)
        results.append(r)
        hub.log_sync("ok", f"[{node_id}] Exported Windows -> {r['path']}", job_id, node_id)
    if req.to_wsl:
        r = await asyncio.to_thread(export_to_wsl, bname, mj_dir, req.wsl_root, req.verify_wsl)
        results.append(r)
        hub.log_sync("ok" if r["ok"] else "error", f"[{node_id}] Exported WSL2 -> {r['path']} ({r.get('verify_detail', '')})", job_id, node_id)

    st = {"kind": "export", "results": results}
    store.save_node_state(job_id, node_id, st)
    return {"results": results}


@app.get("/api/jobs/{job_id}/nodes/{mujoco_node_id}/export/zip")
async def api_node_export_zip(job_id: str, mujoco_node_id: str):
    mj_dir = store.node_dir(job_id, mujoco_node_id)
    if not (mj_dir / "model.xml").exists():
        raise HTTPException(status_code=404, detail="model.xml not built yet.")
    zip_path = await asyncio.to_thread(build_zip_bundle, f"{job_id}_{mujoco_node_id}", mj_dir)
    return FileResponse(str(zip_path), filename=zip_path.name, media_type="application/zip")


# ---------- WebSockets ----------

@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    await websocket.accept()
    hub.clients.add(websocket)
    try:
        for item in hub.history[-40:]:
            await websocket.send_json(item)
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(websocket)


@app.websocket("/ws/sim/{job_id}/{node_id}")
async def ws_sim_node(websocket: WebSocket, job_id: str, node_id: str, engine: str = "win", nworld: int = 1):
    await websocket.accept()
    xml_path = store.node_dir(job_id, node_id) / "model.xml"
    if not xml_path.exists():
        await websocket.send_json({"type": "error", "message": "model.xml does not exist yet."})
        await websocket.close()
        return

    nworld = max(1, min(int(nworld), 64))
    stream_key = f"{job_id}:{node_id}"

    if engine == "wsl":
        # Guard RTX 4060 8GB VRAM: only 1 active CUDA Warp stream at a time
        await stop_all_gpu_streams(f"starting new WSL2 Warp stream on {node_id}")
        worker = win_to_wsl_path(BACKEND_DIR / "workers" / "mujoco_wsl_worker.py")
        cmd = [
            "wsl", "-d", DEFAULT_WSL_DISTRO, "--",
            DEFAULT_WSL_PYTHON, worker,
            "--mode", "stream", "--xml", win_to_wsl_path(xml_path), "--nworld", str(nworld),
        ]
        hub.log_sync("info", f"[{node_id}] Starting WSL2 Warp 4.2.0 (nworld={nworld})...", job_id, node_id)
    else:
        worker = BACKEND_DIR / "workers" / "mujoco_win_worker.py"
        cmd = [str(WIN_MUJOCO_PYTHON), str(worker), "--mode", "stream", "--xml", str(xml_path)]
        hub.log_sync("info", f"[{node_id}] Starting Windows MuJoCo 4.2.0 live stream...", job_id, node_id)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    if engine == "wsl":
        active_gpu_procs[stream_key] = (proc, websocket)

    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=32)

    def stdout_pump() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue

                def _put(item=msg):
                    if out_q.full():
                        try:
                            out_q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    try:
                        out_q.put_nowait(item)
                    except asyncio.QueueFull:
                        pass

                loop.call_soon_threadsafe(_put)
        finally:
            err_tail = ""
            if proc.stderr:
                try:
                    err_tail = proc.stderr.read()[-400:]
                except Exception:
                    pass
            if err_tail.strip():
                loop.call_soon_threadsafe(out_q.put_nowait, {"type": "error", "message": err_tail.strip()})
            loop.call_soon_threadsafe(out_q.put_nowait, None)

    threading.Thread(target=stdout_pump, daemon=True).start()

    async def sender() -> None:
        while True:
            msg = await out_q.get()
            if msg is None:
                break
            await websocket.send_json(msg)

    async def receiver() -> None:
        try:
            while True:
                raw = await websocket.receive_text()
                if proc.stdin and proc.poll() is None:
                    try:
                        proc.stdin.write(raw.strip() + "\n")
                        proc.stdin.flush()
                    except Exception:
                        break
        except WebSocketDisconnect:
            pass

    send_task = asyncio.create_task(sender())
    recv_task = asyncio.create_task(receiver())
    try:
        done, pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            try:
                t.result()
            except (WebSocketDisconnect, asyncio.CancelledError, Exception):
                pass
    except WebSocketDisconnect:
        pass
    finally:
        active_gpu_procs.pop(stream_key, None)
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write('{"cmd":"quit"}\n')
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    proc.kill()
        hub.log_sync("info", f"[{node_id}] Stopped sim stream ({engine}).", job_id, node_id)


# ---------- Static Files ----------
app.mount("/jobs-files", StaticFiles(directory=str(JOBS_DIR)), name="jobs-files")
app.mount("/vendor", StaticFiles(directory=str(FRONTEND_DIR / "vendor")), name="vendor")
app.mount("/styles", StaticFiles(directory=str(FRONTEND_DIR / "styles")), name="styles")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")


@app.get("/")
async def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
