"""Unified Stage 03 processor: Headless Blender (bpy) -> trimesh fallback -> CoACD convex decomposition."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import trimesh

from ..config import BACKEND_DIR, detect_blender

LogFn = Callable[[str, str], None]


def _noop_log(level: str, msg: str) -> None:
    pass


def normalize_png_for_mujoco(png_path: Path, log: LogFn = _noop_log, max_dim: int = 2048) -> bool:
    """Guarantees an extracted texture is a genuine 8-bit PNG (MuJoCo lodepng rejects JPEG/WebP bytes named .png)."""
    if not png_path.exists() or png_path.stat().st_size == 0:
        return False
    try:
        with Image.open(png_path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            tmp = png_path.with_suffix(".tmp.png")
            im.save(tmp, format="PNG")
        tmp.replace(png_path)
        return True
    except Exception as exc:
        log("warn", f"Failed to normalize albedo PNG ({exc}); removing corrupt texture so MuJoCo still loads.")
        try:
            png_path.unlink()
        except Exception:
            pass
        return False


def _extract_texture_from_trimesh(mesh: trimesh.Trimesh, out_png: Path) -> bool:
    vis = getattr(mesh, "visual", None)
    if vis is None:
        return False
    mat = getattr(vis, "material", None)
    if mat is None:
        return False
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is not None:
        img.save(out_png)
        return True
    return False


def _run_trimesh_fallback(input_mesh: Path, out_dir: Path, cfg: dict, log: LogFn) -> dict:
    log("warn", "Using pure-Python trimesh fallback for mesh normalization.")
    loaded = trimesh.load(str(input_mesh), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded

    # Match Blender's glTF importer which automatically converts Y-up glTF -> Z-up
    if input_mesh.suffix.lower() in (".glb", ".gltf"):
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))

    axis_mode = cfg.get("axis_mode", "keep")
    if axis_mode == "yup_to_zup":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    elif axis_mode == "rot_x_neg90":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    elif axis_mode == "rot_z_90":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
    elif axis_mode == "rot_z_180":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))

    target_height = float(cfg.get("target_height", 0.14))
    bounds = mesh.bounds
    cur_h = max(float(bounds[1][2] - bounds[0][2]), 1e-6)
    if target_height > 0:
        mesh.apply_scale(target_height / cur_h)

    bounds = mesh.bounds
    cx = float((bounds[0][0] + bounds[1][0]) * 0.5)
    cy = float((bounds[0][1] + bounds[1][1]) * 0.5)
    dz = -float(bounds[0][2]) if cfg.get("snap_bottom", True) else -float((bounds[0][2] + bounds[1][2]) * 0.5)
    mesh.apply_translation([-cx, -cy, dz])

    albedo_path = out_dir / "albedo.png"
    has_texture = _extract_texture_from_trimesh(mesh, albedo_path)

    # Export Z-up OBJ for MuJoCo
    mesh.export(str(out_dir / "visual.obj"))

    # Export Y-up GLB for glTF standard / Three.js
    mesh_yup = mesh.copy()
    mesh_yup.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh_yup.export(str(out_dir / "normalized.glb"))

    bounds = mesh.bounds
    size_xyz = [round(float(bounds[1][i] - bounds[0][i]), 5) for i in range(3)]
    return {
        "processor": "trimesh_fallback",
        "blender_version": None,
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "size_xyz": size_xyz,
        "bounds_z": [round(float(bounds[0][2]), 5), round(float(bounds[1][2]), 5)],
        "has_texture": has_texture,
        "rendered_preview": False,
    }


def run_convex_decomposition(visual_obj: Path, collisions_dir: Path, use_coacd: bool, threshold: float, log: LogFn) -> list[dict]:
    if collisions_dir.exists():
        shutil.rmtree(collisions_dir)
    collisions_dir.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(str(visual_obj), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    parts_info: list[dict] = []

    if use_coacd:
        try:
            import coacd

            log("info", f"Running CoACD convex decomposition (threshold={threshold:.3f})...")
            coacd.set_log_level("error")
            cmesh = coacd.Mesh(mesh.vertices, mesh.faces)
            parts = coacd.run_coacd(
                cmesh,
                threshold=float(threshold),
                max_convex_hull=10,
                preprocess_mode="auto",
                preprocess_resolution=16,
                resolution=250,
                mcts_max_depth=2,
                mcts_nodes=8,
                mcts_iterations=20,
                decimate=True,
                max_ch_vertex=64,
            )
            for idx, (verts, faces) in enumerate(parts):
                sub = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                out_stl = collisions_dir / f"part_{idx:03d}.stl"
                sub.export(str(out_stl))
                parts_info.append({
                    "name": out_stl.name,
                    "vertices": int(len(sub.vertices)),
                    "triangles": int(len(sub.faces)),
                })
            log("ok", f"CoACD produced {len(parts_info)} convex collision hulls.")
            if parts_info:
                return parts_info
        except Exception as exc:
            log("warn", f"CoACD unavailable or failed ({exc}); falling back to convex hull.")

    # Fallback: single convex hull (zero extra graph deps required)
    hull = mesh.convex_hull
    out_stl = collisions_dir / "part_000.stl"
    hull.export(str(out_stl))
    parts_info.append({
        "name": out_stl.name,
        "vertices": int(len(hull.vertices)),
        "triangles": int(len(hull.faces)),
    })
    log("info", f"Generated {len(parts_info)} fallback convex hull(s).")
    return parts_info


def process_mesh_stage(input_mesh: Path, out_dir: Path, cfg: dict, log: LogFn = _noop_log) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    blender_exe = detect_blender()
    stats = None

    if blender_exe:
        script_path = BACKEND_DIR / "processors" / "blender_script.py"
        cfg_file = out_dir / "blender_args.json"
        payload = dict(cfg)
        payload["input_mesh"] = str(input_mesh)
        payload["out_dir"] = str(out_dir)
        cfg_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        log("info", f"Invoking Headless Blender: {Path(blender_exe).name} --background ...")
        cmd = [
            blender_exe,
            "--background",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            str(cfg_file),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            stats_path = out_dir / "blender_stats.json"
            if res.returncode == 0 and stats_path.exists():
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
                log(
                    "ok",
                    f"Blender {stats.get('blender_version')} processed mesh: "
                    f"{stats['triangles']} tris, size={stats['size_xyz']} m, "
                    f"texture={'yes' if stats['has_texture'] else 'no'}.",
                )
            else:
                tail = (res.stderr or res.stdout or "")[-400:]
                log("warn", f"Blender exited {res.returncode}: {tail.strip()}")
        except Exception as exc:
            log("warn", f"Blender subprocess error: {exc}")

    if stats is None:
        stats = _run_trimesh_fallback(input_mesh, out_dir, cfg, log)

    # Guarantee genuine 8-bit PNG signature (Tripo GLBs often embed JPEG/WebP textures!)
    albedo_path = out_dir / "albedo.png"
    if albedo_path.exists():
        stats["has_texture"] = normalize_png_for_mujoco(albedo_path, log)
    else:
        stats["has_texture"] = False

    visual_obj = out_dir / "visual.obj"
    collisions_dir = out_dir / "collisions"
    parts = run_convex_decomposition(
        visual_obj,
        collisions_dir,
        use_coacd=bool(cfg.get("use_coacd", True)),
        threshold=float(cfg.get("coacd_threshold", 0.06)),
        log=log,
    )
    stats["collision_hulls"] = len(parts)
    stats["collision_parts"] = parts
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
