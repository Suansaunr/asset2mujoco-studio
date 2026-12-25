"""Multi-Object MJCF builder compatible with MuJoCo 4.2.0 and mujoco-warp 4.2.0.
Supports 1..N independent objects plugged into a single MuJoCo Scene node, each with
its own visual mesh, extracted texture, CoACD collision hulls, position, fixed/free flag, mass & friction.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image


def _safe_prefix(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", text).strip("_").lower()
    return s[:28] or "obj"


def build_multi_object_mjcf(
    scene_name: str,
    object_specs: list[dict[str, Any]],
    mujoco_dir: Path,
    scene_cfg: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    if not object_specs:
        raise ValueError("No upstream Blender asset nodes connected to this MuJoCo node.")

    assets_dir = mujoco_dir / "assets"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    gravity = float(scene_cfg.get("gravity", -9.81))
    timestep = max(min(float(scene_cfg.get("timestep", 0.002)), 0.01), 0.0005)
    floor_friction = float(scene_cfg.get("floor_friction", 0.85))

    asset_xml_lines: list[str] = []
    body_xml_lines: list[str] = []
    manifest_bodies: list[dict[str, Any]] = []

    used_prefixes: set[str] = set()

    for idx, spec in enumerate(object_specs):
        src_node_id = str(spec["source_node_id"])
        label = str(spec.get("label") or src_node_id)
        blender_dir = Path(spec["blender_dir"])
        stats = spec.get("stats") or {}

        visual_src = blender_dir / "visual.obj"
        if not visual_src.exists():
            raise FileNotFoundError(f"Upstream Blender node '{src_node_id}' has not produced visual.obj yet.")

        base_prefix = _safe_prefix(src_node_id)
        prefix = base_prefix
        suffix = 2
        while prefix in used_prefixes:
            prefix = f"{base_prefix}_{suffix}"
            suffix += 1
        used_prefixes.add(prefix)

        body_name = f"obj_{prefix}"
        vis_fname = f"{prefix}_visual.obj"
        shutil.copy2(visual_src, assets_dir / vis_fname)
        asset_xml_lines.append(f'    <mesh name="{prefix}_visual" file="{vis_fname}"/>')

        albedo_src = blender_dir / "albedo.png"
        if albedo_src.exists():
            alb_fname = f"{prefix}_albedo.png"
            alb_dst = assets_dir / alb_fname
            try:
                with Image.open(albedo_src) as im:
                    im.convert("RGB").save(alb_dst, format="PNG")
            except Exception:
                shutil.copy2(albedo_src, alb_dst)
            asset_xml_lines.append(f'    <texture name="{prefix}_tex" type="2d" file="{alb_fname}"/>')
            asset_xml_lines.append(
                f'    <material name="{prefix}_mat" texture="{prefix}_tex" specular="0.35" shininess="0.4" reflectance="0.05"/>'
            )
            mat_attr = f'material="{prefix}_mat"'
        else:
            mat_attr = 'rgba="0.80 0.50 0.28 1"'

        col_src_dir = blender_dir / "collisions"
        col_files = sorted(col_src_dir.glob("*.stl")) if col_src_dir.exists() else []

        mass = max(float(spec.get("mass", 0.35)), 0.005)
        friction = max(float(spec.get("friction", 0.85)), 0.01)
        fixed = bool(spec.get("fixed", False))
        pos = spec.get("pos") or [idx * 0.22, 0.0, 0.0 if fixed else 0.25]
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

        size_xyz = stats.get("size_xyz", [0.12, 0.12, 0.14])
        sx, sy, sz = [max(float(v), 0.01) for v in size_xyz]
        ix = (1.0 / 12.0) * mass * (sy * sy + sz * sz)
        iy = (1.0 / 12.0) * mass * (sx * sx + sz * sz)
        iz = (1.0 / 12.0) * mass * (sx * sx + sy * sy)

        col_geom_lines: list[str] = []
        if col_files:
            for cidx, cf in enumerate(col_files):
                cf_name = f"{prefix}_col_{cidx:03d}.stl"
                shutil.copy2(cf, assets_dir / cf_name)
                mname = f"{prefix}_col_{cidx:03d}"
                asset_xml_lines.append(f'    <mesh name="{mname}" file="{cf_name}"/>')
                col_geom_lines.append(
                    f'      <geom name="{mname}_g" type="mesh" mesh="{mname}" '
                    f'group="0" contype="1" conaffinity="1" '
                    f'friction="{friction:.3f} 0.005 0.0001" rgba="0.91 0.49 0.05 0.22"/>'
                )
        else:
            col_geom_lines.append(
                f'      <geom name="{prefix}_col_000_g" type="mesh" mesh="{prefix}_visual" '
                f'group="0" contype="1" conaffinity="1" '
                f'friction="{friction:.3f} 0.005 0.0001" rgba="0.91 0.49 0.05 0.22"/>'
            )

        joint_line = "" if fixed else f'      <freejoint name="fj_{prefix}"/>\n'
        inertial_line = (
            ""
            if fixed
            else f'      <inertial pos="0 0 {sz * 0.5:.5f}" mass="{mass:.4f}" diaginertia="{ix:.6e} {iy:.6e} {iz:.6e}"/>\n'
        )
        col_geoms_str = "\n".join(col_geom_lines)

        body_xml_lines.append(
            f'    <body name="{body_name}" pos="{px:.4f} {py:.4f} {pz:.4f}">\n'
            f"{joint_line}"
            f"{inertial_line}"
            f'      <geom name="{prefix}_vis_g" type="mesh" mesh="{prefix}_visual" group="1" contype="0" conaffinity="0" {mat_attr}/>\n'
            f"{col_geoms_str}\n"
            f"    </body>"
        )

        manifest_bodies.append({
            "body_name": body_name,
            "source_node_id": src_node_id,
            "label": label,
            "fixed": fixed,
            "pos": [px, py, pz],
            "mass": mass,
            "friction": friction,
            "size_xyz": size_xyz,
            "collision_hulls": len(col_files),
        })

    safe_scene = _safe_prefix(scene_name)
    assets_block = "\n".join(asset_xml_lines)
    bodies_block = "\n\n".join(body_xml_lines)

    xml = f"""<mujoco model="{safe_scene}">
  <compiler angle="radian" meshdir="assets" texturedir="assets" autolimits="true"/>
  <option timestep="{timestep:.5f}" gravity="0 0 {gravity:.3f}" integrator="implicitfast" solver="Newton" iterations="35"/>

  <visual>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.32 0.32 0.32" specular="0.2 0.2 0.2"/>
    <rgba haze="0.18 0.18 0.18 1"/>
    <global offwidth="640" offheight="480"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.22 0.22 0.22" rgb2="0.27 0.27 0.27" width="256" height="256" mark="edge" markrgb="0.35 0.35 0.35"/>
    <material name="grid_mat" texture="grid_tex" texrepeat="12 12" texuniform="true" reflectance="0.06"/>
{assets_block}
  </asset>

  <worldbody>
    <light pos="1.0 -1.0 1.8" dir="-0.5 0.5 -1" diffuse="0.9 0.9 0.9" castshadow="true"/>
    <light pos="-1.0 1.0 1.4" dir="0.5 -0.5 -1" diffuse="0.45 0.5 0.55" castshadow="false"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="grid_mat" friction="{floor_friction:.3f} 0.005 0.0001"/>

{bodies_block}
  </worldbody>
</mujoco>
"""
    xml_bytes = xml.replace("\r\n", "\n").encode("utf-8")
    model_path = mujoco_dir / "model.xml"
    scene_path = mujoco_dir / "scene.xml"
    model_path.write_bytes(xml_bytes)
    scene_path.write_bytes(xml_bytes)

    manifest = {
        "scene_name": safe_scene,
        "gravity": gravity,
        "timestep": timestep,
        "bodies": manifest_bodies,
    }
    (mujoco_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return model_path, manifest
