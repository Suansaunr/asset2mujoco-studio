"""Headless Blender (bpy) asset normalizer, OBJ/texture extractor & studio renderer.

Invoked via:
  blender --background --factory-startup --python blender_script.py -- <args_json_path>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh(input_path: Path) -> list:
    ext = input_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(input_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(input_path))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(input_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(input_path))
    else:
        raise ValueError(f"Unsupported mesh extension: {ext}")

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects imported")
    return meshes


def join_and_clean(meshes: list):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "NormalizedAsset"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def world_bounds(obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [v.x for v in corners]
    ys = [v.y for v in corners]
    zs = [v.z for v in corners]
    return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))


def extract_base_color_texture(obj, out_png: Path) -> bool:
    """Prefer the image texture linked to Principled BSDF Base Color, falling back to any TEX_IMAGE."""
    ordered_images = []
    fallback_images = []
    for mat in obj.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nodes = mat.node_tree.nodes
        # 1. Follow Principled BSDF Base Color link first (avoids grabbing normal/roughness maps!)
        for node in nodes:
            if node.type == "BSDF_PRINCIPLED":
                bc = node.inputs.get("Base Color")
                if bc and bc.is_linked:
                    src = bc.links[0].from_node
                    if src.type == "TEX_IMAGE" and src.image is not None:
                        ordered_images.append(src.image)
        # 2. Fallback: any other TEX_IMAGE node
        for node in nodes:
            if node.type == "TEX_IMAGE" and node.image is not None and node.image not in ordered_images:
                fallback_images.append(node.image)

    for img in ordered_images + fallback_images:
        try:
            # save_render converts packed JPEG/WebP to genuine PNG according to scene.render.image_settings
            bpy.context.scene.render.image_settings.file_format = "PNG"
            img.save_render(str(out_png))
            if out_png.exists() and out_png.stat().st_size > 0:
                return True
        except Exception:
            try:
                img.filepath_raw = str(out_png)
                img.file_format = "PNG"
                img.save()
                if out_png.exists() and out_png.stat().st_size > 0:
                    return True
            except Exception:
                pass
    return False


def render_studio_preview(obj, out_png: Path) -> bool:
    try:
        scene = bpy.context.scene
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "TEXTURE"
        scene.display.shading.show_specular_highlight = True
        scene.display.shading.show_cavity = True

        scene.render.resolution_x = 640
        scene.render.resolution_y = 480
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(out_png)

        if scene.world is None:
            world = bpy.data.worlds.new("StudioWorld")
            scene.world = world
        scene.world.color = (0.19, 0.19, 0.19)

        (x0, x1), (y0, y1), (z0, z1) = world_bounds(obj)
        cx, cy, cz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
        diag = max(math.dist((x0, y0, z0), (x1, y1, z1)), 0.05)

        cam_data = bpy.data.cameras.new("PreviewCam")
        cam_data.lens = 50.0
        cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
        scene.collection.objects.link(cam_obj)

        cam_pos = Vector((cx + diag * 1.35, cy - diag * 1.45, cz + diag * 0.85))
        target = Vector((cx, cy, cz))
        cam_obj.location = cam_pos
        direction = target - cam_pos
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam_obj

        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        return out_png.exists()
    except Exception as exc:
        print(f"[blender_script] render preview failed: {exc}", file=sys.stderr)
        return False


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Missing -- <config.json>")
    cfg_path = Path(argv[argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    input_path = Path(cfg["input_mesh"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    meshes = import_mesh(input_path)
    obj = join_and_clean(meshes)

    # Apply requested axis rotation
    axis_mode = cfg.get("axis_mode", "keep")
    if axis_mode == "yup_to_zup":
        obj.rotation_euler.x += math.radians(90.0)
    elif axis_mode == "rot_x_neg90":
        obj.rotation_euler.x -= math.radians(90.0)
    elif axis_mode == "rot_z_90":
        obj.rotation_euler.z += math.radians(90.0)
    elif axis_mode == "rot_z_180":
        obj.rotation_euler.z += math.radians(180.0)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Scale proportionally to target height (Z extent)
    target_height = float(cfg.get("target_height", 0.14))
    (x0, x1), (y0, y1), (z0, z1) = world_bounds(obj)
    cur_h = max(z1 - z0, 1e-6)
    if target_height > 0:
        scale_factor = target_height / cur_h
        obj.scale = (scale_factor, scale_factor, scale_factor)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Center XY & snap bottom to z=0
    (x0, x1), (y0, y1), (z0, z1) = world_bounds(obj)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    dz = -z0 if cfg.get("snap_bottom", True) else -(z0 + z1) * 0.5
    obj.location = (-cx, -cy, dz)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    def _count_mesh(o) -> tuple[int, int]:
        dg = bpy.context.evaluated_depsgraph_get()
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        vc, tc = len(me.vertices), len(me.loop_triangles)
        eo.to_mesh_clear()
        return vc, tc

    raw_verts, raw_tris = _count_mesh(obj)

    # User decimate modifier + smart safety cap for million-poly AI sculpts (e.g. Tripo H3.5 2M tris -> <=35k tris)
    decimate_ratio = float(cfg.get("decimate_ratio", 1.0))
    max_visual_tris = int(cfg.get("max_visual_tris", 35000) or 35000)
    auto_decimated = False
    effective_ratio = decimate_ratio
    if raw_tris > max_visual_tris and raw_tris * decimate_ratio > max_visual_tris:
        effective_ratio = max(0.01, max_visual_tris / float(raw_tris))
        auto_decimated = True

    if 0.005 <= effective_ratio < 0.999:
        mod = obj.modifiers.new(name="StudioDecimate", type="DECIMATE")
        mod.ratio = effective_ratio
        bpy.ops.object.modifier_apply(modifier=mod.name)

    vert_count, tri_count = _count_mesh(obj)

    (x0, x1), (y0, y1), (z0, z1) = world_bounds(obj)
    size_xyz = [round(x1 - x0, 5), round(y1 - y0, 5), round(z1 - z0, 5)]

    # Export .blend for native Blender GUI inspection
    blend_path = out_dir / "asset.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Extract BaseColor texture before exporting OBJ
    albedo_path = out_dir / "albedo.png"
    has_texture = extract_base_color_texture(obj, albedo_path)

    # Export normalized GLB for web viewport (Blender exports glTF Y-up by default -> Three.js glTF loader)
    glb_path = out_dir / "normalized.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=False,
        export_yup=True,
    )

    # Export Z-up triangulated OBJ for MuJoCo (MuJoCo is Z-up!)
    obj_path = out_dir / "visual.obj"
    bpy.ops.wm.obj_export(
        filepath=str(obj_path),
        forward_axis="Y",
        up_axis="Z",
        export_triangulated_mesh=True,
        export_uv=True,
        export_normals=True,
        export_materials=False,
    )

    rendered = False
    if cfg.get("render_preview", True):
        rendered = render_studio_preview(obj, out_dir / "blender_render.png")

    result = {
        "processor": "blender_bpy",
        "blender_version": bpy.app.version_string,
        "raw_triangles": raw_tris,
        "auto_decimated": auto_decimated,
        "vertices": vert_count,
        "triangles": tri_count,
        "size_xyz": size_xyz,
        "bounds_z": [round(z0, 5), round(z1, 5)],
        "has_texture": has_texture,
        "rendered_preview": rendered,
    }
    (out_dir / "blender_stats.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("BLENDER_SCRIPT_OK")


if __name__ == "__main__":
    main()
