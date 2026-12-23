"""Generate realistic non-convex demo 3D assets (.glb) & reference images for instant testing."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh
from PIL import Image, ImageDraw


def _apply_uv_texture(mesh: trimesh.Trimesh, tex_img: Image.Image) -> trimesh.Trimesh:
    verts = mesh.vertices
    angles = np.arctan2(verts[:, 1], verts[:, 0])
    u = (angles / (2 * np.pi)) + 0.5
    z_min, z_max = verts[:, 2].min(), verts[:, 2].max()
    v = (verts[:, 2] - z_min) / max(z_max - z_min, 1e-5)
    uv = np.column_stack([u, v])
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex_img,
        metallicFactor=0.05,
        roughnessFactor=0.35,
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def _make_ceramic_texture() -> Image.Image:
    w, h = 512, 512
    img = Image.new("RGB", (w, h), (222, 118, 52))
    draw = ImageDraw.Draw(img)
    # Subtle ceramic glaze bands
    for y in range(h):
        t = y / h
        r = int(218 - 30 * np.sin(t * np.pi * 2) - 25 * t)
        g = int(112 - 18 * np.sin(t * np.pi * 2) - 18 * t)
        b = int(58 + 20 * t)
        draw.line([(0, y), (w, y)], fill=(max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
    # Cream rim and lower band
    draw.rectangle([0, 0, w, 44], fill=(238, 229, 212))
    draw.rectangle([0, 390, w, 440], fill=(235, 225, 206))
    draw.rectangle([0, 440, w, 456], fill=(64, 72, 82))
    return img


def _make_metal_texture() -> Image.Image:
    w, h = 512, 512
    img = Image.new("RGB", (w, h), (112, 138, 170))
    draw = ImageDraw.Draw(img)
    for y in range(0, h, 4):
        shade = 104 + (y % 16)
        draw.line([(0, y), (w, y)], fill=(shade, shade + 24, shade + 52))
    # Industrial yellow hazard stripe
    for x in range(-h, w, 48):
        draw.polygon([(x, 380), (x + 24, 380), (x + 64, 440), (x + 40, 440)], fill=(232, 158, 24))
    return img


def build_ceramic_mug() -> tuple[trimesh.Trimesh, Image.Image]:
    """Hollow ceramic mug with side handle (genuinely concave — great CoACD test)."""
    # Build hollow wall using stacked annular ring profile revolved around Z
    n_seg = 40
    outer_r = 0.044
    inner_r = 0.036
    height = 0.105
    base_h = 0.011

    profile = np.array([
        [0.001, 0.0],
        [outer_r * 0.92, 0.0],
        [outer_r, 0.006],
        [outer_r, height - 0.004],
        [(outer_r + inner_r) * 0.5, height],
        [inner_r, height - 0.004],
        [inner_r, base_h],
        [0.001, base_h],
    ])

    body = trimesh.creation.revolve(profile, sections=n_seg)

    # C-shaped handle built from swept segments
    handle_parts = []
    arc_n = 16
    handle_r = 0.0065
    for i in range(arc_n):
        t0 = -np.pi * 0.48 + (np.pi * 0.96) * (i / arc_n)
        t1 = -np.pi * 0.48 + (np.pi * 0.96) * ((i + 1) / arc_n)
        p0 = np.array([outer_r + 0.024 * np.cos(t0), 0.0, height * 0.52 + 0.030 * np.sin(t0)])
        p1 = np.array([outer_r + 0.024 * np.cos(t1), 0.0, height * 0.52 + 0.030 * np.sin(t1)])
        seg = trimesh.creation.cylinder(radius=handle_r, segment=np.vstack([p0, p1]), sections=12)
        handle_parts.append(seg)

    # Connect handle tips cleanly into wall
    for z_tip in (height * 0.52 - 0.030, height * 0.52 + 0.030):
        stem = trimesh.creation.cylinder(
            radius=handle_r,
            segment=np.array([[outer_r - 0.004, 0.0, z_tip], [outer_r + 0.006, 0.0, z_tip]]),
            sections=12,
        )
        handle_parts.append(stem)

    mug = trimesh.util.concatenate([body, *handle_parts])
    tex = _make_ceramic_texture()
    mug = _apply_uv_texture(mug, tex)
    return mug, tex


def build_u_bracket() -> tuple[trimesh.Trimesh, Image.Image]:
    """Concave industrial U-bracket with flange ribs (classic non-convex robotics part)."""
    base = trimesh.creation.box(extents=[0.12, 0.07, 0.018])
    base.apply_translation([0.0, 0.0, 0.009])

    wall_l = trimesh.creation.box(extents=[0.018, 0.07, 0.092])
    wall_l.apply_translation([-0.051, 0.0, 0.018 + 0.046])

    wall_r = trimesh.creation.box(extents=[0.018, 0.07, 0.092])
    wall_r.apply_translation([0.051, 0.0, 0.018 + 0.046])

    lip_l = trimesh.creation.box(extents=[0.032, 0.07, 0.014])
    lip_l.apply_translation([-0.044, 0.0, 0.110])

    lip_r = trimesh.creation.box(extents=[0.032, 0.07, 0.014])
    lip_r.apply_translation([0.044, 0.0, 0.110])

    peg = trimesh.creation.cylinder(radius=0.011, height=0.032, sections=20)
    peg.apply_translation([0.0, 0.0, 0.018 + 0.016])

    bracket = trimesh.util.concatenate([base, wall_l, wall_r, lip_l, lip_r, peg])
    tex = _make_metal_texture()
    bracket = _apply_uv_texture(bracket, tex)
    return bracket, tex


def build_table_chair() -> tuple[trimesh.Trimesh, Image.Image]:
    """Miniature four-legged stool/table (concave underside, great drop/stability test)."""
    top = trimesh.creation.box(extents=[0.14, 0.14, 0.016])
    top.apply_translation([0.0, 0.0, 0.112])
    parts = [top]
    for sx in (-0.054, 0.054):
        for sy in (-0.054, 0.054):
            leg = trimesh.creation.box(extents=[0.016, 0.016, 0.104])
            leg.apply_translation([sx, sy, 0.052])
            parts.append(leg)
    # Crossbar
    bar = trimesh.creation.box(extents=[0.11, 0.012, 0.012])
    bar.apply_translation([0.0, 0.0, 0.04])
    parts.append(bar)
    stool = trimesh.util.concatenate(parts)

    # Warm wood texture
    w, h = 512, 512
    img = Image.new("RGB", (w, h), (168, 122, 74))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        grain = int(12 * np.sin(y * 0.14) + 6 * np.sin(y * 0.43))
        draw.line([(0, y), (w, y)], fill=(166 + grain, 118 + grain, 70 + grain // 2))
    stool = _apply_uv_texture(stool, img)
    return stool, img


PRESETS = {
    "ceramic_mug": ("Ceramic Mug (Concave)", build_ceramic_mug),
    "u_bracket": ("Industrial U-Bracket (Concave)", build_u_bracket),
    "mini_stool": ("4-Leg Mini Table (Stability)", build_table_chair),
}


def generate_demo_glb(preset: str, out_glb: Path) -> dict:
    if preset not in PRESETS:
        preset = "ceramic_mug"
    label, builder = PRESETS[preset]
    mesh, _ = builder()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    # Match real Tripo/glTF 2.0 standard (Y-up): convert our Z-up procedural mesh -> Y-up (-90 deg X)
    mesh_yup = mesh.copy()
    mesh_yup.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh_yup.export(str(out_glb))
    return {
        "preset": preset,
        "label": label,
        "file": str(out_glb),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
    }


def generate_demo_reference_image(preset: str, out_png: Path) -> Path:
    """Create a crisp studio preview card PNG as a stand-in reference image for Stage 01."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if preset == "u_bracket":
        # Stylized metallic U-bracket icon on transparent alpha
        draw.rounded_rectangle([110, 340, 402, 410], radius=10, fill=(116, 146, 180, 255), outline=(42, 54, 70, 255), width=5)
        draw.rounded_rectangle([110, 120, 175, 410], radius=10, fill=(130, 162, 198, 255), outline=(42, 54, 70, 255), width=5)
        draw.rounded_rectangle([337, 120, 402, 410], radius=10, fill=(98, 128, 162, 255), outline=(42, 54, 70, 255), width=5)
        draw.rectangle([135, 360, 377, 385], fill=(232, 158, 24, 255))
        draw.rounded_rectangle([232, 278, 280, 342], radius=6, fill=(156, 180, 206, 255), outline=(42, 54, 70, 255), width=4)
    elif preset == "mini_stool":
        draw.rounded_rectangle([96, 130, 416, 188], radius=12, fill=(182, 132, 82, 255), outline=(84, 56, 30, 255), width=5)
        draw.rectangle([126, 188, 168, 418], fill=(156, 110, 66, 255), outline=(84, 56, 30, 255), width=4)
        draw.rectangle([344, 188, 386, 418], fill=(142, 98, 58, 255), outline=(84, 56, 30, 255), width=4)
        draw.rectangle([168, 305, 344, 336], fill=(166, 118, 72, 255), outline=(84, 56, 30, 255), width=4)
    else:
        # Ceramic mug silhouette on transparent alpha
        draw.arc([318, 178, 428, 344], start=-90, end=90, fill=(214, 108, 48, 255), width=26)
        draw.rounded_rectangle([126, 130, 354, 412], radius=24, fill=(224, 118, 56, 255), outline=(92, 46, 24, 255), width=5)
        draw.ellipse([126, 108, 354, 166], fill=(238, 229, 212, 255), outline=(92, 46, 24, 255), width=5)
        draw.ellipse([148, 120, 332, 156], fill=(116, 78, 54, 255))
        draw.rectangle([131, 338, 349, 372], fill=(236, 226, 208, 255))

    img.save(out_png)
    return out_png
