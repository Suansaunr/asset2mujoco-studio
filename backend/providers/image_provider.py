"""Multi-source Image Provider:
  - banana_manual: accepts pasted / uploaded / inbox images
  - local_diffusers: isolated subprocess running HuggingFace/local diffusers model (frees 8GB VRAM immediately on exit)
  - comfyui: calls local ComfyUI HTTP API (:8188) and requests /free after generation
  - openai_image: calls any local/remote OpenAI-compatible /images/generations endpoint
Also includes FREE local image prep (trim uniform margins + square center pad for Tripo3D).
"""
from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
from PIL import Image

from ..config import BACKEND_DIR
from ..secrets_store import load_secrets

LogFn = Callable[[str, str], None]


def prepare_image_for_3d(src_path: Path, dst_path: Path, pad_ratio: float = 0.10, target_size: int = 1024) -> Path:
    """Trims empty/uniform border and centers object cleanly on a square canvas (greatly improves Tripo3D)."""
    img = Image.open(src_path).convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]

    # If image has genuine alpha transparency, crop by alpha mask
    if alpha.min() < 245:
        mask = alpha > 16
    else:
        # Otherwise detect uniform corner background color
        corners = np.array([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]], dtype=np.float32)
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(arr[:, :, :3].astype(np.float32) - bg, axis=2)
        mask = dist > 20.0

    ys, xs = np.where(mask)
    if len(xs) > 10 and len(ys) > 10:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = img.crop((x0, y0, x1, y1))
    else:
        crop = img

    cw, ch = crop.size
    side = int(max(cw, ch) * (1.0 + pad_ratio * 2.0))
    bg_fill = (0, 0, 0, 0) if alpha.min() < 245 else (255, 255, 255, 255)
    canvas = Image.new("RGBA", (side, side), bg_fill)
    canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2), crop)

    if side > target_size:
        canvas = canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst_path)
    return dst_path


async def generate_via_local_diffusers(
    prompt: str,
    negative_prompt: str,
    out_png: Path,
    model_id: str | None = None,
    steps: int = 4,
    size: int = 768,
    log: LogFn = lambda l, m: None,
) -> dict[str, Any]:
    secrets = load_secrets()
    model_ref = (model_id or secrets.get("local_diffusers_model") or "stabilityai/sdxl-turbo").strip()
    worker = BACKEND_DIR / "workers" / "local_img_worker.py"
    log("info", f"[Local Diffusers] Launching isolated VRAM-safe subprocess ({model_ref}, {size}px, {steps} steps)...")

    cmd = [
        sys.executable,
        str(worker),
        "--model", model_ref,
        "--prompt", prompt,
        "--negative", negative_prompt,
        "--steps", str(steps),
        "--size", str(size),
        "--out", str(out_png),
    ]
    res = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not out_png.exists():
        err = (res.stderr or res.stdout or "Diffusers subprocess failed")[-500:]
        raise RuntimeError(f"Local Diffusers failed (install torch+diffusers if missing): {err}")

    log("ok", f"[Local Diffusers] Image saved & subprocess exited (8GB VRAM freed): {out_png.name}")
    return {"mode": "local_diffusers", "model": model_ref, "file": str(out_png)}


async def generate_via_comfyui(
    prompt: str,
    negative_prompt: str,
    out_png: Path,
    comfy_url: str | None = None,
    ckpt_name: str | None = None,
    steps: int = 12,
    size: int = 768,
    log: LogFn = lambda l, m: None,
) -> dict[str, Any]:
    secrets = load_secrets()
    base = (comfy_url or secrets.get("local_comfy_url") or "http://127.0.0.1:8188").rstrip("/")
    ckpt = (ckpt_name or secrets.get("local_comfy_ckpt") or "").strip()

    async with httpx.AsyncClient(timeout=180.0) as client:
        # Auto-discover first installed checkpoint if user left checkpoint blank
        if not ckpt:
            try:
                info = (await client.get(f"{base}/object_info/CheckpointLoaderSimple")).json()
                choices = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
                if choices:
                    ckpt = choices[0]
            except Exception as exc:
                raise RuntimeError(f"Cannot reach ComfyUI at {base}: {exc}")
        if not ckpt:
            raise RuntimeError("No checkpoint found in ComfyUI. Specify a checkpoint name in API Keys / Settings.")

        seed = int(time.time() * 1000) % 2147483647
        workflow = {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": 6.0,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "asset2mujoco", "images": ["8", 0]}},
        }

        log("info", f"[ComfyUI] Submitting workflow to {base} (ckpt={ckpt})...")
        r = await client.post(f"{base}/prompt", json={"prompt": workflow})
        r.raise_for_status()
        prompt_id = r.json()["prompt_id"]

        # Poll history
        img_info = None
        for _ in range(180):
            await asyncio.sleep(1.0)
            hist = (await client.get(f"{base}/history/{prompt_id}")).json()
            if prompt_id in hist:
                outputs = hist[prompt_id].get("outputs", {})
                for node_out in outputs.values():
                    imgs = node_out.get("images", [])
                    if imgs:
                        img_info = imgs[0]
                        break
                if img_info:
                    break

        if not img_info:
            raise RuntimeError("ComfyUI timed out waiting for output image.")

        view_resp = await client.get(
            f"{base}/view",
            params={
                "filename": img_info["filename"],
                "subfolder": img_info.get("subfolder", ""),
                "type": img_info.get("type", "output"),
            },
        )
        view_resp.raise_for_status()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(view_resp.content)

        # Free VRAM on RTX 4060 so WSL2 Warp never OOMs
        try:
            await client.post(f"{base}/free", json={"unload_models": True, "free_memory": True})
            log("info", "[ComfyUI] Requested /free to unload models & release VRAM.")
        except Exception:
            pass

    log("ok", f"[ComfyUI] Generated image saved: {out_png.name}")
    return {"mode": "comfyui", "ckpt": ckpt, "file": str(out_png)}


async def generate_via_openai_image_api(
    prompt: str,
    out_png: Path,
    base_url: str | None = None,
    model: str | None = None,
    size: int = 1024,
    log: LogFn = lambda l, m: None,
) -> dict[str, Any]:
    secrets = load_secrets()
    url = (base_url or secrets.get("local_openai_img_url") or "http://127.0.0.1:8000/v1").rstrip("/")
    key = secrets.get("local_openai_img_key", "")
    mdl = (model or secrets.get("local_openai_img_model") or "flux-schnell").strip()

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    log("info", f"[OpenAI Image API] POST {url}/images/generations (model={mdl})...")
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            f"{url}/images/generations",
            headers=headers,
            json={"model": mdl, "prompt": prompt, "n": 1, "size": f"{size}x{size}", "response_format": "b64_json"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Image API HTTP {resp.status_code}: {resp.text[:300]}")
        item = resp.json()["data"][0]
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            dl = await client.get(item["url"])
            dl.raise_for_status()
            raw = dl.content
        else:
            raise RuntimeError("Image API returned neither b64_json nor url.")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(raw)
    log("ok", f"[OpenAI Image API] Generated image saved: {out_png.name}")
    return {"mode": "openai_image", "model": mdl, "file": str(out_png)}
