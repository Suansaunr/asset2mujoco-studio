"""Unified Image Provider Adapter (Text-to-Image & Image-to-Image).

Business logic (DAG engine, UI, cache) calls ONLY `generate_image_unified(...)`.
Each vendor protocol is isolated in a small adapter function:
  - dashscope_qwen      : Alibaba Cloud DashScope `multimodal-generation` (T2I + I2I, supports LLM key reuse)
  - volcengine_seedream : Volcengine Ark Seedream `/images/generations` (T2I + I2I via base64 `image`)
  - gemini_banana       : Google Gemini native `generateContent` (T2I + I2I via `inlineData`)
  - openai_compat       : Standard OpenAI `/images/generations` & `/images/edits` (cloud or local)
  - comfyui             : Local ComfyUI HTTP API (:8188, proxy-free) T2I + I2I + `/free` VRAM release
  - local_diffusers     : Isolated subprocess T2I + I2I (exits immediately freeing 8GB VRAM)
  - demo_mock           : Zero-cost procedural preview image (for offline DAG concurrency tests)
"""
from __future__ import annotations

import asyncio
import base64
import mimetypes
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import BACKEND_DIR
from ..processors.demo_assets import generate_demo_reference_image
from ..secrets_store import load_secrets, resolve_effective_image_key
from .http_client import LogFn, download_bytes_with_retry, request_with_retry

I2I_PRESETS: list[dict[str, Any]] = [
    {
        "id": "studio_clean",
        "label": "实拍/杂乱图 → 白底影棚标准图",
        "strength": 0.55,
        "suffix": "Keep the exact object geometry and proportions from the reference image, remove all cluttered background and cast shadows, place the single isolated object centered on a pure clean white studio background with soft even diffuse lighting, crisp PBR details for 3D reconstruction.",
    },
    {
        "id": "sketch_to_pbr",
        "label": "草图/线稿 → PBR 写实实物图",
        "strength": 0.72,
        "suffix": "Transform this reference sketch into a photorealistic 3D-ready studio product photograph with realistic PBR materials, clean geometry, centered on a solid pure white background with even diffuse lighting.",
    },
    {
        "id": "orthographic_4view",
        "label": "单视角图 → 正交四视图 (前/侧/后/顶)",
        "strength": 0.65,
        "suffix": "Generate a clean 4-view orthographic turnaround sheet (front, right side, back, top views) of the exact same rigid object shown in the reference image, consistent scale and proportions, isolated on a pure white studio background.",
    },
]


def _encode_image_data_uri(img_path: Path) -> tuple[str, str, str]:
    """Returns (data_uri, mime_type, raw_base64)."""
    mime, _ = mimetypes.guess_type(img_path.name)
    mime = mime or "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}", mime, b64


def prepare_image_for_3d(src_path: Path, dst_path: Path, pad_ratio: float = 0.10, target_size: int = 1024) -> Path:
    """Trims empty/uniform border and centers object cleanly on a square canvas (greatly improves Tripo3D)."""
    img = Image.open(src_path).convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]

    if alpha.min() < 245:
        mask = alpha > 16
    else:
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


# ---------- Adapter 1: Alibaba Cloud DashScope Qwen-Image (T2I + I2I) ----------

async def _adapter_dashscope_qwen(
    prompt: str,
    negative_prompt: str,
    out_png: Path,
    ref_image_path: Path | None,
    size: int,
    model: str | None,
    endpoint_url: str | None,
    log: LogFn,
) -> dict[str, Any]:
    secrets = load_secrets()
    api_key = resolve_effective_image_key(secrets, "dashscope_qwen")
    if not api_key:
        raise ValueError("未配置阿里云百炼 API Key。请在「⚙ API Keys」填入百炼 Key（若已在 LLM 栏填写可自动复用）。")

    url = (
        endpoint_url
        or secrets.get("img_base_url")
        or "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
    ).strip()

    is_i2i = ref_image_path is not None and ref_image_path.exists()
    if model:
        mdl = model.strip()
    elif is_i2i:
        mdl = (secrets.get("img_i2i_model") or secrets.get("img_model") or "qwen-image-edit").strip()
    else:
        mdl = (secrets.get("img_model") or "qwen-image-plus").strip()

    content: list[dict[str, Any]] = []
    if is_i2i and ref_image_path is not None:
        data_uri, _, _ = _encode_image_data_uri(ref_image_path)
        content.append({"image": data_uri})
    content.append({"text": prompt})

    params: dict[str, Any] = {
        "watermark": False,
        "prompt_extend": False,
    }
    if negative_prompt:
        params["negative_prompt"] = negative_prompt
    # Note: qwen-image-edit inherits input image dimensions; pass size for T2I / non-edit models
    if "edit" not in mdl.lower():
        clamped = 1024 if size <= 1024 else 1328
        params["size"] = f"{clamped}*{clamped}"

    payload = {
        "model": mdl,
        "input": {"messages": [{"role": "user", "content": content}]},
        "parameters": params,
    }

    log("info", f"[DashScope Qwen] {'I2I' if is_i2i else 'T2I'} model={mdl}...")
    resp, ms = await request_with_retry(
        "POST",
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json_body=payload,
        timeout=150.0,
        max_retries=2,
        log=log,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"DashScope Qwen-Image HTTP {resp.status_code}: {resp.text[:320]}")

    body = resp.json()
    img_ref: str | None = None
    output = body.get("output") or {}
    choices = output.get("choices") or []
    if choices:
        parts = (choices[0].get("message") or {}).get("content") or []
        for part in parts:
            if isinstance(part, dict) and part.get("image"):
                img_ref = str(part["image"])
                break
    if not img_ref:
        results = output.get("results") or []
        if results and isinstance(results[0], dict):
            img_ref = results[0].get("url") or results[0].get("image")

    if not img_ref:
        raise RuntimeError(f"DashScope 未返回图片地址: {str(body)[:280]}")

    if img_ref.startswith("data:image/"):
        raw = base64.b64decode(img_ref.split(",", 1)[1])
    else:
        raw, _ = await download_bytes_with_retry(img_ref, timeout=90.0, max_retries=2, log=log)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(raw)
    log("ok", f"[DashScope Qwen] {'I2I' if is_i2i else 'T2I'} 完成 ({ms}ms) -> {out_png.name}")
    return {"mode": "dashscope_qwen", "task": "i2i" if is_i2i else "t2i", "model": mdl, "latency_ms": ms, "file": str(out_png)}


# ---------- Adapter 2: Volcengine Ark Seedream (T2I + I2I) ----------

async def _adapter_volcengine_seedream(
    prompt: str,
    out_png: Path,
    ref_image_path: Path | None,
    size: int,
    model: str | None,
    endpoint_url: str | None,
    log: LogFn,
) -> dict[str, Any]:
    secrets = load_secrets()
    api_key = resolve_effective_image_key(secrets, "volcengine_seedream")
    if not api_key:
        raise ValueError("未配置火山方舟 ARK API Key。请在「⚙ API Keys」选择火山方舟并填入 Key。")

    base = (endpoint_url or secrets.get("img_base_url") or "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    url = base if base.endswith("/images/generations") else f"{base}/images/generations"
    is_i2i = ref_image_path is not None and ref_image_path.exists()
    mdl = (model or (secrets.get("img_i2i_model") if is_i2i else secrets.get("img_model")) or "doubao-seedream-4-0-250828").strip()

    payload: dict[str, Any] = {
        "model": mdl,
        "prompt": prompt,
        "size": f"{max(1024, size)}x{max(1024, size)}",
        "response_format": "url",
        "watermark": False,
    }
    if is_i2i and ref_image_path is not None:
        data_uri, _, _ = _encode_image_data_uri(ref_image_path)
        payload["image"] = data_uri

    log("info", f"[Volcengine Seedream] {'I2I' if is_i2i else 'T2I'} model={mdl}...")
    resp, ms = await request_with_retry(
        "POST",
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json_body=payload,
        timeout=180.0,
        max_retries=2,
        log=log,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Volcengine Seedream HTTP {resp.status_code}: {resp.text[:320]}")

    item = (resp.json().get("data") or [{}])[0]
    if item.get("b64_json"):
        raw = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        raw, _ = await download_bytes_with_retry(item["url"], timeout=90.0, max_retries=2, log=log)
    else:
        raise RuntimeError(f"Seedream 返回异常: {resp.text[:260]}")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(raw)
    log("ok", f"[Volcengine Seedream] {'I2I' if is_i2i else 'T2I'} 完成 ({ms}ms) -> {out_png.name}")
    return {"mode": "volcengine_seedream", "task": "i2i" if is_i2i else "t2i", "model": mdl, "latency_ms": ms, "file": str(out_png)}


# ---------- Adapter 3: Google Gemini / Nano Banana Native API (T2I + I2I) ----------

async def _adapter_gemini_banana(
    prompt: str,
    out_png: Path,
    ref_image_path: Path | None,
    model: str | None,
    endpoint_url: str | None,
    log: LogFn,
) -> dict[str, Any]:
    secrets = load_secrets()
    api_key = resolve_effective_image_key(secrets, "gemini_banana")
    if not api_key:
        raise ValueError("未配置 Google Gemini API Key。如暂无官方 Key，可切回「Banana 3 手动粘贴」模式。")

    base = (endpoint_url or secrets.get("img_base_url") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    mdl = (model or secrets.get("img_model") or "gemini-2.5-flash-image").strip()
    is_i2i = ref_image_path is not None and ref_image_path.exists()

    parts: list[dict[str, Any]] = [{"text": prompt}]
    if is_i2i and ref_image_path is not None:
        _, mime, b64 = _encode_image_data_uri(ref_image_path)
        parts.append({"inlineData": {"mimeType": mime, "data": b64}})

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }

    log("info", f"[Gemini Banana API] {'I2I' if is_i2i else 'T2I'} model={mdl}...")
    resp, ms = await request_with_retry(
        "POST",
        f"{base}/models/{mdl}:generateContent",
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json_body=payload,
        timeout=150.0,
        max_retries=2,
        log=log,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini Image API HTTP {resp.status_code}: {resp.text[:320]}")

    raw_bytes: bytes | None = None
    for cand in resp.json().get("candidates") or []:
        for part in (cand.get("content") or {}).get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                raw_bytes = base64.b64decode(inline["data"])
                break
        if raw_bytes:
            break

    if not raw_bytes:
        raise RuntimeError("Gemini 返回中未包含图像数据，请确认所选模型支持图像输出。")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(raw_bytes)
    log("ok", f"[Gemini Banana API] 完成 ({ms}ms) -> {out_png.name}")
    return {"mode": "gemini_banana", "task": "i2i" if is_i2i else "t2i", "model": mdl, "latency_ms": ms, "file": str(out_png)}


# ---------- Adapter 4: Standard OpenAI-Compatible Image API (T2I + I2I) ----------

async def _adapter_openai_compat(
    prompt: str,
    out_png: Path,
    ref_image_path: Path | None,
    size: int,
    model: str | None,
    endpoint_url: str | None,
    log: LogFn,
) -> dict[str, Any]:
    secrets = load_secrets()
    base = (endpoint_url or secrets.get("img_base_url") or secrets.get("local_openai_img_url") or "http://127.0.0.1:8000/v1").rstrip("/")
    key = resolve_effective_image_key(secrets, "openai_compat")
    is_i2i = ref_image_path is not None and ref_image_path.exists()
    mdl = (model or secrets.get("img_model") or secrets.get("local_openai_img_model") or "gpt-image-1").strip()

    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    if is_i2i and ref_image_path is not None:
        log("info", f"[OpenAI Image API] I2I POST {base}/images/edits (model={mdl})...")
        with ref_image_path.open("rb") as fh:
            resp, ms = await request_with_retry(
                "POST",
                f"{base}/images/edits",
                headers=headers,
                data={"model": mdl, "prompt": prompt, "n": "1", "size": f"{size}x{size}"},
                files={"image": (ref_image_path.name, fh.read(), "image/png")},
                timeout=180.0,
                max_retries=2,
                log=log,
            )
    else:
        log("info", f"[OpenAI Image API] T2I POST {base}/images/generations (model={mdl})...")
        resp, ms = await request_with_retry(
            "POST",
            f"{base}/images/generations",
            headers={**headers, "Content-Type": "application/json"},
            json_body={"model": mdl, "prompt": prompt, "n": 1, "size": f"{size}x{size}", "response_format": "b64_json"},
            timeout=180.0,
            max_retries=2,
            log=log,
        )

    if resp.status_code >= 400:
        raise RuntimeError(f"OpenAI Image API HTTP {resp.status_code}: {resp.text[:300]}")

    body = resp.json()
    item = (body.get("data") or body.get("images") or [{}])[0]
    if item.get("b64_json"):
        raw = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        raw, _ = await download_bytes_with_retry(item["url"], timeout=90.0, max_retries=2, log=log)
    else:
        raise RuntimeError("OpenAI Image API 返回中既无 b64_json 也无 url。")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(raw)
    log("ok", f"[OpenAI Image API] 完成 ({ms}ms) -> {out_png.name}")
    return {"mode": "openai_compat", "task": "i2i" if is_i2i else "t2i", "model": mdl, "latency_ms": ms, "file": str(out_png)}


# ---------- Adapter 5: Local ComfyUI (:8188, Proxy-Free, T2I + I2I + /free) ----------

async def _adapter_comfyui(
    prompt: str,
    negative_prompt: str,
    out_png: Path,
    ref_image_path: Path | None,
    strength: float,
    comfy_url: str | None,
    ckpt_name: str | None,
    steps: int,
    size: int,
    log: LogFn,
) -> dict[str, Any]:
    secrets = load_secrets()
    base = (comfy_url or secrets.get("local_comfy_url") or "http://127.0.0.1:8188").rstrip("/")
    ckpt = (ckpt_name or secrets.get("local_comfy_ckpt") or "").strip()

    if not ckpt:
        r_info, _ = await request_with_retry("GET", f"{base}/object_info/CheckpointLoaderSimple", timeout=15.0, max_retries=1)
        if r_info.status_code >= 400:
            raise RuntimeError(f"Cannot reach ComfyUI at {base} (HTTP {r_info.status_code})")
        choices = r_info.json()["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        if not choices:
            raise RuntimeError("ComfyUI 未检测到已安装的 Checkpoint 模型。")
        ckpt = choices[0]

    is_i2i = ref_image_path is not None and ref_image_path.exists()
    seed = int(time.time() * 1000) % 2147483647

    if is_i2i and ref_image_path is not None:
        up_r, _ = await request_with_retry(
            "POST",
            f"{base}/upload/image",
            files={"image": (ref_image_path.name, ref_image_path.read_bytes(), "image/png")},
            data={"overwrite": "true"},
            timeout=30.0,
            max_retries=1,
        )
        if up_r.status_code >= 400:
            raise RuntimeError(f"ComfyUI /upload/image HTTP {up_r.status_code}: {up_r.text[:200]}")
        uploaded_name = up_r.json().get("name", ref_image_path.name)
        workflow = {
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "10": {"class_type": "LoadImage", "inputs": {"image": uploaded_name}},
            "11": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["4", 2]}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["4", 1]}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed, "steps": steps, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal",
                    "denoise": round(max(0.15, min(0.95, float(strength))), 2),
                    "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["11", 0],
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "asset2mujoco_i2i", "images": ["8", 0]}},
        }
    else:
        workflow = {
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["4", 1]}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed, "steps": steps, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal",
                    "denoise": 1.0,
                    "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0],
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "asset2mujoco", "images": ["8", 0]}},
        }

    log("info", f"[ComfyUI] Submitting {'I2I' if is_i2i else 'T2I'} workflow to {base} (ckpt={ckpt})...")
    r_sub, _ = await request_with_retry("POST", f"{base}/prompt", json_body={"prompt": workflow}, timeout=30.0, max_retries=1)
    if r_sub.status_code >= 400:
        raise RuntimeError(f"ComfyUI /prompt HTTP {r_sub.status_code}: {r_sub.text[:250]}")
    prompt_id = r_sub.json()["prompt_id"]

    img_info = None
    for _ in range(180):
        await asyncio.sleep(1.0)
        hr, _ = await request_with_retry("GET", f"{base}/history/{prompt_id}", timeout=15.0, max_retries=1)
        hist = hr.json()
        if prompt_id in hist:
            for node_out in hist[prompt_id].get("outputs", {}).values():
                imgs = node_out.get("images", [])
                if imgs:
                    img_info = imgs[0]
                    break
            if img_info:
                break

    if not img_info:
        raise RuntimeError("ComfyUI 等待出图超时。")

    vr, _ = await request_with_retry(
        "GET",
        f"{base}/view",
        params={"filename": img_info["filename"], "subfolder": img_info.get("subfolder", ""), "type": img_info.get("type", "output")},
        timeout=30.0,
        max_retries=2,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(vr.content)

    # Free VRAM on RTX 4060 so WSL2 Warp never OOMs
    try:
        await request_with_retry("POST", f"{base}/free", json_body={"unload_models": True, "free_memory": True}, timeout=10.0, max_retries=0)
        log("info", "[ComfyUI] Requested /free to unload models & release VRAM.")
    except Exception:
        pass

    log("ok", f"[ComfyUI] Generated image saved: {out_png.name}")
    return {"mode": "comfyui", "task": "i2i" if is_i2i else "t2i", "ckpt": ckpt, "file": str(out_png)}


# ---------- Adapter 6: Local Diffusers Isolated Subprocess (T2I + I2I) ----------

async def _adapter_local_diffusers(
    prompt: str,
    negative_prompt: str,
    out_png: Path,
    ref_image_path: Path | None,
    strength: float,
    model_id: str | None,
    steps: int,
    size: int,
    log: LogFn,
) -> dict[str, Any]:
    secrets = load_secrets()
    model_ref = (model_id or secrets.get("local_diffusers_model") or "stabilityai/sdxl-turbo").strip()
    worker = BACKEND_DIR / "workers" / "local_img_worker.py"
    is_i2i = ref_image_path is not None and ref_image_path.exists()
    log("info", f"[Local Diffusers] Launching VRAM-safe subprocess ({'I2I' if is_i2i else 'T2I'}, {model_ref}, {size}px)...")

    cmd = [
        sys.executable, str(worker),
        "--model", model_ref,
        "--prompt", prompt,
        "--negative", negative_prompt,
        "--steps", str(steps),
        "--size", str(size),
        "--out", str(out_png),
    ]
    if is_i2i and ref_image_path is not None:
        cmd.extend(["--ref-image", str(ref_image_path), "--strength", str(round(float(strength), 2))])

    res = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not out_png.exists():
        err = (res.stderr or res.stdout or "Diffusers subprocess failed")[-500:]
        raise RuntimeError(f"Local Diffusers failed (install torch+diffusers if missing): {err}")

    log("ok", f"[Local Diffusers] Done & subprocess exited (VRAM freed): {out_png.name}")
    return {"mode": "local_diffusers", "task": "i2i" if is_i2i else "t2i", "model": model_ref, "file": str(out_png)}


# ---------- Unified Adapter Entry Point ----------

async def generate_image_unified(
    mode: str,
    prompt: str,
    out_png: Path,
    *,
    negative_prompt: str = "",
    ref_image_path: Path | None = None,
    strength: float = 0.60,
    model: str | None = None,
    endpoint_url: str | None = None,
    steps: int = 8,
    size: int = 1024,
    demo_preset: str = "ceramic_mug",
    log: LogFn = lambda l, m: None,
) -> dict[str, Any]:
    """Single vendor-agnostic image generation interface used by both UI routes & DAG Engine."""
    m = (mode or "cloud_api").strip().lower()
    if m == "cloud_api":
        m = str(load_secrets().get("img_provider") or "dashscope_qwen").strip().lower()
    if m == "openai_image":
        m = "openai_compat"

    if m == "demo_mock":
        await asyncio.to_thread(generate_demo_reference_image, demo_preset, out_png)
        log("ok", f"[Demo Image] Generated zero-cost reference preview ({demo_preset})")
        return {"mode": "demo_mock", "task": "demo", "preset": demo_preset, "latency_ms": 5, "file": str(out_png)}
    if m == "dashscope_qwen":
        return await _adapter_dashscope_qwen(prompt, negative_prompt, out_png, ref_image_path, size, model, endpoint_url, log)
    if m == "volcengine_seedream":
        return await _adapter_volcengine_seedream(prompt, out_png, ref_image_path, size, model, endpoint_url, log)
    if m == "gemini_banana":
        return await _adapter_gemini_banana(prompt, out_png, ref_image_path, model, endpoint_url, log)
    if m == "openai_compat":
        return await _adapter_openai_compat(prompt, out_png, ref_image_path, size, model, endpoint_url, log)
    if m == "comfyui":
        return await _adapter_comfyui(prompt, negative_prompt, out_png, ref_image_path, strength, endpoint_url, model, steps, size, log)
    if m == "local_diffusers":
        return await _adapter_local_diffusers(prompt, negative_prompt, out_png, ref_image_path, strength, model, steps, size, log)

    raise ValueError(f"Unsupported image provider mode: {mode}")
