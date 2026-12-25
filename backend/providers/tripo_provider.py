"""Hardened Tripo3D v3 API client & unified 3D adapter.

Features:
- Uses unified retry/backoff HTTP client so transient network blips during 60-120s polling never lose a job.
- Supports both single-image (`image-to-model`) and multi-view (`multiview-to-model`), plus H-series & P-series (clean low-poly) models and `quad` topology option.
- Persists `task_id` via `on_task_created(task_id)` immediately after submission and provides `resume_tripo_v3_task(...)` so paid tasks are NEVER lost on reload/interruption.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable

from ..secrets_store import load_secrets
from .http_client import download_bytes_with_retry, request_with_retry

ProgressFn = Callable[[int, str], None]
TaskCreatedFn = Callable[[str], None]


async def _upload_tripo_file(base: str, headers: dict[str, str], image_path: Path) -> str:
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    raw = image_path.read_bytes()
    resp, _ = await request_with_retry(
        "POST",
        f"{base}/files",
        headers=headers,
        files={"file": (image_path.name, raw, mime)},
        timeout=90.0,
        max_retries=2,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Tripo upload HTTP {resp.status_code}: {resp.text[:300]}")
    up_json = resp.json()
    file_token = (up_json.get("data") or {}).get("file_token") or up_json.get("file_token")
    if not file_token:
        raise RuntimeError(f"Tripo upload did not return file_token: {up_json}")
    return str(file_token)


async def resume_tripo_v3_task(
    task_id: str,
    out_glb: Path,
    *,
    model_label: str = "tripo_v3",
    on_progress: ProgressFn = lambda pct, msg: None,
) -> dict[str, Any]:
    """Poll an already-submitted Tripo3D v3 task_id until completion and download its PBR .glb."""
    secrets = load_secrets()
    api_key = str(secrets.get("tripo_api_key", "")).strip()
    base = str(secrets.get("tripo_base_url") or "https://openapi.tripo3d.ai/v3").rstrip("/")
    if not api_key:
        raise ValueError("未配置 Tripo3D API Key。请点击顶栏「⚙ API Keys」填入 Tripo Key。")

    headers = {"Authorization": f"Bearer {api_key}"}
    model_url = None
    preview_url = None

    for _ in range(210):
        await asyncio.sleep(2.0)
        st_resp, _ = await request_with_retry(
            "GET", f"{base}/tasks/{task_id}", headers=headers, timeout=30.0, max_retries=3
        )
        if st_resp.status_code >= 400:
            raise RuntimeError(f"Tripo poll HTTP {st_resp.status_code}: {st_resp.text[:250]}")
        d = st_resp.json().get("data") or st_resp.json()
        status = str(d.get("status", "")).lower()
        pct = int(d.get("progress", 20) or 20)
        on_progress(max(15, min(95, pct)), f"Tripo [{task_id[:8]}] {status} ({pct}%)")

        if status == "success":
            out = d.get("output") or {}
            model_url = out.get("pbr_model") or out.get("model_url") or out.get("model") or out.get("base_model")
            preview_url = out.get("rendered_image_url") or out.get("rendered_image")
            break
        if status in ("failed", "cancelled", "banned", "expired"):
            raise RuntimeError(f"Tripo task {task_id} ended with status={status}: {d}")

    if not model_url:
        raise RuntimeError(f"Tripo task {task_id} timed out or returned no model_url (可通过 task_id={task_id} 续拉)。")

    on_progress(96, "Downloading PBR .glb from Tripo CDN...")
    glb_bytes, dl_ms = await download_bytes_with_retry(model_url, timeout=150.0, max_retries=3)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(glb_bytes)
    on_progress(100, f"Downloaded {out_glb.name} ({len(glb_bytes) // 1024} KB · {dl_ms}ms)")

    return {
        "provider": "tripo_v3",
        "task_id": task_id,
        "model": model_label,
        "file": str(out_glb),
        "bytes": out_glb.stat().st_size,
        "preview_url": preview_url,
    }


async def generate_glb_via_tripo_v3(
    image_path: Path,
    out_glb: Path,
    *,
    extra_views: list[Path] | None = None,
    model_version: str | None = None,
    pbr: bool = True,
    quad: bool = False,
    on_progress: ProgressFn = lambda pct, msg: None,
    on_task_created: TaskCreatedFn | None = None,
) -> dict[str, Any]:
    secrets = load_secrets()
    api_key = str(secrets.get("tripo_api_key", "")).strip()
    base = str(secrets.get("tripo_base_url") or "https://openapi.tripo3d.ai/v3").rstrip("/")
    model = (model_version or secrets.get("tripo_model") or "v3.1-20260211").strip()

    if not api_key:
        raise ValueError("未配置 Tripo3D API Key。请点击顶栏「⚙ API Keys」填入你的 Tripo Key（tsk_...）。")
    if not image_path.exists():
        raise FileNotFoundError(f"输入图片不存在: {image_path}")

    headers = {"Authorization": f"Bearer {api_key}"}

    # 1. Upload primary (and optional multi-view) image(s)
    on_progress(5, f"Uploading {image_path.name} to Tripo v3...")
    primary_token = await _upload_tripo_file(base, headers, image_path)

    valid_extras = [p for p in (extra_views or []) if p.exists()]
    if valid_extras:
        tokens = [primary_token]
        for vp in valid_extras[:3]:
            tokens.append(await _upload_tripo_file(base, headers, vp))
        endpoint = f"{base}/generation/multiview-to-model"
        body: dict[str, Any] = {
            "inputs": [{"file_token": tok} for tok in tokens],
            "model": model,
            "texture": True,
            "pbr": bool(pbr),
        }
    else:
        endpoint = f"{base}/generation/image-to-model"
        body = {
            "input": primary_token,
            "model": model,
            "texture": True,
            "pbr": bool(pbr),
        }
    if quad:
        body["quad"] = True

    # 2. Submit task (with graceful schema fallback if server expects {"file_token": ...} vs plain token string)
    on_progress(14, f"Submitting Tripo task (model={model})...")
    task_resp, _ = await request_with_retry(
        "POST",
        endpoint,
        headers={**headers, "Content-Type": "application/json"},
        json_body=body,
        timeout=60.0,
        max_retries=2,
    )
    if task_resp.status_code == 400 and not valid_extras and isinstance(body.get("input"), str):
        body["input"] = {"file_token": primary_token}
        task_resp, _ = await request_with_retry(
            "POST",
            endpoint,
            headers={**headers, "Content-Type": "application/json"},
            json_body=body,
            timeout=60.0,
            max_retries=2,
        )

    if task_resp.status_code >= 400:
        raise RuntimeError(f"Tripo submit HTTP {task_resp.status_code}: {task_resp.text[:300]}")

    task_json = task_resp.json()
    task_id = (task_json.get("data") or {}).get("task_id") or task_json.get("task_id")
    if not task_id:
        raise RuntimeError(f"Tripo submit did not return task_id: {task_json}")
    task_id = str(task_id)

    # Persist immediately so reload/disconnect never loses credits!
    if on_task_created:
        on_task_created(task_id)
    on_progress(18, f"Task submitted: {task_id[:10]}... Polling...")

    return await resume_tripo_v3_task(task_id, out_glb, model_label=model, on_progress=on_progress)
