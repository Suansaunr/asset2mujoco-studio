"""Real Tripo3D v3 API client (https://openapi.tripo3d.ai/v3).
1. POST /v3/files (multipart) -> file_token
2. POST /v3/generation/image-to-model -> task_id
3. GET  /v3/tasks/{task_id} -> poll until success, download PBR .glb
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable

import httpx

from ..secrets_store import load_secrets

ProgressFn = Callable[[int, str], None]


async def generate_glb_via_tripo_v3(
    image_path: Path,
    out_glb: Path,
    model_version: str | None = None,
    pbr: bool = True,
    on_progress: ProgressFn = lambda pct, msg: None,
) -> dict[str, Any]:
    secrets = load_secrets()
    api_key = secrets.get("tripo_api_key", "").strip()
    base = (secrets.get("tripo_base_url") or "https://openapi.tripo3d.ai/v3").rstrip("/")
    model = (model_version or secrets.get("tripo_model") or "v3.1-20260211").strip()

    if not api_key:
        raise ValueError("未配置 Tripo3D API Key。请先点击顶栏「⚙ API Keys」填入你的 Tripo Key（tsk_...）。")
    if not image_path.exists():
        raise FileNotFoundError(f"输入图片不存在: {image_path}")

    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. Upload image
        on_progress(5, f"Uploading {image_path.name} to Tripo v3...")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        with image_path.open("rb") as fh:
            up_resp = await client.post(
                f"{base}/files",
                headers=headers,
                files={"file": (image_path.name, fh, mime)},
            )
        if up_resp.status_code >= 400:
            raise RuntimeError(f"Tripo upload HTTP {up_resp.status_code}: {up_resp.text[:300]}")
        up_json = up_resp.json()
        file_token = (up_json.get("data") or {}).get("file_token")
        if not file_token:
            raise RuntimeError(f"Tripo upload did not return file_token: {up_json}")

        # 2. Submit image-to-model task
        on_progress(15, f"Submitting Tripo task (model={model})...")
        body: dict[str, Any] = {
            "input": {"file_token": file_token},
            "model": model,
            "pbr": bool(pbr),
        }
        task_resp = await client.post(
            f"{base}/generation/image-to-model",
            headers={**headers, "Content-Type": "application/json"},
            json=body,
        )
        if task_resp.status_code >= 400:
            raise RuntimeError(f"Tripo submit HTTP {task_resp.status_code}: {task_resp.text[:300]}")
        task_json = task_resp.json()
        task_id = (task_json.get("data") or {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"Tripo submit did not return task_id: {task_json}")

        # 3. Poll task status
        model_url = None
        preview_url = None
        for _ in range(180):
            await asyncio.sleep(2.0)
            st_resp = await client.get(f"{base}/tasks/{task_id}", headers=headers)
            if st_resp.status_code >= 400:
                raise RuntimeError(f"Tripo poll HTTP {st_resp.status_code}: {st_resp.text[:250]}")
            d = st_resp.json().get("data") or {}
            status = str(d.get("status", "")).lower()
            pct = int(d.get("progress", 20) or 20)
            on_progress(max(15, min(95, pct)), f"Tripo status={status} ({pct}%)")

            if status == "success":
                out = d.get("output") or {}
                model_url = out.get("model_url") or out.get("pbr_model") or out.get("model")
                preview_url = out.get("rendered_image_url")
                break
            elif status in ("failed", "cancelled", "banned", "expired"):
                raise RuntimeError(f"Tripo task {task_id} ended with status={status}: {d}")

        if not model_url:
            raise RuntimeError(f"Tripo task {task_id} timed out or returned no model_url.")

        # 4. Download GLB
        on_progress(96, "Downloading PBR .glb from Tripo CDN...")
        dl = await client.get(model_url, follow_redirects=True)
        dl.raise_for_status()
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        out_glb.write_bytes(dl.content)
        on_progress(100, f"Downloaded {out_glb.name} ({len(dl.content) // 1024} KB)")

    return {
        "provider": "tripo_v3",
        "task_id": task_id,
        "model": model,
        "file": str(out_glb),
        "bytes": out_glb.stat().st_size,
        "preview_url": preview_url,
    }
