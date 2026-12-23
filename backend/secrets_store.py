"""Local-only API keys & endpoint configuration stored in workspace/secrets.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import WORKSPACE_DIR

SECRETS_PATH = WORKSPACE_DIR / "secrets.json"

DEFAULTS: dict[str, Any] = {
    "llm_api_key": "",
    "llm_base_url": "https://api.deepseek.com/v1",
    "llm_model": "deepseek-chat",
    "tripo_api_key": "",
    "tripo_base_url": "https://openapi.tripo3d.ai/v3",
    "tripo_model": "v3.1-20260211",
    "local_diffusers_model": "stabilityai/sdxl-turbo",
    "local_comfy_url": "http://127.0.0.1:8188",
    "local_comfy_ckpt": "",
    "local_openai_img_url": "http://127.0.0.1:8000/v1",
    "local_openai_img_key": "",
    "local_openai_img_model": "flux-schnell",
}

SECRET_KEYS = {"llm_api_key", "tripo_api_key", "local_openai_img_key"}


def load_secrets() -> dict[str, Any]:
    data = dict(DEFAULTS)
    if SECRETS_PATH.exists():
        try:
            saved = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                data.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass
    return data


def save_secrets(updates: dict[str, Any]) -> dict[str, Any]:
    current = load_secrets()
    for k, v in updates.items():
        if k not in DEFAULTS:
            continue
        # If UI sends masked placeholder like "***abcd", keep existing secret
        if k in SECRET_KEYS and isinstance(v, str) and v.startswith("***"):
            continue
        current[k] = v.strip() if isinstance(v, str) else v
    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SECRETS_PATH.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    return get_masked_secrets()


def _mask(val: str) -> str:
    if not val:
        return ""
    if len(val) <= 6:
        return "***"
    return f"***{val[-4:]}"


def get_masked_secrets() -> dict[str, Any]:
    raw = load_secrets()
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in SECRET_KEYS:
            out[k] = _mask(str(v))
            out[f"{k}_set"] = bool(v)
        else:
            out[k] = v
    return out
