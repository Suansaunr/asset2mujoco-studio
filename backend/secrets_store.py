"""Local-only API keys & provider preset configuration.

Priority order for each secret:
  1. Web UI saved value in `workspace/secrets.json` (gitignored, hot-reloadable)
  2. Environment variable / `.env` fallback (e.g. DASHSCOPE_API_KEY, DEEPSEEK_API_KEY, TRIPO_API_KEY)
  3. Clean default value
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .config import WORKSPACE_DIR

SECRETS_PATH = WORKSPACE_DIR / "secrets.json"

# Single source of truth for UI provider presets (no small/niche relays)
PROVIDER_PRESETS: dict[str, Any] = {
    "llm": [
        {
            "id": "dashscope_qwen",
            "label": "阿里云百炼 Qwen (推荐 · 一把 Key 通吃)",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen-plus",
            "models": ["qwen-plus", "qwen-max", "qwen-turbo", "qwen-long", "qwen3-max"],
            "key_placeholder": "sk-... (百炼 DASHSCOPE_API_KEY)",
            "env_var": "DASHSCOPE_API_KEY",
        },
        {
            "id": "deepseek",
            "label": "DeepSeek 官方 API",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "models": ["deepseek-chat", "deepseek-reasoner"],
            "key_placeholder": "sk-... (DEEPSEEK_API_KEY)",
            "env_var": "DEEPSEEK_API_KEY",
        },
        {
            "id": "openai_compat",
            "label": "通用 OpenAI 兼容接口",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o-mini",
            "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
            "key_placeholder": "sk-...",
            "env_var": "OPENAI_API_KEY",
        },
    ],
    "image": [
        {
            "id": "dashscope_qwen",
            "label": "阿里云百炼 Qwen-Image (文生图 + 图生图)",
            "base_url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
            "model": "qwen-image-plus",
            "models": ["qwen-image-plus", "qwen-image-3.0", "qwen-image-3.0-pro", "qwen-image"],
            "i2i_model": "qwen-image-edit",
            "i2i_models": ["qwen-image-edit", "qwen-image-3.0", "qwen-image-3.0-pro"],
            "supports_i2i": True,
            "key_placeholder": "留空可自动复用百炼 LLM Key，或填 sk-...",
            "env_var": "DASHSCOPE_API_KEY",
        },
        {
            "id": "volcengine_seedream",
            "label": "火山方舟 · 豆包 Seedream (文生图 + 图生图)",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3",
            "model": "doubao-seedream-4-0-250828",
            "models": ["doubao-seedream-4-0-250828", "doubao-seedream-4-5-251128", "seedream-5-0", "seedream-5-5"],
            "i2i_model": "doubao-seedream-4-0-250828",
            "i2i_models": ["doubao-seedream-4-0-250828", "seedream-5-0", "seedream-5-5"],
            "supports_i2i": True,
            "key_placeholder": "ARK_API_KEY...",
            "env_var": "ARK_API_KEY",
        },
        {
            "id": "gemini_banana",
            "label": "Google Gemini / Nano Banana API (预留全自动)",
            "base_url": "https://generativelanguage.googleapis.com/v1beta",
            "model": "gemini-2.5-flash-image",
            "models": ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"],
            "i2i_model": "gemini-2.5-flash-image",
            "i2i_models": ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"],
            "supports_i2i": True,
            "key_placeholder": "AIza... (GEMINI_API_KEY)",
            "env_var": "GEMINI_API_KEY",
        },
        {
            "id": "openai_compat",
            "label": "通用 OpenAI 兼容生图 API (云端 / 本地)",
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "gpt-image-1",
            "models": ["gpt-image-1", "dall-e-3", "flux-schnell"],
            "i2i_model": "gpt-image-1",
            "i2i_models": ["gpt-image-1"],
            "supports_i2i": True,
            "key_placeholder": "sk-... (本地服务可留空)",
            "env_var": "IMAGE_API_KEY",
        },
    ],
    "tripo": [
        {
            "id": "tripo_global",
            "label": "Tripo3D v3 Global (openapi.tripo3d.ai)",
            "base_url": "https://openapi.tripo3d.ai/v3",
            "models": [
                {"id": "v3.1-20260211", "label": "H3.1 Standard (均衡推荐)"},
                {"id": "v3.5-20261108", "label": "H3.5 High-Detail (高细节)"},
                {"id": "P2-20260801", "label": "P2 Clean Low-Poly (仿真低模推荐)"},
            ],
        },
        {
            "id": "tripo_cn",
            "label": "Tripo3D 中国区开发者端点 (openapi.tripo3d.com)",
            "base_url": "https://openapi.tripo3d.com/v3",
            "models": [
                {"id": "v3.1-20260211", "label": "H3.1 Standard (均衡推荐)"},
                {"id": "v3.5-20261108", "label": "H3.5 High-Detail (高细节)"},
                {"id": "P2-20260801", "label": "P2 Clean Low-Poly (仿真低模推荐)"},
            ],
        },
    ],
}

DEFAULTS: dict[str, Any] = {
    # 1. LLM (Prompt Optimizer & Scene Decomposer)
    "llm_provider": "dashscope_qwen",
    "llm_api_key": "",
    "llm_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "llm_model": "qwen-plus",
    # 2. Cloud Image Generation (T2I + I2I)
    "img_provider": "dashscope_qwen",
    "img_api_key": "",
    "img_reuse_llm_key": True,
    "img_base_url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    "img_model": "qwen-image-plus",
    "img_i2i_model": "qwen-image-edit",
    # 3. Tripo3D v3 (Image -> 3D GLB)
    "tripo_api_key": "",
    "tripo_base_url": "https://openapi.tripo3d.ai/v3",
    "tripo_model": "v3.1-20260211",
    # 4. Local Image Fallbacks (RTX 4060 8GB VRAM-safe)
    "local_diffusers_model": "stabilityai/sdxl-turbo",
    "local_comfy_url": "http://127.0.0.1:8188",
    "local_comfy_ckpt": "",
    # Legacy alias kept for backward compatibility
    "local_openai_img_url": "http://127.0.0.1:8000/v1",
    "local_openai_img_key": "",
    "local_openai_img_model": "gpt-image-1",
}

SECRET_KEYS = {"llm_api_key", "img_api_key", "tripo_api_key", "local_openai_img_key"}


def _env_fallback_for_llm(provider: str, base_url: str) -> str:
    low_url = (base_url or "").lower()
    if provider == "dashscope_qwen" or "dashscope" in low_url:
        return os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if provider == "deepseek" or "deepseek" in low_url:
        return os.environ.get("DEEPSEEK_API_KEY", "").strip()
    return (
        os.environ.get("LLM_API_KEY", "").strip()
        or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        or os.environ.get("DASHSCOPE_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )


def _env_fallback_for_img(provider: str) -> str:
    if provider == "dashscope_qwen":
        return os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if provider == "volcengine_seedream":
        return os.environ.get("ARK_API_KEY", "").strip()
    if provider == "gemini_banana":
        return os.environ.get("GEMINI_API_KEY", "").strip()
    return os.environ.get("IMAGE_API_KEY", "").strip()


def load_secrets() -> dict[str, Any]:
    data = dict(DEFAULTS)
    if SECRETS_PATH.exists():
        try:
            saved = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                data.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass

    # Infer llm_provider gracefully for older secrets.json files
    if "llm_provider" not in data or not data["llm_provider"]:
        data["llm_provider"] = "deepseek" if "deepseek" in str(data.get("llm_base_url", "")).lower() else "dashscope_qwen"

    # Environment variable fallback when Web UI secret is empty
    if not data.get("llm_api_key"):
        data["llm_api_key"] = _env_fallback_for_llm(data.get("llm_provider", ""), data.get("llm_base_url", ""))
    if not data.get("img_api_key"):
        data["img_api_key"] = _env_fallback_for_img(data.get("img_provider", ""))
    if not data.get("tripo_api_key"):
        data["tripo_api_key"] = os.environ.get("TRIPO_API_KEY", "").strip()

    return data


def resolve_effective_image_key(secrets: dict[str, Any] | None = None, provider: str | None = None) -> str:
    """Resolve the active Cloud Image API key, supporting automatic DashScope LLM key reuse."""
    sec = secrets if secrets is not None else load_secrets()
    prov = (provider or sec.get("img_provider") or "dashscope_qwen").strip()
    direct = str(sec.get("img_api_key", "")).strip()
    if direct:
        return direct
    # Allow single-key DashScope experience (one DASHSCOPE_API_KEY for LLM + Qwen-Image)
    if prov == "dashscope_qwen" and sec.get("img_reuse_llm_key", True):
        llm_prov = str(sec.get("llm_provider", "")).lower()
        llm_url = str(sec.get("llm_base_url", "")).lower()
        if llm_prov == "dashscope_qwen" or "dashscope" in llm_url:
            llm_key = str(sec.get("llm_api_key", "")).strip()
            if llm_key:
                return llm_key
    if prov == "openai_compat":
        return str(sec.get("local_openai_img_key", "")).strip()
    return _env_fallback_for_img(prov)


def save_secrets(updates: dict[str, Any]) -> dict[str, Any]:
    # Read raw saved file first so we don't accidentally persist env vars unless explicitly entered
    current = dict(DEFAULTS)
    if SECRETS_PATH.exists():
        try:
            saved = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                current.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass

    for k, v in updates.items():
        if k not in DEFAULTS:
            continue
        # If UI sends masked placeholder like "***abcd", keep existing secret
        if k in SECRET_KEYS and isinstance(v, str) and v.startswith("***"):
            continue
        if isinstance(v, bool):
            current[k] = v
        elif isinstance(v, str):
            current[k] = v.strip()
        else:
            current[k] = v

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
    eff_img_key = resolve_effective_image_key(raw)
    out["img_effective_key_set"] = bool(eff_img_key)
    out["img_reusing_llm_key"] = bool(
        not raw.get("img_api_key")
        and eff_img_key
        and raw.get("img_provider") == "dashscope_qwen"
    )
    return out
