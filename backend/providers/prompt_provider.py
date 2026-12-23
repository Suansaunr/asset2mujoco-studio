"""Real DeepSeek / OpenAI-compatible LLM Prompt Optimizer for Image-to-3D & Physics assets."""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ..secrets_store import load_secrets

SYSTEM_PROMPT = """You are an expert 3D asset prompt engineer specializing in Image-to-3D reconstruction (Tripo3D) and rigid-body robotics simulation (MuJoCo).
Convert the user's rough idea (Chinese or English) into a clean, concrete, high-reconstruction-success English image prompt.

Rules for Image-to-3D success:
- Single isolated rigid object, centered, fully visible with generous margins (never cropped).
- Clean solid pure white or transparent studio background, zero background props, zero floor clutter.
- Soft, even diffuse studio lighting with minimal cast shadows and no harsh reflections that confuse depth estimation.
- Clear geometric silhouette, explicit material/texture descriptions (ceramic, anodized aluminum, matte plastic, wood grain).
- Avoid floating detached parts, smoke, water splashes, text watermarks, or motion blur.
- If multiview=true, specify a 4-view orthographic turnaround sheet (front, right side, back, top) with consistent scale and alignment.

Return STRICT JSON ONLY with keys:
{
  "positive_prompt": "...",
  "negative_prompt": "...",
  "suggested_height_m": 0.14,
  "notes": "brief 1-sentence Chinese tip about geometry/collision"
}"""


async def optimize_prompt_with_llm(
    idea: str,
    multiview: bool = False,
    style_hint: str = "realistic PBR product",
    transparent_bg: bool = True,
) -> dict[str, Any]:
    secrets = load_secrets()
    api_key = secrets.get("llm_api_key", "").strip()
    base_url = secrets.get("llm_base_url", "https://api.deepseek.com/v1").rstrip("/")
    model = secrets.get("llm_model", "deepseek-chat").strip() or "deepseek-chat"

    if not api_key:
        raise ValueError(
            "未配置 DeepSeek / LLM API Key。请先点击顶栏「⚙ API Keys」填入你的 DeepSeek Key。"
        )

    user_msg = (
        f"User idea: {idea}\n"
        f"Multiview 4-view turnaround sheet: {multiview}\n"
        f"Preferred style: {style_hint}\n"
        f"Background: {'pure transparent alpha PNG background' if transparent_bg else 'clean pure white studio background'}\n"
        "Respond with JSON only."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.4,
        "max_tokens": 500,
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM API HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()

    content = data["choices"][0]["message"]["content"].strip()
    # Extract JSON block if wrapped in markdown fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    raw_json = fence.group(1) if fence else content
    try:
        parsed = json.loads(raw_json)
    except Exception:
        parsed = {
            "positive_prompt": content,
            "negative_prompt": "blurry, cropped, cast shadows, busy background, multiple objects, watermark, text",
            "suggested_height_m": 0.14,
            "notes": "LLM 返回了纯文本提示词。",
        }

    return {
        "provider": f"{model} ({base_url})",
        "positive_prompt": str(parsed.get("positive_prompt", "")).strip(),
        "negative_prompt": str(
            parsed.get(
                "negative_prompt",
                "blurry, cropped, cast shadows, busy background, multiple objects, watermark, text",
            )
        ).strip(),
        "suggested_height_m": float(parsed.get("suggested_height_m", 0.14) or 0.14),
        "notes": str(parsed.get("notes", "")).strip(),
    }
