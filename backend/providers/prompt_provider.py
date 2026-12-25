"""LLM Prompt Optimizer & Multi-Object Scene Decomposer (DashScope Qwen / DeepSeek / OpenAI-compatible).

Uses unified HTTP retries + strict Pydantic output validation so downstream DAG stages
never crash on malformed LLM responses.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ..secrets_store import load_secrets
from .http_client import LogFn, request_with_retry


class PromptOptimizeOutput(BaseModel):
    positive_prompt: str = Field(..., min_length=1)
    negative_prompt: str = "blurry, cropped, cast shadows, busy background, multiple objects, watermark, text"
    suggested_height_m: float = 0.14
    suggested_mass_kg: float = 0.35
    notes: str = ""

    @field_validator("suggested_height_m", mode="before")
    @classmethod
    def _clamp_height(cls, v: Any) -> float:
        try:
            f = float(v)
        except Exception:
            return 0.14
        return round(max(0.03, min(2.0, f)), 3)

    @field_validator("suggested_mass_kg", mode="before")
    @classmethod
    def _clamp_mass(cls, v: Any) -> float:
        try:
            f = float(v)
        except Exception:
            return 0.35
        return round(max(0.02, min(50.0, f)), 3)


class SceneObjectPrompt(BaseModel):
    id: str = "obj_1"
    name: str = "Object"
    positive_prompt: str = Field(..., min_length=1)
    negative_prompt: str = "blurry, cropped, cast shadows, busy background, multiple objects, watermark, text"
    suggested_height_m: float = 0.14
    suggested_mass_kg: float = 0.35
    suggested_friction: float = 0.85
    fixed: bool = False
    placement_hint: str = "on_surface"  # base | on_surface | beside
    demo_preset: str = "ceramic_mug"  # ceramic_mug | mini_stool | u_bracket
    enabled: bool = True

    @field_validator("suggested_height_m", mode="before")
    @classmethod
    def _clamp_h(cls, v: Any) -> float:
        try:
            return round(max(0.03, min(2.0, float(v))), 3)
        except Exception:
            return 0.14

    @field_validator("suggested_mass_kg", mode="before")
    @classmethod
    def _clamp_m(cls, v: Any) -> float:
        try:
            return round(max(0.02, min(50.0, float(v))), 3)
        except Exception:
            return 0.35

    @field_validator("suggested_friction", mode="before")
    @classmethod
    def _clamp_f(cls, v: Any) -> float:
        try:
            return round(max(0.1, min(1.5, float(v))), 2)
        except Exception:
            return 0.85


class SceneDecomposeOutput(BaseModel):
    scene_summary: str = ""
    items: list[SceneObjectPrompt] = Field(default_factory=list)


SINGLE_SYSTEM_PROMPT = """You are an expert 3D asset prompt engineer specializing in Image-to-3D reconstruction (Tripo3D) and rigid-body robotics simulation (MuJoCo).
Convert the user's rough idea (Chinese or English) into a clean, concrete, high-reconstruction-success English image prompt.

Rules for Image-to-3D success:
- Single isolated rigid object, centered, fully visible with generous margins (never cropped).
- Clean solid pure white or transparent studio background, zero background props, zero floor clutter.
- Soft, even diffuse studio lighting with minimal cast shadows and no harsh reflections that confuse depth estimation.
- Clear geometric silhouette, explicit PBR material/texture descriptions (ceramic, anodized aluminum, matte plastic, oak wood).
- Avoid floating detached parts, smoke, water splashes, text watermarks, or motion blur.
- If multiview=true, specify a 4-view orthographic turnaround sheet (front, right side, back, top) with consistent scale and alignment.

Return STRICT JSON ONLY with keys:
{
  "positive_prompt": "...",
  "negative_prompt": "...",
  "suggested_height_m": 0.14,
  "suggested_mass_kg": 0.35,
  "notes": "brief 1-sentence Chinese tip about geometry/collision"
}"""


SCENE_SYSTEM_PROMPT = """You are a robotics simulation scene architect for MuJoCo & Image-to-3D pipelines.
Decompose the user's scene description into N distinct, rigid, standalone 3D objects that can be generated in parallel and assembled together onto a MuJoCo tabletop/workspace.

Rules:
- Each object MUST have a clean, isolated, single-object English product studio prompt suitable for Image-to-3D (centered, generous margin, pure white/transparent background, soft diffuse lighting, explicit PBR materials).
- Include physical metadata: realistic `suggested_height_m` (meters, e.g., table 0.14-0.75, mug 0.11, bracket 0.12), `suggested_mass_kg`, `suggested_friction` (0.4-1.0).
- If the scene includes a support surface / table / stand, mark it `fixed: true` and `placement_hint: "base"`; put smaller movable props as `fixed: false` and `placement_hint: "on_surface"` or `"beside"`.
- Assign `demo_preset` to the closest geometric archetype among: "mini_stool" (table/stand/shelf), "ceramic_mug" (cup/bottle/bowl/container), "u_bracket" (tool/clamp/mechanical part).

Return STRICT JSON ONLY:
{
  "scene_summary": "一句中文总结场景布局",
  "items": [
    {
      "id": "mini_table",
      "name": "实木小桌",
      "positive_prompt": "...",
      "negative_prompt": "blurry, cropped, cast shadows, busy background, multiple objects, watermark",
      "suggested_height_m": 0.16,
      "suggested_mass_kg": 1.2,
      "suggested_friction": 0.85,
      "fixed": true,
      "placement_hint": "base",
      "demo_preset": "mini_stool"
    }
  ]
}"""


def _extract_json_dict(content: str) -> dict[str, Any]:
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    raw = fence.group(1) if fence else text
    # Fallback: find outermost braces
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    return json.loads(raw)


async def _call_llm_json(
    system_prompt: str,
    user_msg: str,
    max_tokens: int = 900,
    temperature: float = 0.35,
    model_override: str | None = None,
    log: LogFn | None = None,
) -> tuple[dict[str, Any], str, int]:
    secrets = load_secrets()
    api_key = str(secrets.get("llm_api_key", "")).strip()
    base_url = str(secrets.get("llm_base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")).rstrip("/")
    model = (model_override or secrets.get("llm_model") or "qwen-plus").strip() or "qwen-plus"

    if not api_key:
        raise ValueError(
            "未配置 LLM API Key。请点击顶栏「⚙ API 配置」填入 DeepSeek 或阿里云百炼 Qwen 的 API Key。"
        )
    if api_key.startswith(("http://", "https://")) or "/" in api_key or " " in api_key:
        raise ValueError(
            "检测到 API Key 栏填入了网址或非法字符（如 http://127.0.0.1:8765/）。请打开「⚙ API 配置」重新粘贴以 sk- 开头的真实密钥。"
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

    resp, elapsed_ms = await request_with_retry(
        "POST",
        f"{base_url}/chat/completions",
        headers=headers,
        json_body=payload,
        timeout=55.0,
        max_retries=2,
        log=log,
    )

    # Graceful fallback if a custom endpoint rejects response_format
    if resp.status_code == 400 and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        resp, elapsed_ms = await request_with_retry(
            "POST",
            f"{base_url}/chat/completions",
            headers=headers,
            json_body=payload,
            timeout=55.0,
            max_retries=2,
            log=log,
        )

    if resp.status_code >= 400:
        raise RuntimeError(f"LLM API HTTP {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    content = data["choices"][0]["message"]["content"].strip()
    provider_label = f"{model} ({base_url.split('//')[-1].split('/')[0]})"
    try:
        parsed = _extract_json_dict(content)
    except Exception:
        parsed = {"_raw_text": content}
    return parsed, provider_label, elapsed_ms


async def optimize_prompt_with_llm(
    idea: str,
    multiview: bool = False,
    style_hint: str = "realistic PBR product",
    transparent_bg: bool = True,
    model_override: str | None = None,
    log: LogFn | None = None,
) -> dict[str, Any]:
    user_msg = (
        f"User idea: {idea}\n"
        f"Multiview 4-view turnaround sheet: {multiview}\n"
        f"Preferred style: {style_hint}\n"
        f"Background: {'pure transparent alpha PNG background' if transparent_bg else 'clean pure white studio background'}\n"
        "Respond with strict JSON only."
    )
    parsed, provider_label, elapsed_ms = await _call_llm_json(
        SINGLE_SYSTEM_PROMPT, user_msg, max_tokens=550, temperature=0.35, model_override=model_override, log=log
    )

    if "_raw_text" in parsed:
        validated = PromptOptimizeOutput(
            positive_prompt=parsed["_raw_text"],
            notes="LLM 返回了纯文本提示词（已自动回退解析）。",
        )
    else:
        validated = PromptOptimizeOutput.model_validate(parsed)

    return {
        "mode": "single",
        "provider": provider_label,
        "latency_ms": elapsed_ms,
        **validated.model_dump(),
    }


def build_demo_scene_decompose(scene_idea: str = "机械臂桌面抓取测试台", count: int = 3) -> dict[str, Any]:
    """0-cost offline structured scene breakdown for instant DAG Fan-out concurrency testing."""
    pool = [
        SceneObjectPrompt(
            id="mini_table",
            name="四脚实验小桌",
            positive_prompt="Clean 3/4 studio product photo of a sturdy compact four-legged matte oak mini workbench table, centered single isolated rigid object on pure white studio background, soft diffuse lighting, crisp silhouette for 3D reconstruction.",
            suggested_height_m=0.14,
            suggested_mass_kg=1.20,
            suggested_friction=0.85,
            fixed=True,
            placement_hint="base",
            demo_preset="mini_stool",
        ),
        SceneObjectPrompt(
            id="ceramic_mug",
            name="橙白陶瓷马克杯",
            positive_prompt="Clean 3/4 studio product photo of an orange-and-cream glazed ceramic coffee mug with a curved C-shaped handle, centered single isolated rigid object on pure white background, soft even studio lighting, no shadows.",
            suggested_height_m=0.11,
            suggested_mass_kg=0.32,
            suggested_friction=0.82,
            fixed=False,
            placement_hint="on_surface",
            demo_preset="ceramic_mug",
        ),
        SceneObjectPrompt(
            id="u_bracket",
            name="工业U型铝支架",
            positive_prompt="Clean 3/4 studio product photo of an anodized matte grey CNC aluminum U-shaped industrial mounting bracket with bevel edges, centered isolated rigid object on pure white studio background, even diffuse lighting.",
            suggested_height_m=0.10,
            suggested_mass_kg=0.45,
            suggested_friction=0.72,
            fixed=False,
            placement_hint="on_surface",
            demo_preset="u_bracket",
        ),
        SceneObjectPrompt(
            id="ceramic_cup_b",
            name="哑光收纳杯",
            positive_prompt="Clean 3/4 studio product photo of a matte sage-green stoneware cylindrical desk organizer cup with thick walls, centered isolated rigid object on pure white studio background, soft even diffuse light.",
            suggested_height_m=0.12,
            suggested_mass_kg=0.28,
            suggested_friction=0.85,
            fixed=False,
            placement_hint="beside",
            demo_preset="ceramic_mug",
        ),
        SceneObjectPrompt(
            id="clamp_part",
            name="黑色夹具底座",
            positive_prompt="Clean 3/4 studio product photo of a matte black anodized steel robotic fixture U-clamp block, centered isolated rigid object on pure white studio background, diffuse studio lighting, crisp geometry.",
            suggested_height_m=0.09,
            suggested_mass_kg=0.60,
            suggested_friction=0.78,
            fixed=False,
            placement_hint="beside",
            demo_preset="u_bracket",
        ),
    ]
    n = max(1, min(len(pool), int(count or 3)))
    items = [p.model_dump() for p in pool[:n]]
    return {
        "mode": "scene",
        "provider": "offline_demo (0 cost)",
        "latency_ms": 2,
        "scene_summary": f"离线示例拆解：{scene_idea or '桌面仿真场景'}（共 {n} 个独立刚体，可直接测试 DAG 并发展开与汇聚）",
        "scene_items": items,
        "positive_prompt": items[0]["positive_prompt"],
        "negative_prompt": items[0]["negative_prompt"],
        "notes": f"已拆解 {n} 个物体。点击「🚀 动态并发展开」可一键并行生成全部资产并汇入 05 · MuJoCo。",
    }


async def decompose_scene_with_llm(
    scene_idea: str,
    max_objects: int = 4,
    style_hint: str = "realistic PBR product",
    transparent_bg: bool = True,
    demo: bool = False,
    model_override: str | None = None,
    log: LogFn | None = None,
) -> dict[str, Any]:
    n = max(2, min(6, int(max_objects or 4)))
    if demo:
        return build_demo_scene_decompose(scene_idea, count=n)

    user_msg = (
        f"Scene idea: {scene_idea}\n"
        f"Number of independent objects to extract: {n}\n"
        f"Style: {style_hint}\n"
        f"Background: {'pure transparent PNG' if transparent_bg else 'pure white studio background'}\n"
        "Respond with strict JSON only."
    )
    parsed, provider_label, elapsed_ms = await _call_llm_json(
        SCENE_SYSTEM_PROMPT, user_msg, max_tokens=1600, temperature=0.35, model_override=model_override, log=log
    )

    if "_raw_text" in parsed or not parsed.get("items"):
        raise RuntimeError(f"LLM 未返回有效的场景 JSON 列表，请重试或检查模型支持 JSON 输出。原始输出: {str(parsed)[:220]}")

    raw_items = parsed.get("items") or []
    clean_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_items[:n], start=1):
        if not isinstance(raw, dict):
            continue
        item = SceneObjectPrompt.model_validate(raw)
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", item.id or f"obj_{idx}").strip("_").lower() or f"obj_{idx}"
        if slug in seen_ids:
            slug = f"{slug}_{idx}"
        seen_ids.add(slug)
        item.id = slug
        clean_items.append(item.model_dump())

    if not clean_items:
        raise RuntimeError("场景拆解结果为空，请补充更具体的场景描述。")

    summary = str(parsed.get("scene_summary") or f"已从「{scene_idea[:24]}」拆解 {len(clean_items)} 个独立物体")
    return {
        "mode": "scene",
        "provider": provider_label,
        "latency_ms": elapsed_ms,
        "scene_summary": summary,
        "scene_items": clean_items,
        "positive_prompt": clean_items[0]["positive_prompt"],
        "negative_prompt": clean_items[0]["negative_prompt"],
        "notes": f"{summary}（{elapsed_ms}ms）",
    }
