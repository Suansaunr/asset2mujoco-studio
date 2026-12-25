"""Zero-waste API connectivity & credential testers for LLM, Cloud/Local Image, and Tripo3D."""
from __future__ import annotations

from typing import Any

from ..secrets_store import load_secrets, resolve_effective_image_key
from .http_client import request_with_retry


def _merge_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    sec = load_secrets()
    if not overrides:
        return sec
    for k, v in overrides.items():
        if v is None:
            continue
        if isinstance(v, str) and v.startswith("***"):
            continue
        sec[k] = v.strip() if isinstance(v, str) else v
    return sec


def validate_api_key_format(api_key: str, label: str = "API Key") -> str | None:
    k = (api_key or "").strip()
    if not k:
        return f"未填写 {label}"
    if k.startswith(("http://", "https://")) or "/" in k or " " in k:
        return f"检测到 {label} 中似乎粘贴了网址或非法字符（如 http://... 或 '/'），请粘贴以 sk- 开头的真实密钥。"
    return None


async def fetch_llm_models(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fetch live available models from the configured OpenAI-compatible /models endpoint."""
    sec = _merge_overrides(overrides)
    api_key = str(sec.get("llm_api_key", "")).strip()
    base_url = str(sec.get("llm_base_url", "")).strip().rstrip("/")
    bad = validate_api_key_format(api_key, "LLM API Key")
    if bad:
        return {"ok": False, "models": [], "message": bad}
    if not base_url:
        return {"ok": False, "models": [], "message": "未填写 Base URL"}

    try:
        resp, ms = await request_with_retry(
            "GET",
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15.0,
            max_retries=1,
        )
    except Exception as exc:
        return {"ok": False, "models": [], "message": f"拉取模型列表失败: {exc}"}

    if resp.status_code >= 400:
        return {"ok": False, "models": [], "message": f"HTTP {resp.status_code}: {resp.text[:180]}"}

    data = resp.json().get("data") or []
    ids = sorted({str(item.get("id", "")).strip() for item in data if isinstance(item, dict) and item.get("id")})
    return {
        "ok": True,
        "models": ids,
        "latency_ms": ms,
        "message": f"已拉取 {len(ids)} 个可用模型 ({ms}ms)",
    }


async def test_llm_connection(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    sec = _merge_overrides(overrides)
    api_key = str(sec.get("llm_api_key", "")).strip()
    base_url = str(sec.get("llm_base_url", "")).strip().rstrip("/")
    model = str(sec.get("llm_model", "")).strip() or "qwen-plus"

    bad = validate_api_key_format(api_key, "LLM API Key（请填入 DeepSeek / 百炼 Key）")
    if bad:
        return {"ok": False, "service": "llm", "message": bad}
    if not base_url:
        return {"ok": False, "service": "llm", "message": "未填写 Base URL"}

    try:
        resp, ms = await request_with_retry(
            "POST",
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json_body={
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "max_tokens": 5,
                "temperature": 0,
            },
            timeout=20.0,
            max_retries=1,
        )
    except Exception as exc:
        return {"ok": False, "service": "llm", "message": f"网络无法连接: {exc}"}

    if resp.status_code == 200:
        return {
            "ok": True,
            "service": "llm",
            "latency_ms": ms,
            "message": f"连接成功 ({model} · {ms}ms)",
        }
    return {
        "ok": False,
        "service": "llm",
        "latency_ms": ms,
        "message": f"HTTP {resp.status_code}: {resp.text[:180]}",
    }


async def test_image_connection(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Tests Cloud/Local Image API credentials & reachability WITHOUT burning image credits."""
    sec = _merge_overrides(overrides)
    provider = str(sec.get("img_provider", "dashscope_qwen")).strip()
    base_url = str(sec.get("img_base_url", "")).strip().rstrip("/")
    model = str(sec.get("img_model", "")).strip()
    api_key = resolve_effective_image_key(sec, provider)

    if provider == "dashscope_qwen":
        if not api_key:
            return {
                "ok": False,
                "service": "image",
                "message": "未填写百炼 API Key（或在上方 LLM 填入百炼 Key 并勾选复用）",
            }
        # Probe DashScope compatible /models endpoint (0 image credits burned!)
        try:
            resp, ms = await request_with_retry(
                "GET",
                "https://dashscope.aliyuncs.com/compatible-mode/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=15.0,
                max_retries=1,
            )
        except Exception as exc:
            return {"ok": False, "service": "image", "message": f"百炼网络连接失败: {exc}"}

        if resp.status_code == 200:
            reused = " (复用百炼 Key)" if not sec.get("img_api_key") else ""
            return {
                "ok": True,
                "service": "image",
                "latency_ms": ms,
                "message": f"百炼鉴权通过{reused} · {model or 'qwen-image-plus'} ({ms}ms，未扣生图费用)",
            }
        return {"ok": False, "service": "image", "latency_ms": ms, "message": f"百炼 HTTP {resp.status_code}: {resp.text[:180]}"}

    if provider == "volcengine_seedream":
        if not api_key:
            return {"ok": False, "service": "image", "message": "未填写火山方舟 ARK API Key"}
        probe_url = f"{base_url or 'https://ark.cn-beijing.volces.com/api/v3'}/models"
        try:
            resp, ms = await request_with_retry(
                "GET", probe_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=15.0, max_retries=1
            )
        except Exception as exc:
            return {"ok": False, "service": "image", "message": f"火山方舟连接失败: {exc}"}
        if resp.status_code < 400:
            return {"ok": True, "service": "image", "latency_ms": ms, "message": f"火山方舟连接成功 ({ms}ms，未扣生图费用)"}
        return {"ok": False, "service": "image", "latency_ms": ms, "message": f"HTTP {resp.status_code}: {resp.text[:180]}"}

    if provider == "gemini_banana":
        if not api_key:
            return {"ok": False, "service": "image", "message": "未填写 Google Gemini API Key"}
        root = base_url or "https://generativelanguage.googleapis.com/v1beta"
        mdl = model or "gemini-2.5-flash-image"
        try:
            resp, ms = await request_with_retry(
                "GET", f"{root}/models/{mdl}", params={"key": api_key}, timeout=15.0, max_retries=1
            )
        except Exception as exc:
            return {"ok": False, "service": "image", "message": f"Gemini 连接失败 (请检查代理): {exc}"}
        if resp.status_code == 200:
            return {"ok": True, "service": "image", "latency_ms": ms, "message": f"Gemini 模型可用 ({mdl} · {ms}ms)"}
        return {"ok": False, "service": "image", "latency_ms": ms, "message": f"HTTP {resp.status_code}: {resp.text[:180]}"}

    if provider == "comfyui":
        c_url = str(sec.get("local_comfy_url") or "http://127.0.0.1:8188").rstrip("/")
        try:
            resp, ms = await request_with_retry("GET", f"{c_url}/system_stats", timeout=8.0, max_retries=0)
        except Exception as exc:
            return {"ok": False, "service": "image", "message": f"无法连接本地 ComfyUI ({c_url}): {exc}"}
        if resp.status_code == 200:
            return {"ok": True, "service": "image", "latency_ms": ms, "message": f"本地 ComfyUI 在线 ({ms}ms)"}
        return {"ok": False, "service": "image", "latency_ms": ms, "message": f"HTTP {resp.status_code}"}

    # openai_compat
    if not base_url:
        return {"ok": False, "service": "image", "message": "未填写 OpenAI 兼容生图 Base URL"}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp, ms = await request_with_retry("GET", f"{base_url}/models", headers=headers, timeout=15.0, max_retries=1)
    except Exception as exc:
        return {"ok": False, "service": "image", "message": f"连接失败: {exc}"}
    if resp.status_code < 400:
        return {"ok": True, "service": "image", "latency_ms": ms, "message": f"接口连接正常 ({ms}ms)"}
    return {"ok": False, "service": "image", "latency_ms": ms, "message": f"HTTP {resp.status_code}: {resp.text[:180]}"}


async def test_tripo_connection(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    sec = _merge_overrides(overrides)
    api_key = str(sec.get("tripo_api_key", "")).strip()
    base_url = str(sec.get("tripo_base_url", "https://openapi.tripo3d.ai/v3")).strip().rstrip("/")

    if not api_key:
        return {"ok": False, "service": "tripo", "message": "未填写 Tripo3D API Key (tsk_...)"}

    headers = {"Authorization": f"Bearer {api_key}"}
    # Official Tripo v3 balance endpoint is GET /v3/account/balance (0 credits)
    resp = None
    ms = 0
    for bal_path in ("/account/balance", "/user/balance"):
        try:
            resp, ms = await request_with_retry("GET", f"{base_url}{bal_path}", headers=headers, timeout=15.0, max_retries=1)
        except Exception as exc:
            return {"ok": False, "service": "tripo", "message": f"无法连接 Tripo3D ({base_url}): {exc}"}
        if resp.status_code == 200 or resp.status_code in (401, 403):
            break

    if resp is not None and resp.status_code == 200:
        try:
            data = resp.json().get("data") or resp.json()
            bal = data.get("balance", data.get("credits"))
            frozen = data.get("frozen")
            extra = f" · 余额 {bal} credits" + (f" (冻结 {frozen})" if frozen else "") if bal is not None else ""
        except Exception:
            extra = ""
        return {"ok": True, "service": "tripo", "latency_ms": ms, "message": f"Tripo v3 连接成功{extra} ({ms}ms)"}

    if resp is not None and resp.status_code in (401, 403):
        hint = "（若在中国站 developers.tripo3d.com 申请的 Key，请将端点改为 https://openapi.tripo3d.com/v3）" if "tripo3d.ai" in base_url else ""
        return {"ok": False, "service": "tripo", "latency_ms": ms, "message": f"API Key 鉴权失败 (HTTP {resp.status_code}){hint}"}

    # Fallback: some regions expose balance at /v2/openapi/user/balance or return 404 on /user/balance
    try:
        r2, ms2 = await request_with_retry("GET", f"{base_url}/tasks/nonexistent_probe_id", headers=headers, timeout=15.0, max_retries=0)
        if r2.status_code in (401, 403):
            return {"ok": False, "service": "tripo", "latency_ms": ms2, "message": f"API Key 无效 (HTTP {r2.status_code})"}
        if r2.status_code in (400, 404):
            return {"ok": True, "service": "tripo", "latency_ms": ms2, "message": f"Tripo3D 端点可达且 Key 鉴权通过 ({ms2}ms)"}
    except Exception:
        pass

    return {"ok": False, "service": "tripo", "latency_ms": ms, "message": f"HTTP {resp.status_code}: {resp.text[:180]}"}
