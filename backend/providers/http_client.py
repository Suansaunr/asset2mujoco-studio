"""Unified async HTTP client with smart proxy routing & exponential backoff retries.

Key design rules:
- Local endpoints (localhost / 127.0.0.1 / ::1) ALWAYS disable system proxy (`trust_env=False`)
  so local ComfyUI / OpenAI servers / Studio proxies never fail with 502/504 under VPN/system proxy.
- Cloud APIs honor system proxy (`trust_env=True`).
- Transient failures (HTTP 429, 500, 502, 503, 504, timeouts, network errors) retry with
  exponential backoff + jitter (respecting `Retry-After` on 429).
- Client/auth errors (400, 401, 402, 403, 404, 422) FAIL FAST immediately without retrying.
"""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

LogFn = Callable[[str, str], None]

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def is_local_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
        return host in LOCAL_HOSTS or host.endswith(".local")
    except Exception:
        return False


def make_async_client(url: str, timeout: float = 90.0) -> httpx.AsyncClient:
    """Create an httpx AsyncClient that bypasses system proxy for localhost targets."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=min(20.0, timeout)),
        trust_env=not is_local_url(url),
        follow_redirects=True,
    )


def _compute_backoff(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            sec = float(retry_after)
            if 0 < sec <= 30:
                return sec
        except ValueError:
            pass
    return min(16.0, (1.5 * (2 ** attempt)) + random.uniform(0.15, 0.55))


async def request_with_retry(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    files: Any = None,
    timeout: float = 90.0,
    max_retries: int = 3,
    log: LogFn | None = None,
) -> tuple[httpx.Response, int]:
    """Execute an HTTP request with retry/backoff on transient failures.

    Returns (response, elapsed_ms). Caller inspects status_code or calls raise_for_status().
    """
    t0 = time.perf_counter()
    last_exc: Exception | None = None

    async with make_async_client(url, timeout=timeout) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = await client.request(
                    method=method.upper(),
                    url=url,
                    headers=headers,
                    params=params,
                    json=json_body,
                    data=data,
                    files=files,
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise RuntimeError(f"Network/timeout error after {max_retries + 1} attempts ({url}): {exc}") from exc
                wait = _compute_backoff(attempt)
                if log:
                    log("warn", f"[HTTP Retry {attempt + 1}/{max_retries}] {type(exc).__name__}, retrying in {wait:.1f}s...")
                await asyncio.sleep(wait)
                continue

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                wait = _compute_backoff(attempt, resp.headers.get("Retry-After"))
                if log:
                    log("warn", f"[HTTP {resp.status_code}] Transient error on {urlparse(url).path}, retrying in {wait:.1f}s...")
                await asyncio.sleep(wait)
                continue

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return resp, elapsed_ms

    raise RuntimeError(f"HTTP request failed: {last_exc}")


async def download_bytes_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    max_retries: int = 3,
    log: LogFn | None = None,
) -> tuple[bytes, int]:
    resp, elapsed_ms = await request_with_retry(
        "GET", url, headers=headers, timeout=timeout, max_retries=max_retries, log=log
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Download HTTP {resp.status_code}: {resp.text[:250]}")
    return resp.content, elapsed_ms
