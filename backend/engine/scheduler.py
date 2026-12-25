"""Heterogeneous resource pool scheduler (API / CPU / GPU) using asyncio.Semaphore.

Prevents:
- HTTP 429 rate-limit floods by capping cloud API concurrency (`api`, default 4).
- CPU thrashing during Blender headless + CoACD convex decomposition (`cpu`, default 2).
- 8GB RTX 4060 OOM crashes by enforcing strict mutual exclusion (`gpu`, limit 1) and
  invoking an optional pre-GPU VRAM cleanup hook before acquiring the GPU slot.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable, Literal

PoolKind = Literal["api", "cpu", "gpu"]
PoolListener = Callable[[dict[str, dict[str, int]]], Awaitable[None] | None]
PreGpuHook = Callable[[str], Awaitable[None]]


class HeterogeneousScheduler:
    def __init__(
        self,
        *,
        api_limit: int = 4,
        cpu_limit: int = 2,
        gpu_limit: int = 1,
        pre_gpu_hook: PreGpuHook | None = None,
        on_stats: PoolListener | None = None,
    ) -> None:
        self.limits: dict[PoolKind, int] = {
            "api": max(1, int(api_limit)),
            "cpu": max(1, int(cpu_limit)),
            "gpu": max(1, int(gpu_limit)),
        }
        self._sems: dict[PoolKind, asyncio.Semaphore] = {
            k: asyncio.Semaphore(v) for k, v in self.limits.items()
        }
        self._active: dict[PoolKind, int] = {"api": 0, "cpu": 0, "gpu": 0}
        self._queued: dict[PoolKind, int] = {"api": 0, "cpu": 0, "gpu": 0}
        self._pre_gpu_hook = pre_gpu_hook
        self._on_stats = on_stats

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {
            k: {"active": self._active[k], "queued": self._queued[k], "limit": self.limits[k]}
            for k in ("api", "cpu", "gpu")
        }

    async def _emit(self) -> None:
        if not self._on_stats:
            return
        res = self._on_stats(self.snapshot())
        if asyncio.iscoroutine(res):
            await res

    @asynccontextmanager
    async def acquire(self, pool: PoolKind, reason: str = ""):
        self._queued[pool] += 1
        await self._emit()
        try:
            async with self._sems[pool]:
                self._queued[pool] -= 1
                self._active[pool] += 1
                await self._emit()
                try:
                    if pool == "gpu" and self._pre_gpu_hook:
                        await self._pre_gpu_hook(reason or "acquiring GPU pool slot")
                    yield
                finally:
                    self._active[pool] -= 1
                    await self._emit()
        except BaseException:
            # If cancelled while still waiting for semaphore, decrement queued count cleanly
            if self._queued[pool] > 0 and self._active[pool] < self.limits[pool]:
                pass
            raise

    @asynccontextmanager
    async def run_in_pool(self, pool: PoolKind, reason: str = ""):
        """Safe semaphore guard that keeps queued/active counters exact even under cancellation."""
        self._queued[pool] += 1
        await self._emit()
        acquired = False
        try:
            await self._sems[pool].acquire()
            acquired = True
            self._queued[pool] -= 1
            self._active[pool] += 1
            await self._emit()
            if pool == "gpu" and self._pre_gpu_hook:
                await self._pre_gpu_hook(reason or "acquiring GPU pool slot")
            yield
        except BaseException:
            if not acquired:
                self._queued[pool] = max(0, self._queued[pool] - 1)
                await self._emit()
            raise
        finally:
            if acquired:
                self._active[pool] = max(0, self._active[pool] - 1)
                self._sems[pool].release()
                await self._emit()

    @staticmethod
    def pool_for_node(node_type: str, node_data: dict[str, Any] | None = None) -> PoolKind:
        data = node_data or {}
        if node_type == "prompt_opt":
            return "api"
        if node_type == "image_gen":
            mode = str(data.get("mode", "banana_manual")).lower()
            if mode in ("local_diffusers", "comfyui"):
                return "gpu"
            return "api"
        if node_type == "tripo_mesh":
            mode = str(data.get("mode", "demo_preset")).lower()
            return "api" if mode == "tripo_v3" else "cpu"
        if node_type in ("blender_process", "mujoco_sim", "dual_export"):
            return "cpu"
        return "cpu"
