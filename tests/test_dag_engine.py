"""Unit tests for the v0.3 DAG engine, heterogeneous resource pools, content-hash cache & HTTP proxy rules."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from backend.engine.cache import ContentHashCache, compute_fingerprint
from backend.engine.dag import CycleDetectedError, DAGGraph
from backend.engine.scheduler import HeterogeneousScheduler
from backend.providers.http_client import is_local_url
from backend.providers.prompt_provider import build_demo_scene_decompose


class TestDAGTopology(unittest.TestCase):
    def test_parallel_branch_levels_and_join(self) -> None:
        g = DAGGraph.from_dict(
            {
                "nodes": [
                    {"id": "p1", "type": "prompt_opt"},
                    {"id": "img_a", "type": "image_gen"},
                    {"id": "img_b", "type": "image_gen"},
                    {"id": "bl_a", "type": "blender_process"},
                    {"id": "bl_b", "type": "blender_process"},
                    {"id": "mj_1", "type": "mujoco_sim"},
                ],
                "edges": [
                    {"fromNode": "p1", "fromPort": "prompt", "toNode": "img_a", "toPort": "prompt"},
                    {"fromNode": "p1", "fromPort": "prompt", "toNode": "img_b", "toPort": "prompt"},
                    {"fromNode": "img_a", "fromPort": "image", "toNode": "bl_a", "toPort": "mesh"},
                    {"fromNode": "img_b", "fromPort": "image", "toNode": "bl_b", "toPort": "mesh"},
                    {"fromNode": "bl_a", "fromPort": "asset", "toNode": "mj_1", "toPort": "assets"},
                    {"fromNode": "bl_b", "fromPort": "asset", "toNode": "mj_1", "toPort": "assets"},
                ],
            }
        )
        levels = g.topological_levels()
        self.assertEqual(levels, [["p1"], ["img_a", "img_b"], ["bl_a", "bl_b"], ["mj_1"]])
        self.assertEqual(g.ancestors_of(["bl_a"]), {"p1", "img_a", "bl_a"})
        self.assertEqual(g.descendants_of(["img_b"]), {"img_b", "bl_b", "mj_1"})

    def test_cycle_detection_raises(self) -> None:
        g = DAGGraph.from_dict(
            {
                "nodes": [{"id": "a", "type": "x"}, {"id": "b", "type": "x"}, {"id": "c", "type": "x"}],
                "edges": [
                    {"fromNode": "a", "fromPort": "o", "toNode": "b", "toPort": "i"},
                    {"fromNode": "b", "fromPort": "o", "toNode": "c", "toPort": "i"},
                    {"fromNode": "c", "fromPort": "o", "toNode": "a", "toPort": "i"},
                ],
            }
        )
        with self.assertRaises(CycleDetectedError) as ctx:
            g.topological_levels()
        self.assertEqual(ctx.exception.cycle_nodes, ["a", "b", "c"])


class TestHeterogeneousScheduler(unittest.IsolatedAsyncioTestCase):
    async def test_resource_pool_concurrency_caps(self) -> None:
        gpu_hook_calls = 0

        async def _pre_gpu(_reason: str) -> None:
            nonlocal gpu_hook_calls
            gpu_hook_calls += 1

        sched = HeterogeneousScheduler(api_limit=3, cpu_limit=2, gpu_limit=1, pre_gpu_hook=_pre_gpu)
        peaks = {"api": 0, "cpu": 0, "gpu": 0}
        running = {"api": 0, "cpu": 0, "gpu": 0}

        async def _worker(pool: str) -> None:
            async with sched.run_in_pool(pool):  # type: ignore[arg-type]
                running[pool] += 1
                peaks[pool] = max(peaks[pool], running[pool])
                await asyncio.sleep(0.03)
                running[pool] -= 1

        tasks = (
            [_worker("api") for _ in range(7)]
            + [_worker("cpu") for _ in range(5)]
            + [_worker("gpu") for _ in range(3)]
        )
        await asyncio.gather(*tasks)

        self.assertLessEqual(peaks["api"], 3)
        self.assertGreaterEqual(peaks["api"], 2)
        self.assertLessEqual(peaks["cpu"], 2)
        self.assertEqual(peaks["gpu"], 1)
        self.assertEqual(gpu_hook_calls, 3)


class TestIncrementalCacheAndHelpers(unittest.TestCase):
    def test_vertical_and_horizontal_fingerprint_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "normalized.glb"
            out_file.write_bytes(b"glb-v1")

            fp1 = compute_fingerprint("blender_process", {"height": 0.14}, upstream_fingerprints={"m": "abc"})
            state = {"cache_fingerprint": fp1}
            self.assertTrue(ContentHashCache.is_hit(state, fp1, [out_file]))
            self.assertFalse(ContentHashCache.is_hit(state, fp1, [out_file], force_rerun=True))

            # Parameter change invalidates cache
            fp2 = compute_fingerprint("blender_process", {"height": 0.18}, upstream_fingerprints={"m": "abc"})
            self.assertNotEqual(fp1, fp2)
            self.assertFalse(ContentHashCache.is_hit(state, fp2, [out_file]))

            # Missing artifact invalidates cache
            out_file.unlink()
            self.assertFalse(ContentHashCache.is_hit(state, fp1, [out_file]))

    def test_proxy_routing_and_demo_decompose(self) -> None:
        self.assertTrue(is_local_url("http://127.0.0.1:8188/prompt"))
        self.assertTrue(is_local_url("http://localhost:8000/v1/images/generations"))
        self.assertFalse(is_local_url("https://dashscope.aliyuncs.com/compatible-mode/v1"))
        self.assertFalse(is_local_url("https://openapi.tripo3d.ai/v3/files"))

        demo = build_demo_scene_decompose("机械臂工作台", count=3)
        self.assertEqual(len(demo["scene_items"]), 3)
        self.assertTrue(any(it["fixed"] for it in demo["scene_items"]))


if __name__ == "__main__":
    unittest.main()
