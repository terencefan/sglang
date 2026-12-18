"""TDD tests for MooncakeDirectLinker offload circuit-breaker (prevents HBM pin deadlock on wedged RDMA)."""
import importlib.util
import os
import queue
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_linker_class():
    """Import MooncakeDirectLinker without requiring torch/maca runtime."""
    repo_root = Path(__file__).resolve().parents[2]
    linker_path = repo_root / "sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py"
    src = linker_path.read_text()
    # Stub minimal dependencies so the module loads cleanly in pure Python.
    saved = {}
    stub_names = [
        "torch",
        "sglang",
        "sglang.srt",
        "sglang.srt.runtime_context",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.cache_init_params",
        "sglang.srt.mem_cache.hicache_storage",
        "sglang.srt.mem_cache.hybrid_cache",
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller",
        "sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler",
        "sglang.srt.mem_cache.storage",
        "sglang.srt.mem_cache.storage.mooncake_store",
        "sglang.srt.mem_cache.storage.mooncake_store.elastic_linker_observe",
        "sglang.srt.mem_cache.storage.mooncake_store.mooncake_storage",
        "sglang.srt.mem_cache.unified_cache",
        "sglang.srt.mem_cache.unified_cache.linker_mla_dedup",
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker",
        "sglang.srt.utils",
    ]
    for name in stub_names:
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod

    sys.modules["sglang.srt.mem_cache.cache_init_params"].CacheInitParams = object
    sys.modules["sglang.srt.mem_cache.hicache_storage"].HiCacheStorageConfig = object
    sys.modules["sglang.srt.mem_cache.hicache_storage"].PoolName = types.SimpleNamespace(KV="kv")
    sys.modules["sglang.srt.mem_cache.hicache_storage"].PoolTransfer = object
    sys.modules["sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"].HybridCacheController = object
    sys.modules["sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler"].resolve_hybrid_device_pool_group = lambda *a, **kw: None
    sys.modules["sglang.srt.mem_cache.unified_cache.linker_mla_dedup"].LinkerMLADedupBroadcaster = object
    sys.modules["sglang.srt.mem_cache.unified_cache.unified_cache_linker"].UnifiedCacheLinker = object
    sys.modules["sglang.srt.runtime_context"].get_memory = lambda *a, **kw: None
    sys.modules["sglang.srt.runtime_context"].get_model = lambda *a, **kw: None
    sys.modules["sglang.srt.runtime_context"].get_parallel = lambda *a, **kw: None
    sys.modules["sglang.srt.utils"].freeze_gc = lambda *a, **kw: None
    sys.modules["sglang.srt.utils"].get_device_module = lambda: types.SimpleNamespace(Event=object)
    sys.modules["sglang.srt.mem_cache.storage.mooncake_store.elastic_linker_observe"].start_observer = lambda *a, **kw: None
    sys.modules["sglang.srt.mem_cache.storage.mooncake_store.mooncake_storage"].MooncakeStorage = object

    # Extract only offload_thread_func and circuit-breaker helpers by exec'ing module if possible
    spec = importlib.util.spec_from_file_location(
        "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
        linker_path,
    )
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return mod.MooncakeDirectLinker


class _FakeEvent:
    def synchronize(self):
        pass


class _FakeStorage:
    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = 0

    def batch_set_v2(self, expanded):
        self.calls += 1
        return self.behavior(self.calls, expanded)


def _make_bare_linker(linker_cls, storage):
    obj = object.__new__(linker_cls)
    obj.offload_queue = queue.Queue()
    obj.offload_results = queue.Queue()
    obj.stats = {"lookup": 0, "load": 0, "offload": 0}
    obj.storage = storage
    obj.tp_rank = 0
    return obj


class DecodeOffloadCircuitBreakerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.LinkerCls = _load_linker_class()

    def _run_offload_tasks(self, storage, n_tasks, env_overrides=None):
        linker = _make_bare_linker(self.LinkerCls, storage)
        for i in range(n_tasks):
            linker.offload_queue.put(({"kv": [i]}, 256, _FakeEvent()))
        linker.offload_queue.put(None)
        with patch.dict(os.environ, env_overrides or {}, clear=False):
            t0 = time.monotonic()
            linker.offload_thread_func()
            elapsed = time.monotonic() - t0
        results = []
        while not linker.offload_results.empty():
            results.append(linker.offload_results.get_nowait())
        return results, elapsed, linker

    def test_consecutive_slow_failures_trip_breaker_and_drain_backlog_fast(self):
        def slow_fail(call_idx, expanded):
            time.sleep(0.06)
            return {"kv": [False]}

        storage = _FakeStorage(slow_fail)
        results, elapsed, _ = self._run_offload_tasks(
            storage,
            n_tasks=20,
            env_overrides={
                "ELASTIC_L3_OFFLOAD_SLOW_CALL_S": "0.04",
                "ELASTIC_L3_OFFLOAD_CONSECUTIVE_FAILS": "2",
                "ELASTIC_L3_OFFLOAD_COOLDOWN_S": "30.0",
            },
        )
        self.assertEqual(len(results), 20)
        self.assertTrue(all(r is False for r in results))
        # Must trip after 2 slow failures instead of executing all 20 (which would take >= 1.2s).
        self.assertEqual(storage.calls, 2)
        self.assertLess(elapsed, 0.5)

    def test_breaker_half_open_probe_recovers_after_cooldown(self):
        def fail_then_recover(call_idx, expanded):
            if call_idx <= 2:
                time.sleep(0.05)
                return {"kv": [False]}
            return {"kv": [True]}

        storage = _FakeStorage(fail_then_recover)
        linker = _make_bare_linker(self.LinkerCls, storage)
        env = {
            "ELASTIC_L3_OFFLOAD_SLOW_CALL_S": "0.03",
            "ELASTIC_L3_OFFLOAD_CONSECUTIVE_FAILS": "2",
            "ELASTIC_L3_OFFLOAD_COOLDOWN_S": "0.15",
        }
        with patch.dict(os.environ, env, clear=False):
            t = threading.Thread(target=linker.offload_thread_func, daemon=True)
            t.start()
            # 5 tasks -> first 2 fail slowly, next 3 fast-dropped during cooldown.
            for i in range(5):
                linker.offload_queue.put(({"kv": [i]}, 256, _FakeEvent()))
            linker.offload_queue.join()
            self.assertEqual(storage.calls, 2)

            # Wait for cooldown to expire, then submit 2 tasks -> should probe & recover.
            time.sleep(0.2)
            for i in range(2):
                linker.offload_queue.put(({"kv": [i]}, 256, _FakeEvent()))
            linker.offload_queue.put(None)
            t.join(timeout=2.0)

        results = []
        while not linker.offload_results.empty():
            results.append(linker.offload_results.get_nowait())
        self.assertEqual(results, [False, False, False, False, False, True, True])
        self.assertEqual(storage.calls, 4)


if __name__ == "__main__":
    unittest.main()
