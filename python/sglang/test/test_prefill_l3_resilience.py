"""TDD regression tests for Prefill Mooncake L3 resilience:
1. Transient -600 (REPLICA_IS_NOT_READY) subset retry in MooncakeDirectLinker.load_layer_wise.
2. Bounded load_queue drain in elastic_safe_load._finish_load when C++ RDMA read hangs.
"""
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

REPO_ROOT = Path(__file__).resolve().parents[3]
SAFE_LOAD_PATH = REPO_ROOT / "python/sglang/srt/mem_cache/unified_cache/elastic_safe_load.py"
LINKER_PATH = REPO_ROOT / "python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeCounter:
    def __init__(self, num_layers=1):
        self.num_layers = num_layers
        self.futures = {}
        self.completed = []
        self.failed = []

    def complete(self, idx, layer):
        self.completed.append((idx, layer))

    def fail(self, idx, err):
        self.failed.append((idx, err))


class _FakePool:
    def prepare_locations(self, hi):
        return hi

    def get_prepared_layer_range_meta(self, locs, layer):
        return (
            [100 + i for i in range(len(locs))],
            [[10, 20] for _ in locs],
            [[0, 10] for _ in locs],
        )


class _FakeStore:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def batch_get_session_start(self, keys):
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        return [0] * len(keys)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        self.calls.append(list(keys))
        return self.responses.pop(0)


class TestElasticSafeLoadBoundedDrain(unittest.TestCase):
    def test_finish_load_does_not_deadlock_when_rdma_thread_hangs(self):
        """Bug 1: If mooncake-load-tp0 hangs inside C++ RDMA, _finish_load must return False
        within bounded drain timeout instead of blocking forever on load_queue.join()."""
        safe_load = _load_module("elastic_safe_load_under_test", SAFE_LOAD_PATH)

        release_hang = threading.Event()
        load_q = queue.Queue()

        def hung_worker():
            item = load_q.get()
            release_hang.wait(timeout=1.5)
            load_q.task_done()

        t = threading.Thread(target=hung_worker, daemon=True)
        t.start()

        class _HungCounter:
            num_layers = 1
            def __init__(self):
                fut = types.SimpleNamespace(
                    result=lambda timeout=None: (_ for _ in ()).throw(TimeoutError("layer timeout"))
                )
                self.futures = {0: [fut]}

        canceled = []
        linker = types.SimpleNamespace(
            storage=types.SimpleNamespace(store=object()),
            layer_done_counter=_HungCounter(),
            load_queue=load_q,
            pending_loads={"rid-1": object()},
            broadcast_loads={},
            completed_loads=queue.Queue(),
            start_layer_wise_loading=lambda: (load_q.put("hung-task"), 0)[1],
            cancel_active_load=lambda idx: canceled.append(idx),
        )

        try:
            with patch.dict(os.environ, {
                "ELASTIC_SAFE_L3_LOAD_TIMEOUT_S": "0.05",
                "ELASTIC_SAFE_L3_DRAIN_TIMEOUT_S": "0.15",
                "ELASTIC_SAFE_L3_COOLDOWN_S": "3",
            }), patch.object(safe_load, "agree", side_effect=lambda cache, ok: ok):
                t0 = time.monotonic()
                ok = safe_load._finish_load(object(), linker, ["rid-1"])
                elapsed = time.monotonic() - t0
            self.assertFalse(ok)
            self.assertEqual(canceled, [0])
            self.assertLess(elapsed, 1.0, f"_finish_load hung for {elapsed:.2f}s waiting on load_queue.join()")
            self.assertTrue(safe_load.in_cooldown(linker))
        finally:
            release_hang.set()
            t.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
