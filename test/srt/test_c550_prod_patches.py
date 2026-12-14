"""Self-contained CPU unit tests for MetaX C550 DSV4.1 Flash-1214 production patches.

Runs with plain ``pytest`` on CPU-only hosts (no GPU, MACA, or torch wheel
required) by exercising the real migrated SGLang modules directly and mocking
only hardware/distributed primitives.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"


def _load_module_from_path(name: str, rel_path: str):
    path = PYTHON_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_fake_torch(monkeypatch):
    """Install a minimal CPU fake ``torch`` module for pure-Python tests."""
    fake_torch = ModuleType("torch")

    class _FakeTensor:
        def __init__(self, data, dtype=None, device="cpu", shape=None):
            self._data = data
            self.dtype = dtype
            self.device = device
            self.shape = shape if shape is not None else (
                (len(data),) if isinstance(data, (list, tuple)) else ()
            )
            self.is_cuda = str(device).startswith("cuda")
            self.recorded_streams = []

        def item(self):
            if isinstance(self._data, (list, tuple)):
                return self._data[0]
            return self._data

        def record_stream(self, stream):
            self.recorded_streams.append(stream)

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 0x1000

    class _FakeStream:
        def __init__(self):
            self.synced = 0

        def synchronize(self):
            self.synced += 1

    stream = _FakeStream()
    fake_cuda = SimpleNamespace(
        is_available=lambda: False,
        current_stream=lambda: stream,
        synchronize=lambda: None,
    )
    fake_dist = SimpleNamespace(
        ReduceOp=SimpleNamespace(MIN="MIN", MAX="MAX"),
        is_available=lambda: False,
        is_initialized=lambda: False,
    )

    fake_torch.Tensor = _FakeTensor
    fake_torch.int32 = "int32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float8_e4m3fn = "float8_e4m3fn"
    fake_torch.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(
        data, dtype=dtype, device=device
    )
    fake_torch.cuda = fake_cuda
    fake_torch.distributed = fake_dist
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return fake_torch, stream


# ---------------------------------------------------------------------------
# Block 1: sglang.srt.c550 custom ops package & SGLang callsite wiring
# ---------------------------------------------------------------------------


def test_so_loader_default_and_env_override(monkeypatch):
    so_loader = _load_module_from_path(
        "sglang_test_so_loader", "sglang/srt/c550/so_loader.py"
    )
    monkeypatch.delenv("TEST_C550_SO_PATH", raising=False)
    assert so_loader.resolve_so("TEST_C550_SO_PATH", "libfoo.so") == (
        f"{so_loader.DEFAULT_SO_DIR}/libfoo.so"
    )
    monkeypatch.setenv("TEST_C550_SO_PATH", "/custom/dir/libfoo.so")
    assert so_loader.resolve_so("TEST_C550_SO_PATH", "libfoo.so") == "/custom/dir/libfoo.so"


def test_c550_package_clean_and_callsites_wired():
    c550_dir = PYTHON_ROOT / "sglang/srt/c550"
    expected_files = {
        "__init__.py",
        "so_loader.py",
        "dense.py",
        "fp8_bf16_ceil.py",
        "indexer_fused.py",
        "moe_fused_situ.py",
        "moe_w13.py",
    }
    actual_files = {p.name for p in c550_dir.glob("*.py")}
    assert expected_files == actual_files

    # Ensure no dead runtime patcher scaffolding or legacy top-level imports remain.
    for path in sorted(c550_dir.glob("*.py")):
        src = path.read_text()
        ast.parse(src, filename=str(path))
        for forbidden in ("HOOK_MARKER", "HOOK_SNIPPET", "def transform(", "def apply("):
            assert forbidden not in src, f"Dead patcher artifact {forbidden!r} in {path.name}"

    # Verify the 3 SGLang callsites import from sglang.srt.c550 (never top-level prefill_*).
    callsites = {
        "sglang/kernels/ops/gemm/fp8_kernel.py": "from sglang.srt.c550 import fp8_bf16_ceil",
        "sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py": "from sglang.srt.c550 import indexer_fused",
        "sglang/srt/layers/moe/moe_runner/deep_gemm.py": "from sglang.srt.c550 import moe_fused_situ",
    }
    for rel, expected_import in callsites.items():
        src = (PYTHON_ROOT / rel).read_text()
        assert expected_import in src, f"{rel} missing import {expected_import}"
        assert "import prefill_" not in src, f"{rel} still references legacy prefill_*"


def test_c550_moe_w13_eligible_and_missing_so_fallback(monkeypatch):
    fake_torch, _ = _install_fake_torch(monkeypatch)
    # Provide a package namespace so relative import `from .so_loader import resolve_so` works.
    so_loader = _load_module_from_path("sglang.srt.c550.so_loader", "sglang/srt/c550/so_loader.py")
    pkg = ModuleType("sglang.srt.c550")
    pkg.__path__ = [str(PYTHON_ROOT / "sglang/srt/c550")]
    monkeypatch.setitem(sys.modules, "sglang.srt.c550", pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.c550.so_loader", so_loader)
    moe_w13 = _load_module_from_path("sglang.srt.c550.moe_w13", "sglang/srt/c550/moe_w13.py")

    def mk(shape, dtype, device="cuda:0"):
        return fake_torch.Tensor([], dtype=dtype, device=device, shape=shape)

    # Non-matching dtype/shape must return False cleanly.
    assert not moe_w13.eligible(
        mk((8, 6144), fake_torch.bfloat16),
        mk((64, 4096, 6144), fake_torch.float8_e4m3fn),
        mk((64, 32, 48), fake_torch.bfloat16),
        mk((8, 4096), fake_torch.bfloat16),
        [1],
        fake_torch,
    )

    # Missing .so must fall back cleanly to False without raising.
    monkeypatch.setenv("ELASTIC_PREFILL_MOE_W13_SO", "/nonexistent/libmoe_w13.so")
    monkeypatch.setattr(moe_w13, "_SO", None, raising=False)
    res = moe_w13.try_run(
        mk((8, 6144), fake_torch.float8_e4m3fn),
        mk((64, 4096, 6144), fake_torch.float8_e4m3fn),
        mk((64, 32, 48), fake_torch.bfloat16),
        mk((8, 4096), fake_torch.bfloat16),
        [1],
        fake_torch,
        0,
    )
    assert res is False


# ---------------------------------------------------------------------------
# Block 2: Mooncake L3 & Unified Cache optimizations
# ---------------------------------------------------------------------------


def test_elastic_linker_observe_explicit_start_and_snapshot(tmp_path, monkeypatch):
    obs = _load_module_from_path(
        "sglang_test_observe",
        "sglang/srt/mem_cache/storage/mooncake_store/elastic_linker_observe.py",
    )

    class _FakeQueue:
        def __init__(self, unfinished, size):
            self.unfinished_tasks = unfinished
            self._size = size

        def qsize(self):
            return self._size

    linker = SimpleNamespace(
        load_thread=SimpleNamespace(name="mooncake-load-tp3"),
        pending_loads={"r1": 1, "r2": 2},
        load_queue=_FakeQueue(unfinished=4, size=1),
        offload_queue=_FakeQueue(unfinished=5, size=2),
        completed_loads=_FakeQueue(unfinished=0, size=3),
        offload_results=_FakeQueue(unfinished=0, size=6),
    )

    # Without MUXI_RUN_ROOT, start_observer is a safe no-op.
    monkeypatch.delenv("MUXI_RUN_ROOT", raising=False)
    obs.start_observer(linker)
    assert not (tmp_path / "linker-io").exists()

    # With MUXI_RUN_ROOT set, it writes an atomic JSON telemetry snapshot.
    monkeypatch.setenv("MUXI_RUN_ROOT", str(tmp_path))
    obs.start_observer(linker)

    target = tmp_path / "linker-io" / f"{os.getpid()}-{id(linker)}.json"
    deadline = time.monotonic() + 2.0
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.05)

    assert target.exists(), "elastic_linker_observe did not emit snapshot"
    row = json.loads(target.read_text())
    assert row["tp_rank"] == 3
    assert row["pending_loads"] == 2
    assert row["load_tasks"] == 4
    assert row["offload_tasks"] == 5
    assert row["pending_load_results"] == 3
    assert row["pending_offload_results"] == 6


def test_mooncake_direct_linker_explicit_observer_and_no_monkeypatch():
    src = (
        PYTHON_ROOT
        / "sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py"
    ).read_text()
    assert "from .elastic_linker_observe import start_observer" in src
    assert "start_observer(self)" in src
    assert "_elastic_instrument" not in src
    assert "self._elastic_shared_lookup = shared_cp" in src
    assert "broadcast_object_list" in src


def test_mooncake_store_batch_exists_v2_single_fused_rpc_and_trailing_window():
    """Execute the real MooncakeStore.batch_exists_v2 & _elastic_kv_query on CPU."""
    src = (
        PYTHON_ROOT / "sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py"
    ).read_text()
    tree = ast.parse(src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MooncakeStore"
    )
    methods = {}
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name in (
            "batch_exists_v2",
            "_elastic_kv_query",
        ):
            mod_ast = ast.Module(body=[item], type_ignores=[])
            ns = {
                "PoolName": SimpleNamespace(KV="KV", SWA="SWA", IDX="IDX"),
                "PoolHitPolicy": SimpleNamespace(
                    ALL_PAGES="ALL_PAGES",
                    TRAILING_PAGES="TRAILING_PAGES",
                ),
                "Optional": object,
                "List": list,
                "HiCacheStorageExtraInfo": object,
                "ExternalStorageHitResult": lambda **kw: SimpleNamespace(**kw),
                "PoolTransferResult": lambda final_pages, hit_count, restorable: SimpleNamespace(
                    final_pages=final_pages,
                    hit_count=hit_count,
                    restorable=restorable,
                ),
            }
            exec(compile(mod_ast, "mooncake_store.py", "exec"), ns)
            methods[item.name] = ns[item.name]

    assert "batch_exists_v2" in methods and "_elastic_kv_query" in methods

    class _FakeStore:
        def __init__(self, present_keys):
            self.present_keys = set(present_keys)
            self.is_mla_backend = True
            self.mla_suffix = "mla0"
            self.mha_suffix = "mha0"
            self.mem_pool_host = SimpleNamespace(kv_buffer=object())
            self.rpc_calls = 0

        def _tag_keys(self, keys):
            return [f"ns:{k}" for k in keys]

        def _get_hybrid_page_component_keys(self, keys, transfer):
            # 2 component keys per page to verify key_multiplier > 1
            out = []
            for k in keys:
                out.append(f"{k}_{transfer.name}_0")
                out.append(f"{k}_{transfer.name}_1")
            return out, 2

        def _batch_exist(self, keys, extra_info=None):
            self.rpc_calls += 1
            return [1 if k in self.present_keys else 0 for k in keys]

    _FakeStore._elastic_kv_query = methods["_elastic_kv_query"]
    _FakeStore.batch_exists_v2 = methods["batch_exists_v2"]

    def brute_trailing(page_exists, trailing):
        out = []
        for stop in range(len(page_exists), 0, -1):
            if all(page_exists[i] for i in range(max(0, stop - trailing), stop)):
                out.append(stop)
        return out

    rng = random.Random(1215)
    for trial in range(50):
        n_pages = rng.randint(1, 20)
        kv_hit = rng.randint(0, n_pages)
        trailing = rng.randint(1, 5)
        keys = [f"k{i}" for i in range(n_pages)]

        present = set()
        for i in range(kv_hit):
            present.add(f"ns:{keys[i]}_mla0_k")

        swa_flags = [rng.random() < 0.7 for _ in range(n_pages)]
        for i, ok in enumerate(swa_flags):
            if ok:
                present.add(f"ns:{keys[i]}_SWA_0")
                present.add(f"ns:{keys[i]}_SWA_1")

        idx_flags = [rng.random() < 0.8 for _ in range(n_pages)]
        for i, ok in enumerate(idx_flags):
            if ok:
                present.add(f"ns:{keys[i]}_IDX_0")
                present.add(f"ns:{keys[i]}_IDX_1")

        store = _FakeStore(present)
        transfers = [
            SimpleNamespace(
                name="SWA",
                hit_policy="TRAILING_PAGES",
                keys=list(range(trailing)),
            ),
            SimpleNamespace(
                name="IDX",
                hit_policy="ALL_PAGES",
                keys=[],
            ),
        ]
        res = store.batch_exists_v2(keys, pool_transfers=transfers)

        # Must fuse KV + SWA + IDX into a single _batch_exist RPC call.
        assert store.rpc_calls == 1, f"Expected 1 fused RPC, got {store.rpc_calls}"

        # Compute expected intersection of KV prefix, SWA trailing window, IDX prefix.
        expected_restorable = list(range(1, kv_hit + 1))
        if expected_restorable:
            swa_ok = set(brute_trailing(swa_flags[:kv_hit], trailing))
            expected_restorable = [s for s in expected_restorable if s in swa_ok]
        if expected_restorable:
            idx_prefix = 0
            for flag in idx_flags[:kv_hit]:
                if not flag:
                    break
                idx_prefix += 1
            expected_restorable = [s for s in expected_restorable if s <= idx_prefix]

        assert res.restorable == expected_restorable
        assert res.final_pages == (expected_restorable[-1] if expected_restorable else 0)


def test_linker_mla_dedup_supports_int_and_tuple_layer_mapping():
    """Verify LinkerMLADedupBroadcaster handles both int and tuple hybrid layer indices."""
    src = (
        PYTHON_ROOT / "sglang/srt/mem_cache/unified_cache/linker_mla_dedup.py"
    ).read_text()
    tree = ast.parse(src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LinkerMLADedupBroadcaster"
    )
    bcast_fn = next(
        item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef) and item.name == "broadcast_loaded_layer"
    )
    mod_ast = ast.Module(body=[bcast_fn], type_ignores=[])
    ns = {"device_module": SimpleNamespace(current_stream=lambda: None)}
    exec(compile(mod_ast, "linker_mla_dedup.py", "exec"), ns)
    broadcast_loaded_layer = ns["broadcast_loaded_layer"]

    class _FakeBuf:
        def __init__(self, width):
            self.shape = (16, width)

    class _FakeIndices:
        is_cuda = False

    calls = []

    class _FakeBroadcaster:
        def __init__(self):
            self.pools = {
                "KV": SimpleNamespace(layer_mapping={0: 0, 1: 1}),
                "SWA": SimpleNamespace(layer_mapping={0: (0, 1)}),
            }
            self.buffers = {
                "KV": [[_FakeBuf(576), _FakeBuf(576)]],
                "SWA": [[_FakeBuf(128), _FakeBuf(64)]],
            }
            self.kv_staging = "staging"

        def _bcast_layer(self, buffers, staging, indices, width, buffer_index):
            calls.append((width, buffer_index))

    _FakeBroadcaster.broadcast_loaded_layer = broadcast_loaded_layer
    b = _FakeBroadcaster()
    prepared = {"KV": (_FakeIndices(), None), "SWA": (_FakeIndices(), None)}

    b.broadcast_loaded_layer(0, prepared)
    assert calls == [(576, 0), (128, 0), (64, 1)]

    calls.clear()
    b.broadcast_loaded_layer(1, prepared)
    assert calls == [(576, 1)]


def test_elastic_replication_select_segments_and_put_buffers(tmp_path, monkeypatch):
    rep = _load_module_from_path(
        "sglang_test_replication",
        "sglang/srt/mem_cache/storage/mooncake_store/elastic_replication.py",
    )

    seg_file = tmp_path / "segments.json"
    seg_file.write_text(
        json.dumps(
            {
                "observed_at": time.time(),
                "segments": [
                    {"name": "seg-a", "node_uid": "n1", "ready": True, "draining": False},
                    {"name": "seg-b", "node_uid": "n2", "ready": True, "draining": True},
                    {"name": "seg-c", "node_uid": "n3", "ready": True, "draining": False},
                ],
            }
        )
    )
    selected = rep.select_segments(str(seg_file))
    assert set(selected) == {"seg-a", "seg-c"}
    assert "seg-b" not in selected

    class _Cfg:
        def __init__(self):
            self.group_ids = None
            self.preferred_segments = None
            self.replica_num = 1

    class _Store:
        def __init__(self):
            self.puts = []
            self.existing = {"k1"}

        def batch_is_exist(self, keys):
            return [1 if k in self.existing else 0 for k in keys]

        def batch_put_from(self, keys, ptrs, sizes, cfg=None):
            self.puts.append((list(keys), getattr(cfg, "group_ids", None)))
            return [0 for _ in keys]

    monkeypatch.delenv("ELASTIC_MOONCAKE_REPLICAS", raising=False)
    monkeypatch.delenv("ELASTIC_MOONCAKE_SEGMENTS_FILE", raising=False)
    st = _Store()
    rc = rep.put_buffers(st, _Cfg, ["k1", "k2"], [100, 200], [64, 64], group_ids=None, multi_buffer=False)
    assert rc == [0, 0]
    assert len(st.puts) == 1


def test_elastic_safe_load_preload_success_and_rollback(monkeypatch):
    _install_fake_torch(monkeypatch)
    fake_utils = ModuleType("sglang.srt.utils")
    fake_utils.get_device_module = lambda: SimpleNamespace(
        current_stream=lambda: SimpleNamespace(synchronize=lambda: None)
    )
    for mod_name, mod_obj in [
        ("sglang", ModuleType("sglang")),
        ("sglang.srt", ModuleType("sglang.srt")),
        ("sglang.srt.utils", fake_utils),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    safe_load = _load_module_from_path(
        "sglang_test_safe_load",
        "sglang/srt/mem_cache/unified_cache/elastic_safe_load.py",
    )

    class _FakeFuture:
        def __init__(self, exc=None):
            self._exc = exc

        def result(self, timeout=None):
            if self._exc is not None:
                raise self._exc
            return True

    class _FakeCounter:
        def __init__(self, futures_map):
            self.num_layers = 2
            self.futures = futures_map
            self.consumed = []
            self.waited = []
            self.retired = []

        def set_consumer(self, idx):
            self.consumed.append(idx)

        def wait_until(self, layer):
            self.waited.append(layer)

        def release_layer_done(self, idx):
            self.retired.append(idx)

    class _FakeCache:
        def __init__(self, all_reduce_val=1):
            self._val = all_reduce_val

        def _all_reduce_attn_groups(self, tensor, op):
            tensor._data = [min(tensor.item(), self._val)]

    # 1. Success path (load queued -> drain -> rank consensus True)
    counter_ok = _FakeCounter({0: [_FakeFuture(), _FakeFuture()]})
    q_ok = queue.Queue()
    q_ok.put(("req-ok", True, None))
    linker = SimpleNamespace(
        storage=SimpleNamespace(store=object()),
        stats={},
        layer_done_counter=counter_ok,
        pending_loads={"req-ok": 0},
        load_queue=SimpleNamespace(join=lambda: None),
        completed_loads=q_ok,
        broadcast_events=[],
        broadcast_loads={},
        load=lambda rid, transfers: True,
        start_layer_wise_loading=lambda: 0,
        num_completed_loads=lambda: 1,
    )
    assert safe_load.preload(_FakeCache(1), linker, "req-ok", [("KV", None)]) is True
    assert linker.stats.get("elastic_load_failures", 0) == 0
    assert counter_ok.consumed == [0]
    assert counter_ok.waited == [1]

    # 2. Failure path (future raises L3 error -> agree False -> rollback & record_failure)
    counter_fail = _FakeCounter({0: [_FakeFuture(), _FakeFuture(RuntimeError("L3 error"))]})
    linker_fail = SimpleNamespace(
        storage=SimpleNamespace(store=object()),
        stats={},
        layer_done_counter=counter_fail,
        pending_loads={"req-fail": 0},
        load_queue=SimpleNamespace(join=lambda: None),
        completed_loads=queue.Queue(),
        broadcast_events=[],
        broadcast_loads={},
        load=lambda rid, transfers: True,
        start_layer_wise_loading=lambda: 0,
        num_completed_loads=lambda: 0,
    )
    assert safe_load.preload(_FakeCache(1), linker_fail, "req-fail", [("KV", None)]) is False
    assert linker_fail.stats.get("elastic_load_failures") == 1
    assert "req-fail" not in linker_fail.pending_loads


# ---------------------------------------------------------------------------
# Block 3: PD disaggregation stability & prefill health heartbeat
# ---------------------------------------------------------------------------


def test_http_server_recent_prefill_heartbeat_boundaries():
    src = (PYTHON_ROOT / "sglang/srt/entrypoints/http_server.py").read_text()
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_recent_prefill_heartbeat"
    )
    ns = {}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "http_server.py", "exec"), ns)
    hb = ns["_recent_prefill_heartbeat"]

    # Valid fresh prefill heartbeat
    assert hb("prefill", False, False, 100.0, 115.0, 30.0) is True
    assert hb("prefill", False, False, 100.0, 130.0, 30.0) is True
    # Expired heartbeat
    assert hb("prefill", False, False, 100.0, 130.1, 30.0) is False
    # Decode mode must never shortcut
    assert hb("decode", False, False, 100.0, 105.0, 30.0) is False
    # Starting or exiting must never shortcut
    assert hb("prefill", True, False, 100.0, 105.0, 30.0) is False
    assert hb("prefill", False, True, 100.0, 105.0, 30.0) is False
    # Budget bounds (0 or >120 disabled)
    assert hb("prefill", False, False, 100.0, 105.0, 0.0) is False
    assert hb("prefill", False, False, 100.0, 105.0, 121.0) is False
    # Clock skew (future timestamp) rejected
    assert hb("prefill", False, False, 110.0, 105.0, 30.0) is False


def test_conn_bootstrap_server_fail_fast_on_bind_error():
    src = (PYTHON_ROOT / "sglang/srt/disaggregation/common/conn.py").read_text()
    tree = ast.parse(src)
    # Top-level import os must exist
    top_imports = {
        alias.name
        for n in tree.body
        if isinstance(n, ast.Import)
        for alias in n.names
    }
    assert "os" in top_imports

    # CommonKVBootstrapServer._run_server must call os._exit(1) on exception
    bs_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "CommonKVBootstrapServer"
    )
    run_fn = next(
        item
        for item in bs_cls.body
        if isinstance(item, ast.FunctionDef) and item.name == "_run_server"
    )
    run_src = ast.get_source_segment(src, run_fn)
    assert run_src is not None and "os._exit(1)" in run_src

    # CommonKVManager registration failure must raise RuntimeError
    mgr_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "CommonKVManager"
    )
    mgr_src = ast.get_source_segment(src, mgr_cls)
    assert mgr_src is not None and "raise RuntimeError(" in mgr_src


def test_maca_pd_linker_restore_preloaded_and_l3_miss_paths(monkeypatch):
    _install_fake_torch(monkeypatch)
    # Stub base_prefix_cache.InitLoadBackParams
    fake_bpc = ModuleType("sglang.srt.mem_cache.base_prefix_cache")
    fake_bpc.InitLoadBackParams = lambda **kw: SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.base_prefix_cache", fake_bpc)

    restore_mod = _load_module_from_path(
        "sglang_test_pd_restore",
        "sglang/srt/disaggregation/maca_pd_linker_restore.py",
    )

    class MooncakeDirectLinker:
        pass

    rematch_calls = []

    def fake_match(cache, req, ids, *, cow_mamba, include_req):
        rematch_calls.append(include_req)
        return SimpleNamespace(device_indices=[1, 2, 3], host_hit_length=0)

    # 1. Preloaded fast path: must rematch with include_req=False and clear flag
    events_checked = [0]
    req1 = SimpleNamespace(rid="r1", origin_input_ids=[1, 2, 3], _elastic_linker_preloaded=True)
    cache1 = SimpleNamespace(
        linker=SimpleNamespace(has_hit=lambda rid: True, cache_linker=MooncakeDirectLinker()),
        init_load_back=lambda params: ([1, 2], None),
        supports_mamba=lambda: False,
        check_hicache_events=lambda: events_checked.__setitem__(0, events_checked[0] + 1),
    )
    res1 = SimpleNamespace(best_match_node=None, device_indices=[0], host_hit_length=2)
    out1 = restore_mod.restore_before_decode_admission(cache1, req1, res1, fake_match)
    assert out1.host_hit_length == 0
    assert req1._elastic_linker_preloaded is False
    assert rematch_calls == [False]
    assert events_checked[0] == 1

    # 2. L3 miss rollback path: empty indices + _elastic_l3_miss=True falls back to local match
    rematch_calls.clear()
    req2 = SimpleNamespace(rid="r2", origin_input_ids=[1, 2, 3], _elastic_l3_miss=True)
    cache2 = SimpleNamespace(
        linker=SimpleNamespace(has_hit=lambda rid: True, cache_linker=MooncakeDirectLinker()),
        init_load_back=lambda params: ([], None),
        supports_mamba=lambda: False,
        check_hicache_events=lambda: None,
    )
    res2 = SimpleNamespace(best_match_node=None, device_indices=[0], host_hit_length=2)
    out2 = restore_mod.restore_before_decode_admission(cache2, req2, res2, fake_match)
    assert out2.host_hit_length == 0
    assert rematch_calls == [False]
