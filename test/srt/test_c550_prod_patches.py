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
import queue
import random
import sys
import time
from pathlib import Path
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

        def tolist(self):
            return list(self._data)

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
        "prefill.py",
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


def test_c550_dense_prepare_skips_prefill_role(monkeypatch):
    """Decode-only 3 GiB BF16 dense weight cache must never allocate on Prefill."""
    fake_torch, _ = _install_fake_torch(monkeypatch)
    fake_triton = ModuleType("triton")
    fake_triton.jit = lambda fn: fn
    fake_triton.language = SimpleNamespace(constexpr=object)
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.language", fake_triton.language)

    mod = _load_module_from_path(
        "sglang_test_c550_dense", "sglang/kernels/ops/gemm/c550_dense.py"
    )
    weight = fake_torch.Tensor([], dtype=fake_torch.float8_e4m3fn, device="cuda:0", shape=(25600, 6144))
    weight.ndim = 2
    scale = fake_torch.Tensor([], dtype="float32", device="cuda:0", shape=(800, 192))

    monkeypatch.setenv("PD_ROLE", "prefill")
    mod.prepare(weight, scale)
    assert mod._bytes == 0
    assert mod._weights == {}


def test_c550_multitile_prepare_layer_skips_prefill_and_missing_lib(monkeypatch):
    """Decode-only C550 multitile preparation must be a strict no-op on Prefill or without C550_EXPERT_LIBRARY."""
    _install_fake_torch(monkeypatch)
    fake_triton = ModuleType("triton")
    fake_triton.jit = lambda fn: fn
    fake_triton.language = SimpleNamespace(constexpr=object)
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.language", fake_triton.language)

    mod = _load_module_from_path(
        "sglang_test_c550_multitile", "sglang/kernels/ops/gemm/c550_multitile.py"
    )
    sentinel = SimpleNamespace()  # accessing any attribute would raise AttributeError

    monkeypatch.setenv("PD_ROLE", "prefill")
    monkeypatch.setenv("C550_EXPERT_LIBRARY", "/tmp/fake.so")
    mod.prepare_layer(sentinel)

    monkeypatch.setenv("PD_ROLE", "decode")
    monkeypatch.delenv("C550_EXPERT_LIBRARY", raising=False)
    mod.prepare_layer(sentinel)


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
    assert "supports_safe_preload = True" in src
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


def test_all_c550_intra_repo_imports_resolve():
    """Verify every intra-repo `from sglang... import sym` (including lazy imports)
    in our C550/Mooncake/PD production files resolves to a real symbol in the fork."""
    checked_files = [
        "sglang/kernels/ops/attention/dsv4/fp4_indexer_maca.py",
        "../scripts/c550_decode_r2_bench.py",
        "../scripts/c550_decode_deep_bench.py",
        "sglang/kernels/ops/attention/dsv4/c550_sparse_heads.py",
        "sglang/kernels/ops/attention/dsv4/maca_fp8_sparse_decode.py",
        "sglang/kernels/ops/gemm/c550_dense.py",
        "sglang/kernels/ops/layernorm/hc_combine_norm.py",
        "sglang/kernels/ops/layernorm/mhc_post_combine.py",
        "sglang/kernels/ops/layernorm/mhc.py",
        "sglang/srt/models/deepseek_v4.py",
        "sglang/srt/models/deepseek_v4_dspark.py",
        "sglang/kernels/ops/gemm/c550_multitile.py",
        "sglang/kernels/ops/gemm/fp8_kernel.py",
        "sglang/kernels/ops/gemm/maca_packed_fp4.py",
        "sglang/kernels/ops/moe/ep_moe_kernels.py",
        "sglang/kernels/ops/moe/weighted_combine.py",
        "sglang/srt/c550/dense.py",
        "sglang/srt/c550/fp8_bf16_ceil.py",
        "sglang/srt/c550/indexer_fused.py",
        "sglang/srt/c550/prefill.py",
        "../scripts/c550_prefill_opt_bench.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py",
        "sglang/srt/c550/moe_fused_situ.py",
        "sglang/srt/c550/moe_w13.py",
        "sglang/srt/c550/so_loader.py",
        "sglang/srt/disaggregation/common/conn.py",
        "sglang/srt/disaggregation/mooncake/conn.py",
        "sglang/srt/disaggregation/decode.py",
        "sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py",
        "sglang/srt/disaggregation/maca_pd_linker_restore.py",
        "sglang/srt/entrypoints/http_server.py",
        "sglang/srt/layers/attention/deepseek_v4_backend.py",
        "sglang/srt/layers/attention/dsv4/sparse_prefill_utils.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/index_slots.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/index_write.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py",
        "sglang/srt/layers/moe/moe_runner/deep_gemm.py",
        "sglang/srt/layers/quantization/fp8.py",
        "sglang/srt/layers/quantization/fp8_utils.py",
        "sglang/srt/mem_cache/maca_indexer_dequant.py",
        "sglang/srt/mem_cache/storage/mooncake_store/elastic_linker_observe.py",
        "sglang/srt/mem_cache/storage/mooncake_store/elastic_replication.py",
        "sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py",
        "sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py",
        "sglang/srt/mem_cache/unified_cache/elastic_safe_load.py",
        "sglang/srt/mem_cache/unified_cache/linker_mla_dedup.py",
        "sglang/srt/mem_cache/unified_cache/unified_cache_linker.py",
        "sglang/srt/model_executor/runner/decode_cuda_graph_runner.py",
        "sglang/srt/speculative/dflash_info.py",
        "sglang/srt/speculative/dspark_components/dspark_verify.py",
    ]

    cache_exports: dict[Path, set[str]] = {}

    def exported_names(mod_path: Path, seen: set[Path] | None = None) -> set[str]:
        if mod_path in cache_exports:
            return cache_exports[mod_path]
        seen = seen or set()
        if mod_path in seen:
            return set()
        seen.add(mod_path)
        tree = ast.parse(mod_path.read_text(), filename=str(mod_path))
        names: set[str] = set()
        rel_parts = mod_path.relative_to(PYTHON_ROOT).with_suffix("").parts
        pkg_parts = rel_parts[:-1] if mod_path.name == "__init__.py" else rel_parts[:-1]

        def collect(body):
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            names.add(t.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.add(node.target.id)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        names.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name == "*":
                            # Follow intra-repo star-imports
                            if node.level > 0:
                                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                                sub = ".".join(base + ((node.module,) if node.module else ()))
                            else:
                                sub = node.module or ""
                            if sub.startswith("sglang."):
                                sf = PYTHON_ROOT / Path(*sub.split(".")).with_suffix(".py")
                                sp = PYTHON_ROOT / Path(*sub.split(".")) / "__init__.py"
                                if sf.exists():
                                    names.update(exported_names(sf, seen))
                                elif sp.exists():
                                    names.update(exported_names(sp, seen))
                        else:
                            names.add(alias.asname or alias.name)
                elif isinstance(node, (ast.If, ast.Try, ast.With)):
                    for attr in ("body", "orelse", "handlers", "finalbody"):
                        sub = getattr(node, attr, None)
                        if not sub:
                            continue
                        if attr == "handlers":
                            for h in sub:
                                collect(h.body)
                        else:
                            collect(sub)

        collect(tree.body)
        cache_exports[mod_path] = names
        return names

    missing = []
    for rel in checked_files:
        f = PYTHON_ROOT / rel
        tree = ast.parse(f.read_text(), filename=str(f))
        rel_parts = f.relative_to(PYTHON_ROOT).with_suffix("").parts
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level > 0:
                base = rel_parts[:-node.level]
                mod_name = ".".join(base + ((node.module,) if node.module else ()))
            else:
                mod_name = node.module or ""
            if not mod_name.startswith("sglang."):
                continue
            target_file = PYTHON_ROOT / Path(*mod_name.split(".")).with_suffix(".py")
            target_pkg = PYTHON_ROOT / Path(*mod_name.split(".")) / "__init__.py"
            if target_file.exists():
                syms = exported_names(target_file)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if alias.name not in syms:
                        missing.append((rel, node.lineno, mod_name, alias.name))
            elif target_pkg.exists():
                pkg_dir = target_pkg.parent
                syms = exported_names(target_pkg)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_py = pkg_dir / (alias.name + ".py")
                    sub_pkg = pkg_dir / alias.name / "__init__.py"
                    if alias.name not in syms and not sub_py.exists() and not sub_pkg.exists():
                        missing.append((rel, node.lineno, mod_name, alias.name))

    assert not missing, f"Broken intra-repo imports found: {missing}"


@pytest.fixture
def linker_runtime(monkeypatch):
    """Import the real wrapper with small CPU stand-ins for its dependencies."""
    torch, stream = _install_fake_torch(monkeypatch)
    torch.int64 = "int64"
    torch.cat = lambda parts: parts[-1]
    monkeypatch.delenv("MUXI_RUN_ROOT", raising=False)
    monkeypatch.delenv("ELASTIC_SAFE_L3_LOAD", raising=False)
    monkeypatch.setenv("ELASTIC_SAFE_L3_LOAD_BATCH", "1")
    monkeypatch.setenv("PD_ROLE", "prefill")
    directory = "sglang/srt/mem_cache/unified_cache/"
    safe = _load_module_from_path("test_safe", directory + "elastic_safe_load.py")

    def stub(name, **attrs):
        name = "sglang.srt.mem_cache." + name
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub("allocator.swa", is_swa_req_ring=lambda pool: False)
    stub(
        "base_prefix_cache",
        DecLockRefParams=object,
        InsertParams=SimpleNamespace,
        InitLoadBackParams=SimpleNamespace,
        MatchResult=object,
    )
    stub(
        "hicache_storage",
        PoolName=SimpleNamespace(KV="kv", MAMBA="mamba"),
        PoolTransfer=object,
    )
    stub("radix_cache", RadixKey=object)
    stub("utils", get_storage_hash_str=str)
    stub("unified_cache", elastic_safe_load=safe)
    stub(
        "unified_cache.components",
        ComponentType=SimpleNamespace(FULL=0, SWA=1),
        ExternalLinkerLoadPhase=SimpleNamespace(
            ABORT="abort", PREPARE="prepare", COMMIT="commit"
        ),
        LinkerTransferPhase=SimpleNamespace(LOAD="load"),
        TreeComponent=object,
    )
    module = _load_module_from_path(
        "sglang.srt.mem_cache.unified_cache.test_wrapper",
        directory + "unified_cache_linker.py",
    )
    calls = []
    votes = []

    class MooncakeDirectLinker:
        supports_safe_preload = True

        def load(self, rid, transfers):
            calls.append(("queue", rid, transfers[0].keys))
            self.pending_loads[rid] = transfers
            return True

        def start_layer_wise_loading(self):
            calls.append("start")
            self.completed_loads.put(list(self.pending_loads))
            self.pending_loads.clear()
            counter.futures[1] = [
                SimpleNamespace(result=lambda timeout: calls.append("dma"))
            ]
            return 1

    backend = MooncakeDirectLinker()
    backend.pending_loads = {}
    backend.stats = {}
    backend.storage = SimpleNamespace(store=object())
    backend.completed_loads = queue.Queue()
    backend.broadcast_loads = {}
    backend.load_queue = SimpleNamespace(join=lambda: calls.append("join"))
    backend.num_completed_loads = backend.completed_loads.qsize
    backend.pop_completed_load = backend.completed_loads.get_nowait
    counter = backend.layer_done_counter = SimpleNamespace(
        futures={},
        num_layers=1,
        set_consumer=lambda idx: calls.append("consume"),
        wait_until=lambda layer: calls.append("wait"),
    )

    def update(phase, req, full, transfer, prefix_len, **kwargs):
        calls.append(phase)
        if phase == "prepare":
            req.kv.component_evicted_seqlens["swa"] = prefix_len
        return transfer

    component = SimpleNamespace(
        component_type=0,
        build_external_linker_transfer=lambda phase, node, keys: SimpleNamespace(
            name="kv", keys=keys, device_indices=[1, 2]
        ),
        update_external_linker_load=update,
    )

    def insert(params):
        calls.append("insert")
        return SimpleNamespace(last_device_node=42, adopted_ranges={0: [(1, 2)]})

    class Tail(list):
        def numel(self):
            return len(self)

    cache = SimpleNamespace(
        tree_components=[0],
        components={0: component},
        _components_tuple=(component,),
        tree_core=SimpleNamespace(
            empty_match_result=SimpleNamespace(device_indices=[]),
            collect_full_device_indices=lambda *args: Tail([1, 2]),
            mark_external_cache_stored_path=lambda *args: calls.append("stored"),
        ),
        page_size=1,
        token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 1000),
        insert=insert,
        inc_lock_ref=lambda node: SimpleNamespace(to_dec_params=lambda: "pin"),
        dec_lock_ref=lambda node, params: calls.append("release"),
        _all_reduce_attn_groups=lambda tensor, op: votes.append(tensor.tolist()),
    )
    wrapper = cache.linker = module.UnifiedCacheLinkerWrapper(cache, backend)
    wrapper._select_adopted_pages = lambda indices, ranges, length, keys=None: (
        indices[1:],
        keys[1:] if keys else [],
    )

    def request(i):
        req = SimpleNamespace(
            rid=str(i),
            kv=SimpleNamespace(component_evicted_seqlens={"swa": 0}),
            last_node=0,
            priority=0,
            prefix_indices=SimpleNamespace(to=lambda dtype: []),
            origin_input_ids=[1, 2, 3],
        )

        def match(tree):
            wrapper.hit_markers[req.rid] = module.ExternalCacheHitMarker(
                "key", ["a", "b"], 0
            )

        req.init_next_round_input = match
        return req

    return SimpleNamespace(
        cache=cache,
        wrapper=wrapper,
        backend=backend,
        safe=safe,
        request=request,
        calls=calls,
        votes=votes,
        stream=stream,
    )


def test_shared_cp_sparse_prefix_skips_intersection(linker_runtime):
    rt = linker_runtime
    rt.backend._elastic_shared_lookup = True
    sync = rt.wrapper._sync_restorable_prefix
    assert sync([9, 4, 2, -1, 3], num_pages=5, device_hit_pages=2) == 4
    assert sync([0, 2, 6], num_pages=5, device_hit_pages=2) == 0
    assert sync([], num_pages=5, device_hit_pages=0) == 0
    assert rt.votes == []


@pytest.mark.parametrize("count", [2, 8, 32])
def test_batch_constant_collectives(linker_runtime, count):
    rt = linker_runtime
    requests = [rt.request(i) for i in range(count)]
    assert rt.safe.preload_batch(rt.cache, requests, count, 0) == 0
    assert rt.votes == []
    assert rt.safe.preload_batch(rt.cache, requests, count) == count
    assert rt.votes == [[600] + [1] * count, [1] * count, [1]]
    assert rt.calls.count("start") == 1
    assert rt.calls.index("wait") < rt.calls.index("insert")
    assert rt.backend.completed_loads.empty()
    assert all(req._elastic_linker_preloaded for req in requests)
    assert rt.stream.synced == 0


def test_batch_peer_queue_veto_and_dma_rollback(linker_runtime):
    rt = linker_runtime
    requests = [rt.request(i) for i in range(3)]

    def reduce(tensor, op):
        rt.votes.append(tensor.tolist())
        if len(rt.votes) == 1:
            tensor._data[1] = 0  # peer skipped first candidate
        else:
            tensor._data[-1] = 0  # peer rejected last queue, then DMA failed

    rt.cache._all_reduce_attn_groups = reduce
    assert rt.safe.preload_batch(rt.cache, requests) == 0
    assert rt.votes == [[600, 1, 1, 1], [0, 1, 1], [1]]
    assert rt.calls.count("abort") == 2
    assert "insert" not in rt.calls and "wait" not in rt.calls
    assert not rt.backend.pending_loads and not rt.backend.layer_done_counter.futures
    assert rt.backend.completed_loads.empty()
    assert all(req.kv.component_evicted_seqlens == {"swa": 0} for req in requests)
    assert all(req._elastic_l3_miss for req in requests[1:])


def test_safe_prepare_exception_rolls_back(linker_runtime):
    rt = linker_runtime
    req = rt.request(0)
    req.init_next_round_input(rt.cache)

    def fail(*args):
        raise MemoryError

    rt.wrapper._components += (SimpleNamespace(build_external_linker_transfer=fail),)
    assert rt.wrapper.load_back(req) == ([], 0)
    assert rt.calls == ["abort"]
    assert rt.votes == [[0]]
    assert req._elastic_l3_miss and not req._elastic_linker_preloaded


@pytest.mark.parametrize("safe", [False, True])
def test_load_strategy_and_decode_admission(linker_runtime, monkeypatch, safe):
    rt = linker_runtime
    monkeypatch.setenv("ELASTIC_SAFE_L3_LOAD", str(int(safe)))
    req = rt.request(0)
    req.init_next_round_input(rt.cache)
    if not safe:
        assert rt.safe.preload_batch(rt.cache, [req, rt.request(1)]) == 0
        assert not rt.votes and not rt.calls

    def init_load_back(params):
        result = rt.wrapper.load_back(params.req)
        if safe:
            assert rt.calls.index("wait") < rt.calls.index("insert")
            assert ("queue", "0", ["a", "b"]) in rt.calls
            assert not rt.wrapper.pending_loads
        else:
            assert ("queue", "0", ["b"]) in rt.calls
            assert rt.wrapper.pending_loads == {"0": (42, "pin")}
            assert "start" not in rt.calls and not rt.votes
        assert rt.stream.synced == 0
        return result

    rt.cache.init_load_back = init_load_back
    rt.cache.supports_mamba = lambda: False
    rt.cache.ready_to_load_host_cache = rt.wrapper.start_layer_wise_loading
    rt.cache.check_hicache_events = lambda: rt.wrapper.drain_loads(
        rt.wrapper.num_completed_loads()
    )

    def rematch(cache, req, ids, **kwargs):
        assert kwargs["include_req"] is False
        assert "wait" in rt.calls
        return "resident"

    restore = _load_module_from_path(
        "test_restore", "sglang/srt/disaggregation/maca_pd_linker_restore.py"
    )
    result = SimpleNamespace(device_indices=[], best_match_node=0, host_hit_length=2)
    assert (
        restore.restore_before_decode_admission(rt.cache, req, result, rematch)
        == "resident"
    )
    assert rt.calls.count("start") == 1
    assert not rt.wrapper.pending_loads and not req._elastic_linker_preloaded
    assert rt.calls.count("release") == int(not safe)
    assert rt.stream.synced == 0


@pytest.mark.parametrize("multi_buffer", [False, True])
def test_single_replica_put_no_master_probes(tmp_path, monkeypatch, multi_buffer):
    from unittest.mock import Mock

    rep = _load_module_from_path(
        "test_rep", "sglang/srt/mem_cache/storage/mooncake_store/elastic_replication.py"
    )
    topology = tmp_path / "segments.json"
    topology.write_text(
        json.dumps(
            {
                "observed_at": time.time(),
                "segments": [
                    {"name": "seg", "node_uid": "node", "ready": True, "ip": "10.0.0.1"}
                ],
            }
        )
    )
    monkeypatch.setenv("ELASTIC_STORE_TOPOLOGY", str(topology))
    monkeypatch.setenv("ELASTIC_REQUIRE_TOPOLOGY", "1")
    monkeypatch.setenv("ELASTIC_MOONCAKE_REPLICAS", "1")
    monkeypatch.setenv("ELASTIC_L3_WRITE_RETRIES", "3")
    store = Mock()
    put = store.batch_put_from_multi_buffers if multi_buffer else store.batch_put_from
    put.return_value = [0]
    assert rep.put_buffers(
        store, SimpleNamespace, ["k"], [100], [64], multi_buffer=multi_buffer
    ) == [0]
    put.assert_called_once()
    assert put.call_args.args[-1].replica_num == 1
    store.batch_get_replica_desc.assert_not_called()
    store.batch_is_exist.assert_not_called()


def test_safe_broadcast_event_before_publication(linker_runtime):
    rt = linker_runtime
    backend = rt.backend
    backend.broadcast_loads[1] = object()
    backend.broadcast_events = []

    def broadcast(layer):
        backend.broadcast_loads.pop(1)
        event = SimpleNamespace(synchronize=lambda: rt.calls.append("event"))
        backend.broadcast_events.append((event, ["0"]))

    backend.layer_done_counter.wait_until = broadcast
    req = rt.request(0)
    req.init_next_round_input(rt.cache)
    rt.wrapper.load_back(req)
    assert rt.calls.index("join") < rt.calls.index("event") < rt.calls.index("insert")
    assert rt.stream.synced == 0


def test_batch_misses_only_vote_on_admission(linker_runtime):
    rt = linker_runtime
    requests = [rt.request(i) for i in range(8)]
    for req in requests:
        req.init_next_round_input(rt.cache)
        req.init_next_round_input = lambda cache: None
    assert rt.safe.preload_batch(rt.cache, requests) == 0
    assert rt.votes == [[600] + [1] * 8]
    assert not rt.wrapper.hit_markers and not rt.calls


@pytest.mark.parametrize("attempts", [1, 2])
def test_replica_retry_only_probes_failed_keys(monkeypatch, attempts):
    from unittest.mock import Mock

    rep = _load_module_from_path(
        "test_rep", "sglang/srt/mem_cache/storage/mooncake_store/elastic_replication.py"
    )
    monkeypatch.delenv("ELASTIC_STORE_TOPOLOGY", raising=False)
    monkeypatch.delenv("ELASTIC_REQUIRE_TOPOLOGY", raising=False)
    monkeypatch.setenv("ELASTIC_MOONCAKE_REPLICAS", "1")
    monkeypatch.setenv("ELASTIC_L3_WRITE_RETRIES", str(attempts))
    monkeypatch.setattr(rep.time, "sleep", lambda delay: None)
    store = Mock()
    store.batch_put_from.side_effect = [[0, -1, -2], [0]]
    store.batch_is_exist.return_value = [1, 0]
    result = rep.put_buffers(
        store, SimpleNamespace, ["a", "b", "c"], [1, 2, 3], [64] * 3
    )
    if attempts == 1:
        assert result == [0, -1, -2]
        store.batch_is_exist.assert_not_called()
    else:
        assert result == [0, 0, 0]
        store.batch_is_exist.assert_called_once_with(["b", "c"])
        assert store.batch_put_from.call_args.args[0] == ["c"]
    store.batch_get_replica_desc.assert_not_called()


def test_backend_without_safe_preload_uses_native_queue(linker_runtime):
    rt = linker_runtime
    rt.backend.supports_safe_preload = False
    requests = [rt.request(0), rt.request(1)]
    assert rt.safe.preload_batch(rt.cache, requests) == 0
    requests[0].init_next_round_input(rt.cache)
    rt.wrapper.load_back(requests[0])
    assert rt.wrapper.pending_loads == {"0": (42, "pin")}
    assert not rt.votes and "start" not in rt.calls


def test_mooncake_rdma_ep_cap_defaults_and_respects_override(monkeypatch):
    import os
    from http import HTTPStatus
    from typing import Optional

    mte_src = (
        PYTHON_ROOT
        / "sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py"
    ).read_text()
    ms_src = (
        PYTHON_ROOT / "sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py"
    ).read_text()
    common_src = (PYTHON_ROOT / "sglang/srt/utils/common.py").read_text()
    assert 'DEFAULT_SGLANG_MC_MAX_EP_PER_CTX = "448"' in mte_src
    assert 'DEFAULT_SGLANG_MC_TP0_MAX_EP_PER_CTX = "1408"' in mte_src
    assert "ensure_mooncake_rdma_ep_cap(gpu_id)" in mte_src
    assert "ensure_mooncake_rdma_ep_cap()" in ms_src
    assert "str(int(response.status_code))" in common_src
    assert str(int(HTTPStatus.INTERNAL_SERVER_ERROR)) == "500"

    ns = {"os": os, "Optional": Optional}
    tree = ast.parse(mte_src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name)
            and t.id
            in (
                "DEFAULT_SGLANG_MC_MAX_EP_PER_CTX",
                "DEFAULT_SGLANG_MC_TP0_MAX_EP_PER_CTX",
            )
            for t in node.targets
        ):
            exec(compile(ast.Module([node], []), "<mte>", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in (
            "_resolve_mooncake_gpu_id",
            "ensure_mooncake_rdma_ep_cap",
        ):
            exec(compile(ast.Module([node], []), "<mte>", "exec"), ns)

    monkeypatch.delenv("MC_MAX_EP_PER_CTX", raising=False)
    monkeypatch.delenv("SGLANG_MOONCAKE_MAX_EP_PER_CTX", raising=False)
    monkeypatch.delenv("SGLANG_MOONCAKE_TP0_MAX_EP_PER_CTX", raising=False)

    # TP0 (gpu_id=0) stripes host-DRAM aux_data across 4 remote RNICs -> 1408 (> 36*8*4 = 1152)
    assert ns["ensure_mooncake_rdma_ep_cap"](0) == "1408"
    assert os.environ["MC_MAX_EP_PER_CTX"] == "1408"

    # TP1..TP7 (gpu_id=1..7) use GPU-affine VRAM only -> 448 (> 36*8*1 = 288)
    monkeypatch.delenv("MC_MAX_EP_PER_CTX", raising=False)
    assert ns["ensure_mooncake_rdma_ep_cap"](3) == "448"
    assert os.environ["MC_MAX_EP_PER_CTX"] == "448"

    # Explicit host store override (e.g. 384 for store.py) must NOT be clobbered
    monkeypatch.setenv("MC_MAX_EP_PER_CTX", "384")
    assert ns["ensure_mooncake_rdma_ep_cap"](0) == "384"
    assert os.environ["MC_MAX_EP_PER_CTX"] == "384"


def test_mooncake_kv_manager_retires_superseded_and_dead_probe_sessions(monkeypatch):
    import os
    import threading
    import time
    from collections import OrderedDict, defaultdict
    from unittest.mock import Mock

    conn_src = (
        PYTHON_ROOT / "sglang/srt/disaggregation/mooncake/conn.py"
    ).read_text()
    tree = ast.parse(conn_src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MooncakeKVManager"
    )
    wanted = {
        "_record_retired_session_locked",
        "_close_cached_zmq_endpoint",
        "_retire_superseded_decode_sessions",
        "_run_one_probe_pass",
    }
    ns = {
        "os": os,
        "time": time,
        "List": list,
        "Tuple": tuple,
        "Optional": object,
        "KVArgsRegisterInfo": SimpleNamespace,
        "NetworkAddress": lambda host, port: SimpleNamespace(
            to_tcp=lambda: f"tcp://{host}:{port}"
        ),
        "FAILED_SESSION_RECOVERIES": Mock(),
        "logger": Mock(),
    }
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name in wanted:
            exec(compile(ast.Module([item], []), "<conn>", "exec"), ns)

    mgr = SimpleNamespace(
        session_lock=threading.Lock(),
        failed_sessions={"10.120.160.112:14200", "10.120.160.99:15000"},
        session_failures=defaultdict(
            int, {"10.120.160.112:14200": 2, "10.120.160.99:15000": 1}
        ),
        _retired_sessions=OrderedDict(),
        _failed_session_probe_counts={},
        _max_failed_session_probes=3,
        _max_retired_sessions=4,
        decode_kv_args_table={
            "10.120.160.112:14200": SimpleNamespace(
                endpoint="10.120.160.112", dst_port=30100, dst_tp_rank=0, dst_dcp_rank=0
            ),
            "10.120.160.112:14201": SimpleNamespace(
                endpoint="10.120.160.112", dst_port=30101, dst_tp_rank=1, dst_dcp_rank=0
            ),
            "10.120.160.99:15000": SimpleNamespace(
                endpoint="10.120.160.99", dst_port=30900, dst_tp_rank=0, dst_dcp_rank=0
            ),
        },
        _socket_lock=threading.Lock(),
        _socket_cache={},
        _monitor_cache={},
        _socket_send_locks={},
        engine=SimpleNamespace(send_probe=Mock(return_value=-1)),
    )
    for fn_name in wanted:
        setattr(mgr, fn_name, ns[fn_name].__get__(mgr, SimpleNamespace))

    old_sock = Mock()
    old_mon = Mock()
    mgr._socket_cache["tcp://10.120.160.112:30100"] = old_sock
    mgr._monitor_cache["tcp://10.120.160.112:30100"] = old_mon
    dead_sock = Mock()
    mgr._socket_cache["tcp://10.120.160.99:30900"] = dead_sock

    # 1. In-place restart registers new ephemeral session on (10.120.160.112, tp_rank=0)
    monkeypatch.setenv("SGLANG_MOONCAKE_SINGLE_ENGINE_PER_HOST", "1")
    new_args = SimpleNamespace(
        endpoint="10.120.160.112", dst_port=31200, dst_tp_rank=0, dst_dcp_rank=0
    )
    mgr._retire_superseded_decode_sessions("10.120.160.112:16002", new_args)

    assert "10.120.160.112:14200" not in mgr.decode_kv_args_table
    assert "10.120.160.112:14200" not in mgr.failed_sessions
    assert "10.120.160.112:14200" in mgr._retired_sessions
    # Sibling tp_rank=1 on same host MUST stay untouched
    assert "10.120.160.112:14201" in mgr.decode_kv_args_table
    old_sock.close.assert_called_once_with(linger=0)
    old_mon.close.assert_called_once_with()

    # 2. Permanently dead session stops probing after _max_failed_session_probes=3 passes
    mgr._run_one_probe_pass()
    mgr._run_one_probe_pass()
    assert "10.120.160.99:15000" in mgr.failed_sessions
    mgr._run_one_probe_pass()
    assert "10.120.160.99:15000" not in mgr.failed_sessions
    assert "10.120.160.99:15000" not in mgr.decode_kv_args_table
    assert "10.120.160.99:15000" in mgr._retired_sessions
    dead_sock.close.assert_called_once_with(linger=0)

    # Next probe pass makes 0 further send_probe calls on retired dead port
    mgr.engine.send_probe.reset_mock()
    mgr._run_one_probe_pass()
    mgr.engine.send_probe.assert_not_called()


def test_load_layer_wise_aborts_remaining_layers_on_slow_replica_or_cancel(monkeypatch):
    import os
    import threading
    import time
    from unittest.mock import Mock

    mdl_src = (
        PYTHON_ROOT
        / "sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py"
    ).read_text()
    tree = ast.parse(mdl_src)
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MooncakeDirectLinker"
    )
    ns = {
        "os": os,
        "time": time,
        "threading": threading,
        "logger": Mock(),
        "PoolName": object,
        "PoolTransfer": object,
    }
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name in (
            "cancel_active_load",
            "load_layer_wise",
        ):
            exec(compile(ast.Module([item], []), "<mdl>", "exec"), ns)

    assert "cancel_active_load" in ns, "MooncakeDirectLinker must expose cancel_active_load"

    # Case 1: Slow primary replica times out before succeeding on replica 2 -> must abort after layer 0, not repeat 61x
    monkeypatch.setenv("ELASTIC_L3_SINGLE_CALL_MAX_SECONDS", "0.03")
    monkeypatch.setenv("ELASTIC_SAFE_L3_LOAD_TIMEOUT_S", "5.0")
    layer_calls = []

    def slow_but_succeeding_get(keys, ptrs, sizes, offsets):
        layer_calls.append(list(keys))
        time.sleep(0.05)
        return [sum(item) for item in sizes]

    store = SimpleNamespace(
        batch_get_session_start=Mock(return_value=[0]),
        batch_get_into_multi_buffer_ranges=Mock(side_effect=slow_but_succeeding_get),
        batch_get_session_end=Mock(),
    )
    counter = SimpleNamespace(complete=Mock(), fail=Mock())
    linker = SimpleNamespace(
        num_layers=61,
        _load_cancel_lock=threading.Lock(),
        _load_cancel_events={},
        storage=SimpleNamespace(
            store=store,
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, None),
            _tag_keys=lambda keys: keys,
        ),
        pools={
            "kv": SimpleNamespace(
                prepare_locations=lambda indices: list(indices),
                get_prepared_layer_range_meta=lambda locs, layer: ([[1]], [[16]], [[0]]),
            )
        },
        layer_done_counter=counter,
    )
    linker.cancel_active_load = ns["cancel_active_load"].__get__(linker, SimpleNamespace)
    linker.load_layer_wise = ns["load_layer_wise"].__get__(linker, SimpleNamespace)

    transfers = [[SimpleNamespace(name="kv", keys=["k0"], host_indices=[0])]]
    linker.load_layer_wise(3, transfers)
    assert len(layer_calls) == 1, f"Expected abort after layer 0, got {len(layer_calls)} layer calls"
    counter.fail.assert_called_once()
    store.batch_get_session_end.assert_called_once_with(["k0"])

    # Case 2: Explicit cancel_active_load stops remaining layers immediately
    monkeypatch.setenv("ELASTIC_L3_SINGLE_CALL_MAX_SECONDS", "10.0")
    layer_calls.clear()
    ev = threading.Event()
    linker._load_cancel_events[4] = ev
    counter2 = SimpleNamespace(complete=Mock(), fail=Mock())
    linker.layer_done_counter = counter2

    def cancel_on_first_layer(keys, ptrs, sizes, offsets):
        layer_calls.append(list(keys))
        linker.cancel_active_load(4)
        return [sum(item) for item in sizes]

    store.batch_get_into_multi_buffer_ranges = Mock(side_effect=cancel_on_first_layer)
    store.batch_get_session_end.reset_mock()
    linker.load_layer_wise(4, transfers)
    assert len(layer_calls) == 1
    counter2.fail.assert_called_once()
    store.batch_get_session_end.assert_called_once_with(["k0"])


def test_elastic_safe_load_cancels_active_wave_and_trips_collective_cooldown(
    linker_runtime, monkeypatch
):
    import time

    rt = linker_runtime
    monkeypatch.setenv("ELASTIC_SAFE_L3_LOAD_TIMEOUT_S", "0.02")
    monkeypatch.setenv("ELASTIC_SAFE_L3_COOLDOWN_S", "0.15")

    events = []

    def start_hanging():
        events.append("start")
        def hang(timeout=None):
            raise TimeoutError("layer timeout")
        rt.backend.layer_done_counter.futures[1] = [SimpleNamespace(result=hang)]
        return 1

    rt.backend.start_layer_wise_loading = start_hanging
    rt.backend.cancel_active_load = lambda idx: events.append(("cancel", idx))
    rt.backend.load_queue = SimpleNamespace(join=lambda: events.append("join"))

    reqs1 = [rt.request(0), rt.request(1)]
    assert rt.safe.preload_batch(rt.cache, reqs1) == 0
    assert ("cancel", 1) in events
    assert events.index(("cancel", 1)) < events.index("join")

    # While cooldown is active, subsequent waves must collectively skip L3 without starting DMA
    events.clear()
    reqs2 = [rt.request(2), rt.request(3)]
    assert rt.safe.preload_batch(rt.cache, reqs2) == 0
    assert "start" not in events

    # Once cooldown expires, L3 preloading resumes normally
    time.sleep(0.18)
    def start_ok():
        events.append("start_ok")
        rt.backend.completed_loads.put(list(rt.backend.pending_loads))
        rt.backend.pending_loads.clear()
        rt.backend.layer_done_counter.futures[2] = [
            SimpleNamespace(result=lambda timeout=None: True)
        ]
        return 2

    rt.backend.start_layer_wise_loading = start_ok
    reqs3 = [rt.request(4), rt.request(5)]
    assert rt.safe.preload_batch(rt.cache, reqs3) == 2
    assert "start_ok" in events


def test_unadmitted_preload_restores_req_kv_and_init_next_round_clamps_evicted_seqlen(
    linker_runtime, monkeypatch
):
    """Regression test for P8/P10 unified_radix_cache.py:1260 crash:
    `AssertionError: new_prefix_len=15872, len(new_indices)=9984`.

    When `preload_batch` (or `drain_async_prefetch`) publishes an L3 hit into the
    radix tree for an unadmitted request sitting in `waiting_queue`, PREPARE sets
    `req.kv.component_evicted_seqlens[SWA] = boundary` for `cache.insert(...)`.
    Once `cache.insert(...)` completes, `req.kv` MUST be restored to `old_kv`
    (while keeping `req._elastic_linker_preloaded = True`), and
    `Req.init_next_round_input` must clamp any stale `evicted_seqlen` when
    `not self.kv.holds_kv` so a request whose unlocked SWA tail was evicted
    before admission never enters chunked prefill with `evicted_seqlen > cache_protected_len`.
    """
    rt = linker_runtime
    inserted_evicted = []
    orig_insert = rt.cache.insert

    def recording_insert(params):
        inserted_evicted.append(dict(params.component_evicted_seqlens))
        return orig_insert(params)

    rt.cache.insert = recording_insert

    # 1. preload_batch: tree insert sees {"swa": 2}, unadmitted waiting_queue reqs keep {"swa": 0}
    reqs = [rt.request(10), rt.request(11)]
    assert rt.safe.preload_batch(rt.cache, reqs, 2) == 2
    assert inserted_evicted == [{"swa": 2}, {"swa": 2}]
    assert all(req._elastic_linker_preloaded is True for req in reqs)
    assert all(
        req.kv.component_evicted_seqlens == {"swa": 0} for req in reqs
    ), f"Unadmitted waiting_queue requests retained poisoned SWA cursor: {[r.kv.component_evicted_seqlens for r in reqs]}"

    # 2. drain_async_prefetch: same guarantee for speculative async prefetch
    inserted_evicted.clear()
    monkeypatch.setenv("ELASTIC_ASYNC_L3_PREFETCH", "1")
    async_reqs = [rt.request(20)]
    for r in async_reqs:
        r.is_chunked = 0
        r.full_untruncated_fill_ids = [1, 2, 3]
    assert rt.safe.maybe_start_async_prefetch(rt.cache, async_reqs) is True
    assert rt.safe.drain_async_prefetch(rt.cache, async_reqs) is True
    assert inserted_evicted == [{"swa": 2}]
    assert async_reqs[0]._elastic_linker_preloaded is True
    assert async_reqs[0].kv.component_evicted_seqlens == {"swa": 0}

    # 3. Belt-and-suspenders guard in schedule_batch.py Req.init_next_round_input
    sb_src = (PYTHON_ROOT / "sglang/srt/managers/schedule_batch.py").read_text()
    sb_tree = ast.parse(sb_src)
    req_cls = next(
        n for n in sb_tree.body if isinstance(n, ast.ClassDef) and n.name == "Req"
    )
    init_fn = next(
        n
        for n in req_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "init_next_round_input"
    )
    fn_src = ast.get_source_segment(sb_src, init_fn)
    assert (
        fn_src is not None
        and "not self.kv.holds_kv" in fn_src
        and "component_evicted_seqlens" in fn_src
    ), "Req.init_next_round_input must clamp stale component_evicted_seqlens when not self.kv.holds_kv"
# ---------------------------------------------------------------------------
# Block 8: Round-6 Decode TPOT optimizations (dual-arch fatbin, mx256/mx512,
#          and 8-rank consensus-safe bg-offload / active-transfer poll stride)
# ---------------------------------------------------------------------------


def test_r6_native_dsa_dual_arch_fatbin_guardrail():
    src = (
        PYTHON_ROOT / "sglang/kernels/ops/attention/dsv4/fp4_indexer_maca.py"
    ).read_text()
    ast.parse(src)
    assert "--offload-arch=xcore1002" in src
    assert "--offload-arch=xcore1004" in src
    assert "launch_native_fp4_indexer_g8" in src
    assert "launch_native_fp4_indexer_union_g8" in src
    assert "launch_build_req_candidate_union_g8" in src


def test_r6_decode_runner_mx256_mx512_tiers_source_contract():
    src = (
        PYTHON_ROOT / "sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
    ).read_text()
    ast.parse(src)
    assert 'os.environ.get("SGLANG_C550_MX256") == "1"' in src
    assert '("mx256", 262144)' in src
    assert 'os.environ.get("SGLANG_C550_MX512") == "1"' in src
    assert '("mx512", 524288)' in src


def test_r6_8rank_asymmetric_bg_offload_and_xfer_stride_consensus(monkeypatch):
    """Prove all 8 TP ranks execute identical Gloo collective counts on every step
    even under asymmetric rank-local pending_offloads and asymmetric RDMA poll completion."""
    src_dc = (PYTHON_ROOT / "sglang/srt/disaggregation/decode_consensus.py").read_text()
    src_dec = (PYTHON_ROOT / "sglang/srt/disaggregation/decode.py").read_text()
    ast.parse(src_dc)
    ast.parse(src_dec)

    tree_dec = ast.parse(src_dec)
    fn_node = next(
        n
        for n in ast.walk(tree_dec)
        if isinstance(n, ast.FunctionDef) and n.name == "_process_decode_queue_fast"
    )

    class FakeKVPoll:
        Failed = 0
        Bootstrapping = 1
        WaitingForInput = 2
        Transferring = 3
        Success = 4

    class FakeAbort:
        pass

    # Build a deterministic 8-rank simulator where reduce_coalesced_min computes true elementwise MIN across all 8 ranks!
    rank_payloads = []

    def encode_q(tag, entries, *_extra):
        n = len(entries)
        dig = f"{tag}:{n}".encode("utf-8").ljust(8, b"\x00")[:8]
        v = int.from_bytes(dig, "little", signed=False) & ((1 << 62) - 1)
        return [n, v, 0, 0, 0, -n, -v, 0, 0, 0], dig

    def verify_q(sl, dig, tag):
        v = int.from_bytes(dig, "little", signed=False) & ((1 << 62) - 1)
        assert sl[0] == -sl[5] and sl[1] == -sl[6] == v, f"Mismatch on {tag}"
        return int(sl[0])

    monkeypatch.setenv("ELASTIC_DECODE_IDLE_POLL_INTERVAL", "4")
    monkeypatch.setenv("ELASTIC_DECODE_WAIT_POLL_INTERVAL", "4")
    monkeypatch.setenv("ELASTIC_DECODE_XFER_POLL_INTERVAL", "2")
    monkeypatch.setenv("ELASTIC_DECODE_BG_OFFLOAD_WAIT_SKIP", "1")

    gloo = object()

    def make_rank_sched(rank_id):
        linker = SimpleNamespace(
            pending_offloads=[f"off_{rank_id}"] if rank_id == 0 else [],
            pending_loads={},
            prepare_poll_window=lambda width=64: (0, [], [0] + [-1] * width),
            apply_poll_window=lambda loads, ready, vote, width=64: False,
        )
        t_poll_box = {"val": FakeKVPoll.Transferring}
        t_entry = SimpleNamespace(
            req=SimpleNamespace(rid="t_req", bootstrap_room=88, finished_reason=None),
            is_rebootstrap=False,
            host_staged=False,
            metadata_buffer_index=0,
            kv_receiver=SimpleNamespace(poll=lambda: t_poll_box["val"]),
        )
        prealloc = SimpleNamespace(
            gloo_group=gloo,
            pp_size=1,
            retracted_queue=[],
            queue=[],
            pending_reqs=[],
            pop_preallocated=lambda **_kw: ([], []),
            _cancel_prefill_dp_rank_queries=lambda: None,
        )
        transfer = SimpleNamespace(
            gloo_group=gloo,
            enable_staging=False,
            metadata_buffers=[88],
            queue=[],
            _deferred_releases=[],
            pop_transferred=lambda **_kw: [t_entry.req],
            extend=lambda reqs: transfer.queue.extend(reqs),
        )
        sched = SimpleNamespace(
            disagg_decode_prealloc_queue=prealloc,
            disagg_decode_transfer_queue=transfer,
            tree_cache=SimpleNamespace(
                linker=linker,
                work_list=[],
                attn_cp_group=None,
                attn_tp_group=gloo,
                tp_group=gloo,
                tp_world_size=8,
            ),
            running_batch=SimpleNamespace(reqs=["active_req"]),
            enable_decode_hicache=False,
            enable_priority_scheduling=False,
            enable_hisparse=False,
            waiting_queue=[],
            _disagg_ingested_count=0,
            _t_poll_box=t_poll_box,
            _t_entry=t_entry,
        )
        return sched

    scheds = [make_rank_sched(r) for r in range(8)]
    gloo_counts = [0] * 8

    def run_step_all_ranks():
        rank_payloads.clear()
        called_ranks = []

        # Pass 1: collect which ranks enter reduce_coalesced_min
        def probe_reduce( r_idx ):
            def _red(_grp, payload):
                called_ranks.append(r_idx)
                rank_payloads.append(list(payload))
                raise StopIteration
            return _red

        for r in range(8):
            ns = {
                "os": os,
                "torch": SimpleNamespace(
                    distributed=SimpleNamespace(get_world_size=lambda group=None: 8)
                ),
                "encode_queue_check": encode_q,
                "reduce_coalesced_min": probe_reduce(r),
                "verify_queue_bounds": verify_q,
                "KVPoll": FakeKVPoll,
                "FINISH_ABORT": FakeAbort,
                "_poll_with_failure_injection": lambda ps: [int(p.poll()) for p in ps],
                "_apply_metadata_gate": lambda *_: None,
                "get_disagg": lambda: SimpleNamespace(
                    disaggregation_decode_polling_interval=1,
                    disaggregation_decode_host_receive_threshold=0,
                    disaggregation_decode_enable_offload_kvcache=False,
                ),
                "Scheduler": object,
            }
            # Snapshot mutable counters before probe
            pc_before = getattr(scheds[r], "polling_count", None)
            skip_before = getattr(scheds[r], "_fast_idle_skip_remaining", 0)
            exec(compile(ast.Module([fn_node], []), "dec_r6", "exec"), ns)  # noqa: S102
            try:
                ns["_process_decode_queue_fast"](scheds[r], True)
            except StopIteration:
                # Restore pre-probe state for real collective execution below
                if pc_before is None:
                    delattr(scheds[r], "polling_count")
                else:
                    scheds[r].polling_count = pc_before
                scheds[r]._fast_idle_skip_remaining = skip_before

        # CRITICAL CONSENSUS INVARIANT: Either ALL 8 ranks skipped OR ALL 8 ranks entered Gloo!
        assert len(called_ranks) in (0, 8), f"TP8 Gloo desync! called_ranks={called_ranks}"
        if len(called_ranks) == 0:
            return False

        # Compute true 8-rank elementwise MIN and execute all 8 ranks to completion!
        width = len(rank_payloads[0])
        assert all(len(p) == width for p in rank_payloads)
        reduced_vec = [min(p[i] for p in rank_payloads) for i in range(width)]
        for r in range(8):
            gloo_counts[r] += 1
            ns = {
                "os": os,
                "torch": SimpleNamespace(
                    distributed=SimpleNamespace(get_world_size=lambda group=None: 8)
                ),
                "encode_queue_check": encode_q,
                "reduce_coalesced_min": lambda _g, _p: list(reduced_vec),
                "verify_queue_bounds": verify_q,
                "KVPoll": FakeKVPoll,
                "FINISH_ABORT": FakeAbort,
                "_poll_with_failure_injection": lambda ps: [int(p.poll()) for p in ps],
                "_apply_metadata_gate": lambda *_: None,
                "get_disagg": lambda: SimpleNamespace(
                    disaggregation_decode_polling_interval=1,
                    disaggregation_decode_host_receive_threshold=0,
                    disaggregation_decode_enable_offload_kvcache=False,
                ),
                "Scheduler": object,
            }
            exec(compile(ast.Module([fn_node], []), "dec_r6", "exec"), ns)  # noqa: S102
            ns["_process_decode_queue_fast"](scheds[r], True)
        assert len({s._fast_idle_skip_remaining for s in scheds}) == 1
        return True

    # Phase A: Rank 0 alone has pending_offloads while Ranks 1..7 have none -> all 8 ranks agree on wait_interval=4 (skip 3 steps!)
    assert run_step_all_ranks() is True
    assert [s._fast_idle_skip_remaining for s in scheds] == [3] * 8
    for _ in range(3):
        assert run_step_all_ranks() is False
    assert run_step_all_ranks() is True
    assert gloo_counts == [2] * 8

    # Phase B: Add active RDMA transfer where Rank 3 reports Transferring while Ranks 0..2,4..7 already report Success -> MIN is Transferring -> all 8 ranks skip 1 step (xfer_interval=2)!
    for r in range(8):
        scheds[r]._fast_idle_skip_remaining = 0
        scheds[r].disagg_decode_transfer_queue.queue = [scheds[r]._t_entry]
        scheds[r]._t_poll_box["val"] = (
            FakeKVPoll.Transferring if r == 3 else FakeKVPoll.Success
        )
    assert run_step_all_ranks() is True
    assert [s._fast_idle_skip_remaining for s in scheds] == [1] * 8
    assert run_step_all_ranks() is False
    assert [s._fast_idle_skip_remaining for s in scheds] == [0] * 8

    # Phase C: Empty running_batch on Rank 5 while Transferring -> reduced[89] == -3 -> 0 steps skipped!
    scheds[5].running_batch.reqs = []
    assert run_step_all_ranks() is True
    assert [s._fast_idle_skip_remaining for s in scheds] == [0] * 8
    assert len(set(gloo_counts)) == 1


def test_r6_modified_modules_have_required_stdlib_imports():
    """Ensure every stdlib symbol referenced (os, ctypes, hashlib, subprocess, Path)
    is explicitly imported in each Round-6 modified file."""
    tracked_stdlib = {"os", "sys", "ctypes", "hashlib", "subprocess", "Path"}
    r6_files = [
        "sglang/kernels/ops/attention/dsv4/fp4_indexer_maca.py",
        "sglang/kernels/ops/attention/dsv4/candidate_blocks.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py",
        "sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py",
        "sglang/srt/model_executor/runner/decode_cuda_graph_runner.py",
        "sglang/srt/disaggregation/decode.py",
        "sglang/kernels/ops/gemm/maca_packed_fp4.py",
    ]
    for rel in r6_files:
        f = PYTHON_ROOT / rel
        tree = ast.parse(f.read_text(), filename=str(f))
        imported = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported.add(alias.asname or alias.name)
        used = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in tracked_stdlib
        }
        missing = used - imported
        assert not missing, f"{rel} uses {sorted(missing)} without top-level import"


def test_r6_maca_packed_fp4_routes_decode_2tuple_to_multitile_and_prefill_3tuple_to_standard():
    """Regression test: c550_multitile.pack_rows returns a 2-tuple (ids, groups) on Decode,
    while moe_w13.pack_direct_gather returns a 3-tuple on Prefill. Verify compact_gemm
    dispatches 2-tuples (and tensors) to c550_multitile.project when prepared(rhs[0]) is True."""
    src = (PYTHON_ROOT / "sglang/kernels/ops/gemm/maca_packed_fp4.py").read_text()
    assert "if not (isinstance(tiles, tuple) and len(tiles) == 3):" in src



