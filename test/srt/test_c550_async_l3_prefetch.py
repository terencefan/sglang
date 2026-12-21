"""CPU tests for speculative Mooncake reads with the real safe-load wrapper."""

import queue
import threading
import time
from concurrent.futures import Future

import pytest
from test_c550_prod_patches import linker_runtime  # noqa: F401


@pytest.fixture
def rt(linker_runtime, monkeypatch):  # noqa: F811
    monkeypatch.setenv("ELASTIC_ASYNC_L3_PREFETCH", "1")
    rt = linker_runtime
    rt.pages = set()
    component = rt.wrapper._components[0]
    build = component.build_external_linker_transfer
    update = component.update_external_linker_load

    def reserve(*args):
        transfer = build(*args)
        rt.pages.add(id(transfer))
        return transfer

    def release(phase, req, full, transfer, *args, **kwargs):
        if phase in ("abort", "commit"):
            rt.pages.remove(id(transfer))
        return update(phase, req, full, transfer, *args, **kwargs)

    component.build_external_linker_transfer = reserve
    component.update_external_linker_load = release
    yield rt
    assert not rt.pages
    assert not rt.backend.pending_loads
    assert getattr(rt.backend, "_async_prefetch", None) is None


def threaded_read(rt, fail=False):
    backend = rt.backend
    jobs = backend.load_queue = queue.Queue()
    counter = backend.layer_done_counter
    future = Future()

    def worker():
        rids = jobs.get()
        try:
            time.sleep(0.08)
            if fail:
                future.set_exception(OSError("L3 read failed"))
                time.sleep(0.01)  # worker cleanup still owns the pages
            else:
                future.set_result(None)
            backend.completed_loads.put(rids)
            rt.calls.append("worker done")
        finally:
            jobs.task_done()

    def start():
        counter.futures[1] = [future]
        jobs.put(list(backend.pending_loads))
        backend.pending_loads.clear()
        backend.load_thread = threading.Thread(target=worker, daemon=True)
        backend.load_thread.start()
        return 1

    backend.start_layer_wise_loading = start
    return future


def test_forward_overlaps_worker(rt):
    future = threaded_read(rt)
    req = rt.request(0)
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert not future.done() and "consume" not in rt.calls
    time.sleep(0.08)  # run_batch(N)
    start = time.monotonic()
    assert rt.safe.drain_async_prefetch(rt.cache, [req])
    assert time.monotonic() - start < 0.025
    assert not rt.safe.drain_async_prefetch(rt.cache)
    assert rt.calls.count("insert") == rt.calls.count("commit") == 1
    assert rt.calls.index("worker done") < rt.calls.index("insert")
    assert rt.backend.completed_loads.empty()
    assert req._elastic_linker_preloaded
    stats = rt.backend.stats
    assert stats["elastic_async_prefetches"] == 1
    assert stats["elastic_async_prefetch_aborts"] == 0
    assert stats["elastic_async_prefetch_overlap_ms"] >= 75
    assert 0 <= stats["elastic_async_prefetch_wait_ms"] < 25


@pytest.mark.parametrize("flag", [None, "0"])
def test_default_blocking(rt, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("ELASTIC_ASYNC_L3_PREFETCH")
    else:
        monkeypatch.setenv("ELASTIC_ASYNC_L3_PREFETCH", flag)
    waiting = [rt.request(0), rt.request(1)]
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, waiting)
    assert not rt.votes and not rt.calls
    assert rt.safe.preload_batch(rt.cache, waiting) == 2
    assert rt.votes == [[600, 1, 1], [1, 1], [1]]


def test_single_slot_and_no_double_load(rt):
    req, other = rt.request(0), rt.request(1)
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, [other])
    assert rt.calls.count("start") == 1 and "join" not in rt.calls
    assert rt.safe.drain_async_prefetch(rt.cache, [req])
    assert rt.safe.preload_batch(rt.cache, [req, other]) == 1
    req.init_next_round_input(rt.cache)  # simulate a stale marker
    assert rt.wrapper.load_back(req) == ([], 0)
    assert req._elastic_linker_preloaded
    assert rt.calls.count(("queue", "0", ["a", "b"])) == 1
    assert rt.calls.count("insert") == 2


def test_future_failure_joins_before_free_and_retries(rt):
    req = rt.request(0)
    start = rt.backend.start_layer_wise_loading
    threaded_read(rt, fail=True)
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert not rt.safe.drain_async_prefetch(rt.cache, [req])
    assert rt.calls.index("worker done") < rt.calls.index("abort")
    assert not rt.pages and "insert" not in rt.calls
    assert rt.backend.stats["elastic_load_failures"] == 1
    assert not rt.backend.layer_done_counter.futures
    assert rt.backend.completed_loads.empty()
    assert not req._elastic_l3_miss and req.kv.component_evicted_seqlens == {"swa": 0}
    rt.backend.start_layer_wise_loading = start
    req.init_next_round_input(rt.cache)
    rt.wrapper.load_back(req)
    assert req._elastic_linker_preloaded and rt.calls.count("insert") == 1


@pytest.mark.parametrize("mode", ["removed", "forced", "aborted", "to_finish"])
def test_cancel_drain(rt, mode):
    req = rt.request(0)
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    if mode in ("aborted", "to_finish"):
        setattr(req, mode, True)
    waiting = [rt.request(0)] if mode == "removed" else [req]
    assert not rt.safe.drain_async_prefetch(rt.cache, waiting, mode == "forced")
    assert rt.calls.index("join") < rt.calls.index("abort")
    assert "insert" not in rt.calls and "consume" not in rt.calls
    assert not rt.backend.layer_done_counter.futures
    assert rt.backend.completed_loads.empty()
    assert rt.backend.stats["elastic_async_prefetch_aborts"] == 1
    assert "elastic_load_failures" not in rt.backend.stats


def test_budget_and_empty_queue(rt):
    rt.cache.token_to_kv_pool_allocator.available_size = lambda: 3
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, [])
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, [rt.request(0)])
    assert rt.votes == [[1, 0], [1, 1], [0]]
    assert not rt.calls


@pytest.mark.parametrize("vote", [1, 2, 3, 4])
def test_peer_veto(rt, vote):
    def reduce(flags, op):
        rt.votes.append(flags.tolist())
        if len(rt.votes) == vote:
            flags._data[-1 if vote == 1 else 0] = 0

    rt.cache._all_reduce_attn_groups = reduce
    req = rt.request(0)
    started = rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert started == (vote == 4)
    if started:
        rt.backend.broadcast_loads[1] = object()
        assert not rt.safe.drain_async_prefetch(rt.cache, [req])
        assert not rt.backend.broadcast_loads
        assert not rt.backend.layer_done_counter.futures
    else:
        assert "start" not in rt.calls
    assert "insert" not in rt.calls and "consume" not in rt.calls
    assert rt.calls.count("abort") == int(vote >= 3)


def test_partial_start_failure_preserves_old_producer(rt):
    backend = rt.backend
    counter = backend.layer_done_counter
    counter.futures[0] = []

    def fail():
        counter.futures[1] = [Future()]
        backend.broadcast_loads[1] = object()
        raise RuntimeError("prepare_broadcast")

    backend.start_layer_wise_loading = fail
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [rt.request(0)])
    assert not rt.safe.drain_async_prefetch(rt.cache)
    assert counter.futures == {0: []}
    assert not backend.broadcast_loads
    assert backend.stats["elastic_load_failures"] == 1


def test_fault_store_restored_and_prefix_unpinned(rt, monkeypatch, tmp_path):
    monkeypatch.setenv("MUXI_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("ELASTIC_L3_LOAD_FAILURE_TEST", "1")
    (tmp_path / "inject-l3-load-failure").touch()
    original = rt.backend.storage.store
    req = rt.request(0)
    match = req.init_next_round_input

    def hit_with_prefix(cache):
        match(cache)
        marker = rt.wrapper.hit_markers[req.rid]
        rt.wrapper.hit_markers[req.rid] = type(marker)("key", ["a", "b"], 1)

    def start():
        future = Future()
        assert rt.backend.storage.store.batch_get_into_multi_buffer_ranges() == -600
        future.set_exception(RuntimeError("fault injection"))
        rt.backend.layer_done_counter.futures[1] = [future]
        return 1

    req.init_next_round_input = hit_with_prefix
    rt.backend.load_thread = threading.current_thread()
    rt.backend.start_layer_wise_loading = start
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert not rt.safe.drain_async_prefetch(rt.cache, [req])
    assert rt.backend.storage.store is original
    assert rt.calls.index("abort") < rt.calls.index("release")
    assert list(tmp_path.glob("l3-fallback-tp*.json"))


@pytest.mark.parametrize(
    "key,value", [("PD_ROLE", "decode"), ("ELASTIC_SAFE_L3_LOAD", "0")]
)
def test_role_and_safe_load_gates(rt, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, [rt.request(0)])
    assert not rt.calls and not rt.votes


def test_partial_allocation_failure(rt):
    from types import SimpleNamespace

    def oom(*args):
        raise MemoryError

    rt.wrapper._components += (SimpleNamespace(build_external_linker_transfer=oom),)
    req = rt.request(0)
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert rt.calls == ["abort"]
    assert not req._elastic_l3_miss
    assert rt.backend.stats["elastic_load_failures"] == 1


@pytest.mark.parametrize("target", ["prefix", "all", "other", "shutdown", "flush"])
def test_scheduler_control_messages(rt, target):
    """Exercise the scheduler's actual drain hook without loading GPU modules."""
    import ast
    from types import SimpleNamespace

    from test_c550_prod_patches import PYTHON_ROOT

    source = (PYTHON_ROOT / "sglang/srt/managers/scheduler.py").read_text()
    hook = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_drain_async_l3"
    )
    scope = {
        name: type(name, (), {})
        for name in ("AbortReq", "ShutdownReq", "FlushCacheReqInput")
    }
    exec(  # noqa: S102 - isolated scheduler method from this checkout
        compile(ast.Module(body=[hook], type_ignores=[]), "scheduler.py", "exec"), scope
    )
    req = rt.request(123)
    scheduler = SimpleNamespace(
        tree_cache=rt.cache, waiting_queue=[req], _async_l3_rid=req.rid
    )
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    if target in ("shutdown", "flush"):
        msg = scope["ShutdownReq" if target == "shutdown" else "FlushCacheReqInput"]()
    else:
        msg = scope["AbortReq"]()
        msg.abort_all = target == "all"
        msg.rid = "12" if target == "prefix" else "456"
    scope["_drain_async_l3"](scheduler, [msg])
    assert scheduler._async_l3_rid is None
    assert req._elastic_linker_preloaded == (target == "other")
    assert rt.calls.count("join") == 1


@pytest.fixture
def wave(rt, monkeypatch):
    monkeypatch.setenv("ELASTIC_ASYNC_L3_PREFETCH_MAX_SEQS", "4")
    return rt


def test_multi_cancel_and_coalesced_tail(wave):
    rt = wave
    waiting = [rt.request(i) for i in range(6)]
    assert rt.safe.maybe_start_async_prefetch(rt.cache, waiting)
    assert len(rt.backend._async_prefetch.loads) == 4
    assert len(rt.votes) == 3
    waiting[1].cancelled = True
    del waiting[2]
    assert rt.safe.drain_async_prefetch(rt.cache, waiting)
    assert rt.votes[-1] == [1, 1, 0, 0, 1]
    assert rt.calls.index("join") < rt.calls.index("abort")
    assert rt.calls.count("consume") == rt.calls.count("start") == 1
    assert rt.backend.stats["elastic_async_prefetch_batches"] == 1
    assert rt.backend.stats["elastic_async_prefetches"] == 2
    assert rt.backend.stats["elastic_async_prefetch_aborts"] == 2
    assert rt.safe.preload_batch(rt.cache, waiting) == 2
    assert rt.calls.count("start") == 2
    assert [x[1] for x in rt.calls if isinstance(x, tuple)] == list("012345")


@pytest.mark.parametrize(
    "fraction,cap,count",
    [
        ("0.85", "2", 2),
        ("0.5", "0", 2),
        ("0.19", "0", 0),
        ("0.86", "0", 0),
        ("0", "0", 0),
        ("0.85", "0", 4),
    ],
)
def test_wave_limits(wave, monkeypatch, fraction, cap, count):
    rt = wave
    monkeypatch.setenv("ELASTIC_ASYNC_L3_PREFETCH_HBM_FRACTION", fraction)
    monkeypatch.setenv("ELASTIC_ASYNC_L3_PREFETCH_TOKEN_BUDGET", cap)
    rt.cache.token_to_kv_pool_allocator.available_size = lambda: 10
    waiting = [rt.request(i) for i in range(6)]
    assert rt.safe.maybe_start_async_prefetch(rt.cache, waiting) == bool(count)
    assert rt.safe.drain_async_prefetch(rt.cache, waiting) == bool(count)
    assert rt.calls.count("insert") == count


def test_wave_veto_and_empty_rank(wave):
    rt = wave
    assert not rt.safe.maybe_start_async_prefetch(rt.cache, [])
    assert not rt.safe.preload_batch(rt.cache, [])
    assert rt.votes == [[500] + [0] * 4, [600] + [0] * 8]
    rt.votes.clear()

    def vote(flags, op):
        rt.votes.append(flags.tolist())
        if len(rt.votes) == 1:
            flags._data[1] = 0  # absent on a peer
        if len(rt.votes) == 2:
            flags._data[4] = 0  # mismatched device anchor
        if len(rt.votes) == 3:
            flags._data[2] = 0  # peer allocation failure

    rt.cache._all_reduce_attn_groups = vote
    waiting = [rt.request(i) for i in range(4)]
    assert rt.safe.maybe_start_async_prefetch(rt.cache, waiting)
    assert rt.safe.drain_async_prefetch(rt.cache, waiting)
    assert rt.calls.count("abort") == rt.calls.count("insert") == 1
    assert waiting[3]._elastic_linker_preloaded
    assert not waiting[2]._elastic_l3_miss


def test_wave_worker_failure_then_blocking_retry(wave):
    rt = wave
    original = rt.backend.start_layer_wise_loading
    threaded_read(rt, fail=True)
    waiting = [rt.request(i) for i in range(4)]
    assert rt.safe.maybe_start_async_prefetch(rt.cache, waiting)
    assert not rt.safe.drain_async_prefetch(rt.cache, waiting)
    assert rt.calls.index("worker done") < rt.calls.index("abort")
    assert rt.calls.count("abort") == 4 and not rt.pages
    assert all(not req._elastic_l3_miss for req in waiting)
    rt.backend.start_layer_wise_loading = original
    assert rt.safe.preload_batch(rt.cache, waiting) == 4


def test_owner_broadcast_ttl_and_invalidation(wave, monkeypatch):
    import torch

    rt = wave
    monkeypatch.setenv("ELASTIC_L3_LOOKUP_CACHE_TTL_MS", "2000")
    now = [10.0]
    monkeypatch.setattr(rt.safe.time, "monotonic", lambda: now[0])
    broadcasts, calls = [], []
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_global_rank", lambda group, i: 8, raising=False)
    monkeypatch.setattr(
        dist,
        "broadcast_object_list",
        lambda payload, **kw: broadcasts.append(payload[0]),
        raising=False,
    )
    linker = rt.backend
    linker.tp_group = object()
    linker._elastic_shared_lookup = linker.offload_owner = True
    linker._lookup_local = lambda rid, transfers: calls.append(rid) or [1, 3, 5]
    probes = [
        rt.safe.Probe(rt.request(i), "key", 0, ["a", "b", "c"], []) for i in range(4)
    ]
    for _ in range(2):
        assert rt.safe.probe_pages(rt.wrapper, probes) == [3] * 4
    assert len(calls) == 4 and len(broadcasts) == 2
    probes[0].hashes[-1] = "other"
    probes[1].key = "longer"
    probes[2].req.is_chunked = 1
    probes[3].req.cancelled = True
    rt.safe.probe_pages(rt.wrapper, probes)
    assert len(calls) == 8
    assert probes[2].req._elastic_l3_lookup is probes[3].req._elastic_l3_lookup is None
    now[0] += 2.1
    rt.safe.probe_pages(rt.wrapper, probes[:1])
    assert len(calls) == 9
    req = probes[0].req
    assert rt.safe.maybe_start_async_prefetch(rt.cache, [req])
    assert rt.safe.drain_async_prefetch(rt.cache, [req])
    assert req._elastic_l3_lookup is None


def test_deferred_sparse_lookup_wave(wave, monkeypatch):
    from types import SimpleNamespace as NS

    rt = wave
    # Exercise the real wrapper.match deferral; the fixture normally supplies
    # markers directly. LOOKUP transfer metadata owns no reserved pages.
    module = rt.wrapper.match.__globals__
    monkeypatch.setattr(
        module["LinkerTransferPhase"], "LOOKUP", "lookup", raising=False
    )
    rt.cache.tree_core.is_eagle = False
    rt.wrapper._tail_hashes = lambda *args: ["a", "b", "c"]
    component = rt.wrapper._components[0]
    reserve = component.build_external_linker_transfer
    component.build_external_linker_transfer = lambda phase, node, keys: (
        NS(name="kv", keys=keys) if phase == "lookup" else reserve(phase, node, keys)
    )
    rt.backend.lookup = lambda rid, transfers: [2, 3] if rid != "1" else []
    result = NS(device_indices=NS(numel=lambda: 0))
    key = NS(maybe_to_bigram_view=lambda eagle: ("key", False))
    waiting = [rt.request(i) for i in range(4)]
    for req in waiting:
        req.init_next_round_input = lambda tree, r=req: rt.wrapper.match(key, r, result)

    def vote(flags, op):
        rt.votes.append(flags.tolist())
        if len(rt.votes) == 3:
            flags._data[2::3] = [0] * 4  # peer cannot restore page 3

    rt.cache._all_reduce_attn_groups = vote
    assert rt.safe.maybe_start_async_prefetch(rt.cache, waiting)
    assert rt.safe.drain_async_prefetch(rt.cache, waiting)
    assert len(rt.votes) == 5
    assert rt.calls.count("insert") == 3
    assert rt.calls.count("start") == 1
    assert rt.wrapper._elastic_probes is None


def test_load_only_scan_uses_recent_rate(monkeypatch):
    import __future__
    import ast
    import os
    from types import SimpleNamespace as NS

    from test_c550_prod_patches import PYTHON_ROOT

    path = PYTHON_ROOT / "sglang/srt/managers/schedule_policy.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name
        in {"calc_priority", "_match_for_load_snapshot", "waiting_queue_prefix_matched"}
    ]
    calls = []
    scope = dict(
        os=os,
        CacheAwarePolicy=type("Aware", (), {}),
        CacheAgnosticPolicy=NS(FCFS="fcfs"),
        get_disagg=lambda: NS(disaggregation_mode="prefill"),
        match_prefix_for_req=lambda cache, req, include_req: calls.append(req),
    )
    exec(
        compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag),
        scope,
    )
    policy = NS(
        policy="fcfs",
        enable_priority_scheduling=False,
        tree_cache=NS(linker=object(), supports_fast_match_prefix=lambda: True),
        _determine_active_policy=lambda waiting: "fcfs",
    )
    policy._match_for_load_snapshot = lambda: scope["_match_for_load_snapshot"](policy)
    monkeypatch.setenv("PD_ROLE", "prefill")
    for flag in ["0", "1"]:
        monkeypatch.setenv("ELASTIC_L3_SKIP_LOAD_INQUIRY_LOOKUP", flag)
        scope["calc_priority"](policy, [1, 2])
        assert scope["waiting_queue_prefix_matched"](policy, [1, 2]) == (flag == "0")
    assert calls == [1, 2]


def test_nonowner_receives_boundary_without_rpc(wave, monkeypatch):
    import torch

    rt = wave
    monkeypatch.setenv("ELASTIC_L3_LOOKUP_CACHE_TTL_MS", "2000")
    linker = rt.backend
    linker._elastic_shared_lookup = True
    linker.offload_owner = False
    linker.tp_group = object()
    linker._lookup_local = lambda *args: pytest.fail("non-owner made an RPC")
    probe = rt.safe.Probe(rt.request(0), "key", 0, ["a", "b"], [])
    monkeypatch.setattr(
        torch.distributed, "get_global_rank", lambda group, i: 16, raising=False
    )

    def receive(payload, src, group):
        assert src == 16 and group is linker.tp_group
        payload[0] = [2]

    monkeypatch.setattr(
        torch.distributed, "broadcast_object_list", receive, raising=False
    )
    assert rt.safe.probe_pages(rt.wrapper, [probe]) == [2]


def test_wave_pins_survive_peer_cancel(wave):
    rt = wave
    waiting = [rt.request(i) for i in range(4)]
    for req in waiting:
        match = req.init_next_round_input

        def with_prefix(cache, r=req, original=match):
            original(cache)
            hit = rt.wrapper.hit_markers[r.rid]
            rt.wrapper.hit_markers[r.rid] = type(hit)("key", ["a", "b"], 1)

        req.init_next_round_input = with_prefix

    def vote(flags, op):
        rt.votes.append(flags.tolist())
        if len(rt.votes) == 4:
            flags._data[2] = 0

    rt.cache._all_reduce_attn_groups = vote
    assert rt.safe.maybe_start_async_prefetch(rt.cache, waiting)
    assert "release" not in rt.calls
    assert rt.safe.drain_async_prefetch(rt.cache, waiting)
    assert rt.calls.count("release") == 4
    assert rt.calls.index("join") < rt.calls.index("abort") < rt.calls.index("release")
    assert not waiting[1]._elastic_linker_preloaded and not waiting[1]._elastic_l3_miss
    assert rt.calls.count("insert") == 3


def test_bootstrap_queue_idle_prefetch_and_drain(wave, monkeypatch):
    """Exercise Scheduler's real bootstrap-queue idle prefetch and drain hooks."""
    import __future__

    import ast
    import os
    from types import SimpleNamespace

    from test_c550_prod_patches import PYTHON_ROOT

    source = (PYTHON_ROOT / "sglang/srt/managers/scheduler.py").read_text()
    wanted = {
        "_drain_async_l3",
        "_async_l3_candidates",
        "_maybe_start_async_l3_idle",
    }
    hooks = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(hooks) == 3
    disagg_mode = SimpleNamespace(PREFILL="prefill", DECODE="decode")
    scope = {
        "os": os,
        "DisaggregationMode": disagg_mode,
        "get_parallel": lambda: SimpleNamespace(enable_prefill_cp=True, pp_size=1),
        **{
            name: type(name, (), {})
            for name in ("AbortReq", "ShutdownReq", "FlushCacheReqInput")
        },
    }
    exec(  # noqa: S102
        compile(
            ast.Module(body=hooks, type_ignores=[]),
            "scheduler.py",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )

    rt = wave
    req0 = rt.request(10)
    req1 = rt.request(20)
    sched = SimpleNamespace(
        tree_cache=rt.cache,
        waiting_queue=[],
        disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[req0, req1]),
        is_generation=True,
        disaggregation_mode="prefill",
        gracefully_exit=False,
        _async_l3_rid=None,
        _idle_async_l3_probed_sig=None,
    )
    sched._async_l3_candidates = lambda: scope["_async_l3_candidates"](sched)

    assert scope["_maybe_start_async_l3_idle"](sched)
    assert sched._async_l3_rid == req0.rid
    assert len(rt.backend._async_prefetch.loads) == 2

    abort_msg = scope["AbortReq"]()
    abort_msg.abort_all = False
    abort_msg.rid = req1.rid
    scope["_drain_async_l3"](sched, [abort_msg])
    assert sched._async_l3_rid is None
    assert req0._elastic_linker_preloaded
    assert not req1._elastic_linker_preloaded

    del sched.disagg_prefill_bootstrap_queue.queue[1]
    votes_before = len(rt.votes)
    assert not scope["_maybe_start_async_l3_idle"](sched)
    assert len(rt.votes) == votes_before

    req2 = rt.request(30)
    sched.disagg_prefill_bootstrap_queue.queue.append(req2)
    assert scope["_maybe_start_async_l3_idle"](sched)
    assert sched._async_l3_rid == req2.rid
    scope["_drain_async_l3"](sched)
    assert req2._elastic_linker_preloaded


def test_linker_mla_dedup_packed_multilayer_broadcast():
    """Verify multi-layer + multi-pool packing matches per-layer data byte-for-byte."""
    import __future__

    import ast
    from types import SimpleNamespace

    import torch
    from test_c550_prod_patches import PYTHON_ROOT

    src = (
        PYTHON_ROOT / "sglang/srt/mem_cache/unified_cache/linker_mla_dedup.py"
    ).read_text()
    cls_node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "LinkerMLADedupBroadcaster"
    )
    fn_node = next(
        item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef) and item.name == "broadcast_loaded_layers"
    )
    bcast_payloads = []

    def fake_bcast(tensor, src, group):
        bcast_payloads.append(tensor.clone())

    fake_dist = SimpleNamespace(broadcast=fake_bcast)
    fake_torch = SimpleNamespace(
        index_select=torch.index_select,
        distributed=fake_dist,
    )
    ns = {
        "torch": fake_torch,
        "device_module": SimpleNamespace(current_stream=lambda: "stream"),
    }
    exec(  # noqa: S102
        compile(
            ast.Module(body=[fn_node], type_ignores=[]),
            "linker_mla_dedup.py",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        ns,
    )
    broadcast_loaded_layers = ns["broadcast_loaded_layers"]

    torch.manual_seed(7)
    src_kv = [torch.randint(0, 256, (16, 128), dtype=torch.uint8) for _ in range(3)]
    src_idx = [torch.randint(0, 256, (16, 70), dtype=torch.uint8) for _ in range(3)]
    src_idx_pair = torch.randint(0, 256, (16, 36), dtype=torch.uint8)

    for cap, expected_bcasts in ((8192, 1), (420, 7)):
        bcast_payloads.clear()
        pools = {
            "KV": SimpleNamespace(layer_mapping={0: 0, 1: 1, 2: 2}),
            "IDX": SimpleNamespace(layer_mapping={0: (0, 3), 1: 1, 2: 2}),
        }
        src_obj = SimpleNamespace(
            is_src=True,
            src_global_rank=0,
            group="pg",
            pools=pools,
            buffers={
                "KV": [src_kv],
                "IDX": [[src_idx[0], src_idx[1], src_idx[2], src_idx_pair]],
            },
            kv_staging=torch.zeros(cap, dtype=torch.uint8),
        )
        src_indices_kv = torch.tensor([1, 5, 9, 12], dtype=torch.int64)
        src_indices_idx = torch.tensor([2, 4, 8, 15], dtype=torch.int64)
        broadcast_loaded_layers(
            src_obj,
            0,
            2,
            {"KV": (src_indices_kv, None), "IDX": (src_indices_idx, None)},
        )
        assert len(bcast_payloads) == expected_bcasts

        replay = iter(bcast_payloads)

        def recv_bcast(tensor, src, group, _it=replay):
            payload = next(_it)
            assert tensor.numel() == payload.numel()
            tensor.copy_(payload)

        fake_dist.broadcast = recv_bcast
        dst_kv = [torch.zeros((16, 128), dtype=torch.uint8) for _ in range(3)]
        dst_idx = [torch.zeros((16, 70), dtype=torch.uint8) for _ in range(3)]
        dst_idx_pair = torch.zeros((16, 36), dtype=torch.uint8)
        dst_obj = SimpleNamespace(
            is_src=False,
            src_global_rank=0,
            group="pg",
            pools=pools,
            buffers={
                "KV": [dst_kv],
                "IDX": [[dst_idx[0], dst_idx[1], dst_idx[2], dst_idx_pair]],
            },
            kv_staging=torch.zeros(cap, dtype=torch.uint8),
        )
        dst_indices_kv = torch.tensor([14, 3, 7, 0], dtype=torch.int64)
        dst_indices_idx = torch.tensor([11, 6, 1, 13], dtype=torch.int64)
        broadcast_loaded_layers(
            dst_obj,
            0,
            2,
            {"KV": (dst_indices_kv, None), "IDX": (dst_indices_idx, None)},
        )
        for layer in range(3):
            assert torch.equal(
                dst_kv[layer][dst_indices_kv], src_kv[layer][src_indices_kv]
            )
            assert torch.equal(
                dst_idx[layer][dst_indices_idx], src_idx[layer][src_indices_idx]
            )
        assert torch.equal(
            dst_idx_pair[dst_indices_idx], src_idx_pair[src_indices_idx]
        )
        fake_dist.broadcast = fake_bcast


def test_mooncake_linker_digest_min_allreduce_and_multilayer_dispatch():
    """Verify 4-int64 MIN digest check and multi-layer broadcast dispatch."""
    import __future__

    import ast
    import hashlib
    import queue
    from types import SimpleNamespace

    import torch
    from test_c550_prod_patches import PYTHON_ROOT

    src = (
        PYTHON_ROOT
        / "sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py"
    ).read_text()
    cls_node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "MooncakeDirectLinker"
    )
    fns = [
        item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef)
        and item.name in ("start_layer_wise_loading", "_broadcast_loaded_layers")
    ]
    mismatch = False
    reduces = []

    def fake_all_reduce(vec, op, group):
        reduces.append((vec.tolist(), op, group))
        if mismatch:
            vec[1] -= 1

    ns = {
        "hashlib": hashlib,
        "torch": SimpleNamespace(
            tensor=torch.tensor,
            cat=torch.cat,
            int64=torch.int64,
            distributed=SimpleNamespace(
                all_reduce=fake_all_reduce,
                ReduceOp=SimpleNamespace(MIN="MIN"),
            ),
        ),
        "logger": SimpleNamespace(warning=lambda *a, **kw: None),
        "device_module": SimpleNamespace(
            current_stream=lambda: SimpleNamespace(wait_event=lambda e: None),
            Event=lambda: SimpleNamespace(record=lambda: None),
        ),
    }
    exec(  # noqa: S102
        compile(
            ast.Module(body=fns, type_ignores=[]),
            "mooncake_direct_linker.py",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        ns,
    )

    calls = []
    broadcaster = SimpleNamespace(
        is_src=True,
        prepare_broadcast=lambda d, s: "prep",
        broadcast_loaded_layer=lambda l, p: calls.append(("single", l, p)),
        broadcast_loaded_layers=lambda f, t, p: calls.append(("multi", f, t, p)),
    )
    transfer = SimpleNamespace(
        name="KV", keys=["k1"], host_indices=torch.tensor([1, 2])
    )
    linker = SimpleNamespace(
        mla_broadcaster=broadcaster,
        tp_group="tp_pg",
        pending_loads={"r1": [transfer]},
        freeze_gc_once=lambda: None,
        layer_done_counter=SimpleNamespace(
            update_producer=lambda: 5, complete=lambda i, l: None
        ),
        num_layers=4,
        broadcast_loads={},
        broadcast_events=[],
        load_queue=queue.Queue(),
        stats={"load": 0},
    )
    assert ns["start_layer_wise_loading"](linker) == 5
    assert len(reduces) == 1
    assert 5 in linker.broadcast_loads

    ns["_broadcast_loaded_layers"](linker, 5, 0)
    ns["_broadcast_loaded_layers"](linker, 5, 3)
    assert calls == [("single", 0, "prep"), ("multi", 1, 3, "prep")]
    assert 5 not in linker.broadcast_loads

    mismatch = True
    linker.pending_loads = {"r2": [transfer]}
    assert ns["start_layer_wise_loading"](linker) == 5
    assert 5 not in linker.broadcast_loads


def test_prefill_idle_hicache_poll_skip_and_vendor_fp4_gates(monkeypatch):
    """Verify lockstep idle poll throttling and vendor_fp4 / _compact_tile_m gates."""
    import __future__

    import ast
    import os
    from types import SimpleNamespace

    from test_c550_prod_patches import PYTHON_ROOT

    source = (PYTHON_ROOT / "sglang/srt/managers/scheduler.py").read_text()
    fn_node = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_process_hicache_events"
    )
    ns = {
        "os": os,
        "DisaggregationMode": SimpleNamespace(PREFILL="prefill", DECODE="decode"),
        "get_memory": lambda: SimpleNamespace(enable_flexkv=False),
    }
    exec(  # noqa: S102
        compile(
            ast.Module(body=[fn_node], type_ignores=[]),
            "scheduler.py",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        ns,
    )
    polls = []
    sched = SimpleNamespace(
        enable_hierarchical_cache=False,
        enable_unified_cache_external_linker=True,
        enable_lmcache=False,
        enable_hicache_storage=False,
        disaggregation_mode="prefill",
        waiting_queue=[],
        chunked_req=None,
        running_batch=SimpleNamespace(is_empty=lambda: True),
        last_batch=None,
        tree_cache=SimpleNamespace(check_hicache_events=lambda: polls.append(1)),
    )
    for _ in range(65):
        ns["_process_hicache_events"](sched)
    assert len(polls) == 2
    assert sched._idle_hicache_poll_ticks == 65

    sched.waiting_queue = ["req"]
    ns["_process_hicache_events"](sched)
    assert len(polls) == 3
    assert sched._idle_hicache_poll_ticks == 0

    from test_c550_prod_patches import _load_module_from_path

    moe_w13 = _load_module_from_path(
        "sglang_test_moe_w13", "sglang/srt/c550/moe_w13.py"
    )
    maca_packed_fp4 = _load_module_from_path(
        "sglang_test_maca_packed_fp4", "sglang/kernels/ops/gemm/maca_packed_fp4.py"
    )

    monkeypatch.delenv("ELASTIC_PREFILL_MOE_TILE_M", raising=False)
    assert maca_packed_fp4._compact_tile_m(4096) == 16
    monkeypatch.setenv("ELASTIC_PREFILL_MOE_TILE_M", "128")
    assert maca_packed_fp4._compact_tile_m(256) == 16
    assert maca_packed_fp4._compact_tile_m(4096) == 128
    monkeypatch.setenv("ELASTIC_PREFILL_MOE_TILE_M", "auto")
    assert maca_packed_fp4._compact_tile_m(4096) == 32
    assert maca_packed_fp4._compact_tile_m(16384) == 64
    assert maca_packed_fp4._compact_tile_m(32768) == 128

    monkeypatch.setenv("ELASTIC_PREFILL_MOE_VENDOR_FP4", "1")
    monkeypatch.setenv("ELASTIC_PREFILL_MOE_DIRECT_GATHER", "1")
    monkeypatch.setenv("ELASTIC_PREFILL_VENDOR_FP4_SO", "/nonexistent/vendor_fp4.so")
    monkeypatch.setattr(moe_w13, "_LIB_FP4", None)
    assert not moe_w13.vendor_fp4_available()
