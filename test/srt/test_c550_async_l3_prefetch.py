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
