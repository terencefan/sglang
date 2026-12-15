"""CPU tests of the production Decode poll sites, wrapper and radix event loop."""

import ast
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import Barrier, Event
from types import SimpleNamespace as NS

import pytest
from test_c550_prod_patches import PYTHON_ROOT, linker_runtime  # noqa: F401


def method(path, name, owner=None, **env):
    source = PYTHON_ROOT / "sglang/srt" / path
    tree = ast.parse(source.read_text())
    if owner:
        tree = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner
        )
    (node,) = (
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    env["torch"] = sys.modules["torch"]
    exec("from __future__ import annotations\n" + ast.unparse(node), env)  # noqa: S102
    return env[name]


@pytest.fixture
def ranks(linker_runtime, monkeypatch):  # noqa: F811
    torch = sys.modules["torch"]
    torch.int = torch.int32
    torch.__version__ = "metax"
    monkeypatch.setenv("ELASTIC_DECODE_L3_RESTORE", "0")
    monkeypatch.setenv("SGLANG_METAX_PD_DIRECT_LINKER_RESTORE", "0")
    monkeypatch.setenv("PD_ROLE", "decode")
    poll = method("mem_cache/unified_radix_cache.py", "check_hicache_events")
    wrapper = type(linker_runtime.wrapper)

    def rank():
        pins, marks, done = {}, set(), []
        results = Queue()

        def pin(node):
            assert node not in pins
            pins[node] = object()
            return NS(to_dec_params=lambda: pins[node])

        def finish(nodes, node, success):
            marks.remove(node)
            done.append((nodes, success))

        def unlock(node, receipt):
            assert pins.pop(node) is receipt

        core = NS(
            build_external_linker_offload_transfers=lambda n: [n],
            mark_external_linker_offload_pending=marks.add,
            finish_external_linker_offload=finish,
        )
        cache = NS(
            tree_core=core,
            tree_components=[],
            components={},
            _components_tuple=(),
            inc_lock_ref=pin,
            dec_lock_ref=unlock,
            supports_mamba=lambda: False,
            pins=pins,
            marks=marks,
            done=done,
            results=results,
        )
        backend = NS(
            offload=lambda transfers: True,
            num_completed_loads=lambda: 0,
            num_completed_offloads=results.qsize,
            pop_completed_offload=results.get_nowait,
        )
        cache.linker = wrapper(cache, backend)
        cache.check_hicache_events = lambda: poll(cache)
        return cache

    return [rank() for _ in range(8)]


def poll_tp(ranks):
    """A blocking elementwise MIN. Fail on different counts or collective order."""
    barrier = Barrier(8, timeout=3)
    inputs = [None] * 8

    def run(i):
        def reduce(tensor, op):
            assert op == "MIN"
            inputs[i] = tensor.tolist()
            barrier.wait()
            tensor._data = [min(column) for column in zip(*inputs, strict=True)]
            barrier.wait()

        ranks[i]._all_reduce_attn_groups = reduce
        ranks[i].check_hicache_events()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, range(8)))


@pytest.mark.parametrize("full", [False, True])
def test_tp8_rejected_middle_slot_and_slow_owner(ranks, full):
    def submit(transfers):
        if transfers == [2]:
            if full:
                raise Full
            return False
        return True

    ranks[5].linker.cache_linker.offload = submit
    for i, c in enumerate(ranks):
        c.linker.offload_nodes([1, 2, 3])
        if i:
            for _ in range(2 if i == 5 else 3):
                c.results.put(True)
    poll_tp(ranks)
    for c in ranks:
        assert c.marks == set(c.pins) == {1, 2, 3}
        c.linker.replace_pending_offload_node(2, 2, [4, 2])
    for success in [True, True, True]:
        ranks[0].results.put(success)
    poll_tp(ranks)
    for c in ranks:
        assert c.done == [([1], True), ([4, 2], False), ([3], True)]
        assert not c.marks and not c.pins and c.results.empty()
        assert not c.linker.pending_offloads


def test_tp8_normal_worker_failure_and_load(ranks):
    for i, c in enumerate(ranks):
        c.linker.offload_nodes(range(155))
        for n in range(155):
            c.results.put((i, n) != (6, 70))
        c.linker.pending_loads["rid"] = (500, c.inc_lock_ref(500).to_dec_params())
        loads = Queue()
        loads.put(["rid"])
        c.linker.cache_linker.num_completed_loads = loads.qsize
        c.linker.cache_linker.pop_completed_load = loads.get_nowait
    poll_tp(ranks)
    for c in ranks:
        assert c.done == [([n], n != 70) for n in range(155)]
        assert not c.marks and not c.pins and c.results.empty()


def test_decode_no_request_dependent_collective(ranks):
    # Inject an unrelated collective payload only at a mismatched poll site.
    # The original per-request call takes [0, 1] with an empty pending list.
    match = method(
        "disaggregation/decode.py",
        "_match_prefix_and_lock",
        os=os,
        match_prefix_for_req=lambda *a, **kw: NS(last_device_node=99),
    )
    process = method(
        "disaggregation/decode.py",
        "process_decode_queue",
        os=os,
        get_disagg=lambda: NS(disaggregation_decode_enable_offload_kvcache=False),
    )
    for i, c in enumerate(ranks):
        calls = []

        phase = NS(admitting=True)

        def reduce(tensor, op, calls=calls, phase=phase):
            calls.append("poll")
            if phase.admitting:
                tensor._data = [0, 1]

        c._all_reduce_attn_groups = reduce
        scheduler = NS(
            tree_cache=c,
            enable_decode_hicache=False,
            waiting_queue=[],
            disagg_decode_transfer_queue=NS(resolve_deferred_releases=lambda: None),
            disagg_decode_prealloc_queue=NS(
                resume_retracted_reqs=list, retracted_queue=[1]
            ),
        )
        queue = NS(
            tree_cache=c,
            scheduler=scheduler,
            _build_decode_prefix_match=lambda *a: None,
        )
        for _ in range((i + 1) % 3):
            req = NS(origin_input_ids=[])
            match(queue, req)
            c.dec_lock_ref(99, req.lock_receipt)
        phase.admitting = False
        process(scheduler)
        assert calls == ["poll"] and not c.pins


def test_flush_joins_mooncake_before_unlock_and_discards_staged_results(ranks):
    c = ranks[0]
    b = c.linker.cache_linker
    c.linker.offload_nodes([1, 2])
    c.results.put(True)
    poll_tp(ranks)
    assert c.results.empty() and set(c.pins) == {1, 2}

    path = "mem_cache/storage/mooncake_store/mooncake_direct_linker.py"
    reset = method(path, "reset", "MooncakeDirectLinker", Empty=Empty)
    worker = method(path, "offload_thread_func")
    joining, release = Event(), Event()

    class WorkQueue(Queue):
        def join(self):
            joining.set()
            super().join()

    b.offload_queue = WorkQueue()
    b.offload_results = c.results
    b.stats = {"offload": 1}
    b.storage = NS(batch_set_v2=lambda _: {"kv": [True]})
    b.offload_queue.put(([], 1, NS(synchronize=lambda: release.wait(5))))
    b.offload_queue.put(None)
    b.load_queue, b.completed_loads = Queue(), Queue()
    b.pending_loads, b.broadcast_events, b.broadcast_loads = {}, [], {}
    b.layer_done_counter = NS(reset=lambda: None)
    b.reset = lambda: reset(b)
    reset_cache = method("mem_cache/unified_radix_cache.py", "reset")
    c.reset = lambda: reset_cache(c)

    def clear():
        assert not c.pins and not c.marks and c.results.empty()

    c._reset_full = clear
    flush = method("managers/scheduler.py", "flush_cache")
    scheduler = NS(
        tree_cache=c,
        _engine_paused=False,
        _drain_async_l3=lambda **kw: None,
        is_fully_idle=lambda **kw: True,
        draft_worker=None,
        req_to_token_pool=NS(clear=clear, reset_aux_cache_allocator=clear),
        token_to_kv_pool_allocator=NS(clear=clear),
        grammar_manager=NS(clear=clear),
        metrics_reporter=NS(reset_metrics=clear, is_stats_logging_rank=False),
    )
    with ThreadPoolExecutor(2) as pool:
        work = pool.submit(worker, b)
        flushing = pool.submit(flush, scheduler, empty_cache=False)
        try:
            assert joining.wait(3)
            assert set(c.pins) == {1, 2} and not c.done
        finally:
            release.set()
        work.result()
        assert flushing.result()
    assert c.done == [([1], False), ([2], False)]
    assert not c.linker.pending_offloads
    for c in ranks:
        c.linker.offload_nodes([3])
        c.results.put(True)
    poll_tp(ranks)
    for c in ranks:
        assert c.done[-1] == ([3], True) and not c.pins


def test_submission_exception_releases_receipt(ranks):
    def fail(_):
        raise ValueError("bad transfer")

    c = ranks[0]
    c.linker.cache_linker.offload = fail
    with pytest.raises(ValueError, match="bad transfer"):
        c.linker.offload_nodes([9])
    assert not c.pins and not c.marks and not c.linker.pending_offloads


def test_short_rank_stops_common_prefix_then_catches_up(ranks):
    for i, c in enumerate(ranks):
        c.linker.offload_nodes([1] if i == 5 else [1, 2])
        c.results.put(True)
        if i != 5:
            c.results.put(True)
    poll_tp(ranks)
    for i, c in enumerate(ranks):
        assert c.done == [([1], True)]
        assert set(c.pins) == (set() if i == 5 else {2})
    ranks[5].linker.offload_nodes([2])
    ranks[5].results.put(False)
    poll_tp(ranks)
    for c in ranks:
        assert c.done == [([1], True), ([2], False)]
        assert not c.pins and not c.marks and c.results.empty()


def test_invalid_vote_cannot_publish_failed_write(ranks):
    c = ranks[0]
    c.linker.offload_nodes([1])
    c.results.put(False)

    def overwrite(tensor, op):
        tensor._data[1] = 1

    c._all_reduce_attn_groups = overwrite
    with pytest.raises(RuntimeError, match="Invalid linker MIN"):
        c.check_hicache_events()
    assert not c.done and set(c.pins) == {1}
    c._all_reduce_attn_groups = lambda tensor, op: None
    c.check_hicache_events()
    assert c.done == [([1], False)] and not c.pins
