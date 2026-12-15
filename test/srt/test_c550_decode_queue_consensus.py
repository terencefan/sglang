"""Run the production decode queue methods on eight CPU ranks without TCP/GPU."""

import ast
import logging
import runpy
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt/disaggregation"
TP = 8


class Abort:
    pass


def prepare_abort(req, *args, **kwargs):
    req.finished_reason = Abort()


def load_methods(env, filename, names):
    tree = ast.parse((ROOT / filename).read_text())
    nodes = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(nodes) == len(names)
    code = "\n".join(ast.unparse(node) for node in nodes)
    exec("from __future__ import annotations\n" + code, env)  # noqa: S102
    return {name: env[name] for name in names}


@pytest.fixture
def runtime(monkeypatch):
    import torch
    import torch.distributed as dist

    # Rendezvous every MIN, including the actual uint8 _all_reduce_polls.
    tensors = []
    widths = []

    def reduce_round():
        assert len({(t.dtype, t.shape) for t in tensors}) == 1
        if tensors[0].dtype == torch.uint8:
            widths.append(tensors[0].numel())
        result = torch.stack(tensors).amin(dim=0)
        for tensor in tensors:
            tensor.copy_(result)
        tensors.clear()

    barrier = Barrier(TP, action=reduce_round, timeout=5)

    def reduce(tensor, op, group):
        assert op == dist.ReduceOp.MIN
        tensors.append(tensor)
        barrier.wait()

    monkeypatch.setattr(dist, "get_world_size", lambda group: TP)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    config = NS(
        disaggregation_decode_enable_radix_cache=False,
        disaggregation_decode_host_receive_threshold=0,
    )
    env = dict(runpy.run_path(str(ROOT / "decode_consensus.py")))
    env.update(
        KVPoll=NS(
            Failed=0, Bootstrapping=1, WaitingForInput=2, Transferring=3, Success=4
        ),
        HiCacheRestoreResult=NS(PENDING=0, READY=1, FAILED=2),
        StateType=Mock(),
        _is_npu=False,
        get_disagg=lambda: config,
        FINISH_ABORT=Abort,
        prepare_abort=prepare_abort,
        HTTPStatus=HTTPStatus,
        logger=logging.getLogger(__name__),
        time=time,
        envs=NS(SGLANG_TEST_DISAGG_FAILURE_PROB=NS(get=lambda: 0)),
    )
    load_methods(
        env,
        "utils.py",
        [
            "_all_reduce_polls",
            "poll_and_all_reduce",
            "_poll_with_failure_injection",
            "_apply_metadata_gate",
        ],
    )
    methods = load_methods(
        env,
        "decode.py",
        [
            "_update_handshake_waiters",
            "pop_preallocated",
            "pop_transferred",
            "_poll_with_metadata_gate",
            "resolve_deferred_releases",
            "_defer_release",
            "_abort_on_any_rank",
        ],
    )
    queue = type("Queue", (), methods)
    return NS(queue=queue, widths=widths, config=config)


def entry(room):
    return NS(
        req=NS(
            rid=str(room),
            bootstrap_room=room,
            finished_reason=None,
            return_logprob=False,
            time_stats=Mock(),
            kv=NS(req_pool_idx=0),
        ),
        kv_receiver=NS(poll=lambda: 2, clear=Mock(), failure_exception=Mock()),
        waiting_for_input=False,
        is_rebootstrap=False,
        host_staged=False,
        metadata_buffer_index=room,
        hicache_restore_status=1,
    )


def make_queue(runtime, rank):
    q = runtime.queue()
    q.tp_rank, q.pp_size, q.gloo_group = rank, 1, "tp"
    q.queue = [entry(1), entry(2)]
    q.pending_reqs = []
    q.scheduler = NS(
        running_batch=NS(reqs=[]),
        enable_priority_scheduling=False,
        enable_hisparse=False,
        enable_lora=False,
        enable_decode_hicache=False,
        output_streamer=Mock(),
        metrics_reporter=NS(enable_metrics=False),
    )
    q._resolve_pending_reqs = Mock()
    q._uses_swa_tail_prealloc = q._uses_swa_reservation = lambda: False
    q._hicache_pending_restore_tokens = lambda: 0
    q._allocatable_token_budgets = lambda **kwargs: 10
    q._rebootstrap_prefill_len = q._pre_alloc_fill_len = lambda req: 2
    q._required_admission_tokens = lambda *args: 2
    q._prealloc_reservation_fits = lambda *args, **kw: (
        kw["full_allocatable_tokens"] >= 2
    )
    q.req_to_metadata_buffer_idx_allocator = NS(available_size=lambda: 2, free=Mock())
    q.req_to_token_pool = NS(available_size=lambda: 2, req_to_token=[[0, 1]])
    q.token_to_kv_pool_allocator = NS(
        page_size=1, translate_kv_indices_for_transfer=list
    )
    q.kv_manager = NS(kv_args=NS(state_types=[]))
    q._pre_alloc = Mock()
    q._send_kv_metadata = Mock()
    q.enable_staging = q.enable_host_receive = q.enable_deferred_kv_release = False
    q.metadata_buffers = NS(bootstrap_room={})
    q._clean_hicache_prefetch_resources = q._release_request = Mock()
    q._deferred_releases = []
    return q


def run_tp(worker):
    with ThreadPoolExecutor(TP) as pool:
        return list(pool.map(worker, range(TP)))


@pytest.mark.parametrize("gate", ["metadata", "slots", "tokens"])
def test_admission_before_publication(runtime, gate):
    def worker(rank):
        q = make_queue(runtime, rank)
        capacity = 1 if rank == 7 else 2

        def remaining():
            return capacity - q._pre_alloc.call_count

        if gate == "metadata":
            q.req_to_metadata_buffer_idx_allocator.available_size = remaining
        elif gate == "slots":
            q.req_to_token_pool.available_size = remaining
        else:
            q._allocatable_token_budgets = lambda **kw: 2 * remaining()
        admitted, failed = q.pop_preallocated()
        assert not failed and [dr.req.rid for dr in q.queue] == ["2"]
        assert q._send_kv_metadata.call_count == q._pre_alloc.call_count == 1
        q.queue = admitted
        assert not q.pop_transferred()
        return capacity, [dr.req.rid for dr in admitted]

    # Old rank-local admission would hand these capacities to uint8 poll.
    results = run_tp(worker)
    assert {local for local, _ in results} == {2, 1}
    assert all(actual == ["1"] for _, actual in results)
    assert runtime.widths == [2, 1]


@pytest.mark.parametrize("case", ["short", "empty", "order", "retry", "phase"])
def test_mismatch_stops_before_variable_poll(runtime, case):
    def worker(rank):
        q = make_queue(runtime, rank)
        if rank == 7:
            if case == "short":
                q.queue.pop()
            elif case == "empty":
                q.queue.clear()
            elif case == "order":
                q.queue.reverse()
            elif case == "retry":
                q.queue[0].req.bootstrap_room += 10
        with pytest.raises(RuntimeError, match="Decode TP queue mismatch"):
            if rank == 7 and case == "phase":
                q._update_handshake_waiters()
            else:
                q.pop_transferred()

    run_tp(worker)
    assert not runtime.widths


def test_local_abort_and_stale_ready(runtime):
    def worker(rank):
        q = make_queue(runtime, rank)
        first, second = q.queue
        q.pending_reqs = [first]
        if rank == 3:
            first.req.finished_reason = Abort()
            second.kv_receiver.poll = lambda: 1
        second.waiting_for_input = rank != 3
        assert q.pop_preallocated() == ([], [first])
        assert q.queue == [second] and not q.pending_reqs
        assert not second.waiting_for_input
        q._pre_alloc.assert_not_called()

    run_tp(worker)


def test_failure_and_rank_local_ack(runtime):
    def worker(rank):
        q = make_queue(runtime, rank)
        first, second = q.queue
        q.enable_deferred_kv_release = True
        q.deferred_kv_release_timeout = 60
        receiver = first.kv_receiver
        receiver.poll = lambda: 0 if rank == 4 else 3
        receiver.abort_notified = True
        receiver.bootstrap_infos = [1]
        receiver.kv_mgr = NS(
            enable_deferred_decode_kv_release=True,
            is_abort_release_safe=lambda *_: rank != 6,
        )
        q._do_release = Mock()
        assert not q.pop_transferred()
        assert q.queue == [second]
        q.resolve_deferred_releases()
        q._do_release.assert_not_called()
        receiver.kv_mgr.is_abort_release_safe = lambda *_: True
        q.resolve_deferred_releases()
        q._do_release.assert_called_once_with(first, 1)
        assert not q._deferred_releases

    run_tp(worker)


@pytest.mark.parametrize("mode", ["prefix", "full_budget", "reclaim"])
def test_radix_rollback_before_publish(runtime, mode):
    runtime.config.disaggregation_decode_enable_radix_cache = True

    def worker(rank):
        q = make_queue(runtime, rank)
        q.queue.pop()
        length = 2 if mode == "prefix" and rank == 5 else 1
        q._match_prefix_and_lock = lambda req: NS(
            prefix_indices=list(range(length)),
            l1_prefix_len=length,
            decode_prefix_len=length,
        )
        q._required_alloc_tokens = lambda **kwargs: 1
        q._release_matched_prefix_lock = Mock()
        if mode == "full_budget" and rank == 5:
            q._allocatable_token_budgets = lambda **kwargs: 0
        if mode == "reclaim":
            q._uses_swa_reservation = lambda: True
            q._swa_aware_allocatable_token_budgets = lambda **kw: (10, 10)
            q._reclaim_swa_tail_capacity = lambda *args, **kw: (
                "shortfall" if rank == 5 else None
            )
        admitted, failed = q.pop_preallocated()
        assert not admitted
        assert len(failed) == int(mode != "full_budget")
        assert len(q.queue) == int(mode == "full_budget")
        q._release_matched_prefix_lock.assert_called_once()
        q._send_kv_metadata.assert_not_called()

    run_tp(worker)


def test_local_restore_failure_while_transferring(runtime):
    def worker(rank):
        q = make_queue(runtime, rank)
        q.scheduler.enable_decode_hicache = True
        q._process_hicache_local_restores = Mock()
        q.enable_staging = True
        q._poll_with_staging = lambda: [3, 3]
        q.staging_handler = NS(is_staging_room=lambda room: False)
        first, second = q.queue
        if rank == 2:
            first.hicache_restore_status = 2
        assert not q.pop_transferred()
        assert q.queue == [second]
        q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(1)

    run_tp(worker)


def test_pp_early_poll_checks_identity(runtime):
    get_rids = load_methods(
        runtime.queue.pop_transferred.__globals__,
        "../managers/scheduler_pp_mixin.py",
        ["get_rids"],
    )["get_rids"]

    def worker(rank):
        q = make_queue(runtime, rank)
        if rank == 3:
            q.queue.pop()
        with pytest.raises(RuntimeError, match="pp-transfer"):
            get_rids(NS(attn_tp_cpu_group="tp"), q.queue, False, [4, 0])

    run_tp(worker)


def test_retry_storm(runtime):
    def worker(rank):
        q = make_queue(runtime, rank)
        for tick in range(32):
            q.queue = [entry(tick * TP + i) for i in range(TP)]
            for i, dr in enumerate(q.queue):
                dr.req.rid = str(i)
                dr.kv_receiver.poll = lambda failed=(rank == i): 0 if failed else 3
            assert not q.pop_transferred()
            assert not q.queue
        assert q.req_to_metadata_buffer_idx_allocator.free.call_count == 256

    run_tp(worker)
    assert runtime.widths == [TP] * 32


def test_local_metadata_abort_excludes_request_from_waiting_batch(runtime):
    def worker(rank):
        q = make_queue(runtime, rank)
        first, second = q.queue
        q._poll_with_metadata_gate = lambda: [4, 4]

        def commit(dr):
            if rank == 4 and dr is first:
                prepare_abort(dr.req)

        q._commit_transfer_to_req = commit
        assert q.pop_transferred() == [second.req]
        assert isinstance(first.req.finished_reason, Abort)
        assert not q.queue

    run_tp(worker)
