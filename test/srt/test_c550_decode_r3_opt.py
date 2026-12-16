"""Round-3 & Round-4 MetaX C550 Decode optimizations."""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"
ATTN = "kernels/ops/attention/dsv4/"
INDEX = "srt/layers/attention/dsv4/v41_indexer/"
GEMM = "kernels/ops/gemm/"


def extract_functions(rel_path: str, *names: str, extra_globals=None):
    path = ROOT / rel_path
    tree = ast.parse(path.read_text())
    wanted = set(names)
    body = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    mod_tree = ast.Module(body=body, type_ignores=[])
    ns = {
        "os": os,
        "_os": os,
        "torch": torch,
        "triton": triton,
        "tl": tl,
        "_is_maca": True,
        "Optional": None,
        "List": list,
        "Tuple": tuple,
        "Sequence": list,
    }
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod_tree, str(path), "exec"), ns)  # noqa: S102
    return NS(**{k: ns[k] for k in names})


@pytest.fixture
def load_cpu_triton(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent))
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    from triton.language import standard

    for module in (tl, standard):
        for name, fn in list(vars(module).items()):
            if isinstance(fn, triton.runtime.jit.JITFunction):
                monkeypatch.setattr(module, name, triton.jit(fn.fn))
    monkeypatch.setenv("SGLANG_FP4_INDEXER_KERNEL", "manual")

    def loader(rel_path: str):
        path = ROOT / rel_path
        spec = importlib.util.spec_from_file_location("r3_" + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        return mod

    return loader


def _load_consensus(monkeypatch):
    path = ROOT / "srt/disaggregation/decode_consensus.py"
    spec = importlib.util.spec_from_file_location("r3_decode_consensus", path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_coalesced_consensus_empty_and_mismatch(monkeypatch):
    dc = _load_consensus(monkeypatch)
    group = object()
    calls = []
    peer_override = {}

    monkeypatch.setattr(dc.dist, "get_world_size", lambda g=None, group=None: 8)

    def fake_all_reduce(tensor, op=None, group=None):
        calls.append(tensor.numel())
        if peer_override:
            peer = tensor.clone()
            for idx, val in peer_override.items():
                peer[idx] = val
            tensor.copy_(torch.minimum(tensor, peer))

    monkeypatch.setattr(dc.dist, "all_reduce", fake_all_reduce)

    # Empty queues use cached blake2b digests and coalesce into 1 all_reduce
    e_drain, d_drain = dc.encode_queue_check("drain", ())
    e_resume, d_resume = dc.encode_queue_check("resume", [], None)
    e_hand, d_hand = dc.encode_queue_check("handshake", [], None, None, None)
    e_xfer, d_xfer = dc.encode_queue_check("transfer", [], None)

    reduced = dc.reduce_coalesced_min(
        group, [*e_drain, *e_resume, *e_hand, *e_xfer, 0] + [0] + [-1] * 64
    )
    assert calls == [106]
    assert dc.verify_queue_bounds(reduced[0:10], d_drain, "drain") == 0
    assert dc.verify_queue_bounds(reduced[10:20], d_resume, "resume") == 0
    assert dc.verify_queue_bounds(reduced[20:30], d_hand, "handshake") == 0
    assert dc.verify_queue_bounds(reduced[30:40], d_xfer, "transfer") == 0

    # Fault-inject peer having 1 item in handshake queue -> exact check_queue error format
    req_entry = NS(req=NS(rid="r1", bootstrap_room=42), is_rebootstrap=False, host_staged=False)
    peer_hand, _ = dc.encode_queue_check("handshake", [req_entry], None, None, None)
    for i, val in enumerate(peer_hand):
        peer_override[20 + i] = val

    reduced_bad = dc.reduce_coalesced_min(
        group, [*e_drain, *e_resume, *e_hand, *e_xfer, 0]
    )
    assert dc.verify_queue_bounds(reduced_bad[0:10], d_drain, "drain") == 0
    assert dc.verify_queue_bounds(reduced_bad[10:20], d_resume, "resume") == 0
    with pytest.raises(
        RuntimeError,
        match=rf"Decode TP queue mismatch before handshake: lengths=0\.\.1, local_digest={d_hand.hex()}",
    ):
        dc.verify_queue_bounds(reduced_bad[20:30], d_hand, "handshake")


def test_process_decode_queue_fast_single_allreduce_and_rollover(monkeypatch):
    dc = _load_consensus(monkeypatch)
    gloo = object()
    all_reduces = []

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduces.append((group, tensor.numel()))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dc.dist, "get_world_size", lambda g=None, group=None: 8)
    monkeypatch.setattr(dc.dist, "all_reduce", fake_all_reduce)

    # Extract _process_decode_queue_fast and process_decode_queue from decode.py
    decode_fns = extract_functions(
        "srt/disaggregation/decode.py",
        "_process_decode_queue_fast",
        extra_globals={
            "encode_queue_check": dc.encode_queue_check,
            "reduce_coalesced_min": dc.reduce_coalesced_min,
            "verify_queue_bounds": dc.verify_queue_bounds,
            "get_disagg": lambda: NS(
                disaggregation_decode_polling_interval=1,
                disaggregation_decode_host_receive_threshold=0,
                disaggregation_decode_enable_offload_kvcache=False,
            ),
            "get_parallel": lambda: NS(pp_size=1),
            "Scheduler": object,
        },
    )

    committed = []

    class FakeLinker:
        def prepare_poll_window(self, width=64):
            return 2, [1, 1, 0], [2, 1, 1, 0] + [-1] * (width - 3)

        def apply_poll_window(self, loads, ready, reduced_vote, width=64):
            committed.append((loads, list(reduced_vote[:4])))
            return False

        def poll_completions(self, *, _initial_loads=None):
            raise AssertionError("Should not need a second window round")

    called_subqueues = []
    prealloc = NS(
        gloo_group=gloo,
        retracted_queue=[],
        queue=[],
        pending_reqs=[],
        resume_retracted_reqs=lambda **_kw: called_subqueues.append("resume") or [],
        pop_preallocated=lambda **_kw: called_subqueues.append("prealloc") or ([], []),
        _cancel_prefill_dp_rank_queries=lambda: called_subqueues.append("cancel_dp_q"),
    )
    transfer = NS(
        gloo_group=gloo,
        queue=[],
        _deferred_releases=[],
        resolve_deferred_releases=lambda **_kw: called_subqueues.append("drain"),
        pop_transferred=lambda **_kw: called_subqueues.append("transfer") or [],
        extend=lambda reqs: transfer.queue.extend(reqs),
    )
    sched = NS(
        disagg_decode_prealloc_queue=prealloc,
        disagg_decode_transfer_queue=transfer,
        tree_cache=NS(
            linker=FakeLinker(),
            work_list=[],
            attn_cp_group=None,
            attn_tp_group=gloo,
            tp_group=gloo,
            tp_world_size=8,
            check_hicache_events=lambda: called_subqueues.append("separate_hicache"),
        ),
        enable_priority_scheduling=False,
        enable_hisparse=False,
        waiting_queue=[],
    )

    decode_fns._process_decode_queue_fast(sched, True)
    # All queue checks + poll windows + linker collapsed into 1 single 155-int64 collective!
    assert all_reduces == [(gloo, 155)]
    assert committed == [(2, [2, 1, 1, 0])]
    assert called_subqueues == ["cancel_dp_q"]

    # If DP-attention uses a separate 8-rank tp_group while gloo_group is size-1, do NOT coalesce linker
    all_reduces.clear()
    called_subqueues.clear()
    other_tp = object()
    sched.tree_cache.attn_tp_group = None
    sched.tree_cache.tp_group = other_tp
    decode_fns._process_decode_queue_fast(sched, True)
    assert "separate_hicache" in called_subqueues
    assert all_reduces == [(gloo, 90)]


@pytest.mark.parametrize("bs", [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16])
def test_sparse_dedup_shared_all_and_zero_unused_allocs(load_cpu_triton, monkeypatch, bs):
    op = load_cpu_triton(ATTN + "maca_fp8_sparse_decode.py")
    calls = []

    class FastLib:
        def dedup_gather_528(self, *args):
            calls.append(("fast", args[5], args[6], args[7], args[8], args[10], args[11]))
            # Write valid mapped index 0 so _output_only / flash_mla can inspect mapped
            return 0

    class BaseLib:
        fast = FastLib()

        def dedup_gather_528(self, *args):
            calls.append(("base", args[5], args[6], args[7], args[8], args[10], args[11]))
            return 0

    lib = BaseLib()
    monkeypatch.setenv("SGLANG_C550_SMALL_DEDUP", "shared_all")
    for width in (128, 512):
        assert op._select_library(lib, 8, width, bs) is lib.fast

    # Verify decode() skips ht_vals, uniq, rcnt allocations when lib.fast (shared.cu) is chosen
    monkeypatch.setattr(op, "_get_dedup_lib", lambda: lib)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: NS(cuda_stream=0))
    import types

    fake_ipython = types.ModuleType("IPython")
    fake_ipython_display = types.SimpleNamespace(HTML=object, display=lambda *_: None)
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_ipython_display)
    fake_flash = types.SimpleNamespace(
        flash_mla_sparse_fwd=lambda q, kv, indices, sm_scale, d_v, attn_sink: (
            torch.zeros_like(q),
            None,
            torch.zeros(q.shape[0], q.shape[1]),
        )
    )
    monkeypatch.setitem(sys.modules, "flash_mla", fake_flash)

    m = bs * 8
    cache = torch.zeros((16, 64, 1, 528), dtype=torch.uint8)
    q = torch.zeros((m, 1, 8, 512), dtype=torch.bfloat16)
    indices = torch.zeros((m, 128), dtype=torch.int32)
    lens = torch.full((m,), 128, dtype=torch.int32)
    sink = torch.zeros(8, dtype=torch.float32)
    op.decode(q, cache, indices, lens, sink, 512, 512**-0.5, verify_tokens=8, output_only=True)
    assert len(calls) == 1
    kind, ht_keys_ptr, ht_vals_ptr, uniq_ptr, rcnt_ptr, b_req, v_tok = calls[0]
    assert kind == "fast" and ht_keys_ptr != 0
    assert ht_vals_ptr == 0 and uniq_ptr == 0 and rcnt_ptr == 0
    assert b_req == bs and v_tok == 8


@pytest.mark.parametrize("bs", [1, 3, 4, 8, 10, 12, 16])
def test_backend_verify8_batch_vs_unpad_guard(monkeypatch, bs):
    op = extract_functions(
        "srt/layers/attention/deepseek_v4_backend.py",
        "c550_unpad_verify",
        "_c550_small_verify",
        "_c550_verify8_batch",
        extra_globals={"FP8": torch.float8_e4m3fn},
    )
    backend = NS(
        token_to_kv_pool=NS(dtype=torch.float8_e4m3fn),
        is_dsv41=True,
        trtllm_attn=False,
        speculative_num_draft_tokens=8,
    )
    backend._c550_small_verify = op._c550_small_verify.__get__(backend)
    backend._c550_verify8_batch = op._c550_verify8_batch.__get__(backend)
    unpad = op.c550_unpad_verify.__get__(backend)

    batch = NS(batch_size=bs, forward_mode=NS(is_target_verify=lambda: True))
    rows = bs * 8
    monkeypatch.setenv("SGLANG_METAX_FP8_KV_BF16_WORKSPACE", "1")
    monkeypatch.setenv("SGLANG_C550_SPARSE_UNPAD_HEADS", "1")
    assert backend._c550_verify8_batch(batch, rows)
    assert unpad(batch, rows, 8) == (rows <= 24)


@pytest.mark.parametrize("bs", [5, 10, 12])
def test_direct_fp4_indexer_at_production_bs(load_cpu_triton, monkeypatch, bs):
    op = load_cpu_triton(ATTN + "fp4_indexer_maca.py")
    slots_mod = load_cpu_triton(INDEX + "index_slots.py")
    write_mod = load_cpu_triton(INDEX + "index_write.py")
    monkeypatch.setenv("SGLANG_C550_DIRECT_INDEX", "1")
    monkeypatch.setenv("SGLANG_C550_INDEX_TILE", "64")

    gen = torch.Generator().manual_seed(20261216 + bs)
    m = bs * 8
    ratio = 2
    length = 69
    mapping = torch.randint(
        0, 128 * ratio, (bs, length * ratio + 4), dtype=torch.int32, generator=gen
    )
    req = torch.arange(bs, dtype=torch.int64).repeat_interleave(8)
    lens = (length - (torch.arange(m) % 8)).clamp_min(1)
    q = torch.randn(m, 32, 128, dtype=torch.bfloat16, generator=gen)
    weights = torch.randn(m, 32, generator=gen)
    table = torch.randint(0, 256, (2, 64 * 68), dtype=torch.uint8, generator=gen)
    table[:, 64 * 64 :] = 125

    assert op.direct_slots_enabled(q, req, mapping, ratio)
    full = slots_mod.slots(mapping, req, lens, length, ratio)
    ref = op.fp4_index_logits_decode(q, weights, full, lens, table, 64, req)
    trial = op.fp4_index_logits_decode(
        q, weights, mapping, lens, table, 64, req, direct_ratio=ratio, direct_length=length
    )
    torch.testing.assert_close(trial, ref, rtol=0, atol=0)

    idx = trial.topk(8, sorted=False).indices
    pages = torch.empty((m, 8), dtype=torch.int32)
    raw = torch.empty_like(pages)
    write_mod.write_sorted(idx, lens, mapping, pages, raw, req, ratio, length)
    chosen = idx.sort().values
    valid = chosen < lens[:, None]
    assert torch.equal(raw, torch.where(valid, chosen, -1))
    assert torch.equal(
        pages, torch.where(valid, mapping[req[:, None], chosen * ratio] // ratio, -1)
    )


@pytest.mark.parametrize("m", [40, 80, 96, 128])
def test_fp8_max_m_and_hc_head_at_production_bs(load_cpu_triton, monkeypatch, m):
    fn = extract_functions(
        GEMM + "fp8_kernel.py",
        "_c550_small_m_config",
        extra_globals={"_MACA_BF16_DOT": NS(value=True)},
    )._c550_small_m_config
    monkeypatch.setenv("SGLANG_C550_FP8_SMALL_M", "1")
    monkeypatch.delenv("SGLANG_C550_FP8_MAX_M", raising=False)
    assert fn(m, 1792, 5120, 32, 32) is None

    monkeypatch.setenv("SGLANG_C550_FP8_MAX_M", "128")
    cfg = fn(m, 1792, 5120, 32, 32)
    assert cfg is not None and cfg["SPLIT_K"] == 4
    assert cfg["BLOCK_SIZE_M"] == (32 if m <= 64 else 64)

    # Prefill remains capped at 32 even when SGLANG_C550_FP8_MAX_M=128
    monkeypatch.setenv("PD_ROLE", "prefill")
    monkeypatch.setenv("SGLANG_C550_PREFILL_FP8_SMALL_M", "1")
    assert fn(m, 1792, 5120, 32, 32) is None


def test_r4_coalesced_polls_transfer_skip_and_consensus_idle_skip(monkeypatch):
    dc = _load_consensus(monkeypatch)
    gloo = object()
    all_reduces = []
    peer_override = {}

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(dc.dist, "get_world_size", lambda g=None, group=None: 8)

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduces.append((group, tensor.numel()))
        if peer_override:
            peer = tensor.clone()
            for idx, val in peer_override.items():
                peer[idx] = val
            tensor.copy_(torch.minimum(tensor, peer))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dc.dist, "all_reduce", fake_all_reduce)

    class FakeAbort:
        pass

    class FakeKVPoll:
        Failed = 0
        Bootstrapping = 1
        WaitingForInput = 2
        Transferring = 3
        Success = 4

    def fake_metadata_gate(polls, decode_reqs, metadata_buffers):
        for i, p in enumerate(polls):
            if p == FakeKVPoll.Success and metadata_buffers[decode_reqs[i].metadata_buffer_index] == 0:
                polls[i] = FakeKVPoll.Transferring

    decode_fns = extract_functions(
        "srt/disaggregation/decode.py",
        "_process_decode_queue_fast",
        extra_globals={
            "encode_queue_check": dc.encode_queue_check,
            "reduce_coalesced_min": dc.reduce_coalesced_min,
            "verify_queue_bounds": dc.verify_queue_bounds,
            "KVPoll": FakeKVPoll,
            "FINISH_ABORT": FakeAbort,
            "_poll_with_failure_injection": lambda pollers: [int(p.poll()) for p in pollers],
            "_apply_metadata_gate": fake_metadata_gate,
            "get_disagg": lambda: NS(
                disaggregation_decode_polling_interval=1,
                disaggregation_decode_host_receive_threshold=0,
                disaggregation_decode_enable_offload_kvcache=False,
            ),
            "get_parallel": lambda: NS(pp_size=1),
            "Scheduler": object,
        },
    )

    class FakeLinker:
        def __init__(self):
            self.pending_offloads = []
            self.pending_loads = {}

        def prepare_poll_window(self, width=64):
            return 0, [], [0] + [-1] * width

        def apply_poll_window(self, loads, ready, reduced_vote, width=64):
            return False

    prealloc_calls = []
    transfer_calls = []

    h_req = NS(
        req=NS(rid="h1", bootstrap_room=11, finished_reason=None),
        is_rebootstrap=False,
        host_staged=False,
        kv_receiver=NS(poll=lambda: FakeKVPoll.WaitingForInput),
    )
    t_state = {"poll": FakeKVPoll.Transferring}
    t_req = NS(
        req=NS(rid="t1", bootstrap_room=22, finished_reason=None),
        is_rebootstrap=False,
        host_staged=False,
        metadata_buffer_index=0,
        kv_receiver=NS(poll=lambda: t_state["poll"]),
    )

    prealloc = NS(
        gloo_group=gloo,
        pp_size=1,
        retracted_queue=[],
        queue=[h_req],
        pending_reqs=[],
        pop_preallocated=lambda **kw: prealloc_calls.append(kw) or ([], []),
        _cancel_prefill_dp_rank_queries=lambda: None,
    )
    transfer = NS(
        gloo_group=gloo,
        enable_staging=False,
        metadata_buffers=[22],
        queue=[t_req],
        _deferred_releases=[],
        pop_transferred=lambda **kw: transfer_calls.append(kw) or [t_req.req],
        extend=lambda reqs: transfer.queue.extend(reqs),
    )
    sched = NS(
        disagg_decode_prealloc_queue=prealloc,
        disagg_decode_transfer_queue=transfer,
        tree_cache=NS(
            linker=FakeLinker(),
            work_list=[],
            attn_cp_group=None,
            attn_tp_group=gloo,
            tp_group=gloo,
            tp_world_size=8,
        ),
        enable_decode_hicache=False,
        enable_priority_scheduling=False,
        enable_hisparse=False,
        waiting_queue=[],
        _disagg_ingested_count=0,
    )

    # 1) Handshake + Transfering request: 1 all_reduce total, pop_transferred skipped completely!
    monkeypatch.setenv("ELASTIC_DECODE_IDLE_POLL_INTERVAL", "4")
    decode_fns._process_decode_queue_fast(sched, True)
    assert all_reduces == [(gloo, 155)]
    assert prealloc_calls == [
        {
            "_skip_handshake_check": True,
            "_pre_reduced_polls": [FakeKVPoll.WaitingForInput],
            "_pre_reduced_aborts": [1],
        }
    ]
    assert transfer_calls == []
    assert sched._fast_idle_skip_remaining == 0

    # 2) Transfer poll reports Success, metadata landed -> pop_transferred uses _pre_reduced_polls!
    all_reduces.clear()
    prealloc.queue.clear()
    t_state["poll"] = FakeKVPoll.Success
    decode_fns._process_decode_queue_fast(sched, True)
    assert all_reduces == [(gloo, 155)]
    assert transfer_calls == [
        {"_skip_check": True, "_pre_reduced_polls": [FakeKVPoll.Success]}
    ]
    assert sched.waiting_queue == [t_req.req]

    # 3) Consensus all-idle across all 8 TP ranks -> skips 3 steps, runs on 4th, wakes immediately on ingest!
    all_reduces.clear()
    transfer.queue.clear()
    decode_fns._process_decode_queue_fast(sched, True)
    assert len(all_reduces) == 1
    assert sched._fast_idle_skip_remaining == 3

    for expected_rem in (2, 1, 0):
        decode_fns._process_decode_queue_fast(sched, True)
        assert len(all_reduces) == 1
        assert sched._fast_idle_skip_remaining == expected_rem

    decode_fns._process_decode_queue_fast(sched, True)
    assert len(all_reduces) == 2
    assert sched._fast_idle_skip_remaining == 3

    # Peer rank has linker work (index 89 = -1) -> consensus_all_idle False -> 0 steps skipped!
    sched._disagg_ingested_count = 1
    peer_override[89] = -1
    decode_fns._process_decode_queue_fast(sched, True)
    assert len(all_reduces) == 3
    assert sched._fast_idle_skip_remaining == 0

    # Instant wakeup during active skip window when _disagg_ingested_count > 0
    peer_override.clear()
    sched._disagg_ingested_count = 0
    decode_fns._process_decode_queue_fast(sched, True)
    assert len(all_reduces) == 4 and sched._fast_idle_skip_remaining == 3
    sched._disagg_ingested_count = 2
    decode_fns._process_decode_queue_fast(sched, True)
    assert len(all_reduces) == 5


def test_r4_mx64_mx128_bs16_and_multitile_full_grouped(monkeypatch):
    import dataclasses
    from contextlib import nullcontext
    from unittest.mock import Mock

    @dataclasses.dataclass
    class Proxy:
        tensors: dict

    @dataclasses.dataclass
    class Key:
        size: int
        attention_variant: str | None = None

    tree = ast.parse(
        (ROOT / "srt/model_executor/runner/decode_cuda_graph_runner.py").read_text()
    )
    runner = next(
        n for n in tree.body if getattr(n, "name", "") == "DecodeCudaGraphRunner"
    )
    helper = next(n for n in tree.body if getattr(n, "name", "") == "_fits_mx128")
    execute = next(n for n in runner.body if getattr(n, "name", "") == "execute")
    ctx = {
        "torch": torch,
        "dataclasses": dataclasses,
        "device_timer_ctx": lambda *_: nullcontext(),
        "SharedReadEnds": NS(PRE_REPLAY=1, IN_REPLAY=2, POST_REPLAY=3),
        "envs": NS(SGLANG_LOG_DECODE_GRAPH_KEY=NS(get=lambda: False)),
        "LogitsProcessorOutput": tuple,
        "PPProxyTensors": Proxy,
    }
    exec(compile(ast.Module([helper, execute], []), "runner_r4", "exec"), ctx)  # noqa: S102

    for bs, seq_len, expected in (
        (12, 40000, "mx64"),
        (16, 65528, "mx64"),
        (12, 65529, "mx128"),
        (16, 131064, "mx128"),
        (12, 131065, None),
        (17, 32000, None),
    ):
        replay = Mock(return_value=Proxy({}))
        stub = NS(
            model_runner=NS(device_timer=None, is_draft_worker=False),
            _resolve_shared_read_ends=lambda *_: None,
            _replay_attn_backend=lambda: None,
            backend=NS(replay_session=nullcontext, can_run=lambda *_: True, replay=replay),
            load_batch=lambda *_: None,
            _replay_graph_key=Key(bs),
            bs=bs,
            captured_req_width=8,
            ragged_verify_mode=False,
            _mx_max_bs=16,
            _mx_tiers=(("mx64", 65536), ("mx128", 131072)),
            _process_output_after_replay=lambda x, _: x,
        )
        batch = NS(
            batch_size=bs,
            positions=torch.ones(bs * 8),
            seq_lens_cpu=None,
            forward_mode=NS(name="TARGET_VERIFY", is_target_verify=lambda: True),
            spec_info=NS(
                live_seq_lens_cpu=torch.full((bs,), seq_len, dtype=torch.int32),
                verify_alloc_lens_cpu=None,
                candidate_max_seq_len_upper_bound=None,
            ),
        )
        ctx["execute"](stub, batch)
        replay.assert_called_once_with(Key(bs, expected), batch)

    # Verify c550_multitile intermediate counts (168, 210, 240, 252, 294) opt-in
    spec = importlib.util.spec_from_file_location(
        "r4_multitile", ROOT / "kernels/ops/gemm/c550_multitile.py"
    )
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    for cnt in (168, 210, 240, 252, 294):
        ids = torch.zeros((cnt // 6, 6), dtype=torch.int32)
        monkeypatch.delenv("SGLANG_C550_MULTITILE_FULL_GROUPED", raising=False)
        assert not mt._use_grouped(ids, 384)
        monkeypatch.setenv("SGLANG_C550_MULTITILE_FULL_GROUPED", "1")
        assert mt._use_grouped(ids, 384)
