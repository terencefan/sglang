"""Round-3, Round-4 & Round-5 MetaX C550 Decode optimizations."""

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
    import types

    monkeypatch.syspath_prepend(str(ROOT.parent))
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    fake_ipython = types.ModuleType("IPython")
    fake_ipython_display = types.SimpleNamespace(HTML=object, display=lambda *_: None)
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_ipython_display)
    from triton.language import standard

    for module in (tl, standard):
        for name, fn in list(vars(module).items()):
            if isinstance(fn, triton.runtime.jit.JITFunction):
                monkeypatch.setattr(module, name, triton.jit(fn.fn))
    monkeypatch.setenv("SGLANG_FP4_INDEXER_KERNEL", "manual")

    def loader(rel_path: str):
        path = ROOT / rel_path
        mod_name = ".".join(("sglang",) + path.relative_to(ROOT).with_suffix("").parts)
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, mod)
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


def test_r5_base_logits_dtype_fp8_fallback():
    fn = extract_functions(
        "srt/speculative/dspark_components/dspark_draft_sampler.py",
        "_base_logits_dtype",
    )._base_logits_dtype

    class FakeMarkov:
        def __init__(self, dtype):
            self._p = torch.zeros(1, dtype=dtype)

        def parameters(self):
            return iter([self._p])

    for head_dtype, markov_dtype, expected in (
        (torch.float8_e4m3fn, torch.bfloat16, torch.bfloat16),
        (torch.int8, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32, torch.bfloat16),
        (torch.float16, torch.bfloat16, torch.float16),
        (torch.float32, torch.bfloat16, torch.float32),
    ):
        model = NS(
            lm_head=NS(weight=torch.zeros((4, 4), dtype=head_dtype)),
            markov_head=FakeMarkov(markov_dtype),
        )
        assert fn(model) == expected


def test_r5_sharded_sample_step_matches_full_vocab_gumbel_and_greedy(
    load_cpu_triton,
):
    sg = load_cpu_triton("kernels/ops/speculative/dspark/sharded_greedy.py")
    dm = load_cpu_triton("kernels/ops/speculative/dspark/dspark_draft_model.py")

    gen = torch.Generator().manual_seed(20261217)
    world_size = 8
    per_partition = 640
    bs = 6

    for vocab, org_widths in (
        (5000, [640] * 7 + [520]),
        (4480, [640] * 7 + [0]),  # empty final TP shard
    ):
        base_shards = [
            torch.randn((bs, per_partition), generator=gen, dtype=torch.bfloat16)
            for _ in range(world_size)
        ]
        bias_shards = [
            torch.randn((bs, w), generator=gen, dtype=torch.bfloat16)
            for w in org_widths
        ]
        # Mask one slice to -inf on row 2 and all-(-inf) degenerate row 5
        bias_shards[0][2, :100] = -float("inf")
        for r in range(world_size):
            base_shards[r][5, :] = -float("inf")
            if org_widths[r] > 0:
                bias_shards[r][5, :] = -float("inf")

        noise_shards = [
            torch.empty((bs, max(1, w)), dtype=torch.float32).exponential_(
                1.0, generator=gen
            )
            for w in org_widths
        ]
        temperatures = torch.tensor(
            [0.6, 1.0, 0.35, 1.25, 0.8, 0.6], dtype=torch.float32
        )
        greedy_mask = torch.tensor(
            [False, True, False, False, True, False], dtype=torch.bool
        )

        # First compute per-rank partial summaries and assemble gathered tensor
        step_outs = []
        starts = []
        cur = 0
        for w in org_widths:
            starts.append(cur)
            cur += w

        # Simulate the 8-rank all_gather inside sharded_sample_step
        captured_locals = []
        for r in range(world_size):
            out_step = torch.empty((bs, per_partition), dtype=torch.bfloat16)
            step_outs.append(out_step)

            def _capture_only(local_part):
                captured_locals.append(local_part.clone())
                # Return dummy 1-rank shape for first pass
                return local_part

            sg.sharded_sample_step(
                bias_shards[r],
                base_shards[r],
                temperatures=temperatures,
                greedy_mask=greedy_mask,
                exp_noise_local=noise_shards[r],
                group=NS(world_size=1),
                vocab_start=starts[r],
                step_local_out=out_step,
                gather=_capture_only,
            )

        stacked_all = torch.cat(captured_locals, dim=0)
        tokens_per_rank = []
        for r in range(world_size):
            out_step = torch.empty((bs, per_partition), dtype=torch.bfloat16)
            tok = sg.sharded_sample_step(
                bias_shards[r],
                base_shards[r],
                temperatures=temperatures,
                greedy_mask=greedy_mask,
                exp_noise_local=noise_shards[r],
                group=NS(world_size=world_size),
                vocab_start=starts[r],
                step_local_out=out_step,
                gather=lambda _local: stacked_all,
            )
            assert torch.equal(out_step, step_outs[r])
            tokens_per_rank.append(tok)

        for r in range(1, world_size):
            assert torch.equal(tokens_per_rank[0], tokens_per_rank[r])

        # Assemble full BF16 corrected logits & full noise and compare against reference
        full_logits = torch.cat(
            [step_outs[r][:, : org_widths[r]] for r in range(world_size)], dim=-1
        )
        assert full_logits.shape == (bs, vocab)
        full_noise = torch.cat(
            [noise_shards[r][:, : org_widths[r]] for r in range(world_size)], dim=-1
        )
        ref = dm.sample_step_tokens_triton(
            step_logits=full_logits.float().contiguous(),
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            exp_noise=full_noise.contiguous(),
        )
        assert torch.equal(tokens_per_rank[0], ref)


def test_r5_accept_sampling_from_logits_triton_exact_parity_and_coalesced_sync(
    load_cpu_triton, monkeypatch
):
    import types

    fake_dflash_utils = types.ModuleType("sglang.srt.speculative.dflash_utils")
    fake_dflash_utils._get_or_create_chain_verify_buffers = None
    fake_dflash_utils.build_dflash_verify_target_probs = None
    fake_dflash_utils.compute_dflash_correct_drafts_and_bonus = None
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative.dflash_utils", fake_dflash_utils
    )
    acc = load_cpu_triton("kernels/ops/speculative/dspark/dspark_accept.py")
    rej = load_cpu_triton("kernels/ops/speculative/reject_sampling.py")

    gen = torch.Generator().manual_seed(20261218)
    bs, num_slots, gamma, vocab = 8, 8, 7, 4500
    candidates = torch.randint(0, vocab, (bs, num_slots), generator=gen)
    target_logits = torch.randn(
        (bs * num_slots, vocab), generator=gen, dtype=torch.bfloat16
    )
    draft_logits = torch.randn(
        (bs, gamma, vocab), generator=gen, dtype=torch.bfloat16
    )

    # Row 0: force target logits on draft candidates very high -> all 7 accepted
    for s in range(gamma):
        tok = int(candidates[0, s + 1])
        target_logits[0 * num_slots + s, tok] = 20.0
        draft_logits[0, s, tok] = 2.0

    # Row 5: degenerate all-(-inf) draft row 0 -> NaN draft probs -> must reject & resample p
    draft_logits[5, 0, :] = -float("inf")

    # Row 6 & 7: high target acceptance to exercise cutoff_verify_lens trimming & non-trimming
    for b in (6, 7):
        for s in range(gamma):
            tok = int(candidates[b, s + 1])
            target_logits[b * num_slots + s, tok] = 20.0
            draft_logits[b, s, tok] = 1.0

    t_temps = torch.tensor(
        [0.6, 0.7, 1.0, 0.45, 1.3, 0.6, 0.6, 0.8], dtype=torch.float32
    )
    d_temps = t_temps.clone()
    uni = torch.rand((bs, gamma), generator=gen, dtype=torch.float32)
    uni_final = torch.rand((bs,), generator=gen, dtype=torch.float32)
    cutoff_options = (
        None,
        torch.tensor([8, 8, 8, 8, 8, 8, 3, 8], dtype=torch.int64),
    )

    for cutoff in cutoff_options:
        got_len, got_bonus, got_trim = acc.accept_sampling_from_logits_triton(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=draft_logits,
            target_temperatures=t_temps,
            draft_temperatures=d_temps,
            gamma=gamma,
            verify_num_draft_tokens=num_slots,
            cutoff_verify_lens=cutoff,
            uniform_samples=uni,
            uniform_samples_final=uni_final,
        )
        assert got_len.dtype == torch.int32
        assert got_bonus.dtype == torch.int64
        assert got_trim.dtype == torch.int32
        assert hasattr(got_len, "_coalesced_tp_sync_buf")
        assert got_len._coalesced_tp_sync_buf.shape == (2, bs)

        # Reference via SoftmaxTemp + chain_speculative_sampling_triton + CapCorrectLen
        target_probs = acc.softmax_temp(
            logits=target_logits,
            temperatures=t_temps,
            rows_per_request=num_slots,
        ).view(bs, num_slots, vocab)
        draft_probs = acc.softmax_temp(
            logits=draft_logits.view(bs * gamma, vocab),
            temperatures=d_temps,
            rows_per_request=gamma,
        ).view(bs, gamma, vocab)

        retrieve_index = torch.arange(
            bs * num_slots, dtype=torch.int64
        ).view(bs, num_slots)
        dummy_nav = torch.zeros_like(retrieve_index)
        predicts = torch.empty((bs * num_slots,), dtype=torch.int32)
        accept_index = torch.empty((bs, num_slots), dtype=torch.int32)
        accept_token_num = torch.empty((bs,), dtype=torch.int32)

        rej.chain_speculative_sampling_triton(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            retrive_index=retrieve_index,
            retrive_next_token=dummy_nav,
            retrive_next_sibling=dummy_nav,
            uniform_samples=uni,
            uniform_samples_for_final_sampling=uni_final,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
        )
        ref_len = accept_token_num
        if cutoff is not None:
            ref_len, ref_trim = acc.cap_correct_len(
                correct_len=ref_len, verify_lens=cutoff
            )
        else:
            ref_trim = torch.zeros_like(ref_len)
        row_ids = torch.arange(bs, dtype=torch.long)
        accept_pos = accept_index[row_ids, ref_len.to(torch.long)].to(torch.long)
        ref_bonus = predicts[accept_pos].to(torch.int64)

        assert torch.equal(got_len, ref_len)
        assert torch.equal(got_trim, ref_trim)
        assert torch.equal(got_bonus, ref_bonus)
        if cutoff is not None:
            # Verify row 6 actually trimmed 7 -> 2 and kept candidates[6, 3]
            assert int(got_len[6]) == 2 and int(got_trim[6]) == 5
            assert int(got_bonus[6]) == int(candidates[6, 3])
        assert int(got_len[0]) == gamma
        assert int(got_len[5]) == 0

    # Verify SpecTpSync broadcasts coalesced_buf in 1 collective (and propagates rank-0 values)
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

    bcasts = []
    fake_tp_group = NS(
        world_size=8,
        rank_in_group=1,
        broadcast=lambda tensor, src=0: (
            bcasts.append((tuple(tensor.shape), tensor.dtype, src)),
            tensor[0].fill_(99),
            tensor[1].view(torch.int32)[:bs].fill_(3),
            tensor[1].view(torch.int32)[bs:].fill_(1),
        ),
    )
    tp_sync = SpecTpSync(fake_tp_group)
    got_len, got_bonus, got_trim = acc.accept_sampling_from_logits_triton(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=draft_logits,
        target_temperatures=t_temps,
        draft_temperatures=d_temps,
        gamma=gamma,
        verify_num_draft_tokens=num_slots,
        cutoff_verify_lens=None,
        uniform_samples=uni,
        uniform_samples_final=uni_final,
    )
    tp_sync.sync(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE, got_len._coalesced_tp_sync_buf)
    assert bcasts == [((2, bs), torch.int64, 0)]
    assert torch.all(got_bonus == 99)
    assert torch.all(got_len == 3)
    assert torch.all(got_trim == 1)


def test_r5_bs24_direct_indexer_mx_graphs_and_prealloc_wait_skip(
    load_cpu_triton, monkeypatch
):
    # 1) Direct FP4 indexer gate now covers bs=18..32 (rows=144..256)
    op = load_cpu_triton(ATTN + "fp4_indexer_maca.py")
    monkeypatch.setenv("SGLANG_C550_DIRECT_INDEX", "1")
    for bs in (18, 20, 22, 24, 32):
        rows = bs * 8
        q = torch.zeros((rows, 32, 128), dtype=torch.bfloat16)
        req = torch.arange(bs, dtype=torch.int64).repeat_interleave(8)
        mapping = torch.zeros((bs, 256), dtype=torch.int32)
        assert op.direct_slots_enabled(q, req, mapping, 2)
        block, grid_y = op._direct_grid(rows, 1024)
        assert block == 64 and grid_y == min(16, 1024 // bs)

    # 2) Active prealloc-waiting consensus skip (ELASTIC_DECODE_WAIT_POLL_INTERVAL=2)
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
            "_apply_metadata_gate": lambda *_: None,
            "get_disagg": lambda: NS(
                disaggregation_decode_polling_interval=1,
                disaggregation_decode_host_receive_threshold=0,
                disaggregation_decode_enable_offload_kvcache=False,
            ),
            "get_parallel": lambda: NS(pp_size=1),
            "Scheduler": object,
        },
    )

    h_req = NS(
        req=NS(rid="h_wait", bootstrap_room=77, finished_reason=None),
        is_rebootstrap=False,
        host_staged=False,
        kv_receiver=NS(poll=lambda: FakeKVPoll.WaitingForInput),
    )
    prealloc = NS(
        gloo_group=gloo,
        pp_size=1,
        retracted_queue=[],
        queue=[h_req],
        pending_reqs=[],
        pop_preallocated=lambda **_kw: ([], []),
        _cancel_prefill_dp_rank_queries=lambda: None,
    )
    transfer = NS(
        gloo_group=gloo,
        enable_staging=False,
        metadata_buffers=[1],
        queue=[],
        _deferred_releases=[],
        pop_transferred=lambda **_kw: [],
        extend=lambda reqs: transfer.queue.extend(reqs),
    )
    sched = NS(
        disagg_decode_prealloc_queue=prealloc,
        disagg_decode_transfer_queue=transfer,
        tree_cache=NS(
            linker=None,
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

    monkeypatch.setenv("ELASTIC_DECODE_WAIT_POLL_INTERVAL", "2")
    decode_fns._process_decode_queue_fast(sched, False)
    assert len(all_reduces) == 1
    assert sched._fast_idle_skip_remaining == 1

    # Next step skips the Gloo all_reduce cleanly
    decode_fns._process_decode_queue_fast(sched, False)
    assert len(all_reduces) == 1
    assert sched._fast_idle_skip_remaining == 0

    # Following step polls again and arms 1-step skip
    decode_fns._process_decode_queue_fast(sched, False)
    assert len(all_reduces) == 2
    assert sched._fast_idle_skip_remaining == 1

    # Instant wakeup when _disagg_ingested_count > 0!
    sched._disagg_ingested_count = 1
    decode_fns._process_decode_queue_fast(sched, False)
    assert len(all_reduces) == 3
    assert sched._fast_idle_skip_remaining == 1

    # Consume the 1 skip step after the immediate poll
    sched._disagg_ingested_count = 0
    decode_fns._process_decode_queue_fast(sched, False)
    assert len(all_reduces) == 3
    assert sched._fast_idle_skip_remaining == 0

    # If peer rank has non-prealloc work (local_work_code == -2 at index 89), do NOT skip!
    peer_override[89] = -2
    decode_fns._process_decode_queue_fast(sched, False)
    assert len(all_reduces) == 4
    assert sched._fast_idle_skip_remaining == 0


@pytest.mark.parametrize("bs", [9, 13, 15, 17, 23])
def test_r6_zero_fill_shared_logits_odd_bs_and_mixed_req_parity(
    load_cpu_triton, monkeypatch, bs
):
    op = load_cpu_triton(ATTN + "fp4_indexer_maca.py")
    slots_mod = load_cpu_triton(INDEX + "index_slots.py")
    monkeypatch.setenv("SGLANG_C550_DIRECT_INDEX", "1")

    gen = torch.Generator().manual_seed(20261218 + bs)
    m = bs * 8
    ratio = 2
    length = 140
    mapping = torch.randint(
        0, 128 * ratio, (bs, length * ratio + 8), dtype=torch.int32, generator=gen
    )
    req = torch.arange(bs, dtype=torch.int64).repeat_interleave(8)
    # Ascending per-group visible lengths (matching DSpark 8-token verify) across wide range
    base_vis = torch.randint(15, length - 8, (bs,), generator=gen)
    lens = (base_vis.repeat_interleave(8) + (torch.arange(m) % 8)).clamp(1, length)
    q = torch.randn(m, 32, 128, dtype=torch.bfloat16, generator=gen)
    weights = torch.randn(m, 32, generator=gen).abs()
    table = torch.randint(0, 256, (2, 64 * 68), dtype=torch.uint8, generator=gen)
    table[:, 64 * 64 :] = 125

    full = slots_mod.slots(mapping, req, lens, length, ratio)
    # 1) With TILE=32 (matching _fp4_index_logits_kernel_manual BLOCK_L=32), must be bit-exact vs manual out.fill_(-inf)
    monkeypatch.setenv("SGLANG_C550_INDEX_TILE", "32")
    ref_manual = op.fp4_index_logits_decode(q, weights, full, lens, table, 64, None)
    got_tile32 = op.fp4_index_logits_decode(
        q, weights, mapping, lens, table, 64, req, direct_ratio=ratio, direct_length=length
    )
    torch.testing.assert_close(got_tile32, ref_manual, rtol=0, atol=0)

    # 2) Production TILE=64: exact tail -inf mask & bit-exact vs full-slots shared_logits
    monkeypatch.setenv("SGLANG_C550_INDEX_TILE", "64")
    ref_shared = op.fp4_index_logits_decode(q, weights, full, lens, table, 64, req)
    got_direct = op.fp4_index_logits_decode(
        q, weights, mapping, lens, table, 64, req, direct_ratio=ratio, direct_length=length
    )
    cols = torch.arange(length)[None, :]
    assert torch.equal(got_direct == float("-inf"), cols >= lens[:, None])
    torch.testing.assert_close(got_direct, ref_shared, rtol=0, atol=0)

    # 3) Mixed-request fallback (`else:` branch inside shared_logits) with TILE=32 vs manual out.fill_(-inf)
    monkeypatch.setenv("SGLANG_C550_INDEX_TILE", "32")
    req_mixed = req.clone()
    req_mixed[3] = (req_mixed[3] + 1) % bs
    full_mixed = slots_mod.slots(mapping, req_mixed, lens, length, ratio)
    ref_mixed = op.fp4_index_logits_decode(q, weights, full_mixed, lens, table, 64, None)
    got_mixed = op.fp4_index_logits_decode(
        q,
        weights,
        mapping,
        lens,
        table,
        64,
        req_mixed,
        direct_ratio=ratio,
        direct_length=length,
    )
    assert torch.equal(got_mixed == float("-inf"), cols >= lens[:, None])
    torch.testing.assert_close(got_mixed, ref_mixed, rtol=0, atol=0)


def test_r6_fast_candidate_blocks_and_sparse_union_consume_parity(
    load_cpu_triton, monkeypatch
):
    fp4_mod = load_cpu_triton(ATTN + "fp4_indexer_maca.py")
    cb_mod = load_cpu_triton(ATTN + "candidate_blocks.py")
    slots_mod = load_cpu_triton(INDEX + "index_slots.py")
    monkeypatch.setenv("SGLANG_C550_DIRECT_INDEX", "1")
    monkeypatch.setenv("SGLANG_C550_FAST_CANDIDATE_BLOCKS", "1")
    monkeypatch.setenv("SGLANG_C550_SPARSE_CANDIDATE_CONSUME", "1")
    monkeypatch.setitem(sys.modules, "deep_select", None)

    gen = torch.Generator().manual_seed(20261219)
    bs = 3
    m = bs * 8
    lmax = 96
    topk_blocks = 6
    topk = 16
    ratio = 1

    mapping = torch.randint(0, 128, (bs, lmax + 8), dtype=torch.int32, generator=gen)
    req = torch.arange(bs, dtype=torch.int64).repeat_interleave(8)
    lens = torch.tensor(
        [80 + j for j in range(8)]
        + [45 + j for j in range(8)]
        + [9 + j for j in range(8)],
        dtype=torch.int64,
    )
    q_pub = torch.randn(m, 32, 128, dtype=torch.bfloat16, generator=gen)
    w_pub = torch.randn(m, 32, generator=gen)
    q_con = torch.randn(m, 32, 128, dtype=torch.bfloat16, generator=gen)
    w_con = torch.randn(m, 32, generator=gen)
    table = torch.randint(0, 256, (2, 64 * 68), dtype=torch.uint8, generator=gen)
    table[:, 64 * 64 :] = 126

    pub_scores = fp4_mod.fp4_index_logits_decode(
        q_pub,
        w_pub,
        mapping,
        lens,
        table,
        64,
        req,
        direct_ratio=ratio,
        direct_length=lmax,
    )
    # 1) Fast Triton candidate block selection (with deep_select unavailable!) matches torch ref
    fast_blks = cb_mod.select_candidate_block_ids(
        pub_scores, lens[:, None], topk_blocks=topk_blocks, block_size=8
    )
    ref_blks = cb_mod._select_candidate_block_ids_torch(
        pub_scores, lens[:, None], topk_blocks=topk_blocks, block_size=8
    )
    for r in range(m):
        assert set(fast_blks[r].tolist()) == set(ref_blks[r].tolist())

    # 2) Sparse candidate-block union scoring matches full-sequence scoring + topk_among_blocks
    assert fp4_mod.sparse_candidate_consume_enabled(q_con, req, mapping, ratio, 8)
    u_tuple = fp4_mod.build_candidate_block_union(fast_blks, lmax, block_size=8)
    assert u_tuple is not None
    union_blocks, union_counts, rel_blocks = u_tuple

    got_idx = fp4_mod.fp4_index_logits_decode_candidate_union(
        q_con,
        w_con,
        mapping,
        lens,
        table,
        64,
        req,
        fast_blks,
        union_blocks,
        union_counts,
        rel_blocks,
        direct_ratio=ratio,
        lmax=lmax,
        topk=topk,
    )
    full_slots = slots_mod.slots(mapping, req, lens, lmax, ratio)
    full_con_scores = fp4_mod.fp4_index_logits_decode(
        q_con, w_con, full_slots, lens, table, 64, None
    )
    ref_idx = cb_mod._topk_among_blocks_torch(
        full_con_scores, lens, fast_blks, topk, block_size=8
    )
    assert torch.equal(got_idx.sort(dim=-1).values, ref_idx.sort(dim=-1).values)

