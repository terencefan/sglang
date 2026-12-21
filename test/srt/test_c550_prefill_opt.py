"""Exercise actual prefill primitives using CPU torch and Triton's interpreter."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_c550_decode_deep_opt import load as _load
from test_c550_decode_r2_opt import GEMM, functions
from test_c550_decode_r2_opt import bf16_dot as _bf16_dot

load = _load
bf16_dot = _bf16_dot
OP = "srt/c550/prefill.py"


@pytest.mark.parametrize("heads,rows", [(16, 1), (32, 17), (64, 5)])
def test_paged_fp4(load, heads, rows, bf16_dot, monkeypatch):
    # Interpreter cast_impl truncates float32 instead of rounding to nearest.
    import triton.language as tl
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    cast = InterpreterBuilder.cast_impl

    def rtne(self, src, dst):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return TensorHandle(bits, tl.bfloat16)
        return cast(self, src, dst)

    monkeypatch.setattr(InterpreterBuilder, "cast_impl", rtne)
    op = load(OP)
    torch.manual_seed(42)
    page = 8
    buf = torch.randint(0, 256, (7, page * 68 + 13), dtype=torch.uint8)
    buf[:, page * 64 : page * 68].random_(125, 130)
    slots = torch.randperm(56)[:43].int()
    lens = torch.linspace(0, 43, rows).long() if rows > 1 else torch.tensor([43])
    q = torch.randint(-2, 3, (rows, heads, 128)).bfloat16()
    w = torch.randint(-2, 3, (rows, heads)).bfloat16()
    ratio = 2 if heads == 32 else 1
    mapping = torch.zeros((3, 43 * ratio + 4), dtype=torch.int32)
    view = mapping[:, : 43 * ratio : ratio]
    view[2] = slots * ratio
    out = op.packed_scores(q, w, buf, view, lens, page, torch.tensor([2]), ratio)
    lut = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    raw = buf[:, : page * 64].reshape(-1, 64)[slots]
    codes = torch.stack([raw & 15, raw >> 4], -1).flatten(1)
    scale = (buf[:, page * 64 : page * 68].reshape(-1, 4)[slots].float() - 127).exp2()
    k = (
        lut[(codes & 7).long()]
        * torch.where(codes < 8, 1.0, -1.0)
        * scale.repeat_interleave(32, 1)
    ).bfloat16()
    gathered, keys = op.gather_fp4(buf, mapping, torch.tensor([2]), 43, ratio, page)
    torch.testing.assert_close(gathered, slots.long())
    torch.testing.assert_close(keys, k, atol=0, rtol=0)
    ref = ((q @ k.T).relu() * w[:, :, None]).sum(1).float()
    ref.masked_fill_(torch.arange(43)[None, :] >= lens[:, None], -torch.inf)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.parametrize("width", [5000, 32768, 32769, 65535, 222208, 335104])
def test_split_topk(load, width):
    op = load(OP)
    scores = torch.randn(3, width)
    scores[0, 300:] = -torch.inf
    scores[1].zero_()
    scores[2, -1] = 100
    ids = op.split_topk(scores, 512)
    assert all(x.unique().numel() == 512 for x in ids)
    torch.testing.assert_close(
        scores.gather(1, ids).sort(descending=True).values, scores.topk(512).values
    )


def test_compact_gather(load):
    op = load(OP)
    ids = torch.randperm(30).int()
    idx = torch.tensor(
        [[0, -1, 0, 29, 30, 31, -1], [15, 33, 34, -1, -1, -1, -1]], dtype=torch.int32
    )
    old = idx.clone()
    selected, out = op.compact_gather(ids, idx, 4)
    assert selected.numel() == 8 and selected.is_contiguous()
    assert torch.equal(idx, old) and torch.equal(idx < 0, out < 0)
    swa = torch.arange(100, 105)
    mask = idx >= 0
    assert torch.equal(
        torch.cat([ids, swa])[idx[mask]], torch.cat([selected, swa])[out[mask]]
    )
    assert op.compact_gather(ids[:8], idx, 4)[1] is idx


@pytest.mark.parametrize("ratio", [1, 2])
def test_dispatch(load, ratio):
    op = load(OP)
    inp = NS(
        compress_ratio=ratio,
        seq_lens_cpu=[335404],
        rows_per_request=[38],
        req_pool_indices=torch.tensor([1]),
    )
    q = NS(shape=(38, 32, 128), ndim=3, is_cuda=True, dtype=torch.bfloat16)
    w = torch.empty(38, 32, dtype=torch.bfloat16)
    assert op.eligible(inp, q, w, 400000)
    assert not op.eligible(inp, q, w, 300000)
    for field, value in [
        ("rows_per_request", [37]),
        ("seq_lens_cpu", [1024]),
        ("seq_lens_cpu", [335404, 5]),
        ("compress_ratio", 4),
    ]:
        assert not op.eligible(NS(**{**vars(inp), field: value}), q, w, 400000)
    q.is_cuda = False
    assert not op.eligible(inp, q, w, 400000)


def test_prefill_small_m_double_gate(monkeypatch):
    fn = functions(GEMM + "fp8_kernel.py", "_c550_small_m_config")._c550_small_m_config
    monkeypatch.setenv("PD_ROLE", "prefill")
    for base, extra in [("0", "1"), ("1", "0"), ("1", "1")]:
        monkeypatch.setenv("SGLANG_C550_FP8_SMALL_M", base)
        monkeypatch.setenv("SGLANG_C550_PREFILL_FP8_SMALL_M", extra)
        assert bool(fn(32, 1792, 5120, 32, 32)) == (base == extra == "1")
        assert fn(38, 1792, 5120, 32, 32) is None


@pytest.mark.parametrize("ratio", [1, 2])
def test_cp_request_and_write(load, monkeypatch, ratio):
    """Exercise production generator, including a CP rank missing the final row."""
    import ast
    import os
    import sys

    from test_c550_decode_deep_opt import INDEX, ROOT

    path = ROOT / INDEX / "scoring.py"
    body = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("prefill_requests", "prefill_topk", "write_prefill")
    ]
    ns = {
        "torch": torch,
        "os": os,
        "_is_maca": True,
        "RequestScores": NS,
        "ChunkScores": NS,
        "dsv4_index_cache_kind": lambda: NS(is_fp4=True),
    }
    import __future__

    exec(  # noqa: S102
        compile(
            ast.Module(body, []),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        ns,
    )
    op = load(OP)
    monkeypatch.setitem(sys.modules, "sglang.srt.c550.prefill", op)
    monkeypatch.setenv("SGLANG_C550_PREFILL_INDEXER_QTILE", "1")
    monkeypatch.setenv("SGLANG_C550_PREFILL_SPLIT_TOPK", "1")
    from test_c550_decode_r2_opt import DeviceWeight

    length = 65536
    total = length * ratio
    q = torch.zeros(2, 32, 128, dtype=torch.bfloat16).as_subclass(DeviceWeight)
    table = torch.arange(2 * total, dtype=torch.int32).view(2, total)
    pos = torch.tensor([total - 12, total - 4])
    raw = torch.full((2, 3), -1, dtype=torch.int32)
    pages = raw.clone()
    inp = NS(
        indexer=NS(
            queries=lambda *_: q, head_weights=lambda _: q[:, :, 0], index_topk=3
        ),
        compress_ratio=ratio,
        layer_id=3,
        req_rows=None,
        positions=pos,
        req_pool_indices=torch.tensor([1]),
        freqs_cis=torch.empty(total),
        seq_lens_cpu=[total],
        rows_per_request=[2],
        q_lora=None,
        x=None,
        reset_outputs=lambda: None,
        out_raw_indices=raw,
        out_page_indices=pages,
    )

    def score(q, w, buf, slots, lens, page, request, r):
        assert slots.shape == (2, length) and page == 256 // ratio
        assert slots.data_ptr() == table.data_ptr() and r == ratio
        assert torch.equal(
            slots[request].flatten() // ratio, torch.arange(length, 2 * length)
        )
        assert torch.equal(lens, (pos + 1) // ratio)
        cols = torch.arange(length)
        return cols.float().expand(2, -1).masked_fill(cols >= lens[:, None], -torch.inf)

    monkeypatch.setattr(op, "packed_scores", score)
    pool = NS(
        get_index_k_with_scale_buffer=lambda _: None,
        get_index_k_page_size=lambda r: 256 // r,
    )
    [(request, chunks)] = ns["prefill_requests"](
        inputs=inp, token_to_kv_pool=pool, req_to_token=table
    )
    [chunk] = chunks
    ns["write_prefill"](inp, request, chunk, ns["prefill_topk"](chunk.scores, 3))
    assert torch.equal(raw, chunk.lens[:, None] - torch.tensor([3, 2, 1]))
    assert torch.equal(pages, raw + length)


@pytest.mark.parametrize("extends", [[1315], [614, 616, 609, 619], [1, 2, 3, 4, 8182]])
def test_cp_visible_lengths(load, extends):
    op = load(OP)
    lengths = [256 * (i + 1) + n for i, n in enumerate(extends)]
    for rank in range(8):
        offset = 0
        counts, expected = [], []
        for n, length in zip(extends, lengths):
            positions = list(range(length - n + (rank - offset) % 8, length, 8))
            counts.append(len(positions))
            expected.append(positions[-1] + 1 if positions else 0)
            offset += n
        assert op.cp_visible_lengths(lengths, extends, counts, rank, 8) == expected
        assert op.cp_visible_lengths(lengths, extends, [], rank, 8) is None
        assert (
            op.cp_visible_lengths(lengths, extends, [8192] * len(extends), rank, 8)
            is None
        )


@pytest.mark.parametrize("ratio", [1, 2])
def test_no_sync_ragged_index(load, monkeypatch, ratio):
    import __future__
    import ast
    import os
    from test_c550_decode_deep_opt import INDEX, ROOT

    path = ROOT / INDEX / "scoring.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if getattr(n, "name", None)
        in {"prefill_requests", "_score_chunks", "write_prefill"}
    ]
    ns = dict(
        torch=torch,
        os=os,
        _is_maca=True,
        RequestScores=lambda **kw: NS(direct_ratio=0, **kw),
        ChunkScores=NS,
        _TORCH_SCORE_BUDGET_BYTES=1024 * 1024,
    )
    exec(
        compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), ns
    )
    monkeypatch.setenv("ELASTIC_PREFILL_INDEXER_FUSED", "1")
    monkeypatch.delenv("SGLANG_C550_PREFILL_INDEXER_QTILE", raising=False)
    q = torch.arange(5.0).reshape(5, 1, 1)
    pos = torch.tensor([9, 17, 8, 16, 15])
    table = torch.arange(4 * 24).reshape(4, 24).int()
    raw = torch.empty((5, 3), dtype=torch.int32)
    pages = torch.empty_like(raw)
    inputs = NS(
        indexer=NS(
            queries=lambda *_: q,
            head_weights=lambda _: q[:, :, 0],
            index_topk=3,
            scores=lambda q, k, w: q[:, :, 0] + k[None, :],
        ),
        req_rows=None,
        positions=pos,
        compress_ratio=ratio,
        q_lora=None,
        freqs_cis=torch.empty(24),
        x=None,
        layer_id=2,
        req_pool_indices=torch.tensor([3, 1, 0, 2]),
        rows_per_request=[2, 0, 2, 1],
        rows_per_request_device=torch.tensor([2, 0, 2, 1]),
        cp_visible_lens_cpu=[18, 0, 17, 16],
        reset_outputs=lambda: (raw.fill_(-1), pages.fill_(-1)),
        out_page_indices=pages,
        out_raw_indices=raw,
    )
    pool = NS(get_low_ratio_index_k_dequant=lambda layer, slots: slots.float())

    def run():
        scores = []
        for request, chunks in ns["prefill_requests"](
            inputs=inputs, token_to_kv_pool=pool, req_to_token=table
        ):
            for chunk in chunks:
                scores.append(chunk.scores)
                ns["write_prefill"](
                    inputs, request, chunk, chunk.scores.topk(3).indices
                )
        return raw.clone(), pages.clone(), *scores

    monkeypatch.setenv("SGLANG_C550_PREFILL_INDEXER_NO_SYNC", "0")
    baseline = run()
    monkeypatch.setenv("SGLANG_C550_PREFILL_INDEXER_NO_SYNC", "1")

    def forbidden(*args, **kw):
        raise AssertionError("host readback")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "unique_consecutive", forbidden)
        for name in ("tolist", "nonzero", "item"):
            patch.setattr(torch.Tensor, name, forbidden)
        actual = run()
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


def test_prefill_hc_strided_and_combine(load):
    import ast
    import triton
    import triton.language as tl
    from test_c550_decode_deep_opt import ROOT

    op = load("kernels/ops/layernorm/mhc_post_combine.py")
    path = ROOT / "kernels/ops/layernorm/hc_combine_norm.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if getattr(n, "name", None) in {"_hc_combine_norm_prefill", "hc_combine_norm"}
    ]
    ns = dict(torch=torch, triton=triton, tl=tl)
    exec(compile(tree, str(path), "exec"), ns)
    # Exact integer sums isolate the BF16 interpreter's truncating intermediate cast.
    x = torch.randint(-2, 3, (97, 4, 5120)).bfloat16()
    pre = torch.randint(-1, 2, (97, 8)).float()[:, :4]
    weight = torch.randn(5120).bfloat16()
    first = op.hc_norm_prefill(x[:, 0, :], weight, 1e-6)
    combined = ns["hc_combine_norm"](x.flatten(1), pre, weight, 1e-6)
    for out, ref in [
        (first, x[:, 0, :].float()),
        (combined, (x.float() * pre[:, :, None]).sum(1)),
    ]:
        expected = torch.nn.functional.rms_norm(ref, (5120,), weight.float(), eps=1e-6)
        torch.testing.assert_close(out.float(), expected, rtol=0.008, atol=1e-5)
