"""Run the decode kernels with the CPU Triton interpreter."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"
ATTN = "kernels/ops/attention/dsv4/"
INDEX = "srt/layers/attention/dsv4/v41_indexer/"


@pytest.fixture
def load(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    # Other CPU suites may import Triton before interpreter mode is set.
    from triton.language import standard

    for module in (tl, standard):
        for name, fn in list(vars(module).items()):
            if isinstance(fn, triton.runtime.jit.JITFunction):
                monkeypatch.setattr(module, name, triton.jit(fn.fn))
    monkeypatch.setenv("SGLANG_FP4_INDEXER_KERNEL", "manual")

    def module(path):
        spec = importlib.util.spec_from_file_location(
            "cpu_" + Path(path).stem, ROOT / path
        )
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        return mod

    return module


@pytest.mark.parametrize("bs", [1, 2, 3, 4, 5, 6, 7, 8])
def test_dedup_dispatch(load, monkeypatch, bs):
    op = load(ATTN + "maca_fp8_sparse_decode.py")
    lib = SimpleNamespace(fast=object())
    monkeypatch.delenv("SGLANG_C550_SMALL_DEDUP", raising=False)
    assert op._select_library(lib, 8, 512, bs) is (
        lib.fast if bs in (4, 6, 7, 8) else lib
    )
    monkeypatch.setenv("SGLANG_C550_SMALL_DEDUP", "shared")
    for width in (128, 512):
        assert op._select_library(lib, 8, width, bs) is (lib if bs == 5 else lib.fast)
    assert op._select_library(lib, 4, 128, bs) is lib
    assert op._select_library(lib, 8, 640, bs) is lib


@pytest.mark.parametrize("width", [128, 640])
def test_mask_padded_heads(load, width):
    op = load(ATTN + "maca_fp8_sparse_decode.py")
    out = torch.randn(3, 64, 512, dtype=torch.bfloat16)[:, :8]
    out[1].fill_(float("nan"))
    ids = torch.full((3, 1, width), -1, dtype=torch.int32)
    ids[0, 0, -1] = 0
    ids[2, 0, 0] = 11
    y, lse = op._output_only(out, ids)
    assert lse is None
    torch.testing.assert_close(
        y[:, 0], torch.where((ids >= 0).any(-1, keepdim=True), out, 0), rtol=0, atol=0
    )


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("mixed", [True, False])
def test_index_logits_and_selection(load, monkeypatch, ratio, mixed):
    op = load(ATTN + "fp4_indexer_maca.py")
    slots = load(INDEX + "index_slots.py")
    write = load(INDEX + "index_write.py")
    monkeypatch.setenv("SGLANG_C550_DIRECT_INDEX", "1")
    monkeypatch.setenv("SGLANG_C550_INDEX_TILE", "64")
    gen = torch.Generator().manual_seed(1214)
    length = 73
    mapping = torch.randint(
        0, 128 * ratio, (3, length * ratio + 5), dtype=torch.int32, generator=gen
    )
    req = torch.tensor([1, 0, 1, 2, 2, 0, 0, 1] if mixed else [1] * 8)
    lens = torch.tensor([0, 1, 12, 40, 62, 64, 65, 73])
    q = torch.randn(8, 32, 128, dtype=torch.bfloat16, generator=gen)
    weights = torch.randn(8, 32, generator=gen)
    table = torch.randint(0, 256, (2, 64 * 68), dtype=torch.uint8, generator=gen)
    table[:, 64 * 64 :] = 125
    args = (lens, table, 64, req)
    full = slots.slots(mapping, req, lens, length, ratio)
    ref = op.fp4_index_logits_decode(q, weights, full, *args)
    trial = op.fp4_index_logits_decode(
        q, weights, mapping, *args, direct_ratio=ratio, direct_length=length
    )
    torch.testing.assert_close(trial, ref, rtol=0, atol=0)
    assert torch.equal(
        torch.isfinite(trial), torch.arange(length)[None, :] < lens[:, None]
    )
    idx = trial.topk(7, sorted=False).indices
    pages = torch.empty(8, 9, dtype=torch.int32)[:, :7]
    raw = torch.empty_like(pages)
    write.write_sorted(idx, lens, mapping, pages, raw, req, ratio, length)
    chosen = idx.sort().values
    valid = chosen < lens[:, None]
    assert torch.equal(raw, torch.where(valid, chosen, -1))
    assert torch.equal(
        pages, torch.where(valid, mapping[req[:, None], chosen * ratio] // ratio, -1)
    )


def test_grid_and_guards(load, monkeypatch):
    op = load(ATTN + "fp4_indexer_maca.py")
    mapping = torch.empty(4, 64)
    q = torch.empty(8, 32, 128)
    req = torch.zeros(8)
    monkeypatch.delenv("SGLANG_C550_DIRECT_INDEX", raising=False)
    assert not op.direct_slots_enabled(q, req, mapping, 2)
    monkeypatch.setenv("SGLANG_C550_DIRECT_INDEX", "1")
    assert op.direct_slots_enabled(q, req, mapping, 2)
    assert not op.direct_slots_enabled(q, req, mapping[:, ::2], 2)
    assert not op.direct_slots_enabled(q[:7], req[:7], mapping, 2)
    assert not op.direct_slots_enabled(q, req, mapping, 4)
    for tile in (32, 64, 128):
        monkeypatch.setenv("SGLANG_C550_INDEX_TILE", str(tile))
        assert op._direct_grid(8, 131072) == (tile, 1024)
        assert op._direct_grid(32, 131072) == (tile, 256)
        assert op._direct_grid(16, 31) == (tile, 1)
    monkeypatch.setenv("SGLANG_C550_INDEX_TILE", "42")
    with pytest.raises(ValueError):
        op._direct_grid(8, 50)


def test_cache_budget(load, monkeypatch):
    op = load("kernels/ops/gemm/c550_dense.py")
    monkeypatch.delenv("SGLANG_C550_DENSE_MIB", raising=False)
    assert op.cache_limit() == 3 * 1024**3
    monkeypatch.setenv("PD_ROLE", "decode")
    monkeypatch.setenv("ELASTIC_DECODE_C550_DENSE", "1")
    monkeypatch.setenv("SGLANG_C550_DENSE_MIB", "1")

    class DeviceWeight(torch.Tensor):
        is_cuda = True

    w = torch.ones(512, 1024, dtype=torch.float8_e4m3fn).as_subclass(DeviceWeight)
    scale = torch.ones(16, 32)
    op.prepare(w, scale)
    op.prepare(w, scale)
    assert op._bytes == 1024**2
    op.prepare(w.clone(), scale)
    assert op._eligible_bytes == 2 * 1024**2 and len(op._weights) == 1
    x = torch.ones(1, 1024, dtype=torch.bfloat16)
    assert (op.from_input(x, w, scale, [32, 32], None, False) == 1024).all()


def test_sinkhorn_reducer(load, monkeypatch):
    # Extract only the real Triton reducer and torch oracle, avoiding TileLang imports.
    path = ROOT / "kernels/ops/layernorm/mhc.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if getattr(n, "name", None)
        in ("_hc_mix_reduce_sinkhorn_kernel", "_hc_split_sinkhorn_torch")
    ]
    ns = {"triton": triton, "tl": tl, "torch": torch}
    exec(compile(tree, str(path), "exec"), ns)  # noqa: S102
    parts = torch.randn(4, 3, 24)
    sq = torch.rand(4, 3) * 5120
    scale = torch.tensor([0.1, 0.3, 0.5])
    base = torch.randn(24)
    pre, post, comb = torch.empty(3, 4), torch.empty(3, 4), torch.empty(3, 4, 4)
    ns["_hc_mix_reduce_sinkhorn_kernel"][(3,)](
        parts,
        sq,
        scale,
        base,
        pre,
        post,
        comb,
        3,
        1 / 20480,
        1e-6,
        MIX=24,
        HC=4,
        NUM_SLICES=4,
        ITERS=20,
        EPS=1e-6,
        PART_MIX_MAJOR=False,
    )
    mixes = parts.sum(0) * torch.rsqrt(sq.sum(0) / 20480 + 1e-6)[:, None]
    refs = ns["_hc_split_sinkhorn_torch"](mixes[:, None], scale, base)
    for a, b in zip((pre, post, comb), refs):
        torch.testing.assert_close(a, b.squeeze(1), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("lengths", [True, False])
def test_alias_only_visible_matching_kv(load, lengths):
    op = load(ATTN + "maca_fp8_sparse_decode.py")
    # Small logical windows exercise both directions, duplicates, two groups,
    # a hidden first-row slot, out-of-range and invalid IDs. Use FP32 payloads
    # to isolate remapping from the CPU interpreter's FP8 conversion.
    ids = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [2, 3, 4, 5],
            [3, 2, 1, 0],
            [-1, 15, 0, 3],
            [2, 1, 0, 5],
            [6, 6, 6, 6],
            [5, 6, 7, 8],
            [7, 6, 5, 4],
            [6, 5, 4, 3],
            [9, 9, 9, 9],
            [3, 2, 1, 0],
            [7, 6, 5, 4],
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [3, 3, 3, 3],
        ],
        dtype=torch.int32,
    )
    lens = torch.tensor(
        [3, 4, 4, 3, 4, 4, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int32
    )
    raw = torch.full((10 * 528,), 127, dtype=torch.uint8)
    data = torch.arange(10 * 512, dtype=torch.float32).bfloat16().float()
    out = torch.full((ids.numel(), 512), float("nan"))
    mapped = torch.empty_like(ids)
    op._gather_single[(ids.numel(),)](
        raw,
        data,
        data,
        ids,
        out,
        lens,
        mapped,
        4,
        10,
        73,
        lengths,
        10,
        5280,
        512,
        528,
        True,
    )
    valid = (ids >= 0) & (ids < 10)
    if lengths:
        valid &= torch.arange(4) < lens[:, None]
    assert (mapped[~valid] == -1).all()
    assert mapped[1, 0] == 74
    assert mapped[1, 2] == (79 if lengths else 76)
    assert mapped[9, 0] == 106
    torch.testing.assert_close(
        out[mapped[valid].long() - 73], data.view(10, 512)[ids[valid].long()]
    )


def test_conversion_kernel_keeps_materialized_slots():
    tree = ast.parse((ROOT / ATTN / "fp4_indexer_maca.py").read_text())
    kernel = next(
        n
        for n in ast.walk(tree)
        if getattr(n, "name", None) == "_fp4_index_logits_kernel_cvt"
    )
    assert not any(
        isinstance(n, ast.Name) and n.id in {"req_ptr", "_read_slots"}
        for n in ast.walk(kernel)
    )


def test_norm_and_draft_combine(load, monkeypatch):
    ns = {"torch": torch, "tl": tl, "triton": triton}
    for file, names in [
        ("mhc", {"_hc_combine_kernel", "hc_combine", "hc_combine_head"}),
        ("hc_combine_norm", {"_hc_combine_norm", "hc_combine_norm"}),
    ]:
        path = ROOT / f"kernels/ops/layernorm/{file}.py"
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
        exec(compile(tree, str(path), "exec"), ns)  # noqa: S102
    gen = torch.Generator().manual_seed(123)
    x = torch.randn(2, 20480, generator=gen, dtype=torch.bfloat16)
    p = torch.rand(2, 4, generator=gen)
    w = torch.randn(5120, generator=gen, dtype=torch.bfloat16)
    import os

    ns.update(os=os, _is_maca=True)
    monkeypatch.setenv("SGLANG_C550_HC_HEAD", "1")
    out = ns["hc_combine_head"](x, p, 4)
    old = ns["hc_combine"](x.float(), p, 4, x.dtype)
    torch.testing.assert_close(out, old, atol=0, rtol=0)
    ref = torch.nn.functional.rms_norm(out.float(), (5120,), w.float(), eps=1e-6)
    fused = ns["hc_combine_norm"](x, p, w, 1e-6)
    torch.testing.assert_close(fused.float(), ref, rtol=0.008, atol=1e-5)
