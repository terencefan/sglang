"""CPU execution of the Round 2 dispatch guards and Triton kernels."""

import ast
import os
import sys
from types import SimpleNamespace as NS
from typing import Optional

import pytest
import torch
import triton
import triton.language as tl
from test_c550_decode_deep_opt import ATTN, ROOT
from test_c550_decode_deep_opt import load as _load

load = _load

FP8 = torch.float8_e4m3fn
BF = torch.bfloat16
GEMM = "kernels/ops/gemm/"


def functions(path, *names):
    path = ROOT / path
    tree = ast.parse(path.read_text())
    defs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name in names
        and (n.col_offset == 0 or path.name == "deepseek_v4_backend.py")
    ]
    assert len(defs) == len(names)
    ns = {
        "List": list,
        "Optional": Optional,
        "Tuple": tuple,
        "os": os,
        "torch": torch,
        "triton": triton,
        "tl": tl,
        "_is_maca": True,
        "_MACA_BF16_DOT": tl.constexpr(True),
        "__name__": __name__,
    }
    exec(compile(ast.Module(defs, []), str(path), "exec"), ns)  # noqa: S102
    return NS(**ns)


class DeviceWeight(torch.Tensor):
    is_cuda = True


@pytest.mark.parametrize("dtype", [torch.float32, BF, torch.float16])
def test_cache_inputs(load, monkeypatch, dtype):
    op = load(GEMM + "c550_dense.py")
    monkeypatch.setenv("PD_ROLE", "decode")
    monkeypatch.setenv("ELASTIC_DECODE_C550_DENSE", "1")
    monkeypatch.setenv("SGLANG_C550_DENSE_AUDIT", "1")
    w = torch.ones(64, 64, dtype=FP8).as_subclass(DeviceWeight)
    sw = torch.tensor([[1, 2], [3, 4]], dtype=dtype)
    op.prepare(w, sw)
    x = torch.ones(8, 80, dtype=BF)[:, :64]
    bias = torch.ones(64, dtype=BF)
    ref = torch.tensor([96, 224], dtype=BF).repeat_interleave(32).expand(8, -1)
    assert torch.equal(op.from_input(x, w, sw, (32, 32), bias, True), ref + 1)
    assert op.from_input(x, w, sw.T, [32, 32], None, False) is None
    assert op.from_input(x, w, sw, [128, 128], None, False) is None
    assert op.from_input(x, w, sw.clone(), [32, 32], None, False) is None
    a = x.contiguous().to(FP8).view(2, 4, 64)
    sx = torch.ones(2, 4, 2)
    assert torch.equal(op.project(a, w, sx, sw, [32, 32], BF), ref.reshape(2, 4, 64))
    assert op.project(a, w, sx.int(), sw, [32, 32], BF) is None
    assert op.project(a, w, sx, sw, [32, 32], torch.float16) is None
    monkeypatch.setenv("ELASTIC_DECODE_C550_DENSE", "0")
    assert op.project(a, w, sx, sw, [32, 32], BF) is None
    assert op.from_input(x, w, sw, [32, 32], None, False) is None


def test_unsupported_scales_and_cap(load, monkeypatch):
    op = load(GEMM + "c550_dense.py")
    w = torch.ones(32, 32, dtype=FP8).as_subclass(DeviceWeight)
    for sw in (
        torch.ones(1, 1, dtype=torch.uint8),
        torch.ones(32, 1),
        torch.ones(1, 2),
    ):
        op.prepare(w, sw)
    assert op._eligible_bytes == 0
    monkeypatch.setenv("SGLANG_C550_DENSE_MIB", "0")
    op.prepare(w, torch.ones(1, 1))
    assert not op._weights and op._eligible_bytes == 2048


@pytest.mark.parametrize("m", [8, 16, 32])
def test_small_config(m, monkeypatch):
    fn = functions(GEMM + "fp8_kernel.py", "_c550_small_m_config")._c550_small_m_config
    monkeypatch.delenv("SGLANG_C550_FP8_SMALL_M", raising=False)
    assert fn(m, 1792, 5120, 32, 32) is None
    monkeypatch.setenv("SGLANG_C550_FP8_SMALL_M", "1")
    for n, k, splits in [
        (1792, 5120, 4),
        (4096, 1280, 2),
        (5120, 1024, 2),
        (576, 5120, 8),
        (5120, 288, 1),
    ]:
        cfg = fn(m, n, k, 32, 32)
        assert cfg["BLOCK_SIZE_M"] == max(16, m)
        assert cfg["SPLIT_K"] == splits and k % (32 * splits) == 0
    for args in [(33, 64, 64, 32, 32), (8, 64, 64, 128, 128), (8, 64, 63, 32, 32)]:
        assert fn(*args) is None
    monkeypatch.setenv("PD_ROLE", "prefill")
    assert fn(m, 1792, 5120, 32, 32) is None


@pytest.fixture
def bf16_dot(monkeypatch):
    # This Triton interpreter feeds BF16 storage (uint16) into np.matmul.
    # Decode only at that boundary, keeping Triton's loads and stores intact.
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    dot = InterpreterBuilder.create_dot

    def convert(x):
        if x.dtype.scalar == tl.bfloat16:
            data = torch.from_numpy(x.data).view(BF).float().numpy()
            return TensorHandle(data, tl.float32)
        return x

    def wrapped(self, a, b, *args, **kwargs):
        return dot(self, convert(a), convert(b), *args, **kwargs)

    monkeypatch.setattr(InterpreterBuilder, "create_dot", wrapped)


def test_split_offsets_and_scales(load, bf16_dot):
    op = functions(
        GEMM + "fp8_kernel.py", "_w8a8_block_fp8_matmul", "_reduce_block_fp8_split_k"
    )
    m, n, k = 8, 64, 256
    a = torch.ones(m, k, dtype=BF)
    b = torch.ones(n, k, dtype=BF)
    sx = torch.arange(1, 9).float().expand(m, -1).contiguous()
    sw = torch.arange(1, 17).float().view(2, 8)
    parts = torch.empty(4, m, n)
    out = torch.empty(m, n)
    op._w8a8_block_fp8_matmul[(2, 4)](
        a,
        b,
        parts,
        sx,
        sw,
        m,
        n,
        k,
        32,
        32,
        k,
        1,
        1,
        k,
        n,
        1,
        8,
        1,
        1,
        8,
        16,
        32,
        32,
        1,
        False,
        4,
    )
    op._reduce_block_fp8_split_k[(2,)](parts, out, m * n, 4, 256)
    torch.testing.assert_close(out, (sx @ sw.T * 32).repeat_interleave(32, 1))


def test_backend_guard(monkeypatch):
    op = functions(
        "srt/layers/attention/deepseek_v4_backend.py",
        "c550_unpad_verify",
        "_c550_small_verify",
    )
    backend = NS(
        token_to_kv_pool=NS(dtype=FP8),
        is_dsv41=True,
        trtllm_attn=False,
        speculative_num_draft_tokens=8,
    )
    backend._c550_small_verify = op._c550_small_verify.__get__(backend)
    batch = NS(batch_size=1, forward_mode=NS(is_target_verify=lambda: True))
    check = op.c550_unpad_verify.__get__(backend)
    monkeypatch.setenv("SGLANG_METAX_FP8_KV_BF16_WORKSPACE", "1")
    monkeypatch.delenv("SGLANG_C550_SPARSE_UNPAD_HEADS", raising=False)
    assert not check(batch, 8, 8)
    monkeypatch.setenv("SGLANG_C550_SPARSE_UNPAD_HEADS", "1")
    assert check(batch, 8, 8)
    assert not check(batch, 16, 8) and not check(batch, 8, 64)
    batch.spec_info = NS(ragged_verify_layout=True)
    assert not check(batch, 8, 8)
    batch.spec_info = None
    backend.token_to_kv_pool.dtype = BF
    assert not check(batch, 8, 8)


@pytest.mark.parametrize("h", [8, 16])
def test_sparse_split(load, h, bf16_dot):
    op = load(ATTN + "c550_sparse_heads.py")
    torch.manual_seed(42)
    q = torch.randn(2, h, 512, dtype=BF)
    kv = torch.randn(70, 1, 512, dtype=BF)
    ids = torch.arange(70, dtype=torch.int32).repeat(2, 1)
    ids[0, 0] = 1
    ids[0, 32:64] = -1
    ids[1] = -1
    sink = torch.linspace(-2, 6, h)
    out, lse = op.split_attention(q, kv, ids, sink, 512**-0.5)
    assert lse is None and not out[1].any()
    visible = kv[ids[0, ids[0] >= 0].long(), 0].float()
    scores = q[0].float() @ visible.T / 512**0.5
    weights = torch.cat([scores, sink[:, None]], dim=1).softmax(1)
    ref = weights[:, :-1] @ visible
    torch.testing.assert_close(out[0, 0].float(), ref, atol=0.008, rtol=0.01)


def test_round1_dispatch_and_linear(load, monkeypatch):
    """A populated Round 1 cache must return before config lookup."""
    cache = load(GEMM + "c550_dense.py")
    monkeypatch.setitem(sys.modules, "sglang.kernels.ops.gemm.c550_dense", cache)
    monkeypatch.setenv("SGLANG_METAX_FP8_BF16_DOT", "1")
    monkeypatch.setenv("PD_ROLE", "decode")
    monkeypatch.setenv("ELASTIC_PREFILL_FP8_BF16_CEIL", "0")
    mm = functions(
        GEMM + "fp8_kernel.py", "w8a8_block_fp8_matmul_triton"
    ).w8a8_block_fp8_matmul_triton
    linear = functions(
        "srt/layers/quantization/fp8_utils.py", "triton_w8a8_block_fp8_linear"
    ).triton_w8a8_block_fp8_linear
    linear.__globals__["w8a8_block_fp8_matmul_triton"] = mm
    a = torch.ones(8, 64, dtype=FP8)
    w = torch.ones(32, 64, dtype=FP8).as_subclass(DeviceWeight)
    sx = torch.ones(8, 2)
    sw = torch.full((1, 2), 1 / 64)
    cache.prepare(w, sw)
    assert (mm(a, w, sx, sw, [32, 32], BF) == 1).all()
    bias = torch.ones(32, dtype=BF)
    for x, scale in [
        (a.view(2, 4, 64), sx.view(2, 4, 2)),
        (a.bfloat16().view(2, 4, 64), None),
    ]:
        out = linear(x, w, [32, 32], sw, scale, bias)
        assert out.shape == (2, 4, 32) and (out == 2).all()


@pytest.mark.parametrize("enabled", [False, True])
def test_decode_padding_contract(load, monkeypatch, enabled):
    op = load(ATTN + "maca_fp8_sparse_decode.py")
    prefix = "sglang.kernels.ops.attention.dsv4."
    monkeypatch.setitem(
        sys.modules, prefix + "dequant_k_cache", NS(gather_k_cache_paged=None)
    )
    monkeypatch.setitem(
        sys.modules, prefix + "kv_layout", NS(KVLayout=NS(V4=1, V41=2, V41_FP4=3))
    )
    monkeypatch.setenv("SGLANG_C550_SPARSE_UNPAD_HEADS", str(int(enabled)))
    q = torch.ones(8, 1, 8, 512, dtype=BF)
    cache = torch.empty(1, 128, 1, 528, dtype=torch.uint8)
    ids = torch.zeros(8, 128, dtype=torch.int32)
    sink = torch.arange(8).float()

    def gather(*args):
        args[6].zero_()

    monkeypatch.setattr(op, "gather_quantized", gather)

    def vendor(q, attn_sink, **kwargs):
        assert not enabled and q.shape == (8, 64, 512) and not q[:, 8:].any()
        assert torch.equal(attn_sink[:8], sink)
        return q, None, torch.ones(8, 64)

    def split(query, workspace, mapped, local_sink, scale):
        assert enabled and query.shape == (8, 8, 512) and local_sink is sink
        return query.unsqueeze(1), None

    monkeypatch.setitem(sys.modules, "flash_mla", NS(flash_mla_sparse_fwd=vendor))
    monkeypatch.setitem(
        sys.modules, prefix + "c550_sparse_heads", NS(split_attention=split)
    )
    out, lse = op.decode(q, cache, ids, None, sink, 512, 1.0, output_only=True)
    assert lse is None and torch.equal(out, q)


def test_uncached_small_m_end_to_end(load, monkeypatch, bf16_dot):
    cache = load(GEMM + "c550_dense.py")
    monkeypatch.setitem(sys.modules, "sglang.kernels.ops.gemm.c550_dense", cache)
    monkeypatch.setenv("SGLANG_C550_FP8_SMALL_M", "1")
    monkeypatch.setenv("PD_ROLE", "decode")
    monkeypatch.setenv("ELASTIC_PREFILL_FP8_BF16_CEIL", "0")
    op = functions(
        GEMM + "fp8_kernel.py",
        "w8a8_block_fp8_matmul_triton",
        "prepare_block_fp8_matmul_inputs",
        "_w8a8_block_fp8_matmul",
        "_reduce_block_fp8_split_k",
        "_c550_small_m_config",
        "select_w8a8_block_fp8_matmul_kernel",
    )
    op.w8a8_block_fp8_matmul_triton.__globals__.update(
        get_platform=lambda: NS(is_sm90=False), _is_gfx1250=False
    )
    m, n, k = 8, 32, 1024
    a = torch.ones(m, k, dtype=FP8)
    w = torch.ones(n, k, dtype=FP8)
    sx = torch.ones(m, k // 32)
    sw = torch.ones(n // 32, k // 32)
    sw[:, 16:] = 2
    out = op.w8a8_block_fp8_matmul_triton(a, w, sx, sw, [32, 32], BF)
    assert out.shape == (m, n) and (out == 1536).all()
