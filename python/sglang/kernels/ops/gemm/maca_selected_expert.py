"""Experimental C550 selected-expert staging with FP32 GEMM outputs.

Persistent weights remain FP4. The default stages one temporary BF16 expert.
SGLANG_METAX_BATCHED_SELECTED_EXPERTS=1 opts into bounded four-expert staging
when at least four experts are selected; it requires fixed-order GEMM.
This deliberately synchronizes CPU routing metadata and does not support graphs.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        av = tl.load(
            A + m[:, None] * A0 + k[None, :] * A1,
            (m[:, None] < M) & (k[None, :] < K),
            0,
        )
        bv = tl.load(
            B + k[:, None] * B0 + n[None, :] * B1,
            (k[:, None] < K) & (n[None, :] < N),
            0,
        )
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(C + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def fixed_order_mm(a, b, **kwargs):
    assert kwargs == {"out_dtype": torch.float32}
    assert (
        a.ndim == b.ndim == 2
        and a.dtype == b.dtype == torch.bfloat16
        and a.shape[1] == b.shape[0]
    )
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    # EP dispatch pads expert segments to 128 rows. Keep the narrow tile for
    # small segments and use the validated wider tile for padded segments.
    # BK and the accumulation order stay fixed in both cases.
    bn = 128 if m >= 128 else 64
    _mm[(triton.cdiv(m, 16), triton.cdiv(n, bn))](
        a, b, out, m, n, k, *a.stride(), *b.stride(), BN=bn, num_warps=4
    )
    return out


@triton.jit
def _weight(
    B,
    S,
    W,
    N: tl.constexpr,
    K: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    E: tl.constexpr,
    UE8: tl.constexpr,
    T: tl.constexpr,
):
    x = tl.program_id(0) * T + tl.arange(0, T)
    n = x // K
    k = x % K
    mask = x < N * K
    packed = tl.load(B + E * B0 + n * B1 + (k // 2) * B2, mask, 0).to(tl.uint8)
    nibble = (packed >> ((k % 2) * 4)) & 15
    exp = (nibble >> 1) & 3
    mantissa = nibble & 1
    magnitude = tl.where(
        exp == 0,
        mantissa.to(tl.float32) * 0.5,
        (1.0 + mantissa.to(tl.float32) * 0.5) * tl.exp2(exp.to(tl.float32) - 1.0),
    )
    v = tl.where((nibble & 8) != 0, -magnitude, magnitude)
    raw = tl.load(S + E * S0 + n * S1 + (k // 32) * S2, mask, 0).to(tl.float32)
    scale = tl.exp2(raw - 127.0) if UE8 else raw
    tl.store(W + x, v * scale, mask)


@triton.jit
def _activation(
    A,
    S,
    D,
    I,
    M: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    PACKED: tl.constexpr,
    GROUP: tl.constexpr,
    T: tl.constexpr,
):
    x = tl.program_id(0) * T + tl.arange(0, T)
    row = x // K
    k = x % K
    mask = x < M * K
    valid = tl.load(I + row, row < M, -1) >= 0
    a = tl.load(A + row * A0 + k * A1, mask & valid, 0.0).to(tl.float32)
    g = k // GROUP
    if PACKED:
        raw = tl.load(S + row * S0 + (g // 4) * S1, mask & valid, 0).to(tl.uint32)
        scale = tl.exp2(((raw >> ((g % 4) * 8)) & 255).to(tl.float32) - 127.0)
    else:
        scale = tl.load(S + row * S0 + g * S1, mask & valid, 0.0).to(tl.float32)
    tl.store(D + x, a * scale, mask)


def _selected_expert_segments(rows, groups):
    """Validate contiguous expert runs in one pass, preserving sorted dispatch."""
    segments = {}
    start = 0
    while start < len(rows):
        expert = rows[start]
        end = start + 1
        while end < len(rows) and rows[end] == expert:
            end += 1
        if expert >= 0:
            if expert >= groups:
                raise ValueError("Expert outside weight table")
            if expert in segments:
                raise ValueError("Selected expert rows must be contiguous")
            segments[expert] = (start, end)
        start = end
    return [(expert, *segments[expert]) for expert in sorted(segments)]


@triton.jit
def _batch_weight(
    B,
    S,
    W,
    D,
    N: tl.constexpr,
    K: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    UE8: tl.constexpr,
    T: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(D + slot * 3)
    x = tl.program_id(0) * T + tl.arange(0, T)
    n = x // K
    k = x % K
    mask = x < N * K
    packed = tl.load(B + expert * B0 + n * B1 + (k // 2) * B2, mask, 0).to(tl.uint8)
    nibble = (packed >> ((k % 2) * 4)) & 15
    exp = (nibble >> 1) & 3
    mantissa = nibble & 1
    magnitude = tl.where(
        exp == 0,
        mantissa.to(tl.float32) * 0.5,
        (1.0 + mantissa.to(tl.float32) * 0.5) * tl.exp2(exp.to(tl.float32) - 1.0),
    )
    v = tl.where((nibble & 8) != 0, -magnitude, magnitude)
    raw = tl.load(S + expert * S0 + n * S1 + (k // 32) * S2, mask, 0).to(tl.float32)
    scale = tl.exp2(raw - 127.0) if UE8 else raw
    tl.store(W + slot * N * K + x, v * scale, mask)


@triton.jit
def _batch_mm(
    A,
    W,
    C,
    D,
    N: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr = 16,
    BK: tl.constexpr = 32,
):
    slot = tl.program_id(2)
    lo = tl.load(D + slot * 3 + 1)
    hi = tl.load(D + slot * 3 + 2)
    local = tl.program_id(0) * BM + tl.arange(0, BM)
    m = lo + local
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        av = tl.load(
            A + m[:, None] * A0 + k[None, :] * A1,
            (m[:, None] < hi) & (k[None, :] < K),
            0,
        )
        bv = tl.load(
            W + slot * N * K + n[None, :] * K + k[:, None],
            (k[:, None] < K) & (n[None, :] < N),
            0,
        )
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(
        C + m[:, None] * C0 + n[None, :] * C1, acc, (m[:, None] < hi) & (n[None, :] < N)
    )


def expert_batches(segments, n, k, max_bytes=256 * (1 << 20), max_experts=4):
    # CPU descriptors only. Keep the admitted BN selection for every segment.
    if n <= 0 or k <= 0 or max_bytes < 2 * n * k or max_experts < 1:
        raise ValueError("Invalid bounded workspace geometry")
    limit = min(max_experts, max_bytes // (2 * n * k))
    batches = []
    for bn in (64, 128):
        matching = [s for s in segments if (128 if s[2] - s[1] >= 128 else 64) == bn]
        for start in range(0, len(matching), limit):
            batches.append((bn, matching[start : start + limit]))
    return batches


def grouped_gemm(lhs, rhs, out, indices, *, recipe_a=None, recipe_b=None):
    if recipe_a not in (None, (1, 32), (1, 128)) or recipe_b not in (None, (1, 32)):
        raise ValueError("Unsupported scale recipe")
    a, sa = lhs
    b, sb = rhs
    m, k = a.shape
    groups, n, packed_k = b.shape
    group = recipe_a[1] if recipe_a else 128
    expected = (groups, n, k // 32)
    transposed = (groups, k // 32, n)
    if expected == transposed:
        raise ValueError("Ambiguous weight scale layout")
    if sb.shape == transposed:
        sb = sb.transpose(-1, -2)
    if "metax" not in torch.__version__:
        raise RuntimeError("Diagnostic path requires MACA")
    if (
        a.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or k % 32
        or packed_k * 2 != k
        or m % 128
    ):
        raise ValueError("Unsupported input layout")
    if b.dtype not in (torch.uint8, torch.int8) or sb.dtype not in (
        torch.uint8,
        torch.float32,
    ):
        raise ValueError("Unsupported weight encoding")
    if (
        out.shape != (m, n)
        or out.dtype not in (torch.bfloat16, torch.float32)
        or indices.shape != (m,)
    ):
        raise ValueError("Unexpected output or indices")
    if sb.shape != (groups, n, k // 32):
        raise ValueError("Unexpected weight scale shape")
    if a.dtype == torch.float8_e4m3fn:
        if (
            k % group
            or sa is None
            or sa.ndim != 2
            or sa.dtype not in (torch.int32, torch.float32)
        ):
            raise ValueError("FP8 activation scales required")
        columns = (k // group + 3) // 4 if sa.dtype == torch.int32 else k // group
        if sa.shape != (m, columns):
            raise ValueError("FP8 activation scale shape disagrees with recipe")
    if indices.dtype not in (torch.int32, torch.int64) or indices.stride(0) != 1:
        raise ValueError("Expected contiguous integer expert indices")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("CPU metadata staging is not graph compatible")
    segments = _selected_expert_segments(indices.cpu().tolist(), groups)
    out.zero_()
    if not segments:
        return
    if a.dtype == torch.bfloat16:
        ad = a
    else:
        ad = torch.empty((m, k), device=a.device, dtype=torch.bfloat16)
        _activation[(triton.cdiv(m * k, 1024),)](
            a,
            sa,
            ad,
            indices,
            m,
            k,
            *a.stride(),
            *sa.stride(),
            sa.dtype == torch.int32,
            group,
            1024,
        )
    if (
        os.environ.get("SGLANG_METAX_BATCHED_SELECTED_EXPERTS") == "1"
        and len(segments) >= 4
    ):
        if os.environ.get("SGLANG_METAX_SELECTED_FIXED_ORDER_MM") != "1":
            raise RuntimeError("Batched staging requires fixed-order MM")
        batches = expert_batches(segments, n, k)
        slots = max(len(batch) for _, batch in batches)
        workspace = torch.empty((slots, n, k), device=a.device, dtype=torch.bfloat16)
        descriptors = torch.tensor(
            [segment for _, batch in batches for segment in batch],
            dtype=torch.int32,
            device=a.device,
        )
        cursor = 0
        for bn, batch in batches:
            descriptor = descriptors[cursor : cursor + len(batch)]
            cursor += len(batch)
            _batch_weight[(triton.cdiv(n * k, 1024), len(batch))](
                b,
                sb,
                workspace,
                descriptor,
                n,
                k,
                *b.stride(),
                *sb.stride(),
                sb.dtype == torch.uint8,
                1024,
            )
            rows = max(hi - lo for _, lo, hi in batch)
            _batch_mm[(triton.cdiv(rows, 16), triton.cdiv(n, bn), len(batch))](
                ad,
                workspace,
                out,
                descriptor,
                n,
                k,
                *ad.stride(),
                *out.stride(),
                BN=bn,
                num_warps=4,
            )
        return
    workspace = torch.empty((n, k), device=a.device, dtype=torch.bfloat16)
    for expert, lo, hi in segments:
        _weight[(triton.cdiv(n * k, 1024),)](
            b,
            sb,
            workspace,
            n,
            k,
            *b.stride(),
            *sb.stride(),
            expert,
            sb.dtype == torch.uint8,
            1024,
        )
        gemm = (
            fixed_order_mm
            if os.environ.get("SGLANG_METAX_SELECTED_FIXED_ORDER_MM") == "1"
            else torch.mm
        )
        accumulated = gemm(ad[lo:hi], workspace.T, out_dtype=torch.float32)
        out[lo:hi].copy_(accumulated)
