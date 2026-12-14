"""Experimental C550 packed-E2M1 grouped GEMM; BF16 dot, FP32 accumulation.

Weights remain packed. Only a tile is unpacked in registers. This is not native
FP4 arithmetic. Contiguous expert segments must be aligned to 128 rows.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(A, AS, B, BS, C, IDX,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          A0: tl.constexpr, A1: tl.constexpr,
          AS0: tl.constexpr, AS1: tl.constexpr,
          B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr,
          BS0: tl.constexpr, BS1: tl.constexpr, BS2: tl.constexpr,
          C0: tl.constexpr, C1: tl.constexpr,
          A_FP8: tl.constexpr, A_PACKED_SCALE: tl.constexpr,
          B_UE8M0: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    expert = tl.load(IDX + tl.program_id(0) * BM)
    valid = expert >= 0
    # Segments are 128-aligned, hence a tile never crosses expert ownership.
    row_experts = tl.load(IDX + rows, rows < M, -1)
    mask_m = (rows < M) & (row_experts >= 0)
    acc = tl.zeros((BM, BN), tl.float32)
    if valid:
        for start in range(tl.cdiv(K, BK)):
            ks = start * BK + tl.arange(0, BK)
            a = tl.load(A + rows[:, None] * A0 + ks[None, :] * A1,
                        mask_m[:, None] & (ks[None, :] < K), 0.0).to(tl.float32)
            if A_FP8:
                group = ks // 128
                if A_PACKED_SCALE:
                    raw = tl.load(AS + rows[:, None] * AS0 + (group[None, :] // 4) * AS1,
                                  mask_m[:, None] & (ks[None, :] < K), 0).to(tl.uint32)
                    exponent = (raw >> ((group[None, :] % 4) * 8)) & 255
                    scale_a = tl.exp2(exponent.to(tl.float32) - 127.0)
                else:
                    scale_a = tl.load(AS + rows[:, None] * AS0 + group[None, :] * AS1,
                                      mask_m[:, None] & (ks[None, :] < K), 0)
                a *= scale_a
            packed = tl.load(B + expert * B0 + cols[None, :] * B1 + (ks[:, None] // 2) * B2,
                             (cols[None, :] < N) & (ks[:, None] < K), 0).to(tl.uint8)
            nibble = (packed >> ((ks[:, None] % 2) * 4)) & 15
            exponent = (nibble >> 1) & 3
            mantissa = nibble & 1
            magnitude = tl.where(exponent == 0, mantissa.to(tl.float32) * 0.5,
                                 (1.0 + mantissa.to(tl.float32) * 0.5) * tl.exp2(exponent.to(tl.float32) - 1))
            value = tl.where((nibble & 8) != 0, -magnitude, magnitude)
            raw_scale = tl.load(BS + expert * BS0 + cols[None, :] * BS1 + (ks[:, None] // 32) * BS2,
                                (cols[None, :] < N) & (ks[:, None] < K), 0)
            if B_UE8M0:
                scale_b = tl.exp2(raw_scale.to(tl.float32) - 127.0)
            else:
                scale_b = raw_scale.to(tl.float32)
            b = value * scale_b
            acc += tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
    tl.store(C + rows[:, None] * C0 + cols[None, :] * C1, acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def grouped_gemm(lhs, rhs, out, m_indices, *, recipe_a=None, recipe_b=None):
    a, sa = lhs
    b, sb = rhs
    if 'metax' not in torch.__version__:
        raise RuntimeError('This experimental kernel requires MACA')
    m, k = a.shape
    groups, n, packed_k = b.shape
    if k % 32 or packed_k * 2 != k or m % 128:
        raise ValueError('Expected block-32 packed weights and 128-aligned expert segments')
    if b.dtype not in (torch.int8, torch.uint8) or sb.shape != (groups, n, k // 32):
        raise ValueError('Unexpected packed FP4 weight/scale layout')
    if a.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError('Expected BF16 or block-128 FP8 activations')
    if out.shape != (m, n) or out.dtype != torch.bfloat16 or m_indices.shape != (m,):
        raise ValueError('Unexpected output/index layout')
    if recipe_b not in (None, (1, 32)) or recipe_a not in (None, (1, 128)):
        raise ValueError('Unexpected scale recipe')
    is_fp8 = a.dtype == torch.float8_e4m3fn
    if is_fp8 and (sa is None or sa.ndim != 2):
        raise ValueError('FP8 activation scales required')
    if sb.dtype not in (torch.uint8, torch.float32):
        raise ValueError('Expected UE8M0 bytes or FP32 weight scales')
    if not m:
        return
    _gemm[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
        a, sa if sa is not None else a, b, sb, out, m_indices,
        m, n, k, *a.stride(), *(sa.stride() if sa is not None else (0, 0)),
        *b.stride(), *sb.stride(), *out.stride(), is_fp8,
        bool(is_fp8 and sa.dtype == torch.int32), sb.dtype == torch.uint8,
        16, 64, 32, num_warps=4, num_stages=2,
    )
