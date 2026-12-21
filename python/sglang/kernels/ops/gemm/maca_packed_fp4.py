"""Experimental C550 packed-E2M1 grouped GEMM; BF16 dot, FP32 accumulation.

Weights remain packed. Only a tile is unpacked in registers. This is not native
FP4 arithmetic. Contiguous expert segments must be aligned to 128 rows.
"""
import os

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
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, COMPACT: tl.constexpr = False):
    tile = tl.program_id(0)
    if COMPACT:
        # Triples are (expert, first live row in this tile, end of expert).
        expert = tl.load(IDX + tile * 3)
        rows = tl.load(IDX + tile * 3 + 1) + tl.arange(0, BM)
        mask_m = rows < tl.load(IDX + tile * 3 + 2)
    else:
        rows = tile * BM + tl.arange(0, BM)
        expert = tl.load(IDX + tile * BM)
        mask_m = (rows < M) & (tl.load(IDX + rows, rows < M, -1) >= 0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    valid = expert >= 0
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
    store_rows = mask_m if COMPACT else rows < M
    tl.store(C + rows[:, None] * C0 + cols[None, :] * C1, acc,
             store_rows[:, None] & (cols[None, :] < N))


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

def _compact_tile_m(assignments: int) -> int:
    if assignments <= 512:
        return 16
    raw = os.environ.get("ELASTIC_PREFILL_MOE_TILE_M")
    if not raw:
        return 16
    if raw == "auto":
        if assignments >= 32768:
            return 128
        if assignments >= 12288:
            return 64
        return 32
    val = int(raw)
    return val if val in (16, 32, 64, 128) else 16


def pack_compact(hidden, ids, experts):
    """Sort assignments once and construct exact expert ranges for both GEMMs."""
    if (
        ids.numel() > 512
        and os.environ.get("ELASTIC_PREFILL_MOE_DIRECT_GATHER") == "1"
        and os.environ.get("ELASTIC_PREFILL_MOE_VENDOR_FP4") == "1"
    ):
        from sglang.srt.c550 import moe_w13

        if moe_w13.vendor_fp4_available():
            return moe_w13.pack_direct_gather(hidden, ids, experts)
    if ids.numel() <= 512:
        rows = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        flat_ids = ids.flatten().int()
        owners = torch.where((flat_ids >= 0) & (flat_ids < experts), flat_ids, -1)
        metadata = torch.stack((owners, rows, rows + 1), dim=1)
        return hidden.repeat_interleave(ids.shape[1], dim=0), rows.reshape_as(ids), metadata
    flat = ids.flatten().long()
    valid = (flat >= 0) & (flat < experts)
    ordered, permutation = torch.sort(torch.where(valid, flat, experts), stable=True)
    boundaries = torch.searchsorted(ordered, torch.arange(experts + 1, device=ids.device))
    counts = boundaries.diff()
    bm = _compact_tile_m(ids.numel())
    tiles = (counts + bm - 1) // bm
    owners = torch.repeat_interleave(torch.arange(experts, device=ids.device), tiles)
    tile_base = tiles.cumsum(0) - tiles
    first = boundaries[owners] + bm * (torch.arange(owners.numel(), device=ids.device) - tile_base[owners])
    metadata = torch.stack((owners, first, boundaries[owners + 1]), dim=1).int().contiguous()
    inverse = torch.empty_like(permutation)
    inverse.scatter_(0, permutation, torch.arange(flat.numel(), device=ids.device))
    return hidden.index_select(0, permutation // ids.shape[1]), inverse.int().reshape_as(ids), metadata


def compact_gemm(lhs, rhs, out, tiles):
    a, _ = lhs
    b, sb = rhs
    m, k = a.shape
    groups, n, packed_k = b.shape
    if a.dtype != torch.bfloat16 or packed_k * 2 != k or sb.shape != (groups, n, k // 32):
        raise ValueError("Invalid compact BF16/FP4 operands")
    if os.environ.get("ELASTIC_PREFILL_MOE_VENDOR_FP4") == "1":
        from sglang.srt.c550 import moe_w13

        if moe_w13.maybe_vendor_fp4_compact_gemm(a, b, sb, out, tiles):
            return
    out.zero_()  # Includes ignored assignments at the tail.
    if tiles.shape[0]:
        _gemm[(tiles.shape[0], triton.cdiv(n, 64))](
            a, a, b, sb, out, tiles, m, n, k, *a.stride(), 0, 0,
            *b.stride(), *sb.stride(), *out.stride(), False, False,
            sb.dtype == torch.uint8, _compact_tile_m(m), 64, 32, True, num_warps=4, num_stages=2)

_standard_compact = compact_gemm
def compact_gemm(lhs, rhs, out, tiles):
    if not (isinstance(tiles, tuple) and len(tiles) == 3):
        from sglang.kernels.ops.gemm.c550_multitile import prepared, project
        if prepared(rhs[0]):
            return project(lhs, rhs, out, tiles)
    return _standard_compact(lhs, rhs, out, tiles)
