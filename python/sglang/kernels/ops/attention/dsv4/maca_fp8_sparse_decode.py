"""Decode FP8 paged storage through a selected-row BF16 sparse workspace.

Storage precision and page bytes remain unchanged. Only requested candidates
are dequantized on GPU; no full-pool expansion or persistent second cache.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    U8,
    FP8,
    BF16,
    IDS,
    OUT,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    FORMAT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(IDS + row).to(tl.int64)
    col = tl.arange(0, 512)
    page = token // PAGE
    slot = token % PAGE
    base = page * STRIDE
    if FORMAT == 584:
        value = tl.load(FP8 + base + slot * 576 + col, col < 448, 0.0).to(tl.float32)
        scale = tl.load(
            U8 + base + PAGE * 576 + slot * 8 + col // 64, col < 448, 127
        ).to(tl.float32)
        nope = value * tl.exp2(scale - 127.0)
        rope = tl.load(
            BF16 + base // 2 + slot * 288 + 224 + tl.maximum(col - 448, 0),
            col >= 448,
            0.0,
        ).to(tl.float32)
        value = tl.where(col < 448, nope, rope)
    elif FORMAT == 528:
        value = tl.load(FP8 + base + slot * 512 + col).to(tl.float32)
        scale = tl.load(U8 + base + PAGE * 512 + slot * 16 + col // 32).to(tl.float32)
        value *= tl.exp2(scale - 127.0)
    else:
        packed = tl.load(U8 + base + slot * 256 + col // 2).to(tl.uint8)
        nibble = (packed >> ((col % 2) * 4)) & 15
        exponent = (nibble >> 1) & 3
        mantissa = (nibble & 1).to(tl.float32)
        magnitude = tl.where(
            exponent == 0,
            mantissa * 0.5,
            (1.0 + mantissa * 0.5) * tl.exp2(exponent.to(tl.float32) - 1.0),
        )
        value = tl.where((nibble & 8) != 0, -magnitude, magnitude)
        scale = tl.load(FP8 + base + PAGE * 256 + slot * 32 + col // 16).to(tl.float32)
        value *= scale
    tl.store(OUT + row * OUT_STRIDE + col, value.to(tl.bfloat16))


def gather_quantized(cache, ids, page, out, format_bytes):
    raw = cache.as_strided((cache.shape[0] * cache.stride(0),), (1,)).view(torch.uint8)
    if ids.numel():
        _gather[(ids.numel(),)](
            raw,
            raw.view(torch.float8_e4m3fn),
            raw.view(torch.bfloat16),
            ids,
            out,
            PAGE=page,
            STRIDE=cache.stride(0),
            OUT_STRIDE=out.stride(0),
            FORMAT=format_bytes,
            num_warps=4,
        )


def decode(
    q,
    k_cache,
    indices,
    topk_length,
    attn_sink,
    head_dim_v,
    softmax_scale,
    extra_k_cache=None,
    extra_indices=None,
    extra_topk_length=None,
):
    from flash_mla import flash_mla_sparse_fwd

    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import gather_k_cache_paged
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    if q.ndim != 4 or q.shape[1] != 1 or q.shape[-1] != 512 or head_dim_v != 512:
        raise ValueError("Expected flattened query rows [N,1,H,512]")
    if q.dtype != torch.bfloat16:
        raise ValueError("Selected-row adapter requires BF16 queries")
    batch = q.shape[0]
    scopes = [(k_cache, indices, topk_length)]
    if extra_k_cache is not None or extra_indices is not None:
        if extra_k_cache is None or extra_indices is None:
            raise ValueError("Extra cache and indices must be supplied together")
        scopes.append((extra_k_cache, extra_indices, extra_topk_length))
    count = sum(index.numel() for _, index, _ in scopes)
    workspace = torch.empty((count, 1, 512), device=q.device, dtype=torch.bfloat16)
    rebased = []
    offset = 0
    for cache, index, length in scopes:
        if cache.ndim != 4 or cache.shape[2] != 1 or index.shape[0] != batch:
            raise ValueError("Unexpected paged cache or sparse index shape")
        page = cache.shape[1]
        if cache.dtype == torch.bfloat16:
            layout = KVLayout.V4
        else:
            layouts = {584: KVLayout.V4, 528: KVLayout.V41, 288: KVLayout.V41_FP4}
            if cache.shape[-1] not in layouts or cache.element_size() != 1:
                raise ValueError("Unsupported quantized page format")
            layout = layouts[cache.shape[-1]]
        raw = cache.as_strided((cache.shape[0], cache.stride(0)), (cache.stride(0), 1))
        index = index.reshape(batch, -1)
        valid = (index >= 0) & (index < cache.shape[0] * page)
        if length is not None:
            if length.numel() != batch:
                raise ValueError("Expected one candidate length per query")
            valid &= torch.arange(index.shape[1], device=index.device)[
                None, :
            ] < length.reshape(-1, 1)
        # The vendor quantized gather does not safely handle negative IDs.
        # Read a valid row for masked slots, then exclude them from attention.
        safe = torch.where(valid, index, 0).reshape(-1).contiguous()
        end = offset + safe.numel()
        if cache.dtype == torch.bfloat16:
            gather_k_cache_paged(
                raw, safe, page_size=page, out=workspace[offset:end], layout=layout
            )
        else:
            gather_quantized(raw, safe, page, workspace[offset:end], cache.shape[-1])
        workspace[offset:end].masked_fill_(~valid.reshape(-1, 1, 1), 0)
        mapped = torch.arange(
            offset, end, device=index.device, dtype=torch.int32
        ).reshape_as(index)
        rebased.append(torch.where(valid, mapped, -1))
        offset = end
    mapped = torch.cat(rebased, dim=-1).unsqueeze(1).contiguous()
    heads = q.shape[2]
    if heads > 64:
        raise ValueError("This C550 adapter currently supports up to 64 query heads")
    query = q.squeeze(1).contiguous()
    sink = attn_sink
    if heads < 64:
        padded = query.new_zeros((batch, 64, 512))
        padded[:, :heads].copy_(query)
        query = padded
        if sink is not None:
            sink = torch.cat(
                (sink.reshape(-1), sink.new_full((64 - heads,), float("inf")))
            )
    out, _, lse_log2 = flash_mla_sparse_fwd(
        q=query,
        kv=workspace,
        indices=mapped,
        sm_scale=softmax_scale,
        d_v=head_dim_v,
        attn_sink=sink,
    )
    out, lse_log2 = out[:, :heads], lse_log2[:, :heads]
    active = (mapped >= 0).any(dim=-1).squeeze(1)
    out = torch.where(active[:, None, None], out, 0)
    lse_log2 = torch.where(active[:, None], lse_log2, -float("inf"))
    return out.unsqueeze(1), (lse_log2 * math.log(2.0)).unsqueeze(-1)
