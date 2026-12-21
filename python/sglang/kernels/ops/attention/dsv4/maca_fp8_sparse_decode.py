"""Decode FP8 paged storage through a selected-row BF16 sparse workspace.

Storage precision and page bytes remain unchanged. Only requested candidates
are dequantized on GPU; no full-pool expansion or persistent second cache.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_single(U8, FP8, BF16, IDS, OUT, LENGTH, MAPPED, WIDTH: tl.constexpr, LIMIT: tl.constexpr, OFFSET: tl.constexpr, HAS_LENGTH: tl.constexpr, PAGE: tl.constexpr, STRIDE: tl.constexpr,
            OUT_STRIDE: tl.constexpr, FORMAT: tl.constexpr, REUSE: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(IDS + row).to(tl.int64)
    col = tl.arange(0, 512)
    valid = (token >= 0) & (token < LIMIT)
    if HAS_LENGTH:
        valid &= row % WIDTH < tl.load(LENGTH + row // WIDTH)
    if REUSE:
        # Probe the first verify row, never another alias. SWA is commonly
        # shifted by +/-step. Sorted sparse rows may retain the same column.
        # Only exact, visible physical IDs can alias. FlashMLA runs after
        # this grid, so no CTA waits for another CTA to write its KV.
        step = (row // WIDTH) % 8
        first = row // (8 * WIDTH) * (8 * WIDTH)
        limit = WIDTH
        if HAS_LENGTH:
            limit = tl.minimum(WIDTH, tl.load(LENGTH + first // WIDTH))
        if valid & (step != 0):
            alias = row
            for sign in tl.static_range(-1, 2):
                pos = row % WIDTH + sign * step
                match = tl.load(IDS + first + pos, (pos >= 0) & (pos < limit), -1)
                alias = tl.where(match == token, first + pos, alias)
            if alias != row:
                tl.store(MAPPED + row, alias + OFFSET)
                return
    tl.store(MAPPED + row, tl.where(valid, row + OFFSET, -1))
    if valid:
        page = token // PAGE
        slot = token % PAGE
        base = page * STRIDE
        if FORMAT == 584:
            value = tl.load(FP8 + base + slot * 576 + col, col < 448, 0.0).to(tl.float32)
            scale = tl.load(U8 + base + PAGE * 576 + slot * 8 + col // 64,
                            col < 448, 127).to(tl.float32)
            nope = value * tl.exp2(scale - 127.0)
            rope = tl.load(BF16 + base // 2 + slot * 288 + 224 + tl.maximum(col - 448, 0),
                           col >= 448, 0.0).to(tl.float32)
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
            magnitude = tl.where(exponent == 0, mantissa * 0.5,
                                 (1.0 + mantissa * 0.5) * tl.exp2(exponent.to(tl.float32) - 1.0))
            value = tl.where((nibble & 8) != 0, -magnitude, magnitude)
            scale = tl.load(FP8 + base + PAGE * 256 + slot * 32 + col // 16).to(tl.float32)
            value *= scale
        tl.store(OUT + row * OUT_STRIDE + col, value.to(tl.bfloat16))
    else:
        tl.store(OUT + row * OUT_STRIDE + col, 0.)



def gather_single(cache, ids, page, out, format_bytes, length, mapped, limit, offset, reuse=False):
    raw = cache.as_strided((cache.shape[0] * cache.stride(0),), (1,)).view(torch.uint8)
    if ids.numel():
        _gather_single[(ids.numel(),)](
            raw, raw.view(torch.float8_e4m3fn), raw.view(torch.bfloat16), ids, out, length if length is not None else ids, mapped,
            WIDTH=ids.shape[1], LIMIT=limit, OFFSET=offset, HAS_LENGTH=length is not None,
            PAGE=page, STRIDE=cache.stride(0), OUT_STRIDE=out.stride(0),
            FORMAT=format_bytes, REUSE=reuse, num_warps=4,
        )


@triton.jit
def _gather(U8, FP8, BF16, IDS, OUT, LENGTH, MAPPED, WIDTH: tl.constexpr, LIMIT: tl.constexpr, OFFSET: tl.constexpr, HAS_LENGTH: tl.constexpr, PAGE: tl.constexpr, STRIDE: tl.constexpr,
            OUT_STRIDE: tl.constexpr, FORMAT: tl.constexpr):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    row = rows[:, None].to(tl.int64)
    token = tl.load(IDS + row).to(tl.int64)
    col = tl.arange(0, 512)[None, :]
    valid = (token >= 0) & (token < LIMIT)
    if HAS_LENGTH:
        valid &= row % WIDTH < tl.load(LENGTH + row // WIDTH)
    tl.store(MAPPED + row, tl.where(valid, row + OFFSET, -1))
    if tl.sum(tl.reshape(valid, (4,)).to(tl.int32), 0) > 0:
        token = tl.where(valid,token,0)
        page = token // PAGE
        slot = token % PAGE
        base = page * STRIDE
        if FORMAT == 584:
            value = tl.load(FP8 + base + slot * 576 + col, col < 448, 0.0).to(tl.float32)
            scale = tl.load(U8 + base + PAGE * 576 + slot * 8 + col // 64,
                            col < 448, 127).to(tl.float32)
            nope = value * tl.exp2(scale - 127.0)
            rope = tl.load(BF16 + base // 2 + slot * 288 + 224 + tl.maximum(col - 448, 0),
                           col >= 448, 0.0).to(tl.float32)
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
            magnitude = tl.where(exponent == 0, mantissa * 0.5,
                                 (1.0 + mantissa * 0.5) * tl.exp2(exponent.to(tl.float32) - 1.0))
            value = tl.where((nibble & 8) != 0, -magnitude, magnitude)
            scale = tl.load(FP8 + base + PAGE * 256 + slot * 32 + col // 16).to(tl.float32)
            value *= scale
        tl.store(OUT + row * OUT_STRIDE + col, tl.where(valid,value,0.).to(tl.bfloat16))
    else:
        tl.store(OUT + row * OUT_STRIDE + col, 0.)



def gather_quantized(cache, ids, page, out, format_bytes, length, mapped, limit, offset):
    raw = cache.as_strided((cache.shape[0] * cache.stride(0),), (1,)).view(torch.uint8)
    if ids.numel():
        if ids.numel() % 4:
            return gather_single(cache, ids, page, out, format_bytes, length, mapped, limit, offset)
        _gather[(ids.numel()//4,)](
            raw, raw.view(torch.float8_e4m3fn), raw.view(torch.bfloat16), ids, out, length if length is not None else ids, mapped,
            WIDTH=ids.shape[1], LIMIT=limit, OFFSET=offset, HAS_LENGTH=length is not None,
            PAGE=page, STRIDE=cache.stride(0), OUT_STRIDE=out.stride(0),
            FORMAT=format_bytes, num_warps=4,
        )



import ctypes as _ctypes
import os as _os
_DEDUP_LIB = None
_FP8_LUTS = {}

def _get_dedup_lib():
    global _DEDUP_LIB
    if _DEDUP_LIB is None:
        so = _os.environ.get("C550_SPARSE_GATHER_LIBRARY")
        if so and _os.path.isfile(so):
            lib = _ctypes.CDLL(so)
            signature = ([_ctypes.c_void_p] * 10 + [_ctypes.c_int] * 7
                         + [_ctypes.c_size_t] * 2 + [_ctypes.c_void_p])
            lib.dedup_gather_528.argtypes = signature
            sibling = _os.path.join(_os.path.dirname(so), "shared.cu.so")
            lib.fast = _ctypes.CDLL(sibling) if _os.path.isfile(sibling) else lib
            lib.fast.dedup_gather_528.argtypes = signature
            _DEDUP_LIB = lib
        else:
            _DEDUP_LIB = False
    return _DEDUP_LIB if _DEDUP_LIB is not False else None

def _get_fp8_lut(device):
    lut = _FP8_LUTS.get(device)
    if lut is None:
        u8 = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
        lut = u8.view(torch.float8_e4m3fn).to(torch.bfloat16).view(torch.uint16).contiguous()
        _FP8_LUTS[device] = lut
    return lut

def _select_library(lib, verify, width, requests):
    if verify == 8 and width in (128, 512):
        mode = _os.environ.get("SGLANG_C550_SMALL_DEDUP")
        if mode == "shared_all" and 1 <= requests <= 32:
            return lib.fast
        if requests in (4, 6, 7, 8) or (
            1 <= requests <= 3 and mode == "shared"
        ):
            return lib.fast
    return lib


@triton.jit
def _mask_output(X, IDS, Y, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                 SX: tl.constexpr, SH: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    ids = tl.load(IDS + row * WIDTH + col, col < WIDTH, -1)
    active = tl.max(ids, axis=0) >= 0
    d = tl.arange(0, 512)
    value = tl.load(X + row * SX + head * SH + d)
    tl.store(Y + (row * H + head) * 512 + d, tl.where(active, value, 0.0))


def _output_only(out, mapped):
    rows, heads, _ = out.shape
    width = mapped.shape[-1]
    result = torch.empty((rows, heads, 512), device=out.device, dtype=out.dtype)
    _mask_output[(rows, heads)](
        out, mapped, result, width, triton.next_power_of_2(width),
        out.stride(0), out.stride(1), heads,
    )
    return result.unsqueeze(1), None


def decode(q, k_cache, indices, topk_length, attn_sink, head_dim_v, softmax_scale,
           extra_k_cache=None, extra_indices=None, extra_topk_length=None, verify_tokens=1, output_only=False):
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import gather_k_cache_paged
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    if q.ndim != 4 or q.shape[1] != 1 or q.shape[-1] != 512 or head_dim_v != 512:
        raise ValueError('Expected flattened query rows [N,1,H,512]')
    if q.dtype != torch.bfloat16:
        raise ValueError('Selected-row adapter requires BF16 queries')
    batch = q.shape[0]
    scopes = [(k_cache, indices, topk_length)]
    if extra_k_cache is not None or extra_indices is not None:
        if extra_k_cache is None or extra_indices is None:
            raise ValueError('Extra cache and indices must be supplied together')
        scopes.append((extra_k_cache, extra_indices, extra_topk_length))
    reuse = (verify_tokens == 8 and batch in (8, 16, 24)
             and _os.environ.get("SGLANG_C550_SMALL_DEDUP") == "triton")
    dedup_lib = _get_dedup_lib() if (not reuse and verify_tokens > 1 and batch >= verify_tokens and batch % verify_tokens == 0) else None
    scope_plan = []
    count = 0
    for _c, _i, _l in scopes:
        _w = _i.numel() // batch
        _use_dedup = (dedup_lib is not None and _c.dtype != torch.bfloat16 and _c.shape[-1] == 528 and _w >= 128
                      and _w * verify_tokens <= 6144 and _i.dtype == torch.int32
                      and (_l is None or _l.dtype == torch.int32))
        if _use_dedup:
            _b_req = batch // verify_tokens
            _max_u = min(verify_tokens * _w, 6144)
            scope_plan.append((True, _b_req, _max_u, _b_req * _max_u))
            count += _b_req * _max_u
        else:
            scope_plan.append((False, 0, 0, _i.numel()))
            count += _i.numel()
    workspace = torch.empty((count, 1, 512), device=q.device, dtype=torch.bfloat16)
    rebased = []
    offset = 0
    for (cache, index, length), (use_dedup, b_req, max_u, alloc_rows) in zip(scopes, scope_plan):
        if cache.ndim != 4 or cache.shape[2] != 1 or index.shape[0] != batch:
            raise ValueError('Unexpected paged cache or sparse index shape')
        page = cache.shape[1]
        if cache.dtype == torch.bfloat16:
            layout = KVLayout.V4
        else:
            layouts = {584: KVLayout.V4, 528: KVLayout.V41, 288: KVLayout.V41_FP4}
            if cache.shape[-1] not in layouts or cache.element_size() != 1:
                raise ValueError('Unsupported quantized page format')
            layout = layouts[cache.shape[-1]]
        raw = cache.as_strided((cache.shape[0], cache.stride(0)), (cache.stride(0), 1))
        index = index.reshape(batch, -1)
        if cache.dtype != torch.bfloat16:
            if length is not None and length.numel()!=batch:
                raise ValueError('Expected one candidate length per query')
            end = offset + alloc_rows
            mapped = torch.empty(index.shape, device=index.device, dtype=torch.int32)
            if use_dedup:
                idx_c = index.contiguous()
                len_c = length.contiguous() if length is not None else None
                raw_flat = raw.as_strided((raw.shape[0] * raw.stride(0),), (1,)).view(torch.uint8)
                lut = _get_fp8_lut(index.device)
                selected = _select_library(dedup_lib, verify_tokens, idx_c.shape[1], b_req)
                if selected is not dedup_lib:
                    # shared.cu only touches ht_keys (B x 16384); skip unused ht_vals/uniq/rcnt alloc+memset.
                    ht_keys = torch.full(
                        (b_req, 16384), -1, device=index.device, dtype=torch.int32
                    )
                    ht_vals_ptr = uniq_ptr = rcnt_ptr = 0
                else:
                    ht_keys, ht_vals = torch.full(
                        (2, b_req, 16384), -1, device=index.device, dtype=torch.int32
                    ).unbind(0)
                    uniq = torch.empty((b_req, max_u), device=index.device, dtype=torch.int32)
                    rcnt = torch.zeros((b_req,), device=index.device, dtype=torch.int32)
                    ht_vals_ptr = ht_vals.data_ptr()
                    uniq_ptr = uniq.data_ptr()
                    rcnt_ptr = rcnt.data_ptr()
                rc = selected.dedup_gather_528(
                    raw_flat.data_ptr(), lut.data_ptr(),
                    idx_c.data_ptr(), len_c.data_ptr() if len_c is not None else 0,
                    mapped.data_ptr(), ht_keys.data_ptr(), ht_vals_ptr,
                    uniq_ptr, rcnt_ptr, workspace[offset:end].data_ptr(),
                    b_req, verify_tokens, idx_c.shape[1], cache.shape[0]*page, max_u, offset,
                    page, raw.stride(0), workspace.stride(0),
                    torch.cuda.current_stream(index.device).cuda_stream,
                )
                if rc != 0:
                    raise RuntimeError(f"dedup_gather_528 failed: {rc}")
            elif reuse and cache.shape[-1] == 528 and index.shape[1] in (128, 512):
                gather_single(
                    raw, index.contiguous(), page, workspace[offset:end], 528,
                    length.contiguous() if length is not None else None, mapped,
                    cache.shape[0] * page, offset, reuse=True,
                )
            else:
                gather_quantized(raw, index.contiguous(), page, workspace[offset:end], cache.shape[-1],
                                 length.contiguous() if length is not None else None, mapped,
                                 cache.shape[0]*page, offset)
            rebased.append(mapped)
            offset = end
            continue
        valid = (index >= 0) & (index < cache.shape[0] * page)
        if length is not None:
            if length.numel() != batch:
                raise ValueError('Expected one candidate length per query')
            valid &= torch.arange(index.shape[1], device=index.device)[None, :] < length.reshape(-1, 1)
        # The vendor quantized gather does not safely handle negative IDs.
        # Read a valid row for masked slots, then exclude them from attention.
        safe = torch.where(valid, index, 0).reshape(-1).contiguous()
        end = offset + safe.numel()
        gather_k_cache_paged(raw, safe, page_size=page, out=workspace[offset:end], layout=layout)
        workspace[offset:end].masked_fill_(~valid.reshape(-1, 1, 1), 0)
        mapped = torch.arange(offset, end, device=index.device, dtype=torch.int32).reshape_as(index)
        rebased.append(torch.where(valid, mapped, -1))
        offset = end
    mapped = rebased[0] if len(rebased) == 1 else torch.cat(rebased, dim=-1)
    mapped = mapped.unsqueeze(1).contiguous()
    heads = q.shape[2]
    if heads > 64:
        raise ValueError('This C550 adapter currently supports up to 64 query heads')
    query = q.squeeze(1).contiguous()
    sink = attn_sink
    if (
        output_only
        and heads in (8, 16)
        and sink is not None
        and sink.numel() == heads
        and 0 < mapped.shape[-1] <= 1024
        and _os.environ.get("SGLANG_C550_SPARSE_UNPAD_HEADS") == "1"
    ):
        from sglang.kernels.ops.attention.dsv4.c550_sparse_heads import split_attention

        return split_attention(query, workspace, mapped, sink, softmax_scale)

    from flash_mla import flash_mla_sparse_fwd
    if heads < 64:
        padded = query.new_zeros((batch, 64, 512))
        padded[:, :heads].copy_(query)
        query = padded
        if sink is not None:
            sink = torch.cat((sink.reshape(-1), sink.new_full((64 - heads,), float('inf'))))
    out, _, lse_log2 = flash_mla_sparse_fwd(
        q=query, kv=workspace, indices=mapped,
        sm_scale=softmax_scale, d_v=head_dim_v, attn_sink=sink,
    )
    out, lse_log2 = out[:, :heads], lse_log2[:, :heads]
    if output_only and out.stride(-1) == 1 and 0 < mapped.shape[-1] <= 1024:
        return _output_only(out, mapped)
    active = (mapped >= 0).any(dim=-1).squeeze(1)
    out = torch.where(active[:, None, None], out, 0)
    lse_log2 = torch.where(active[:, None], lse_log2, -float('inf'))
    return out.unsqueeze(1), (lse_log2 * math.log(2.0)).unsqueeze(-1)
