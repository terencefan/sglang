"""Opt-in MACA eager prefill primitives. No device initialization on import."""

import torch
import triton
import triton.language as tl


def eligible(inputs, q, weights, capacity):
    # A single request has consecutive local rows even with CP interleaving.
    # seq_lens_cpu is an upper bound; visibility always comes from positions.
    rows = q.shape[0]
    ratio = inputs.compress_ratio
    return (
        ratio in (1, 2)
        and inputs.seq_lens_cpu is not None
        and len(inputs.seq_lens_cpu) == inputs.req_pool_indices.numel() == 1
        and 65536 <= inputs.seq_lens_cpu[0] // ratio <= capacity // ratio
        and inputs.rows_per_request == [rows]
        and 1 <= rows <= 1024
        and q.is_cuda
        and q.dtype == weights.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[1] in (16, 32, 64)
        and q.shape[2] == 128
        and weights.shape == q.shape[:2]
    )


@triton.jit
def _score(
    Q,
    W,
    Buf,
    Slots,
    Request,
    S0,
    S1,
    RATIO: tl.constexpr,
    Lens,
    Out,
    R,
    L,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    H: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Decode each packed key once per BR queries. Fold GROUP queries and H
    # heads into the M axis of each dot; reduce heads only after ReLU.
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    d = tl.arange(0, 128)
    rid = tl.load(Request).to(tl.int64)
    token = tl.load(Slots + rid * S0 + cols * S1, cols < L, other=0)
    slot = token.to(tl.int64) // RATIO
    base = (slot // P) * STRIDE
    off = slot % P
    byte = tl.load(Buf + (base + off * 64)[:, None] + d[None, :] // 2).to(tl.int32)
    code = (byte >> ((d[None, :] % 2) * 4)) & 15
    e = (code >> 1) & 3
    m = (code & 1).to(tl.float32)
    value = tl.where(e == 0, m, 1.0 + m * 0.5) * ((e + 126) << 23).to(
        tl.float32, bitcast=True
    )
    exp = (
        tl.load(Buf + (base + P * 64 + off * 4)[:, None] + d[None, :] // 32).to(
            tl.int32
        )
        & 255
    )
    scale = tl.where(exp == 0, 0x00400000, exp << 23).to(tl.float32, bitcast=True)
    keys = (tl.where(code >= 8, -value, value) * scale).to(tl.bfloat16)
    for step in range(BR // GROUP):
        first = tl.program_id(1) * BR + step * GROUP
        rh = first * H + tl.arange(0, GROUP * H)
        rows = first + tl.arange(0, GROUP)
        q = tl.load(Q + rh[:, None] * 128 + d[None, :], rh[:, None] < R * H, other=0.0)
        w = tl.load(W + rh, rh < R * H, other=0.0)
        # Mirror BF16 einsum, product and reduction rounding in indexer.scores.
        dots = tl.dot(q, tl.trans(keys)).to(tl.bfloat16)
        products = (
            tl.maximum(dots.to(tl.float32), 0.0) * w[:, None].to(tl.float32)
        ).to(tl.bfloat16)
        scores = tl.sum(tl.reshape(products.to(tl.float32), (GROUP, H, BN)), 1).to(
            tl.bfloat16
        )
        ends = tl.load(Lens + rows, rows < R, other=0)
        result = tl.where(
            cols[None, :] < ends[:, None], scores.to(tl.float32), -float("inf")
        )
        tl.store(
            Out + rows[:, None] * L + cols[None, :],
            result,
            (rows[:, None] < R) & (cols[None, :] < L),
        )


def packed_scores(q, weights, buf, slots, lens, page_size, request, ratio):
    """slots is a strided view of req_to_token at compressed positions."""
    rows, heads, _ = q.shape
    length = slots.size(1)
    assert buf.ndim == 2 and buf.dtype in (torch.uint8, torch.int8)
    assert buf.stride(1) == 1 and buf.size(1) >= page_size * 68
    out = q.new_empty((rows, length), dtype=torch.float32)
    _score[(triton.cdiv(length, 32), triton.cdiv(rows, 16))](
        q.contiguous(),
        weights.contiguous(),
        buf,
        slots,
        request,
        *slots.stride(),
        ratio,
        lens.contiguous(),
        out,
        rows,
        length,
        page_size,
        buf.stride(0),
        heads,
        16,
        32,
        128 // heads,
        num_warps=4,
        num_stages=1,
    )
    return out


def split_topk(scores, k):
    """Exact global top-k by value. Ties may pick different valid positions."""
    rows, width = scores.shape
    tile = 16384
    parts, tail = divmod(width, tile)
    if parts < 2 or k > 1024 or not scores.is_contiguous():
        return scores.topk(k, dim=-1, sorted=False).indices
    chunks = scores[:, : parts * tile].view(rows, parts, tile)
    vals, ids = chunks.topk(k, dim=-1, sorted=False)
    ids += torch.arange(parts, device=scores.device)[None, :, None] * tile
    vals, ids = vals.flatten(1), ids.flatten(1)
    if tail:
        v, i = scores[:, parts * tile :].topk(min(k, tail), sorted=False)
        vals = torch.cat((vals, v), 1)
        ids = torch.cat((ids, i + parts * tile), 1)
    return ids.gather(1, vals.topk(k, sorted=False).indices)


@triton.jit
def _remap(
    Ids,
    Combined,
    Selected,
    Out,
    OLD,
    COUNT,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    i = row * WIDTH + col
    src = tl.load(Combined + i, col < WIDTH, other=-1)
    dst = row * K + col
    compressed = (col < K) & (src >= 0) & (src < OLD)
    token = tl.load(Ids + src, compressed, other=0)
    tl.store(Selected + dst, token, col < K)
    swa_or_pad = tl.where(src >= OLD, src - OLD + COUNT, src)
    tl.store(Out + i, tl.where(compressed, dst, swa_or_pad), col < WIDTH)


def compact_gather(ids, combined, k):
    """Gather at most rows*k compressed keys. SWA follows the compact region.

    Short rows may already contain SWA inside the first k columns. Preserve
    these positions, repeated keys, holes and padding without a GPU nonzero.
    """
    old = ids.numel()
    count = combined.shape[0] * k
    if not 0 < count < old:
        return ids, combined
    width = combined.shape[1]
    assert 0 < k <= width and combined.is_contiguous() and ids.is_contiguous()
    selected = ids.new_empty(count)
    rebased = torch.empty_like(combined)
    _remap[(combined.shape[0],)](
        ids,
        combined,
        selected,
        rebased,
        old,
        count,
        k,
        width,
        triton.next_power_of_2(width),
    )
    return selected, rebased


def cp_visible_lengths(lengths, extends, counts, rank, size):
    """Newest local row per request in interleaved global extend order.

    Tail-only layers retain a suffix of each request in the original layout.
    A rank with no local rows must not dequantize that request.
    """
    if (
        lengths is None
        or extends is None
        or len(lengths) != len(extends)
        or len(counts) != len(lengths)
    ):
        return None
    end = 0
    visible = []
    for length, extend, count in zip(lengths, extends, counts):
        end += extend
        lag = (end - 1 - rank) % size
        if count and (lag + (count - 1) * size >= extend or length < extend):
            return None
        visible.append(length - lag if count else 0)
    return visible


@triton.jit
def _gather_fp4(
    Buf,
    Map,
    Request,
    Slots,
    Out,
    L,
    S0,
    S1,
    STRIDE: tl.constexpr,
    P: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dims = tl.arange(0, 128)
    rid = tl.load(Request).to(tl.int64)
    token = tl.load(Map + rid * S0 + rows * RATIO * S1, rows < L, other=0)
    slot = token.to(tl.int64) // RATIO
    tl.store(Slots + rows, slot, rows < L)
    base = (slot // P) * STRIDE
    off = slot % P
    raw = tl.load(Buf + (base + off * 64)[:, None] + dims[None, :] // 2).to(tl.int32)
    code = (raw >> ((dims[None, :] % 2) * 4)) & 15
    # Exact E2M1 values without copying the CPU lookup table per request.
    e = (code >> 1) & 3
    m = (code & 1).to(tl.float32)
    magnitude = tl.where(e == 0, m, 1.0 + m * 0.5) * ((e + 126) << 23).to(
        tl.float32, bitcast=True
    )
    exp = (
        tl.load(Buf + (base + P * 64 + off * 4)[:, None] + dims[None, :] // 32).to(
            tl.int32
        )
        & 255
    )
    scale = tl.where(exp == 0, 0x00400000, exp << 23).to(tl.float32, bitcast=True)
    value = tl.where(code >= 8, -magnitude, magnitude) * scale
    tl.store(Out + rows[:, None] * 128 + dims[None, :], value, rows[:, None] < L)


def gather_fp4(buf, mapping, request, length, ratio, page):
    """Return physical slots and BF16 K with one launch and no host reads."""
    assert buf.ndim == 2 and buf.dtype in (torch.uint8, torch.int8)
    assert buf.stride(1) == 1 and buf.size(1) >= page * 68
    slots = mapping.new_empty(length, dtype=torch.int64)
    keys = buf.new_empty((length, 128), dtype=torch.bfloat16)
    _gather_fp4[(triton.cdiv(length, 32),)](
        buf,
        mapping,
        request,
        slots,
        keys,
        length,
        *mapping.stride(),
        buf.stride(0),
        page,
        ratio,
        32,
        num_warps=4,
    )
    return slots, keys
