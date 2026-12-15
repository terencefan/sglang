"""Experimental TP8 output-only attention over already gathered BF16 rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(
    Q,
    KV,
    IDS,
    ACC,
    MAX,
    DEN,
    scale,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    h = tl.arange(0, 16)
    d = tl.arange(0, 512)
    col = split * TILE + tl.arange(0, TILE)
    ids = tl.load(IDS + row * WIDTH + col, col < WIDTH, -1)
    q = tl.load(Q + (row * H + h[:, None]) * 512 + d[None, :], h[:, None] < H, 0.0)
    kv = tl.load(KV + ids[:, None] * 512 + d[None, :], ids[:, None] >= 0, 0.0)
    logits = tl.dot(q, tl.trans(kv)) * (scale * 1.4426950408889634)
    logits = tl.where(ids[None, :] >= 0, logits, -float("inf"))
    peak = tl.max(logits, axis=1)
    p = tl.exp2(logits - tl.where(peak == -float("inf"), 0.0, peak)[:, None])
    acc = tl.dot(p.to(kv.dtype), kv)
    dst = (row * H + h) * S + split
    tl.store(MAX + dst, peak, h < H)
    tl.store(DEN + dst, tl.sum(p, axis=1), h < H)
    tl.store(ACC + dst[:, None] * 512 + d[None, :], acc, h[:, None] < H)


@triton.jit
def _merge(
    ACC, MAX, DEN, SINK, OUT, H: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr
):
    head = tl.program_id(0)
    d = tl.program_id(1) * 128 + tl.arange(0, 128)
    s = tl.arange(0, BLOCK)
    pos = head * S + s
    peak = tl.load(MAX + pos, s < S, -float("inf"))
    den = tl.load(DEN + pos, s < S, 0.0)
    sink = tl.load(SINK + head % H).to(tl.float32) * 1.4426950408889634
    top = tl.maximum(tl.max(peak, axis=0), sink)
    top = tl.where(top == -float("inf"), 0.0, top)
    w = tl.exp2(peak - top)
    total = tl.sum(den * w, axis=0) + tl.exp2(sink - top)
    acc = tl.load(ACC + pos[:, None] * 512 + d[None, :], s[:, None] < S, 0.0)
    value = tl.sum(acc * w[:, None], axis=0)
    tl.store(
        OUT + head * 512 + d,
        tl.where(total > 0, value / tl.where(total > 0, total, 1.0), 0.0),
    )


def split_attention(q, workspace, mapped, sink, scale):
    rows, heads, dim = q.shape
    width = mapped.shape[-1]
    assert dim == 512 and heads in (8, 16) and sink.numel() == heads
    assert q.is_contiguous() and workspace.is_contiguous() and mapped.is_contiguous()
    tile = 16
    splits = triton.cdiv(width, tile)
    peak = torch.empty((rows, heads, splits), device=q.device, dtype=torch.float32)
    den = torch.empty_like(peak)
    acc = peak.new_empty((*peak.shape, dim))
    out = torch.empty_like(q)
    _partial[(rows, splits)](
        q,
        workspace,
        mapped,
        acc,
        peak,
        den,
        scale,
        width,
        heads,
        splits,
        tile,
        num_warps=4,
        num_stages=1,
    )
    _merge[(rows * heads, 4)](
        acc,
        peak,
        den,
        sink.contiguous(),
        out,
        heads,
        splits,
        triton.next_power_of_2(splits),
        num_warps=4,
    )
    return out.unsqueeze(1), None
