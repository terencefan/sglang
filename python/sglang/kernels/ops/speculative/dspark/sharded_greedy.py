"""Exact greedy selection from TP-local base logits and rounded Markov bias."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sharded_greedy_partial_kernel(
    B,
    X,
    P,
    BS: tl.constexpr,
    XS: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    i = part * BLOCK + tl.arange(0, BLOCK)
    valid = i < WIDTH
    bias = tl.load(B + row * BS + i, valid, 0).to(tl.float32)
    base = tl.load(X + row * XS + i, valid, 0).to(tl.float32)
    value = base + bias
    nan = valid & (value != value)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (value == maximum))
    idx = tl.min(tl.where(wins, i + OFFSET, 2147483647), 0)
    maximum = tl.where(has_nan, float("nan"), maximum)
    tl.store(P + (row * PARTS + part) * 2, maximum)
    tl.store(P + (row * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


@triton.jit
def _sharded_greedy_finish_kernel(
    P,
    OUT,
    BS: tl.constexpr,
    PARTS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < PARTS * WORLD
    rank, part = i // PARTS, i % PARTS
    offset = ((rank * BS + row) * PARTS + part) * 2
    value = tl.load(P + offset, valid, -float("inf"))
    idx = tl.load(P + offset + 1, valid, 0).to(tl.int32, bitcast=True)
    # The NVLink push transport changes +0 to -0 as its Lamport sentinel.
    # Indices are nonnegative int32 bits, so strip that sign bit to recover ID 0.
    idx &= 2147483647
    valid &= idx != 2147483647
    nan = valid & (value != value)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (value == maximum))
    result = tl.min(tl.where(wins, idx, 2147483647), 0)
    tl.store(OUT + row, result.to(tl.int64))


def sharded_greedy_step(bias, base_local, *, group, vocab_start, gather=None):
    """Fused BuildStepLocal + vocab gather + argmax, without materializing logits.

    Equivalent to argmax of rank-ordered ``build_step_local``/all_gather over the
    sharded vocab, excluding padding. The transport carries one (value,
    global-index-bits) pair per 4096-wide block of the shard per row; indices
    move as bits and are never converted numerically to float.
    """
    assert bias.ndim == base_local.ndim == 2
    assert bias.shape[0] == base_local.shape[0]
    assert bias.shape[1] <= base_local.shape[1]
    assert bias.stride(1) == base_local.stride(1) == 1
    rows, width = bias.shape
    block = 4096
    parts = triton.cdiv(base_local.shape[1], block)
    assert parts > 0
    partial = torch.empty((rows, parts, 2), device=bias.device, dtype=torch.float32)
    _sharded_greedy_partial_kernel[(rows, parts)](
        bias,
        base_local,
        partial,
        bias.stride(0),
        base_local.stride(0),
        width,
        vocab_start,
        parts,
        block,
        num_warps=4,
    )
    # The padded partition width fixes the transport shape on all ranks;
    # WIDTH masks real entries, including a completely empty final shard.
    if gather is not None:
        gathered = gather(partial.view(rows, parts * 2))
    else:
        gathered = group.all_gather(partial, dim=0) if group.world_size > 1 else partial
    result = torch.empty(rows, device=bias.device, dtype=torch.int64)
    _sharded_greedy_finish_kernel[(rows,)](
        gathered,
        result,
        rows,
        parts,
        group.world_size,
        triton.next_power_of_2(parts * group.world_size),
        num_warps=4,
    )
    return result


@triton.jit
def _sharded_sample_partial_kernel(
    B,
    X,
    TEMP,
    GREEDY,
    NOISE,
    OUT_STEP,
    P,
    BS,
    XS,
    NS,
    OS,
    WIDTH: tl.constexpr,
    PADDED_WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    i = part * BLOCK + tl.arange(0, BLOCK)
    in_part = i < PADDED_WIDTH
    valid = i < WIDTH
    bias = tl.load(B + row * BS + i, valid, 0.0).to(tl.float32)
    base = tl.load(X + row * XS + i, in_part, 0.0).to(tl.float32)
    raw_val = tl.where(valid, base + bias, 0.0)
    if WRITE_OUT:
        if WRITE_BF16:
            val_bf16 = raw_val.to(tl.bfloat16)
            tl.store(OUT_STEP + row * OS + i, val_bf16, mask=in_part)
            logit = val_bf16.to(tl.float32)
        else:
            tl.store(OUT_STEP + row * OS + i, raw_val, mask=in_part)
            logit = raw_val
    else:
        logit = raw_val

    temp = tl.load(TEMP + row).to(tl.float32)
    greedy = tl.load(GREEDY + row) != 0
    s = tl.where(valid, logit / temp, -float("inf"))
    nan = valid & (s != s)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    inf_mask = valid & (~nan) & (s == float("inf"))
    has_inf = tl.sum(inf_mask.to(tl.int32), 0) > 0
    s_finite = (s > -float("inf")) & (s < float("inf"))
    tile_max = tl.max(tl.where(s_finite, s, -float("inf")), 0)

    noise = tl.load(NOISE + row * NS + i, valid, 1.0).to(tl.float32)
    denom = tl.where(greedy, 1.0, noise)
    finite_key = tl.where(
        s_finite,
        tl.exp(tl.where(s_finite, s - tile_max, -float("inf"))) / denom,
        -1.0,
    )
    finite_key = tl.where(has_nan, -1.0, finite_key)
    key = tl.where(has_inf, tl.where(inf_mask, 1.0 / denom, -1.0), finite_key)
    tile_best = tl.max(key, 0)
    wins = tl.where(has_nan, nan, valid & (key == tile_best) & (key >= 0.0))
    idx = tl.min(tl.where(wins, i + OFFSET, 2147483647), 0)
    out_max = tl.where(
        has_nan, float("nan"), tl.where(has_inf, float("inf"), tile_max)
    )
    base_p = (row * PARTS + part) * 4
    tl.store(P + base_p, out_max)
    tl.store(P + base_p + 1, tile_best)
    tl.store(P + base_p + 2, idx.to(tl.float32, bitcast=True))
    tl.store(P + base_p + 3, 0.0)


@triton.jit
def _sharded_sample_finish_kernel(
    P,
    OUT,
    BS: tl.constexpr,
    PARTS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < PARTS * WORLD
    rank, part = i // PARTS, i % PARTS
    offset = ((rank * BS + row) * PARTS + part) * 4
    t_max = tl.load(P + offset, valid, -float("inf"))
    t_key = tl.load(P + offset + 1, valid, -1.0)
    idx = tl.load(P + offset + 2, valid, 0.0).to(tl.int32, bitcast=True)
    idx &= 2147483647
    valid &= idx != 2147483647

    nan = valid & (t_max != t_max)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    inf_tile = valid & (~nan) & (t_max == float("inf"))
    has_inf = tl.sum(inf_tile.to(tl.int32), 0) > 0
    g_max = tl.max(tl.where(valid & (~nan) & (~inf_tile), t_max, -float("inf")), 0)

    finite_tile = (
        valid
        & (~nan)
        & (t_max > -float("inf"))
        & (t_max < float("inf"))
        & (t_key >= 0.0)
    )
    rescaled_finite = tl.where(
        finite_tile,
        t_key * tl.exp(tl.where(finite_tile, t_max - g_max, -float("inf"))),
        -1.0,
    )
    rescaled = tl.where(has_inf, tl.where(inf_tile, t_key, -1.0), rescaled_finite)
    best = tl.max(rescaled, 0)
    wins = tl.where(has_nan, nan, valid & (rescaled == best) & (rescaled >= 0.0))
    result = tl.min(tl.where(wins, idx, 2147483647), 0)
    result = tl.where(result == 2147483647, 0, result)
    tl.store(OUT + row, result.to(tl.int64))


def sharded_sample_step(
    bias: torch.Tensor,
    base_local: torch.Tensor,
    *,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    exp_noise_local: torch.Tensor,
    group,
    vocab_start: int,
    step_local_out: torch.Tensor | None = None,
    gather=None,
) -> torch.Tensor:
    """Fused TP-sharded BuildStepLocal + Gumbel-max / greedy step sampling.

    Computes TP-local ``(base_local + bias)`` (optionally writing ``step_local_out``
    in BF16/FP32 for a single batched all-gather after all gamma steps), reduces
    per-shard ``(max_logit, best_gumbel_key, best_global_idx)`` summaries across
    ``group``, and emits identical ``[rows]`` int64 sampled tokens on every rank.
    """
    assert bias.ndim == base_local.ndim == 2
    assert bias.shape[0] == base_local.shape[0]
    assert bias.shape[1] <= base_local.shape[1]
    assert bias.stride(1) == base_local.stride(1) == 1
    rows, width = bias.shape
    padded_width = base_local.shape[1]
    block = 2048
    parts = triton.cdiv(padded_width, block)
    assert parts > 0

    write_out = step_local_out is not None
    write_bf16 = write_out and step_local_out.dtype == torch.bfloat16
    out_ptr = step_local_out if write_out else base_local
    out_stride = step_local_out.stride(0) if write_out else base_local.stride(0)

    partial = torch.empty((rows, parts, 4), device=bias.device, dtype=torch.float32)
    _sharded_sample_partial_kernel[(rows, parts)](
        bias,
        base_local,
        temperatures,
        greedy_mask,
        exp_noise_local,
        out_ptr,
        partial,
        bias.stride(0),
        base_local.stride(0),
        exp_noise_local.stride(0),
        out_stride,
        width,
        padded_width,
        vocab_start,
        parts,
        block,
        WRITE_OUT=write_out,
        WRITE_BF16=write_bf16,
        num_warps=4,
    )
    if gather is not None:
        gathered = gather(partial.view(rows, parts * 4))
    else:
        gathered = group.all_gather(partial, dim=0) if group.world_size > 1 else partial
    result = torch.empty(rows, device=bias.device, dtype=torch.int64)
    _sharded_sample_finish_kernel[(rows,)](
        gathered,
        result,
        rows,
        parts,
        group.world_size,
        triton.next_power_of_2(parts * group.world_size),
        num_warps=4,
    )
    return result
