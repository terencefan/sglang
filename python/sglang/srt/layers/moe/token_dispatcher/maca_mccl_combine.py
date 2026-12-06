"""Opt-in intra-node DeepEP combine through MCCL reduce-scatter.

DeepEP dispatch supplies source-token indices and a source/destination prefix
matrix. Pack each contribution into its source-rank slot, then reduce-scatter
sums contributions and returns only the caller's original tokens. Token payloads
stay on GPUs, with no weight copy or change to routing weights. The temporary
workspace holds world_size * maximum_original_tokens * hidden_size BF16 values.
"""

import torch
import torch.distributed as dist

from sglang.srt.layers.maca_precision import selected_expert_fp32_enabled


def combine(x, handle, group):
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if world != 8 or len(handle) != 6:
        raise ValueError("Only the verified eight-rank intranode contract is supported")
    prefix, _, _, source_ids, membership, _ = handle
    if (
        prefix.shape != (world, world)
        or membership.ndim != 2
        or membership.shape[1] != world
        or source_ids.shape != (x.shape[0],)
    ):
        raise ValueError("Unexpected DeepEP intranode metadata shape")
    if (
        x.dtype != torch.bfloat16
        and not (selected_expert_fp32_enabled() and x.dtype == torch.float32)
    ) or not x.is_contiguous():
        raise ValueError(
            "Expected contiguous BF16, or explicitly enabled FP32 contributions"
        )
    local_tokens = membership.shape[0]
    maximum = torch.tensor([local_tokens], device=x.device, dtype=torch.int64)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
    maximum = int(maximum.item())
    if maximum == 0:
        return x.new_empty((0, x.shape[1]))
    boundaries = prefix[:, rank].contiguous()
    if int(boundaries[-1].item()) != x.shape[0]:
        raise ValueError("Received rows differ from dispatch source prefix")
    row_ids = torch.arange(x.shape[0], device=x.device, dtype=boundaries.dtype)
    source_ranks = torch.bucketize(row_ids, boundaries, right=True).to(torch.int64)
    source_ids = source_ids.to(torch.int64)
    if source_ids.numel() and (
        int(source_ids.min().item()) < 0 or int(source_ids.max().item()) >= maximum
    ):
        raise ValueError("Source token indices exceed the original batch")
    packed = x.new_zeros((world * maximum, x.shape[1]))
    packed.index_copy_(0, source_ranks * maximum + source_ids, x)
    result = x.new_empty((maximum, x.shape[1]))
    dist.reduce_scatter_tensor(result, packed, op=dist.ReduceOp.SUM, group=group)
    return result[:local_tokens].contiguous()
