"""Eight-C550 DeepEP dispatch + MCCL combine identity, without model weights.

Run only on an otherwise idle eight-GPU allocation. This is a communication
correctness check, not model, routing quality, or throughput acceptance.
"""

import argparse
import json
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from deep_ep import Buffer


def worker(rank, port, mode, tokens_to_test):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=8
    )
    size = max(
        Buffer.get_dispatch_config(8).get_nvl_buffer_size_hint(5120 * 2, 8),
        Buffer.get_combine_config(8).get_nvl_buffer_size_hint(5120 * 2, 8),
    )
    buffer = Buffer(dist.group.WORLD, size, 0, low_latency_mode=False)
    cases = []
    for alignment, tokens in [(a, t) for a in (1, 128) for t in tokens_to_test]:
        x = (
            (torch.arange(tokens * 5120, device="cuda").reshape(tokens, 5120) % 13)
            + rank
        ).to(torch.bfloat16)
        ids = torch.arange(tokens, device="cuda")[:, None]
        routes = torch.arange(6, device="cuda")[None, :]
        topk = (((ids + routes + rank) % 8) * 48 + ((ids + routes) % 48)).to(
            torch.int64
        )
        weights = torch.full((tokens, 6), 1.0 / 6, device="cuda")
        nr, nrdma, ne, mask, _event = buffer.get_dispatch_layout(topk, 384)
        recv, _rid, _rw, counts, handle, _event = buffer.dispatch(
            x,
            topk_idx=topk,
            topk_weights=weights,
            num_tokens_per_rank=nr,
            num_tokens_per_rdma_rank=nrdma,
            num_tokens_per_expert=ne,
            is_token_in_rank=mask,
            expert_alignment=alignment,
            async_finish=False,
        )
        torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "rank": rank,
                    "mode": mode,
                    "tokens": tokens,
                    "alignment": alignment,
                    "phase": "dispatched",
                    "received_shape": list(recv.shape),
                    "expert_tokens": sum(counts),
                }
            ),
            flush=True,
        )
        value = recv.clone()
        expected = x * 6
        torch.cuda.synchronize()
        from sglang.srt.layers.moe.token_dispatcher.maca_mccl_combine import combine

        result = combine(value, handle, dist.group.WORLD)
        torch.cuda.synchronize()
        passed = bool(torch.allclose(result, expected, rtol=0.02, atol=0.125))
        row = {
            "rank": rank,
            "tokens": tokens,
            "alignment": alignment,
            "mode": mode,
            "max_abs_error": (result.float() - expected.float()).abs().max().item(),
            "passed": passed,
        }
        print(json.dumps(row), flush=True)
        cases.append(row)
        assert passed, "DeepEP real roundtrip differs"
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 16, 128],
        choices=[1, 16, 128, 1024],
    )
    args = parser.parse_args()
    if "metax" not in torch.__version__ or torch.cuda.device_count() != 8:
        raise RuntimeError("This check requires eight idle MACA GPUs")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(worker, args=(port, "mccl", args.tokens), nprocs=8, join=True)
