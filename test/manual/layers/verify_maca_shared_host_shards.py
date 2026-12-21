"""Eight-GPU shared-host row registration and exact TP lookup reconstruction."""

import argparse
import ctypes
import importlib.util
import json
import mmap
import os
import socket
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl

SOURCE = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/layers/engram_shard_registration.py"
)
spec = importlib.util.spec_from_file_location("engram_shard_registration", SOURCE)
registration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registration)
register_views = registration.register_views

ROWS, DIM, WORLD = 16384, 128, 8
WEIGHT_BYTES = ROWS * DIM * 4
TOTAL_BYTES = WEIGHT_BYTES + ROWS * 4


@triton.jit
def gather_rows(
    pointer,
    output,
    ROW_START: tl.constexpr,
    ROW_END: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    # Select indices on both sides of every TP partition boundary.
    row = (index // D) * (16384 // 16)
    col = index % D
    own = (row >= ROW_START) & (row < ROW_END)
    address = tl.cast(pointer, tl.pointer_type(tl.int32))
    value = tl.load(address + (row - ROW_START) * D + col, mask=own, other=0)
    tl.store(output + index, value)


def worker(rank, owner, owner_fd, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    fd = os.open(f"/proc/{owner}/fd/{owner_fd}", os.O_RDWR)
    table = mmap.mmap(fd, TOTAL_BYTES, flags=mmap.MAP_SHARED)
    raw = torch.frombuffer(table, dtype=torch.int32)
    weight = raw[: ROWS * DIM].view(ROWS, DIM)
    scale = raw[ROWS * DIM :]
    start, end = ROWS * rank // WORLD, ROWS * (rank + 1) // WORLD
    pointers, regions = register_views((weight[start:end], scale[start:end]))
    try:
        output = torch.empty(16 * DIM, dtype=torch.bfloat16, device="cuda")
        gather_rows[(1,)](pointers[0], output, start, end, DIM, 16 * DIM)
        dist.all_reduce(output)
        expected = weight[torch.arange(16) * (ROWS // 16)].flatten().to(torch.bfloat16)
        passed = torch.equal(output.cpu(), expected)
        assert passed, "TP shared-host lookup reconstruction differs"
        print(
            json.dumps(
                {
                    "rank": rank,
                    "passed": passed,
                    "shared_inode": os.fstat(fd).st_ino,
                    "registered_bytes": sum(end - start for start, end, _ in regions),
                }
            ),
            flush=True,
        )
    finally:
        lib = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
        lib.mcHostUnregister.argtypes = [ctypes.c_void_p]
        for start, _, _ in reversed(regions):
            lib.mcHostUnregister(start)
        dist.destroy_process_group()
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assert torch.cuda.device_count() >= WORLD, (
        "This check requires eight allocated MACA GPUs"
    )
    fd, path = tempfile.mkstemp(prefix="engram-shared-shards-", dir="/dev/shm")
    os.unlink(path)
    os.ftruncate(fd, TOTAL_BYTES)
    table = mmap.mmap(fd, TOTAL_BYTES)
    raw = torch.frombuffer(table, dtype=torch.int32)
    raw.copy_(torch.arange(raw.numel(), dtype=torch.int32) % 64)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    mp.spawn(worker, args=(os.getpid(), fd, port), nprocs=WORLD, join=True)
    result = {
        "passed": True,
        "world": WORLD,
        "shared_inode": os.fstat(fd).st_ino,
        "physical_backing_bytes": TOTAL_BYTES,
        "elements_per_rank": 16 * DIM,
    }
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    os.close(fd)
