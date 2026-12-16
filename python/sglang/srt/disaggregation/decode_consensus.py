"""CPU consensus for the decode queues sharing the attention TP group."""

import hashlib

import torch
import torch.distributed as dist

_EMPTY_CACHE: dict[tuple[str, int], tuple[list[int], bytes]] = {}
_REDUCE_BUFFERS: dict[tuple[int, int], torch.Tensor] = {}


def tp_min(group, values):
    """Only use variable widths after check_queue established positional identity."""
    if not values or dist.get_world_size(group) == 1:
        return values
    tensor = torch.tensor(values, dtype=torch.int64, device="cpu")
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
    return tensor.tolist()


def reduce_coalesced_min(group, values: list[int]) -> list[int]:
    """Run one CPU MIN all_reduce over a reusable int64 buffer."""
    n = len(values)
    if n == 0 or dist.get_world_size(group) == 1:
        return list(values)
    key = (id(group), n)
    buf = _REDUCE_BUFFERS.get(key)
    if buf is None:
        buf = torch.empty(n, dtype=torch.int64, device="cpu")
        _REDUCE_BUFFERS[key] = buf
    buf[:] = torch.tensor(values, dtype=torch.int64, device="cpu")
    dist.all_reduce(buf, op=dist.ReduceOp.MIN, group=group)
    return buf.tolist()


def encode_queue_check(phase: str, entries, *filters) -> tuple[list[int], bytes]:
    """Encode a queue state as 10 int64 extrema [len, d0..d3, -len, -d0..-d3]."""
    if isinstance(entries, (list, tuple)) and not entries and all(f is None for f in filters):
        cache_key = (phase, len(filters))
        cached = _EMPTY_CACHE.get(cache_key)
        if cached is None:
            digest = hashlib.blake2b(
                repr((phase, [], [None] * len(filters))).encode(), digest_size=16
            ).digest()
            fields = [0, *memoryview(digest).cast("I")]
            cached = (fields + [-x for x in fields], digest)
            _EMPTY_CACHE[cache_key] = cached
        return cached

    keys = []
    for entry in entries:
        req = getattr(entry, "req", entry)
        keys.append(
            (
                req.rid,
                req.bootstrap_room,
                getattr(entry, "is_rebootstrap", False),
                getattr(entry, "host_staged", False),
            )
        )
    selection = [sorted(f) if f is not None else None for f in filters]
    digest = hashlib.blake2b(
        repr((phase, keys, selection)).encode(), digest_size=16
    ).digest()
    # MIN(x, -x) yields both extrema. Keep length explicit even on a hash collision.
    fields = [len(keys), *memoryview(digest).cast("I")]
    return fields + [-x for x in fields], digest


def verify_queue_bounds(bounds: list[int], local_digest: bytes, phase: str) -> int:
    """Validate 10 reduced extrema and return the consensus queue length."""
    half = len(bounds) // 2
    if any(lo != -hi for lo, hi in zip(bounds[:half], bounds[half:])):
        raise RuntimeError(
            f"Decode TP queue mismatch before {phase}: "
            f"lengths={bounds[0]}..{-bounds[half]}, local_digest={local_digest.hex()}"
        )
    return int(bounds[0])


def check_queue(group, phase, entries, *filters):
    """All ranks participate, including empty queues, before any positional vote.

    A missing receiver cannot safely be synthesized or discarded: a peer may
    already have published its destination. Fail together before polling it.
    """
    if dist.get_world_size(group) == 1:
        return
    encoded, digest = encode_queue_check(phase, entries, *filters)
    bounds = tp_min(group, encoded)
    verify_queue_bounds(bounds, digest, phase)
