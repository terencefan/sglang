"""CPU consensus for the decode queues sharing the attention TP group."""

import hashlib

import torch
import torch.distributed as dist


def tp_min(group, values):
    """Only use variable widths after check_queue established positional identity."""
    if not values or dist.get_world_size(group) == 1:
        return values
    tensor = torch.tensor(values, dtype=torch.int64, device="cpu")
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
    return tensor.tolist()


def check_queue(group, phase, entries, *filters):
    """All ranks participate, including empty queues, before any positional vote.

    A missing receiver cannot safely be synthesized or discarded: a peer may
    already have published its destination. Fail together before polling it.
    """
    if dist.get_world_size(group) == 1:
        return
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
    bounds = tp_min(group, fields + [-x for x in fields])
    if any(lo != -hi for lo, hi in zip(bounds, bounds[len(fields) :])):
        raise RuntimeError(
            f"Decode TP queue mismatch before {phase}: "
            f"lengths={bounds[0]}..{-bounds[len(fields)]}, local_digest={digest.hex()}"
        )
