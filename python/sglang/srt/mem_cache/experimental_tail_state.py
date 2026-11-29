"""Opt-in compressor-state primitive for tail-checkpoint experiments.

This is not wired into the serving cache. A complete tail checkpoint also needs
all KV/indexer/window payloads and a verified prefix identity. Callers supply a
committed *computed* frontier, excluding the final sampled token and rejected
speculative rows. No cache hit may be published from this object alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class PendingPairSnapshot:
    frontier: int
    ring_size: int
    row_width: int
    data: torch.Tensor | None
    ready: Any = None


def _integer(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _pair_pool(pool):
    if pool.ratio != 2 or pool.online or not pool.request_scoped:
        raise ValueError(
            "experimental tail state requires a request-owned ratio-2 ring"
        )
    ring = pool.ring_size
    if type(ring) is not int or ring < 2 or ring % 2:
        raise ValueError("ratio-2 ring_size must be a positive multiple of two")
    data = pool.kv_score_buffer.kv_score
    if data.ndim != 2 or data.dtype != torch.float32 or data.shape[1] % 2:
        raise ValueError(
            "pending-pair state must be a two-dimensional fp32 KV/score tensor"
        )
    return ring, data


def snapshot_pending_pair(
    pool,
    request_slot: int,
    *,
    frontier: int,
    committed_frontier: int,
    written_frontier: int,
    enabled: bool = False,
) -> PendingPairSnapshot | None:
    """Copy only the accepted open pair's predecessor; never future ring rows.

    ``written_frontier`` is the exclusive end of all consecutive target writes,
    including lookahead. Its distance from the chosen frontier must not allow
    the predecessor's ring slot to have wrapped. A future engine adapter must
    prove this watermark contract; passing an arbitrary counter is insufficient.
    GPU callers must stop mutating the source until this stream-ordered copy
    finishes, and wait for ``ready`` before publishing a store completion.
    """
    if not enabled:
        return None
    _integer(request_slot, "request_slot")
    for value, name in [
        (frontier, "frontier"),
        (committed_frontier, "committed_frontier"),
        (written_frontier, "written_frontier"),
    ]:
        _integer(value, name)
    if not frontier <= committed_frontier <= written_frontier:
        raise ValueError("frontier must be computed and committed, not speculative")
    ring, source = _pair_pool(pool)
    if (request_slot + 1) * ring > source.shape[0]:
        raise ValueError("request slot does not fit the source ring")
    if frontier % 2 == 0:
        return PendingPairSnapshot(frontier, ring, source.shape[1], None)
    if written_frontier - frontier >= ring:
        raise ValueError("accepted predecessor may have been overwritten by ring wrap")
    row = request_slot * ring + (frontier - 1) % ring
    data = source[row : row + 1].detach().clone()
    ready = None
    if data.is_cuda:
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(data.device))
    return PendingPairSnapshot(frontier, ring, source.shape[1], data, ready)


def restore_pending_pair(
    snapshot: PendingPairSnapshot,
    pool,
    request_slot: int,
    *,
    frontier: int,
) -> None:
    """Restore into a caller-owned private request slot before continuation.

    No shared cache page is mutated and no ring rows from rejected lookahead are
    restored. The destination is deliberately allowed to have a different slot
    number. This primitive does not publish or advance a request's cache prefix.
    """
    _integer(request_slot, "request_slot")
    _integer(frontier, "frontier")
    if frontier != snapshot.frontier:
        raise ValueError("checkpoint frontier does not match the resumed request")
    ring, target = _pair_pool(pool)
    if ring != snapshot.ring_size or target.shape[1] != snapshot.row_width:
        raise ValueError("incompatible compressor ring geometry")
    if (request_slot + 1) * ring > target.shape[0]:
        raise ValueError("request slot does not fit the destination ring")
    if frontier % 2 == 0:
        if snapshot.data is not None:
            raise ValueError("a closed pair must not carry pending state")
        return
    data = snapshot.data
    if (
        data is None
        or data.shape != (1, snapshot.row_width)
        or data.dtype != target.dtype
    ):
        raise ValueError("checkpoint lacks the complete pending-pair row")
    if snapshot.ready is not None:
        if not target.is_cuda:
            raise ValueError(
                "wait and materialize a host checkpoint before a CPU restore"
            )
        if data.device != target.device:
            raise ValueError(
                "materialize a host checkpoint before cross-device restore"
            )
        torch.cuda.current_stream(target.device).wait_event(snapshot.ready)
    row = request_slot * ring + (frontier - 1) % ring
    target[row : row + 1].copy_(data, non_blocking=target.is_cuda)
