"""Opt-in experiment: canonical valid-row staging without publishing radix hits.

The caller owns source lifetime and destination pages. Positions and their
accepted/computed provenance must be certified by the engine adapter; this
primitive cannot infer them from an allocation table.
"""

from dataclasses import dataclass

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout


@dataclass(frozen=True)
class PackedRowsSnapshot:
    layout: KVLayout
    positions: tuple[int, ...]
    frontier: int
    data: bytes


def _locations(buffer, locations, page_size, layout):
    if buffer.ndim != 2 or buffer.dtype != torch.uint8:
        raise ValueError("packed buffer must be two-dimensional uint8")
    if (
        type(page_size) is not int
        or page_size <= 0
        or buffer.shape[1] < layout.page_bytes(page_size)
    ):
        raise ValueError("invalid physical page geometry")
    if locations.ndim != 1 or locations.dtype not in (torch.int32, torch.int64):
        raise ValueError("row locations must be a one-dimensional integer tensor")
    locations = locations.to(buffer.device, dtype=torch.int64)
    if bool(((locations < 0) | (locations >= buffer.shape[0] * page_size)).any()):
        raise ValueError("packed row locations exceed the buffer")
    if locations.unique().numel() != locations.numel():
        raise ValueError("each row needs a unique owner")
    page = locations // page_size
    slot = locations % page_size
    ds, sb, ss = layout.row_addressing(page_size)
    data_offsets = slot[:, None] * ds + torch.arange(
        layout.data_bytes, device=buffer.device
    )
    scale_offsets = (
        sb + slot[:, None] * ss + torch.arange(layout.scale_bytes, device=buffer.device)
    )
    return page, torch.cat([data_offsets, scale_offsets], dim=1)


def snapshot_packed_rows(
    buffer, locations, *, positions, frontier, page_size, layout=KVLayout.V4
):
    layout = KVLayout.parse(layout)
    positions = tuple(positions)
    if type(frontier) is not int or frontier <= 0:
        raise ValueError("computed frontier must be positive")
    if len(positions) != locations.numel() or not positions:
        raise ValueError("every staged row needs an absolute position")
    if any(type(p) is not int or p < 0 or p >= frontier for p in positions) or any(
        a >= b for a, b in zip(positions, positions[1:])
    ):
        raise ValueError(
            "only increasing computed positions before the frontier may be staged"
        )
    page, offsets = _locations(buffer, locations, page_size, layout)
    canonical = buffer[page[:, None], offsets]
    # Blocking materialization: no completion is published before the copy lands.
    payload = canonical.cpu().numpy().tobytes()
    return PackedRowsSnapshot(layout, positions, frontier, payload)


def restore_packed_rows(
    snapshot, buffer, locations, *, positions, frontier, page_size, layout=KVLayout.V4
):
    layout = KVLayout.parse(layout)
    if (
        snapshot.layout != layout
        or snapshot.positions != tuple(positions)
        or snapshot.frontier != frontier
    ):
        raise ValueError("incompatible layout, positions or computed frontier")
    page, offsets = _locations(buffer, locations, page_size, layout)
    shape = (len(snapshot.positions), layout.bytes_per_token)
    if locations.numel() != shape[0] or len(snapshot.data) != shape[0] * shape[1]:
        raise ValueError("incomplete valid-row payload")
    canonical = (
        torch.frombuffer(bytearray(snapshot.data), dtype=torch.uint8)
        .reshape(shape)
        .to(buffer.device)
    )
    buffer[page[:, None], offsets] = canonical
    if buffer.is_cuda:
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(buffer.device))
        return ready
    return None
