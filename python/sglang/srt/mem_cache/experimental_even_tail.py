"""DSV4.1 target-only even-frontier adapter, not yet wired into serving.

A pair boundary needs no pending compressor row. Physical attention pages remain
256 tokens. Callers must own source lifetime and all destination pages and must
not publish a prefix until every rank's restoration event completes. Draft-side
warmup and engine allocation/commit integration are deliberately not hidden here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.experimental_tail_bundle import decode_bundle, encode_bundle
from sglang.srt.mem_cache.experimental_tail_rows import (
    PackedRowsSnapshot,
    _locations,
    restore_packed_rows,
    snapshot_packed_rows,
)


@dataclass(frozen=True)
class EvenTailPayload:
    frontier: int
    anchor: int
    components: dict[str, bytes]


class DeepseekV41EvenTailAdapter:
    def __init__(self, pool):
        self.pool = pool
        if pool.page_size != 256 or pool.sliding_window != 128:
            raise ValueError(
                "first even-tail adapter requires 256-token pages and SWA 128"
            )
        if (
            pool.request_window is not None
            or pool.swa_kv_pool is None
            or pool.uniform_fp8
        ):
            raise ValueError("first even-tail adapter requires paged packed target SWA")
        if any(
            pool.compression_ratios[l] not in (0, 1, 2) for l in pool.stage_layer_ids
        ):
            raise ValueError("even boundary is only complete for ratios 1/2")
        self.sources = sorted(
            (l, ratio) for ratio in (1, 2) for l in pool.sources_by_ratio.get(ratio, [])
        )
        self.swa_layers = pool.swa_layer_ids()
        geometry = []
        for layer, ratio in self.sources:
            if pool.low_ratio_index_k_is_split(layer) or pool.low_ratio_index_k_page8(
                layer
            ):
                raise ValueError("first adapter requires fused 68-byte CUDA index rows")
            buf = pool.get_index_k_with_scale_buffer(layer)
            page = pool.get_index_k_page_size(ratio)
            if buf.dtype != torch.uint8 or buf.ndim != 2 or buf.shape[1] != page * 68:
                raise ValueError("unsupported index byte layout")
            geometry.append(
                (
                    layer,
                    ratio,
                    pool.get_extra_key_layout(layer).value,
                    pool.get_extra_key_page_size(layer),
                    page,
                )
            )
        geometry.append(
            (
                "swa",
                self.swa_layers,
                pool.get_swa_key_layout().value,
                pool.get_swa_key_page_size(),
            )
        )
        self.layout_hash = hashlib.sha256(
            json.dumps(geometry, sort_keys=True).encode()
        ).hexdigest()
        self.required = frozenset(
            [
                *(f"swa/{l}" for l in self.swa_layers),
                *(f"kv/{l}" for l, _ in self.sources),
                *(f"index/{l}" for l, _ in self.sources),
            ]
        )

    def _check(self, full_indices, frontier):
        if (
            type(frontier) is not int
            or frontier <= 256
            or frontier % 2
            or frontier % 256 == 0
        ):
            raise ValueError(
                "tail frontier must be an even computed non-page boundary after a warm anchor"
            )
        if full_indices.ndim != 1 or full_indices.numel() < frontier:
            raise ValueError("the caller must own the whole computed prefix mapping")
        return frontier // 256 * 256

    def _regions(self, full_indices, frontier):
        anchor = self._check(full_indices, frontier)
        positions = tuple(range(frontier - 128, frontier))
        loc = self.pool.translate_loc_from_full_to_swa(
            full_indices[frontier - 128 : frontier]
        )
        for layer in self.swa_layers:
            yield (
                f"swa/{layer}",
                positions,
                loc,
                self.pool.swa_kv_pool.kv_buffer[
                    self.pool._swa_local_layer_id(layer)
                ].view(torch.uint8),
                self.pool.get_swa_key_page_size(),
                self.pool.get_swa_key_layout(),
            )
        slot_groups = {
            ratio: full_indices[anchor + ratio - 1 : frontier : ratio] // ratio
            for ratio in sorted({r for _, r in self.sources})
        }
        for layer, ratio in self.sources:
            positions = tuple(range(anchor + ratio - 1, frontier, ratio))
            slots = slot_groups[ratio]
            yield (
                f"kv/{layer}",
                positions,
                slots,
                self.pool.get_extra_key_buffer(layer).view(torch.uint8),
                self.pool.get_extra_key_page_size(layer),
                self.pool.get_extra_key_layout(layer),
            )
            buf = self.pool.get_index_k_with_scale_buffer(layer)
            yield (
                f"index/{layer}",
                positions,
                slots,
                buf,
                self.pool.get_index_k_page_size(ratio),
                None,
            )

    @staticmethod
    def _index_locations(buffer, slots, page):
        slots = slots.to(buffer.device, dtype=torch.int64)
        if bool(((slots < 0) | (slots >= buffer.shape[0] * page)).any()):
            raise ValueError("index mapping exceeds the pool")
        rows, within = slots // page, slots % page
        payload = within[:, None] * 64 + torch.arange(64, device=buffer.device)
        scales = page * 64 + within[:, None] * 4 + torch.arange(4, device=buffer.device)
        return rows, torch.cat([payload, scales], dim=1)

    def capture_reference(self, full_indices, *, frontier):
        components = {}
        anchor = self._check(full_indices, frontier)
        for name, positions, loc, buf, page, layout in self._regions(
            full_indices, frontier
        ):
            if layout is None:
                row, offset = self._index_locations(buf, loc, page)
                data = buf[row[:, None], offset].cpu().numpy().tobytes()
            else:
                data = snapshot_packed_rows(
                    buf,
                    loc,
                    positions=positions,
                    frontier=frontier,
                    page_size=page,
                    layout=layout,
                ).data
            components[name] = data
        if set(components) != self.required:
            raise ValueError("incomplete target state")
        return EvenTailPayload(frontier, anchor, components)

    def encode(self, payload, identity):
        if (
            payload.frontier != identity.frontier
            or identity.layout_hash != self.layout_hash
        ):
            raise ValueError("identity does not describe this target state")
        return encode_bundle(identity, payload.components, required=self.required)

    def decode(self, blob, identity):
        if identity.frontier % 2 or identity.layout_hash != self.layout_hash:
            raise ValueError("incompatible even-tail checkpoint")
        data = decode_bundle(blob, identity, required=self.required)
        return EvenTailPayload(identity.frontier, identity.frontier // 256 * 256, data)

    def restore_private_reference(self, payload, full_indices):
        """Return readiness, never mutate a prefix counter or shared tree binding.

        Allocation ownership and abort/recompute are the engine adapter's job.
        Destination bindings must be private, including SWA rows before anchor.
        """
        if set(payload.components) != self.required or payload.anchor != self._check(
            full_indices, payload.frontier
        ):
            raise ValueError("incomplete target state or anchor mismatch")
        regions = list(self._regions(full_indices, payload.frontier))
        # Validate all byte extents before starting any writes.
        for name, positions, loc, buf, page, layout in regions:
            width = 68 if layout is None else layout.bytes_per_token
            if len(payload.components[name]) != len(positions) * width:
                raise ValueError("incomplete valid-row component")
        for name, positions, loc, buf, page, layout in regions:
            data = payload.components[name]
            if layout is None:
                row, offset = self._index_locations(buf, loc, page)
                values = (
                    torch.frombuffer(bytearray(data), dtype=torch.uint8)
                    .reshape(-1, 68)
                    .to(buf.device)
                )
                buf[row[:, None], offset] = values
            else:
                restore_packed_rows(
                    PackedRowsSnapshot(layout, positions, payload.frontier, data),
                    buf,
                    loc,
                    positions=positions,
                    frontier=payload.frontier,
                    page_size=page,
                    layout=layout,
                )
        ready = None
        if full_indices.is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(full_indices.device))
        return ready

    def _plans(self, full_indices, frontier):
        memo = {}
        plans = []
        for name, positions, loc, buf, page, layout in self._regions(
            full_indices, frontier
        ):
            key = (tuple(buf.shape), page, layout, loc.data_ptr())
            if key not in memo:
                if layout is None:
                    memo[key] = self._index_locations(buf, loc, page)
                else:
                    memo[key] = _locations(buf, loc, page, layout)
            row, offsets = memo[key]
            plans.append((name, positions, buf, row, offsets))
        return plans

    def capture(self, full_indices, *, frontier):
        """One aggregate D2H transfer; no per-layer CPU synchronizations."""
        anchor = self._check(full_indices, frontier)
        plans = self._plans(full_indices, frontier)
        pieces = [
            buf[row[:, None], offsets].flatten() for _, _, buf, row, offsets in plans
        ]
        packed = torch.cat(pieces).cpu().numpy().tobytes()
        components = {}
        cursor = 0
        for (name, _, _, _, _), piece in zip(plans, pieces):
            count = piece.numel()
            components[name] = packed[cursor : cursor + count]
            cursor += count
        return EvenTailPayload(frontier, anchor, components)

    def restore_private(self, payload, full_indices):
        """One aggregate H2D transfer, private writes, then one readiness event."""
        anchor = self._check(full_indices, payload.frontier)
        if set(payload.components) != self.required or payload.anchor != anchor:
            raise ValueError("incomplete target state or anchor mismatch")
        plans = self._plans(full_indices, payload.frontier)
        for name, positions, _, _, offsets in plans:
            if len(payload.components[name]) != len(positions) * offsets.shape[1]:
                raise ValueError("incomplete valid-row component")
        packed = b"".join(payload.components[name] for name, *_ in plans)
        values = torch.frombuffer(bytearray(packed), dtype=torch.uint8).to(
            full_indices.device
        )
        cursor = 0
        for name, _, buf, row, offsets in plans:
            count = len(payload.components[name])
            buf[row[:, None], offsets] = values[cursor : cursor + count].reshape(
                offsets.shape
            )
            cursor += count
        if values.is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(values.device))
            return ready
        return None
