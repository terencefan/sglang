"""Backend-independent MLA broadcast adapter for external cache linkers."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.mla_host_dedup import MLAHostDedupBroadcaster
from sglang.srt.utils import get_device_module

device_module = get_device_module()


class LinkerMLADedupBroadcaster(MLAHostDedupBroadcaster):
    """Adapt hybrid pool geometry to HiCache's existing broadcast primitive.

    Native MLA/DSA pools can use MLAHostDedupBroadcaster directly. This adapter
    covers multiple physical pools and sparse layers (e.g. DSV4). The caller
    must provide the same pools and logical page order on all ranks; only
    physical slots may differ. Call on the forward stream after source KV is
    loaded. Read completion, failure coordination and scheduling stay outside.
    """

    def __init__(self, pool_group, group, src_global_rank):
        if not pool_group.rank_replicated:
            raise ValueError("Linker broadcasts require rank-replicated pools.")
        self.pools = pool_group.entry_map
        self.buffers = {
            name: [
                [buf.view(torch.uint8).view(buf.shape[0], -1) for buf in component]
                for component in pool.components
            ]
            for name, pool in self.pools.items()
        }
        first = next(iter(self.buffers.values()))[0][0]
        # Reuse HiCache's allocation and token-based chunk budget, even when
        # the physical buffers store page rows rather than individual tokens.
        bytes_per_token = max(
            (size + pool.page_size - 1) // pool.page_size
            for pool in self.pools.values()
            for component in pool.buffer_meta
            for _, _, size in component
        )
        super().__init__(
            SimpleNamespace(
                device=first.device,
                layer_num=pool_group.num_layers,
                kv_cache_dim=bytes_per_token,
                kv_buffer=[first],
            ),
            group,
            src_global_rank,
        )
        # A physical page cannot be split into smaller rows by _bcast_layer.
        max_row_bytes = max(
            buf.shape[1]
            for components in self.buffers.values()
            for component in components
            for buf in component
        )
        self.kv_staging.resize_(max(self.kv_staging.numel(), max_row_bytes))

    def prepare_broadcast(self, indices_by_pool, load_stream):
        """Map already-translated device slots to each physical pool's rows."""
        prepared = {}
        for name, indices in indices_by_pool.items():
            pool = self.pools[name]
            rows = torch.tensor(pool.prepare_locations(indices), dtype=torch.int64)
            rows = (rows[:, None] + torch.arange(pool._row_span)).flatten()
            prepared[name] = super().prepare_broadcast(rows, load_stream)
        return prepared

    def broadcast_loaded_layer(self, layer_id, prepared):
        for name, pool in self.pools.items():
            layer = pool.layer_mapping.get(layer_id)
            if layer is None or name not in prepared:
                continue
            indices, _ = prepared[name]
            if indices.is_cuda:
                indices.record_stream(device_module.current_stream())
            # Match DevicePoolEntry.get_prepared_layer_range_meta order.
            buffer_indices = (layer,) if isinstance(layer, int) else layer
            for buffers in self.buffers[name]:
                for buffer_index in buffer_indices:
                    self._bcast_layer(
                        buffers, self.kv_staging, indices,
                        buffers[buffer_index].shape[1], buffer_index,
                    )

    def broadcast_loaded_layers(
        self, first_layer: int, last_layer: int, prepared
    ) -> None:
        """Pack multiple ready layers into kv_staging to coalesce MCCL broadcasts."""
        staging = self.kv_staging
        staging_cap = staging.numel()
        stream = device_module.current_stream()
        recorded_pools = set()
        pending_ops = []
        used = 0

        def flush() -> None:
            nonlocal used
            if used == 0:
                return
            if self.is_src:
                for layer_buf, idx_slice, offset, byte_len, row_bytes in pending_ops:
                    out_rows = staging[offset : offset + byte_len].view(-1, row_bytes)
                    torch.index_select(layer_buf, 0, idx_slice, out=out_rows)
            torch.distributed.broadcast(
                staging[:used], src=self.src_global_rank, group=self.group
            )
            if not self.is_src:
                for layer_buf, idx_slice, offset, byte_len, row_bytes in pending_ops:
                    src_rows = staging[offset : offset + byte_len].view(-1, row_bytes)
                    layer_buf.index_copy_(0, idx_slice, src_rows)
            pending_ops.clear()
            used = 0

        for layer_id in range(first_layer, last_layer + 1):
            for name, pool in self.pools.items():
                layer = pool.layer_mapping.get(layer_id)
                if layer is None or name not in prepared:
                    continue
                indices, _ = prepared[name]
                n = indices.shape[0]
                if n == 0:
                    continue
                if name not in recorded_pools:
                    recorded_pools.add(name)
                    if indices.is_cuda:
                        indices.record_stream(stream)
                buffer_indices = (layer,) if isinstance(layer, int) else layer
                for buffers in self.buffers[name]:
                    for buffer_index in buffer_indices:
                        layer_buf = buffers[buffer_index]
                        row_bytes = layer_buf.shape[1]
                        assert staging_cap >= row_bytes
                        pos = 0
                        while pos < n:
                            aligned_used = ((used + 15) & ~15) if used > 0 else 0
                            avail_rows = (
                                (staging_cap - aligned_used) // row_bytes
                                if staging_cap > aligned_used
                                else 0
                            )
                            if avail_rows == 0:
                                flush()
                                aligned_used = 0
                                avail_rows = staging_cap // row_bytes
                            cur = min(avail_rows, n - pos)
                            idx_slice = indices[pos : pos + cur]
                            byte_len = cur * row_bytes
                            pending_ops.append(
                                (
                                    layer_buf,
                                    idx_slice,
                                    aligned_used,
                                    byte_len,
                                    row_bytes,
                                )
                            )
                            used = aligned_used + byte_len
                            pos += cur
        flush()
