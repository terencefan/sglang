"""Native paged low-ratio DSV41 device regions for the direct linker.

Follows the image's existing _dsv4_low_ratio_entries host-cache geometry,
without constructing host pools. No second cache or host staging tier.
"""
import torch


def build(kvcache, page_size, mtp_draft_device_pools=()):
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
        DevicePoolEntry, DevicePoolGroup, _with_packed_draft_mapping,
    )

    if getattr(kvcache, '_unified_kv', False):
        raise ValueError('Low-ratio adapter requires native paged storage')
    if kvcache.c4_kv_pool is not None or kvcache.c128_kv_pool is not None:
        raise ValueError('Mixed low/high ratio linker layouts are not admitted')
    swa = kvcache.swa_kv_pool
    if swa is None or swa.page_size != page_size or kvcache.swa_page_size != page_size:
        raise ValueError('Target SWA pages must match full logical pages')
    num_layers = kvcache.end_layer - kvcache.start_layer
    if len(swa.kv_buffer) != num_layers:
        raise ValueError("Expected one target SWA buffer per stage layer")
    swa_layers = {layer: layer for layer in range(num_layers)}
    drafts = []
    for pool in mtp_draft_device_pools:
        if any(getattr(pool, 'sources_by_ratio', {}).get(ratio) for ratio in (1, 2, 4, 128)):
            raise ValueError('Compressed draft KV is not supported by this adapter')
        if pool.swa_kv_pool.page_size != page_size:
            raise ValueError('Draft SWA page size mismatch')
        drafts.extend(pool.swa_kv_pool.kv_buffer)
    swa_mapping = _with_packed_draft_mapping(
        swa_layers, target_device_layer_num=len(swa.kv_buffer), draft_layer_num=len(drafts),
    )
    entries = [DevicePoolEntry(
        name=PoolName.SWA, indices_from_pool=PoolName.SWA, device_pool=swa,
        components=[[*swa.kv_buffer, *drafts]], layer_mapping=swa_mapping,
        page_size=page_size, rows_are_pages=True,
    )]
    for ratio, names in ((1, (PoolName.DEEPSEEK_V4_C1, PoolName.DEEPSEEK_V4_C1_INDEXER,
                             PoolName.DEEPSEEK_V4_C1_INDEXER_SCALE)),
                         (2, (PoolName.DEEPSEEK_V4_C2, PoolName.DEEPSEEK_V4_C2_INDEXER,
                             PoolName.DEEPSEEK_V4_C2_INDEXER_SCALE))):
        sources = kvcache.sources_by_ratio.get(ratio, [])
        if not sources:
            continue
        kv_pool, index_pool = kvcache.kv_pools[ratio], kvcache.index_pools[ratio]
        if page_size % ratio or (page_size // ratio) % index_pool.page_size:
            raise ValueError('Compressed index page geometry mismatch')
        index_pages = (page_size // ratio) // index_pool.page_size
        mapping = {source-kvcache.start_layer: i for i, source in enumerate(sources)}
        regions = [(names[0], kv_pool, kv_pool.kv_buffer)]
        if index_pool.index_k_with_scale_buffer is not None:
            index_regions = [(names[1], index_pool.index_k_with_scale_buffer)]
        else:
            index_regions = [(names[1], index_pool.index_k_payload_buffer),
                             (names[2], index_pool.index_k_scale_buffer)]
        for name, buffers in index_regions:
            views = []
            for buffer in buffers:
                full_pages = buffer.shape[0] // index_pages
                views.append(buffer[:full_pages*index_pages].view(torch.uint8).reshape(full_pages, -1))
            regions.append((name, index_pool, views))
        for name, pool, buffers in regions:
            if len(buffers) != len(sources):
                raise ValueError('Compressed source/buffer layer count mismatch')
            entries.append(DevicePoolEntry(
                name=name, indices_from_pool=PoolName.KV, device_pool=pool,
                components=[buffers], layer_mapping=mapping,
                page_size=page_size, rows_are_pages=True,
            ))
    return DevicePoolGroup(entries, num_layers, page_size, rank_replicated=True)
