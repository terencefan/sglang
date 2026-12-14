"""Finish native DirectLinker loads before Decode promises a resident prefix.

Experimental no-L2 admission path: retains the native component transfers,
TP broadcast, device completion, rematching and caller-owned radix lock.
"""
import time


def restore_before_decode_admission(cache, req, result, match_prefix_for_req):
    linker = cache.linker
    if result.host_hit_length <= 0 or not linker.has_hit(req.rid):
        cache.check_hicache_events()
        return result

    import torch
    from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

    if type(linker.cache_linker).__name__ != 'MooncakeDirectLinker':
        raise RuntimeError('Experimental Decode restore requires MooncakeDirectLinker')
    promised = len(result.device_indices) + result.host_hit_length
    indices, _ = cache.init_load_back(InitLoadBackParams(
        best_match_node=result.best_match_node,
        host_hit_length=result.host_hit_length,
        req=req,
    ))
    if getattr(req, '_elastic_l3_miss', False) and len(indices) == 0:
        return match_prefix_for_req(cache, req, req.origin_input_ids,
                                    cow_mamba=cache.supports_mamba(), include_req=False)
    if getattr(req, '_elastic_linker_preloaded', False):
        req._elastic_linker_preloaded = False
        # Re-match against the local device radix tree only (include_req=False):
        # concurrent P->L3 async offloads can land new pages in L3 during preload,
        # so re-probing L3 with include_req=True would see a new host_hit_length > 0
        # and falsely crash Decode even though all promised blocks are GPU-resident.
        rematched = match_prefix_for_req(cache, req, req.origin_input_ids,
                                        cow_mamba=cache.supports_mamba(), include_req=False)
        cache.check_hicache_events()
        return rematched
    if len(indices) != result.host_hit_length:
        raise RuntimeError('DirectLinker did not allocate the promised Decode prefix')
    index = cache.ready_to_load_host_cache()
    if index < 0:
        raise RuntimeError('DirectLinker did not start the Decode prefix load')

    counter = linker.layer_done_counter
    futures = counter.futures.get(index)
    if futures is None or len(futures) != counter.num_layers:
        raise RuntimeError('Missing DirectLinker Decode completion futures')
    # All ranks agree on storage completion before any rank enters broadcast.
    # Non-owner futures may already be ready, but their GPU data is not yet
    # materialized: wait_until below runs the native broadcast callback.
    failure = None
    deadline = time.monotonic() + 180
    try:
        for future in futures:
            future.result(timeout=max(0.001, deadline - time.monotonic()))
    except Exception as error:
        failure = error
    success = torch.tensor([int(failure is None)], dtype=torch.int32, device='cpu')
    cache._all_reduce_attn_groups(success, torch.distributed.ReduceOp.MIN)
    if not success.item():
        raise RuntimeError('DirectLinker Decode load failed before admission') from failure

    counter.set_consumer(index)
    counter.wait_until(counter.num_layers - 1)
    torch.cuda.current_stream().synchronize()
    rematched = match_prefix_for_req(
        cache, req, req.origin_input_ids,
        cow_mamba=cache.supports_mamba(), include_req=False,
    )
    # Retire native in-flight locks only after DMA/broadcast completion. The
    # caller takes its normal preallocation lock immediately after this return.
    cache.check_hicache_events()
    return rematched
