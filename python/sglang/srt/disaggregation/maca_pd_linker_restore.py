"""Finish native DirectLinker loads before Decode promises a resident prefix.

Experimental no-L2 admission path: retains the native component transfers,
TP broadcast, device completion, rematching and caller-owned radix lock.
"""

import logging

logger = logging.getLogger(__name__)


def restore_before_decode_admission(cache, req, result, match_prefix_for_req):
    linker = cache.linker
    if result.host_hit_length <= 0 or not linker.has_hit(req.rid):
        cache.check_hicache_events()
        return result

    from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

    if type(linker.cache_linker).__name__ != "MooncakeDirectLinker":
        raise RuntimeError("Experimental Decode restore requires MooncakeDirectLinker")
    indices, _ = cache.init_load_back(
        InitLoadBackParams(
            best_match_node=result.best_match_node,
            host_hit_length=result.host_hit_length,
            req=req,
        )
    )
    if getattr(req, "_elastic_linker_preloaded", False):
        req._elastic_linker_preloaded = False
    elif not (getattr(req, "_elastic_l3_miss", False) and len(indices) == 0):
        if len(indices) != result.host_hit_length:
            raise RuntimeError(
                "DirectLinker did not allocate the promised Decode prefix"
            )
        _finish_native_restore(cache, linker)

    # Concurrent offloads can extend L3 during restore. Only the resident
    # device prefix is eligible for the caller's admission lock.
    rematched = match_prefix_for_req(
        cache,
        req,
        req.origin_input_ids,
        cow_mamba=cache.supports_mamba(),
        include_req=False,
    )
    cache.check_hicache_events()
    return rematched


def _finish_native_restore(cache, linker):
    from sglang.srt.mem_cache.unified_cache import elastic_safe_load

    # Non-owner futures can be ready before the owner finishes storage I/O.
    # All ranks must agree before any rank enters the broadcast callback.
    failure = None
    try:
        index = cache.ready_to_load_host_cache()
        if index < 0:
            raise RuntimeError("DirectLinker did not start the Decode prefix load")
        elastic_safe_load.wait_for_layers(linker.layer_done_counter, index)
    except Exception as error:
        logger.exception("DirectLinker Decode prefix load failed")
        failure = error
    if not elastic_safe_load.agree(cache, failure is None):
        raise RuntimeError(
            "DirectLinker Decode load failed before admission"
        ) from failure
    elastic_safe_load.finish_broadcast(linker.cache_linker, index)
