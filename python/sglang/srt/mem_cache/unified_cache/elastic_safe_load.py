"""Complete direct GPU loads before publishing their radix-tree entries.

Storage failures become misses while the native component allocations can
still be aborted. No CPU KV staging or replacement matrix kernel is involved.
"""
import copy
import json
import os
from pathlib import Path
from queue import Empty
import time


def agree(cache, success):
    import torch
    flag=torch.tensor([int(success)],dtype=torch.int32,device='cpu')
    cache._all_reduce_attn_groups(flag,torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def sync_device():
    from sglang.srt.utils import get_device_module
    get_device_module().current_stream().synchronize()


def lookup(linker,rid,transfers):
    try:
        return linker.lookup(rid,transfers)
    except Exception:
        # The wrapper's existing rank-intersection collective turns any local
        # failure into a common miss before any device allocation is published.
        return []


def discard_completion(linker,rid):
    remaining=[]
    while True:
        try:
            row=linker.completed_loads.get_nowait()
        except Empty:
            break
        other=[value for value in row if value!=rid]
        if other:remaining.append(other)
    for row in remaining:linker.completed_loads.put(row)


def record_failure(linker,rid):
    linker.stats['elastic_load_failures']=linker.stats.get('elastic_load_failures',0)+1
    root=os.environ.get('MUXI_RUN_ROOT')
    if root:
        rank=linker.load_thread.name.rsplit('tp',1)[1]
        target=Path(root)/('l3-fallback-tp'+rank+'.json')
        temporary=target.with_suffix('.pending')
        try:
            temporary.write_text(json.dumps({'rid':rid,'timestamp':time.time(),
                'failures':linker.stats['elastic_load_failures'],'tree_published':False}))
            temporary.replace(target)
        except OSError:
            pass



class FaultStore:
    """Opt-in one-request fault fixture; all non-read operations delegate."""
    def __init__(self,store):self.store=store
    def __getattr__(self,key):return getattr(self.store,key)
    def batch_get_into_multi_buffer_ranges(self,*args,**kwargs):return -600


def preload(cache,linker,rid,transfers):
    queued=False
    try:queued=linker.load(rid,transfers)
    except Exception:pass
    if not agree(cache,queued):
        linker.pending_loads.pop(rid,None)
        sync_device()
        record_failure(linker,rid)
        return False
    success = _finish_load(cache, linker, [rid])
    if not success:
        record_failure(linker, rid)
    return success


def _finish_load(cache, linker, rids):
    """Drain local DMA before voting, including on non-source CP ranks."""
    original = linker.storage.store
    fault = (os.environ.get('ELASTIC_L3_LOAD_FAILURE_TEST') == '1' and
             (Path(os.environ['MUXI_RUN_ROOT']) / 'inject-l3-load-failure').exists())
    counter = linker.layer_done_counter
    previous = set(counter.futures)
    success = False
    if fault:
        linker.storage.store = FaultStore(original)
    try:
        index = linker.start_layer_wise_loading()
        if index >= 0:
            deadline = time.monotonic() + 180
            for future in counter.futures[index]:
                future.result(timeout=max(.001, deadline - time.monotonic()))
            success = True
    except Exception:
        # prepare_broadcast can fail after allocating a producer index.
        success = False
    finally:
        linker.load_queue.join()
        if fault:
            linker.storage.store = original

    success = agree(cache, success)
    if success:
        counter.set_consumer(index)
        counter.wait_until(counter.num_layers - 1)
        sync_device()
        linker.num_completed_loads()
    else:
        for rid in rids:
            linker.pending_loads.pop(rid, None)
        for index in set(counter.futures) - previous:
            counter.futures.pop(index, None)
            linker.broadcast_loads.pop(index, None)
        sync_device()
    for rid in rids:
        discard_completion(linker, rid)
    return success


def _publish_preloaded(wrapper,req,hit,component_transfers,prefix_len):
    import torch
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.unified_cache.components import ComponentType, ExternalLinkerLoadPhase
    cache=wrapper.cache
    device_hit_len=hit.device_hit_len
    full_transfer=component_transfers[0][1]
    if wrapper._skip_swa:
        if req.kv is None:
            from sglang.srt.managers.schedule_batch import ReqKvInfo
            req.kv=ReqKvInfo(kv_allocated_len=prefix_len)
        req.kv.set_evicted_seqlen(
            ComponentType.SWA,
            max(req.kv.get_evicted_seqlen(ComponentType.SWA),prefix_len),
        )
    prefix_indices=torch.cat([req.prefix_indices.to(torch.int64),full_transfer.device_indices])
    mamba_transfer=next((t for _,t in component_transfers if t.name==PoolName.MAMBA),None)
    insert_result=cache.insert(InsertParams(
        key=hit.prefix_key,
        value=prefix_indices,
        mamba_value=mamba_transfer.device_indices[:1] if mamba_transfer is not None else None,
        prev_prefix_len=device_hit_len,
        component_evicted_seqlens=req.kv.component_evicted_seqlens.copy() if req.kv is not None else {},
        chunked=True,
        priority=req.priority or 0,
        track_adopted_ranges=True,
    ))
    if mamba_transfer is not None and insert_result.mamba_exist:
        cache.req_to_token_pool.mamba_allocator.free(mamba_transfer.device_indices[:1])
    canonical_tail=cache.tree_core.collect_full_device_indices(insert_result.last_device_node,req.last_node)
    assert canonical_tail.numel() == len(hit.tail_hashes) * cache.page_size
    wrapper._update_load(
        ExternalLinkerLoadPhase.COMMIT,req,component_transfers,prefix_len,
        insert_result=insert_result,canonical_full=canonical_tail,
    )
    cache.tree_core.mark_external_cache_stored_path(insert_result.last_device_node,req.last_node)


def preload_batch(tree_cache,waiting_queue,max_seqs=None,max_hbm_fraction=0.6):
    """Batch-parallel safe L3 preload: stage up to max_seqs, run ONE parallel DMA + consensus."""
    if os.environ.get('ELASTIC_SAFE_L3_LOAD_BATCH')!='1' or os.environ.get('PD_ROLE', 'prefill') != 'prefill':
        return 0
    if not waiting_queue or len(waiting_queue)<=1:
        return 0
    wrapper = getattr(tree_cache, 'linker', None) or getattr(tree_cache, 'external_linker_wrapper', None)
    if wrapper is None or getattr(wrapper,'cache_linker',None) is None:
        return 0
    from sglang.srt.mem_cache.unified_cache.components import ExternalLinkerLoadPhase, LinkerTransferPhase
    cache=wrapper.cache
    linker=wrapper.cache_linker
    if max_seqs is None:
        max_seqs=max(1,int(os.environ.get('ELASTIC_SAFE_L3_LOAD_MAX_SEQS','8')))
    allocator=getattr(cache,'token_to_kv_pool_allocator',None)
    avail_fn=getattr(allocator,'available_size',None)
    if not agree(cache, callable(avail_fn) and 0 < max_hbm_fraction <= 1):
        return 0
    budget_tokens = int(avail_fn() * max_hbm_fraction)

    staged=[]
    prepared_tokens=0
    for req in waiting_queue[:max_seqs]:
        eligible = not getattr(req, '_elastic_l3_miss', False) and not getattr(req, 'is_chunked', 0)
        if not agree(cache, eligible):
            continue
        # A previous budget break may have left a marker. Native match only
        # writes on hit, so never stage a stale tail after a fresh miss.
        wrapper.hit_markers.pop(req.rid, None)
        req.init_next_round_input(tree_cache)
        hit=wrapper.hit_markers.get(req.rid)
        if not agree(cache, hit is not None):
            wrapper.hit_markers.pop(req.rid, None)
            continue
        tail_tokens=len(hit.tail_hashes)*cache.page_size
        if not agree(cache, prepared_tokens + tail_tokens <= budget_tokens):
            break
        wrapper.hit_markers.pop(req.rid,None)
        prefix_len=hit.device_hit_len+tail_tokens
        component_transfers=[]
        try:
            for component in wrapper._components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, hit.tail_hashes)
                if transfer is None:
                    break
                component_transfers.append((component, transfer))
        except Exception:
            pass
        if not agree(cache, bool(component_transfers) and len(component_transfers) == len(wrapper._components)):
            wrapper._update_load(ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len)
            req._elastic_l3_miss = True
            req._elastic_linker_preloaded = False
            break
        old_kv=copy.copy(req.kv) if req.kv is not None else None
        if old_kv is not None and getattr(req.kv,'component_evicted_seqlens',None) is not None:
            old_kv.component_evicted_seqlens=req.kv.component_evicted_seqlens.copy()
        queued=False
        try:
            prepared_transfers=wrapper._update_load(ExternalLinkerLoadPhase.PREPARE,req,component_transfers,prefix_len)
            queued=linker.load(req.rid,prepared_transfers)
        except Exception:
            queued=False
        if not agree(cache,queued):
            linker.pending_loads.pop(req.rid,None)
            sync_device()
            wrapper._update_load(ExternalLinkerLoadPhase.ABORT,req,component_transfers,prefix_len)
            req.kv=old_kv
            req._elastic_l3_miss=True
            req._elastic_linker_preloaded=False
            record_failure(linker,req.rid)
            continue
        staged.append((req,hit,old_kv,component_transfers,prefix_len))
        prepared_tokens+=tail_tokens

    if not staged:
        return 0

    if _finish_load(cache, linker, [entry[0].rid for entry in staged]):
        for req,hit,old_kv,component_transfers,prefix_len in staged:
            _publish_preloaded(wrapper,req,hit,component_transfers,prefix_len)
            req._elastic_linker_preloaded=True
        linker.stats['elastic_batch_preloads']=linker.stats.get('elastic_batch_preloads',0)+1
        linker.stats['elastic_batch_preload_reqs']=linker.stats.get('elastic_batch_preload_reqs',0)+len(staged)
        return len(staged)
    for req,hit,old_kv,component_transfers,prefix_len in staged:
        wrapper._update_load(ExternalLinkerLoadPhase.ABORT,req,component_transfers,prefix_len)
        req.kv=old_kv
        req._elastic_l3_miss=True
        req._elastic_linker_preloaded=False
        record_failure(linker,req.rid)
    return 0
