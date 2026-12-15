"""Rollback-safe blocking and request-level async alternatives to native layer-wise L3 reads."""

import copy
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty

logger = logging.getLogger(__name__)


def enabled(linker) -> bool:
    return (
        getattr(linker, "supports_safe_preload", False)
        and os.environ.get("ELASTIC_SAFE_L3_LOAD", "1") != "0"
    )


def _minimum(cache, values):
    import torch

    flags = torch.tensor(values, dtype=torch.int32, device="cpu")
    cache._all_reduce_attn_groups(flags, torch.distributed.ReduceOp.MIN)
    return flags.tolist()


def agree(cache, success):
    return bool(_minimum(cache, [int(success)])[0])


def lookup(linker, rid, transfers):
    if getattr(linker, "_elastic_shared_lookup", False):
        # The owner already converts RPC errors to misses. A failed broadcast
        # itself must propagate since there is no subsequent intersection.
        return linker.lookup(rid, transfers)
    try:
        return linker.lookup(rid, transfers)
    except Exception:
        logger.exception("L3 lookup failed for rid=%s", rid)
        return []


def _discard_completions(linker, rids):
    """Safe reads own no native radix locks. Retire their receipts together."""
    remaining = []
    while True:
        try:
            row = linker.completed_loads.get_nowait()
        except Empty:
            break
        other = [rid for rid in row if rid not in rids]
        if other:
            remaining.append(other)
    for row in remaining:
        linker.completed_loads.put(row)


def record_failure(linker, rid):
    failures = linker.stats.get("elastic_load_failures", 0) + 1
    linker.stats["elastic_load_failures"] = failures
    root = os.environ.get("MUXI_RUN_ROOT")
    if not root:
        return
    rank = linker.load_thread.name.rsplit("tp", 1)[-1]
    target = Path(root) / f"l3-fallback-tp{rank}.json"
    temporary = target.with_suffix(".pending")
    report = {
        "rid": rid,
        "timestamp": time.time(),
        "failures": failures,
        "tree_published": False,
    }
    try:
        temporary.write_text(json.dumps(report))
        temporary.replace(target)
    except OSError:
        pass


class FaultStore:
    """Opt-in one-request fault fixture. All non-read operations delegate."""

    def __init__(self, store):
        self.store = store

    def __getattr__(self, key):
        return getattr(self.store, key)

    def batch_get_into_multi_buffer_ranges(self, *args, **kwargs):
        return -600


def _queue(linker, rid, transfers):
    try:
        return transfers is not None and linker.load(rid, transfers)
    except Exception:
        logger.exception("Failed to queue L3 read for rid=%s", rid)
        return False


def preload(cache, linker, rid, transfers):
    queued = agree(cache, _queue(linker, rid, transfers))
    if queued and _finish_load(cache, linker, [rid]):
        return True
    # load() only stages metadata. No DMA can start before the queue vote.
    linker.pending_loads.pop(rid, None)
    record_failure(linker, rid)
    return False


def wait_for_layers(counter, index):
    """Bound the total wait across all layers of a single load."""
    deadline = time.monotonic() + 180
    futures = counter.futures[index]
    if len(futures) != counter.num_layers:
        raise RuntimeError("Incomplete L3 layer futures")
    for future in futures:
        future.result(timeout=max(0.001, deadline - time.monotonic()))


def finish_broadcast(linker, index):
    """Materialize the last layer before publishing or admitting a prefix."""
    counter = linker.layer_done_counter
    counter.set_consumer(index)
    broadcast = index in linker.broadcast_loads
    counter.wait_until(counter.num_layers - 1)
    if broadcast:
        # The final callback records this batch's completion event. Plain
        # storage reads have already drained and need no stream fence.
        linker.broadcast_events[-1][0].synchronize()


def _inject_failure():
    root = os.environ.get("MUXI_RUN_ROOT")
    return (
        os.environ.get("ELASTIC_L3_LOAD_FAILURE_TEST") == "1"
        and root
        and (Path(root) / "inject-l3-load-failure").exists()
    )


def _finish_load(cache, linker, rids):
    """Drain DMA even on timeout, then vote before launching any broadcasts."""
    original = linker.storage.store
    fault = _inject_failure()
    counter = linker.layer_done_counter
    previous = set(counter.futures)
    success = False
    if fault:
        linker.storage.store = FaultStore(original)
    try:
        index = linker.start_layer_wise_loading()
        if index >= 0:
            wait_for_layers(counter, index)
            success = True
    except Exception:
        logger.exception("L3 load failed for %d requests", len(rids))
        # prepare_broadcast may have allocated a producer before failing.
        success = False
    finally:
        linker.load_queue.join()
        if fault:
            linker.storage.store = original

    success = agree(cache, success)
    if success:
        finish_broadcast(linker, index)
        linker.num_completed_loads()
    else:
        for rid in rids:
            linker.pending_loads.pop(rid, None)
        for index in set(counter.futures) - previous:
            counter.futures.pop(index, None)
            linker.broadcast_loads.pop(index, None)
    _discard_completions(linker, set(rids))
    return success


@dataclass
class _SafeLoad:
    req: object
    hit: object
    prefix_len: int
    old_kv: object
    transfers: list = field(default_factory=list)

    @classmethod
    def create(cls, wrapper, req, hit):
        prefix_len = hit.device_hit_len + len(hit.tail_hashes) * wrapper.cache.page_size
        old_kv = copy.copy(req.kv)
        if old_kv is not None:
            old_kv.component_evicted_seqlens = req.kv.component_evicted_seqlens.copy()
        return cls(req, hit, prefix_len, old_kv)

    def prepare(self, wrapper):
        try:
            return wrapper._prepare_load(
                self.req, self.hit, self.transfers, self.prefix_len
            )
        except Exception:
            logger.exception("Failed to prepare L3 read for rid=%s", self.req.rid)
            # Still participate in the queue vote on local allocation failure.
            return None

    def abort(self, wrapper):
        from sglang.srt.mem_cache.unified_cache.components import (
            ExternalLinkerLoadPhase,
        )

        wrapper._update_load(
            ExternalLinkerLoadPhase.ABORT, self.req, self.transfers, self.prefix_len
        )
        self.req.kv = self.old_kv
        self.req._elastic_l3_miss = True
        self.req._elastic_linker_preloaded = False

    def publish(self, wrapper):
        return wrapper._publish_load(
            self.req, self.hit, self.transfers, self.prefix_len, preloaded=True
        )


def async_preloaded(req):
    return getattr(req, "_elastic_linker_preloaded", False) and (
        os.environ.get("ELASTIC_ASYNC_L3_PREFETCH") == "1"
        and os.environ.get("PD_ROLE", "prefill") == "prefill"
    )


def load_back(wrapper, req, hit):
    if async_preloaded(req):
        return wrapper.cache.tree_core.empty_match_result.device_indices, req.last_node
    load = _SafeLoad.create(wrapper, req, hit)
    if preload(wrapper.cache, wrapper.cache_linker, req.rid, load.prepare(wrapper)):
        return load.publish(wrapper)
    load.abort(wrapper)
    return wrapper.cache.tree_core.empty_match_result.device_indices, req.last_node


@dataclass
class _AsyncPrefetchState:
    # Only the scheduler owns this slot. The worker only sees staged transfers.
    load: _SafeLoad
    previous_futures_keys: set
    started_ts: float
    pin: object
    index: int = -1
    fault_store: object = None
    completed_ts: float = 0.0

    def mark_completed(self, future):
        self.completed_ts = time.monotonic()


def _wrapper(tree_cache):
    return getattr(tree_cache, "linker", None) or getattr(
        tree_cache, "external_linker_wrapper", None
    )


def _cancelled(req):
    return (
        getattr(req, "finished_reason", None) is not None
        or getattr(req, "to_finish", None) is not None
        or getattr(req, "aborted", False)
        or getattr(req, "cancelled", False)
    )


def _abort_async(wrapper, load, failed):
    linker = wrapper.cache_linker
    linker.pending_loads.pop(load.req.rid, None)
    load.abort(wrapper)
    # A speculative failure must not suppress the normal blocking retry.
    load.req._elastic_l3_miss = False
    stats = linker.stats
    stats["elastic_async_prefetch_aborts"] = (
        stats.get("elastic_async_prefetch_aborts", 0) + 1
    )
    if failed:
        record_failure(linker, load.req.rid)


def maybe_start_async_prefetch(tree_cache, waiting_queue, max_hbm_fraction=0.5):
    """Stage one waiting request without changing the forward's consumer."""
    if (
        os.environ.get("ELASTIC_ASYNC_L3_PREFETCH") != "1"
        or os.environ.get("PD_ROLE", "prefill") != "prefill"
        or not 0 < max_hbm_fraction <= 1
    ):
        return False
    wrapper = _wrapper(tree_cache)
    linker = getattr(wrapper, "cache_linker", None)
    if not enabled(linker) or getattr(linker, "_async_prefetch", None) is not None:
        return False

    cache = wrapper.cache
    allocator = getattr(cache, "token_to_kv_pool_allocator", None)
    available = getattr(allocator, "available_size", None)
    req = waiting_queue[0] if waiting_queue else None
    # Even an empty local queue must participate. Never sweep another read
    # into start_layer_wise_loading(), which consumes all pending metadata.
    eligible = (
        req is not None
        and not linker.pending_loads
        and not _cancelled(req)
        and not getattr(req, "is_chunked", 0)
        and not getattr(req, "_elastic_l3_miss", False)
        and not async_preloaded(req)
    )
    budget, eligible = _minimum(
        cache,
        [
            int(available() * max_hbm_fraction) if callable(available) else 0,
            int(eligible),
        ],
    )
    if not eligible or budget <= 0:
        return False

    wrapper.hit_markers.pop(req.rid, None)
    req.init_next_round_input(tree_cache)
    hit = wrapper.hit_markers.pop(req.rid, None)
    tokens = len(hit.tail_hashes) * cache.page_size if hit else 0
    if not agree(cache, 0 < tokens <= budget):
        return False

    load = _SafeLoad.create(wrapper, req, hit)
    # Result processing for N can change the radix tree before we insert N+1.
    pin = (
        cache.inc_lock_ref(req.last_node).to_dec_params()
        if hit.device_hit_len
        else None
    )
    if not agree(cache, _queue(linker, req.rid, load.prepare(wrapper))):
        _abort_async(wrapper, load, failed=True)
        if pin is not None:
            cache.dec_lock_ref(req.last_node, pin)
        return False

    state = linker._async_prefetch = _AsyncPrefetchState(
        load, set(linker.layer_done_counter.futures), time.monotonic(), pin
    )
    if _inject_failure():
        state.fault_store = FaultStore(linker.storage.store)
        linker.storage.store = state.fault_store
    try:
        state.index = linker.start_layer_wise_loading()
        # Timestamp only. No worker-side collective or cache mutation.
        futures = linker.layer_done_counter.futures.get(state.index)
        if futures and hasattr(futures[-1], "add_done_callback"):
            futures[-1].add_done_callback(state.mark_completed)
    except Exception:
        # Other ranks may have started DMA. Keep the slot on every rank and
        # vote at the same point next round, even for a partial producer.
        logger.exception("Failed to start async L3 load for rid=%s", req.rid)
    return True


def drain_async_prefetch(tree_cache, waiting_queue=None, force_abort=False):
    """Retire the active producer before any native completion processing."""
    wrapper = _wrapper(tree_cache)
    linker = getattr(wrapper, "cache_linker", None)
    state = getattr(linker, "_async_prefetch", None)
    if state is None:
        return False

    load = state.load
    req = load.req
    counter = linker.layer_done_counter
    draining = time.monotonic()
    success = False
    try:
        if state.index >= 0:
            wait_for_layers(counter, state.index)
            success = True
    except Exception:
        logger.exception("Async L3 read failed for rid=%s", req.rid)
    finally:
        # A failed/expired future does not imply the worker stopped writing.
        linker.load_queue.join()
        if state.fault_store is not None:
            linker.storage.store = state.fault_store.store

    valid = (
        not force_abort
        and not _cancelled(req)
        and (waiting_queue is None or any(item is req for item in waiting_queue))
    )
    success, valid = _minimum(wrapper.cache, [int(success), int(valid)])
    stats = linker.stats
    for key in (
        "prefetches",
        "prefetch_aborts",
        "prefetch_overlap_ms",
        "prefetch_wait_ms",
    ):
        stats.setdefault("elastic_async_" + key, 0)
    # Bound the overlap by the last layer's completion for short reads.
    overlap_end = min(draining, state.completed_ts or draining)
    stats["elastic_async_prefetch_overlap_ms"] += (
        overlap_end - state.started_ts
    ) * 1000
    try:
        if success and valid:
            finish_broadcast(linker, state.index)
            linker.num_completed_loads()
            _discard_completions(linker, {req.rid})
            load.publish(wrapper)
            stats["elastic_async_prefetches"] += 1
            return True

        for index in set(counter.futures) - state.previous_futures_keys:
            counter.futures.pop(index, None)
            linker.broadcast_loads.pop(index, None)
        _discard_completions(linker, {req.rid})
        _abort_async(wrapper, load, failed=not success)
        return False
    finally:
        if state.pin is not None:
            wrapper.cache.dec_lock_ref(req.last_node, state.pin)
        linker._async_prefetch = None
        stats["elastic_async_prefetch_wait_ms"] += (time.monotonic() - draining) * 1000


def preload_batch(tree_cache, waiting_queue, max_seqs=None, max_hbm_fraction=0.6):
    """Vote once on admission, once on staged reads and once on DMA success."""
    if (
        os.environ.get("ELASTIC_SAFE_L3_LOAD_BATCH") != "1"
        or os.environ.get("PD_ROLE", "prefill") != "prefill"
        or not waiting_queue
        or len(waiting_queue) <= 1
    ):
        return 0
    wrapper = _wrapper(tree_cache)
    linker = getattr(wrapper, "cache_linker", None)
    if not enabled(linker):
        return 0
    cache = wrapper.cache
    allocator = getattr(cache, "token_to_kv_pool_allocator", None)
    available = getattr(allocator, "available_size", None)
    if not callable(available) or not 0 < max_hbm_fraction <= 1:
        return 0
    if max_seqs is None:
        max_seqs = max(1, int(os.environ.get("ELASTIC_SAFE_L3_LOAD_MAX_SEQS", "8")))
    candidates = waiting_queue[:max_seqs]
    # Lookup itself can be collective. Agree on the order before entering it.
    eligible = [
        int(
            not getattr(req, "_elastic_l3_miss", False)
            and not async_preloaded(req)
            and not getattr(req, "is_chunked", 0)
        )
        for req in candidates
    ]
    budget, *eligible = _minimum(
        cache, [int(available() * max_hbm_fraction), *eligible]
    )
    if not any(eligible) or budget <= 0:
        return 0

    # Prefix lengths already agree by broadcast or sparse intersection.
    # Finish those collective lookups before any local allocation can fail
    # or trigger eviction and change the next request's device match.
    hits = {}
    for i, req in enumerate(candidates):
        if not eligible[i]:
            continue
        wrapper.hit_markers.pop(req.rid, None)
        req.init_next_round_input(tree_cache)
        hit = wrapper.hit_markers.get(req.rid)
        if hit is None:
            continue
        tokens = len(hit.tail_hashes) * cache.page_size
        if tokens > budget:
            break
        hits[i] = wrapper.hit_markers.pop(req.rid)
        budget -= tokens

    if not hits:
        return 0

    loads = {}
    queued = [0] * len(candidates)
    for i, hit in hits.items():
        req = candidates[i]
        load = loads[i] = _SafeLoad.create(wrapper, req, hit)
        if _queue(linker, req.rid, load.prepare(wrapper)):
            queued[i] = 1

    # A missing marker, partial allocation or refused queue entry vetoes that
    # slot on every rank. No worker can see the pending reads until start.
    accepted = _minimum(cache, queued)
    staged = []
    for i, load in loads.items():
        if accepted[i]:
            staged.append(load)
        else:
            linker.pending_loads.pop(load.req.rid, None)
            load.abort(wrapper)
            record_failure(linker, load.req.rid)

    if not staged:
        return 0
    if not _finish_load(cache, linker, [load.req.rid for load in staged]):
        for load in staged:
            load.abort(wrapper)
            record_failure(linker, load.req.rid)
        return 0
    for load in staged:
        load.publish(wrapper)
    stats = linker.stats
    stats["elastic_batch_preloads"] = stats.get("elastic_batch_preloads", 0) + 1
    stats["elastic_batch_preload_reqs"] = stats.get(
        "elastic_batch_preload_reqs", 0
    ) + len(staged)
    return len(staged)
