"""Rollback-safe blocking and request-level async alternatives to native layer-wise L3 reads."""

import copy
import json
import logging
import os
import time
import zlib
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


@dataclass
class Probe:
    req: object
    key: object
    device: int
    hashes: list
    transfers: list

    def identity(self):
        # The final storage hash chains all pages, including the device anchor.
        return (len(self.key), self.device, len(self.hashes), self.hashes[-1])

    def local(self, linker):
        req = self.req
        ttl = lookup_ttl()
        if not eligible_for_lookup_cache(req):
            invalidate(req)
            ttl = 0
        saved = getattr(req, "_elastic_l3_lookup", None)
        if (
            ttl
            and saved
            and saved[0] == self.identity()
            and time.monotonic() < saved[1]
        ):
            return saved[2]
        try:
            pages = (
                linker._lookup_local(req.rid, self.transfers)
                if getattr(linker, "_elastic_shared_lookup", False)
                else linker.lookup(req.rid, self.transfers)
            )
        except Exception:
            logger.exception("L3 probe failed for rid=%s", req.rid)
            return []
        if ttl:
            req._elastic_l3_lookup = (self.identity(), time.monotonic() + ttl, pages)
        return pages


def invalidate(req):
    if getattr(req, "_elastic_l3_lookup", None) is not None:
        req._elastic_l3_lookup = None


def lookup_ttl():
    if os.environ.get("PD_ROLE", "prefill") != "prefill":
        return 0
    return max(0, int(os.environ.get("ELASTIC_L3_LOOKUP_CACHE_TTL_MS", "0"))) / 1000


def probe_pages(wrapper, probes):
    """One owner broadcast or one packed sparse intersection, even on TTL hits."""
    linker = wrapper.cache_linker
    if getattr(linker, "_elastic_shared_lookup", False):
        import torch

        dist = torch.distributed

        payload = [None]
        if linker.offload_owner:
            payload[0] = [
                max(
                    (p for p in probe.local(linker) if 0 < p <= len(probe.hashes)),
                    default=0,
                )
                for probe in probes
            ]
        dist.broadcast_object_list(
            payload, src=dist.get_global_rank(linker.tp_group, 0), group=linker.tp_group
        )
        return payload[0]

    mask = []
    for probe in probes:
        hits = set(probe.local(linker))
        mask.extend(int(i in hits) for i in range(1, len(probe.hashes) + 1))
    common = _minimum(wrapper.cache, mask)
    result = []
    offset = 0
    for probe in probes:
        size = len(probe.hashes)
        result.append(
            next((i for i in range(size, 0, -1) if common[offset + i - 1]), 0)
        )
        offset += size
    return result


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


def in_cooldown(linker) -> bool:
    if getattr(linker, "_elastic_rdma_hung", False):
        load_q = getattr(linker, "load_queue", None)
        if load_q is not None and getattr(load_q, "unfinished_tasks", 0) > 0:
            return True
        linker._elastic_rdma_hung = False
    return time.monotonic() < getattr(linker, "_elastic_cooldown_until", 0.0)


def _trip_cooldown(linker) -> None:
    cooldown_s = float(os.environ.get("ELASTIC_SAFE_L3_COOLDOWN_S", "3"))
    if cooldown_s > 0:
        linker._elastic_cooldown_until = time.monotonic() + cooldown_s


def _drain_load_queue(linker, timeout_s: float) -> bool:
    """Wait up to timeout_s for load_queue to drain; return False if RDMA thread is hung."""
    load_q = getattr(linker, "load_queue", None)
    if load_q is None:
        return True
    cond = getattr(load_q, "all_tasks_done", None)
    if cond is None:
        load_q.join()
        return True
    deadline = time.monotonic() + max(0.01, timeout_s)
    with cond:
        while load_q.unfinished_tasks > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            cond.wait(timeout=remaining)
    return True


def _queue(linker, rid, transfers):
    try:
        return transfers is not None and linker.load(rid, transfers)
    except Exception:
        logger.exception("Failed to queue L3 read for rid=%s", rid)
        return False


def preload(cache, linker, rid, transfers):
    cooled = in_cooldown(linker)
    queued = agree(cache, (not cooled) and _queue(linker, rid, transfers))
    if queued and _finish_load(cache, linker, [rid]):
        return True
    # load() only stages metadata. No DMA can start before the queue vote.
    linker.pending_loads.pop(rid, None)
    if not cooled:
        record_failure(linker, rid)
    return False


def wait_for_layers(counter, index):
    """Bound the total wait across all layers of a single load."""
    timeout_s = max(0.01, float(os.environ.get("ELASTIC_SAFE_L3_LOAD_TIMEOUT_S", "30")))
    deadline = time.monotonic() + timeout_s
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
    index = -1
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
        cancel = getattr(linker, "cancel_active_load", None)
        if callable(cancel) and index >= 0:
            cancel(index)
        # prepare_broadcast may have allocated a producer before failing.
        success = False
    finally:
        drain_s = float(os.environ.get("ELASTIC_SAFE_L3_DRAIN_TIMEOUT_S", "5.0"))
        if not _drain_load_queue(linker, drain_s):
            linker._elastic_rdma_hung = True
            success = False
            logger.error(
                "L3 load_queue failed to drain within %.2fs; quarantining L3 until RDMA unblocks",
                drain_s,
            )
        if fault:
            linker.storage.store = original

    success = agree(cache, success)
    if success:
        finish_broadcast(linker, index)
        linker.num_completed_loads()
    else:
        _trip_cooldown(linker)
        for rid in rids:
            linker.pending_loads.pop(rid, None)
        for idx in set(counter.futures) - previous:
            counter.futures.pop(idx, None)
            linker.broadcast_loads.pop(idx, None)
    _discard_completions(linker, set(rids))
    return success


@dataclass
class _SafeLoad:
    req: object
    hit: object
    prefix_len: int
    old_kv: object
    transfers: list = field(default_factory=list)
    pin: object = None

    def pin_prefix(self, cache):
        if self.hit.device_hit_len:
            self.pin = (
                self.req.last_node,
                cache.inc_lock_ref(self.req.last_node).to_dec_params(),
            )

    def release(self, cache):
        if self.pin is not None:
            cache.dec_lock_ref(*self.pin)
            self.pin = None

    @classmethod
    def create(cls, wrapper, req, hit):
        prefix_len = hit.device_hit_len + len(hit.tail_hashes) * wrapper.cache.page_size
        invalidate(req)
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

    def publish(self, wrapper, *, keep_req_kv=True):
        result = wrapper._publish_load(
            self.req, self.hit, self.transfers, self.prefix_len, preloaded=True
        )
        if not keep_req_kv:
            self.req.kv = self.old_kv
        return result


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
    loads: list
    previous_futures_keys: set
    started_ts: float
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


def _multi_enabled():
    return (
        os.environ.get("ELASTIC_ASYNC_L3_PREFETCH") == "1"
        and int(os.environ.get("ELASTIC_ASYNC_L3_PREFETCH_MAX_SEQS", "1")) > 1
    )


def eligible_for_lookup_cache(req):
    if (
        _cancelled(req)
        or getattr(req, "is_chunked", 0)
        or getattr(req, "_elastic_l3_miss", False)
        or getattr(req, "inflight_middle_chunks", 0)
        or getattr(req, "_elastic_linker_preloaded", False)
    ):
        return False
    return True


def _stage_wave(tree_cache, waiting_queue, width, fraction, token_cap=0):
    """Fixed-width votes. No remote collective inside a request's radix walk."""
    wrapper = _wrapper(tree_cache)
    cache, linker = wrapper.cache, wrapper.cache_linker
    available = getattr(
        getattr(cache, "token_to_kv_pool_allocator", None), "available_size", None
    )
    budget = (
        int(available() * fraction)
        if callable(available) and not linker.pending_loads and not in_cooldown(linker)
        else 0
    )
    candidates = []
    for req in waiting_queue:
        if not eligible_for_lookup_cache(req):
            invalidate(req)
            continue
        candidates.append(req)
        if len(candidates) == width:
            break
    flags = [1] * len(candidates)
    budget, *flags = _minimum(cache, [budget, *flags, *([0] * (width - len(flags)))])
    if budget <= 0 or not any(flags):
        return []

    probes = {}
    hits = {}
    # Check request order, device anchors and mask sizes before any RPC.
    # Paired MIN(x), MIN(-x) detect mismatches without a second round.
    signatures = [0] * (width * 4)
    wrapper._elastic_probes = probes
    try:
        for i, req in enumerate(candidates):
            if not flags[i]:
                continue
            wrapper.hit_markers.pop(req.rid, None)
            try:
                req.init_next_round_input(tree_cache)
            except Exception:
                logger.exception("Speculative prefix match failed for %s", req.rid)
                probes.pop(req.rid, None)
                continue
            hit = wrapper.hit_markers.pop(req.rid, None)
            probe = probes.get(req.rid)
            if hit:
                hits[i] = hit
            identity = None
            if probe:
                identity = probe.identity()
            elif hit and hit.tail_hashes:
                identity = (
                    hit.device_hit_len,
                    len(hit.tail_hashes),
                    hit.tail_hashes[-1],
                )
            sig = zlib.crc32(repr((req.rid, identity)).encode()) & 0x7FFFFFFF
            size = len(probe.hashes) if probe else 0
            signatures[4 * i : 4 * i + 4] = [sig, -sig, size, -size]
    finally:
        wrapper._elastic_probes = None
    agreed = _minimum(cache, signatures)
    indices = [
        i
        for i in range(width)
        if flags[i]
        and agreed[4 * i]
        and agreed[4 * i] == -agreed[4 * i + 1]
        and agreed[4 * i + 2] == -agreed[4 * i + 3]
    ]
    pending = [i for i in indices if candidates[i].rid in probes]
    if pending:
        batch = [probes[candidates[i].rid] for i in pending]
        for i, probe, pages in zip(pending, batch, probe_pages(wrapper, batch)):
            if pages:
                hits[i] = wrapper.probe_hit(probe, pages)

    loads = {}
    limited = token_cap > 0
    for i in indices:
        req = candidates[i]
        hit = hits.get(i)
        tokens = len(hit.tail_hashes) * cache.page_size if hit else 0
        if limited:
            device = (
                hit.device_hit_len
                if hit
                else getattr(req.prefix_indices, "numel", lambda: 0)()
            )
            token_cap -= max(
                0,
                len(getattr(req, "full_untruncated_fill_ids", req.origin_input_ids))
                - device
                - tokens,
            )
            if token_cap < 0:
                break
        if tokens > budget:
            break
        if tokens:
            budget -= tokens
            loads[i] = _SafeLoad.create(wrapper, req, hit)

    # Pin every prefix before any allocation can evict another candidate.
    for i, load in list(loads.items()):
        try:
            load.pin_prefix(cache)
        except Exception:
            logger.exception("Cannot pin L3 prefix for %s", load.req.rid)
            del loads[i]
    queued = [0] * width
    for i, load in loads.items():
        queued[i] = int(bool(_queue(linker, load.req.rid, load.prepare(wrapper))))
    accepted = _minimum(cache, queued)
    staged = []
    for i, load in loads.items():
        if accepted[i]:
            staged.append(load)
        else:
            _abort_async(wrapper, load, failed=True)
            load.release(cache)
    return staged


def maybe_start_async_prefetch(tree_cache, waiting_queue, max_hbm_fraction=None):
    """Stage one wave without changing the forward's consumer."""
    if (
        os.environ.get("ELASTIC_ASYNC_L3_PREFETCH") != "1"
        or os.environ.get("PD_ROLE", "prefill") != "prefill"
    ):
        return False
    if max_hbm_fraction is None:
        max_hbm_fraction = float(
            os.environ.get("ELASTIC_ASYNC_L3_PREFETCH_HBM_FRACTION", "0.5")
        )
    if not 0 < max_hbm_fraction <= 0.85:
        return False
    wrapper = _wrapper(tree_cache)
    linker = getattr(wrapper, "cache_linker", None)
    if not enabled(linker) or getattr(linker, "_async_prefetch", None) is not None:
        return False

    width = max(1, int(os.environ.get("ELASTIC_ASYNC_L3_PREFETCH_MAX_SEQS", "1")))
    cap = max(0, int(os.environ.get("ELASTIC_ASYNC_L3_PREFETCH_TOKEN_BUDGET", "0")))
    if width > 1:
        loads = _stage_wave(tree_cache, waiting_queue, width, max_hbm_fraction, cap)
    else:
        loads = _stage_one(
            tree_cache, wrapper, linker, waiting_queue, max_hbm_fraction, cap
        )
    if not loads:
        return False
    state = linker._async_prefetch = _AsyncPrefetchState(
        loads, set(linker.layer_done_counter.futures), time.monotonic()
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
        logger.exception("Failed to start async L3 wave")
    return True


def _stage_one(tree_cache, wrapper, linker, waiting_queue, max_hbm_fraction, token_cap):
    cache = wrapper.cache
    allocator = getattr(cache, "token_to_kv_pool_allocator", None)
    available = getattr(allocator, "available_size", None)
    req = waiting_queue[0] if waiting_queue else None
    # Even an empty local queue must participate. Never sweep another read
    # into start_layer_wise_loading(), which consumes all pending metadata.
    eligible = (
        not in_cooldown(linker)
        and req is not None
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
        return []

    wrapper.hit_markers.pop(req.rid, None)
    req.init_next_round_input(tree_cache)
    hit = wrapper.hit_markers.pop(req.rid, None)
    tokens = len(hit.tail_hashes) * cache.page_size if hit else 0
    fits = not token_cap or (
        hit
        and len(getattr(req, "full_untruncated_fill_ids", req.origin_input_ids))
        - hit.device_hit_len
        - tokens
        <= token_cap
    )
    if not agree(cache, bool(fits and 0 < tokens <= budget)):
        return []

    load = _SafeLoad.create(wrapper, req, hit)
    load.pin_prefix(cache)
    if not agree(cache, _queue(linker, req.rid, load.prepare(wrapper))):
        _abort_async(wrapper, load, failed=True)
        load.release(cache)
        return []
    return [load]


def drain_async_prefetch(tree_cache, waiting_queue=None, force_abort=False):
    """Retire the active producer before any native completion processing."""
    wrapper = _wrapper(tree_cache)
    linker = getattr(wrapper, "cache_linker", None)
    state = getattr(linker, "_async_prefetch", None)
    if state is None:
        return False

    loads = state.loads
    counter = linker.layer_done_counter
    draining = time.monotonic()
    success = False
    try:
        if state.index >= 0:
            wait_for_layers(counter, state.index)
            success = True
    except Exception:
        logger.exception("Async L3 wave failed")
        cancel = getattr(linker, "cancel_active_load", None)
        if callable(cancel) and state.index >= 0:
            cancel(state.index)
    finally:
        # A failed/expired future does not imply the worker stopped writing.
        linker.load_queue.join()
        if state.fault_store is not None:
            linker.storage.store = state.fault_store.store

    waiting = None if waiting_queue is None else {id(req) for req in waiting_queue}
    valid = [
        int(
            not force_abort
            and not _cancelled(load.req)
            and (waiting is None or id(load.req) in waiting)
        )
        for load in loads
    ]
    success, *valid = _minimum(wrapper.cache, [int(success), *valid])
    if not success:
        _trip_cooldown(linker)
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
        if success and any(valid):
            finish_broadcast(linker, state.index)
            linker.num_completed_loads()
            stats["elastic_async_prefetch_batches"] = (
                stats.get("elastic_async_prefetch_batches", 0) + 1
            )
        else:
            for index in set(counter.futures) - state.previous_futures_keys:
                counter.futures.pop(index, None)
                linker.broadcast_loads.pop(index, None)
        _discard_completions(linker, {load.req.rid for load in loads})
        for load, keep in zip(loads, valid):
            if success and keep:
                load.publish(wrapper, keep_req_kv=False)
                stats["elastic_async_prefetches"] += 1
            else:
                _abort_async(wrapper, load, failed=not success)
        return bool(success and any(valid))
    finally:
        for load in loads:
            load.release(wrapper.cache)
        linker._async_prefetch = None
        stats["elastic_async_prefetch_wait_ms"] += (time.monotonic() - draining) * 1000


def preload_batch(tree_cache, waiting_queue, max_seqs=None, max_hbm_fraction=0.6):
    """Coalesce synchronous reads left over after speculative publication."""
    if (
        os.environ.get("ELASTIC_SAFE_L3_LOAD_BATCH") != "1"
        or os.environ.get("PD_ROLE", "prefill") != "prefill"
        or (not _multi_enabled() and len(waiting_queue) <= 1)
    ):
        return 0
    wrapper = _wrapper(tree_cache)
    linker = getattr(wrapper, "cache_linker", None)
    if not enabled(linker):
        return 0
    cache = wrapper.cache
    allocator = getattr(cache, "token_to_kv_pool_allocator", None)
    available = getattr(allocator, "available_size", None)
    if (
        not _multi_enabled() and not callable(available)
    ) or not 0 < max_hbm_fraction <= 1:
        return 0
    if max_seqs is None:
        max_seqs = max(1, int(os.environ.get("ELASTIC_SAFE_L3_LOAD_MAX_SEQS", "8")))
    if _multi_enabled():
        staged = _stage_wave(tree_cache, waiting_queue, max_seqs, max_hbm_fraction)
    else:
        staged = _stage_blocking(
            tree_cache,
            wrapper,
            waiting_queue,
            max_seqs,
            max_hbm_fraction,
        )
    try:
        if not staged:
            return 0
        if not _finish_load(cache, linker, [load.req.rid for load in staged]):
            for load in staged:
                load.abort(wrapper)
                record_failure(linker, load.req.rid)
            return 0
        for load in staged:
            load.publish(wrapper, keep_req_kv=False)
    finally:
        for load in staged:
            load.release(cache)
    stats = linker.stats
    stats["elastic_batch_preloads"] = stats.get("elastic_batch_preloads", 0) + 1
    stats["elastic_batch_preload_reqs"] = stats.get(
        "elastic_batch_preload_reqs", 0
    ) + len(staged)
    return len(staged)


def _stage_blocking(tree_cache, wrapper, waiting_queue, max_seqs, max_hbm_fraction):
    cache, linker = wrapper.cache, wrapper.cache_linker
    available = cache.token_to_kv_pool_allocator.available_size
    candidates = waiting_queue[:max_seqs]
    cooled = in_cooldown(linker)
    # Lookup itself can be collective. Agree on the order before entering it.
    eligible = [
        int(
            not cooled
            and not getattr(req, "_elastic_l3_miss", False)
            and not async_preloaded(req)
            and not getattr(req, "is_chunked", 0)
        )
        for req in candidates
    ]
    budget, *eligible = _minimum(
        cache, [int(available() * max_hbm_fraction), *eligible]
    )
    if not any(eligible) or budget <= 0:
        return []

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
        return []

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

    return staged
