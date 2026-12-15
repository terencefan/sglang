"""Blocking, rollback-safe alternative to native layer-wise L3 reads."""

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


def _finish_load(cache, linker, rids):
    """Drain DMA even on timeout, then vote before launching any broadcasts."""
    original = linker.storage.store
    root = os.environ.get("MUXI_RUN_ROOT")
    fault = (
        os.environ.get("ELASTIC_L3_LOAD_FAILURE_TEST") == "1"
        and root
        and (Path(root) / "inject-l3-load-failure").exists()
    )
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


def load_back(wrapper, req, hit):
    load = _SafeLoad.create(wrapper, req, hit)
    if preload(wrapper.cache, wrapper.cache_linker, req.rid, load.prepare(wrapper)):
        return load.publish(wrapper)
    load.abort(wrapper)
    return wrapper.cache.tree_core.empty_match_result.device_indices, req.last_node


def preload_batch(tree_cache, waiting_queue, max_seqs=None, max_hbm_fraction=0.6):
    """Vote once on admission, once on staged reads and once on DMA success."""
    if (
        os.environ.get("ELASTIC_SAFE_L3_LOAD_BATCH") != "1"
        or os.environ.get("PD_ROLE", "prefill") != "prefill"
        or not waiting_queue
        or len(waiting_queue) <= 1
    ):
        return 0
    wrapper = getattr(tree_cache, "linker", None) or getattr(
        tree_cache, "external_linker_wrapper", None
    )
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
