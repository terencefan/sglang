from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from concurrent.futures import Future
from queue import Empty, Queue

import torch

from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker
from sglang.srt.runtime_context import (
    get_memory,
    get_model,
    get_parallel,
)
from sglang.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook."""

    def __init__(self, num_layers: int, on_layer_ready=None):
        self.num_layers = num_layers
        self.on_layer_ready = on_layer_ready
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(error)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        try:
            futures[threshold].result()
            if self.on_layer_ready is not None:
                self.on_layer_ready(index, threshold)
        except BaseException as error:
            raise RuntimeError("Mooncake layer-wise KV load failed.") from error
        finally:
            if threshold == self.num_layers - 1:
                self.futures.pop(index, None)

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()


class MooncakeDirectLinker(UnifiedCacheLinker):
    supports_safe_preload = True

    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        storage=None,
    ):
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers

        rank_replicated = self.pool_group.rank_replicated
        shared_cp = rank_replicated and params.attn_cp_size > 1
        tp_rank = 0
        tp_size = get_parallel().tp_size
        tp_group = (params.tp_cache_group if shared_cp else
                    (params.attn_tp_cache_group or params.tp_cache_group))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=tp_group)
            tp_size = torch.distributed.get_world_size(group=tp_group)
        self._elastic_shared_lookup = shared_cp
        if shared_cp:
            from sglang.srt.layers.dp_attention import is_dp_attention_enabled
            if (params.attn_cp_size != 8 or tp_size != 8 or is_dp_attention_enabled()
                    or not torch.distributed.is_initialized() or tp_group is None
                    or tp_rank != get_parallel().tp_rank):
                raise RuntimeError("CP lookup requires replicated TP8 CP8 DP1")
        self.offload_owner = not rank_replicated or tp_rank == 0
        extra_config, *_ = HybridCacheController.parse_storage_backend_extra_config(
            get_memory().hicache_storage_backend_extra_config
        )
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=(0 if shared_cp else params.attn_cp_rank),
            attn_cp_size=(1 if shared_cp else params.attn_cp_size),
            is_mla_model=rank_replicated,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
        )
        if storage is None:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(storage_config, mem_pool=None)
        else:
            self.storage = storage
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        storage_suffix = _storage_suffix(
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            attn_cp_rank=(0 if shared_cp else params.attn_cp_rank),
            pp_rank=params.pp_rank,
        )
        self.storage.mla_suffix = storage_suffix
        self.storage.mha_suffix = storage_suffix
        logger.info(
            "Mooncake direct linker storage topology: "
            "rank_replicated=%s, tp_rank=%d/%d, offload_owner=%s, suffix=%s",
            rank_replicated,
            tp_rank,
            tp_size,
            self.offload_owner,
            storage_suffix,
        )

        self.register_buffers()
        self.mla_broadcaster = None
        self.tp_group = tp_group
        self.broadcast_loads = {}
        self.broadcast_events = []
        if shared_cp or (server_args.enable_linker_mla_dedup and rank_replicated and tp_size > 1):
            self.mla_broadcaster = LinkerMLADedupBroadcaster.build(
                self.pool_group, params.tp_cache_group, (None if shared_cp else params.attn_tp_cache_group)
            )
            logger.info(
                "MLA linker rank-0 loading enabled: tp_rank=%d/%d", tp_rank, tp_size
            )
        self.layer_done_counter = LayerWiseLoadCounter(
            self.num_layers,
            self._broadcast_loaded_layers if self.mla_broadcaster else None,
        )
        if PoolName.MAMBA in self.pools:
            params.req_to_token_pool.register_layer_transfer_counter(
                self.layer_done_counter
            )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self._load_cancel_lock = threading.Lock()
        self._load_cancel_events: dict[int, threading.Event] = {}
        self.gc_frozen = False
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object] | None
        ] = Queue()
        self.completed_loads: Queue[list[str]] = Queue()
        self.offload_queue: Queue[tuple[list[PoolTransfer], int, object] | None] = (
            Queue()
        )
        self.offload_results: Queue[bool] = Queue()
        self.stats = {"lookup": 0, "load": 0, "offload": 0}
        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-tp{tp_rank}",
        )
        self.load_thread.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-tp{tp_rank}",
        )
        self.offload_thread.start()
        from .elastic_linker_observe import start_observer
        start_observer(self)

    def register_buffers(self) -> None:
        seen = set()
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                result = self.storage.store.register_buffer(*allocation)
                if result not in (0, None):
                    raise RuntimeError(
                        "Failed to register GPU KV buffer with Mooncake, "
                        f"error code: {result}."
                    )

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        if not self._elastic_shared_lookup:
            return self._lookup_local(rid, transfers)

        dist = torch.distributed
        payload = [[]]
        if self.offload_owner:
            try:
                payload[0] = self._lookup_local(rid, transfers)
            except Exception:
                logger.exception("CP lookup failed, treating as miss: rid=%s", rid)
        # All ranks participate even on empty input or a failed storage RPC.
        # TP group rank zero need not be global rank zero.
        dist.broadcast_object_list(
            payload, src=dist.get_global_rank(self.tp_group, 0), group=self.tp_group
        )
        return payload[0]

    def _lookup_local(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return []
        result = self.storage.batch_exists_v2(page_keys, expanded)
        restorable = result.restorable_prefix_pages or []
        self.stats["lookup"] += 1
        if restorable:
            logger.info(
                "Mooncake direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                restorable[-1],
                len(restorable),
            )
        return restorable

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        return True

    def cancel_queued_load(self, rid: str) -> bool:
        # Already-published loads cannot be safely canceled without tree rollback.
        return False

    def num_completed_loads(self) -> int:
        while self.broadcast_events and self.broadcast_events[0][0].query():
            _, rids = self.broadcast_events.pop(0)
            self.completed_loads.put(rids)
        return self.completed_loads.qsize()

    def pop_completed_load(self) -> list[str]:
        return self.completed_loads.get_nowait()

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        broadcaster = self.mla_broadcaster
        if broadcaster is not None:
            # Insert can adopt different pages on different ranks. Compare the
            # logical load order (not local slots), including empty batches,
            # before deciding collectively whether this batch can broadcast.
            plan = [
                (rid, [(t.name, list(t.keys)) for t in transfers])
                for rid, transfers in self.pending_loads.items()
            ]
            digest = hashlib.sha256(repr(plan).encode()).digest()
            h0 = int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF
            h1 = int.from_bytes(digest[8:16], "little") & 0x7FFFFFFFFFFFFFFF
            digest_vec = torch.tensor(
                [h0, -h0, h1, -h1], dtype=torch.int64, device="cpu"
            )
            torch.distributed.all_reduce(
                digest_vec,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_group,
            )
            if (
                int(digest_vec[0]) != -int(digest_vec[1])
                or int(digest_vec[2]) != -int(digest_vec[3])
            ):
                logger.warning("MLA linker load plans differ; using all-rank reads.")
                broadcaster = None
        if not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        if broadcaster is not None:
            indices = {}
            for transfers in pending.values():
                for transfer in transfers:
                    indices.setdefault(transfer.name, []).append(transfer.host_indices)
            prepared = broadcaster.prepare_broadcast(
                {name: torch.cat(parts) for name, parts in indices.items()},
                device_module.current_stream(),
            )
            if not broadcaster.is_src:
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
        ready_event = device_module.Event()
        ready_event.record()
        if broadcaster is not None:
            self.broadcast_loads[counter_index] = (
                0,
                prepared,
                list(pending),
                ready_event,
            )
        if broadcaster is None or broadcaster.is_src:
            with self._load_cancel_lock:
                self._load_cancel_events[counter_index] = threading.Event()
            self.load_queue.put((counter_index, pending, ready_event))
        self.stats["load"] += len(pending)
        return counter_index

    def cancel_active_load(self, counter_index: int) -> None:
        events = getattr(self, "_load_cancel_events", None)
        if not events:
            return
        lock = getattr(self, "_load_cancel_lock", None)
        if lock is not None:
            with lock:
                ev = events.get(counter_index)
        else:
            ev = events.get(counter_index)
        if ev is not None:
            ev.set()

    def _broadcast_loaded_layers(self, index: int, threshold: int) -> None:
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, rids, ready_event = batch
        if first == 0:
            device_module.current_stream().wait_event(ready_event)
        # KV access may wait several times per layer, or skip sparse layers.
        # Launch each broadcast exactly once, in order, on the forward stream.
        if threshold > first and hasattr(
            self.mla_broadcaster, "broadcast_loaded_layers"
        ):
            self.mla_broadcaster.broadcast_loaded_layers(first, threshold, prepared)
        else:
            for layer in range(first, threshold + 1):
                self.mla_broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            event = device_module.Event()
            event.record()
            self.broadcast_events.append((event, rids))
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (
                max(first, threshold + 1),
                prepared,
                rids,
                ready_event,
            )

    def load_thread_func(self) -> None:
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                counter_index, pending, ready_event = task
                replicated = counter_index in self.broadcast_loads
                try:
                    ready_event.synchronize()
                    self.load_layer_wise(counter_index, list(pending.values()))
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load batch failed")
                finally:
                    with self._load_cancel_lock:
                        self._load_cancel_events.pop(counter_index, None)
                    if not replicated:
                        self.completed_loads.put(list(pending))
            finally:
                self.load_queue.task_done()

    def load_layer_wise(
        self,
        counter_index: int,
        request_transfers: list[list[PoolTransfer]],
        cancel_event: threading.Event | None = None,
    ) -> None:
        started = []
        if cancel_event is None:
            events = getattr(self, "_load_cancel_events", None)
            lock = getattr(self, "_load_cancel_lock", None)
            if events:
                if lock is not None:
                    with lock:
                        cancel_event = events.get(counter_index)
                else:
                    cancel_event = events.get(counter_index)
        max_call_s = float(
            os.environ.get("ELASTIC_L3_SINGLE_CALL_MAX_SECONDS", "15.0")
        )
        max_total_s = float(
            os.environ.get("ELASTIC_SAFE_L3_LOAD_TIMEOUT_S", "30.0")
        )
        wave_deadline = (
            (time.monotonic() + max_total_s) if max_total_s > 0 else None
        )
        try:
            batches: dict[PoolName, tuple[list[str], list[int]]] = {}
            for transfers in request_transfers:
                for transfer in transfers:
                    keys, locations = batches.setdefault(transfer.name, ([], []))
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        list(transfer.keys), transfer
                    )
                    keys.extend(self.storage._tag_keys(component_keys))
                    locations.extend(
                        self.pools[transfer.name].prepare_locations(
                            transfer.host_indices
                        )
                    )
            for keys, _ in batches.values():
                if cancel_event is not None and cancel_event.is_set():
                    raise TimeoutError("Mooncake layer-wise load cancelled before session start")
                result = self.storage.store.batch_get_session_start(keys)
                if list(result) != [0] * len(keys):
                    raise RuntimeError(
                        f"Mooncake get session start failed: keys={len(keys)}, "
                        f"results={result}"
                    )
                started.append(keys)

            for layer in range(self.num_layers):
                if cancel_event is not None and cancel_event.is_set():
                    raise TimeoutError(
                        f"Mooncake layer-wise load cancelled at layer={layer}/{self.num_layers}"
                    )
                if wave_deadline is not None and time.monotonic() >= wave_deadline:
                    raise TimeoutError(
                        f"Mooncake layer-wise load exceeded {max_total_s:.1f}s budget at layer={layer}/{self.num_layers}"
                    )
                for name, (keys, locations) in batches.items():
                    if cancel_event is not None and cancel_event.is_set():
                        raise TimeoutError(
                            f"Mooncake layer-wise load cancelled at pool={name}, layer={layer}/{self.num_layers}"
                        )
                    meta = self.pools[name].get_prepared_layer_range_meta(
                        locations, layer
                    )
                    if meta is None:
                        continue
                    ptrs, sizes, offsets = meta
                    call_t0 = time.monotonic()
                    result = self.storage.store.batch_get_into_multi_buffer_ranges(
                        keys,
                        ptrs,
                        sizes,
                        offsets,
                    )
                    expected = [sum(item) for item in sizes]
                    if (
                        result is not None
                        and not isinstance(result, int)
                        and len(result) == len(expected)
                        and list(result) != expected
                    ):
                        result = list(result)
                        for retry_idx, delay_s in enumerate((0.02, 0.05, 0.10), start=1):
                            retry_indices = [
                                i for i, (r, e) in enumerate(zip(result, expected))
                                if r == -600 and r != e
                            ]
                            if not retry_indices:
                                break
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            if wave_deadline is not None and time.monotonic() + delay_s >= wave_deadline:
                                break
                            time.sleep(delay_s)
                            sub_res = self.storage.store.batch_get_into_multi_buffer_ranges(
                                [keys[i] for i in retry_indices],
                                [ptrs[i] for i in retry_indices],
                                [sizes[i] for i in retry_indices],
                                [offsets[i] for i in retry_indices],
                            )
                            if sub_res is None or isinstance(sub_res, int) or len(sub_res) != len(retry_indices):
                                break
                            for i, val in zip(retry_indices, sub_res):
                                result[i] = val
                            if result == expected:
                                logger.warning(
                                    "Mooncake range get recovered %d/%d -600 keys on retry %d (pool=%s, layer=%d)",
                                    len(retry_indices), len(expected), retry_idx, name, layer,
                                )
                                break
                    call_elapsed = time.monotonic() - call_t0
                    if (
                        result is None
                        or isinstance(result, int)
                        or list(result) != expected
                    ):
                        raise RuntimeError(
                            f"Mooncake range get failed for pool={name}, "
                            f"layer={layer}: transferred={result}, "
                            f"expected={expected}"
                        )
                    if (
                        max_call_s > 0
                        and call_elapsed >= max_call_s
                        and layer + 1 < self.num_layers
                    ):
                        raise TimeoutError(
                            f"Mooncake slow-replica circuit breaker tripped for pool={name}, "
                            f"layer={layer}/{self.num_layers}: call took {call_elapsed:.2f}s >= {max_call_s:.2f}s"
                        )
                self.layer_done_counter.complete(counter_index, layer)
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            for keys in started:
                try:
                    self.storage.store.batch_get_session_end(keys)
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load session cleanup failed")

    def offload(self, transfers: list[PoolTransfer]) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self.freeze_gc_once()
        if not self.offload_owner:
            self.offload_results.put(True)
            return True
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        tokens = len(kv.keys) * self.page_size
        ready_event = device_module.Event()
        ready_event.record()
        self.offload_queue.put((expanded, tokens, ready_event))
        return True

    def offload_thread_func(self) -> None:
        consecutive_slow_fails = 0
        breaker_until = 0.0
        skipped_in_cooldown = 0
        while True:
            task = self.offload_queue.get()
            try:
                if task is None:
                    return
                expanded, tokens, ready_event = task
                slow_call_s = float(
                    os.environ.get("ELASTIC_L3_OFFLOAD_SLOW_CALL_S", "15.0")
                )
                max_fails = max(
                    1,
                    int(os.environ.get("ELASTIC_L3_OFFLOAD_CONSECUTIVE_FAILS", "2")),
                )
                cooldown_s = float(
                    os.environ.get("ELASTIC_L3_OFFLOAD_COOLDOWN_S", "120.0")
                )
                now = time.monotonic()
                if cooldown_s > 0 and now < breaker_until:
                    skipped_in_cooldown += 1
                    self.offload_results.put(False)
                    continue
                ready_event.synchronize()
                t0 = time.monotonic()
                results = self.storage.batch_set_v2(expanded)
                elapsed = time.monotonic() - t0
                success = all(all(pool_results) for pool_results in results.values())
                if success:
                    if consecutive_slow_fails > 0 or skipped_in_cooldown > 0:
                        logger.info(
                            "Mooncake offload circuit breaker recovered after %d skipped tasks",
                            skipped_in_cooldown,
                        )
                    consecutive_slow_fails = 0
                    skipped_in_cooldown = 0
                    self.stats["offload"] += 1
                    if self.stats["offload"] == 1:
                        logger.info("Mooncake direct linker offload: tokens=%d", tokens)
                elif cooldown_s > 0 and elapsed >= slow_call_s:
                    consecutive_slow_fails += 1
                    if consecutive_slow_fails >= max_fails:
                        breaker_until = time.monotonic() + cooldown_s
                        logger.warning(
                            "Mooncake offload circuit breaker tripped: %d consecutive slow failures "
                            "(last=%.2fs >= %.2fs); fast-failing offloads for %.1fs to prevent HBM pin deadlock",
                            consecutive_slow_fails,
                            elapsed,
                            slow_call_s,
                            cooldown_s,
                        )
                self.offload_results.put(success)
            except BaseException:
                logger.exception("Mooncake offload failed")
                self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def reset(self) -> None:
        self.pending_loads.clear()
        self.load_queue.join()
        self.offload_queue.join()
        for event, _ in self.broadcast_events:
            event.synchronize()
        self.broadcast_events.clear()
        self.broadcast_loads.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        while True:
            try:
                self.completed_loads.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        self.load_queue.put(None)
        self.offload_queue.put(None)
        self.load_thread.join()
        self.offload_thread.join()
        logger.info("Mooncake direct linker stats: %s", self.stats)
        self.storage.close()
        if self.mla_broadcaster is not None:
            self.mla_broadcaster.destroy()

