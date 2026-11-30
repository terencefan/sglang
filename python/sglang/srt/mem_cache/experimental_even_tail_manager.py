"""Even-tail KV capture/restore with explicit canary and production opt-in modes.

Ordinary text-only traffic is enabled only with production_restore. Existing
aligned cache ownership is preserved; unsupported requests keep baseline behavior.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import time
from array import array
from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.experimental_even_tail import (
    DeepseekV41EvenTailAdapter,
    EvenTailPayload,
)
from sglang.srt.mem_cache.experimental_tail_bundle import (
    TailIdentity,
    decode_bundle,
    encode_bundle,
)
from sglang.srt.mem_cache.utils import storage_namespace_seed
from sglang.srt.runtime_context import get_disagg, get_model

logger = logging.getLogger(__name__)
CANARY_PREFIX = "even-tail-canary-"


@dataclass(frozen=True)
class EvenTailCandidate:
    identity: TailIdentity
    payload: EvenTailPayload
    context: dict


class EvenTailShadowManager:
    def __init__(self, cache, linker, *, mode="canary_shadow"):
        self.mode = mode
        self.pending = {}
        if getattr(linker, "load_mode", None) != "layer_wise":
            raise ValueError("even-tail canaries require existing layer-wise loading")
        if not linker.pool_group.rank_replicated:
            raise ValueError("first even-tail shadow requires replicated target KV")
        self.cache = cache
        self.linker = linker
        self.adapter = DeepseekV41EvenTailAdapter(
            cache.token_to_kv_pool_allocator.get_kvcache()
        )
        self.store = linker.storage.store
        self.role = get_disagg().disaggregation_mode
        self.model_hash = hashlib.sha256(
            ("even-target-v1:" + get_model().model_path).encode()
        ).hexdigest()
        self.required = self.adapter.required | {"tail_context"}

    def accepts(self, req):
        salt = getattr(req, "cache_salt", None)
        if any(
            getattr(req, name, None) is not None
            for name in (
                "multimodal_inputs",
                "input_embeds",
                "positional_embed_overrides",
                "session",
            )
        ):
            return False
        return getattr(self, "mode", "canary_shadow") == "production_restore" or (
            isinstance(salt, str) and salt.startswith(CANARY_PREFIX)
        )

    def _identity(self, req, frontier, prefix_hash):
        namespace = storage_namespace_seed(req.extra_key, req.cache_salt)
        if namespace is None:
            # Native aligned storage uses None for the unnamespaced chain;
            # standalone tail bundles require a SHA256 field. This sentinel
            # identifies only that chain and does not alter native page keys.
            namespace = hashlib.sha256(b"sglang-even-tail-unnamespaced-v1").hexdigest()
        return TailIdentity(
            self.model_hash, self.adapter.layout_hash, namespace, prefix_hash, frontier
        )

    def capture_on_finish(self, req, token_ids, full_indices, computed_frontier):
        if self.accepts(req) and self.role == "prefill":
            if (
                getattr(self, "mode", "canary_shadow") == "production_restore"
                and not getattr(req, "_even_tail_restored_frontier", None)
                and not (getattr(req, "cache_salt", None) or "").startswith(
                    CANARY_PREFIX
                )
            ):
                return
            batch = getattr(req, "extend_batch_idx", -1)
            if getattr(req, "_even_tail_logged_batch", None) != batch:
                req._even_tail_logged_batch = batch
                logger.info(
                    "EvenTailForward %s",
                    json.dumps(
                        {
                            "rid": req.rid,
                            "extend_batch_idx": batch,
                            "prefix_tokens": req.prefix_len,
                            "input_tokens": getattr(req, "extend_len", None),
                            "cached_tokens": getattr(req, "cached_tokens", None),
                            "cached_storage_tokens": getattr(
                                req, "cached_tokens_storage", None
                            ),
                        }
                    ),
                )
            return
        if (
            not self.accepts(req)
            or self.role != "decode"
            or not req.finished()
            or not self.linker.offload_owner
        ):
            return
        computed_frontier = min(computed_frontier, req.owned_kv_len(), len(token_ids))
        frontier = computed_frontier // 2 * 2
        if (
            frontier <= len(req.origin_input_ids)
            or frontier % 256 == 0
            or frontier <= 256
        ):
            return
        if (
            getattr(self, "mode", "canary_shadow") == "production_restore"
            and frontier % 256 < 128
        ):
            # This first slice cannot consume a shorter tail. Avoid staging
            # and uploading bytes that no production request can restore.
            return
        start = time.perf_counter()
        try:
            # Source must not be retired until staging is complete. Honor the
            # forward stream rather than assuming the scheduler's stream owns it.
            stream = getattr(self.linker, "forward_stream", None)
            if stream is not None:
                torch.cuda.current_stream(full_indices.device).wait_stream(stream)
            payload = self.adapter.capture(full_indices, frontier=frontier)
            prefix_hash = hashlib.sha256(
                array("q", token_ids[:frontier]).tobytes()
            ).hexdigest()
            identity = self._identity(req, frontier, prefix_hash)
            context = {
                "source_prompt_tokens": len(req.origin_input_ids),
                "source_owned_computed_frontier": computed_frontier,
                "frontier_alignment": 2,
                "target_only": True,
            }
            components = {
                **payload.components,
                "tail_context": json.dumps(context, sort_keys=True).encode(),
            }
            blob = encode_bundle(identity, components, required=self.required)
            staged = time.perf_counter()
            ok = self.store.put(identity.storage_key(), blob) == 0
            logger.info(
                "EvenTailShadow %s",
                json.dumps(
                    {
                        "event": "capture",
                        "rid": req.rid,
                        "frontier": frontier,
                        "anchor": payload.anchor,
                        "components": len(components),
                        "bytes": len(blob),
                        "stage_ms": (staged - start) * 1e3,
                        "put_ms": (time.perf_counter() - staged) * 1e3,
                        "success": ok,
                    }
                ),
            )
        except Exception:
            logger.warning(
                "EvenTailShadow capture failed; existing cache unchanged", exc_info=True
            )

    def observe_match(self, req, result, max_prefix_len):
        if not self.accepts(req) or self.role != "prefill":
            return
        anchor = result.device_prefix_len + result.host_hit_length
        # A fully cold match does zero extra L3 RPCs. Existing hit readiness must
        # still be confirmed before any future adapter may credit a tail hit.
        if anchor <= 0 or anchor % 256 or max_prefix_len <= anchor:
            return
        tokens = req.full_untruncated_fill_ids
        cap = min(max_prefix_len, len(tokens) - 1, anchor + 254)
        if cap < anchor + 2:
            return
        start = time.perf_counter()
        digest = hashlib.sha256(array("q", tokens[:anchor]).tobytes())
        identities = []
        for pos in range(anchor, cap):
            digest.update(struct.pack("<q", tokens[pos]))
            if (pos + 1) % 2 == 0:
                identities.append(
                    self._identity(req, pos + 1, digest.copy().hexdigest())
                )
        try:
            try:
                exists = self.store.batch_is_exist(
                    [x.storage_key() for x in identities]
                )
            except Exception:
                exists = []
                logger.warning(
                    "EvenTailShadow local lookup unavailable; intersecting an empty hit set"
                )
            # All ranks use a fixed-size mask, and rank intersection precedes get.
            mask = torch.zeros(128, dtype=torch.int)
            for ident, hit in zip(identities, exists):
                if hit == 1:
                    mask[(ident.frontier - anchor) // 2] = 1
            self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
            common = mask.nonzero()
            if common.numel() == 0:
                logger.info(
                    "EvenTailShadow %s",
                    json.dumps(
                        {
                            "event": "lookup",
                            "rid": req.rid,
                            "anchor": anchor,
                            "hit": False,
                            "lookup_ms": (time.perf_counter() - start) * 1e3,
                        }
                    ),
                )
                return
            frontier = anchor + int(common[-1].item()) * 2
            identity = next(i for i in identities if i.frontier == frontier)
            valid = False
            try:
                components = decode_bundle(
                    self.store.get(identity.storage_key()),
                    identity,
                    required=self.required,
                )
                context = json.loads(components["tail_context"])
                valid = (
                    context["source_owned_computed_frontier"] >= frontier
                    and context["frontier_alignment"] == 2
                    and context["target_only"] is True
                )
            except Exception:
                components = None
                context = {}
            landed = torch.tensor([int(valid)], dtype=torch.int)
            self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
            ok = bool(landed.item())
            saved = (
                max(
                    0,
                    frontier
                    - max(anchor, context.get("source_prompt_tokens", frontier)),
                )
                if ok
                else 0
            )
            logger.info(
                "EvenTailShadow %s",
                json.dumps(
                    {
                        "event": "lookup",
                        "rid": req.rid,
                        "anchor": anchor,
                        "frontier": frontier,
                        "hit": ok,
                        "potential_tail_tokens": frontier - anchor if ok else 0,
                        "potential_decode_tokens": saved,
                        "bytes": sum(map(len, components.values())) if ok else 0,
                        "lookup_ms": (time.perf_counter() - start) * 1e3,
                        "credited_tokens": 0,
                    }
                ),
            )
            if ok:
                return EvenTailCandidate(
                    identity,
                    EvenTailPayload(
                        frontier,
                        anchor,
                        {k: v for k, v in components.items() if k != "tail_context"},
                    ),
                    context,
                )
        except Exception:
            # A probe never changes prefix counters or publishes radix hits.
            logger.warning(
                "EvenTailShadow lookup failed; existing cache unchanged", exc_info=True
            )

    def restore_append(self, req, existing_indices=None):
        """Canary only: append a private partial page after an existing warm hit.

        First serving slice requires tail >= SWA window, so no shared anchor SWA
        rows are touched. A failed transaction frees only its new private pages.
        """
        candidate = self.pending.pop(req.rid, None)
        if candidate is None or self.mode not in {
            "canary_restore",
            "production_restore",
        }:
            return None
        payload = candidate.payload
        count = payload.frontier - payload.anchor
        if count < 128 or count > 254:
            return None
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.unified_cache.components import (
            ComponentType,
            ExternalLinkerLoadPhase,
            LinkerTransferPhase,
        )

        full_comp = self.cache.components[ComponentType.FULL]
        windows = [self.cache.components[c] for c in self.cache.window_slots()]
        if len(windows) != 1 or windows[0].pool_name != PoolName.SWA:
            raise ValueError(
                "first tail restore requires one native target SWA component"
            )
        window = windows[0]
        # The restored 128-token live window is wholly inside this private
        # page (the first slice requires count >= 128). Tree checkpoints and
        # window reclamation operate on physical pages, not the logical first
        # live token. In particular F=996 has live_start=868 but page_floor=768.
        # An insertion ending at 768 publishes no SWA for the private tail;
        # the first possible endpoint at 1024 only needs [896, 1024), covered
        # by restored rows followed by the new forward. Never round *up* and
        # reclaim the page that still contains live restored rows.
        page = self.cache.page_size
        window_floor = (payload.frontier - 128) // page * page
        previous_floor = req.kv.get_evicted_seqlen(window.window_sub_pool)
        if (
            page != 256
            or payload.anchor != window_floor
            or previous_floor % page
            or previous_floor > payload.anchor
        ):
            return None
        full = win = None
        ready = None
        success = False
        start = time.perf_counter()
        try:
            full = full_comp.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, ["__even_tail_private__"]
            )
            if full is not None:
                win = window.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, ["__even_tail_private__"]
                )
            if full is not None and win is not None:
                prefix = self.cache.path_device_indices(req.last_node)[: req.prefix_len]
                pieces = [prefix]
                if existing_indices is not None:
                    pieces.append(existing_indices)
                if sum(len(x) for x in pieces) != payload.anchor:
                    raise ValueError("warm anchor moved before tail restore")
                pieces.append(full.device_indices[:count])
                joined = torch.cat(pieces)
                storage, sub_pool = window.storage_and_sub_pool()
                # All these full/SWA indices were just allocated privately. Do
                # not call PREPARE yet: it changes request eviction metadata.
                storage.bind_window(sub_pool, full.device_indices, win.device_indices)
                ready = self.adapter.restore_private(payload, joined)
                if ready is not None:
                    ready.synchronize()
                success = True
        except Exception:
            logger.warning(
                "EvenTail canary restore declined; retaining aligned baseline",
                exc_info=True,
            )
        finally:
            # A copy may already have started when a later component fails. No
            # page returns to its allocator until every local writer quiesces.
            if not success and full is not None and full.device_indices.is_cuda:
                torch.cuda.synchronize(full.device_indices.device)
        landed = torch.tensor([int(success)], dtype=torch.int)
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        if not bool(landed.item()):
            if win is not None:
                window.update_external_linker_load(
                    ExternalLinkerLoadPhase.ABORT, req, full, win, payload.frontier
                )
            if full is not None:
                full_comp.update_external_linker_load(
                    ExternalLinkerLoadPhase.ABORT, req, full, full, payload.frontier
                )
            return None
        # Keep the aligned baseline's eviction cursor. Its old SWA page is
        # still owned by the baseline load/tree, and normal checkpoint/release
        # must retire it. Advancing the cursor here would skip that ownership
        # accounting (and F-128 is not even page-aligned). The private tail has
        # no radix endpoint until the next full-page boundary, whose complete
        # read window is covered by restored rows plus the subsequent forward.
        appended = full.device_indices[:count]
        indices = (
            torch.cat([existing_indices, appended])
            if existing_indices is not None
            else appended
        )
        req._even_tail_restored_frontier = payload.frontier
        req.host_hit_is_storage = True
        req.host_hit_length = max(req.host_hit_length, len(indices))
        logger.info(
            "EvenTailRestore %s",
            json.dumps(
                {
                    "rid": req.rid,
                    "anchor": payload.anchor,
                    "frontier": payload.frontier,
                    "loaded_tail_tokens": count,
                    "restore_ms": (time.perf_counter() - start) * 1e3,
                    "private": True,
                }
            ),
        )
        return indices
