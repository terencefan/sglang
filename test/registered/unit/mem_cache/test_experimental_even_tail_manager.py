import hashlib
import json
from array import array
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.experimental_even_tail_manager import EvenTailShadowManager
from sglang.srt.mem_cache.experimental_tail_bundle import encode_bundle
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class Store:
    def __init__(self):
        self.data = {}
        self.calls = []

    def put(self, key, value):
        self.calls.append("put")
        self.data[key] = value
        return 0

    def get(self, key):
        self.calls.append("get")
        return self.data.get(key)

    def batch_is_exist(self, keys):
        self.calls.append("exists")
        return [int(k in self.data) for k in keys]


def manager(role):
    m = EvenTailShadowManager.__new__(EvenTailShadowManager)
    m.role = role
    m.model_hash = "a" * 64
    m.adapter = SimpleNamespace(layout_hash="b" * 64)
    m.required = frozenset({"kv", "tail_context"})
    m.store = Store()
    m.linker = SimpleNamespace(offload_owner=True, forward_stream=None)
    m.reductions = []
    m.cache = SimpleNamespace(
        _all_reduce_attn_groups=lambda value, op: m.reductions.append(value.clone())
    )
    return m


def request():
    return SimpleNamespace(
        rid="synthetic-canary",
        cache_salt="even-tail-canary-unit",
        extra_key=None,
        origin_input_ids=list(range(811)),
        full_untruncated_fill_ids=list(range(1004)),
        prefix_len=768,
        cached_tokens=768,
        finished=lambda: True,
        owned_kv_len=lambda: 995,
    )


def test_cold_and_ordinary_requests_have_no_additional_rpc():
    m = manager("prefill")
    req = request()
    m.observe_match(req, SimpleNamespace(device_prefix_len=0, host_hit_length=0), 1003)
    req.cache_salt = "ordinary"
    m.observe_match(
        req, SimpleNamespace(device_prefix_len=768, host_hit_length=0), 1003
    )
    assert m.store.calls == [] and m.reductions == []


def test_shadow_complete_hit_does_not_credit_or_advance_prefix(caplog):
    m = manager("prefill")
    req = request()
    identity = m._identity(
        req,
        994,
        hashlib.sha256(
            array("q", req.full_untruncated_fill_ids[:994]).tobytes()
        ).hexdigest(),
    )
    payload = {
        "kv": b"synthetic target bytes",
        "tail_context": json.dumps(
            {
                "source_prompt_tokens": 811,
                "source_owned_computed_frontier": 995,
                "frontier_alignment": 2,
                "target_only": True,
            }
        ).encode(),
    }
    m.store.data[identity.storage_key()] = encode_bundle(
        identity, payload, required=m.required
    )
    with caplog.at_level("INFO"):
        m.observe_match(
            req, SimpleNamespace(device_prefix_len=768, host_hit_length=0), 1003
        )
    assert m.store.calls == ["exists", "get"]
    assert req.prefix_len == 768 and req.cached_tokens == 768
    record = json.loads(
        [r.message for r in caplog.records if r.message.startswith("EvenTailShadow ")][
            -1
        ].split(" ", 1)[1]
    )
    assert (
        record["hit"]
        and record["potential_decode_tokens"] == 183
        and record["credited_tokens"] == 0
    )
    assert len(m.reductions) == 2


def test_failed_rpc_still_intersects_empty_mask():
    m = manager("prefill")
    req = request()

    def fail(keys):
        raise OSError("unavailable")

    m.store.batch_is_exist = fail
    m.observe_match(
        req, SimpleNamespace(device_prefix_len=768, host_hit_length=0), 1003
    )
    assert len(m.reductions) == 1 and not bool(m.reductions[0].any())


def test_capture_uses_owned_computed_frontier_and_only_writer():
    m = manager("decode")
    req = request()
    seen = []

    def capture(indices, frontier):
        seen.append(frontier)
        return SimpleNamespace(
            frontier=frontier, anchor=768, components={"kv": b"synthetic target bytes"}
        )

    m.adapter.capture = capture
    m.capture_on_finish(req, req.full_untruncated_fill_ids, torch.arange(999), 999)
    assert seen == [994] and m.store.calls == ["put"]
    m.linker.offload_owner = False
    m.capture_on_finish(req, req.full_untruncated_fill_ids, torch.arange(999), 999)
    assert seen == [994]


def restore_fixture(*, fail_restore=False, fail_rank=False):
    from sglang.srt.mem_cache.experimental_even_tail import EvenTailPayload
    from sglang.srt.mem_cache.experimental_even_tail_manager import EvenTailCandidate
    from sglang.srt.mem_cache.unified_cache.components import ComponentType

    m = manager("prefill")
    m.mode = "canary_restore"
    m.pending = {}
    req = request()
    req.last_node = 0
    req.host_hit_length = 0
    cursors = {}
    req.kv = SimpleNamespace(
        get_evicted_seqlen=lambda name: cursors.get(name, 0),
        set_evicted_seqlen=lambda name, value: cursors.update({name: value}),
    )
    events = []
    storage = SimpleNamespace(
        bind_window=lambda sub, full, win: events.append(("bind", len(full), len(win)))
    )

    def full_transfer(*args):
        return SimpleNamespace(device_indices=torch.arange(1024, 1280))

    def win_transfer(*args):
        return SimpleNamespace(device_indices=torch.arange(2048, 2304))

    full = SimpleNamespace(
        build_external_linker_transfer=full_transfer,
        update_external_linker_load=lambda *args: events.append("free_full"),
    )
    window = SimpleNamespace(
        pool_name=__import__(
            "sglang.srt.mem_cache.hicache_storage", fromlist=["PoolName"]
        ).PoolName.SWA,
        window_sub_pool="swa",
        build_external_linker_transfer=win_transfer,
        storage_and_sub_pool=lambda: (storage, "swa"),
        update_external_linker_load=lambda *args: events.append("free_swa"),
    )

    def reduce(value, op):
        if fail_rank:
            value.zero_()

    m.cache = SimpleNamespace(
        page_size=256,
        components={ComponentType.FULL: full, "window": window},
        window_slots=lambda: ["window"],
        path_device_indices=lambda node: torch.arange(768),
        _all_reduce_attn_groups=reduce,
    )

    def restore(payload, joined):
        events.append(("restore", len(joined)))
        if fail_restore:
            raise ValueError("missing bytes")
        return None

    m.adapter.restore_private = restore
    ident = m._identity(req, 994, "d" * 64)
    m.pending[req.rid] = EvenTailCandidate(
        ident, EvenTailPayload(994, 768, {"kv": b"data"}), {}
    )
    return m, req, events, cursors


def test_private_restore_commits_only_after_all_ranks_succeed():
    m, req, events, cursors = restore_fixture()
    tail = m.restore_append(req)
    assert len(tail) == 226 and req.prefix_len == 768
    assert req.host_hit_length == 226 and req.host_hit_is_storage
    assert cursors == {}
    assert events == [("bind", 256, 256), ("restore", 994)]
    assert req.rid not in m.pending


def test_failed_local_or_peer_restore_returns_only_new_pages():
    for failure in ("local", "peer"):
        m, req, events, cursors = restore_fixture(
            fail_restore=failure == "local", fail_rank=failure == "peer"
        )
        assert m.restore_append(req) is None
        assert req.prefix_len == 768 and req.host_hit_length == 0 and cursors == {}
        assert events[-2:] == ["free_swa", "free_full"]


@pytest.mark.parametrize("frontier", [896, 994, 996, 1022])
def test_tail_restore_checkpoint_cross_page_release_and_reuse_cpu(frontier):
    """Exercise the real tree/SWA allocator contract that the online run hit."""
    from unittest.mock import patch

    from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.experimental_even_tail import EvenTailPayload
    from sglang.srt.mem_cache.experimental_even_tail_manager import EvenTailCandidate
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from sglang.test.kits.unified_radix_cache.config import CacheConfig
    from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
    from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

    first_end = min(frontier + 16, 1024)
    cfg = CacheConfig(
        page_size=256,
        components=(ComponentType.FULL, ComponentType.SWA),
        sliding_window_size=128,
        kv_size=4096,
        max_context_len=2048,
        num_layers=2,
        full_attention_layer_ids=(0,),
        head_num=1,
        head_dim=8,
    )
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"
    ):
        cache, alloc, pool = build_fixture(cfg, tree_core_backend="python")
    helper = UnifiedRadixCacheFixtures()
    helper.cfg = cfg
    initial = (
        alloc.full_attn_allocator.available_size(),
        alloc.swa_attn_allocator.available_size(),
    )
    req = helper._make_req(pool)
    req.last_node = cache.root_node_handle()
    req.prefix_len = 0
    req.host_hit_length = 0
    req.extra_key = None
    req.cache_salt = "even-tail-canary-checkpoint"
    req.origin_input_ids = array("q", range(first_end))
    req.full_untruncated_fill_ids = array("q", range(first_end))
    req.extend_end = first_end
    req.lock = cache.lock(req.last_node)
    existing = helper._alloc(alloc, 768)
    # As the aligned external load does: only its trailing SWA page is live.
    alloc.free_swa_segment(existing[:512], start_pos=0)
    req.kv.set_evicted_seqlen("swa", 512)
    m = manager("prefill")
    m.cache = cache
    m.cache._all_reduce_attn_groups = lambda value, op: None
    m.mode = "canary_restore"
    payload = EvenTailPayload(frontier, 768, {"kv": b"synthetic bytes"})
    m.pending = {req.rid: EvenTailCandidate(None, payload, {})}
    m.adapter.restore_private = lambda payload, joined: None
    restored = m.restore_append(req, existing)
    assert len(restored) == frontier
    assert req.kv.get_evicted_seqlen("swa") == 512
    req.prefix_len = frontier
    # The next 16 forward destinations share the already-owned private page.
    indices = torch.cat(
        [
            restored,
            torch.arange(
                int(restored[-1]) + 1, int(restored[-1]) + 1 + first_end - frontier
            ),
        ]
    )
    pool.write((req.kv.req_pool_idx, slice(0, first_end)), indices)
    req.kv.kv_committed_len = req.kv.kv_allocated_len = first_end
    cache.checkpoint(req, up_to=first_end)  # Previously failed with window_start=868.
    assert req.kv.cache_protected_len == first_end // 256 * 256
    cache.sanity_check()

    # Finish that physical page, then cross it with 16 newly computed tokens.
    remaining = torch.arange(
        int(indices[-1]) + 1, int(indices[-1]) + 1 + 1024 - first_end
    )
    new_page = helper._alloc(alloc, 16)
    pool.write(
        (req.kv.req_pool_idx, slice(first_end, 1040)), torch.cat([remaining, new_page])
    )
    req.origin_input_ids = array("q", range(1040))
    req.full_untruncated_fill_ids = array("q", range(1040))
    req.extend_end = 1040
    req.kv.kv_committed_len = req.kv.kv_allocated_len = 1040
    cache.checkpoint(req, up_to=1040)
    assert req.kv.cache_protected_len == 1024
    cache.sanity_check()
    release_kv_cache(req, cache, checkpoint=False)
    matched = cache.match_prefix(
        MatchPrefixParams(
            key=RadixKey(array("q", range(1040)), cache_salt=req.cache_salt)
        )
    )
    assert matched.device_prefix_len == 1024
    cache.evict(EvictParams(num_tokens=4096))
    cache.sanity_check()
    assert (
        alloc.full_attn_allocator.available_size(),
        alloc.swa_attn_allocator.available_size(),
    ) == initial


@pytest.mark.parametrize("bad_floor", [513, 1024])
def test_invalid_baseline_window_declines_before_allocation(bad_floor):
    m, req, events, cursors = restore_fixture()
    cursors["swa"] = bad_floor
    assert m.restore_append(req) is None
    assert events == [] and cursors == {"swa": bad_floor}
    assert req.prefix_len == 768 and req.host_hit_length == 0


@pytest.mark.parametrize("tail", range(128, 255, 2))
def test_first_publishable_page_only_reads_restored_or_forward_rows(tail):
    # A partial tail never creates a radix endpoint inside its physical page.
    # Every subsequently publishable endpoint's SWA window must be covered.
    anchor, window, page = 768, 128, 256
    frontier = anchor + tail
    restored = set(range(frontier - window, frontier))
    for endpoint in (anchor + page, anchor + 2 * page, anchor + 3 * page):
        computed = set(range(frontier, endpoint))
        needed = set(range(endpoint - window, endpoint))
        assert needed <= restored | computed


@pytest.mark.parametrize("salt", [None, "", "ordinary-tenant-salt"])
def test_production_mode_accepts_text_without_changing_namespace(salt):
    m = manager("prefill")
    req = request()
    req.cache_salt = salt
    m.mode = "production_restore"
    assert m.accepts(req)
    identity = m._identity(req, 994, "d" * 64)
    identity.validate()
    from sglang.srt.mem_cache.experimental_tail_bundle import decode_bundle

    blob = encode_bundle(identity, {"kv": b"native text bytes"}, required={"kv"})
    assert decode_bundle(blob, identity, required={"kv"})["kv"] == b"native text bytes"
    m.mode = "canary_restore"
    assert not m.accepts(req)
    assert m._identity(req, 994, "d" * 64) == identity


def test_production_cold_request_and_short_decode_tail_do_not_touch_storage():
    req = request()
    req.cache_salt = None
    m = manager("prefill")
    m.mode = "production_restore"
    m.observe_match(req, SimpleNamespace(device_prefix_len=0, host_hit_length=0), 1003)
    m.capture_on_finish(req, req.full_untruncated_fill_ids, torch.arange(999), 999)
    assert m.store.calls == [] and m.reductions == []
    m.role = "decode"
    req.origin_input_ids = list(range(740))
    req.owned_kv_len = lambda: 880
    m.capture_on_finish(req, req.full_untruncated_fill_ids, torch.arange(999), 880)
    assert m.store.calls == []


@pytest.mark.parametrize(
    "field",
    ["multimodal_inputs", "input_embeds", "positional_embed_overrides", "session"],
)
def test_production_unsupported_requests_keep_baseline(field):
    m = manager("prefill")
    m.mode = "production_restore"
    req = request()
    req.cache_salt = None
    setattr(req, field, object())
    assert not m.accepts(req)


def test_production_restore_with_no_salt_preserves_baseline_page_cursor():
    m, req, events, cursors = restore_fixture()
    m.mode = "production_restore"
    req.cache_salt = None
    assert len(m.restore_append(req)) == 226
    assert req._even_tail_restored_frontier == 994
    assert cursors == {}


def test_production_unsalted_capture_writes_a_valid_self_contained_bundle():
    from sglang.srt.mem_cache.experimental_tail_bundle import decode_bundle

    m = manager("decode")
    m.mode = "production_restore"
    req = request()
    req.cache_salt = None
    m.adapter.capture = lambda indices, frontier: SimpleNamespace(
        frontier=frontier, anchor=768, components={"kv": b"ordinary request bytes"}
    )
    m.capture_on_finish(req, req.full_untruncated_fill_ids, torch.arange(999), 999)
    assert m.store.calls == ["put"] and len(m.store.data) == 1
    ident = m._identity(
        req,
        994,
        hashlib.sha256(
            array("q", req.full_untruncated_fill_ids[:994]).tobytes()
        ).hexdigest(),
    )
    assert (
        decode_bundle(m.store.data[ident.storage_key()], ident, required=m.required)[
            "kv"
        ]
        == b"ordinary request bytes"
    )


if __name__ == "__main__":
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
