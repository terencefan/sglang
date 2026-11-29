import hashlib
import json
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.experimental_even_tail_manager import EvenTailShadowManager
from sglang.srt.mem_cache.experimental_tail_bundle import encode_bundle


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
    assert cursors == {"swa": 866}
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
