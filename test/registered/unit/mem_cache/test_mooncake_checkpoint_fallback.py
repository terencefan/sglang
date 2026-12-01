"""Regression coverage for the measured short-generation checkpoint losses."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def transfers(pages=5, legacy=3):
    return [
        PoolTransfer(
            name=PoolName.KV,
            keys=[str(i) for i in range(pages)],
            legacy_lookup_max_pages=legacy,
        ),
        PoolTransfer(name=PoolName.SWA, keys=["window"]),
    ]


def backend(*results):
    b = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
    b.storage = SimpleNamespace(
        pool_suffixes={PoolName.SWA: "tp0"},
        mla_suffix="cp0",
        batch_exists_v2=MagicMock(side_effect=results),
    )
    b.offload_pools = {PoolName.KV, PoolName.SWA}
    b.pool_group = SimpleNamespace(resolve_transfers=lambda t, **kw: t)
    b.pending_loads = {}
    b.stats = {"lookup": 0}
    with patch(
        "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.get_disagg",
        return_value=SimpleNamespace(disaggregation_mode="prefill"),
    ):
        b.configure_decode_complete_windows({PoolName.SWA})
    return b


def test_cold_one_probe_and_logical_kv_is_not_a_physical_hit():
    b = backend(PoolTransferResult(0, {PoolName.KV: 5}, [], False))
    assert b.lookup("cold", transfers()) == []
    assert b.storage.batch_exists_v2.call_count == 1
    assert b.lookup_window_namespaces == {}
    assert PoolName.SWA in b.offload_pools
    assert b.storage.pool_suffixes[PoolName.SWA] == "tp0"


def test_legacy_checkpoint_restores_only_within_the_old_replay_bound():
    b = backend(PoolTransferResult(0, {}, [], True), PoolTransferResult(5, {}, [3, 5]))
    assert b.lookup("warm", transfers()) == [3]
    assert b.storage.batch_exists_v2.call_args.args[0] == ["0", "1", "2"]
    assert b.load("warm", transfers(pages=3))
    assert b.pending_loads["warm"][1].storage_suffix_override == "tp0"


def test_rank_intersection_can_choose_a_legacy_boundary_below_certified_maximum():
    b = backend(PoolTransferResult(5, {}, [5], True), PoolTransferResult(3, {}, [3]))
    assert b.lookup("warm", transfers()) == [3, 5]
    assert b.load("warm", transfers(pages=3))
    assert b.pending_loads["warm"][1].storage_suffix_override == "tp0"
    assert "warm" not in b.lookup_window_namespaces


def test_two_queued_requests_keep_independent_window_namespaces():
    b = backend(
        PoolTransferResult(5, {}, [5], True),
        PoolTransferResult(3, {}, [3]),
        PoolTransferResult(0, {}, [], True),
        PoolTransferResult(3, {}, [3]),
    )
    assert b.lookup("certified", transfers()) == [3, 5]
    assert b.load("certified", transfers(pages=5))
    assert b.lookup("legacy", transfers()) == [3]
    assert b.load("legacy", transfers(pages=3))
    assert (
        b.pending_loads["certified"][1].storage_suffix_override
        == "tp0_decode_complete_window_v1"
    )
    assert b.pending_loads["legacy"][1].storage_suffix_override == "tp0"
    assert b.storage.pool_suffixes[PoolName.SWA] == "tp0"


def test_unproven_load_and_cancelled_lookup_fail_closed():
    b = backend(PoolTransferResult(5, {}, [5], False))
    assert b.lookup("warm", transfers()) == [5]
    b.cancel_queued_load("warm")
    assert b.lookup_window_namespaces == {}
    assert b.load("warm", transfers()) is False


def test_physical_hint_scans_actual_results_even_after_first_pool_miss():
    s = MooncakeStore.__new__(MooncakeStore)
    s.mem_pool_host = SimpleNamespace(kv_buffer=None)
    s._get_hybrid_page_component_keys = lambda keys, t: (
        [str(t.name) + k for k in keys],
        1,
    )
    s._tag_keys = lambda keys: keys
    s._request_context_from_extra_info = lambda e: {}
    s.request_context = lambda **kw: nullcontext()
    s._batch_exist = MagicMock(return_value=[0, 1])
    result = s.batch_exists_v2(
        ["hash"],
        [PoolTransfer(name=PoolName.SWA), PoolTransfer(name=PoolName.DRAFT)],
        report_physical_hits=True,
    )
    assert result.restorable_prefix_pages == [] and result.physical_object_hit is True
    assert s._batch_exist.call_count == 1
    result = s.batch_exists_v2(["hash"], [], report_physical_hits=True)
    assert result.kv_hit_pages == 1 and result.physical_object_hit is False


def test_abandoned_lookup_is_released_before_a_load_is_queued():
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    b = backend(PoolTransferResult(5, {}, [5], False))
    assert b.lookup("abandoned", transfers()) == [5]
    wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
    wrapper.hit_markers = {"abandoned": object()}
    wrapper.restore_bounded_replay_checkpoint = True
    wrapper.cache_linker = b
    wrapper._cancel_prefetch = MagicMock()
    wrapper.inflight_load_rids = set()
    wrapper.release_request(SimpleNamespace(rid="abandoned"))
    assert b.lookup_window_namespaces == {} and wrapper.hit_markers == {}


def test_window_only_configuration_rejects_an_ambiguous_cold_hint():
    import pytest
    import torch

    b = backend()
    b.pools = {
        PoolName.KV: SimpleNamespace(get_hybrid_pool_buffer=lambda: []),
        PoolName.SWA: SimpleNamespace(get_hybrid_pool_buffer=lambda: [torch.ones(1)]),
    }
    with patch(
        "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.get_disagg",
        return_value=SimpleNamespace(disaggregation_mode="prefill"),
    ):
        with pytest.raises(ValueError, match="physical non-window"):
            b.configure_decode_complete_windows({PoolName.SWA})


if __name__ == "__main__":
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
