"""Window lookup must preserve holes and every cross-rank fallback boundary."""

import random
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
    _trailing_restorable_prefixes,
)


def oracle(pages, window):
    return [
        end
        for end in range(len(pages), 0, -1)
        if all(pages[max(0, end - max(1, window)) : end])
    ]


@pytest.mark.parametrize(
    "pages,window",
    [
        ([], 8),
        ([True] * 12, 4),
        ([False] * 12, 4),
        ([True, True, False, True, True, True], 3),
        ([True, False, True], 1),
        ([True, True, False, True], 10),
    ],
)
def test_edge_boundaries(pages, window):
    assert _trailing_restorable_prefixes(pages, window) == oracle(pages, window)


def test_differential_sparse_and_full_windows():
    rng = random.Random(20261129)
    for _ in range(500):
        pages = [
            rng.random() < rng.choice([0.05, 0.5, 0.95, 1.0])
            for _ in range(rng.randrange(0, 300))
        ]
        window = rng.randrange(1, 400)
        assert _trailing_restorable_prefixes(pages, window) == oracle(pages, window)


@pytest.mark.parametrize("reverse", [False, True])
def test_storage_path_preserves_other_pool_intersection_and_one_rpc(reverse):
    store = MooncakeStore.__new__(MooncakeStore)
    store.mem_pool_host = SimpleNamespace(kv_buffer=None)
    store._get_hybrid_page_component_keys = lambda keys, t: (
        [str(t.name) + k for k in keys],
        1,
    )
    store._tag_keys = lambda keys: keys
    store._request_context_from_extra_info = lambda extra: {}
    store.request_context = lambda **kwargs: nullcontext()
    flags = {PoolName.SWA: [1, 1, 0, 1, 1, 1], PoolName.DRAFT: [1, 1, 1, 1, 1, 0]}
    transfers = [
        PoolTransfer(
            name=PoolName.SWA, keys=["a", "b"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        ),
        PoolTransfer(name=PoolName.DRAFT),
    ]
    if reverse:
        transfers.reverse()
    store._batch_exist = MagicMock(
        return_value=[v for t in transfers for v in flags[t.name]]
    )
    result = store.batch_exists_v2(list("123456"), transfers, report_physical_hits=True)
    assert result.restorable_prefix_pages == [1, 2, 5]
    assert result.kv_hit_pages == 5
    assert result.physical_object_hit is True
    assert store._batch_exist.call_count == 1
