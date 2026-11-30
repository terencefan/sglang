"""Accepted frontier, ownership and ring-wrap contracts for tail experiments."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.experimental_tail_state import (
    PendingPairSnapshot,
    restore_pending_pair,
    snapshot_pending_pair,
)


def pool(ring=8, slots=4):
    data = torch.arange(ring * slots * 12, dtype=torch.float32).reshape(-1, 12)
    return SimpleNamespace(
        ratio=2,
        online=False,
        request_scoped=True,
        ring_size=ring,
        kv_score_buffer=SimpleNamespace(kv_score=data),
    )


def capture(p, frontier=995, written=1000):
    return snapshot_pending_pair(
        p,
        1,
        frontier=frontier,
        committed_frontier=frontier,
        written_frontier=written,
        enabled=True,
    )


def test_default_off_does_not_touch_pool_or_frontiers():
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("disabled path touched state")

    assert (
        snapshot_pending_pair(
            Poison(), -1, frontier=-1, committed_frontier=-1, written_frontier=-1
        )
        is None
    )


def test_copy_is_immutable_and_relocation_touches_only_the_predecessor():
    source = pool()
    saved = capture(source)
    expected = saved.data.clone()
    source.kv_score_buffer.kv_score.fill_(-99)
    assert torch.equal(saved.data, expected)
    target = pool()
    before = target.kv_score_buffer.kv_score.clone()
    restore_pending_pair(saved, target, 3, frontier=995)
    row = 3 * target.ring_size + 994 % target.ring_size
    before[row : row + 1] = expected
    assert torch.equal(target.kv_score_buffer.kv_score, before)


def test_even_frontier_needs_no_pending_pair():
    p = pool()
    saved = capture(p, frontier=996, written=1000)
    assert saved.data is None
    before = p.kv_score_buffer.kv_score.clone()
    restore_pending_pair(saved, p, 2, frontier=996)
    assert torch.equal(before, p.kv_score_buffer.kv_score)


def test_rejected_future_rows_are_not_serialized():
    p = pool()
    saved = capture(p, written=1001)
    assert saved.data.shape == (1, 12)
    assert torch.equal(saved.data, p.kv_score_buffer.kv_score[10:11])


@pytest.mark.parametrize("written", [1003, 1011])
def test_overwritten_accepted_predecessor_fails_closed(written):
    with pytest.raises(ValueError, match="wrap"):
        capture(pool(), written=written)


@pytest.mark.parametrize(
    "values", [(995, 994, 1000), (995, 1000, 999), (-1, 0, 0), (True, 2, 2)]
)
def test_uncommitted_or_invalid_frontier_is_rejected(values):
    with pytest.raises(ValueError):
        snapshot_pending_pair(
            pool(),
            1,
            frontier=values[0],
            committed_frontier=values[1],
            written_frontier=values[2],
            enabled=True,
        )


def test_missing_state_wrong_frontier_and_wrong_geometry_are_rejected():
    saved = capture(pool())
    with pytest.raises(ValueError):
        restore_pending_pair(saved, pool(), 2, frontier=994)
    with pytest.raises(ValueError):
        restore_pending_pair(saved, pool(ring=16), 2, frontier=995)
    with pytest.raises(ValueError):
        restore_pending_pair(replace(saved, data=None), pool(), 2, frontier=995)
    with pytest.raises(ValueError):
        restore_pending_pair(saved, pool(), 4, frontier=995)
