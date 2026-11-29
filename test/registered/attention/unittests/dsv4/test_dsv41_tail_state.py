"""Real CUDA continuation after relocating an accepted pending compressor pair.

This does not publish an L3 hit: full KV/SWA checkpoint integration remains separate.
"""

import io
import importlib.util
from pathlib import Path
from dataclasses import replace

import pytest
import torch

# pytest uses importlib mode in this repository; sibling modules are not on sys.path.
_spec = importlib.util.spec_from_file_location(
    "tail_compressor_fixture", Path(__file__).with_name("test_dsv41_fused_compress.py")
)
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
POOL_PAGE_SIZE = _fixture.POOL_PAGE_SIZE
_build = _fixture._build

from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.mem_cache.experimental_tail_state import (
    restore_pending_pair,
    snapshot_pending_pair,
)
from sglang.srt.runtime_context import get_context


@pytest.fixture(autouse=True)
def context():
    override = get_context().override_server_args(page_size=POOL_PAGE_SIZE)
    override.install()
    try:
        yield
    finally:
        override.restore()


def step(t):
    DeepseekV4AttnBackend._low_ratio_compress_fused(
        t.backend, t.layer, t.x, t.req, t.pos
    )


def packed(t):
    return [t.kv_cache.view(torch.uint8), *t.index_cache]


@pytest.mark.parametrize("transport", ["device", "host_serialized", "cross_stream"])
@torch.no_grad()
def test_relocated_pending_pair_continues_byte_exact(transport):
    t = _build(8, 2, seed=4881)
    pool = t.backend.token_to_kv_pool.get_attention_compress_states(t.layer.layer_id)
    state = pool.kv_score_buffer.kv_score
    complete_slots = t.out_loc.clone()
    t.pos.sub_(1)  # even positions leave an open pair
    t.out_loc.fill_(-1)
    step(t)
    snapshots = [
        snapshot_pending_pair(
            pool,
            int(t.req[i]),
            frontier=int(t.pos[i]) + 1,
            committed_frontier=int(t.pos[i]) + 1,
            written_frontier=int(t.pos[i]) + 1,
            enabled=True,
        )
        for i in range(t.req.numel())
    ]
    if transport == "host_serialized":
        # Blocking CPU materialization establishes completion before store publish.
        host = [replace(s, data=s.data.cpu(), ready=None) for s in snapshots]
        blob = io.BytesIO()
        torch.save([s.data for s in host], blob)
        blob.seek(0)
        rows = torch.load(blob, weights_only=True)
        snapshots = [replace(s, data=row) for s, row in zip(host, rows)]

    t.pos.add_(1)
    t.out_loc.copy_(complete_slots)
    t.x.normal_()
    step(t)
    expected = [a.clone() for a in packed(t)]
    assert all(bool(a.any()) for a in expected), "baseline failed to publish"

    # The old request finishes and all its live ring rows become unavailable.
    state.fill_(-7)
    for a in packed(t):
        a.zero_()
    t.req.add_(32)
    before = state.clone()
    stream = (
        torch.cuda.Stream()
        if transport == "cross_stream"
        else torch.cuda.current_stream()
    )
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i, snapshot in enumerate(snapshots):
            restore_pending_pair(snapshot, pool, int(t.req[i]), frontier=int(t.pos[i]))
        # Restore may modify only the accepted predecessor in each private slot.
        for i, snapshot in enumerate(snapshots):
            row = (
                int(t.req[i]) * pool.ring_size
                + (snapshot.frontier - 1) % pool.ring_size
            )
            before[row : row + 1].copy_(snapshot.data)
        torch.testing.assert_close(state, before, rtol=0, atol=0)
        step(t)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for actual, reference in zip(packed(t), expected):
        assert torch.equal(actual, reference), (
            "restored continuation changed packed KV/index bytes"
        )

    # Negative control: relocating the request without restoring the pending row
    # must change output, otherwise this fixture cannot detect the missing state.
    state.zero_()
    for a in packed(t):
        a.zero_()
    step(t)
    torch.cuda.synchronize()
    assert any(not torch.equal(a, b) for a, b in zip(packed(t), expected))
