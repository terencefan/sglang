"""Real CUDA continuation after relocating an accepted pending compressor pair.

This does not publish an L3 hit: full KV/SWA checkpoint integration remains separate.
"""

import io
import os
import hashlib
import uuid
import time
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


@pytest.mark.parametrize(
    "transport", ["device", "host_serialized", "cross_stream", "mooncake"]
)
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

    if transport == "mooncake":
        if "KV_TAIL_MOONCAKE_MASTER" not in os.environ:
            pytest.skip("run through run_mooncake_suite.py for an isolated real store")
        from mooncake.store import MooncakeDistributedStore
        from sglang.srt.mem_cache.experimental_tail_bundle import (
            TailIdentity,
            lookup_bundle,
            publish_bundle,
        )

        client = MooncakeDistributedStore()
        assert (
            client.setup(
                "127.0.0.1",
                "P2PHANDSHAKE",
                128 << 20,
                32 << 20,
                "tcp",
                "",
                os.environ["KV_TAIL_MOONCAKE_MASTER"],
            )
            == 0
        )
        host = [replace(s, data=s.data.cpu(), ready=None) for s in snapshots]
        h = lambda value: hashlib.sha256(value.encode()).hexdigest()
        identity = TailIdentity(
            h("synthetic-model-fixture"),
            h("ratio2-fp32-row"),
            h(str(uuid.uuid4())),
            h("synthetic-token-prefix"),
            995,
        )
        payload = {f"pair/{i}": s.data.numpy().tobytes() for i, s in enumerate(host)}
        required = frozenset(payload)
        assert publish_bundle(
            client, identity, payload, required=required, enabled=True
        )
        restored = lookup_bundle(
            client, identity, required=required, ready_aligned_prefix=768, enabled=True
        )
        assert restored == payload
        snapshots = [
            replace(
                s,
                data=torch.frombuffer(
                    bytearray(restored[f"pair/{i}"]), dtype=torch.float32
                ).reshape(s.data.shape),
            )
            for i, s in enumerate(host)
        ]
        # Gets acquire a bounded lease. Normal deletion must wait for it rather
        # than bypassing lease protection used by real readers.
        delete_deadline = time.monotonic() + 15
        while True:
            code = client.remove(identity.storage_key())
            if code == 0:
                break
            if code != -706 or time.monotonic() > delete_deadline:
                raise AssertionError(f"isolated object removal failed: {code}")
            time.sleep(0.25)
        assert (
            lookup_bundle(
                client,
                identity,
                required=required,
                ready_aligned_prefix=768,
                enabled=True,
            )
            is None
        )
        del client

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


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4, 5, 6])
@torch.no_grad()
def test_dspark_verify_rejected_suffix_does_not_pollute_resume(start, accepted):
    """Six target rows are computed, but only the accepted prefix is reusable."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention.deepseek_v4_backend import (
        _low_ratio_compression_metadata,
    )

    override = get_context().override_server_args(
        page_size=POOL_PAGE_SIZE,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
    )
    override.install()
    try:
        t = _build(8, 2, seed=6100 + start * 10 + accepted)
        pool = t.backend.token_to_kv_pool.get_attention_compress_states(
            t.layer.layer_id
        )
        assert pool.ring_size == 8
        state = pool.kv_score_buffer.kv_score
        initial = state.clone()
        verify_x = t.x[:6].clone()
        resume_x = t.x[6:].clone()

        def invoke(x, pos, slot, draft_len=1):
            req = torch.full_like(pos, slot)
            raw = (256 + pos).to(torch.int32)
            loc, _ = _low_ratio_compression_metadata(2, pos + 1, raw)
            backend = SimpleNamespace(
                token_to_kv_pool=t.backend.token_to_kv_pool,
                forward_metadata=SimpleNamespace(
                    core_metadata=SimpleNamespace(raw_out_loc=raw, c2_out_loc=loc)
                ),
            )
            DeepseekV4AttnBackend._low_ratio_compress_fused(
                backend, t.layer, x, req, pos, draft_len=draft_len
            )

        positions = torch.arange(start, start + 6, device="cuda", dtype=torch.int64)
        # Writes include rejected lookahead; snapshot only the accepted frontier.
        invoke(verify_x, positions, slot=0, draft_len=6)
        frontier = start + accepted
        saved = snapshot_pending_pair(
            pool,
            0,
            frontier=frontier,
            committed_frontier=frontier,
            written_frontier=start + 6,
            enabled=True,
        )
        saved = replace(
            saved, data=saved.data.cpu() if saved.data is not None else None, ready=None
        )

        # Independent serial execution computes only accepted tokens, no rejects.
        state.copy_(initial)
        for a in packed(t):
            a.zero_()
        for i in range(accepted):
            invoke(verify_x[i : i + 1], positions[i : i + 1], slot=0)
        for a in packed(t):
            a.zero_()
        for i in range(2):
            pos = torch.tensor([frontier + i], device="cuda", dtype=torch.int64)
            invoke(resume_x[i : i + 1], pos, slot=0)
        expected = [a.clone() for a in packed(t)]
        assert all(bool(a.any()) for a in expected)

        state.fill_(-23)
        for a in packed(t):
            a.zero_()
        restore_pending_pair(saved, pool, 32, frontier=frontier)
        for i in range(2):
            pos = torch.tensor([frontier + i], device="cuda", dtype=torch.int64)
            invoke(resume_x[i : i + 1], pos, slot=32)
        torch.cuda.synchronize()
        for actual, reference in zip(packed(t), expected):
            assert torch.equal(actual, reference), (
                f"DSpark accepted={accepted}, start={start}: rejected lookahead changed resume"
            )
    finally:
        override.restore()
