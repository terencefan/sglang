"""Actual target pools: complete even-tail restore and continuation without rings."""

import hashlib
import importlib.util
import json
import os
import statistics
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    _low_ratio_compression_metadata,
)
from sglang.srt.mem_cache.experimental_even_tail import DeepseekV41EvenTailAdapter
from sglang.srt.mem_cache.experimental_tail_bundle import TailIdentity
from sglang.srt.mem_cache.experimental_tail_rows import snapshot_packed_rows
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

spec = importlib.util.spec_from_file_location(
    "even_tail_pool_fixture", Path(__file__).with_name("test_dsv41_fused_compress.py")
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


@pytest.mark.parametrize("frontier", [258, 382, 384, 510])
@torch.no_grad()
def test_complete_target_pools_restore_even_tail_without_pair_state(frontier):
    override = get_context().override_server_args(
        page_size=256, speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
    )
    override.install()
    try:
        t = fixture._build(2, 2, seed=frontier)
        source = t.backend.token_to_kv_pool
        target = fixture._make_pool()
        for p in (source, target):
            p.register_mapping(torch.arange(2048, device="cuda", dtype=torch.int64))
        src_indices = torch.arange(
            256, 256 + frontier, device="cuda", dtype=torch.int64
        )
        dst_indices = torch.arange(
            512, 512 + frontier, device="cuda", dtype=torch.int64
        )
        a = DeepseekV41EvenTailAdapter(source)
        b = DeepseekV41EvenTailAdapter(target)
        assert a.layout_hash == b.layout_hash
        assert len(a.required) == 48  # 40 SWA + 4 shared KV + 4 shared index pools
        # Actual allocated packed buffers with nonconstant data and poisoned targets.
        for name, positions, loc, buf, page, layout in a._regions(
            src_indices, frontier
        ):
            buf.random_(0, 256)
        for name, positions, loc, buf, page, layout in b._regions(
            dst_indices, frontier
        ):
            buf.fill_(193)
        state = a.capture(src_indices, frontier=frontier)
        reference = a.capture_reference(src_indices, frontier=frontier)
        assert state.components == reference.components
        h = lambda s: hashlib.sha256(s.encode()).hexdigest()
        identity = TailIdentity(
            h("model-fixture"), a.layout_hash, h("namespace"), h("prefix"), frontier
        )
        loaded = b.decode(a.encode(state, identity), identity)
        ready = b.restore_private(loaded, dst_indices)
        ready.synchronize()
        assert b.capture(dst_indices, frontier=frontier).components == state.components
        assert all(not name.startswith("pair/") for name in state.components)
        samples = []
        if frontier == 510:
            for _ in range(4):
                torch.cuda.synchronize()
                start = time.perf_counter()
                slow = a.capture_reference(src_indices, frontier=frontier)
                middle = time.perf_counter()
                fast = a.capture(src_indices, frontier=frontier)
                staged = time.perf_counter()
                event = b.restore_private_reference(slow, dst_indices)
                event.synchronize()
                reference_done = time.perf_counter()
                event = b.restore_private(fast, dst_indices)
                event.synchronize()
                optimized_done = time.perf_counter()
                assert fast.components == slow.components
                samples.append(
                    {
                        "reference_capture_ms": (middle - start) * 1e3,
                        "capture_ms": (staged - middle) * 1e3,
                        "reference_restore_ms": (reference_done - staged) * 1e3,
                        "restore_ms": (optimized_done - reference_done) * 1e3,
                    }
                )
            report = {
                "model_pools": True,
                "full_model_inference": False,
                "frontier": frontier,
                "target_components": len(state.components),
                "payload_bytes": sum(map(len, state.components.values())),
                "samples": samples,
                "warm_median": {
                    k: statistics.median(x[k] for x in samples[1:]) for k in samples[0]
                },
            }
            out = Path(os.environ["KV_TAIL_OUTPUT"])
            (out / "actual-pool-stage-bench.json").write_text(
                json.dumps(report, indent=2)
            )

        # Odd checkpoints are declined; missing pools fail before touching target.
        with pytest.raises(ValueError):
            a.capture(src_indices, frontier=frontier - 1)
        firstbuf = target.swa_kv_pool.kv_buffer[0].clone()
        incomplete = replace(
            loaded,
            components={k: v for k, v in loaded.components.items() if k != "index/2"},
        )
        with pytest.raises(ValueError):
            b.restore_private(incomplete, dst_indices)
        assert torch.equal(firstbuf, target.swa_kv_pool.kv_buffer[0])

        # Continue the real fused compressor twice. Since the frontier is even,
        # the first new row starts a fresh pair and no source ring is required.
        angles = torch.randn(frontier + 3, fixture.ROPE_DIM // 2, device="cuda")
        t.layer.freqs_cis = torch.polar(torch.ones_like(angles), angles)

        def continuation(pool, base, slot):
            for i in range(2):
                pos = torch.tensor([frontier + i], device="cuda", dtype=torch.int64)
                raw = torch.tensor(
                    [base + frontier + i], device="cuda", dtype=torch.int32
                )
                loc, _ = _low_ratio_compression_metadata(2, pos + 1, raw)
                backend = SimpleNamespace(
                    token_to_kv_pool=pool,
                    forward_metadata=SimpleNamespace(
                        core_metadata=SimpleNamespace(raw_out_loc=raw, c2_out_loc=loc)
                    ),
                )
                DeepseekV4AttnBackend._low_ratio_compress_fused(
                    backend,
                    t.layer,
                    t.x[i : i + 1],
                    torch.tensor([slot], device="cuda", dtype=torch.int64),
                    pos,
                )
            physical = torch.tensor(
                [(base + frontier + 1) // 2], device="cuda", dtype=torch.int64
            )
            kv = snapshot_packed_rows(
                pool.get_extra_key_buffer(t.layer.layer_id).view(torch.uint8),
                physical,
                positions=(frontier + 1,),
                frontier=frontier + 2,
                page_size=pool.get_extra_key_page_size(t.layer.layer_id),
                layout=pool.get_extra_key_layout(t.layer.layer_id),
            ).data
            idxbuf = pool.get_index_k_with_scale_buffer(t.layer.layer_id)
            rows, offset = a._index_locations(
                idxbuf, physical, pool.get_index_k_page_size(2)
            )
            return kv, idxbuf[rows[:, None], offset].cpu().numpy().tobytes()

        for layer in (2, 8, 14):
            target.get_attention_compress_states(layer).kv_score_buffer.kv_score.fill_(
                -89
            )
        source_result = continuation(source, 256, 0)
        target_result = continuation(target, 512, 32)
        differences = [
            i
            for i, (x, y) in enumerate(zip(source_result[0], target_result[0]))
            if x != y
        ]
        # V4 has seven scales plus one padding byte. Padding is not written by
        # the compression kernel; this fixture deliberately poisons fresh rows.
        # Verify every defined byte, and report rather than hide any other diff.
        layout = source.get_extra_key_layout(t.layer.layer_id)
        allowed_padding = {layout.data_bytes + 7} if layout.value == "v4" else set()
        assert not (set(differences) - allowed_padding), (
            f"defined KV byte differences: {differences}"
        )
        assert source_result[1] == target_result[1], "defined index bytes differ"

    finally:
        override.restore()


if __name__ == "__main__":
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
