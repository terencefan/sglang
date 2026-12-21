"""Single-rank C550 CUDA graph microbench. Run in the Decode container with
C550_EXPERT_LIBRARY pointing to service-final.so. No checkpoint or server needed.
Times are warm, synthetic kernel times, excluding setup and numerical checks.
"""

import argparse
import importlib.util
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def load(name, path):
    root = Path(__file__).resolve().parents[1] / "python/sglang"
    spec = importlib.util.spec_from_file_location(name, root / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def measure(fn, iters):
    for _ in range(5):
        fn()
    stream = torch.cuda.current_stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()

    # Poison graph outputs before replay so missed writes cannot pass by reuse.
    for out in outputs:
        out.fill_(float("nan"))
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(5):
            graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    samples = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(1000 * start.elapsed_time(end) / iters)
    return statistics.median(samples), [out.clone() for out in outputs]


def compare(label, baseline, trial):
    before, refs = baseline
    after, outputs = trial
    print(
        f"{label} baseline_us={before:.3f} trial_us={after:.3f} delta_us={after - before:+.3f}"
    )
    for i, (ref, out) in enumerate(zip(refs, outputs)):
        a, b = ref.flatten().float(), out.flatten().float()
        diff = (a - b).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        print(f"  output={i} max_abs_diff={diff:.7g} cos_sim={cos:.8f}")
        torch.testing.assert_close(a, b, rtol=0.008, atol=1e-4)
        if not cos >= 0.99999:
            raise AssertionError(f"{label} cosine similarity {cos}")


def bench_situ(iters):
    op = load("bench_situ", "srt/c550/moe_fused_situ.py")
    for count in (48, 96, 192):
        x = torch.randn(count, 576, device="cuda", dtype=torch.bfloat16)
        base = measure(lambda x=x: (op.eager_situ(x, 1.7, 7.0),), iters)
        trial = measure(lambda x=x: (op.fused_situ(x, 1.7, 7.0),), iters)
        backend = op._backends[(x.device, 576)]
        if backend is op.eager_situ:
            raise RuntimeError("No fused backend available")
        name = "triton" if backend is op.triton_situ else "native"
        compare(f"SiTU {name} M={count}", base, trial)
        if backend is not op.triton_situ and op.triton is not None:
            compare(
                f"SiTU triton M={count}",
                base,
                measure(lambda x=x: (op.triton_situ(x, 1.7, 7.0),), iters),
            )


def bench_experts(iters):
    op = load("bench_multitile", "kernels/ops/gemm/c550_multitile.py")
    layer = SimpleNamespace()
    for prefix, n, k in (("w13", 576, 5120), ("w2", 5120, 288)):
        setattr(
            layer,
            prefix + "_weight",
            torch.randint(-128, 128, (384, n, k // 2), device="cuda", dtype=torch.int8),
        )
        setattr(
            layer,
            prefix + "_weight_scale_inv",
            torch.full((384, k // 32, n), 120, device="cuda", dtype=torch.uint8),
        )
    op.prepare_layer(layer)
    assert op.prepared(layer.w13_weight)

    for bs in (1, 2, 3, 4):
        count = 48 * bs
        x = torch.randn(bs * 8, 5120, device="cuda", dtype=torch.bfloat16)
        # Independent W2 inputs isolate projection error from SiTU rounding.
        down = torch.randn(count, 288, device="cuda", dtype=x.dtype)
        order = torch.randperm(384, device="cuda", dtype=torch.int32)
        for pattern, ids in (
            ("unique", order[:count].view(-1, 6)),
            ("random", torch.rand(bs * 8, 384, device="cuda").topk(6).indices.int()),
            ("shared", order[:6].repeat(bs * 8, 1)),
        ):

            def run(x=x, ids=ids, count=count, down=down):
                packed, _, tiles = op.pack_rows(x, ids, 384)
                gate = x.new_empty((count, 576))
                out = x.new_empty((count, 5120))
                op.project((packed, None), (layer.w13_weight, None), gate, tiles)
                op.project((down, None), (layer.w2_weight, None), out, tiles)
                return gate, out

            # Force the same A/B even for 192, already grouped by default.
            with patch.object(op, "_use_grouped", return_value=False):
                baseline = measure(run, iters)
            with patch.dict(os.environ, SGLANG_C550_MULTITILE_SMALL_BS_GROUPED="1"):
                assert op._use_grouped(ids, 384)
                trial = measure(run, iters)
            compare(f"pack+W13+W2 bs={bs} {pattern}", baseline, trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--only", choices=("situ", "experts", "all"), default="all")
    args = parser.parse_args()
    if args.iters < 1 or not torch.cuda.is_available():
        parser.error("A MACA GPU and positive --iters are required")
    if args.only != "situ" and not os.getenv("C550_EXPERT_LIBRARY"):
        parser.error(
            "Set C550_EXPERT_LIBRARY to the Decode service-final shared library"
        )
    torch.manual_seed(1214)
    print(torch.cuda.get_device_name(), torch.__version__)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.dict(os.environ, PD_ROLE="decode"),
    ):
        if args.only != "experts":
            bench_situ(args.iters)
        if args.only != "situ":
            bench_experts(args.iters)
    print("Replay passed PyTorch sync-debug checks (timing fences outside check).")


if __name__ == "__main__":
    main()
