"""Run in the C550 Decode image with python scripts/c550_decode_r2_bench.py.

Medians of graph replays. FP8 inputs are prequantized outside timing. The
BF16 path sees their exact dequantization. ms40 assumes 40 serial calls.
Sparse exactness failures are reported after all rows have been measured.
"""

import argparse
import os
from unittest.mock import patch

import torch
from c550_decode_deep_bench import BF, measure, rand

SHAPES = [(1792, 5120), (4096, 1280), (5120, 1024), (576, 5120), (5120, 288)]
FP8 = torch.float8_e4m3fn


def report(label, result, ref=None):
    us, (out,) = result
    x = out.float().flatten()
    y = x if ref is None else ref[1][0].float().flatten()
    assert torch.isfinite(x).all() and x.shape == y.shape, label
    diff = (x - y).abs().max().item()
    cos = (
        1.0 if diff == 0 else torch.nn.functional.cosine_similarity(x, y, dim=0).item()
    )
    print(
        f"{label} us={us:.3f} ms40={us * 0.04:.4f} max_abs_diff={diff:.7g} cos_sim={cos:.9f}",
        flush=True,
    )
    return diff


def dense(m, run):
    from sglang.kernels.ops.gemm import c550_dense as cache
    from sglang.kernels.ops.gemm import fp8_kernel as op

    assert op._MACA_BF16_DOT.value, "Set SGLANG_METAX_FP8_BF16_DOT=1 before import"
    print("GEMM sources", op.__file__, cache.__file__, flush=True)
    for n, k in SHAPES:
        label = f"dense M={m} N={n} K={k}"
        w = rand(n, k).to(FP8)
        a = rand(m, k).to(FP8)
        sw = torch.randint(-7, -4, (n // 32, k // 32), device="cuda").float().exp2()
        sx = torch.randint(-1, 2, (m, k // 32), device="cuda").float().exp2()
        x = (a.float().view(m, -1, 32) * sx[..., None]).view(m, k).to(BF)

        def mm(a=a, w=w, sx=sx, sw=sw):
            return op.w8a8_block_fp8_matmul_triton(a, w, sx, sw, [32, 32], BF)

        assert (w.data_ptr(), sw.data_ptr()) not in cache._weights
        with patch.dict(os.environ, SGLANG_C550_FP8_SMALL_M="0"):
            ref = run(mm)
            report(label + " default", ref)
        with patch.dict(os.environ, SGLANG_C550_FP8_SMALL_M="1"):
            config = op._c550_small_m_config(m, n, k, 32, 32)
            assert config
            report(label + f" small split={config['SPLIT_K']}", run(mm), ref)
        cache.prepare(w, sw, name=label)
        with patch.object(
            op,
            "prepare_block_fp8_matmul_inputs",
            side_effect=AssertionError("project fell through to Triton"),
        ):
            report(label + " project", run(mm), ref)
        report(
            label + " from_input",
            run(
                lambda x=x, w=w, sw=sw: cache.from_input(
                    x, w, sw, [32, 32], None, False
                )
            ),
            ref,
        )


def sparse(m, run):
    from sglang.kernels.ops.attention.dsv4 import maca_fp8_sparse_decode as op

    page = 128
    pages = m * 6
    cache = torch.empty((pages, page * 528), dtype=torch.uint8, device="cuda")
    cache[:, : page * 512].copy_(rand(pages, page * 512).to(FP8).view(torch.uint8))
    cache[:, page * 512 :].fill_(127)
    cache = cache.view(pages, page, 1, 528)
    row = torch.arange(m, dtype=torch.int32, device="cuda")[:, None]
    swa = row * 768 + torch.arange(128, dtype=torch.int32, device="cuda")
    ids = row * 768 + 256 + torch.arange(512, dtype=torch.int32, device="cuda")
    lens = torch.full((m,), 128, dtype=torch.int32, device="cuda")
    extra = torch.full_like(lens, 512)
    q = rand(m, 1, 8, 512)
    sink = rand(8, dtype=torch.float32)
    padded = q.new_zeros(m, 1, 64, 512)
    padded[:, :, :8].copy_(q)
    sinks = sink.new_zeros(64)
    sinks[:8].copy_(sink)
    verify = (
        8
        if os.getenv("SGLANG_C550_SMALL_DEDUP") in ("generic", "shared", "triton")
        else 1
    )

    def call(query, sinks):
        return op.decode(
            query,
            cache,
            swa,
            lens,
            sinks,
            512,
            512**-0.5,
            cache,
            ids,
            extra,
            verify_tokens=verify,
            output_only=True,
        )[0][:, :, :8]

    label = f"sparse bs={m // 8} verify=8 topk=512 swa=128"
    with patch.dict(os.environ, SGLANG_C550_SPARSE_UNPAD_HEADS="0"):
        ref = run(lambda: call(padded, sinks))
        report(label + " H=64", ref)
    with (
        patch.dict(os.environ, SGLANG_C550_SPARSE_UNPAD_HEADS="1"),
        patch.object(
            op,
            "_output_only",
            side_effect=AssertionError("H=8 fell back to padded FlashMLA"),
        ),
    ):
        return report(label + " H=8 split", run(lambda: call(q, sink)), ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--only", choices=["dense", "sparse", "all"], default="all")
    args = parser.parse_args()
    if args.iters < 1 or not torch.cuda.is_available():
        parser.error("Need a MACA GPU and positive iterations")
    torch.cuda.set_device(0)
    print(
        torch.cuda.get_device_name(0),
        torch.__version__,
        "dedup",
        os.getenv("SGLANG_C550_SMALL_DEDUP"),
    )
    torch.manual_seed(1215)
    failures = []

    def run(fn):
        return measure(fn, args.iters)

    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.dict(
            os.environ,
            PD_ROLE="decode",
            ELASTIC_DECODE_C550_DENSE="1",
            SGLANG_METAX_FP8_BF16_DOT="1",
            ELASTIC_PREFILL_FP8_BF16_CEIL="0",
            SGLANG_C550_DENSE_MIB="3072",
        ),
    ):
        for m in (8, 16):
            if args.only != "sparse":
                dense(m, run)
            if args.only != "dense" and sparse(m, run) != 0:
                failures.append(m)
    if failures:
        raise SystemExit(
            f"Sparse outputs differ for M={failures}. Keep unpadding disabled."
        )


if __name__ == "__main__":
    main()
