"""Synthetic, single-rank C550 graph replay. Run in the Decode image.

Rows are verify tokens. Estimates assume serial execution, never sum overlapping
rows (e.g. logits and end-to-end selection). No checkpoint, TP or host traffic.
"""

import argparse
import os
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
BF = torch.bfloat16


def rand(*shape, dtype=BF):
    return torch.randn(*shape, device="cuda", dtype=dtype)


def measure(fn, iters):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    outputs = result if isinstance(result, tuple) else (result,)
    for x in outputs:
        x.fill_(float("nan") if x.is_floating_point() else -42)
    for _ in range(5):
        graph.replay()
    samples = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iters)
    return statistics.median(samples), [x.clone() for x in outputs]


def compare(name, before, after, calls, *, exact=False, dense=False):
    t, refs = before
    u, results = after
    print(
        f"{name} baseline_us={t:.3f} trial_us={u:.3f} saved40_ms={(t - u) * 0.04:+.4f} "
        f"calls={calls} saved_step_ms={(t - u) * calls / 1000:+.4f}",
        flush=True,
    )
    for i, (a, b) in enumerate(zip(refs, results, strict=True)):
        assert a.shape == b.shape and a.dtype == b.dtype
        # Logits have a deliberate -inf tail. Never ignore NaNs or a mask change.
        if a.is_floating_point():
            masked = a.isneginf()
            assert torch.equal(masked, b.isneginf())
            assert not masked.any() or name.startswith("index/logits")
            a, b = a.masked_fill(masked, 0), b.masked_fill(masked, 0)
        x, y = a.float().flatten(), b.float().flatten()
        diff = (x - y).abs().max().item()
        cos = (
            1.0
            if torch.equal(x, y)
            else torch.nn.functional.cosine_similarity(x, y, dim=0).item()
        )
        print(f"  output={i} max_abs_diff={diff:.7g} cos_sim={cos:.8f}", flush=True)
        if exact or not a.is_floating_point():
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            torch.testing.assert_close(x, y, rtol=0.01, atol=0.01 if dense else 0.001)
        assert cos >= 0.99998 and torch.isfinite(y).all(), name


def stage(label, measured, calls):
    us, outputs = measured
    for out in outputs:
        assert torch.isfinite(out).all(), label
    print(
        f"{label} baseline_us={us:.3f} calls={calls} serial_ms={us * calls / 1000:.4f}",
        flush=True,
    )


def hc(bs, run):
    from flashinfer import rmsnorm
    from sglang.kernels.ops.layernorm import mhc
    from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm

    m = bs * 8
    x = rand(m, 20480)
    pre = rand(m, 4, dtype=torch.float32).sigmoid()
    weight = rand(5120)
    fn = rand(24, 20480, dtype=torch.float32) * 0.007
    scale = torch.ones(3, device="cuda")
    base = rand(24, dtype=torch.float32)

    mix = mhc.hc_mix_stats(x, fn, 1e-6)[:, None]
    stage(
        "hc/sinkhorn-only",
        run(lambda: mhc.hc_split_sinkhorn(mix, scale, base, 4, 20, 1e-6)),
        80,
    )
    try:
        from mcoplib.tilelang_mhc_post import mhc_post
    except ImportError:
        print("SKIP hc/post: mcoplib.tilelang_mhc_post unavailable")
    else:
        sublayer = rand(m, 5120)
        comb = rand(m, 4, 4, dtype=torch.float32).softmax(-1)
        stage(
            "hc/post",
            run(lambda: mhc_post(sublayer, x.view(m, 4, 5120), pre, comb)),
            80,
        )

    def baseline():
        mix = mhc.hc_mix_stats(x, fn, 1e-6)
        return tuple(
            t.squeeze(1)
            for t in mhc.hc_split_sinkhorn(mix[:, None], scale, base, 4, 20, 1e-6)
        )

    compare(
        "hc/reduce+sinkhorn",
        run(baseline),
        run(lambda: mhc.hc_mix_stats_sinkhorn(x, fn, scale, base, 4, 20, 1e-6, 1e-6)),
        80,
    )
    compare(
        "hc/combine+norm",
        run(lambda: rmsnorm(mhc.hc_combine(x, pre, 4, BF), weight, 1e-6)),
        run(lambda: hc_combine_norm(x, pre, weight, 1e-6)),
        79,
    )

    def collapse(label, flat):
        p = pre[: flat.shape[0]]
        before = run(lambda: mhc.hc_combine(flat.float(), p, 4, BF))
        with patch.dict(os.environ, SGLANG_C550_HC_HEAD="1"):
            compare(
                label,
                before,
                run(lambda: mhc.hc_combine_head(flat, p, 4)),
                1,
                exact=True,
            )

    collapse("target/collapse", x)
    collapse("draft/collapse", rand(bs * 7, 20480))


def sparse(bs, run):
    from sglang.kernels.ops.attention.dsv4 import maca_fp8_sparse_decode as op

    if bs > 3:
        return
    m = 8 * bs
    page = 128
    cache = torch.empty((bs * 40, page * 528), device="cuda", dtype=torch.uint8)
    cache[:, : page * 512].copy_(
        rand(bs * 40, page * 512).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    cache[:, page * 512 :].fill_(127)
    cache = cache.view(-1, page, 1, 528)
    q = rand(m, 1, 64, 512)
    q[:, :, 8:] = 0
    sink = torch.zeros(64, device="cuda")
    row = torch.arange(m, device="cuda", dtype=torch.int32)[:, None]
    swa = (
        row // 8 * 5120 + row % 8 + torch.arange(128, device="cuda", dtype=torch.int32)
    )
    lens = torch.full((m,), 128, device="cuda", dtype=torch.int32)
    extra_lens = torch.full_like(lens, 512)
    lib = op._get_dedup_lib()
    if lib is None:
        print(
            "SKIP native A/B: set C550_SPARSE_GATHER_LIBRARY to the service dedup .so"
        )
    elif lib.fast is lib:
        print("SKIP shared A/B: shared.cu.so absent")
    for overlap in (0, 448, 512):
        col = torch.arange(512, device="cuda", dtype=torch.int32)
        ids = (
            row // 8 * 5120
            + 256
            + col
            + torch.where(col < overlap, 0, (row % 8) * (512 - overlap))
        )

        def call(verify=1, only=False, ids=ids):
            return op.decode(
                q,
                cache,
                swa,
                lens,
                sink,
                512,
                512**-0.5,
                cache,
                ids,
                extra_lens,
                verify_tokens=verify,
                output_only=only,
            )[0]

        ref = run(call)
        compare(
            f"sparse/out shared={overlap}",
            ref,
            run(lambda: call(1, True)),
            40,
            exact=True,
        )
        with patch.dict(os.environ, SGLANG_C550_SMALL_DEDUP="triton"):
            compare(f"sparse/triton shared={overlap}", ref, run(lambda: call(8)), 40)
        if lib is not None:
            for mode in ("generic", "shared"):
                if mode == "shared" and lib.fast is lib:
                    continue
                with patch.dict(os.environ, SGLANG_C550_SMALL_DEDUP=mode):
                    compare(
                        f"sparse/{mode} shared={overlap}", ref, run(lambda: call(8)), 40
                    )


def index(bs, run, length):
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer_maca as op
    from sglang.srt.layers.attention.dsv4.v41_indexer.index_slots import slots
    from sglang.srt.layers.attention.dsv4.v41_indexer.index_write import write_sorted

    m, ratio, page = bs * 8, 2, 64
    req = torch.arange(bs, device="cuda", dtype=torch.int32).repeat_interleave(8)
    lens = length - torch.arange(m, device="cuda").flip(0) % 8
    mapping = torch.arange(bs * length * ratio, device="cuda", dtype=torch.int32).view(
        bs, -1
    )
    table = torch.randint(
        0,
        256,
        ((bs * length + page - 1) // page, page * 68),
        device="cuda",
        dtype=torch.uint8,
    )
    table[:, page * 64 :].fill_(125)
    q = rand(m, 32, 128)
    w = rand(m, 32, dtype=torch.float32)
    full = slots(mapping, req, lens, length, ratio)

    def compute(direct, selection):
        loc = (
            mapping
            if direct
            else (slots(mapping, req, lens, length, ratio) if selection else full)
        )
        scores = op.fp4_index_logits_decode(
            q,
            w,
            loc,
            lens,
            table,
            page,
            req,
            direct_ratio=ratio if direct else 0,
            direct_length=length,
        )
        if not selection:
            return scores
        idx = scores.topk(512, dim=-1, sorted=False).indices
        pages = torch.empty_like(idx, dtype=torch.int32)
        raw = torch.empty_like(pages)
        write_sorted(idx, lens, loc, pages, raw, req, ratio if direct else 0, length)
        return pages, raw

    with patch.dict(
        os.environ, SGLANG_C550_DIRECT_INDEX="1", SGLANG_FP4_INDEXER_KERNEL="manual"
    ):
        scores = compute(False, False)
        stage(
            "index/topk-only",
            run(lambda: scores.topk(512, dim=-1, sorted=False).indices),
            8,
        )
        for select, label in [(False, "logits"), (True, "slots+scores+topk+write")]:
            compare(
                f"index/{label} L={length}",
                run(lambda select=select: compute(False, select)),
                run(lambda select=select: compute(True, select)),
                8,
                exact=True,
            )


def dense(bs, run):
    from sglang.kernels.ops.gemm import c550_dense as cache
    from sglang.kernels.ops.gemm import fp8_kernel
    mm = fp8_kernel.w8a8_block_fp8_matmul_triton
    from sglang.kernels.ops.moe.weighted_combine import _weighted_six

    m = bs * 8
    expert = rand(m * 6, 5120)
    weights = rand(m, 6, dtype=torch.float32).softmax(-1)
    positions = torch.randperm(m * 6, device="cuda", dtype=torch.int32)
    block = 1024 if m >= 32 else 256

    def combine():
        y = expert.new_empty((m, 5120))
        _weighted_six[(5120 // block, m)](
            expert,
            weights,
            y,
            positions,
            block,
            1.0,
            num_warps=4 if block == 1024 else 2,
        )
        return y

    stage("moe/weighted-six", run(combine), 40)
    o = rand(m, 4096)
    wo = rand(1024, 4096)
    stage("dense/wo-a-bf16", run(lambda: o @ wo.T), 40)

    # Exercise a cache miss against the same prequantized input on a hit.
    for n, k in [(1792, 5120), (4096, 1280), (5120, 1024)]:
        w = rand(n, k).to(torch.float8_e4m3fn)
        sw = torch.full((n // 32, k // 32), 1 / 64, device="cuda")
        x = rand(bs * 8, k).to(torch.float8_e4m3fn)
        sx = torch.ones((bs * 8, k // 32), device="cuda")

        def project(x=x, w=w, sx=sx, sw=sw):
            return mm(x, w, sx, sw, [32, 32], BF)

        before = run(project)
        cache.prepare(w, sw)
        assert (w.data_ptr(), sw.data_ptr()) in cache._weights
        with patch.object(
            fp8_kernel, "prepare_block_fp8_matmul_inputs",
            side_effect=AssertionError("cache hit fell through to Triton"),
        ):
            trial = run(project)
        compare(
            f"dense/cache-hit {n}x{k} (if all miss)",
            before,
            trial,
            40,
            dense=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument(
        "--bs", type=int, nargs="+", default=[1, 2, 3, 4], choices=range(1, 5)
    )
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument(
        "--only", choices=("all", "hc", "sparse", "index", "dense"), default="all"
    )
    args = parser.parse_args()
    if (
        args.iters < 1
        or not 512 <= args.length <= 131072
        or not torch.cuda.is_available()
    ):
        parser.error("Need a MACA GPU, positive iterations and length in [512,131072]")
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        "tile",
        os.getenv("SGLANG_C550_INDEX_TILE", "64"),
    )
    torch.manual_seed(1214)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.dict(
            os.environ,
            PD_ROLE="decode",
            ELASTIC_PREFILL_FP8_BF16_CEIL="0",
            ELASTIC_DECODE_C550_DENSE="1",
            SGLANG_METAX_FP8_BF16_DOT="1",
            SGLANG_C550_DENSE_MIB="3072",
        ),
    ):
        for bs in args.bs:
            print(f"bs={bs} verify=8", flush=True)
            for fn in (hc, sparse, index, dense):
                if args.only in ("all", fn.__name__):
                    fn(
                        bs,
                        lambda f: measure(f, args.iters),
                        *([args.length] if fn is index else []),
                    )


if __name__ == "__main__":
    main()
