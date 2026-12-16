"""Eager FP4 indexer + BF16 sparse attention, one device. L is cached tokens.

Run in the MACA SGLang image. No weights, server, distributed group or storage.
CP=8 simulates the rank owning the last query. CP=1 runs all rows locally.
Times include temporary outputs, exclude projections, and are not service TTFT.
"""

import argparse
import os
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

SHAPES = [(300, 222208), (300, 335104), (1024, 262144)]
BF = torch.bfloat16
K = 512
PAGE = 256


def measure(fn, repeats):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    start_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        del result
    peak = (torch.cuda.max_memory_allocated() - start_bytes) / 2**20
    return statistics.median(times), peak, fn()


def compare(x, y):
    # Chunk validation to avoid extra full-context FP32 copies.
    assert x.shape == y.shape
    stats = torch.zeros(4, device=x.device, dtype=torch.float64)
    for a, b in zip(x.split(16), y.split(16)):
        a, b = a.float(), b.float()
        assert torch.equal(a.isneginf(), b.isneginf()), "different causal masks"
        a, b = a.masked_fill(a.isneginf(), 0), b.masked_fill(b.isneginf(), 0)
        stats[0] = torch.maximum(stats[0], (a - b).abs().max())
        stats[1:] += torch.stack([(a * a).sum(), (b * b).sum(), (a * b).sum()])
    assert stats.isfinite().all()
    diff, aa, bb, ab = stats.tolist()
    return diff, 1.0 if diff == 0 else ab / max(1e-30, (aa * bb) ** 0.5)


def report(name, base, opt, layers, ref, out):
    diff, cos = compare(ref, out)
    for label, (ms, peak, _) in [("baseline", base), ("optimized", opt)]:
        print(
            f"{name} {label} ms/layer={ms:.4f} x{layers}_ms={ms * layers:.3f} peak_temp_MiB={peak:.2f}",
            flush=True,
        )
    print(
        f"speedup={base[0] / opt[0]:.3f} max_abs_diff={diff:.7g} cos_sim={cos:.9f}",
        flush=True,
    )


def bench_hc(rows, repeats):
    from flashinfer import rmsnorm
    from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm
    from sglang.kernels.ops.layernorm.mhc import hc_combine
    from sglang.kernels.ops.layernorm.mhc_post_combine import hc_norm_prefill

    x = torch.randn(rows, 4, 5120, device="cuda", dtype=BF)
    pre = torch.rand(rows, 4, device="cuda")
    weight = torch.randn(5120, device="cuda", dtype=BF)
    flat = x.flatten(1)
    for label, layers, baseline, optimized in [
        (
            "hc/combine+rms",
            79,
            lambda: rmsnorm(hc_combine(flat, pre, 4, BF), weight, 1e-6),
            lambda: hc_combine_norm(flat, pre, weight, 1e-6),
        ),
        (
            "hc/first-stream",
            1,
            lambda: rmsnorm(x[:, 0, :].contiguous(), weight, 1e-6),
            lambda: hc_norm_prefill(x[:, 0, :], weight, 1e-6),
        ),
    ]:
        left = measure(baseline, repeats)
        right = measure(optimized, repeats)
        report(label, left, right, layers, left[2], right[2])


def split_total(total, bs):
    return [total // bs + int(i < total % bs) for i in range(bs)]


def run(args, n, cached, cp, bs=1):
    from flash_mla import flash_mla_sparse_fwd
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import gather_k_cache_paged
    from sglang.srt.c550.prefill import compact_gather, cp_visible_lengths, split_topk
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
    from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE
    from sglang.srt.mem_cache.maca_indexer_dequant import dequant

    assert scoring._is_maca and scoring.dsv4_index_cache_kind().is_fp4
    assert cached % PAGE == 0
    extends = split_total(n, bs)
    prefixes = [p * PAGE for p in split_total(cached // PAGE, bs)]
    lengths = [a + b for a, b in zip(prefixes, extends)]
    total = max(lengths)
    ratio = args.ratio
    length = total // ratio
    page = PAGE // ratio
    pages = (total + PAGE - 1) // PAGE
    rank = (n - 1) % cp
    positions = []
    offset = 0
    for prefix, extend in zip(prefixes, extends):
        positions.append(
            torch.arange(
                prefix + (rank - offset) % cp, prefix + extend, cp, device="cuda"
            )
        )
        offset += extend
    counts = [x.numel() for x in positions]
    visible = cp_visible_lengths(lengths, extends, counts, rank, cp)
    assert visible is not None
    pos = torch.cat(positions)
    rows = pos.numel()
    print(
        f"bs={bs} Q={n} cached={cached} CP={cp} rank={rank} local={counts} ratio={ratio} lengths={lengths}",
        flush=True,
    )
    if args.round2:
        bench_hc(rows, args.repeats)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=BF)

    q, w = rand(rows, args.heads, 128), rand(rows, args.heads) / 64
    buf = torch.randint(256, (bs * pages, page * 68), dtype=torch.uint8, device="cuda")
    buf[:, page * 64 :].random_(123, 127)
    mapping = torch.randperm(bs * pages, device="cuda")[:, None] * PAGE + torch.arange(
        PAGE, device="cuda"
    )
    table = mapping.int().reshape(bs, -1)
    ids = table[0, : length * ratio : ratio].contiguous() // ratio
    raw = torch.empty((rows, K), device="cuda", dtype=torch.int32)

    def eager(q, k, w):
        return (
            (torch.einsum("bhd,nd->bhn", q, k).relu() * w.unsqueeze(-1)).sum(1).float()
        )

    indexer = SimpleNamespace(
        queries=lambda *_: q, head_weights=lambda _: w, index_topk=K, scores=eager
    )
    inputs = SimpleNamespace(
        indexer=indexer,
        positions=pos,
        req_rows=None,
        layer_id=0,
        compress_ratio=ratio,
        rows_per_request=counts,
        seq_lens_cpu=lengths,
        cp_visible_lens_cpu=visible,
        req_pool_indices=torch.arange(bs, device="cuda", dtype=torch.int32),
        rows_per_request_device=table.new_tensor(counts),
        freqs_cis=table.new_empty(total),
        q_lora=None,
        x=None,
        reset_outputs=lambda: raw.fill_(-1),
        out_raw_indices=raw,
        out_page_indices=None,
    )
    pool = SimpleNamespace(
        get_index_k_page_size=lambda _: page,
        get_index_k_with_scale_buffer=lambda _: buf,
        get_low_ratio_index_k_dequant=lambda _, slots: dequant(
            buf, slots, page, DSV4_DEQUANT_FP4_TABLE
        ),
    )

    def index(scores_only=False):
        chunks_out = []
        for req, chunks in scoring.prefill_requests(
            inputs=inputs, token_to_kv_pool=pool, req_to_token=table
        ):
            for chunk in chunks:
                if scores_only:
                    chunks_out.append(chunk.scores)
                else:
                    pick = scoring.prefill_topk(chunk.scores, K)
                    scoring.write_prefill(inputs, req, chunk, pick)
        return torch.cat(chunks_out) if scores_only else raw.clone()

    def bench(fn):
        return measure(fn, args.repeats)

    if args.round2:
        results = []
        for flag in ("0", "1"):
            with patch.dict(
                os.environ,
                SGLANG_C550_PREFILL_INDEXER_NO_SYNC=flag,
                SGLANG_C550_PREFILL_INDEXER_QTILE="0",
                SGLANG_C550_PREFILL_SPLIT_TOPK="0",
            ):
                timing = bench(index)
                # Ragged widths cannot be concatenated along the row axis.
                scores = [
                    c.scores
                    for _, chunks in scoring.prefill_requests(
                        inputs=inputs, token_to_kv_pool=pool, req_to_token=table
                    )
                    for c in chunks
                ]
                results.append((timing, scores))
        (left, a), (right, b) = results
        assert len(a) == len(b) >= bs
        for i, (ref, out) in enumerate(zip(a, b)):
            diff, cos = compare(ref, out)
            print(f"score_chunk={i} max_abs_diff={diff:.7g} cos_sim={cos:.9f}")
        report("fused-index+selection+write (IDs)", left, right, 8, left[2], right[2])
        assert torch.equal(left[2], right[2]), "different selected positions"
        return

    # Guard against silent fallback making the two measurements identical.
    from sglang.srt.c550.prefill import eligible

    assert eligible(inputs, q, w, table.shape[1])
    results = []
    for flag in ("0", "1"):
        with patch.dict(
            os.environ,
            SGLANG_C550_PREFILL_INDEXER_QTILE=flag,
            SGLANG_C550_PREFILL_SPLIT_TOPK=flag,
        ):
            results.append((bench(index), index(True)))
    (baseline, a), (optimized, b) = results
    report("index+selection+write", baseline, optimized, 8, a, b)
    assert (optimized[2] >= 0).all() and (
        optimized[2] < ((pos + 1) // ratio)[:, None]
    ).all()
    # Sorting positions can exaggerate a one-entry change. Count set overlap.
    ref_ids = baseline[2]
    found = torch.searchsorted(ref_ids, optimized[2]).clamp_max(K - 1)
    print(
        "topk_overlap", (ref_ids.gather(1, found) == optimized[2]).float().mean().item()
    )
    left = bench(lambda: a.topk(K, sorted=False).indices)
    right = bench(lambda: split_topk(a, K))

    def values(result):
        return a.gather(1, result[2]).sort().values

    report("selection_only", left, right, 8, values(left), values(right))
    torch.testing.assert_close(values(left), values(right), rtol=0, atol=0)
    del results, b
    a = None

    # Identical selections isolate gather/rebasing from score tie breaking.
    window = 128
    swa = rand(n + window, 1, 512)
    kv = rand(pages, page * 512)
    sw = (pos - cached)[:, None] + 1 + torch.arange(window, device="cuda") + length
    combined = torch.cat([baseline[2], sw.int()], 1)
    lens = table.new_full((rows,), K + window)
    query = rand(rows, args.attn_heads, 512)

    def attention(compact):
        selected, idx = compact_gather(ids, combined, K) if compact else (ids, combined)
        workspace = kv.new_empty((selected.numel() + swa.shape[0], 1, 512))
        gather_k_cache_paged(kv, selected, page, workspace[: selected.numel()])
        workspace[selected.numel() :].copy_(swa)
        return flash_mla_sparse_fwd(
            q=query,
            kv=workspace,
            indices=idx.unsqueeze(1),
            sm_scale=512**-0.5,
            d_v=512,
            attn_sink=None,
            topk_length=lens,
        )[0]

    left = bench(lambda: attention(False))
    right = bench(lambda: attention(True))
    report("gather+flashmla", left, right, 40, left[2], right[2])
    torch.testing.assert_close(left[2], right[2])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round2",
        action="store_true",
        help="CP indexer and HC A/B on live and boundary shapes",
    )
    parser.add_argument("--cp", type=int, nargs="+", default=[8, 1], choices=[1, 8])
    parser.add_argument("--heads", type=int, default=32, choices=[16, 32, 64])
    parser.add_argument("--attn-heads", type=int, default=64)
    parser.add_argument("--ratio", type=int, default=1, choices=[1, 2])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    os.environ["SGLANG_DSV4_INDEX_CACHE_TYPE"] = "fp4"
    if args.round2:
        os.environ["ELASTIC_PREFILL_INDEXER_FUSED"] = "1"
    torch.cuda.set_device(0)
    torch.manual_seed(1214)
    print(
        torch.cuda.get_device_name(0),
        args,
        "baseline fused",
        os.getenv("ELASTIC_PREFILL_INDEXER_FUSED", "0"),
    )
    for cp in args.cp:
        if args.round2:
            for bs, n, cached in [
                (1, 1315, 176128),
                (4, 2458, 374016),
                (2, 300, 176128),
                (5, 8192, 374016),
            ]:
                run(args, n, cached, cp, bs)
            continue
        for n, cached in SHAPES:
            run(args, n, cached, cp)


if __name__ == "__main__":
    main()
