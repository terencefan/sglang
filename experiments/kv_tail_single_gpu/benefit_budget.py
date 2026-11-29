"""Conditional tail-recompute budget; never substitutes client usage for KV hits."""

import argparse
import json
import math
from pathlib import Path


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(len(values) * q) - 1)] if values else 0


def analyze(rows, frontier_alignment=2, min_tail_tokens=128):
    pairs = []
    for r in rows:
        p, d, n = (
            r[k]
            for k in (
                "previous_prompt_tokens",
                "previous_output_tokens",
                "next_prompt_tokens",
            )
        )
        if not r.get("length_compatible") or d < 1 or n < p + d:
            continue
        # Final sampled token has no target KV in the ordinary decode contract.
        computed = p + d - 1
        base = computed // 256 * 256
        frontier = computed // frontier_alignment * frontier_alignment
        saved_decode = max(0, frontier - max(p, base)) if frontier - base >= min_tail_tokens else 0
        incremental = n - base
        pairs.append(
            {
                "saved": saved_decode,
                "incremental": incremental,
                "logical_prompt": n,
                "prior_decode": d,
            }
        )
    saved = [r["saved"] for r in pairs]
    total = sum(saved)
    incremental = sum(r["incremental"] for r in pairs)
    return {
        "conditional_only": True,
        "frontier_alignment": frontier_alignment,
        "min_tail_tokens": min_tail_tokens,
        "assumptions": [
            "Exact outgoing token prefix",
            "All complete-page checkpoints available",
            "Last sampled token has no computed KV",
            "All tail objects resident, ready and compatible",
            "Tail loss only; not all D-origin misses",
        ],
        "pairs": len(pairs),
        "additional_reusable_decode_tokens": total,
        "mean_saved_tokens_per_pair": total / len(pairs),
        "saved_tokens_p50": quantile(saved, 0.5),
        "saved_tokens_p95": quantile(saved, 0.95),
        "zero_gain_pairs": sum(x == 0 for x in saved),
        "prior_decode_tokens": sum(r["prior_decode"] for r in pairs),
        "fraction_of_prior_decode": total / sum(r["prior_decode"] for r in pairs),
        "fraction_of_logical_prompt": total / sum(r["logical_prompt"] for r in pairs),
        "hypothetical_aligned_baseline_incremental_tokens": incremental,
        "fraction_of_hypothetical_incremental_work": total / incremental,
        "non_predictions": [
            "Token fractions are not measured recompute",
            "Token fractions do not predict GPU time, TTFT or serving throughput",
            "Incremental denominator assumes all preceding aligned KV hits; live hit telemetry is missing",
        ],
        "effective_ready_hit_scenarios": [
            {"probability": h, "expected_saved_tokens_per_pair": total / len(pairs) * h}
            for h in (0.25, 0.5, 0.75, 1)
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pairs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = analyze(
        [json.loads(line) for line in a.pairs.read_text().splitlines() if line.strip()]
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
