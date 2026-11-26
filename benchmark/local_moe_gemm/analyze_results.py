"""Summarize paired isolated measurements; never writes a serving tactic cache."""

import argparse
import json
import random
import statistics
from pathlib import Path


def summarize(rows):
    cases = []
    for row in rows:
        if not row.get("passed"):
            cases.append(
                {k: row.get(k) for k in ("rows", "distribution", "tactics", "error")}
            )
            continue
        for policy, timing in row["timing"].items():
            candidate = timing["samples_ms"]
            baseline = timing["baseline_samples_ms"]
            if len(candidate) != len(baseline) or len(candidate) < 3:
                raise ValueError("Need matching paired measurements")
            if any(x <= 0 for x in candidate + baseline):
                raise ValueError("GPU timings must be positive")
            ratios = [b / c for b, c in zip(baseline, candidate, strict=True)]
            rng = random.Random(20261126)
            boot = sorted(
                statistics.median(rng.choices(ratios, k=len(ratios)))
                for _ in range(1000)
            )
            low, high = boot[24], boot[974]
            cases.append(
                {
                    "rows": row["rows"],
                    "distribution": row["distribution"],
                    "tactics": row["tactics"],
                    "reference_tactics": row["reference_tactics"],
                    "policy": policy,
                    "candidate_median_ms": statistics.median(candidate),
                    "baseline_median_ms": statistics.median(baseline),
                    "paired_speedup": statistics.median(ratios),
                    "exploratory_bootstrap_interval": [low, high],
                    "clears_2pct_screen": low > 1.02,
                    "same_as_reference": row["tactics"] == row["reference_tactics"],
                    "relative_rmse": row["relative_rmse"],
                    "bitwise_equal": row["bitwise_equal"],
                }
            )
    return {
        "scope": "Synthetic single-GPU EP-shard measurements; not an eight-GPU or model-quality acceptance",
        "interval_limit": "Exploratory paired bootstrap; GPU samples may be autocorrelated",
        "cases": cases,
        "next_gate": "Repeat winners on captured or representative routing, then fixed-token/model and EP8 validation. No automatic deployment.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = summarize(json.loads(a.results.read_text()))
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    for c in report["cases"]:
        if "policy" in c:
            print(
                c["rows"],
                c["distribution"],
                c["tactics"],
                c["policy"],
                f"{c['candidate_median_ms']:.4f}ms",
                f"speedup={c['paired_speedup']:.3f}",
                f"screen={c['clears_2pct_screen']}",
            )
        else:
            print("REJECTED", c)


if __name__ == "__main__":
    main()
