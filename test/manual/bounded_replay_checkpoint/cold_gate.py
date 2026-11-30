"""Collect cold requests on an isolated PD router; compare interleaved A/B/A arms.

This script never starts/stops models or changes routes. Prefill capture records
must come from the isolated probe proxy, not Decode's combined cache accounting.
"""

import argparse
import concurrent.futures
import json
import random
import statistics
import time
import urllib.request
import uuid
from pathlib import Path


def request(url, data=None):
    req = urllib.request.Request(
        url,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=600
    ) as response:
        return json.load(response)


def collect(args):
    if not args.isolated:
        raise ValueError("An isolated PD endpoint is required; do not use production")
    snapshots = [request(url) for url in [args.prefill_info, *args.decode_info]]
    for snapshot in snapshots:
        config = snapshot.get("server_args", snapshot)
        assert config["enable_decoder_swa_bounded_replay"] is True
        options = config.get("unified_cache_external_linker_config") or {}
        if isinstance(options, str):
            options = json.loads(options)
        assert options.get("restore_bounded_replay_checkpoint", False) == (
            args.arm == "candidate"
        )
    snapshots = [
        {
            name: snapshot.get("server_args", snapshot).get(name)
            for name in (
                "disaggregation_mode",
                "enable_decoder_swa_bounded_replay",
                "chunked_prefill_size",
                "tp_size",
                "mem_fraction_static",
            )
        }
        for snapshot in snapshots
    ]
    run = str(uuid.uuid4())

    def invoke(n, label, warmup=False):
        rid = run + "/" + label
        rng = random.Random(rid)
        tokens = [rng.randrange(1000, 60000) for _ in range(n)]
        started = time.monotonic()
        result = request(
            args.endpoint.rstrip("/") + "/generate",
            {
                "input_ids": tokens,
                "rid": rid,
                "cache_salt": rid,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 1,
                    "ignore_eos": True,
                },
                "stream": False,
            },
        )
        completed_at = time.monotonic()
        elapsed = completed_at - started
        assert len(result["output_ids"]) == 1
        capture = None
        for _ in range(200):
            for line in args.capture_log.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("rid") == rid and row.get("http") == 200:
                    capture = row
            if capture:
                break
            time.sleep(0.05)
        assert capture, "Missing independent Prefill capture"
        meta = capture["meta"]
        assert meta["cached_tokens"] == 0, "Arm is not cold"
        assert meta["prefill_latency"] > 0
        return {
            "n": n,
            "rid": rid,
            "warmup": warmup,
            "wall_seconds": elapsed,
            "completed_at": completed_at,
            "cached_tokens": meta["cached_tokens"],
            "prefill_seconds": meta["prefill_latency"],
        }

    serial = []
    # Include alignment-sensitive lengths where expanding lookup adds a page.
    for n in (4096, 8192, 32768, 8216):
        for i in range(args.repetitions + 1):
            serial.append(invoke(n, f"serial/{n}/{i}", i == 0))
    bursts = []
    for i in range(args.repetitions + 1):
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            rows = list(
                pool.map(lambda j: invoke(8192, f"burst/{i}/{j}", i == 0), range(8))
            )
        elapsed = max(row["completed_at"] for row in rows) - started
        bursts.append(
            {"warmup": i == 0, "input_tokens_per_second": 65536 / elapsed, "rows": rows}
        )
    return {
        "arm": args.arm,
        "bounded_replay": True,
        "snapshots": snapshots,
        "run": run,
        "serial": serial,
        "bursts": bursts,
    }


def compare(baseline, candidate, rollback):
    arms = (baseline, candidate, rollback)
    assert [a["arm"] for a in arms] == ["baseline", "candidate", "rollback"]
    for arm in arms:
        assert arm["bounded_replay"] is True
        rows = arm["serial"] + [row for burst in arm["bursts"] for row in burst["rows"]]
        assert all(row["cached_tokens"] == 0 for row in rows)
        assert sum(not b["warmup"] for b in arm["bursts"]) >= 7
    ratios = {}
    for n in (4096, 8192, 32768, 8216):
        medians = []
        for arm in arms:
            rows = [
                r["prefill_seconds"]
                for r in arm["serial"]
                if r["n"] == n and not r["warmup"]
            ]
            assert len(rows) >= 7 and all(v > 0 for v in rows)
            medians.append(statistics.median(rows))
        ratios[str(n)] = medians[1] / min(medians[0], medians[2])
    tps = [
        statistics.median(
            b["input_tokens_per_second"] for b in a["bursts"] if not b["warmup"]
        )
        for a in arms
    ]
    throughput_ratio = tps[1] / max(tps[0], tps[2])
    return {
        "cold_latency_ratios": ratios,
        "cold_throughput_ratio": throughput_ratio,
        "cold_gate": max(ratios.values()) <= 1 and throughput_ratio >= 1,
        "production_approved": False,
        "note": "Cold gate only; GPU state correctness, warm/mixed load and repeatability remain mandatory.",
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("collect")
    run.add_argument("--isolated", action="store_true")
    run.add_argument("--endpoint", required=True)
    run.add_argument("--prefill-info", required=True)
    run.add_argument("--decode-info", action="append", required=True)
    run.add_argument("--capture-log", type=Path, required=True)
    run.add_argument(
        "--arm", choices=("baseline", "candidate", "rollback"), required=True
    )
    run.add_argument("--repetitions", type=int, default=7)
    run.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("compare")
    for name in ("baseline", "candidate", "rollback"):
        check.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        assert args.repetitions >= 7
        result = collect(args)
        args.output.write_text(json.dumps(result, indent=2))
    else:
        result = compare(
            *(
                json.loads(getattr(args, name).read_text())
                for name in ("baseline", "candidate", "rollback")
            )
        )
    print(
        json.dumps(
            result
            if args.command == "compare"
            else {"arm": result["arm"], "output": str(args.output)}
        )
    )
    if args.command == "compare" and not result["cold_gate"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
