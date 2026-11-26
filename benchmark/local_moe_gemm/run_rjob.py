"""Bounded isolated rjob entrypoint; writes application-owned terminal markers."""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    out = root / "output"
    out.mkdir(exist_ok=False)
    stop = threading.Event()
    samples = []

    def collect():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=uuid,name,utilization.gpu,memory.used,power.draw,clocks.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                )
                samples.append({"at": time.time(), "csv": raw.strip()})
            except Exception as exc:  # noqa: BLE001 - preserve telemetry failures
                samples.append({"at": time.time(), "error": str(exc)})
            stop.wait(1)

    started = time.time()
    manifest = {
        "started_at": started,
        "hostname": os.uname().nodename,
        "scope": "single allocated H200, synthetic MXFP4 per-EP-shard fixture; no online endpoint or model launch",
        "sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in root.glob("*.py")
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    worker = threading.Thread(target=collect, daemon=True)
    worker.start()
    try:
        command = [
            sys.executable,
            "-u",
            str(root / "bench_gemm_candidates.py"),
            "--run-on-idle-gpu",
            "--out",
            str(out / "bench"),
            "--repeats",
            "31",
        ]
        with (out / "benchmark.log").open("w") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=False
            )
        if result.returncode:
            raise RuntimeError(
                f"Benchmark exited {result.returncode}; see benchmark.log"
            )
        finished = json.loads((out / "bench/finished.json").read_text())
        summary = {
            "finished_at": time.time(),
            "elapsed_seconds": time.time() - started,
            "benchmark": finished,
            "scope": manifest["scope"],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        (out / "_SUCCESS").write_text(datetime.datetime.now(datetime.UTC).isoformat())
        print("GEMM_RJOB_SUCCESS", json.dumps(summary), flush=True)
    except BaseException as exc:
        failure = {
            "at": time.time(),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        (out / "error.json").write_text(json.dumps(failure, indent=2))
        (out / "_FAILED").write_text(str(exc))
        print("GEMM_RJOB_FAILED", repr(exc), flush=True)
        raise
    finally:
        stop.set()
        worker.join(timeout=8)
        (out / "gpu-samples.json").write_text(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
