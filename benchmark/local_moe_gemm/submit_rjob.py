"""Submit one isolated H200 GEMM rjob from dev-h; describe by default."""

import argparse
import json
import subprocess
from pathlib import Path

IMAGE = "registry.h.pjlab.org.cn/ailab-dataprojects/deepseek-sglang@sha256:9f1d906c44bc672a27187f5713027e61da44cd9cefd24646bbd025fa0d9d3b7d"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    if not a.root.is_absolute() or not all(
        (a.root / f).is_file() for f in ["run_rjob.py", "bench_gemm_candidates.py"]
    ):
        p.error("Require existing scripts on mounted GPFS")
    command = [
        "rjob",
        "submit",
        "--name",
        a.name,
        "--namespace",
        "ailab-dataprojects",
        "--charged-group",
        "dataprojects_gpu_pool",
        "--image",
        IMAGE,
        "--replicas",
        "1",
        "--cpu",
        "8",
        "--memory",
        "32768",
        "--gpu",
        "1",
        "--preemptible",
        "best-effort",
        "--restart-policy",
        "never",
        "--auto-delete-duration",
        "24h",
        "--mount",
        "gpfs://gpfs2/xyz-data-share:/mnt/shared-storage-gpfs2/xyz-data-share",
        "--",
        "/opt/sglang/bin/python3",
        "-u",
        str(a.root / "run_rjob.py"),
        "--root",
        str(a.root),
    ]
    print(json.dumps({"command": command, "apply": a.apply}, indent=2), flush=True)
    if a.apply:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
