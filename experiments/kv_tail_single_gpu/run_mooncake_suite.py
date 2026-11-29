"""Bounded localhost Mooncake transport fixture; never touches production L3."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

out = Path(os.environ["KV_TAIL_OUTPUT"])
master_bin = shutil.which("mooncake_master")
if not master_bin:
    raise RuntimeError("pinned runtime lacks mooncake_master")
ports = []
for _ in range(2):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
log = (out / "mooncake-master.log").open("w")
master = subprocess.Popen(
    [master_bin, "--port", str(ports[0]), "--metrics_port", str(ports[1])],
    stdout=log,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
try:
    deadline = time.monotonic() + 30
    while True:
        if master.poll() is not None:
            raise RuntimeError("isolated Mooncake master exited; inspect its log")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", ports[0])) == 0:
                break
        if time.monotonic() > deadline:
            raise TimeoutError("isolated Mooncake master did not listen")
        time.sleep(0.2)
    env = {
        **os.environ,
        "KV_TAIL_MOONCAKE_MASTER": f"127.0.0.1:{ports[0]}",
        "MC_MS_AUTO_DISC": "0",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "test/registered/attention/unittests/dsv4/test_dsv41_tail_state.py",
            "-k",
            "mooncake",
            f"--junitxml={out / 'mooncake-continuation.xml'}",
        ],
        env=env,
        timeout=300,
    )
    (out / "mooncake-transport.json").write_text(
        json.dumps(
            {
                "isolated": True,
                "transport": "tcp-localhost",
                "end_to_end_pd": False,
                "returncode": result.returncode,
            },
            indent=2,
        )
    )
    if result.returncode == 0:
        subprocess.run(
            [
                sys.executable,
                "experiments/kv_tail_single_gpu/benchmark_tail_geometry.py",
            ],
            env=env,
            check=True,
            timeout=180,
        )
    sys.exit(result.returncode)
finally:
    if master.poll() is None:
        os.killpg(master.pid, signal.SIGTERM)
        try:
            master.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(master.pid, signal.SIGKILL)
            master.wait(timeout=10)
    log.close()
