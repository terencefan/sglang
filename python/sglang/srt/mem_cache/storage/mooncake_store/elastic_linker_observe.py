"""Observe real native Linker queues; never synthesize zero when a rank is missing."""
import json
import os
from pathlib import Path
import threading
import time


def start_observer(linker) -> None:
    run_root = os.environ.get("MUXI_RUN_ROOT")
    if not run_root:
        return
    root = Path(run_root) / "linker-io"
    root.mkdir(exist_ok=True)
    pid = os.getpid()
    ticks = Path("/proc/self/stat").read_text().split()[21]
    rank = int(linker.load_thread.name.rsplit("tp", 1)[1])
    target = root / f"{pid}-{id(linker)}.json"

    def sample():
        while True:
            try:
                row = {
                    "timestamp": time.time(),
                    "pid": pid,
                    "start_ticks": ticks,
                    "tp_rank": rank,
                    "pending_loads": len(linker.pending_loads),
                    "load_tasks": linker.load_queue.unfinished_tasks,
                    "offload_tasks": linker.offload_queue.unfinished_tasks,
                    "pending_load_results": linker.completed_loads.qsize(),
                    "pending_offload_results": linker.offload_results.qsize(),
                }
                temporary = target.with_suffix(".pending")
                temporary.write_text(json.dumps(row))
                temporary.replace(target)
            except Exception:
                pass
            time.sleep(0.5)

    threading.Thread(target=sample, name="elastic-linker-observer", daemon=True).start()
