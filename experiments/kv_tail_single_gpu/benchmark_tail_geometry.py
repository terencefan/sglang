"""Measure conservative target-tail staging on synthetic buffers of model geometry.

Real CUDA + local Mooncake TCP. Does not load weights, run model attention,
exercise cross-host RDMA, or predict end-to-end serving performance.
"""

import hashlib
import json
import os
import statistics
import time
import uuid
from dataclasses import replace
from pathlib import Path

import torch
from mooncake.store import MooncakeDistributedStore
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.mem_cache.experimental_tail_bundle import (
    TailIdentity,
    encode_bundle,
    lookup_bundle,
    publish_bundle,
)
from sglang.srt.mem_cache.experimental_tail_rows import (
    snapshot_packed_rows,
    restore_packed_rows,
)

out = Path(os.environ["KV_TAIL_OUTPUT"])
frontier = 995
specs = []
for layer in range(40):
    specs.append((f"swa/{layer}", tuple(range(frontier - 128, frontier)), 256))
for layer, ratio in [(2, 2), (8, 2), (14, 2), (20, 1)]:
    specs.append(
        (f"kv/{layer}", tuple(range(768 + ratio - 1, frontier, ratio)), 256 // ratio)
    )
regions = []
for name, positions, page in specs:
    source = torch.randint(
        0, 256, (8, KVLayout.V4.page_bytes(page)), dtype=torch.uint8, device="cuda"
    )
    target = torch.full_like(source, 193)
    sl = torch.arange(121, 121 + len(positions), device="cuda", dtype=torch.int64)
    dl = torch.arange(381, 381 + len(positions), device="cuda", dtype=torch.int64)
    regions.append((name, positions, page, source, target, sl, dl))
extras = {}
for layer, ratio in [
    (2, 2),
    (8, 2),
    (14, 2),
    (20, 1),
    (24, 1),
    (28, 1),
    (32, 1),
    (36, 1),
]:
    count = len(range(768 + ratio - 1, frontier, ratio))
    extras[f"index/{layer}"] = torch.randint(
        0, 256, (count, 68), dtype=torch.uint8, device="cuda"
    )
for layer in (2, 8, 14):
    extras[f"pair/{layer}"] = torch.randn(1, 1024, device="cuda").view(torch.uint8)

client = MooncakeDistributedStore()
assert (
    client.setup(
        "127.0.0.1",
        "P2PHANDSHAKE",
        128 << 20,
        32 << 20,
        "tcp",
        "",
        os.environ["KV_TAIL_MOONCAKE_MASTER"],
    )
    == 0
)
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
records = []
for iteration in range(4):
    torch.cuda.synchronize()
    start = time.perf_counter()
    snapshots = {}
    payload = {}
    for name, positions, page, source, target, sl, dl in regions:
        snap = snapshot_packed_rows(
            source, sl, positions=positions, frontier=frontier, page_size=page
        )
        snapshots[name] = snap
        payload[name] = snap.data
    for name, data in extras.items():
        payload[name] = data.cpu().numpy().tobytes()
    staged = time.perf_counter()
    identity = TailIdentity(
        h("model-geometry-fixture-not-weighted"),
        h("v4-fp4index-fp32pair"),
        h(str(uuid.uuid4())),
        h("synthetic-prefix"),
        frontier,
    )
    required = frozenset(payload)
    blob_bytes = len(encode_bundle(identity, payload, required=required))
    assert publish_bundle(client, identity, payload, required=required, enabled=True)
    stored = time.perf_counter()
    result = lookup_bundle(
        client, identity, required=required, ready_aligned_prefix=768, enabled=True
    )
    fetched = time.perf_counter()
    assert result == payload
    for name, positions, page, source, target, sl, dl in regions:
        target.fill_(193)
        ready = restore_packed_rows(
            replace(snapshots[name], data=result[name]),
            target,
            dl,
            positions=positions,
            frontier=frontier,
            page_size=page,
        )
        if ready:
            ready.synchronize()
    restored = time.perf_counter()
    for name, positions, page, source, target, sl, dl in regions:
        got = snapshot_packed_rows(
            target, dl, positions=positions, frontier=frontier, page_size=page
        )
        assert got.data == payload[name]
    records.append(
        {
            "stage_ms": (staged - start) * 1e3,
            "encode_and_put_ms": (stored - staged) * 1e3,
            "get_decode_ms": (fetched - stored) * 1e3,
            "restore_target_kv_swa_ms": (restored - fetched) * 1e3,
            "components": len(payload),
            "payload_bytes": sum(map(len, payload.values())),
            "blob_bytes": blob_bytes,
        }
    )
    print(json.dumps(records[-1]), flush=True)
result = {
    "synthetic_model_geometry": True,
    "real_weights_loaded": False,
    "network": "localhost TCP",
    "frontier": frontier,
    "tail_tokens": frontier % 256,
    "records": records,
    "warm_median": {
        key: statistics.median(r[key] for r in records[1:]) for key in records[0]
    },
    "limitations": [
        "No serving integration or allocator ownership check",
        "Indexer and pair transport measured as bytes only; GPU pair continuation separately tested",
        "SWA staging conservatively includes all 40 target layers; draft/replay side state not included",
        "Host staging correctness prototype, not optimized transport",
        "No cross-host RDMA or full-model performance claim",
    ],
}
(out / "tail-geometry-bench.json").write_text(json.dumps(result, indent=2))
