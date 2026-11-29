# Single GPU tail-state experiment

2026-11-29 submission to H ailab-dataprojects, project-private dataprojects_gpu,
private-machine=project, 1 GPU / 8 CPU / 32768 MiB. Existing online 1P2D untouched.
Image pinned to deployed serving runtime for comparison; no runtime upgrade.

GPFS root: /mnt/shared-storage-gpfs2/xyz-data-share/xyz-model-service/benchmark/experiments/kv-tail-single-gpu-20261129-r1
Source snapshot: git 01e07bd445 plus experimental_tail_state.py and its tests.
Suite: CPU state contracts, real GPU fused compressor baseline, packed SWA copy.
This initial suite does NOT constitute partial-tail end-to-end reuse acceptance.
Runtime limited to 3600s, exits automatically; results/ contains logs, JUnit,
exit-code and _SUCCESS/_FAILED. GPU allocation released on process exit.

First request kv-tail1-dp1129-8527961 stopped to correct private-machine selector.
Current request: kv-tail1-dp1129b-48722219. Created 2026-11-29 09:35:48 CST.
Initial attempt rejected by quota admission (requested 9 GPUs vs private limit 8).
Keep only current request pending; do not release production resources.

User correction at 09:36 CST: use data projects PUBLIC pool and highest priority.
Stopped private request kv-tail1-dp1129b-48722219.
Current request kv-tail1-dppub1129-98298107, charged-group=dataprojects_gpu_pool,
private-machine=no, priority=9 (CLI maximum), unchanged 1 GPU / 8 CPU / 32 GiB.

Round 1 completed successfully on H200: CPU 11 passed; compressor 4 passed + 4
subtests; window-copy 4 passed + 90 subtests. Output results/_SUCCESS, exit 0.
Round 2: kv-tail2-dppub1129-36634584, public pool priority 9, results-r2/.
Adds real ratio-2 fused compressor continuation after request-slot relocation:
GPU snapshot, CPU serialized snapshot, cross-stream restore; each compares packed
KV and index bytes with uninterrupted execution and checks missing-state control.
Not yet full L3 key identity / KV/SWA atomic checkpoint / DSpark engine acceptance.

Round 2 repeated the baseline successfully but new-test collection failed because
pytest importlib mode does not expose sibling modules on sys.path. No GPU
continuation result was produced. Corrected fixture loading with explicit local
importlib file loading. Round 3 kv-tail3-dppub1129-6511102 reruns CPU contracts and
only new GPU continuation tests (no unnecessary unchanged baseline repetition).
Results stored separately in results-r3/; public priority remains 9.

Round 3 PASS on NVIDIA H200, torch 2.14.1+cu130. CPU contracts 11 passed in
1.75s; real GPU continuation 3 passed in 38.17s. All three transports matched
uninterrupted packed KV/index bytes exactly; missing-state controls differed.
Succeeded with active=0; results-r3/_SUCCESS and exit-code=0 verified locally.
Coverage is ratio-2 single-step continuation, ring allocated under non-spec config;
production DSpark target-verify acceptance and complete L3/SWA transaction remain
unverified. No serving callsite added, no end-to-end throughput claim.
