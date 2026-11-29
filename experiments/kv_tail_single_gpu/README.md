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

Extended validation on 2026-11-29:
- Round 4 kv-tail4-dppub1129-75851119: 15 GPU continuation cases passed,
  including target verify width 6 / accepted 1..6 at both pair parities.
- Round 5 real Mooncake put/get passed, but deletion was refused by a read lease;
  test was corrected to respect the lease instead of bypassing it.
- Round 6 kv-tail6-dppub1129-90099436: actual Mooncake TCP put/get, lease-aware
  deletion and GPU continuation passed. Synthetic 55-component geometry staging
  measured 8.50 ms capture / 8.74 ms restore; this overcounted independent index
  storage (8 query sources, but only 4 stored K sources).
- Round 7 all actual-pool transport checks passed, continuation byte comparison
  exposed different uninitialized V4 padding. No defined data bytes are excluded.
- Round 8 kv-tail8-dppub1129-22552712: 40 SWA + 4 KV + 4 index actual pools,
  valid tails 2/126/128/254, restored continuation passed for every defined byte.
- Round 9 kv-tail9-dppub1129-27275391: aggregate D2H/H2D paths match reference
  exactly for all 48 transported pools. Warm medians: capture 10.94 -> 2.89 ms,
  restore 10.53 -> 2.90 ms, target payload 3,404,100 bytes. Four samples only;
  this is not full-model serving performance or cross-host network latency.

Serving integration is opt-in via SGLANG_EXPERIMENTAL_EVEN_TAIL_MODE:
- off (default): old path.
- canary_shadow: explicit even-tail-canary- salts capture/probe but credit zero.
- canary_restore: same explicit salts may restore tails >=128 into one new private
  FULL and SWA page; even-tail-canary-shadow- salts stay observation-only.
- ordinary requests never take the experimental path. No general production
  mode is enabled. Text-only, no session or embedding/position override.
The even computed frontier omits unfinished pair state. Physical pages remain256.
Local/peer failure frees only new pages before retaining the aligned baseline.
Request lifetime, admission accounting, and actual forward inputs still require
online canary acceptance. Prefill and Decode have NOT been restarted yet.

Conditional first-slice budget on12610 historical pairs: 1,093,985 additional
D tokens, average86.76/pair, equal9.60% of previous output and10.62% of a
hypothetical perfectly aligned incremental-prefill baseline. Exact token identity,
ready objects and all preceding aligned hits are assumptions, not observations.
