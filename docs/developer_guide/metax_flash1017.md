# MetaX C550 Flash 1017 integration

This branch tracks MetaX-specific changes for DeepSeek V4.1 Flash 1017.
It is independent of the H200 production integration branch. Deployment and
orchestration live in the deployment repository, rather than in SGLang.

## Engram mapped host memory

MetaX PyTorch retains `torch.cuda`, but its runtime exports
`libmcruntime.so` and `mcHostGetDevicePointer`. A registered host pointer must
be translated to its device-visible address before a GPU kernel reads it.
Returning the original CPU pointer is not sufficient.

The vendor SGLang 0.5.21 / MACA 3.10.0.8 dsv41 image failed during Engram
construction because its MACA branch requested `libcuda.so` and
`cudaHostGetDevicePointer`. The bounded vendor-image fix replaces that
library/symbol pair. The main-branch implementation in this PR instead adds
MACA translation alongside the existing CUDA and HIP paths.

The CUDA-driver-based host-read sorting heuristic is bypassed on MACA,
matching the conservative HIP behavior. This does not claim an optimized
host-read ordering or ATS support on MetaX.

CPU regression command:

```bash
python3 test/registered/unit/layers/test_engram_maca_host_memory.py
```

Hardware verification on a MACA device:

```bash
MACA_PATH=/opt/maca python3 test/manual/layers/verify_maca_engram_host_pointer.py
```

The hardware check registers a host allocation, obtains its MACA device
address, and reads all 128 int32 elements with a GPU Triton kernel. It checks
numerical equality and unregisters the allocation afterwards. This is a
small-buffer ABI and GPU-read check, not a full-model acceptance result.

## Checkpoint 1 target

- One Prefill instance and one Decode instance, each using eight C550 cards.
- Preserve packed FP4 experts and keep one Engram host table per node.
- DSpark gamma 6 with verify window 7.
- RDMA P/D KV transfer.
- Mooncake Direct Linker, no independent L2 cache, 512 GiB Store DRAM per node,
  single replica and SSD offload disabled.
- Sixteen complete DeepSWE thinking/max rollout trials through an isolated
  internal endpoint.

The vendor-image backport has completed full model loading and baseline short
generation. Framework-branch hardware execution, joint speculative decoding,
P/D KV transfer, L3 cache restore and rollout acceptance remain pending. The PR stays draft until those results
are recorded. No throughput, latency SLA, or complete MetaX support is claimed
from the pointer test alone.

## Shared host tables on a dedicated tmpfs

`SGLANG_ENGRAM_HOST_SHARED_DIRECTORY` optionally places the shared table backing
on an operator-provided directory, using a mode-0600 temporary file which is
immediately unlinked. The default remains memfd.
The configured directory must permit file creation and be accessible to the
owner rank. Failure is fatal; it does not silently fall back to memfd.
TP peers still open the same owner descriptor through `/proc`, preserving one
shared physical table and the existing PID-namespace requirement.

On the tested Linux 5.15 host, an isolated mount namespace with a dedicated
`tmpfs` mounted using `huge=always` produced fully huge-page-backed shared test
mappings even though the host's global shmem policy was `never`. This does not
require changing host-wide THP settings. An operator must provision that mount
before launching the model and verify huge-page backing from `smaps`.
The new CPU tests check descriptor sharing and explicit-directory failures;
they do not prove huge pages, full-size MACA registration, or model acceptance.

## Experimental shared row registration

For MACA CPU tables with per-node replication, setting
`SGLANG_ENGRAM_HOST_REGISTER_SHARDS=1` keeps the single shared CPU backing while
registering only each TP rank's weight and scale rows. It reuses the owned-row
gather and TP all-reduce lookup path. This adds a collective compared with
independent full-table reads, so latency and throughput require measurement.
The opt-in mode rejects DP attention and context parallelism beyond one.
Scheduler host-row staging is disabled for this mode because its pointers cover
only the local shard. Existing behavior remains the default.

The registration helper rounds ranges to pages, merges overlaps, preserves
mapped-device offsets, and rolls back completed registrations on failure.
The CPU checks cover these boundaries. The hardware check requires eight idle,
allocated MACA GPUs:

```bash
MACA_PATH=/opt/maca python3 test/manual/layers/verify_maca_shared_host_shards.py
```

The hardware check uses one shared file and validates 2048 reconstructed
integer-derived BF16 elements per rank after GPU gather and all-reduce.
It does not validate full-size FP8 table contents or complete model generation.
A vendor-image trial has completed full checkpoint loading with this approach;
first-generation correctness and the full checkpoint-1 acceptance remain pending.

## Dense FP8 on C550

`SGLANG_METAX_FP8_BF16_DOT=1` is an explicit MACA-only opt-in for the Triton
block-scaled GEMM selected by `--fp8-gemm-backend triton`. FP8 weights remain
packed in memory. Each loaded tile converts to BF16 before the dot, with FP32
accumulation and the original block scales. This is BF16 arithmetic, not native
FP8 compute, and no speedup is claimed. NVIDIA and the default path are unchanged.

In the vendor image, native FP8 Triton compilation failed, and bypassing the
MCTlass architecture guard gave incorrect results with nonuniform scales. The
BF16-dot adaptation passed five random block-32 cases, including M1/N1536/K7168.
Run the portable hardware check against the checked-out branch before treating
those vendor-image observations as branch-level hardware verification:

```bash
SGLANG_METAX_FP8_BF16_DOT=1 python3 test/manual/layers/verify_maca_fp8_block_gemm.py \
  --model-path /path/to/local/model
```

The DeepGEMM normal-dispatch consumer reads named fields rather than assuming
five tuple entries. The vendor image also requires a dispatcher layout adapter:
its seven-field producer pre-permutes rows which DeepGEMM would scatter again.
That vendor-only adapter is maintained with the deployment, because this fork's
producer already emits raw rows. A GPU identity scatter/gather check passed on
two random input sizes; complete MoE execution and model generation remain
unverified at this point.

## Experimental selected-expert FP4 staging

`SGLANG_METAX_SELECTED_EXPERT_FP32=1` is a MACA-only opt-in for packed FP4
contiguous DeepGEMM experts. It requires `SGLANG_METAX_MCCL_COMBINE=1`, normal
DeepEP dispatch, packed storage (`SGLANG_DSV4_FP4_DEQUANT=0`) and disabled CUDA graphs. Other platforms and the default path
continue using the original backend. This candidate has not passed full-model
or complete checkpoint acceptance.

Persistent weights remain packed. One active expert uses a temporary BF16 weight
workspace and native BF16-input, FP32-output `torch.mm`. Gate/up retains the
activation path's BF16 output; final down projection, weighted gather and MCCL
reduce-scatter stay FP32 until the combined result becomes BF16. Empty ranks
also retain FP32, so collective dtypes agree. No full BF16 expert copy is retained.
CPU routing-metadata staging synchronizes and is incompatible with graph capture.

This fork handles the down projection's independent activation scale recipe.
The helper admits activation groups32/128, raw FP32 or packed exponent scales,
and raw `[expert,N,K/32]` or unambiguous `[expert,K/32,N]` weight-scale layouts.
Unknown or ambiguous layouts fail rather than guessing. Packed/swizzled
DeepGEMM scale layouts outside these contracts are not admitted.

The helper's exact source passed160 standalone C550 GPU cases (80 unsigned and80 signed packed-weight cases) against CPU FP64,
including two output dtypes, both weight-scale layouts and both activation group
sizes. CPU tests cover explicit flags and the original wrapper call with the
flag disabled. This does not prove full fork runner, loader or model execution.
Run on a task-authorized, otherwise idle C550 with the checked-out source:

```bash
PYTHONPATH=python MACA_PATH=/opt/maca python3 test/manual/layers/verify_maca_selected_expert.py \
  --output /path/to/results-uint8.json
PYTHONPATH=python MACA_PATH=/opt/maca python3 test/manual/layers/verify_maca_selected_expert.py \
  --signed-weights --output /path/to/results-int8.json
```

`SGLANG_METAX_SELECTED_FIXED_ORDER_MM=1` optionally replaces `torch.mm` inside
this selected-expert path with fixed16x64x32 BF16 tiles below128 rows and
16x128x32 tiles for larger segments, FP32 accumulation and no split-K atomics. It defaults off and does not select the expert backend by
itself. Actual-operand tests can expose small row-permutation differences even
when same-layout `torch.mm` repetition and synthetic fixtures pass. This is a
numerical candidate, not an end-to-end determinism or throughput guarantee.

The fixed-order helper source passed80 signed packed-weight/layout cases against
CPU FP64, plus eight complete strided GEMMs with masked M/N tails, the127/128
row threshold, a conservative
FP32 forward-error bound, repeat equality and row-reversal equality. Existing
uint8/int8 helper evidence above covers the original default path. Reproduce the
fixed-order checks separately:

The wider tile's exact helper source also passed64 alternating baseline/candidate
cases across eight diagnostic GPUs, using captured128-token inputs and all48
local experts per rank. Routing, expert outputs, canonical pre-combine values
and final BF16 outputs matched the first narrow-tile result. These are paired
comparisons, not an independent full-model oracle. This earlier replay used
BF16 dispatch and omitted the model's FP8 communication quantizer; its original
capture mismatch (maximum normalized RMS about0.0275) must not be attributed to
the GEMM tile change. See the corrected FP8 dispatch control below. These
component checks do not validate this fork's complete serving model.

```bash
PYTHONPATH=python MACA_PATH=/opt/maca python3 test/manual/layers/verify_maca_selected_expert.py \
  --fixed-order-mm --signed-weights --output /path/to/fixed-order-int8.json
```

A separate vendor-image candidate passed one pair of identical1408-token,
zero-cache inputs with all64 output IDs equal, without diagnostic hooks. Real
expert replay also repeated across eight ranks. These limited vendor checks do
not validate this fork's full loader,
runner, cache-pressure recovery or complete concurrent workload. Padding NaNs
and huge finite padding values are not valid-token numerical error measurements.

A separate vendor-image backport completed eight-rank real-expert component
checks with two active experts per rank and16 tokens per rank. Warm component
medians were about4.98→2.11ms with BF16 dispatch and6.07→2.15ms with FP8 dispatch,
with independent CPU FP64 matrix/routing references. Vendor activation and FP8
quantization were shared by those references. These are component measurements,
not this fork's full-model hardware validation or a serving throughput claim.

### Bounded expert batching

`SGLANG_METAX_BATCHED_SELECTED_EXPERTS=1` additionally opts into four-expert
temporary BF16 weight staging, capped at256MiB of expert-weight workspace. It
requires the fixed-order path. Fewer than four selected experts retain the
single-expert loop. The flag defaults off; persistent weights remain packed FP4.
Activation/output buffers are separate from that weight-workspace bound.

The actual fork helper passed64 targeted C550 cases across both flag values,
one/three/four/five experts, BF16/FP32 outputs, repeats and inverse row
permutations. Six CPU source-function checks include97,656 route lists and
workspace/tile limits. The unmodified manual oracle also passed80 signed/layout
cases plus eight fixed-MM fixtures per flag through normal package imports.
Those manual fixtures select three experts, so they cover the batching fallback;
they do not replace the dedicated four/five-expert branch checks.

### Corrected FP8 dispatch replay scope

The vendor normal dispatcher quantizes BF16 input with its native128-group FP8
quantizer before DeepEP dispatch when its FP8 branch is enabled. A faithful
replay must transport the quantized tensor and scales, then pass both received
components to the native scatter path. Passing BF16 directly exercises a
different path even when expert indices and checkpoint weights are identical.

Corrected eight-rank controls using captured Prefill operands completed192
rank-cases. With the historical helper matching the capture's source hash,
Prefill normalized RMS fell from about0.0275 to at most9.05e-6; six of its32
Prefill comparisons matched the capture bitwise. The current fixed-order helper
retains a residual at most1.08e-4, and the seven-row slice at most2.10e-4. These
residuals are not bitwise full-model equivalence. Both GEMM paths also satisfied
FP32 gamma-K error bounds for128 sampled cells across32 replay operand matrices;
that narrow check is not a full-matrix oracle. The numerical inspection added
GPU/CPU transfers, so its timings are not performance evidence.

Earlier BF16-dispatch component results remain valid for their stated input
path. They do not measure the native FP8 communication path or serving
throughput. Saved Prefill slices are still proxies, not actual Decode captures.

Normal imports of the fork's package, selected-expert helper and DeepGEMM runner
module succeeded separately in the MACA image, without package stubs or added
dependencies. Actual server-argument publication still failed before expert
execution: the image lacks `flashinfer.fp4_quantization`; using its supported
FlashInfer-disable flag progressed to missing `sgl_kernel.int8_scaled_mm`.
Full fork loader/runner/model compatibility therefore remains unverified.

## Experimental intra-node combine with MCCL

The tested C550 vendor DeepEP build faults in its native intra-node combine
kernel even without model weights or Engram: eight-rank raw identity tests
failed at both 1 and 128 tokens, before expert padding or GEMM. Dispatch itself
completed. This is evidence about that tested binary/runtime combination, not
all MetaX DeepEP versions.

`SGLANG_METAX_MCCL_COMBINE=1` explicitly selects an eight-rank, intra-node-only
adapter. It retains DeepEP dispatch and its source-token metadata. Contributions
are packed by original rank/token and summed with MCCL reduce-scatter. Routing
weights are applied by the existing expert gather, once. Non-MACA and default
behavior stay unchanged; inter-node EP groups are rejected by this adapter.
P/D RDMA transfer is a separate path and is not proven by this check.

The temporary BF16 workspace is `8 * max_original_tokens * hidden_size * 2`
bytes, about 80 MiB for 1,024 tokens and hidden size 5,120, plus the result.
The metadata maximum reduction and bounds checks add synchronization. Throughput
requires measurement; this is not a native DeepEP performance claim.

On the vendor runtime, all eight ranks passed raw identity for 1/16/128 tokens
with expert alignment 1/128 (48 rank-cases, exact equality). The real expert
scatter/gather plus weighted combine passed 24 rank-cases within BF16 tolerance.
Full model warmup and generation remain under test. The portable branch check is:

```bash
MACA_LAUNCH_BLOCKING=1 python3 test/manual/layers/verify_maca_deepep_combine.py
```

## Experimental FP8 KV selected-row decode

`SGLANG_METAX_FP8_KV_BF16_WORKSPACE=1` opts MACA FP8 KV decode into a
selected-row BF16 workspace. It preserves paged quantized storage and only
expands the sparse candidates for the current query. It does not allocate a
persistent second KV pool. Supported byte layouts are V4, V41 and V41_FP4.
The path uses the installed BF16 FlashMLA sparse attention implementation,
with at most 64 query heads and head dimension 512. Invalid candidates are
masked before gathering, and empty candidate rows return zero output.

On the vendor-image backport, sixteen GPU cases compared the reader against
independent CPU byte decoding and attention against FP32 references. Cases
include variable lengths, invalid indices, extra KV, sink terms and a larger
16-query/4096-main-candidate workload. Maximum absolute attention error was
0.01031 under the test tolerance. A full-model short request subsequently
returned `4` for `2+2` with a normal stop. Longer generation is still under
validation. These are backport results, not hardware execution of this branch,
and do not establish throughput or checkpoint-1 joint acceptance.

## Experimental native paged decode radix admission

`SGLANG_METAX_DSV4_DECODE_RADIX=1` admits the dedicated MACA native paged
DeepSeek-V4 pool for decode prefix caching. The default, non-MACA devices,
other pool types, L2/SWA and other compressed model restrictions remain active.
This is admission only: it does not prove prefix transfer, indexer state or L3
restore correctness. Those require the P/D and cache-flush integration gates.

The vendor-image deployment additionally needs ratio-1/2 DirectLinker device
region assembly. Its previous assembler unconditionally accessed absent C4/C128
pools. The deployment adapter follows the image's existing low-ratio host-cache
page geometry, without allocating a host cache tier. That image-specific adapter
is maintained in the deployment repository; this framework main already has
low-ratio region assembly.

## TP-padded verify metadata

`SGLANG_METAX_PADDED_VERIFY_METADATA=1` makes uniform target-verify metadata
follow the actual padded cache-location length on MACA. TP8 can pad a logical
seven-token verify window to eight physical rows. The logical draft/verify
window remains six/seven; the padding is not an additional accepted token.
The adapter reuses the existing prefill/ragged causal expansion and its dummy
row semantics. Other platforms and ragged verify keep their existing paths.

A vendor-image GPU metadata probe covered batch sizes 1, 2, 3, 4, 8 and 16.
Every valid causal-length/request row matched the unpadded reference, while
padding matched the existing expansion kernel. Complete speculative generation
and cache restoration still require integration testing.

The same opt-in limits uniform Engram target-verify hashing to the logical
`batch_size * verify_window` rows, while retaining the physical padded output
shape. The existing kernel's `num_real` mask supplies PAD hashes for the tail
and verify does not commit history. Six vendor-image GPU cases (batch 1/2/3/4/8/16)
matched CPU hashes exactly, preserved every valid hash and left history unchanged.
This fixes a second equal-block assertion encountered after attention metadata
padding was corrected; full-model speculative acceptance remains pending.


## Low-ratio verify source rows

The same MACA verify-padding opt-in now keeps ratio-1/2 compressor writes limited
to the logical `batch_size * verify_window` tokens. The indexer retains physical
TP-padded rows and maps their tail to the final live request, matching attention
metadata. Uniform verify is covered; ragged verify, other devices and the default
path retain their existing behavior.

The following probe loaded the actual branch method, request-row helper and
field-wise slice helper with AST, then used real C550 GPU tensors while capturing
the compressor/indexer consumers. Batch sizes 1/2/3/4/8/16 passed exact routing
checks. This does not execute those consumers' GEMMs or the full branch model.
The full module also passed undefined-name checks and syntax compilation.

```bash
python3 test/manual/layers/verify_maca_low_ratio_verify_padding.py
```

## Vendor-image integration evidence

A separately versioned vendor-image backport completed real P/D short and
thinking/max requests with DSPARK gamma6/verify7. Thinking and content fields
were separated correctly. Explicit RDMA host transport plus peermem avoided the
MACA IPC mixed GPU/CPU registration failure; independent cross-node GPU data
checksums and real model KV transfer both passed. These settings are specific
to the tested Mooncake build. Registration failures must not be silently ignored.

Without an L2 pool, that image needed a Decode admission restore hook: load the
DirectLinker hit, wait for the native per-layer TP broadcast and GPU completion,
and rematch a fully resident prefix before promising its length to Prefill. This
is an image-specific deployment patch, not an implementation ported to this main
branch's request-owned cache API.

A Decode-output test used a 768-token prompt and 384 generated tokens. With
256-token pages, a 64-token suffix capped later matches at 1024 tokens, including
Decode-produced KV. After both L1 caches were flushed, restored, resident-repeat
and restored-repeat requests matched all 64 continuation tokens exactly at the
same hit length. Cold versus partial-prefill numerical differences were tracked
separately: GEMM row-count changes can affect low-precision results, and an
accepted cache-salt field did not actually isolate the tested router's cache.

A later isolated one-TiB DRAM Store test wrote 17,204 objects of 64 MiB with
one replica, observed 2,954 newly evicted keys, verified the retained payloads,
and confirmed all synthetic keys absent after scoped cleanup. Native read leases
outlived a 60-second cleanup window in an earlier failed attempt. The corrected
probe allows force-removal only of its exact known synthetic keys after its I/O
has finished, then verifies absence; the earlier failure remains recorded.

For a fixed 1,408-token diagnostic input, the cold/resident/L3 hit sequence was
0/1280/1280 before pressure and again afterward. The post-pressure cold call did
not purge the Master, so its zero hit tested actual eviction and recomputation.
Cold outputs agreed before/after pressure, and each matched resident/restore
pair agreed on all 64 output IDs. This is a limited vendor-backport cache case,
not full-context or concurrent rollout acceptance.

The full concurrent DeepSWE rollout and bounded recovery gates remain pending.
Vendor backport outcomes do not establish end-to-end hardware validation of
this fork branch, native low-precision throughput or a latency SLA.

## Verification-weighted acceptance telemetry

`sglang:spec_committed_tokens_total` and `sglang:spec_request_verifications_total`
share the KV-settlement event population. Count the retained run after grammar
truncation, including bonus tokens, before EOS/output-limit emission trimming.
Exclude retired rows and keep zero-token grammar settlements in the denominator.
Update from already-CPU acceptance lists once per settled batch, with only the
attention TP/CP reporting leader recording each attention-DP shard.

`sglang:spec_accept_length_occurrences_total{accepted_length="N"}` counts those
same integer lengths. Export zero baselines and use the actual verification
width to cover adaptive batches. It is a distribution of occurrences, not
cumulative histogram buckets. Existing per-log gauges remain diagnostic.

For a fixed DP1 worker, select one TP reporting rank and compute
`rate(spec_committed_tokens_total[15m]) / rate(spec_request_verifications_total[15m])`.
A multi-worker aggregation must deduplicate TP reports before summing counters.
A zero denominator remains missing rather than a fabricated zero acceptance.

Four CPU tests execute the actual fork methods, including unequal populations,
retired rows, grammar truncation, zero-length settlements, invalid widths and
non-reporting ranks. No GPU synchronization is added by the counters.

```bash
python3 test/registered/unit/observability/test_spec_verification_counters.py
```

A separate admitted-vendor backport also prepares nonstreaming first-token
scheduler timestamps and a request-level TPOT histogram. Its transformed methods
passed CPU fixtures with real Prometheus counters/histograms, timestamp rebasing,
missing/out-of-range timestamps and single-token exclusions. The admitted patch
is active in a separate pinned vendor deployment. A limited real-request timing
check establishes the timestamp relationships, not absolute clock calibration
or this fork's full hardware acceptance. Earlier nonstreaming first-output-batch
samples must not be treated as reliable TTFT.


## Decode handoff first-token timestamp

Decode commits the Prefill handoff token before entering its scheduling wait
queue. Record that first availability in `first_output_time`, preserve it across
retractions, and export it in scheduler output stats. This field is separate from
GPU Prefill execution timing: do not manufacture a Prefill-forward measurement
on Decode. Nonstreaming tokenizer timing prefers this timestamp and falls back
to the ordinary Prefill-finished timestamp for other engine modes.

The fork appends the optional field to the array-like output schema and exports
wall-clock timestamps. The tokenizer converts that value once into its own
monotonic clock. The vendor backport instead receives scheduler objects already
rebased by deserialization and must not apply the wall-clock conversion again.
These two APIs cannot share timestamp conversion code blindly.

Three CPU source-method tests cover handoff preservation, missing/future values,
streaming exclusion and the serializer. A separate msgspec 0.22.0 probe verified
old payload/new reader, new payload/old reader and timestamp round trips. These
are component checks; actual model-request timing remains a deployment gate.

```bash
python3 test/registered/unit/observability/test_decode_first_output_timing.py
```


## Experimental prefix crop and fused BF16 bit construction

The selected expert path additionally accepts these explicit options:

```bash
export SGLANG_METAX_SELECTED_EXPERT_FP32=1
export SGLANG_METAX_MCCL_COMBINE=1
export SGLANG_METAX_SELECTED_FIXED_ORDER_MM=1
export SGLANG_METAX_SELECTED_EXPERT_PREFIX_CROP=1
export SGLANG_METAX_BATCHED_SELECTED_EXPERTS=1
export SGLANG_METAX_FP4_BF16_BITDECODE=1
export SGLANG_METAX_SCOPED_EXPERT_SELECTION=1
```

Use normal DeepEP dispatch and disabled CUDA graphs. Prefix cropping is limited
to group128 FP8 activation scales and packed FP4 experts. It derives valid
expert prefixes from the native output-row ownership, while preserving the
original padded segment's fixed accumulation layout in the fallback. Small
prefixes of at most16 rows can batch up to four experts; larger segments retain
the existing staged path.

The bit decoder constructs BF16 sign/exponent/mantissa bits inside the GEMM
and accumulates with BF16-input FP32-output arithmetic. It avoids a temporary
BF16 weight write and read. This is not native FP4 arithmetic. Only uint8 UE8
scales in[2,252] are admitted. First-use validation is cached by weak owner,
view/storage identity and PyTorch mutation version. Unsupported scale encodings,
out-of-range scales and tensors without mutation tracking retain staging.
Untracked `.data` mutation of model weights is unsupported.

Scoped selection prepares routing metadata once for the two GEMMs of one MoE
call. Both uses require the same index/owned-row tensors and expert count,
tracked mutations invalidate reuse, and a third use is rejected. Routing
metadata is never cached across requests.

The portable helper passed48 signed FP4/scale/layout cases against an independent
CPU FP64 reference, eight fixed-MM cases and four guard/empty cases on C550.
The same helper also passed288 native eight-rank checks with imbalanced source
rows including two empty-source ranks, using actual layer1 weights and saved
Prefill-derived inputs. Scope instrumentation confirmed one preparation and
two consumes per opted-in MoE call. These checks use the vendor runner as a
harness; they do not prove this fork's complete loader/runner/model execution.
The PR remains draft. Complete1P1D/L3/speculative workload acceptance and the
single-request50output-token/s target remain pending.

Reproduce the standalone helper checks on an otherwise idle C550:

```bash
MACA_PATH=/opt/maca python3 test/manual/layers/verify_maca_prefix_expert.py \
  --signed-weights --fixed-order-mm --output /path/to/prefix-results.json
```
