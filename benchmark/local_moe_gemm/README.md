# Local H200 MoE GEMM and collective candidates

Baseline: SGLang `e96e96757018ce842d570781ec8312f8c470493b`, FlashInfer 0.7.4,
Torch 2.14.1+cu130. Gamma remains 5. This directory does not deploy to the online
P/D service or write its tactic cache.

## Collective candidate

`GroupCoordinator.reduce_scatterv` normalizes an explicitly equal-sized shard
list to the native NCCL ReduceScatter call after validating input/output shapes.
Unequal lengths retain the grouped per-root Reduce path. The deterministic
inference branch still takes precedence. CPU tests cover dispatch, output-buffer
identity, empty shards, shape rejection and the deterministic branch. They do not
establish NCCL floating-point reduction equivalence or performance.

## Single-GPU GEMM experiment

`bench_gemm_candidates.py` defaults to a CPU-only plan. An actual run requires
`--run-on-idle-gpu`, an empty output directory, one allocated H200 and no existing
compute PIDs on that GPU. Select explicit devices by UUID, never a physical index
that could point at another workload. The allocation must be dedicated to this
experiment; a process check is not a scheduler lock.

The fixture reproduces one EP shard: H=5120, I=2304, 48 local experts out of 384,
top-k=6, BF16 activation/output with FP4 weights. No model weights, prompts or
online endpoints are used. It compares tactic pairs from the inspected cache:
GEMM1 {64,73}, GEMM2 {180,189}, at rows {1536,1792,1920,2048}. Uniform routing and
a deliberately local-hot stress distribution are separate conditions.

Candidate and reference graph replay are measured in alternating paired order.
Both hot measurements and measurements preceded by a 128MiB eviction-buffer
write are retained; this is not a guarantee of a fully cold cache. Numerical
checks are fixture compatibility checks, not model-quality acceptance. Results
preserve failures instead of silently promoting another tactic.

`run_rjob.py` bounds the benchmark to 1200 seconds and writes logs, source hashes,
GPU utilization/memory/power samples, and `_SUCCESS` or `_FAILED` on GPFS.
`_SUCCESS` means the experiment completed; inspect the candidate pass flags and
measurements before interpreting its outcome.

`analyze_results.py` reports paired ratios and an exploratory bootstrap interval.
The 2% screen is a candidate filter, not statistical or serving acceptance;
GPU samples may be autocorrelated. No cache is automatically generated/applied.

## H rjob submission

Use `submit_rjob.py` from dev-h after loading `/etc/profile.d/ssh-init.sh`.
It prints the complete non-secret request by default; `--apply` submits one
1-GPU / 8-CPU / 32GiB best-effort job on `dataprojects_gpu_pool`. Resolve current
namespace, pool capability and quota before reusing that example elsewhere.
The image is pinned to the runtime being compared, intentionally preserving its
CUDA/library versions. All code must already exist under the mounted GPFS root.

The first non-preemptible attempt `ds-gemm-h200-1126-a-1822965` remained unscheduled
and was stopped with zero active replicas. Replacement
`ds-gemm-h200-1126-b-17364974` requests the same shape with best-effort scheduling.
Its root is:

```
/mnt/shared-storage-gpfs2/xyz-data-share/xyz-model-service/benchmark/experiments/local-moe-gemm-20261126-1315
```

Platform acceptance or `Inqueue / STARTING` does not establish GPU execution.
Check rjob get/events/logs and `output/_SUCCESS`, `output/_FAILED`, and
`output/bench/results.json`. Do not edit the submitted bundle while it is queued
or running; corrections get a distinct attempt root.

## Local verification

From the repository root:

```bash
python3 -m unittest discover -s test/manual/distributed -p test_equal_size_reduce_scatter.py -v
python3 -m unittest discover -s test/manual/distributed -p test_gemm_benchmark_tools.py -v
python3 benchmark/local_moe_gemm/bench_gemm_candidates.py
```

Eight-GPU communication timing, Graph compatibility of native ReduceScatter,
fixed-token model checks and end-to-end TPOT/throughput remain separate gates.
