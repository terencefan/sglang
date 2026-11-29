#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export KV_TAIL_OUTPUT="$ROOT/results-r3"
rjob submit --name kv-tail3-dppub1129 --namespace ailab-dataprojects \
 --private-machine no --priority 9 --charged-group dataprojects_gpu_pool --replicas 1 --cpu 8 --memory 32768 --gpu 1 \
 --restart-policy never --auto-delete-duration 24h \
 --image registry.h.pjlab.org.cn/ailab-dataprojects/deepseek-sglang@sha256:9f1d906c44bc672a27187f5713027e61da44cd9cefd24646bbd025fa0d9d3b7d \
 --mount gpfs://gpfs2/xyz-data-share:/mnt/shared-storage-gpfs2/xyz-data-share \
 -- /usr/bin/timeout 3600 /bin/bash -c 'export KV_TAIL_OUTPUT="$1/results-r3"; exec bash "$1/experiments/kv_tail_single_gpu/run.sh"' _ "$ROOT"
