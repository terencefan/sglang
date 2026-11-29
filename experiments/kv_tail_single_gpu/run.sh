#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${KV_TAIL_OUTPUT:?output directory required}"
mkdir -p "$OUT"
trap 'rc=$?; echo "$rc" > "$OUT/exit-code"; if [ "$rc" -eq 0 ]; then touch "$OUT/_SUCCESS"; else touch "$OUT/_FAILED"; fi' EXIT
exec > >(tee "$OUT/run.log") 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
python3 -c 'import torch; print({"torch":torch.__version__, "cuda":torch.version.cuda, "device":torch.cuda.get_device_name(0)}); assert torch.cuda.is_available(); assert torch.cuda.device_count()==1'
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m pytest -q test/registered/unit/mem_cache/test_experimental_tail_state.py --junitxml="$OUT/state-contract.xml"
python3 -m pytest -q test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py --junitxml="$OUT/compressor.xml"
python3 -m pytest -q test/registered/kernels/ops/kvcache/test_dsv41_request_window_copy.py --junitxml="$OUT/window-copy.xml"

python3 -m pytest -q test/registered/attention/unittests/dsv4/test_dsv41_tail_state.py --junitxml="$OUT/tail-continuation.xml"
