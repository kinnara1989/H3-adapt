#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_BSA_PAIR=1 FASTH3_BSA_FUSED_MASKS=1 FASTH3_BSA_PAIR_PARALLEL=1
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9126 TRACE_DIR="$PWD/06_traces"
overlay=$(mktemp -d /workspace/h3_bsa06.XXXXXXXX)
cp -a /vllm-workspace/vllm-omni/vllm_omni "$overlay/"
cp ../optimizations/bsa_pair.py "$overlay/vllm_omni/diffusion/attention/ops/bsa_pair.py"
export PYTHONPATH="$overlay:${PYTHONPATH:-}"
echo "$overlay" > 06_overlay.txt
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/06_service.log" 2>&1
