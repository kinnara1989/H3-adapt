#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_BSA_PAIR=1 FASTH3_BSA_FUSED_MASKS=1
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9125 TRACE_DIR="$PWD/05_traces"
overlay=$(mktemp -d /workspace/h3_bsa05.XXXXXXXX)
cp -a /vllm-workspace/vllm-omni/vllm_omni "$overlay/"
pair="$overlay/vllm_omni/diffusion/attention/ops/bsa_pair.py"
cp ../optimizations/bsa_pair.py "$pair"
export PYTHONPATH="$overlay:${PYTHONPATH:-}"
echo "$overlay" > 05_overlay.txt
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/05_service.log" 2>&1
