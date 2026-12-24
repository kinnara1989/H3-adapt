#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_BSA_PAIR=0 FASTH3_A2A_PERMUTE=1
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9127 TRACE_DIR="$PWD/07_traces"
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/07_service.log" 2>&1
