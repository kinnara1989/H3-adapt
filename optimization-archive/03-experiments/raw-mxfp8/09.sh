#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_BSA_PAIR=0
export FASTH3_CACHE_BACKEND=tea_cache
export FASTH3_CACHE_CONFIG='{"rel_l1_thresh":0.17}'
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9129 TRACE_DIR="$PWD/09_traces"
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/09_service.log" 2>&1
