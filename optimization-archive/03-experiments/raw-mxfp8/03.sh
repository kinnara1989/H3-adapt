#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_DLO_RESIDENT=50
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9123 TRACE_DIR="$PWD/03_traces"
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/03_service.log" 2>&1
