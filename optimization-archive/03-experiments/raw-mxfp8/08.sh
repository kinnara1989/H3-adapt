#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_BSA_PAIR=0
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9128 TRACE_DIR="$PWD/08_traces"
overlay=$(mktemp -d /workspace/h3_gmm08.XXXXXXXX)
cp -a /vllm-workspace/vllm-omni/vllm_omni "$overlay/"
echo "$overlay" > 08_overlay.txt
# Reserved for the ATB grouped-matmul/SwiGLU microbench; no production hook is
# installed until its numerical contract is checked against BF16 MXFP8 output.
export FASTH3_GMM_SWIGLU=0
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/08_service.log" 2>&1
