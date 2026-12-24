#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8","ignored_layers":["adaln_proj","attn.qkv_proj","attn.out_proj","to_gate_compress","token_refiner","final_layer","time_embedder","patch_proj","condition_proj"]}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9122
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/02_service.log" 2>&1
