#!/usr/bin/env bash
# Reproduce the fastest 8-card T2VA run (Ascend950DT, NPU 0-7, SP=8, 362 frames, 4 steps, MXFP8).
set -euo pipefail
cd "$(dirname "$0")"
export V1_MXFP8_ROOT="${V1_MXFP8_ROOT:-$PWD/../v1_8card_t2va_fastest}"
export H3_4_GPUS="${H3_4_GPUS:-0,1,2,3,4,5,6,7}"
export H3_PROCS="${H3_PROCS:-8}"
export FASTH3_BENCH_RUNS="${FASTH3_BENCH_RUNS:-3}"
export FASTH3_VAE_STACK_TILING=1
export FASTH3_HEAD_CHUNK_OVERLAP=1
export FASTH3_HEAD_CHUNK_PLAN=3,4
export FASTH3_SHARE_ACT_QUANT=1
export FASTH3_FUSED_MXFP8_FFN=1
export MINIMAX_H3_PROMPT_CACHE=1
export FASTH3_MEDIA_CACHE=1
bash v1_4card_mxfp8_only.sh
