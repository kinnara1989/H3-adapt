#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run=${RUN_DIR:-$(mktemp -d "$PWD/omni-service.XXXXXXXX")}
mkdir -p "$run"
echo "run=$run"
overlay=$(mktemp -d /workspace/h3_omni_opt.XXXXXXXX)
cp -a /vllm-workspace/vllm-omni/vllm_omni "$overlay/"
base="$overlay/vllm_omni"
cp optimizations/fastvideo_h3.a10.py "$base/diffusion/models/minimax_h3/attention/fastvideo_h3.py"
cp optimizations/ulysses.a9.py "$base/diffusion/attention/parallel/ulysses.py"
cp optimizations/minimax_h3_blocks.a2_overlap.py "$base/diffusion/models/minimax_h3/minimax_h3_blocks.py"
cp optimizations/h3_fused_layout.py "$base/diffusion/attention/ops/h3_fused_layout.py"
cp optimizations/h3_fused_qk_norm_rope.py "$base/diffusion/attention/ops/h3_fused_qk_norm_rope.py"
cp optimizations/fused_qk_norm_rope.a7.py "$base/diffusion/layers/fused_qk_norm_rope.py"
cp optimizations/bsa_pair.py "$base/diffusion/attention/ops/bsa_pair.py"
cp optimizations/h3_prefix_bsa.py "$base/diffusion/attention/ops/h3_prefix_bsa.py"
cp optimizations/h3_capture.py "$base/diffusion/attention/ops/h3_capture.py"
cp optimizations/h3_qtrim.py "$base/diffusion/attention/ops/h3_qtrim.py"
export FASTH3_QTRIM_LIB="$PWD/analysis/qtrim_live/queue.so"
cp optimizations/block_sparse.a4.py "$base/diffusion/attention/ops/block_sparse.py"
if [[ ${H3_CONTROL:-0} == 1 ]]; then
  overlay=/vllm-workspace/vllm-omni
fi
export PYTHONPATH="$overlay:${PYTHONPATH:-}"
case ${H3_RELEASE:-omni} in
  omni) export MODEL=/mnt/nvme3n1/models/FastH3-Omni-8-Step-Fused/Ref2VA TASK_TYPE=ref2va PORT=${H3_BENCH_PORT:-9160} SPARSITY=0.9 ;;
  v1) export MODEL=/mnt/nvme3n1/models/FastH3-VSA-Fused/FL2VA TASK_TYPE=fl2va PORT=${H3_BENCH_PORT:-9100} SPARSITY=0.9 ;;
  v2) export MODEL="$PWD/../models/FastVideo-FastH3-8-Step-V2" TASK_TYPE=fl2va PORT=9100 SPARSITY=0.8 ;;
  *) echo 'Unknown checkpoint contract' >&2; exit 2 ;;
esac
export GPUS=4,5,6,7 NPROC=4
# MXFP8 is opt-in; the default path remains BF16.
export FASTH3_TRANSFORMER_MXFP8=${FASTH3_TRANSFORMER_MXFP8:-0}
export FASTH3_BSA_PAIR=1 FASTH3_BSA_PAIR_128=${FASTH3_BSA_PAIR_128:-0} FASTH3_BSA_FUSED_MASKS=1
export FASTH3_PREFIX_BSA=${FASTH3_PREFIX_BSA:-0} FASTH3_PREFIX_BSA_PAIRED=${FASTH3_PREFIX_BSA_PAIRED:-1}
export FASTH3_FUSED_LAYOUT=1 FASTH3_FUSED_GATE_RES=1 FASTH3_FUSED_QK_ROPE=1
export FASTH3_FUSED_GATE_UNTILE=${FASTH3_FUSED_GATE_UNTILE:-0}
export FASTH3_OVERLAP_GATE=1 FASTH3_OVERLAP_GATE_A2A=1
if [[ ${H3_RELEASE:-omni} != omni && ${H3_CONTROL:-0} == 1 ]]; then
  export FASTH3_BSA_PAIR=0 FASTH3_FUSED_LAYOUT=0 FASTH3_FUSED_GATE_RES=0
  export FASTH3_FUSED_QK_ROPE=0 FASTH3_OVERLAP_GATE=0 FASTH3_OVERLAP_GATE_A2A=0
fi
export TRACE_DIR="$run/traces"
echo "overlay=$overlay" | tee "$run/overlay.txt"
sha256sum "$overlay/vllm_omni/diffusion/models/minimax_h3/attention/fastvideo_h3.py" > "$run/attention.sha256"
exec bash "$PWD/run_v1_profiled.sh" > "$run/service.log" 2>&1
