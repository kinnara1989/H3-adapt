#!/usr/bin/env bash
# FAST-H3 V1 4STEP 15s 768P T2VA profiling service (v0.34.0-a5, 4x Ascend950DT, cards 4-7)
set -euo pipefail
MODEL="${MODEL:-/mnt/nvme3n1/models/FastH3-VSA-Fused/FL2VA}"
PORT="${PORT:-9100}"
GPUS="${GPUS:-4,5,6,7}"
NPROC="${NPROC:-4}"
SERVED_NAME="${SERVED_NAME:-fasth3-omni}"
SPARSITY="${SPARSITY:-0.9}"
TASK_TYPE="${TASK_TYPE:-fl2va}"
TRACE_DIR="${TRACE_DIR:-/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/traces}"
DTYPE="${H3_DTYPE:-bfloat16}"
mkdir -p "$TRACE_DIR"
cd /workspace
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES="${GPUS}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_NPU_SOCKET_PORT_RANGE=22000-22999
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=7200
export FASTVIDEO_BSA_BLOCK_SIZE=64
dlo_args=()
if [[ ${FASTH3_DISABLE_DLO:-0} != 1 ]]; then
  dlo_args+=(--enable-distributed-layerwise-offload)
fi
if [[ ${FASTH3_DLO_RESIDENT:-0} != 0 ]]; then
  dlo_args=(--dlo-no-use-allgather --dlo-resident-layers "$FASTH3_DLO_RESIDENT")
fi
a2a_args=()
if [[ ${FASTH3_A2A_PERMUTE:-0} == 1 ]]; then
  a2a_args=(--enforce-eager --ulysses-a2a-permute)
fi
cache_args=()
if [[ ${FASTH3_CACHE_BACKEND:-none} != none ]]; then
  cache_args=(--cache-backend "$FASTH3_CACHE_BACKEND")
  if [[ -n ${FASTH3_CACHE_CONFIG:-} ]]; then
    cache_args+=(--cache-config "$FASTH3_CACHE_CONFIG")
  fi
fi
quant_args=()
if [[ ${FASTH3_TRANSFORMER_MXFP8:-0} == 1 ]]; then
  quant_config='{"transformer":{"method":"mxfp8"}}'
  if [[ -n ${FASTH3_QUANT_CONFIG:-} ]]; then
    quant_config="${FASTH3_QUANT_CONFIG}"
  fi
  quant_args=(--diffusion-quantization-config "${quant_config}")
fi
PROFILER_CONFIG=$(cat <<JSON
{"profiler":"torch","torch_profiler_dir":"${TRACE_DIR}","torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"torch_profiler_use_gzip":false,"torch_profiler_dump_cuda_time_total":false}
JSON
)
echo "== model=${MODEL} port=${PORT} gpus=${GPUS} nproc=${NPROC} sparsity=${SPARSITY}"
echo "== trace_dir=${TRACE_DIR}"
exec vllm serve "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --omni --host 0.0.0.0 --port "${PORT}" \
  --trust-remote-code --task-type "${TASK_TYPE}" \
  --init-timeout 7200 --stage-init-timeout 7200 \
  "${dlo_args[@]}" \
  "${a2a_args[@]}" \
  "${cache_args[@]}" \
  --num-gpus "${NPROC}" --usp "${NPROC}" \
  --dtype "${DTYPE}" \
  --tensor-parallel-size 1 --ring 1 \
  --text-encoder-tp-size "${NPROC}" \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size "${NPROC}" \
  "${quant_args[@]}" \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --fastvideo-vsa-sparsity "${SPARSITY}" \
  --enable-diffusion-pipeline-profiler \
  --profiler-config "${PROFILER_CONFIG}"
