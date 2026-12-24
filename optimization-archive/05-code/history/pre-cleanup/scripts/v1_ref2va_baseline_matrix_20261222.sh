#!/usr/bin/env bash
# Latest Ref2VA baseline-scenario matrix: img_base and va_base 5/10/15s.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=${V1_MATRIX_ROOT:?V1_MATRIX_ROOT required}
SCENARIOS=${H3_MATRIX_SCENARIOS:-img_base va_base}
RUNS=${H3_MATRIX_RUNS:-1}
LIGHTVAE=${FASTH3_LIGHTVAE_PATH:-/mnt/nvme3n1/models/lightvae/lightvae-lite-h3-decoder.safetensors}

export H3_RELEASE=omni H3_GPUS="${H3_4_GPUS:-4,5,6,7}" H3_NPROC="${H3_PROCS:-4}" H3_DTYPE=bfloat16
export FASTH3_V4_VAE=${FASTH3_V4_VAE:-1}
export FASTH3_PREENCODE_MP4=${FASTH3_PREENCODE_MP4:-1}
export FASTH3_LIGHTVAE_PATH="$LIGHTVAE"
export MINIMAX_H3_VAE_RESIDENT=${MINIMAX_H3_VAE_RESIDENT:-1}
export FASTH3_AUDIO_SHARD=1 FASTH3_AUDIO_SHARD_CTX=32
export FASTH3_POOL3=0 FASTH3_BSA_PAIR_128=${FASTH3_BSA_PAIR_128:-0}
export FASTH3_CACHE_BACKEND=none
export FASTH3_BSA_PAIR=${FASTH3_BSA_PAIR:-1} FASTH3_BSA_FUSED_MASKS=1
export FASTH3_FUSED_LAYOUT=${FASTH3_FUSED_LAYOUT:-1}
export FASTH3_FUSED_GATE_RES=${FASTH3_FUSED_GATE_RES:-1}
export FASTH3_FUSED_QK_ROPE=${FASTH3_FUSED_QK_ROPE:-1}
export FASTH3_FUSED_GATE_UNTILE=${FASTH3_FUSED_GATE_UNTILE:-1}
export FASTH3_OVERLAP_GATE=${FASTH3_OVERLAP_GATE:-1}
export FASTH3_OVERLAP_GATE_A2A=${FASTH3_OVERLAP_GATE_A2A:-1}
export FASTH3_TRANSFORMER_MXFP8=${FASTH3_TRANSFORMER_MXFP8:-1}
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export FASTH3_VAE_DECODE_OVERLAP=${FASTH3_VAE_DECODE_OVERLAP:-0}
export FASTH3_AUDIO_VAE_BF16=${FASTH3_AUDIO_VAE_BF16:-1}
export FASTH3_FUSED_MXFP8_FFN=${FASTH3_FUSED_MXFP8_FFN:-1}
export FASTH3_HEAD_CHUNK_OVERLAP=${FASTH3_HEAD_CHUNK_OVERLAP:-1}
export FASTH3_HEAD_CHUNK_VQ_PREFETCH=${FASTH3_HEAD_CHUNK_VQ_PREFETCH:-0}
export FASTH3_SHARE_ACT_QUANT=${FASTH3_SHARE_ACT_QUANT:-1}
export FASTH3_VAE_STACK_TILING=${FASTH3_VAE_STACK_TILING:-1}
export MINIMAX_H3_PROMPT_CACHE=${MINIMAX_H3_PROMPT_CACHE:-1}
export FASTH3_MEDIA_CACHE=${FASTH3_MEDIA_CACHE:-1}
export FASTH3_BSA_PAIR=${FASTH3_BSA_PAIR:-1}
export FASTH3_QTRIM=${FASTH3_QTRIM:-0}
export FASTH3_PREFIX_BSA=${FASTH3_PREFIX_BSA:-0}
# Allow extra experiment overrides via EXTRA_ENV file (KEY=VALUE per line).
if [[ -n ${EXTRA_ENV:-} && -f ${EXTRA_ENV} ]]; then
  set -a; source "$EXTRA_ENV"; set +a
fi

export RUN_DIR="$ROOT"
export H3_BENCH_PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
export BASE="http://127.0.0.1:$H3_BENCH_PORT"
mkdir -p "$ROOT"
env | grep -E '^(H3_|FASTH3_|MINIMAX_H3_|RUN_DIR|BASE)=' | sort > "$ROOT/flags.txt" || true
bash ../profiling_20261216/launch_omni_optimized.sh > "$ROOT/service.log" 2>&1 &
pid=$!
cleanup() { kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
curl -fs --retry 240 --retry-delay 3 --retry-connrefused --max-time 5 "$BASE/health" >/dev/null
grep -Fm1 'tile=128' "$ROOT/service.log" | head -1 || true

for scenario in $SCENARIOS; do
  bash run_baseline_case_20261222.sh "warmup_${scenario}" "$scenario" 124 8 48 12.0 >/dev/null
  for spec in ${H3_MATRIX_SPECS:-5:124 10:243 15:362}; do
    dur=${spec%:*}; frames=${spec#*:}
    for n in $(seq 1 "$RUNS"); do
      name="${scenario}_${dur}s"
      [[ $RUNS -gt 1 ]] && name="${name}_r${n}"
      bash run_baseline_case_20261222.sh "$name" "$scenario" "$frames" 8 48 12.0
    done
  done
done
