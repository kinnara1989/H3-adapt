#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=${V1_MXFP8_ROOT:-$(mktemp -d "$PWD/v1_4card_mxfp8.XXXXXXXX")}
LIGHTVAE=${FASTH3_LIGHTVAE_PATH:-/mnt/nvme3n1/models/lightvae/lightvae-lite-h3-decoder.safetensors}
[[ -f "$LIGHTVAE" ]] || { echo "missing LightVAE: $LIGHTVAE" >&2; exit 2; }
export H3_RELEASE=v1 H3_GPUS="${H3_4_GPUS:-${H3_GPUS:-4,5,6,7}}" H3_NPROC="${H3_PROCS:-${H3_NPROC:-4}}" H3_DTYPE=bfloat16
export FASTH3_V4_VAE=1 FASTH3_PREENCODE_MP4=1 FASTH3_LIGHTVAE_PATH="$LIGHTVAE"
export MINIMAX_H3_VAE_RESIDENT=1 FASTH3_AUDIO_SHARD=1 FASTH3_AUDIO_SHARD_CTX=32
export FASTH3_POOL3=0 FASTH3_BSA_PAIR_128=0 FASTH3_CACHE_BACKEND=none FASTH3_FUSED_GATE_UNTILE=0
export FASTH3_BSA_PAIR=${FASTH3_BSA_PAIR:-1} FASTH3_BSA_FUSED_MASKS=${FASTH3_BSA_FUSED_MASKS:-1}
export FASTH3_FUSED_LAYOUT=1 FASTH3_FUSED_GATE_RES=1
export FASTH3_FUSED_QK_ROPE=1
export FASTH3_OVERLAP_GATE=${FASTH3_OVERLAP_GATE:-1} FASTH3_OVERLAP_GATE_A2A=${FASTH3_OVERLAP_GATE_A2A:-1}
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export FASTH3_VAE_DECODE_OVERLAP=${FASTH3_VAE_DECODE_OVERLAP:-0}
export MINIMAX_H3_VAE_RESIDENT=${MINIMAX_H3_VAE_RESIDENT:-1}
export FASTH3_AUDIO_VAE_BF16=${FASTH3_AUDIO_VAE_BF16:-1}
export RUN_DIR="$ROOT" H3_BENCH_PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
export BASE="http://127.0.0.1:$H3_BENCH_PORT"
RUNS=${FASTH3_BENCH_RUNS:-3}
mkdir -p "$ROOT"
bash ../profiling_20261216/launch_omni_optimized.sh > "$ROOT/service.log" 2>&1 & pid=$!
cleanup() { kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
curl -fs --retry 240 --retry-delay 3 --retry-connrefused --max-time 5 "$BASE/health" >/dev/null
grep -Fm1 "Per-component quantization: {'transformer': 'mxfp8'}" "$ROOT/service.log"
grep -Fm1 'tile=64, sparsity=0.9' "$ROOT/service.log"
bash ../profiling_20261216/run_t2va.sh warmup_mxfp8 124 4 >/dev/null
for n in $(seq 1 "$RUNS"); do
  name="t2va_f362_mxfp8_${n}"
  if [[ ${FASTH3_PROFILE_RUN:-0} == "$n" ]]; then
    curl -fsS -X POST "$BASE/start_profile"
  fi
  bash ../profiling_20261216/run_t2va.sh "$name" 362 4
  if [[ ${FASTH3_PROFILE_RUN:-0} == "$n" ]]; then
    curl -fsS -X POST "$BASE/stop_profile" || true
  fi
  mv "$ROOT/outputs/$name.body" "$ROOT/outputs/$name.mp4"
done
for f in "$ROOT"/headers/t2va_f362_*.hdr; do
  echo "==== $f"
  grep -Ei '^x-(inference-time-s|peak-memory-mb|stage-durations):' "$f"
done
