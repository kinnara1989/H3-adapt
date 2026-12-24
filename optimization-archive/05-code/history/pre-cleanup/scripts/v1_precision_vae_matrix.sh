#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=${V1_MATRIX_ROOT:-$(mktemp -d "$PWD/v1_precision_vae.XXXXXXXX")}
LIGHTVAE=${FASTH3_LIGHTVAE_PATH:-/mnt/nvme3n1/models/lightvae/lightvae-lite-h3-decoder.safetensors}
[[ -f "$LIGHTVAE" ]] || { echo "missing LightVAE: $LIGHTVAE" >&2; exit 2; }
echo "root=$ROOT"
for cards in 4 8; do
  if [[ $cards == 4 ]]; then gpus=${H3_4_GPUS:-4,5,6,7}; else gpus=${H3_8_GPUS:-0,1,2,3,4,5,6,7}; fi
  for mode in bf16 mxfp8; do
    phase="${mode}_${cards}card"; run="$ROOT/$phase"; mkdir -p "$run"
    # The native checkpoint and default DiT path are BF16. MXFP8 is an
    # optional transformer quantization layer on top of the BF16 path.
    export RUN_DIR="$run" H3_RELEASE=v1 H3_GPUS="$gpus" H3_NPROC="$cards" H3_DTYPE=bfloat16
    export FASTH3_V4_VAE=1 FASTH3_PREENCODE_MP4=1 FASTH3_LIGHTVAE_PATH="$LIGHTVAE"
    export MINIMAX_H3_VAE_RESIDENT=1 FASTH3_AUDIO_SHARD=1 FASTH3_AUDIO_SHARD_CTX=32
    export FASTH3_POOL3=0 FASTH3_BSA_PAIR_128=0 FASTH3_CACHE_BACKEND=none FASTH3_FUSED_GATE_UNTILE=0 FASTH3_TRANSFORMER_MXFP8=0
    unset FASTH3_QUANT_CONFIG
    if [[ $mode == mxfp8 ]]; then export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'; fi
    export H3_BENCH_PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])'); export BASE="http://127.0.0.1:$H3_BENCH_PORT"
    env | grep -E '^(H3_|FASTH3_|MINIMAX_H3_|RUN_DIR|BASE)=' | sort > "$run/flags.txt"
    bash ../profiling_20261216/launch_omni_optimized.sh >"$run/service.log" 2>&1 & pid=$!; echo "$pid" >"$run/pid"
    cleanup() { kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }; trap cleanup EXIT
    curl -fs --retry 240 --retry-delay 3 --retry-connrefused --max-time 5 "$BASE/health"
    grep -Fm1 'tile=64, sparsity=0.9' "$run/service.log"
    if [[ $mode == mxfp8 ]]; then grep -Fm1 "Per-component quantization: {'transformer': 'mxfp8'}" "$run/service.log"; fi
    grep -E 'Loaded H3 Lite video decoder|VAE.*resident|Prepared video_vae|Prepared audio_vae' "$run/service.log" | head -20 > "$run/startup_checks.txt" || true
    name="t2va_f362_${phase}"; bash ../profiling_20261216/run_t2va.sh "$name" 362 4
    mv "$run/outputs/$name.body" "$run/outputs/$name.mp4"; md5sum "$run/outputs/$name.mp4" > "$run/md5.txt"
    ffprobe -v error -show_entries stream=index,codec_type,codec_name,width,height,nb_frames,r_frame_rate,sample_rate,channels -of json "$run/outputs/$name.mp4" > "$run/ffprobe.json"
    grep -Ei '^x-(inference-time-s|peak-memory-mb|stage-durations):' "$run/headers/$name.hdr" | tee "$run/metrics.txt"
    cleanup; trap - EXIT
  done
done
