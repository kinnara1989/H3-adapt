set -euo pipefail
cd /mnt/nvme3n1/w00889129/H3-case/bench_20261215
export H3_RELEASE=v1 H3_GPUS=0,1,2,3,4,5,6,7 H3_NPROC=8 H3_DTYPE=bfloat16
export FASTH3_V4_VAE=1 FASTH3_PREENCODE_MP4=1
export FASTH3_LIGHTVAE_PATH=/mnt/nvme3n1/models/lightvae/lightvae-lite-h3-decoder.safetensors
export MINIMAX_H3_VAE_RESIDENT=1 FASTH3_AUDIO_SHARD=1 FASTH3_AUDIO_SHARD_CTX=32
export FASTH3_POOL3=0 FASTH3_BSA_PAIR_128=0 FASTH3_CACHE_BACKEND=none FASTH3_FUSED_GATE_UNTILE=0
export FASTH3_BSA_PAIR=1 FASTH3_BSA_FUSED_MASKS=1 FASTH3_FUSED_LAYOUT=1 FASTH3_FUSED_GATE_RES=1
export FASTH3_FUSED_QK_ROPE=1 FASTH3_OVERLAP_GATE=1 FASTH3_OVERLAP_GATE_A2A=1
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export FASTH3_VAE_DECODE_OVERLAP=0 FASTH3_AUDIO_VAE_BF16=1
export FASTH3_FUSED_MXFP8_FFN=1 FASTH3_SHARE_ACT_QUANT=1
export FASTH3_HEAD_CHUNK_OVERLAP=1 FASTH3_HEAD_CHUNK_PLAN=3,4
export FASTH3_VAE_STACK_TILING=1 MINIMAX_H3_PROMPT_CACHE=1 FASTH3_MEDIA_CACHE=1
export RUN_DIR=/mnt/nvme3n1/w00889129/H3-case/bench_20261215/v1_8card_t2va_fastest_a_5_10
export H3_BENCH_PORT=52731
export BASE="http://127.0.0.1:$H3_BENCH_PORT"
rm -rf "$RUN_DIR"; mkdir -p "$RUN_DIR"
bash ../profiling_20261216/launch_omni_optimized.sh > "$RUN_DIR/service.log" 2>&1 & pid=$!
cleanup(){ kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
curl -fs --retry 240 --retry-delay 3 --retry-connrefused --max-time 5 "$BASE/health" >/dev/null
grep -Fm1 'tile=64, sparsity=0.9' "$RUN_DIR/service.log"
bash ../profiling_20261216/run_t2va.sh warmup_mxfp8 124 4 >/dev/null
for spec in 5:124 10:243; do
  dur=${spec%:*}; frames=${spec#*:}
  for n in 1 2 3; do
    name="t2va_f${frames}_${dur}s_${n}"
    bash ../profiling_20261216/run_t2va.sh "$name" "$frames" 4
    mv "$RUN_DIR/outputs/$name.body" "$RUN_DIR/outputs/$name.mp4"
  done
done
for f in "$RUN_DIR"/headers/t2va_f*.hdr; do
  echo "==== $(basename $f)"
  grep -Ei '^x-(inference-time-s|peak-memory-mb|stage-durations):' "$f" | tr -d '\r'
done
