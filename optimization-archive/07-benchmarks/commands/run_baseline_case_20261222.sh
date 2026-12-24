#!/usr/bin/env bash
# Send one baseline-scenario Ref2VA request: img_base (3 images) or va_base (video+audio).
# Usage: run_baseline_case_20261222.sh <name> <img_base|va_base> <frames> [steps] [seed] [flow_shift]
set -uo pipefail

name="$1"
scenario="$2"
frames="$3"
steps="${4:-8}"
seed="${5:-48}"
flow_shift="${6:-12.0}"

IN=/mnt/nvme3n1/w00889129/H3-case/bench_20261215/inputs
BASE="${BASE:-http://10.129.15.2:9100}"
SERVED="${SERVED_MODEL:-fasth3-omni}"
out="${RUN_DIR:-/tmp}"
mkdir -p "$out/outputs" "$out/headers" "$out/logs"

case "$scenario" in
  img_base)
    PROMPT_FILE="${IN}/prompt_1408.txt"
    SIZE_ARGS=(-F "width=1344" -F "height=768")
    REFS=(-F "input_references=@${IN}/image_ref_1.png;type=image/png" \
          -F "input_references=@${IN}/image_ref_2.png;type=image/png" \
          -F "input_references=@${IN}/image_ref_3.png;type=image/png")
    EXTRA='{"task":"ref2va","preencode_mp4":true}'
    ;;
  va_base)
    PROMPT_FILE="${IN}/prompt_1408.txt"
    SIZE_ARGS=(-F "width=1344" -F "height=768")
    REFS=(-F "input_references=@${IN}/reference_video.mp4;type=video/mp4" \
          -F "input_references=@${IN}/reference_audio.mp3;type=audio/mpeg")
    EXTRA='{"task":"ref2va","audio_flow_shift":3.0,"preencode_mp4":true}'
    ;;
  t2va)
    PROMPT_FILE=/mnt/nvme3n1/w00878351/H3_test/H3_official_case/t2va/prompt.txt
    SIZE_ARGS=(-F "width=1344" -F "height=768" -F "aspect_ratio=16:9")
    REFS=()
    EXTRA='{"task":"t2va","audio_flow_shift":3.0,"preencode_mp4":true}'
    ;;
  fl2va)
    PROMPT_FILE=/mnt/nvme3n1/w00878351/H3_test/H3_official_case/fl2va/prompt.txt
    SIZE_ARGS=(-F "width=1344" -F "height=768")
    REFS=(-F "input_reference=@/mnt/nvme3n1/w00878351/H3_test/H3_official_case/fl2va/fl2va_input.png;type=image/png")
    EXTRA='{"task":"fl2va","frame_indices":[0],"audio_flow_shift":3.0,"preencode_mp4":true}'
    ;;
  ref2va)
    PROMPT_FILE=/mnt/nvme3n1/w00878351/H3_test/H3_official_case/ref2va/prompt.txt
    SIZE_ARGS=(-F "width=1344" -F "height=768")
    REFS=(-F "input_references=@/mnt/nvme3n1/w00878351/H3_test/H3_official_case/ref2va/ref2va_ref_video.mp4;type=video/mp4" \
          -F "input_references=@/mnt/nvme3n1/w00878351/H3_test/H3_official_case/ref2va/ref2va_ref_audio.mp3;type=audio/mpeg")
    EXTRA='{"task":"ref2va","audio_flow_shift":3.0,"preencode_mp4":true}'
    ;;
  *)
    echo "unknown scenario: $scenario" >&2
    exit 2
    ;;
esac

t0=$(date +%s.%N)
code=$(curl -sS -m 7500 -D "$out/headers/$name.hdr" -o "$out/outputs/$name.mp4" \
  -w '%{http_code} %{time_total} %{size_download}' \
  -X POST "$BASE/v1/videos/sync" \
  -H "Accept: video/mp4" \
  -F "model=${SERVED}" \
  -F "prompt=<${PROMPT_FILE}" \
  "${SIZE_ARGS[@]}" \
  -F "num_frames=${frames}" \
  -F "fps=24" \
  -F "num_inference_steps=${steps}" \
  -F "guidance_scale=1.0" \
  -F "true_cfg_scale=1.0" \
  -F "seed=${seed}" \
  -F "flow_shift=${flow_shift}" \
  "${REFS[@]}" \
  -F "extra_params=${EXTRA}")
rc=$?
t1=$(date +%s.%N)
echo "[$(date -u +%FT%TZ)] $name scenario=$scenario frames=$frames steps=$steps seed=$seed flow=$flow_shift curl='$code' wall=$(python3 -c "print(f'{$t1-$t0:.3f}')")" | tee -a "$out/logs/requests.log"
if [[ $rc -ne 0 || $code != '200 '* ]]; then
  exit 1
fi
grep -Ei '^x-(inference-time-s|peak-memory-mb|stage-durations):' "$out/headers/$name.hdr"
