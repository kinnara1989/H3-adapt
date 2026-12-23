#!/usr/bin/env bash
# usage: run_t2va.sh <name> <frames> [steps]
set -u
D=/mnt/nvme3n1/w00889129/H3-case/profiling_20261216
BASE="${BASE:-http://10.129.15.2:9100}"
name="$1"; frames="$2"; steps="${3:-4}"
shift_video=12.0
if [[ ${H3_RELEASE:-v1} == v2 ]]; then
  [[ $steps == 8 ]] || exit 2
  shift_video=10.0
fi
out=${RUN_DIR:-$D}
mkdir -p "$out/outputs" "$out/headers" "$out/logs"
extra_params='{"task":"t2va","audio_flow_shift":3.0'
if [[ ${FASTH3_PREENCODE_MP4:-0} == 1 ]]; then
  extra_params+=',"preencode_mp4":true'
fi
extra_params+='}'
t0=$(date +%s.%N)
code=$(curl -sS -m 7500 -D "$out/headers/$name.hdr" -o "$out/outputs/$name.body" \
  -w '%{http_code} %{time_total} %{time_starttransfer}' \
  -X POST "$BASE/v1/videos/sync" \
  -F "model=fasth3-omni" \
  -F "prompt=<$D/inputs/t2va_prompt_official.txt" \
  -F "width=1344" -F "height=768" -F "aspect_ratio=16:9" \
  -F "num_frames=$frames" -F "fps=24" \
  -F "num_inference_steps=$steps" \
  -F "guidance_scale=1.0" -F "true_cfg_scale=1.0" \
  -F "seed=48" -F "flow_shift=$shift_video" \
  -F "extra_params=$extra_params")
t1=$(date +%s.%N)
echo "[$(date -u +%FT%TZ)] $name frames=$frames steps=$steps curl='$code' wall=$(python3 -c "print(f'{$t1-$t0:.3f}')")" | tee -a "$out/logs/requests.log"
[[ $code == '200 '* ]]
