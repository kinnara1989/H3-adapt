#!/usr/bin/env bash
set -euo pipefail
BASE="${BASE:-http://10.129.15.2:9160}"
D="/mnt/nvme3n1/w00889129/H3-case/bench_20261215"
IN="$D/inputs"
RUN=${RUN_DIR:-$(mktemp -d "$D/omni-run.XXXXXXXX")}
echo "results=$RUN"
OUT="$RUN/outputs"; HDR="$RUN/headers"; LOG="$RUN/driver.log"
mkdir -p "$RUN"
if [[ ${RESUME:-0} == 1 ]]; then
  sha256sum -c "$RUN/inputs.sha256"
  md5sum -c "$RUN/md5.txt"
else
  mkdir "$RUN/requests"
  sha256sum "$IN"/* > "$RUN/inputs.sha256"
  mkdir -p "$OUT" "$HDR"
fi
curl -fsS -m 10 "$BASE/health" >/dev/null || { echo unhealthy; exit 1; }
run_one() {
  local name="$1" frames="$2" mode="$3"; local refs=() extra
  if [[ -n ${FASTH3_CAPTURE_DIR:-} ]]; then echo "$name" > "$FASTH3_CAPTURE_DIR/case"; fi
  if [[ ${RESUME:-0} == 1 ]] && grep -Fq "  $OUT/$name.mp4" "$RUN/md5.txt"; then return; fi
  if [ "$mode" = va ]; then
    refs=(-F "input_references=@$IN/reference_video.mp4;type=video/mp4" -F "input_references=@$IN/reference_audio.mp3;type=audio/mpeg")
    extra='{"task":"ref2va","audio_flow_shift":3.0}'
  else
    refs=(-F "input_references=@$IN/image_ref_1.png;type=image/png" -F "input_references=@$IN/image_ref_2.png;type=image/png" -F "input_references=@$IN/image_ref_3.png;type=image/png")
    extra='{"task":"ref2va"}'
  fi
  curl -fsS -m 7500 -D "$HDR/$name.hdr" -o "$OUT/$name.mp4" -w "$name %{http_code} %{time_total}\n" \
    -X POST "$BASE/v1/videos/sync" -F model=fasth3-omni -F "prompt=<$IN/prompt_1408.txt" \
    -F width=1344 -F height=768 -F num_frames="$frames" -F fps=24 -F num_inference_steps=8 \
    -F guidance_scale=1.0 -F true_cfg_scale=1.0 -F seed=48 -F flow_shift=12.0 \
    -F "extra_params=$extra" "${refs[@]}" | tee -a "$LOG"
  md5sum "$OUT/$name.mp4" >> "$RUN/md5.txt"
  grep -Ei '^x-(inference-time-s|peak-memory-mb|stage-durations):' "$HDR/$name.hdr" >> "$LOG"
}
if [[ ${PROFILE_IMG124:-0} == 1 ]]; then
  curl -fsS -X POST "$BASE/start_profile"
  trap 'curl -fsS -X POST "$BASE/stop_profile"' EXIT
  run_one profile_img124 124 img
  exit 0
fi
run_one warmup 124 img
for frames in ${H3_FRAMES:-124 243 362}; do
  case $frames in 124|243|362) ;; *) exit 2 ;; esac
  for mode in ${H3_MODES:-va img}; do
    case $mode in va|img) ;; *) exit 2 ;; esac
    run_one "omni_opt_${mode}_f${frames}" "$frames" "$mode"
  done
done
