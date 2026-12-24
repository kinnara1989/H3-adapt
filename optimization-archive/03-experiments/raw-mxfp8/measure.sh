#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=$1
dir=mxfp8_experiments
export BASE="http://10.129.15.2:$2"
curl --retry 180 --retry-delay 3 --retry-connrefused -fsS --max-time 5 "$BASE/health" 2>"$dir/${id}_health.log"
for run in warmup run1 run2 run3; do
  frames=362
  if [[ $run == warmup ]]; then frames=124; fi
  name=MXFP8-20261217-${id}_$run
  [[ ! -e outputs/$name.body ]]
  bash run_t2va.sh "$name" "$frames" 4
  grep '200 OK' "headers/$name.hdr"
  md5sum "outputs/$name.body" | tee -a "$dir/${id}_md5.txt"
  ffprobe -v error -show_streams -of json "outputs/$name.body" >"$dir/${id}_$run.json"
done
python3 "$dir/compare.py" "$id" | tee "$dir/${id}_results.txt"
