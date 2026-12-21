#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${V1_MXFP8_ROOT:-$(mktemp -d "$PWD/v1_mxfp8.XXXXXXXX")}
echo "root=$root"
export H3_RELEASE=v1 FASTH3_POOL3=0 FASTH3_BSA_PAIR_128=0
export FASTH3_CACHE_BACKEND=none FASTH3_FUSED_GATE_UNTILE=0 FASTH3_TRANSFORMER_MXFP8=0
export FASTH3_DISABLE_DLO=0 FASTH3_DLO_RESIDENT=0
for phase in control mxfp8; do
  export RUN_DIR="$root/$phase" H3_CONTROL=0 FASTH3_TRANSFORMER_MXFP8=0
  [[ $phase == control ]] && export H3_CONTROL=1
  if [[ $phase == mxfp8 ]]; then
    export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
  else
    unset FASTH3_QUANT_CONFIG
  fi
  mkdir -p "$RUN_DIR"
  export H3_BENCH_PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
  export BASE="http://127.0.0.1:$H3_BENCH_PORT"
  bash ../profiling_20261216/launch_omni_optimized.sh >"$RUN_DIR/service.log" 2>&1 &
  pid=$!; echo "$pid" >"$RUN_DIR/pid"
  curl -fs --retry 180 --retry-delay 3 --retry-connrefused --max-time 5 "$BASE/health"
  grep -Fm1 'tile=64, sparsity=0.9' "$RUN_DIR/service.log"
  grep -Fm1 'Per-component quantization: {'"'"'transformer'"'"': '"'"'mxfp8'"'"'}' "$RUN_DIR/service.log" || [[ $phase == control ]]
  sha256sum ../profiling_20261216/inputs/t2va_prompt_official.txt >"$RUN_DIR/inputs.sha256"
  for run in warmup run1 run2 run3; do
    frames=362; [[ $run == warmup ]] && frames=124
    name=t2va_f${frames}_${run}
    bash ../profiling_20261216/run_t2va.sh "$name" "$frames" 4
    mv "$RUN_DIR/outputs/$name.body" "$RUN_DIR/outputs/$name.mp4"
    md5sum "$RUN_DIR/outputs/$name.mp4" >>"$RUN_DIR/md5.txt"
    grep -Ei '^x-(inference-time-s|peak-memory-mb|stage-durations):' "$RUN_DIR/headers/$name.hdr"
  done
  kill -TERM "$pid"; wait "$pid" || [[ $? == 143 ]]
done
python3 v1_mxfp8_report.py "$root" | tee "$root/comparison.csv"
