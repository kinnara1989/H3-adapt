#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${H3_RESUME_CONTROL:-$(mktemp -d "$PWD/ab.XXXXXXXX")}
echo "root=$root"
export BASE=http://127.0.0.1:9160
export FASTH3_BSA_PAIR_128=0 FASTH3_FUSED_GATE_UNTILE=0 FASTH3_TRANSFORMER_MXFP8=0 FASTH3_CACHE_BACKEND=none
export FASTH3_DISABLE_DLO=0 FASTH3_DLO_RESIDENT=0
candidate=${1:-pool3}
# Screen one short case; use `controlled_omni.sh qtrim full` for acceptance.
case ${2:-quick} in
  quick) export H3_FRAMES=124 H3_MODES=va ;;
  full) export H3_FRAMES='124 243 362' H3_MODES='va img' ;;
  *) exit 2 ;;
esac
[[ $candidate == pool3 || $candidate == prefix || $candidate == qtrim || $candidate == mxfp8 ]] || exit 2
export FASTH3_QTRIM=0
unset FASTH3_QUANT_CONFIG
export H3_RELEASE=omni FASTH3_PREFIX_BSA=0 FASTH3_PREFIX_BSA_PAIRED=1
cp run_optimized.sh "$root/request-driver.sh"
bash -n "$root/request-driver.sh"
for phase in control "$candidate"; do
  if [[ $phase == control && -n ${H3_RESUME_CONTROL:-} ]]; then
    [[ ( $candidate == qtrim || $candidate == mxfp8 ) && ! -e $root/$candidate ]]
    sha256sum -c "$root/control/inputs.sha256"
    md5sum -c "$root/control/md5.txt"
    continue
  fi
  export RUN_DIR="$root/$phase" H3_CONTROL=0 FASTH3_POOL3=1
  if [[ $phase == control ]]; then export H3_CONTROL=1 FASTH3_POOL3=0; fi
  if [[ $candidate == prefix || $candidate == qtrim || $candidate == mxfp8 ]]; then
    export H3_CONTROL=0 FASTH3_POOL3=0
    if [[ $phase == prefix ]]; then export FASTH3_PREFIX_BSA=1; fi
    if [[ $phase == qtrim ]]; then export FASTH3_QTRIM=1; fi
    if [[ $phase == mxfp8 ]]; then
      export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
    fi
  fi
  mkdir "$RUN_DIR"
  export H3_BENCH_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1])')
  export BASE="http://127.0.0.1:$H3_BENCH_PORT"
  env | grep '^FASTH3_' | sort > "$RUN_DIR/flags.txt"
  bash ../profiling_20261216/launch_omni_optimized.sh &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
  echo "$pid" > "$RUN_DIR/pid"
  curl -fs --retry 150 --retry-delay 4 --retry-connrefused --retry-all-errors --max-time 5 "$BASE/health" &
  health=$!
  if ! wait -n "$pid" "$health" || ! kill -0 "$pid" 2>/dev/null; then
    kill "$health" 2>/dev/null || true
    tail -20 "$RUN_DIR/service.log"
    exit 1
  fi
  kill -0 "$pid"
  grep -m1 'partition=ref2va, tile=128, sparsity=0.9' "$RUN_DIR/service.log"
  if [[ $phase == mxfp8 ]]; then
    grep -Fm1 "Per-component quantization: {'transformer': 'mxfp8'}" "$RUN_DIR/service.log"
    for rank in 0 1 2 3; do
      grep -Em1 "DiffusionWorker_SP${rank} .*Online quantization will return each of [1-9][0-9]* layers" "$RUN_DIR/service.log"
    done
  fi
  bash "$root/request-driver.sh"
  if [[ $phase == prefix ]]; then grep -Fm1 'H3 prefix BSA active: paired=1' "$RUN_DIR/service.log"; fi
  if [[ $phase == qtrim ]]; then grep -Fm1 'H3 QTrim KV256 active' "$RUN_DIR/service.log"; fi
  if [[ $phase != pool3 ]]; then
    kill -TERM "$pid"
    wait "$pid" || [[ $? == 143 ]]
  fi
  trap - EXIT
done
cmp "$root/control/inputs.sha256" "$root/$candidate/inputs.sha256"
if [[ $candidate != pool3 ]]; then
  md5sum -c "$root/control/md5.txt" "$root/$candidate/md5.txt"
  python3 compare_omni.py "$root" "$candidate" "${2:-quick}" | tee "$root/comparison.csv"
fi
echo "complete=$root"
