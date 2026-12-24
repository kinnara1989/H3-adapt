#!/usr/bin/env bash
# 4-card (NPU 4-7) cleanup regression matrix: default BF16+official VAE vs fastest MXFP8+LightVAE+LOSSY_OPT.
set -euo pipefail
ulimit -Hl unlimited 2>/dev/null || true
ulimit -l unlimited 2>/dev/null || true
echo "memlock=$(ulimit -l)"

cd /mnt/nvme3n1/w00889129/H3-case/bench_20261215
ROOT=/mnt/nvme3n1/w00889129/H3-case/bench_20261215/cleanup_8card_20261223
rm -rf "$ROOT"
mkdir -p "$ROOT"

LIGHTVAE=/mnt/nvme3n1/models/lightvae/lightvae-lite-h3-decoder.safetensors
[[ -f "$LIGHTVAE" ]] || { echo "missing LightVAE: $LIGHTVAE" >&2; exit 2; }

cleanup_service() {
  local pid="$1"
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
  sleep 3
}

run_phase() {
  local profile="$1" release="$2"
  local run="$ROOT/${profile}_${release}"
  mkdir -p "$run/outputs" "$run/headers" "$run/logs"
  local port
  port=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
  local args=()
  if [[ "$profile" == fastest ]]; then
    args=(--diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
          --additional-config "{\"lightvae_decoder_path\":\"${LIGHTVAE}\"}")
    export H3_LOSSY_OPT=1
  else
    unset H3_LOSSY_OPT || true
    export H3_LOSSY_OPT=0
  fi
  export RUN_DIR="$run" BASE="http://127.0.0.1:${port}" SERVED_MODEL=fasth3-omni
  export H3_RELEASE="$release" H3_GPUS=0,1,2,3,4,5,6,7 H3_NPROC=8 H3_DTYPE=bfloat16 H3_BENCH_PORT="$port"
  {
    echo "profile=$profile release=$release port=$port models=0,1,2,3,4,5,6,7"
    echo "H3_LOSSY_OPT=${H3_LOSSY_OPT:-}"
    printf 'args='; printf '%q ' "${args[@]}"; echo
    echo "LIGHTVAE=$LIGHTVAE"
  } > "$run/phase.txt"
  echo "=== PHASE $profile $release port=$port run=$run"
  bash ../profiling_20261216/launch_omni_optimized.sh "${args[@]}" > "$run/launch.log" 2>&1 &
  local pid=$!
  echo "$pid" > "$run/pid"
  local ready=0
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then ready=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "SERVICE_DIED $profile $release"
      tail -80 "$run/launch.log" || true
      tail -80 "$run/service.log" || true
      return 1
    fi
    sleep 2
  done
  if [[ "$ready" != 1 ]]; then
    echo "NOT_READY $profile $release"
    tail -80 "$run/service.log" || true
    cleanup_service "$pid"
    return 1
  fi
  echo "READY $profile $release"
  grep -E 'tile=|Per-component quantization|Loaded H3 Lite video decoder|FastH3 fused MXFP8|shared activation MXFP8|uneven-chunk|head-chunk|FASTVIDEO_VSA H3 NPU' "$run/service.log" > "$run/startup_checks.txt" 2>/dev/null || true
  if [[ "$release" == v1 ]]; then
    local steps=4
    for scenario in t2va fl2va; do
      echo "--- warmup $profile $release $scenario"
      bash run_official_case_20261222.sh "warmup_${scenario}" "$scenario" 124 "$steps" 48 12.0 >/dev/null
      for spec in 5:124 10:243 15:362; do
        local dur="${spec%:*}" frames="${spec#*:}"
        local name="${scenario}_${dur}s"
        echo "--- run $profile $release $name frames=$frames"
        bash run_official_case_20261222.sh "$name" "$scenario" "$frames" "$steps" 48 12.0
      done
    done
  else
    local steps=8
    for scenario in img_base va_base; do
      echo "--- warmup $profile $release $scenario"
      bash run_baseline_case_20261222.sh "warmup_${scenario}" "$scenario" 124 "$steps" 48 12.0 >/dev/null
      for spec in 5:124 10:243 15:362; do
        local dur="${spec%:*}" frames="${spec#*:}"
        local name="${scenario}_${dur}s"
        echo "--- run $profile $release $name frames=$frames"
        bash run_baseline_case_20261222.sh "$name" "$scenario" "$frames" "$steps" 48 12.0
      done
    done
  fi
  cleanup_service "$pid"
  echo "=== DONE $profile $release"
}

for profile in default fastest; do
  run_phase "$profile" v1
  run_phase "$profile" omni
done

echo "ALL_DONE"
