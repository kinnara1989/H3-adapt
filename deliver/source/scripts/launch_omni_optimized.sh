#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run=${RUN_DIR:-$(mktemp -d "$PWD/omni-service.XXXXXXXX")}
mkdir -p "$run"
echo "run=$run"
overlay=$(mktemp -d /workspace/h3_omni_opt.XXXXXXXX)
cp -a /vllm-workspace/vllm-omni/vllm_omni "$overlay/"
base="$overlay/vllm_omni"
# Apply the upstream V4 non-DiT delivery: chunked MP4 mux, audio sharding,
# VAE residency hooks, and optional LightVAE decoder. Keep it before the local
# DiT overlays so the local attention files remain authoritative.
upstream_patch="$PWD/../../MiniMax-H3-FastH3-NPU-upstream/patches/0001_vllm_omni_worktree.patch"
if [[ ! -f "$upstream_patch" ]]; then
  upstream_patch="$PWD/../upstream_delivery/patches/0001_vllm_omni_worktree.patch"
fi
v4_overlay="$PWD/../upstream_delivery/v4_overlay/vllm_omni"
if [[ -d "$v4_overlay" ]]; then
  cp -a "$v4_overlay"/* "$base/"
elif [[ -f "$upstream_patch" ]]; then
  (cd "$overlay" && patch -p1 --forward --batch < "$upstream_patch" >/dev/null)
  tile_patch="$PWD/../../MiniMax-H3-FastH3-NPU-upstream/patches/0002_tile_permute_newfile.patch"
  [[ -f "$tile_patch" ]] || tile_patch="$PWD/../upstream_delivery/patches/0002_tile_permute_newfile.patch"
  if [[ -f "$tile_patch" ]]; then
    (cd "$overlay" && patch -p1 --forward --batch < "$tile_patch" >/dev/null)
  fi
fi
cp optimizations/fastvideo_h3.a10.py "$base/diffusion/models/minimax_h3/attention/fastvideo_h3.py"
cp optimizations/ulysses.a9.py "$base/diffusion/attention/parallel/ulysses.py"
cp optimizations/minimax_h3_blocks.a2_overlap.py "$base/diffusion/models/minimax_h3/minimax_h3_blocks.py"
cp optimizations/h3_fused_layout.py "$base/diffusion/attention/ops/h3_fused_layout.py"
cp optimizations/h3_fused_qk_norm_rope.py "$base/diffusion/attention/ops/h3_fused_qk_norm_rope.py"
cp optimizations/fused_qk_norm_rope.a7.py "$base/diffusion/layers/fused_qk_norm_rope.py"
cp optimizations/bsa_pair.py "$base/diffusion/attention/ops/bsa_pair.py"
cp optimizations/h3_qtrim.py "$base/diffusion/attention/ops/h3_qtrim.py"
mkdir -p "$base/diffusion/attention/ops/lib"
cp -f analysis/qtrim_live/queue.so analysis/qtrim_live/trim.so "$base/diffusion/attention/ops/lib/"
cp optimizations/block_sparse.a4.py "$base/diffusion/attention/ops/block_sparse.py"
cp optimizations/h3_head_chunk_overlap.py "$base/diffusion/attention/h3_head_chunk_overlap.py"
cat >> "$base/diffusion/attention/layer.py" <<'PY'
# Local head-chunk overlap hook
from vllm_omni.diffusion.attention.h3_head_chunk_overlap import (
    install_head_chunk_overlap_hook as _install_head_chunk_overlap_hook,
)
_install_head_chunk_overlap_hook(Attention)
PY
export PYTHONPATH="$overlay:${PYTHONPATH:-}"
case ${H3_RELEASE:-omni} in
  omni) export MODEL=/mnt/nvme3n1/models/FastH3-Omni-8-Step-Fused/Ref2VA TASK_TYPE=ref2va PORT=${H3_BENCH_PORT:-9160} SPARSITY=0.9 ;;
  v1) export MODEL=/mnt/nvme3n1/models/FastH3-VSA-Fused/FL2VA TASK_TYPE=fl2va PORT=${H3_BENCH_PORT:-9100} SPARSITY=0.9 ;;
  v2) export MODEL="$PWD/../models/FastVideo-FastH3-8-Step-V2" TASK_TYPE=fl2va PORT=9100 SPARSITY=0.8 ;;
  *) echo 'Unknown checkpoint contract' >&2; exit 2 ;;
esac
export GPUS="${H3_GPUS:-4,5,6,7}" NPROC="${H3_NPROC:-4}"
export TRACE_DIR="$run/traces"
echo "overlay=$overlay" | tee "$run/overlay.txt"
sha256sum "$overlay/vllm_omni/diffusion/models/minimax_h3/attention/fastvideo_h3.py" > "$run/attention.sha256"
exec bash "$PWD/run_v1_profiled.sh" "$@" > "$run/service.log" 2>&1
