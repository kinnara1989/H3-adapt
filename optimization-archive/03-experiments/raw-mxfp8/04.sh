#!/usr/bin/env bash
# Private package overlay: persist immutable weights across requests, never activations.
set -euo pipefail
cd "$(dirname "$0")"
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_DLO_RESIDENT=50
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export GPUS=4,5,6,7 NPROC=4 SPARSITY=0.9 PORT=9124 TRACE_DIR="$PWD/04_traces"
overlay=$(mktemp -d /workspace/h3_dlo04.XXXXXXXX)
cp -a /vllm-workspace/vllm-omni/vllm_omni "$overlay/"
backend="$overlay/vllm_omni/diffusion/offloader/distributed_layerwise_backend.py"
python3 - "$backend" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = '            self._resident_layer_group.offload()'
assert source.count(old) == 1
source = source.replace(old, '''            logger.info_once("DLO04: retaining DiT weights across requests until backend disable")
            return''')
compile(source, str(path), 'exec')
path.write_text(source)
PY
export PYTHONPATH="$overlay:${PYTHONPATH:-}"
echo "$overlay" > 04_overlay.txt
exec bash "$PWD/../run_v1_profiled.sh" > "$PWD/04_service.log" 2>&1
