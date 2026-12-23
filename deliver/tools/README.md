# Weight preparation tools

These scripts are directly usable in the target container after weights are downloaded:

```bash
export MODELS=/workspace/fasth3/models
export DELIVER=/workspace/fasth3/deliver
```

## V1: fuse base H3 FL2VA + FastH3 4-step V1 adapter

```bash
python3 "$DELIVER/tools/prepare_fasth3_vsa.py" \
  --base-model "$MODELS/MiniMax-H3/FL2VA" \
  --adapter "$MODELS/fasth3-lora/vsa-datafree/adapter_model.safetensors" \
  --output "$MODELS/FastH3-VSA-Fused/FL2VA"

python3 "$DELIVER/tools/prepare_fasth3_vsa.py" \
  --output "$MODELS/FastH3-VSA-Fused/FL2VA" --verify-only
```

## Omni: convert/assemble Omni 8-Step-V1 into Ref2VA layout

```bash
python3 "$DELIVER/tools/prepare_fasth3_omni_8step.py" \
  --models "$MODELS" \
  --source "$MODELS/FastVideo-FastH3-Omni-8-Step-V1" \
  --base-model "$MODELS/MiniMax-H3" \
  --output "$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA"

python3 "$DELIVER/tools/prepare_fasth3_omni_8step.py" \
  --models "$MODELS" \
  --source "$MODELS/FastVideo-FastH3-Omni-8-Step-V1" \
  --base-model "$MODELS/MiniMax-H3" \
  --output "$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA" \
  --verify-only
```

`prepare_fasth3_omni_8step.py` imports `convert_fasth3_8step_v2.py` from the same `tools/` directory.

Expected fused directories:
- `$MODELS/FastH3-VSA-Fused/FL2VA`
- `$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA`
