# FastH3 production delivery

本目录包含两部分：
1. `patches/` + `operators/qtrim/`：用于原始镜像直接部署。
2. `source/`：内部归档的清理后源码。

基线环境：
- vllm-omni 基线 commit：`06a28821a7f72bdb436c3df656b10f67fded0846`
- vllm-omni 源码路径固定为：`/vllm-workspace/vllm-omni`
- 当前验证平台：Ascend950DT（A5 系列），CANN/torch_npu 随原始 vllm-omni 镜像；不同 SOC/CANN 环境需要重编 QTrim `.so`。

## 1. 部署文件

```text
deliver/
├── README.md
├── patches/
│   ├── 0001_h3_prod.patch     # 源码改动（Python/Triton/配置）
│   ├── BASE_COMMIT.txt
│   └── SHA256SUMS.txt
├── operators/qtrim/
│   ├── queue.so               # QTrim host wrapper
│   ├── trim.so                # QTrim AscendC kernel
│   ├── README.md
│   └── source/                # QTrim 源码与重建脚本
└── source/                    # 内部归档源码（清理后）
```

## 2. 应用源码 patch

在原始镜像容器内执行（路径固定使用 `/vllm-workspace/vllm-omni`）：

```bash
cd /vllm-workspace/vllm-omni
PATCH=/path/to/deliver/patches/0001_h3_prod.patch

git apply --check "$PATCH"
git apply "$PATCH"
```

如果目标目录不是 git 仓库，也可以：

```bash
cd /vllm-workspace/vllm-omni
patch -p1 --dry-run < /path/to/deliver/patches/0001_h3_prod.patch
patch -p1 < /path/to/deliver/patches/0001_h3_prod.patch
```

如果 `git apply --check` 失败，先确认 vllm-omni 基线 commit 是 `06a28821a7f72bdb436c3df656b10f67fded0846` 且源码树没有其它改动。

## 3. 安装 QTrim 二进制

```bash
mkdir -p /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib
cp /path/to/deliver/operators/qtrim/queue.so \
   /path/to/deliver/operators/qtrim/trim.so \
   /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/
chmod +x /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/*.so
```

校验：
```bash
python3 -c "import vllm_omni; print(vllm_omni.__file__)"
ls -l /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/
```

说明：
- `git apply` 已经包含 Python/Triton/attention/pipeline/VAE 等全部源码改动。
- `.so` 是二进制，单独拷贝；若目标 SOC/CANN 与验证环境不同，按 `operators/qtrim/README.md` 重编。
- 不需要再运行 `launch_omni_optimized.sh` 的临时 overlay；直接 `vllm serve`。
- 旧的 `FASTH3_*` / `MINIMAX_H3_*` 环境变量除下面说明外都不再需要。

## 4. 模型下载与准备

以下 HuggingFace 仓库地址与 `Ascend-SACT/MiniMax-H3-FastH3-NPU` 参考部署一致；本地路径可自行调整，下面用 `$MODELS` 表示：

```bash
export MODELS=/path/to/models
mkdir -p "$MODELS"

# 1) MiniMax-H3 base（含 FL2VA、Ref2VA）
hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/*" "Ref2VA/*" \
  --local-dir "$MODELS/MiniMax-H3"

# 2) V1 4-step adapter（受限仓库，需要 hf auth login 且有权限）
hf download FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA \
  --local-dir "$MODELS/fasth3-lora"

# 3) Omni 8-Step-V1 full checkpoint
hf download FastVideo/FastVideo-FastH3-Omni-8-Step-V1 \
  --local-dir "$MODELS/FastVideo-FastH3-Omni-8-Step-V1"

# 4) LightVAE 视频 decoder（可选，极速配置使用）
hf download lightx2v/LightVAE \
  --include "lightvae-lite-h3-decoder.safetensors" \
  --local-dir "$MODELS/lightvae"
```

地址：
- https://huggingface.co/MiniMaxAI/MiniMax-H3
- https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA
- https://huggingface.co/FastVideo/FastVideo-FastH3-Omni-8-Step-V1
- https://huggingface.co/lightx2v/LightVAE

融合目录：
- V1：`$MODELS/FastH3-VSA-Fused/FL2VA`（由 base H3 FL2VA + adapter 融合，可用参考仓 `prepare_fasth3_vsa.py` 制备）
- Omni：`$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA`（由 Omni 8-Step-V1 + base H3 Ref2VA 转换/组装，可用参考仓 `prepare_fasth3_omni_8step.py` 制备）
- 参考工具与完整说明：https://gitcode.com/Ascend-SACT/MiniMax-H3-FastH3-NPU

关键文件：
- V1 模型目录：`$MODELS/FastH3-VSA-Fused/FL2VA`
- Omni 模型目录：`$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA`
- LightVAE：`$MODELS/lightvae/lightvae-lite-h3-decoder.safetensors`

## 5. 启动服务

### 5.1 公共环境变量

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7       # 4 卡；8 卡改为 0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_NPU_SOCKET_PORT_RANGE=22000-22999
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=7200
export FASTVIDEO_BSA_BLOCK_SIZE=64
export MODELS=/path/to/models
export LIGHTVAE="$MODELS/lightvae/lightvae-lite-h3-decoder.safetensors"
```

数值 `N` 为卡数（4 卡填 4，8 卡填 8），以下并行参数都必须与卡数一致：`--num-gpus N --usp N --text-encoder-tp-size N --vae-patch-parallel-size N`。

### 5.2 V1 默认配置（BF16 + 官方 VAE）

```bash
N=4
vllm serve "$MODELS/FastH3-VSA-Fused/FL2VA" \
  --served-model-name fasth3-omni \
  --omni --host 0.0.0.0 --port 9160 \
  --trust-remote-code --task-type fl2va \
  --init-timeout 7200 --stage-init-timeout 7200 \
  --enable-distributed-layerwise-offload \
  --num-gpus "$N" --usp "$N" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 --ring 1 \
  --text-encoder-tp-size "$N" \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size "$N" \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --fastvideo-vsa-sparsity 0.9
```

### 5.3 V1 极速配置（MXFP8 + LightVAE + LOSSY_OPT）

```bash
N=4
export H3_LOSSY_OPT=1   # 有损优化：VAE stack_tiling + audio decode BF16；默认不开启
vllm serve "$MODELS/FastH3-VSA-Fused/FL2VA" \
  --served-model-name fasth3-omni \
  --omni --host 0.0.0.0 --port 9161 \
  --trust-remote-code --task-type fl2va \
  --init-timeout 7200 --stage-init-timeout 7200 \
  --enable-distributed-layerwise-offload \
  --num-gpus "$N" --usp "$N" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 --ring 1 \
  --text-encoder-tp-size "$N" \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size "$N" \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --additional-config "{\"lightvae_decoder_path\":\"${LIGHTVAE}\"}" \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --fastvideo-vsa-sparsity 0.9
```

### 5.4 Omni 默认配置（BF16 + 官方 VAE）

```bash
N=4
unset H3_LOSSY_OPT
vllm serve "$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA" \
  --served-model-name fasth3-omni \
  --omni --host 0.0.0.0 --port 9162 \
  --trust-remote-code --task-type ref2va \
  --init-timeout 7200 --stage-init-timeout 7200 \
  --enable-distributed-layerwise-offload \
  --num-gpus "$N" --usp "$N" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 --ring 1 \
  --text-encoder-tp-size "$N" \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size "$N" \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --fastvideo-vsa-sparsity 0.9
```

### 5.5 Omni 极速配置（MXFP8 + LightVAE + LOSSY_OPT）

```bash
N=4
export H3_LOSSY_OPT=1
vllm serve "$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA" \
  --served-model-name fasth3-omni \
  --omni --host 0.0.0.0 --port 9163 \
  --trust-remote-code --task-type ref2va \
  --init-timeout 7200 --stage-init-timeout 7200 \
  --enable-distributed-layerwise-offload \
  --num-gpus "$N" --usp "$N" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 --ring 1 \
  --text-encoder-tp-size "$N" \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size "$N" \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --additional-config "{\"lightvae_decoder_path\":\"${LIGHTVAE}\"}" \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --fastvideo-vsa-sparsity 0.9
```

说明：
- 默认配置不传 `--diffusion-quantization-config`、不传 LightVAE `--additional-config`、不设置 `H3_LOSSY_OPT`。
- `H3_LOSSY_OPT=1` 是显式有损开关：VAE `stack_tiling` + audio VAE 的 `dec_in_proj/decoder` BF16（encoder 保持 FP32）。
- 旧变量 `FASTH3_*` / `MINIMAX_H3_VAE_RESIDENT` / `MINIMAX_H3_PROMPT_CACHE` 不再读取；缓存、resident VAE、QTrim/BSA pair/head-chunk 等按 release/精度自动启用。

## 6. 验证与停止

等待 `/health` 200 后再发请求；首次请求包含图编译/预热：

```bash
until curl -sf http://127.0.0.1:9160/health >/dev/null; do sleep 5; done
curl -s http://127.0.0.1:9160/v1/models
```

请求与输出参数（1344x768、24fps、H3 帧数对齐 124/243/362、V1 4 steps / Omni 8 steps）参考：
`https://gitcode.com/Ascend-SACT/MiniMax-H3-FastH3-NPU`

停止服务优先 `SIGTERM`，避免 `kill -9` 污染 NPU。
