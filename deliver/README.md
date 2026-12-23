# FastH3 on Ascend A5 NPU — 部署指导

> 本交付面向 **A5** 平台（镜像 `quay.io/ascend/vllm-omni:v0.34.0-a5`）。当前 QTrim `.so` 与验证结果均基于 A5 环境；若部署到其它 SOC，需要按 `operators/qtrim/README.md` 重新编译。

## 1. 背景说明

### 1.1 功能

在 **A5** NPU 上运行 MiniMax H3 系列视频生成模型，使用 vLLM-Omni 的 OpenAI 兼容 Video API。本交付覆盖：

- **V1（FastH3-VSA-Fused/FL2VA）**：支持 T2VA、FL2VA，4 steps，tile64，sparsity 0.9
- **Omni（FastH3-Omni-8-Step-Fused/Ref2VA）**：仅 Ref2VA（3 图参考、音视频参考），8 steps，tile128，sparsity 0.9

支持两种部署档位：

| 档位 | DiT 精度 | 视频 VAE | 说明 |
| --- | --- | --- | --- |
| 默认（default） | BF16 原精度 | 官方 VAE decoder | 不启用有损优化；`H3_LOSSY_OPT` 默认关闭 |
| 极速（fastest） | MXFP8 transformer | LightVAE decoder | 显式设置 `H3_LOSSY_OPT=1`（VAE stack_tiling + audio decode BF16，有损） |

### 1.2 模型配置与任务支持

| config | 权重目录（相对 `$MODELS/`） | 上游权重 | 支持的 task | 步数 | 注意力后端 | sparsity | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v1` | `FastH3-VSA-Fused/FL2VA` | MiniMax-H3 FL2VA + FastH3 4-step V1 LoRA | `t2va`, `fl2va` | 4 | `FASTVIDEO_VSA` | 0.9 | VSA 4-step |
| `omni` | `FastH3-Omni-8-Step-Fused/Ref2VA` | FastVideo FastH3 Omni 8-Step-V1 + MiniMax-H3 Ref2VA | `ref2va` | 8 | `FASTVIDEO_VSA` | 0.9 | Omni 仅 Ref2VA |

> `v1` 启动时写 `--task-type fl2va`，请求体通过 `extra_params.task` 选择 `t2va` 或 `fl2va`；`omni` 启动时写 `--task-type ref2va`。

> 旧版 `FASTH3_*`、`MINIMAX_H3_VAE_RESIDENT`、`MINIMAX_H3_PROMPT_CACHE` 等环境变量已不再读取；生产优化按 release/精度自动启用。唯一保留的自定义开关是 `H3_LOSSY_OPT`（默认 0）。

### 1.3 服务形态

| 项目 | 值 |
| --- | --- |
| 服务框架 | vLLM-Omni (`vllm serve --omni`)，OpenAI 兼容 Video API |
| 模型形态 | 预融合/转换后的 HF 目录 |
| 并行策略 | `--num-gpus N --usp N --ring 1 --text-encoder-tp-size N`（N = 卡数） |
| VAE 参数 | `--vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size N` |
| 默认部署端口 | 示例使用 9160/9161/9162/9163；可自行调整 |

---

## 2. 环境准备

### 2.1 硬件

当前交付在 **A5** 平台验证（`npu-smi` 设备显示为 `Ascend950DT`）；其它 SOC 需确认架构兼容并按需重编 QTrim operator。

### 2.2 镜像

当前实际使用镜像：

| 项目 | 值 |
| --- | --- |
| 镜像 | `quay.io/ascend/vllm-omni:v0.34.0-a5` |
| Image ID | `sha256:4081d9b59ef1da0315f97ea0de04cd90ee377f13299f68c602c92bb1eeb66ebd` |

容器内已包含 CANN、torch/torch_npu、transformers、diffusers、numpy、MindIE-SD 等依赖。vLLM-Omni 源码树固定位于：

```text
/vllm-workspace/vllm-omni
```

> `/vllm-workspace/vllm-omni` 位于容器内，不要用宿主机目录覆盖。

### 2.3 软件基线

| 项目 | 值 |
| --- | --- |
| vllm-omni 基线 commit | `06a28821a7f72bdb436c3df656b10f67fded0846` |
| 目标源码路径 | `/vllm-workspace/vllm-omni` |
| Source patch | `patches/0001_h3_prod.patch` |
| QTrim 二进制 | `operators/qtrim/queue.so`、`operators/qtrim/trim.so` |

### 2.4 交付包目录与路径约定

建议在宿主机准备单一挂载目录 `fasth3-bundle/`，容器只挂载这个目录：

```text
fasth3-bundle/                        # 宿主机目录，整体挂载到容器 /workspace/fasth3
├── deliver/                          # 本交付包
├── models/                           # 模型/融合产物
└── assets/                           # 请求素材
```

容器内路径：

```bash
export FASTH3_ROOT=/workspace/fasth3
export DELIVER=${FASTH3_ROOT}/deliver
export MODELS=${FASTH3_ROOT}/models
export ASSETS=${FASTH3_ROOT}/assets
```

交付包目录：

```text
deliver/                              # 本交付包
├── README.md                         # 本部署指导
├── patches/
│   ├── 0001_h3_prod.patch            # Python/Triton/配置等源码 patch
│   ├── BASE_COMMIT.txt
│   └── SHA256SUMS.txt
├── operators/
│   └── qtrim/
│       ├── queue.so                  # QTrim host wrapper
│       ├── trim.so                   # QTrim AscendC kernel
│       ├── SHA256SUMS.txt
│       ├── README.md                 # QTrim 安装/重建说明
│       └── source/                   # QTrim 源码与重建脚本
├── tools/                            # 权重预融合/转换脚本（容器内可直接运行）
│   ├── prepare_fasth3_vsa.py
│   ├── prepare_fasth3_omni_8step.py
│   ├── convert_fasth3_8step_v2.py
│   └── README.md
├── source/                           # 内部归档的清理后源码
└── TEST_RESULTS.md / test_results/   # 4 卡复测结果
```

路径约定：
- `/vllm-workspace/vllm-omni` 为**固定绝对路径**（容器内 vllm-omni 源码树）。
- 交付包、模型、素材、端口等路径可随新环境变化，使用 `$DELIVER`、`$MODELS`、`$ASSETS` 等变量。

---

## 3. 创建容器（宿主机执行）

在宿主机 `fasth3-bundle/` 的父目录执行：

```bash
export FASTH3_BUNDLE=$PWD/fasth3-bundle
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a5

docker run -itd --name fasth3-a5 \
  --net=host --ipc=host --shm-size=64g --privileged \
  --ulimit memlock=-1:-1 \
  --device=/dev/davinci0 --device=/dev/davinci1 \
  --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 \
  --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v "${FASTH3_BUNDLE}:/workspace/fasth3" \
  -v /dev/shm:/dev/shm \
  "${IMAGE}" bash

docker exec -it fasth3-a5 bash
```

进入容器后设置路径：

```bash
export FASTH3_ROOT=/workspace/fasth3
export DELIVER=${FASTH3_ROOT}/deliver
export MODELS=${FASTH3_ROOT}/models
export ASSETS=${FASTH3_ROOT}/assets
```

> 使用 `--net=host`，容器内服务端口直接映射到宿主机，无需 `-p`；请确保宿主机端口未被占用。
>
> `--ulimit memlock=-1:-1` 用于解除容器 64MB locked-memory 限制；8 卡 DLO 的 `pin_memory` 初始化需要该设置，否则可能报 `aclrtMallocHostWithCfg error 207001`。如果容器已经创建，可在容器内以 root 执行 `ulimit -Hl unlimited; ulimit -l unlimited` 后再启动服务。

后续权重下载/融合、patch、QTrim `.so` 拷贝和服务启动均在**容器内**执行；宿主机只负责准备 `fasth3-bundle/` 和启动容器。

---

## 4. 模型权重下载

在容器内执行（也可以先在宿主机下载到 `fasth3-bundle/models/`，再进容器继续）：

```bash
export MODELS=/workspace/fasth3/models
mkdir -p "$MODELS"

# 1) MiniMax-H3 base（FL2VA、Ref2VA）
hf download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/*" "Ref2VA/*" \
  --local-dir "$MODELS/MiniMax-H3"

# 2) V1 4-step adapter（受限仓库，需要 hf auth login 且有权限）
hf download FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA \
  --local-dir "$MODELS/fasth3-lora"

# 3) Omni 8-Step-V1 full checkpoint
hf download FastVideo/FastVideo-FastH3-Omni-8-Step-V1 \
  --local-dir "$MODELS/FastVideo-FastH3-Omni-8-Step-V1"

# 4) LightVAE 视频 decoder（极速配置使用；默认配置不传）
hf download lightx2v/LightVAE \
  --include "lightvae-lite-h3-decoder.safetensors" \
  --local-dir "$MODELS/lightvae"
```

模型地址：
- https://huggingface.co/MiniMaxAI/MiniMax-H3
- https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA
- https://huggingface.co/FastVideo/FastVideo-FastH3-Omni-8-Step-V1
- https://huggingface.co/lightx2v/LightVAE

---

## 5. 源码 patch 与 QTrim 二进制安装（容器内执行）

### 5.1 应用源码 patch

```bash
export DELIVER=/workspace/fasth3/deliver
cd /vllm-workspace/vllm-omni

# 可选：校验 patch 校验和
(cd "$DELIVER/patches" && sha256sum -c SHA256SUMS.txt)

git apply --check "$DELIVER/patches/0001_h3_prod.patch"
git apply "$DELIVER/patches/0001_h3_prod.patch"
```

如果目标目录不是 git 仓库，也可以：

```bash
cd /vllm-workspace/vllm-omni
patch -p1 --dry-run < "$DELIVER/patches/0001_h3_prod.patch"
patch -p1 < "$DELIVER/patches/0001_h3_prod.patch"
```

如果 `git apply --check` 失败，先确认基线为 `06a28821a7f72bdb436c3df656b10f67fded0846` 且源码树无其他改动。

### 5.2 安装 QTrim 二进制

`.so` 先在宿主机随 `fasth3-bundle/deliver/operators/qtrim/` 放入挂载目录；然后在**容器内**拷贝到固定 vllm-omni 路径：

```bash
mkdir -p /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib
cp "$DELIVER/operators/qtrim/queue.so" \
   "$DELIVER/operators/qtrim/trim.so" \
   /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/
chmod +x /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/*.so
```

校验：

```bash
python3 -c "import vllm_omni; print(vllm_omni.__file__)"
ls -l /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/
```

说明：`h3_qtrim.py` 从模块相对路径 `lib/queue.so` 加载 QTrim 库；`.so` 属于二进制，需单独拷贝或使用 binary patch。若 SOC/CANN 与验证环境不同，按 `operators/qtrim/README.md` 重编。

---

## 6. 权重预融合/转换（容器内执行）

`patches/0001_h3_prod.patch` 应用后，vllm-omni 已包含融合所需模块。使用 `deliver/tools/` 中归档的脚本直接生成服务需要的预融合模型目录：

### 6.1 V1：base H3 FL2VA + 4-step V1 adapter

```bash
python3 "$DELIVER/tools/prepare_fasth3_vsa.py" \
  --base-model "$MODELS/MiniMax-H3/FL2VA" \
  --adapter "$MODELS/fasth3-lora/vsa-datafree/adapter_model.safetensors" \
  --output "$MODELS/FastH3-VSA-Fused/FL2VA"

python3 "$DELIVER/tools/prepare_fasth3_vsa.py" \
  --output "$MODELS/FastH3-VSA-Fused/FL2VA" --verify-only
```

产物：`$MODELS/FastH3-VSA-Fused/FL2VA`

### 6.2 Omni：Omni 8-Step-V1 转换/组装为 Ref2VA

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

产物：`$MODELS/FastH3-Omni-8-Step-Fused/Ref2VA`

### 6.3 LightVAE

无需融合，直接使用单文件：
`$MODELS/lightvae/lightvae-lite-h3-decoder.safetensors`

如果已有现成预融合目录，可跳过本节，直接确认目录存在即可。

---

## 7. 服务部署（容器内执行）

### 7.1 公共环境变量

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

export MODELS=/workspace/fasth3/models
export LIGHTVAE="$MODELS/lightvae/lightvae-lite-h3-decoder.safetensors"
```

并行参数中的 `N` 为卡数；4 卡用 4，8 卡用 8：
`--num-gpus N --usp N --text-encoder-tp-size N --vae-patch-parallel-size N`。

### 7.2 V1 默认配置（BF16 + 官方 VAE）

```bash
N=4
unset H3_LOSSY_OPT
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

### 7.3 V1 极速配置（MXFP8 + LightVAE + LOSSY_OPT）

```bash
N=4
export H3_LOSSY_OPT=1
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

### 7.4 Omni 默认配置（BF16 + 官方 VAE）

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

### 7.5 Omni 极速配置（MXFP8 + LightVAE + LOSSY_OPT）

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
- 默认配置：不传 `--diffusion-quantization-config`、不传 LightVAE `--additional-config`、不设置 `H3_LOSSY_OPT`。
- 极速配置：MXFP8 与 LightVAE 都使用原生 CLI 参数；`H3_LOSSY_OPT=1` 显式开启有损优化。
- `H3_LOSSY_OPT=1` 包含：VAE `stack_tiling`（非 bitwise，历史 SSIM≈0.9854）与 audio VAE 的 `dec_in_proj`/`decoder` BF16（encoder 保持 FP32）。默认关闭，严格精度场景不要开启。

### 7.6 就绪检查与停止

```bash
until curl -sf http://127.0.0.1:9160/health >/dev/null; do sleep 5; done
curl -s http://127.0.0.1:9160/v1/models
```

首次推理包含图编译/预热，建议先发短请求 warmup。停止服务优先 `SIGTERM`，避免 `kill -9` 污染 NPU。

---

## 8. 服务调用

请求参数与既有基线保持一致：
- 分辨率 `1344x768`，fps `24`
- 帧数：`124`（5s）、`243`（10s）、`362`（15s）
- V1：`num_inference_steps=4`；Omni：`8`
- `seed=48`、`flow_shift=12.0`、`guidance_scale=1.0`、`true_cfg_scale=1.0`
- `extra_params` 中按 task 设置 `task` 与 `audio_flow_shift=3.0`

T2VA 示例：

```bash
export BASE_URL=http://localhost:9160
curl -X POST "${BASE_URL}/v1/videos/sync" \
  -H "Accept: video/mp4" \
  -F "model=fasth3-omni" \
  -F "prompt=<${PROMPT_FILE}" \
  -F "aspect_ratio=16:9" \
  -F "short_edge=768" \
  -F "num_frames=124" \
  -F "fps=24" \
  -F "num_inference_steps=4" \
  -F "guidance_scale=1.0" \
  -F "true_cfg_scale=1.0" \
  -F "seed=48" \
  -F "flow_shift=12.0" \
  -F 'extra_params={"task":"t2va","audio_flow_shift":3.0,"preencode_mp4":true}' \
  -o output.mp4
```

Ref2VA（音视频参考）示例：

```bash
export BASE_URL=http://localhost:9162
curl -X POST "${BASE_URL}/v1/videos/sync" \
  -H "Accept: video/mp4" \
  -F "model=fasth3-omni" \
  -F "prompt=<${PROMPT_FILE}" \
  -F "width=1344" \
  -F "height=768" \
  -F "num_frames=124" \
  -F "fps=24" \
  -F "num_inference_steps=8" \
  -F "guidance_scale=1.0" \
  -F "true_cfg_scale=1.0" \
  -F "seed=48" \
  -F "flow_shift=12.0" \
  -F "input_references=@reference_video.mp4;type=video/mp4" \
  -F "input_references=@reference_audio.mp3;type=audio/mpeg" \
  -F 'extra_params={"task":"ref2va","audio_flow_shift":3.0,"preencode_mp4":true}' \
  -o output_ref2va.mp4
```

输出校验：`1344x768`、`24fps`、实际帧数 `124/243/362`、包含音轨；V1 4 steps，Omni 8 steps。

---

## 附录：交付内容说明

| 路径 | 用途 |
| --- | --- |
| `patches/0001_h3_prod.patch` | 源码 patch（Python/Triton/配置，含 new files 与 `layer.py` hook） |
| `patches/BASE_COMMIT.txt` | vllm-omni 基线 commit |
| `patches/SHA256SUMS.txt` | patch 校验和 |
| `operators/qtrim/queue.so`、`trim.so` | QTrim 预编译二进制 |
| `operators/qtrim/README.md` | QTrim 安装与重建说明 |
| `operators/qtrim/source/` | QTrim 源码与构建脚本 |
| `tools/` | 权重预融合/转换脚本（`prepare_fasth3_vsa.py`、`prepare_fasth3_omni_8step.py`、`convert_fasth3_8step_v2.py`） |
| `source/` | 内部归档源码（清理后 optimizations、v4_overlay、vllm_omni 改动文件、scripts、qtrim） |
| `TEST_RESULTS.md`、`test_results/` | 4 卡复测性能与媒体校验结果 |

4 卡和 8 卡清理后性能与媒体校验结果见 `TEST_RESULTS.md` 与 `test_results/`。
