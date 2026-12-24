# Baseline model and config

## 模型

| 配置 | 权重目录 | 上游来源 | task | steps | tile | sparsity |
| --- | --- | --- | --- | ---: | ---: | ---: |
| V1 | `FastH3-VSA-Fused/FL2VA` | MiniMax-H3 FL2VA + FastH3 4-step V1 LoRA | `t2va`, `fl2va` | 4 | 64 | 0.9 |
| Omni | `FastH3-Omni-8-Step-Fused/Ref2VA` | FastVideo FastH3 Omni 8-Step-V1 + MiniMax-H3 Ref2VA | `ref2va` | 8 | 128 | 0.9 |

## 请求合同

- 分辨率：1344×768，fps 24
- 帧数：124（5s）/ 243（10s）/ 362（15s），H3 按 17n+5 对齐
- V1：4 steps；Omni：8 steps
- seed 48，flow_shift 12.0，audio_flow_shift 3.0
- Omni Ref2VA：sparsity 0.9、ref_keep_rate 0.1、P2 multi-region、tile128
- V1：tile64、FASTVIDEO_VSA
- `preencode_mp4=true`（与既有基线一致）

## 档位

| 档位 | DiT | 视频 VAE | 有损开关 |
| --- | --- | --- | --- |
| default | BF16 原精度 | official decoder | `H3_LOSSY_OPT=0` |
| fastest | MXFP8 transformer | LightVAE | `H3_LOSSY_OPT=1` |

## 约束

- 默认路径不得降低精度；有损优化必须显式开关（当前唯一开关 `H3_LOSSY_OPT`）。
- 旧 `FASTH3_*` / `MINIMAX_H3_*` 环境变量已清理，不参与运行时；MXFP8 使用原生 `--diffusion-quantization-config`，LightVAE 使用原生 `--additional-config`。
- V1 保持 4 steps / tile64 / sparsity 0.9；Omni 保持 8 steps / tile128 / sparsity 0.9 / P2 multi-region。
