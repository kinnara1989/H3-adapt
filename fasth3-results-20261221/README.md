# FastH3 实验产物归档（2026-12-21）

本目录归档 FastH3 V1/Omni 在 Ascend 950、NPU 4–7、SP=4 上的 DiT 优化代码、分析脚本和实测报告。

## 目录

- `reports/`：优化历史、候选结论和 MXFP8 实验记录；
- `analysis/`：trace、PMU、HCCL、mask、KV 复用和关键路径分析；
- `source/`：V1/Omni BF16 优化源码、Ascend-C qtrim 原型及调度代码；
- `experiments/`：可复现实验脚本；
- `upstream/`：GitCode `Ascend-SACT/MiniMax-H3-FastH3-NPU` 上游交付说明和校验元数据。

## 已验证性能

| 路径 | 配置 | 最新 DiT 结果 |
|---|---|---:|
| V1 BF16 | 4 steps、tile64、sparsity 0.9 | 约 10.97% 降低 |
| Omni BF16 | 8 steps、tile128、sparsity 0.9、P2 multi-region | 约 1.65%–2.77% 降低 |
| Omni MXFP8 | 8 steps、tile128、sparsity 0.9 | 17.16% 降低（单次 5s VA） |
| V1 MXFP8 | 4 steps、tile64、sparsity 0.9 | **27.91% 降低（362 帧三次中位）** |

V1 MXFP8 最新结果来自 `v1_mxfp8.hUS8Yclb`：

```text
BF16 median:   DiT 32.3479 s, E2E 47.614 s, peak 20,510 MB
MXFP8 median:  DiT 23.3204 s, E2E 39.953 s, peak 44,136 MB
DiT reduction: 27.9077%
SSIM:          0.706027
PSNR:          17.663506 dB
```

MXFP8 是显式可选特性，默认 BF16。它显著降低 DiT 时间，但会改变视频输出并增加显存，不能作为 bit-exact BF16 优化。

## 复现

```bash
# V1 MXFP8 4-card A/B（正式 362 帧运行三次）
bash experiments/v1_mxfp8_ab.sh

# Omni MXFP8 快速 A/B
bash experiments/mxfp8_omni_quick.sh
```

服务脚本通过 `FASTH3_TRANSFORMER_MXFP8=1` 开启 MXFP8，未设置或设置为 `0` 时保持 BF16。

## 最新视频产物

`videos/latest/` 只保留最新代表性结果：

- `v1_t2va_f124_mxfp8_8card_fastest_4.022s.mp4` / `v1_t2va_f243_mxfp8_8card_fastest_8.018s.mp4` / `v1_t2va_f362_mxfp8_8card_fastest_13.412s.mp4`：8 卡 T2VA MXFP8 5/10/15s（1344×768 768P、24fps）3 次中位 X-Inference 4.022 / 8.018 / 13.412 s，DiT 3.317 / 6.684 / 11.547 s，峰值 9.96 / 12.68 / 15.32 GB；各时长 3 次 MD5 一致。 对应最新 8 卡最快结果：X-Inference 13.412 s、端到端 wall 13.447 s、DiT diffuse 11.547 s、峰值显存 15,320 MB；1344×768 / 362 帧 / 24 fps + AAC 32 kHz stereo；8 卡 SP=8、4 steps、tile64、sparsity 0.9、MXFP8、fused FFN、shared activation quant、BSA pair-split、head-chunk overlap(3+4)、VAE stack tiling；3 次输出 MD5 一致 `92a83e7e1522c612cb08ce044df77ccc`；相对旧 8 卡 BF16 E2E 约 −52%。
- `v1_t2va_f362_mxfp8_fastest_25.074s.mp4` 对应最新 4 卡最快结果：E2E 25.074 s、DiT 22.291 s、1344×768 / 362 帧 / 24 fps + AAC 32 kHz stereo，开启 MXFP8、preencode MP4、prompt cache、head-chunk overlap、shared activation quant、fused gate untile 和 VAE stack tiling；音频 PCM 与上一版逐样本一致，视频相对上一版 SSIM 0.9854（VAE tile 合批带来的数值舍入差异）；
- `v1_t2va_f362_bf16_run3.mp4` / `v1_t2va_f362_mxfp8_run3.mp4`：V1 362 帧 BF16 与 MXFP8；
- `omni_va_f124_bf16.mp4` / `omni_va_f124_mxfp8.mp4`：Omni 124 帧 BF16 与 MXFP8；
- `MD5SUMS.txt`：文件校验值。

## 范围说明

归档只包含源码、脚本、CSV、日志摘要和 Markdown 报告，不包含 32GB profiling trace、模型权重和 MP4 大文件。所有实验均只优化 DiT；VAE、音频和文本编码没有纳入 DiT 性能结论。
