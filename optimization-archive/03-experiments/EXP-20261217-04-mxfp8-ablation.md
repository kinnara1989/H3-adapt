# EXP-20261217-04: MXFP8 选择性量化与消融

- 原始记录：`03-experiments/raw-mxfp8/`、`02-analysis/source-reports/mxfp8_experiments.md`
- 配置：V1 4 卡 4–7/SP4/4 steps/sparsity0.9/tile64，362 帧，输入相同 prompt/seed

## 主要结果
| 编号 | 配置 | DiT 中位/结果 | 质量 | 结论 |
|---|---|---|---|---|
| BF16-A10 | BF16 全量 A1–A10 | 28.7457 s | 参考 | 参考基线 |
| MXFP8-01 | 全量 MXFP8 | 23.2684 s | SSIM 0.707942 / PSNR 17.46dB | 可选极速路径 |
| MXFP8-02 | 仅 MLP 100 层 MXFP8 | 25.9648 s | SSIM 0.716639 / PSNR 17.96dB | 选择性量化收益有限 |
| MXFP8-03 | MXFP8 + DLO resident 50 | 24.9370 s | 与 01 同 MD5 | 比 01 慢 7.17%，不采用 |
| MXFP8-04 | 跨请求 resident 生命周期 | 23.2459 s | 与 01 同 MD5 | 收益 0.10%，占显存 ~80GB，不采用 |
| MXFP8-05 | 全量 MXFP8 + BSA pair split | 23.4775 s | SSIM 0.707942 | 比 01 慢 0.90%，拒绝 |
| MXFP8-06 | pair 两分支并行 stream | 失败 | HTTP 500 / AICore timeout | 拒绝 |
| MXFP8-07 | NPUSHMEM AllToAll | 失败 | shmem_malloc 1.2GB 失败 | 拒绝 |
| MXFP8-09/10 | TeaCache/DLO | 失败 | 权重设备/layout metadata 冲突 | 拒绝 |
| BSA MXFP8 V3 | quant_mode=4/2/1 探针 | 不可用 | V3 限制 | 拒绝 |

## 结论
MXFP8 作为极速档可选路径；后续生产采用默认 BF16 / 极速 MXFP8+LightVAE+H3_LOSSY_OPT，MXFP8 下自动启用 fused FFN/shared activation quant。
