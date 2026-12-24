# EXP-20261223-01: T2VA 8-card fastest

- 关联报告：`02-analysis/source-reports/t2va_8card_fastest_20261223.md`
- 配置：V1/FL2VA，8 卡 0–7，SP=8，4 steps，tile64，sparsity0.9，MXFP8 + head-chunk overlap `3,4` + fused FFN/shared activation quant + LightVAE + LOSSY_OPT。

## 结果（3 次，MXFP8）
| 变体 | X-Inference 中位 s | wall 中位 s | DiT 中位 s | 峰值 MB | MD5 |
|---|---:|---:|---:|---:|---|
| A head-chunk `3,4` | 13.412 | 13.452 | 11.547 | 15320 | `92a83e7e1522c612cb08ce044df77ccc` |
| B 关闭 head-chunk | 13.463 | 13.502 | 11.559 | 26060 | `92a83e7e1522c612cb08ce044df77ccc` |
| C A+VQ prefetch | 13.428 | 13.461 | 11.523 | 15320 | `92a83e7e1522c612cb08ce044df77ccc` |

- 5s X 4.022s / wall 4.049s / DiT 3.317s，MD5 `2cc6ed8bd951dfc06e6255df82a9d4f9`
- 10s X 8.018s / wall 8.051s / DiT 6.684s，MD5 `998f3a7946b38567cc49f390dd12a1f6`
- 15s 362f 逐 bit 一致；分辨率 1344x768/24fps/AAC 32kHz stereo

## 结论
V1 8 卡极速配置采纳；head-chunk overlap 降低显存并略快；VQ prefetch 收益小且波动，未作为默认。
