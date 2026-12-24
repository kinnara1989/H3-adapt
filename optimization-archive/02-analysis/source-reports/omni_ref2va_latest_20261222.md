# Omni Ref2VA 最新完整矩阵（2026-12-22）

配置：FastH3-Omni-8-Step-Fused/Ref2VA，NPU 4–7，SP=4，8 steps，tile128，sparsity 0.9，ref_keep_rate 0.1，P2 multi-region，MXFP8 transformer。

服务端配置对应 `source/` 与 `experiments/` 中的当前源码快照；本次结果目录为 `v1_ref2va_stack1_full`（defer gate + 3D residual + copy prefetch 改 compute stream + V5 fused layout + split Q/KV projection + QTrim + uneven uniform heads 14/14/14/14）。

## 端到端结果（单次，X-Inference-Time-S）

| 场景 | 帧数 | 旧基线 E2E (s) | 目标 <40% (s) | 最新 E2E (s) | DiT diffuse (s) | 输出 MD5 |
|---|---:|---:|---:|---:|---:|---|
| img_base 5s | 124 | 42.884 | 25.730 | 24.992 | 23.568 | `e1002f2b57875b2d54fa066fdac08df4` |
| img_base 10s | 243 | 75.062 | 45.037 | 47.878 | 44.901 | `79218a68ef3dce74a798e90566fb8f9b` |
| img_base 15s | 362 | 116.880 | 70.128 | 75.155 | 71.046 | `2e5994d0e8358337f0fab4fabf21f4b9` |
| va_base 5s | 124 | 71.891 | 43.135 | 37.651 | 36.452 | `20bed37ca604754bf73d94662b942823` |
| va_base 10s | 243 | 115.342 | 69.205 | 70.517 | 64.577 | `45d37e3def015d4f3b2ddfb2ce4b08a4` |
| va_base 15s | 362 | 156.682 | 94.009 | 95.845 | 92.608 | `6fbbe0c571306247f82207e545a1f4d6` |

目标为旧基线 E2E 的 60%。当前达成：img_base 5s、va_base 5s；其余场景尚有差距（img_base 10s +2.84s、img_base 15s +5.03s、va_base 10s +1.31s、va_base 15s +1.84s）。

## 质量与说明

- 输出均为 1344×768、24fps、对应帧数 + AAC 32kHz stereo，HTTP 200。
- 本矩阵相对旧稳定参考 `v1_ref2va_tileauto_cache`（img10 MD5 `8181ba4b7485518666e81a94a5e8371b`）启用了 V5 fused layout；V5 pool 浮点归约顺序与原路径存在 ~3.8e-6 差异，会改变少数 top-k 边界选择，因此输出 MD5 与旧参考不同（img_base_10s 与旧参考 SSIM≈0.71/PSNR≈18.7dB，处于既有 MXFP8 差异量级）。
- 若要求与旧参考逐 bit 一致，应关闭 `FASTH3_FUSED_LAYOUT_V5`（并保留 split Q/KV projection、defer gate、3D residual 等 bitwise-exact 路径）；后续候选（split-projection v2 / M-split / gather3）仍在验证中，未纳入本归档结果。
- 峰值显存：img 约 14.3–27.9GB，va 约 41.7–48.7GB（X-Peak-Memory-MB，详见 headers）。

## 归档内容

- `source/`：最新 DiT/attention/ops 优化源码与 V4 VAE/pipeline overlay 快照；
- `experiments/`：服务启动、profile、Ref2VA 矩阵与单请求脚本；
- `videos/latest/omni_ref2va_*.mp4`：本次完整矩阵六个输出视频；
- `reports/omni_ref2va_stack1_20261222_headers/`：六个请求的完整响应头；
- `reports/omni_ref2va_stack1_20261222_requests.log`：请求计时日志。
