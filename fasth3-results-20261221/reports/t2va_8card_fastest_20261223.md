# T2VA 8 卡最快性能（2026-12-23）

配置：`FastH3-VSA-Fused/FL2VA`，NPU 0–7（8 卡，SP=8），T2VA，1344×768，362 帧（15.083 s），24 fps，4 steps，tile64，sparsity 0.9，MXFP8 transformer。

## 结果（3 次）

| 变体 | X-Inference 中位 (s) | 端到端 wall 中位 (s) | DiT diffuse 中位 (s) | 峰值显存 (MB) | 输出 MD5 |
|---|---:|---:|---:|---:|---|
| A：head-chunk overlap `3,4`（推荐） | 13.412 | 13.452 | 11.547 | 15,320 | `92a83e7e1522c612cb08ce044df77ccc` |
| B：关闭 head-chunk overlap | 13.463 | 13.502 | 11.559 | 26,060 | `92a83e7e1522c612cb08ce044df77ccc` |
| C：A + VQ prefetch | 13.428 | 13.461 | 11.523 | 15,320 | `92a83e7e1522c612cb08ce044df77ccc` |

A 组三次明细：X-Inference 13.411 / 13.412 / 13.468 s，wall 13.452 / 13.447 / 13.505 s，DiT 11.5465 / 11.5245 / 11.5822 s，峰值显存 15,320 MB。三次输出逐 bit 相同，MD5 `92a83e7e1522c612cb08ce044df77ccc`；ffprobe：1344×768、24 fps、362 帧、AAC 32 kHz stereo、15.083 s。


## 5s / 10s / 15s 完整矩阵（同 A 配置，8 卡，3 次）

| 时长 | 帧数 | X-Inference 中位 (s) | wall 中位 (s) | DiT diffuse 中位 (s) | 峰值显存 (MB) | 输出 MD5 |
|---|---:|---:|---:|---:|---:|---|
| 5s | 124 | 4.022 | 4.049 | 3.317 | 9,958 | `2cc6ed8bd951dfc06e6255df82a9d4f9` |
| 10s | 243 | 8.018 | 8.051 | 6.684 | 12,678 | `998f3a7946b38567cc49f390dd12a1f6` |
| 15s | 362 | 13.412 | 13.452 | 11.547 | 15,320 | `92a83e7e1522c612cb08ce044df77ccc` |

三次输出逐 bit 一致；分辨率均为 1344×768（768P），24 fps。15s 对应 362 帧（15.083 s）。

## 对比

- 相对旧 8 卡 BF16 基线（E2E 约 28.0 s、DiT 约 16.5 s）：E2E 约 −52%，DiT 约 −30%。
- 相对 4 卡 MXFP8 最快（E2E 25.074 s、DiT 22.291 s）：E2E 约 −46.3%，DiT 约 −48.2%。

## 复现配置

```bash
export H3_RELEASE=v1 H3_GPUS=0,1,2,3,4,5,6,7 H3_NPROC=8
export FASTH3_TRANSFORMER_MXFP8=1 FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export FASTH3_V4_VAE=1 FASTH3_PREENCODE_MP4=1 FASTH3_VAE_STACK_TILING=1
export FASTH3_BSA_PAIR=1 FASTH3_BSA_FUSED_MASKS=1
export FASTH3_FUSED_LAYOUT=1 FASTH3_FUSED_GATE_RES=1 FASTH3_FUSED_QK_ROPE=1
export FASTH3_FUSED_MXFP8_FFN=1 FASTH3_SHARE_ACT_QUANT=1
export FASTH3_HEAD_CHUNK_OVERLAP=1 FASTH3_HEAD_CHUNK_PLAN=3,4
export MINIMAX_H3_PROMPT_CACHE=1 FASTH3_MEDIA_CACHE=1
```

脚本：`experiments/v1_8card_t2va_fastest.sh`（调用 `experiments/v1_4card_mxfp8_only.sh` 并覆盖上述 8 卡/头分块配置）。

响应头：`reports/t2va_8card_fastest_20261223_headers/`；请求日志：`reports/t2va_8card_fastest_20261223_{a,b,c}_requests.log`。
