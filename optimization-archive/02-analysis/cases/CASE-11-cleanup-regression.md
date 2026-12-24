# CASE-11：环境变量/冗余代码清理与 4/8 卡回归

## 1. 目标与原则
1. vllm-omni 原生已支持的参数，不再新增同功能环境变量。
2. 实测更慢/失败/精度下降大 → 清理；已验证无损 → 默认保留并去 env；有损 → 统一显式开关，默认关闭。
3. 默认路径保持 BF16 + official VAE；极速档 MXFP8 + LightVAE + `H3_LOSSY_OPT=1`。

## 2. Before/After 配置收敛

| 能力 | 清理前 | 清理后 |
|---|---|---|
| MXFP8 | `FASTH3_TRANSFORMER_MXFP8=1` + `FASTH3_QUANT_CONFIG` | 原生 `--diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'` |
| MXFP8 FFN/shared quant | `FASTH3_FUSED_MXFP8_FFN=1` / `FASTH3_SHARE_ACT_QUANT=1` | 按 quant method 自动检测（BF16 自动关闭） |
| LightVAE | `FASTH3_LIGHTVAE_PATH` env | 原生 `--additional-config '{"lightvae_decoder_path":"..."}'` |
| VAE 有损优化 | `FASTH3_VAE_STACK_TILING=1` / `FASTH3_AUDIO_VAE_BF16=1` | 统一 `H3_LOSSY_OPT=1`（默认 0） |
| VAE resident/cache/noise | 多个分散 env | 默认行为；无 env |
| QKV split norm / QTrim / BSA pair / head-chunk/uneven / defer gate | 各自 env 开关/手工 plan | 按 release/模型/精度自动；自动 plan |
| 布局调参 | `FASTH3_POOL3` / `FASTH3_TILE_ORDER` / `FASTH3_P2_TILE_SHAPE` | 固定 `POOL3=0`、`thw`、`auto` |
| 删除文件 | M-split/prefix BSA/capture/旧布局等 | 已删；清理前快照保留在 `05-code/history/pre-cleanup/` |

## 3. 4/8 卡复测（2026-12-23）

### 4 卡 E2E（秒，default / fastest）
| 场景 | 5s | 10s | 15s |
|---|---:|---:|---:|
| V1 T2VA | 11.621 / 6.885 | 24.158 / 14.794 | 39.614 / 25.850 |
| V1 FL2VA | 14.429 / 9.166 | 28.281 / 18.442 | 45.239 / 31.126 |
| Omni 3图 | 33.676 / 25.354 | 63.099 / 48.075 | 98.725 / 75.819 |
| Omni 音视频 | 50.287 / 38.393 | 90.701 / 71.643 | 122.631 / 97.033 |

### 8 卡 E2E（秒，default / fastest）
| 场景 | 5s | 10s | 15s |
|---|---:|---:|---:|
| V1 T2VA | 6.743 / 3.877 | 13.717 / 8.010 | 22.184 / 13.521 |
| V1 FL2VA | 8.165 / 5.085 | 15.819 / 9.917 | 25.174 / 16.347 |
| Omni 3图 | 18.015 / 13.089 | 33.442 / 24.686 | 51.175 / 38.229 |
| Omni 音视频 | 26.222 / 19.536 | 47.698 / 36.867 | 63.778 / 48.809 |

![fastest 4 vs 8](../figures/cleanup_fastest_4_8_e2e.svg)
![default 4 vs 8](../figures/cleanup_default_4_8_e2e.svg)

- 48/48 正式 case HTTP 200；ffprobe 全部通过（1344x768/24fps/124,243,362帧/AAC 32kHz stereo）。
- 4 卡极速 Omni 3图 10s MD5 `8181ba4b7485518666e81a94a5e8371b` 与旧参考一致。
- 8 卡 memlock 问题解决方法见 CASE-10。
- 详细分项字段表：`04-latest/performance-summary.md`、`04-latest/performance/`；原始 headers/logs：`03-experiments/raw-cleanup-4card/`、`raw-cleanup-8card/`。

## 4. 最终状态与遗留
- 默认：BF16 + official VAE + `H3_LOSSY_OPT=0`；极速：MXFP8 + LightVAE + `H3_LOSSY_OPT=1`。
- 内部归档在本目录；外部交付在 `../deliver/`。
- 遗留：40% Omni E2E 目标未完全达成；部分旧 benchmark 脚本 env 仍为历史引用；历史大视频/trace未复制（原始路径记录在 `README.md`）。
