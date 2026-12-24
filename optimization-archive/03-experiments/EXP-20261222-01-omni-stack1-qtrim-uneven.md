# EXP-20261222-01: Omni stack1 + QTrim + uneven heads

- 关联报告：`02-analysis/source-reports/omni_ref2va_latest_20261222.md`
- 组合：defer gate + 3D residual + copy prefetch compute stream + V5 fused layout + split Q/KV projection + QTrim + uneven uniform heads 14/14/14/14。

## 结果（旧 Omni 4 卡，MXFP8/LightVAE，单次）
| 场景 | 帧数 | 旧基线 E2E | 40% 目标 | 最新 E2E | DiT |
|---|---:|---:|---:|---:|---:|
| img_base 5s | 124 | 42.884 | 25.730 | 24.992 | 23.568 |
| img_base 10s | 243 | 75.062 | 45.037 | 47.878 | 44.901 |
| img_base 15s | 362 | 116.880 | 70.128 | 75.155 | 71.046 |
| va_base 5s | 124 | 71.891 | 43.135 | 37.651 | 36.452 |
| va_base 10s | 243 | 115.342 | 69.205 | 70.517 | 64.577 |
| va_base 15s | 362 | 156.682 | 94.009 | 95.845 | 92.608 |

- img 5s/va 5s 达标；其余仍有差距。
- V5 非 bitwise 后被清理；生产最终固定 `P2_TILE_SHAPE=auto`、`POOL3=0`、`TILE_ORDER=thw`，保留 QTrim/defer gate/uneven 等自动路径。

## 结论
组合思路被采纳，但 40% 目标未完全达成；V5 清理，QTrim/uneven/defer gate 等保留。
