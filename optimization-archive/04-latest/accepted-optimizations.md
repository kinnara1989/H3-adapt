# Accepted optimizations

| 优化 | 类别 | 默认行为/触发 | 精度属性 | 证据 |
| --- | --- | --- | --- | --- |
| A1/A2/A3/A4 调度/静态缓存/overlap | 调度 | 自动 | 已验证 bitwise | `EXP-20261216-01` |
| A5 tile64 BSA pair-split | 算子拆分 | V1 tile64 自动 | 非 bitwise（SSIM≈0.784 vs A4） | `EXP-20261217-01` |
| A6 fused layout | Triton kernel | 自动（tile64/128） | bitwise（A6 vs A5） | `EXP-20261217-02`；最终 `transpose_pad_pool` |
| QKV split norm | 算子 tactic | 满足条件自动 | 已验证 bitwise | 清理后代码 |
| QTrim KV256 | 自定义算子 | Omni tile128 自动条件 | 生产路径；见 operator 文档 | `06-operators/qtrim/` |
| head-chunk overlap / uneven heads | 通信调度 | 自动 plan；V1 4卡[7,7]/8卡[3,4]；Omni counts 14×4 | 输出一致/需回归记录 | `EXP-20261223-01` |
| defer gate / 3D residual | 调度/融合 | Omni 自动条件 | 生产路径 | `EXP-20261222-01` |
| MXFP8 fused FFN + shared activation quant | NPU 算子调度 | 仅 MXFP8 自动启用 | 量化路径，质量按 MXFP8 验收 | `EXP-20261218-01` |
| VAE resident / caches / parallel cond noise | 系统 | 默认启用 | 不改变数值（按回归） | `04-latest/performance-summary.md` |
| LightVAE | 模型替换 | 极速档显式 `--additional-config` | 非 bit-exact（官方文档） | `EXP-20261218-01`/deliver README |
| `H3_LOSSY_OPT=1`（stack_tiling + audio BF16） | 有损优化 | 默认关闭，显式开启 | 视频非 bitwise SSIM≈0.9854；audio decode BF16 | `CLEANUP_CHECKLIST` |

## Additional accepted items
- A7 fused QK RMSNorm+RoPE（bf16 ulp 差异，非逐 bit；2.56→1.67ms/layer）
- A8 pair mask split（0.68→0.19ms/layer；bitwise）
- A9 gate AllToAll overlap（DiT 29.1669→28.8765s；与 A7 逐 bit 同）
- P2_TILE_SHAPE=auto（比 8,8,2：img15 DiT -1.81s、va15 DiT -4.35s）
- QKV split norm（bitwise）；audio decode prewarm；prepared/prompt/media cache；parallel condition noise
