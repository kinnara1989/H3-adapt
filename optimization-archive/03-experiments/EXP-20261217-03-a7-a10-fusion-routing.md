# EXP-20261217-03: A7/A8/A9/A10 融合与路由/门控优化

- 日期：2026-12-17
- 关联报告：`02-analysis/source-reports/bf16_optimization_history.md`、`optimizations_README.md`
- 约束：4 步 / sparsity0.9 / BF16 / tile64 / 无自编译 BSA

## 实验项与结果
| 项 | 实现 | 微基准/实测 | 输出 |
|---|---|---|---|
| A7 Q/K RMSNorm+RoPE 融合 | `h3_fused_qk_norm_rope.py` 单 Triton kernel | 2.56→1.67 ms/层；mean diff 3e-8，max 1–2 bf16 ulp | 非逐 bit |
| A8 pair mask split 优化 | `bsa_pair.py::build_pair_masks` 减少 host sync/视图 | 0.68→0.19 ms/层 | 逐 bit 相同 |
| A9 gate AllToAll 重叠 | `ulysses.py` 将 gate AllToAll 放 aux stream；`fastvideo_h3.py` 消费前 wait_event | gate A2A ~2.5ms/层与 VSA/BSA 重叠；DiT 29.1669→28.8765s | 与 A7 逐 bit 相同 |
| A10 gate residual 融合 | `h3_fused_layout.py::gate_residual_add_` 融合 compressed cast+Mul+Add | 0.790→0.633 ms/层；maxdiff=0 | 逐 bit |

## 结论
A8/A10 逐 bit 保留；A9 调度保留；A7 非逐 bit（bf16 ulp 差异）但质量可接受（需按版本记录）；最终生产清理掉 env gating，auto 启用/固定。
