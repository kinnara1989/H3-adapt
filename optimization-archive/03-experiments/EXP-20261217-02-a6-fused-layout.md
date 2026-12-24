# EXP-20261217-02: A6 fused layout

- 日期：2026-12-17
- 关联报告：`02-analysis/source-reports/bf16_optimization_history.md`
- 代码：`06-operators/triton/source/h3_fused_layout.py`

## 目的与假设
用 Triton 单 pass `_transpose_pad_pool_kernel` 合并 token block 预排、transpose、pad 和 pooling，减少多 kernel 与小张量开销。

## 结果
- 4 卡 DiT 中位：29.7932s → 29.3777s（约 -1.39%）
- 输出 MD5 与 A5 逐 bit 相同，SSIM vs A5 = 1.0000
- 微基准 gather+pad+transpose+pool：1.305→0.606 ms

## 结论
采纳；后续扩展到 tile128 路径（最终生产固定 `POOL3=0`、`TILE_ORDER=thw`、`P2_TILE_SHAPE=auto`）。
