# Bottleneck analysis summary

详细原文见 `02-analysis/source-reports/`。

## 主要结论
- Omni Ref2VA 主要设备耗时集中在 BSA（约 42.7%）与 MatMulV3（约 38.4%）。
- 4 卡 BF16 基线 8-step 15s（视频+音频）E2E 156.682s，其中 DiT diffuse 128.771s。
- 层间通信：AllGather 总 1.959s（暴露 0.199s）、AllToAll 2.435s；通过 gate overlap stream、A2A overlap、head-chunk 等可部分掩盖。
- BSA 相关尝试：
  - tile64 pair-split（shared [128,64] + exclusive [64,64] + LSE merge）取得真实收益（4 卡 DiT 31.59→29.79s）
  - tile128 pair-split（Ref2VA）反而变慢，未采用
  - `block_shape=[128,64]` 非对称布局数值一致但慢 5.79%
  - `inner_precise=0` 比 4 慢且误差变大，保持默认 4
- MLP/MatMul：BF16 grouped matmul 慢 1.49%；MXFP8 可以从全量 MXFP8/fused FFN/shared activation quant 获得收益，但需接受质量差异（LightVAE/MXFP8 均非默认无损路径）。
- VAE：VAE decode/封装是除 DiT 外主要固定开销；resident VAE、streaming mp4、LightVAE、stack_tiling、audio BF16 分别有收益；后两者列为有损 `H3_LOSSY_OPT`。
- 40% E2E 目标未完全达成：stack1 组合 img 5s/va 5s 达标，其余仍有差距，原因见 `omni_ref2va_latest_20261222.md`。

## 详细数据与推导过程
- 完整预算表、PMU、rank skew、HCCL probe 数值见 `01-baseline/overhead-analysis.md` 第 4 节与 `02-analysis/raw-profiling/`（`analysis_results.json`、`dit_op_breakdown.csv`、`per_layer_times.csv`、`h3_flow.csv`、`matmul_shapes.csv`、`bubbles_top.csv`、`hccl_20261218_083509_summary.csv` 等）。
- 分析流程：
  1. 先从 `x-stage-durations` 确认端到端占比（DiT 约 74–82%）；
  2. 解析 Omni/V1 trace，得到 BSA/MatMulV3/通信的算子总量和 PMU；
  3. 用 `critical_budget.py` 做 optimistic budget（10% window 需要 BSA 降 19.23% 或 5 个 GEMM 降 25.19% 等）；
  4. 用单变量微基准/端到端 A/B 验证候选（如 pair-split、layout、QTrim）；
  5. 对每个候选检查精度/质量（SSIM/PSNR/MD5）与显存/稳定性；
  6. 只用端到端 DiT/请求数据判定采纳，不拿微基准单独当结论。
- 关键反例：pool3 overlay 相对 control DiT 降低 1.65–2.77%，但 VA362 显存 52.5GB 与 pool3 开关不能直接归因；最终生产选择固定 `POOL3=0`。
- 关键成功：tile64 BSA pair（-5.7% DiT）与 fused layout（-1.39% DiT）成为 V1 路径基础；QTrim+uneven+defer gate 等用于 Omni。
- 关键失败/风险：M-split 竞态导致 NaN；V5 非 bitwise；tile128 pair 更慢；BSA MXFP8/pair parallel 受 CANN/V3 限制；8 卡 DLO host pinned memory 需要 memlock。
