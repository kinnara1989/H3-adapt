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
