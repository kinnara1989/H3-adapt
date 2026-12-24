# fused QK norm + RoPE

- 源码：`06-operators/triton/source/fused_qk_norm_rope.a7.py`（生产 `diffusion/layers/fused_qk_norm_rope.py`）与 `h3_fused_qk_norm_rope.py`
- 实现：base 已包含 fused Triton 路径 `h3_fused_qk_norm_rope.qk_norm_rope`；本项目的 patch 仅去掉 `FASTH3_FUSED_QK_ROPE` env gating（rotary_dim==96 时启用）
- 约束：rotary_dim=96；NPU 路径；失败时回退 native 实现
- 精度：生产回归见 `04-latest`；历史报告见 `02-analysis/source-reports/`

## Historical measurement
- A7 Q/K RMSNorm+RoPE 融合：2.56→1.67 ms/layer；mean diff 3e-8，max 1–2 bf16 ulp（非逐 bit）
- A9 gate AllToAll overlap：DiT 29.1669→28.8765s，与 A7 逐 bit 相同（A9 主要改调度）
