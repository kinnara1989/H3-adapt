# h3_fused_layout (Triton)

- 源码：`06-operators/triton/source/h3_fused_layout.py`
- Kernel：
  - `_transpose_pad_pool_kernel`：单 pass token block transpose/pad/pool（`transpose_pad_pool`）
  - `_gate_residual_kernel`：in-place `out += gate * bf16(compressed)`（`gate_residual_add_`）
- 约束：head_dim=128，block_size 64/128，NPU Triton
- 生产固定：使用 `transpose_pad_pool`（`POOL3=0`），不包含已清理的 V5/untile_only/gather/gate_untile/pool3 kernel
- 精度：A6 相对 A5 bitwise 一致（SSIM=1.0）；生产回归见 `04-latest`
- 历史：V5 非 bitwise 已清理，详见 `03-experiments/EXP-20261218-02-*`
