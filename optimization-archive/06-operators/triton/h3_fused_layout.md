# h3_fused_layout (Triton)

- 源码：`06-operators/triton/source/h3_fused_layout.py`
- Kernel：
  - `_transpose_pad_pool_kernel`：单 pass token block transpose/pad/pool（`transpose_pad_pool`）
  - `_gate_residual_kernel`：in-place `out += gate * bf16(compressed)`（`gate_residual_add_`）
- 约束：head_dim=128，block_size 64/128，NPU Triton
- 生产固定：使用 `transpose_pad_pool`（`POOL3=0`），不包含已清理的 V5/untile_only/gather/gate_untile/pool3 kernel
- 精度：A6 相对 A5 bitwise 一致（SSIM=1.0）；生产回归见 `04-latest`
- 历史：V5 非 bitwise 已清理，详见 `03-experiments/EXP-20261218-02-*`

## Microbench / measured impact
- A6 微基准（真实 f360 几何，device4）：单 tensor gather+pad+transpose+pool 1.305→0.606 ms，maxdiff=0（bitwise）
- 4 卡 A6 DiT：29.7932→29.3777s（-1.39%），输出 MD5 与 A5 一致
- A10 gate residual fused kernel：0.790→0.633 ms/layer，微基准 maxdiff=0（bit-exact）
