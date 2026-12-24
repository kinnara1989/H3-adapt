# CASE-04：A6 fused layout 与 A10 gate residual 融合

## 1. 问题
tile layout 阶段存在多次小张量操作：gather/transpose/pad/pool 以及 gate residual `out += gate * (compressed cast * ...)`，带来 kernel 启动和显存读写开销。

## 2. Before/After

**A6 fused layout（生产固定 POOL3=0）**
```python
# Before（多次调用）
q_bnhd, q_sum = transpose_pad_pool(q.index_select(1, idx), ...)
k_bnhd, k_sum = transpose_pad_pool(k.index_select(1, idx), ...)
v_bnhd, v_sum = transpose_pad_pool(v.index_select(1, idx), ...)

# After（单 pass Triton kernel _transpose_pad_pool_kernel）
q_bnhd, q_sum = transpose_pad_pool(q.index_select(1, full_index), block_sizes, logical_blocks, block_size, True)
k_bnhd, k_sum = transpose_pad_pool(k.index_select(1, full_index), block_sizes, logical_blocks, block_size, True)
v_bnhd, v_sum = transpose_pad_pool(v.index_select(1, full_index), block_sizes, logical_blocks, block_size, True)
```

**A10 gate residual 融合**
```python
# Before: 多个 elementwise kernel（cast / mul / add）
out = out + compressed.unsqueeze(3).to(out.head.dtype) * gate.view(...)

# After: gate_residual_add_（Triton in-place）
from vllm_omni.diffusion.attention.ops.h3_fused_layout import gate_residual_add_
gate_residual_add_(out_bnhd, gate_bnhd, compressed, block_size)
```

## 3. 数据
- A6 微基准（f360 几何，device4）：单 tensor gather+pad+transpose+pool **1.305→0.606ms**，输出与 pool maxdiff=0（bitwise）。
- A6 4 卡 DiT：29.7932→**29.3777s**（-1.39%）；输出 MD5 与 A5 相同 `aa65be6f...`；SSIM vs A5 = 1.0000。
- A10 微基准：gate residual **0.790→0.633ms/layer**，maxdiff=0（bit-exact）。

## 4. 结论
A6/A10 均逐 bit/可验证，保留生产。生产固定：`POOL3=0`、`TILE_ORDER=thw`、`P2_TILE_SHAPE=auto`；V5/untile_only/gather3 等实验均清理（见 CASE-09）。
- 代码：`06-operators/triton/source/h3_fused_layout.py`
- 图表：`../figures/v1_dit_progress.svg`、`../figures/h3_flow_phase_compare.svg`
