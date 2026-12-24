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

![V1 DiT optimization progress](../figures/v1_dit_progress.svg)

![Trace phase composition](../figures/h3_flow_phase_compare.svg)

```mermaid
flowchart LR
  A[Before: 3x transpose_pad_pool + cast/mul/add] --> B[After: fused Triton kernel + gate_residual_add_]
```

## 3. 数据
- A6 微基准（f360 几何，device4）：单 tensor gather+pad+transpose+pool **1.305→0.606ms**，输出与 pool maxdiff=0（bitwise）。
- A6 4 卡 DiT：29.7932→**29.3777s**（-1.39%）；输出 MD5 与 A5 相同 `aa65be6f...`；SSIM vs A5 = 1.0000。
- A10 微基准：gate residual **0.790→0.633ms/layer**，maxdiff=0（bit-exact）。

## 4. 结论
A6/A10 均逐 bit/可验证，保留生产。生产固定：`POOL3=0`、`TILE_ORDER=thw`、`P2_TILE_SHAPE=auto`；V5/untile_only/gather3 等实验均清理（见 CASE-09）。
- 代码：`06-operators/triton/source/h3_fused_layout.py`
- 图表：`../figures/v1_dit_progress.svg`、`../figures/h3_flow_phase_compare.svg`


## 5. 同期 A7/A8/A9 / P2 auto 补充

| 项 | 机制 | 实测/结论 | 精度 |
|---|---|---|---|
| A7 fused QK norm+RoPE | `h3_fused_qk_norm_rope.py` 单 Triton kernel | 2.56→1.67ms/layer | 非逐 bit（1–2 bf16 ulp） |
| A8 pair mask split | `bsa_pair.py::build_pair_masks` 减少 host sync/视图 | 0.68→0.19ms/layer | bitwise |
| A9 gate AllToAll overlap | `ulysses.py` 将 gate A2A 放 aux stream，消费前 wait_event | DiT 29.1669→28.8765s | 与 A7 逐 bit 相同 |
| P2 tile shape auto | 自动选 factor shape + hybrid residual；替代 8,8,2 手工 | auto vs 8,8,2：img15 DiT 71.48 vs 73.29s（-2.5%）；va15 92.90 vs 97.25s（-4.5%） | 布局参数变化，按最终回归 |
| QKV split norm | MXFP8 split Q/KV 投影 + norm | 已验证 bitwise | bitwise |
| HEAD_SPLIT_PROJ v2 | split projection 实验 | bitwise 但 48.14s vs 47.88s，更慢，已清理 | bitwise |
