# CASE-03：A5 BSA pair-split（tile64）

## 1. 问题与思路
tile64 的 BSA mask 中，相邻两个 query block 的真实 mask 相邻重合约 **61–70%**（pair 交集 138/207）。把两次独立的 64-block 计算改为：
- shared 交集：一次 `block_shape=[128,64]` 覆盖 128 个 query 行
- exclusive 差集：一次 `block_shape=[64,64]`
- 两路输出带 `softmax_lse`，由 Triton `_pair_combine_kernel` 按 logaddexp 合并

## 2. Before/After 流程

```mermaid
flowchart LR
  subgraph Before
    Q1[Q blocks 0..N] --> B1[BSA 64x64 一次]
  end
  subgraph After
    Q2[Q blocks paired] --> S[shared 128x64 BSA]
    Q2 --> E[exclusive 64x64 BSA]
    S --> C[Triton LSE combine]
    E --> C
    C --> O[output]
  end
```

**代码样例（实际调用结构，节选）**
```python
# Before
out, _ = torch.ops.mindiesd.block_sparse_attention(
    query=q, key=k, value=v, block_sparse_mask=mask,
    block_shape=[64, 64], scale_value=scale)

# After: bsa_pair.py
shared, excl, empty = build_pair_masks_triton(mask)
o_s, lse_s = _call_bsa(q, k, v, shared, 128, 64, scale, lse_flag=1)
o_e, lse_e = _call_bsa(q, k, v, excl,    64,  64, scale, lse_flag=1)
out = pair_combine(o_s, o_e, lse_s, lse_e, empty, block_size=64)
```

![A4 vs A5 quality comparison](../figures/contact_a4_vs_a5.jpg)

## 3. 实测数据

| 指标 | A4-topk | A5-pair | 变化 |
|---|---:|---:|---:|
| 4 卡 DiT 中位 (s) | 31.5948 | 29.7932 | -5.70% |
| 相对基线 DiT | 31.5948 | 29.7932 | -8.15% |
| 单卡 BSA 微基准 | 62.4ms | 52.4ms | ~1.19× |
| 输出 MD5 | — | `aa65be6f...`（3次一致） | — |
| SSIM vs A4 | 1.0 | Y 0.7122 / All 0.7840 | 非 bitwise |

- 单卡等价调用微基准：**62.4 → 52.4ms（约 1.19×）**；max_abs 2.4e-4 / mean 1.4e-5 / cos 0.999995。
- 4 卡 DiT 中位：
  - A4-topk：31.5948s
  - A5-pair：**29.7932s**（3 次 29.5726/29.7932/30.0151），相对 A4 **-5.70%**，相对基线 **-8.15%**
- 输出：3 次 MD5 均为 `aa65be6f123bdcf4540cda2ff19727c7`；ffprobe 规格不变。
- 质量 vs A4：ffmpeg SSIM Y 0.7122 / All 0.7840（见 `../figures/contact_a4_vs_a5.jpg`）；因此**不是 bitwise**，但与历史 SP4 vs SP8 差异同量级。

## 4. 关键限制与结论
- tile128 上照搬 pair-split 会变慢（见 CASE-09），说明不能跨模型/block 尺寸套用。
- 生产保留在 V1 tile64；输出质量需按验收记录。
- 证据：`02-analysis/source-reports/bf16_optimization_history.md`、`06-operators/triton/source/bsa_pair.py`、`03-experiments/raw-bench-20261215/`。
