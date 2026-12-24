# CASE-07：head-chunk / uneven / defer gate 与 Omni 组合

## 1. 问题
V1 与 Omni 的并行结构共享 QKV/gate/Ulysses/BSA/MLP，但 tile64 与 tile128 的 BSA 特征不同。对 head 维切分可让通信与计算/attention 重叠，降低显存峰值；Omni 还需要在 8-step/多区域/head 数 56 下保持稳定。

## 2. 机制与前后差异

```mermaid
flowchart TB
  subgraph Before["Before: 一次处理全部 local heads"]
    A1[All-to-All QKV all heads] --> A2[Attention all heads]
    A2 --> A3[Reverse All-to-All]
  end
  subgraph After["After: 两个 head chunk"]
    B1[chunk0 QKV A2A] --> B2[chunk0 Attention]
    B1 --> B3[chunk1 QKV A2A overlap]
    B2 --> B4[chunk1 Attention overlap]
    B3 --> B4
    B4 --> B5[reverse A2A]
  end
```

关键代码变化：
- 自动 plan（去掉手工 env）：
```python
def _resolve_head_chunk_plan(world, h_total):
    h_local = h_total // world
    first = h_local // 2
    plan = [first, h_local - first]  # 4卡14->[7,7]; 8卡7->[3,4]
```
- uneven 自动均衡：
```python
base, rem = divmod(h_total, world)
counts = [base + (1 if rank < rem else 0) for rank in range(world)]
```
- defer gate / 3D residual:
```python
self._h3_deferred_compressed = compressed.to(torch.bfloat16).contiguous()
self._h3_deferred_untile = untile
# 在 head chunk 输出阶段调用 deferred gate residual 融合
```
- 清理掉 `FASTH3_UNEVEN_HEADS`、`HEAD_CHUNK_PLAN/SIZE`、VQ prefetch、ragged copy、fused QK、fast copy/rev 等实验 env/分支。

## 3. 实测数据

### T2VA 8 卡最快配置 A/B/C（362 帧，4 steps，MXFP8，3 次）
| 变体 | X-Inference 中位 (s) | wall 中位 (s) | DiT 中位 (s) | 峰值 MB | MD5 |
|---|---:|---:|---:|---:|---|
| A head-chunk `3,4` | 13.412 | 13.452 | 11.547 | 15320 | `92a83e7e1522c612cb08ce044df77ccc` |
| B 关闭 head-chunk | 13.463 | 13.502 | 11.559 | 26060 | `92a83e7e1522c612cb08ce044df77ccc` |
| C A+VQ prefetch | 13.428 | 13.461 | 11.523 | 15320 | `92a83e7e1522c612cb08ce044df77ccc` |

- A 组相对旧 8 卡 BF16 基线：E2E 约 -52%、DiT 约 -30%；相对 4 卡 MXFP8 最快：E2E -46.3%、DiT -48.2%。
- 输出 5s/10s/15s MD5 见 `03-experiments/EXP-20261223-01-t2va-8card-fastest.md`。

### Omni 4 卡 stack1 组合（旧基线 vs 最新 E2E/40% 目标）
![omni stack1](../figures/omni_stack1_before_after.svg)

| 场景 | 旧基线 E2E | 目标 (60%) | stack1 E2E | DiT |
|---|---:|---:|---:|---:|
| img 5s | 42.884 | 25.730 | 24.992 | 23.568 |
| img 10s | 75.062 | 45.037 | 47.878 | 44.901 |
| img 15s | 116.880 | 70.128 | 75.155 | 71.046 |
| va 5s | 71.891 | 43.135 | 37.651 | 36.452 |
| va 10s | 115.342 | 69.205 | 70.517 | 64.577 |
| va 15s | 156.682 | 94.009 | 95.845 | 92.608 |

- 5s 场景达标；10/15s 仍有差距（40% 目标未完全达成）。
- V5 layout 已清理（非 bitwise）；当前生产固定 `P2_TILE_SHAPE=auto`、`POOL3=0`、`TILE_ORDER=thw`，保留 QTrim/defer gate/uneven 自动路径。

## 4. 结论
- V1 tile64：head-chunk `3,4` 自动 plan 生产保留；VQ prefetch 未作为默认。
- Omni tile128：uneven 自动计数 + defer gate 保留；V5 清理；40% 目标剩余差距在 `04-latest/known-limitations.md` 记录。
