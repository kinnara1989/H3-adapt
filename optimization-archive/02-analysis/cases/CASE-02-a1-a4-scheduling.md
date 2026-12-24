# CASE-02：A1–A4 调度/静态缓存/overlap 基础优化

## 1. 问题
在 tile64 路径中，每层重复构造 layout metadata、做 host sync、构造 mask，且 gate projection 与主路径串行，带来可消除的调用开销。目标是先做一批**不改精度/不改 BSA 算子**的调用侧优化。

## 2. 方案与前后差异

| 编号 | Before | After | 预期 |
|---|---|---|---|
| A1 | 每层重建 tile64 index/pad metadata，`pad_mask.any()` 等 host sync | `lru_cache` 缓存 `full_index/pad_idx/sizes_f/block_sizes`；直接生成 int8 mask | 去重复工作与 sync |
| A2 | gate GEMM 与 QKV 串行 | gate 放专用 NPU stream，ready/done event 同步，`record_stream` 防提前回收 | 与 QKV/A2A overlap |
| A3-fill | 多处 `index_fill_` | `q_tiled[:, pad_idx] = 0` 等 indexed 赋值 | 单次 0.5202→0.2405ms |
| A4-topk | `topk(..., sorted=True)` 默认 | `topk(..., sorted=False)`（仅索引集合，mask 不变） | TopK 1627→848µs |

**代码样例（A1/A4 节选）**
```python
# Before（示意）
partition, sizes, non_pad, untile = _get_h3_tile_metadata(...)
if pad_mask.any():                   # host sync per layer
    pad_idx = pad_mask.nonzero()
...
indices = block_map.topk(topk, dim=-1).indices

# After
@functools.lru_cache(maxsize=32)
def _get_h3_npu_tile64_indices(prefix_segments, video_shape, device, tile_order):
    ...
    pad_idx = pad_mask.nonzero().squeeze(1)   # cached
    return full_index, pad_idx, sizes_f, block_sizes

indices = block_map.topk(topk, dim=-1, sorted=False).indices
```

**代码样例（A2 stream overlap 核心）**
```python
ev = torch.npu.Event()
ev.record(torch.npu.current_stream(x.device))
aux = _get_gate_overlap_stream(x.device)
with torch.npu.stream(aux):
    aux.wait_event(ev)
    gate = to_gate_compress(x)
    done = torch.npu.Event(); done.record(torch.npu.current_stream(x.device))
# 主路径在消费 gate 前 wait_event(done)；gate.record_stream(cur_stream)
```

![v1 optimization progress](../figures/v1_dit_progress.svg)

### A2/A9 overlap 流程示意

```mermaid
sequenceDiagram
  participant M as Main
  participant A as Aux stream
  participant U as Ulysses A2A
  M->>M: QKV GEMM + norm/RoPE
  M->>A: ready event
  M->>U: Q/K/V AllToAll
  A->>A: gate_compress GEMM
  A-->>M: done event
  U->>U: gate AllToAll wait done
```

## 3. 实验数据
- 4 卡仅在后四卡（device4–7）约束：
  - A1+A2+A3-fill：31.6141s 中位
  - A1+A2+A3-fill+A4-topk：**31.5948s** 中位（基线 32.4357s，约 **-2.59%**；3 次 31.3419/31.5948/31.8585）
- 8 卡参考：A1+A2+A3-fill 16.0870s 中位（仅机制参考，历史 0–7 卡）
- 输出一致性：4 卡 A4 MD5 `86e79b00...` 与基线逐 bit 相同；8 卡 `a51bd45b...` 与 E0 逐 bit 相同。

## 4. 结论与归档
- 全部采纳为后续基础；清理后去掉 env，固定自动行为。
- 原始证据：`03-experiments/raw-bench-20261215/`、`02-analysis/source-reports/bf16_optimization_history.md`、`05-code/history/pre-cleanup/`。
