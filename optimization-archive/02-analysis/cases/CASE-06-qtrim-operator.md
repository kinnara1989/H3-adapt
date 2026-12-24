# CASE-06：QTrim 自定义算子

## 1. 问题与定位
Omni tile128 路径需要更高效的单 batch BNSD attention 调度；原生 BSA 固定 shape 调用无法充分利用 KV256 窗口。开发自定义 `H3QTrim` 算子，并针对 Omni 条件自动接入。

## 2. 架构（图文）

```mermaid
flowchart LR
  A["h3_qtrim.py: qtrim()"] --> B["_schedule(): order/rows/tiling"]
  B --> C["queue.so: enqueue()"]
  C --> D["OpCommand::RunOpApiV2('H3QTrim')"]
  D --> E["trim.so: AscendC kernel"]
  E --> F["out bnhd"]
```

**Python 调度代码（节选）**
```python
order, rows, cfg, words = _schedule(sizes, prefix, keep, n, heads, stream)
out = torch.empty_like(q)
ws = torch.empty(words, dtype=torch.int32, device=q.device)
lse = torch.empty(heads * seq, dtype=torch.float32, device=q.device)
args = (q, k, v, order, rows, out, ws, lse, cfg, mask.contiguous())
if _queue()(stream, *(t.data_ptr() for t in args)):
    raise RuntimeError('H3QTrim enqueue failed')
```

**Host 包装代码（实际）**
```cpp
extern "C" int enqueue(void *stream, uint8_t *q, uint8_t *k, uint8_t *v,
                       uint8_t *order, uint8_t *rows, uint8_t *o, uint8_t *ws,
                       uint8_t *lse, uint8_t *tiling, uint8_t *route) {
    try {
        at_npu::native::OpCommand::RunOpApiV2("H3QTrim", [=]() -> int {
            launch(stream, q, k, v, order, rows, o, ws, lse, tiling, route);
            return 0;
        });
        return 0;
    } catch (...) { return -1; }
}
```

![QTrim microbench](../figures/qtrim_microbench.svg)

## 3. 微基准与配置选择
| 配置 | 耗时 | 结论 |
|---|---:|---|
| kv=256 | ~32.87ms | 最优 |
| kv=128 | ~43.76ms | 较慢 |
| kv=384 | UB overflow | 不可用 |
| order snake | 31.93ms | 最优 |
| order seq | 34.71ms | — |
| order greedy | 34.30ms | — |
| order sorted_rr | 34.82ms | — |

- 生产未改 kernel cfg，沿用 kv256/snake 逻辑。
- 单 batch、head_dim=128、bf16、连续布局、softmax_scale=128^-0.5、inner_precise=4 等条件满足才启用；否则回退原 attention 路径。
- 代码与二进制：`06-operators/qtrim/`（`queue.so`、`trim.so`、`Trim`、`qtrim_queue.cpp`、`trim.asc`、重建说明、`validation/`）。
- 环境：A5（Ascend950DT）；不同 CANN/SOC 需重编。

## 4. 交付与验证
- 4/8 卡清理后回归全部通过；结果见 `04-latest/performance-summary.md`。
- 与 Omni 的其他优化（defer gate/3D residual/uneven heads）组合见 CASE-07。
