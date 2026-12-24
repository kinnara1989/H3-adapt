# EXP-20261219-01: M-split pipeline

## 目的
将 token 维拆半，尝试 AIC/AIV 流水线重叠。

## 结果
- 实现后出现 NaN（block3/8 随机），多次排查加分 keepalive、record_stream、event 仍未解决。
- 判断存在竞态/未完成同步；默认 `FASTH3_MSPLIT=0`。
- 清理阶段删除 `minimax_h3_transformer.msplit.py` 及 `minimax_h3_blocks.*` 中 M-split 代码。

## 结论
失败方案，归档保留并清理实现；不进入生产。经验：stream/event 生命周期和跨 stream buffer 复用必须可证明，不能仅凭性能微基准接入。
