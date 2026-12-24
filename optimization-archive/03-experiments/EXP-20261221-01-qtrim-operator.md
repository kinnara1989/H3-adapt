# EXP-20261221-01: QTrim 自定义算子

- 代码/算子：`06-operators/qtrim/`、`06-operators/triton/source/h3_qtrim.py`
- 类型：AscendC/CANN kernel + host wrapper + Python 调度
- 用途：Omni tile128 attention 调度（条件满足时自动启用）

## 微基准
- `kv=256`：约 32.87 ms（最优）
- `kv=128`：约 43.76 ms
- `kv=384`：触发 UB overflow 错误
- order 变体：`snake` 31.93ms；`seq` 34.71ms；`greedy` 34.30ms；`sorted_rr` 34.82ms
- 结论：暂不调 kernel cfg，采用 kv256/snake 逻辑（脚本/日志见 `06-operators/qtrim/validation/`）

## 集成
- 生产路径 `fastvideo_h3.py` 条件满足时调用 `h3_qtrim.qtrim`；否则回退 BSA pair/path。
- 输出/精度与回归见 `04-latest/performance-summary.md`；`.so` 与源码/重建步骤在 `06-operators/qtrim/`。
