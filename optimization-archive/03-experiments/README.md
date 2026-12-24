# Experiments index

## 原始实验数据
- `raw-bench-20261215/<run>/`：105 个历史实验目录的 headers、requests.log、flags/phase/startup_checks（原始视频/trace 未复制，仍在原工作区 `H3-case/bench_20261215/`）。
- `raw-mxfp8/`：MXFP8 实验脚本、日志、对比图、指标和测试 JSON（从 `H3-case/profiling_20261216/mxfp8_experiments/` 归档）。
- `raw-cleanup-4card/`、`raw-cleanup-8card/`：清理后 4/8 卡矩阵的 headers、请求日志、service.log、phase 信息。

## 重点实验记录
| 编号 | 主题 | 结论 |
| --- | --- | --- |
| EXP-20261216-01 | A1/A2/A3/A4 tile64 基础优化 | 采纳（bitwise） |
| EXP-20261217-01 | A5 tile64 BSA pair-split | 采纳（质量有差异需验收） |
| EXP-20261217-02 | A6 fused layout | 采纳（bitwise） |
| EXP-20261218-01 | MXFP8 Omni 验证 | 极速档可选（质量非无损） |
| EXP-20261218-02 | V5 layout / 其他候选 | V5 清理；其余失败/变慢 |
| EXP-20261219-01 | M-split | 失败（NaN/竞态），清理 |
| EXP-20261222-01 | Omni stack1 + QTrim + uneven | 部分达成 40% 目标，采纳组合 |
| EXP-20261223-01 | T2VA 8 卡最快 | 采纳（15s X 13.412s） |
| EXP-20261223-02 | 清理后 4/8 卡回归 | 48/48 通过 |
| EXP-20261223-03 | 8 卡 DLO memlock 根因 | 根因确认，环境参数修复 |
