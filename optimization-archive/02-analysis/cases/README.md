# Case studies index

推荐按顺序阅读，每篇均包含“问题 → 证据/图表 → Before/After 代码/流程 → 实测数据 → 结论 → 归档路径”：

1. [`CASE-01-baseline-and-bottleneck.md`](CASE-01-baseline-and-bottleneck.md) — 基线测量与瓶颈定位
2. [`CASE-02-a1-a4-scheduling.md`](CASE-02-a1-a4-scheduling.md) — A1–A4 静态缓存/stream overlap/topk
3. [`CASE-03-a5-bsa-pair.md`](CASE-03-a5-bsa-pair.md) — tile64 BSA pair-split
4. [`CASE-04-a6-fused-layout-a10.md`](CASE-04-a6-fused-layout-a10.md) — fused layout 与 gate residual
5. [`CASE-05-mxfp8-quality-ablation.md`](CASE-05-mxfp8-quality-ablation.md) — MXFP8 质量与消融
6. [`CASE-06-qtrim-operator.md`](CASE-06-qtrim-operator.md) — QTrim 自定义算子
7. [`CASE-07-headchunk-uneven-omni.md`](CASE-07-headchunk-uneven-omni.md) — head-chunk/uneven/Omni 组合
8. [`CASE-08-vae-lightvae-lossy.md`](CASE-08-vae-lightvae-lossy.md) — VAE/LightVAE/有损开关
9. [`CASE-09-failed-experiments.md`](CASE-09-failed-experiments.md) — 失败/否决实验
10. [`CASE-10-8card-dlo-memlock.md`](CASE-10-8card-dlo-memlock.md) — 8 卡 memlock 根因
11. [`CASE-11-cleanup-regression.md`](CASE-11-cleanup-regression.md) — 清理与 4/8 卡回归

总览可视化与代码样例：
- [`../profiling-visuals.md`](../profiling-visuals.md)
- [`../code-examples.md`](../code-examples.md)

完整优化项覆盖审计（含采用/否决/清理项）：[`../optimization-coverage-matrix.md`](../optimization-coverage-matrix.md)
