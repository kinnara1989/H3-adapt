# CASE-01：基线测量与瓶颈定位

## 0. 示例选取说明

- 本 CASE 的历史 baseline profiling 原始 trace 采集时以 **Omni Ref2VA 8-step / tile128** 为主（原始设备 trace、BSA/MatMul 占比和预算反推都基于该 shape），因此保留 Omni 数据，不把原始数据改写成其他 shape。
- 后续“调用流程/阶段耗时”文档的主例统一改用 **V1 T2VA 4step 15s（362 帧，1344×768）**：它是 V1 4-step 生产配置的完整 15s 基准，且 4/8 卡 default/fastest 数据齐全（4 卡 E2E 39.614→25.850s、8 卡 default 22.184s / fastest 13.521s，见 `CASE-11` 与 `07-benchmarks/`）。
- Omni 3图10s 继续作为 tile128 + QTrim + uneven + defer gate 的复杂分支对照保留；两套示例在 `02-analysis/e2e-flow-timings.md` 和 `profiling_report.html` 中都有完整表格。

## 1. 背景与问题
初始阶段需要回答三个问题：
1. 端到端时间到底花在哪里？
2. DiT 内部是哪些算子/通信在主导？
3. 40% E2E 目标是否可能只靠 Python 调度达成？

基线固定：Omni Ref2VA，BF16，official VAE，8 steps，tile128，sparsity 0.9，ref_keep 0.1，P2 multi-region，4 卡 NPU 4–7/SP4，1344×768，24fps，帧数 124/243/362。

## 2. 基线数据

![baseline stage breakdown](../figures/baseline_omni_stage_breakdown.svg)

| 输入 | 帧数 | E2E (x-inference-s) | DiT diffuse | encode_prompt | visual cond | video VAE | audio VAE | 其它/封装 | 峰值 MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 视频+音频 | 124 | 71.891 | 53.317 | 1.135 | 7.237 | 2.723 | 0.909 | 4.742 | 20010 |
| 视频+音频 | 243 | 115.342 | 91.344 | 1.222 | 8.051 | 5.198 | 2.025 | 8.367 | 20436 |
| 视频+音频 | 362 | 156.682 | 128.771 | 1.191 | 8.053 | 7.786 | 3.006 | 11.877 | 20878 |
| 3 图 | 124 | 42.884 | 34.333 | 1.285 | 1.316 | 2.733 | 0.909 | 4.663 | 20012 |
| 3 图 | 243 | 75.062 | 62.448 | 1.254 | 1.310 | 5.198 | 2.021 | 8.257 | 20438 |
| 3 图 | 362 | 116.880 | 100.060 | 1.251 | 1.305 | 7.728 | 3.004 | 11.823 | 20882 |

**直接观察：**
- DiT diffuse 占总 E2E 约 **74–82%**，是首要瓶颈。
- 音视频参考的 visual cond 编码为 **7.2–8.1s**，3 图只有 **1.3s**；这解释了 va 与 img 的固定差距。
- VAE decode、封装等阶段随帧数增长，占 4–12s。

## 3. 算子/通信 profiling 证据
- 设备主耗时（Omni trace）：
  - `BlockSparseAttention`：**15.314 s / 42.655%**
  - `MatMulV3`：**13.787 s / 38.402%**
- 层间通信（BF16 trace）：
  - AllGather：1.9590s，其中暴露未掩盖 0.19885s
  - AllToAll：2.4352s
- 预算反推：
  - Omni img124：10% window 需要 BSA 降低 19.23%，或 5 个 GEMM 降低 25.19%。
  - 即使 BSA 时间减半，最多节省 ~8.47s，仍达不到 40% 目标的 gap 12.689s。
- PMU：
  - V1 tile64：MAC 65% / MTE2 91–92% / vector 67% → 偏 KV 搬运/预取瓶颈
  - Omni tile128：MAC 96% / MTE2 75–77% / vector 98% → 需要减少 QK/PV 或融合 online softmax/rescale
- rank skew：
  - V1/Omni 的 BSA 到达差约 3.3–5.4ms；同 mask 设备重放显示 device4/6 稳定慢于 5/7（Omni 41.3/38.8/42.2/39.4ms），说明是设备/runtime skew，不是 mask 分配问题；A/B 必须固定卡位。

## 4. 分析结论与后续策略
1. **无法只靠 Python 调度达到 40%**：BSA/MatMulV3 是主体，需要算子级/融合级优化；调度优化（overlap/静态缓存）作为基础收益保留。
2. **V1 与 Omni 分支**：V1 适合 tile64 pair-split/搬运优化；Omni 走 tile128 QTrim/布局/uneven/defer gate 方向。
3. **VAE/缓存**：VAE 与视觉条件编码是除 DiT 外的重要固定成本，resident/cache/LightVAE 必须独立评估。
4. **有损边界**：LightVAE、stack_tiling、audio BF16 等不进入默认精度路径。

## 5. 数据来源
- `01-baseline/raw/results.md`
- `02-analysis/source-reports/omni_optimization_plan.md`
- `02-analysis/raw-profiling/`（`analysis_results.json`、`dit_op_breakdown.csv`、`h3_flow.csv`、`per_layer_times.csv`、`hccl_*`）
- `01-baseline/overhead-analysis.md`（详细预算/PMU/skew/HCCL 表格）
