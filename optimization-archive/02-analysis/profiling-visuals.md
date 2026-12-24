# Profiling / performance visuals

> 浏览器可视化总览（含图表/画质对比/代码对照）：[`profiling_report.html`](profiling_report.html)

> 图表由 `02-analysis/raw-profiling/` 中原始数据/报告整理生成；SVG 源文件在 `figures/`。

## 0. 端到端调用流程与阶段耗时（串行/并行 + 算子/通信）

![parallel call flow](figures/h3_call_flow_parallel.svg)

- 主例：**4 卡/8 卡 fastest V1 T2VA 4step 15s**（4 卡 E2E 25.850s = DiT 22.996s + decode 2.788s；8 卡 E2E 13.521s = DiT 11.635s + decode 1.829s）；Omni 3图10s 作为 tile128/QTrim/uneven/defer gate 复杂分支对照。
- 详见 `e2e-flow-timings.md`：总览序列图 + R0–R6/D0–D4/V0–V5 逐步调用 + 单 DiTBlock 三 stream（Main/Aux/Comm）事件依赖 + tile128/tile64 attention 算子/通信链 + 4/8 卡阶段耗时。
- 并行关系：请求准备主线程与 2 个 CPU 噪声 worker 并行；DiT block 内 Q norm/RoPE∥KV GEMM、gate GEMM∥attention、chunk attention∥前后向 A2A；decode 阶段视频 clip 解码∥异步 D2H copy∥H.264/AAC mux 线程。
- HTML 视图见 `profiling_report.html` 的 §1.1；三 stream 与 decode 流水线示意图见 `figures/h3_call_flow_parallel.svg`。

## 1. Omni Ref2VA 4 卡 BF16 基线：阶段耗时拆分

![baseline stage breakdown](figures/baseline_omni_stage_breakdown.svg)

- 横轴：va/img × 5/10/15s；纵轴：秒
- 直观结论：`diffuse` 占 74–82%；音视频参考的 `visual cond` 编码 7.2–8.1s，3 图仅 ~1.3s；VAE/封装随帧数增长。
- 原始表：`01-baseline/performance/omni_baseline_detailed.md`、`01-baseline/performance/summary.tsv`。

## 2. V1 4 卡 DiT diffuse 优化进展

![v1 dit progress](figures/v1_dit_progress.svg)

| 阶段 | 4 卡 DiT 中位 (s) | 相对基线 | 输出 | 约束/说明 |
|---|---:|---:|---|---|
| baseline | 32.4357 | 1.000× | 参考 | 4 steps/tile64/sparsity0.9/BF16 |
| A4-topk | 31.5948 | -2.59% | md5 与基线逐 bit 相同 | A1/A2/A3/A4 |
| A5-pair | 29.7932 | -8.15% | MD5 `aa65be6f...` | tile64 pair-split，非 bitwise |
| A6-fused layout | 29.3777 | -9.43% | MD5 与 A5 相同 | Triton fused layout，bitwise vs A5 |

## 3. Omni 5s Ref2VA：BF16 vs MXFP8

![mxfp8 dit](figures/mxfp8_omni_dit.svg)

- BF16 control DiT 50.916s → MXFP8 42.178s（-17.16%）；峰值显存 35494→38734MB（+3.24GB）
- 质量：SSIM All 0.698208 / PSNR 18.4086dB；属于可选量化路径，不是默认 BF16 路径。
- 原始对比图：`figures/mxfp8_01_compare.jpg`、`figures/mxfp8_omni_frames.jpg`。

## 4. Trace 阶段组成：V1 baseline vs V1 A123 vs Omni pool3

![h3 flow compare](figures/h3_flow_phase_compare.svg)

数据来源：`02-analysis/raw-profiling/h3_flow.csv`（rank0；每个 intra-step window，不是端到端总耗时）。
- V1 base 362：bsa 62.972ms、qkv 18.399ms、up 22.65ms、down 12.359ms、gate 6.127ms、other 18.588ms
- V1 A123 362：bsa 64.698ms、qkv 18.262ms、gate 7.083ms，gate GEMM overlap A2A 6.279ms
- Omni pool3 img124：bsa 40.145ms、qkv 8.567ms、up 10.352ms、down 5.561ms；gate overlap A2A 2.895ms
- 说明：PMU/overlap 口径为测量交集，不是可加的纯节省；完整预算/通信分析见 `01-baseline/overhead-analysis.md` 与 `raw-profiling/analysis_results.json`。

## 5. 最新 4 卡 vs 8 卡 fastest 配置 E2E

![cleanup fastest 4 vs 8](figures/cleanup_fastest_4_8_e2e.svg)

| 场景 | 4 卡 E2E (s) 5/10/15s | 8 卡 E2E (s) 5/10/15s |
|---|---|---|
| V1 T2VA | 6.885 / 14.794 / 25.850 | 3.877 / 8.010 / 13.521 |
| V1 FL2VA | 9.166 / 18.442 / 31.126 | 5.085 / 9.917 / 16.347 |
| Omni 3图 | 25.354 / 48.075 / 75.819 | 13.089 / 24.686 / 38.229 |
| Omni 音视频 | 38.393 / 71.643 / 97.033 | 19.536 / 36.867 / 48.809 |

完整 default/fastest 表见 `04-latest/performance-summary.md`。

## 6. 原始 profiling 数据目录

`02-analysis/raw-profiling/` 归档了：
- `analysis_results.json`、`dit_op_breakdown.csv`、`h3_flow.csv`、`per_layer_times.csv`、`matmul_shapes.csv`、`phase_aggregate.csv`、`phase_summary.csv`、`bubbles_top.csv`
- `hccl_probe.py` / `hccl_20261218_083509_summary.csv` / `hccl_probe.log`
- `critical_budget.py`、`kv_reuse_budget.py`、`dit_work_budget.py`、`omni_window.py`
- 各微基准脚本与分析日志（`bench_*.py`、`bench_*.log`、`analyze_*.py` 等）

大体积 trace 原始文件位于原工作区 `H3-case/profiling_20261216/traces*` 或 `H3-case/bench_20261215/*/traces/`，未复制进归档。


## 7. 其他对比图

- Omni stack1 vs 旧基线 vs 40% 目标：`figures/omni_stack1_before_after.svg`（数据见 CASE-07）
- 默认配置 4 卡 vs 8 卡 E2E：`figures/cleanup_default_4_8_e2e.svg`（数据见 CASE-11）
- MXFP8 抽帧对比：`figures/mxfp8_01_compare.jpg`、`figures/mxfp8_02_compare.jpg`、`figures/mxfp8_omni_frames.jpg`
- A4 vs A5 BSA pair 画质对比：`figures/contact_a4_vs_a5.jpg`
- 4 卡 vs 8 卡画质对比：`figures/contact_card4_vs_card8.jpg`
- 完整案例叙事：`cases/`（CASE-01 ~ CASE-11）


## 8. QTrim / VAE 有损专项图

- QTrim 微基准：`figures/qtrim_microbench.svg`（kv128/256 与 order 变体）
- VAE 有损对 audio_other_s 的影响：`figures/vae_lossy_audio.svg`（4卡 default vs fastest）
- 覆盖审计：`optimization-coverage-matrix.md`
