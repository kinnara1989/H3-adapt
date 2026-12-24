# FastH3 Optimization Archive（内部归档）

> 本目录为**内部优化归档**，与外部部署交付 `../deliver/` 分离。
> 内部归档保留完整基线、分析、失败/否决实验、原始 header/log、代码/算子/环境细节与经验；外部 `deliver/` 只保留部署所需内容。

## 导航

- `ARCHIVE_SPEC.md`：归档规范（单文件，包含规则与全部模板）
- `00-overview/`：时间线、术语、约束、项目 Profile
- `01-baseline/`：原始状态与性能/质量基线
- `02-analysis/`：瓶颈、候选、约束、决策日志、原始报告、**代码前后对比样例 `code-examples.md`**、**可视化 profiling `profiling-visuals.md` 与 `figures/`**
- `03-experiments/`：重点实验记录 + 原始 headers/requests/日志（105 个历史 run 目录摘要与 MXFP8 实验）
- `04-latest/`：当前生产配置、已采纳/已清理列表、4/8 卡最新性能与限制
- `05-code/`：生产 patch、改动文件、脚本、工具、清理前/后历史快照
- `06-operators/`：QTrim 算子、Triton kernel、MXFP8/BSA 算子调用
- `07-benchmarks/`：回归矩阵、运行脚本、4/8 卡性能/媒体校验与原始结果
- `08-experience/`：经验、踩坑、排查与 FAQ

## 快速入口

- **性能与优化项概要**：`04-latest/latest-overview.md`（从 xxx 优化至 xxx + 按阶段/技术分类优化项总览）
- 最新 4/8 卡结果：`04-latest/performance-summary.md`、`04-latest/performance/`
- 外部交付：`../deliver/`（README、patch、QTrim `.so`、tools、source）
- 清理决策：`02-analysis/source-reports/CLEANUP_CHECKLIST.md`
- 8 卡 memlock 根因：`03-experiments/EXP-20261223-03-8card-dlo-memlock.md`
- QTrim：`06-operators/qtrim/`
- 原始历史实验目录：`03-experiments/raw-bench-20261215/`（headers/requests/flags；大视频/trace 仍在原工作区）
- 端到端调用流程与阶段耗时（串行/并行 + 算子/通信）：`02-analysis/e2e-flow-timings.md`、`02-analysis/figures/h3_call_flow_parallel.svg`、`02-analysis/profiling_report.html`
- 图文案例集：`02-analysis/cases/`（11 个 case，按“问题→证据/图表→代码/流程前后对比→数据→结论”组织）
- 优化项覆盖审计矩阵：`02-analysis/optimization-coverage-matrix.md`
- 图文 profiling：`02-analysis/profiling-visuals.md`、`02-analysis/figures/`、浏览器报告 `02-analysis/profiling_report.html`
- 代码样例：`02-analysis/code-examples.md`

## 说明

- `03-experiments/raw-bench-20261215/` 只复制了体积较小的 headers、requests/flags/phase/startup_checks；原始 `outputs/`、`traces/`、`service.log`（多数）不在本归档，仍在原工作区 `H3-case/bench_20261215/`。
- 清理前后完整源码：`05-code/history/pre-cleanup/` 和 `05-code/history/post-cleanup/`。
- 所有二进制与 patch 的校验和见 `05-code/manifest.sha256`、`06-operators/qtrim/SHA256SUMS.txt` 与 `MANIFEST.yaml`。
