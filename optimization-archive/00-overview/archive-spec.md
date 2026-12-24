# 性能优化工程归档规范（通用版）

> 适用范围：模型推理/训练、算子开发、系统性能优化、精度与质量评估、生产交付与回归测试等工程。
> 本规范定义通用归档范围、目录结构、内容要求、命名规则、验收标准与模板；具体项目可通过 `PROJECT_PROFILE.md` 或项目适配章节补充平台、模型、硬件等专有约定。
> 核心目标：可以从归档中还原“原始状态 → 分析 → 实验 → 结论 → 最新状态”的完整链路，并支持复现、审计和后续维护。

---

## 1. 归档原则

1. **完整链路**：保留基线、分析、成功实验、失败实验、被否决方案和最终生产状态，不能只归档最终结果。
2. **证据优先**：性能结论附原始数据；精度/质量结论附校验数据；不用仅有结论的口头描述代替数据。
3. **生产与实验分离**：生产交付代码、历史实验代码、已删除实验代码分开存放，防止误用。
4. **内部与外部分离**：
   - 内部归档可包含完整实验、失败分析、内部路径和原始 profiling 数据；
   - 对外交付只包含可公开部署件和说明，不包含凭据、内部路径或未授权数据。
5. **不可变快照**：已发布归档不覆盖；更新时新增版本/日期目录，并在 manifest 中记录。
6. **可复现**：每个记录包含环境、版本、配置、命令、随机种子、预热/重复策略和代码版本。
7. **安全合规**：禁止写入 token、密码、私钥、个人数据和未授权模型/数据；遵守原始许可证。
8. **可检索**：目录、命名、manifest 和总览文档支持按实验 ID、日期、算子名、代码版本检索。

---

## 2. 通用目录结构

```text
optimization-archive/
├── README.md                       # 总览、版本、导航、检索说明
├── MANIFEST.yaml                   # 全局元数据、版本、校验和索引
├── 00-overview/
│   ├── timeline.md                 # 版本/优化时间线
│   ├── glossary.md                 # 术语、指标定义
│   ├── constraints.md              # 硬件/精度/合同/合规约束
│   └── PROJECT_PROFILE.md          # 项目档案配置（平台/模型/指标/映射）
├── 01-baseline/
│   ├── environment.md              # 平台、依赖、版本、镜像
│   ├── model-and-config.md         # 模型/数据/任务/并行配置
│   ├── performance/
│   │   ├── summary.tsv             # 基线性能总表
│   │   ├── per-request/            # headers/csv/logs
│   │   └── profiling/              # profiler/trace 摘要与原始路径
│   ├── overhead-analysis.md        # 算子/通信/计算掩盖分解
│   └── quality/
│       ├── checks.tsv              # 规格/哈希/质量指标
│       └── reference-outputs.md    # 参考输出与对比说明
├── 02-analysis/
│   ├── bottleneck-analysis.md
│   ├── candidates.md
│   ├── constraints-and-decisions.md
│   ├── decision-log.md
│   ├── code-examples.md            # 前后代码样例、核心 diff、流程图/时序图
│   ├── profiling-visuals.md        # 前后 profile/耗时图说明与数据来源
│   ├── figures/                    # SVG/PNG/JPG 图表与画质对比图
│   ├── cases/                      # 标准化案例：CASE-01...
│   │   └── CASE-*.md
│   ├── raw-profiling/              # 原始 profiling CSV/JSON/脚本/日志
│   └── source-reports/             # 原始报告归档
├── 03-experiments/
│   ├── EXP-YYYYMMDD-NN-<name>/
│   │   ├── README.md
│   │   ├── config/
│   │   ├── commands/
│   │   ├── results/
│   │   ├── raw/
│   │   ├── code/
│   │   ├── profiling/
│   │   └── conclusion.md
│   └── ...
├── 04-latest/
│   ├── production-config.md
│   ├── performance-summary.tsv
│   ├── quality-summary.tsv
│   ├── accepted-optimizations.md
│   ├── rejected-or-parked.md
│   └── known-limitations.md
├── 05-code/
│   ├── production/
│   │   ├── patches/
│   │   ├── changed-files/
│   │   ├── scripts/
│   │   └── tools/
│   ├── history/
│   │   ├── pre-cleanup/
│   │   ├── post-cleanup/
│   │   ├── experiments/
│   │   └── deleted/
│   └── manifest.sha256
├── 06-operators/
│   ├── README.md
│   ├── <operator-id>/
│   │   ├── README.md
│   │   ├── binaries/
│   │   ├── source/
│   │   ├── validation/
│   │   └── rebuild.md
│   ├── source-kernels/             # JIT/源码型算子文档
│   └── op-manifest.yaml
├── 07-benchmarks/
│   ├── matrix.md
│   ├── commands/
│   ├── performance-*.tsv
│   ├── quality-*.tsv
│   └── comparison.md
├── 08-experience/
│   ├── lessons-learned.md
│   ├── pitfalls.md
│   ├── troubleshooting.md
│   └── faq.md
└── 09-templates/
    ├── baseline-template.md
    ├── experiment-template.md
    ├── operator-template.md
    ├── latest-state-template.md
    ├── case-template.md
    ├── project-profile-template.md
    └── manifest-template.yaml
```

核心类别必须可检索：**baseline、analysis、experiments、latest、code、operators、benchmarks、experience**；`00-overview`、`09-templates` 作为导航/模板辅助类同样应保留。目录可按项目裁剪或改名，但语义不能缺失。

---

## 3. 优化记录类要求

### 3.1 原始状态（Baseline）

每个基线必须包含：

1. **环境与版本**
   - 平台/硬件、设备数量、显存/内存、驱动、依赖库、镜像或环境版本、代码 commit。
   - 模型/数据/权重版本、精度、量化方式、组件配置。
2. **配置合同**
   - 任务、输入输出规格、step/参数、并行策略、精度边界、约束条件。
   - 所有可能影响性能/精度的配置项；推荐保存 `config.json` / `flags.txt` 原始快照。
3. **原始性能数据**
   - 每请求基础字段：任务、步骤、时长/输入规模、模型/配置、分辨率、阶段耗时、端到端耗时。
   - 同时保留服务端原始 headers/logs、客户端耗时/状态码/输出大小、预热和重复次数。
   - 多 run 时保留全部原始行，并给出 median/mean/min/max。
4. **详细耗时分布与掩盖分析**
   - 端到端、主计算阶段、辅助阶段、编解码/封装、排队等拆分。
   - 算子/通信/计算重叠分析：
     - 主要算子耗时与占比；
     - 通信/同步耗时；
     - 计算与通信暴露/掩盖比例；
     - 主要瓶颈及证据。
   - profiler/trace 原始产物可压缩或外置，但需记录路径、摘要、采集命令和校验和。
5. **精度/质量**
   - 规格校验、输出哈希、对比指标（如质量分数/误差/一致性）；
   - 标注 bitwise、数学等价、近似或有损；
   - 记录参考版本和对比方法。
6. **基线结论**：哪些数据作为后续对照；复现命令和基线目录。

### 3.2 分析过程

每个优化主题记录从“现象→分析→假设→验证→结论”：

1. **问题描述**：瓶颈/异常是什么，量化证据。
2. **分析方法与工具**：profiling、trace、微基准、A/B、日志分析；保留关键数据。
3. **候选方案与优先级**：收益预估、成本、风险、依赖、回退方案。
4. **限制条件**：
   - 硬件/平台/版本约束；
   - 功能与输出合同；
   - 精度边界（默认路径与有损优化必须区分）；
   - 内存/延迟/吞吐/兼容性/许可证限制。
5. **决策记录**：每个候选的 adopt/reject/park/fallback 及理由、证据链接。

### 3.3 单项实验记录

每个实验唯一 ID：`EXP-YYYYMMDD-NN-<short-name>`。必须包含：

1. **目的与假设**：验证什么，预期收益/代价。
2. **变量与控制**：
   - 基线 vs 实验配置，仅列差异；
   - 环境、模型、输入、参数是否固定；
   - warmup、重复次数、统计口径。
3. **实施步骤**：分步过程，包括失败/回退/诊断步骤，以及如何判断有效。
4. **性能结果**：与基线同字段的表格 + 绝对值/相对变化；注明异常值处理。
5. **效果/精度结果**：规格、哈希、质量指标、音频/视频/数值校验；是否 bitwise/有损。
6. **结论**：采纳/否决/暂停；默认开启/显式开关/回退；代码清理动作。
7. **代码样例**：关键 diff、修改前后片段、相关 commit/patch 路径。
8. **附件**：配置、原始数据、日志、profiling、测试命令。

失败实验必须归档，至少记录失败现象、根因分析、证据、是否可重试、对应清理动作。

### 3.4 最新状态（Latest State）

反映当前真实生产/可交付状态：

- 生产配置矩阵（默认/性能档位/可选模式）；
- 环境/模型/依赖版本；
- 已保留优化：名称、触发条件、默认状态、代码位置、收益、精度属性、回退路径；
- 已清理/否决/搁置列表及原因、日期、替代方案；
- 最新基准结果与质量结论；
- 已知限制、未完成项与后续计划；
- 对应源码快照、patch、operator manifest 和版本号。

### 3.5 案例化与图文结合要求（强制）

每个重点优化方向/重要失败/线上问题必须至少形成一个“案例”（`CASE-*.md`），并按统一逻辑组织，便于快速理解：

1. **问题与目标**：背景、瓶颈现象、约束、目标指标。
2. **证据与图表**：
   - 数据表（基线 vs 实验，绝对值和相对变化）；
   - 耗时拆分/阶段占比/算子/通信/掩盖图、优化进展图、前后对比图（有数据时必须提供）；
   - 图表源数据、生成脚本、原始文件路径和口径说明（warmup/重复/统计定义）。
3. **Before / After 对照**：
   - 关键代码样例（真实 diff/核心片段，不只伪代码）；
   - 流程/架构变化（Mermaid、框图或时序图）；
   - 配置/命令前后对比（如环境变量→原生 CLI、统一开关）。
4. **实验过程与数据**：分步步骤、有效判定标准、失败/回退分支。
5. **精度/质量与副作用**：bitwise/有损/近似属性、SSIM/PSNR/MD5/媒体规格、显存/稳定性影响。
6. **结论与归档动作**：采纳/否决/清理、默认行为/显式开关、代码和算子归档路径。
7. **数据可复核**：所有关键数字能追溯到 headers/logs/csv/json/报告或可复现脚本；图表不能手工编造，需保留生成脚本或数据来源。

图表/可视化至少覆盖以下类别（按项目数据可得性裁剪）：
- 基线端到端阶段耗时拆分；
- 优化进展/前后对比（E2E/DiT/算子/显存）；
- profiling 阶段/算子/通信/计算掩盖及 rank skew/HCCL 干扰；
- 质量对比（抽帧/接触表/SSIM/PSNR 曲线或表格）；
- 失败/证明实验的关键错误与对比数据；
- 4/8 卡、default/fastest 等矩阵的对比图与汇总表。

---

## 4. 代码归档要求

1. **内容**
   - 基线源码/环境版本；
   - 最终生产 patch（相对明确 base）；
   - 最终新增/修改文件；
   - 启动、请求、基准、验证、模型转换等脚本和工具；
   - 清理前/清理后源码快照；
   - 历史实验版本及删除文件记录。
2. **格式**
   - 保留完整可读源码 + 统一 patch；不只用二进制或只保留 diff；
   - 排除 `__pycache__`、临时日志、构建缓存、凭据；
   - 生产代码与实验历史分目录。
3. **可追溯性**
   - 每个快照提供 README：版本、日期、来源、base 版本、patch 生成方式；
   - 提供 `SHA256SUMS.txt` / manifest；
   - 明确运行时文件与仅参考文件。
4. **复现**
   - 保存环境/依赖/启动命令；
   - 保存关键测试请求与参数；
   - 大权重/数据集只记录地址、版本、校验和，不重复入库。

---

## 5. 算子归档要求

### 5.1 分类

1. **预编译/自定义二进制算子**（自研 kernel、外部算子包、不同编译后端）
2. **源码/JIT 算子**（如 Python/Triton、编译期生成、脚本式 kernel）
3. **外部库/框架算子调用与调度**（框架 op、融合调度、不同精度路径）

### 5.2 每个算子的必备记录

- **标识**：ID/名称、版本、日期、关联实验/commit。
- **功能与接口**：输入输出规格、dtype/shape、Python/API 入口、启用条件、fallback。
- **实现与构建**：
  - 源码路径、编译/生成脚本、依赖/头文件/kernel 基线；
  - 二进制路径、权限、rpath、依赖库；
  - 校验和（SHA256）。
- **环境约束**：目标平台/架构、驱动/框架/库版本、ABI；不兼容时的重建步骤。
- **性能数据**：微基准、端到端收益、开销、内存影响。
- **精度属性**：bitwise / 数学等价未验证 / 近似 / 有损 / 非确定性；验证方法。
- **测试与回归**：单测、微基准、多卡/整链回归、已知失败模式。
- **状态**：生产/历史/已删除；删除记录替代方案和清理日期。

### 5.3 算子清单要求

- `06-operators/README.md` 汇总全部算子：类型、状态、入口、平台、精度属性、性能贡献、风险。
- `op-manifest.yaml` 列明二进制/源码、版本、校验和、构建环境。
- 源码/JIT kernel 至少记录 kernel 文件、函数名、约束条件、验证结果和是否用于生产。

---

## 6. 数据、命名与完整性要求

1. **实验 ID**：`EXP-YYYYMMDD-NN-<short-name>`。
2. **测试命名**：`<config>_<model>_<task>_<duration-or-size>`，避免空格；统一大小写/分隔符。
3. **性能表列**：项目需定义统一列并写入 `00-overview/glossary.md`；性能记录至少包含配置、输入规模、阶段耗时、总耗时、内存、状态/错误信息。
4. **原始数据**：headers/logs/csv/json 必须保留或引用可访问归档路径；大型 trace/视频可压缩或外置，但必须登记校验和、采集命令和访问路径。
5. **正式数据与预热分离**：warmup 数据和正式测试数据分目录或分文件；失败/超时请求也必须保留并标注状态，不得只保留成功请求。
6. **校验和**：所有 patch、二进制、脚本、压缩包、关键结果文件提供 SHA256 清单。
7. **版本/时间**：记录生成时间、环境版本、代码版本；不依赖“当前路径”描述。
8. **可见性与脱敏**：每个归档条目标记 `internal` / `public`；移除凭据/token/密码/主机敏感信息；内部路径标记清楚，外发时替换为占位变量。

---

## 7. 推荐模板

### 7.1 实验记录模板

```markdown
# EXP-YYYYMMDD-NN: <实验名称>

- 日期：
- 负责人：
- 关联基线/实验：
- 关联代码版本/patch：

## 目的与假设
...

## 环境与配置
- 平台/版本：
- 模型/数据/组件：
- 输入/规模：
- 与基线差异：

## 实验步骤
1. ...
2. ...
- 有效判定标准：

## 结果
| 指标 | 基线 | 实验 | 变化 |
|---|---:|---:|---:|
...

## 精度/质量
- 规格/哈希：
- 对比指标：
- 是否 bitwise / 有损：

## 结论
- 决定：采纳 / 否决 / 搁置
- 理由：
- 代码动作：
- 遗留问题：

## 附件
- config：
- raw results：
- code diff：
- profiling：
```

### 7.2 案例模板（CASE）

````markdown
# CASE-NN：<案例标题>

## 1. 背景与问题
- 场景/配置/约束：
- 现象与目标指标：

## 2. 证据与图表
- 关键数据表：
- 图表引用（相对路径）：
- 数据来源/口径/warmup/重复策略：

## 3. 分析与假设
- 瓶颈定位过程：
- 候选方案与判定标准：

## 4. Before / After
### 4.1 代码样例
```python
# before / after 核心 diff
```
### 4.2 流程/架构变化
```mermaid
flowchart LR
  A[Before] --> B[After]
```
### 4.3 配置/命令变化
...

## 5. 实验数据
| 指标 | 基线 | 实验 | 变化 | 质量/规格 |
|---|---:|---:|---:|---|
...

## 6. 结论与生产状态
- 采纳/否决/清理：
- 默认/开关/回退：
- 精度属性：
- 归档路径：
````

### 7.3 基线模板

```markdown
# Baseline: <名称>

## 环境与版本
...

## 配置与合同
...

## 性能数据
...

## 耗时分布与算子/通信掩盖
...

## 质量/精度
...

## 复现命令
...
```

### 7.4 算子模板

```markdown
# Operator: <名称/ID>

- 类型：
- 状态：生产/历史/已删除
- 版本/日期：
- 入口：
- 二进制/源码路径与 SHA256：
- 目标平台/依赖：

## 功能与接口
...

## 构建/安装/重建
...

## 性能影响
...

## 精度属性与验证
...

## 限制/风险/回退
...
```

### 7.5 项目 Profile 模板

```markdown
# PROJECT_PROFILE: <project-name>

## 平台与硬件
- 平台/架构：
- 设备数量与规格：
- 驱动/系统/框架版本：
- 镜像/环境：

## 模型与任务矩阵
| 配置 | 模型/版本 | 任务 | 精度/量化 | 组件（VAE/编码器等） | 备注 |
| --- | --- | --- | --- | --- | --- |

## 性能指标定义
- 性能表列名及含义：
- 阶段耗时定义：
- warmup/重复/统计口径：

## 精度与质量合同
- 默认路径必须满足的精度/输出要求：
- 有损/近似优化及其显式开关：
- 校验方法：

## 算子与依赖
- 外部算子包/版本/安装方式：
- 自定义 kernel/二进制构建环境：

## 目录与项目映射
- 基线目录：
- 实验目录：
- 生产源码/patch：
- 算子目录：
- 最新结果目录：
```

### 7.6 MANIFEST.yaml 模板

```yaml
archive_version: 1
spec_version: "1.0"
generated_at: "YYYY-MM-DD"
archive_owner: "<owner-or-team>"
review_status: "draft|reviewed|published"
visibility: "internal|public"
project: "<project-name>"
base_version: "<commit-or-version>"
project_profile: "00-overview/PROJECT_PROFILE.md"
environment:
  platform: "<platform>"
  image_or_env: "<name-or-empty>"
  digest: "<optional>"
sections:
  baseline: "01-baseline"
  analysis: "02-analysis"
  experiments: "03-experiments"
  latest: "04-latest"
  code: "05-code"
  operators: "06-operators"
  benchmarks: "07-benchmarks"
  experience: "08-experience"
checksums:
  code: "05-code/manifest.sha256"
  operators: "06-operators/op-manifest.yaml"
```

---

## 8. 归档验收清单

提交/发布归档前逐项确认：

- [ ] 基线环境、配置、性能、质量与复现命令完整
- [ ] 基线包含耗时分布与算子/通信/掩盖分析（或 profiler 摘要与入口）
- [ ] 每个优化实验有唯一 ID、目的、变量、步骤、结果、结论
- [ ] 失败/否决/搁置实验均有记录
- [ ] 最新状态与实际代码/patch/算子一致
- [ ] 代码包含清理前/后版本、patch、脚本、工具、校验和
- [ ] 算子归档包含源码/二进制/构建环境/重建/性能/精度/回退
- [ ] 性能与质量回归矩阵完整，原始数据可查
- [ ] 无 token、密码、私有凭据、未授权数据
- [ ] `README.md`、`MANIFEST.yaml`、校验和文件完整
- [ ] 目录命名、链接、可读性经过人工审阅

---

## 9. 项目适配方式（可选）

各项目可新增 `00-overview/PROJECT_PROFILE.md`（模板见 `09-templates/project-profile-template.md`）：

- **平台与硬件**：架构、设备数量、显存/内存、驱动/库版本；
- **模型与任务矩阵**：模型版本、任务、精度/量化、组件/VAE/编码器等；
- **性能指标扩展列**：阶段字段、内存字段、质量字段；
- **精度合同**：默认配置必须保持的精度/输出要求、哪些优化属于有损必须显式开关；
- **算子依赖**：外部算子包、不同 SOC/CANN 组合构建要求；
- **当前项目归档范围**：基线、实验目录、清理前后源码、最终交付 patch、算子、回归结果、经验文档的映射表。

> 本规范保持项目无关；平台、模型、算子名、路径和具体指标只需在项目 Profile 与 `MANIFEST.yaml` 中实例化。
