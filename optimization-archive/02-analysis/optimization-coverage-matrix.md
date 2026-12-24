# Optimization coverage matrix

> 覆盖审计：按优化阶段/技术列出全部已实验项（采用/否决/清理/系统修复），并链接案例、实验或代码证据。

| 分类 | 优化项/实验 | 状态 | 关键结果/结论 | 证据/案例 |
|---|---|---|---|---|
| 基线/分析 | 原始基线 + profiling + budget/PMU/rank skew/HCCL | 完成 | DiT 74–82%；BSA 42.7%/MatMulV3 38.4%；40% 目标预算分析 | CASE-01，`01-baseline/`，`raw-profiling/` |
| 调度/静态缓存 | A1 静态 layout 缓存/去 host sync | 采用 | 4卡 DiT 链式收益；bitwise | CASE-02，`EXP-20261216-01` |
| 调度 | A2 gate projection stream overlap | 采用 | gate overlap A2A ~6.28ms（V1 A123） | CASE-02/07，`minimax_h3_blocks.py`、`ulysses.py` |
| copy/fill | A3-fill indexed pad 赋值 | 采用 | 0.5202→0.2405ms，bitwise | CASE-02 |
| 路由 | A4 topk(sorted=False) | 采用 | 1627→848µs/layer，mask 不变 | CASE-02 |
| BSA 算子 | A5 tile64 BSA pair-split（shared/excl + LSE） | 采用（V1） | 4卡 DiT 31.5948→29.7932s（-5.70%）；SSIM≈0.784 vs A4 | CASE-03，`bsa_pair.py` |
| 组合/元数据 | A8 pair mask split 优化 | 采用 | 0.68→0.19ms/layer，bitwise | `EXP-20261217-03`，`bsa_pair.py` |
| 融合/RoPE | A7 fused QK RMSNorm+RoPE | 采用（非逐 bit） | 2.56→1.67ms/layer，mean diff 3e-8 | `EXP-20261217-03`，`fused_qk_norm_rope` |
| 调度 | A9 gate AllToAll overlap | 采用 | DiT 29.1669→28.8765s；与 A7 逐 bit 相同 | `EXP-20261217-03`，`ulysses.py` |
| Triton kernel | A6 fused layout transpose/pad/pool | 采用 | DiT 29.7932→29.3777s（-1.39%）；bitwise vs A5 | CASE-04，`h3_fused_layout.py` |
| Triton kernel | A10 gate residual fusion | 采用 | 0.790→0.633ms/layer；maxdiff=0 | CASE-04，`h3_fused_layout.py` |
| layout 实验 | V5 fused layout | 清理 | 非 bitwise（pool 归约顺序差异，~3.8e-6） | CASE-09，`EXP-20261218-02` |
| layout 实验 | pool3 | 清理/固定 0 | 收益小/配置不一致；最终固定 `POOL3=0` | CASE-04/09，`CLEANUP_CHECKLIST` |
| layout 实验 | gather3 / gather layout / value-gather | 清理 | 慢或重复实现；未采用 | CASE-09，`CLEANUP_CHECKLIST` |
| layout 实验 | untile_only | 清理 | 更慢且不精确 | CASE-09 |
| gate 实验 | gate_untile v2/v3 / fused gate untile / pair gate untile | 清理 | 实验未采用/冗余 | CASE-09，`rejected-or-parked.md` |
| BSA 实验 | prefix BSA / paired prefix | 清理 | 收益 0.44% 且 DiT -1.5~+1.5%，默认关闭 | CASE-09 |
| BSA 实验 | tile128 pair-split | 拒绝/清理 | 6 例变慢 -0.8~-6.7% | CASE-09，`omni_optimized_results.md` |
| BSA 实验 | BSA `[128,64]` 非对称 | 拒绝 | 数值一致但慢 5.79% | CASE-09 |
| BSA 精度 | inner_precise=0 vs 4 | 保持 4 | 0 更慢且误差更大 | CASE-09 |
| MLP 实验 | BF16 grouped matmul | 拒绝 | 慢 1.49%，数值一致 | CASE-09 |
| MLP/算子 | MXFP8 fused FFN + shared activation quant | 采用（仅 MXFP8） | 按 quant_method 自动；BF16 自动关闭 | CASE-05，`minimax_h3_blocks.py` |
| MLP 实验 | MXFP8 FC2 grouped | 清理 | 实验未采用（页面/配置已清理） | `CLEANUP_CHECKLIST`，`rejected-or-parked.md` |
| 量化 | MXFP8 transformer 配置 | 采用（极速档） | Omni 5s DiT 50.916→42.178s（-17.16%）；SSIM≈0.698 | CASE-05 |
| 量化实验 | 仅 MLP 100层 MXFP8 | 不采用 | 收益/质量折中不佳（25.96s vs 23.27s） | CASE-05，`raw-mxfp8` |
| 量化实验 | BSA MXFP8（V3 quant_mode） | 拒绝/清理 | CANN V3 限制，无法接入 | CASE-09，`raw-mxfp8` |
| 量化实验 | BSA pair parallel stream | 拒绝/清理 | AICore timeout 507014 | CASE-09 |
| 量化/系统 | TeaCache / NPUSHMEM A2A / DLO resident | 拒绝/清理 | 失败/收益不足/显存开销 | CASE-09，`mxfp8_experiments.md` |
| 调度 | M-split pipeline | 失败/清理 | NaN/竞态，默认关闭并删除 | CASE-09，`EXP-20261219-01` |
| 并行/通信 | head-chunk overlap 自动 plan | 采用 | 8卡 T2VA 15s DiT 11.547s；峰值显存 26.06→15.32GB | CASE-07，`h3_head_chunk_overlap.py` |
| 并行/通信 | uneven heads 自动均衡 | 采用 | Omni counts 14×4 / 4卡自动；4/8卡回归通过 | CASE-07 |
| 并行实验 | VQ prefetch / ragged copy / fused QK / fast copy/rev | 清理/未采用 | 收益小/波动/实验未采用 | CASE-07/09，`CLEANUP_CHECKLIST` |
| 调度/融合 | defer gate + 3D residual | 采用 | Omni stack1组合；40% 目标部分达成 | CASE-07，`EXP-20261222-01` |
| attention/算子 | QTrim KV256（自定义 AscendC） | 采用（Omni tile128） | kv256 32.87ms / snake 31.93ms；`.so` + 源码 | CASE-06，`06-operators/qtrim/` |
| attention 辅助 | QKV split norm | 采用 | 已验证 bitwise | `04-latest/accepted-optimizations.md` |
| attention 实验 | HEAD_SPLIT_PROJ v1/v2 | 清理 | v2 bitwise但更慢（48.14 vs 47.88s）；未采用 | `CLEANUP_CHECKLIST`，`rejected-or-parked.md` |
| 布局调参 | P2 tile shape auto | 采用固定 | auto 比 8,8,2 快：img15 DiT -1.81s（~2.5%）、va15 -4.35s（~4.5%） | CASE-07/09，历史 `v1_ref2va_tile882_qtrim` |
| 布局调参 | TILE_ORDER / POOL3 | 固定 | 最终 `thw`/`0` | `CLEANUP_CHECKLIST`，CASE-04 |
| VAE | VAE resident | 采用 | 默认常开；无 env | CASE-08，`vae.py`/pipeline |
| VAE | LightVAE 12层 decoder | 极速档可选 | 原生 `--additional-config`；非 bit-exact | CASE-08 |
| VAE 有损 | `H3_LOSSY_OPT=1`（stack_tiling+audio BF16） | 默认关闭/可选 | 4卡 T2VA 362f VAE decode 省 ~0.2s；SSIM≈0.9854；音频 PCM 一致 | CASE-08 |
| VAE 实验 | VAE decode batch / overlap / video VAE FP16 | 清理 | batch>1 更慢；overlap 未采用；FP16 仅 NVFP4 | CASE-09/`rejected-or-parked.md` |
| VAE/系统 | audio decode prewarm / audio shard env | prewarm默认；shard死代码清理 | 预热减少首次开销；shard 当前 overlay 无读取 | `CLEANUP_CHECKLIST` |
| 缓存/系统 | prepared/prompt/media cache、parallel cond noise | 默认自动 | warmup后 encode_prompt=0；媒体编码复用 | CASE-11，`04-latest/performance-summary.md` |
| 系统/环境 | 8卡 DLO memlock 根因与修复 | 环境修复 | `ulimit -l=64MB` -> `unlimited`；8卡 24/24通过 | CASE-10 |
| 清理/易用性 | `FASTH3_*`/`MINIMAX_H3_*` 环境变量收敛 | 已完成 | 原生 CLI + 唯一 `H3_LOSSY_OPT`；删除冗余分支/文件 | CASE-11，`CLEANUP_CHECKLIST.md` |

## 说明
- 标为“清理/未采用”的项仍保留在 `03-experiments/`/`05-code/history/pre-cleanup/` 与原始报告，便于追溯，不进入生产代码。
- 任何新增优化项应在合并前更新本矩阵、`04-latest/accepted-optimizations.md` 或 `04-latest/rejected-or-parked.md`，并补充对应 CASE/实验记录。
