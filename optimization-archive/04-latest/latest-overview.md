# 最新状态总览（从基线优化至当前）

> 口径：A5（Ascend950DT），1344×768 / 24fps；E2E 使用 `x-inference-time-s`；5/10/15s 对应 124/243/362 帧。不同配置不可直接混比，下面分别列出。

## 1. 整体性能概要

### Omni Ref2VA（8 steps，tile128，sparsity0.9，P2 multi-region）
- **4 卡旧基线（BF16 + official VAE） → 4 卡默认（BF16 + official VAE，清理后）**
  - 3 图 E2E：42.884 / 75.062 / 116.880s → **33.676 / 63.099 / 98.725s**（约 -21.5% / -15.9% / -15.5%）
  - 音视频 E2E：71.891 / 115.342 / 156.682s → **50.287 / 90.701 / 122.631s**（约 -30.0% / -21.4% / -21.7%）
- **4 卡旧基线 → 4 卡极速（MXFP8 + LightVAE + `H3_LOSSY_OPT=1`）**
  - 3 图 E2E：42.884 / 75.062 / 116.880s → **25.354 / 48.075 / 75.819s**（约 -40.9% / -35.9% / -35.1%）
  - 音视频 E2E：71.891 / 115.342 / 156.682s → **38.393 / 71.643 / 97.033s**（约 -46.6% / -37.9% / -38.1%）
- **8 卡极速（MXFP8 + LightVAE + `H3_LOSSY_OPT=1`）**
  - 3 图 E2E：**13.089 / 24.686 / 38.229s**
  - 音视频 E2E：**19.536 / 36.867 / 48.809s**
- 旧基线到 8 卡极速的整体降幅约 60–70%（具体场景不同），但需注意跨卡数/配置的对照定义。

### V1 T2VA/FL2VA（4 steps，tile64，sparsity0.9）
- 8 卡 MXFP8+LightVAE+LOSSY_OPT 最快（3 次中位）：
  - T2VA 5/10/15s：**3.877 / 8.010 / 13.521s**（15s DiT 11.635s；旧 8 卡 BF16 基线 E2E ≈28s、DiT ≈16.5s，约 -52% E2E / -30% DiT）
  - FL2VA 5/10/15s：**5.085 / 9.917 / 16.347s**
- 4 卡极速（清理后）：
  - T2VA：6.885 / 14.794 / 25.850s；FL2VA：9.166 / 18.442 / 31.126s

> 完整分阶段表：`04-latest/performance-summary.md` 与 `04-latest/performance/`；4/8 卡图表见 `02-analysis/figures/`。

## 2. 优化项概要（按阶段/技术分类）

| 阶段/技术 | 优化项 | 机制概要 | 主要收益 | 精度属性 | 状态 | 证据/代码 |
|---|---|---|---|---|---|---|
| 调度/overlap | A2/A9 gate stream + A2A overlap | gate 投影放 aux stream，ready/done event 与 QKV/gate A2A 重叠 | V1 A123 gate overlap A2A ~6.28ms；A9 DiT 29.1669→28.8765s | A9 与 A7 逐 bit 相同 | 默认自动 | CASE-02/07，`ulysses.py`、`minimax_h3_blocks.py` |
| 静态缓存/copy | A1/A3/A4 | layout metadata lru_cache、去 host sync、indexed fill、topk sorted=False | 4 卡 DiT 32.4357→31.5948s（-2.59%） | 已验证 bitwise | 默认自动 | CASE-02 |
| BSA 算子 | A5 tile64 BSA pair-split | 相邻 query block shared/exclusive 两次 BSA + Triton LSE combine | 4 卡 DiT 31.5948→29.7932s（-5.70%） | 非 bitwise（SSIM≈0.784 vs A4） | V1 tile64 自动 | CASE-03，`bsa_pair.py` |
| layout/fusion | A6 fused layout + A10 gate residual | 单 pass Triton transpose/pad/pool；gate residual 融合 | A6 DiT 29.7932→29.3777s（-1.39%）；A10 0.790→0.633ms/layer | bitwise/bit-exact | 默认自动（固定 POOL3=0） | CASE-04，`h3_fused_layout.py` |
| attention 定制算子 | QTrim KV256 | Python 调度 + `queue.so`/`trim.so` AscendC kernel | 微基准 kv256 ~32.87ms、snake 31.93ms | 生产回归通过；见 case/算子记录 | Omni tile128 自动条件 | CASE-06，`06-operators/qtrim/` |
| 通信/head 调度 | head-chunk / uneven / defer gate | head 分两 chunk A2A 重叠；自动均衡 plan；defer gate/3D residual | 8 卡 T2VA 15s DiT 11.547s；峰值显存 26.06→15.32GB | 输出 MD5 一致/需按版本回归 | 默认自动 | CASE-07 |
| 量化 | MXFP8 + fused FFN + shared activation quant | 原生 `--diffusion-quantization-config`；按 quant method 自动启用 NPU 算子调度 | Omni 5s DiT 50.916→42.178s（-17.16%） | 有损/质量非默认（SSIM≈0.698，需验收） | 仅极速档显式 | CASE-05，`minimax_h3_blocks.py` |
| VAE/解码 | resident VAE + LightVAE | VAE 权重常驻；LightVAE 12 层 decoder（原生 `--additional-config`） | VAE/总耗时下降；LightVAE 显式选择 | LightVAE 非 bit-exact | 默认 resident；LightVAE 仅极速 | CASE-08，`vae.py` |
| 有损开关 | `H3_LOSSY_OPT=1` | 统一控制 VAE stack_tiling + audio decode BF16（仅 dec_in_proj/decoder） | VAE decode + audio decode 降低（典型速档收益） | 非 bitwise；audio encoder 仍 FP32 | 默认关闭，显式开启 | CASE-08 |
| 缓存/系统 | 缓存 + 并行噪声 + memlock | prepared/prompt/media cache、并行 condition noise；8 卡 `--ulimit memlock=-1:-1` | 减少重复编码；8 卡从启动失败恢复 24/24 通过 | 普通路径不改变数值；8 卡为环境修复 | 默认自动/容器配置 | CASE-10/11 |
| 清理/易用性 | 环境变量与冗余代码清理 | 原生参数优先；`FASTH3_*` 收敛；保留 `H3_LOSSY_OPT`；删除失效实验分支 | 配置面收敛、可维护性提升 | 不改变默认合同 | 已完成 | `02-analysis/source-reports/CLEANUP_CHECKLIST.md` |

## 3. 当前生产档位

| 档位 | DiT | VAE | `H3_LOSSY_OPT` |
|---|---|---|---|
| default | BF16 | official VAE | 0 / unset |
| fastest | MXFP8 | LightVAE | 1 |

- 固定：V1 4 steps/tile64/sparsity0.9；Omni 8 steps/tile128/sparsity0.9/P2 multi-region；`P2_TILE_SHAPE=auto`、`POOL3=0`、`TILE_ORDER=thw`。
- 已知限制/40% 目标未完全达成：`04-latest/known-limitations.md`。
