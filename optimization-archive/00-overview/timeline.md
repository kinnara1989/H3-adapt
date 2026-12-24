# Optimization timeline

| 日期 | 阶段 | 关键内容 | 证据/位置 |
| --- | --- | --- | --- |
| 2026-12-15 | 基线 | Omni Ref2VA 4 卡 BF16 基线，5/10/15s 6 个场景；端到端与分阶段耗时 | `01-baseline/raw/results.md` |
| 2026-12-16 | A1/A2/A3-fill/A4-topk | 静态 layout 缓存、gate overlap stream、pad fill 优化、topk sorted=False；4 卡 32.4357→31.5948s，bitwise 一致 | `03-experiments/EXP-20261216-01-a1-a4-tile64.md` |
| 2026-12-17 | A5 BSA pair-split | tile64 相邻 query block shared/exclusive BSA + LSE combine；4 卡 DiT 31.59→29.79s | `03-experiments/EXP-20261217-01-a5-bsa-pair.md` |
| 2026-12-17 | A6 fused layout | Triton 单 pass transpose/pad/pool；4 卡 DiT 29.79→29.38s，bitwise 一致 | `03-experiments/EXP-20261217-02-a6-fused-layout.md` |
| 2026-12-18 | MXFP8 实验 | Omni MXFP8 5s DiT 50.916→42.178s；SSIM≈0.698/PSNR≈18.4dB；BSA MXFP8/pair parallel 等失败 | `03-experiments/EXP-20261218-01-mxfp8-omni.md`、`raw-mxfp8/` |
| 2026-12-18 | V5 layout / 其他实验 | V5 非 bitwise 被清理；pair-reorder 慢 9–10%；TeaCache/DLO 冲突等 | `03-experiments/EXP-20261218-02-fused-layout-v5-rejected.md` |
| 2026-12-19 | M-split | token 半切 AIC/AIV 重叠出现 NaN/竞态，多次排查未解决，默认关闭并清理 | `03-experiments/EXP-20261219-01-msplit-nan.md` |
| 2026-12-21/22 | QTrim / uneven / head-chunk / Omni | QTrim 自定义算子、head-chunk/uneven 调度、defer gate/3D residual、stack1 组合；40% E2E 目标部分达成 | `03-experiments/EXP-20261222-01-omni-stack1-qtrim-uneven.md` |
| 2026-12-23 | T2VA 8 卡最快 | 8 卡 MXFP8 + head-chunk `3,4` + shared quant：15s X 13.412s / DiT 11.547s | `03-experiments/EXP-20261223-01-t2va-8card-fastest.md` |
| 2026-12-23 | 清理与环境变量收敛 | 删除旧 env/实验分支；统一 `H3_LOSSY_OPT`；原生 CLI 支持 MXFP8/LightVAE | `02-analysis/source-reports/CLEANUP_CHECKLIST.md` |
| 2026-12-23 | 4/8 卡回归 | default/fastest × 4/8 卡 × T2VA/FL2VA/Ref2VA × 5/10/15s；48/48 HTTP 200；8 卡 memlock 根因确认 | `04-latest/`、`07-benchmarks/` |
