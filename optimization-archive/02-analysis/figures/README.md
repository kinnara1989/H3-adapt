# Figures / visual comparisons

| 图片 | 内容 | 说明 |
| --- | --- | --- |
| `mxfp8_01_compare.jpg` | 全量 MXFP8 vs A10 BF16 | 抽帧对比（左 A10，右 MXFP8），来自 raw-mxfp8/01 |
| `mxfp8_02_compare.jpg` / `mxfp8_02_cut.jpg` | MLP 100 层 MXFP8 vs A10 | 抽帧/切近景对比，来自 raw-mxfp8/02 |
| `mxfp8_03_compare.jpg` | DLO resident 实验 | 03 |
| `mxfp8_04_compare.jpg` | 跨请求 resident 生命周期 | 04 |
| `mxfp8_05_compare.jpg` | 全量 MXFP8 + BSA pair-split | 05 |
| `contact_a4_vs_a5.jpg` | A4 vs A5 BSA pair-split 画质对比 | 历史质量抽帧/接触表 |
| `contact_card4_vs_card8.jpg` | 4 卡 vs 8 卡输出质量对比 | 并行/设备差异检查 |
| `mxfp8_omni_frames.jpg` | Omni MXFP8 5s 视频抽帧 | 原始 `mx.Bl6w355b/quality/` |

## Generated profiling charts (SVG)
- `baseline_omni_stage_breakdown.svg`：基线阶段耗时拆分
- `v1_dit_progress.svg`：V1 4卡 DiT 优化进展
- `mxfp8_omni_dit.svg`：Omni BF16 vs MXFP8 DiT
- `h3_flow_phase_compare.svg`：V1 baseline/A123/Omni pool3 trace 阶段组成
- `omni_stack1_before_after.svg`：Omni stack1 vs 基线 vs 40%目标
- `cleanup_fastest_4_8_e2e.svg`：4/8卡 fastest E2E 对比
- `cleanup_default_4_8_e2e.svg`：4/8卡 default E2E 对比
- `qtrim_microbench.svg`：QTrim kv/order 微基准
- `vae_lossy_audio.svg`：VAE 有损开关对 audio_other_s 的影响
