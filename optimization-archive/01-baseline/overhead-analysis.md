# Baseline overhead and bottleneck analysis

综合 `02-analysis/source-reports/omni_optimization_plan.md`、`omni_optimized_results.md`、`mxfp8_experiments.md` 与 `bf16_optimization_history.md`。

## 1. 端到端分布（旧 Omni 4 卡 BF16 基线）

来源：`01-baseline/performance/summary.tsv` / `raw/results.md`

- 8 步 Omni Ref2VA 的端到端时间主要由 `diffuse` 主导；video+audio 参考在 5/10/15s 下：
  - E2E 71.891 / 115.342 / 156.682 s
  - DiT diffuse 53.317 / 91.344 / 128.771 s（约占 74–82%）
  - 其他阶段：prompt 1.1–1.2s、visual cond 7.2–8.1s（音视频参考）、视频 VAE 2.7–7.8s、音频 VAE 0.9–3.0s、封装/队列等。
- 3 图参考：visual cond 仅 ~1.3s，因此 E2E 明显低于音视频参考（5/10/15s：42.884 / 75.062 / 116.880 s）。

## 2. 算子/通信/掩盖（历史 profiling）

- Omni Ref2VA trace 中主要设备耗时：
  - `BlockSparseAttention`：15.314 s / 42.655%
  - `MatMulV3`：13.787 s / 38.402%
- BF16 轨迹（另一组）显示层间通信/同步：
  - 199 个层间隔中 AllGather 共 1.9590s；其中无并行计算的部分约 0.19885s
  - AllToAll 约 2.4352s
- 结论：主要瓶颈在 BSA 与 MatMulV3，通信可通过 scheduling/stream overlap 部分掩盖；仅靠 Python 侧调度无法完成 40% E2E 目标，需要更强算子/融合（当前已接受部分 layout/BSA pair/QTrim 等优化，剩余差距登记在 latest/known-limitations）。

## 3. 其他阶段瓶颈

- VAE decode（尤其 LightVAE/官方 VAE 对比）：4 卡 T2VA 362f 中 video_decode_to_mp4 约 2.6–2.8s；stack_tiling 可省 ~0.2s（SSIM≈0.9854，非 bitwise），因此统一作为 `H3_LOSSY_OPT` 有损优化。
- Audio decode：FP32 decode 约 0.9/2.0/3.0s（5/10/15s）；audio BF16 decode 显著降低（约 0.04/0.07/0.08s），但属于有损优化，同样归入 `H3_LOSSY_OPT`。
- Prompt/媒体编码：T2VA 受 prompt cache 影响（warmup 后可为 0）；音视频参考的媒体编码是首请求主要固定开销之一，后续通过缓存降低。
