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

## 4. 详细预算与 PMU 分析（来自 `omni_optimization_plan.md`）

### 4.1 40% 目标单次目标（秒）
```text
                 124 frames       243 frames       362 frames
Omni VA          52.400->31.440   89.635->53.781   126.009->75.606
Omni images      33.418->20.051   61.057->36.634    97.921->58.753
V1 T2VA           8.702-> 5.221   18.887->11.332    32.297->19.378
```
> 注意这些为早期单次/实验估算，不是最终产物；用于展示预算和决策方法。

### 4.2 算子/掩盖
- Omni pool3 img124（399 BSA intervals rank2）：BSA 16.9394s、主 MatMul 11.7595s（总 33.122s）；即使 BSA 减半最多省 8.47s，无法单独达到目标（gap 12.689s）。
- V1 vs Omni PMU：
  - V1 tile64：MAC 65% / MTE2 91–92% / vector 67%
  - Omni tile128：MAC 96% / MTE2 75–77% / vector 98%
  - 结论：V1 方向是减少 KV 搬运/预取；Omni 方向是减少精确 QK/PV 工作或融合 online-softmax/rescale，不能照搬 tile64 pair。
- V1 baseline 362：BSA 28 dense + 1782 video, top179, tile64；gate GEMM overlap A2A 0ms；A123 后 gate overlap 6.279ms。
- Omni pool3 img124：BSA 103 dense + 360 video, top36, tile128；gate GEMM overlap A2A 2.668–2.971ms。

### 4.3 设备/rank skew（不能误归因 mask）
- 使用 V exchange 为时间原点，last vs first rank 到达 output exchange 的平均差：
  - V1 baseline：pre-BSA 0.094ms、BSA 3.359ms、post-BSA 0.209ms、output entry 3.663ms、output completion 0.056ms
  - Omni pool3：0.231 / 5.441 / 0.026 / 5.697 / 0.003ms
- 同 mask 重放（Omni tile128）：device4 41.343ms / device5 38.779ms / device6 42.173ms / device7 39.376ms；旋转后顺序一致（~41.6/38.9/42.4/39.4ms）
- 结论：慢 rank 主要是稳定的物理设备/runtime skew，不是 P2 mask 问题；A/B 必须固定卡位。

### 4.4 HCCL 并发干扰 probe（`analysis/hccl_probe.py`）
- Omni tile128 BSA solo vs HCCL concurrent：
  - dev4 39.829 → 39.837ms (+0.008)
  - dev5 36.424 → 36.274ms (-0.150)
  - dev6 40.907 → 41.466ms (+0.559)
  - dev7 36.697 → 36.858ms (+0.161)
- QKV dev4 7.771 → 7.773ms (+0.002)
- 说明并发通信干扰存在但很小，不能假设完全隐藏；需按实测 overlap 评估。

### 4.5 其他候选预算
- 4 个相邻 query 分组可将理想 logical KV fetch 减少 33.16/31.34/30.64%（124/243/362）；8 个分组 52.76/50.63/49.03%，但只是 union 估算，不是 HBM 实测，且不能改变逐 query mask 语义。
- prefix-row BSA A/B：6 个输出 MD5 相同，但 DiT 变化从 -1.52% 到 +1.47%，拒绝作为全局优化。
- paired-prefix：6 例共节省 1.976s / 451.671s（0.44%），输出 MD5 相同，但保持禁用。
