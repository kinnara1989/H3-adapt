# CASE-09：失败/被否决实验集（含错误与数据）

> 失败实验与成功同等重要，避免后续重复踩坑。

```mermaid
flowchart LR
  A[候选优化] --> B{失败/否决类型}
  B --> C[竞态/NaN: M-split]
  B --> D[非 bitwise: V5/pool归约]
  B --> E[性能更慢: tile128 pair/BF16 grouped/non-sym BSA]
  B --> F[框架/硬件限制: BSA MXFP8/NPUSHMEM]
  B --> G[收益不足/未采用: prefix/VQ prefetch/TeaCache]
```

## 9.1 M-split：NaN/竞态（已清理）
- 思路：token 维半切，AIC/AIV 两段流水重叠。
- 现象：block3/8 随机出现 NaN；加 keepalive/record_stream/event 后仍未解决。
- 判断：流/事件生命周期或跨 stream buffer 竞态未完成同步。
- 处理：默认关闭；清理删除 `minimax_h3_transformer.msplit.py` 及 `minimax_h3_blocks.*` M-split 代码。
- 代码/证据：`03-experiments/EXP-20261219-01-msplit-nan.md`、`05-code/history/pre-cleanup/optimizations/minimax_h3_transformer.msplit.py`。

## 9.2 V5 fused layout：非 bitwise（已清理）
- 现象：pool 浮点归约顺序变化约 3.8e-6，会改变少数 top-k 边界选择；与旧参考 MD5 不同，SSIM≈0.71/PSNR≈18.7dB。
- 结论：不满足默认无损要求，清理并删除 V5 kernel/env。
- 证据：`03-experiments/EXP-20261218-02-fused-layout-v5-rejected.md`。

## 9.3 tile128 BSA pair-split / 非对称 BSA / BF16 grouped matmul
| 方案 | 数据 | 结论 |
|---|---|---|
| tile128 pair-split | 6 例 DiT 变慢 -0.8~-6.7% | 拒绝 |
| BSA `[128,64]` | 46.44→49.13ms（慢 5.79%），数值一致 | 拒绝 |
| `inner_precise=0` | 49.49ms vs 4 的 46.12ms，且 max_abs 0.00195 | 保持 4 |
| BF16 grouped matmul | 10.327→10.481ms（慢 1.49%），数值一致 | 拒绝 |
| pair-reorder | 51.67→57.10ms（约慢 10%） | 未采用 |
| pool3/gather3/untile_only | 慢或不精确；生产固定 `POOL3=0` + `transpose_pad_pool` | 清理 |
| prefix BSA | 6 例 DiT 变化 -1.52%~+1.47%，MD5 同 | 关闭/清理 |

## 9.4 MXFP8 / BSA / 通信失败
- MXFP8-06 pair parallel stream：AICore timeout（error 507014），拒绝。
- MXFP8-07 NPUSHMEM AllToAll：`shmem_malloc ... 1207959552` 失败，拒绝。
- MXFP8-09/10 TeaCache：与 DLO 权重设备冲突/layout metadata 破坏，拒绝。
- BSA MXFP8 V3：`quant_mode=4` 不支持，`quant_mode=2` 需 FP4_E2M1，`quant_mode=1` 需 4D FP32 dequant scale；当前无法接入。
- V3 FP4/Eagle：精度/编译未达门槛，未接入。

## 9.5 错误样例与根因模式
- **竞态/NaN（M-split）**：异步 stream 需完整事件 DAG + 生命周期证明，不能只靠微基准通过；最终用回归+端到端稳定性验收。
- **非 bitwise（V5/partial）**：pool/归约顺序改变会改变 top-k 边界；任何默认路径外的数值重排都应作为有损/实验隔离。
- **硬件/框架限制（BSA MXFP8/NPUSHMEM）**：在接入端到端前先做算子探针；不要把失败 probe 写成收益。
- **性能回归（pair/grouped）**：微基准有收益不等于端到端有效，必须固定输入/卡位/warmup 做端到端 A/B。
