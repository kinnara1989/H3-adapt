# Optimization candidates and dispositions

| 候选 | 类型 | 结论 | 说明/证据 |
| --- | --- | --- | --- |
| A1 static layout / A2 gate stream / A3 pad fill / A4 topk sorted=False | 调度/copy | 保留 | 4 卡 DiT 32.44→31.59s，bitwise 一致 |
| A5 tile64 BSA pair-split | 算子拆分 | 保留 | 4 卡 DiT 31.59→29.79s；质量 SSIM vs A4≈0.784 |
| A6 fused layout (tile64/tile128) | Triton kernel | 保留 | 4 卡 DiT 29.79→29.38s，bitwise 一致；最终生产固定分块 |
| V5 fused layout | 实验 | 清理 | 非 bitwise（pool 归约顺序差异），最终生产关闭并删除 |
| pool3 / gather3 / gather layout / untile_only | 实验 | 清理 | 慢或非精确；最终固定 `POOL3=0` + `transpose_pad_pool` |
| gate untile v2/v3 / pair gate untile / prefix BSA | 实验 | 清理 | 慢/未采用；代码删除 |
| QKV split norm | 算子 tactic | 保留 | 已验证 bitwise 一致 |
| MXFP8 fused FFN + shared activation quant | 量化算子调度 | 极速档保留 | BF16 自动关闭；MXFP8 自动启用；需质量验收 |
| BSA MXFP8 / BSA pair parallel | 实验 | 清理 | CANN 限制/超时/无效 |
| QTrim（tile128 KV256） | 自定义算子 | 保留生产 Omni | 自定义 `.so`，需 A5/CANN 匹配 |
| head-chunk overlap / uneven heads | 调度 | 保留 | 自动 plan；V1 8 卡 head-chunk `3,4` |
| defer gate / 3D residual | 调度/融合 | 保留 | Omni 自动启用 |
| VAE resident | 内存/offload | 保留 | 默认常开 |
| VAE stack_tiling | 有损优化 | 仅 `H3_LOSSY_OPT=1` | 非 bitwise，SSIM≈0.9854 |
| Audio VAE decode BF16 | 有损优化 | 仅 `H3_LOSSY_OPT=1` | 仅 dec_in_proj/decoder，encode 保持 FP32 |
| LightVAE | 模型替换 | 极速档可选 | 非 bit-exact |
| M-split | 调度 | 清理 | NaN/竞态，未解决 |
| full MXFP8 / TeaCache / NPUSHMEM A2A / DLO resident | 实验 | 清理/不采用 | 质量/失败/显存/收益不足 |
