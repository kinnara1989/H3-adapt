# Glossary and metric definitions

| 术语/指标 | 定义 |
| --- | --- |
| V1 | `FastH3-VSA-Fused/FL2VA`，4 steps，tile64，sparsity 0.9，支持 T2VA/FL2VA |
| Omni | `FastH3-Omni-8-Step-Fused/Ref2VA`，8 steps，tile128，sparsity 0.9，仅 Ref2VA |
| default | BF16 + official VAE + `H3_LOSSY_OPT=0` |
| fastest | MXFP8 transformer + LightVAE + `H3_LOSSY_OPT=1` |
| `H3_LOSSY_OPT` | 显式有损开关：VAE stack_tiling + audio decode BF16；默认 0 |
| QTrim | 自定义 AscendC/CANN 算子（`queue.so` + `trim.so`），tile128 单 batch attention KV256 调度 |
| BSA pair | tile64 下将相邻 query block 的 shared/exclusive mask 拆成两次 BSA 调用并用 Triton LSE 合并 |
| head-chunk/uneven | Ulysses 注意力按 head 分块通信/计算重叠；Omni 通过 uneven/hco 调度使用 |
| deferred gate/3D residual | 延迟 gate residual 计算，减少中间张量/同步 |
| P2 multi-region | Omni Ref2VA 参考图/视频多区域独立 tiling（`P2_TILE_SHAPE=auto`） |
| `step_s` | `diffuse_s / steps` |
| `diffuse_s` | `x-stage-durations["MiniMaxH3Pipeline.diffuse"]` |
| `encode_prompt_s` | `x-stage-durations["MiniMaxH3Pipeline.encode_prompt"]` |
| `visual_cond_s` | `x-stage-durations["MiniMaxH3Pipeline._encode_local_media"]` |
| `video_decode_s` | 独立 video VAE decode 阶段；preencode/streaming 路径 header 无此字段时记 `N/A` |
| `audio_other_s` | `e2e_s` 扣除其它阶段后的剩余开销（audio decode/封装/队列等） |
| `e2e_s` | 响应头 `x-inference-time-s` |
| bitwise | 输出与对照逐 bit/MD5 一致 |
| 有损 | 输出不保证 bitwise，需显式开关/验收（LightVAE、stack_tiling、audio BF16 等） |
