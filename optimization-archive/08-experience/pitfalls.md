# Pitfalls

- **DLO + 8卡 host pinned memory**：不要误判为 HBM/RAM OOM；检查 `ulimit -l` 和 `aclrtMallocHostWithCfg`。
- **有损优化默认开启**：VAE stack_tiling/audio BF16/LightVAE 会改变输出；不要放进默认路径。
- **Audio VAE encoder 必须 FP32**：仅 `dec_in_proj` + `decoder` 可在有损开关下转 BF16；不要对整个 audio remote `to(bf16)`。
- **非 bitwise layout**：V5/untile_only 等改变归约顺序，可能改变 top-k 边界与输出 MD5；不能按 bitwise 优化宣称。
- **跨 stream 生命周期**：M-split/异步拷贝如果缺少正确 event/keepalive/同步会随机 NaN；不要用微基准通过代替端到端稳定验证。
- **env 默认值分散**：旧 `FASTH3_*` 变量存在默认值冲突；最终清理后只保留 `H3_LOSSY_OPT`，其余自动/原生 CLI。
- **benchmark 口径**：`e2e_s`（响应头 `x-inference-time-s`）与客户端 wall 不同；prompt/媒体缓存会改变阶段时间；必须固定 warmup/重复次数。
- **二进制兼容**：QTrim `.so` 依赖 A5/CANN/torch_npu 版本；不能跨 SOC 直接拷贝。
