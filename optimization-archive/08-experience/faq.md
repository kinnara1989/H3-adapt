# FAQ

**Q: 为什么 8 卡报 aclrtMallocHostWithCfg / OutOfMemory？**
A：不是普通 RAM OOM；是容器 locked/pinned memory 限制（`ulimit -l=64MB`）导致 DLO `pin_memory` 失败。设置 `--ulimit memlock=-1:-1` 或 `ulimit -l unlimited`。

**Q: default 与 fastest 区别？**
A：default=BF16+官方 VAE，`H3_LOSSY_OPT` 关闭；fastest=MXFP8+LightVAE，`H3_LOSSY_OPT=1`。

**Q: 哪些是有损优化？**
A：LightVAE（非 bit-exact）、VAE stack_tiling（SSIM≈0.9854）、audio decode BF16。`H3_LOSSY_OPT=1` 控制后两者；LightVAE 由原生 `--additional-config` 控制。

**Q: 为什么 `encode_prompt_s=0`？**
A：warmup 后 prompt cache 命中；缓存默认启用。

**Q: 为什么 V1 与 Omni 的 tile/step/sparsity 不同？**
A：V1 4 steps/tile64/sparsity0.9；Omni 8 steps/tile128/sparsity0.9/P2 multi-region/ref_keep0.1。

**Q: 旧 `FASTH3_*` 开关还能用吗？**
A：清理后运行时不再读取，除统一 `H3_LOSSY_OPT` 外都改用原生参数/自动路径。历史归档保留旧实验说明。
