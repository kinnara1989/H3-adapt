# Lessons learned

1. **性能优化先看数据**：Omni 初始基线主要耗时在 BSA + MatMulV3，单纯 Python 调度/复制层收益有限；需要先做 profiling 与算子瓶颈拆解。
2. **区分无损与有损**：默认路径必须保持精度；LightVAE、VAE stack_tiling、audio BF16 等有损项必须显式开关（`H3_LOSSY_OPT` 或原生 `--additional-config`）。
3. **原生参数优先**：vllm-omni 原生支持的参数（quant config、additional-config、port、task、parallel 等）不再新增同功能自定义 env，避免配置分叉。
4. **清理策略明确**：实测更慢/失败/精度下降大 → 删除；bitwise 无损 → 默认保留并去 env；有损 → 统一开关，默认关闭。
5. **8 卡不是普通内存 OOM**：容器 `ulimit -l=64MB` 会导致 DLO `pin_memory` 的 `aclrtMallocHostWithCfg error 207001`；容器启动加 `--ulimit memlock=-1:-1`。
6. **失败实验同样有价值**：M-split（NaN/竞态）、V5（非 bitwise）、pool3/gather3/untile（慢/不精确）、V3 MXFP8 BSA 限制、NPUSHMEM workspace 失败等结论都节省了后续时间。
7. **warmup/缓存影响显著**：prompt/media/visual 缓存在 warmup 后会使 `encode_prompt_s=0`、媒体编码大幅下降；性能表需注明 warmup 与统计口径。
8. **回归矩阵要固定**：same cards/models/tasks/durations/seeds/configs，保留原始 headers 与输出媒体校验，避免只比较单一指标。
