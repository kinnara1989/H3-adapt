# Constraints and decisions

- 平台固定 A5；模型/请求合同固定（V1 4 steps/tile64/sparsity0.9；Omni 8 steps/tile128/sparsity0.9/P2 multi-region/ref_keep0.1）。
- 默认配置必须保持 BF16 + official VAE；有损优化必须显式 `H3_LOSSY_OPT=1`，且不能在默认路径启用。
- 原生 vllm-omni 参数优先：MXFP8 用 `--diffusion-quantization-config`，LightVAE 用 `--additional-config`；不再保留重复环境变量。
- 需要 4/8 卡均可运行；8 卡需要 host memlock 解除。
- 内部归档保留失败/被否决实验与原始路径；外部 deliver 只保留部署最小集。
- 清理原则：实测更慢/失败/精度下降大 → 清理；已验证无损 → 默认保留并去 env；有损优化 → 统一开关。
