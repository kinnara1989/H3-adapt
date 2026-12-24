# BSA pair-split (Triton + MindIE-SD BSA)

- 源码：`06-operators/triton/source/bsa_pair.py`
- Kernel：`_pair_masks_kernel`（shared/exclusive/empty mask）、`_pair_combine_kernel`（LSE logaddexp 合并）
- 外部调用：`torch.ops.mindiesd.block_sparse_attention`
- 约束：block_size=64（生产 V1 tile64）；返回前向输出；fused masks 默认启用；inner_precise 固定为 4
- 精度：A5 vs A4 有质量差异（SSIM≈0.784），需验收；输出三次 md5 一致
- 清理：BSA MXFP8、parallel stream、pair128 等分支已删除
- 历史：pair-reorder 无效且慢，未采用

## Microbench / measured impact
- 单卡等价 BSA 调用：62.4→52.4 ms（约 1.19×），max_abs 2.4e-4 / mean 1.4e-5 / cos 0.999995
- 4 卡 A5 DiT：31.5948→29.7932s（-5.70%）；3 次 MD5 `aa65be6f...`
- 注意：端到端收益受 mask 构造/两次调度/LSE combine/overlap 影响；tile128 版本变慢且已清理。
