# BSA pair-split (Triton + MindIE-SD BSA)

- 源码：`06-operators/triton/source/bsa_pair.py`
- Kernel：`_pair_masks_kernel`（shared/exclusive/empty mask）、`_pair_combine_kernel`（LSE logaddexp 合并）
- 外部调用：`torch.ops.mindiesd.block_sparse_attention`
- 约束：block_size=64（生产 V1 tile64）；返回前向输出；fused masks 默认启用；inner_precise 固定为 4
- 精度：A5 vs A4 有质量差异（SSIM≈0.784），需验收；输出三次 md5 一致
- 清理：BSA MXFP8、parallel stream、pair128 等分支已删除
- 历史：pair-reorder 无效且慢，未采用
