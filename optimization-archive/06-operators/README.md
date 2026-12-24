# Operators archive

## 算子清单
| 算子/模块 | 类型 | 状态 | 入口 |
| --- | --- | --- | --- |
| QTrim `H3QTrim` | AscendC/CANN 预编译二进制 | 生产 Omni | `h3_qtrim.py` + `lib/queue.so`/`lib/trim.so` |
| fused layout | Triton kernel | 生产 | `h3_fused_layout.py` |
| BSA pair | Triton + MindIE-SD BSA | 生产 V1 tile64 | `bsa_pair.py` |
| head-chunk deferred residual | Triton kernel / 调度 | 生产 | `h3_head_chunk_overlap.py` |
| fused QK norm+RoPE | 已有算子 + env 清理 | 生产 | `fused_qk_norm_rope.py`/`h3_fused_qk_norm_rope.py` |
| MXFP8 FFN/shared quant | NPU 算子调用 | 仅 MXFP8 | `minimax_h3_blocks.py` |
| MindIE-SD BSA | 外部库算子 | 生产 | `torch.ops.mindiesd.block_sparse_attention` |

- QTrim 详情：`06-operators/qtrim/README.md`
- Triton 文档：`06-operators/triton/*.md`
- 清单元数据：`06-operators/op-manifest.yaml`
- 源码副本：`06-operators/triton/source/` 与 `05-code/`
