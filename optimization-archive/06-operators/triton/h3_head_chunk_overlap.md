# h3_head_chunk_overlap (Triton + 调度)

- 源码：`06-operators/triton/source/h3_head_chunk_overlap.py`
- 功能：Ulysses head chunk 通信调度 + uneven head 自动分配；`_deferred_gate_residual_kernel` 用于 deferred gate residual
- 自动 plan：head chunk 固定均分 2 块（4 卡 local14→[7,7]；8 卡 local7→[3,4]）；uneven 按 `h_total/world` 均衡
- 清理：VQ prefetch、ragged copy/fused QK、fast copy/rev、head chunk 环境变量已移除；文件仍含未使用的 `_ragged_*` kernel 定义，后续可清理
- 精度：见 `04-latest` 回归；8 卡 T2VA head-chunk 配置与无 head-chunk MD5 一致
