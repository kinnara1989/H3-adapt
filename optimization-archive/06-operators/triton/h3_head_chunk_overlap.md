# h3_head_chunk_overlap (Triton + 调度)

- 源码：`06-operators/triton/source/h3_head_chunk_overlap.py`
- 功能：Ulysses head chunk 通信调度 + uneven head 自动分配；`_deferred_gate_residual_kernel` 用于 deferred gate residual
- 自动 plan：head chunk 固定均分 2 块（4 卡 local14→[7,7]；8 卡 local7→[3,4]）；uneven 按 `h_total/world` 均衡
- 清理：VQ prefetch、ragged copy/fused QK、fast copy/rev、head chunk 环境变量已移除；文件仍含未使用的 `_ragged_*` kernel 定义，后续可清理
- 精度：见 `04-latest` 回归；8 卡 T2VA head-chunk 配置与无 head-chunk MD5 一致

## Measured impact
- 8 卡 T2VA 15s：head-chunk `3,4` 配置 X 13.412s / DiT 11.547s，相对关闭 head-chunk 显存从 26060→15320MB，输出 MD5 相同。
- 4 卡/8 卡自动 plan 与 uneven 结果见 `03-experiments/EXP-20261223-01-*`、`04-latest/performance-summary.md`。
