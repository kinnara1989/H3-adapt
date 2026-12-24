# QTrim operator

- 类型：自定义 AscendC/CANN 算子 + host wrapper（预编译 `.so`）
- 状态：生产（Omni tile128，满足条件自动启用）
- 入口：`vllm_omni/diffusion/attention/h3_qtrim.py::qtrim`
- 二进制：`queue.so`（host wrapper，`OpCommand::RunOpApiV2("H3QTrim")`）、`trim.so`（AscendC kernel）
- 源码：`qtrim_queue.cpp`、`trim.asc`、`build_qtrim.py`、`build_queue.sh`、`source/bsa_op_dev_kernel/`
- 安装路径：`/vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/{queue.so,trim.so}`；`h3_qtrim.py` 通过相对模块路径 `lib/queue.so` 加载
- 环境：A5（Ascend950DT），CANN/torch_npu 版本须匹配；不同 SOC/CANN 需重编
- 性能：QTrim kv=256 为调度选择；实际端到端结果见 `04-latest/performance/` 与实验记录
- 精度：生产路径通过回归；历史微基准与不同 kv/order 实验见原始 bench/记录
- 风险/回退：`.so` 缺失或不匹配时不可用；生产代码需保证条件不满足时回退原 attention 路径
- 校验和：`SHA256SUMS.txt`

## Validation / microbench summary

- QTrim 微基准（历史记录，见 `validation/qtrim*.log` 与 `validation/bench_qtrim*.py`）：
  - `kv=256` 约 32.87ms（最优）；`kv=128` 43.76ms；`kv=384` 触发 UB overflow
  - order 变体：`snake` 31.93ms，`seq` 34.71ms，`greedy` 34.30ms，`sorted_rr` 34.82ms
- 生产默认未改 kernel cfg；具体日志和脚本已归档在 `validation/`。
- 集成到 Omni tile128 注意力分发；V1 tile64 不使用 QTrim。
