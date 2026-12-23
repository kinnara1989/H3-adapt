# QTrim Operator (queue.so + trim.so)

Files:
- `queue.so`: host wrapper that enqueues `H3QTrim` through `OpCommand::RunOpApiV2`.
- `trim.so`: precompiled AscendC/CANN kernel for `H3QTrim`.
- `source/qtrim_queue.cpp`: host wrapper source.
- `source/trim.asc`: generated AscendC kernel source.
- `source/build_qtrim.py`, `source/build_queue.sh`, `source/build_qtrim_transposed.py`: build scripts.
- `source/bsa_op_dev_kernel/`: AscendC kernel baseline used by `build_qtrim.py`.

Install for target image (absolute vllm-omni path is fixed):
```bash
mkdir -p /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib
cp /path/to/deliver/operators/qtrim/queue.so \
   /path/to/deliver/operators/qtrim/trim.so \
   /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/
chmod +x /vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/lib/*.so
```

`h3_qtrim.py` loads `lib/queue.so` relative to its own module path.

Rebuild if the target Ascend/CANN environment differs from the validated Ascend950DT environment:
1. Put `source/bsa_op_dev_kernel` under the path expected by `build_qtrim.py` (the script resolves `parents[2]/bsa_op_dev/cann_src/block_sparse_attention/op_kernel`).  With the deliver layout, copy the build scripts to a working dir and adjust that `src` path, or recreate the original relative tree.
2. In the container with `source /usr/local/Ascend/ascend-toolkit/set_env.sh`:
```bash
python3 build_qtrim.py qtrim_live
g++ -O2 -fPIC -std=c++17 -shared qtrim_queue.cpp -o qtrim_live/queue.so \
  -I"$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/torch/include" \
  -I"$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/torch/include/torch/csrc/api/include" \
  -I"$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/torch_npu/include" \
  -I"$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/torch_npu/include/third_party/acl/inc" \
  -I"$ASCEND_HOME_PATH/include" \
  -Lqtrim_live -Wl,-rpath,'$ORIGIN' -l:trim.so \
  -L"$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/torch_npu/lib" -ltorch_npu
```
3. Copy the rebuilt `qtrim_live/queue.so` and `qtrim_live/trim.so` to the target `ops/lib/`.

*The prebuilt `.so` files are architecture/CANN-dependent; do not reuse across different SOC/CANN versions.*
