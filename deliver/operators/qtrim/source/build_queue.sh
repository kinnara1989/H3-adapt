#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 build_qtrim.py qtrim_live >qtrim_live_build.log 2>&1
site=$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
g++ -O2 -fPIC -std=c++17 -shared qtrim_queue.cpp -o qtrim_live/queue.so \
  -I"$site/torch/include" -I"$site/torch/include/torch/csrc/api/include" \
  -I"$site/torch_npu/include" -I"$site/torch_npu/include/third_party/acl/inc" \
  -I"$ASCEND_HOME_PATH/include" \
  -Lqtrim_live -Wl,-rpath,'$ORIGIN' -l:trim.so -L"$site/torch_npu/lib" -ltorch_npu
