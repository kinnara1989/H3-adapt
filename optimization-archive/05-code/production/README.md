# Production code archive

- `patches/0001_h3_prod.patch`：从 vllm-omni base commit `06a28821a7f72bdb436c3df656b10f67fded0846` 到当前生产源码的完整 patch（文本，不含 QTrim .so）。
- `changed-files/`：最终改动/新增的 23 个 vllm_omni 文件（与 patch 对应）。
- `scripts/`：清理后的启动/请求/测试脚本（launch_omni_optimized.sh、run_v1_profiled.sh、4/8卡矩阵脚本等）。
- `tools/`：权重预融合/转换工具（prepare_fasth3_vsa.py、prepare_fasth3_omni_8step.py、convert_fasth3_8step_v2.py）。
- 完整校验和见 `../manifest.sha256`；算子二进制见 `06-operators/qtrim/`。
