# Baseline environment

来源：`H3-case/bench_20261215/results.md`（2026-12-15）及后续实验记录。

| 项目 | 值 |
| --- | --- |
| 平台 | A5（`npu-smi` 显示 `Ascend950DT`） |
| 设备 | 早期基线 4 卡（NPU 4–7）；后续扩展到 8 卡（NPU 0–7） |
| vLLM / vLLM-Omni | 0.34.0 / 0.34.0+npu（基线 commit `06a28821a7f72bdb436c3df656b10f67fded0846`） |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| mindiesd | 3.3.0 |
| CANN / 驱动 | 9.3.0 / 25.6.rc3.1 |
| 镜像 | `quay.io/ascend/vllm-omni:v0.34.0-a5`（digest `sha256:4081d9b59ef1da0315f97ea0de04cd90ee377f13299f68c602c92bb1eeb66ebd`） |
| 服务接口 | `POST /v1/videos/sync`，性能指标在响应头 `X-Inference-Time-S` / `X-Stage-Durations` / `X-Peak-Memory-MB` |

## 关键运行环境变量（当前生产）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7   # 4 卡；8 卡为 0..7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_NPU_SOCKET_PORT_RANGE=22000-22999
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=7200
export FASTVIDEO_BSA_BLOCK_SIZE=64
```

> 8 卡运行需要容器具备足够 host locked/pinned memory；当前容器默认 `ulimit -l=64MB` 时 DLO `pin_memory` 会失败，需 `--ulimit memlock=-1:-1` 或 root 下 `ulimit -l unlimited`。
