# CASE-10：8 卡 DLO host pinned memory OOM 根因

## 1. 现象
8 卡 `default_v1` 启动初始化（尚未进入推理）失败，rank1/rank3 报错：
```text
torch.OutOfMemoryError: allocate_host_memory_slowpath
torch_npu/csrc/core/npu/CachingHostAllocator.cpp:252
aclrtMallocHostWithCfg, error code 207001
rtsMallocHost execution failed, reason=driver error: out of memory
```
堆栈：
```text
distributed_layerwise_backend.py: _shard_and_pin -> torch.zeros(..., pin_memory=True)
/distributed_layerwise_backend.py: _pack_chunk_shards -> pack_local_shard -> tensor.pin_memory()
```

```mermaid
flowchart TD
  A[8卡启动失败 aclrtMallocHostWithCfg 207001] --> B[检查 RAM/cgroup/shm]
  B -->|充足| C[检查容器 ulimit -l]
  C -->|64MB| D[假设 pinned/locked memory 限制]
  D --> E[ulimit -l unlimited 重跑]
  E --> F[8卡 24/24 通过]
  E -->|失败| G[尝试 pin_memory=false 诊断]
```

## 2. 证据：不是普通 OOM
- 宿主机/容器 `free -h`：可用约 **1.4 TiB**；cgroup memory 无限制；`/dev/shm` 600GB 空闲。
- 容器 `ulimit -l`：**65536 KB（64MB）**，hard limit 也是 64MB。
- 失败点集中在 DLO 的 `pin_memory` 分配（host locked/pinned memory），不是 HBM 或普通 pageable RAM。

## 3. 假设与验证顺序
1. 假设：容器 memlock 限制过小，8 ranks 同时 DLO pin memory 触发部分 rank 失败。
2. 验证：在容器内 root 执行：
```bash
ulimit -Hl unlimited
ulimit -l unlimited
```
3. 重跑 8 卡矩阵：`default/fastest × V1/Omni × 4 场景 × 5/10/15s`，**24/24 全部 HTTP 200**。
4. 工程化：容器创建加：
```bash
docker run ... --ulimit memlock=-1:-1 ...
```
（已写入 `deliver/README.md`）

## 4. 结果
- 8 卡极速 T2VA 15s：X-Inference 13.521s / DiT 11.635s；默认 T2VA 15s：E2E 22.184s。
- 完整 4/8 卡结果与媒体校验见 `04-latest/performance-summary.md`、`07-benchmarks/`。
- 经验：遇到 NPU `aclrtMallocHostWithCfg 207001` 先检查 `ulimit -l` 与容器 memlock，不要误判为 RAM OOM。
