# EXP-20261223-03: 8 卡 DLO host pinned memory OOM 根因

## 现象
8 卡 default_v1 启动初始化阶段 rank1/rank3 失败：
```text
torch.OutOfMemoryError: allocate_host_memory_slowpath
torch_npu ... CachingHostAllocator.cpp:252
aclrtMallocHostWithCfg, error code 207001
rtsMallocHost execution failed, reason=driver error: out of memory
```
堆栈位于 DLO `pin_memory()` 初始化（`pack_local_shard` / `_shard_and_pin`）。

## 分析证据
- 宿主机/容器可用内存约 1.4TB，cgroup memory 无限制，`/dev/shm` 600GB 空闲，非普通内存 OOM。
- 容器 `ulimit -l` = 65536 KB（hard 也是 64MB），即 locked/pinned memory 限制。
- 8 ranks 同时为 DLO 申请 pinned host memory 触发部分 rank 失败。

## 验证
- 在容器内 root 执行 `ulimit -Hl unlimited; ulimit -l unlimited` 后重跑 8 卡矩阵，24/24 全部通过。
- 对应 docker 启动参数：`--ulimit memlock=-1:-1`。

## 结论
根因是容器 memlock 限制，不是普通 RAM/HBM OOM；已写入部署指导。
