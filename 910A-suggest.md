1. 已知性能事实
现有 Fast-H3 实验显示，DiT 的主要热点是：

BlockSparseAttention：BSA；
BF16 MatMulV3：QKV、Attention 输出、FFN 投影等；
QKV 到 USP 的布局转换和 peer-pull；
BSA 内 GM→L1、L1→L0 搬运及等待事件。
V1 参考账本中，BSA 约 9.091 s，MatMulV3 约 8.081 s，均来自同一历史 DiT profile 窗口；这些是设备任务累计时长，不是可以相加的端到端时长。

2. 910A 的首要工作：建立硬件基线
在开始改 kernel 前记录：

npu-smi info
python3 -c 'import torch; print(torch.npu.get_device_name())'
grep -R "SUPPORT_COMPUTE_UNIT\|ASCEND_SOC_UNITS\|opFile.value" -n op_host CMakeLists.txt build.sh
需要确认：

项目	需要确认的事实
SOC 名称	设备返回的真实 soc_version，不能用 910B/A3 名称代替
CANN	版本、AscendC API、custom op ABI
架构路径	arch22 或仓内对应的 910A 路由
BSA 包	是否有 910A 专用 kernel；不能复用 ascend910_93 或 ascend910b 包
dtype	BF16 输入、累加精度、BSA inner_precise 支持情况
layout	BNSD/BNHD、K/V layout、NZ/FRACTAL_NZ 支持情况
通信	USP、HCCL、对称内存 peer-pull 的可用性
只有完成目标设备编译、安装和精度测试后，才能把优化称为 910A 已支持。

3. P0：BSA K/V 搬运与流水
3.1 推荐方向
优先测试：

BF16 K/V 64-token block 预排；
PV 分块保持 256，避免一次扩大 L1 常驻导致退化；
当前块计算时提前搬运下一块 V；
将预排成本计入 BSA 总耗时；
分开测 QK 和 PV 的搬运等待。
推荐数据流：

真实 block map
  ↓
K/V 地址预解码
  ↓
GM → L1（当前块） ─────→ L1 → L0 → MMA
          └────────────→ GM → L1（下一块）
  ↓
QK MMA → online softmax → PV MMA → 写回
3.2 910A 特别注意
不要直接复制 910B/A3 的 DataCopyParams stride；重新检查 32B 对齐、NZ stride 和尾块边界。
预排后的 K/V 只给 BSA 使用；块池化、门控和压缩上下文仍使用原始布局，避免输出改变。
不要默认 MTE2→MTE1、MTE1→M 事件可以删除；需要用设备 profile 证明等待确实位于关键路径。
如果 910A 的 L1/L0 容量或 Cube tile 约束不同，优先调整 tile shape 和 ping-pong，而不是套用 910B 参数。
3.3 验证门
单算子 A/B/A（预排计入）
→ 输出 tensor 逐字节一致
→ 8-rank profile
→ 三次热请求 E2E/DiT
→ MP4 cmp
4. P0：BF16 投影矩阵乘布局
逐项测试：

QKV projection；
attention output projection；
gate/up projection；
MLP down projection。
建议先做静态 shape 分类，再选择 FRACTAL_NZ 或设备实际更优的 Cube layout。不要把五种投影一次性替换，否则无法判断收益归属。

必须确认：

权重转换只发生在加载阶段；
运行时加载的是 910A 专用包；
实际命中目标 MatMul kernel；
输入输出 shape、stride、dtype 与 910A tiling 相符；
BF16 结果逐字节一致。
5. P1：QKV、USP 与 BSA 布局融合
目标是减少以下链路中的重复读写：

QKV projection
→ split/view
→ transpose / gather / contiguous
→ USP peer-pull
→ BSA consumer layout
候选：

投影直接产出 USP 所需 packed layout；
_pull 直接生成 BSA 消费布局；
合并 GatherV3 + Transpose + TensorMove；
减少 sentinel/padding 行；
复用 Q/K/V 的共同索引转换。
910A 上先测单独布局 kernel，因为通信和 BSA 的设备实现可能与 A3/A2 不同。

6. P1：通信和计算掩盖
不要使用 HCCL 或 AICPU 累计活动时间直接估算收益。应该记录：

通信完成事件
→ 首个依赖 MatMul/BSA 启动
→ 该层计算完成
→ 层尾
重点优化：

下一层权重 all-gather 提前；
权重到达后直接进入对应 MatMul；
peer-pull 输出直接接 BSA；
只消除确实阻塞消费者的 barrier；
按 rank 检查最慢路径，而不是把 rank 时间相加。
7. P2：稀疏 metadata 和 host 下发
可研究：

缓存 prefix/video block metadata；
让 block map 直接生成 BSA 所需索引；
复用相邻降噪步的固定索引结构；
固定 shape 下使用 ACLGraph；
缓存 tiling、shape/dtype 检查和 graph replay。
这类优化必须先确认 host gap 或 metadata 算子已经进入关键路径。它们不会替代 BSA 和 MatMul 设备侧优化。

8. 910A 不建议直接采用的方案
方案	原因
直接安装 A2/A3 预编译 BSA 包	SOC 路由不同，可能不命中或行为不受支持
直接复制 910B 的低层 DataCopy 代码	stride、padding、尾块和 API 语义需重新确认
g=2 查询行合并	已有结果出现 ULP 级差异，不满足逐字节门禁
只减少 AICPU all-gather 累计时间	大量活动可能已被计算掩盖
将池化归约直接并入 BSA 快路径	既有候选曾导致视频输出不一致
只改 Python 表达式	必须证明底层 kernel 和执行图发生变化
9. 推荐执行顺序
910A 环境、SOC、CANN 和 BSA 路由审查；
910A 原始 V1/V2 DiT profile；
真实 mask 和 BSA QK/PV 等待测量；
K/V 预排 + V 一块预取 A/B/A；
最大 BF16 投影布局 A/B/A；
QKV→USP→BSA 布局融合；
通信完成到消费者启动的关键路径追踪；
