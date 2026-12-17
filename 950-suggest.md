1. A5 的优化原则
A5 优化不应只是把 910A/910B kernel 重新编译。需要分别审查：

ascend950 / Ascend950 Host 路由；
arch35 / __NPU_ARCH__ == 3510 kernel 分支；
Vector SIMD Reg 与 SIMT 的选择；
Cube C310 通路和 CV 流水；
A5 的低比特能力是否真的需要，当前任务仍禁止量化；
目标设备上的 tiling key、workspace、opFile 路由和 binary cache。
2. A5 首先建立真实基线
开始前检查：

npu-smi info
rg -n "ascend950|Ascend950|3510|SUPPORT_COMPUTE_UNIT|ASCEND_SOC_UNITS|opFile.value" \
   op_host op_kernel CMakeLists.txt build.sh
必须形成 A5 专属事实表：

项目	A5 需要确认
SOC	实际 Ascend950 型号和 soc_version
Host	A5 AddConfig、opFile、compute-unit 路由
Kernel	arch35/3510 分支是否存在
BSA	是否已有 A5 专用实现，是否支持 BF16、mask、block 64
Cube	C310 MatMul/BMM API、tile shape、同步和累加语义
Vector	SIMD Reg 或 SIMT 更适合 QKV/layout/softmax 后处理
Build	tiling key、workspace、binary cache、安装路径
Accuracy	输出逐字节或明确的数值门限
不能因为 A5 编译成功就声明 Fast-H3 BSA 已适配。必须确认实际运行命中 A5 kernel。

3. P0：利用 A5 的 Cube C310 流水重做 BSA
BSA 是最高优先级。A5 方向应从流水结构重新设计，而不是直接搬 arch22 的事件代码。

目标流水：

block map / index
       ↓
K GM → L1 ─→ K L1 → L0 ─→ QK Cube C310
       └───────────────→ 下一块 K
QK result → online softmax / Vector
V GM → L1 ─→ V L1 → L0 ─→ PV Cube C310
       └───────────────→ 下一块 V
PV result → accumulate → output
具体建议：

为 QK、PV 分别建立 A5 tiling 候选；
重新计算 L1、L0A、L0B、L0C 容量预算；
让 MTE、Cube、Vector 形成真正的 CV 流水；
用 A5 同步原语替代直接复制 910A/arch22 HardEvent 假设；
评估 K/V 预排是否可以在 A5 上由更宽的搬运路径一次完成；
把预排和 metadata 解码成本纳入总时间。
A5 关键验证
K、V 预排后的 BSA 输出与参考逐字节一致；
QK、softmax、PV 的累加顺序保持不变；
tail block、prefix block、稀疏 mask 和非 64 对齐 shape 全部覆盖；
设备 profile 显示搬运和 Cube 确实重叠，而不是只减少了 host 时间。
4. P0：A5 Cube 友好的 BF16 投影
V1 历史中 MatMulV3 与 BSA 同量级，A5 应优先重新选择投影 tiling：

QKV projection；
attention output projection；
gate/up projection；
MLP down projection。
推荐流程：

真实 shape 分类
→ A5 C310 tiling 候选
→ standalone BF16 benchmark
→ 真实层 profile
→ 端到端三次热请求
当前不做量化。A5 的低比特能力可留作后续项目，但不能将低比特通路混入本次 BF16 无损结论。

5. P0：A5 Vector SIMD Reg/SIMT 选择
适合重点评估的 VV 工作：

Q/K norm；
RoPE；
tile gather、transpose、sentinel/padding；
online softmax 的 Vector 部分；
gate × compressed + sparse output；
FFN 的 SwiGLU 和 indexed gate。
选择方法：

连续、规则、向量宽度稳定的 elementwise/reduction，优先评估 SIMD Reg；
分支多、索引不规则、稀疏 metadata 驱动的路径，评估 SIMT；
不要只看编译时间，必须比较 device duration、访存和寄存器压力；
以 A5 专用 kernel 与框架真实调用对比，不能用模拟器结果代替。
6. P1：QKV 到 USP/BSA 的 A5 布局融合
目标：减少如下中间张量和 GM 往返：

QKV Cube
→ split
→ Q/K norm + RoPE
→ BNSD/BNHD 转换
→ USP peer-pull
→ BSA packed layout
可行候选：

QKV producer 直接写 A5 USP packed layout；
Norm/RoPE 输出直接满足 BSA 输入布局；
peer-pull 直接写 BSA 消费布局；
将 GatherV3 + Transpose + TensorMove 合并为 A5 专用单读写 kernel；
将 sentinel/padding 处理放进最终写出，而不是先生成完整中间张量。
A5 上应优先用单独的 layout kernel benchmark 验证，不要先改完整 DiT 图。确认单 kernel 有收益后再接入真实层。

7. P1：通信与计算掩盖
V2 参考 profile 中通信活动约 4.61–5.37 s/rank，其中约 45%–54% 与计算重叠。这个比例只能作为方法参考，不能直接作为 A5 数字。

A5 应重新测：

all-gather / peer-pull complete
→ first dependent QKV/MatMul/BSA starts
→ current layer ends
优化方向：

A5 专用通信 stream 与 Cube/Vector stream 的事件连接；
下一层权重提前 all-gather；
分块权重到达后直接喂给 C310 MatMul；
peer-pull 直接产出 BSA layout；
只消除真实消费者等待的 barrier。
不要将 AICPU 控制 kernel 的累计活动时间当作通信阻塞时间。

8. P1：A5 编译和图下发
A5 适合评估固定 shape 下的编译与图复用：

ACLGraph capture/replay；
每层固定 shape 的 graph pool；
A5 tiling cache；
kernel binary cache；
减少 host 侧 shape/dtype 检查和重复 launch；
将 metadata 准备与下一层计算重叠。
前提是 host trace 中存在显著 gap。ACLGraph 只能降低下发开销，不能替代 BSA/Cube kernel 优化。

9. P2：稀疏 metadata 和 Vector 后处理
可研究：

固定 prefix block metadata 缓存；
block map 直接生成 A5 BSA index；
TopK + ScatterElements 输出布局适配 BSA；
相邻降噪步复用不变 index；
online softmax 与后续必要的缩放合并；
gate/untile 的纯 Vector kernel 融合。
需要保留：

block 选择集合；
VSA 稀疏率；
online softmax 数值语义；
输出顺序和归约顺序。
10. A5 迁移风险
风险	处置
Host 注册成功但运行回退旧 kernel	用 kernel sentinel、路径检查和 profile kernel 名称确认
arch22 事件语义直接套到 arch35	按 A5 CV 流水和同步原语重新设计
910A/910B 的 DataCopy 代码直接复制	重新审查 A5 搬运 API、stride、padding 和尾块
Cube C310 编译通过但 tiling 不优	先做 standalone shape sweep，再接真实模型
SIMD Reg 造成寄存器压力或 spill	对比 SIMD Reg/SIMT 的 device trace 和资源占用
低比特通路改变精度	本项目固定 BF16，低比特另立实验
只看单 rank 或单算子	最终必须 8-rank、真实 mask、端到端三次热请求
11. 推荐执行顺序
执行 A5/Ascend950 静态迁移扫描；
补齐 Host AddConfig、compute-unit 和 opFile 路由；
建立 A5 原始 Fast-H3 profile；
单独 benchmark BSA QK/PV、K/V 搬运和 C310 MatMul；
选择 BSA 的 A5 tiling 与 CV 流水；
选择最大投影的 C310 BF16 tiling；
测 SIMD Reg/SIMT 的 layout、RoPE、softmax 后处理；
接入 QKV→USP→BSA 布局融合；
追踪通信完成到消费者启动的关键路径；
最后评估 ACLGraph 和 graph pool。
12. 验收标准
每个 A5 候选都要保留：

A/B/A 单算子计时，预排和布局转换计入；
A5 目标 kernel 的构建和安装日志；
实际加载包路径和 SOC 路由；
输出逐字节或明确数值门限结果；
8-rank profile；
三次热请求的 E2E 与 DiT；
MP4、音频和关键 tensor 的一致性证据。
没有目标设备构建、运行和精度证据时，只能称为“设计建议”或“静态迁移审查”，不能称为 A5 性能结果。
