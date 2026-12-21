# 自定义算子：BSA（`block_sparse_attention`，block=64，A3）

> **这是必装项，不是可选项。**
> 镜像 `quay.io/ascend/vllm-omni:v0.34.0-a3` 里的 `mindiesd` **不带**可用的 BSA 核
> （`ops/vendors/customize_transformer` 只有 `op_impl/cpu`，无 `block_sparse_attention` kernel），
> 必须在容器内安装本目录的预编 vendor 包，否则 FastH3 的 VSA 注意力会失败或退化。

---

## 1. 为什么必须装

vLLM-Omni 侧 `FASTVIDEO_VSA` 后端在 `vsa_h3_tile_size=64`（代码默认）下调用
`torch.ops.mindiesd.block_sparse_attention`。该算子不在 CANN 算子库，也不在 mindiesd 默认发布包，
而是以 **mindiesd 自定义 vendor** 形式提供：

```text
${PYTHON_SITE}/mindiesd/ops/vendors/customize_transformer/
├── op_api/                                    # aclnn 接口 + libcust_opapi.so
├── op_proto/                                  # 图原型
└── op_impl/ai_core/tbe/kernel/ascend910_93/
    └── block_sparse_attention/*.o             # 6 个 kernel
```

不装会怎样：

| 现象 | 原因 |
|---|---|
| `aclnnBlockSparseAttentionV3 failed ... EZ0026: Parameter blockShape ... elem1=64 ... must be a multiple of 128` | **典型症状**：未装自定义 vendor，走的是原厂 host tiling（只放行 128） |
| 首个扩散步报 kernel / AICore 错误 | 自定义 vendor 缺失，host tiling 与 kernel 不匹配 |
| 服务能起、`/health` 200，但出图崩 | 算子名在 mindiesd 里能注册，kernel 只在执行期才查 |
| 结果/性能与归档不符 | 回退到非 VSA 路径 |

> **实测报错（2026-12-14，镜像 `v0.34.0-a3` 原始环境，block_shape=[64,64]）**：
> ```text
> [E...] call aclnnBlockSparseAttentionV3 failed, detail:[...]
> Invalid_Argument(EZ0026): Parameter blockShape of BlockSparseAttention has incorrect
> value elem1=64. Reason: elem1 of blockShape must be a multiple of 128.
> ```
> 这条报错来自**原厂 tiling 的 64 块校验**，正是 `mindiesd_bsa64_gather_fix.patch` 要放行的那一处。
> 也就是说：不装本包，FastH3 的 `vsa_h3_tile_size=64` 路径**根本跑不起来**（不是性能退化，是直接报错）。

> **注意**：`hasattr(torch.ops.mindiesd, 'block_sparse_attention')` 为 `True` **不代表已装好**。

## 2. 先判断装没装

```bash
PYTHON_SITE=$(python3 -c 'import mindiesd,os;print(os.path.dirname(mindiesd.__file__))')
ls "$PYTHON_SITE/ops/vendors/customize_transformer/op_impl/ai_core/tbe/kernel/ascend910_93/block_sparse_attention"/*.o 2>/dev/null | wc -l
```

- 输出 `6` → 已安装，可跳过第 3 节；
- 输出 `0` 或目录不存在 → **未安装**，继续第 3 节。

## 3. 安装（预编包，推荐）

```bash
# 以下命令在仓库根目录执行
# 1) 解压（内含 packages/vendors/bsa64head_transformer_transformer）
mkdir -p /tmp/bsa64head
tar xzf operators/prebuilt_A3_head64/bsa64head_64.tar.gz -C /tmp/bsa64head

# 2) 定位 mindiesd（用运行 vllm 的同一个解释器；/usr/bin/python3 通常没有 mindiesd）
PYTHON_SITE=$(python3 -c 'import mindiesd,os;print(os.path.dirname(mindiesd.__file__))')
test -n "$PYTHON_SITE" || { echo "请用 vllm 所在环境的 python3 执行本命令"; exit 1; }

# 3) 安装到 mindiesd 的第一个 vendor 槽（脚本自动备份原 vendor 为 .bak_bsa_e2e）
bash operators/prebuilt_A3_head64/install_custom_bsa_e2e.sh \
  /tmp/bsa64head/packages/vendors/bsa64head_transformer_transformer \
  "$PYTHON_SITE/ops/vendors/customize_transformer"

# 4) 启动服务前：不要指向 ASCEND_CUSTOM_OPP_PATH
unset ASCEND_CUSTOM_OPP_PATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

脚本做的三件事：`op_api/` + `op_proto/` + `op_impl/ai_core/` 覆盖到
`${PYTHON_SITE}/mindiesd/ops/vendors/customize_transformer/`；原 vendor 备份为
`customize_transformer.bak_bsa_e2e`；输出安装路径。

为什么必须装到 **mindiesd 的第一个 vendor 槽**：`mindiesd/env.py` 会把自带 vendors 前置到
`ASCEND_CUSTOM_OPP_PATH`，插件把 `aclnnBlockSparseAttentionV2` 绑定到第一个 vendor
（`aie_ascendc`），而它 NEED 系统 `libopapi` → host tiling 与 custom kernel 错配 → AICore crash。
放进第一个 vendor 槽，wrapper + tiling + kernel 才来自同一套包。

## 4. 装完校验

```bash
PYTHON_SITE=$(python3 -c 'import mindiesd,os;print(os.path.dirname(mindiesd.__file__))')

# a) kernel 数量
ls "$PYTHON_SITE/ops/vendors/customize_transformer/op_impl/ai_core/tbe/kernel/ascend910_93/block_sparse_attention"/*.o | wc -l
#   期望 6

# b) 真实短请求（推荐：唯一可靠的端到端校验）
#    起服务后跑一次 5 s t2va，能出 mp4 即说明 kernel 工作正常
curl -sS -m 900 -D /tmp/hdr.txt -X POST http://127.0.0.1:9499/v1/videos/sync \
  -F "model=$(curl -s http://127.0.0.1:9499/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')" \
  -F "prompt=a cat walking on grass" \
  -F width=1344 -F height=768 -F aspect_ratio=16:9 -F seconds=5 -F fps=24 \
  -F num_inference_steps=4 -F guidance_scale=1.0 -F flow_shift=12.0 -F seed=42 \
  -F 'extra_params={"task":"t2va","audio_flow_shift":3.0,"preencode_mp4":true}' \
  -o /tmp/bsa_check.mp4 -w "http=%{http_code} wall=%{time_total}\n"
grep -i 'x-stage-durations' /tmp/hdr.txt
```

日志侧佐证（两条都要出现）：

```text
FASTVIDEO_VSA H3 NPU routing (zero-pad BSA-64 index_select): ... kernel_blocks=<N>
Loaded H3 Lite video decoder: ... layers=12        # 若启用 LightVAE
```

> **不要用合成小形状自测**：实测 `S=1024, H=2` 会触发
> `aicore exception ... rtDeviceSynchronizeWithTimeout`（kernel 只覆盖生产的
> tile/head 组合）。合成调用失败**不代表**算子没装好，以真实请求为准。

## 5. 卸载（恢复原厂核）

```bash
bash operators/prebuilt_A3_head64/uninstall_custom_bsa_e2e.sh
```

## 6. 精度口径（重要）

本包是 **head64 变体**：把 BSA 核从 128 块降到 64 块（对齐 FastVideo 训练 tile=64 契约）+ head-major
调度。它与「原厂 128 query-major」**不逐位一致**，会改变选择集：

| 项 | 结论 |
|---|---|
| 与 128 baseline | 非等价，**需人工画质验收**（主体稳定性 / 场景切换 / 伪影） |
| 单算子（S=77440） | 89.10 ms → 77.35 ms（−13.2%） |
| 服务 diffuse | V1 −9.18%、V2 −10.57%（10 s 档实测） |

**但归档 V4 的性能与 md5 基线就是在本包下产出的**：按本文安装、`vsa_h3_tile_size=64`（代码默认）跑，
即可复现归档的 mp4 md5；换回 128 原厂核则结果与归档不同，不属同一口径。

若需与 128 baseline 逐位一致（放弃本包收益），改用同级的 `head128` 变体（`FASTVIDEO_BSA_BLOCK_SIZE`
对应 128 路径），该变体仅把调度改 head-major、输出逐位一致。

## 7. 从源码重建（跨 CANN / arch 时）

预编包仅适配 **CANN 9.3.0 / A3（ascend910_93）/ arch22**。跨版本时：

1. 取 `ops-transformer` 的 `attention/block_sparse_attention/` 源码（补丁基线
   `chenhan825/ops-transformer-BSA64` @ `b11ec6977`）；
2. `git apply operators/source/mindiesd_head_major_task_order.patch`，再
   `git apply operators/source/mindiesd_bsa64_gather_fix.patch`（放行 host 64 块校验 + 修复 QK 第二个 64-token
   KV block 的 L1 ColumnMajor offset）；
3. 按 `ops-transformer/README` 用 `build.sh` 构建 vendor 包（`--soc=ascend_910_93`）；
4. 定位到 `packages/vendors/<name>`，执行第 3 节 `install_custom_bsa_e2e.sh`。

## 8. 目录内容

```text
operators/
├── README.md                              # 本文件
├── prebuilt_A3_head64/                    # V4 头号推荐（A3 / CANN 9.3.0 / arch22）
│   ├── bsa64head_64.tar.gz                # 预编 vendor 包
│   ├── install_custom_bsa_e2e.sh          # 安装（自动备份原 vendor）
│   └── uninstall_custom_bsa_e2e.sh        # 卸载（恢复原厂核）
├── prebuilt_A3_head128/                   # 128 块等价变体（历史版本/Omni 可选）
├── prebuilt_A2_head64/                    # A2 / ascend910b 变体
└── source/                                # BUILD.md + MindIE-SD 源码补丁
```
