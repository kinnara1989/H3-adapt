# A1/A2/A3-fill/A4-topk 优化补丁

2026-12-16 在 `fasth3-omni`（Ascend950DT/A5、v0.34.0）上依次实现并实测。
所有改动均为调用侧 PyTorch / NPU Stream+Event / 静态 metadata / indexed 赋值 / topk 选项，
**不改变 4 步调度、sparsity=0.9、BF16 精度、tile=64 与官方 mindiesd BSA 算子**。

| 项目 | 结果 |
|---|---|
| 最终 8 卡 SP=8 + A1+A2+A3-fill DiT diffuse（3 次） | 16.0715 / 16.0870 / 16.1840 s，**中位 16.0870 s**（⚠ 使用 device 0–7，不满足 2026-12-17 仅后 4 卡约束，仅作机制参考） |
| 相对 4 卡基线（32.4357 s） | **−50.40%**（目标 ≤ 16.2179 s，余量 0.1309 s，3/3 达标） |
| 优化链中位（8 卡参考） | E0 16.5130 → A2 16.2612 → A1+A2 16.2235 → A1+A2+A3-fill 16.0870 s |
| 仅后 4 卡（device 4–7）+ A1+A2+A3-fill（3 次） | 31.3831 / 31.6141 / 31.8833 s，中位 **31.6141 s（−2.53%）** |
| 仅后 4 卡（device 4–7）+ A1+A2+A3-fill+A4-topk（3 次，最终） | 31.3419 / 31.5948 / 31.8585 s，中位 **31.5948 s（−2.59%，−0.8409 s）**，距目标 +15.377 s |
| 输出一致性（8 卡） | A2/A12/A123/profiled 输出 md5 均为 `a51bd45bc47cb84ce3598081f0d475d3`，与 E0 逐 bit 相同 |
| 输出一致性（4 卡） | A123/A4 3 次输出 md5 均为 `86e79b00d4f025d16eb655a7a9a6ef1b`，与 4 卡基线逐 bit 相同 |
| 约束 | 4 步 / sparsity 0.9（1810 blocks、topk 179）/ BF16 不量化 / 无 BSA 自定义算子 / tile=64 / 仅 device 4–7 |

## 补丁与源码备份

| 文件 | 说明 | sha256 |
|---|---|---|
| `a2_overlap.patch` | A2：gate_compress GEMM 放专用 NPU Stream（2 个文件） | `317069ee9bf9393ae984101343e60472fa8f83d3f09f3fd4288deb92591f78fe` |
| `a1_static_layout.patch` | A1：tile64 静态 index/pad metadata 缓存、去 host 同步、int8 mask | `9036a331e65d6d6bd1f7b75c8be6cfea7cc5a4cde74696f9d919ae2b27603acc` |
| `a3_fill.patch` | A3-fill：4 处 `index_fill_` → `x[:, pad_idx] = 0` | `65cc500fd5eb3da63431ec9f8da122b3ac55132709aa0d53ccde2848c94f5b1c` |
| `minimax_h3_blocks.py.orig` → `.a2_overlap.py` | A2 前后源码 | orig `caa7acc5…`；a2 `ba77976208021bfee15ceaa4ca5f16d9b9c96e70df668a51e672842272a7777f` |
| `ulysses.py.orig` → `.a2_overlap.py` | A2 前后源码 | orig `247e6138…`；a2 `1862edc47a9764cfbf1465ec6edfdc3aac45685cf5546fac0d48c64db2b4c3d6` |
| `fastvideo_h3.py.orig` → `.a1.py` → `.a1_a3fill.py` → `.a1_a3fill_a4.py` | A1 / A3-fill / A4-topk 前后源码 | orig `62503ef0…`；a1 `2a83747e…`；a1_a3fill `bba7f9ad6a276298fca5095110d65b66bb3976336d660f5945d9a540f161d7ed`；a4 `93ea9f1fc1f5b0bca3909fca5dbf4637e1f8edf22a2ddeb9aeb2ca97d5cd4d6d` |
| `a4_topk_sorted_false.patch` | A4-topk：路由器 `topk(..., sorted=False)`（2 个文件，基于 a1_a3fill 的 fastvideo_h3.py 与原始 block_sparse.py） | `15c1dd330554167c3bf273df31d3bb0b7e06cfbb8607ccaf2f25ecb9eb393724` |
| `block_sparse.a4.py` | block_sparse.py 应用 A4-topk 后源码 | `de603a4f6877425fcc42244f808bac29370b6f3652b79b39c5ba28d36d54dd87` |

容器内目标路径：

- `/vllm-workspace/vllm-omni/vllm_omni/diffusion/models/minimax_h3/minimax_h3_blocks.py`
- `/vllm-workspace/vllm-omni/vllm_omni/diffusion/models/minimax_h3/attention/fastvideo_h3.py`
- `/vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/parallel/ulysses.py`
- `/vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/block_sparse.py`

## 应用方式

```bash
# 在容器内源码树分别应用（或直接使用对应 *.py 最终文件覆盖）
cd /vllm-workspace/vllm-omni
patch -p1 < /path/to/a2_overlap.patch
patch -p1 < /path/to/a1_static_layout.patch
patch -p1 < /path/to/a3_fill.patch
patch -p1 < /path/to/a4_topk_sorted_false.patch
```

注意：`a1_static_layout.patch`、`a3_fill.patch` 与 `a4_topk_sorted_false.patch` 均基于 `fastvideo_h3.py`，须按顺序应用
（orig → a1 → a1_a3fill → a1_a3fill_a4）；`a2_overlap.patch` 独立作用于 `minimax_h3_blocks.py` 与 `ulysses.py`；
A4 的 `block_sparse.py` 部分仅改 `build_prefix_dense_block_map` 的 `topk` 参数，独立于其余文件。

## 机制与回退

- **A2**：`MiniMaxH3Attention.forward` 在 qkv 投影/归一化/RoPE 后，用专用 `torch.npu.Stream` 执行
  `to_gate_compress(x)`；主 stream 记录 ready event，aux stream 等待后执行 gate GEMM 并记录 done event；
  `ulysses.py` 在 3 个 gate AllToAll 分支前等待 done event。`gate_compress.record_stream(cur_stream)`
  防止张量提前回收。环境变量 `FASTH3_OVERLAP_GATE=1` 默认开启，异常自动回退主 stream；
  设 `FASTH3_OVERLAP_GATE=0` 可关闭。
- **A1**：`_get_h3_npu_tile64_indices` 用 `lru_cache` 缓存 `full_index/pad_idx/sizes_f`；
  移除每层 `pad_mask.any()` / `empty_rows.any()` 主机同步；`_build_h3_region_block_map` 直接生成
  int8 mask（去掉 bool→int8 Cast）；pair_pad 末行静态置 block0。非 tile64 保留原路径。
- **A3-fill**：`q_tiled/k_tiled/v_tiled/gate_tiled[:, pad_idx] = 0` 替代 `index_fill_`；
  微基准单次 0.5202 ms → 0.2405 ms，输出逐 bit 不变。
- **A4-topk**：`_build_h3_region_block_map` 与 `build_prefix_dense_block_map` 的 `topk(..., sorted=False)`；
  仅用于构造布尔/整型 block mask 的索引集合（scatter 写入），不依赖 top-k 返回顺序，mask 逐 bit 相同；
  微基准索引集合一致，TopK 1627→848 µs（−0.78 ms/layer），4 卡 3 次中位 31.5948 s、md5 与基线相同。

## 实测证据

- 8 卡 headers：`../headers/v1_t2va_f360_8card_{overlap,a12,a123}_run{1,2,3}.hdr` 与 `v1_t2va_f360_8card_a123_profiled.hdr`
- 4 卡 headers：`../headers/v1_t2va_f360_4card_a123_run{1,2,3}.hdr`、`../headers/v1_t2va_f360_4card_a4_run{1,2,3}.hdr` 及各 warmup
- 日志：`../logs/requests.log`、`../logs/omni_service_v1_8card_a123.log`、`../logs/omni_service_v1_4card_a123.log`、`../logs/omni_service_v1_4card_a4.log`
- Trace 解析（rank0）：`../analysis/8card_optimized/analysis_results.json`、`../analysis/analyze_v1_8card_optimized.py`、
  `../analysis/analyze_v1_4card_a123.py`、`../logs/analyse_4card_a123_rank0.log`
- 穷尽性验证微基准：`../analysis/microbench/`（BSA 调用侧、GEMM 峰值、pooling/gate/TopK 微基准、a2a permute 失败日志、Triton 融合）
- 完整报告：`../profiling_report.html`（8.10/8.11/10.2/10.3 节）

---

## A5（2026-12-17）：BSA pair-split（tile64 共享/独占拆分为 [128,64]+[64,64] + LSE 合并）

| 项目 | 结果 |
|---|---|
| 仅后 4 卡（device 4–7）A5 实测 DiT diffuse（3 次） | 29.5726 / 29.7932 / 30.0151 s，**中位 29.7932 s** |
| 相对 A4-topk 中位（31.5948 s） | **−5.70%（−1.80 s）**；相对 4 卡基线 32.4357 s 为 **−8.15%** |
| 请求总耗时中位 | 44.657 s（A4 46.957 s）；warmup f124 首次 23.249 s（含 Triton JIT）/缓存后 22.254 s |
| 输出 | 3 次 md5 均 `aa65be6f123bdcf4540cda2ff19727c7`；ffprobe 规格不变；ffmpeg SSIM vs A4：Y 0.7122 / All 0.7840（与历史 SP4 vs SP8 的 0.7055/0.7783 同量级），接触表 `../quality/contact_a4_vs_a5.jpg` |
| 约束 | 4 步 / sparsity 0.9（1810 blocks, topk 179）/ BF16 不量化 / tile_size=64 / 仍使用镜像内官方 CANN BSA V3 kernel，无自编译二进制 |

实现文件：
- 新增 `/vllm-workspace/vllm-omni/vllm_omni/diffusion/attention/ops/bsa_pair.py`（源码见 `bsa_pair.py`）
- `fastvideo_h3.py` 在 `_forward_h3_npu` 中 `block_size==64 & FASTH3_BSA_PAIR=1` 时调用
  `paired_block_sparse_attention`；`block_size==128` 回退单次官方 `[128,128]` 调用。
- `a5_bsa_pair.patch`：基于 `fastvideo_h3.a1_a3fill_a4.py` 的补丁；`fastvideo_h3.a5_pair.py` 为完整源码。

机制：相邻两个 64-token query block 的真实 mask 相邻重合 61–70%（含 prefix 后 pair 交集 138/207）；
shared 交集用官方 BSA `block_shape=[128,64]`（等价 FLOPs 下吞吐约 1.43×）一次计算 128 行，
exclusive 差集用 `block_shape=[64,64]` 计算，两路 `softmax_lse_flag=1` 输出 LSE，由 Triton
elementwise `_pair_combine_kernel` 按 logaddexp 权重合并。单卡等价调用 62.4→52.4 ms（×1.19），
精度 max_abs 2.4e-4 / mean 1.4e-5 / cos 0.999995。微基准/真实 mask 统计见 `../analysis/bsa_op_dev/`。

证据文件：headers `v1_4card_a5_pair_warmup.hdr`、`v1_t2va_f360_4card_a5_pair_run{1,2,3}.hdr`、
`v1_t2va_f360_4card_a5_pair_profiled.hdr`；logs `omni_service_v1_4card_a5_pair.log`、
`omni_service_v1_4card_a5_pair_profiled.log`；输出 `outputs/v1_t2va_f360_4card_a5_pair_run{1,2,3}.body`。

---

## A6（2026-12-17）：融合 layout（token block 预排后单 pass transpose + pad + pooling）

| 项目 | 结果 |
|---|---|
| 仅后 4 卡（device 4–7）A6 实测 DiT diffuse（3 次） | 29.0616 / 29.3777 / 29.5722 s，**中位 29.3777 s** |
| 相对基线 32.4357 s / A4-topk 31.5948 s / A5 29.7932 s | **−9.43%（−3.058 s）** / **−7.02%（−2.217 s）** / **−1.39%（−0.416 s）**；仍距目标 +13.160 s |
| 请求总耗时中位 | 44.184 s（A5 44.657 s）；warmup f124 21.933 s |
| 输出 | 3 次 md5 均 `aa65be6f123bdcf4540cda2ff19727c7`（与 A5 逐 bit 相同）；SSIM vs A5 = 1.0000；ffprobe 规格不变 |
| 微基准（真实 f360 几何, device 4） | per tensor（gather+pad+transpose+pool）1.305→0.606 ms；输出与 pool 均 maxdiff=0（逐 bit 相同） |

实现：
- 新增 `h3_fused_layout.py`（容器内 `vllm_omni/diffusion/attention/ops/h3_fused_layout.py`），Triton kernel `_transpose_pad_pool_kernel`：
  token-block 预排（`index_select`）后，单 pass 读 `[B,T,H,D]` 写 BNSD `[B,H,T,D]`，按缓存 `block_sizes` 将 block 内尾行写 0（替代 A3-fill），
  同时对 q/k/v 做 fp32 逐 block 求和（gate 走 `out_blocks=logical_blocks` 无 pool）。
- `_get_h3_npu_tile64_indices` 增加缓存 `block_sizes`；`fastvideo_h3.py` 在 `block_size==64 & FASTH3_FUSED_LAYOUT=1`（默认）走融合路径，
  `block_size=128` 回退原路径。补丁 `a6_fused_layout.patch`（基于 `fastvideo_h3.a5_pair.py`）。
- 证据：headers `v1_4card_a6_warmup.hdr`、`v1_t2va_f360_4card_a6_run{1,2,3}.hdr`；logs `omni_service_v1_4card_a6_fused.log`；输出 `outputs/v1_t2va_f360_4card_a6_run{1,2,3}.body`。

---

## A7/A8/A9/A10（2026-12-17）：VSA 路由/门控/布局融合

## Pair-reorder contract（2026-12-18）：仅完成安全的排列基础设施

新增 `bsa_pair.py::pair_block_permutation` 和 `reorder_pair_inputs`，支持将
greedy-global 产生的任意 query-block pair 打包为相邻的 64-token block，并在
BSA 输出后用 inverse permutation 恢复原始顺序。该改动不改变 logical block=64，
不改变 KV 路由，也没有默认接入生产路径。CPU contract test
`../bsa_op_dev/bench/bench_pair_reorder_contract.py` 已通过：

```text
pair_reorder_contract=PASS
```

mask 统计中 greedy-global 的 shared ratio 为 `0.716106`（adjacent `0.548047`），
exclusive blocks 为 `971690`（adjacent `1714846`）。这些仍只是路由统计，尚无
NPU BSA 延迟、数值误差或正式视频结果，状态为实验/待验证。

### Pair-reorder NPU probe（2026-12-18）

新增 `../bsa_op_dev/bench/bench_pair_reorder_npu.py`，在真实 mask
`[1,14,1810,1810]`、A5 device 4、BNSD BF16、D=128 上验证任意 pair 打包、
输出恢复和 BSA 执行。当前 probe 的 greedy 结果退化为 adjacent 配对，且将
query token/mask 重新排列的额外开销尚未消除：

```text
adjacent_ms=51.6698
reordered_ms=56.5437
speedup=0.9138
max_abs=0.0007324
mean_abs=0.0000278
cosine=0.99999404
nan=False
```

将排列和输出恢复拆开后复测：

```text
adjacent_ms=51.7790
reordered_bsa_ms=56.2908
restored_total_ms=57.0967
bsa_speedup=0.9198
max_abs=0.0004883
mean_abs=0.0000278
cosine=0.99999386
nan=False
```

这里 `reordered_bsa_ms` 不包含每次重复的 index_select，仍比 adjacent 慢
约 `8.7%`；包含恢复后总时间慢约 `10.3%`。因此慢点不只来自显式 copy，
当前 BSA 对非相邻配对没有获得 kernel-level 收益。

数值结果接近但不是 bit-exact，性能慢 `9.4%`；因此 pair reorder 暂不接入，
状态为实验/拒绝当前实现。注意 greedy-global 的前 8 对恰好与 adjacent
相同，不代表整组配对完全相同；完整统计仍为 shared ratio `0.716106`、
exclusive blocks `971690`。后续若继续，只能在 BSA 前移除 token reorder 的额外
copy，并确认真正非相邻 pair 能被 kernel/layout 原生消费后再复测。

| 优化 | 实现 | 微基准 / 实测 | 输出 |
|---|---|---|---|
| A7 Q/K RMSNorm+RoPE 融合 | `h3_fused_qk_norm_rope.py` 单 Triton kernel（BLOCK_T=64、循环 heads 复用 cos/sin/weights） | 2.56→1.67 ms/层；mean diff 3e-8，max 1–2 bf16 ulp | 非逐 bit |
| A8 pair mask split 优化 | `bsa_pair.py::build_pair_masks`：`m0-shared`、直接写 excl view、`amax`、`\| empty` 去 dummy、去 host sync | 0.68→0.19 ms/层；逐 bit 相同 | 逐 bit |
| A9 gate AllToAll 重叠 | `ulysses.py`：qkv_done event → gate AllToAll 独立 aux stream（等 gate matmul done event）；`fastvideo_h3.py` gate 分支使用前 wait_event | gate AllToAll ~2.5 ms/层 与 VSA routing/BSA 重叠；DiT 29.1669→28.8765 s | 与 A7 逐 bit 相同 |
| A10 gate residual 融合 | `h3_fused_layout.py::gate_residual_add_`：单 Triton kernel 融合 compressed cast + Mul + Add（in-place） | 0.790→0.633 ms/层；微基准 maxdiff=0（bit-exact） | 逐 bit |

实测（仅后 4 卡 device 4–7，3 次 f360）：
- A7+A8：DiT = 28.9099 / 29.1669 / 29.4082 s，**中位 29.1669 s（−10.08% vs 基线）**；请求总耗时中位 44.167 s；峰值显存 22,654–22,854 MB；mp4 20,255,308 B；md5 `b1efca75f316e15483510491ff5c541d`；SSIM vs A6 Y 0.7210 / All 0.7914。
- A9：DiT = 28.6306 / 28.8765 / 29.0832 s，**中位 28.8765 s（−10.97%，−3.559 s）**；请求总耗时中位 44.115 s；峰值显存 34,276–34,476 MB；mp4 20,255,308 B；md5 与 A7 逐 bit 相同；SSIM vs A7=1.0000；warmup 21.237 s。
- A10：已集成，bit-exact 微基准；端到端数据见 headers `v1_t2va_f360_4card_a10_run*.hdr`。

文件：`h3_fused_qk_norm_rope.py`、`fused_qk_norm_rope.a7.py`、`a7_fused_qk_norm_rope.patch`、`bsa_pair.py`（A8 更新）、
`ulysses.a9.py`、`a9_gate_a2a_overlap.patch`、`fastvideo_h3.a9.py`、`fastvideo_h3.a10.py`、`h3_fused_layout.py`（A10 更新）、`a10_gate_residual_fusion.patch`。
