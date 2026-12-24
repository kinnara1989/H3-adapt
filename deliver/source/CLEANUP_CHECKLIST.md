# FastH3 清理/优化清单（逐项讨论）

> 维护文件：`H3-case/CLEANUP_CHECKLIST.md`
> 原则：先讨论清楚一项再改代码；不降低精度/不改变已验证合同；每项记录决策与验证结果。
> 最近更新：2026-12-23

## 已确认决策

- [x] **默认精度保持 BF16 原精度**；MXFP8 作为可选 transformer 量化显式开启，不破坏 BF16 路径。
- [x] **默认 VAE 保持官方 checkpoint decoder**；LightVAE 显式切换。
- [x] 清理前完整源码快照已同步并保留：`H3-adapt/fasth3-results-20261221/source_pre_cleanup_20261223/`，commit `3d59ca8`。
- [x] 清理完成后再新增一份清理后快照，清理前快照不覆盖。

## 状态说明

- `待讨论`：需要先确认方案/默认值
- `讨论中`：当前正在讨论
- `已确认`：方案已定，尚未实施
- `实施中`：正在改代码
- `已完成`：已改并验证
- `搁置`：暂不处理

## 总览

| ID | 事项 | 状态 | 备注 |
|---|---|---|---|
| C0 | 清理前源码快照 | 已完成 | commit `3d59ca8` |
| C1 | 环境变量治理策略（保留/内部化/删除/调试逃生） | 讨论中 | 用户要求重点再讨论 |
| C2 | 启动入口合并与 release 合同 | 待讨论 | `launch_omni_optimized.sh` + `run_v1_profiled.sh` |
| C3 | BF16/MXFP8 精度选择路径 | 已确认 | 默认 BF16，MXFP8 显式开启；实现细节待定 |
| C4 | 官方 VAE/LightVAE 官方传参改造 | 已确认 | 默认 official；改用 `--additional-config` |
| C5 | VAE NPU 行为：resident/stack_tiling/audio BF16 等 | 待讨论 | 重点确认精度影响与默认值 |
| C6 | QTrim 调度与库路径清理 | 待讨论 | 去掉 workspace 绝对路径依赖 |
| C7 | Omni DiT 冗余代码清理 | 待讨论 | M-split、split projection、uneven 实验分支 |
| C8 | V1 DiT 冗余代码清理 | 待讨论 | tile64/BSA pair/head-chunk 自动 plan |
| C9 | Fused layout / attention 实验分支清理 | 待讨论 | V5/gather3/untile_only/gate_untile 等 |
| C10 | Pipeline 缓存/噪声/timing 清理 | 待讨论 | 并行噪声、缓存开关、timing 日志 |
| C11 | Encoder/conditioning 与上游 `MINIMAX_H3_*` 审计 | 待讨论 | 区分上游模型配置与本地新增开关 |
| C12 | Overlay 文件清单精简 | 待讨论 | 删除未进生产路径的 overlay 文件 |
| C13 | 文档/README 同步 | 待讨论 | 最终环境变量与部署矩阵 |
| C14 | 回归验证矩阵 | 待讨论 | bitwise/精度/性能/VAE 组合 |
| C15 | 清理后源码快照同步 | 待讨论 | 新增目录，不覆盖 pre-cleanup |

---

## C1 环境变量治理策略（当前讨论）

### 现状
- runtime 中约有 50+ 个 `FASTH3_*` / `H3_*` / `MINIMAX_H3_*` 相关变量。
- 实验开关、生产优化、部署参数、调试日志混在一起。
- 部分默认值互相矛盾：`FASTH3_UNTILE_FUSED` 默认 1 但已否决；`FASTH3_FUSED_MXFP8_FFN` 默认 0；`FASTH3_QTRIM_LIB` 依赖 workspace 绝对路径。
- 上游本身也读取一批 `MINIMAX_H3_*`（shape planner、FPS、音频参数、cache key 等），不能和本地新增开关一起盲删。

### 已确认原则（2026-12-23）
- **vllm-omni 原生已支持的参数，不再新增同功能环境变量。**
  - 直接使用原生 CLI/env：模型路径、`--task-type`、`--dtype`、`--diffusion-quantization-config`、`--additional-config`、`--fastvideo-vsa-sparsity`、`--port`、`--served-model-name`、`--num-gpus`、`--usp`、`--vae-parallel-mode`、`--vae-use-tiling`、`--vae-patch-parallel-size`、profiler 参数、`ASCEND_RT_VISIBLE_DEVICES` 等。
  - 因此删除重复包装变量：`H3_RELEASE`、`H3_PORT`、`H3_SERVED_NAME`、`H3_DTYPE`、`H3_PRECISION`、`H3_VAE`、`H3_LIGHTVAE_PATH`、`H3_TASK_TYPE`、`H3_SPARSITY`、`H3_GPUS`、`H3_NPROC`、`H3_TRACE_DIR`、`H3_PROFILE` 等。
  - 公开入口就是启动脚本透传/接收 vllm-omni 原生参数；不再用自定义 env 复制一套同名功能。

### 建议的三层策略
1. **公开接口（原生 CLI 参数优先，不新增重复 env）**
   - 模型路径、task、dtype、quant config、VAE `--additional-config`、sparsity、port、served name、设备可见性、parallel 参数、profiler 参数均使用 vllm-omni / Ascend 原生参数。
   - 若需要固定合同，由 Omni/V1 两个入口脚本或公共脚本内部 preset 决定，不通过自定义 env 暴露。
2. **内部自动行为（不再暴露环境变量）**
   - 按 release/精度/模型 dtype 自动启用已验证优化：
     - Omni：tile128、QTrim、defer gate、3D residual、QKV split norm、head-chunk/uneven 自动 plan。
     - V1：tile64、BSA pair-split、head-chunk overlap 自动均衡分块、fused layout。
     - MXFP8：自动启用 fused FFN / shared activation quant；BF16 自动关闭。
   - 缓存（prepared input / media / prompt）默认开启；并行 condition noise 默认开启。
   - VAE resident 默认开启；stack_tiling / audio BF16 等待 C5 精度结论后再定。
3. **调试/逃生变量（是否保留需讨论）**
   - 候选仅保留：`H3_PROFILE`、`H3_TRACE_DIR`，以及极少数临时回退开关（例如 `H3_DISABLE_OPT` 统一总开关，而不是几十个独立开关）。
   - 原则：默认路径不依赖任何 `FASTH3_*`；如果保留调试开关，必须有文档、有清理期限、且不影响默认行为。

### 待讨论问题
- [ ] 是否接受“公开部署变量 + 内部自动行为”两层为主？
- [ ] 调试逃生开关保留到什么程度：
  - A. 只保留 `H3_PROFILE` / `H3_TRACE_DIR`，不保留任何性能回退开关；
  - B. 额外保留一个统一 `H3_SAFE_MODE=1`（关闭所有新优化，走参考路径）；
  - C. 保留少量按模块的回退开关（如 `H3_DISABLE_QTRIM` / `H3_DISABLE_HEAD_CHUNK`），但收敛到个位数；
  - D. 其他。
- [ ] `FASTH3_AUDIO_SHARD` / `FASTH3_AUDIO_SHARD_CTX`、DLO、A2A、cache backend 等启动参数哪些算部署参数、哪些算内部默认？

### 环境变量初步分类（待逐项确认）

#### A. 建议保留为公开部署变量
`H3_RELEASE`、`H3_GPUS`、`H3_NPROC`、`H3_DTYPE`、`H3_PRECISION`、`H3_VAE`、`H3_LIGHTVAE_PATH`、`H3_PORT`、`H3_SERVED_NAME`、`H3_TASK_TYPE`、`H3_SPARSITY`、`H3_TRACE_DIR`（可选 profiling）。

#### B. 建议内部化（生产默认自动启用，删除 env）
`FASTH3_BSA_PAIR`、`FASTH3_BSA_FUSED_MASKS`、`FASTH3_FUSED_LAYOUT`、`FASTH3_FUSED_GATE_RES`、`FASTH3_FUSED_QK_ROPE`、`FASTH3_OVERLAP_GATE`、`FASTH3_OVERLAP_GATE_A2A`、`FASTH3_DEFER_GATE`、`FASTH3_HEAD_CHUNK_OVERLAP`、`FASTH3_HEAD_CHUNK_VQ_PREFETCH`、`FASTH3_UNEVEN_HEADS`、`FASTH3_QTRIM`、`FASTH3_QKV_SPLIT_NORM`、`FASTH3_FUSED_MXFP8_FFN`、`FASTH3_SHARE_ACT_QUANT`、`FASTH3_VAE_STACK_TILING`、`FASTH3_AUDIO_VAE_BF16`、`MINIMAX_H3_VAE_RESIDENT`、`FASTH3_AUDIO_SHARD`、`FASTH3_AUDIO_SHARD_CTX`、`FASTH3_PREPARED_INPUT_CACHE`、`FASTH3_MEDIA_CACHE`、`MINIMAX_H3_PROMPT_CACHE`、`FASTH3_PARALLEL_COND_NOISE`。

#### C. 建议删除（实验/已否决/调试）
- 精度旁路：`FASTH3_TRANSFORMER_MXFP8`、`FASTH3_QUANT_CONFIG`（由 `H3_PRECISION` 统一生成）。
- VAE 旁路/实验：`FASTH3_V4_VAE`、`FASTH3_LIGHTVAE_PATH`（改官方 `--additional-config`）、`FASTH3_VIDEO_VAE_FP16`、`FASTH3_VAE_DECODE_BATCH`、`FASTH3_VAE_DECODE_OVERLAP`、`H3_VAE_XEFMHA`、`H3_VAE_COMPILE`、`H3_VAE_FP16_WEIGHTS`、`H3_VAE_GATHER`。
- Layout/attention 实验：`FASTH3_POOL3`、`FASTH3_GATHER3`、`FASTH3_GATHER_LAYOUT`、`FASTH3_FUSED_LAYOUT_V5`、`FASTH3_UNTILE_FUSED`、`FASTH3_GATE_UNTILE_V2`、`FASTH3_GATE_UNTILE_V3`、`FASTH3_GATE_UNTILE_V3_ROWS`、`FASTH3_FUSED_GATE_UNTILE`、`FASTH3_FUSED_PAIR_GATE_UNTILE`、`FASTH3_P2_TILE_SHAPE`、`FASTH3_TILE_ORDER`、`FASTH3_PREFIX_BSA`、`FASTH3_PREFIX_BSA_PAIRED`、`FASTH3_BSA_MXFP8`、`FASTH3_BSA_INNER_PRECISE`、`FASTH3_BSA_PAIR_128`、`FASTH3_BSA_PAIR_PARALLEL`、`FASTH3_CAPTURE_DIR`。
- M-split/split projection：`FASTH3_MSPLIT`、`FASTH3_MSPLIT_DEBUG`、`FASTH3_HEAD_SPLIT_PROJ`。
- head-chunk 冗余实验：`FASTH3_UNEVEN_COPY`、`FASTH3_UNEVEN_FUSED_QK`、`FASTH3_HEAD_CHUNK_FAST_REV`、`FASTH3_HEAD_CHUNK_FAST_COPY`、`FASTH3_HEAD_CHUNK_PLAN`、`FASTH3_HEAD_CHUNK_SIZE`、`FASTH3_HEAD_CHUNK_STREAM_PRIORITY`。
- 调试/测试：`FASTH3_TIMING_LOG`、`FASTH3_V2_PROFILE`、`FASTH3_PROFILE_RUN`、`FASTH3_BENCH_RUNS`、`FASTH3_PREENCODE_MP4`、`H3_CONTROL`。
- 启动脚本实验分支：`FASTH3_DISABLE_DLO`、`FASTH3_DLO_RESIDENT`、`FASTH3_A2A_PERMUTE`、`FASTH3_CACHE_BACKEND`、`FASTH3_CACHE_CONFIG`（是否保留见 C1 讨论）。
- 上游 `MINIMAX_H3_*`：先审计，不直接删；区分模型常量（FPS、音频采样率、shape planner 等）和本地新增 cache key。

---

## C2 启动入口合并与 release 合同

- 合并 `launch_omni_optimized.sh` 与 `run_v1_profiled.sh` 的重复逻辑。
- 固定 release 合同：
  - Omni：tile128、P2 multi-region、sparsity 0.9、4-card 默认（可配）。
  - V1：tile64、sparsity 0.9、4/8-card 可配。
- `H3_PRECISION=bf16|mxfp8` 生成 `--diffusion-quantization-config`。
- `H3_VAE=official|lightvae` 生成官方 `--additional-config`；lightvae 检查路径存在。
- 固定 V4 overlay 启用，删除 `FASTH3_V4_VAE`。
- 固定启动参数：`--vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size N`、DLO、profiler 配置。
- 旧脚本可保留兼容转发或明确弃用。

## C3 BF16/MXFP8 精度路径

- BF16 默认：`--dtype bfloat16`，不传 quant config；所有 MXFP8 专属优化自动关闭。
- MXFP8 显式：`H3_PRECISION=mxfp8` 传 `{"transformer":{"method":"mxfp8"}}`。
- 代码按 quant method / weight dtype 自动判断：
  - `_forward_fused_mxfp8`：fc1/fc2 为 MXFP8 时自动启用，失败回退。
  - `_project_qkv_prequant`：qkv_proj 与 gate 都是 MXFP8 时共享 activation quant，失败回退。
- 删除 `FASTH3_FUSED_MXFP8_FFN`、`FASTH3_SHARE_ACT_QUANT`、`FASTH3_FUSED_MXFP8_FC2_GROUPED`。
- `QKV_SPLIT_NORM` 去 env，满足条件默认启用（已验证 bitwise）。

## C4 官方 VAE / LightVAE 官方传参

- 官方文档路径：
  - 官方 VAE：不传 `lightvae_decoder_path`。
  - LightVAE：`--additional-config '{"lightvae_decoder_path":"/path/..."}'`。
- 删除 `FASTH3_LIGHTVAE_PATH` env fallback；脚本根据 `H3_VAE=lightvae` 生成官方 JSON。
- 不传 `video_vae_decoder`，不自动探测 NVFP4（或单独显式后端）。
- 保留官方 `lightvae/` 加载器，不重复实现。

## C5 VAE NPU 行为与精度

待确认：
- `MINIMAX_H3_VAE_RESIDENT` 是否默认常开；需要和 staged offload 路径做输出对比。
- `FASTH3_VAE_STACK_TILING` 对官方 VAE 与 LightVAE 的精度/性能 A/B；此前观测 stack_tiling 相对非合批视频 SSIM≈0.9854、音频 PCM 一致，非 bitwise；严格原精度是否默认关闭？
- `FASTH3_AUDIO_VAE_BF16`：仅 `dec_in_proj` + `decoder` 可 BF16，encoder 保持 FP32；严格原精度是否默认关闭/显式 opt-in？
- `FASTH3_VAE_DECODE_OVERLAP`：默认关闭且未采用，建议删除，同时删除 `chunked_video.py` callable audio waveform 分支。
- `FASTH3_VAE_DECODE_BATCH`：batch>1 更慢，删除。
- `FASTH3_VIDEO_VAE_FP16`：只服务 NVFP4 decoder，删除。
- `H3_VAE_XEFMHA` / `H3_VAE_COMPILE` / `H3_VAE_FP16_WEIGHTS`：XPU-only/实验，删除。
- 保留 audio encode FP32 约束；确保 `_component_on_device` 不会把整个 audio remote 转 BF16。

## C6 QTrim 调度与库路径

- `FASTH3_QTRIM_LIB` 默认改为相对模块位置（如打包目录下 `lib/queue.so`），仅保留一个可选 `H3_QTRIM_LIB` 覆盖（如需要）。
- `build_qtrim.py` / `qtrim_queue.cpp` 移入 tools，不参与运行时。
- 确认 Omni tile128 自动启用 QTrim；V1 tile64 默认不启用。
- 确认 `queue.so`/`trim.so` 部署打包方式。

## C7 Omni DiT 冗余代码清理

- 删除 `minimax_h3_transformer.msplit.py` 整套 overlay。
- 删除 `minimax_h3_blocks.a2_overlap.py` 中 M-split 代码、`_msplit_*`、`set_msplit_context`、debug 检查。
- 删除 `_forward_split_projection` v1/v2、`_ensure_split_qkv_chunks_contig` 及只为 v2 服务的 `_SplitWeightProxy` 部分。
- 保留：defer gate、3D residual、copy prefetch compute stream、QKV split norm、QTrim、uneven uniform heads 自动 plan。
- `h3_head_chunk_overlap.py`：
  - 统一自动 plan：按 `h_total / world` 自动切成 2 个均衡 chunk（world=4, 56 heads → `[7,7]`；world=8, 56 heads → `[3,4]`）。
  - 删除 `FASTH3_UNEVEN_HEADS`、`FASTH3_HEAD_CHUNK_PLAN/SIZE`。
  - 删除 `FASTH3_UNEVEN_COPY` ragged copy、`FASTH3_UNEVEN_FUSED_QK`、`FASTH3_HEAD_CHUNK_FAST_REV/FAST_COPY` 及对应 Triton kernel。
  - 评估 `FASTH3_HEAD_CHUNK_VQ_PREFETCH` 是否默认开启（需 A/B）。
- `ulysses.a9.py`：删除 `FASTH3_OVERLAP_GATE_A2A` 分支或固化为生产默认（待 C1/C9 讨论）。

## C8 V1 DiT 冗余代码清理

- 只保留两条生产路径：Omni tile128 P2+QTrim；V1 tile64+BSA pair。
- V1 head-chunk overlap：自动均衡 2 分块（替代手工 `3,4` / `7,7`），自动启用。
- 删除 `FASTH3_HEAD_CHUNK_VQ_PREFETCH` 等未采用分支（若 V1 需要则固化默认）。
- 确认 V1 与 Omni 共用 head-chunk 代码时 release 条件清晰。

## C9 Fused layout / attention 实验分支清理

- 选定唯一 fused layout 生产路径（`transpose_pad_pool3` 或 `transpose_pad_pool`），先做一次 bitwise/性能确认后删另一套。
- 删除 `FASTH3_FUSED_LAYOUT_V5`（非 bitwise）、`FASTH3_GATHER3`、`FASTH3_GATHER_LAYOUT`、`FASTH3_POOL3`、`FASTH3_UNTILE_FUSED`、`FASTH3_GATE_UNTILE_V2/V3`、`FASTH3_FUSED_GATE_UNTILE`、`FASTH3_FUSED_PAIR_GATE_UNTILE`、`FASTH3_PREFIX_BSA*`、`FASTH3_BSA_MXFP8`、`FASTH3_BSA_INNER_PRECISE`、`FASTH3_CAPTURE_DIR`、`FASTH3_TILE_ORDER` 等。
- `h3_fused_layout.py` 只保留生产 layout kernel、`gate_residual_add_`（及确认保留的 pair gate 路径）；删除 `untile_only`、V5、gather3、gather block、gate_untile v2/v3。
- `fastvideo_h3.a10.py` 只保留 tile128 P2 与 tile64 BSA pair 路由。
- 删除 `h3_prefix_bsa.py`、`h3_capture.py` 等未进生产 overlay 文件（待 C12 确认）。

## C10 Pipeline 缓存/噪声/timing 清理

- 删除 `FASTH3_TIMING_LOG` 日志、`_t_*` timing 变量。
- `FASTH3_PARALLEL_COND_NOISE`：并行实现已验证可用则默认开启，异常回退串行，删除 env。
- prepared input / media / prompt cache 默认开启，删除 `FASTH3_PREPARED_INPUT_CACHE`、`FASTH3_MEDIA_CACHE`、`MINIMAX_H3_PROMPT_CACHE` 开关（保留内部缓存与容量限制）。
- 检查并行噪声是否影响 MD5；若改变输出，需要决定默认串行或明确接受非 bitwise。
- 删除 `FASTH3_VAE_DECODE_OVERLAP` 相关 pipeline 分支与 lazy audio waveform callable。
- `pipeline_minimax_h3.py` 中 VAE 初始化改用官方 `additional_config`，不再读 `FASTH3_LIGHTVAE_PATH`。

## C11 Encoder/conditioning 与上游 `MINIMAX_H3_*` 审计

- 区分上游模型常量/配置读取 vs 本地新增 cache key/env。
- `encoder_processing.py`：prepared/media cache 默认化，删除开关；确认 Ref2VA clip moments cache 保留。
- `conditioning.py`：确认 6 行 diff 是否必要；`H3_AUDIO_ENCODE_CACHE`、`H3_REF_VIDEO_*_CACHE`、`H3_VISUAL_ENCODE_CACHE` 等测试/缓存 env 是否保留。
- 不删除上游用于模型行为/兼容性的 `MINIMAX_H3_*`，除非确认本地未使用且上游可移除。

## C12 Overlay 文件清单精简

- 启动脚本固定复制生产 overlay 列表：
  - `fastvideo_h3.a10.py` → `fastvideo_h3.py`
  - `ulysses.a9.py` → `ulysses.py`
  - `minimax_h3_blocks.a2_overlap.py` → `minimax_h3_blocks.py`
  - `h3_fused_layout.py`、`h3_fused_qk_norm_rope.py`、`fused_qk_norm_rope.a7.py`、`bsa_pair.py`、`h3_qtrim.py`、`block_sparse.a4.py`
  - `h3_head_chunk_overlap.py`（固定安装 hook，不再按 env 条件）
  - V4 overlay（固定）
- 从复制列表移除：`minimax_h3_transformer.msplit.py`、`h3_prefix_bsa.py`、`h3_capture.py`。
- 评估是否保留 `.orig`、历史 `.patch` 文件在 `optimizations/`（建议归档到历史目录，不参与运行时）。

## C13 文档/README 同步

- 更新 `H3-case/profiling_20261216/optimizations/README.md`：
  - 最终公开环境变量表；
  - BF16/MXFP8 与 official/LightVAE 选择矩阵；
  - 默认启用的优化项；
  - 调试变量（如保留）说明与弃用期限。
- 更新启动脚本顶部注释与示例命令。

## C14 回归验证矩阵

1. **bitwise/质量回归**
   - Omni img10 MD5 与生产 layout 路径参考一致（当前 bitwise 参考 `8181ba4b7485518666e81a94a5e8371b`；若确认最终保留 `transpose_pad_pool`，以此为准）。
   - V1 T2VA 8 卡 362 帧 MD5 `92a83e7e1522c612cb08ce044df77ccc`。
   - 音频 PCM 不变；ffprobe 规格不变。
2. **部署组合**
   - Omni：bf16/mxfp8 × official/lightvae 四组合（至少 img10/va10 冒烟）。
   - V1：bf16/mxfp8 × official/lightvae 四组合（至少 5s 8 卡冒烟）。
   - 启动日志检查：quant config 是否出现、VAE 是官方还是 `Loaded H3 Lite video decoder`、tile/sparsity 正确、无残留实验 env。
3. **性能回归**
   - V1 8 卡 362 帧 MXFP8 维持 ~13.4s E2E / ~11.5s DiT。
   - Omni img 5/10/15s 不因默认路径改动回退（重点确认 layout 路径与 stack_tiling 对官方 VAE 的影响）。

## C15 清理后源码快照

- 清理并验证后，新增目录（例如 `H3-adapt/fasth3-results-20261221/source_post_cleanup_2026122x/`），保留 `source_pre_cleanup_20261223/` 不动。
- 同步最终 README、环境变量表、验证结果与脚本。

---

## C1.2 处置规则（2026-12-23 确认）

- **实测更慢 / 失败 / 精度下降较大 / 无效或未采用实验**：清理（删除 env、分支、kernel/文件）。
- **实测无损且属于生产路径**：默认保留，删除 env，固化为自动行为。
- **未验证无损或非无损但下降较小**：单独列待验证，不混入默认。

### 清理（删 env + 分支/文件）
- 无效/死代码：E05、E08、E09、E10、E11、E12、E13、E14、E21、E22
- 实测更慢/失败/精度下降大：E06、E07、E27、E33、E34、E40、E41、E42、E43、E45、E47、E49、E51、E52、E53、E54、E55、E57、E58、E61、E62、E63
- 实验未采用/启动实验分支：E25、E28、E70、E71、E72、E73、E74
- 调试/测试从生产移除（bench 脚本可保留）：E15、E20、E32、E64、E75、E76、E77
- 路径依赖改内部固定：E68（删除 env，改相对模块路径）
- 手工覆盖改自动 plan：E36、E37、E38、E39（删除 env）

### 默认保留、删除 env（需回归 MD5 确认）
- E01、E04、E16、E17、E18、E19
- E23、E24
- E26、E29、E30、E31、E35
- E44、E48、E50、E56、E59、E60、E67、E69

### 待单独确认（非无损或尚未验证）
- E02 `FASTH3_VAE_STACK_TILING`：非 bitwise，历史 SSIM≈0.9854；是否接受
- E03 `FASTH3_AUDIO_VAE_BF16`：音频 decode BF16，需量化精度影响
- E65 `FASTH3_TILE_ORDER`、E66 `FASTH3_P2_TILE_SHAPE`：调参项，确认生产固定值
- E01/E19/E23/E24/E56/E67 等虽计划默认保留，仍需补 MD5 对比

### 已完成清理（2026-12-23）

已从运行时代码/启动脚本中删除对应 env、分支或文件：
- 无效/死代码：E05、E08、E09、E10、E11、E12、E13、E14、E21、E22
- 实测更慢/失败/精度下降大：E06、E07、E27、E33、E34、E40、E41、E42、E43、E45、E47、E49、E51、E52、E53、E54、E55、E57、E58、E61、E62、E63
- 实验未采用/启动实验分支：E25、E28、E70、E71、E72、E73、E74
- 调试/测试移出生产：E15（仅保留 bench 脚本）、E20、E32、E64、E75、E76/E77（仅 bench 脚本）
- 路径改内部固定：E68（QTrim `queue.so`/`trim.so` 随模块 `lib/` 部署）
- 手工覆盖改自动：E36、E37、E38、E39
- 已默认保留并删除 env：E01、E04、E16、E17、E18、E19、E23、E24、E26、E29、E30、E31、E35、E44、E50、E56、E59、E60、E67、E69
  - E23/E24 按 MXFP8 quant method 自动启用，BF16 自动关闭
- 删除文件：`minimax_h3_transformer.msplit.py`、`h3_prefix_bsa.py`、`h3_capture.py`
- 已移除 `FASTH3_LIGHTVAE_PATH` fallback，LightVAE 只走官方 `--additional-config`
- 已移除 `FASTH3_TRANSFORMER_MXFP8` / `FASTH3_QUANT_CONFIG`，MXFP8 由原生 `--diffusion-quantization-config` 控制
- 启动脚本已支持透传原生 CLI 参数（`launch_omni_optimized.sh "$@"` → `run_v1_profiled.sh "$@"`）

### 有损优化统一开关（已确认）
- 统一使用 `H3_LOSSY_OPT=1`（默认 0），对外明确标注为**有损优化**，严格精度场景不要开启。
- 当前包含：
  - E02 VAE `stack_tiling`：同 rank 多 tile 合并解码；历史 SSIM≈0.9854、音频 PCM 一致；4 卡 362f T2VA 约省 0.2s VAE decode（~8%），E2E 约 1%
  - E03 audio VAE decode BF16：仅 `dec_in_proj` + `decoder` 转 BF16，encoder 保持 FP32
- 原 `FASTH3_VAE_STACK_TILING` / `FASTH3_AUDIO_VAE_BF16` 不再被运行时读取。

### 生产固定值（已确认并清理 env）
- E48 `FASTH3_POOL3`：固定 **0**，走 3 次 `transpose_pad_pool`；删除 env 和未用的 `transpose_pad_pool3` 实现
- E65 `FASTH3_TILE_ORDER`：固定 **thw**；删除 env
- E66 `FASTH3_P2_TILE_SHAPE`：固定 **auto**（自动 factor shape + hybrid residual）；删除 env 和手工 shape 解析

### 剩余待收敛
- 现阶段运行时唯一保留的自定义开关：`H3_LOSSY_OPT=1`（默认关闭，有损优化：VAE stack_tiling + audio decode BF16）
- 其余文档/README 与 benchmark 脚本中的旧 env 引用待同步清理
- 旧脚本中 `FASTH3_*` 变量已不被运行时读取，需按新方式改写（原生 CLI / H3_LOSSY_OPT）
- 验证：4/8 卡完整矩阵已完成（2026-12-23），48 个正式 case 全部 HTTP 200；详见 `deliver/TEST_RESULTS.md` 与 `deliver/test_results/`。
  - 4 卡：NPU 4,5,6,7；8 卡：NPU 0-7
  - 默认：BF16 + 官方 VAE，`H3_LOSSY_OPT=0`
  - 极速：MXFP8 + LightVAE，`H3_LOSSY_OPT=1`
  - 输出校验：全部 1344x768 / 24fps / 124,243,362 帧 / AAC 32kHz 双声道
  - 8 卡初次失败根因：容器 `ulimit -l=64MB` 导致 DLO `pin_memory` 的 `aclrtMallocHostWithCfg error 207001`；设置 `ulimit -l unlimited` 后全部通过（容器需 `--ulimit memlock=-1:-1`）
- 8 卡 E2E（秒，默认 / 极速）：

| 权重/场景 | 5s | 10s | 15s |
|---|---:|---:|---:|
| V1 T2VA 默认 | 6.743 | 13.717 | 22.184 |
| V1 T2VA 极速 | 3.877 | 8.010 | 13.521 |
| V1 FL2VA 默认 | 8.165 | 15.819 | 25.174 |
| V1 FL2VA 极速 | 5.085 | 9.917 | 16.347 |
| Omni（3图）默认 | 18.015 | 33.442 | 51.175 |
| Omni（3图）极速 | 13.089 | 24.686 | 38.229 |
| Omni（视频+音频）默认 | 26.222 | 47.698 | 63.778 |
| Omni（视频+音频）极速 | 19.536 | 36.867 | 48.809 |

- 4 卡极速 Omni 3 图 10s 输出 MD5 `8181ba4b7485518666e81a94a5e8371b` 与旧参考一致；其余参考 MD5 对比仍可按需补测。

---

## 附录：自定义环境变量逐项编号（待逐项讨论去留）

> 说明：这里列的是 FastH3 本地新增/实验用变量，不含 vllm-omni 原生参数（原生参数按 C1.1 原则直接透传）。
> 状态默认“待议”；每项确认后更新为“保留内部默认/删除/改原生参数”等。

### A. VAE / 编解码 / 缓存 / pipeline（E01–E20）

| 编号 | 变量 | 作用 | 当前默认/备注 | 结论 |
|---|---|---|---|---|
| E01 | `MINIMAX_H3_VAE_RESIDENT` | video/audio VAE 权重常驻 NPU，跳过 legacy offload/component staging | 默认 0；脚本设 1 | 待议 |
| E02 | `FASTH3_VAE_STACK_TILING` | 同 rank 多个 tile 沿 batch 维合并一次解码 | 默认 0；脚本设 1；非 bitwise | 待议 |
| E03 | `FASTH3_AUDIO_VAE_BF16` | 仅 audio VAE `dec_in_proj`+`decoder` 转 BF16，encoder 保持 FP32 | 默认 0；脚本/矩阵设 1 | 待议 |
| E04 | `FASTH3_AUDIO_DECODE_PREWARM` | audio decode 预热 | 默认 1 | 待议 |
| E05 | `FASTH3_VIDEO_VAE_FP16` | NVFP4 替换 decoder 时 decode dtype 改 FP16 | 默认 0；仅 NVFP4 | 待议 |
| E06 | `FASTH3_VAE_DECODE_BATCH` | temporal clip batch>1 解码 | 默认 1；实测更慢 | 待议 |
| E07 | `FASTH3_VAE_DECODE_OVERLAP` | audio decode 放 side stream 与 video overlap | 默认 0；未采用 | 待议 |
| E08 | `FASTH3_LIGHTVAE_PATH` | env 指定 LightVAE checkpoint，作为官方 `additional_config` fallback | 默认空；应改官方参数 | 待议 |
| E09 | `FASTH3_V4_VAE` | 启动脚本是否应用 V4 overlay/patch | 默认 1 | 待议 |
| E10 | `H3_VAE_XEFMHA` | XPU decoder 使用 xefmha | 默认 1；XPU-only | 待议 |
| E11 | `H3_VAE_COMPILE` | XPU decoder compile | 默认 1；XPU-only | 待议 |
| E12 | `H3_VAE_FP16_WEIGHTS` | XPU decoder FP16 权重 | 默认 1；XPU-only | 待议 |
| E13 | `FASTH3_AUDIO_SHARD` | audio decode 多 rank 分片 | 默认 1；当前 overlay 未见读取（patch 中有） | 待议 |
| E14 | `FASTH3_AUDIO_SHARD_CTX` | audio shard 上下文长度 | 默认 32；同上 | 待议 |
| E15 | `FASTH3_PREENCODE_MP4` | 测试脚本向请求 extra 注入 `preencode_mp4` | 默认 0；脚本用 | 待议 |
| E16 | `FASTH3_MEDIA_CACHE` | media/visual/audio encode 结果缓存 | 默认 0；脚本设 1 | 待议 |
| E17 | `FASTH3_PREPARED_INPUT_CACHE` | prepared encoder 输入缓存 | 默认 1 | 待议 |
| E18 | `MINIMAX_H3_PROMPT_CACHE` | prompt embedding 缓存 | 默认 0；脚本设 1 | 待议 |
| E19 | `FASTH3_PARALLEL_COND_NOISE` | condition noise 多线程并行生成 | 默认 1 | 待议 |
| E20 | `FASTH3_TIMING_LOG` | pipeline/VAE 分段 timing 日志 | 默认 0 | 待议 |

### B. 精度 / FFN / QKV / overlap（E21–E34）

| 编号 | 变量 | 作用 | 当前默认/备注 | 结论 |
|---|---|---|---|---|
| E21 | `FASTH3_TRANSFORMER_MXFP8` | 脚本是否给 transformer 传 MXFP8 quant config | 默认 0 | 待议 |
| E22 | `FASTH3_QUANT_CONFIG` | 覆盖 quant config JSON | 默认空 | 待议 |
| E23 | `FASTH3_FUSED_MXFP8_FFN` | MXFP8 fused FFN | 默认 0；矩阵设 1 | 待议 |
| E24 | `FASTH3_SHARE_ACT_QUANT` | qkv_proj 与 gate 共享 activation quant | 默认 0；矩阵设 1 | 待议 |
| E25 | `FASTH3_FUSED_MXFP8_FC2_GROUPED` | MXFP8 FC2 grouped 实验 | 默认 0 | 待议 |
| E26 | `FASTH3_QKV_SPLIT_NORM` | split QKV projection + norm | 默认 0；已验证 bitwise | 待议 |
| E27 | `FASTH3_HEAD_SPLIT_PROJ` | head split projection v1/v2 | 默认 0；v2 更慢 | 待议 |
| E28 | `FASTH3_HEAD_CHUNK_VQ_PREFETCH` | head chunk V/Q prefetch | 默认 0 | 待议 |
| E29 | `FASTH3_DEFER_GATE` | defer gate / 3D residual 路径 | 默认 0 | 待议 |
| E30 | `FASTH3_OVERLAP_GATE` | gate 投影放 aux stream 与 QKV A2A overlap | 默认 1 | 待议 |
| E31 | `FASTH3_OVERLAP_GATE_A2A` | Ulysses gate A2A overlap | 默认 1 | 待议 |
| E32 | `FASTH3_V2_PROFILE` | V2 profiling 计时 | 默认 0 | 待议 |
| E33 | `FASTH3_MSPLIT` | M-split 流水线 | 默认 0；实验失败 | 待议 |
| E34 | `FASTH3_MSPLIT_DEBUG` | M-split 调试 | 默认 0 | 待议 |

### C. Head chunk / uneven heads（E35–E43）

| 编号 | 变量 | 作用 | 当前默认/备注 | 结论 |
|---|---|---|---|---|
| E35 | `FASTH3_HEAD_CHUNK_OVERLAP` | 启用 head-chunk overlap hook | 默认 0；脚本设 1 | 待议 |
| E36 | `FASTH3_UNEVEN_HEADS` | 手工 uneven heads 列表（如 14,14,14,14） | 默认空 | 待议 |
| E37 | `FASTH3_HEAD_CHUNK_SIZE` | chunk size auto/手工 | 默认 auto | 待议 |
| E38 | `FASTH3_HEAD_CHUNK_PLAN` | 手工 chunk plan（如 3,4 / 7,7） | 默认空 | 待议 |
| E39 | `FASTH3_HEAD_CHUNK_STREAM_PRIORITY` | head-chunk stream priority | 默认 0 | 待议 |
| E40 | `FASTH3_HEAD_CHUNK_FAST_COPY` | head-chunk fast copy 分支 | 默认 0 | 待议 |
| E41 | `FASTH3_HEAD_CHUNK_FAST_REV` | head-chunk fast reverse copy | 默认 0 | 待议 |
| E42 | `FASTH3_UNEVEN_COPY` | uneven ragged copy 路径 | 默认 0 | 待议 |
| E43 | `FASTH3_UNEVEN_FUSED_QK` | uneven fused QK kernel | 默认 0 | 待议 |

### D. Fused layout / BSA / attention（E44–E69）

| 编号 | 变量 | 作用 | 当前默认/备注 | 结论 |
|---|---|---|---|---|
| E44 | `FASTH3_FUSED_LAYOUT` | 启用 fused layout（transpose/pad/pool） | 默认 1 | 待议 |
| E45 | `FASTH3_FUSED_LAYOUT_V5` | V5 layout | 默认 0；非 bitwise | 待议 |
| E46 | `FASTH3_GATHER_LAYOUT` | gather layout 变体 1/2 | 默认 0 | 待议 |
| E47 | `FASTH3_GATHER3` | `gather_transpose_pad_pool3` 三张量融合 gather | 默认 0 | 待议 |
| E48 | `FASTH3_POOL3` | `transpose_pad_pool3` 路径 | 默认 1 | 待议 |
| E49 | `FASTH3_UNTILE_FUSED` | defer gate 后 `untile_only` 路径 | 默认 1；更慢且不精确 | 待议 |
| E50 | `FASTH3_FUSED_GATE_RES` | fused gate residual add | 默认 1 | 待议 |
| E51 | `FASTH3_FUSED_GATE_UNTILE` | fused gate untile | 默认 0 | 待议 |
| E52 | `FASTH3_FUSED_PAIR_GATE_UNTILE` | pair BSA fused gate untile | 默认 0 | 待议 |
| E53 | `FASTH3_GATE_UNTILE_V2` | gate untile kernel v2 | 默认 0 | 待议 |
| E54 | `FASTH3_GATE_UNTILE_V3` | gate untile kernel v3 | 默认 0 | 待议 |
| E55 | `FASTH3_GATE_UNTILE_V3_ROWS` | v3 行分块参数 | 默认 8 | 待议 |
| E56 | `FASTH3_BSA_PAIR` | paired BSA | 默认 1 | 待议 |
| E57 | `FASTH3_BSA_PAIR_128` | block128 下启用 paired BSA | 默认 0 | 待议 |
| E58 | `FASTH3_BSA_PAIR_PARALLEL` | pair BSA 并行实现 | 默认 0 | 待议 |
| E59 | `FASTH3_BSA_FUSED_MASKS` | pair BSA fused masks | 默认 0；脚本设 1 | 待议 |
| E60 | `FASTH3_BSA_INNER_PRECISE` | BSA inner precise 级别 | 默认 4 | 待议 |
| E61 | `FASTH3_BSA_MXFP8` | BSA MXFP8 路径 | 默认 0 | 待议 |
| E62 | `FASTH3_PREFIX_BSA` | prefix BSA 路径 | 默认 0 | 待议 |
| E63 | `FASTH3_PREFIX_BSA_PAIRED` | prefix BSA paired | 默认 1 | 待议 |
| E64 | `FASTH3_CAPTURE_DIR` | 捕获 mask/输入用于调试 | 默认空 | 待议 |
| E65 | `FASTH3_TILE_ORDER` | tile 排列顺序 thw | 默认 thw | 待议 |
| E66 | `FASTH3_P2_TILE_SHAPE` | P2 tile shape（4,4,8 / auto） | 默认 4,4,8 | 待议 |
| E67 | `FASTH3_QTRIM` | tile128 QTrim attention 调度 | 默认关；脚本设 1 | 待议 |
| E68 | `FASTH3_QTRIM_LIB` | QTrim `queue.so` 路径 | 脚本设绝对路径 | 待议 |
| E69 | `FASTH3_FUSED_QK_ROPE` | fused QK norm+rope | 默认 1 | 待议 |

### E. 启动脚本 / 调试 / 测试（E70–E77）

| 编号 | 变量 | 作用 | 当前默认/备注 | 结论 |
|---|---|---|---|---|
| E70 | `FASTH3_DISABLE_DLO` | 关闭 distributed layerwise offload | 默认 0 | 待议 |
| E71 | `FASTH3_DLO_RESIDENT` | DLO resident layers 数 | 默认 0 | 待议 |
| E72 | `FASTH3_A2A_PERMUTE` | `--enforce-eager --ulysses-a2a-permute` | 默认 0 | 待议 |
| E73 | `FASTH3_CACHE_BACKEND` | diffusion cache backend | 默认 none | 待议 |
| E74 | `FASTH3_CACHE_CONFIG` | cache config JSON | 默认空 | 待议 |
| E75 | `H3_CONTROL` | 对照/基线模式，关闭多项优化 | 默认 0；测试用 | 待议 |
| E76 | `FASTH3_PROFILE_RUN` | 指定 bench 第几次运行开 profiler | 默认 0；测试用 | 待议 |
| E77 | `FASTH3_BENCH_RUNS` | bench 重复次数 | 默认 3；测试用 | 待议 |

---

## 讨论记录

- 2026-12-23：确认 BF16 默认、official VAE 默认；pre-cleanup 快照已推送；确认原则“vllm-omni 原生参数不新增重复 env”；开始逐项讨论 FastH3 自定义 env（E01 起）。
