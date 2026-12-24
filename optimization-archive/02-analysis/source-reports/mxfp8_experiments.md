# MXFP8 实验记录

本目录记录所有 MXFP8 实验。MXFP8 结果只作为实验候选，最终是否采用由人工审核视频质量决定。

## 编号规则

格式：`MXFP8-YYYYMMDD-NN`。同一配置的多次重复运行使用同一个实验编号，并在 `run1/run2/run3` 中区分。

## 每个实验必须记录

- 完整部署配置：卡号、SP、步数、稀疏率、tile/block size、量化 JSON、忽略层；
- 代码状态：服务源码、优化补丁、容器版本、Git commit；
- 输入：prompt 文件、分辨率、帧数、seed、flow shift；
- 性能：warmup、每次 DiT、Decode、总请求时间、峰值显存；
- 产物：header、视频 body、日志、md5、ffprobe；
- 数值指标：PSNR、SSIM（Y/U/V/All）、必要时 LPIPS；
- 人工审核：清晰度、主体/结构、运动连续性、闪烁、颜色、纹理、音频，以及明确问题帧/时间段；
- 结论：`待审核`、`通过`、`有条件通过` 或 `拒绝`。

## 人工审核记录规则

SSIM/PSNR 仅作参考，不自动替代人工结论。审核至少检查：

1. 全片快速播放：主体、场景、运动轨迹是否正常；
2. 逐段检查：开头、主体运动、复杂纹理、转场、结尾；
3. 抽帧对比 BF16：脸/手、细线、文字、边缘、暗部、亮部；
4. 音频：爆音、断裂、明显频谱变化；
5. 发现问题时记录 `timestamp/frame/problem/severity`，不能只写“质量下降”。

严重度：`P0`=结构/主体错误或明显闪烁，`P1`=可见局部伪影/颜色异常，`P2`=轻微纹理或细节差异。

## 已登记实验

MXFP8 is an opt-in transformer feature. `FASTH3_TRANSFORMER_MXFP8=1` selects
the existing `{"transformer":{"method":"mxfp8"}}` configuration; zero or
unset keeps the BF16 path. Omni validation is separate from the V1 records
below and must retain 8 steps, tile128, sparsity0.9 and P2 multi-region.

### MXFP8-Omni-20261218-01

The Omni 5-second video-reference A/B completed with 8 steps, BF16 BSA, tile128,
sparsity0.9, P2 multi-region and NPU 4--7. All four workers logged the
310-layer online MXFP8 quantization path.

| path | DiT s | total s | peak MB | MD5 | SSIM All | PSNR |
|---|---:|---:|---:|---|---:|---:|
| BF16 control | 50.916 | 68.179 | 35494 | `8fa98a918b60151265af8bf40dfa2b3c` | 1.000000 | inf |
| MXFP8 | 42.178 | 61.207 | 38734 | `a846c0ba61dd9204920b2a901bc4e115` | 0.698208 | 18.4086 dB |

DiT reduction is **17.161%** and peak memory increases by 3.24 GB. Audio
peak levels were -0.5/-0.4 dB with no detected long silence. The worst SSIM
frame is 123 (5.125 s), score 0.551843; the full report and contact sheet are
under `bench_20261215/mx.Bl6w355b/quality/`. This is a selectable feature,
not the default path, and requires visual review before production use.

| 编号 | 配置 | DiT 中位 | SSIM All | PSNR | 产物目录 | 人工结论 |
|---|---|---:|---:|---:|---|---|
| `BF16-A10-20261217` | A1–A10，Transformer/BSA BF16 | 28.7457 s | 参考 | 参考 | `../outputs/v1_t2va_f360_4card_a10_run*.body` | 参考基线，待统一人工复核 |
| `MXFP8-20261217-01` | Transformer 全量 MXFP8，VAE 原精度 | 23.2684 s | 0.707942 vs A10 | 17.460517 dB | `../outputs/v1_t2va_f360_mxfp8_run*.body` | 待人工审核 |
| `MXFP8-20261217-02` | MLP MXFP8，100 层 | 25.9648 s | 0.716639 vs A10 | 17.955244 dB | `../outputs/MXFP8-20261217-02_run*.body` | 待人工审核 |
| `MXFP8-20261217-05` | 全量 MXFP8 + BSA pair-split + fused mask | 23.4775 s | 0.707942 | 17.460517 dB | `../outputs/MXFP8-20261217-05_run*.body` | 拒绝：未达性能/质量门槛 |
| `MXFP8-20261217-06` | 全量 MXFP8 + pair-split 两分支并行 stream | 失败 | — | — | `06_service.log` | 拒绝：AICore timeout |
| `MXFP8-20261217-07` | 全量 MXFP8 + NPU symmetric-memory AllToAll | 失败 | — | — | `07_service.log` | 拒绝：NPUSHMEM workspace 分配失败 |
| `MXFP8-20261217-09` | 全量 MXFP8 + TeaCache rel_l1=0.17 | 失败 | — | — | `09_service.log` | 拒绝：TeaCache/DLO 权重设备冲突 |
| `MXFP8-20261217-10` | 全量 MXFP8 + TeaCache rel_l1=0.17，无 DLO | 失败 | — | — | `10_service.log` | 拒绝：TeaCache破坏H3 layout metadata |

两次均用 `../run_v1_profiled.sh`、`../run_t2va.sh`、`/mnt/nvme3n1/models/FastH3-VSA-Fused/FL2VA`、v0.34 A10、卡 4–7/SP4、4 步、0.9、tile64。`../inputs/t2va_prompt_official.txt` MD5 `6b66a7eda7b0102f172e6db5a7491066`，seed 48，flow shift 12/音频 3，1344×768，24 fps，362 帧。A10 三次 MD5 均为 `b1efca75f316e15483510491ff5c541d`，指标对比 A10 run1。

### MXFP8-20261217-02

启动 JSON 和忽略层见 `02.sh`，容器量化代码 `02_mxfp8_config.py:98` 使用 substring，`02_service.log` 四个 rank 均记录 100 层（全量 310）。BSA、VAE 原精度。下表每行对应 `../headers/MXFP8-20261217-02_<run>.hdr`、`../outputs/MXFP8-20261217-02_<run>.body`、`02_<run>.json`；校验表 `02_md5.txt`，三次正式 MD5 均为 `66768e19342ea3e22c079d3b19a392be`。

| run | DiT s | 视频解码 s | 音频解码 s | 服务总计 s | 峰值 MB |
|---|---:|---:|---:|---:|---:|
| warmup 124 帧 |8.6214|3.1377|0.9696|19.185|19384|
| run1 |25.7923|7.6917|3.0057|41.350|36196|
| run2 |25.9648|7.7047|3.0041|41.512|36256|
| run3 |26.2002|7.6498|3.0039|41.860|36276|

`python3 compare.py 02`：`02_ssim.log` Y/U/V/All 0.624275/0.899256/0.903476/0.716639，`02_psnr.log` Y/U/V/平均 16.250219/31.744971/32.523219/17.955244 dB。

抽帧 `02_compare.jpg` 左 A10 右 02。`02_cut.jpg` 零起始帧 109–114：第 111 帧（4.625 s）切近景，相对 A10 晚 4 帧。6.25–7.5 s 抽帧双眼发蓝光，两版都有；近景脸型、领口和徽章有差异，未见明显主体破损。未检出 ≥0.2 s 黑屏、≥1 s 冻结或 ≥0.5 s 低于 −50 dB 的静音。01/02 音频峰值 −6.6/−7.3 dB，均待听审和连续回放。选择性量化数值改善有限，未通过保真筛选。

### BSA MXFP8/V3 探针结果

`../bsa_op_dev/bench/v3_mx_mode4.log`：实际 A5 D=128、真实 mask、logical block=64，MXFP8 QKV 量化本身约 1.12 ms；但 `quant_mode=4` 被 V3 拒绝（只允许 0–3）。改用 `quant_mode=2` 后 V3 明确要求 Q/K/V 必须是 FP4_E2M1，而不是 FP8（见 `v3_mx_mode2.log`）；`quant_mode=1` 又要求 4D FP32 dequant scale（见 `v3_fp8_mode1.log`）。因此当前源码不能把 BSA FP8 实验接入端到端，不能把失败探针伪报成性能收益。V3 源码注释同时确认 FP8 的 `blockShapeY` 必须为 256 的倍数，而本项目必须保持 logical block=64；原生 FP8 路径与当前约束不兼容。

### MXFP8-20261217-03：DLO 去噪期间驻留

与 01 相同的全量 MXFP8，`03.sh` 额外启用 `--dlo-no-use-allgather --dlo-resident-layers 50`。`03_service.log` 确认 50 个主干块驻留，0 个尾块流式加载。`../headers/MXFP8-20261217-03_<run>.hdr`、`../outputs/MXFP8-20261217-03_<run>.body`、`03_<run>.json`、`03_md5.txt`、`03_results.txt` 一一对应。

| run | DiT s | 视频解码 s | 音频解码 s | 服务总计 s | 峰值 MB |
|---|---:|---:|---:|---:|---:|
| warmup |8.7044|3.1683|0.9693|21.618|49376|
| run1 |24.8722|7.8246|3.0082|54.530|80086|
| run2 |24.9370|7.7679|3.0048|41.684|80166|
| run3 |25.2123|7.8557|3.0050|41.849|80146|

中位 24.9370 s，比 01 慢 7.17%，不采用。三次正式 MD5 均为 `db81c4323559ec5024c9217ebe5712eb`，与 01 相同，复用其抽帧判断；`03_compare.jpg`、`03_ssim.log`、`03_psnr.log` 对 A10 的 SSIM All 0.707942，PSNR 17.460517 dB。`04.sh` 保持 rank-local，在独立包副本里仅改变请求结束时的权重释放行为。原始 BF16（不是 03）`python3 kernel_budget.py ../traces` 的 199 个层间隔中 AllGather 共 1.9590 s，无并行计算的部分 0.19885 s，AllToAll 则为 2.4352 s。

### MXFP8-20261217-04：跨请求 resident 生命周期

`04.sh` 使用容器内 Python overlay，仅把 `offload_resident_layers()` 改成保留 resident 权重，其他配置与 01 完全一致。日志确认 `DLO04: retaining DiT weights across requests until backend disable`。结果：

| run | DiT s | 总计 s | 峰值 MB | MD5 |
|---|---:|---:|---:|---|
| run1 |23.0262|39.767|80146|db81c4323559ec5024c9217ebe5712eb|
| run2 |23.2459|39.943|80186|db81c4323559ec5024c9217ebe5712eb|
| run3 |23.4618|40.376|80146|db81c4323559ec5024c9217ebe5712eb|

中位 DiT `23.2459 s`，仅比 01 快 `0.0225 s / 0.10%`，显存约 80 GB；仍距离目标 `16.2179 s` 差 `7.0280 s`。全量 MXFP8 视频指标不变：SSIM All `0.707942`，PSNR 平均 `17.460517 dB`，抽帧未见主体崩坏，但有明显保真差异。因此 DLO 生命周期优化也不构成主路线。

### BSA-03 / BSA-04 算子实验

`../../bsa_op_dev/bench/bench_v3_fp4.py`，物理卡 4，真实 mask_dev0_0，随机 BF16 QKV，seed 48，D128，tile64。`v3_fp4_03.log`：MXFP4 含旋转量化 51.0253 ms，对照 BF16 pair 53.6733 ms，cos 0.968842，MAE 0.002799。`eagle_04.log`：Eagle 混合精度 tiling 失败。两者均未接入推理，无视频产物。

### MXFP8-20261217-05：端到端 BSA pair-split

`05_service.log` 确认正式请求执行 `H3 BSA pair-split fused masks active`，配置仍为 4–7/SP4/4 steps/sparsity 0.9/tile64。mask fused kernel 已通过 8 个真实 mask、1810 和 676 两种尺寸的 shared/exclusive/empty 三项逐项相等验证。产物对应 `../headers/MXFP8-20261217-05_<run>.hdr`、`../outputs/MXFP8-20261217-05_<run>.body`、`05_<run>.json`、`05_md5.txt`。

| run | DiT s | 视频解码 s | 音频解码 s | 服务总计 s | 峰值 MB | MD5 |
|---|---:|---:|---:|---:|---:|---|
| warmup 124 帧 |8.9568|3.1009|0.9695|20.239|18906|eae76ae5ecfd3a06fe9e2a9fadb74451|
| run1 |23.3017|7.7082|3.0060|39.419|44116|db81c4323559ec5024c9217ebe5712eb|
| run2 |23.4775|7.6650|3.0044|39.498|44176|db81c4323559ec5024c9217ebe5712eb|
| run3 |23.6778|7.7233|3.0042|39.731|44136|db81c4323559ec5024c9217ebe5712eb|

中位 DiT `23.4775 s`，比全量 MXFP8-01 的 `23.2684 s` 慢 `0.90%`，距离目标 `16.2179 s` 仍差 `7.2596 s`。三次视频 MD5 与 01 一致，故视频内容、SSIM/PSNR 和已保存抽帧判断一致：SSIM All `0.707942`，PSNR 平均 `17.460517 dB`；未见主体崩坏，但存在明显保真差异。正式 pair-split 没有复现微基准的 1.205x 收益，原因是端到端还包含 mask 构造、两次 BSA 调度、LSE 合并和其他阶段重叠关系；该方案拒绝。

### MXFP8-20261217-06：BSA 两分支并行失败

该实验只把 shared/exclusive 两次 BSA 放到两个 NPU stream，其他约束和 05 相同。124 帧 warmup 返回 HTTP 500，耗时 `577.490690 s`，没有视频产物。`06_service.log` 的确定性错误为：

```text
Device:3 ... The aicore execution times out
AclrtSynchronizeDeviceWithTimeout ... error code 507014
```

因此不能将 timeout 当作性能结果；并行方案拒绝并恢复默认串行 pair-split。该结果说明 A5 BSA V3 两个 kernel 不能在当前共享 Q/K/V、mask 和 stream 资源下安全并发，后续不再沿此方向强行接入。

### MXFP8-20261217-07：NPU symmetric-memory AllToAll 失败

该实验保持 4–7/SP4/4 steps/sparsity 0.9/tile64，全量 Transformer MXFP8，关闭 BSA pair-split，仅启用 `--enforce-eager --ulysses-a2a-permute`。124 帧 warmup 成功：总耗时 `21.509126 s`，MD5 `ad4c7ab960d0413acb85d01c669ddff5`。362 帧正式请求在进入首个正式形状时返回 HTTP 500，耗时 `1.611711 s`，无正式视频。

错误是确定性的 NPUSHMEM 对称 workspace 申请失败：

```text
RuntimeError: shmem_malloc return nullptr with size 1207959552
ERR02006 DIST memory error
```

因此 07 没有有效 DiT 性能结果。此前独立 microbenchmark 已得到同样的 `1,207,959,552 B` 分配失败；该路径需要约 1.2 GB 单块 symmetric workspace，而当前 A5 NPUSHMEM 分配器不接受，不能把 AllToAll 优化接入正式服务。

### MLP fused grouped-matmul probe-08

为避免把不兼容的 ATB 算子直接接入视频服务，先在物理卡 4、`M=4096,K=5376,N=28672` 上进行算子探针，代码：`../../bsa_op_dev/bench/bench_gmm_swiglu.py`，日志：`../../bsa_op_dev/bench/gmm_swiglu_08.log`、`gmm_swiglu_08_fp8.log`、`gmm_swiglu_08_fp8b.log`。

结果：当前 `npu_grouped_matmul_swiglu_quant_v2` 调用均在 workspace size 校验失败，错误为：

```text
Invalid_Argument_Tensor_Dtype: output ... DT_UINT8 / DT_INT32
It should be {DT_INT8, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2, DT_HIFLOAT8}
```

已尝试 `quant_dtype=0`、`quant_dtype=3`、`dequant_dtype=1`，仍分别得到 UINT8/INT32 输出 dtype 错误；当前接口要求的量化权重、weight scale、输出 dtype 组合与 MXFP8 在线 Linear 的 `npu_quant_matmul` 合约不一致。作为对照，普通 `npu_quant_matmul` 在同一探针形状约 `1.72 ms`，但只完成单 GEMM，不包含 SwiGLU。该 fused 算子尚未具备可验证的数值输出，未接入正式 4 卡服务，也没有视频产物或性能结论。

#### grouped SwiGLU 合约复核（2026-12-17 19:34）

根据容器内 `mindiesd.layers.moe.moe_mlp.w8a8_mxfp8_apply_mlp` 的真实调用方式修正了探针：输入使用 `npu_dynamic_mx_quant` 生成的 MXFP8 activation 和 `[M, K/32/2, 2]` scale；权重 scale 调整为算子要求的 `[E, K/32/2, N, 2]`；显式传入 `dequant_mode=2`、`quant_mode=2`、`dequant_dtype=torch.float32`、`quant_dtype=torch.float8_e4m3fn` 以及 E8M0 scale dtype。A5 实测成功：

```text
fused_ms 1.731172 ms
out_shapes [(4096, 14336), (4096, 224, 2)]
```

这证明 fused SwiGLU 的 MXFP8 输入/输出 contract 可以在 A5 上成立；输出为 FP8 `M x (N/2)` 和 E8M0 scale，仍需实现与当前 BF16 `SiluAndMul + fc2` 的数值等价桥接，并测量第二个 down projection，才可接入生产。当前没有把该 1.73 ms 单算子结果当作端到端收益，也没有生成正式视频。

补充的 `npu_quant_matmul_all_to_all` 探针 `../../bsa_op_dev/bench/bench_qmm_a2a.py` 也未形成可用路径：INT8 KC 模式被 A5 拒绝为不支持 dtype；改用 MXFP8 输入后，独立 torchrun 进程的 HCCL group 返回 `Invalid device ID`。该算子要求由服务的 HCCL 初始化流程创建并绑定 group，不能从普通独立脚本伪造 benchmark。日志为 `../../bsa_op_dev/bench/qmm_a2a_08.log` 和 `qmm_a2a_08_mxfp8.log`。

### MXFP8-20261217-09：TeaCache/DLO 冲突

启动参数为 `--cache-backend tea_cache --cache-config '{"rel_l1_thresh":0.17}'`，MiniMax-H3 的容器代码确实提供了 `MiniMaxH3DiTModel` 专用 TeaCache 系数和默认阈值。124 帧 warmup 返回 HTTP 500，耗时 `6.285594 s`，没有视频产物。四个 rank 的确定性错误为：

```text
Expected all tensors to be on the same device, but got x2 is on cpu,
different from other tensors on npu
when checking wrapper__npu_quant_matmul
```

该错误发生在 MXFP8 Linear 的 `npu_quant_matmul`，说明 TeaCache hook 的执行/跳过路径与当前 DLO 权重 placeholder/streaming 生命周期不兼容。没有产生性能、质量或视频结论，实验拒绝，不再用该组合推理。

### MXFP8-20261217-10：无 DLO TeaCache

10 已改为 `FASTH3_DISABLE_DLO=1`，服务最终启动并返回 health，但 124 帧 warmup 仍返回 HTTP 500，耗时 `6.156400 s`，没有视频产物。确定性错误为：

```text
RuntimeError: VSA-H3 prefix segments sum to 0, target starts at 951
```

TeaCache hook 改变了 H3 transformer 的输入/layout metadata，使 FASTVIDEO_VSA 收到空 prefix segments；因此该组合不能接入 H3 layout。没有正式 DiT、MD5、SSIM/PSNR 或抽帧结果，已停止服务并拒绝。

## 当前实验产物

`MXFP8-20261217-01`：

- 配置：`{"transformer":{"method":"mxfp8"}}`；
- 约束：device 4–7、SP=4、4 steps、sparsity=0.9、logical block=64；
- headers：`../headers/v1_4card_mxfp8_warmup.hdr`、`../headers/v1_t2va_f360_mxfp8_run{1,2,3}.hdr`；
- outputs：`../outputs/v1_t2va_f360_mxfp8_run{1,2,3}.body`；
- service log：`../logs/omni_service_v1_4card_mxfp8.log`；
- 三次 MD5：`db81c4323559ec5024c9217ebe5712eb`；
- DiT：`23.0915 / 23.2684 / 23.5102 s`；
- 总请求：`43.297 / 38.362 / 41.088 s`；
- 峰值显存：`40376 / 40436 / 40396 MB`；
- MXFP8 vs A10：`SSIM Y=0.609520, U=0.901296, V=0.908278, All=0.707942`；
- 视频规格：H264 1344x768、24 fps、362 frames；AAC 32 kHz、2 channels；
- PSNR Y/U/V/平均：15.750342 / 31.653838 / 32.462156 / 17.460517 dB。逐帧结果：`01_psnr.log`、`01_ssim.log`。
- `01_compare.jpg` 左 A10、右 MXFP8，零起始帧 66、106–109、180、240、361。4.46 s 第 107 帧 A10 已切近景，MXFP8 在第 108 帧（4.50 s）切换，符合提示词。舰队布局、构图和脸部细节不同。7.5 s 蓝眼偏自发光，两版都有。抽帧未见明显主体崩坏；未检出 ≥0.2 s 黑屏或 ≥1 s 冻结。未听审音频，短时闪烁需回放。待人工审核。

