# PROJECT_PROFILE: FastH3 A5

## 平台与硬件
- 平台/架构：A5（`Ascend950DT`）
- 设备数量：4 卡（NPU 4–7）与 8 卡（NPU 0–7）
- 镜像：`quay.io/ascend/vllm-omni:v0.34.0-a5`
- 依赖：torch 2.10.0+cpu / torch_npu 2.10.0.post7 / mindiesd 3.3.0 / CANN 9.3.0

## 模型与任务矩阵
| 配置 | 模型/版本 | 任务 | 精度/量化 | 组件 |
| --- | --- | --- | --- | --- |
| v1 | FastH3-VSA-Fused/FL2VA | t2va, fl2va | BF16 或 MXFP8 | official VAE 或 LightVAE |
| omni | FastH3-Omni-8-Step-Fused/Ref2VA | ref2va（3图/音视频） | BF16 或 MXFP8 | official VAE 或 LightVAE |

## 性能指标定义
- 固定列：`task, steps, duration, 权重, resolution, step_s, diffuse_s, encode_prompt_s, visual_cond_s, video_decode_s, audio_other_s, e2e_s`
- e2e 使用 `x-inference-time-s`；wall/peak memory/headers 保留在原始数据
- warmup 不计入正式统计；每次请求一行

## 精度与质量合同
- 默认档：BF16 + official VAE + `H3_LOSSY_OPT=0`
- 极速档：MXFP8 + LightVAE + `H3_LOSSY_OPT=1`
- 校验：ffprobe 规格、MD5、必要 SSIM/PSNR、音频 PCM/帧数

## 算子与依赖
- QTrim：预编译 `queue.so`/`trim.so` + 源码
- Triton kernels：`h3_fused_layout`、`bsa_pair`、`h3_head_chunk_overlap`、`fused_qk_norm_rope`
- 外部算子：`torch.ops.mindiesd.block_sparse_attention`、`npu_grouped_matmul_swiglu_quant_v2` 等

## 目录与项目映射
- 基线：`01-baseline/`
- 分析：`02-analysis/`
- 实验：`03-experiments/`
- 最新：`04-latest/`
- 代码：`05-code/`
- 算子：`06-operators/`
- 基准：`07-benchmarks/`
- 经验：`08-experience/`
