# Latest production configuration

## 档位矩阵

| 档位 | DiT | 视频 VAE | 音频 VAE decode | `H3_LOSSY_OPT` |
| --- | --- | --- | --- | --- |
| 默认（default） | BF16 | 官方 VAE | FP32 | 0 / unset |
| 极速（fastest） | MXFP8（原生 `--diffusion-quantization-config`） | LightVAE（原生 `--additional-config`） | BF16（仅 dec_in_proj/decoder） | 1 |

## 固定合同
- V1：4 steps，tile64，sparsity0.9，T2VA/FL2VA
- Omni：8 steps，tile128，sparsity0.9，ref_keep0.1，P2 multi-region，Ref2VA
- 固定生产选择：`P2_TILE_SHAPE=auto`、`POOL3=0`、`TILE_ORDER=thw`
- 自动启用：resident VAE、prepared/prompt/media cache、parallel cond noise、QTrim（Omni tile128）、BSA pair（V1 tile64）、head-chunk/uneven 自动 plan、MXFP8 fused FFN/shared quant（仅 MXFP8）
- 仅 opt-in 有损：VAE stack_tiling + audio decode BF16 = `H3_LOSSY_OPT=1`

## 环境
- A5（Ascend950DT），镜像 `quay.io/ascend/vllm-omni:v0.34.0-a5`
- 8 卡必须解除 memlock：`--ulimit memlock=-1:-1` 或容器内 `ulimit -l unlimited`
- vllm-omni 基线 commit `06a28821a7f72bdb436c3df656b10f67fded0846`

## 交付
- 外部交付：`../deliver/`（README、patch、QTrim .so、tools、source、TEST_RESULTS）
- 内部归档：本目录 `optimization-archive/`
