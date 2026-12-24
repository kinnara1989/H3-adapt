# Constraints and contracts

## 硬件与平台
- 平台：A5（当前设备 `Ascend950DT`）
- 镜像：`quay.io/ascend/vllm-omni:v0.34.0-a5`
- 8 卡 DLO 需要 host locked/pinned memory；容器需 `--ulimit memlock=-1:-1`（或 root 内 `ulimit -l unlimited`）

## 生产合同
- V1：4 steps，tile64，sparsity 0.9，T2VA/FL2VA
- Omni：8 steps，tile128，sparsity 0.9，ref_keep_rate 0.1，P2 multi-region，Ref2VA
- 分辨率 1344×768，fps 24，帧数 124/243/362
- 默认路径：BF16 + official VAE，`H3_LOSSY_OPT` 默认关闭
- 极速路径：MXFP8 + LightVAE + `H3_LOSSY_OPT=1`

## 精度/质量边界
- 默认路径不得无故降精度；任何有损优化必须显式开关并单独记录精度/画质影响
- LightVAE 与官方 VAE 非 bit-exact（官方文档说明）
- VAE stack_tiling 非 bitwise（历史视频 SSIM≈0.9854，音频 PCM 一致）
- Audio VAE encode 保持 FP32；仅 `dec_in_proj` + `decoder` 可在 `H3_LOSSY_OPT=1` 下转 BF16
- 旧 `FASTH3_*` / `MINIMAX_H3_*` 环境变量不再读取；vllm-omni 原生已支持的参数不再自定义 env 重复包装

## 清理/交付边界
- 内部归档（本目录）包含失败实验、内部路径、原始数据；外部 `deliver/` 只保留部署所需内容
- 清理后生产快照与清理前快照均保留；不覆盖历史快照
