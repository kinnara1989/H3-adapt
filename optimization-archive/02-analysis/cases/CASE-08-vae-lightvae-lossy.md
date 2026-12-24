# CASE-08：VAE resident / official VAE / LightVAE / 有损开关

## 1. 问题
VAE decode 与封装在部分场景占端到端 4–12s；需要在**默认精度路径**和**极速有损路径**之间清晰分层。

## 2. 方案分层

| 能力 | 默认档 | 极速档 | 机制/开关 |
|---|---|---|---|
| 视频 VAE 权重常驻 | ✅ | ✅ | 代码自动，无 env |
| LightVAE 12层 decoder | ❌（official） | ✅ | 原生 `--additional-config '{"lightvae_decoder_path":"..."}'` |
| VAE 多 tile 合并解码 | ❌ | ✅ | `H3_LOSSY_OPT=1` |
| Audio decoder BF16 | ❌（FP32） | ✅ | `H3_LOSSY_OPT=1`，仅 dec_in_proj/decoder |
| Audio encoder | FP32 | FP32 | 始终 FP32 |
| 缓存/并行噪声/预热 | ✅ | ✅ | 代码自动 |

## 3. Before/After 配置与代码

**Before**：
```bash
export MINIMAX_H3_VAE_RESIDENT=1
export FASTH3_VAE_STACK_TILING=1
export FASTH3_AUDIO_VAE_BF16=1
export FASTH3_LIGHTVAE_PATH=/path/to/lightvae.safetensors
```

**After**：
```bash
# LightVAE 使用 vllm-omni 原生参数
--additional-config '{"lightvae_decoder_path":"/path/to/lightvae.safetensors"}'
# 有损优化统一开关（默认关闭）
export H3_LOSSY_OPT=1
```
```python
# vae.py
if decoder_path is None and os.environ.get("H3_LOSSY_OPT", "0") == "1":
    self.remote.model.stack_tiling = True

self.decode_dtype = (
    torch.bfloat16 if os.environ.get("H3_LOSSY_OPT", "0") == "1" else torch.float32
)
```

![VAE/audio lossy effect](../figures/vae_lossy_audio.svg)

## 4. 精度与数据
- **LightVAE**：与官方 decoder 不是 bit-exact，官方文档明确说明；极速档显式选择。
- **VAE stack_tiling**：非 bitwise；历史观测视频 SSIM≈0.9854，音频 PCM 一致；4 卡 T2VA 362f 约省 0.2s VAE decode（~8% VAE / ~1% E2E）。
- **Audio BF16**：仅 `dec_in_proj`+`decoder`；encoder 始终 FP32；audio decode 阶段从约 0.9/2.0/3.0s 降至约 0.04/0.07/0.08s（典型 warm 请求）。
- **默认档**：`H3_LOSSY_OPT` 不设置/0，保持 official VAE + FP32 audio decode。
- 4/8 卡默认/极速输出媒体校验见 `04-latest/performance-summary.md`（全 1344×768/24fps/正确帧数/AAC）。

## 5. 代码/文档入口
- 代码：`05-code/production/changed-files/vllm_omni/diffusion/models/minimax_h3/vae.py`、`pipeline_minimax_h3.py`
- 部署指导：`../deliver/README.md`
- 清理决策：`02-analysis/source-reports/CLEANUP_CHECKLIST.md`


## 6. 已清理/未采用 VAE 实验
- `FASTH3_VAE_DECODE_BATCH`：temporal clip batch>1 实测更慢，清理。
- `FASTH3_VAE_DECODE_OVERLAP`：audio side stream overlap 未采用，清理（及 chunked_video callable waveform）。
- `FASTH3_VIDEO_VAE_FP16`：仅 NVFP4 替换 decoder 使用，清理。
- `FASTH3_AUDIO_SHARD` / `AUDIO_SHARD_CTX`：当前 overlay 无读取（仅历史 patch/脚本残留），清理。
- `H3_VAE_XEFMHA`/`H3_VAE_COMPILE`/`H3_VAE_FP16_WEIGHTS`：XPU-only，清理。
