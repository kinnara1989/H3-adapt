# Regression matrix

## 档位
- default：BF16 + official VAE + `H3_LOSSY_OPT=0`
- fastest：MXFP8 + LightVAE + `H3_LOSSY_OPT=1`

## 场景与时长
| 模型 | task | 场景 | 时长/帧数 |
| --- | --- | --- | --- |
| V1 (4 steps, tile64, sparsity0.9) | t2va | 文生视频+音频 | 5s/124, 10s/243, 15s/362 |
| V1 | fl2va | 首帧图生视频+音频 | 5s/124, 10s/243, 15s/362 |
| Omni (8 steps, tile128, sparsity0.9) | ref2va | 3 图参考 `img_base` | 5s/124, 10s/243, 15s/362 |
| Omni | ref2va | 音视频参考 `va_base` | 5s/124, 10s/243, 15s/362 |

## 配置与卡数
- 4 卡：NPU 4,5,6,7；SP=4
- 8 卡：NPU 0..7；SP=8
- 分辨率 1344x768，24fps，seed 48，flow_shift 12.0；V1 4 steps / Omni 8 steps；sparsity 0.9；`preencode_mp4=true`

## 采集字段
- 性能表：`task steps duration 权重 resolution step_s diffuse_s encode_prompt_s visual_cond_s video_decode_s audio_other_s e2e_s`
- 原始：headers、requests.log、service.log、output mp4、MD5/ffprobe、phase/config
- warmup 不计入；每个 scenario 先 124 帧 warmup

## 结果文件
- 4 卡：`performance-4card` 对应 `performance_default.tsv`/`performance_fastest.tsv`/`performance_all.tsv`；媒体校验 `media-checks*.tsv`
- 8 卡：`performance_8card_*.tsv`；媒体校验 `media_checks_8card.tsv`
- 原始 headers/logs：`03-experiments/raw-cleanup-4card/`、`raw-cleanup-8card/`
- 汇总说明：`04-latest/performance-summary.md`
