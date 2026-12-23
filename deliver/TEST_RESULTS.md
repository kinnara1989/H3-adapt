# 4-card cleanup regression results (2026-12-23)

测试环境：A5 平台（Ascend950DT），NPU `4,5,6,7`，4 卡，SP=4，镜像 `quay.io/ascend/vllm-omni:v0.34.0-a5`。

档位：

- `default`: BF16 + 官方 VAE，`H3_LOSSY_OPT=0`
- `fastest`: MXFP8 + LightVAE，`H3_LOSSY_OPT=1`

每类配置先对每个场景做 124 帧 warmup，再测 5s/124、10s/243、15s/362；请求参数与既有基线一致（1344x768、24fps、seed 48、flow_shift 12.0、V1 4 steps / Omni 8 steps、sparsity 0.9）。

> 表内 `encode_prompt_s=0.000` 为 warmup 后 prompt cache 命中；`video_decode_s` 在 preencode/streaming decode 路径 header 无独立字段，记为 `N/A`，`audio_other_s` 为 e2e 扣除其它阶段的剩余开销（含音频 decode/封装/队列等）。


## 默认配置：BF16 + 官方 VAE

| task | steps | duration | 权重 | resolution | step_s | diffuse_s | encode_prompt_s | visual_cond_s | video_decode_s | audio_other_s | e2e_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t2va | 4 | 5s | V1 | 1344x768 | 1.998 | 7.994 | 0.000 | 0.002 | N/A | 3.625 | 11.621 |
| t2va | 4 | 10s | V1 | 1344x768 | 4.221 | 16.882 | 0.000 | 0.003 | N/A | 7.273 | 24.158 |
| t2va | 4 | 15s | V1 | 1344x768 | 7.208 | 28.832 | 0.000 | 0.002 | N/A | 10.780 | 39.614 |
| fl2va | 4 | 5s | V1 | 1344x768 | 2.499 | 9.994 | 0.771 | 0.008 | N/A | 3.655 | 14.429 |
| fl2va | 4 | 10s | V1 | 1344x768 | 5.043 | 20.171 | 0.772 | 0.008 | N/A | 7.330 | 28.281 |
| fl2va | 4 | 15s | V1 | 1344x768 | 8.377 | 33.508 | 0.878 | 0.008 | N/A | 10.845 | 45.239 |
| Omni（3图） | 8 | 5s | Omni | 1344x768 | 3.736 | 29.888 | 0.000 | 0.036 | N/A | 3.753 | 33.676 |
| Omni（3图） | 8 | 10s | Omni | 1344x768 | 6.927 | 55.413 | 0.000 | 0.039 | N/A | 7.647 | 63.099 |
| Omni（3图） | 8 | 15s | Omni | 1344x768 | 10.928 | 87.427 | 0.000 | 0.040 | N/A | 11.258 | 98.725 |
| Omni（视频+音频） | 8 | 5s | Omni | 1344x768 | 5.818 | 46.543 | 0.000 | 0.065 | N/A | 3.679 | 50.287 |
| Omni（视频+音频） | 8 | 10s | Omni | 1344x768 | 9.973 | 79.784 | 1.203 | 2.008 | N/A | 7.705 | 90.701 |
| Omni（视频+音频） | 8 | 15s | Omni | 1344x768 | 13.913 | 111.303 | 0.000 | 0.080 | N/A | 11.248 | 122.631 |

## 极速配置：MXFP8 + LightVAE + H3_LOSSY_OPT=1

| task | steps | duration | 权重 | resolution | step_s | diffuse_s | encode_prompt_s | visual_cond_s | video_decode_s | audio_other_s | e2e_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t2va | 4 | 5s | V1 | 1344x768 | 1.464 | 5.855 | 0.000 | 0.002 | N/A | 1.028 | 6.885 |
| t2va | 4 | 10s | V1 | 1344x768 | 3.223 | 12.891 | 0.000 | 0.003 | N/A | 1.901 | 14.794 |
| t2va | 4 | 15s | V1 | 1344x768 | 5.749 | 22.996 | 0.000 | 0.003 | N/A | 2.851 | 25.850 |
| fl2va | 4 | 5s | V1 | 1344x768 | 1.874 | 7.496 | 0.577 | 0.009 | N/A | 1.084 | 9.166 |
| fl2va | 4 | 10s | V1 | 1344x768 | 3.965 | 15.861 | 0.580 | 0.009 | N/A | 1.992 | 18.442 |
| fl2va | 4 | 15s | V1 | 1344x768 | 6.880 | 27.522 | 0.686 | 0.009 | N/A | 2.909 | 31.126 |
| Omni（3图） | 8 | 5s | Omni | 1344x768 | 3.018 | 24.142 | 0.000 | 0.038 | N/A | 1.173 | 25.354 |
| Omni（3图） | 8 | 10s | Omni | 1344x768 | 5.719 | 45.753 | 0.000 | 0.041 | N/A | 2.281 | 48.075 |
| Omni（3图） | 8 | 15s | Omni | 1344x768 | 9.063 | 72.505 | 0.000 | 0.040 | N/A | 3.274 | 75.819 |
| Omni（视频+音频） | 8 | 5s | Omni | 1344x768 | 4.652 | 37.219 | 0.000 | 0.063 | N/A | 1.111 | 38.393 |
| Omni（视频+音频） | 8 | 10s | Omni | 1344x768 | 8.222 | 65.775 | 1.462 | 2.043 | N/A | 2.364 | 71.643 |
| Omni（视频+音频） | 8 | 15s | Omni | 1344x768 | 11.730 | 93.837 | 0.000 | 0.078 | N/A | 3.118 | 97.033 |

## 媒体/效果校验

- 24/24 请求 HTTP 200。
- 全部输出 ffprobe 校验通过：`1344x768`、`24fps`、实际帧数 `124/243/362`、AAC 32kHz 双声道音轨；详见 `test_results/media_checks.tsv`。
- 极速 Omni 3 图 10s 输出 MD5 `8181ba4b7485518666e81a94a5e8371b`，与旧稳定参考 MD5 一致。
- 启动日志确认默认路径为官方 decoder；极速路径为 `Loaded H3 Lite video decoder` + `Per-component quantization: {'transformer': 'mxfp8'}`；V1 自动 tile64 / Omni 自动 tile128、uneven/QTrim 调度正常。


原始明细：`test_results/performance_all.tsv`、`test_results/media_checks.tsv`、`test_results/details.json`。
