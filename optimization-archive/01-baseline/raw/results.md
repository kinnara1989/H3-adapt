# FastH3-Omni 服务性能实验报告

> 生成时间：2026-12-15T07:42:53Z　|　报告文件：`/mnt/nvme3n1/w00889129/H3-case/bench_20261215/results.md`

## 0. 实验概要

| 项目 | 值 |
|---|---|
| 服务 | `fasth3-omni`（容器 `fasth3-omni`，Ascend 950DT ×4，`--usp 4`） |
| 接口 | `POST /v1/videos/sync`（同步返回 mp4；性能指标在响应头） |
| 模型 | `/mnt/nvme3n1/models/FastH3-Omni-8-Step-Fused/Ref2VA`（`--task-type ref2va`） |
| 版本 | vLLM 0.34.0 / vLLM-Omni 0.34.0+npu / torch 2.10.0+cpu / torch_npu 2.10.0.post7 / mindiesd 3.3.0 / CANN 9.3.0 / 驱动 25.6.rc3.1 |
| 注意力 | `--diffusion-attention-backend FASTVIDEO_VSA --fastvideo-vsa-sparsity 0.9`（tile=128，A5 路径） |
| 请求总数 | 6（全部 HTTP 200，全部产出可播放 mp4） |
| 指标来源 | 响应头 `X-Inference-Time-S` / `X-Stage-Durations` / `X-Peak-Memory-MB` / `X-Request-Id` / `X-Model` |
| 执行方式 | 串行，一次一个请求（服务端 `queue_wait_ms` < 1.1 ms） |

## 1. 实验设计

### 1.1 固定参数

| 参数 | 值 |
|---|---|
| prompt | 1408 个 ASCII 英文字符（`inputs/prompt_1408.txt`） |
| prompt sha256 | `9cddefaa9995aecf9729c5948fba0427c331e1c2ed33b4b686b83f19b97a8ea8` |
| 输出分辨率 | 1344 × 768 |
| fps | 24 |
| num_inference_steps | 8 |
| guidance_scale / true_cfg_scale | 1.0 / 1.0 |
| seed | 48 |
| flow_shift / audio_flow_shift | 12.0 / 3.0 |
| num_frames | 124 / 243 / 362（17n+5 网格；362 = 15 s 上限，24 fps 下 15.08 s） |

### 1.2 两种输入

| 输入 | 素材 | 规格 |
|---|---|---|
| A（`va`） | `inputs/reference_video.mp4` + `inputs/reference_audio.mp3` | 视频 1920×1080 / 145 帧 / 6.04 s / h264；音频 44.1 kHz / 双声道 / 8.52 s / mp3 |
| B（`img`） | `inputs/image_ref_1.png` ~ `image_ref_3.png` | 3 张 1920×1080 RGB PNG（取自参考视频 1 s / 3 s / 5 s 帧） |

请求参数：`extra_params={"task":"ref2va","audio_flow_shift":3.0}`（A）、`{"task":"ref2va"}`（B，服务端按 `ref2va-image` 变体路由）。

## 2. 结果总览

| # | 输入 | num_frames | 视频时长 | HTTP | X-Inference-Time-S | 端到端 wall (s) | X-Peak-Memory-MB | diffuse (s) | 其它阶段合计 (s) | 输出大小 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 参考视频+音频 | 124 | 5.175 s | 200 | 71.891 | 71.929 | 20010 | 53.317 | 18.574 | 8.36 MB |
| 2 | 参考视频+音频 | 243 | 10.125 s | 200 | 115.342 | 115.382 | 20436 | 91.344 | 23.998 | 17.17 MB |
| 3 | 参考视频+音频 | 362 | 15.083 s | 200 | 156.682 | 156.730 | 20878 | 128.771 | 27.911 | 26.04 MB |
| 4 | 3 张 1920x1080 图片 | 124 | 5.175 s | 200 | 42.884 | 43.081 | 20012 | 34.333 | 8.551 | 8.15 MB |
| 5 | 3 张 1920x1080 图片 | 243 | 10.125 s | 200 | 75.062 | 75.264 | 20438 | 62.448 | 12.614 | 16.40 MB |
| 6 | 3 张 1920x1080 图片 | 362 | 15.083 s | 200 | 116.880 | 117.087 | 20882 | 100.060 | 16.820 | 23.64 MB |

> `X-Inference-Time-S` 与 `X-Stage-Durations`、`X-Peak-Memory-MB` 均为服务端响应头原值；`端到端 wall` 为客户端 `date +%s.%N` 计时，比 `X-Inference-Time-S` 大 0.04–0.21 s（连接、传输与落盘开销）。

### 2.1 归一化指标

| 输入 | num_frames | 总耗时 / 帧 | diffuse / 帧 | 相对 124 帧耗时 |
|---|---:|---:|---:|---:|
| 参考视频+音频 | 124 | 579.8 ms | 430.0 ms | 1.00× |
| 参考视频+音频 | 243 | 474.7 ms | 375.9 ms | 1.60× |
| 参考视频+音频 | 362 | 432.8 ms | 355.7 ms | 2.18× |
| 3 张 1920x1080 图片 | 124 | 345.8 ms | 276.9 ms | 1.00× |
| 3 张 1920x1080 图片 | 243 | 308.9 ms | 257.0 ms | 1.75× |
| 3 张 1920x1080 图片 | 362 | 322.9 ms | 276.4 ms | 2.73× |

### 2.2 两种输入对比（同帧数）

| num_frames | 参考视频+音频 (s) | 3 张图片 (s) | 差值 | 差值比例 |
|---:|---:|---:|---:|---:|
| 124 | 71.891 | 42.884 | +29.007 | +67.6% |
| 243 | 115.342 | 75.062 | +40.280 | +53.7% |
| 362 | 156.682 | 116.880 | +39.802 | +34.1% |

## 3. 每个请求的响应头（性能原始值）

> 下表为 `curl -D` 抓到的原始响应头，仅保留状态行、`X-*` 性能字段与 `content-*`；`100 Continue` 为 multipart 上传的中间响应。

### 3.1 `va_f124` — 参考视频+音频，num_frames=124

```http
HTTP/1.1 100 Continue
HTTP/1.1 200 OK
x-request-id: video_sync-be6c1834c1d5969e
x-model: fasth3-omni
x-inference-time-s: 71.891
x-stage-durations: {"MiniMaxH3Pipeline.encode_prompt":1.1352485079551116,"MiniMaxH3Pipeline._encode_local_media":7.237204403034411,"MiniMaxH3Pipeline.diffuse":53.316747836070135,"MiniMaxH3Pipeline.video_vae.decode_latent":2.7228730890201405,"MiniMaxH3Pipeline.audio_vae.decode_latent":0.909315899014473,"MiniMaxH3Pipeline.decode":4.7420582009945065,"queue_wait_ms":0.34312193747609854,"stage_0_gen_ms":70966.99595300015}
x-peak-memory-mb: 20010.000
content-length: 8765808
content-type: video/mp4
```

### 3.2 `va_f243` — 参考视频+音频，num_frames=243

```http
HTTP/1.1 100 Continue
HTTP/1.1 200 OK
x-request-id: video_sync-a562255008964628
x-model: fasth3-omni
x-inference-time-s: 115.342
x-stage-durations: {"MiniMaxH3Pipeline.encode_prompt":1.2220220310846344,"MiniMaxH3Pipeline._encode_local_media":8.050752436975017,"MiniMaxH3Pipeline.diffuse":91.34372943395283,"MiniMaxH3Pipeline.video_vae.decode_latent":5.198052886058576,"MiniMaxH3Pipeline.audio_vae.decode_latent":2.0245205130195245,"MiniMaxH3Pipeline.decode":8.36651643004734,"queue_wait_ms":1.0762540623545647,"stage_0_gen_ms":114582.218828029}
x-peak-memory-mb: 20436.000
content-length: 18008419
content-type: video/mp4
```

### 3.3 `va_f362` — 参考视频+音频，num_frames=362

```http
HTTP/1.1 100 Continue
HTTP/1.1 200 OK
x-request-id: video_sync-94d07c7b36eb0b60
x-model: fasth3-omni
x-inference-time-s: 156.682
x-stage-durations: {"MiniMaxH3Pipeline.encode_prompt":1.1907104349229485,"MiniMaxH3Pipeline._encode_local_media":8.052546862978488,"MiniMaxH3Pipeline.diffuse":128.7709030030528,"MiniMaxH3Pipeline.video_vae.decode_latent":7.785962583031505,"MiniMaxH3Pipeline.audio_vae.decode_latent":3.0061625010566786,"MiniMaxH3Pipeline.decode":11.877105485997163,"queue_wait_ms":0.32721192110329866,"stage_0_gen_ms":155582.4316140497}
x-peak-memory-mb: 20878.000
content-length: 27300449
content-type: video/mp4
```

### 3.4 `img_f124` — 3 张 1920x1080 图片，num_frames=124

```http
HTTP/1.1 100 Continue
HTTP/1.1 200 OK
x-request-id: video_sync-822fcc7aec8d3fa6
x-model: fasth3-omni
x-inference-time-s: 42.884
x-stage-durations: {"MiniMaxH3Pipeline.encode_prompt":1.2854653269750997,"MiniMaxH3Pipeline._encode_local_media":1.3160613999934867,"MiniMaxH3Pipeline.diffuse":34.333062412100844,"MiniMaxH3Pipeline.video_vae.decode_latent":2.733029145980254,"MiniMaxH3Pipeline.audio_vae.decode_latent":0.909380499040708,"MiniMaxH3Pipeline.decode":4.66331832902506,"queue_wait_ms":0.36366190761327744,"stage_0_gen_ms":42435.28337916359}
x-peak-memory-mb: 20012.000
content-length: 8548514
content-type: video/mp4
```

### 3.5 `img_f243` — 3 张 1920x1080 图片，num_frames=243

```http
HTTP/1.1 100 Continue
HTTP/1.1 200 OK
x-request-id: video_sync-a4ef7c1e23ec584d
x-model: fasth3-omni
x-inference-time-s: 75.062
x-stage-durations: {"MiniMaxH3Pipeline.encode_prompt":1.2540198389906436,"MiniMaxH3Pipeline._encode_local_media":1.3097462770529091,"MiniMaxH3Pipeline.diffuse":62.447533475002274,"MiniMaxH3Pipeline.video_vae.decode_latent":5.198486818000674,"MiniMaxH3Pipeline.audio_vae.decode_latent":2.020631107967347,"MiniMaxH3Pipeline.decode":8.256774891982786,"queue_wait_ms":0.3655720502138138,"stage_0_gen_ms":74333.50226387847}
x-peak-memory-mb: 20438.000
content-length: 17195108
content-type: video/mp4
```

### 3.6 `img_f362` — 3 张 1920x1080 图片，num_frames=362

```http
HTTP/1.1 100 Continue
HTTP/1.1 200 OK
x-request-id: video_sync-8870f37cd94063e1
x-model: fasth3-omni
x-inference-time-s: 116.880
x-stage-durations: {"MiniMaxH3Pipeline.encode_prompt":1.2505153570091352,"MiniMaxH3Pipeline._encode_local_media":1.3054172809934244,"MiniMaxH3Pipeline.diffuse":100.06011641398072,"MiniMaxH3Pipeline.video_vae.decode_latent":7.7278399870265275,"MiniMaxH3Pipeline.audio_vae.decode_latent":3.0044000040506944,"MiniMaxH3Pipeline.decode":11.822826383984648,"queue_wait_ms":0.30825205612927675,"stage_0_gen_ms":115800.25894299615}
x-peak-memory-mb: 20882.000
content-length: 24789174
content-type: video/mp4
```

## 4. 阶段耗时分解（来自 `X-Stage-Durations`）

| 请求 | encode_prompt | _encode_local_media | diffuse | video_vae.decode_latent | audio_vae.decode_latent | decode | stage_0_gen_ms | queue_wait_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `va_f124` | 1.135 | 7.237 | 53.317 | 2.723 | 0.909 | 4.742 | 70967.0 | 0.343 |
| `va_f243` | 1.222 | 8.051 | 91.344 | 5.198 | 2.025 | 8.367 | 114582.2 | 1.076 |
| `va_f362` | 1.191 | 8.053 | 128.771 | 7.786 | 3.006 | 11.877 | 155582.4 | 0.327 |
| `img_f124` | 1.285 | 1.316 | 34.333 | 2.733 | 0.909 | 4.663 | 42435.3 | 0.364 |
| `img_f243` | 1.254 | 1.310 | 62.448 | 5.198 | 2.021 | 8.257 | 74333.5 | 0.366 |
| `img_f362` | 1.251 | 1.305 | 100.060 | 7.728 | 3.004 | 11.823 | 115800.3 | 0.308 |

> `decode` = `video_vae.decode_latent` + `audio_vae.decode_latent` + 封装开销；`stage_0_gen_ms` 是引擎侧该请求的生成总时长（毫秒）。

## 5. 产物校验（ffprobe）

| 文件 | 分辨率 | 帧率 | 帧数 | 时长 | 音频 | 大小 | sha256（前 12 位） |
|---|---|---|---:|---:|---|---:|---|
| `outputs/va_f124.mp4` | 1344×768 | 24/1 | 124 | 5.175 s | aac 32000 Hz / 2 ch | 8.36 MB | `66b94c21718c` |
| `outputs/va_f243.mp4` | 1344×768 | 24/1 | 243 | 10.125 s | aac 32000 Hz / 2 ch | 17.17 MB | `470e791bcb16` |
| `outputs/va_f362.mp4` | 1344×768 | 24/1 | 362 | 15.083 s | aac 32000 Hz / 2 ch | 26.04 MB | `9a9b7b87c70f` |
| `outputs/img_f124.mp4` | 1344×768 | 24/1 | 124 | 5.175 s | aac 32000 Hz / 2 ch | 8.15 MB | `b9d54dae2e28` |
| `outputs/img_f243.mp4` | 1344×768 | 24/1 | 243 | 10.125 s | aac 32000 Hz / 2 ch | 16.40 MB | `76d1a333b411` |
| `outputs/img_f362.mp4` | 1344×768 | 24/1 | 362 | 15.083 s | aac 32000 Hz / 2 ch | 23.64 MB | `49a4b9381051` |

### 5.1 内容抽检（非空校验）

| 文件 | 中间帧 RGB 均值 | RGB 标准差 | 音频 mean_volume | 音频 max_volume |
|---|---|---|---:|---:|
| `outputs/va_f124.mp4` | [76.8, 74.0, 69.2] | [69.1, 60.7, 59.8] | -10.1 dB | -0.5 dB |
| `outputs/va_f243.mp4` | [71.0, 74.6, 74.3] | [47.7, 43.8, 44.8] | -12.8 dB | -0.5 dB |
| `outputs/va_f362.mp4` | [42.4, 41.4, 36.0] | [46.0, 42.7, 44.3] | -14.2 dB | -0.4 dB |
| `outputs/img_f124.mp4` | [69.1, 68.3, 61.4] | [69.8, 61.3, 56.6] | -20.6 dB | -7.5 dB |
| `outputs/img_f243.mp4` | [63.7, 68.6, 65.6] | [46.6, 42.2, 41.0] | -21.9 dB | -5.0 dB |
| `outputs/img_f362.mp4` | [77.3, 70.1, 60.1] | [68.0, 53.0, 46.0] | -22.4 dB | -7.7 dB |

> RGB 标准差 40–70、音频 mean_volume −10 ~ −22 dB，说明输出既不是黑屏也不是静音；参考视频组响度更高（参考音频直接参与条件）。

## 6. 分析

1. **全部成功**：6 个请求均 HTTP 200，输出均为 1344×768 / 24 fps / 精确帧数（124、243、362），音频 32 kHz 双声道，无 OOM、无超时、无重试。
2. **耗时随帧数近似亚线性增长**：参考视频+音频 71.891 → 115.342 → 156.682 s（1.00/1.60/2.18×），图片 42.884 → 75.062 → 116.880 s（1.00/1.75/2.73×）；帧数增长 1.96/2.92×，说明固定开销（编码、VAE、调度）占比随帧数下降。
3. **diffuse 是绝对大头**：占 `X-Inference-Time-S` 的 74.2%–85.6%；diffuse/帧从 0.430 s（va 124）降到 0.356 s（va 362），图片路径稳定在 0.257–0.277 s。
4. **参考视频的代价可量化**：`_encode_local_media` 恒定约 8.05 s（图片约 1.31 s）；同帧数下参考视频还会带来更长的 prefix 序列，362 帧的 diffuse 由 100.060 s（图片）升到 128.771 s（+28.7%）；因此总耗时差距随帧数增大而缩小（+67.6% → +53.7% → +34.1%）。
5. **峰值内存几乎不随帧数变化**：20 010 → 20 878 MB（va）、20 012 → 20 882 MB（img），362 帧仅比 124 帧多约 0.87 GB；单卡 HBM 98 GB，余量充足。
6. **队列无排队**：`queue_wait_ms` 0.31–1.08 ms，串行请求下服务端未出现排队。

## 7. 复现方式

```bash
# 目录（共享挂载，容器内外同路径）
cd /mnt/nvme3n1/w00889129/H3-case/bench_20261215

# 一次跑完 6 个请求（串行，约 10 分钟）
bash run_bench.sh

# 只发单个请求（示例：参考视频+音频，362 帧）
curl -sS -D headers/va_f362.hdr -o outputs/va_f362.mp4 \
  -X POST http://localhost:9100/v1/videos/sync \
  -F model=fasth3-omni \
  -F "prompt=<inputs/prompt_1408.txt" \
  -F width=1344 -F height=768 -F num_frames=362 -F fps=24 \
  -F num_inference_steps=8 -F guidance_scale=1.0 -F true_cfg_scale=1.0 \
  -F seed=48 -F flow_shift=12.0 \
  -F 'extra_params={"task":"ref2va","audio_flow_shift":3.0}' \
  -F "input_references=@inputs/reference_video.mp4;type=video/mp4" \
  -F "input_references=@inputs/reference_audio.mp3;type=audio/mpeg"
```

### 目录结构

```
bench_20261215/
├── inputs/            # prompt、参考视频/音频、3 张参考图
├── outputs/           # 6 个 mp4
├── headers/           # 6 份原始响应头
├── results/           # 每个请求的 JSON + results.jsonl
├── run_bench.sh       # 实验驱动脚本
├── summarize.py       # 响应头/产物解析
├── make_report.py     # 本报告生成脚本
├── driver.log         # 运行日志（含每次起止时间）
└── results.md         # 本报告
```

## 8. 备注

- 同步接口 `X-Inference-Time-S` 从进入 handler 开始计时，包含 `_encode_local_media`；端到端 wall 额外包含 HTTP 传输与客户端落盘。
- 所有请求使用同一 seed=48，输出内容可复现；不同请求的绝对耗时受卡上其他容器影响，但本次 6 个请求之间 `queue_wait_ms` 均 < 1.1 ms。
- 362 帧为服务端 15 s 输出上限（`aligned_max = ((15×24-5+16)//17)×17+5 = 362`），再大需开 `long_video`。
