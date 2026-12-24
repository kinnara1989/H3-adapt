# 端到端调用流程与阶段耗时（flow timings）

> 目标：把“客户端调用 → 服务端各阶段 → 输出返回”的流程和每个阶段的耗时放在同一张流程中展示，便于直观看出时间花在哪里、优化前后差异来自哪里。
> 数据口径：`e2e_s` = 响应头 `x-inference-time-s`；DiT/阶段来自 `x-stage-durations`；decode 细分来自服务日志 `H3 decode wall breakdown`（按请求顺序对应 warmup+5/10/15s）。所有数值单位：秒（s）。

## 1. 调用流程（带阶段）

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant API as vLLM-Omni API / 请求准备
  participant Enc as Fine-grained 条件准备
  participant DiT as DiT denoise (N steps)
  participant A as Audio VAE decode
  participant V as Video VAE decode + MP4 mux
  participant R as HTTP 响应
  C->>API: POST /v1/videos/sync (prompt/media/params)
  Note over API: 请求解析/队列/缓存<br/>decode_to_mp4 之外的其余开销
  API->>Enc: encode_prompt (可缓存命中=0)
  Enc->>Enc: visual/material cond (_encode_local_media)
  Enc->>DiT: 条件张量
  Note over DiT: diffuse = step_s × steps<br/>V1:4 steps / Omni:8 steps
  DiT->>A: audio latent
  DiT->>V: video latent
  Note over A: audio_dec (LOSSY_OPT=1 时 BF16)
  Note over V: video VAE decode + streaming MP4 mux
  A->>R: audio waveform
  V->>R: MP4 video stream
  R-->>C: 返回 mp4
```

**说明：**
- `decode_to_mp4_wall_s` 包含 audio decode 与 video decode+mux 的整体 wall；`audio_decode_wall_s` / `video_decode_to_mp4_wall_s` 为日志内拆分（两者与 decode 总 wall 会有少量序列化/同步差异）。
- `其余开销` = `e2e_s - diffuse_s - encode_prompt_s - visual_cond_s - decode_to_mp4_wall_s`，包含请求解析/队列/缓存/响应封装等。
- resume/warmup 后 prompt cache / prepared cache 命中时 `encode_prompt_s` 可为 0。

## 2. 代表性 case 的阶段耗时表

### 2.1 4 卡 Omni Ref2VA 3图 10s（default vs fastest）

| 阶段 | default (BF16+official VAE) | fastest (MXFP8+LightVAE+LOSSY) |
|---|---:|---:|
| request/队列/其它开销 | 0.410 | 0.386 |
| encode_prompt | 0.000（cache） | 0.000（cache） |
| visual cond | 0.039 | 0.041 |
| DiT diffuse（8 steps） | 55.413 | 45.753 |
| audio VAE decode（日志拆分） | 2.023 | 0.071 |
| video VAE decode + MP4 mux（日志拆分） | 5.189 | 1.788 |
| decode_to_mp4_wall_s（合计） | 7.237 | 1.894 |
| **E2E（x-inference-time-s）** | **63.099** | **48.075** |

**收益分解**：E2E 节省 **15.024s**，其中 DiT 节省 **9.660s**（约 64%），decode 节省 **5.343s**（约 36%）；visual/queue 基本不变。

### 2.2 4 卡 V1 T2VA 15s（default vs fastest）

| 阶段 | default (BF16+official VAE) | fastest (MXFP8+LightVAE+LOSSY) |
|---|---:|---:|
| request/队列/其它开销 | 0.059 | 0.063 |
| encode_prompt | 0.000（cache） | 0.000（cache） |
| visual cond | 0.002 | 0.003 |
| DiT diffuse（4 steps） | 28.832 | 22.996 |
| audio VAE decode（日志拆分） | 3.006 | 0.084 |
| video VAE decode + MP4 mux（日志拆分） | 7.697 | 2.669 |
| decode_to_mp4_wall_s（合计） | 10.727 | 2.788 |
| **E2E（x-inference-time-s）** | **39.614** | **25.850** |

**收益分解**：E2E 节省 **13.764s**，其中 DiT 节省 **5.836s**（约 42%），decode 节省 **7.939s**（约 58%，主要来自 LightVAE 视频解码 + LOSSY audio BF16 + stack_tiling）。

### 2.3 8 卡 Omni Ref2VA 3图 10s（fastest）

| 阶段 | fastest 8卡 |
|---|---:|
| request/队列/其它开销 | 0.391 |
| encode_prompt | 0.000（cache） |
| visual cond | 0.040 |
| DiT diffuse（8 steps） | 23.067 |
| audio VAE decode | 0.070 |
| video VAE decode + MP4 mux | 1.077 |
| decode_to_mp4_wall_s | 1.188 |
| **E2E** | **24.686** |

### 2.4 8 卡 V1 T2VA 15s（fastest）

| 阶段 | fastest 8卡 |
|---|---:|
| request/队列/其它开销 | 0.054 |
| encode_prompt | 0.000（cache） |
| visual cond | 0.003 |
| DiT diffuse（4 steps） | 11.635 |
| audio VAE decode | 0.088 |
| video VAE decode + MP4 mux | 1.707 |
| decode_to_mp4_wall_s | 1.829 |
| **E2E** | **13.521** |

### 2.5 Fl2VA 5s（4卡 fastest，带 prompt 编码）

| 阶段 | fastest 4卡 FL2VA 5s |
|---|---:|
| request/队列/其它开销 | 0.051 |
| encode_prompt | 0.577 |
| visual cond | 0.009 |
| DiT diffuse（4 steps） | 7.496 |
| audio VAE decode | 0.042 |
| video VAE decode + MP4 mux | 0.955 |
| decode_to_mp4_wall_s | 1.033 |
| **E2E** | **9.166** |

> 该 case 中 prompt 未命中原有缓存，因此 `encode_prompt=0.577s`；同一请求的 `visual_cond=0.009s` 很小。

## 3. 对比图/引用

- 全量 4/8 卡 default/fastest 表：`../04-latest/performance-summary.md`
- 阶段拆分图：`../02-analysis/figures/baseline_omni_stage_breakdown.svg`
- 4/8 卡 E2E 图：`../02-analysis/figures/cleanup_fastest_4_8_e2e.svg`、`cleanup_default_4_8_e2e.svg`
- HTML 调用流程视图：`../02-analysis/profiling_report.html`（含 flow 卡片）
- 原始 headers：`../03-experiments/raw-cleanup-4card/`、`raw-cleanup-8card/`；原始 decode 细分：对应 phase `service.log` 中 `H3 decode wall breakdown`。

## 4. 如何复现/采集

- 每次请求保存 `headers/*.hdr`（`x-inference-time-s` / `x-stage-durations` / `x-peak-memory-mb`）。
- 解析 `service.log` 中 `H3 decode wall breakdown`（audio/video/decode_to_mp4）用于拆分 decode。
- `e2e_s`、`diffuse_s`、`encode_prompt_s`、`visual_cond_s` 来自 headers；`audio_decode_wall_s`/`video_decode_to_mp4_wall_s` 来自日志；其余为残差项并在表中注明。
