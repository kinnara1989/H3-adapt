# 端到端调用流程与阶段耗时（flow timings）

> 目标：把“客户端调用 → 请求准备 → DiT denoise → VAE decode → MP4 返回”的**串行/并行关系**、**每个具体调用步骤的算子/通信行为**和**实测阶段耗时**放在同一张调用流程中展示。
>
> 图例：`━▶` 串行依赖；`par/and` 或“并行”表示可重叠执行；`Main` = 主计算 stream；`Aux` = `_get_gate_overlap_stream`；`Comm` = `_get_comm_stream`；`CPU` / `MUX` = Python 线程池 / 封装线程。
>
> 时间口径：`e2e_s` = 响应头 `x-inference-time-s`；`encode_prompt_s` / `visual_cond_s` / `diffuse_s` = `x-stage-durations`；`audio_decode_wall_s` / `audio_host_copy_s` / `video_decode_to_mp4_wall_s` / `decode_to_mp4_wall_s` = 服务日志 `H3 decode wall breakdown`（按 warmup 后请求顺序对应 5/10/15s）。单位：秒（s）。流程图中标注的耗时默认取 **4 卡 fastest V1 T2VA 4step 15s**（括号内为 Omni Ref2VA 3 图 10s 对照）；8 卡数字见 §4。
>
> 主例口径说明：T2VA 4step 15s 是 V1 4-step 生产配置的完整长度基准（1344×768、24fps、362 帧、tile64/BSA pair/head-chunk）；Omni 8-step 10s 保留为 tile128/QTrim/uneven/defer gate 复杂分支对照。历史原始 profiling 以 Omni 8-step 为目标采集，因此 `CASE-01` 的 baseline profiling 仍保留 Omni 数据，但具体调用流程统一优先用 T2VA 4step 15s 展示。

## 1. 总览：从 HTTP 到 MP4（串行/并行 + 阶段耗时）

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant API as API / 调度
  participant P as Pipeline 请求准备
  participant CPU as CPU worker
  participant D as DiT denoise
  participant AV as Audio VAE
  participant V as Video VAE
  participant MUX as MP4 mux thread

  C->>API: POST /v1/videos/sync
  Note over API: 解析/排队/请求封装<br/>其它开销：0.063s（Omni 10s 0.386s）

  Note over P: rank0：prepare_encoder_inputs（媒体解码/缓存）<br/>tokenizer/presentation（串行准备）
  par 请求准备并发段：主线程 与 2 个 CPU worker 并行
    P->>P: encode_prompt：Qwen3VL vision + text<br/>[算子: embedding/attention/MLP] [通信: dist.broadcast shape+data]<br/>0.000s(cache) / 1.462s(未命中)
    P->>P: _encode_local_media：video_vae.encode_image/video + audio_vae.encode_waveform(FP32)<br/>[通信: broadcast_object_list/all_gather_object/broadcast]<br/>0.003s(T2VA 15s) / 0.041s(Omni 3图) / 2.043s(va10s)
  and
    CPU->>CPU: worker1 _cached_initial_noise<br/>[CPU 算子: torch.randn + patchify + audio randn]
  and
    CPU->>CPU: worker2 _cached_visual_noise<br/>[CPU 算子: per-condition randn；内部 ThreadPool]
  end
  P->>P: join noise futures + _prepare_encoder_conditioning_inputs<br/>[构造 packed layout / VideoTokenLayout / cu_seqlens]

  loop step = 1..N（主例 V1 4 步；Omni 8 步）
    D->>D: prepare rows [index_copy_ / fill_timesteps / torch.unique / index_copy_]
    D->>D: DiT forward：embed → 50× DiTBlock → final_layer<br/>[算子: GEMM/GEMM-MXFP8/norm/RoPE/attention/MLP]<br/>[通信: 2×A2A/head-chunk + sp_gather all_gather]<br/>diffuse 合计（V1/Omni）：22.996s / 45.753s
    D->>D: sampler x0 + write_back [minimax_h3_rf_v_to_x0 / index 写回]
  end

  P->>AV: decode_to_mp4：audio_vae.decode_latent（先音频）<br/>[算子: BigVGAN decoder；默认 FP32 / H3_LOSSY_OPT=1 时 BF16]<br/>0.084s（Omni 0.071s）
  AV-->>P: audio_np（detach().float().cpu().numpy()）
  P->>MUX: ChunkedVideoMP4Session.start()<br/>[创建 ChunkedMP4Encoder + mux 线程；encode_audio_first=True]
  Note over V,MUX: 视频 temporal clip k 解码 与 clip k 的 D2H copy、clip k-1 的 H.264/AAC 封装并行<br/>decode_to_mp4 合计：2.788s（Omni 1.894s）
  loop temporal clip（streaming）
    P->>V: decode_temporal_chunks → model._adaptive_decode(clip k)<br/>[官方 VAE 或 LightVAE；LOSSY_OPT=1 时 stack_tiling]<br/>[若 tile-parallel: VAE tile all_gather]
    V-->>P: callback publish(frames) → session.push()
    par 流水线并发
      P->>P: quantize_chunk uint8 → PinnedChunkRing.transfer（copy stream 异步 D2H）
    and
      MUX->>MUX: PyAV mux_video_frames / AAC / fragmented MP4
    end
  end
  P->>MUX: session.finish() 等 copy 与 mux 完成
  P-->>C: 返回 MP4 bytes（E2E V1/Omni: 25.850s / 48.075s）
```

**流程级串行/并行结论：**
1. **请求准备**：`encode_prompt`（主线程）→ `_encode_local_media`（主线程）是串行；但它们与 `initial_noise`、`visual_noise` 两个 CPU worker **并行**。warmup 后 prompt cache / prepared cache / visual/audio cache 命中时，`encode_prompt=0`、`_encode_local_media` 近 0。
2. **DiT denoise**：4/8 个 step 之间严格串行；每个 step 内 50 个 DiTBlock 严格串行；**block 内部**存在 Aux/Comm 与 Main 的算子/通信重叠（见 §3）。
3. **Decode**：音频 VAE decode 与 host copy 严格先于视频 decode（因为 `ChunkedVideoMP4Session` 需要先挂 audio track）；视频 temporal clip 之间 NPU decode 串行，但**当前 clip 的 NPU decode**、**上一 clip 的异步 D2H copy**、**更早 clip 的 H.264/AAC mux** 三者流水并行。

---

## 2. 逐阶段、逐个具体调用步骤

### 2.1 请求准备阶段（`MiniMaxH3Pipeline._prepare_local_conditioning`）

| # | 具体调用 | 类型（算子/通信） | 串/并行关系 | 说明与实测 |
|---|---|---|---|---|
| R0 | `serving_video` 解析 `/v1/videos/sync`，采样参数解析 `preencode_mp4=True`，排队/调度 | 调度 | 串行 | 队列/封装等“其它开销”约 0.063s（T2VA 15s；Omni 10s 0.386s） |
| R1 | `prepare_encoder_inputs(raw_prompt, sampling, task=...)`：媒体加载、视频帧解码、音频解码、`_load_video_audio_cached`（视频内嵌音频使用 `ThreadPoolExecutor(max_workers=1)`）、构造 `MiniMaxH3EncoderMediaInput` / packed metadata | CPU/IO 算子 | 串行（内部音频加载可单线程并行） | 相同 prompt/media 命中 `_minimax_h3_prepared_inputs_cache_key` 时跳过 |
| R2 | `ThreadPoolExecutor(2).submit(_cached_initial_noise, ...)`：`torch.Generator(device="cpu")` → `torch.randn(video)` → `minimax_h3_patchify_video_latent`；`torch.randn(audio)` | CPU 算子 | **与 R4/R5 并行**（worker1） | 相同 seed/尺寸命中 `_initial_noise_cache` |
| R3 | `executor.submit(_cached_visual_noise, ...)`：`minimax_h3_imgvid_cond_noise_rows` / 多条件时内部 `ThreadPoolExecutor(max_workers=len(parsed_shapes))` | CPU 算子 | **与 R4/R5 并行**（worker2） | 仅 Ref2VA/条件噪声；命中 `_visual_cond_noise_cache` |
| R4 | `encode_prompt(prepared)`：`build_minimax_h3_presentation`（tokenizer）→ rank0 `vision`（`patch_embed` Conv3d → vision blocks → merger）→ `text_model.embed_tokens` → transformer layers（linear/attention/MLP/RMSNorm）→ hidden/tags | **算子**：embedding / Conv3d / Linear / SDPA / RMSNorm；**通信**：`_broadcast_rank0_exception`→`dist.broadcast_object_list`；`_distribute_encode_inputs`→`dist.broadcast`；`_broadcast_tensor`→`dist.broadcast` shape + data | 主线程串行（在 R5 之前） | 命中 `_prompt_condition_cache` 时为 0.000s；未命中 Omni va10s 为 1.462s；FL2VA 5s 为 0.577s |
| R5 | `_encode_local_media(prepared.media)`→`encode_media(...)`：图片 `video_vae.encode_image`→`model.encode_images`；视频 `video_vae.encode_video`→`model.encode_videos`/`_adaptive_encode`（clip moments cache）；音频 `audio_vae.encode_waveform`（preprocess→encoder→pre_block→mean_proj，始终 FP32） | **算子**：VAE CNN encoder / temporal encoder / Conv / attention；**通信**：分布视频时 `_distribute_media_inputs`（`dist.broadcast_object_list` + `dist.broadcast`）；错误规约 `dist.all_gather_object`；回传 `_broadcast_media_conditioning`（`dist.broadcast_object_list` + `_broadcast_tensor`→`dist.broadcast`） | 主线程串行（在 R4 之后）；整体与 R2/R3 并行 | V1 T2VA 15s `_encode_local_media` 0.003s；Omni 3图 0.041s；音视频参考 va10s 2.043s（clip cache hits 后可降至 ~0.08s） |
| R6 | `initial_noise.result()`、`visual_noise.result()` 汇合；`_prepare_encoder_conditioning_inputs`：`minimax_h3_packed_sequence`、`VideoTokenLayout`、`cu_seqlens`、编辑 mask、`resolve_minimax_h3_shape` 等 | 调度/张量构造 | 串行 join | 噪声与主线程 join 后进入 denoise |

> 注：warmup 后 `encode_prompt` 通常命中缓存；若未命中，R4 与 R5 都在主线程顺序执行，而 R2/R3 的 CPU 噪声线程与它们重叠。`x-stage-durations` 中 `encode_prompt` 缺失等价于 0（cache hit）。

### 2.2 Denoise 阶段（每 step，共 4/8 step）

| # | 具体调用 | 类型 | 串/并行关系 | 说明 |
|---|---|---|---|---|
| D0 | `MiniMaxH3DenoiseBranch.forward_kwargs`：`x_base.clone()`、`x.index_copy_`、`audio_x_base.clone()`、`index_copy_`、`fill_timesteps`、`torch.unique(..., return_inverse=True)`；`MiniMaxH3Model.prepare`：`rows_for` 目标行 `index_copy_` | 算子/张量拷贝 | 串行 | 每 step 一次；`torch.inference_mode` |
| D1 | `MiniMaxH3DiTModel.forward` 的 `_embed`：NPU 首次 `prepare_rope_table`（RoPE table 缓存到 branch）；`x_rows.index_select`→`video_patch_proj`；`audio_rows.index_select`→`audio_patch_proj`；`condition_proj`→`token_refiner`（2 个 TokenRefinerBlock）；`time_embedder`（sin/cos + MLP）；三次 `embeddings.index_add_` | **算子**：Linear / TokenRefiner 内 attention+MLP / embedding 加法；MXFP8 配置下 Linear 走 MXFP8 | 串行 | `prepare_rope_table` 每请求仅一次；`embed` 每个 step 都执行 |
| D2 | `for block_index, block in enumerate(self.blocks)`：50× `MiniMaxH3DiTBlock.forward`（AdaLN→norm1→Attention→gated residual/norm2→MLP→gated residual）；每 block 内部含算子/通信并行，见 §3 | **算子**：AdaLN / RMSNorm / QKV GEMM / QK-Norm+RoPE / VSA-BSA/QTrim / out_proj / SwiGLU-MLP；**通信**：Ulysses A2A / gate A2A / deferred gate `all_gather_into_tensor` | 50 个 block 串行；block 内 Main/Aux/Comm 并行 | Omni tile128：uneven head-chunk + QTrim + defer gate；V1 tile64：head-chunk + bsa_pair + gate A2A |
| D3 | `self.sp_gather(hidden)`：`SequenceParallelOutput` hook → `sp_group.all_gather(tensor, dim=0)`；`final_layer`：`adaln_proj`→`video_out`/`audio_out`（或 PDD fused head `_fused_pdd_project`）；`index_select` 目标行 + update_mask 置零 | **通信**：序列并行 `all_gather`；**算子**：Linear / AdaLN | 串行（在所有 block 之后） | 每 step 一次；`sp_gather` 后各 rank 得到完整序列 logits |
| D4 | `MiniMaxH3Model.to_denoised`→`minimax_h3_rf_v_to_x0`；`validate_write_back`（shape/dtype/device/`torch.isfinite(...).all()`）；`write_back` `row[mask] = latent`；`check_request_cancellation(synchronize=True)` | 算子/同步 | 串行 | 若开启 step execution 则由调度器分步驱动，但算法等价 |

**实测阶段耗时（由响应头/日志提取）：**

| Case | DiT diffuse (s) | steps | 平均每 step (s) | 50 blocks/step 平均每 block (ms)* | decode_to_mp4 (s) | E2E (s) |
|---|---:|---:|---:|---:|---:|---:|
| 4 卡 fastest Omni 3图 10s | 45.753 | 8 | 5.719 | 114.4 | 1.894 | 48.075 |
| 4 卡 fastest V1 T2VA 15s | 22.996 | 4 | 5.749 | 115.0 | 2.788 | 25.850 |
| 8 卡 fastest Omni 3图 10s | 23.067 | 8 | 2.883 | 57.7 | 1.188 | 24.686 |
| 8 卡 fastest V1 T2VA 15s | 11.635 | 4 | 2.909 | 58.2 | 1.829 | 13.521 |

\* 平均每 block = `diffuse_s / steps / 50` 的估算口径：实际包含 embed、final_layer、sp_gather、sampler、通信等待等整体开销，**不是**纯单 block 算子时间；仅用于把总耗时对应到调用层级。

### 2.3 Decode / MP4 封装阶段（`decode_to_mp4`，`preencode_mp4=True` 路径）

| # | 具体调用 | 类型 | 串/并行关系 | 说明与实测 |
|---|---|---|---|---|
| V0 | `audio_vae.decode_latent(audio_latent)`：首次预热 `remote.decode`（207/405/603 帧）；mean/std 反归一化；`with torch.jit.optimized_execution(False): remote.decode(...)`（BigVGAN decoder，默认 FP32；`H3_LOSSY_OPT=1` 时 `dec_in_proj`/`decoder` BF16）；`.detach().float().cpu().numpy()` | **算子**：BigVGAN 1D 上采样/卷积；D2H | 串行（先于视频解码） | 4 卡 V1 T2VA 15s audio_decode 0.084s / Omni 10s 0.071s；host copy ~0.0005s |
| V1 | `ChunkedVideoMP4Session(...)`；输出 owner 调 `session.start(width, height, batch_size=1)` → 创建 `ChunkedMP4Encoder` 线程，`run()` 内 `mux_av_video_audio_bytes(..., encode_audio_first=True)`；分布式 VAE 时 `dist.broadcast(failed, ...)` 同步启动错误 | **通信**：`dist.broadcast`；线程启动 | `session.start` 后 mux 线程与后续视频解码并行 | 音频轨先编码/声明，video fragment 随 chunk 到达 |
| V2 | `decode_chunks_to_mp4`→`vae.decode_with_chunks`→`decode_h3_chunks`→`decode_temporal_chunks`：循环 temporal clip，`model._adaptive_decode(build_clip(index))`（官方 50 层 VAE decoder 或 LightVAE 保留 12 层 decoder；`H3_LOSSY_OPT=1` 时 `stack_tiling=True`）；分布式 VAE tile-parallel 时 `_persistent_tile_gather` 做 `all_gather` | **算子**：3D/2D Conv / attention / 上采样；**通信**：VAE tile `all_gather`（启用 tile parallel 时） | NPU 端 clip 之间串行；与 V3/V4 流水并行 | 4 卡 V1 T2VA 15s video_decode_to_mp4 2.669s / Omni 10s 1.788s |
| V3 | `publish(raw)`：`host._revert_decoded`（processor revert/反归一化/clamp）+ `host._normalize_decoded_frames`；`session.push(frames)`：crop/skip→累计 `batch_frames=17`→`_flush`：`quantize_chunk`（clamp/sub/mul/round/uint8/permute）→`PinnedChunkRing.transfer`（copy stream 异步 D2H，事件 `landed` 保护）→`encoder.push` | **算子**：uint8 量化/permute；**异步 copy**：copy stream→pinned host ring | **与 V2 下一 clip 解码并行**；ring backpressure 保护编码器不落后太多 | `max_pending=2`；slot 在 encoder 消费后 release |
| V4 | `ChunkedMP4Encoder` 线程 `run`：`mux_video_frames`（PyAV H.264 编码 + fragmented MP4 mux）；audio 已在 `encode_audio_first` 编码为 AAC；`finish` 时补齐静音尾帧 | **算子**：PyAV 编码/mux（CPU） | **与 V2/V3 并行**（独立线程 + bounded queue） | 大视频不整体物化到 host；MP4 边解码边产出字节 |
| V5 | `session.finish()`：flush pending、等待 in-flight lease、join mux 线程、返回 `bytes`；`frame_counts` 记录实际帧数 | 同步 | 串行收尾 | 4/8 卡媒体校验：1344×768、24fps、124/243/362 帧、AAC 32kHz stereo |

> 如果 `preencode_mp4=False`，走 `MiniMaxH3Pipeline.decode`：先 `video_vae.decode_latent`，再 `audio_vae.decode_latent`，二者串行；本次 `/v1/videos/sync` 正式测试日志显示 `Applied extra_params: {'preencode_mp4': True}`，因此采用上表的 streaming 路径。

---

## 3. 单个 DiTBlock 的详细并行/串行调用（三 stream + 事件）

> 主例 **V1 T2VA 4step 15s** 走 `maybe_run_head_chunk_attention`（tile64、head-chunk overlap、`paired_block_sparse_attention`、gate A2A）；其 4 卡/8 卡 block 平均耗时约 115ms/58ms。Omni 3图10s 走 `maybe_run_uneven_chunk_attention`（tile128、uneven head-chunk、QTrim、defer gate），在下方以分支形式一并展示。

### 3.1 Main / Aux / Comm 依赖图

```mermaid
sequenceDiagram
  autonumber
  participant M as Main compute stream
  participant A as Aux stream (gate_overlap)
  participant C as Comm stream (Ulysses)
  participant AT as VSA / BSA / QTrim

  M->>M: AdaLN: silu(t_emb) → adaln_proj Linear → chunk(6)
  M->>M: rms_norm_indexed_scale_shift (norm1 + shift/scale)
  Note over M: fastest MXFP8：shared activation quant _quantize_activation(x)
  M->>M: Q GEMM qm._quant_matmul(x_q, q_proxy) → record ev_q
  M->>A: aux.wait_event(ev_q)
  A->>A: KV GEMM qm._quant_matmul(x_q, kv_proxy) → record ev_kv
  par Q norm/RoPE 与 KV GEMM 重叠
    M->>M: _norm_rope_one(Q) [Triton fused RMSNorm+RoPE]
  and
    A->>A: KV GEMM (继续)
  end
  M->>M: compute.wait_event(ev_kv); _norm_rope_one(K)
  M->>A: 调度 gate GEMM：aux.wait_event(ev_kv); to_gate_compress Linear → record gate_ready_event
  Note over A,M: gate GEMM 在 Aux 上运行，与 Main 的 attention/Ulysses 重叠
  M->>M: _run_packed_attention → _forward_impl_with_head_chunk
  alt Omni tile128: maybe_run_uneven_chunk_attention (head chunks=2, defer_gate=True)
    M->>M: copy Q/K/V head chunk 0 到 send buffers（_uneven_copy_to_send）
    C->>C: wait prep; _uneven_fwd_a2a Q0/V0/K0 = dist.all_to_all_single → ev_qkv0
    C->>C: wait prep; _uneven_fwd_a2a Q1/K1/V1 = dist.all_to_all_single → ev_qkv1
    par chunk0 计算 与 chunk1 A2A 重叠
      M->>AT: wait ev_qkv0; forward chunk0（index_select→transpose_pad_pool→route→QTrim→deferred compressed）
      C->>C: chunk1 A2A（继续）
    end
    C->>C: wait ev_out0; _uneven_rev_a2a chunk0 = dist.all_to_all_single → ev_rev0
    par chunk1 计算 与 chunk0 反向 A2A 重叠
      M->>AT: wait ev_qkv1; forward chunk1（同上）
      C->>C: reverse A2A chunk0
    end
    C->>C: wait ev_out1; _uneven_rev_a2a chunk1 → ev_rev1
    M->>M: wait ev_rev0/ev_rev1; _uneven_materialize 拼回 out_view
    M->>M: defer gate：concat compressed → wait gate_ready；Comm all_gather_into_tensor(compressed) → ev_gather
    M->>M: wait ev_gather; _deferred_gate_residual [Triton: out += gate * compressed]
  else V1 tile64: maybe_run_head_chunk_attention (local_heads split)
    M->>M: _head_group_view; enqueue chunk0 Q/K/V + gate A2A（Aux gate_ready 等待）
    C->>C: chunk0 Q/K/V dist.all_to_all_single → ev_qkv；gate A2A → ev_gate
    M->>AT: wait ev_qkv; chunk0 attention（同上 layout/route）
    par chunk0 attention / gate A2A 与 chunk1 前向 A2A 重叠
      AT->>AT: QTrim(tile128) 或 paired_block_sparse_attention(tile64)
      C->>C: chunk1 Q/K/V + gate A2A
    end
    C->>C: wait ev_out0; reverse A2A chunk0 → ev_ret0
    M->>AT: wait ev_qkv1; chunk1 attention
    C->>C: wait ev_out1; reverse A2A chunk1 → ev_ret1
    M->>M: wait reverse_done[-1]; copy recv_chunks → out_view
  end
  M->>M: out.reshape → out_proj Linear
  M->>M: indexed_gate_rms_norm_scale_shift（gate_msa residual + norm2 scale/shift）
  alt fastest MXFP8 FFN
    M->>M: npu_dynamic_mx_quant → npu_grouped_matmul_swiglu_quant_v2(fc1+SwiGLU) → npu_quant_matmul(fc2)
  else BF16 FFN
    M->>M: fc1 Linear → SiluAndMul → fc2 Linear
  end
  M->>M: indexed_gate（gate_mlp residual）
```

### 3.2 单个 block 的并行/串行时间片（语义顺序，非实测比例）

| 时间片 | Main compute stream（串行链） | Aux stream（并行） | Comm stream（并行） | 同步/事件 |
|---|---|---|---|---|
| 1 | `adaln_proj`（silu+linear+chunk）→ `rms_norm_indexed_scale_shift` | idle | idle | block 入口；无跨流 |
| 2 | `_project_qkv_prequant`（MXFP8 shared quant）→ Q GEMM | 等 `ev_q` | idle | Main 记录 `ev_q` |
| 3 | `wait ev_kv` 前的 `_norm_rope_one(Q)` | KV GEMM（与 Q norm/RoPE 重叠）→ `ev_kv` | idle | `ev_q` Main→Aux；`ev_kv` Aux→Main |
| 4 | `wait ev_kv`→`_norm_rope_one(K)`→调度 gate | gate GEMM `to_gate_compress`（等 `ev_kv`）→ `gate_ready_event` | 准备/发起 chunk0 Q0/V0/K0 A2A | `ev_kv` Main→Aux；`gate_ready_event` Aux→下游；Comm 从 Main 输入复制 |
| 5 | `wait ev_qkv0`→attention chunk0（layout→route→QTrim/BSA→gate/compressed） | gate GEMM 仍可能与 attention 重叠 | chunk1 Q/K/V A2A（与 chunk0 计算重叠）；tile64 还会发 gate A2A | `ev_qkv0` Comm→Main；`ev_out0` Main→Comm；tile64 `ev_gate` Comm→Attention gate 阶段 |
| 6 | `wait ev_qkv1`→attention chunk1 | idle | reverse A2A chunk0（与 chunk1 计算重叠）→ `ev_rev0`；reverse chunk1→`ev_rev1`；tile128 defer gate `all_gather_into_tensor(compressed)`→`ev_gather` | `ev_out1` Main→Comm；`ev_rev0/1`、`ev_gather` Comm→Main |
| 7 | materialize out_view；tile128 `_deferred_gate_residual`（等 `ev_gather` 与 `gate_ready`） | idle | 等待/收尾 | `ev_gather`/`gate_ready` 依赖 |
| 8 | `out_proj`→`indexed_gate_rms_norm_scale_shift`→MLP（MXFP8 fused 或 BF16 fc1/Silu/fc2）→`indexed_gate` | idle | idle | block 内所有跨流事件已 join |

> **串并行的关键边界**：`ev_q` 允许 KV GEMM 与 Q 归一化重叠；`ev_kv` 允许 gate GEMM 在 Main 做 K norm/attention 时启动；`ev_qkv` / `ev_out` / `ev_rev` 让 Comm stream 的下一 chunk 前向 A2A、当前 chunk 反向 A2A 与 Main 的 attention 计算重叠；tile64/128 的 gate 与 compressed 通信均在消费前有显式 event 等待，因此“并行”不改变数值依赖。

### 3.3 Attention 内部算子与通信（按布局变体）

#### A. Omni tile128：uneven head-chunk + QTrim + defer gate（4/8 卡日志确认）

```mermaid
flowchart TD
  S[local Q/K/V shard<br/>S_local × H_total × D] --> C1["Main: 2× uneven head-chunk 拷贝<br/>_uneven_copy_to_send (Q/K/V)"]
  C1 --> C2["Comm: _uneven_fwd_a2a<br/>dist.all_to_all_single Q/V/K chunk c<br/>→ ev_qkv"]
  C2 --> C3["Main: wait ev_qkv<br/>attention chunk c (h_own chunk)"]
  C3 --> P1["算子: query/key/value.index_select(1, full_index)<br/>静态 cached full_index"]
  P1 --> P2["算子: transpose_pad_pool (Triton)<br/>_transpose_pad_pool_kernel: transpose+zero-pad+pool<br/>q_sum/k_sum/v_sum"]
  P2 --> P3["算子: q_pool=q_sum/sizes_f, k_pool=k_sum/sizes_f<br/>scores=matmul(q_pool, k_pool^T)*scale"]
  P3 --> R1["算子: _build_h3_region_block_map<br/>按 region topk(sorted=False) + scatter_ → int8 mask"]
  R1 --> Q1["算子: qtrim (Omni tile128, BF16, head_dim128)<br/>_schedule(lru_cache) → queue.so.enqueue<br/>→ H3QTrim (trim.so AscendC) → out_bnhd"]
  Q1 --> G1["defer gate 分支 (no gate input in attention):<br/>v_pool=v_sum/sizes_f<br/>compressed=matmul(softmax(scores), v_pool).bf16"]
  G1 --> T1["算子: out_bnhd 裁剪/permute/untile index_select<br/>→ 返回 chunk 输出"]
  T1 --> R2["Comm: _uneven_rev_a2a chunk c<br/>dist.all_to_all_single → ev_rev_c"]
  R2 --> D1["两个 chunk 后 (defer gate):<br/>Comm: dist.all_gather_into_tensor(compressed)<br/>→ ev_gather"]
  D1 --> D2["Main: wait gate_ready_event & ev_gather<br/>_deferred_gate_residual (Triton)<br/>out_view += gate * compressed[block_idx]"]
```

- **串行**：每个 chunk 内部 `index_select → transpose_pad_pool → matmul → topk/scatter → qtrim → compressed → untile` 串行。
- **并行**：Aux 上的 gate GEMM 与 attention 重叠；chunk0 的 VSA/QTrim 计算与 chunk1 的 Q/K/V A2A 重叠；chunk0 的反向 A2A 可与 chunk1 计算重叠；defer gate 把 gate 投影从“每 chunk 的 gate A2A”改为“每 chunk 只算 compressed 向量 + 一次 `all_gather_into_tensor` + 末尾残差融合”。
- 4/8 卡日志：`FastH3 uneven-chunk attention active: world=4 counts=[14,14,14,14] chunks=([7,7,7,7],[7,7,7,7]) defer_gate=True`；8 卡 `world=8 counts=[7,...] chunks=([3,...],[4,...]) defer_gate=True`；`H3 QTrim KV256 active: blocks=400/658/674/956/976/1258`。

#### B. V1 tile64：head-chunk overlap + pair-split BSA + gate A2A

```mermaid
flowchart TD
  S[local Q/K/V + gate_compress] --> C1["Main/Comm: _head_group_view → _prepare_fwd_chunk<br/>按 local head 切 2 chunk（4卡 [7,7]；8卡 [3,4]）"]
  C1 --> C2["Comm: _fwd_chunk_from_x4 Q/V/K (chunk c)<br/>dist.all_to_all_single → ev_qkv"]
  C1 --> C3["Comm: gate A2A (chunk c)<br/>等 gate_ready_event → dist.all_to_all_single → ev_gate"]
  C2 --> A1["Main: wait ev_qkv; attention chunk c"]
  C3 --> A1
  A1 --> P1["算子: index_select + transpose_pad_pool (Triton)<br/>q_bnhd/k_bnhd/v_bnhd + pool_sum"]
  P1 --> P2["算子: matmul(q_pool,k_pool^T)*scale<br/>topk(sorted=False)+scatter_ → block_map int8"]
  P2 --> B1["算子: paired_block_sparse_attention (tile64)<br/>Triton build_pair_masks_triton → shared/excl/empty"]
  B1 --> B2["MindIE-SD: block_sparse_attention shared 128×64<br/>softmax_lse_flag=1 → o_s,lse_s"]
  B1 --> B3["MindIE-SD: block_sparse_attention exclusive 64×64<br/>softmax_lse_flag=1 → o_e,lse_e"]
  B2 --> B4["Triton pair_combine: LSE 合并<br/>out = o_s*ws + o_e*we"]
  B3 --> B4
  B4 --> G1["Main: wait ev_gate<br/>gate index_select + transpose_pad_pool(do_pool=False)"]
  G1 --> G2["算子: v_pool=v_sum/sizes_f<br/>compressed=matmul(softmax(scores),v_pool)"]
  G2 --> G3["算子: gate_residual_add_ (Triton)<br/>out_bnhd += gate_bnhd * compressed"]
  G3 --> T1["算子: out_bnhd 裁剪/permute/untile index_select"]
  T1 --> R1["Comm: _rev_chunk_from_out (chunk c)<br/>dist.all_to_all_single → ev_ret"]
  R1 --> N["下一个 chunk 的 attention 与当前 chunk 的反向 A2A 重叠"]
```

- **并行**：`Aux` gate GEMM → `Comm` gate A2A 与 `Main` QK/VSA/BSA 计算重叠；任意两 chunk 形成“chunk c attention / chunk c+1 前向 A2A / chunk c-1 反向 A2A”流水；`gate_residual_add_` 前显式 `wait ev_gate`。
- **通信**：每个 chunk 的 Q/V/K A2A 与 gate A2A 都走 `dist.all_to_all_single`；反向输出也走 `dist.all_to_all_single`。
- 4/8 卡日志：`FastH3 head-chunk overlap active: world=4 plan=[7,7] s_local=9568`；8 卡 `world=8 plan=[3,4] s_local=4784`；`H3 BSA pair-split fused masks active: logical=64 shared=128x64 exclusive=64x64`。

### 3.4 算子 / 通信清单（对照调用流程）

| 类别 | 名称 | 调用位置/实现 | 作用 |
|---|---|---|---|
| 算子 | MXFP8 Linear `qm._quant_matmul` / `_quantize_activation` | `minimax_h3_blocks.py`: `_project_qkv_prequant` / `_project_qkv_split_norm` / `_linear_with_prequant` | fastest 档 QKV/gate/out/MLP 的量化 GEMM；BF16 档自动回落普通 Linear |
| 算子 | `npu_dynamic_mx_quant` + `npu_grouped_matmul_swiglu_quant_v2` + `npu_quant_matmul` | `MiniMaxH3MLP._forward_fused_mxfp8` | 融合 fc1+SwiGLU 并直接输出 MXFP8 激活给 fc2 |
| 算子 | `_norm_rope_one` / `fused_qk_norm_rope` | `h3_fused_qk_norm_rope.py` (Triton) | Q/K RMSNorm + RoPE；fastest split 路径中 Q norm 与 KV GEMM 重叠 |
| 算子 | `rms_norm_indexed_scale_shift`、`indexed_gate_rms_norm_scale_shift`、`indexed_gate` | `diffusion/layers/indexed_modulation.py` (Triton kernel) | AdaLN 调制、gated residual、norm2 融合 |
| 算子 | `transpose_pad_pool` / `gate_residual_add_` | `h3_fused_layout.py` (Triton) | 单 pass transpose+zero-pad+pool；gate 残差原地融合 |
| 算子 | `qtrim` → `queue.so` → `trim.so` | `h3_qtrim.py` + AscendC `03-operators/qtrim` | tile128 Omni 的 KV256 trim 稀疏注意力（自定义算子） |
| 算子 | `paired_block_sparse_attention` | `bsa_pair.py` → `torch.ops.mindiesd.block_sparse_attention` (shared/excl) + `_pair_combine_kernel` (Triton) | tile64 V1 pair-split BSA + LSE 合并 |
| 算子 | `_deferred_gate_residual` | `h3_head_chunk_overlap.py` (Triton) | uneven-chunk defer gate：用 gathered compressed 与本地 gate 做残差 |
| 通信 | `dist.all_to_all_single` | `ulysses.py` / `h3_head_chunk_overlap.py` (`_uneven_fwd_a2a` / `_uneven_rev_a2a` / `_fwd_chunk_from_x4` / `_rev_chunk_from_out`) | Ulysses 序列↔head 交换；chunk 前向/反向 A2A；tile64 gate A2A |
| 通信 | `dist.all_gather_into_tensor` | `maybe_run_uneven_chunk_attention` defer_gate 收尾 | 将各 rank 的 compressed 向量拼成全 heads |
| 通信 | `dist.broadcast` / `dist.broadcast_object_list` / `dist.all_gather_object` | `pipeline_minimax_h3.py`: `_broadcast_tensor` / `_broadcast_rank0_exception` / `_encode_local_media` / `_broadcast_media_conditioning` | 请求准备阶段的元数据、条件张量、错误同步与广播 |
| 通信 | `sp_group.all_gather(tensor, dim=0)` | `MiniMaxH3SPGather` → `sp_sharding.sp_gather` | DiT 末尾序列并行 gather（若 SP 开启；之后 final_layer 输出完整 logits） |
| 通信 | VAE tile gather `all_gather` | `vae.py`: `_persistent_tile_gather` | 分布式 VAE tile-parallel 解码时按 tile 聚合并回写 |
| 异步拷贝 | `PinnedChunkRing.transfer` + `ev.landed.query()` | `chunked_video.py` | 视频 chunk uint8 到 pinned host 的 copy-stream 异步 D2H，与下一 clip 解码重叠 |
| 线程/封装 | `ChunkedMP4Encoder` + `mux_av_video_audio_bytes` | `media_utils.py` / `chunked_video.py` | 独立线程做 PyAV H.264/AAC 封装，有界 queue/backpressure |

---

## 4. 代表性 case 的阶段耗时表

### 4.1 4 卡 V1 T2VA 4step 15s（default vs fastest）

| 阶段 | default (BF16+official VAE) | fastest (MXFP8+LightVAE+H3_LOSSY_OPT=1) |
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

### 4.2 4 卡 Omni Ref2VA 3图 10s（default vs fastest）

| 阶段 | default (BF16+official VAE) | fastest (MXFP8+LightVAE+H3_LOSSY_OPT=1) |
|---|---:|---:|
| request/队列/其它开销 | 0.410 | 0.386 |
| encode_prompt | 0.000（cache） | 0.000（cache） |
| visual cond (`_encode_local_media`) | 0.039 | 0.041 |
| DiT diffuse（8 steps） | 55.413 | 45.753 |
| audio VAE decode（日志拆分） | 2.023 | 0.071 |
| video VAE decode + MP4 mux（日志拆分） | 5.189 | 1.788 |
| decode_to_mp4_wall_s（合计） | 7.237 | 1.894 |
| **E2E（x-inference-time-s）** | **63.099** | **48.075** |

**收益分解**：E2E 节省 **15.024s**，其中 DiT 节省 **9.660s**（约 64%），decode 节省 **5.343s**（约 36%）；visual/queue 基本不变。

### 4.3 8 卡 V1 T2VA 4step 15s（fastest）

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

### 4.4 8 卡 Omni Ref2VA 3图 10s（fastest）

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

### 4.5 Fl2VA 5s（4卡 fastest，带 prompt 编码）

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

### 4.6 音视频参考 10s（4卡 fastest，带 prompt/媒体编码）

| 阶段 | fastest 4卡 Omni Ref2VA 音视频 10s |
|---|---:|
| request/队列/其它开销 | 0.428 |
| encode_prompt | 1.462 |
| visual cond (`_encode_local_media`) | 2.043 |
| DiT diffuse（8 steps） | 65.775 |
| audio VAE decode | 0.071 |
| video VAE decode + MP4 mux | 1.790 |
| decode_to_mp4_wall_s | 1.897 |
| **E2E** | **71.643** |

> 此 case 同时体现 R4/R5 主线程串行（encode_prompt→媒体编码）与 R2/R3 噪声 worker 并行：`encode_prompt=1.462s`、`_encode_local_media=2.043s` 均出现在关键路径上；视频参考的 clip cache 命中时降为 ~0.08s。

---

## 5. 串并行关系与数据口径总结

- **串行**：
  - 请求准备：R0 → R1 → R4 → R5 → R6（主线程内部顺序）；
  - Denoise：每个 step 之间、每个 step 内 50 个 block 之间、block 内 Main 的 `norm → QKV/norm/RoPE → attention → gate residual/out_proj → norm2/MLP`；
  - Decode：audio decode → host copy → session start；video temporal clip 的 NPU decode 之间（同一 NPU stream）；
  - 通信结果使用前均有 event/sync 依赖（`ev_q` / `ev_kv` / `gate_ready` / `ev_qkv` / `ev_out` / `ev_rev` / `gate_ready_event` / `ev_gather` / `landed`）。
- **并行**：
  - 请求准备：`encode_prompt` + `_encode_local_media`（主线程） **∥** `_cached_initial_noise`（CPU worker1） **∥** `_cached_visual_noise`（CPU worker2 / 多条件内部线程池）；
  - DiT block：Q norm/RoPE **∥** KV GEMM（fastest split 路径）；gate GEMM（Aux）**∥** Main attention/Ulysses；chunk c attention（Main）**∥** chunk c+1 前向 A2A / chunk c-1 反向 A2A（Comm）；defer gate `all_gather_into_tensor`（Comm）**∥** Main 后处理等待准备；
  - Decode：clip k NPU decode **∥** clip k 的异步 D2H copy（copy stream）**∥** clip k-1 PyAV H.264/AAC mux（mux thread）。
- **数据口径**：
  - `e2e_s` 来自响应头 `x-inference-time-s`；`encode_prompt_s` / `visual_cond_s` / `diffuse_s` 来自 `x-stage-durations`；
  - `audio_decode_wall_s` / `audio_host_copy_s` / `video_decode_to_mp4_wall_s` / `decode_to_mp4_wall_s` 来自 `service.log` 的 `H3 decode wall breakdown`（按请求顺序与 5/10/15s 对齐）；
  - “request/队列/其它开销” = `e2e_s - diffuse_s - encode_prompt_s - visual_cond_s - decode_to_mp4_wall_s`，包含请求解析、队列、响应封装等；`audio/video` 拆分与 `decode_to_mp4_wall_s` 存在少量序列化/同步差异；
  - 每 step / 每 block 时间为 `diffuse_s` 除以步数/50 的推导值，仅作调用层级的量级参考，不是单 kernel profile。

## 6. 对比图/引用

- 全量 4/8 卡 default/fastest 表：`../04-latest/performance-summary.md`
- 阶段拆分图：`../02-analysis/figures/baseline_omni_stage_breakdown.svg`
- 4/8 卡 E2E 图：`../02-analysis/figures/cleanup_fastest_4_8_e2e.svg`、`cleanup_default_4_8_e2e.svg`
- 并行调用流图（三 stream）：`../02-analysis/figures/h3_call_flow_parallel.svg`
- HTML 调用流程视图：`../02-analysis/profiling_report.html`（含 flow 卡片与三 stream 细节）
- 原始 headers：`../03-experiments/raw-cleanup-4card/`、`raw-cleanup-8card/`；原始 decode 细分：对应 phase `service.log` 中 `H3 decode wall breakdown`。

## 7. 如何复现/采集

- 每次请求保存 `headers/*.hdr`（`x-inference-time-s` / `x-stage-durations` / `x-peak-memory-mb`）。
- 解析 `service.log` 中 `H3 decode wall breakdown`（audio/video/decode_to_mp4）用于拆分 decode。
- `e2e_s`、`diffuse_s`、`encode_prompt_s`、`visual_cond_s` 来自 headers；`audio_decode_wall_s`/`video_decode_to_mp4_wall_s` 来自日志；其余为残差项并在表中注明。
- 若需重新确认并行路径，可检索日志中的 `FastH3 uneven-chunk attention active` / `FastH3 head-chunk overlap active` / `H3 QTrim KV256 active` / `H3 BSA pair-split fused masks active` / `H3 VAE tiled decode stack_tiling enabled` / `FastH3 shared activation MXFP8 quant active`。
