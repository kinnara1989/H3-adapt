# Code examples and before/after diagrams

> 代码样例是核心 diff 的节选/示意，完整源码见 `05-code/` 与 `06-operators/`。

## 1. 总体优化路径

```mermaid
flowchart LR
  B[Baseline: BF16 / official VAE] --> A[A1-A4: static metadata / stream overlap / topk]
  A --> P[A5 tile64 BSA pair-split]
  P --> F[A6 fused layout]
  F --> MX[MXFP8 optional fused FFN/shared quant]
  F --> Q[Omni: QTrim / uneven / defer gate]
  F --> V[VAE resident / LightVAE / lossy switch]
  MX --> T[Cleanup regression: 4/8 cards]
  Q --> T
  V --> T
```

## 2. A1/A4：静态 layout 缓存与 topk

**Before（示意）**
```python
# 每层重新构造并触发主机同步
partition, sizes, non_pad, untile = _get_h3_tile_metadata(...)
pad_mask = ...
if pad_mask.any():           # host sync
    pad_idx = pad_mask.nonzero()
...
indices = block_map.topk(topk, dim=-1).indices   # sorted=True
```

**After（核心变化）**
```python
@functools.lru_cache(maxsize=32)
def _get_h3_npu_tile64_indices(prefix_segments, video_shape, device, tile_order):
    ...
    pad_idx = pad_mask.nonzero().squeeze(1)   # cached per geometry
    return full_index, pad_idx, sizes_f, block_sizes

# 只构造索引集合，不依赖 top-k 返回顺序
indices = block_map.topk(topk, dim=-1, sorted=False).indices
```

效果：4 卡 DiT 32.4357→31.5948s；输出 MD5 与基线 bitwise 相同。证据：`03-experiments/EXP-20261216-01-*`。

## 3. A2/A9：gate projection 与 A2A overlap

```mermaid
sequenceDiagram
  participant Main as Main stream
  participant Aux as Aux stream
  participant U as Ulysses A2A
  Main->>Main: QKV GEMM + QK norm/RoPE
  Main->>Aux: ready event after QKV ready
  Main->>U: Q/K/V exchange
  Aux->>Aux: gate_compress GEMM
  Aux-->>Main: gate_done event
  U->>U: gate AllToAll (after gate_done)
```

**Before**：gate projection 与 QKV 串行在主 stream 上。
**After**：`_get_gate_overlap_stream`/`wait_event`/`record_stream` 将 gate 投影放 aux stream；`ulysses.py` 在 gate AllToAll 前等待 done event。收益：V1 A123 中 gate overlap A2A 6.279ms（trace window）；DiT 29.1669→28.8765s（A9）。

## 4. A5：BSA pair-split（tile64）

**Before：一次 BSA**
```python
out, _ = torch.ops.mindiesd.block_sparse_attention(
    query=q, key=k, value=v, block_sparse_mask=mask,
    block_shape=[64, 64], scale_value=scale)
```

**After：shared/exclusive 两次 BSA + LSE combine**
```python
# bsa_pair.py
shared, excl, empty = build_pair_masks_triton(mask)
o_s, lse_s = _call_bsa(q, k, v, shared, 128, 64, scale, lse_flag=1)
o_e, lse_e = _call_bsa(q, k, v, excl,    64,  64, scale, lse_flag=1)
out = pair_combine(o_s, o_e, lse_s, lse_e, empty, block_size=64)
```
```python
# Triton pair combine（核心公式，节选）
# out = softmax 合并两路 LSE，等价于拼接 shared/exclusive 分布
```

效果：4 卡 DiT 31.5948→29.7932s（-5.70%）；MD5 `aa65be6f...` 3 次一致；SSIM vs A4 Y 0.7122 / All 0.7840。代码：`06-operators/triton/source/bsa_pair.py`。

## 5. A6：fused layout

**Before：3 个 tensor 分别 transpose/pad/pool**
```python
q_bnhd, q_sum = transpose_pad_pool(q.index_select(1, idx), ...)
k_bnhd, k_sum = transpose_pad_pool(k.index_select(1, idx), ...)
v_bnhd, v_sum = transpose_pad_pool(v.index_select(1, idx), ...)
```

**After：生产固定一次调用（POOL3=0）**
```python
# fastvideo_h3.py
q_bnhd, q_sum = transpose_pad_pool(q.index_select(1, full_index), block_sizes, logical_blocks, block_size, True)
k_bnhd, k_sum = transpose_pad_pool(k.index_select(1, full_index), block_sizes, logical_blocks, block_size, True)
v_bnhd, v_sum = transpose_pad_pool(v.index_select(1, full_index), block_sizes, logical_blocks, block_size, True)
```
Triton kernel `_transpose_pad_pool_kernel` 单 pass 完成 transpose/pad/pool。微基准 1.305→0.606ms（bitwise）；4 卡 DiT 29.7932→29.3777s。代码：`06-operators/triton/source/h3_fused_layout.py`。

## 6. QTrim operator

```mermaid
flowchart LR
  P[h3_qtrim.py: qtrim] --> S[_schedule 生成 order/rows/cfg]
  S --> Q[queue.so: enqueue]
  Q --> O[OpCommand::RunOpApiV2 H3QTrim]
  O --> K[trim.so: AscendC kernel]
  K --> R[out bnhd]
```

`h3_qtrim.py` 调度示例：
```python
order, rows, cfg, words = _schedule(sizes, prefix, keep, n, heads, stream)
out = torch.empty_like(q)
args = (q, k, v, order, rows, out, ws, lse, cfg, mask.contiguous())
_queue()(stream, *(t.data_ptr() for t in args))
```
`qtrim_queue.cpp`：
```cpp
extern "C" int enqueue(void *stream, uint8_t *q, ... ) {
  try {
    at_npu::native::OpCommand::RunOpApiV2("H3QTrim", [=]() -> int {
      launch(stream, q, k, v, order, rows, o, ws, lse, tiling, route);
      return 0;
    });
    return 0;
  } catch (...) { return -1; }
}
```
性能/配置记录见 `06-operators/qtrim/README.md`、`06-operators/qtrim/validation/`（QTrim kv/order/queue 实验脚本与日志）。

## 7. MXFP8 原生参数与自动算子路径

**Before（清理前，示意）**
```bash
export FASTH3_TRANSFORMER_MXFP8=1
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export FASTH3_FUSED_MXFP8_FFN=1
export FASTH3_SHARE_ACT_QUANT=1
```

**After（清理后）**
```bash
# 原生 CLI 选择量化
--diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```
```python
# minimax_h3_blocks.py：按 quant method 自动检测，不再读环境变量
def _is_mxfp8_method(method) -> bool:
    ...
if _is_mxfp8_method(qm) and _is_mxfp8_method(gm):
    # shared activation quant
...
self._fused_mxfp8_ffn = (
    _is_mxfp8_method(self.fc1.quant_method)
    and _is_mxfp8_method(self.fc2.quant_method)
)
```
BF16 自动关闭 MXFP8 路径；MXFP8 失败自动回退线性路径。等价旧 env 行为但消除了 `FASTH3_*` 配置分叉。

## 8. VAE 有损优化统一开关

**Before**：`FASTH3_VAE_STACK_TILING=1` 与 `FASTH3_AUDIO_VAE_BF16=1` 两个开关。
**After**：
```python
# vae.py
if decoder_path is None and os.environ.get("H3_LOSSY_OPT", "0") == "1":
    self.remote.model.stack_tiling = True

self.decode_dtype = (
    torch.bfloat16 if os.environ.get("H3_LOSSY_OPT", "0") == "1" else torch.float32
)
```
默认 `H3_LOSSY_OPT=0`：官方 VAE + audio decode FP32；`H3_LOSSY_OPT=1`：stack_tiling + audio dec_in_proj/decoder BF16（encoder 始终 FP32）。

## 9. 8 卡 DLO OOM 根因与修复

**Before（默认容器 ulimit -l=64MB）**
```text
torch.OutOfMemoryError: allocate_host_memory_slowpath
aclrtMallocHostWithCfg ... error code 207001
```
**After**（不改代码，修改容器/进程限制）：
```bash
# 创建容器时
docker run ... --ulimit memlock=-1:-1 ...

# 或已存在容器（root）
ulimit -Hl unlimited
ulimit -l unlimited
```
验证：8 卡 24/24 case 通过；证据 `03-experiments/EXP-20261223-03-8card-dlo-memlock.md` 与 `07-benchmarks/`。
