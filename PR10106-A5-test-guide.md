# PR #10106 A5 验证与 CI 问题处理说明

- PR：<https://github.com/vllm-project/vllm-omni/pull/10106>
- Fork：`kinnara1989/vllm-omni-light-vae`，分支 `main`
- 当前 head：`8872e41e9`（基于最新 main `45f95c5ee`）
- 评审状态：FayeSpica 80/100；ReviewBot P1/P2 已修；剩余主要验证项是 A5/NPU 实测与 buildkite。

---

## 一、CI 失败 1：CUDA `vllm-omni #23279`

### 失败用例
`tests/diffusion/models/minimax_h3/test_file_backed_offload.py::test_cuda_cache_promotion_and_eviction`

```
assert 6 == (((4 + 2) + 0) + 4)
```

期望 4 个 step 的 `blocks_read` 为 `4, 2, 0, 4`（合计 10），实际是 `4, 2, 0, 0`（合计 6）：第 4 步 budget 设为 `(0, 0)` 时本应把 GPU 缓存全部淘汰并重读 4 个块，但没有重读。

### 原始报错（CUDA `vllm-omni #23279`）

```text
tests/diffusion/models/qwen_image/test_qwen_image_fused_qk_norm_rope.py::test_qwen_image_fused_qk_norm_rope_torch_compile_fullgraph_capture
  /usr/local/lib/python3.12/dist-packages/torch/_inductor/lowering.py:2774: UserWarning: Torchinductor does not support code generation for complex operators. Performance may be worse than eager.
    warnings.warn(
-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
Running Summary
=================================================================== short test summary info ====================================================================
FAILED tests/diffusion/models/minimax_h3/test_file_backed_offload.py::test_cuda_cache_promotion_and_eviction - assert 6 == (((4 + 2) + 0) + 4)
===================================== 1 failed, 239 passed, 23 skipped, 11485 deselected, 25 warnings in 377.00s (0:06:17) =====================================
🚨 Error: The command exited with status 1
user command error: exit status 1
```

### 根因
`vllm_omni/diffusion/offloader/block_cache.py` 的 `begin_step` 用分配器 `memory_allocated` 差值来测量每个缓存块占用的 GPU 字节：

```python
before = torch.accelerator.memory_allocated(self.device)
weights = torch.empty(self.sizes[i] // 2, dtype=torch.bfloat16, device=self.device)
self.gpu_sizes[i] = torch.accelerator.memory_allocated(self.device) - before
```

CUDA 缓存分配器复用块时，这个差值可能为 **0 或负数**，导致 `self.gpu_sizes[i] <= 0`。随后 `block_cache_planner._select()` 在 `gpu_budget = 0` 时把零成本块当成"免费"并全部保留，第 4 步不淘汰、不重读，少 4 次。

### 修复
```python
allocated = torch.accelerator.memory_allocated(self.device) - before
self.gpu_sizes[i] = max(self.sizes[i], allocated)
```

- 差值正常（正且大于逻辑大小时）仍采用实际分配成本，保留原有行为；
- 差值为 0/负时回落到逻辑块大小，保证 `gpu_budget = 0` 一定逐出。

### 新增回归测试（本地 CPU 可跑）
- `tests/diffusion/offloader/test_block_cache.py::test_zero_allocation_delta_keeps_logical_gpu_cost`
- `tests/diffusion/models/minimax_h3/test_file_backed_offload.py::test_cache_promotion_and_eviction_with_zero_allocation_delta`
  - 在 CPU 上完整镜像那段 4-step 流程，`memory_allocated` 恒为 0，断言 `blocks_read == 10`。
- 已验证：去掉修复时两个测试均 FAILED；加修复后通过。

---

## 二、CI 失败 2：NPU A5 `vllm-omni-npu-ci #14962`

### 失败用例（8 个）
`tests/diffusion/quantization/test_ascend_online_moe.py`：

- `test_stage_expert_selection[spec0-int8-ar]`
- `test_stage_expert_selection[spec2-mxfp8-ar]`
- `test_stage_expert_selection[spec3-mxfp8-ar]`
- `test_online_moe_weight_only_selects_routed_experts[int8_per_channel_static-int8-ar]`
- `test_online_moe_weight_only_selects_routed_experts[int8_per_channel_static-int8-dit_ascend]`
- `test_online_moe_weight_only_selects_routed_experts[mxfp8-mxfp8-ar]`
- `test_online_moe_weight_only_selects_routed_experts[mxfp8-mxfp8-dit_ascend]`
- `test_online_expert_load[mxfp8]`

报错都是 `get_quant_method(<Mock spec='RoutedExperts'>, ...)` 返回 `None`，期望 `'int8'` / `'mxfp8'` / `AscendOnlineMoEMethod`。

### 原始报错（NPU A5 `vllm-omni-npu-ci #14962`）

```text
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_stage_expert_selection[spec0-int8-ar] - AssertionError: assert None == 'int8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469808706720'>, 'model.experts')
 +    where get_quant_method = <vllm_omni.quantization.int8_config.DiffusionInt8Config object at 0xfffecbf65ee0>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_stage_expert_selection[spec2-mxfp8-ar] - AssertionError: assert None == 'mxfp8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469808696000'>, 'model.experts')
 +    where get_quant_method = <vllm_omni.quantization.mxfp8_config.DiffusionMXFP8Config object at 0xfffed27b6bd0>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_stage_expert_selection[spec3-mxfp8-ar] - AssertionError: assert None == 'mxfp8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469810120256'>, 'model.experts')
 +    where get_quant_method = <vllm_omni.quantization.component_config.ComponentQuantizationConfig object at 0xfffed27b5ca0>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_online_moe_weight_only_selects_routed_experts[int8_per_channel_static-int8-ar] - AssertionError: assert None == 'int8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469918388992'>, 'model.layers.0.mlp.experts')
 +    where get_quant_method = <vllm_omni.quantization.int8_config.DiffusionInt8Config object at 0xfffed2802270>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_online_moe_weight_only_selects_routed_experts[int8_per_channel_static-int8-dit_ascend] - AssertionError: assert None == 'int8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469918393504'>, 'model.layers.0.mlp.experts')
 +    where get_quant_method = <vllm_omni.quantization.int8_config.DiffusionInt8Config object at 0xfffed2803770>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_online_moe_weight_only_selects_routed_experts[mxfp8-mxfp8-ar] - AssertionError: assert None == 'mxfp8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469918396640'>, 'model.layers.0.mlp.experts')
 +    where get_quant_method = <vllm_omni.quantization.mxfp8_config.DiffusionMXFP8Config object at 0xfffed2806e10>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_online_moe_weight_only_selects_routed_experts[mxfp8-mxfp8-dit_ascend] - AssertionError: assert None == 'mxfp8'
 +  where None = get_quant_method(<Mock spec='RoutedExperts' id='281469918398512'>, 'model.layers.0.mlp.experts')
 +    where get_quant_method = <vllm_omni.quantization.mxfp8_config.DiffusionMXFP8Config object at 0xfffed2804920>.get_quant_method
FAILED tests/diffusion/quantization/test_ascend_online_moe.py::test_online_expert_load[mxfp8] - AssertionError: assert False
 +  where False = isinstance(None, <class 'vllm_omni.platforms.npu.layers.moe.online_moe.AscendOnlineMoEMethod'>)
============================================= 8 failed, 12 passed, 23 skipped, 53 deselected, 3 warnings in 3.93s =============================================
🚨 Error: The command exited with status 1
user command error: exit status 1
```

### 根因
这些用例都走 `DiffusionInt8Config` / `DiffusionMXFP8Config` 的 NPU 分支，门禁是：

```python
current_omni_platform.is_npu()
```

本地验证结论：
- `Mock(spec=RoutedExperts)` 的 `isinstance` 正常（True）；
- 模拟 `is_npu() == True` 时，同样的 spec 能正确返回 `'int8'` / `'mxfp8'`；
- `is_npu() == False` 时返回 `None`，与 CI 完全一致。

也就是说，**那个 A5 job 的 pytest 进程里 `current_omni_platform.is_npu()` 为 False**（平台没有被识别成 NPU，例如 runner/容器没把 NPU 设备暴露给进程，或 `torch.npu.is_available()` 为 False）。同一次运行里 `test_minimax_h3_modulation.py` 的 `skipif(not is_npu)` 测试被 skip，也印证了整个进程平台不是 NPU。

与 LightVAE 改动无关：merge 相对 main 只多了 5 个 LightVAE 文件，没有动 `quantization/`、`platforms/` 或该测试文件；只是 PR 改了 `minimax_h3`，CI 把 NPU 这组测试拉起来跑才暴露。

另外，这些用例用 `@hardware_test(res={"npu": "A5"})`，而单平台/单卡时 `hardware_test` 不会加运行时 `skipif`，所以在非 NPU 进程里会直接执行并失败，而不是 skip。

### 处理
给 `tests/diffusion/quantization/test_ascend_online_moe.py` 增加运行时平台门禁（与 `test_minimax_h3_modulation.py` 一致）：

```python
pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU"),
]
```

- 真实 A5 上 `is_npu()` 为 True，测试照常执行；
- 平台未识别的 runner 上会 skip，而不是 fail（本地 CPU 环境验证：该文件 21 skipped）。

**注意**：这只解决 CI 在错误平台上的假失败；NPU 路径本身仍需在真 A5 上跑一次确认（见下文）。

---

## 三、本地已验证结果（vllm 0.35.0+cpu 环境）

测试集：
- `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_lightvae.py`
- `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_tiling.py`
- `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_chunks.py`
- `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_decode_revert.py`
- `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_temporal_patches.py`
- `tests/diffusion/models/minimax_h3/test_minimax_h3_contract.py::test_encode_only_does_not_open_lightvae_checkpoint`
- `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_fused_ops.py`
- `tests/diffusion/models/minimax_h3/test_file_backed_offload.py`
- `tests/diffusion/offloader/test_block_cache.py`
- `tests/diffusion/offloader/test_block_cache_planner.py`
- `tests/helpers/tests/test_mark.py`
- `tests/diffusion/quantization/test_ascend_online_moe.py`

结果：**306 passed, 27 skipped**
- 21 skipped = `test_ascend_online_moe.py`（本地非 NPU，预期 skip）
- 6 skipped = `test_file_backed_offload.py` 的 CUDA 硬件用例（本地无 GPU）

---

## 四、A5 环境操作步骤

### 1. 拉最新 PR 代码

```bash
git clone https://github.com/kinnara1989/vllm-omni-light-vae.git
cd vllm-omni-light-vae
git fetch origin main
git checkout 8872e41e9
```

如果 A5 环境里已有之前那份 PR 树，直接 `git fetch` 后 checkout `8872e41e9` 即可。

### 2. 加载 NPU 环境

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
export VLLM_TARGET_DEVICE=npu
export PYTHONPATH=$PWD:$PYTHONPATH
```

### 3. 确认平台识别（关键）

```bash
python3 -c "import torch, torch_npu; from vllm_omni.platforms import current_omni_platform as p; print(type(p).__name__, p.is_npu(), torch.npu.is_available())"
```

期望输出：

```
NPUOmniPlatform True True
```

如果输出 `UnspecifiedOmniPlatform False False`（或 `is_npu False`），先检查 `npu-smi info` 和 `ASCEND_RT_VISIBLE_DEVICES`——说明当前容器/runner 没挂到 NPU，不是代码问题。

### 4. 跑之前失败的 A5 测试组（即 CI 命令）

```bash
bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
python3 -c "import torch; import torch_npu" && \
exec pytest -s -v \
  tests/diffusion/quantization/test_ascend_online_moe.py \
  tests/diffusion/models/vidu_s3/test_kernels.py \
  tests/diffusion/ar_diffusion/test_segmented_kv_npu.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_modulation.py \
  -m "core_model and npu and A5" --run-level core_model'
```

期望：之前失败的 8 个用例全部通过（`test_stage_expert_selection`、`test_online_moe_weight_only_selects_routed_experts`、`test_online_expert_load[mxfp8]`）。

### 5. 26 层目录加载确认（Faye 要求）

```bash
PYTHONPATH=. python3 - <<'PY'
from vllm_omni.diffusion.models.minimax_h3.lightvae import read_h3_lite_decoder_checkpoint
cp = read_h3_lite_decoder_checkpoint("/mnt/weight/light-vae", teacher_num_layers=36)
p = cp.decode_profile
print("kept_layers:", len(cp.kept_layers))
print("teacher_depth:", cp.config["decoder_num_layers"])
print("image_context_tokens:", p.image_context_tokens)
print("image_context_output_phase:", p.image_context_output_phase)
print("tile_layout:", p.tile_layout)
print("temporal_decode_protocol:", p.temporal_decode_protocol)
PY
```

期望：

```
kept_layers: 26
teacher_depth: 36
image_context_tokens: 5
image_context_output_phase: 3
tile_layout: native
temporal_decode_protocol: released-segment-prepadding-v3
```

### 6. 可选：fused-ops 回归

```bash
pytest -s -v tests/diffusion/models/minimax_h3/test_minimax_h3_vae_fused_ops.py \
  -m "core_model and npu and A5" --run-level core_model
```

期望 25 passed（含 `test_npu_vae_operator_installation_preserves_litevae[unused-lite]`）。

### 7. 结果回收

把第 3、4、5、6 步的输出贴回 PR 评论，并 `@FayeSpica @vllm-omni-review-bot` 请求复审。

如果第 3 步不是 `NPUOmniPlatform True True`，把 `npu-smi info` 和该输出一起发出来，用于判断是否为 runner/设备环境问题。

---

## 五、常见问题

- **测试被 skip 而不是跑**：说明 `current_omni_platform.is_npu()` 为 False，先按第 3 步排查环境。
- **第 3 步正常、第 4 步仍失败**：把失败用例和 traceback 贴出来，可能是 A5 栈版本/算子问题。
- **不要重跑性能 sweep**：Faye 明确说 A5 只做功能/加载验证，不需要重复性能矩阵。
