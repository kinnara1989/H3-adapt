"""Probe Ascend 950 grouped matmul + SwiGLU fusion.

This is deliberately an operator probe: the production MXFP8 path is FP8
output and this operator's current public contract accepts INT8/INT32 input.
It must not be wired into the model without a numerical bridge.
"""
import os
import time
import torch
import torch_npu

if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "4":
    raise RuntimeError("run on physical device 4 only")
torch.npu.set_device(0)
dev = torch.device("npu:0")
M, K, N = 4096, 5376, 28672
torch.manual_seed(48)
x_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
x, xs = torch_npu.npu_dynamic_mx_quant(x_bf16, dst_type=torch_npu.float8_e4m3fn)
w_bf16 = torch.randn((1, N, K), dtype=torch.bfloat16, device=dev)
w_nk, ws = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=torch_npu.float8_e4m3fn)
w = w_nk.transpose(1, 2).contiguous()
ws = ws.permute(0, 2, 1, 3).contiguous()
xs = xs.reshape(M, -1, 2)
groups = torch.tensor([M], dtype=torch.int64, device=dev)

def timed(fn, warm=2, rep=5):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep): out = fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep, out

try:
    ms, out = timed(lambda: torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x, [w], [ws], xs, groups,
        dequant_mode=2,
        quant_mode=2,
        dequant_dtype=torch.float32,
        quant_dtype=torch.float8_e4m3fn,
        weight_scale_dtype=torch_npu.float8_e8m0fnu,
        x_scale_dtype=torch_npu.float8_e8m0fnu,
    ))
    print("fused_ms", ms, "out_shapes", [tuple(t.shape) for t in out], flush=True)
except Exception as exc:
    print("fused_failed", type(exc).__name__, str(exc)[:600], flush=True)

try:
    # Decode the fused INT8/FP8 result to BF16 for a rough end-to-end MLP
    # cost estimate.  This is not wired into production until numerical
    # comparison against the BF16 MLP is completed.
    swiglu_q, swiglu_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x, [w], [ws], xs, groups,
        dequant_mode=2, quant_mode=2,
        dequant_dtype=torch.float32, quant_dtype=torch.float8_e4m3fn,
        weight_scale_dtype=torch_npu.float8_e8m0fnu,
        x_scale_dtype=torch_npu.float8_e8m0fnu,
    )
    print("fused_contract", tuple(swiglu_q.shape), tuple(swiglu_scale.shape), flush=True)
except Exception:
    pass

try:
    ms1, y = timed(lambda: torch_npu.npu_quant_matmul(
        x, w[0], ws[0], pertoken_scale=xs, output_dtype=torch.bfloat16))
    print("qmm_ms", ms1, "out", tuple(y.shape), flush=True)
except Exception as exc:
    print("qmm_failed", type(exc).__name__, str(exc)[:600], flush=True)
