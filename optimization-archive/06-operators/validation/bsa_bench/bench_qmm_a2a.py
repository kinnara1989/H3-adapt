"""Probe the A5 fused quantized MatMul+AllToAll operator."""
import os
import torch
import torch_npu
import torch.distributed as dist

if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "4,5,6,7":
    raise RuntimeError("require physical devices 4,5,6,7")
rank = int(os.environ.get("LOCAL_RANK", 0))
torch.npu.set_device(rank)
dist.init_process_group("hccl")
dev = torch.device("npu", rank)
M, K, N = 1024, 5376, 5376
torch.manual_seed(48 + rank)
x = torch_npu.npu_dynamic_mx_quant(torch.randn((M, K), dtype=torch.bfloat16, device=dev), dst_type=torch_npu.float8_e4m3fn)[0]
w = torch_npu.npu_dynamic_mx_quant(torch.randn((K, N), dtype=torch.bfloat16, device=dev), dst_type=torch_npu.float8_e4m3fn)[0]
xs = torch.ones((M,), dtype=torch.float32, device=dev)
ws = torch.ones((N,), dtype=torch.float32, device=dev)

def call():
    return torch_npu.npu_quant_matmul_all_to_all(
        x, w, dist.group.WORLD.group_name, 4,
        x1_scale=xs, x2_scale=ws,
        x1_quant_mode=3, x2_quant_mode=2,
        all2all_axes=[-1, -2], comm_mode="ai_cpu")

try:
    for _ in range(2): call()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record(); out = None
    for _ in range(5): out = call()
    e.record(); torch.npu.synchronize()
    if rank == 0:
        print("fused_ms", s.elapsed_time(e) / 5, "shape", tuple(out.shape), "dtype", out.dtype, flush=True)
except Exception as exc:
    print("rank", rank, "FAILED", type(exc).__name__, str(exc)[:1000], flush=True)
finally:
    dist.barrier()
    dist.destroy_process_group()
