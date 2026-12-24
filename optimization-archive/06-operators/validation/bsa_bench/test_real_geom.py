import os, sys
sys.path.insert(0, "/vllm-workspace/vllm-omni")
import torch, torch_npu
torch.npu.set_device(0); dev=torch.device("npu:0")
from vllm_omni.diffusion.models.minimax_h3.attention.fastvideo_h3 import _get_h3_npu_tile64_indices
from vllm_omni.diffusion.attention.ops.h3_fused_layout import transpose_pad_pool

def timed(fn, warm=3, rep=8):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep): fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e)/rep

full_index, pad_idx, sizes_f, block_sizes = _get_h3_npu_tile64_indices((537,1206),(107,24,42),dev)
torch.npu.synchronize()
print("T", full_index.numel(), "pad", pad_idx.numel(), "kb", block_sizes.numel(), "sum_sizes", int(block_sizes.sum().item()), flush=True)
B,H,D=1,14,128; S=109599; T=full_index.numel()
x=torch.randn((B,S,H,D),device=dev,dtype=torch.bfloat16)
def new_pipe():
    qt=x.index_select(1, full_index)
    out,psum=transpose_pad_pool(qt, block_sizes, 1810, 64, True)
    return out, psum/sizes_f
def old_pipe():
    qt=x.index_select(1, full_index)
    qt[:, pad_idx]=0
    out=qt.permute(0,2,1,3).contiguous()
    pool=out[:,:,:1810*64].view(B,H,1810,64,D).to(torch.float32).sum(3)/sizes_f
    return out, pool
out,pool=new_pipe(); ref,rpool=old_pipe(); torch.npu.synchronize()
print("out maxdiff", (out.float()-ref.float()).abs().max().item(),
      "pool maxdiff", (pool-rpool).abs().max().item(),
      "pool rel", ((pool-rpool).abs()/(rpool.abs()+1e-6)).mean().item(),
      "nan", out.isnan().any().item(), "shapes", tuple(out.shape), tuple(pool.shape), flush=True)
ms_new=timed(new_pipe); ms_old=timed(old_pipe)
print(f"real geom per tensor old={ms_old:.3f} ms new={ms_new:.3f} ms save={ms_old-ms_new:.3f} ms", flush=True)
# gate
def new_gate():
    gt=x.index_select(1, full_index)
    return transpose_pad_pool(gt, block_sizes, 1810, 64, False, out_blocks=1810)[0]
def old_gate():
    gt=x.index_select(1, full_index); gt[:, pad_idx]=0
    return gt[:,:1810*64].permute(0,2,1,3).contiguous()
g1=new_gate(); g0=old_gate(); torch.npu.synchronize()
print("gate maxdiff", (g1.float()-g0.float()).abs().max().item(), "ms_new", timed(new_gate), "ms_old", timed(old_gate), flush=True)
