import sys, torch, torch_npu
sys.path.insert(0,"/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
torch.npu.set_device(0); dev=torch.device("npu:0")
from minimax_h3_blocks import _msplit_gate_rms_norm_rows, _msplit_indexed_gate_rows, _msplit_rms_norm_rows
from vllm_omni.diffusion.layers import indexed_modulation as im
torch.manual_seed(0)
T,H=12576,5376
M=7
x=torch.randn(T,H,device=dev,dtype=torch.bfloat16)
gate=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
branch=torch.randn(T,H,device=dev,dtype=torch.bfloat16)
weight=torch.randn(H,device=dev,dtype=torch.bfloat16)
shift=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
scale=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
indices=torch.randint(0,M,(T,),device=dev,dtype=torch.long)
t0=((T//2)//128)*128
# test gate rms norm
r_full,h_full=im.indexed_gate_rms_norm_scale_shift(x,gate,branch,weight,shift,scale,indices,1e-5)
r=torch.empty_like(x); h=torch.empty_like(x)
_msplit_gate_rms_norm_rows(r,h,x,gate,branch,weight,shift,scale,indices,1e-5,0,t0)
_msplit_gate_rms_norm_rows(r,h,x,gate,branch,weight,shift,scale,indices,1e-5,t0,T-t0)
print("gate_rms exact",torch.equal(r,r_full),torch.equal(h,h_full), (r.float()-r_full.float()).abs().max().item(), (h.float()-h_full.float()).abs().max().item())
# test indexed_gate
o_full=im.indexed_gate(r_full,gate,branch,indices)
o=torch.empty_like(x)
_msplit_indexed_gate_rows(o,r_full,gate,branch,indices,0,t0)
_msplit_indexed_gate_rows(o[t0:],r_full[t0:],gate,branch,indices[t0:],0,T-t0)
print("indexed_gate exact",torch.equal(o,o_full),(o.float()-o_full.float()).abs().max().item())
# test rms norm indexed
rn_full=im.rms_norm_indexed_scale_shift(o,weight,shift,scale,indices,1e-5)
rn=torch.empty_like(x)
_msplit_rms_norm_rows(rn,o,weight,shift,scale,indices,1e-5,0,t0)
_msplit_rms_norm_rows(rn[t0:],o[t0:],weight,shift,scale,indices[t0:],1e-5,0,T-t0)
print("rms exact",torch.equal(rn,rn_full),(rn.float()-rn_full.float()).abs().max().item())
