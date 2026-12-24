import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu
from bench_fused_layout2 import run_variant, timed
torch.npu.set_device(0); dev=torch.device("npu:0")
B,S,H,D=1,109599,14,128; T=115840; nb=T//64; kb=T//64
g=torch.Generator().manual_seed(0)
x=torch.randn((B,S,H,D),device=dev,dtype=torch.bfloat16)
starts=torch.arange(kb,dtype=torch.int64)*64
starts[S//64:]=-1
starts=starts.to(dev)
out,pool=run_variant(x,starts,nb,heads=1,do_pool=True,affine=True,T=T)
torch.npu.synchronize()
# reference for valid blocks 0..S//64-1
nbv=S//64
ref=x[:, :nbv*64].reshape(B,nbv,64,H,D).permute(0,3,1,2,4).reshape(B,H,nbv*64,D)
d=(out[:,:,:nbv*64].float()-ref.float()).abs().max().item()
print('affine out maxdiff', d, 'pad block max', out[:,:,nbv*64:].float().abs().max().item() if nbv*64<T else 0)
ref_pool=ref.view(B,H,nbv,64,D).to(torch.float32).sum(3)
print('pool maxdiff', (pool[:,:,:nbv]-ref_pool).abs().max().item())
for rep in [1,10,100]:
    ms=timed(lambda: run_variant(x,starts,nb,heads=1,do_pool=True,affine=True,T=T), warm=2, rep=rep)
    print('rep',rep,'ms',ms)
