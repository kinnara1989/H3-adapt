import sys, torch, torch_npu
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
from h3_fused_layout import untile_only
torch.npu.set_device(0); dev=torch.device("npu:0")
H=7; T=86272; S=85940; D=128
out_bnhd=torch.randn((1,H,T,D),device=dev,dtype=torch.bfloat16)
untile=torch.randperm(T,device=dev)[:S].to(torch.int64)
def old():
    x=out_bnhd[:,:,:673*128]
    xb=x.permute(0,2,1,3).contiguous()
    return xb[:,untile].contiguous()
def new(rows=64):
    return untile_only(out_bnhd, untile, 128, rows=rows)
def bench(fn,iters=10):
    fn(); torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]
ref=old(); torch.npu.synchronize()
print("old ms", round(bench(old),4))
for rows in (32,64,128):
    try:
        y=new(rows); torch.npu.synchronize()
        print(f"new rows={rows} ms={bench(lambda: new(rows)):.4f} equal={torch.equal(y,ref)}")
    except Exception as exc:
        print(f"new rows={rows} FAILED {type(exc).__name__} {str(exc)[:150]}")
