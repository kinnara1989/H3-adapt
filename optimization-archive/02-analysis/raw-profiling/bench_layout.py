import sys, torch, torch_npu, statistics
sys.path.insert(0,'/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations')
from h3_fused_layout import transpose_pad_pool, transpose_pad_pool3, gather_transpose_pad_pool
torch.npu.set_device(0); dev=torch.device('npu:0')
S=85940; H=7; D=128; blocks=674; bs=128
x=torch.randn((1,S,H,D),device=dev,dtype=torch.bfloat16)
full_index=torch.randperm(blocks*bs,device=dev)[:blocks*bs]
# make valid mapping (just use arange-ish within S) ; for timing any index okay
full_index=torch.arange(blocks*bs,device=dev,dtype=torch.int64)%S
sizes=torch.full((blocks,),bs,device=dev,dtype=torch.int32)
logical=blocks
def timed(fn,warm=3,rep=10):
    for _ in range(warm): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        s,e=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        s.record(); out=fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)
def cur():
    out=[]
    for t in (x,x,x):
        a=t.index_select(1,full_index)
        out.append(transpose_pad_pool(a,sizes,logical,bs,True)[0])
    return out
def p3():
    q,k,v=[t.index_select(1,full_index) for t in (x,x,x)]
    return transpose_pad_pool3(q,k,v,sizes,logical,bs)[:3]
def gather():
    return [gather_transpose_pad_pool(x,full_index,sizes,logical,bs,True)[0] for _ in range(3)]
for name,fn in [('cur',cur),('pool3',p3),('gather',gather)]:
    ms=timed(fn); print(name, round(ms,4), flush=True)
