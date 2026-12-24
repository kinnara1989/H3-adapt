import os, sys, ctypes as ct, torch, torch_npu
from pathlib import Path
torch.npu.set_device(0); dev=torch.device("npu:0")
lib=ct.CDLL("/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/analysis/qtrim_live/trim.so")
launch=lib.launch; launch.argtypes=[ct.c_void_p]*11; launch.restype=None
n=674; seq=n*128; prefix=106; keep=57; heads=7
sizes=torch.full((n,),128,device=dev,dtype=torch.int32)
mask=torch.zeros((1,heads,n,n),device=dev,dtype=torch.int8)
mask[...,:prefix]=1; mask[...,:prefix,:]=1
cols=(torch.arange(keep,device=dev)*7+3)%(n-prefix)+prefix
mask[:,:,prefix:,cols]=1
q=torch.randn((1,heads,seq,128),device=dev,dtype=torch.bfloat16)
k=torch.randn_like(q); v=torch.randn_like(q)
route=mask.contiguous()
# rows per block (all 128 for synthetic; but use sizes)
rows=(sizes.cpu().numpy()+31)//32*32
counts=(mask[0,0].sum(-1).cpu().numpy().astype('int32'))
total=n*heads
words=(total*n+127)//128*128
avg=(total+55)//56
order_np=torch.argsort(-torch.tensor((rows*counts)[:,None].repeat(heads,1).T.reshape(-1)), kind='stable').numpy() if False else None
import numpy as np
order=np.argsort(-np.tile(rows*counts,heads),kind='stable').astype(np.int32)
for i in range(28,total,56): order[i:i+28]=order[i:i+28][::-1]
order_t=torch.from_numpy(order).to(dev); rows_t=torch.from_numpy(rows.astype(np.int32)).to(dev)
out=torch.empty_like(q); ws=torch.empty(words,dtype=torch.int32,device=dev); lse=torch.empty(heads*seq,dtype=torch.float32,device=dev)
def run(kv, do_order=True):
    ordt = order_t if do_order else torch.arange(total,dtype=torch.int32,device=dev)
    cfg=np.array([1,heads,heads,128,total,total,128,128,0,n,n,avg,(total+avg-1)//avg,
                  128,kv,1,1,words*4,n*128,n*128,128,kv,128,128,128,128,kv,kv,1,2,2,3],np.int32)
    cfg.view(np.float32)[8]=128**-0.5
    tiling=torch.from_numpy(cfg).to(dev)
    stream=torch.npu.current_stream().npu_stream
    def fn():
        launch(stream,*(x.data_ptr() for x in (q,k,v,ordt,rows_t,out,ws,lse,tiling,route)))
    fn(); torch.npu.synchronize()
    ts=[]
    for _ in range(6):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]
for kv in (int(v) for v in sys.argv[1:] or [256]):
    print("kv",kv,"balanced_ms",round(run(kv,True),3),"seq_ms",round(run(kv,False),3),flush=True)
