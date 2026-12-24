import os, sys, ctypes, numpy as np, torch, torch_npu
os.environ.setdefault("FASTH3_QTRIM_LIB", "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/analysis/qtrim_live/queue.so")
torch.npu.set_device(0); dev=torch.device("npu:0")
enq=ctypes.CDLL(os.environ["FASTH3_QTRIM_LIB"]).enqueue
enq.argtypes=[ctypes.c_void_p]*11; enq.restype=ctypes.c_int
n=674; seq=n*128; prefix=106; keep=57; heads=7; kv=int(sys.argv[1]) if len(sys.argv)>1 else 256
sizes=torch.full((n,),128,device=dev,dtype=torch.int32)
mask=torch.zeros((1,heads,n,n),device=dev,dtype=torch.int8)
mask[...,:prefix]=1; mask[...,:prefix,:]=1
cols=(torch.arange(keep,device=dev)*7+3)%(n-prefix)+prefix
mask[:,:,prefix:,cols]=1
q=torch.randn((1,heads,seq,128),device=dev,dtype=torch.bfloat16); k=torch.randn_like(q); v=torch.randn_like(q)
rows=(sizes.cpu().numpy().astype(np.int32)+31)//32*32
counts=np.full(n,prefix+keep,dtype=np.int32); counts[:prefix]=len(rows)
if len(rows)<n:
    rows=np.append(rows,np.int32(32)); counts[-1]=1
total=n*heads
order=np.argsort(-np.tile(rows*counts,heads),kind='stable').astype(np.int32)
for i in range(28,total,56): order[i:i+28]=order[i:i+28][::-1]
words=(total*n+127)//128*128; avg=(total+55)//56
cfg=np.array([1,heads,heads,128,total,total,128,128,0,n,n,avg,(total+avg-1)//avg,128,kv,1,1,words*4,n*128,n*128,128,kv,128,128,128,128,kv,kv,1,2,2,3],np.int32)
cfg.view(np.float32)[8]=128**-0.5
order_t=torch.from_numpy(order).to(dev); rows_t=torch.from_numpy(rows).to(dev); cfg_t=torch.from_numpy(cfg).to(dev)
out=torch.empty_like(q); ws=torch.empty(words+total+128,dtype=torch.int32,device=dev); lse=torch.empty(heads*seq,dtype=torch.float32,device=dev)
stream=torch.npu.current_stream().npu_stream
args=(q,k,v,order_t,rows_t,out,ws,lse,cfg_t,mask.contiguous())
def run():
    if enq(stream, *(x.data_ptr() for x in args)): raise RuntimeError("enqueue failed")
run(); torch.npu.synchronize()
ts=[]
for _ in range(6):
    s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
    s.record(); run(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
ts.sort(); print("kv",kv,"ms",round(ts[len(ts)//2],3),flush=True)
