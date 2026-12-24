import os, sys, ctypes, heapq, numpy as np, torch, torch_npu
os.environ.setdefault("FASTH3_QTRIM_LIB", "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/analysis/qtrim_live/queue.so")
torch.npu.set_device(0); dev=torch.device("npu:0")
enq=ctypes.CDLL(os.environ["FASTH3_QTRIM_LIB"]).enqueue
enq.argtypes=[ctypes.c_void_p]*11; enq.restype=ctypes.c_int
n=674; seq=n*128; prefix=106; keep=57; heads=7; kv=256
sizes=torch.full((n,),128,device=dev,dtype=torch.int32)
mask=torch.zeros((1,heads,n,n),device=dev,dtype=torch.int8)
mask[...,:prefix]=1; mask[...,:prefix,:]=1
cols=(torch.arange(keep,device=dev)*7+3)%(n-prefix)+prefix
mask[:,:,prefix:,cols]=1
route=mask.contiguous()
torch.manual_seed(0)
q=torch.randn((1,heads,seq,128),device=dev,dtype=torch.bfloat16); k=torch.randn_like(q); v=torch.randn_like(q)
rows=(sizes.cpu().numpy().astype(np.int32)+31)//32*32
counts=np.full(n,prefix+keep,dtype=np.int32); counts[:prefix]=len(rows)
if len(rows)<n: rows=np.append(rows,np.int32(32)); counts[-1]=1
total=n*heads
cost=np.tile(rows.astype(np.int64)*counts.astype(np.int64),heads)
base=np.argsort(-cost,kind='stable').astype(np.int32)
snake=base.copy()
for i in range(28,total,56): snake[i:i+28]=snake[i:i+28][::-1]
def make_greedy(base, cores=28):
    order=np.empty(total,dtype=np.int32)
    quota=[(total - c + cores - 1)//cores for c in range(cores)]
    heap=[(0,c) for c in range(cores)]; heapq.heapify(heap)
    load=[0]*cores
    per=[[] for _ in range(cores)]
    for idx in base:
        while True:
            l,c=heapq.heappop(heap)
            if quota[c] > 0:
                break
        per[c].append(int(idx)); quota[c]-=1; load[c]+=int(cost[idx]); heapq.heappush(heap,(load[c],c))
    for c in range(cores):
        for k, idx in enumerate(per[c]):
            order[c+k*cores]=idx
    return order
greedy=make_greedy(base)
seq_order=np.arange(total,dtype=np.int32)
orders={'snake':snake,'seq':seq_order,'greedy':greedy,'sorted_rr':base}
words=(total*n+127)//128*128; avg=(total+55)//56
cfg=np.array([1,heads,heads,128,total,total,128,128,0,n,n,avg,(total+avg-1)//avg,128,kv,1,1,words*4,n*128,n*128,128,kv,128,128,128,128,kv,kv,1,2,2,3],np.int32)
cfg.view(np.float32)[8]=128**-0.5
cfg_t=torch.from_numpy(cfg).to(dev); rows_t=torch.from_numpy(rows).to(dev)
out=torch.empty_like(q); ws=torch.empty(words+total+128,dtype=torch.int32,device=dev); lse=torch.empty(heads*seq,dtype=torch.float32,device=dev)
stream=torch.npu.current_stream().npu_stream
ref=None
for name,ord_np in orders.items():
    ord_t=torch.from_numpy(ord_np).to(dev)
    args=(q,k,v,ord_t,rows_t,out,ws,lse,cfg_t,route)
    def run():
        if enq(stream, *(x.data_ptr() for x in args)): raise RuntimeError('enq')
    run(); torch.npu.synchronize()
    if ref is None: ref=out.clone()
    ok=torch.equal(out,ref)
    ts=[]
    for _ in range(6):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); run(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); print(name,"eq",ok,"ms",round(ts[len(ts)//2],3),flush=True)
