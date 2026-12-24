import torch, torch_npu, time
torch.npu.set_device(0)
dev=torch.device("npu:0")
s_local=12576; h_total=56; dim=128
q=torch.randn((1,s_local,h_total,dim),device=dev,dtype=torch.bfloat16)
counts=[14,15,13,14]
starts=[0]
for c in counts[:-1]: starts.append(starts[-1]+c)
offsets=[]; cur=0
for c in counts: offsets.append(cur); cur+=s_local*c

def bench(fn,iters=10):
    fn(); torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]

def rect_copy():
    x4=q.as_strided((1,s_local,4,14,dim),(s_local*h_total*dim,h_total*dim,14*dim,dim,1))
    send=x4.permute(2,1,0,3,4).contiguous()
    return send

send_buf=torch.empty((s_local*h_total,dim),device=dev,dtype=torch.bfloat16)
def ragged_copy():
    src0=q[0]
    for d,c in enumerate(counts):
        st=starts[d]; off=offsets[d]; n=s_local*c
        send_buf[off:off+n].view(s_local,c,dim).copy_(src0[:,st:st+c,:])
    return send_buf

def cat_copy():
    src0=q[0]
    return torch.cat([src0[:,starts[d]:starts[d]+counts[d],:].reshape(-1,dim) for d in range(4)],dim=0)

print("rect_copy ms", bench(rect_copy))
print("ragged_copy ms", bench(ragged_copy))
print("cat_copy ms", bench(cat_copy))
