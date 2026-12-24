import torch, torch_npu, statistics, time
torch.npu.set_device(0); dev=torch.device('npu:0')
def timed(fn, warm=3, rep=10):
    for _ in range(warm): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        s,e=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        s.record(); out=fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)
for S,H,world,hl in [(21488,56,4,14),(12576,56,4,14),(30560,56,4,14)]:
    x=torch.randn((1,S,H,128),device=dev,dtype=torch.bfloat16)
    mb=x.numel()*2/1e6
    a=timed(lambda: x.reshape(1,S,world,hl,128).permute(2,1,0,3,4).contiguous())
    b=timed(lambda: x.reshape(S,world,hl,128).permute(1,0,2,3).contiguous())
    # chunk half heads
    c=timed(lambda: x.reshape(1,S,world,hl,128)[:,:,:,:7,:].permute(2,1,0,3,4).contiguous())
    # copy contiguous same size baseline
    d=timed(lambda: x.clone())
    print(S, 'mb',round(mb,1),'5d',round(a,3),'4d',round(b,3),'half',round(c,3),'clone',round(d,3), 'GB/s 5d',round(mb/a,1), flush=True)
