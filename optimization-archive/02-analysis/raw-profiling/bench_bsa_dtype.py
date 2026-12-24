import torch, torch_npu, statistics, time
import mindiesd.layers.flash_attn.sparse_flash_attn
torch.npu.set_device(0); dev=torch.device('npu:0')
H=14; prefix=106; video=567; topk=57; logical=prefix+video; blocks=logical+(logical%2)
mask=torch.zeros((1,H,blocks,blocks),dtype=torch.int8)
mask[:,:,:prefix,:]=1; mask[:,:,prefix:,:prefix]=1
idx=torch.rand(1,H,video,video).topk(topk,dim=-1,sorted=False).indices
rows=torch.zeros((1,H,video,blocks),dtype=torch.int8); rows[...,:prefix]=1; rows.scatter_(-1,idx+prefix,1)
mask[:,:,prefix:prefix+video,:]=rows
if blocks>logical: mask[:,:,-1,0]=1
mask=mask.to(dev)
def timed(fn,rep=5):
    for _ in range(2): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        s,e=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)
for dtype in (torch.bfloat16, torch.float16):
    q,k,v=[torch.randn((1,H,blocks*128,128),device=dev,dtype=dtype) for _ in range(3)]
    def fn():
        return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=mask,block_shape=[128,128],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=H,scale_value=128**-0.5,inner_precise=4)[0]
    ms=timed(fn); out=fn(); print(dtype, round(ms,3), 'nan', out.isnan().any().item(), flush=True)
