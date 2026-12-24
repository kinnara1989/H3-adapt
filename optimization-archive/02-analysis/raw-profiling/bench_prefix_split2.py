"""Benchmark dense-prefix + sparse-video decomposition on Ref2VA tile128 shapes."""
import sys, statistics
import torch, torch_npu
import mindiesd.layers.flash_attn.sparse_flash_attn

torch.npu.set_device(0)
dev = torch.device('npu:0')

def make_mask(prefix, video, topk, blocks, H):
    mask = torch.zeros((1, H, blocks, blocks), dtype=torch.int8)
    mask[:, :, :prefix, :] = 1
    mask[:, :, prefix:prefix+video, :prefix] = 1
    idx = torch.rand(1, H, video, video).topk(topk, dim=-1, sorted=False).indices
    rows = torch.zeros((1, H, video, blocks), dtype=torch.int8)
    rows[..., :prefix] = 1
    rows.scatter_(-1, idx + prefix, 1)
    mask[:, :, prefix:prefix+video, :] = rows
    return mask.to(dev).contiguous()

def timed(fn, warm=2, rep=5):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        s,e=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        s.record(); out=fn(); e.record(); torch.npu.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), out

def bsa(q,k,v,mask,H,lse=0):
    if lse:
        return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=mask,
            block_shape=[128,128],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=H,
            scale_value=128**-0.5,inner_precise=4,softmax_lse_flag=1)
    return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=mask,
        block_shape=[128,128],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=H,
        scale_value=128**-0.5,inner_precise=4)[0]

def dense(q,k,v,H):
    return torch_npu.npu_fusion_attention(q,k,v,head_num=H,input_layout='BNSD',scale=128**-0.5,
        pre_tockens=2147483647,next_tockens=2147483647,keep_prob=1.0)[0]

def case(name, prefix, video, topk, H):
    logical=prefix+video; blocks=logical+(logical%2)
    mask=make_mask(prefix,video,topk,blocks,H)
    if blocks>logical: mask[:,:,-1,0]=1
    q,k,v=[torch.randn((1,H,blocks*128,128),device=dev,dtype=torch.bfloat16) for _ in range(3)]
    if blocks>logical:
        for t in (q,k,v): t[:,:,logical*128:]=0
    ms_n, out_n = timed(lambda: bsa(q,k,v,mask,H))
    split=prefix*128; end=logical*128
    qp=q[:,:,:split].contiguous(); qv=q[:,:,split:].contiguous()
    kp=k[:,:,:end].contiguous(); vp=v[:,:,:end].contiguous()
    mp=mask[:,:,:prefix].contiguous(); mv=mask[:,:,prefix:].contiguous()
    ms_dp, out_dp = timed(lambda: dense(qp,kp,vp,H))
    ms_tail, out_tail = timed(lambda: bsa(qv,k,v,mv,H))
    def split_fn():
        head=dense(q[:,:,:split].contiguous(), k[:,:,:end].contiguous(), v[:,:,:end].contiguous(), H)
        tail=bsa(q[:,:,split:].contiguous(), k, v, mask[:,:,prefix:].contiguous(), H)
        return torch.cat((head,tail),dim=2)
    ms_s, out_s = timed(split_fn)
    d=(out_s[:,:,:end].float()-out_n[:,:,:end].float()).abs()
    print(f'{name} H={H} blocks={blocks} native={ms_n:.3f} dense_prefix={ms_dp:.3f} tail={ms_tail:.3f} split={ms_s:.3f} gain={100*(1-ms_s/ms_n):.2f}% maxdiff={d.max().item():.6f}', flush=True)

if __name__=='__main__':
    torch.manual_seed(0)
    for H in (14,7):
        case('img124',103,360,36,H)
        case('img243',106,567,57,H)
        case('va243',75,342,34,H)
        case('va243b',75,567,57,H)
