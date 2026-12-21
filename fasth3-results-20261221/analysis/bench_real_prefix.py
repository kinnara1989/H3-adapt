"""Real BF16 head-0 prefix query replay. Measure gather + BSA + LSE correction + scatter."""
import json
from pathlib import Path
from statistics import median
import sys
import torch
import torch_npu
import mindiesd.layers.flash_attn.sparse_flash_attn


def run(rank):
    meta=json.loads((rank/'meta.json').read_text())
    p,n=meta['prefix'],len(meta['sizes'])
    sizes=torch.tensor(meta['sizes'])
    q,k,v=[x.npu() for x in torch.load(rank/'head0.pt',map_location='cpu',weights_only=True)]
    valid=(torch.arange(128)<sizes[:,None]).flatten().nonzero().flatten()
    nq=int(sizes[:p].sum())
    def indices(ids):
        pad=(-len(ids))%128
        # First invalid token is a verified zero row in all three inputs.
        zero=int((torch.arange(128)>=sizes[:,None]).flatten().nonzero()[0])
        return torch.nn.functional.pad(ids,(0,pad),value=zero).npu()
    qi,ki=indices(valid[:nq]),indices(valid)
    dst=qi[:nq].contiguous()
    zeros=n*128-ki.numel()
    assert zeros>=0
    masks=[torch.ones(1,1,a,b,dtype=torch.int8,device='npu') for a,b in [(p,n),(qi.numel()//128,ki.numel()//128)]]
    def att(a,b,c,idx,lse):
        return torch.ops.mindiesd.block_sparse_attention(query=a,key=b,value=c,block_sparse_mask=masks[idx],
            block_shape=[128,128],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=1,
            scale_value=128**-.5,inner_precise=4,softmax_lse_flag=lse)
    def base(lse=0):
        return att(q[:,:,:p*128],k[:,:,:n*128],v[:,:,:n*128],0,lse)
    def compact():
        o,l=att(q.index_select(2,qi),k.index_select(2,ki),v.index_select(2,ki),1,1)
        l=l.reshape(1,1,-1,1)[:,:,:nq]
        den=1+zeros*torch.exp(-l)
        corrected=(o[:,:,:nq].float()/den).bfloat16()
        res=torch.zeros_like(q[:,:,:p*128])
        res.index_copy_(2,dst,corrected)
        return res,l,den
    ref,ls=base(1)
    out,l,den=compact()
    delta=(ref.index_select(2,dst).float()-out.index_select(2,dst).float()).abs()
    err=(ls.reshape(1,1,-1,1).index_select(2,dst)-l-den.log()).abs()
    assert torch.isfinite(delta).all() and torch.isfinite(err).all()
    def timed(fn):
        a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(12): fn()
        b.record()
        torch.npu.synchronize()
        return a.elapsed_time(b)/12
    times={base:[],compact:[]}
    for i in range(8):
        for fn in (base,compact)[::1 if i%2==0 else -1]:
            times[fn].append(timed(fn))
    old,new=[median(times[fn]) for fn in (base,compact)]
    print(rank.parent.name, f'{zeros=} base_ms={old:.4f} compact_ms={new:.4f} saving={100*(1-new/old):.2f}% max={delta.max().item():.6g} mean={delta.mean().item():.6g} lse_max={err.max().item():.6g}',flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    for case in sorted(Path(sys.argv[1]).glob('omni_opt_*')):
        run(case/'rank0')
