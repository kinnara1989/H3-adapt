"""Single-head BF16 replay. Offline metadata construction is excluded from timing."""
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch_npu
import triton
import triton.language as tl
import mindiesd.layers.flash_attn.sparse_flash_attn


@triton.jit
def variable_bsa(Q,K,V,WORK,OFFSETS,IDS,ZEROS,O,LSE,NWORK,
                 SCALE:tl.constexpr, BT:tl.constexpr, BM:tl.constexpr, BN:tl.constexpr):
    # Entries point to aligned subtiles. Residual padding inside a subtile
    # is already zero in the captured layout, and remains in the softmax.
    for i in range(tl.program_id(0), NWORK, 28):
        start = tl.load(WORK+i)
        qb = start // BT
        lo = tl.load(OFFSETS+qb)
        hi = tl.load(OFFSETS+qb+1)
        skipped = tl.load(ZEROS+qb)
        rows = start + tl.arange(0,BM)
        d = tl.arange(0,128)
        ptr = rows[:,None]*128+d[None,:]
        q = tl.load(Q+ptr)
        maximum = tl.full([BM],-float('inf'),tl.float32)
        den = tl.zeros([BM],tl.float32)
        acc = tl.zeros([BM,128],tl.float32)
        for j in tl.range(lo,hi):
            kvrows = tl.load(IDS+j) + tl.arange(0,BN)
            kp = kvrows[:,None]*128+d[None,:]
            k = tl.load(K+kp)
            logits = tl.dot(q,tl.trans(k))*SCALE
            new = tl.maximum(maximum,tl.max(logits,1))
            alpha = tl.math.exp2(maximum-new)
            prob = tl.math.exp2(logits-new[:,None])
            v = tl.load(V+kp)
            acc = acc*alpha[:,None] + tl.dot(prob.to(v.dtype),v)
            den = den*alpha + tl.sum(prob,1)
            maximum = new
        # Incorporate skipped zero logits exactly once, before BF16 rounding.
        final = tl.where(skipped>0,tl.maximum(maximum,0.),maximum)
        factor = tl.math.exp2(maximum-final)
        den = den*factor + skipped*tl.math.exp2(-tl.maximum(final,0.))
        tl.store(O+ptr,(acc*(factor/den)[:,None]).to(tl.bfloat16))
        tl.store(LSE+rows,final*0.6931471805599453+tl.log(den))


def schedule(mask, sizes, tile, bm, bn):
    n = len(sizes)
    assert tile in (64,128) and tile%bm==tile%bn==0 and mask.shape==(n,n)
    assert np.all((sizes>0)&(sizes<=tile)) and mask.any(1).all()
    work = np.flatnonzero((np.arange(0,tile,bm)<sizes[:,None]).ravel())*bm
    # CSR per logical query block, shared by all its subtiles.
    kept = np.arange(0,tile,bn)<sizes[:,None]
    selected = mask[:,:,None] & kept[None,:,:]
    ids = np.nonzero(selected.reshape(n,-1))[1]*bn
    counts = selected.sum((1,2))
    zeros = mask.sum(1,dtype=np.int64)*tile-counts*bn
    assert np.all(zeros>=0) and counts.sum()==len(ids)
    return work,np.r_[0,counts.cumsum()],ids,zeros


def fixture(rank):
    meta=json.loads((rank/'meta.json').read_text())
    kb=meta['shape'][-1]
    bits=np.fromfile(rank/'mask.bin',np.uint8,count=kb*((kb+7)//8))
    mask=np.unpackbits(bits.reshape(kb,-1),axis=1,count=kb)
    qkv=torch.load(rank/'head0.pt',map_location='cpu',weights_only=True)
    return meta['tile'],np.array(meta['sizes']),mask,qkv


def bench(name,data,bm=64,bn=64):
    tile,sizes,mask,qkv=data
    n=len(sizes)
    assert not mask[:n,n:].any()
    work,offsets,ids,zeros=schedule(mask[:n,:n],sizes,tile,bm,bn)
    valid=(np.arange(tile)<np.pad(sizes,(0,len(mask)-n))[:,None]).reshape(-1)
    for x in qkv:
        assert x.shape==(1,1,len(mask)*tile,128) and not x[0,0,~valid].count_nonzero()
    q,k,v=[x.contiguous().npu() for x in qkv]
    metadata=[torch.from_numpy(a.astype(np.int32)).npu() for a in (work,offsets,ids,zeros)]
    route=torch.from_numpy(mask.astype(np.int8)).npu()[None,None]
    def native(lse=0):
        return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=route,
            block_shape=[tile,tile],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=1,
            scale_value=128**-.5,inner_precise=4,softmax_lse_flag=lse)
    def compact():
        out=torch.zeros_like(q)
        lse=torch.zeros(q.shape[2],device=q.device,dtype=torch.float32)
        variable_bsa[(28,)](q,k,v,*metadata,out,lse,len(work),128**-.5*1.4426950408889634,tile,bm,bn)
        return out,lse
    ref,rl=native(1)
    out,ls=compact()
    a,b=[x.cpu()[0,0,valid].float() for x in (ref,out)]
    dl=(ls.cpu()[valid]-rl.cpu().flatten()[valid]).abs()
    diff=(a-b).abs()
    assert torch.isfinite(diff).all() and torch.isfinite(dl).all()
    cos=torch.nn.functional.cosine_similarity(a.double().flatten(),b.double().flatten(),dim=0).item()
    # Check both kernels against a reference independent of MindIE's softmax mode.
    probes=np.unique([0,n//2,n-1,int(sizes.argmin()),int(dl.argmax().item()//tile)])
    oracle=[]
    for block in probes:
        keep=np.repeat(mask[block].astype(bool),tile)
        row=block*tile
        logits=qkv[0][0,0,row].double() @ qkv[1][0,0,keep].double().T * (128**-.5)
        target=logits.softmax(0) @ qkv[2][0,0,keep].double()
        oracle.append([float((x[0,0,row].cpu().double()-target).abs().max()) for x in (ref,out)] +
                      [float((x.flatten()[row].cpu().double()-logits.logsumexp(0)).abs()) for x in (rl,ls)])
    print('FP64 sampled max native/compact output then LSE:',np.max(oracle,axis=0),flush=True)
    times={native:[],compact:[]}
    for i in range(6):
        for fn in (native,compact)[::1 if i%2==0 else -1]:
            s,e=[torch.npu.Event(enable_timing=True) for _ in range(2)]
            s.record()
            for _ in range(4): fn()
            e.record()
            torch.npu.synchronize()
            times[fn].append(s.elapsed_time(e)/4)
    old,new=[median(times[f]) for f in (native,compact)]
    pairs=np.diff(offsets)[work//tile].sum()*bm*bn
    saving=100*(1-pairs/(mask[:n,:n].sum()*tile**2))
    print(f'{name} {tile=} {bm=} {bn=} work_skip={saving:.2f}% native={old:.4f}ms compact={new:.4f}ms max={diff.max():.6g} mean={diff.mean():.6g} cos={cos:.8f} lse_max={dl.max():.6g}',flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    for rank in map(Path,sys.argv[1:]):
        data=fixture(rank)
        bench(rank.parent.name,data,64,64 if data[0]==128 else 32)
