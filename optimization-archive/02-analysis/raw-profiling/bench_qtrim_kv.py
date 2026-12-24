"""A/B Ascend-C Q-row trimming on captured single-head BF16 fixtures."""
import ctypes as ct
import os
import json
import sys
from pathlib import Path
from statistics import median
from bench_variable_bsa import fixture, torch, np


def replay(rank, launch):
    tile,sizes,mask,qkv=fixture(rank)
    n=len(sizes)
    assert not mask[:n,n:].any()
    mask=mask[:n,:n].copy()
    h=int(os.getenv('H3_HEADS','1'))
    if h!=1:
        shape=json.loads((rank/'meta.json').read_text())['shape']
        assert shape[:2]==[1,h]
        m=shape[-1]
        bits=np.fromfile(rank/'mask.bin',np.uint8,count=h*m*((m+7)//8))
        mask=np.unpackbits(bits.reshape(h,m,-1),axis=-1,count=m)[:,:n,:n].copy()
    else:
        mask=mask[None]
    # Only head 0 was captured in full; use separate identical QKV copies with distinct real routes.
    q,k,v=[x[:,:,:n*tile].npu().repeat(1,h,1,1) for x in qkv]
    route=torch.from_numpy(mask.astype(np.int8))[None].npu()
    def native():
        return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=route,
            block_shape=[tile,tile],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=h,
            scale_value=128**-.5,inner_precise=4,softmax_lse_flag=1)
    ref,rl=native()
    o,l=torch.empty_like(ref),torch.empty_like(rl)
    counts=mask.sum(-1,dtype=np.int32).ravel()
    assert counts.min()>0
    total=h*n
    words=(total*n+127)//128*128
    ws=torch.empty(words+total+128,dtype=torch.int32,device='npu')
    avg=(total+55)//56
    kv=int(os.getenv('H3_KV_TILE','256'))
    assert kv in (128,256,384,512)
    cfg=np.array([1,h,h,128,total,total,tile,tile,0,n,n,avg,(total+avg-1)//avg,128,kv,1,1,words*4,n*tile,n*tile,
                  128,kv,128,128,128,128,kv,kv,1,2,2,3],np.int32)
    cfg.view(np.float32)[8]=128**-.5
    tiling=torch.from_numpy(cfg).npu()
    stream=torch.npu.current_stream().npu_stream
    valid=np.tile((np.arange(tile)<sizes[:,None]).ravel(),h)
    ref=ref.cpu().reshape(-1,128)[valid]
    rl=rl.cpu().flatten()[valid]
    def variant(rows,order):
        tasks=torch.tensor(order,dtype=torch.int32,device='npu')
        lengths=torch.tensor(rows,dtype=torch.int32,device='npu')
        def run():
            launch(stream,*(x.data_ptr() for x in (q,k,v,tasks,lengths,o,ws,l,tiling,route)))
        return run
    rows=(sizes+31)//32*32
    # Distribute expensive dense tasks first, zigzagging across the 28 workers.
    order=np.argsort(-(np.tile(rows,h)*counts),kind='stable')
    for j in range(28,total,56):
        order[j:j+28]=order[j:j+28][::-1]
    fns=dict(native=native,full=variant(np.full(n,tile),np.arange(total)),
             trim=variant(rows,np.arange(total)),balanced=variant(rows,order))
    for name,fn in list(fns.items())[1:]:
        o.fill_(float('nan'))
        l.fill_(float('nan'))
        # ctypes enqueues directly, outside torch_npu's asynchronous task queue.
        torch.npu.synchronize()
        fn()
        torch.npu.synchronize()
        a=o.cpu().reshape(-1,128)[valid]
        b=l.cpu().flatten()[valid]
        bad=~torch.isfinite(a).all(1)|~torch.isfinite(b)
        if bad.any():
            ids=np.flatnonzero(valid)[bad.numpy()]
            print(name,'bad rows',len(ids),ids[:12],np.unique(rows[ids//tile%n],return_counts=True),flush=True)
            raise ValueError('nonfinite valid rows')
        print(rank.parent.name,name,'exact output/LSE',torch.equal(a,ref),torch.equal(b,rl),flush=True)
        if name=='full':
            assert np.array_equal(ws[words:words+total].cpu().numpy(),counts)
            assert torch.equal(ref,a) and torch.equal(rl,b)
            base,bl=a,b
        else:
            assert torch.equal(base,a) and torch.equal(bl,b)
    times={k:[] for k in fns}
    reps=6 if h==1 else 2
    for i in range(8):
        for key in list(fns)[::1 if i%2==0 else -1]:
            s,e=[torch.npu.Event(enable_timing=True) for _ in range(2)]
            s.record()
            for _ in range(reps): fns[key]()
            e.record()
            torch.npu.synchronize()
            times[key].append(s.elapsed_time(e)/reps)
    print(rank.parent.name,'ms', {k:round(median(t),4) for k,t in times.items()},flush=True)


if __name__=='__main__':
    assert os.environ.get('TASK_QUEUE_ENABLE')=='0', 'direct launches require synchronous host submission'
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    launch=ct.CDLL(str(Path(sys.argv[1]).resolve())).launch
    launch.argtypes=[ct.c_void_p]*11
    launch.restype=None
    for rank in map(Path,sys.argv[2:]):
        replay(rank,launch)
