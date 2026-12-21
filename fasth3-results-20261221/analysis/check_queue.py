"""Exercise queued launch with changing masks, odd block counts and allocator reuse."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import torch_npu
import mindiesd.layers.flash_attn.sparse_flash_attn

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'optimizations'))
from h3_qtrim import qtrim
os.environ['FASTH3_QTRIM_LIB']=str(here/'qtrim_live/queue.so')
torch.npu.set_device(0)
for rank in map(Path,sys.argv[1:]):
    m=json.loads((rank/'meta.json').read_text())
    n=m['shape'][-1]
    masks=np.memmap(rank/'mask.bin',mode='r',dtype='uint8',shape=(400,1,14,n,(n+7)//8))
    sizes=torch.tensor(m['sizes'],device='npu',dtype=torch.int32)
    idx=torch.from_numpy(np.flatnonzero((np.arange(128)<np.array(m['sizes'])[:,None]).ravel())).npu()
    q,k,v=[t.npu().repeat(1,14,1,1) for t in torch.load(rank/'head0.pt',map_location='cpu',weights_only=True)]
    results=[]
    for i in (0,1,49,399):
        mask=torch.from_numpy(np.unpackbits(masks[i],axis=-1,count=n).astype(np.int8)).npu()
        ref,_=torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=mask,
            block_shape=[128,128],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=14,
            scale_value=128**-.5,inner_precise=4)
        out=qtrim(q,k,v,mask,sizes,m['prefix'],sum(m['topk']))
        results.append((out.index_select(2,idx)==ref.index_select(2,idx)).all())
    exact=torch.stack(results).cpu().tolist()
    print(rank.parent.name,n,exact,flush=True)
    assert all(exact)
