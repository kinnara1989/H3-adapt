"""Check real captured P2 head 0, plus sampled cross-step K/V reuse."""
import json
import sys
from pathlib import Path

import numpy as np
import torch


def check(rank):
    meta = json.loads((rank/'meta.json').read_text())
    tile = meta['tile']
    sizes = torch.tensor(meta['sizes'])
    blocks = meta['shape'][-1]
    with (rank/'mask.bin').open('rb') as f:
        bits = np.fromfile(f, np.uint8, blocks*((blocks+7)//8))
    mask = torch.from_numpy(np.unpackbits(bits.reshape(blocks,-1), axis=-1, count=blocks)).bool()
    q,k,v = [x[0,0].float() for x in torch.load(rank/'head0.pt',map_location='cpu',weights_only=True)]
    valid = (torch.arange(tile) < torch.nn.functional.pad(sizes,(0,blocks-len(sizes)))[:,None]).flatten()
    for x in (q,k,v):
        assert x.shape==(blocks*tile,128) and torch.count_nonzero(x[~valid])==0
    probes = {0,meta['prefix']-1}
    for start,end in meta['spans']:
        probes.update((start,end-1,start+int(sizes[start:end].argmin())))
    errors = []
    for i in sorted(probes):
        selected = mask[i].repeat_interleave(tile)
        assert not selected[len(sizes)*tile:].any()
        rows = q[i*tile:i*tile+min(4,int(sizes[i]))].double()
        def attention(keep,zeros):
            logits = rows @ k[keep].double().T / 128**.5
            lse = torch.logaddexp(logits.logsumexp(1),torch.tensor(zeros,dtype=torch.double).log())
            return (logits-lse[:,None]).exp() @ v[keep].double(),lse
        full,ls = attention(selected,0)
        compact,lc = attention(selected & valid,int((selected & ~valid).sum()))
        torch.testing.assert_close(compact,full,atol=1e-10,rtol=0)
        torch.testing.assert_close(lc,ls,atol=1e-10,rtol=0)
        errors.append(((compact-full).abs().max().item(),(lc-ls).abs().max().item()))
    print(rank.parent.name,'blocks',len(probes),'max output/LSE',*[max(col) for col in zip(*errors)])


def reuse(case):
    count = torch.zeros(3,dtype=torch.long)
    total = 0
    for rank in sorted(case.glob('rank*')):
        for layer in (0,24,49):
            samples = torch.stack([torch.load(rank/f'rows{layer+50*s}.pt',map_location='cpu',weights_only=True) for s in range(8)])
            same = (samples[1:]==samples[:-1]).all(-1).transpose(0,1).reshape(3,-1)
            count += same.sum(1)
            total += same.shape[1]
    print(case.name,'identical sampled Q/K/V rows',count.tolist(),'of',total,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    for case in sorted(Path(sys.argv[1]).glob('omni_opt_*')):
        check(case/'rank0')
        reuse(case)
