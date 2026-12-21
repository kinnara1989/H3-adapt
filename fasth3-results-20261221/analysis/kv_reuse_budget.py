"""Logical KV block loads, assuming one fetch per union. No cache model."""
import json
from pathlib import Path
import sys

import numpy as np


def analyze(rank):
    meta=json.loads((rank/'meta.json').read_text())
    _,h,n,k=meta['shape']
    assert n==k and meta['tile']==64
    masks=np.memmap(rank/'mask.bin',mode='r',dtype='u1',shape=(200,h,n,(k+7)//8))
    pop=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='i4')
    totals=np.zeros(4,dtype=np.int64)
    for i in range(200):
        x=masks[i]
        for j in range(4):
            totals[j]+=pop[x].sum()
            if j<3:
                # Preserve head boundaries when the final group is incomplete.
                y=x[:,::2].copy()
                y[:,:x.shape[1]//2] |= x[:,1::2]
                x=y
    return totals


if __name__=='__main__':
    for case in sorted(Path(sys.argv[1]).glob('t2va_*')):
        ranks=sorted(case.glob('rank*'))
        assert len(ranks)==4
        a,b,c,d=sum(map(analyze,ranks))
        print(case.name,'pair vs single, group4 vs pair, group8 vs pair (% fewer logical reads)',
              *(round(100*x,2) for x in (1-b/a,1-c/b,1-d/b)),flush=True)
