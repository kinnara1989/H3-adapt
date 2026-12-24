"""Stream packed masks. Count selected QK/PV pairs, not just padded rows."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def layers(rank, steps=8, depth=50):
    meta = json.loads((rank/'meta.json').read_text())
    sizes = np.asarray(meta['sizes'], dtype=np.int64)
    n, tile, p = len(sizes), meta['tile'], meta['prefix']
    b, h, q, k = meta['shape']
    assert n <= q == k <= n+1 and min(sizes)>0 and max(sizes)<=tile
    shape = (steps*depth,b,h,q,(k+7)//8)
    path = rank/'mask.bin'
    if path.stat().st_size != np.prod(shape):
        raise ValueError(f'{path}: expected {np.prod(shape)} bytes, got {path.stat().st_size}')
    packed = np.memmap(path, dtype=np.uint8, mode='r', shape=shape)
    for i, bits in enumerate(packed):
        full = np.unpackbits(bits,axis=-1,count=k)
        assert not full[..., :n,n:].any() and full[..., :p,:n].all() and full[..., :n,:p].all()
        if q>n:
            assert full[...,n,0].all() and not full[...,n,1:].any()
        mask = full[..., :n,:n]
        for (start,end),count in zip(meta['spans'],meta['topk'],strict=True):
            assert np.all(mask[...,p:,start:end].sum(-1)==count)
        # Sum over heads before multiplying to keep the temporary bounded.
        selected = mask.sum(axis=(0,1), dtype=np.int64)
        padded = int(selected.sum())*tile**2
        valid = int(sizes @ selected @ sizes)
        aligned = ((sizes+15)//16)*16
        cube = int(aligned @ selected @ aligned)
        same = None
        if i>=depth:
            same = int((bits[...,p:n,:]==packed[i-depth,...,p:n,:]).all(-1).sum())
        row = dict(step=i//depth,layer=i%depth,padded=padded,valid=valid,cube16=cube,
                   prefix_valid=int(sizes[:p].sum()*sizes.sum()*b*h),
                   video_rows=b*h*(n-p),same_video_mask_rows=same)
        for j,(start,end) in enumerate(meta['spans']):
            row[f'video_to_region{j}'] = int(sizes[p:] @ selected[p:,start:end] @ sizes[start:end])
        yield row


def report(root):
    for case in sorted(p for p in root.iterdir() if p.is_dir()):
        for rank in sorted(case.glob('rank*')):
            data = list(layers(rank,steps=4 if case.name.startswith('t2va_') else 8))
            with (rank/'work.csv').open('w',newline='') as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            totals = {k:sum(r[k] or 0 for r in data) for k in data[0]}
            repeated = totals['same_video_mask_rows']/sum(r['video_rows'] for r in data if r['step'])
            print(case.name,rank.name,len(data),'QK+PV TF',round(512*totals['padded']/1e12,2),
                  'skip% (ideal,16-aligned)',*[round(100*(1-totals[k]/totals['padded']),3) for k in ('valid','cube16')],
                  'step mask match%',round(100*repeated,4),flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
