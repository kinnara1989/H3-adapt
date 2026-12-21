"""Diagnostic-only: save lossless mask bits and selected real BF16 rows."""
import json
import os
from pathlib import Path

import numpy as np
import torch

counts = {}


def capture(mask, sizes, spans, prefix, topk, tile, q, k, v):
    root = Path(os.environ['FASTH3_CAPTURE_DIR'])
    case = (root / 'case').read_text().strip()
    if case == 'warmup':
        return
    rank = torch.distributed.get_rank()
    path = root / case / f'rank{rank}'
    i = counts.get(case, 0)
    if not i:
        path.mkdir(parents=True, exist_ok=False)
        meta = dict(tile=tile, sizes=sizes.cpu().tolist(), prefix=prefix, spans=spans,
                    topk=topk, shape=list(mask.shape), dtype=str(q.dtype))
        (path/'meta.json').write_text(json.dumps(meta))
    bits = np.packbits(mask.cpu().numpy(), axis=-1)
    with (path/'mask.bin').open('ab') as f:
        f.write(bits.tobytes())
    # Compare the same layer across steps; identical mask alone cannot justify KV reuse.
    if i % 50 in (0, 24, 49):
        idx = torch.tensor([0, prefix-1, *(start for start,_ in spans), len(sizes)-1],device=q.device)*tile
        rows = torch.stack([x.index_select(2,idx) for x in (q,k,v)])
        torch.save(rows.cpu(),path/f'rows{i}.pt')
    if i == 0 and rank == 0:
        torch.save([x[:,:1].contiguous().cpu() for x in (q,k,v)],path/'head0.pt')
    counts[case] = i+1
