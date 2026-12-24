"""Profile the interior of the denoising loop, excluding warmup and VAE."""
from collections import Counter
import csv
from pathlib import Path
import sys

path, = Path(sys.argv[1]).glob('diffusion_rank0/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv')
rows = []
with path.open() as f:
    for r in csv.DictReader(f):
        try:
            start = float(r['Start Time(us)'])
            duration = float(r['Duration(us)'])
        except ValueError:
            continue
        rows.append((start, duration, r['Name'], r['Accelerator Core']))
rows.sort()
anchors = [t for t, d, n, _ in rows if 'BlockSparseAttention' in n and d > 1000]
assert len(anchors) in (200, 400), len(anchors)
stride = len(anchors) // 200
lo, hi = anchors[0], anchors[-stride]
totals, counts, names = Counter(), Counter(), Counter()
compute, comm = [], []
for t, d, name, core in rows:
    if not lo <= t < hi:
        continue
    d = min(d, hi-t)
    n = name.lower()
    if 'allgather' in n:
        kind = 'allgather'
    elif 'alltoall' in n:
        kind = 'alltoall'
    elif core == 'COMMUNICATION':
        kind = 'comm_other'
    elif 'blocksparseattention' in n:
        kind = 'bsa'
    elif 'matmul' in n:
        kind = 'matmul'
    elif 'quant' in n:
        kind = 'quant'
    else:
        kind = 'other'
    if core == 'COMMUNICATION':
        comm.append((t, t+d, kind))
    elif core in ('AI_CORE', 'AI_VECTOR_CORE', 'MIX_AIC', 'MIX_AIV'):
        compute.append((t, t+d))
    counts[kind] += 1
    totals[kind] += d
    names[name] += d
print('rank0: 199 intervals, seconds', (hi-lo)/1e6, 'mean ms/layer', (hi-lo)/199000)
print('raw seconds (overlaps included)', {k: round(v/1e6, 4) for k,v in totals.items()})
print('counts', dict(counts))
print('top kernels (s)', [(k, round(v/1e6, 4)) for k,v in names.most_common(14)])
assert compute
events = Counter()
for a,b in compute:
    events[a] += 1
    events[b] -= 1
for kind in ('allgather', 'alltoall'):
    net = Counter()
    for a,b,k in comm:
        if k == kind:
            net[a] += 1
            net[b] -= 1
    c = m = exposed = 0
    prev = lo
    for t in sorted(events.keys() | net.keys()):
        if not c and m:
            exposed += t-prev
        c += events[t]
        m += net[t]
        prev = t
    print(kind, 'without concurrent compute (s)', exposed/1e6)
