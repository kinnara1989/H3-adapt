"""Measure 399 complete BSA-to-BSA intervals, excluding VAE and encoder."""
import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path
import sys


def summarize(path):
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            if r['Task Type'] in ('AI_CPU', 'AICPU'):
                continue
            if r['Task Type'] == 'COMMUNICATION' and r['Stream ID'] != 'N/A':
                continue  # use collective spans, not individual sub-tasks
            try:
                t = int(Decimal(r['Task Start Time(us)']) * 1000)
                d = round(float(r['Task Duration(us)']) * 1000)
            except (ArithmeticError, ValueError):
                continue
            rows.append((t, t+d, r['OP Type'], r['Stream ID'], r['Task Type']))
    anchors = sorted(r for r in rows if r[2] == 'BlockSparseAttention')
    if len(anchors) != 400:
        raise ValueError(f'{path}: expected 400 native BSA launches, got {len(anchors)}')
    lo, hi, main = anchors[0][0], anchors[-1][0], anchors[0][3]
    events = []
    counts = Counter()
    for t, stop, op, stream, core in rows:
        if stop <= lo or t >= hi:
            continue
        if core == 'COMMUNICATION':
            label = 'comm'
        elif stream != main:
            label = 'aux'
        elif op == 'BlockSparseAttention':
            label = 'bsa'
        elif op == 'MatMulV3':
            label = 'matmul'
        else:
            label = 'other_main'
        counts[op] += 1
        events.extend([(max(t,lo),label,1), (min(stop,hi),label,-1)])
    active, elapsed = Counter(), Counter()
    prev = lo
    for t, label, delta in sorted(events):
        kind = next((k for k in ('bsa','matmul','other_main','aux','comm') if active[k]),'gap')
        elapsed[kind] += t - prev
        active[label] += delta
        prev = t
    print(path.parent.parent.parent.parent.name, f'window_s={(hi-lo)/1e9:.3f}',
          'exclusive_s', {k:round(v/1e9,4) for k,v in elapsed.items()},
          'layout_calls', {k:v for k,v in counts.items() if 'pool' in k.lower() or 'gate_residual' in k},flush=True)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        for rank in sorted(Path(arg).glob('diffusion_rank*')):
            paths = sorted(rank.glob('*/PROF_*/mindstudio_profiler_output/op_summary_*.csv'))
            if paths:
                summarize(paths[-1])
