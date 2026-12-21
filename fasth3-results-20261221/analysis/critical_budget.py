"""Optimistic per-layer screening budgets; no predicted end-to-end gains."""
import csv
from pathlib import Path
from itertools import product


def balance(times, units):
    # Same number of heads/tokens overall. Ignore extra packing and collectives.
    equal = max(times)
    ideal = len(times)/sum(1/t for t in times)
    alloc = min((max(t*h/units for t,h in zip(times, counts)), counts)
                for counts in product(range(units-4,units+5), repeat=len(times))
                if sum(counts)==units*len(times))
    return equal-ideal, equal-alloc[0], alloc[1]


with Path(__file__).with_name('h3_flow.csv').open() as f:
    rows=list(csv.DictReader(f))
for case in ('V1_base362','Omni_pool3_img124'):
    ranks=sorted((r for r in rows if r['case']==case),key=lambda r:int(r['rank']))
    assert len(ranks)==4
    bsa=[float(r['bsa']) for r in ranks]
    mm=[sum(float(r[k]) for k in ('qkv','gate','out','up','down')) for r in ranks]
    w=max(float(r['window']) for r in ranks)
    b,g=max(bsa),max(mm)
    print(case,'window_ms',w,'40% gap_ms',round(.4*w,2))
    print('10% window needs BSA or GEMM reduction %',round(10*w/b,2),round(10*w/g,2))
    print('40% window needs BSA alone or both reduction %',round(40*w/b,2),round(40*w/(b+g),2))
    ideal,discrete,heads=balance(bsa,14)
    tokens=4/sum(1/t for t in mm)
    print('head allocation',heads,'BSA saving ms',round(discrete,3),
          'continuous head+token savings %',round(100*(ideal+g-tokens)/w,2))
    for bs,gs in ((.2,.1),(.3,.2),(.5,.25)):
        print('BSA/GEMM cuts',bs,gs,'optimistic window %',round(100*(bs*b+gs*g)/w,2))
