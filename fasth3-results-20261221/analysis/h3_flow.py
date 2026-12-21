"""Compare V1 and Omni SP4 timelines on QKV-to-QKV intervals inside steps."""
import csv
from bisect import bisect_right
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    'V1_base362': ROOT / 'traces',
    'V1_A123_362': ROOT / 'traces_4card_a123',
    'Omni_pool3_img124': ROOT.parent / 'bench_20261215/ab.QOumuaTi/pool3/traces',
}


def analyze(path, steps):
    rows = []
    pmu = []
    rates = {'bsa': [], 'qkv': []}
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[5] in ('Type', 'OP Type') and header[14] == 'Input Shapes'
        for row in reader:
            stream, op, core = row[3], row[5], row[7]
            if core == 'AI_CPU' or (core == 'COMMUNICATION' and stream != 'N/A'):
                continue
            if op == 'MatMulV3':
                inputs = row[14].strip('"').split(';')
                weight = inputs[1] if inputs[0].startswith('27408,' if steps == 4 else '12576,') else ''
                op = {'21504,5376':'qkv', '7168,5376':'gate', '5376,7168':'out',
                      '28672,5376':'up', '5376,14336':'down'}.get(weight, 'other')
            elif core == 'COMMUNICATION':
                op = 'a2a' if 'alltoall' in op.lower() else 'ag' if 'allgather' in op.lower() else 'comm'
            elif op == 'BlockSparseAttention':
                op = 'bsa'
                pmu.append([float(row[header.index(k)]) for k in ('aic_total_cycles','aic_mac_ratio','aic_mte2_ratio','aiv_vec_ratio')])
            else:
                op = 'other'
            start = int(Decimal(row[8])*1000)
            if op in rates:
                # Counter-derived rate, NOT a hardware clock reading.
                rates[op].append(float(row[header.index('aic_total_cycles')]) /
                                 (float(row[header.index('Block Num')])*float(row[9])))
            rows.append((start, start+round(float(row[9])*1000), op, stream))
    rows.sort()
    anchors = [a for a,b,op,s in rows if op == 'qkv']
    assert len(anchors) == steps*50, (path,len(anchors))
    intervals = [[] for _ in anchors]
    for a,b,op,s in rows:
        i = max(0,bisect_right(anchors,a)-1)
        while i+1 < len(anchors) and anchors[i] < b:
            if i%50 != 49:
                intervals[i].append((max(a,anchors[i]), min(b,anchors[i+1]), op,s))
            i += 1
    total = Counter()
    layers = {}
    for i, tasks in enumerate(intervals):
        if i%50 == 49:
            continue
        counts = Counter(op for a,b,op,s in tasks)
        assert counts['a2a']==5 and all(counts[k]==1 for k in ('qkv','gate','bsa','out','up','down')), (i,counts)
        a2a = [(a,b) for a,b,op,s in tasks if op == 'a2a']
        bs,be = next((a,b) for a,b,op,s in tasks if op == 'bsa')
        assert a2a[2][1] <= bs < be <= a2a[4][0]
        # Reference each rank to completion of V exchange to avoid clock offsets.
        ref = a2a[2][1]
        layers[i] = tuple(x/1e6 for x in (a2a[4][0]-ref, a2a[4][1]-ref, be-bs,
                                         bs-ref, a2a[4][0]-be))
        order = iter(('q','k','v','g','o'))
        events = []
        for a,b,op,s in tasks:
            if op=='a2a':
                op = next(order)
            events.extend(((a,op,1),(b,op,-1)))
        active = Counter()
        prev = anchors[i]
        events.append((anchors[i+1],'end',0))
        for t,op,delta in sorted(events):
            dt = t-prev
            compute = next((x for x in ('qkv','bsa','out','up','down','gate','other') if active[x]),None)
            ac = next((x for x in ('q','k','v','g','o') if active[x]),None)
            comm = ac or ('ag' if active['ag'] else 'comm' if active['comm'] else None)
            total[compute or comm or 'gap'] += dt
            if ac:
                total['a2a_span'] += dt
                if compute:
                    total['a2a_overlap'] += dt
                if active['gate']:
                    total['gate_mm_overlap_a2a'] += dt
            if active['ag']:
                total['ag_span'] += dt
                if compute:
                    total['ag_overlap'] += dt
            prev = t
            active[op] += delta
        total['window'] += anchors[i+1]-anchors[i]
    keys = 'window qkv gate bsa out up down other q k v g o ag comm gap a2a_span a2a_overlap gate_mm_overlap_a2a ag_span ag_overlap'.split()
    assert sum(total[k] for k in keys[1:16]) == total['window']
    stats = {k:round(total[k]/(steps*49*1e6),3) for k in keys}
    assert len(pmu) == steps*50
    stats.update({k:round(median(col),3) for k,col in zip(('cycles','mac','mte2','vec'),zip(*pmu))})
    for op,values in rates.items():
        assert len(values)==steps*50
        stats[op+'_cycles_per_us_per_block'] = round(median(values),1)
    print(path.parts[-4] if steps==4 else path.parts[-5], stats['bsa'], stats['bsa_cycles_per_us_per_block'],stats['qkv_cycles_per_us_per_block'])
    return stats, layers


if __name__ == '__main__':
    with Path(__file__).with_suffix('.csv').open('w') as out:
        writer = None
        for name,root in CASES.items():
            ranks = []
            for rank in sorted(root.glob('diffusion_rank*')):
                files = sorted(rank.glob('*/ASCEND_PROFILER_OUTPUT/kernel_details.csv')) or sorted(rank.glob('*/PROF_*/mindstudio_profiler_output/op_summary_*.csv'))
                if not files:
                    continue
                stats,layers = analyze(files[-1],4 if name.startswith('V1') else 8)
                ranks.append(layers)
                row = dict(case=name,rank=rank.name[-1],**stats)
                if writer is None:
                    writer = csv.DictWriter(out,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            if len(ranks) == 4:
                spreads = [[],[],[],[],[]]
                differences = []
                late = Counter()
                for i in ranks[0]:
                    first, *_, last = sorted(range(4),key=lambda r:ranks[r][i][0])
                    late[last] += 1
                    differences.append([a-b for a,b in zip(ranks[last][i],ranks[first][i])])
                    for j,values in enumerate(zip(*(r[i] for r in ranks))):
                        spreads[j].append(max(values)-min(values))
                print(name, 'median spread ms (O start, O end, BSA duration, pre, post)',
                      [round(median(v),3) for v in spreads], 'latest relative O start', dict(late))
                means = [sum(col)/len(differences) for col in zip(*differences)]
                assert abs(means[0]-sum(means[2:])) < 1e-6
                print('same layer late minus early mean ms (O start, O end, BSA, pre, post)',
                      [round(x,3) for x in means], 'BSA share %',round(100*means[2]/means[0],1))
