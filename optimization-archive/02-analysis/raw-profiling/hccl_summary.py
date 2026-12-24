"""Join fully contained telemetry samples to each ABBA compute window."""
import csv
import sys
from pathlib import Path
from statistics import median, mean


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def aligned(folder):
    print('tile,op,device,solo_ms,serial_ms,serial_joint_ms,both_ms,both_comm_ms,both_minus_solo_ms')
    for tile in ('128','64'):
        for op in ('bsa','qkv'):
            joint = {}
            for device in '4567':
                tests = [r for r in rows(folder/f'card{device}.csv') if r['tile']==tile and r['op']==op]
                by_key = {(r['mode'],int(r['round'])):r for r in tests}
                assert len(tests)==len(by_key)==72 and all(r['exact']=='True' for r in tests)
                for key,r in by_key.items():
                    joint.setdefault(key,[]).append(float(r['joint_ms']))
                def med(mode,field='ms'):
                    return median(float(by_key[mode,i][field]) for i in range(24))
                values = [med('solo'),med('serial'),med('serial','joint_ms'),med('both'),
                          med('both','comm_ms'),med('both')-med('solo')]
                print(tile,op,device,*(f'{v:.3f}' for v in values),sep=',')
            print(tile,op,'median of four-rank maxima (solo/serial/both)',
                  [round(median(max(joint[m,i]) for i in range(24)),3) for m in ('solo','serial','both')],file=sys.stderr)


def summarize(folder):
    if any(r['mode']=='serial' for r in rows(folder/'card4.csv')):
        return aligned(folder)
    power = rows(folder/'power.csv')
    print('tile,op,device,solo_ms,both_ms,change_pct,comm_span_ms,solo_MHz,both_MHz,solo_W,both_W,max_C,samples')
    for tile in ('128','64'):
        for op in ('bsa','qkv'):
            for device in '4567':
                tests = [r for r in rows(folder/f'card{device}.csv') if r['tile']==tile and r['op']==op]
                assert len(tests)==8 and all(r['exact']=='True' for r in tests)
                assert [r['mode'] for r in tests]==['solo','both','both','solo']*2
                modes = ['solo','both']
                solo,both = [median(float(r['ms']) for r in tests if r['mode']==m) for m in modes]
                comm = median(float(r['comm_ms']) for r in tests if r['mode']=='both')
                samples = [(r['mode'],p) for r in tests for p in power if p['device']==device
                           and int(r['start'])<=int(p['start']) and int(p['end'])<=int(r['end'])]
                stats = [round(mean(float(p[k]) for mode,p in samples if mode==m),1)
                         for k in ('mhz','watts') for m in modes]
                print(tile,op,device,round(solo,3),round(both,3),round(100*(both/solo-1),2),
                      round(comm,3),*stats,max(float(p['temp']) for _,p in samples),len(samples),sep=',')


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
