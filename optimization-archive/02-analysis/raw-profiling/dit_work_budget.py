"""Per-rank BF16 workload model. Not a hardware bound or measured speedup."""
import ast
import csv
import math
from itertools import product
import re
from pathlib import Path

bench = Path(__file__).resolve().parents[2] / 'bench_20261215'
pattern = re.compile(r'BSA-(\d+) index_select.*?prefix_segments=(\(.*?\)), video_shape=(\(.*?\)), '
                     r'prefix_blocks=(\d+), video_blocks=(\d+), video_topk_by_region=(\(.*?\)),')


def compact_range(tile, segments, shape, topk, p, v):
    # These VA fixtures have one reference video at segment 2, same spatial grid.
    grids = [shape]
    dense = sum(segments)
    if len(topk) == 2:
        dense -= segments[2]
        grids.insert(0, (segments[2]//math.prod(shape[1:]), *shape[1:]))
    regions = []
    for grid in grids:
        axes = [[min(step, n-i) for i in range(0,n,step)]
                for n,step in zip(grid,(4,4,tile//16))]
        regions.append(sorted(map(math.prod,product(*axes))))
    assert sum(map(len,regions)) == v and dense <= p*tile
    video = sum(map(sum,regions))
    assert video+dense == sum(segments)+math.prod(shape)
    for sign in (1,-1):
        selected = sum(sum(region[::sign][:k]) for region,k in zip(regions,topk,strict=True))
        yield dense*(dense+video) + video*(dense+selected)


def estimate(run, variant, steps):
    root = bench / run
    cases = {}
    for match in pattern.finditer((root / variant / 'service.log').read_text()):
        tile, segments, shape, prefix, video, topk = map(ast.literal_eval, match.groups())
        mode = 't2va' if tile == 64 else ('omni_opt_va' if len(topk) > 1 else 'omni_opt_img')
        cases[mode, shape[0]] = tile, segments, shape, prefix, video, topk
    with (root / 'comparison.csv').open() as f:
        for row in csv.DictReader(f):
            mode, frames = row['case'].rsplit('_f', 1)
            t = {124:37, 243:72, 362:107}[int(frames)]
            tile, segments, shape, p, v, topk = cases[mode,t]
            tokens, k = sum(segments)+math.prod(shape), sum(topk)
            local = math.ceil(tokens/64)*16  # packed document padded to 64, SP=4
            calls = steps * 50
            # QKV, compression, output, gate/up and down. No VAE/encoder work.
            gemm = 2*local*5376*(21504+7168+7168+28672+14336)*calls/1e12
            # One QK and one PV per selected tile, excluding the dummy query block.
            bsa = 4*128*14*tile**2*(p*(p+v)+v*(p+k))*calls/1e12
            target = .6*float(row['base_dit_s'])
            compact = [(gemm + 4*128*14*pairs*calls/1e12)/target
                       for pairs in compact_range(tile,segments,shape,topk,p,v)]
            print(f"{row['case']},{target:.3f},{gemm:.1f},{bsa:.1f},{(gemm+bsa)/target:.1f},"
                  f"{100*(1-tokens/((p+v)*tile)):.2f},{compact[0]:.1f},{compact[1]:.1f}")


if __name__ == '__main__':
    print('case,target_s,gemm_TF,bsa_TF,required_TF_per_s,padded_rows_pct,compact_min_TFs,compact_max_TFs')
    estimate('ab.QOumuaTi','pool3',8)
    estimate('v1.3Ej063U4','optimized',4)
