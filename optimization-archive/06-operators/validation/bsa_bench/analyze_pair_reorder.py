import numpy as np
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "real_masks" / "mask_dev0_0.pt"
import torch
m = torch.load(p, map_location="cpu").numpy().astype(np.int32)[0]  # H,QB,KB
H, QB, KB = m.shape
# Intersections for all query-block pairs, summed across heads.
inter = np.einsum("hiq,hjq->ij", m, m, optimize=True)
union = m.sum(axis=2).sum(axis=0)[:, None] + m.sum(axis=2).sum(axis=0)[None, :] - inter

def greedy_first():
    unused = set(range(QB)); pairs = []
    while unused:
        a = min(unused); unused.remove(a)
        b = max(unused, key=lambda x: inter[a, x])
        unused.remove(b); pairs.append((a, b))
    return pairs

def greedy_global():
    unused = np.ones(QB, dtype=bool); pairs = []
    for _ in range(QB // 2):
        score = inter.copy(); score[~unused, :] = -1; score[:, ~unused] = -1
        np.fill_diagonal(score, -1)
        a, b = np.unravel_index(np.argmax(score), score.shape)
        unused[a] = unused[b] = False; pairs.append((int(a), int(b)))
    return pairs

def report(name, pairs):
    ii = np.array([inter[a, b] for a,b in pairs])
    uu = np.array([union[a, b] for a,b in pairs])
    print(name)
    print("  intersection", int(ii.sum()), "union", int(uu.sum()),
          "shared_ratio", float(ii.sum()/uu.sum()),
          "exclusive", int((uu-ii).sum()))
    print("  mean_intersection", float(ii.mean()), "first", pairs[:8])

report("adjacent", [(i, i+1) for i in range(0, QB, 2)])
report("greedy-first", greedy_first())
report("greedy-global", greedy_global())
