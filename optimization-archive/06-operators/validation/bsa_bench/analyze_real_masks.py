import glob, os, statistics, sys
import torch

P = 28
ROOT = os.environ.get("MASK_DIR", os.path.join(os.path.dirname(__file__), "..", "real_masks"))
for f in sorted(glob.glob(os.path.join(ROOT, "mask_dev*_0.pt"))):
    m = torch.load(f)[0]
    H, qb, kb = m.shape
    nv = qb - P
    rows = m[:, P:, P:] > 0
    adj = ((rows[:, :-1] & rows[:, 1:]).sum(-1).float() / 179)
    print(f"{os.path.basename(f)} H={H} adj_overlap mean={adj.mean():.3f} min={adj.min():.3f} max={adj.max():.3f}")
    for G in (2, 4, 8):
        u = []
        for h in range(H):
            mat = rows[h]
            ngrp = (nv // G) * G
            grp = mat[:ngrp].view(ngrp // G, G, nv)
            u.append((grp.any(1).sum(-1).float() / G).mean().item())
        print(f"  G={G} union/G mean={statistics.mean(u):.1f} min={min(u):.1f} max={max(u):.1f}")
    # pair intersection for adjacent rows (video cols) and shared fraction incl prefix cols
    inter = (rows[:, 0::2] & rows[:, 1::2]).sum(-1).float().mean().item()
    shared_frac = (inter + P) / (179 + P)
    print(f"  adjacent-pair intersection(video)={inter:.1f}/179 shared_frac_incl_prefix={shared_frac:.3f}")
    freq = rows[0].sum(0).float()
    print(f"  head0 kv_usage min={freq.min():.0f} median={freq.median():.0f} max={freq.max():.0f}")
