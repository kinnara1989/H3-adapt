import os, sys, time
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
os.environ.setdefault("FASTH3_QTRIM_LIB", "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/analysis/qtrim_live/queue.so")
import torch
import torch_npu
from h3_qtrim import qtrim

torch.npu.set_device(0)
dev = torch.device("npu:0")
n = 400
seq = n * 128
prefix = 103
keep = 30
sizes = torch.full((n,), 128, device=dev, dtype=torch.int32)
# mask: prefix rows all ones; other rows: prefix + keep scattered ones
mask = torch.zeros((1, 1, n, n), device=dev, dtype=torch.int8)
mask[..., :prefix] = 1
mask[..., :prefix, :] = 1
# random keep columns beyond prefix per row/head (use deterministic stride)
cols = (torch.arange(keep, device=dev) * 7 + 3) % (n - prefix) + prefix
mask[:, :, prefix:, cols] = 1


def bench(fn, iters=5):
    fn(); torch.npu.synchronize()
    ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]

for h in (7, 13, 14, 15):
    q = torch.randn((1, h, seq, 128), device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q); v = torch.randn_like(q)
    m = mask.expand(1, h, n, n).contiguous()
    m = m.clone()
    def run(q=q,k=k,v=v,m=m,h=h):
        return qtrim(q,k,v,m,sizes,prefix,keep)
    try:
        run(); torch.npu.synchronize()
        ms = bench(run)
        print(f"heads={h} ms={ms:.4f} per_head={ms/h:.4f}", flush=True)
    except Exception as exc:
        print(f"heads={h} FAILED {type(exc).__name__} {exc}", flush=True)
