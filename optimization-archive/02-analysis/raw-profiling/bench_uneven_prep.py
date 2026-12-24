import os, sys, time
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
os.environ.setdefault("FASTH3_QTRIM_LIB", "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/analysis/qtrim_live/queue.so")
import torch, torch_npu
from h3_qtrim import qtrim

torch.npu.set_device(0)
dev = torch.device("npu:0")
n = 674
seq = n * 128
prefix = 106
keep = 57
sizes = torch.full((n,), 128, device=dev, dtype=torch.int32)
mask = torch.zeros((1, 1, n, n), device=dev, dtype=torch.int8)
mask[..., :prefix] = 1
mask[..., :prefix, :] = 1
cols = (torch.arange(keep, device=dev) * 7 + 3) % (n - prefix) + prefix
mask[:, :, prefix:, cols] = 1

def bench(fn, iters=3):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    return min(ts)

for h in (6, 7, 8):
    q = torch.randn((1, h, seq, 128), device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q); v = torch.randn_like(q)
    m = mask.expand(1, h, n, n).contiguous()
    try:
        out = qtrim(q, k, v, m, sizes, prefix, keep)
        torch.npu.synchronize()
        print(f"qtrim heads={h} out_shape={tuple(out.shape)} finite={bool(torch.isfinite(out).all().item())} ms={bench(lambda: qtrim(q,k,v,m,sizes,prefix,keep)):.3f}", flush=True)
    except Exception as exc:
        print(f"qtrim heads={h} FAILED {type(exc).__name__} {exc}", flush=True)
