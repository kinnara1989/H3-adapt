import sys
from pathlib import Path
from statistics import median
import torch, torch_npu
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'optimizations'))
from h3_fused_layout import transpose_pad_pool, gate_residual_add_, gate_untile

torch.npu.set_device(0)
torch.manual_seed(48)

def measure(fn):
    times = []
    for _ in range(7):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for i in range(5):
            fn()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end)/5)
    return median(times)

def bench(s, nb, bt, b=1, h=14):
    kb = nb + nb % 2
    t = kb * bt
    sizes = torch.full((kb,), 0, dtype=torch.int32)
    sizes[:nb] = s // nb
    sizes[:s % nb] += 1
    pos = (torch.arange(bt)[None, :] < sizes[:, None]).flatten().nonzero().flatten()
    u = pos[torch.randperm(s)]
    full = torch.zeros(t, dtype=torch.long)
    full[u] = torch.arange(s)
    full, u, sizes = [a.npu() for a in (full, u, sizes)]
    gate = torch.randn((b,s,h,128), device='npu', dtype=torch.bfloat16)
    o = torch.randn((b,h,t,128), device='npu', dtype=torch.bfloat16)
    c = torch.randn((b,h,nb,128), device='npu')
    def old():
        g, _ = transpose_pad_pool(gate.index_select(1,full), sizes, nb, bt, False, nb)
        gate_residual_add_(o,g,c,bt)
        return o[:,:,:nb*bt].transpose(1,2).contiguous()[:,u].contiguous()
    new = lambda: gate_untile(o,gate,c,u,bt)
    actual = new()
    expected = old()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    del actual, expected
    a, z = measure(old), measure(new)
    print(f'{bt=} {s=} {nb=} exact=True old_ms={a:.4f} new_ms={z:.4f} delta_ms={a-z:.4f}', flush=True)

bench(229, 5, 64, 2, 3)
bench(50264, 463, 128)
bench(82236, 783, 128)
bench(160002, 1446, 128)
