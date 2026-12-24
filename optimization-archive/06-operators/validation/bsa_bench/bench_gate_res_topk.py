import os, sys, torch, torch_npu, triton, triton.language as tl
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


@triton.jit
def _gate_res_kernel(OUT, GATE, COMP, NB, D: tl.constexpr, BT: tl.constexpr):
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    cols = tl.arange(0, D)
    rows = tl.arange(0, BT)
    comp = tl.load(COMP + (bh * NB + blk) * D + cols).to(tl.bfloat16).to(tl.float32)
    base = (bh * NB + blk) * BT * D
    ptrs = base + rows[:, None] * D + cols[None, :]
    o = tl.load(OUT + ptrs).to(tl.float32)
    g = tl.load(GATE + ptrs).to(tl.float32)
    prod = (g * comp[None, :]).to(tl.bfloat16).to(tl.float32)
    res = (o + prod).to(tl.bfloat16)
    tl.store(OUT + ptrs, res)


def gate_res(out, gate, comp, inplace=False):
    B, H, T, D = out.shape
    NB = T // 64
    o = out if inplace else torch.empty_like(out)
    if not inplace:
        o.copy_(out)
    _gate_res_kernel[(B * H, NB)](o, gate, comp, NB, D=128, BT=64)
    return o


def timed(fn, warm=3, rep=10):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep): fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep


B, H, NB, BT, D = 1, 14, 1810, 64, 128
T = NB * BT
g = torch.Generator().manual_seed(0)
out = torch.randn((B, H, T, D), generator=g).to(dev, dtype=torch.bfloat16)
gate = torch.randn((B, H, T, D), generator=g).to(dev, dtype=torch.bfloat16)
comp = torch.randn((B, H, NB, D), generator=g).to(dev, dtype=torch.float32)
oh = out.view(B, H, NB, BT, D); gh = gate.view(B, H, NB, BT, D)
ref = (oh + comp.unsqueeze(3).to(oh.dtype) * gh).view(B, H, T, D)
torch.npu.synchronize()
ms_torch = timed(lambda: (oh + comp.unsqueeze(3).to(oh.dtype) * gh).view(B, H, T, D))
res = gate_res(out, gate, comp, inplace=False)
torch.npu.synchronize()
d = (res.float() - ref.float()).abs()
print(f"gate residual torch={ms_torch:.3f} ms triton={timed(lambda: gate_res(out, gate, comp, False)):.3f} ms "
      f"inplace={timed(lambda: gate_res(out, gate, comp, True)):.3f} maxdiff={d.max().item():.6f} mean={d.mean().item():.6f} "
      f"bit={torch.equal(res, ref)}", flush=True)

# TopK tests
scores = torch.randn((1, 14, 1810, 1810), device=dev, dtype=torch.float32)
vid = scores[..., 28:1810]
vid_c = vid.contiguous()
torch.npu.synchronize()
ms1 = timed(lambda: vid.topk(179, dim=-1, sorted=False))
ms2 = timed(lambda: vid.contiguous().topk(179, dim=-1, sorted=False))
ms3 = timed(lambda: vid_c.topk(179, dim=-1, sorted=False))
print(f"topk strided={ms1:.3f} ms  copy+topk={ms2:.3f} ms  contiguous-topk-only={ms3:.3f} ms", flush=True)
