"""Microbench pair-head gate_untile kernel."""
import sys
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import torch
import torch_npu
import triton
import triton.language as tl
from h3_fused_layout import _gate_untile_kernel

torch.npu.set_device(0)
dev = torch.device("npu:0")


def bench(fn, iters=10):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]


@triton.jit
def _gate_untile_pair_kernel(
    O, G, C, U, Y, S, T, H, NB,
    BT: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    valid_r = r < S
    src = tl.load(U + r, mask=valid_r, other=0).to(tl.int32)
    cols = tl.arange(0, 2 * D)
    hh = cols // D
    d = cols - hh * D
    head = pid * 2 + hh
    head_ok = head < H
    valid = valid_r[:, None] & head_ok[None, :]
    gy = (r[:, None] * H + head[None, :]) * D + d[None, :]
    op = (head[None, :] * T + src[:, None]) * D + d[None, :]
    cp = (head[None, :] * NB + (src[:, None] // BT)) * D + d[None, :]
    o = tl.load(O + op, mask=valid, other=0.0).to(tl.float32)
    c = tl.load(C + cp, mask=valid, other=0.0).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + gy, mask=valid, other=0.0).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + gy, o + prod, mask=valid)


S, H, D, BT, NB = 85940, 7, 128, 128, 673
T = 86272
out = torch.randn(1, H, T, D, device=dev, dtype=torch.bfloat16)
gate = torch.randn(1, S, H, D, device=dev, dtype=torch.bfloat16)
comp = torch.randn(1, H, NB, D, device=dev, dtype=torch.float32)
untile = torch.randperm(S, device=dev, dtype=torch.long)


def ref():
    y = torch.empty_like(gate)
    _gate_untile_kernel[(H, triton.cdiv(S, 64))](
        out, gate, comp, untile, y, S, T, H, NB, BT=BT, R=64)
    return y


yref = ref(); torch.npu.synchronize()
print("v1 rows64 ms", bench(ref), flush=True)
for R in (8, 16, 32, 64):
    def run(R=R):
        y = torch.empty_like(gate)
        _gate_untile_pair_kernel[(triton.cdiv(H, 2), triton.cdiv(S, R))](
            out, gate, comp, untile, y, S, T, H, NB, BT=BT, R=R, D=D)
        return y
    try:
        y = run(); torch.npu.synchronize()
        md = (y.float() - yref.float()).abs().max().item()
        print(f"pair R={R} ms={bench(run):.4f} maxdiff={md}", flush=True)
    except Exception as exc:
        print(f"pair R={R} FAILED {type(exc).__name__}", flush=True)
