"""Microbench gate_untile variants (rows / tiled-order) and qk norm warps."""
import sys
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import torch
import torch_npu
import triton
import triton.language as tl
from h3_fused_layout import _gate_untile_kernel
from h3_fused_qk_norm_rope import _qk_norm_rope_one_kernel

torch.npu.set_device(0)
dev = torch.device("npu:0")


def bench(fn, iters=10):
    fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times)//2]


@triton.jit
def _gate_untile_tiled_kernel(
    O, G, C, INV, Y, S, T, H, NB,
    BT: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
):
    bh = tl.program_id(0)
    t = tl.program_id(1) * R + tl.arange(0, R)
    b = bh // H
    head = bh - b * H
    valid = t < T
    orig = tl.load(INV + t, mask=valid, other=-1).to(tl.int32)
    valid = valid & (orig >= 0)
    d = tl.arange(0, D)
    op = (bh * T + t)[:, None] * D + d[None, :]
    gy = ((b * S + orig)[:, None] * H + head) * D + d[None, :]
    cp = (bh * NB + (t[:, None] // BT)) * D + d[None, :]
    o = tl.load(O + op, mask=valid[:, None], other=0.0).to(tl.float32)
    c = tl.load(C + cp, mask=valid[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + gy, mask=valid[:, None], other=0.0).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + gy, o + prod, mask=valid[:, None])


S, H, D, BT, NB = 85940, 7, 128, 128, 673
T = 86272
out = torch.randn(1, H, T, D, device=dev, dtype=torch.bfloat16)
gate = torch.randn(1, S, H, D, device=dev, dtype=torch.bfloat16)
comp = torch.randn(1, H, NB, D, device=dev, dtype=torch.float32)
untile = torch.randperm(S, device=dev, dtype=torch.long)
inv = torch.full((T,), -1, device=dev, dtype=torch.int32)
inv[untile] = torch.arange(S, device=dev, dtype=torch.int32)


def ref():
    y = torch.empty_like(gate)
    _gate_untile_kernel[(H, triton.cdiv(S, 32))](
        out, gate, comp, untile, y, S, T, H, NB, BT=BT, R=32)
    return y


yref = ref(); torch.npu.synchronize()
for rows in (8, 16, 32, 64, 128):
    def run(rows=rows):
        y = torch.empty_like(gate)
        _gate_untile_kernel[(H, triton.cdiv(S, rows))](
            out, gate, comp, untile, y, S, T, H, NB, BT=BT, R=rows)
        return y
    try:
        y = run(); torch.npu.synchronize()
        md = (y.float() - yref.float()).abs().max().item()
        print(f"gate rows={rows} ms={bench(run):.4f} maxdiff={md}", flush=True)
    except Exception as exc:
        print(f"gate rows={rows} FAILED {type(exc).__name__}", flush=True)

for rows in (8, 16, 32, 64, 128):
    def run(rows=rows):
        y = torch.empty_like(gate)
        _gate_untile_tiled_kernel[(H, triton.cdiv(T, rows))](
            out, gate, comp, inv, y, S, T, H, NB, BT=BT, R=rows, D=D)
        return y
    try:
        y = run(); torch.npu.synchronize()
        md = (y.float() - yref.float()).abs().max().item()
        print(f"gate_tiled rows={rows} ms={bench(run):.4f} maxdiff={md}", flush=True)
    except Exception as exc:
        print(f"gate_tiled rows={rows} FAILED {type(exc).__name__}", flush=True)

qk = torch.randn(S, 56, D, device=dev, dtype=torch.bfloat16)
w = torch.randn(D, device=dev, dtype=torch.bfloat16)
rt = torch.randn(S, 96, device=dev, dtype=torch.bfloat16)
outq = torch.empty_like(qk)
for bt, heads, nw in ((64, 2, 4), (64, 2, 8), (64, 2, 16), (64, 4, 8), (32, 4, 8)):
    def run(bt=bt, heads=heads, nw=nw):
        _qk_norm_rope_one_kernel[(triton.cdiv(S, bt),)](
            qk, w, rt, outq, S, 56,
            qk.stride(0), qk.stride(1), qk.stride(2), rt.stride(0),
            outq.stride(0), outq.stride(1), outq.stride(2),
            EPS=1e-5, D=128, ROT_HALF=48, BLOCK_T=bt, HEADS=heads, num_warps=nw)
        return outq
    try:
        run(); torch.npu.synchronize()
        print(f"qk bt={bt} heads={heads} nw={nw} ms={bench(run,20):.4f}", flush=True)
    except Exception as exc:
        print(f"qk bt={bt} heads={heads} nw={nw} FAILED {type(exc).__name__}", flush=True)
