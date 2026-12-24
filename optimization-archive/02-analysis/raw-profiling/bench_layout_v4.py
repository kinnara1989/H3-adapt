"""Microbench fused block-loop gather/transpose/pool kernel."""
import sys
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import torch
import torch_npu
import triton
import triton.language as tl
from h3_fused_layout import transpose_pad_pool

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
def _gather_transpose_pool_block_kernel(
    X, INDEX, SIZES, OUT, POOL,
    T_OUT, NB,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, R: tl.constexpr, BLOCK_W: tl.constexpr,
):
    blk = tl.program_id(0)
    sz = tl.load(SIZES + blk)
    cols = tl.arange(0, BLOCK_W)
    h = cols // D
    d = cols - h * D
    col_ok = cols < H * D
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for i0 in range(0, BT, R):
        rows = i0 + tl.arange(0, R)
        valid = rows < sz
        t = blk * BT + rows
        src = tl.load(INDEX + t, mask=valid, other=0).to(tl.int32)
        mask = valid[:, None] & col_ok[None, :]
        x = tl.load(X + src[:, None] * (H * D) + cols[None, :], mask=mask, other=0.0)
        op = h[None, :] * (T_OUT * D) + t[:, None] * D + d[None, :]
        tl.store(OUT + op, x, mask=mask)
        acc += tl.sum(x.to(tl.float32), axis=0)
    pmask = col_ok & (blk < NB)
    tl.store(POOL + h * (NB * D) + blk * D + d, acc, mask=pmask)


S, H, D, BT, NB = 85940, 7, 128, 128, 673
T = 86272
KB = T // 128
full_index = torch.zeros(T, device=dev, dtype=torch.int64)
perm = torch.randperm(S, device=dev, dtype=torch.long)
nonpad = torch.arange(S, device=dev)
full_index[nonpad] = perm
block_sizes = torch.full((KB,), 128, device=dev, dtype=torch.int32)
block_sizes[-3] = 52
block_sizes[-2] = 0
block_sizes[-1] = 0
q = torch.randn(1, S, H, D, device=dev, dtype=torch.bfloat16)


def old():
    return transpose_pad_pool(q.index_select(1, full_index), block_sizes, NB, 128, True)


def fused(R=4, BLOCK_W=1024):
    out = torch.empty((1, H, T, D), device=dev, dtype=torch.bfloat16)
    pool = torch.empty((1, H, NB, D), device=dev, dtype=torch.float32)
    _gather_transpose_pool_block_kernel[(KB,)](
        q[0], full_index, block_sizes, out[0], pool[0],
        T, NB, H=H, D=D, BT=BT, R=R, BLOCK_W=BLOCK_W)
    return out, pool


o_ref, p_ref = old(); torch.npu.synchronize()
print("old ms", bench(old), flush=True)
for R in (2, 4, 8, 16):
    def run(R=R):
        return fused(R, 1024)
    try:
        o, p = run(); torch.npu.synchronize()
        print(f"fused R={R} ms={bench(run):.4f} outdiff={(o.float()-o_ref.float()).abs().max().item():.6g} pooldiff={(p-p_ref).abs().max().item():.6g}", flush=True)
    except Exception as exc:
        print(f"fused R={R} FAILED {type(exc).__name__} {exc}", flush=True)
