import os, sys, torch, torch_npu, triton
import triton.language as tl
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
from h3_fused_layout import transpose_pad_pool

torch.npu.set_device(0)
dev = torch.device("npu:0")
S = 85940
H = 7
D = 128
NB = 671
KB = 672
T = KB * 128

@triton.jit
def _fused_layout_v4(
    X, INDEX, SIZES, OUT, POOL,
    T_OUT, H, NB,
    R: tl.constexpr, HC: tl.constexpr, D: tl.constexpr,
):
    blk = tl.program_id(0)
    sz = tl.load(SIZES + blk).to(tl.int32)
    h = tl.arange(0, HC)
    d = tl.arange(0, D)
    acc = tl.zeros((HC, D), dtype=tl.float32)
    for i0 in range(0, 128, R):
        rows = i0 + tl.arange(0, R)
        valid = rows < sz
        t = blk * 128 + rows
        src = tl.load(INDEX + t, mask=valid, other=0).to(tl.int64)
        op = src[:, None, None] * (H * D) + h[None, :, None] * D + d[None, None, :]
        mask = valid[:, None, None] & (h < H)[None, :, None]
        x = tl.load(X + op, mask=mask, other=0.0)
        out_op = (h[None, :, None] * T_OUT + t[:, None, None]) * D + d[None, None, :]
        tl.store(OUT + out_op, x, mask=mask)
        acc += tl.sum(x.to(tl.float32), axis=0)
    pmask = (h < H)[:, None] & (blk < NB)
    tl.store(POOL + (h * NB + blk)[:, None] * D + d[None, :], acc, mask=pmask)

def fused_v4(x, index, sizes, nb, block_size=128, rows=16):
    _, S, H, D = x.shape
    kb = int(sizes.numel())
    T_out = kb * block_size
    out = torch.empty((1, H, T_out, D), device=x.device, dtype=x.dtype)
    pool = torch.empty((1, H, nb, D), device=x.device, dtype=torch.float32)
    hc = triton.next_power_of_2(H)
    _fused_layout_v4[(kb,)](x[0], index, sizes.contiguous(), out[0], pool[0], T_out, H, nb, R=rows, HC=hc, D=D)
    return out, pool

torch.manual_seed(0)
query = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16)
full_index = torch.randint(0, S, (T,), device=dev, dtype=torch.int64)
# sizes per block mostly 128, last partial
sizes = torch.full((KB,), 128, device=dev, dtype=torch.int32)
sizes[-1] = S - (KB - 1) * 128
# make sizes consistent: total valid S
print("last size", int(sizes[-1]))

def bench(fn, iters=8):
    fn(); torch.npu.synchronize()
    ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]

def old():
    return transpose_pad_pool(query.index_select(1, full_index), sizes, NB, 128, True)
ref_out, ref_pool = old(); torch.npu.synchronize()
print("old index_select+transpose ms", round(bench(old),4), flush=True)
for rows in (8,16,32):
    try:
        out, pool = fused_v4(query, full_index, sizes, NB, rows=rows)
        torch.npu.synchronize()
        eo = torch.equal(out, ref_out); ep = torch.equal(pool, ref_pool)
        print(f"v4 rows={rows} ms={bench(lambda: fused_v4(query, full_index, sizes, NB, rows=rows)):.4f} out_eq={eo} pool_eq={ep}", flush=True)
    except Exception as exc:
        print(f"v4 rows={rows} FAILED {type(exc).__name__} {str(exc)[:200]}", flush=True)
