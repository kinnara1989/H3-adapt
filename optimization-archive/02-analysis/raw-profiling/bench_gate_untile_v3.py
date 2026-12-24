import torch, torch_npu, triton
import triton.language as tl

torch.npu.set_device(0)
dev = torch.device("npu:0")


@triton.jit
def _gate_untile_v3_kernel(
    O, G, C, U, Y, S, T, H, NB,
    BT: tl.constexpr, R: tl.constexpr, HW: tl.constexpr,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    valid_r = r < S
    src = tl.load(U + r, mask=valid_r, other=0).to(tl.int32)
    blk = src // BT
    cols = tl.arange(0, HW)
    h = cols // 128
    d = cols - h * 128
    col_ok = cols < H * 128
    mask = valid_r[:, None] & col_ok[None, :]
    op = ((h[None, :] * T + src[:, None]) * 128) + d[None, :]
    o = tl.load(O + op, mask=mask, other=0.0).to(tl.float32)
    cp = ((h[None, :] * NB + blk[:, None]) * 128) + d[None, :]
    c = tl.load(C + cp, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
    gp = (r[:, None] * (H * 128)) + cols[None, :]
    g = tl.load(G + gp, mask=mask, other=0.0).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + gp, o + prod, mask=mask)


def gate_untile_v3(out, gate, comp, untile, block_size=128, rows=8):
    b, h, t, d = out.shape
    s = untile.numel()
    nb = comp.shape[2]
    hw = triton.next_power_of_2(h * d)
    y = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    _gate_untile_v3_kernel[(triton.cdiv(s, rows),)](
        out.contiguous(), gate.contiguous(), comp.contiguous(), untile.contiguous(),
        y, s, t, h, nb, BT=block_size, R=rows, HW=hw,
    )
    return y


@triton.jit
def _gate_untile_v1_kernel(O, G, C, U, Y, S, T, H, NB, BT: tl.constexpr, R: tl.constexpr):
    bh = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    valid = r < S
    src = tl.load(U + r, mask=valid, other=0).to(tl.int32)
    d = tl.arange(0, 128)
    dst = (((bh // H) * S + r) * H + bh % H)[:, None] * 128 + d[None, :]
    op = (bh * T + src)[:, None] * 128 + d[None, :]
    cp = (bh * NB + src // BT)[:, None] * 128 + d[None, :]
    o = tl.load(O + op).to(tl.float32)
    c = tl.load(C + cp).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + dst, mask=valid[:, None], other=0.).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + dst, o + prod, mask=valid[:, None])


def gate_untile_v1(out, gate, comp, untile, block_size=128, rows=64):
    b, h, t, d = out.shape
    s = untile.numel()
    nb = comp.shape[2]
    y = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    _gate_untile_v1_kernel[(b * h, triton.cdiv(s, rows))](
        out.contiguous(), gate.contiguous(), comp.contiguous(), untile.contiguous(),
        y, s, t, h, nb, BT=block_size, R=rows,
    )
    return y


def bench(fn, iters=8):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]


for H in (7, 8):
    S = 85940
    T = 86272
    NB = 674
    out = torch.randn((1, H, T, 128), device=dev, dtype=torch.bfloat16)
    gate = torch.randn((1, S, H, 128), device=dev, dtype=torch.bfloat16)
    comp = torch.randn((1, H, NB, 128), device=dev, dtype=torch.bfloat16)
    untile = torch.randperm(S, device=dev, dtype=torch.int64)
    ref = gate_untile_v1(out, gate, comp, untile)
    print(f"H={H} v1 rows64 ms={bench(lambda: gate_untile_v1(out, gate, comp, untile)):.4f}", flush=True)
    for rows in (4, 8, 16):
        try:
            y = gate_untile_v3(out, gate, comp, untile, rows=rows)
            ok = torch.equal(y, ref)
            print(f"H={H} v3 rows={rows} ms={bench(lambda: gate_untile_v3(out, gate, comp, untile, rows=rows)):.4f} equal={ok}", flush=True)
        except Exception as exc:
            print(f"H={H} v3 rows={rows} FAILED {type(exc).__name__} {exc}", flush=True)
