import os, sys, torch, torch_npu, triton, triton.language as tl
sys.path.insert(0, "/vllm-workspace/vllm-omni")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)
dev = torch.device("npu:0")
from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope


@triton.jit
def _one_kernel(
    X, W, RT, O, T, H,
    xs_t, xs_h, xs_d, rs_t, os_t, os_h, os_d,
    EPS: tl.constexpr, D: tl.constexpr, ROT_HALF: tl.constexpr,
    BLOCK_T: tl.constexpr, HEADS: tl.constexpr, LOOP_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    lo = tl.arange(0, 64)
    lo_mask = lo < ROT_HALF
    hi = ROT_HALF + lo
    hi_mask = lo < ROT_HALF
    p = 96 + tl.arange(0, 32)
    w_lo = tl.load(W + lo, mask=lo_mask, other=0.0).to(tl.float32)
    w_hi = tl.load(W + hi, mask=hi_mask, other=0.0).to(tl.float32)
    w_p = tl.load(W + p).to(tl.float32)
    cos = tl.load(RT + offs_t[:, None] * rs_t + lo[None, :], mask=t_mask[:, None] & lo_mask[None, :], other=0.0).to(tl.float32)
    sin = tl.load(RT + offs_t[:, None] * rs_t + ROT_HALF + lo[None, :], mask=t_mask[:, None] & lo_mask[None, :], other=0.0).to(tl.float32)
    cos3 = cos[:, None, :]
    sin3 = sin[:, None, :]
    if LOOP_H:
        h_start = 0
        h_end = H
    else:
        h_start = tl.program_id(1) * HEADS
        h_end = h_start + HEADS
    for h0 in range(h_start, h_end, HEADS):
        offs_h = h0 + tl.arange(0, HEADS)
        h_mask = offs_h < H
        bh_mask = t_mask[:, None, None] & h_mask[None, :, None]
        base = offs_t[:, None, None] * xs_t + offs_h[None, :, None] * xs_h
        m_lo = bh_mask & lo_mask[None, None, :]
        m_hi = bh_mask & hi_mask[None, None, :]
        m_p = bh_mask & (p >= 0)[None, None, :]
        xl = tl.load(X + base + lo[None, None, :] * xs_d, mask=m_lo, other=0.0).to(tl.float32)
        xh = tl.load(X + base + hi[None, None, :] * xs_d, mask=m_hi, other=0.0).to(tl.float32)
        xp = tl.load(X + base + p[None, None, :] * xs_d, mask=m_p, other=0.0).to(tl.float32)
        ss = tl.sum(xl * xl, axis=2) + tl.sum(xh * xh, axis=2) + tl.sum(xp * xp, axis=2)
        inv = tl.rsqrt(ss / D + EPS)
        nl = (xl * inv[:, :, None] * w_lo[None, None, :]).to(tl.bfloat16).to(tl.float32)
        nh = (xh * inv[:, :, None] * w_hi[None, None, :]).to(tl.bfloat16).to(tl.float32)
        np_ = (xp * inv[:, :, None] * w_p[None, None, :]).to(tl.bfloat16)
        yl = nl * cos3 - nh * sin3
        yh = nh * cos3 + nl * sin3
        ob = offs_t[:, None, None] * os_t + offs_h[None, :, None] * os_h
        tl.store(O + ob + lo[None, None, :] * os_d, yl.to(tl.bfloat16), mask=m_lo)
        tl.store(O + ob + hi[None, None, :] * os_d, yh.to(tl.bfloat16), mask=m_hi)
        tl.store(O + ob + p[None, None, :] * os_d, np_, mask=m_p)


def one(x, w, rt, eps, bt, heads, loop_h=False):
    T, H, D = x.shape
    o = torch.empty((T, H, D), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(T, bt), 1 if loop_h else triton.cdiv(H, heads))
    _one_kernel[grid](x, w, rt, o, T, H, x.stride(0), x.stride(1), x.stride(2),
                      rt.stride(0), o.stride(0), o.stride(1), o.stride(2),
                      EPS=eps, D=128, ROT_HALF=48, BLOCK_T=bt, HEADS=heads, LOOP_H=loop_h)
    return o


def timed(fn, warm=2, rep=5):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep): fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep


T, H, D = 27408, 56, 128
g = torch.Generator().manual_seed(0)
qkv = torch.randn((T, 3 * H * D), generator=g).to(dev, dtype=torch.bfloat16)
q = qkv[:, : H * D].view(T, H, D); k = qkv[:, H * D:2 * H * D].view(T, H, D)
qw = (torch.randn((D,), generator=g) * 0.1 + 1.0).to(dev, dtype=torch.float32)
kw = (torch.randn((D,), generator=g) * 0.1 + 1.0).to(dev, dtype=torch.float32)
rt = torch.randn((T, 96), generator=g).to(dev, dtype=torch.bfloat16) * 0.5
rt[:, :48] = torch.cos(rt[:, :48].float()).to(torch.bfloat16); rt[:, 48:] = torch.sin(rt[:, 48:].float()).to(torch.bfloat16)
ref_q, ref_k = _npu_qk_norm_rope(q, k, qw, kw, rt, 1e-6, 96)
torch.npu.synchronize()
print("ref", timed(lambda: _npu_qk_norm_rope(q, k, qw, kw, rt, 1e-6, 96)))
for loop_h in [False, True]:
    for bt, hh in [(16, 4), (32, 4), (32, 2), (64, 2), (64, 4), (32, 8)]:
        try:
            oq = one(q, qw, rt, 1e-6, bt, hh, loop_h)
            torch.npu.synchronize()
            d = (oq.float() - ref_q.float()).abs().max().item()
            ms_q = timed(lambda: one(q, qw, rt, 1e-6, bt, hh, loop_h))
            ms_k = timed(lambda: one(k, kw, rt, 1e-6, bt, hh, loop_h))
            print(f"loop={loop_h} bt={bt} h={hh} q={ms_q:.3f} k={ms_k:.3f} sum={ms_q+ms_k:.3f} maxdiff={d:.5f}", flush=True)
        except Exception as ex:
            print(f"loop={loop_h} bt={bt} h={hh} FAILED {repr(ex)[:120]}", flush=True)
