import os, sys, time, math
import torch_npu
import torch
import triton
import triton.language as tl

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


@triton.jit
def bsa_fwd_video(
    Q, K, V, LUT, OS,
    qk_scale,
    H: tl.constexpr,
    NUM_M: tl.constexpr,
    PREFIX: tl.constexpr,
    CAP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    num_cores: tl.constexpr,
):
    L = NUM_M * BLOCK_M
    pid = tl.program_id(0)
    NV = NUM_M - PREFIX
    NUM_BLOCKS = NV * H
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    for block_idx in range(pid, NUM_BLOCKS, num_cores):
        off_h = block_idx // NV
        m_idx = block_idx % NV + PREFIX
        base = off_h.to(tl.int64) * L * D
        offs_m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        o_s = tl.zeros([BLOCK_M, D], dtype=tl.float32)
        lut_base = (off_h * NUM_M + m_idx) * CAP
        for j in tl.range(0, CAP):
            idx = tl.load(LUT + lut_base + j)
            n0 = idx * BLOCK_N
            k = tl.load(K + base + (n0 + offs_n)[:, None] * D + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k)) * qk_scale
            local_m = tl.max(qk, 1)
            new_m = tl.maximum(m_i, local_m)
            qk = qk - new_m[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - new_m)
            o_s = o_s * alpha[:, None]
            v = tl.load(V + base + (n0 + offs_n)[:, None] * D + offs_d[None, :])
            o_s += tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + l_ij
            m_i = new_m
        o_s = o_s / l_i[:, None]
        tl.store(OS + base + offs_m[:, None] * D + offs_d[None, :], o_s.to(OS.type.element_ty))


@triton.jit
def bsa_fwd_prefix(
    Q, K, V, OS,
    qk_scale,
    H: tl.constexpr,
    NUM_M: tl.constexpr,
    PREFIX: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    num_cores: tl.constexpr,
):
    L = NUM_M * BLOCK_M
    pid = tl.program_id(0)
    NUM_BLOCKS = PREFIX * H
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    for block_idx in range(pid, NUM_BLOCKS, num_cores):
        off_h = block_idx // PREFIX
        m_idx = block_idx % PREFIX
        base = off_h.to(tl.int64) * L * D
        offs_m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        o_s = tl.zeros([BLOCK_M, D], dtype=tl.float32)
        for j in tl.range(0, NUM_M):
            n0 = j * BLOCK_N
            k = tl.load(K + base + (n0 + offs_n)[:, None] * D + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k)) * qk_scale
            local_m = tl.max(qk, 1)
            new_m = tl.maximum(m_i, local_m)
            qk = qk - new_m[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - new_m)
            o_s = o_s * alpha[:, None]
            v = tl.load(V + base + (n0 + offs_n)[:, None] * D + offs_d[None, :])
            o_s += tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + l_ij
            m_i = new_m
        o_s = o_s / l_i[:, None]
        tl.store(OS + base + offs_m[:, None] * D + offs_d[None, :], o_s.to(OS.type.element_ty))


def make_inputs(H, NUM_M, PREFIX, TOPK, D=128, block=64, dev=dev):
    L = NUM_M * block
    q = torch.randn((H, L, D), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((H, L, D), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((H, L, D), device=dev, dtype=torch.bfloat16) * 0.5
    CAP = PREFIX + TOPK
    lut = torch.zeros((H, NUM_M, CAP), device=dev, dtype=torch.int32)
    lut[:, :PREFIX, :] = 0
    # random topk for video rows
    rnd = torch.rand((H, NUM_M - PREFIX, NUM_M - PREFIX), device=dev)
    topk_idx = rnd.topk(TOPK, dim=-1, sorted=True).indices + PREFIX
    pref = torch.arange(PREFIX, device=dev, dtype=torch.int64).view(1, 1, PREFIX)
    lut[:, PREFIX:, :PREFIX] = pref
    lut[:, PREFIX:, PREFIX:] = topk_idx.to(torch.int32)
    return q, k, v, lut


def ref_attention(q, k, v, lut, PREFIX, TOPK, scale):
    H, L, D = q.shape
    block = 64
    NUM_M = L // block
    CAP = PREFIX + TOPK
    # build dense mask [H, NUM_M, NUM_M]
    mask = torch.zeros((H, NUM_M, NUM_M), device=q.device, dtype=torch.bool)
    mask[:, :PREFIX, :] = True
    for h in range(H):
        for m in range(PREFIX, NUM_M):
            mask[h, m, lut[h, m, :].long()] = True
    # expand to tokens
    tmask = mask.repeat_interleave(block, -1).repeat_interleave(block, -2)
    s = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    s = s.masked_fill(~tmask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    o = torch.matmul(p, v.float())
    return o.to(torch.bfloat16)


def run(q, k, v, lut, PREFIX, CAP, BLOCK_M=64, BLOCK_N=64, num_cores=28, num_stages=None):
    H, L, D = q.shape
    NUM_M = L // 64
    out = torch.empty_like(q)
    scale = (1.0 / math.sqrt(D)) * 1.4426950408889634
    grid = (num_cores,)
    kw = dict(
        qk_scale=scale, H=H, NUM_M=NUM_M, PREFIX=PREFIX, CAP=CAP, D=D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_cores=num_cores,
    )
    if num_stages is not None:
        bsa_fwd_video[grid](q, k, v, lut, out, **kw, num_stages=num_stages)
        kw2 = dict(qk_scale=scale, H=H, NUM_M=NUM_M, PREFIX=PREFIX, D=D,
                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_cores=num_cores)
        bsa_fwd_prefix[grid](q, k, v, out, **kw2, num_stages=num_stages)
    else:
        bsa_fwd_video[grid](q, k, v, lut, out, **kw)
        kw2 = dict(qk_scale=scale, H=H, NUM_M=NUM_M, PREFIX=PREFIX, D=D,
                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_cores=num_cores)
        bsa_fwd_prefix[grid](q, k, v, out, **kw2)
    return out


def bench(fn, warm=2, rep=5):
    for _ in range(warm):
        out = fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        out = fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) / rep, out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    if mode == "small":
        H, NUM_M, PREFIX, TOPK = 2, 10, 2, 4
        q, k, v, lut = make_inputs(H, NUM_M, PREFIX, TOPK)
        ref = ref_attention(q, k, v, lut, PREFIX, TOPK, 1.0 / math.sqrt(128))
        out = run(q, k, v, lut, PREFIX, PREFIX + TOPK)
        torch.npu.synchronize()
        d = (out.float() - ref.float()).abs()
        print(f"small max_abs={d.max().item():.6f} mean={d.mean().item():.6f} nan={out.isnan().any().item()}", flush=True)
    else:
        H, NUM_M, PREFIX, TOPK = 14, 1810, 28, 179
        q, k, v, lut = make_inputs(H, NUM_M, PREFIX, TOPK)
        CAP = PREFIX + TOPK
        # warm compile
        out = run(q, k, v, lut, PREFIX, CAP)
        torch.npu.synchronize()
        ms, out = bench(lambda: run(q, k, v, lut, PREFIX, CAP), warm=1, rep=4)
        print(f"FULL triton plain BM64 BN64 ms={ms:.3f} nan={out.isnan().any().item()}", flush=True)
