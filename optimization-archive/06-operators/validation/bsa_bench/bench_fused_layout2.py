import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu
import triton
import triton.language as tl

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


@triton.jit
def _kernel_gather_multihead(
    X, IDX, OUT, POOL,
    S, H, T, NB,
    D: tl.constexpr, BLOCK_T: tl.constexpr, HEADS: tl.constexpr,
    DO_POOL: tl.constexpr, AFFINE: tl.constexpr,
):
    # grid: (B * cdiv(H, HEADS), kernel_blocks)
    hg = tl.program_id(0)
    blk = tl.program_id(1)
    hgroups = (H + HEADS - 1) // HEADS
    b = hg // hgroups
    h0 = (hg % hgroups) * HEADS
    offs_t = blk * BLOCK_T + tl.arange(0, BLOCK_T)
    hh = tl.arange(0, HEADS)
    cols = tl.arange(0, D)
    h_idx = h0 + hh
    h_mask = h_idx < H
    if AFFINE:
        # IDX holds block start offsets (contiguous runs) in token space; -1 = pad block
        start = tl.load(IDX + blk)
        valid_blk = start >= 0
        src = tl.where(valid_blk, start, 0) + tl.arange(0, BLOCK_T)
        valid = (tl.arange(0, BLOCK_T) >= 0) & valid_blk
    else:
        idx = tl.load(IDX + offs_t)
        valid = idx >= 0
        src = tl.where(valid, idx, 0)
    # [BLOCK_T, HEADS, D]
    in_ptrs = (X + (b * S * H) * D
               + src[:, None, None] * (H * D)
               + h_idx[None, :, None] * D
               + cols[None, None, :])
    x = tl.load(in_ptrs, mask=valid[:, None, None] & h_mask[None, :, None], other=0.0)
    # [HEADS, BLOCK_T, D]
    xt = tl.permute(x, (1, 0, 2))
    out_ptrs = (OUT + (b * H * T + h_idx[:, None, None] * T + offs_t[None, :, None]) * D
                + cols[None, None, :])
    tl.store(out_ptrs, xt, mask=h_mask[:, None, None])
    if DO_POOL:
        xf = xt.to(tl.float32)
        s = tl.sum(xf, axis=1)  # [HEADS, D]
        pool_ptrs = POOL + ((b * H + h_idx[:, None]) * NB + blk) * D + cols[None, :]
        tl.store(pool_ptrs, s, mask=h_mask[:, None] & (blk < NB))


def run_variant(x, idx, nb, heads, block_t=64, do_pool=True, affine=False, T=None):
    B, S, H, D = x.shape
    if T is None:
        T = idx.numel()
    kb = T // block_t
    out = torch.empty((B, H, T, D), device=x.device, dtype=x.dtype)
    pool = torch.empty((B, H, nb, D), device=x.device, dtype=torch.float32) if do_pool else out
    hgroups = (H + heads - 1) // heads
    _kernel_gather_multihead[(B * hgroups, kb)](
        x, idx.contiguous(), out, pool, S, H, T, nb,
        D=D, BLOCK_T=block_t, HEADS=heads, DO_POOL=do_pool, AFFINE=affine)
    return out, (pool if do_pool else None)


def timed(fn, warm=3, rep=10):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) / rep


if __name__ == "__main__":
    B, S, H, D = 1, 109599, 14, 128
    T = 115840
    nb = T // 64
    g = torch.Generator(device="cpu").manual_seed(0)
    valid_rows = S
    idx = torch.full((T,), -1, dtype=torch.int64)
    idx[:valid_rows] = torch.randperm(S, generator=g)
    idx = idx.to(dev)
    x = torch.randn((B, S, H, D), device=dev, dtype=torch.bfloat16)
    # affine index: blocks 0..kb-1 map to contiguous starts, last block pad
    kb = T // 64
    starts = torch.arange(kb, dtype=torch.int64) * 64
    nvalid_blocks = S // 64
    starts[nvalid_blocks:] = -1
    starts_dev = starts.to(dev)

    # correctness vs torch for one variant
    out, pool = run_variant(x, idx, nb, heads=2, do_pool=True, affine=False)
    torch.npu.synchronize()
    safe = idx.clamp_min(0)
    ref = torch.where((idx >= 0)[:, None, None], x[:, safe], torch.zeros((), device=dev, dtype=x.dtype)).permute(0, 2, 1, 3).contiguous()
    ref_pool = ref.view(B, H, nb, 64, D).to(torch.float32).sum(dim=3)
    print("correct out", (out.float() - ref.float()).abs().max().item(),
          "pool", (pool - ref_pool).abs().max().item(), flush=True)

    for affine in [False, True]:
        idx_use = starts_dev if affine else idx
        for heads in [1, 2, 4, 7]:
            try:
                ms_p = timed(lambda: run_variant(x, idx_use, nb, heads, 64, True, affine, T=T))
                ms_g = timed(lambda: run_variant(x, idx_use, nb, heads, 64, False, affine, T=T))
                print(f"affine={affine} HEADS={heads} pool_ms={ms_p:.3f} gate_ms={ms_g:.3f}", flush=True)
            except Exception as e:
                print(f"affine={affine} HEADS={heads} FAILED {repr(e)[:200]}", flush=True)
