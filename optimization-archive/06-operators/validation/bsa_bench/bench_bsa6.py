import os, sys, math
import torch, torch_npu
import mindiesd
import mindiesd.layers.flash_attn.sparse_flash_attn  # registers ops

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


def t(fn, warm=2, rep=4):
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


def call_bsa(q, k, v, mask, block=64, inner=4):
    out, _ = torch.ops.mindiesd.block_sparse_attention(
        query=q, key=k, value=v, block_sparse_mask=mask,
        block_shape=[block, block], q_input_layout="BNSD", kv_input_layout="BNSD",
        num_key_value_heads=q.shape[1], scale_value=128 ** -0.5, inner_precise=inner)
    return out


def make_mask(H, blocks, prefix, topk, mode="random", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    nv = blocks - prefix
    mask = torch.zeros((1, H, blocks, blocks), dtype=torch.int8)
    mask[:, :, :prefix, :] = 1
    mask[:, :, prefix:, :prefix] = 1
    if mode == "random":
        scores = torch.rand((H, nv, nv), generator=g)
        idx = scores.topk(topk, dim=-1, sorted=False).indices + prefix
        m = torch.zeros((H, nv, blocks), dtype=torch.int8)
        m[:, :, :prefix] = 1
        m.scatter_(-1, idx, 1)
        mask[:, :, prefix:, :] = m
    elif mode == "same":
        # every video row attends the same first topk video blocks
        sel = torch.arange(prefix, prefix + topk)
        m = torch.zeros((H, nv, blocks), dtype=torch.int8)
        m[:, :, :prefix] = 1
        m[:, :, sel] = 1
        mask[:, :, prefix:, :] = m
    elif mode == "window":
        # contiguous window per row (row i attends [prefix + i*step ...])
        step = max(1, (nv - topk) // nv)
        for i in range(nv):
            s = prefix + min(i * step, nv - topk)
            mask[:, :, prefix + i, :prefix] = 1
            mask[:, :, prefix + i, s:s + topk] = 1
    elif mode == "stride":
        # strided periodic selection with period=nv/topk (same for all rows but shifted)
        for i in range(nv):
            start = (i * 7) % nv
            ids = torch.arange(topk) * (nv // topk) % nv
            ids = (ids + start) % nv + prefix
            mask[:, :, prefix + i, :prefix] = 1
            mask[:, :, prefix + i, ids] = 1
    else:
        raise ValueError(mode)
    return mask.to(dev).contiguous()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    H = 14
    blocks = 1810
    prefix = 28
    S = blocks * 64
    q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    if what in ("all", "modes"):
        for mode in ["random", "same", "window", "stride"]:
            mask = make_mask(H, blocks, prefix, 179, mode=mode)
            ms, out = t(lambda: call_bsa(q, k, v, mask))
            print(f"mode={mode:7s} density={mask.float().mean().item():.4f} ms={ms:.3f}", flush=True)
            del mask, out
            torch.npu.empty_cache()
    if what in ("all", "dens"):
        for topk in [45, 90, 179, 358]:
            mask = make_mask(H, blocks, prefix, topk, mode="random", seed=1)
            ms, out = t(lambda: call_bsa(q, k, v, mask))
            print(f"random topk={topk:3d} density={mask.float().mean().item():.4f} ms={ms:.3f}", flush=True)
            del mask, out
            torch.npu.empty_cache()
    if what in ("all", "block128"):
        # tile128 equivalent: 905 blocks of 128 tokens, prefix 14, topk 90 (~same token work)
        H2, b2, p2, t2 = 14, 905, 14, 90
        S2 = b2 * 128
        q2 = torch.randn((1, H2, S2, 128), device=dev, dtype=torch.bfloat16)
        k2 = torch.randn_like(q2)
        v2 = torch.randn_like(q2)
        m2 = make_mask(H2, b2, p2, t2, mode="random", seed=2)
        import time
        try:
            o2 = call_bsa(q2, k2, v2, m2, block=128)
            torch.npu.synchronize()
            ms, o2 = t(lambda: call_bsa(q2, k2, v2, m2, block=128))
            print(f"block128 density={m2.float().mean().item():.4f} ms={ms:.3f} nan={o2.isnan().any().item()}", flush=True)
        except Exception as ex:
            print("block128 FAILED", repr(ex)[:300], flush=True)
