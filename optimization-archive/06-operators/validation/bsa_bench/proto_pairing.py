import os, sys, math, time
import torch, torch_npu
import mindiesd
import mindiesd.layers.flash_attn.sparse_flash_attn  # registers ops

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


def call_bsa(q, k, v, mask, bx, by, lse_flag=0):
    return torch.ops.mindiesd.block_sparse_attention(
        query=q, key=k, value=v, block_sparse_mask=mask,
        block_shape=[bx, by], q_input_layout="BNSD", kv_input_layout="BNSD",
        num_key_value_heads=q.shape[1], scale_value=128 ** -0.5,
        inner_precise=4, softmax_lse_flag=lse_flag)


def build_split(mask):
    """mask int8 [1,H,1810,1810] -> shared [1,H,905,1810], excl [1,H,1810,1810], empty [1,H,1810]"""
    H = mask.shape[1]
    m0 = mask[:, :, 0::2, :]
    m1 = mask[:, :, 1::2, :]
    shared = m0 & m1  # both 0/1
    e0 = m0 & (1 - shared)
    e1 = m1 & (1 - shared)
    # interleave rows back: [1,H,905,2,1810] -> [1,H,1810,1810]
    excl = torch.stack([e0, e1], dim=3).reshape(1, H, mask.shape[2], mask.shape[3]).contiguous()
    empty = excl.sum(dim=-1) == 0  # [1,H,1810]
    # route empty exclusive rows to block 0 (prefix block always exists); outputs ignored in combine
    if bool(empty.any()):
        excl[..., 0][empty] = 1
    return shared.contiguous(), excl.contiguous(), empty


def combine(o_s, lse_s, o_e, lse_e, empty):
    # lse: [1,H,S,1]; empty: [1,H,blocks] bool -> expand to [1,H,S,1]
    lse_s = lse_s.float()
    lse_e = lse_e.float()
    em = torch.repeat_interleave(empty, 64, dim=2).unsqueeze(-1)  # [1,H,S,1]
    lse_e = lse_e.masked_fill(em, float("-inf"))
    lse_s = lse_s.masked_fill(em, 0.0)
    L = torch.logaddexp(lse_s, lse_e)
    ws = torch.exp(lse_s - L)
    we = torch.exp(lse_e - L)
    we = we.masked_fill(em, 0.0)
    out = (o_s.float() * ws + o_e.float() * we).to(o_s.dtype)
    return out


def timed(fn, warm=2, rep=3):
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
    mask = torch.load(os.path.join(os.path.dirname(__file__), "..", "real_masks", "mask_dev0_0.pt")).to(dev).contiguous()
    print("mask", mask.shape, mask.dtype, "density", mask.float().mean().item(), flush=True)
    H = mask.shape[1]
    S = 115840
    q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn_like(k)
    # baseline
    ms_base, base_t = timed(lambda: call_bsa(q, k, v, mask, 64, 64), warm=1, rep=3)
    base = base_t[0]
    print(f"baseline [64,64] ms={ms_base:.3f}", flush=True)
    # build split (timed)
    t0 = time.time()
    shared, excl, empty = build_split(mask)
    torch.npu.synchronize()
    print("split build wall ms", (time.time() - t0) * 1000, "shared dens", shared.float().mean().item(),
          "excl dens", excl.float().mean().item(), "empty rows", empty.float().mean().item(), flush=True)
    ms_shared, (os_, ls) = timed(lambda: call_bsa(q, k, v, shared, 128, 64, lse_flag=1), warm=1, rep=3)
    ms_excl, (oe_, le) = timed(lambda: call_bsa(q, k, v, excl, 64, 64, lse_flag=1), warm=1, rep=3)
    print(f"shared [128,64] lse ms={ms_shared:.3f} excl [64,64] lse ms={ms_excl:.3f}", flush=True)
    ms_comb, comb = timed(lambda: combine(os_, ls, oe_, le, empty), warm=1, rep=3)
    print(f"combine ms={ms_comb:.3f} total={ms_shared+ms_excl+ms_comb:.3f}", flush=True)
    d = (comb.float() - base.float()).abs()
    cos = torch.nn.functional.cosine_similarity(comb.float().flatten(), base.float().flatten(), dim=0).item()
    base_f = base.float()
    rel_mean = (d / (base_f.abs().mean() + 1e-6)).mean().item()
    print(f"accuracy vs baseline: max_abs={d.max().item():.6f} mean_abs={d.mean().item():.6f} "
          f"rel_to_mean={rel_mean:.5f} cos={cos:.7f} nan={comb.isnan().any().item()} "
          f"base_meanabs={base_f.abs().mean().item():.6f} max={base_f.abs().max().item():.6f}", flush=True)
    # also time torch-side split build via events
    def build_and_run():
        s2, e2, em2 = build_split(mask)
        a, la = call_bsa(q, k, v, s2, 128, 64, lse_flag=1)
        b, lb = call_bsa(q, k, v, e2, 64, 64, lse_flag=1)
        return combine(a, la, b, lb, em2)
    ms_tot, out2 = timed(build_and_run, warm=1, rep=2)
    print(f"end-to-end decomposed ms={ms_tot:.3f} speedup={ms_base/ms_tot:.3f}", flush=True)
