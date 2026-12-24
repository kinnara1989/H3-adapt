import sys, math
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


def call(q, k, v, mask, bx, by, inner=4, lse_flag=0):
    out, lse = torch.ops.mindiesd.block_sparse_attention(
        query=q, key=k, value=v, block_sparse_mask=mask,
        block_shape=[bx, by], q_input_layout="BNSD", kv_input_layout="BNSD",
        num_key_value_heads=q.shape[1], scale_value=128 ** -0.5,
        inner_precise=inner, softmax_lse_flag=lse_flag)
    return out, lse


def make_real_style_mask(H, qb, kb, bx, by, Pq, Pk, T, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mask = torch.zeros((1, H, qb, kb), dtype=torch.int8)
    mask[:, :, :Pq, :] = 1
    mask[:, :, Pq:, :Pk] = 1
    nv = kb - Pk
    nvq = qb - Pq
    scores = torch.rand((H, nvq, nv), generator=g)
    idx = scores.topk(T, dim=-1, sorted=False).indices + Pk
    m = torch.zeros((H, nvq, kb), dtype=torch.int8)
    m[:, :, :Pk] = 1
    m.scatter_(-1, idx, 1)
    mask[:, :, Pq:, :] = m
    return mask.to(dev).contiguous()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "small"
    if what == "small":
        H = 2; bx = 128; by = 64; qb = 4; kb = 8
        q = torch.randn((1, H, qb * bx, 128), device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn((1, H, kb * by, 128), device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn_like(k)
        mask = make_real_style_mask(H, qb, kb, bx, by, 1, 1, 3, seed=0)
        for flag in [0, 1]:
            out, lse = call(q, k, v, mask, bx, by, lse_flag=flag)
            torch.npu.synchronize()
            tm = mask[0].bool().repeat_interleave(bx, -2).repeat_interleave(by, -1).to(dev)
            s = torch.matmul(q[0].float(), k[0].float().transpose(-2, -1)) * (128 ** -0.5)
            s = s.masked_fill(~tm, float("-inf"))
            lse_ref = torch.logsumexp(s, dim=-1)
            lo = lse[0, :, :, 0]
            print(f"flag={flag} lse maxdiff={(lo - lse_ref).abs().max().item():.6f} "
                  f"mean={(lo - lse_ref).abs().mean().item():.6f} sample={lo[0,:3].tolist()} ref={lse_ref[0,:3].tolist()}", flush=True)
            if flag == 1:
                # check exp2 convention?
                lo2 = lse_ref / math.log(2.0)
                print("  vs log2-ref maxdiff", (lo - lo2).abs().max().item(), flush=True)
    else:
        H = 14; S = 115840
        q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16)
        k = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        # baseline-style mask [64,64] density 0.128
        m64 = make_real_style_mask(H, 1810, 1810, 64, 64, 28, 28, 179, seed=0)
        for flag in [0, 1]:
            ms, res = t(lambda: call(q, k, v, m64, 64, 64, lse_flag=flag))
            print(f"[64,64] lse_flag={flag} ms={ms:.3f} lse_nonzero={bool((res[1]!=0).any().item())}", flush=True)
        del m64; torch.npu.empty_cache()
        # [128,64] shared-style mask density ~0.0905
        m128 = make_real_style_mask(H, 905, 1810, 128, 64, 14, 14, 124, seed=1)
        for flag in [0, 1]:
            ms, res = t(lambda: call(q, k, v, m128, 128, 64, lse_flag=flag))
            print(f"[128,64] lse_flag={flag} ms={ms:.3f} lse_nonzero={bool((res[1]!=0).any().item())}", flush=True)
