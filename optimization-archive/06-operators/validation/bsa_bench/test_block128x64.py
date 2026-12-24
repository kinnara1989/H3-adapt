import sys, math, time
import torch, torch_npu
import mindiesd
import mindiesd.layers.flash_attn.sparse_flash_attn  # registers ops

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)
try:
    print("schema:", torch.ops.mindiesd.block_sparse_attention._schemas, flush=True)
except Exception as e:
    print("schema err", e, flush=True)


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


def call(q, k, v, mask, bx, by, inner=4):
    out, lse = torch.ops.mindiesd.block_sparse_attention(
        query=q, key=k, value=v, block_sparse_mask=mask,
        block_shape=[bx, by], q_input_layout="BNSD", kv_input_layout="BNSD",
        num_key_value_heads=q.shape[1], scale_value=128 ** -0.5, inner_precise=inner)
    return out, lse


def make_mask(H, qb, kb, P, T, mode="rand", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mask = torch.zeros((1, H, qb, kb), dtype=torch.int8)
    mask[:, :, :P, :] = 1
    mask[:, :, P:, :P] = 1
    nv = kb - P
    nvq = qb - P
    scores = torch.rand((H, nvq, nv), generator=g)
    idx = scores.topk(T, dim=-1, sorted=False).indices + P
    m = torch.zeros((H, nvq, kb), dtype=torch.int8)
    m[:, :, :P] = 1
    m.scatter_(-1, idx, 1)
    mask[:, :, P:, :] = m
    return mask.to(dev).contiguous()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "small"
    if what == "small":
        # small correctness for block_shape [128,64]
        H = 2; bx = 128; by = 64; qb = 4; kb = 8; S = qb * bx; Sk = kb * by
        q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn((1, H, Sk, 128), device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn_like(k)
        mask = make_mask(H, qb, kb, 1, 3, seed=0)
        try:
            out, lse = call(q, k, v, mask, bx, by)
            torch.npu.synchronize()
            print("small [128,64] OK", out.shape, lse.shape, lse.dtype, flush=True)
            # reference
            tm = mask[0].bool().repeat_interleave(bx, -2).repeat_interleave(by, -1).to(dev)
            s = torch.matmul(q[0].float(), k[0].float().transpose(-2, -1)) * (128 ** -0.5)
            # mask may have partial last kv block? Sk=kb*by exact
            s = s.masked_fill(~tm, float("-inf"))
            p = torch.softmax(s, -1)
            ref = torch.matmul(p, v[0].float()).to(torch.bfloat16)
            d = (out[0].float() - ref.float()).abs()
            print(f"max_abs={d.max().item():.6f} mean={d.mean().item():.6f} nan={out.isnan().any().item()}", flush=True)
            # check lse
            lse_ref = torch.logsumexp(s, dim=-1)  # [H,S]
            lse_out = lse[0, :, :, 0] if lse.ndim == 4 else lse[0]
            print("lse shape", tuple(lse.shape), "maxdiff", (lse_out.float() - lse_ref).abs().max().item(),
                  "mean", (lse_out.float() - lse_ref).abs().mean().item(), flush=True)
            print("lse sample out", lse_out[0, :4].tolist(), "ref", lse_ref[0, :4].tolist(), flush=True)
        except Exception as e:
            print("small [128,64] FAILED", repr(e)[:600], flush=True)
        # also [64,128]
        try:
            mask2 = make_mask(H, 8, 4, 1, 3, seed=0)
            out2, lse2 = call(q[:, :, :512], k[:, :, :512], v[:, :, :512], mask2, 64, 128)
            torch.npu.synchronize()
            print("small [64,128] OK", out2.shape, lse2.shape, flush=True)
        except Exception as e:
            print("small [64,128] FAILED", repr(e)[:300], flush=True)
    else:
        H = 14; S = 115840; Sk = 115840
        q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16)
        k = torch.randn((1, H, Sk, 128), device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        # shared-pass-like: block_shape [128,64], qb=905, kb=1810, prefix=14, topk=~124 (so total per row ~138)
        mask = make_mask(H, 905, 1810, 14, 124, seed=1)
        try:
            ms, res = t(lambda: call(q, k, v, mask, 128, 64))
            print(f"[128,64] mask density={mask.float().mean():.4f} ms={ms:.3f}", flush=True)
        except Exception as e:
            print("[128,64] FAILED", repr(e)[:400], flush=True)
        del mask; torch.npu.empty_cache()
        # [64,128]
        mask2 = make_mask(H, 1810, 905, 28, 124, seed=1)
        try:
            ms, res = t(lambda: call(q, k, v, mask2, 64, 128))
            print(f"[64,128] mask density={mask2.float().mean():.4f} ms={ms:.3f}", flush=True)
        except Exception as e:
            print("[64,128] FAILED", repr(e)[:400], flush=True)
