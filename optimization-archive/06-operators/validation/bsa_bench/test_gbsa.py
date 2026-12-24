import os, math, traceback
import torch, torch_npu

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)

# discover available op namespaces
for ns in ["_C", "vllm_ascend", "cann_ops_transformer", "npu"]:
    try:
        o = getattr(torch.ops, ns)
        names = [n for n in dir(o) if "block_sparse" in n]
        print(ns, names, flush=True)
    except Exception as e:
        print(ns, "err", repr(e)[:120], flush=True)

try:
    import cann_ops_transformer
    from cann_ops_transformer.ops.attention.generic_block_sparse_attention import (
        generic_block_sparse_attention,
        generic_block_sparse_attention_metadata,
    )
    print("imported gbsa wrapper", flush=True)
except Exception as e:
    print("gbsa import failed", repr(e)[:300], flush=True)
    traceback.print_exc()
    raise SystemExit(1)


def try_gbsa(q, k, v, sparse_idx, sparse_count, block_shape, **kw):
    qb, qh, qs, qd = q.shape
    kb, kh, ks, kd = k.shape
    meta_kw = dict(kw)
    meta_kw.pop("softmax_scale", None)
    meta_kw.pop("attention_out_dtype", None)
    for key in ["mask_mode", "layout_q", "layout_kv", "layout_sparse_pattern",
                "quant_mode", "softmax_precision", "win_left", "win_right",
                "residual_block_mode", "is_consistent_topk"]:
        if key not in meta_kw:
            pass
    print("sparse_idx", tuple(sparse_idx.shape), "count", tuple(sparse_count.shape),
          "block_shape", block_shape, "kw", {k: v for k, v in kw.items() if not isinstance(v, torch.Tensor)}, flush=True)
    try:
        meta = generic_block_sparse_attention_metadata(
            sparse_idx, sparse_count,
            num_heads_q=qh, num_heads_kv=kh, head_dim=qd,
            block_shape=block_shape,
            **{k: v for k, v in meta_kw.items() if k in (
                "cu_seqlens_q", "cu_seqlens_kv", "seqused_q", "seqused_kv",
                "max_seqlen_q", "max_seqlen_kv", "layout_q", "layout_kv",
                "layout_sparse_pattern", "mask_mode", "quant_mode",
                "softmax_precision", "win_left", "win_right",
                "residual_block_mode", "is_consistent_topk")})
        torch.npu.synchronize()
        print("meta ok", meta.shape, meta.dtype, meta[:16].cpu().tolist(), flush=True)
    except Exception as e:
        print("META FAILED:", repr(e)[:600], flush=True)
        return None
    try:
        out, lse = generic_block_sparse_attention(
            q, k, v, sparse_idx, sparse_count, block_shape,
            metadata=meta, **kw)
        torch.npu.synchronize()
        print("OP OK out", tuple(out.shape), "nan", out.isnan().any().item(), flush=True)
        return out
    except Exception as e:
        print("OP FAILED:", repr(e)[:800], flush=True)
        return None


if __name__ == "__main__":
    H = 2
    blk = 64
    Bq = 4  # q blocks
    Bk = 4
    S = Bq * blk
    q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((1, H, ks if False else S, 128), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn_like(k)
    topk = 3
    # every q block selects 3 sorted kv blocks
    idx = torch.zeros((1, H, Bq, topk), dtype=torch.int32)
    per = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    for h in range(H):
        for j in range(Bq):
            sel = torch.randperm(Bk)[:topk].sort().values
            idx[0, h, j] = sel.to(torch.int32)
    idx = idx.to(dev).contiguous()
    cnt = torch.full((1, H, Bq), topk, dtype=torch.int32, device=dev)

    common = dict(
        layout_q="BNSD", layout_kv="BNSD", layout_sparse_pattern=1,
        mask_mode=0, quant_mode=0, softmax_precision=0,
        residual_block_mode=0, is_consistent_topk=False,
        softmax_scale=128 ** -0.5,
    )
    variants = [
        dict(max_seqlen_q=S, max_seqlen_kv=S,
             seqused_q=torch.tensor([S], dtype=torch.int32, device=dev),
             seqused_kv=torch.tensor([S], dtype=torch.int32, device=dev)),
        dict(max_seqlen_q=Bq, max_seqlen_kv=Bk,
             seqused_q=torch.tensor([Bq], dtype=torch.int32, device=dev),
             seqused_kv=torch.tensor([Bk], dtype=torch.int32, device=dev)),
    ]
    outs = []
    for vi, extra in enumerate(variants):
        print("=== variant", vi, flush=True)
        kw = dict(common)
        kw.update(extra)
        out = try_gbsa(q, k, v, idx, cnt, [blk, blk], **kw)
        outs.append(out)
    for vi, out in enumerate(outs):
        if out is None:
            continue
        # torch reference via mask
        mask = torch.zeros((H, Bq, Bk), dtype=torch.bool)
        for h in range(H):
            for j in range(Bq):
                mask[h, j, idx[0, h, j].long()] = True
        tmask = mask.repeat_interleave(blk, -2).repeat_interleave(blk, -1).to(dev)
        s = torch.matmul(q[0].float(), k[0].float().transpose(-2, -1)) * (128 ** -0.5)
        s = s.masked_fill(~tmask, float("-inf"))
        p = torch.softmax(s, -1)
        ref = torch.matmul(p, v[0].float()).to(torch.bfloat16)
        d = (out[0].float() - ref.float()).abs()
        print(f"variant {vi} max_abs={d.max().item():.6f} mean={d.mean().item():.6f}", flush=True)
