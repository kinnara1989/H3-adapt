import os
import sys
import torch
import torch_npu

sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/bsa_op_dev")
from cann_ops_transformer.ops.attention.generic_block_sparse_attention.generic_block_sparse_attention import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
import pair_bsa

torch.npu.set_device(0)
dev = torch.device("npu:0")
mask = torch.load(
    "/mnt/nvme3n1/w00889129/H3-case/bsa_op_dev/real_masks/mask_dev0_0.pt",
    map_location=dev,
).to(torch.int8).contiguous()
B, H, QB, KB = mask.shape
S = QB * 64
TOPK = int(mask.sum(dim=-1).max().item())
print(f"mask={tuple(mask.shape)} topk={TOPK} device={torch.npu.get_device_name(0)}", flush=True)

# Generic BSA uses [N_kv, total_Q_blocks, topK] int32 indices and counts.
idx = torch.zeros((H, QB, TOPK), device=dev, dtype=torch.int32)
count = mask.sum(dim=-1, dtype=torch.int32).contiguous()
for h in range(H):
    for q in range(QB):
        ids = torch.nonzero(mask[0, h, q], as_tuple=False).flatten().to(torch.int32)
        idx[h, q, : ids.numel()] = ids
idx = idx.contiguous()
metadata = generic_block_sparse_attention_metadata(
    idx, count, H, H, 128, [64, 64],
    max_seqlen_q=S, max_seqlen_kv=S,
    layout_q="BNSD", layout_kv="BNSD", layout_sparse_pattern=4,
    mask_mode=0, quant_mode=0, softmax_precision=1,
    residual_block_mode=0,
)
print(f"metadata shape={tuple(metadata.shape)}", flush=True)

def gbsa():
    return generic_block_sparse_attention(
        torch_q, torch_k, torch_v, idx, count, [64, 64], metadata=metadata,
        layout_q="BNSD", layout_kv="BNSD", layout_sparse_pattern=4,
        softmax_scale=128 ** -0.5, mask_mode=0, softmax_precision=1,
        return_softmax_lse=False, residual_block_mode=0,
    )[0]

def v3():
    return pair_bsa._call_bsa(torch_q, torch_k, torch_v, mask, 64, 64, 128 ** -0.5, 0)

torch_q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
torch_k = torch.randn_like(torch_q)
torch_v = torch.randn_like(torch_q)

def timed(fn, warm=2, rep=4):
    for _ in range(warm):
        out = fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        out = fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep, out

try:
    t, out = timed(gbsa, warm=1, rep=3)
    print(f"GBSA ms={t:.3f} shape={tuple(out.shape)} nan={bool(out.isnan().any())}", flush=True)
    tv, ref = timed(v3, warm=1, rep=3)
    d = (out.float() - ref[0].float()).abs()
    print(f"V3 ms={tv:.3f} GBSA/V3={t/tv:.3f} maxdiff={d.max().item():.6f} mean={d.mean().item():.6f} cos={torch.nn.functional.cosine_similarity(out.float().flatten(), ref[0].float().flatten(), dim=0).item():.7f}", flush=True)
except Exception as exc:
    import traceback
    traceback.print_exc()
    print(f"GBSA_FAILED {type(exc).__name__}: {exc}", flush=True)
