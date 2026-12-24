"""NPU microbenchmark: adjacent versus greedy-global pair packing."""
import os, sys
from pathlib import Path
import numpy as np
import torch, torch_npu

_root = os.environ.get("H3_CASE_ROOT")
ROOT = Path(_root) if _root else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling_20261216"))
from optimizations import bsa_pair

import mindiesd  # noqa: F401
import mindiesd.layers.flash_attn.sparse_flash_attn  # noqa: F401

torch.npu.set_device(0)
dev = torch.device("npu:0")
mask_path = ROOT / "bsa_op_dev/real_masks/mask_dev0_0.pt"
mask_cpu = torch.load(mask_path, map_location="cpu", weights_only=True)
mask = mask_cpu.to(dev).contiguous()
B, H, QB, KB = mask.shape
S, D = QB * 64, 128

def greedy_global(m):
    x = m[0].numpy().astype(np.int32)
    inter = np.einsum("hiq,hjq->ij", x, x, optimize=True)
    unused = np.ones(QB, dtype=bool)
    pairs = []
    for _ in range(QB // 2):
        score = inter.copy()
        score[~unused, :] = -1
        score[:, ~unused] = -1
        np.fill_diagonal(score, -1)
        a, b = np.unravel_index(np.argmax(score), score.shape)
        unused[a] = unused[b] = False
        pairs.append((int(a), int(b)))
    return pairs

def timed(fn, warm=1, rep=4):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep): out = fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep, out

q = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16)
k = torch.randn_like(q); v = torch.randn_like(q)
scale = D ** -0.5
pairs = greedy_global(mask_cpu)
packed_q, packed_mask, token_inv = bsa_pair.reorder_pair_inputs(q, mask, pairs, 64)

def reordered():
    return bsa_pair.paired_block_sparse_attention(packed_q, k, v, packed_mask, 64, scale)

def reordered_restore():
    out = reordered()
    return bsa_pair.restore_pair_output(out, token_inv)

ms_adj, out_adj = timed(lambda: bsa_pair.paired_block_sparse_attention(q, k, v, mask, 64, scale))
ms_reo, out_packed = timed(reordered)
ms_restore, out_reo = timed(reordered_restore)
d = (out_adj.float() - out_reo.float()).abs()
cos = torch.nn.functional.cosine_similarity(out_adj.float().flatten(), out_reo.float().flatten(), dim=0)
different = sum(a != i for i, pair in enumerate(pairs) for a in pair)
print(f"shape={tuple(mask.shape)} pairs={pairs[:8]} non_identity_blocks={different}")
print(f"adjacent_ms={ms_adj:.4f} reordered_bsa_ms={ms_reo:.4f} restored_total_ms={ms_restore:.4f} bsa_speedup={ms_adj/ms_reo:.4f}")
print(f"max_abs={d.max().item():.7f} mean_abs={d.mean().item():.7f} cosine={cos.item():.8f} nan={out_reo.isnan().any().item()}")
