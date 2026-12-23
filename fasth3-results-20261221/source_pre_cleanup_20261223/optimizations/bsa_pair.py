"""Pair-split block-sparse attention prototype (Ascend BSA V3).

Splits each adjacent pair of 64-token query blocks into:
  * shared pass:  block_shape [128, 64] over the intersection of the two masks
  * exclusive pass: block_shape [64, 64] over each row's difference mask
and merges the two normalized partial outputs via their softmax LSE.

block_size=128 falls back to a single native call (no pairing possible with
query block > 128).
"""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl


def _quantize_mxfp8_bsa(q, k, v):
    """Quantize BSA Q/K/V for CANN V3 MXFP8 OCP (quant_mode=4).

    CANN's MXFP8 BSA kernel is separate from the transformer MXFP8 linear
    path. Q/K use head-dimension groups; V uses sequence-axis groups, matching
    the A5 operator probe and the arch35 kernel's E8M0 scale layouts.
    """
    import torch_npu

    packed = []
    for tensor, axis in ((q, -1), (k, -1), (v, 2)):
        data, scales = torch_npu.npu_dynamic_mx_quant(
            tensor, axis=axis, dst_type=torch_npu.float8_e4m3fn
        )
        if scales.ndim == 4:
            if axis == 2:
                scales = scales.reshape(
                    tensor.shape[0], tensor.shape[1], -1, 2, tensor.shape[3]
                ).transpose(-1, -2).contiguous()
            else:
                scales = scales.reshape(*tensor.shape[:3], 2, tensor.shape[3] // 64)
        packed.append((data, scales))
    return packed


def _call_bsa(query, key, value, mask, block_x, block_y, scale_value, lse_flag=0, scales=None):
    import mindiesd  # noqa: F401
    import mindiesd.layers.flash_attn.sparse_flash_attn  # noqa: F401

    if query.dtype == torch.float8_e4m3fn:
        # mindiesd's compatibility wrapper in the current image rejects
        # quant_mode=4 before dispatch. Use the CANN transformer op builder,
        # whose V3 interface exposes MXFP8 OCP directly.
        from cann_ops_transformer.ops.attention.block_sparse_attention.block_sparse_attention import (
            block_sparse_attention,
        )

        return block_sparse_attention(
            query=query,
            key=key,
            value=value,
            block_sparse_mask=mask,
            block_shape=[block_x, block_y],
            q_input_layout="BNSD",
            kv_input_layout="BNSD",
            num_key_value_heads=query.shape[1],
            scale_value=scale_value,
            inner_precise=int(os.environ.get("FASTH3_BSA_INNER_PRECISE", "4")),
            return_softmax_lse=bool(lse_flag),
            quant_mode=4,
            q_dequant_scale=scales[0],
            k_dequant_scale=scales[1],
            v_dequant_scale=scales[2],
            attention_out_dtype=torch.bfloat16,
        )

    return torch.ops.mindiesd.block_sparse_attention(
        query=query,
        key=key,
        value=value,
        block_sparse_mask=mask,
        block_shape=[block_x, block_y],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=query.shape[1],
        scale_value=scale_value,
        inner_precise=int(os.environ.get("FASTH3_BSA_INNER_PRECISE", "4")),
        softmax_lse_flag=lse_flag,
    )


def build_pair_masks(mask: torch.Tensor):
    """mask int8 [1,H,QB,KB] -> shared [1,H,QB/2,KB], excl [1,H,QB,KB], empty [1,H,QB] bool.

    The last row of every exclusive row that had no exclusive blocks is routed
    to block 0 so the Ascend BSA kernel never sees an empty mask row.
    """
    if mask.dtype != torch.int8:
        mask = mask.to(torch.int8)
    qb = mask.shape[2]
    if qb % 2:
        raise ValueError(f"pair split requires even query block count, got {qb}")
    B, H, qb, kb = mask.shape
    m0 = mask[:, :, 0::2, :]
    m1 = mask[:, :, 1::2, :]
    shared = (m0 & m1).contiguous()
    excl = torch.empty_like(mask)
    ev = excl.view(B, H, qb // 2, 2, kb)
    ev[:, :, :, 0, :] = m0 - shared
    ev[:, :, :, 1, :] = m1 - shared
    empty = excl.amax(dim=-1) == 0
    # Route empty exclusive rows to block 0 without a host-device sync.
    excl[..., 0] = excl[..., 0] | empty.to(torch.int8)
    return shared, excl, empty


def pair_block_permutation(pairs, block_size: int, *, device=None):
    """Return packed-block permutation and its inverse for arbitrary pairs.

    ``pairs`` contains query-block ids in the original sequence.  The packed
    sequence is laid out as ``pair[0].block, pair[0].block, pair[1].block, ...``
    so that the 128x64 shared BSA call still sees physically adjacent query
    blocks.  This helper deliberately does not choose pairs; callers must
    provide a validated routing policy.
    """
    if not pairs:
        raise ValueError("pairs must not be empty")
    flat = [int(v) for pair in pairs for v in pair]
    if len(set(flat)) != len(flat):
        raise ValueError("pairs contain duplicate query blocks")
    qb = max(flat) + 1
    if set(flat) != set(range(qb)):
        raise ValueError("pairs must cover query blocks [0, qb)")
    perm = torch.tensor(flat, dtype=torch.long, device=device)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(qb, device=perm.device)
    token_perm = (perm[:, None] * block_size + torch.arange(block_size, device=perm.device)).reshape(-1)
    token_inverse = torch.empty_like(token_perm)
    token_inverse[token_perm] = torch.arange(token_perm.numel(), device=perm.device)
    return perm, inverse, token_perm, token_inverse


def reorder_pair_inputs(query, mask: torch.Tensor, pairs, block_size: int = 64):
    """Pack arbitrary query pairs and mask rows for the pair-split kernel.

    Returns packed query, packed mask, and token inverse permutation.  Applying
    ``packed.index_select(-2, token_inverse)`` to the final BSA output restores
    the original query-block order.  KV tensors are intentionally untouched.
    """
    _, _, token_perm, token_inverse = pair_block_permutation(
        pairs, block_size, device=query.device
    )
    packed_query = query.index_select(-2, token_perm)
    packed_mask = mask.index_select(2, token_perm[::block_size] // block_size)
    return packed_query, packed_mask, token_inverse


def restore_pair_output(output: torch.Tensor, token_inverse: torch.Tensor) -> torch.Tensor:
    """Restore a pair-reordered BNSD output to the original token order."""
    return output.index_select(-2, token_inverse)


@triton.jit
def _pair_masks_kernel(
    MASK, SHARED, EXCL, EMPTY,
    QB, KB,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pairs = QB // 2
    h = pid // pairs
    p = pid % pairs
    r0 = h * QB + p * 2
    r1 = r0 + 1
    offs = tl.arange(0, BLOCK_K)
    acc0 = tl.zeros([BLOCK_K], dtype=tl.int32)
    acc1 = tl.zeros([BLOCK_K], dtype=tl.int32)
    for start in range(0, KB, BLOCK_K):
        idx = start + offs
        m = idx < KB
        m0 = tl.load(MASK + r0 * KB + idx, mask=m, other=0).to(tl.int32)
        m1 = tl.load(MASK + r1 * KB + idx, mask=m, other=0).to(tl.int32)
        sh = m0 & m1
        e0 = m0 & (1 - sh)
        e1 = m1 & (1 - sh)
        tl.store(SHARED + pid * KB + idx, sh.to(tl.int8), mask=m)
        tl.store(EXCL + r0 * KB + idx, e0.to(tl.int8), mask=m)
        tl.store(EXCL + r1 * KB + idx, e1.to(tl.int8), mask=m)
        acc0 += (e0 != 0).to(tl.int32)
        acc1 += (e1 != 0).to(tl.int32)
    empty0 = tl.sum(acc0) == 0
    empty1 = tl.sum(acc1) == 0
    tl.store(EMPTY + r0, empty0.to(tl.int8))
    tl.store(EMPTY + r1, empty1.to(tl.int8))
    one = (offs == 0)
    tl.store(EXCL + r0 * KB + offs, tl.full([BLOCK_K], 1, tl.int8), mask=one & empty0)
    tl.store(EXCL + r1 * KB + offs, tl.full([BLOCK_K], 1, tl.int8), mask=one & empty1)


def build_pair_masks_triton(mask: torch.Tensor, block_k: int = 512):
    """Fused device-side split (single launch); identical output to build_pair_masks."""
    if mask.dtype != torch.int8:
        mask = mask.to(torch.int8)
    B, H, qb, kb = mask.shape
    if qb % 2:
        raise ValueError(f"pair split requires even query block count, got {qb}")
    mask = mask.contiguous()
    shared = torch.empty((B, H, qb // 2, kb), device=mask.device, dtype=torch.int8)
    excl = torch.empty_like(mask)
    grid = (B * H * (qb // 2),)
    empty = torch.empty((B, H, qb), device=mask.device, dtype=torch.int8)
    _pair_masks_kernel[grid](mask, shared, excl, empty, qb, kb, BLOCK_K=block_k)
    return shared, excl, empty.bool()


@triton.jit
def _pair_combine_kernel(
    O_S, O_E, LSE_S, LSE_E, FLAG, OUT,
    H, S, QB, BLOCK_X,
    D: tl.constexpr, BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < H * S
    h = rows // S
    s = rows % S
    blk = s // BLOCK_X
    flag = tl.load(FLAG + h * QB + blk, mask=row_mask, other=0).to(tl.int32)
    ls = tl.load(LSE_S + rows, mask=row_mask, other=0.0).to(tl.float32)
    le = tl.load(LSE_E + rows, mask=row_mask, other=0.0).to(tl.float32)
    # rows without exclusive blocks: ignore the exclusive branch completely
    has = flag > 0
    le = tl.where(has, le, -float("inf"))
    m = tl.maximum(ls, le)
    z = tl.math.exp(ls - m) + tl.math.exp(le - m)
    L = m + tl.math.log(z)
    ws = tl.math.exp(ls - L)
    we = tl.where(has, tl.math.exp(le - L), 0.0)
    cols = tl.arange(0, D)
    ptrs = rows[:, None] * D + cols[None, :]
    om = row_mask[:, None]
    os_ = tl.load(O_S + ptrs, mask=om, other=0.0).to(tl.float32)
    oe_ = tl.load(O_E + ptrs, mask=om, other=0.0).to(tl.float32)
    out = os_ * ws[:, None] + oe_ * we[:, None]
    tl.store(OUT + ptrs, out.to(OUT.type.element_ty), mask=om)


def pair_combine(o_s, o_e, lse_s, lse_e, empty, block_size=64, block_r=128):
    BH = o_s.shape[0] * o_s.shape[1]
    S, D = o_s.shape[2], o_s.shape[3]
    qb = empty.shape[2]
    out = torch.empty_like(o_s)
    ls = lse_s.reshape(BH * S).contiguous()
    le = lse_e.reshape(BH * S).contiguous()
    flag = (~empty).reshape(BH * qb).to(torch.int8)
    grid = (triton.cdiv(BH * S, block_r),)
    _pair_combine_kernel[grid](
        o_s, o_e, ls, le, flag, out,
        H=BH, S=S, QB=qb, BLOCK_X=block_size, D=D, BLOCK_R=block_r,
    )
    return out


def paired_block_sparse_attention(
    query, key, value, mask, block_size, softmax_scale, return_parts=False
):
    """query/key/value BNSD [B,H,S,D] bf16; mask int8 [B,H,QB,KB]."""
    if block_size not in (64, 128):
        out, _ = _call_bsa(query, key, value, mask, block_size, block_size, softmax_scale, 0)
        return out
    if os.environ.get("FASTH3_BSA_MXFP8", "0") == "1":
        # Attach scales to the quantized tensors without changing the public
        # call signature used by the existing pair-split implementation.
        (query, query_scale), (key, key_scale), (value, value_scale) = _quantize_mxfp8_bsa(
            query, key, value
        )
        mxfp8_scales = (query_scale, key_scale, value_scale)
    else:
        mxfp8_scales = None
    # The Python slice/subtract/amax path materializes several full mask
    # tensors.  The fused path computes shared/exclusive masks in one Triton
    # launch and preserves the exact logical 64-block routing.
    use_fused_masks = os.environ.get("FASTH3_BSA_FUSED_MASKS", "0") == "1"
    if use_fused_masks:
        from vllm.logger import init_logger
        init_logger(__name__).info_once(
            'H3 BSA pair-split fused masks active: logical=%d shared=%dx%d exclusive=%dx%d',
            block_size, block_size * 2, block_size, block_size, block_size
        )
        shared, excl, empty = build_pair_masks_triton(mask)
    else:
        shared, excl, empty = build_pair_masks(mask)
    if os.environ.get("FASTH3_BSA_PAIR_PARALLEL", "0") != "1":
        o_s, lse_s = _call_bsa(query, key, value, shared, block_size * 2, block_size, softmax_scale, 1, mxfp8_scales)
        o_e, lse_e = _call_bsa(query, key, value, excl, block_size, block_size, softmax_scale, 1, mxfp8_scales)
    else:
        # The two branches read immutable Q/K/V and have disjoint masks. Queue
        # them independently, then join only before the numerically exact LSE
        # merge. This preserves logical block=64 routing semantics.
        shared_stream = torch.npu.Stream(device=query.device)
        exclusive_stream = torch.npu.Stream(device=query.device)
        with torch.npu.stream(shared_stream):
            o_s, lse_s = _call_bsa(query, key, value, shared, block_size * 2, block_size, softmax_scale, 1, mxfp8_scales)
            shared_done = torch.npu.Event()
            shared_done.record(shared_stream)
        with torch.npu.stream(exclusive_stream):
            o_e, lse_e = _call_bsa(query, key, value, excl, block_size, block_size, softmax_scale, 1, mxfp8_scales)
            exclusive_done = torch.npu.Event()
            exclusive_done.record(exclusive_stream)
        current = torch.npu.current_stream(query.device)
        current.wait_event(shared_done)
        current.wait_event(exclusive_done)
    if return_parts:
        return o_s, lse_s, o_e, lse_e, empty
    return pair_combine(o_s, o_e, lse_s, lse_e, empty, block_size=block_size)
