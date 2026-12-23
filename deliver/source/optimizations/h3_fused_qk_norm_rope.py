"""Fused Q/K RMSNorm + half-split RoPE (rotary 96 / head 128) for Ascend NPU.

Matches the Ascend reference path semantics: RMSNorm normalized values are
rounded to BF16 before the FP32 rotary multiplication, and the packed
``rope_table`` stores ``[cos(theta) (48), sin(theta) (48)]`` in BF16.

One Triton program handles ``BLOCK_T`` tokens and loops over all heads,
reusing the loaded cos/sin table and norm weights across heads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope_one_kernel(
    X, W, RT, O,
    T, H,
    xs_t, xs_h, xs_d,
    rs_t,
    os_t, os_h, os_d,
    EPS: tl.constexpr,
    D: tl.constexpr,
    ROT_HALF: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HEADS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    lo = tl.arange(0, 64)
    lo_mask = lo < ROT_HALF
    hi = ROT_HALF + lo
    hi_mask = lo < ROT_HALF
    p = 96 + tl.arange(0, 32)

    w_lo = tl.load(W + lo, mask=lo_mask, other=0.0).to(tl.float32)
    w_hi = tl.load(W + hi, mask=hi_mask, other=0.0).to(tl.float32)
    w_p = tl.load(W + p).to(tl.float32)

    cos = tl.load(
        RT + offs_t[:, None] * rs_t + lo[None, :],
        mask=t_mask[:, None] & lo_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        RT + offs_t[:, None] * rs_t + ROT_HALF + lo[None, :],
        mask=t_mask[:, None] & lo_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    cos3 = cos[:, None, :]
    sin3 = sin[:, None, :]

    for h0 in range(0, H, HEADS):
        offs_h = h0 + tl.arange(0, HEADS)
        h_mask = offs_h < H
        bh_mask = t_mask[:, None, None] & h_mask[None, :, None]
        base = offs_t[:, None, None] * xs_t + offs_h[None, :, None] * xs_h
        m_lo = bh_mask & lo_mask[None, None, :]
        m_hi = bh_mask & hi_mask[None, None, :]
        m_p = bh_mask & (p >= 0)[None, None, :]
        xl = tl.load(X + base + lo[None, None, :] * xs_d, mask=m_lo, other=0.0).to(tl.float32)
        xh = tl.load(X + base + hi[None, None, :] * xs_d, mask=m_hi, other=0.0).to(tl.float32)
        xp = tl.load(X + base + p[None, None, :] * xs_d, mask=m_p, other=0.0).to(tl.float32)
        ss = tl.sum(xl * xl, axis=2) + tl.sum(xh * xh, axis=2) + tl.sum(xp * xp, axis=2)
        inv = tl.rsqrt(ss / D + EPS)
        nl = (xl * inv[:, :, None] * w_lo[None, None, :]).to(tl.bfloat16).to(tl.float32)
        nh = (xh * inv[:, :, None] * w_hi[None, None, :]).to(tl.bfloat16).to(tl.float32)
        np_ = (xp * inv[:, :, None] * w_p[None, None, :]).to(tl.bfloat16)
        yl = nl * cos3 - nh * sin3
        yh = nh * cos3 + nl * sin3
        ob = offs_t[:, None, None] * os_t + offs_h[None, :, None] * os_h
        tl.store(O + ob + lo[None, None, :] * os_d, yl.to(tl.bfloat16), mask=m_lo)
        tl.store(O + ob + hi[None, None, :] * os_d, yh.to(tl.bfloat16), mask=m_hi)
        tl.store(O + ob + p[None, None, :] * os_d, np_, mask=m_p)


def _norm_rope_one(x, w, rope_table, eps, block_t, heads):
    T, H, D = x.shape
    out = torch.empty((T, H, D), device=x.device, dtype=x.dtype)
    if T == 0:
        return out
    grid = (triton.cdiv(T, block_t),)
    _qk_norm_rope_one_kernel[grid](
        x, w, rope_table, out,
        T, H,
        x.stride(0), x.stride(1), x.stride(2),
        rope_table.stride(0),
        out.stride(0), out.stride(1), out.stride(2),
        EPS=eps, D=128, ROT_HALF=48,
        BLOCK_T=block_t, HEADS=heads,
    )
    return out


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    block_t: int = 64,
    heads: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q/k: [T, H, 128] BF16 (possibly strided); rope_table: [T, 96] BF16."""
    return (
        _norm_rope_one(q, q_weight, rope_table, eps, block_t, heads),
        _norm_rope_one(k, k_weight, rope_table, eps, block_t, heads),
    )
