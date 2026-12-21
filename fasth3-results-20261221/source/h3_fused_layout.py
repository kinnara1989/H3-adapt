"""Fused H3 tile layout ops (Ascend NPU, Triton).

``transpose_pad_pool`` consumes a token-block pre-arranged tensor
``[B, T, H, D]`` (produced by the cached static gather index_select) and in one
pass writes the BNSD ``[B, H, T, D]`` attention input with padded rows zeroed,
plus the optional fp32 per-block token sum used for VSA pooling.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_untile_kernel(O, G, C, U, Y, S, T, H, NB, BT: tl.constexpr, R: tl.constexpr):
    bh = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    valid = r < S
    src = tl.load(U + r, mask=valid, other=0).to(tl.int32)
    d = tl.arange(0, 128)
    dst = (((bh // H) * S + r) * H + bh % H)[:, None] * 128 + d[None, :]
    op = (bh * T + src)[:, None] * 128 + d[None, :]
    cp = (bh * NB + src // BT)[:, None] * 128 + d[None, :]
    o = tl.load(O + op).to(tl.float32)
    c = tl.load(C + cp).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + dst, mask=valid[:, None], other=0.).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + dst, o + prod, mask=valid[:, None])


def gate_untile(out, gate, comp, untile, block_size, rows=32):
    """Read BSA and block context at inverse tile indices; write original BSHD."""
    b, h, t, d = out.shape
    s = untile.numel()
    nb = comp.shape[2]
    if (d != 128 or block_size not in (64, 128) or nb * block_size > t
            or gate.shape != (b, s, h, d) or comp.shape != (b, h, nb, d)
            or out.dtype != torch.bfloat16 or gate.dtype != out.dtype
            or max(out.numel(), comp.numel(), gate.numel()) >= 2**31):
        raise ValueError('invalid gate_untile layout')
    y = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    _gate_untile_kernel[(b * h, triton.cdiv(s, rows))](
        out.contiguous(), gate.contiguous(), comp.contiguous(), untile.contiguous(),
        y, s, t, h, nb, BT=block_size, R=rows)
    return y


@triton.jit
def _transpose_pad_pool_kernel(
    X, SIZES, OUT, POOL,
    T_IN, T_OUT, H, NB,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    DO_POOL: tl.constexpr,
):
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    b = bh // H
    h = bh % H
    sz = tl.load(SIZES + blk)
    offs_local = tl.arange(0, BLOCK_T)
    offs_t = blk * BLOCK_T + offs_local
    valid = offs_local < sz
    cols = tl.arange(0, D)
    in_ptrs = X + ((b * T_IN + offs_t)[:, None] * H + h) * D + cols[None, :]
    x = tl.load(in_ptrs, mask=valid[:, None], other=0.0)
    out_ptrs = OUT + ((b * H + h) * T_OUT + offs_t)[:, None] * D + cols[None, :]
    tl.store(out_ptrs, x)
    if DO_POOL:
        xf = x.to(tl.float32)
        s = tl.sum(xf, axis=0)
        pool_ptrs = POOL + (bh * NB + blk) * D + cols
        tl.store(pool_ptrs, s, mask=(cols >= 0) & (blk < NB))


def transpose_pad_pool(
    x_tiled: torch.Tensor,
    block_sizes: torch.Tensor,
    num_logical_blocks: int,
    block_size: int = 64,
    do_pool: bool = True,
    out_blocks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """x_tiled: [B,T,H,D] contiguous (rows already in tiled block order).

    block_sizes: int32 [kernel_blocks] with valid rows per block (0 for the
    static pair-pad block). Returns (out [B,H,T_OUT,D], pool_sum
    [B,H,num_logical_blocks,D] fp32 or None). ``out_blocks`` defaults to
    ``kernel_blocks``; pass ``num_logical_blocks`` for gate output.
    """
    if x_tiled.ndim != 4:
        raise ValueError(f"expected 4D [B,T,H,D], got {tuple(x_tiled.shape)}")
    if not x_tiled.is_contiguous():
        x_tiled = x_tiled.contiguous()
    B, T_in, H, D = x_tiled.shape
    if D != 128:
        raise ValueError(f"fused layout kernel requires head_dim=128, got {D}")
    if block_size not in (64, 128):
        raise ValueError(f"fused layout kernel requires block_size=64/128, got {block_size}")
    kb = int(block_sizes.numel())
    if T_in != kb * block_size:
        raise ValueError(f"x_tiled length {T_in} != block_sizes*{block_size} ({kb * block_size})")
    n_out_blocks = kb if out_blocks is None else int(out_blocks)
    T_out = n_out_blocks * block_size
    out = torch.empty((B, H, T_out, D), device=x_tiled.device, dtype=x_tiled.dtype)
    if do_pool:
        pool = torch.empty((B, H, num_logical_blocks, D), device=x_tiled.device, dtype=torch.float32)
    else:
        pool = out
    _transpose_pad_pool_kernel[(B * H, n_out_blocks)](
        x_tiled,
        block_sizes.contiguous(),
        out,
        pool,
        T_in,
        T_out,
        H,
        num_logical_blocks,
        D=D,
        BLOCK_T=block_size,
        DO_POOL=do_pool,
    )
    return out, (pool if do_pool else None)


@triton.jit
def _transpose_pad_pool3_kernel(X0, X1, X2, SIZES, O0, O1, O2, P0, P1, P2,
                                T_IN, T_OUT, H, NB,
                                D: tl.constexpr, BLOCK_T: tl.constexpr):
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    b = bh // H
    h = bh % H
    sz = tl.load(SIZES + blk)
    rows = tl.arange(0, BLOCK_T)
    valid = rows < sz
    cols = tl.arange(0, D)
    ip = ((b * T_IN + blk * BLOCK_T + rows)[:, None] * H + h) * D + cols[None, :]
    op = ((b * H + h) * T_OUT + blk * BLOCK_T + rows)[:, None] * D + cols[None, :]
    x0 = tl.load(X0 + ip, mask=valid[:, None], other=0.)
    x1 = tl.load(X1 + ip, mask=valid[:, None], other=0.)
    x2 = tl.load(X2 + ip, mask=valid[:, None], other=0.)
    # Store the zero-filled invalid tail as well: the BSA kernel reads the
    # padded block and must never observe uninitialized memory.
    tl.store(O0 + op, x0)
    tl.store(O1 + op, x1)
    tl.store(O2 + op, x2)
    pm = (cols < D) & (blk < NB)
    tl.store(P0 + (bh * NB + blk) * D + cols, tl.sum(x0.to(tl.float32), axis=0), mask=pm)
    tl.store(P1 + (bh * NB + blk) * D + cols, tl.sum(x1.to(tl.float32), axis=0), mask=pm)
    tl.store(P2 + (bh * NB + blk) * D + cols, tl.sum(x2.to(tl.float32), axis=0), mask=pm)


def transpose_pad_pool3(x0, x1, x2, block_sizes, num_logical_blocks, block_size=128):
    """Fused Q/K/V version of transpose_pad_pool; all three outputs are BF16."""
    if any(x.shape != x0.shape or not x.is_contiguous() or x.device != x0.device
           or x.dtype != torch.bfloat16 for x in (x0, x1, x2)):
        raise ValueError('Q/K/V must have identical contiguous [B,T,H,D] layout')
    B, T_IN, H, D = x0.shape
    kb = int(block_sizes.numel())
    if (D != 128 or block_size not in (64, 128) or T_IN != kb * block_size
            or not 0 < num_logical_blocks <= kb or block_sizes.device != x0.device
            or x0.numel() >= 2**31):
        raise ValueError('invalid fused QKV layout')
    outs = [torch.empty((B, H, T_IN, D), device=x0.device, dtype=x0.dtype) for _ in range(3)]
    pools = [torch.empty((B, H, num_logical_blocks, D), device=x0.device, dtype=torch.float32) for _ in range(3)]
    _transpose_pad_pool3_kernel[(B * H, kb)](
        x0, x1, x2, block_sizes.contiguous(), *outs, *pools,
        T_IN, T_IN, H, num_logical_blocks, D=D, BLOCK_T=block_size)
    return (*outs, *pools)

@triton.jit
def _gate_residual_kernel(
    OUT, GATE, COMP,
    NB, OUT_HSTRIDE, GATE_HSTRIDE,
    D: tl.constexpr, BT: tl.constexpr,
):
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    cols = tl.arange(0, D)
    rows = tl.arange(0, BT)
    comp = tl.load(COMP + (bh * NB + blk) * D + cols).to(tl.bfloat16).to(tl.float32)
    op = OUT + bh * OUT_HSTRIDE + blk * BT * D + rows[:, None] * D + cols[None, :]
    gp = GATE + bh * GATE_HSTRIDE + blk * BT * D + rows[:, None] * D + cols[None, :]
    o = tl.load(op).to(tl.float32)
    g = tl.load(gp).to(tl.float32)
    prod = (g * comp[None, :]).to(tl.bfloat16).to(tl.float32)
    res = (o + prod).to(tl.bfloat16)
    tl.store(op, res)


def gate_residual_add_(
    out_bnhd: torch.Tensor,
    gate_bnhd: torch.Tensor,
    compressed: torch.Tensor,
    block_size: int = 64,
) -> None:
    """In-place ``out += gate * bf16(compressed)`` on BNSD tile layout."""
    B, H, T, D = out_bnhd.shape
    NB = int(compressed.shape[2])
    if D != 128 or block_size not in (64, 128):
        raise ValueError(f"gate residual kernel requires D=128/block_size=64/128, got {D}/{block_size}")
    if gate_bnhd.shape != (B, H, NB * block_size, D):
        raise ValueError(f"gate shape {tuple(gate_bnhd.shape)} does not match {B, H, NB * block_size, D}")
    if T < NB * block_size:
        raise ValueError(f"out length {T} < {NB * block_size}")
    if not compressed.is_contiguous():
        compressed = compressed.contiguous()
    if not gate_bnhd.is_contiguous():
        gate_bnhd = gate_bnhd.contiguous()
    if not out_bnhd.is_contiguous():
        raise ValueError("out_bnhd must be contiguous for in-place gate residual")
    _gate_residual_kernel[(B * H, NB)](
        out_bnhd,
        gate_bnhd,
        compressed,
        NB,
        out_bnhd.stride(1),
        gate_bnhd.stride(1),
        D=D,
        BT=block_size,
    )
