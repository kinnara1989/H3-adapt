"""Fused H3 tile layout ops (Ascend NPU, Triton).

``transpose_pad_pool`` consumes a token-block pre-arranged tensor
``[B, T, H, D]`` (produced by the cached static gather index_select) and in one
pass writes the BNSD ``[B, H, T, D]`` attention input with padded rows zeroed,
plus the optional fp32 per-block token sum used for VSA pooling.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _untile_only_kernel(
    O, U, Y, S, T, H,
    R: tl.constexpr, D: tl.constexpr,
):
    bh = tl.program_id(0)
    h = bh % H
    r = tl.program_id(1) * R + tl.arange(0, R)
    valid = r < S
    src = tl.load(U + r, mask=valid, other=0).to(tl.int32)
    d = tl.arange(0, D)
    op = (bh * T + src)[:, None] * D + d[None, :]
    dst = (r * H + h)[:, None] * D + d[None, :]
    x = tl.load(O + op, mask=valid[:, None], other=0.0)
    tl.store(Y + dst, x, mask=valid[:, None])


def untile_only(out_bnhd, untile, block_size=128, rows=64):
    b, h, t, d = out_bnhd.shape
    if b != 1 or d != 128:
        raise ValueError("untile_only requires B=1 and D=128")
    s = int(untile.numel())
    y = torch.empty((1, s, h, d), dtype=out_bnhd.dtype, device=out_bnhd.device)
    _untile_only_kernel[(h, triton.cdiv(s, rows))](
        out_bnhd, untile.contiguous(), y, s, t, h, R=rows, D=128
    )
    return y


@triton.jit
def _fused_layout_v5_kernel(
    X, INDEX, SIZES, OUT, POOL,
    T_OUT, H, NB,
    R: tl.constexpr, HC: tl.constexpr, D: tl.constexpr,
):
    blk = tl.program_id(0)
    hg = tl.program_id(1)
    sz = tl.load(SIZES + blk).to(tl.int32)
    h = hg * HC + tl.arange(0, HC)
    d = tl.arange(0, D)
    col_ok = (h < H)[None, :, None]
    acc = tl.zeros((HC, D), dtype=tl.float32)
    for i0 in range(0, 128, R):
        rows = i0 + tl.arange(0, R)
        valid = rows < sz
        t = blk * 128 + rows
        src = tl.load(INDEX + t, mask=valid, other=0).to(tl.int64)
        op = src[:, None, None] * (H * D) + h[None, :, None] * D + d[None, None, :]
        load_mask = valid[:, None, None] & col_ok
        x = tl.load(X + op, mask=load_mask, other=0.0)
        out_op = (h[None, :, None] * T_OUT + t[:, None, None]) * D + d[None, None, :]
        store_mask = (rows < 128)[:, None, None] & col_ok
        tl.store(OUT + out_op, x, mask=store_mask)
        acc += tl.sum(x.to(tl.float32), axis=0)
    pmask = (h < H)[:, None] & (blk < NB)
    tl.store(POOL + (h * NB + blk)[:, None] * D + d[None, :], acc, mask=pmask)


def gather_transpose_pad_pool_v5(
    x, full_index, block_sizes, num_logical_blocks, block_size=128, rows=32, head_tile=4,
):
    if x.ndim != 4 or x.shape[0] != 1 or x.shape[3] != 128 or block_size != 128:
        raise ValueError("invalid v5 fused layout input")
    _, s_in, h, d = x.shape
    kb = int(block_sizes.numel())
    t_out = kb * block_size
    out = torch.empty((1, h, t_out, d), device=x.device, dtype=x.dtype)
    pool = torch.empty((1, h, num_logical_blocks, d), device=x.device, dtype=torch.float32)
    _fused_layout_v5_kernel[(kb, triton.cdiv(h, head_tile))](
        x[0], full_index, block_sizes.contiguous(), out[0], pool[0],
        t_out, h, num_logical_blocks, R=rows, HC=head_tile, D=128,
    )
    return out, pool


@triton.jit
def _pair_combine_gate_untile_kernel(
    O_S, O_E, LSE_S, LSE_E, FLAG, GATE, COMP, UNTILE, Y,
    T, NB, S, H, QB,
    D: tl.constexpr, BT: tl.constexpr, R: tl.constexpr,
):
    bh = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    valid = r < S
    src = tl.load(UNTILE + r, mask=valid, other=0).to(tl.int32)
    li = bh * T + src
    ls = tl.load(LSE_S + li, mask=valid, other=0.0).to(tl.float32)
    le = tl.load(LSE_E + li, mask=valid, other=0.0).to(tl.float32)
    blk = src // BT
    flag = tl.load(FLAG + bh * QB + blk, mask=valid, other=0).to(tl.int32)
    has = flag > 0
    le = tl.where(has, le, -float("inf"))
    m = tl.maximum(ls, le)
    z = tl.exp(ls - m) + tl.exp(le - m)
    L = m + tl.log(z)
    ws = tl.exp(ls - L)
    we = tl.where(has, tl.exp(le - L), 0.0)
    cols = tl.arange(0, D)
    op = (bh * T + src)[:, None] * D + cols[None, :]
    om = valid[:, None]
    os_ = tl.load(O_S + op, mask=om, other=0.0).to(tl.float32)
    oe_ = tl.load(O_E + op, mask=om, other=0.0).to(tl.float32)
    o = (os_ * ws[:, None] + oe_ * we[:, None]).to(tl.bfloat16).to(tl.float32)
    cp = (bh * NB + blk)[:, None] * D + cols[None, :]
    c = tl.load(COMP + cp, mask=om, other=0.0).to(tl.bfloat16).to(tl.float32)
    h = bh % H
    b = bh // H
    dst = ((b * S + r)[:, None] * H + h) * D + cols[None, :]
    g = tl.load(GATE + dst, mask=om, other=0.0).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + dst, (o + prod).to(tl.bfloat16), mask=om)


def pair_combine_gate_untile(
    o_s, o_e, lse_s, lse_e, empty, gate, comp, untile, block_size=64, rows=32,
):
    """Fuse pair LSE combine with gate residual and inverse tile gather."""
    b, h, t, d = o_s.shape
    s = untile.numel()
    qb = empty.shape[2]
    nb = comp.shape[2]
    if (
        d != 128
        or block_size not in (64, 128)
        or nb * block_size > t
        or gate.shape != (b, s, h, d)
        or comp.shape != (b, h, nb, d)
        or o_s.dtype != torch.bfloat16
        or o_e.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or max(o_s.numel(), o_e.numel(), gate.numel()) >= 2**31
    ):
        raise ValueError("invalid pair_combine_gate_untile layout")
    # Match the rounding/order of pair_combine followed by gate_untile.
    os_c = o_s.contiguous()
    oe_c = o_e.contiguous()
    ls_c = lse_s.reshape(b * h * t).contiguous()
    le_c = lse_e.reshape(b * h * t).contiguous()
    flag = (~empty).reshape(b * h * qb).to(torch.int8).contiguous()
    gate_c = gate.contiguous()
    comp_c = comp.contiguous()
    unt_c = untile.contiguous()
    y = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    _pair_combine_gate_untile_kernel[(b * h, triton.cdiv(s, rows))](
        os_c, oe_c, ls_c, le_c, flag, gate_c, comp_c, unt_c, y,
        t, nb, s, h, qb, D=d, BT=block_size, R=rows,
    )
    return y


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


@triton.jit
def _gate_untile_kernel2(
    O, G, C, U, Y, S, T, H, NB,
    BT: tl.constexpr, R: tl.constexpr, BLOCK_W: tl.constexpr, D: tl.constexpr,
):
    pid_b = tl.program_id(1)
    r = tl.program_id(0) * R + tl.arange(0, R)
    valid_r = r < S
    src = tl.load(U + r, mask=valid_r, other=0).to(tl.int32)
    cols = tl.arange(0, BLOCK_W)
    h = cols // D
    d = cols - h * D
    valid = valid_r[:, None] & (cols < H * D)[None, :]
    gy = (pid_b * S + r[:, None]) * (H * D) + cols[None, :]
    op = ((pid_b * H + h[None, :]) * T + src[:, None]) * D + d[None, :]
    cp = ((pid_b * H + h[None, :]) * NB + (src[:, None] // BT)) * D + d[None, :]
    o = tl.load(O + op, mask=valid, other=0.0).to(tl.float32)
    c = tl.load(C + cp, mask=valid, other=0.0).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + gy, mask=valid, other=0.0).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + gy, o + prod, mask=valid)


@triton.jit
def _gate_untile_kernel3(
    O, G, C, U, Y, S, T, H, NB,
    BT: tl.constexpr, R: tl.constexpr, HW: tl.constexpr,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    valid_r = r < S
    src = tl.load(U + r, mask=valid_r, other=0).to(tl.int32)
    blk = src // BT
    cols = tl.arange(0, HW)
    h = cols // 128
    d = cols - h * 128
    col_ok = cols < H * 128
    mask = valid_r[:, None] & col_ok[None, :]
    op = ((h[None, :] * T + src[:, None]) * 128) + d[None, :]
    o = tl.load(O + op, mask=mask, other=0.0).to(tl.float32)
    cp = ((h[None, :] * NB + blk[:, None]) * 128) + d[None, :]
    c = tl.load(C + cp, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
    gp = (r[:, None] * (H * 128)) + cols[None, :]
    g = tl.load(G + gp, mask=mask, other=0.0).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + gp, o + prod, mask=mask)


def gate_untile(out, gate, comp, untile, block_size, rows=64):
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
    if os.environ.get('FASTH3_GATE_UNTILE_V3', '0') == '1':
        hw = triton.next_power_of_2(h * 128)
        r = int(os.environ.get('FASTH3_GATE_UNTILE_V3_ROWS', '8'))
        _gate_untile_kernel3[(triton.cdiv(s, r),)](
            out.contiguous(), gate.contiguous(), comp.contiguous(), untile.contiguous(),
            y, s, t, h, nb, BT=block_size, R=r, HW=hw)
        return y
    if os.environ.get('FASTH3_GATE_UNTILE_V2', '0') == '1':
        block_w = triton.next_power_of_2(h * d)
        r = max(1, 4096 // block_w)
        _gate_untile_kernel2[(triton.cdiv(s, r), b)](
            out.contiguous(), gate.contiguous(), comp.contiguous(), untile.contiguous(),
            y, s, t, h, nb, BT=block_size, R=r, BLOCK_W=block_w, D=128)
        return y
    _gate_untile_kernel[(b * h, triton.cdiv(s, rows))](
        out.contiguous(), gate.contiguous(), comp.contiguous(), untile.contiguous(),
        y, s, t, h, nb, BT=block_size, R=rows)
    return y


@triton.jit
def _gather_transpose_pool_block_kernel(
    X, INDEX, SIZES, OUT, POOL,
    T_OUT, NB,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, R: tl.constexpr, BLOCK_W: tl.constexpr,
):
    blk = tl.program_id(0)
    sz = tl.load(SIZES + blk)
    cols = tl.arange(0, BLOCK_W)
    h = cols // D
    d = cols - h * D
    col_ok = cols < H * D
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for i0 in range(0, BT, R):
        rows = i0 + tl.arange(0, R)
        valid = rows < sz
        t = blk * BT + rows
        src = tl.load(INDEX + t, mask=valid, other=0).to(tl.int32)
        mask = valid[:, None] & col_ok[None, :]
        x = tl.load(X + src[:, None] * (H * D) + cols[None, :], mask=mask, other=0.0)
        op = h[None, :] * (T_OUT * D) + t[:, None] * D + d[None, :]
        tl.store(OUT + op, x, mask=mask)
        acc += tl.sum(x.to(tl.float32), axis=0)
    pmask = col_ok & (blk < NB)
    tl.store(POOL + h * (NB * D) + blk * D + d, acc, mask=pmask)


def gather_transpose_pad_pool_block(
    x: torch.Tensor,
    full_index: torch.Tensor,
    block_sizes: torch.Tensor,
    num_logical_blocks: int,
    block_size: int = 128,
    do_pool: bool = True,
    out_blocks: int | None = None,
    rows: int = 4,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Block-loop fused gather + transpose + pad + pool for B=1."""
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected [1,S,H,D] tensor, got {tuple(x.shape)}")
    _, s_in, h, d = x.shape
    if d != 128 or block_size not in (64, 128):
        raise ValueError(f"invalid fused gather layout D={d} block={block_size}")
    kb = int(block_sizes.numel())
    t_out = (kb if out_blocks is None else int(out_blocks)) * block_size
    if full_index.numel() != t_out:
        raise ValueError("full_index length mismatch")
    if not full_index.is_contiguous():
        full_index = full_index.contiguous()
    block_w = triton.next_power_of_2(h * d)
    out = torch.empty((1, h, t_out, d), device=x.device, dtype=x.dtype)
    if do_pool:
        pool = torch.empty((1, h, num_logical_blocks, d), device=x.device, dtype=torch.float32)
    else:
        pool = out
    _gather_transpose_pool_block_kernel[(kb,)](
        x[0], full_index, block_sizes.contiguous(), out[0], pool[0],
        t_out, num_logical_blocks,
        H=h, D=d, BT=block_size, R=max(1, min(rows, block_size)), BLOCK_W=block_w,
    )
    return out, (pool if do_pool else None)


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
def _gather_transpose_pad_pool_kernel(
    X, INDEX, SIZES, OUT, POOL,
    S_IN, T_OUT, H, NB,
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
    src_t = tl.load(INDEX + offs_t, mask=valid, other=0).to(tl.int64)
    cols = tl.arange(0, D)
    in_ptrs = X + ((b * S_IN + src_t)[:, None] * H + h) * D + cols[None, :]
    x = tl.load(in_ptrs, mask=valid[:, None], other=0.0)
    out_ptrs = OUT + ((b * H + h) * T_OUT + offs_t)[:, None] * D + cols[None, :]
    tl.store(out_ptrs, x)
    if DO_POOL:
        xf = x.to(tl.float32)
        s = tl.sum(xf, axis=0)
        pool_ptrs = POOL + (bh * NB + blk) * D + cols
        tl.store(pool_ptrs, s, mask=(cols >= 0) & (blk < NB))


def gather_transpose_pad_pool(
    x: torch.Tensor,
    full_index: torch.Tensor,
    block_sizes: torch.Tensor,
    num_logical_blocks: int,
    block_size: int = 64,
    do_pool: bool = True,
    out_blocks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused gather + transpose + pad + pool from the original [B,S,H,D] tensor.

    Equivalent to ``transpose_pad_pool(x.index_select(1, full_index), ...)``
    but avoids materializing the padded gather intermediate.
    """
    if x.ndim != 4:
        raise ValueError(f"expected 4D [B,S,H,D], got {tuple(x.shape)}")
    B, S_in, H, D = x.shape
    if D != 128:
        raise ValueError(f"fused gather layout requires head_dim=128, got {D}")
    if block_size not in (64, 128):
        raise ValueError(f"fused gather layout requires block_size=64/128, got {block_size}")
    kb = int(block_sizes.numel())
    if full_index.numel() != kb * block_size:
        raise ValueError(f"full_index length {full_index.numel()} != block_sizes*block_size ({kb * block_size})")
    if full_index.dtype != torch.int64:
        full_index = full_index.to(torch.int64)
    if not full_index.is_contiguous():
        full_index = full_index.contiguous()
    n_out_blocks = kb if out_blocks is None else int(out_blocks)
    T_out = n_out_blocks * block_size
    out = torch.empty((B, H, T_out, D), device=x.device, dtype=x.dtype)
    if do_pool:
        pool = torch.empty((B, H, num_logical_blocks, D), device=x.device, dtype=torch.float32)
    else:
        pool = out
    _gather_transpose_pad_pool_kernel[(B * H, n_out_blocks)](
        x,
        full_index,
        block_sizes.contiguous(),
        out,
        pool,
        S_in,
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


@triton.jit
def _gather_transpose_pad_pool3_kernel(
    X0, X1, X2, INDEX, SIZES, O0, O1, O2, P0, P1, P2,
    STRIDE_B, STRIDE_S, T_OUT, H, NB,
    D: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    b = bh // H
    h = bh % H
    sz = tl.load(SIZES + blk)
    rows = tl.arange(0, BLOCK_T)
    valid = rows < sz
    offs_t = blk * BLOCK_T + rows
    src_t = tl.load(INDEX + offs_t, mask=valid, other=0).to(tl.int64)
    row_base = (b * STRIDE_B + src_t * STRIDE_S)[:, None] + h * D
    out_base = ((b * H + h) * T_OUT + offs_t)[:, None] * D
    for d0 in range(0, D, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        ip = row_base + cols[None, :]
        op = out_base + cols[None, :]
        pm = (blk < NB)
        x0 = tl.load(X0 + ip, mask=valid[:, None], other=0.)
        tl.store(O0 + op, x0)
        tl.store(P0 + (bh * NB + blk) * D + cols, tl.sum(x0.to(tl.float32), axis=0), mask=pm)
        x1 = tl.load(X1 + ip, mask=valid[:, None], other=0.)
        tl.store(O1 + op, x1)
        tl.store(P1 + (bh * NB + blk) * D + cols, tl.sum(x1.to(tl.float32), axis=0), mask=pm)
        x2 = tl.load(X2 + ip, mask=valid[:, None], other=0.)
        tl.store(O2 + op, x2)
        tl.store(P2 + (bh * NB + blk) * D + cols, tl.sum(x2.to(tl.float32), axis=0), mask=pm)

def gather_transpose_pad_pool3(x0, x1, x2, full_index, block_sizes, num_logical_blocks, block_size=128):
    """Bitwise-exact fused gather + transpose + pad + pool for Q/K/V."""
    if (
        x0.ndim != 4 or any(x.shape != x0.shape or x.dtype != x0.dtype or x.device != x0.device for x in (x1, x2))
        or x0.dtype != torch.bfloat16 or x0.shape[-1] != 128 or block_size not in (64, 128)
        or x0.stride(-1) != 1 or x0.stride(2) != 128
    ):
        raise ValueError('invalid fused Q/K/V gather layout')
    B, S_in, H, D = x0.shape
    kb = int(block_sizes.numel())
    T_out = kb * block_size
    if full_index.numel() != T_out or not 0 < num_logical_blocks <= kb:
        raise ValueError('invalid fused Q/K/V gather index')
    if not full_index.is_contiguous():
        full_index = full_index.contiguous()
    if full_index.dtype != torch.int64:
        full_index = full_index.to(torch.int64)
    outs = [torch.empty((B, H, T_out, D), device=x0.device, dtype=x0.dtype) for _ in range(3)]
    pools = [torch.empty((B, H, num_logical_blocks, D), device=x0.device, dtype=torch.float32) for _ in range(3)]
    _gather_transpose_pad_pool3_kernel[(B * H, kb)](
        x0, x1, x2, full_index, block_sizes.contiguous(), *outs, *pools,
        int(x0.stride(0)), int(x0.stride(1)), T_out, H, num_logical_blocks,
        D=128, BLOCK_T=block_size, BLOCK_D=64,
    )
    return (*outs, *pools)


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
