"""Head-chunked Ulysses A2A + H3 VSA overlap (Ascend NPU experiment).

This is an opt-in scheduling experiment inspired by the opt3 pipeline:
split the local Ulysses heads into chunks, run chunk i+1's Q/K/V (and gate)
AllToAll on a dedicated comm stream while chunk i executes VSA/BSA on the
compute stream, and run reverse AllToAll for chunk i while chunk i+1 computes.

The numerical attention computation is unchanged: each head still sees the
same sequence, mask, BSA provider and gate residual.  Only the collective
scheduling and head-chunk granularity change.
"""

from __future__ import annotations

from dataclasses import replace
import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from vllm.logger import init_logger

logger = init_logger(__name__)

_COMM_STREAMS: dict[str, object] = {}
_SKIPPED_REASONS: set[str] = set()
_ACTIVE_LOGGED = False
_PREPARED_SEND_POOL: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_REVERSE_RECV_POOL: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _log_skip(reason: str) -> None:
    if reason not in _SKIPPED_REASONS:
        _SKIPPED_REASONS.add(reason)
        logger.warning("FastH3 head-chunk overlap skipped: %s", reason)


def _get_comm_stream(device: torch.device):
    key = str(device)
    stream = _COMM_STREAMS.get(key)
    if stream is None:
        priority = int(os.environ.get("FASTH3_HEAD_CHUNK_STREAM_PRIORITY", "0"))
        stream = torch.npu.Stream(device=device, priority=priority)
        _COMM_STREAMS[key] = stream
    return stream


def _safe_record_stream(tensor: torch.Tensor, stream) -> None:
    try:
        tensor.record_stream(stream)
    except Exception:
        pass


def _get_reverse_recv_buffer(device, shape, dtype, comm, slot):
    key = (str(device), tuple(int(v) for v in shape), str(dtype))
    buffers = _REVERSE_RECV_POOL.get(key)
    if buffers is None:
        if len(_REVERSE_RECV_POOL) >= 8:
            _REVERSE_RECV_POOL.clear()
        with torch.npu.stream(comm):
            buffers = tuple(torch.empty(shape, device=device, dtype=dtype) for _ in range(2))
        _REVERSE_RECV_POOL[key] = buffers
    return buffers[slot]


def _get_prepared_send_buffers(device, shape, dtype, comm, slot=0):
    key = (str(device), tuple(int(v) for v in shape), str(dtype), int(slot))
    buffers = _PREPARED_SEND_POOL.get(key)
    if buffers is None:
        if len(_PREPARED_SEND_POOL) >= 16:
            _PREPARED_SEND_POOL.clear()
        with torch.npu.stream(comm):
            buffers = tuple(
                torch.empty(shape, device=device, dtype=dtype) for _ in range(3)
            )
        _PREPARED_SEND_POOL[key] = buffers
    return buffers


def _prepare_fwd_chunk(x4: torch.Tensor, head_start: int, head_end: int):
    """Materialize the contiguous A2A send buffer for one head chunk."""
    world = x4.shape[2]
    s_local = x4.shape[1]
    bsz = x4.shape[0]
    chunk = x4[:, :, :, head_start:head_end, :]
    h_chunk = chunk.shape[3]
    dim = chunk.shape[4]
    send = chunk.permute(2, 1, 0, 3, 4).contiguous()  # [world,S,B,h,D]
    send_flat = send.reshape(world * s_local, bsz, h_chunk, dim)
    return send, send_flat, h_chunk, dim


def _launch_fwd_chunk(send, send_flat, h_chunk, dim, group, wait_event=None):
    if wait_event is not None:
        torch.npu.current_stream().wait_event(wait_event)
    recv = torch.empty_like(send_flat)
    dist.all_to_all_single(recv, send_flat, group=group)
    out = recv.permute(1, 0, 2, 3)  # [B, S_global, h, D]
    if not out.is_contiguous():
        out = out.contiguous()
    return out, (send, send_flat, recv)


def _fwd_chunk_from_x4(x4: torch.Tensor, head_start: int, head_end: int, group):
    """[B,S_local,world,h_local,D] chunk -> A2A -> [B,S_global,h_chunk,D]."""
    send, send_flat, h_chunk, dim = _prepare_fwd_chunk(x4, head_start, head_end)
    return _launch_fwd_chunk(send, send_flat, h_chunk, dim, group)


def _rev_chunk_from_out(
    out: torch.Tensor, world: int, group, *, materialize: bool = True, recv_buffer: torch.Tensor | None = None
):
    """[B,S_global,h_chunk,D] -> reverse A2A -> [B,S_local,world,h_chunk,D]."""
    bsz, s_global, h_chunk, dim = out.shape
    s_local = s_global // world
    x_t = out.permute(1, 0, 2, 3)
    if not x_t.is_contiguous():
        x_t = x_t.contiguous()  # [S_global,B,h,D]
    if recv_buffer is None:
        recv = torch.empty_like(x_t)
    else:
        if tuple(recv_buffer.shape) != tuple(x_t.shape) or recv_buffer.dtype != x_t.dtype:
            raise ValueError("reverse A2A recv buffer shape/dtype mismatch")
        recv = recv_buffer
    dist.all_to_all_single(recv, x_t, group=group)
    if materialize:
        recv = recv.reshape(world, s_local, bsz, h_chunk, dim).permute(2, 1, 0, 3, 4).contiguous()
    return recv, (x_t, recv)


def _resolve_head_chunk_plan(world: int, h_total: int):
    if h_total % world != 0:
        return None, None, None, f"heads {h_total} not divisible by world {world}"
    h_local = h_total // world
    chunk_heads_env = os.environ.get("FASTH3_HEAD_CHUNK_SIZE", "auto").strip().lower()
    chunk_plan_env = os.environ.get("FASTH3_HEAD_CHUNK_PLAN", "").strip()
    if chunk_plan_env:
        try:
            plan = [int(part.strip()) for part in chunk_plan_env.split(",") if part.strip()]
        except ValueError:
            plan = []
        if not plan or any(v <= 0 for v in plan) or sum(plan) != h_local:
            return h_local, None, None, f"head chunk plan {chunk_plan_env!r} must be positive parts summing to {h_local}"
        ranges = []
        cursor = 0
        for width in plan:
            ranges.append((cursor, cursor + width))
            cursor += width
        return h_local, plan, ranges, None
    if chunk_heads_env in ("", "auto"):
        chunk_heads = h_local // 2 if h_local % 2 == 0 else 1
    else:
        chunk_heads = int(chunk_heads_env)
    if chunk_heads <= 0 or h_local % chunk_heads != 0:
        return h_local, None, None, f"chunk_heads {chunk_heads} does not divide local heads {h_local}"
    plan = [chunk_heads] * (h_local // chunk_heads)
    ranges = [(i * chunk_heads, (i + 1) * chunk_heads) for i in range(len(plan))]
    return h_local, plan, ranges, None


def _head_group_view(x: torch.Tensor, world: int, h_local: int) -> torch.Tensor:
    """View [B,S,H,D] as [B,S,world,h_local,D] without copying when possible."""
    if x.ndim == 3:
        x = x.unsqueeze(0)
    b, s, h, d = x.shape
    if h != world * h_local:
        raise ValueError(f"head count {h} != world*h_local {world * h_local}")
    sb, ss, sh, sd = x.stride()
    if sd == 1 and sh == d:
        return x.as_strided((b, s, world, h_local, d), (sb, ss, h_local * sh, sh, sd))
    return x.reshape(b, s, world, h_local, d)


_UNEVEN_SEND_POOL: dict[tuple, torch.Tensor] = {}
_UNEVEN_META_CACHE: dict[tuple, torch.Tensor] = {}


@triton.jit
def _ragged_gather_kernel(
    SRC, DST, META, s_local, src_ss, src_sh,
    BT: tl.constexpr, MAX_CP: tl.constexpr, D: tl.constexpr,
):
    d = tl.program_id(0)
    pid_t = tl.program_id(1)
    cd = tl.load(META + d).to(tl.int32)
    h0 = tl.load(META + 4 + d).to(tl.int32)
    off = tl.load(META + 8 + d).to(tl.int32)
    rows = tl.arange(0, BT * MAX_CP)
    s = rows // MAX_CP
    h = rows - s * MAX_CP
    t = pid_t * BT + s
    valid = (t < s_local) & (h < cd)
    dcol = tl.arange(0, D)
    src_row = t * src_ss + (h0 + h) * src_sh
    x = tl.load(SRC + src_row[:, None] + dcol[None, :], mask=valid[:, None], other=0.0)
    dst_row = off + t * cd + h
    tl.store(DST + dst_row[:, None] * D + dcol[None, :], x, mask=valid[:, None])


@triton.jit
def _ragged_scatter_kernel(
    SRC, DST, META, s_local, dst_ss, dst_sh,
    BT: tl.constexpr, MAX_CP: tl.constexpr, D: tl.constexpr,
):
    d = tl.program_id(0)
    pid_t = tl.program_id(1)
    cd = tl.load(META + d).to(tl.int32)
    h0 = tl.load(META + 4 + d).to(tl.int32)
    off = tl.load(META + 8 + d).to(tl.int32)
    rows = tl.arange(0, BT * MAX_CP)
    s = rows // MAX_CP
    h = rows - s * MAX_CP
    t = pid_t * BT + s
    valid = (t < s_local) & (h < cd)
    dcol = tl.arange(0, D)
    src_row = off + t * cd + h
    x = tl.load(SRC + src_row[:, None] * D + dcol[None, :], mask=valid[:, None], other=0.0)
    dst_row = t * dst_ss + (h0 + h) * dst_sh
    tl.store(DST + dst_row[:, None] + dcol[None, :], x, mask=valid[:, None])


@triton.jit
def _ragged_norm_rope_kernel(
    X, W, RT, DST, META, s_local, xs_t, xs_h, rs_t,
    EPS: tl.constexpr, D: tl.constexpr, ROT_HALF: tl.constexpr,
    BT: tl.constexpr, MAX_CP: tl.constexpr,
):
    d = tl.program_id(0)
    pid_t = tl.program_id(1)
    cd = tl.load(META + d).to(tl.int32)
    h0 = tl.load(META + 4 + d).to(tl.int32)
    off = tl.load(META + 8 + d).to(tl.int32)
    rows = tl.arange(0, BT * MAX_CP)
    s = rows // MAX_CP
    h = rows - s * MAX_CP
    t = pid_t * BT + s
    valid = (t < s_local) & (h < cd)
    lo = tl.arange(0, 64)
    lo_mask = lo < ROT_HALF
    hi = ROT_HALF + lo
    p = 96 + tl.arange(0, 32)
    w_lo = tl.load(W + lo, mask=lo_mask, other=0.0).to(tl.float32)
    w_hi = tl.load(W + hi, mask=lo_mask, other=0.0).to(tl.float32)
    w_p = tl.load(W + p).to(tl.float32)
    cos = tl.load(
        RT + t[:, None] * rs_t + lo[None, :],
        mask=valid[:, None] & lo_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        RT + t[:, None] * rs_t + ROT_HALF + lo[None, :],
        mask=valid[:, None] & lo_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    base = t[:, None] * xs_t + (h0 + h)[:, None] * xs_h
    m_lo = valid[:, None] & lo_mask[None, :]
    m_p = valid[:, None] & (p >= 0)[None, :]
    xl = tl.load(X + base + lo[None, :], mask=m_lo, other=0.0).to(tl.float32)
    xh = tl.load(X + base + hi[None, :], mask=m_lo, other=0.0).to(tl.float32)
    xp = tl.load(X + base + p[None, :], mask=m_p, other=0.0).to(tl.float32)
    ss = tl.sum(xl * xl, axis=1) + tl.sum(xh * xh, axis=1) + tl.sum(xp * xp, axis=1)
    inv = tl.rsqrt(ss / D + EPS)
    nl = (xl * inv[:, None] * w_lo[None, :]).to(tl.bfloat16).to(tl.float32)
    nh = (xh * inv[:, None] * w_hi[None, :]).to(tl.bfloat16).to(tl.float32)
    np_ = (xp * inv[:, None] * w_p[None, :]).to(tl.bfloat16)
    yl = nl * cos - nh * sin
    yh = nh * cos + nl * sin
    dst_row = off + t * cd + h
    ob = dst_row[:, None] * D
    tl.store(DST + ob + lo[None, :], yl.to(tl.bfloat16), mask=m_lo)
    tl.store(DST + ob + hi[None, :], yh.to(tl.bfloat16), mask=m_lo)
    tl.store(DST + ob + p[None, :], np_, mask=m_p)


@triton.jit
def _deferred_gate_residual_kernel(
    O, G, C, BLK, Y, s_local, H_CHUNK, NB, g_base, valid_len,
    O_STRIDE, G_STRIDE, HEAD_OFF,
    R: tl.constexpr, HC: tl.constexpr, D: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_r = tl.program_id(1)
    h_base = pid_h * HC
    r = pid_r * R + tl.arange(0, R)
    rows_ok = (r < s_local) & ((g_base + r) < valid_len)
    h = h_base + tl.arange(0, HC)
    d = tl.arange(0, D)
    col_ok = h < H_CHUNK
    mask = rows_ok[:, None, None] & col_ok[None, :, None]
    op = r[:, None, None] * O_STRIDE + (HEAD_OFF + h[None, :, None]) * D + d[None, None, :]
    o = tl.load(O + op, mask=mask, other=0.0).to(tl.float32)
    gp = r[:, None, None] * G_STRIDE + (HEAD_OFF + h[None, :, None]) * D + d[None, None, :]
    g = tl.load(G + gp, mask=mask, other=0.0).to(tl.float32)
    blk = tl.load(BLK + r, mask=r < s_local, other=0).to(tl.int32)
    cp = (h[None, :, None] * NB + blk[:, None, None]) * D + d[None, None, :]
    c = tl.load(C + cp, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + op, o + prod, mask=mask)


_UNEVEN_BLOCK_INDEX_CACHE: dict[tuple, torch.Tensor] = {}


def _get_deferred_block_index(device, rank, s_local, valid_len, untile, block_size):
    key = (str(device), int(rank), int(s_local), int(valid_len), int(untile.data_ptr()), int(block_size))
    cached = _UNEVEN_BLOCK_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_UNEVEN_BLOCK_INDEX_CACHE) >= 16:
        _UNEVEN_BLOCK_INDEX_CACHE.clear()
    rows = torch.arange(rank * s_local, (rank + 1) * s_local, device=device, dtype=torch.long)
    valid = rows < valid_len
    safe = rows.clamp(max=max(valid_len - 1, 0))
    idx = (untile[safe].to(torch.int32) // int(block_size))
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    cached = idx.contiguous()
    _UNEVEN_BLOCK_INDEX_CACHE[key] = cached
    return cached


def _deferred_gate_residual(out_view, gate, comp, block_idx, rank, s_local, valid_len, h_total, nb):
    r = 8
    hc = 8
    grid = (triton.cdiv(h_total, hc), triton.cdiv(s_local, r))
    _deferred_gate_residual_kernel[grid](
        out_view, gate, comp, block_idx, out_view,
        s_local, h_total, nb, rank * s_local, valid_len,
        h_total * 128, h_total * 128, 0,
        R=r, HC=hc, D=128,
    )


def _deferred_gate_residual_chunk(
    out_buf, gate, comp_chunk, block_idx, rank, s_local, valid_len,
    h_total, nb, head_off, h_chunk,
):
    r = 8
    hc = 8
    grid = (triton.cdiv(h_chunk, hc), triton.cdiv(s_local, r))
    _deferred_gate_residual_kernel[grid](
        out_buf, gate, comp_chunk, block_idx, out_buf,
        s_local, h_chunk, nb, rank * s_local, valid_len,
        h_total * 128, h_total * 128, int(head_off),
        R=r, HC=hc, D=128,
    )


def _uneven_meta(device, s_local, starts, chunk_sizes, chunk_idx, world):
    key = (
        str(device), int(s_local), tuple(int(v) for v in starts),
        tuple(tuple(int(v) for v in row) for row in chunk_sizes), int(chunk_idx),
    )
    meta = _UNEVEN_META_CACHE.get(key)
    if meta is None:
        if len(_UNEVEN_META_CACHE) >= 32:
            _UNEVEN_META_CACHE.clear()
        vals = []
        off = 0
        for d in range(world):
            cd = int(chunk_sizes[chunk_idx][d])
            h0 = int(starts[d]) + (0 if chunk_idx == 0 else int(chunk_sizes[0][d]))
            vals.append(cd)
            off += 0
        h0s = []
        offs = []
        off = 0
        for d in range(world):
            cd = int(chunk_sizes[chunk_idx][d])
            h0 = int(starts[d]) + (0 if chunk_idx == 0 else int(chunk_sizes[0][d]))
            h0s.append(h0)
            offs.append(off)
            off += s_local * cd
        arr = torch.tensor(vals + h0s + offs, dtype=torch.int32, device=device)
        _UNEVEN_META_CACHE[key] = arr
        meta = arr
    return meta


def _uneven_copy_to_send(src4, send, starts, chunk_sizes, chunk_idx, world, s_local, dim):
    """Gather per-destination head slices of src4 into a ragged A2A send buffer."""
    if (
        os.environ.get("FASTH3_UNEVEN_COPY", "0") == "1"
        and hasattr(torch, "npu")
        and src4.device.type == "npu"
        and src4.dtype == torch.bfloat16
        and dim == 128
        and src4.ndim == 4
        and src4.shape[0] == 1
        and src4.stride(-1) == 1
        and send.is_contiguous()
        and send.ndim == 2
    ):
        try:
            meta = _uneven_meta(src4.device, s_local, starts, chunk_sizes, chunk_idx, world)
            max_c = max(int(v) for v in chunk_sizes[chunk_idx])
            max_cp = triton.next_power_of_2(max_c)
            bt = 8
            grid = (world, triton.cdiv(s_local, bt))
            _ragged_gather_kernel[grid](
                src4, send, meta, s_local,
                int(src4.stride(1)), int(src4.stride(2)),
                BT=bt, MAX_CP=max_cp, D=dim,
            )
            return
        except Exception:
            pass
    C = max(int(v) for v in chunk_sizes[chunk_idx])
    off = 0
    for d in range(world):
        cd = int(chunk_sizes[chunk_idx][d])
        h0 = starts[d] + (0 if chunk_idx == 0 else chunk_sizes[0][d])
        dst = send[off : off + s_local * C].view(s_local, C, dim)
        if cd > 0:
            if cd == C:
                dst.copy_(src4[0, :, h0 : h0 + C, :])
            else:
                dst[:, :cd, :].copy_(src4[0, :, h0 : h0 + cd, :])
        off += s_local * C


def _resolve_uneven_plan(world: int, h_total: int):
    """Return (counts, starts, (chunk0_counts, chunk1_counts)) or None."""
    raw = os.environ.get("FASTH3_UNEVEN_HEADS", "").strip()
    if not raw or raw == "0":
        return None
    try:
        counts = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        return None
    if len(counts) != world or sum(counts) != h_total or any(c <= 0 for c in counts):
        return None
    starts = []
    cursor = 0
    for c in counts:
        starts.append(cursor)
        cursor += c
    c0 = [c // 2 for c in counts]
    c1 = [counts[i] - c0[i] for i in range(world)]
    return counts, starts, (c0, c1)


def _get_uneven_send_buffer(device, shape, dtype, comm, slot: int):
    key = (str(device), tuple(int(v) for v in shape), str(dtype), int(slot))
    buf = _UNEVEN_SEND_POOL.get(key)
    if buf is None:
        if len(_UNEVEN_SEND_POOL) >= 32:
            _UNEVEN_SEND_POOL.clear()
        with torch.npu.stream(comm):
            buf = torch.zeros(shape, device=device, dtype=dtype)
        _UNEVEN_SEND_POOL[key] = buf
    return buf


def _uneven_fwd_a2a(send, own_c, chunk_sizes, chunk_idx, world, s_local, dim, group, device, dtype):
    C = max(int(v) for v in chunk_sizes[chunk_idx])
    send4 = send.view(world * s_local, 1, C, dim)
    recv4 = torch.empty_like(send4)
    dist.all_to_all_single(recv4, send4, group=group)
    out = recv4.view(1, world * s_local, C, dim)
    return out, recv4.view(-1, dim)


_UNEVEN_REV_IN_POOL: dict[tuple, torch.Tensor] = {}


def _get_uneven_rev_input_buffer(device, shape, dtype, comm, slot):
    key = (str(device), tuple(int(v) for v in shape), str(dtype), int(slot))
    buf = _UNEVEN_REV_IN_POOL.get(key)
    if buf is None:
        if len(_UNEVEN_REV_IN_POOL) >= 16:
            _UNEVEN_REV_IN_POOL.clear()
        with torch.npu.stream(comm):
            buf = torch.zeros(shape, device=device, dtype=dtype)
        _UNEVEN_REV_IN_POOL[key] = buf
    return buf


def _uneven_rev_a2a(out_c, own_c, chunk_sizes, chunk_idx, world, s_local, dim, group, device, dtype):
    C = max(int(v) for v in chunk_sizes[chunk_idx])
    if own_c == C:
        in4 = out_c.view(world * s_local, 1, C, dim)
    else:
        comm = _get_comm_stream(device)
        in4 = _get_uneven_rev_input_buffer(
            device, (world * s_local, 1, C, dim), dtype, comm, chunk_idx
        )
        in4.view(world * s_local, C, dim)[:, :own_c, :].copy_(
            out_c.view(world * s_local, own_c, dim)
        )
    recv4 = torch.empty_like(in4)
    dist.all_to_all_single(recv4, in4, group=group)
    return recv4.view(-1, dim)


def _uneven_materialize(recv, out_view, starts, chunk_sizes, chunk_idx, world, s_local, dim):
    if (
        os.environ.get("FASTH3_UNEVEN_COPY", "0") == "1"
        and hasattr(torch, "npu")
        and recv.device.type == "npu"
        and recv.dtype == torch.bfloat16
        and dim == 128
        and recv.ndim == 2
        and recv.is_contiguous()
        and out_view.ndim == 4
        and out_view.shape[0] == 1
        and out_view.stride(-1) == 1
    ):
        try:
            meta = _uneven_meta(out_view.device, s_local, starts, chunk_sizes, chunk_idx, world)
            max_c = max(int(v) for v in chunk_sizes[chunk_idx])
            max_cp = triton.next_power_of_2(max_c)
            bt = 8
            grid = (world, triton.cdiv(s_local, bt))
            _ragged_scatter_kernel[grid](
                recv, out_view, meta, s_local,
                int(out_view.stride(1)), int(out_view.stride(2)),
                BT=bt, MAX_CP=max_cp, D=dim,
            )
            return
        except Exception:
            pass
    C = max(int(v) for v in chunk_sizes[chunk_idx])
    recv4 = recv.view(world, s_local, C, dim)
    for s in range(world):
        cs = int(chunk_sizes[chunk_idx][s])
        if cs <= 0:
            continue
        h0 = starts[s] + (0 if chunk_idx == 0 else chunk_sizes[0][s])
        block = recv4[s, :, :cs, :]
        out_view[0, :, h0 : h0 + cs, :].copy_(block)


def _begin_qkv_prefetch_uneven(attention, tensor, kind: str) -> None:
    if tensor.device.type != "npu":
        return
    if tensor.dtype not in (torch.bfloat16, torch.float16):
        return
    if tensor.ndim == 3:
        s_local, h_total, dim = tensor.shape
        t4d = tensor.unsqueeze(0)
    elif tensor.ndim == 4 and tensor.shape[0] == 1:
        _, s_local, h_total, dim = tensor.shape
        t4d = tensor
    else:
        return
    try:
        strategy = attention._get_active_parallel_strategy()
    except Exception:
        return
    if getattr(strategy, "name", "") != "ulysses" or getattr(strategy, "_ulysses_a2a_permute", False):
        return
    sp_group = getattr(strategy, "_sp_group", None)
    group = getattr(strategy, "_ulysses_pg", None)
    if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
        return
    world = dist.get_world_size(group)
    if world <= 1:
        return
    plan = _resolve_uneven_plan(world, h_total)
    if plan is None:
        return
    counts, starts, chunk_sizes = plan
    rank = dist.get_rank(group)
    own_c = chunk_sizes[0][rank]
    meta = (
        str(tensor.device), world, group, s_local, h_total, dim,
        tuple(counts), tuple(tuple(x) for x in chunk_sizes),
    )
    state = getattr(attention, "_h3_qkv_prefetch", None)
    if state is None or state.get("meta") != meta:
        state = {
            "meta": meta,
            "device": tensor.device,
            "world": world,
            "group": group,
            "s_local": s_local,
            "h_total": h_total,
            "dim": dim,
            "counts": counts,
            "starts": starts,
            "chunk_sizes": chunk_sizes,
            "rank": rank,
            "own_c": own_c,
            "chunks": {},
            "keepalive": [],
        }
        setattr(attention, "_h3_qkv_prefetch", state)
    if kind in state["chunks"]:
        return
    comm = _get_comm_stream(tensor.device)
    compute = torch.npu.current_stream(tensor.device)
    slot = {"q": 0, "k": 2, "v": 4}.get(kind, 0)
    send_rows = world * s_local * max(int(v) for v in chunk_sizes[0])
    send = _get_uneven_send_buffer(tensor.device, (send_rows, dim), tensor.dtype, comm, slot)
    _uneven_copy_to_send(t4d, send, starts, chunk_sizes, 0, world, s_local, dim)
    ready = torch.npu.Event()
    ready.record(compute)
    with torch.npu.stream(comm):
        comm.wait_event(ready)
        out, recv = _uneven_fwd_a2a(
            send, own_c, chunk_sizes, 0, world, s_local, dim, group,
            tensor.device, tensor.dtype,
        )
        done = torch.npu.Event()
        done.record(comm)
    state["chunks"][kind] = (out, done)
    state["keepalive"].append((t4d, send, recv, out))


def prepare_uneven_fused_qk(attention, q, k, q_weight, k_weight, rope_table, eps) -> bool:
    """Fused Q/K RMSNorm+RoPE writing directly into ragged A2A send buffers."""
    if os.environ.get("FASTH3_UNEVEN_FUSED_QK", "0") != "1":
        return False
    if q.ndim != 3 or k.shape != q.shape:
        return False
    s_local, h_total, dim = q.shape
    if dim != 128 or q.device.type != "npu":
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        return False
    if rope_table is None or rope_table.ndim != 2 or rope_table.shape[0] < s_local or rope_table.shape[1] != 96:
        return False
    if rope_table.dtype != torch.bfloat16 or rope_table.stride(-1) != 1:
        return False
    if q_weight.numel() != 128 or k_weight.numel() != 128:
        return False
    if q_weight.dtype != torch.bfloat16 or k_weight.dtype != torch.bfloat16:
        return False
    try:
        strategy = attention._get_active_parallel_strategy()
    except Exception:
        return False
    if strategy is None or not getattr(strategy, "enabled", False) or getattr(strategy, "name", "") != "ulysses":
        return False
    if getattr(strategy, "_ulysses_a2a_permute", False):
        return False
    sp_group = getattr(strategy, "_sp_group", None)
    group = getattr(strategy, "_ulysses_pg", None)
    if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
        return False
    world = dist.get_world_size(group)
    if world <= 1:
        return False
    plan = _resolve_uneven_plan(world, h_total)
    if plan is None:
        return False
    counts, starts, chunk_sizes = plan
    comm = _get_comm_stream(q.device)
    compute = torch.npu.current_stream(q.device)
    sends = {}
    keepalive = [q, k, q_weight, k_weight, rope_table]
    for ci in (0, 1):
        rows = s_local * sum(chunk_sizes[ci][d] for d in range(world))
        meta = _uneven_meta(q.device, s_local, starts, chunk_sizes, ci, world)
        max_cp = triton.next_power_of_2(max(int(v) for v in chunk_sizes[ci]))
        bt = 4
        grid = (world, triton.cdiv(s_local, bt))
        for kind, tensor, weight, slot_base in (("q", q, q_weight, 0), ("k", k, k_weight, 2)):
            send = _get_uneven_send_buffer(q.device, (rows, dim), q.dtype, comm, slot_base + ci)
            _ragged_norm_rope_kernel[grid](
                tensor, weight, rope_table, send, meta, s_local,
                int(tensor.stride(0)), int(tensor.stride(1)), int(rope_table.stride(0)),
                EPS=float(eps), D=128, ROT_HALF=48, BT=bt, MAX_CP=max_cp,
            )
            sends[(kind, ci)] = send
            keepalive.append(send)
    ready = torch.npu.Event()
    ready.record(compute)
    meta_key = (
        str(q.device), world, group, s_local, h_total, dim,
        tuple(counts), tuple(tuple(x) for x in chunk_sizes),
    )
    setattr(attention, "_h3_uneven_prepared_qk", {
        "meta": meta_key,
        "sends": sends,
        "ready": ready,
        "keepalive": keepalive,
        "qw": q_weight,
        "kw": k_weight,
        "rope": rope_table,
        "eps": float(eps),
    })
    return True


def begin_qkv_prefetch(attention, tensor: torch.Tensor, kind: str) -> None:
    """Start chunk0 Q or V AllToAll early, before q/k norm+RoPE finishes."""
    if os.environ.get("FASTH3_HEAD_CHUNK_VQ_PREFETCH", "0") != "1":
        return
    if kind not in ("v", "q") or not hasattr(torch, "npu") or tensor.device.type != "npu":
        return
    if tensor.ndim not in (3, 4) or tensor.dtype not in (torch.bfloat16, torch.float16):
        return
    if tensor.ndim == 4 and tensor.shape[0] != 1:
        return
    if os.environ.get("FASTH3_UNEVEN_HEADS", "").strip() not in ("", "0"):
        _begin_qkv_prefetch_uneven(attention, tensor, kind)
        return
    if os.environ.get("FASTH3_HEAD_CHUNK_OVERLAP", "0") != "1":
        return
    try:
        strategy = attention._get_active_parallel_strategy()
    except Exception:
        return
    if getattr(strategy, "name", "") != "ulysses" or getattr(strategy, "_ulysses_a2a_permute", False):
        return
    sp_group = getattr(strategy, "_sp_group", None)
    group = getattr(strategy, "_ulysses_pg", None)
    if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
        return
    world = dist.get_world_size(group)
    if world <= 1:
        return
    if tensor.ndim == 3:
        s_local, h_total, d = tensor.shape
        t4d = tensor.unsqueeze(0)
    else:
        _, s_local, h_total, d = tensor.shape
        t4d = tensor
    h_local, plan, ranges, _reason = _resolve_head_chunk_plan(world, h_total)
    if ranges is None:
        return
    state = getattr(attention, "_h3_qkv_prefetch", None)
    if state is None:
        state = {
            "device": tensor.device,
            "world": world,
            "group": group,
            "h_local": h_local,
            "plan": plan,
            "ranges": ranges,
            "s_local": s_local,
            "h_total": h_total,
            "d": d,
            "chunks": {},
            "keepalive": [],
        }
        setattr(attention, "_h3_qkv_prefetch", state)
    elif (
        state["device"] != tensor.device
        or state["world"] != world
        or state["group"] is not group
        or state["s_local"] != s_local
        or state["h_total"] != h_total
        or state["d"] != d
        or state["ranges"] != ranges
    ):
        return
    if kind in state["chunks"]:
        return
    c0, c1 = ranges[0]
    comm = _get_comm_stream(tensor.device)
    compute = torch.npu.current_stream(tensor.device)
    ready = torch.npu.Event()
    ready.record(compute)
    with torch.npu.stream(comm):
        comm.wait_event(ready)
        x4 = _head_group_view(t4d, world, h_local)
        out, ka = _fwd_chunk_from_x4(x4, c0, c1, group)
        done = torch.npu.Event()
        done.record(comm)
    state["keepalive"].append((t4d, x4, ka))
    state["chunks"][kind] = (out, done, ka)


def maybe_run_head_chunk_attention(
    attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata,
    strategy,
):
    global _ACTIVE_LOGGED
    if os.environ.get("FASTH3_HEAD_CHUNK_OVERLAP", "0") != "1":
        return None
    if getattr(attention, "_has_custom_attention", False):
        _log_skip("custom attention")
        return None
    if strategy is None or not getattr(strategy, "enabled", False) or getattr(strategy, "name", "") != "ulysses":
        _log_skip(f"parallel strategy is {getattr(strategy, 'name', None)!r}")
        return None
    sp_group = getattr(strategy, "_sp_group", None)
    group = getattr(strategy, "_ulysses_pg", None)
    if sp_group is None or group is None:
        _log_skip("missing Ulysses group")
        return None
    if getattr(sp_group, "ring_world_size", 1) != 1:
        _log_skip("hybrid ring")
        return None
    if getattr(strategy, "_ulysses_a2a_permute", False):
        _log_skip("a2a permute path")
        return None
    if attn_metadata is None:
        _log_skip("no metadata")
        return None
    extra = getattr(attn_metadata, "extra", None)
    if not isinstance(extra, dict):
        _log_skip("no metadata extra")
        return None
    if "vsa_h3_prefix_segments" not in extra or "vsa_h3_sparsity" not in extra:
        _log_skip("not H3 VSA metadata")
        return None
    if getattr(attn_metadata, "video_layout", None) is None:
        _log_skip("missing video layout")
        return None
    if int(extra.get("vsa_h3_tile_size", 64)) not in (64, 128):
        _log_skip("unsupported tile size")
        return None
    if getattr(attn_metadata, "attn_mask", None) is not None:
        _log_skip("dense attn mask present")
        return None
    if getattr(attn_metadata, "joint_query", None) is not None or getattr(attn_metadata, "joint_key", None) is not None:
        _log_skip("joint attention present")
        return None
    if getattr(attn_metadata, "full_attn_spans", None) is not None or getattr(attn_metadata, "query_ranges", None) is not None:
        _log_skip("piecewise/query ranges present")
        return None
    if extra.get("minimax_h3_reference_kv_post_parallel") is not None:
        _log_skip("reference KV post-parallel hook present")
        return None
    if query.ndim != 4 or key.shape != query.shape or value.shape != query.shape:
        _log_skip("Q/K/V shapes are not matching MHA BSHD")
        return None
    if query.shape[0] != 1:
        _log_skip("batch > 1")
        return None
    if query.device.type != "npu":
        _log_skip("not NPU")
        return None
    if query.dtype not in (torch.bfloat16, torch.float16):
        _log_skip(f"dtype {query.dtype}")
        return None

    world = dist.get_world_size(group)
    if world <= 1:
        _log_skip("world <= 1")
        return None
    if getattr(sp_group, "ulysses_world_size", world) != world:
        _log_skip("ulysses world mismatch")
        return None

    bsz, s_local, h_total, dim = query.shape
    h_local, plan, ranges, plan_reason = _resolve_head_chunk_plan(world, h_total)
    if ranges is None:
        _log_skip(plan_reason)
        return None
    chunk_heads = max(plan)
    num_chunks = len(ranges)

    packed = getattr(attn_metadata, "packed_padding", None)
    if packed is None:
        _log_skip("no packed padding metadata")
        return None
    if (
        packed.q_length > s_local * world
        or packed.q_length <= 0
        or int(packed.kv_length) != int(packed.q_length)
    ):
        _log_skip(
            "packed lengths invalid for world * local seq: "
            f"q={int(packed.q_length)}, kv={int(packed.kv_length)}, local={s_local}, world={world}"
        )
        return None

    gate_input = extra.get("gate_compress")
    if gate_input is not None:
        if not isinstance(gate_input, torch.Tensor) or tuple(gate_input.shape) != tuple(query.shape):
            _log_skip(f"gate shape {getattr(gate_input, 'shape', None)} != query {tuple(query.shape)}")
            return None
    gate_ready_event = extra.get("_gate_compress_ready_event")

    effective_impl, effective_backend, _ = attention.effective_attention()
    if effective_backend is None or effective_backend.get_name() != "FASTVIDEO_VSA":
        _log_skip(f"backend {None if effective_backend is None else effective_backend.get_name()!r}")
        return None

    if not _ACTIVE_LOGGED:
        _ACTIVE_LOGGED = True
        logger.warning(
            "FastH3 head-chunk overlap active: world=%d heads=%d local_heads=%d plan=%s "
            "chunks=%d s_local=%d s_global=%d gate=%s",
            world, h_total, h_local, plan, num_chunks, s_local, s_local * world, gate_input is not None,
        )

    compute = torch.npu.current_stream(query.device)
    comm = _get_comm_stream(query.device)
    # Event orderings below protect every cross-stream read/write:
    #  - comm waits for `input_ready` before reading the compute-produced tensors;
    #  - compute waits for each chunk's qkv/gate event before attention;
    #  - comm waits for `out_ready` before reverse A2A;
    #  - compute waits for the last reverse event before copying/reusing buffers.
    # Avoid record_stream here: marking comm-stream allocations as compute-stream
    # live makes the caching allocator retain O(layers) buffers and explodes
    # peak HBM at the 362-frame shape.
    input_ready = torch.npu.Event()
    input_ready.record(compute)
    keepalive = []
    prefetch_state = getattr(attention, "_h3_qkv_prefetch", None)
    if prefetch_state is not None:
        setattr(attention, "_h3_qkv_prefetch", None)
    prefetched = {}
    if (
        prefetch_state is not None
        and prefetch_state.get("device") == query.device
        and prefetch_state.get("world") == world
        and prefetch_state.get("group") is group
        and prefetch_state.get("s_local") == s_local
        and prefetch_state.get("h_total") == h_total
        and prefetch_state.get("d") == dim
        and prefetch_state.get("ranges") == ranges
    ):
        prefetched = prefetch_state.get("chunks", {})
        keepalive.extend(prefetch_state.get("keepalive", ()))
    # Keep the first forward phase only once; queued pre-fetch collectives are
    # already ordered on the comm stream ahead of this helper's work.
    queued_input_ready = False

    q4 = k4 = v4 = g4 = None
    gate_waited = False

    def enqueue_forward(chunk_index: int):
        nonlocal q4, k4, v4, g4, gate_waited, queued_input_ready
        c0, c1 = ranges[chunk_index]
        if chunk_index == 0 or not queued_input_ready:
            # Reshape once on the comm stream so a non-contiguous input is not
            # copied once per head chunk.
            if not queued_input_ready:
                comm.wait_event(input_ready)
                queued_input_ready = True
            q4 = _head_group_view(query, world, h_local)
            k4 = _head_group_view(key, world, h_local)
            v4 = _head_group_view(value, world, h_local)
            if gate_input is not None:
                g4 = _head_group_view(gate_input, world, h_local)
            keepalive.extend([q4, k4, v4, g4])
        if chunk_index == 0 and "q" in prefetched:
            rq = prefetched["q"][0]
        else:
            rq, ka = _fwd_chunk_from_x4(q4, c0, c1, group)
            keepalive.append(ka)
        if chunk_index == 0 and "v" in prefetched:
            rv = prefetched["v"][0]
        else:
            rv, ka = _fwd_chunk_from_x4(v4, c0, c1, group)
            keepalive.append(ka)
        rk, ka = _fwd_chunk_from_x4(k4, c0, c1, group)
        keepalive.append(ka)
        ev_qkv = torch.npu.Event()
        ev_qkv.record(comm)

        rg = None
        ev_gate = None
        if g4 is not None:
            if not gate_waited and gate_ready_event is not None:
                comm.wait_event(gate_ready_event)
                gate_waited = True
            elif gate_ready_event is None:
                gate_waited = True
            rg, ka = _fwd_chunk_from_x4(g4, c0, c1, group)
            keepalive.append(ka)
            ev_gate = torch.npu.Event()
            ev_gate.record(comm)
        return rq, rk, rv, rg, ev_qkv, ev_gate

    # Launch only chunk 0 first; later chunks are enqueued after the compute
    # stream has started the previous chunk's attention.
    with torch.npu.stream(comm):
        forwards = [enqueue_forward(0)]

    fast_copy = (
        os.environ.get("FASTH3_HEAD_CHUNK_FAST_COPY", "0") == "1"
        and num_chunks == 2
        and q4 is not None
        and k4 is not None
        and v4 is not None
    )
    prepared_next = None
    prep_done = None
    if fast_copy:
        c0n, c1n = ranges[1]
        # Move the next chunk's Q/K/V layout copies onto the compute stream
        # before waiting for chunk 0's collective.  The compute stream is idle
        # during that wait, and the copies avoid starving behind BSA on the
        # comm stream.  Gate stays on the comm stream: it is consumed only
        # after the chunk's BSA and has ample overlap.  Send buffers are
        # allocated on the comm stream and cached across layers so the
        # cross-stream use cannot pin a fresh multi-megabyte allocation per
        # layer in the caching allocator.
        p_q, p_k, p_v = _get_prepared_send_buffers(
            query.device,
            (world, s_local, bsz, c1n - c0n, dim),
            query.dtype,
            comm,
            slot=1,
        )
        p_q.copy_(q4[:, :, :, c0n:c1n, :].permute(2, 1, 0, 3, 4))
        p_k.copy_(k4[:, :, :, c0n:c1n, :].permute(2, 1, 0, 3, 4))
        p_v.copy_(v4[:, :, :, c0n:c1n, :].permute(2, 1, 0, 3, 4))
        p_qf = p_q.reshape(world * s_local, bsz, c1n - c0n, dim)
        p_kf = p_k.reshape(world * s_local, bsz, c1n - c0n, dim)
        p_vf = p_v.reshape(world * s_local, bsz, c1n - c0n, dim)
        prepared_next = (
            (p_q, p_qf, c1n - c0n, dim),
            (p_k, p_kf, c1n - c0n, dim),
            (p_v, p_vf, c1n - c0n, dim),
        )
        prep_done = torch.npu.Event()
        prep_done.record(compute)

    out_chunks = [None] * num_chunks
    out_ready_events = [None] * num_chunks
    recv_chunks = [None] * num_chunks
    reverse_done = [None] * num_chunks
    raw_reverse = [None] * num_chunks
    chunk_meta = None

    def enqueue_prepared_forward(chunk_index: int, prep_event):
        nonlocal gate_waited
        c0, c1 = ranges[chunk_index]
        (p_q, p_qf, p_qh, p_qd), (p_k, p_kf, p_kh, p_kd), (p_v, p_vf, p_vh, p_vd) = prepared_next
        if prep_event is not None:
            comm.wait_event(prep_event)
        rq, ka = _launch_fwd_chunk(p_q, p_qf, p_qh, p_qd, group)
        keepalive.append(ka)
        rv, ka = _launch_fwd_chunk(p_v, p_vf, p_vh, p_vd, group)
        keepalive.append(ka)
        rk, ka = _launch_fwd_chunk(p_k, p_kf, p_kh, p_kd, group)
        keepalive.append(ka)
        ev_qkv = torch.npu.Event()
        ev_qkv.record(comm)
        rg = None
        ev_gate = None
        if g4 is not None:
            if not gate_waited and gate_ready_event is not None:
                comm.wait_event(gate_ready_event)
                gate_waited = True
            elif gate_ready_event is None:
                gate_waited = True
            rg, ka = _fwd_chunk_from_x4(g4, c0, c1, group)
            keepalive.append(ka)
            ev_gate = torch.npu.Event()
            ev_gate.record(comm)
        return rq, rk, rv, rg, ev_qkv, ev_gate

    for c in range(num_chunks):
        rq, rk, rv, rg, ev_qkv, ev_gate = forwards[c]
        compute.wait_event(ev_qkv)
        extra_c = dict(extra)
        extra_c.pop("_gate_compress_ready_event", None)
        if rg is not None:
            extra_c["gate_compress"] = rg
            if ev_gate is not None:
                extra_c["_gate_compress_done_event"] = ev_gate
        else:
            extra_c.pop("gate_compress", None)
            extra_c.pop("_gate_compress_done_event", None)
        meta_c = replace(attn_metadata, extra=extra_c)
        chunk_meta = meta_c
        out_c = effective_impl.forward(rq, rk, rv, meta_c)
        out_chunks[c] = out_c
        ev_out = torch.npu.Event()
        ev_out.record(compute)
        out_ready_events[c] = ev_out

        if c + 1 < num_chunks:
            with torch.npu.stream(comm):
                if fast_copy and c + 1 == 1 and prepared_next is not None:
                    forwards.append(enqueue_prepared_forward(c + 1, prep_done))
                else:
                    forwards.append(enqueue_forward(c + 1))

        with torch.npu.stream(comm):
            comm.wait_event(ev_out)
            fast_rev = fast_copy and os.environ.get("FASTH3_HEAD_CHUNK_FAST_REV", "0") == "1"
            if fast_rev:
                rev_shape = (out_c.shape[1], bsz, out_c.shape[2], out_c.shape[3])
                rev_buf = _get_reverse_recv_buffer(query.device, rev_shape, out_c.dtype, comm, c)
                recv_c, ka = _rev_chunk_from_out(out_c, world, group, materialize=False, recv_buffer=rev_buf)
                keepalive.append(ka)
                raw_reverse[c] = (recv_c, out_c.shape[1] // world, out_c.shape[2], out_c.shape[3])
            else:
                recv_c, ka = _rev_chunk_from_out(out_c, world, group)
                keepalive.append(ka)
            ev_ret = torch.npu.Event()
            ev_ret.record(comm)
        recv_chunks[c] = recv_c
        reverse_done[c] = ev_ret

    # The comm stream is ordered, so the last reverse event guards all earlier
    # chunk writes as well as the forward receives.
    compute.wait_event(reverse_done[-1])
    out_view = torch.empty((bsz, s_local, world, h_local, dim), device=query.device, dtype=query.dtype)
    for c in range(num_chunks):
        c0, c1 = ranges[c]
        if fast_copy and os.environ.get("FASTH3_HEAD_CHUNK_FAST_REV", "0") == "1":
            recv_c, r_slocal, h_chunk_c, dim_c = raw_reverse[c]
            raw = recv_c.view(world, r_slocal, bsz, h_chunk_c, dim_c).permute(2, 1, 0, 3, 4)
            out_view[:, :, :, c0:c1, :].copy_(raw)
        else:
            out_view[:, :, :, c0:c1, :].copy_(recv_chunks[c])
    # Keep all cross-stream buffers alive until the compute-side waits and
    # copies above have been enqueued.
    _ = keepalive, chunk_meta, out_chunks, out_ready_events
    return out_view.reshape(bsz, s_local, h_total, dim)


def run_prechunked_attention(
    attention_layer,
    project_chunk,
    launch_gate,
    build_metadata,
    device,
):
    """Run two pre-chunked projection/A2A/attention chunks with overlap.

    ``project_chunk(index)`` returns contiguous pre-A2A ``q, k, v`` chunks of
    shape ``[B, S_local, world * h_chunk, D]`` in world-group head order.
    ``launch_gate()`` enqueues the full gate projection on the aux stream and
    returns ``(gate_full, gate_done_event)``; it is called after chunk 1's
    projection so the GEMM overlaps vector-only layout copies and routing.
    ``build_metadata(rg, ev_gate)`` builds the VSA AttentionMetadata for a
    post-A2A gate chunk.
    """
    strategy = attention_layer._get_active_parallel_strategy()
    if strategy is None or getattr(strategy, "name", "") != "ulysses":
        raise ValueError("split projection attention requires Ulysses")
    group = getattr(strategy, "_ulysses_pg", None)
    if group is None:
        raise ValueError("split projection attention requires Ulysses group")
    world = dist.get_world_size(group)
    if world <= 1:
        raise ValueError("split projection attention requires world > 1")
    effective_impl, backend, _ = attention_layer.effective_attention()
    if backend is None or backend.get_name() != "FASTVIDEO_VSA":
        raise ValueError("split projection attention requires FASTVIDEO_VSA")

    compute = torch.npu.current_stream(device)
    comm = _get_comm_stream(device)
    keepalive = []
    recv_raws = []
    reverse_events = []

    # Chunk 0: project and copy into pooled send buffers on compute, then
    # launch its A2A on comm.
    q0, k0, v0 = project_chunk(0)
    if q0.ndim == 3:
        q0 = q0.unsqueeze(0)
        k0 = k0.unsqueeze(0)
        v0 = v0.unsqueeze(0)
    bsz, s_local, h_total_chunk, dim = q0.shape
    if h_total_chunk % world != 0:
        raise ValueError("chunk head count must be divisible by Ulysses world")
    h_chunk = h_total_chunk // world
    q4 = _head_group_view(q0, world, h_chunk)
    k4 = _head_group_view(k0, world, h_chunk)
    v4 = _head_group_view(v0, world, h_chunk)
    keepalive.extend([q4, k4, v4])
    send_shape = (world, s_local, bsz, h_chunk, dim)
    s_q, s_k, s_v = _get_prepared_send_buffers(device, send_shape, q0.dtype, comm, slot=0)
    s_q.copy_(q4.permute(2, 1, 0, 3, 4))
    s_k.copy_(k4.permute(2, 1, 0, 3, 4))
    s_v.copy_(v4.permute(2, 1, 0, 3, 4))
    s_qf = s_q.reshape(world * s_local, bsz, h_chunk, dim)
    s_kf = s_k.reshape(world * s_local, bsz, h_chunk, dim)
    s_vf = s_v.reshape(world * s_local, bsz, h_chunk, dim)
    ready0 = torch.npu.Event()
    ready0.record(compute)
    with torch.npu.stream(comm):
        comm.wait_event(ready0)
        rq0, ka = _launch_fwd_chunk(s_q, s_qf, h_chunk, dim, group)
        keepalive.append(ka)
        rv0, ka = _launch_fwd_chunk(s_v, s_vf, h_chunk, dim, group)
        keepalive.append(ka)
        rk0, ka = _launch_fwd_chunk(s_k, s_kf, h_chunk, dim, group)
        keepalive.append(ka)
        ev_qkv0 = torch.npu.Event()
        ev_qkv0.record(comm)

    # Launch the gate projection on the aux stream, then wait for chunk 0's
    # A2A on the compute stream.  The compute stream is idle during that wait,
    # so the gate GEMM runs concurrently with the collective (the same hiding
    # window as the non-split path) while chunk 1 projection starts after it.
    gate_full, gate_done_event = launch_gate()
    compute.wait_event(ev_qkv0)

    # Chunk 1: project on compute after chunk 0 A2A completed, so its A2A is
    # enqueued before the first BSA and completes while chunk 0 attention runs.
    q1, k1, v1 = project_chunk(1)
    if q1.ndim == 3:
        q1 = q1.unsqueeze(0)
        k1 = k1.unsqueeze(0)
        v1 = v1.unsqueeze(0)
    q4_1 = _head_group_view(q1, world, h_chunk)
    k4_1 = _head_group_view(k1, world, h_chunk)
    v4_1 = _head_group_view(v1, world, h_chunk)
    keepalive.extend([q4_1, k4_1, v4_1])
    p_q, p_k, p_v = _get_prepared_send_buffers(
        device, (world, s_local, bsz, h_chunk, dim), q1.dtype, comm, slot=1
    )
    p_q.copy_(q4_1.permute(2, 1, 0, 3, 4))
    p_k.copy_(k4_1.permute(2, 1, 0, 3, 4))
    p_v.copy_(v4_1.permute(2, 1, 0, 3, 4))
    p_qf = p_q.reshape(world * s_local, bsz, h_chunk, dim)
    p_kf = p_k.reshape(world * s_local, bsz, h_chunk, dim)
    p_vf = p_v.reshape(world * s_local, bsz, h_chunk, dim)
    prep1 = torch.npu.Event()
    prep1.record(compute)

    with torch.npu.stream(comm):
        comm.wait_event(prep1)
        rq1, ka = _launch_fwd_chunk(p_q, p_qf, h_chunk, dim, group)
        keepalive.append(ka)
        rv1, ka = _launch_fwd_chunk(p_v, p_vf, h_chunk, dim, group)
        keepalive.append(ka)
        rk1, ka = _launch_fwd_chunk(p_k, p_kf, h_chunk, dim, group)
        keepalive.append(ka)
        ev_qkv1 = torch.npu.Event()
        ev_qkv1.record(comm)

        rg0 = ev_gate0 = rg1 = ev_gate1 = None
        if gate_full is not None:
            if gate_done_event is not None:
                comm.wait_event(gate_done_event)
            gate_x4 = _head_group_view(
                gate_full, world, gate_full.shape[1 if gate_full.ndim == 3 else 2] // world
            )
            keepalive.append(gate_x4)
            rg0, ka = _fwd_chunk_from_x4(gate_x4, 0, h_chunk, group)
            keepalive.append(ka)
            ev_gate0 = torch.npu.Event()
            ev_gate0.record(comm)
            rg1, ka = _fwd_chunk_from_x4(gate_x4, h_chunk, 2 * h_chunk, group)
            keepalive.append(ka)
            ev_gate1 = torch.npu.Event()
            ev_gate1.record(comm)

    chunks = [
        (rq0, rk0, rv0, rg0, ev_qkv0, ev_gate0),
        (rq1, rk1, rv1, rg1, ev_qkv1, ev_gate1),
    ]
    h_local_full = 2 * h_chunk
    for index, (rq, rk, rv, rg, ev_qkv, ev_gate) in enumerate(chunks):
        compute.wait_event(ev_qkv)
        meta = build_metadata(rg, ev_gate)
        out_c = effective_impl.forward(rq, rk, rv, meta)
        ev_out = torch.npu.Event()
        ev_out.record(compute)
        with torch.npu.stream(comm):
            comm.wait_event(ev_out)
            rev_shape = (out_c.shape[1], bsz, out_c.shape[2], out_c.shape[3])
            rev_buf = _get_reverse_recv_buffer(device, rev_shape, out_c.dtype, comm, index)
            recv_c, ka = _rev_chunk_from_out(
                out_c, world, group, materialize=False, recv_buffer=rev_buf
            )
            keepalive.append(ka)
            ev_ret = torch.npu.Event()
            ev_ret.record(comm)
        recv_raws.append((recv_c, out_c.shape[1] // world, out_c.shape[2], out_c.shape[3]))
        reverse_events.append(ev_ret)

    compute.wait_event(reverse_events[-1])
    out_view = torch.empty(
        (bsz, s_local, world, h_local_full, dim), device=device, dtype=q0.dtype
    )
    for index, (recv_c, r_slocal, h_chunk_c, dim_c) in enumerate(recv_raws):
        lc0, lc1 = index * h_chunk, (index + 1) * h_chunk
        raw = recv_c.view(world, r_slocal, bsz, h_chunk_c, dim_c).permute(2, 1, 0, 3, 4)
        out_view[:, :, :, lc0:lc1, :].copy_(raw)
    return out_view.reshape(bsz, s_local, world * h_local_full, dim)


_UNEVEN_BUFFERS: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _get_uneven_buffers(device, shape, dtype, comm, count: int):
    key = (str(device), tuple(int(v) for v in shape), str(dtype), int(count))
    buffers = _UNEVEN_BUFFERS.get(key)
    if buffers is None:
        if len(_UNEVEN_BUFFERS) >= 8:
            _UNEVEN_BUFFERS.clear()
        with torch.npu.stream(comm):
            buffers = tuple(torch.empty(shape, device=device, dtype=dtype) for _ in range(count))
        _UNEVEN_BUFFERS[key] = buffers
    return buffers


def _resolve_uneven_heads(world: int, h_total: int):
    raw = os.environ.get("FASTH3_UNEVEN_HEADS", "").strip()
    if not raw or raw == "0":
        return None
    try:
        counts = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        return None
    if len(counts) != world or sum(counts) != h_total or any(c <= 0 for c in counts):
        return None
    return counts


_UNEVEN_LOGGED = False


def maybe_run_uneven_head_attention(attention, query, key, value, attn_metadata, strategy):
    """Ulysses attention with per-rank unequal (device-frequency-balanced) head counts."""
    global _UNEVEN_LOGGED
    if os.environ.get("FASTH3_UNEVEN_HEADS", "").strip() in ("", "0"):
        return None
    if strategy is None or not getattr(strategy, "enabled", False) or getattr(strategy, "name", "") != "ulysses":
        return None
    sp_group = getattr(strategy, "_sp_group", None)
    group = getattr(strategy, "_ulysses_pg", None)
    if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
        return None
    if getattr(strategy, "_ulysses_a2a_permute", False):
        return None
    if attn_metadata is None:
        return None
    extra = getattr(attn_metadata, "extra", None)
    if not isinstance(extra, dict) or "vsa_h3_prefix_segments" not in extra or "vsa_h3_sparsity" not in extra:
        return None
    if getattr(attn_metadata, "video_layout", None) is None:
        return None
    if int(extra.get("vsa_h3_tile_size", 64)) not in (64, 128):
        return None
    if getattr(attn_metadata, "attn_mask", None) is not None:
        return None
    if getattr(attn_metadata, "joint_query", None) is not None or getattr(attn_metadata, "joint_key", None) is not None:
        return None
    if getattr(attn_metadata, "full_attn_spans", None) is not None or getattr(attn_metadata, "query_ranges", None) is not None:
        return None
    if extra.get("minimax_h3_reference_kv_post_parallel") is not None:
        return None
    if query.ndim != 4 or key.shape != query.shape or value.shape != query.shape:
        return None
    if query.shape[0] != 1 or query.device.type != "npu":
        return None
    if query.dtype not in (torch.bfloat16, torch.float16):
        return None
    world = dist.get_world_size(group)
    if world <= 1:
        return None
    bsz, s_local, h_total, dim = query.shape
    counts = _resolve_uneven_heads(world, h_total)
    if counts is None:
        return None
    rank = dist.get_rank(group)
    starts = []
    cursor = 0
    for c in counts:
        starts.append(cursor)
        cursor += c
    h_r = counts[rank]
    packed = getattr(attn_metadata, "packed_padding", None)
    if packed is None:
        return None
    if (
        packed.q_length > s_local * world
        or packed.q_length <= 0
        or int(packed.kv_length) != int(packed.q_length)
    ):
        return None
    gate_input = extra.get("gate_compress")
    if gate_input is not None:
        if not isinstance(gate_input, torch.Tensor) or tuple(gate_input.shape) != tuple(query.shape):
            return None
    gate_ready_event = extra.get("_gate_compress_ready_event")
    effective_impl, effective_backend, _ = attention.effective_attention()
    if effective_backend is None or effective_backend.get_name() != "FASTVIDEO_VSA":
        return None
    if not _UNEVEN_LOGGED:
        _UNEVEN_LOGGED = True
        logger.warning(
            "FastH3 uneven-head attention active: world=%d heads=%d counts=%s rank=%d h_r=%d s_local=%d s_global=%d",
            world, h_total, counts, rank, h_r, s_local, s_local * world,
        )
    compute = torch.npu.current_stream(query.device)
    comm = _get_comm_stream(query.device)
    input_ready = torch.npu.Event()
    input_ready.record(compute)
    send_shape = (s_local * h_total, dim)
    recv_shape = (world * s_local * h_r, dim)
    send_buf, = _get_uneven_buffers(query.device, send_shape, query.dtype, comm, 1)
    recv_q, recv_k, recv_v, recv_g = _get_uneven_buffers(query.device, recv_shape, query.dtype, comm, 4)
    rev_buf = send_buf
    in_splits = [s_local * c for c in counts]
    out_splits = [s_local * h_r] * world
    offsets = []
    cursor = 0
    for c in counts:
        offsets.append(cursor)
        cursor += s_local * c

    def copy_send(src: torch.Tensor, dst: torch.Tensor) -> None:
        src0 = src[0]
        for d, c in enumerate(counts):
            st = starts[d]
            off = offsets[d]
            n = s_local * c
            dst[off : off + n].view(s_local, c, dim).copy_(src0[:, st : st + c, :])

    def fwd_a2a(send_flat: torch.Tensor, recv_flat: torch.Tensor) -> torch.Tensor:
        dist.all_to_all_single(
            recv_flat,
            send_flat,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits,
            group=group,
        )
        return recv_flat.view(1, world * s_local, h_r, dim)

    keepalive = [query, key, value, gate_input]
    with torch.npu.stream(comm):
        comm.wait_event(input_ready)
        copy_send(query, send_buf)
        rq = fwd_a2a(send_buf, recv_q)
        copy_send(key, send_buf)
        rk = fwd_a2a(send_buf, recv_k)
        copy_send(value, send_buf)
        rv = fwd_a2a(send_buf, recv_v)
        ev_qkv = torch.npu.Event()
        ev_qkv.record(comm)
        rg = None
        ev_gate = None
        if gate_input is not None:
            if gate_ready_event is not None:
                comm.wait_event(gate_ready_event)
            copy_send(gate_input, send_buf)
            rg = fwd_a2a(send_buf, recv_g)
            ev_gate = torch.npu.Event()
            ev_gate.record(comm)
    compute.wait_event(ev_qkv)
    extra_c = dict(extra)
    extra_c.pop("_gate_compress_ready_event", None)
    if rg is not None:
        extra_c["gate_compress"] = rg
        if ev_gate is not None:
            extra_c["_gate_compress_done_event"] = ev_gate
    else:
        extra_c.pop("gate_compress", None)
        extra_c.pop("_gate_compress_done_event", None)
    meta_c = replace(attn_metadata, extra=extra_c)
    out_c = effective_impl.forward(rq, rk, rv, meta_c)
    ev_out = torch.npu.Event()
    ev_out.record(compute)
    rev_in = out_c.reshape(-1, dim)
    rev_in_splits = [s_local * h_r] * world
    rev_out_splits = [s_local * c for c in counts]
    with torch.npu.stream(comm):
        comm.wait_event(ev_out)
        dist.all_to_all_single(
            rev_buf,
            rev_in,
            output_split_sizes=rev_out_splits,
            input_split_sizes=rev_in_splits,
            group=group,
        )
        ev_ret = torch.npu.Event()
        ev_ret.record(comm)
    compute.wait_event(ev_ret)
    out_view = torch.empty((bsz, s_local, h_total, dim), device=query.device, dtype=query.dtype)
    off = 0
    for r, c in enumerate(counts):
        n = s_local * c
        st = starts[r]
        out_view[0, :, st : st + c, :].copy_(rev_buf[off : off + n].view(s_local, c, dim))
        off += n
    keepalive.extend([out_c, rq, rk, rv, rg, send_buf, recv_q, recv_k, recv_v, recv_g, rev_buf])
    _ = keepalive, meta_c
    return out_view


def maybe_run_uneven_chunk_attention(
    attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata,
    strategy,
    prepared=None,
):
    """Uneven-head Ulysses attention with two overlapped head chunks per rank.

    Ranks own device-frequency-balanced head counts (e.g. 14/15/12/15). Each
    rank splits its own heads into two chunks; forward and reverse all-to-all
    collectives are ragged across ranks. Layout copies run on the compute
    stream (overlapping the chunk-0 collectives) so the comm stream only issues
    collectives, keeping chunk-1/reverse traffic off the BSA bandwidth window.
    """
    global _UNEVEN_LOGGED
    if os.environ.get("FASTH3_UNEVEN_HEADS", "").strip() in ("", "0"):
        return None
    if strategy is None or not getattr(strategy, "enabled", False) or getattr(strategy, "name", "") != "ulysses":
        return None
    sp_group = getattr(strategy, "_sp_group", None)
    group = getattr(strategy, "_ulysses_pg", None)
    if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
        return None
    if getattr(strategy, "_ulysses_a2a_permute", False):
        return None
    if attn_metadata is None:
        return None
    extra = getattr(attn_metadata, "extra", None)
    if not isinstance(extra, dict) or "vsa_h3_prefix_segments" not in extra or "vsa_h3_sparsity" not in extra:
        return None
    if getattr(attn_metadata, "video_layout", None) is None:
        return None
    if int(extra.get("vsa_h3_tile_size", 64)) not in (64, 128):
        return None
    if getattr(attn_metadata, "attn_mask", None) is not None:
        return None
    if getattr(attn_metadata, "joint_query", None) is not None or getattr(attn_metadata, "joint_key", None) is not None:
        return None
    if getattr(attn_metadata, "full_attn_spans", None) is not None or getattr(attn_metadata, "query_ranges", None) is not None:
        return None
    if extra.get("minimax_h3_reference_kv_post_parallel") is not None:
        return None
    if query.ndim != 4 or key.shape != query.shape or value.shape != query.shape:
        return None
    if query.shape[0] != 1 or query.device.type != "npu":
        return None
    if query.dtype not in (torch.bfloat16, torch.float16):
        return None
    world = dist.get_world_size(group)
    if world <= 1:
        return None
    if getattr(sp_group, "ulysses_world_size", world) != world:
        return None
    bsz, s_local, h_total, dim = query.shape
    plan = _resolve_uneven_plan(world, h_total)
    if plan is None:
        return None
    counts, starts, chunk_sizes = plan
    rank = dist.get_rank(group)
    own_c0, own_c1 = chunk_sizes[0][rank], chunk_sizes[1][rank]
    packed = getattr(attn_metadata, "packed_padding", None)
    if packed is None:
        return None
    if (
        packed.q_length > s_local * world
        or packed.q_length <= 0
        or int(packed.kv_length) != int(packed.q_length)
    ):
        return None
    gate_input = extra.get("gate_compress")
    if gate_input is not None:
        if not isinstance(gate_input, torch.Tensor) or tuple(gate_input.shape) != tuple(query.shape):
            return None
    gate_ready_event = extra.get("_gate_compress_ready_event")
    effective_impl, effective_backend, _ = attention.effective_attention()
    if effective_backend is None or effective_backend.get_name() != "FASTVIDEO_VSA":
        return None
    defer_gate = (
        os.environ.get("FASTH3_DEFER_GATE", "0") == "1"
        and gate_input is not None
        and query.dtype == torch.bfloat16
        and dim == 128
        and len(set(int(c) for c in counts)) == 1
        and all(int(chunk_sizes[0][d]) == int(chunk_sizes[0][0]) for d in range(world))
        and all(int(chunk_sizes[1][d]) == int(chunk_sizes[1][0]) for d in range(world))
    )
    if not _UNEVEN_LOGGED:
        _UNEVEN_LOGGED = True
        logger.warning(
            "FastH3 uneven-chunk attention active: world=%d heads=%d counts=%s chunks=%s "
            "rank=%d own=%s s_local=%d defer_gate=%s",
            world, h_total, counts, chunk_sizes, rank, (own_c0, own_c1), s_local, defer_gate,
        )


    compute = torch.npu.current_stream(query.device)
    comm = _get_comm_stream(query.device)
    keepalive = []
    meta_key = (
        str(query.device), world, group, s_local, h_total, dim,
        tuple(counts), tuple(tuple(x) for x in chunk_sizes),
    )
    prefetch_state = getattr(attention, "_h3_qkv_prefetch", None)
    prefetched = {}
    if prefetch_state is not None:
        setattr(attention, "_h3_qkv_prefetch", None)
        if prefetch_state.get("meta") == meta_key:
            prefetched = prefetch_state.get("chunks", {})
            keepalive.extend(prefetch_state.get("keepalive", ()))

    C0 = max(int(v) for v in chunk_sizes[0])
    C1 = max(int(v) for v in chunk_sizes[1])

    def get_send(kind: str, chunk_idx: int):
        slot = {"q": 0, "k": 2, "v": 4, "g": 6}[kind] + chunk_idx
        C = C0 if chunk_idx == 0 else C1
        rows = world * s_local * C
        return _get_uneven_send_buffer(query.device, (rows, dim), query.dtype, comm, slot)

    prep = {}
    send_q0 = send_v0 = None
    if "q" not in prefetched:
        send_q0 = get_send("q", 0)
        _uneven_copy_to_send(query, send_q0, starts, chunk_sizes, 0, world, s_local, dim)
        prep["q0"] = torch.npu.Event()
        prep["q0"].record(compute)
    if "v" not in prefetched:
        send_v0 = get_send("v", 0)
        _uneven_copy_to_send(value, send_v0, starts, chunk_sizes, 0, world, s_local, dim)
        prep["v0"] = torch.npu.Event()
        prep["v0"].record(compute)
    send_k0 = get_send("k", 0)
    _uneven_copy_to_send(key, send_k0, starts, chunk_sizes, 0, world, s_local, dim)
    prep["k0"] = torch.npu.Event()
    prep["k0"].record(compute)
    send_q1 = get_send("q", 1)
    _uneven_copy_to_send(query, send_q1, starts, chunk_sizes, 1, world, s_local, dim)
    send_k1 = get_send("k", 1)
    _uneven_copy_to_send(key, send_k1, starts, chunk_sizes, 1, world, s_local, dim)
    send_v1 = get_send("v", 1)
    _uneven_copy_to_send(value, send_v1, starts, chunk_sizes, 1, world, s_local, dim)
    prep["qkv1"] = torch.npu.Event()
    prep["qkv1"].record(compute)

    send_g0 = send_g1 = None
    ev_g0 = ev_g1 = None
    if gate_input is not None and not defer_gate:
        if gate_input.ndim == 3:
            gate_input = gate_input.unsqueeze(0)
        if gate_ready_event is not None:
            compute.wait_event(gate_ready_event)
        send_g0 = get_send("g", 0)
        _uneven_copy_to_send(gate_input, send_g0, starts, chunk_sizes, 0, world, s_local, dim)
        ev_g0 = torch.npu.Event()
        ev_g0.record(compute)
        send_g1 = get_send("g", 1)
        _uneven_copy_to_send(gate_input, send_g1, starts, chunk_sizes, 1, world, s_local, dim)
        ev_g1 = torch.npu.Event()
        ev_g1.record(compute)

    rq0 = prefetched["q"][0][:, :, :own_c0, :] if "q" in prefetched else None
    rv0 = prefetched["v"][0][:, :, :own_c0, :] if "v" in prefetched else None
    rg0 = rg1 = None
    ev_gate0 = ev_gate1 = None
    with torch.npu.stream(comm):
        if rq0 is None:
            comm.wait_event(prep["q0"])
            rq0_full, rec = _uneven_fwd_a2a(
                send_q0, own_c0, chunk_sizes, 0, world, s_local, dim, group,
                query.device, query.dtype,
            )
            rq0 = rq0_full[:, :, :own_c0, :]
            keepalive.append(rec)
        if rv0 is None:
            comm.wait_event(prep["v0"])
            rv0_full, rec = _uneven_fwd_a2a(
                send_v0, own_c0, chunk_sizes, 0, world, s_local, dim, group,
                query.device, query.dtype,
            )
            rv0 = rv0_full[:, :, :own_c0, :]
            keepalive.append(rec)
        comm.wait_event(prep["k0"])
        rk0_full, rec_k0 = _uneven_fwd_a2a(
            send_k0, own_c0, chunk_sizes, 0, world, s_local, dim, group,
            query.device, query.dtype,
        )
        rk0 = rk0_full[:, :, :own_c0, :]
        keepalive.append(rec_k0)
        ev_qkv0 = torch.npu.Event()
        ev_qkv0.record(comm)

        comm.wait_event(prep["qkv1"])
        rq1_full, rec_q1 = _uneven_fwd_a2a(
            send_q1, own_c1, chunk_sizes, 1, world, s_local, dim, group,
            query.device, query.dtype,
        )
        rq1 = rq1_full[:, :, :own_c1, :]
        keepalive.append(rec_q1)
        rk1_full, rec_k1 = _uneven_fwd_a2a(
            send_k1, own_c1, chunk_sizes, 1, world, s_local, dim, group,
            query.device, query.dtype,
        )
        rk1 = rk1_full[:, :, :own_c1, :]
        keepalive.append(rec_k1)
        rv1_full, rec_v1 = _uneven_fwd_a2a(
            send_v1, own_c1, chunk_sizes, 1, world, s_local, dim, group,
            query.device, query.dtype,
        )
        rv1 = rv1_full[:, :, :own_c1, :]
        keepalive.append(rec_v1)
        ev_qkv1 = torch.npu.Event()
        ev_qkv1.record(comm)

        if send_g0 is not None:
            comm.wait_event(ev_g0)
            rg0_full, rec_g0 = _uneven_fwd_a2a(
                send_g0, own_c0, chunk_sizes, 0, world, s_local, dim, group,
                query.device, query.dtype,
            )
            rg0 = rg0_full[:, :, :own_c0, :].contiguous()
            keepalive.append(rec_g0)
            ev_gate0 = torch.npu.Event()
            ev_gate0.record(comm)
            comm.wait_event(ev_g1)
            rg1_full, rec_g1 = _uneven_fwd_a2a(
                send_g1, own_c1, chunk_sizes, 1, world, s_local, dim, group,
                query.device, query.dtype,
            )
            rg1 = rg1_full[:, :, :own_c1, :].contiguous()
            keepalive.append(rec_g1)
            ev_gate1 = torch.npu.Event()
            ev_gate1.record(comm)

    keepalive.extend([
        query, key, value, gate_input, send_q0, send_v0, send_k0, send_q1, send_k1,
        send_v1, send_g0, send_g1, rq0, rk0, rv0, rq1, rk1, rv1, rg0, rg1,
    ])

    def build_meta(rg, ev_gate):
        extra_c = dict(extra)
        extra_c.pop("_gate_compress_ready_event", None)
        if defer_gate:
            extra_c.pop("gate_compress", None)
            extra_c.pop("_gate_compress_done_event", None)
            extra_c["_vsa_defer_gate"] = True
        elif rg is not None:
            extra_c["gate_compress"] = rg
            if ev_gate is not None:
                extra_c["_gate_compress_done_event"] = ev_gate
        else:
            extra_c.pop("gate_compress", None)
            extra_c.pop("_gate_compress_done_event", None)
        return replace(attn_metadata, extra=extra_c)

    meta0 = build_meta(rg0, ev_gate0)
    meta1 = build_meta(rg1, ev_gate1)
    comp0 = comp1 = None
    untile_ref = None
    block_size_ref = 128
    compute.wait_event(ev_qkv0)
    out0 = effective_impl.forward(rq0, rk0, rv0, meta0)
    if defer_gate:
        comp0 = getattr(effective_impl, "_h3_deferred_compressed", None)
        setattr(effective_impl, "_h3_deferred_compressed", None)
        untile_ref = getattr(effective_impl, "_h3_deferred_untile", None)
        block_size_ref = int(getattr(effective_impl, "_h3_deferred_block_size", 128))
        keepalive.append(comp0)
    ev_out0 = torch.npu.Event()
    ev_out0.record(compute)
    keepalive.append(out0)
    with torch.npu.stream(comm):
        comm.wait_event(ev_out0)
        recv_rev0 = _uneven_rev_a2a(
            out0, own_c0, chunk_sizes, 0, world, s_local, dim, group,
            query.device, query.dtype,
        )
        ev_rev0 = torch.npu.Event()
        ev_rev0.record(comm)
    keepalive.append(recv_rev0)

    compute.wait_event(ev_qkv1)
    out1 = effective_impl.forward(rq1, rk1, rv1, meta1)
    if defer_gate:
        comp1 = getattr(effective_impl, "_h3_deferred_compressed", None)
        setattr(effective_impl, "_h3_deferred_compressed", None)
        keepalive.append(comp1)
        local_comp = torch.cat([comp0, comp1], dim=1).contiguous()
        ev_comp = torch.npu.Event()
        ev_comp.record(compute)
        keepalive.append(local_comp)
    ev_out1 = torch.npu.Event()
    ev_out1.record(compute)
    keepalive.append(out1)
    with torch.npu.stream(comm):
        comm.wait_event(ev_out1)
        recv_rev1 = _uneven_rev_a2a(
            out1, own_c1, chunk_sizes, 1, world, s_local, dim, group,
            query.device, query.dtype,
        )
        ev_rev1 = torch.npu.Event()
        ev_rev1.record(comm)
    keepalive.append(recv_rev1)

    gathered = out_flat = block_idx = None
    nb = 0
    max_h = max(int(c) for c in counts)
    if defer_gate:
        nb = int(local_comp.shape[2])
        h_local = int(local_comp.shape[1])
        padded_comp = torch.zeros((1, max_h, nb, dim), device=query.device, dtype=local_comp.dtype)
        padded_comp[:, :h_local].copy_(local_comp)
        ev_comp = torch.npu.Event()
        ev_comp.record(compute)
        keepalive.append(padded_comp)
        out_flat = torch.empty((world * max_h * nb * dim,), device=query.device, dtype=local_comp.dtype)
        with torch.npu.stream(comm):
            comm.wait_event(ev_comp)
            dist.all_gather_into_tensor(out_flat, padded_comp.view(-1), group=group)
            ev_gather = torch.npu.Event()
            ev_gather.record(comm)
        gathered = out_flat.view(world, max_h, nb, dim)
        block_idx = _get_deferred_block_index(
            query.device, rank, s_local, int(packed.q_length), untile_ref, block_size_ref
        )
        keepalive.extend([out_flat, gathered, block_idx])

    out_view = torch.empty((bsz, s_local, h_total, dim), device=query.device, dtype=query.dtype)
    compute.wait_event(ev_rev0)
    _uneven_materialize(recv_rev0, out_view, starts, chunk_sizes, 0, world, s_local, dim)
    compute.wait_event(ev_rev1)
    _uneven_materialize(recv_rev1, out_view, starts, chunk_sizes, 1, world, s_local, dim)
    if defer_gate:
        if gate_input.ndim == 3:
            gate_input = gate_input.unsqueeze(0)
        if gate_ready_event is not None:
            compute.wait_event(gate_ready_event)
        compute.wait_event(ev_gather)
        full_comp = torch.empty((1, h_total, nb, dim), device=query.device, dtype=local_comp.dtype)
        for r in range(world):
            c = int(counts[r])
            if c > 0:
                st = starts[r]
                full_comp[0, st : st + c].copy_(gathered[r, :c])
        keepalive.append(full_comp)
        _deferred_gate_residual(
            out_view, gate_input, full_comp, block_idx,
            rank, s_local, int(packed.q_length), h_total, nb,
        )
    _ = keepalive, meta0, meta1
    return out_view


def install_head_chunk_overlap_hook(attention_cls) -> None:
    if getattr(attention_cls._forward_impl, "_h3_head_chunk_hooked", False):
        return
    original = attention_cls._forward_impl

    def _forward_impl_with_head_chunk(self, query, key, value, attn_metadata=None):
        strategy = self._get_active_parallel_strategy()
        prepared = getattr(self, "_h3_uneven_prepared_qk", None)
        if prepared is not None:
            setattr(self, "_h3_uneven_prepared_qk", None)
        if os.environ.get("FASTH3_UNEVEN_HEADS", "").strip() not in ("", "0"):
            result = maybe_run_uneven_chunk_attention(
                self, query, key, value, attn_metadata, strategy, prepared=prepared
            )
            if result is not None:
                return result
        if prepared is not None:
            try:
                from vllm_omni.diffusion.attention.ops.h3_fused_qk_norm_rope import _norm_rope_one

                if query.ndim == 4 and query.shape[0] == 1:
                    qn = _norm_rope_one(
                        query[0], prepared["qw"], prepared["rope"], prepared["eps"], 64, 2
                    ).unsqueeze(0)
                    kn = _norm_rope_one(
                        key[0], prepared["kw"], prepared["rope"], prepared["eps"], 64, 2
                    ).unsqueeze(0)
                    query, key = qn, kn
            except Exception:
                pass
        if os.environ.get("FASTH3_HEAD_CHUNK_OVERLAP", "0") == "1":
            result = maybe_run_head_chunk_attention(self, query, key, value, attn_metadata, strategy)
            if result is not None:
                return result
        return original(self, query, key, value, attn_metadata)

    _forward_impl_with_head_chunk._h3_head_chunk_hooked = True
    attention_cls._forward_impl = _forward_impl_with_head_chunk
