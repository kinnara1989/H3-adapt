# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VSA prefix routing, tile layout, and learned compression gate."""

from __future__ import annotations

import functools
import math
import os

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import (
    FastVideoVSAImpl,
    _get_gate_compress,
)
from vllm_omni.diffusion.attention.ops.block_sparse import (
    _bsa_inner_precise,
    block_sparse_attn_bshd,
    build_prefix_dense_block_map,
    mean_pool_tiles,
    resolve_block_sparse_provider,
)
from vllm_omni.diffusion.attention.ops.video_tiles import (
    construct_variable_block_sizes,
    get_non_pad_index,
    get_tile_partition_indices,
)

logger = init_logger(__name__)


def _h3_tile_order() -> str:
    return os.environ.get("FASTH3_TILE_ORDER", "thw").strip().lower()


@functools.lru_cache(maxsize=32)
def _get_h3_tile_metadata(
    prefix_segments: tuple[int, ...],
    video_shape: tuple[int, int, int],
    device: torch.device,
    tile_order: str = "thw",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Official FastVideo H3 geometry: pure prefix chunks + 3-D video tiles."""
    block_size = (4, 4, 4)
    block_elements = 64
    prefix_len = sum(prefix_segments)
    prefix_sizes: list[int] = []
    for segment in prefix_segments:
        full, remainder = divmod(segment, block_elements)
        prefix_sizes.extend([block_elements] * full)
        if remainder:
            prefix_sizes.append(remainder)

    if tile_order in ("twh", "t,w,h"):
        t_size, h_size, w_size = video_shape
        tile_t, tile_h, tile_w = block_size
        nt = math.ceil(t_size / tile_t)
        nh = math.ceil(h_size / tile_h)
        nw = math.ceil(w_size / tile_w)
        indices = torch.arange(t_size * h_size * w_size, device=device, dtype=torch.long).reshape(
            t_size, h_size, w_size
        )
        all_sizes = construct_variable_block_sizes(video_shape, block_size, device).view(nt, nh, nw)
        tiles = []
        sizes_list = []
        for tt in range(nt):
            t0, t1 = tt * tile_t, min((tt + 1) * tile_t, t_size)
            for ww in range(nw):
                w0, w1 = ww * tile_w, min((ww + 1) * tile_w, w_size)
                for hh in range(nh):
                    h0, h1 = hh * tile_h, min((hh + 1) * tile_h, h_size)
                    tiles.append(indices[t0:t1, h0:h1, w0:w1].flatten())
                    sizes_list.append(all_sizes[tt, hh, ww])
        video_indices = torch.cat(tiles, dim=0) + prefix_len
        video_sizes = torch.stack(sizes_list).to(torch.int32)
    else:
        video_indices = get_tile_partition_indices(video_shape, block_size, device) + prefix_len
        video_sizes = construct_variable_block_sizes(video_shape, block_size, device)
    partition = torch.cat([torch.arange(prefix_len, device=device, dtype=torch.long), video_indices])
    sizes = torch.cat([torch.tensor(prefix_sizes, device=device, dtype=torch.int32), video_sizes.to(torch.int32)])
    non_pad = get_non_pad_index(sizes, block_elements)
    untile = non_pad[torch.argsort(partition)]
    total = prefix_len + math.prod(video_shape)
    if int(sizes.sum()) != total or untile.numel() != total:
        raise ValueError(
            f"invalid H3 VSA geometry: prefix={prefix_segments}, video={video_shape}, "
            f"sizes_sum={int(sizes.sum())}, total={total}"
        )
    return partition, sizes, non_pad, untile, len(prefix_sizes), int(video_sizes.numel())


@functools.lru_cache(maxsize=32)
def _get_h3_tile128_npu_indices(
    prefix_segments: tuple[int, ...],
    regions: tuple[tuple[int, tuple[int, int, int]], ...],
    device: torch.device,
):
    """Cache static tile128 NPU gather/pad/block metadata per layout."""
    partition, sizes, non_pad, untile, prefix_blocks, spans = _get_h3_multiregion_tile_metadata(
        prefix_segments, regions, device
    )
    logical_blocks = int(sizes.numel())
    pair_pad = logical_blocks % 2
    kernel_blocks = logical_blocks + pair_pad
    total_tiled = kernel_blocks * 128
    full_index = torch.zeros(total_tiled, device=device, dtype=torch.int64)
    full_index[non_pad] = partition
    pad_mask = torch.ones(total_tiled, device=device, dtype=torch.bool)
    pad_mask[non_pad] = False
    has_pad = total_tiled != int(non_pad.numel())
    block_sizes = torch.zeros(kernel_blocks, device=device, dtype=torch.int32)
    block_sizes[:logical_blocks] = sizes.to(torch.int32)
    sizes_f = sizes.to(torch.float32).view(1, 1, -1, 1).clamp_min(1)
    return (
        partition, sizes, non_pad, untile, prefix_blocks, spans,
        full_index, pad_mask, has_pad, block_sizes, sizes_f,
        logical_blocks, pair_pad, kernel_blocks, total_tiled,
    )


def _get_h3_layout(
    attn_metadata: AttentionMetadata | None,
) -> tuple[tuple[int, ...], tuple[int, int, int], int] | None:
    if attn_metadata is None or attn_metadata.video_layout is None:
        return None
    prefix = attn_metadata.extra.get("vsa_h3_prefix_segments")
    if not isinstance(prefix, (tuple, list)):
        return None
    target = next(
        (span for span in reversed(attn_metadata.video_layout.video_spans) if span.role == "target"),
        None,
    )
    if target is None:
        return None
    return tuple(int(x) for x in prefix if int(x) > 0), target.latent_grid, target.start


@functools.lru_cache(maxsize=128)
def _h3_p2_factor_shapes(block_size: int) -> tuple[tuple[int, int, int], ...]:
    out = []
    for a in range(1, block_size + 1):
        if block_size % a:
            continue
        for b in range(1, block_size + 1):
            if block_size % (a * b):
                continue
            c = block_size // (a * b)
            out.append((a, b, c))
    return tuple(out)


def _h3_p2_best_tile_shape(shape: tuple[int, int, int], block_size: int) -> tuple[tuple[int, int, int], bool]:
    t, h, w = (int(shape[0]), int(shape[1]), int(shape[2]))
    rem_tile = _h3_p2_residual_shape(h, w, block_size)
    rem_blocks_per_t = math.ceil(h / rem_tile[1]) * math.ceil(w / rem_tile[2])
    best = None
    for shape_try in _h3_p2_factor_shapes(block_size):
        a, b, c = shape_try
        spatial = math.ceil(h / b) * math.ceil(w / c)
        rem = t % a
        nb = (t // a) * spatial + (rem * rem_blocks_per_t if rem else 0)
        key = (nb, -a, -b)
        if best is None or key < best[0]:
            best = (key, shape_try)
    assert best is not None
    return best[1], True


def _h3_p2_residual_shape(h: int, w: int, block_size: int) -> tuple[int, int, int]:
    best = None
    for a, b, c in _h3_p2_factor_shapes(block_size):
        if a != 1:
            continue
        nb = math.ceil(h / b) * math.ceil(w / c)
        if best is None or nb < best[0]:
            best = (nb, (a, b, c))
    assert best is not None
    return best[1]


@functools.lru_cache(maxsize=32)
def _get_h3_multiregion_tile_metadata(
    prefix_segments: tuple[int, ...],
    regions: tuple[tuple[int, tuple[int, int, int]], ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, tuple[tuple[int, int], ...]]:
    """P2 layout: dense modality chunks first, then each independently tiled video.

    Reference images stay dense. Video spans come from packed Ref2VA metadata,
    so audio/video references may be interleaved in their original input order.
    """
    shape_env = os.environ.get("FASTH3_P2_TILE_SHAPE", "4,4,8")
    if shape_env in ("4,4,8", ""):
        tile_shape = (4, 4, 8)
    elif shape_env == "auto":
        tile_shape = None
    else:
        try:
            tile_shape = tuple(int(v) for v in shape_env.split(","))
        except ValueError as exc:
            raise ValueError(f"invalid FASTH3_P2_TILE_SHAPE {shape_env!r}") from exc
        if len(tile_shape) != 3 or math.prod(tile_shape) != 128 or any(v <= 0 for v in tile_shape):
            raise ValueError(f"FASTH3_P2_TILE_SHAPE must be three positive ints with product 128, got {shape_env!r}")
    block_size = 128
    if not regions or regions[-1][0] != sum(prefix_segments):
        raise ValueError("P2 video regions must end with the target at the prefix boundary")
    intervals = [(start, start + math.prod(shape)) for start, shape in regions]
    if any(start < 0 or any(d <= 0 for d in shape) for start, shape in regions):
        raise ValueError("P2 video regions require nonnegative offsets and positive grids")
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("P2 video regions must be ordered and non-overlapping")
    dense_indices, dense_sizes = [], []
    cursor = 0
    for length in prefix_segments:
        end = cursor + length
        remaining = [(cursor, end)]
        for video_start, video_end in intervals[:-1]:
            remaining = [
                piece
                for start, stop in remaining
                for piece in ((start, min(stop, video_start)), (max(start, video_end), stop))
                if piece[0] < piece[1]
            ]
        for start, stop in remaining:
            dense_indices.append(torch.arange(start, stop, device=device, dtype=torch.long))
            dense_sizes.extend(min(block_size, stop - pos) for pos in range(start, stop, block_size))
        cursor = end
    partitions = dense_indices
    size_parts = [torch.tensor(dense_sizes, device=device, dtype=torch.int32)]
    block_cursor = len(dense_sizes)
    spans = []
    for start, shape in regions:
        if shape_env == "auto":
            base_shape, use_hybrid = _h3_p2_best_tile_shape(shape, block_size)
        else:
            base_shape = tile_shape
            use_hybrid = True
        t_total, h, w = (int(shape[0]), int(shape[1]), int(shape[2]))
        base_t = int(base_shape[0])
        if use_hybrid and t_total % base_t and block_size == 128:
            full_t = (t_total // base_t) * base_t
            rem_t = t_total - full_t
            if full_t > 0:
                parts_idx = [get_tile_partition_indices((full_t, h, w), base_shape, device) + start]
                size_parts_region = [
                    construct_variable_block_sizes((full_t, h, w), base_shape, device).to(torch.int32)
                ]
            else:
                parts_idx = []
                size_parts_region = []
            # Residual temporal slab: keep one temporal coordinate per block so
            # edge padding does not multiply across spatial tiles.
            rem_shape = _h3_p2_residual_shape(h, w, block_size)
            if rem_t > 0:
                rem_offset = start + full_t * h * w
                parts_idx.append(get_tile_partition_indices((rem_t, h, w), rem_shape, device) + rem_offset)
                size_parts_region.append(
                    construct_variable_block_sizes((rem_t, h, w), rem_shape, device).to(torch.int32)
                )
            parts_idx = torch.cat(parts_idx)
            region_sizes = torch.cat(size_parts_region)
            partitions.append(parts_idx)
            size_parts.append(region_sizes)
            spans.append((block_cursor, block_cursor + int(region_sizes.numel())))
            block_cursor += int(region_sizes.numel())
            continue
        partitions.append(get_tile_partition_indices(shape, base_shape, device) + start)
        sizes = construct_variable_block_sizes(shape, base_shape, device).to(torch.int32)
        size_parts.append(sizes)
        spans.append((block_cursor, block_cursor + sizes.numel()))
        block_cursor += sizes.numel()
    partition, sizes = torch.cat(partitions), torch.cat(size_parts)
    total = intervals[-1][1]
    if partition.numel() != total or not torch.equal(partition.sort().values, torch.arange(total, device=device)):
        raise ValueError("P2 geometry must cover every packed row exactly once")
    non_pad = get_non_pad_index(sizes, block_size)
    return partition, sizes, non_pad, non_pad[torch.argsort(partition)], len(dense_sizes), tuple(spans)


def _build_h3_region_block_map(
    scores: torch.Tensor,
    prefix_blocks: int,
    spans: tuple[tuple[int, int], ...],
    keep_rates: tuple[float, ...],
    *,
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """Dense prefix queries/keys, with an independent top-k budget per video."""
    mask = torch.zeros_like(scores, dtype=dtype)
    fill = True if dtype == torch.bool else 1
    for (start, end), rate in zip(spans, keep_rates, strict=True):
        count = max(1, min(math.ceil(rate * (end - start)), end - start))
        # Only the index set is used for scatter; unsorted top-k avoids the
        # O(k log k) index sort and is bit-identical as a boolean mask.
        indices = scores[..., start:end].topk(count, dim=-1, sorted=False).indices + start
        mask.scatter_(-1, indices, fill)
    mask[..., :prefix_blocks] = fill
    mask[..., :prefix_blocks, :] = fill
    return mask


@functools.lru_cache(maxsize=32)
def _get_h3_npu_tile64_indices(
    prefix_segments: tuple[int, ...],
    video_shape: tuple[int, int, int],
    device: torch.device,
    tile_order: str = "thw",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache static NPU tile64 gather/pad metadata (shape depends only on layout)."""
    partition, sizes, non_pad, _untile, _prefix_blocks, _video_blocks = _get_h3_tile_metadata(
        prefix_segments, video_shape, device, tile_order
    )
    logical_blocks = int(sizes.numel())
    pair_pad = logical_blocks % 2
    kernel_blocks = logical_blocks + pair_pad
    total_tiled = kernel_blocks * 64
    full_index = torch.zeros(total_tiled, device=device, dtype=torch.int64)
    full_index[non_pad] = partition
    pad_mask = torch.ones(total_tiled, device=device, dtype=torch.bool)
    pad_mask[non_pad] = False
    # nonzero() runs once per geometry (cached); afterwards pad handling is
    # purely static with no host-device synchronization.
    pad_idx = pad_mask.nonzero().squeeze(1)
    sizes_f = sizes.to(torch.float32).view(1, 1, -1, 1).clamp_min(1)
    # Per-tile valid row counts for the fused transpose/pad/pool kernel; the
    # optional static pair-pad block has 0 valid rows.
    block_sizes = torch.zeros(kernel_blocks, device=device, dtype=torch.int32)
    block_sizes[:logical_blocks] = sizes.to(torch.int32)
    return full_index, pad_idx, sizes_f, block_sizes


class MiniMaxH3VSAImpl(FastVideoVSAImpl):
    """Apply release-specific H3 routing after parallel attention dispatch."""

    _supports_tile64_provider = True

    def _forward_h3(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
        *,
        provider: str,
    ) -> torch.Tensor:
        layout = _get_h3_layout(attn_metadata)
        if layout is None:
            raise ValueError("incomplete VSA-H3 layout metadata")
        prefix_segments, video_shape, target_start = layout
        if sum(prefix_segments) != target_start:
            raise ValueError(f"VSA-H3 prefix segments sum to {sum(prefix_segments)}, target starts at {target_start}")
        expected = target_start + math.prod(video_shape)
        if query.shape[1] != expected:
            raise ValueError(f"VSA-H3 layout has {expected} rows but attention received {query.shape[1]}")
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"VSA-H3 requires fp16/bf16 tensors, got {query.dtype}")
        gate = _get_gate_compress(attn_metadata)
        if gate is not None:
            # H3 pads the packed document to 64 rows, while VSA operates on
            # the valid prefix. Validate/slice before launching attention so a
            # metadata error can never trigger an unsafe dense fallback after
            # an asynchronous custom kernel.
            if gate.shape[0] != query.shape[0] or gate.shape[2:] != query.shape[2:] or gate.shape[1] < query.shape[1]:
                raise ValueError(f"gate_compress shape {gate.shape} cannot cover query shape {query.shape}")
            gate = gate[:, : query.shape[1]]

        block_size = attn_metadata.extra.get("vsa_h3_tile_size", 64)
        sparsity = attn_metadata.extra.get("vsa_h3_sparsity")
        if block_size == 128:
            if attn_metadata.extra.get("vsa_h3_ref_policy") != "p2_multi_region":
                raise ValueError("FastH3 Omni tile 128 requires p2_multi_region routing")
            regions = tuple((span.start, span.latent_grid) for span in attn_metadata.video_layout.video_spans)
            partition, sizes, non_pad, untile, prefix_blocks, spans = _get_h3_multiregion_tile_metadata(
                prefix_segments, regions, query.device
            )
            video_blocks = sum(end - start for start, end in spans)
        elif block_size == 64:
            partition, sizes, non_pad, untile, prefix_blocks, video_blocks = _get_h3_tile_metadata(
                prefix_segments, video_shape, query.device, _h3_tile_order()
            )
            spans = ((prefix_blocks, prefix_blocks + video_blocks),)
        else:
            raise ValueError(f"unsupported VSA-H3 tile size: {block_size}")
        logical_blocks = int(sizes.numel())
        target_shape = (query.shape[0], logical_blocks * block_size, query.shape[2], query.shape[3])
        q_tiled = torch.zeros(target_shape, device=query.device, dtype=query.dtype)
        k_tiled = torch.zeros_like(q_tiled)
        v_tiled = torch.zeros_like(q_tiled)
        q_tiled[:, non_pad] = query[:, partition]
        k_tiled[:, non_pad] = key[:, partition]
        v_tiled[:, non_pad] = value[:, partition]

        q_pool = mean_pool_tiles(q_tiled[:, : logical_blocks * block_size], sizes, block_size=block_size)
        k_pool = mean_pool_tiles(k_tiled[:, : logical_blocks * block_size], sizes, block_size=block_size)
        scores = torch.matmul(q_pool, k_pool.transpose(-2, -1)) * self.softmax_scale
        if sparsity is None and block_size == 64:
            block_map = build_prefix_dense_block_map(scores, prefix_blocks, video_blocks, self.topk)
            topk_by_region = (min(self.topk, video_blocks),)
        else:
            target_rate = 1.0 - float(sparsity)
            ref_rate = attn_metadata.extra.get("vsa_h3_ref_keep_rate")
            # Match upstream's 1 - (1 - ref_keep_rate) rounding in ceil(topk).
            ref_rate = target_rate if ref_rate is None else 1.0 - (1.0 - float(ref_rate))
            rates = (ref_rate,) * (len(spans) - 1) + (target_rate,)
            block_map = _build_h3_region_block_map(scores, prefix_blocks, spans, rates)
            topk_by_region = tuple(
                max(1, min(math.ceil(rate * (end - start)), end - start))
                for (start, end), rate in zip(spans, rates, strict=True)
            )
        logger.info_once(
            "FASTVIDEO_VSA H3 routing: seq_len=%d, prefix_segments=%s, video_shape=%s, "
            "prefix_blocks=%d, video_blocks=%d, video_topk_by_region=%s, logical_blocks=%d",
            query.shape[1],
            prefix_segments,
            video_shape,
            prefix_blocks,
            video_blocks,
            topk_by_region,
            logical_blocks,
        )
        output = block_sparse_attn_bshd(
            q_tiled,
            k_tiled,
            v_tiled,
            block_map,
            sizes,
            self.softmax_scale,
            provider=provider,
            precision=self.precision,
            block_size=block_size,
        )
        logger.info_once(
            "H3 VSA executing provider=%s precision=%s block_size=%d", provider, self.precision, block_size
        )

        if gate is not None:
            gate_tiled = torch.zeros_like(q_tiled[:, : logical_blocks * block_size])
            gate_tiled[:, non_pad] = gate[:, partition]
            v_pool = mean_pool_tiles(v_tiled[:, : logical_blocks * block_size], sizes, block_size=block_size)
            compressed = torch.matmul(torch.softmax(scores, dim=-1), v_pool)
            compressed = compressed.permute(0, 2, 1, 3).to(output.dtype)
            output = (
                output.view(output.shape[0], logical_blocks, block_size, output.shape[2], output.shape[3])
                + compressed.unsqueeze(2)
                * gate_tiled.view(
                    gate_tiled.shape[0], logical_blocks, block_size, gate_tiled.shape[2], gate_tiled.shape[3]
                )
            ).view_as(output)
        return output[:, untile].contiguous()

    def _forward_h3_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """H3 VSA on Ascend NPU: zero-pad + MindIE-SD block-sparse kernel.

        Keeps the packed sequence in BNSD for the kernel, uses ``index_select``
        for the gather/untile steps (AiCore instead of AICPU), and mirrors the
        same tile128 P2 multi-region routing as the CUDA implementation.
        """
        layout = _get_h3_layout(attn_metadata)
        if layout is None:
            raise ValueError("incomplete VSA-H3 layout metadata")
        prefix_segments, video_shape, target_start = layout
        if sum(prefix_segments) != target_start:
            raise ValueError(f"VSA-H3 prefix segments sum to {sum(prefix_segments)}, target starts at {target_start}")
        expected = target_start + math.prod(video_shape)
        if query.shape[1] != expected:
            raise ValueError(f"VSA-H3 layout has {expected} rows but attention received {query.shape[1]}")
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"VSA-H3 requires fp16/bf16 tensors, got {query.dtype}")
        gate = _get_gate_compress(attn_metadata)
        if gate is not None:
            if gate.shape[0] != query.shape[0] or gate.shape[2:] != query.shape[2:] or gate.shape[1] < query.shape[1]:
                raise ValueError(f"gate_compress shape {gate.shape} cannot cover query shape {query.shape}")
            gate = gate[:, : query.shape[1]]
        defer_gate = bool(attn_metadata.extra.get("_vsa_defer_gate"))

        block_size = attn_metadata.extra.get("vsa_h3_tile_size", 64)
        sparsity = attn_metadata.extra.get("vsa_h3_sparsity")
        batch, _, heads, head_dim = query.shape
        if block_size == 128:
            if attn_metadata.extra.get("vsa_h3_ref_policy") != "p2_multi_region":
                raise ValueError("FastH3 Omni tile 128 requires p2_multi_region routing")
            regions = tuple((span.start, span.latent_grid) for span in attn_metadata.video_layout.video_spans)
            (
                partition, sizes, non_pad, untile, prefix_blocks, spans,
                full_index, pad_mask, has_pad, block_sizes, sizes_f,
                logical_blocks, pair_pad, kernel_blocks, total_tiled,
            ) = _get_h3_tile128_npu_indices(prefix_segments, regions, query.device)
            video_blocks = sum(end - start for start, end in spans)
            pad_idx = None
        elif block_size == 64:
            partition, sizes, non_pad, untile, prefix_blocks, video_blocks = _get_h3_tile_metadata(
                prefix_segments, video_shape, query.device, _h3_tile_order()
            )
            spans = ((prefix_blocks, prefix_blocks + video_blocks),)
            logical_blocks = int(sizes.numel())
            pair_pad = logical_blocks % 2
            kernel_blocks = logical_blocks + pair_pad
            total_tiled = kernel_blocks * block_size
            block_sizes = None
            full_index, pad_idx, sizes_f, block_sizes = _get_h3_npu_tile64_indices(
                prefix_segments, video_shape, query.device, _h3_tile_order()
            )
            has_pad = pad_idx.numel() > 0
        else:
            raise ValueError(f"unsupported VSA-H3 tile size: {block_size}")

        fused_layout = block_size in (64, 128) and os.environ.get("FASTH3_FUSED_LAYOUT", "1") == "1"
        q_sum = k_sum = v_sum = None
        if fused_layout:
            from vllm_omni.diffusion.attention.ops.h3_fused_layout import transpose_pad_pool
            if (os.environ.get('FASTH3_FUSED_LAYOUT_V5', '0') == '1'
                    and block_size == 128 and query.dtype == torch.bfloat16 and query.shape[0] == 1
                    and query.is_contiguous()):
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import gather_transpose_pad_pool_v5
                q_bnhd, q_sum = gather_transpose_pad_pool_v5(
                    query, full_index, block_sizes, logical_blocks, block_size, rows=32, head_tile=4
                )
                k_bnhd, k_sum = gather_transpose_pad_pool_v5(
                    key, full_index, block_sizes, logical_blocks, block_size, rows=32, head_tile=4
                )
                v_bnhd, v_sum = gather_transpose_pad_pool_v5(
                    value, full_index, block_sizes, logical_blocks, block_size, rows=32, head_tile=4
                )
            elif (block_size in (64, 128) and query.dtype == torch.bfloat16
                    and os.environ.get('FASTH3_GATHER3', '0') == '1'
                    and query.stride(-1) == 1 and query.stride(2) == 128
                    and key.stride(-1) == 1 and key.stride(2) == 128
                    and value.stride(-1) == 1 and value.stride(2) == 128
                    and query.shape == key.shape == value.shape
                    and query.stride(0) == key.stride(0) == value.stride(0)
                    and query.stride(1) == key.stride(1) == value.stride(1)):
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import gather_transpose_pad_pool3
                q_bnhd, k_bnhd, v_bnhd, q_sum, k_sum, v_sum = gather_transpose_pad_pool3(
                    query, key, value, full_index, block_sizes, logical_blocks, block_size
                )
            elif (block_size in (64, 128) and query.dtype == torch.bfloat16
                    and os.environ.get('FASTH3_POOL3', '1') == '1'):
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import transpose_pad_pool3
                q_bnhd, k_bnhd, v_bnhd, q_sum, k_sum, v_sum = transpose_pad_pool3(
                    query.index_select(1, full_index), key.index_select(1, full_index),
                    value.index_select(1, full_index), block_sizes, logical_blocks, block_size
                )
            elif os.environ.get("FASTH3_GATHER_LAYOUT", "0") == "2":
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import gather_transpose_pad_pool_block
                q_bnhd, q_sum = gather_transpose_pad_pool_block(
                    query, full_index, block_sizes, logical_blocks, block_size, True
                )
                k_bnhd, k_sum = gather_transpose_pad_pool_block(
                    key, full_index, block_sizes, logical_blocks, block_size, True
                )
                v_bnhd, v_sum = gather_transpose_pad_pool_block(
                    value, full_index, block_sizes, logical_blocks, block_size, True
                )
            elif os.environ.get("FASTH3_GATHER_LAYOUT", "0") == "1":
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import gather_transpose_pad_pool
                q_bnhd, q_sum = gather_transpose_pad_pool(
                    query, full_index, block_sizes, logical_blocks, block_size, True
                )
                k_bnhd, k_sum = gather_transpose_pad_pool(
                    key, full_index, block_sizes, logical_blocks, block_size, True
                )
                v_bnhd, v_sum = gather_transpose_pad_pool(
                    value, full_index, block_sizes, logical_blocks, block_size, True
                )
            else:
                q_bnhd, q_sum = transpose_pad_pool(
                    query.index_select(1, full_index), block_sizes, logical_blocks, block_size, True
                )
                k_bnhd, k_sum = transpose_pad_pool(
                    key.index_select(1, full_index), block_sizes, logical_blocks, block_size, True
                )
                v_bnhd, v_sum = transpose_pad_pool(
                    value.index_select(1, full_index), block_sizes, logical_blocks, block_size, True
                )
            q_pool = q_sum / sizes_f
            k_pool = k_sum / sizes_f
        else:
            q_tiled = query.index_select(1, full_index)
            k_tiled = key.index_select(1, full_index)
            v_tiled = value.index_select(1, full_index)
            if has_pad:
                if pad_idx is not None:
                    q_tiled[:, pad_idx] = 0
                    k_tiled[:, pad_idx] = 0
                    v_tiled[:, pad_idx] = 0
                else:
                    q_tiled[:, pad_mask] = 0
                    k_tiled[:, pad_mask] = 0
                    v_tiled[:, pad_mask] = 0

            q_bnhd = q_tiled.permute(0, 2, 1, 3).contiguous()
            k_bnhd = k_tiled.permute(0, 2, 1, 3).contiguous()
            v_bnhd = v_tiled.permute(0, 2, 1, 3).contiguous()

            if block_size != 64:
                sizes_f = sizes.to(torch.float32).view(1, 1, -1, 1).clamp_min(1)
            q_pool = (
                q_bnhd[:, :, : logical_blocks * block_size]
                .view(batch, heads, logical_blocks, block_size, head_dim)
                .to(torch.float32)
                .sum(dim=3)
                / sizes_f
            )
            k_pool = (
                k_bnhd[:, :, : logical_blocks * block_size]
                .view(batch, heads, logical_blocks, block_size, head_dim)
                .to(torch.float32)
                .sum(dim=3)
                / sizes_f
            )
        scores = torch.matmul(q_pool, k_pool.transpose(-2, -1)) * self.softmax_scale

        if sparsity is None and block_size == 64:
            block_map = build_prefix_dense_block_map(scores, prefix_blocks, video_blocks, self.topk)
            topk_by_region = (min(self.topk, video_blocks),)
        else:
            target_rate = 1.0 - float(sparsity)
            ref_rate = attn_metadata.extra.get("vsa_h3_ref_keep_rate")
            ref_rate = target_rate if ref_rate is None else 1.0 - (1.0 - float(ref_rate))
            rates = (ref_rate,) * (len(spans) - 1) + (target_rate,)
            block_map = _build_h3_region_block_map(scores, prefix_blocks, spans, rates, dtype=torch.int8)
            topk_by_region = tuple(
                max(1, min(math.ceil(rate * (end - start)), end - start))
                for (start, end), rate in zip(spans, rates, strict=True)
            )
        if pair_pad:
            pad_value = False if block_map.dtype == torch.bool else 0
            block_map = torch.nn.functional.pad(block_map, (0, 1, 0, 1), value=pad_value)
            # The Ascend BSA kernel spins forever on an empty mask row. Routing
            # guarantees prefix rows and every video row attend >=1 block, so
            # the only possibly empty row is the statically padded last row.
            block_map[..., -1, 0] = True if block_map.dtype == torch.bool else 1

        logger.info_once(
            "FASTVIDEO_VSA H3 NPU routing (zero-pad BSA-%d index_select): seq_len=%d, "
            "prefix_segments=%s, video_shape=%s, prefix_blocks=%d, video_blocks=%d, "
            "video_topk_by_region=%s, logical_blocks=%d, kernel_blocks=%d",
            block_size,
            total_tiled,
            prefix_segments,
            video_shape,
            prefix_blocks,
            video_blocks,
            topk_by_region,
            logical_blocks,
            kernel_blocks,
        )

        try:
            import mindiesd  # noqa: F401
        except ImportError as exc:  # pragma: no cover - platform-dependent
            raise ImportError(
                "FASTVIDEO_VSA on Ascend NPU requires MindIE-SD for its block-sparse attention kernel"
            ) from exc
        block_sparse_mask = block_map if block_map.dtype == torch.int8 else block_map.to(torch.int8)
        if os.environ.get('FASTH3_CAPTURE_DIR'):
            from vllm_omni.diffusion.attention.ops.h3_capture import capture
            capture(block_sparse_mask, sizes, spans, prefix_blocks, topk_by_region,
                    block_size, q_bnhd, k_bnhd, v_bnhd)
        pair_enabled = os.environ.get("FASTH3_BSA_PAIR", "1") == "1" and (
            block_size == 64 or (block_size == 128 and os.environ.get("FASTH3_BSA_PAIR_128", "0") == "1")
        )
        fuse_pair_gate = (
            os.environ.get("FASTH3_FUSED_PAIR_GATE_UNTILE", "0") == "1"
            and pair_enabled
            and gate is not None
            and fused_layout
            and block_size in (64, 128)
            and query.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
        )
        pair_parts = None
        if (os.environ.get('FASTH3_QTRIM') == '1' and block_size == 128 and not pair_enabled
                and query.dtype == torch.bfloat16 and batch == 1 and 0 < heads <= 15 and head_dim == 128
                and math.isclose(self.softmax_scale, 128**-0.5, rel_tol=1e-14) and _bsa_inner_precise() == 4
                and kernel_blocks <= 2048 and all(t.is_contiguous() for t in (q_bnhd,k_bnhd,v_bnhd))):
            from vllm_omni.diffusion.attention.ops.h3_qtrim import qtrim
            out_bnhd = qtrim(q_bnhd, k_bnhd, v_bnhd, block_sparse_mask, sizes, prefix_blocks, sum(topk_by_region))
            logger.info_once('H3 QTrim KV256 active: blocks=%d', kernel_blocks)
        elif (block_size == 128 and query.dtype == torch.bfloat16 and head_dim == 128
                and 2 <= prefix_blocks < logical_blocks and not pair_enabled
                and os.environ.get('FASTH3_PREFIX_BSA', '0') == '1'):
            from vllm_omni.diffusion.attention.ops.h3_prefix_bsa import prefix_bsa
            logger.info_once('H3 prefix BSA active: paired=%s', os.environ.get('FASTH3_PREFIX_BSA_PAIRED', '1'))
            out_bnhd = prefix_bsa(q_bnhd, k_bnhd, v_bnhd, block_sparse_mask,
                                  prefix_blocks, logical_blocks, self.softmax_scale, _bsa_inner_precise(),
                                  paired=os.environ.get('FASTH3_PREFIX_BSA_PAIRED', '1') == '1')
        elif pair_enabled:
            from vllm_omni.diffusion.attention.ops.bsa_pair import paired_block_sparse_attention

            if fuse_pair_gate:
                pair_parts = paired_block_sparse_attention(
                    q_bnhd, k_bnhd, v_bnhd, block_sparse_mask, block_size, self.softmax_scale, return_parts=True
                )
                out_bnhd = None
            else:
                out_bnhd = paired_block_sparse_attention(
                    q_bnhd, k_bnhd, v_bnhd, block_sparse_mask, block_size, self.softmax_scale
                )
        else:
            out_bnhd, _ = torch.ops.mindiesd.block_sparse_attention(
                query=q_bnhd,
                key=k_bnhd,
                value=v_bnhd,
                block_sparse_mask=block_sparse_mask,
                block_shape=[block_size, block_size],
                q_input_layout="BNSD",
                kv_input_layout="BNSD",
                num_key_value_heads=heads,
                scale_value=self.softmax_scale,
                inner_precise=_bsa_inner_precise(),
            )

        if defer_gate and gate is None:
            if fused_layout:
                v_pool = v_sum / sizes_f
            else:
                v_pool = (
                    v_bnhd[:, :, : logical_blocks * block_size]
                    .view(batch, heads, logical_blocks, block_size, head_dim)
                    .to(torch.float32)
                    .sum(dim=3)
                    / sizes_f
                )
            compressed = torch.matmul(torch.softmax(scores, dim=-1), v_pool)
            self._h3_deferred_compressed = compressed.to(torch.bfloat16).contiguous()
            self._h3_deferred_untile = untile
            self._h3_deferred_block_size = int(block_size)
        elif gate is not None:
            _gate_done_ev = attn_metadata.extra.get("_gate_compress_done_event") if attn_metadata is not None else None
            if _gate_done_ev is not None and hasattr(torch, "npu"):
                torch.npu.current_stream().wait_event(_gate_done_ev)
            if fuse_pair_gate and pair_parts is not None:
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import pair_combine_gate_untile
                o_s, lse_s, o_e, lse_e, empty = pair_parts
                compressed = torch.matmul(torch.softmax(scores, dim=-1), v_sum / sizes_f)
                return pair_combine_gate_untile(
                    o_s, o_e, lse_s, lse_e, empty, gate, compressed, untile, block_size
                )
            if (fused_layout and block_size in (64, 128) and gate.dtype == out_bnhd.dtype == torch.bfloat16
                    and os.environ.get("FASTH3_FUSED_GATE_UNTILE", "0") == "1"):
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import gate_untile
                compressed = torch.matmul(torch.softmax(scores, dim=-1), v_sum / sizes_f)
                return gate_untile(out_bnhd, gate, compressed, untile, block_size)
            if fused_layout:
                if os.environ.get("FASTH3_GATHER_LAYOUT", "0") == "1":
                    from vllm_omni.diffusion.attention.ops.h3_fused_layout import gather_transpose_pad_pool
                    gate_bnhd, _ = gather_transpose_pad_pool(
                        gate, full_index, block_sizes, logical_blocks, block_size, False,
                        out_blocks=logical_blocks,
                    )
                else:
                    gate_bnhd, _ = transpose_pad_pool(
                        gate.index_select(1, full_index),
                        block_sizes,
                        logical_blocks,
                        block_size,
                        False,
                        out_blocks=logical_blocks,
                    )
                v_pool = v_sum / sizes_f
            else:
                gate_tiled = gate.index_select(1, full_index)
                if has_pad:
                    if pad_idx is not None:
                        gate_tiled[:, pad_idx] = 0
                    else:
                        gate_tiled[:, pad_mask] = 0
                gate_bnhd = gate_tiled[:, : logical_blocks * block_size].permute(0, 2, 1, 3).contiguous()
                v_pool = (
                    v_bnhd[:, :, : logical_blocks * block_size]
                    .view(batch, heads, logical_blocks, block_size, head_dim)
                    .to(torch.float32)
                    .sum(dim=3)
                    / sizes_f
                )
            compressed = torch.matmul(torch.softmax(scores, dim=-1), v_pool)
            if fused_layout and os.environ.get("FASTH3_FUSED_GATE_RES", "1") == "1":
                from vllm_omni.diffusion.attention.ops.h3_fused_layout import gate_residual_add_

                gate_residual_add_(out_bnhd, gate_bnhd, compressed, block_size)
            else:
                out_head = out_bnhd[:, :, : logical_blocks * block_size].view(
                    batch, heads, logical_blocks, block_size, head_dim
                )
                out_head = out_head + compressed.unsqueeze(3).to(out_head.dtype) * gate_bnhd.view(
                    batch, heads, logical_blocks, block_size, head_dim
                )
                out_bnhd = out_head.view(batch, heads, logical_blocks * block_size, head_dim)

        if defer_gate and gate is None and os.environ.get("FASTH3_UNTILE_FUSED", "1") == "1":
            from vllm_omni.diffusion.attention.ops.h3_fused_layout import untile_only

            return untile_only(out_bnhd, untile, block_size)

        out_bnhd = out_bnhd[:, :, : logical_blocks * block_size]
        out_bshd = out_bnhd.permute(0, 2, 1, 3).contiguous()
        return out_bshd[:, untile].contiguous()

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        requires_tile128 = attn_metadata is not None and attn_metadata.extra.get("vsa_h3_tile_size", 64) == 128
        requires_sparse = requires_tile128 or (
            attn_metadata is not None and attn_metadata.extra.get("vsa_h3_sparsity") is not None
        )
        if _get_h3_layout(attn_metadata) is None:
            if requires_sparse:
                raise ValueError("FastH3 requires complete packed video layout metadata")
            return super().forward_npu(query, key, value, attn_metadata)

        resolve_block_sparse_provider(
            self.provider,
            self.precision,
            query.device,
            query.dtype,
            self.head_size,
            block_size=128 if requires_tile128 else 64,
        )
        original_query, original_key, original_value = query, key, value
        original_seq_len = query.shape[1]
        valid_seq_len = original_seq_len
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            valid_seq_len = attn_metadata.packed_padding.q_length
            if attn_metadata.packed_padding.kv_length != valid_seq_len:
                if requires_sparse:
                    raise ValueError("FastH3 packed Q/KV lengths must match")
                return self._fallback(
                    original_query, original_key, original_value, attn_metadata, "packed Q/KV lengths must match"
                )
            query = query[:, :valid_seq_len]
            key = key[:, :valid_seq_len]
            value = value[:, :valid_seq_len]

        try:
            output = self._forward_h3_npu(query, key, value, attn_metadata)
            if valid_seq_len == original_seq_len:
                return output
            restored = torch.zeros_like(original_query)
            restored[:, :valid_seq_len] = output
            return restored
        except Exception as exc:
            # A fault on the accelerator side poisons the process context; do
            # not mask the kernel failure with a dense retry.
            if isinstance(exc, torch.AcceleratorError):
                raise
            if requires_sparse or not self.fallback_on_error:
                raise
            return self._fallback(
                original_query, original_key, original_value, attn_metadata, f"VSA-H3 NPU kernel failed: {exc}"
            )

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        requires_tile128 = attn_metadata is not None and attn_metadata.extra.get("vsa_h3_tile_size", 64) == 128
        requires_sparse = requires_tile128 or (
            attn_metadata is not None and attn_metadata.extra.get("vsa_h3_sparsity") is not None
        )
        if _get_h3_layout(attn_metadata) is None:
            if requires_sparse:
                raise ValueError("FastH3 requires complete packed video layout metadata")
            return super().forward_cuda(query, key, value, attn_metadata)

        provider = resolve_block_sparse_provider(
            self.provider,
            self.precision,
            query.device,
            query.dtype,
            self.head_size,
            block_size=128 if requires_tile128 else 64,
        )
        original_query, original_key, original_value = query, key, value
        original_seq_len = query.shape[1]
        valid_seq_len = original_seq_len
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            valid_seq_len = attn_metadata.packed_padding.q_length
            if attn_metadata.packed_padding.kv_length != valid_seq_len:
                if requires_sparse:
                    raise ValueError("FastH3 packed Q/KV lengths must match")
                return self._fallback(
                    original_query, original_key, original_value, attn_metadata, "packed Q/KV lengths must match"
                )
            query = query[:, :valid_seq_len]
            key = key[:, :valid_seq_len]
            value = value[:, :valid_seq_len]

        try:
            output = self._forward_h3(query, key, value, attn_metadata, provider=provider)
            if valid_seq_len == original_seq_len:
                return output
            restored = torch.zeros_like(original_query)
            restored[:, :valid_seq_len] = output
            return restored
        except Exception as exc:
            # A CUDA fault poisons the process context; attempting SDPA
            # afterwards obscures the original kernel failure and cannot
            # recover the request.
            if isinstance(exc, torch.AcceleratorError):
                raise
            if requires_sparse or not self.fallback_on_error:
                raise
            return self._fallback(
                original_query, original_key, original_value, attn_metadata, f"VSA-H3 kernel failed: {exc}"
            )
