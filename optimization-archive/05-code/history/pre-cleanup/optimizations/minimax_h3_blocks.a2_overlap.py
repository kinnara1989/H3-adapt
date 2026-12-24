# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared architecture and DiT blocks for MiniMax H3 and its control branch."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
import os
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionMetadata,
    PackedPaddingMetadata,
    VideoTokenLayout,
)
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.attention.layer import Attention, ScheduleCandidate
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qk_norm_rope
from vllm_omni.diffusion.layers.indexed_modulation import (
    indexed_gate,
    indexed_gate_rms_norm_scale_shift,
    rms_norm_indexed_scale_shift,
)
from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.diffusion.offloader.module_residency import BoundedAllocatorCache, PinnedModuleStager

from .adaln_cache import MiniMaxH3RuntimeAdalnCache
from .vdnh3 import VDNConfig, VDNH3HybridAttention

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from .reference_kv_cache import MiniMaxH3ReferenceKVTier2State

_BF16_DTYPE = torch.bfloat16
_FP32_DTYPE = torch.float32
logger = init_logger(__name__)

# Optional NPU overlap: run the VSA compression-gate projection on a dedicated
# stream while the main stream performs the Q/K/V Ulysses all-to-all. The
# gate GEMM only depends on x; a ready event recorded after QKV projection on
# the main stream (also after DLO weight-ready waits) orders the aux stream,
# and a done event is waited on the main stream before the gate all-to-all.
_GATE_OVERLAP_STREAMS: dict[str, Any] = {}
_GATE_OVERLAP_DISABLED = False
_V2_PROF_COUNT = 0


def _maybe_prefetch_qkv(attention, tensor, kind: str) -> None:
    if os.environ.get("FASTH3_HEAD_CHUNK_VQ_PREFETCH", "0") != "1":
        return
    try:
        from vllm_omni.diffusion.attention.h3_head_chunk_overlap import begin_qkv_prefetch

        begin_qkv_prefetch(attention, tensor, kind)
    except Exception:
        pass


def _gate_overlap_enabled() -> bool:
    import os

    if os.environ.get("FASTH3_OVERLAP_GATE", "1") != "1":
        return False
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return False
    return torch.distributed.get_world_size() > 1


def _get_gate_overlap_stream(device: torch.device) -> Any:
    key = str(device)
    stream = _GATE_OVERLAP_STREAMS.get(key)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _GATE_OVERLAP_STREAMS[key] = stream
    return stream


_MSPLIT_STREAMS: dict[str, Any] = {}
_MSPLIT_CTX: dict[str, Any] = {}


def set_msplit_context(active: bool, blocks=None) -> None:
    _MSPLIT_CTX.clear()
    _MSPLIT_CTX["active"] = bool(active)
    if active:
        _MSPLIT_CTX["blocks"] = list(blocks) if blocks is not None else None
        _MSPLIT_CTX["pending_norm"] = None
        _MSPLIT_CTX["pending_norm_event"] = None
        _MSPLIT_CTX["keepalive"] = []
        _MSPLIT_CTX["debug_left"] = 50


def _get_msplit_stream(device: torch.device) -> Any:
    key = str(device)
    stream = _MSPLIT_STREAMS.get(key)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _MSPLIT_STREAMS[key] = stream
    return stream


def _msplit_launch_rows(kernel, start: int, count: int, device_type: str, *args, **kwargs) -> None:
    off = 0
    while off < count:
        chunk = min(65535, count - off)
        kernel[(chunk,)](*args, int(start + off), **kwargs)
        off += chunk


def _msplit_gate_rms_norm_rows(
    res_out, mod_out, residual, gate, branch, weight, shift, scale, indices, eps,
    start: int, count: int,
) -> None:
    from vllm_omni.diffusion.layers import indexed_modulation as im
    from vllm.triton_utils import triton

    hidden_size = residual.shape[1]
    _msplit_launch_rows(
        im._indexed_gate_rms_norm_scale_shift_kernel,
        start, count, residual.device.type,
        res_out, mod_out, residual, gate, branch, weight, shift, scale, indices,
        hidden_size, eps,
        residual.stride(0), gate.stride(0), branch.stride(0),
        shift.stride(0), scale.stride(0), indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size), num_warps=8,
    )


def _msplit_indexed_gate_rows(output, x, gate, other, indices, start: int, count: int) -> None:
    from vllm_omni.diffusion.layers import indexed_modulation as im
    from vllm.triton_utils import triton

    hidden_size = output.shape[1]
    _msplit_launch_rows(
        im._indexed_gate_kernel,
        start, count, output.device.type,
        output, x, gate, other, indices,
        hidden_size,
        output.stride(0), x.stride(0), gate.stride(0), other.stride(0), indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size), num_warps=8,
    )


def _msplit_rms_norm_rows(output, x, weight, shift, scale, indices, eps, start: int, count: int) -> None:
    from vllm_omni.diffusion.layers import indexed_modulation as im
    from vllm.triton_utils import triton

    hidden_size = x.shape[1]
    _msplit_launch_rows(
        im._rms_norm_indexed_scale_shift_kernel,
        start, count, x.device.type,
        output, x, weight, shift, scale, indices,
        hidden_size, eps,
        x.stride(0), shift.stride(0), scale.stride(0), indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size), num_warps=8,
    )



# AdaLN modality count: token tags carry -1 for padding and 0/1/2 for
# video/text/audio tokens (padding is clamped to 0 before the embedding
# lookup and masked out afterwards).
MINIMAX_H3_ADALN_MODALITY_NUM = 3


# Opt-in fp16-range protection for the NPU ascend_laser_attention kernel
# (consumed only via the "laser_input_scale" extra key; other backends and
# platforms ignore it). The kernel stores unscaled QK^T in an fp16 GM
# workspace, and H3's outlier activations (per-element amax in the hundreds)
# push dot products past fp16 max 65504, turning whole 128-row blocks NaN.
# 256 is a power of two, so pre-dividing q/k/v and the compensating
# kernel-scale/output multiplies are exact in floating point.
MINIMAX_H3_LASER_INPUT_SCALE = 256.0


# Packed multi-request forwards require the attention backend to actually
# consume cu_seqlens as a block-diagonal plan (not a padding-mask rebuild that
# spans the full packed row). The pipeline gates on this capability before
# packing, and ``_run_packed_attention`` re-checks it per forward; a name-only
# gate would let FLASH_ATTN's NPU/XPU code paths through even though those
# variants would silently attend across request boundaries.
def _ring_sequence_parallel_is_active(attention_layer: Attention) -> bool:
    """Match :meth:`Attention._get_active_parallel_strategy` for Ring."""
    if not getattr(attention_layer, "use_ring", False) or getattr(attention_layer, "skip_sequence_parallel", False):
        return False
    if is_forward_context_available() and not get_forward_context().sp_active:
        return False
    return True


def _attention_isolates_packed_requests(attention_layer: Any, backend: type[AttentionBackend] | None = None) -> bool:
    """True if this attention layer keeps N-document packed boundaries.

    Requires a backend advertising ``supports_multi_doc_packed_varlen`` *and*
    that the layer is not running under ring sequence parallelism (the ring
    kernel dispatches through its own attention that ignores the packed
    cu_seqlens regardless of the configured backend). ``backend`` defaults to
    the layer's baseline; a forward passes the backend it will run.
    """
    if backend is None:
        backend = getattr(attention_layer, "attn_backend", None)
    if backend is None or not backend.supports_multi_doc_packed_varlen():
        return False
    return not _ring_sequence_parallel_is_active(attention_layer)


def _candidate_excludes_packed_padding(record: ScheduleCandidate) -> str | None:
    """Schedule candidate check: every DiT forward pads its packed documents to the sequence alignment."""
    backend = record.backend_cls
    if (
        backend.supports_packed_mask_free()
        or backend.supports_prefix_kv_slicing
        or backend.supports_attention_mask(record.spec)
    ):
        return None
    return (
        "MiniMax H3 pads every packed document, and this backend supports neither mask-free packed "
        "padding, prefix K/V slicing nor an attention mask, so it cannot exclude the padding rows"
    )


def _fasth3_requires_vsa_candidate(record: ScheduleCandidate) -> str | None:
    """Schedule candidate check for FastH3 VSA students, registered once their gates are built."""
    if record.backend_cls.get_name() == "FASTVIDEO_VSA":
        return None
    return (
        "the FastH3 student was distilled for FASTVIDEO_VSA and its compression gates are read only by "
        "that backend, so every DiT profile must select FASTVIDEO_VSA"
    )


def _vdn_requires_vdnh3_candidate(record: ScheduleCandidate) -> str | None:
    """Schedule candidate check for VDN-H3 checkpoints, registered by MiniMaxH3Attention.enable_vdn."""
    if record.backend_cls.get_name() == "VDNH3_ATTN":
        return None
    return (
        "the VDN-H3 checkpoint pairs its learned attention half with the VDNH3_ATTN frame window, which "
        "every other backend ignores, so every DiT profile must select VDNH3_ATTN"
    )


@dataclass
class MiniMaxH3DiTArchConfig:
    num_layers: int = 50
    token_refiner_num_layers: int = 2
    hidden_size: int = 5376
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_hidden_size: int = 14336
    latents_dim: int = 24
    audio_latents_dim: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    timestep_input_dim: int = 256
    time_embed_hidden_size: int = 5376
    time_embed_dim: int = 2688
    adaln_out_features: int = 18 * 5376
    final_adaln_out_features: int = 2 * 5376
    rope_inv_freq_len: int = 16
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    pdd_steps: int | None = None
    # False for an image checkpoint without the audio input/output projections
    # (audio_patch_proj, final_layer.audio_out); it serves no audio rows.
    audio_enabled: bool = True

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> MiniMaxH3DiTArchConfig:
        # The modular Diffusers checkpoint uses these spellings for the same
        # architecture. Normalize before constructing the existing native DiT.
        aliases = {
            "num_refiner_layers": "token_refiner_num_layers",
            "ffn_dim": "ffn_hidden_size",
            "in_channels": "latents_dim",
            "audio_in_channels": "audio_latents_dim",
            "freq_dim": "timestep_input_dim",
            "time_embed_hidden_dim": "time_embed_hidden_size",
            "rope_freq_dim": "rope_inv_freq_len",
        }
        config = {aliases.get(name, name): value for name, value in config.items()}
        fields = cls.__dataclass_fields__
        values = {name: config[name] for name in fields if name in config}
        if "patch_size" in values:
            values["patch_size"] = tuple(values["patch_size"])
        arch = cls(**values)
        if type(arch.audio_enabled) is not bool:
            raise ValueError(f"audio_enabled must be a bool, got {arch.audio_enabled!r}")
        if not arch.audio_enabled and arch.pdd_steps is not None:
            raise ValueError("an audio-free MiniMax H3 DiT cannot use the FastH3 pdd_steps heads")
        if len(arch.patch_size) != 3:
            raise ValueError(f"patch_size must contain three values, got {arch.patch_size!r}")
        return arch


def _norm(size: int, *, eps: float, dtype: torch.dtype = _BF16_DTYPE) -> RMSNorm:
    # RMSNorm uses fp32 accumulation with bf16 inputs and outputs.
    # torch.nn.RMSNorm upcasts reduced-precision inputs for the variance
    # reduction, matching that accumulation semantic.
    return RMSNorm(size, eps=eps, dtype=dtype)


class _SplitWeightProxy:
    """Minimal layer proxy carrying one pre-split MXFP8 weight shard."""

    __slots__ = ("weight", "weight_scale")

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor | None) -> None:
        self.weight = weight
        self.weight_scale = weight_scale


class MiniMaxH3Attention(nn.Module):
    # Full sparse checkpoints pin a ratio; legacy adapters use backend top-k.
    vsa_sparsity: float | None = None
    vsa_tile_size: int = 64
    vsa_ref_policy: str | None = None
    vsa_ref_keep_rate: float | None = None

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        role: str = "self",
        role_category: str | None = None,
        skip_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.total_num_heads = arch.num_attention_heads
        self.head_dim = arch.attention_head_dim
        inner_dim = self.total_num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.qkv_proj = QKVParallelLinear(
            hidden_size=arch.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            return_bias=True,
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.rot_dim = 6 * arch.rope_inv_freq_len
        self.q_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.k_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.rope = RotaryEmbedding(is_neox_style=True, half_head_dim=False)
        self.out_proj = RowParallelLinear(
            inner_dim,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        # VSA compression gate. A FastH3 VSA artifact assigns this projection
        # with ``.set_weight``; the dense path never builds it, so the module is
        # created only once the loader knows a VSA artifact is coming.
        self.to_gate_compress: ColumnParallelLinear | None = None
        self._gate_hidden_size = arch.hidden_size
        self._gate_quant_config = quant_config
        self._gate_prefix = f"{prefix}.to_gate_compress"
        # VDN-H3 hybrid attention; built by enable_vdn for a VDN checkpoint.
        self.vdn: VDNH3HybridAttention | None = None
        self._prefix = prefix
        from .attention.fastvideo_h3 import MiniMaxH3VSAImpl

        self.attention = Attention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            softmax_scale=self.softmax_scale,
            causal=False,
            # Packed rows reach the impl as [B, S, N, D].
            qkv_layout="BSND",
            role=role,
            role_category=role_category,
            skip_sequence_parallel=skip_sequence_parallel,
            prefix=prefix,
            impl_overrides={"FASTVIDEO_VSA": MiniMaxH3VSAImpl},
        )

    def enable_vsa_gate(self) -> None:
        """Build the VSA compression gate this attention would otherwise lack.

        Called before ``load_weights`` so the artifact's ``.set_weight`` tensor
        has a parameter to land on. Zero-initialized like the Wan VSA layers, so
        a gate that never receives weights degrades to sparse-only selection
        rather than to garbage.
        """
        if self.to_gate_compress is not None:
            return
        self.to_gate_compress = ColumnParallelLinear(
            self._gate_hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            params_dtype=_BF16_DTYPE,
            quant_config=self._gate_quant_config,
            prefix=self._gate_prefix,
        )
        if hasattr(self.to_gate_compress, "weight"):
            nn.init.zeros_(self.to_gate_compress.weight)
        self.attention.add_schedule_candidate_check(_fasth3_requires_vsa_candidate)

    def _vsa_candidate_needs_gate(self, record: ScheduleCandidate) -> str | None:
        """Schedule candidate check: MiniMaxH3VSAImpl routes by H3 segments only when a VSA gate exists.

        A gateless layer whose baseline is already FASTVIDEO_VSA runs the same dense fallback without
        a schedule, so the candidate changes nothing there. This covers transformers_ref in the
        combined partition under FastH3 VSA, which gates only self.transformer while the FastH3
        contract resolves every self role to FASTVIDEO_VSA, and base H3 served with that baseline.
        """
        if record.backend_cls.get_name() != "FASTVIDEO_VSA" or self.to_gate_compress is not None:
            return None
        if self.attention.attn_backend.get_name() == "FASTVIDEO_VSA":
            return None
        return (
            "this attention has no VSA compression gate, so it never passes vsa_h3_prefix_segments and "
            "FASTVIDEO_VSA would run dense SDPA at every scheduled step; serve a FastH3 VSA checkpoint or "
            "select another backend for the profile"
        )

    def enable_vdn(self, config: VDNConfig) -> None:
        """Attach the learned half of VDN-H3 hybrid attention (see ``vdnh3.py``)."""
        backend = self.attention.attn_backend.get_name()
        if backend != "VDNH3_ATTN":
            raise ValueError(f"VDN-H3 attention needs the VDNH3_ATTN backend, but {self._prefix} resolved {backend}")
        self.vdn = VDNH3HybridAttention(
            self._gate_hidden_size,
            self.total_num_heads,
            self.head_dim,
            config,
            quant_config=self._gate_quant_config,
            prefix=f"{self._prefix}.vdn",
        )
        self.attention.add_schedule_candidate_check(_vdn_requires_vdnh3_candidate)

    def _apply_rope(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """Rotate the first rot_dim head dims; pass the rest through.

        x: [T, heads, head_dim]; freqs: [T, rot_dim]. In the unfused path, cos/sin
        are cast to the activation dtype before the elementwise math.
        """
        rot_dim = self.rot_dim
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        cos = torch.cos(freqs).to(x.dtype)  # [T, rot_dim]
        sin = torch.sin(freqs).to(x.dtype)
        x_rot = self.rope(x_rot, cos, sin)
        return torch.cat((x_rot, x_pass), dim=-1)

    @torch.compiler.disable
    def _build_packed_attention_metadata(
        self,
        *,
        device: torch.device,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        gate_compress: torch.Tensor | None = None,
        gate_ready_event: Any = None,
        gate_done_event: Any = None,
        gate_is_batched: bool = False,
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_layer_index: int | None = None,
        reference_kv_compact: bool = False,
        vdn_window: VDNLayout | None = None,
    ) -> AttentionMetadata:
        if not 0 < max_seqlen <= packed_total:
            raise ValueError(
                f"max_seqlen must be within the packed sequence, got {max_seqlen} for length {packed_total}"
            )
        if reference_kv_compact and num_requests != 1:
            raise ValueError("compacted reference KV currently supports one request")

        reference_rows = 0
        if reference_kv_state is not None:
            if reference_kv_layer_index is None:
                raise RuntimeError("reference-KV cache requires a main-DiT layer index")
            if reference_kv_compact:
                reference_rows = reference_kv_state.global_reference_rows

        kv_total = packed_total + reference_rows
        kv_max_seqlen = max_seqlen + reference_rows
        if reference_rows:
            kv_cu_seqlens = cu_seqlens.clone()
            kv_cu_seqlens[1:] += reference_rows
        else:
            kv_cu_seqlens = cu_seqlens

        attn_mask = None
        mask_free_packed_padding = False
        use_ring = _ring_sequence_parallel_is_active(self.attention)
        # Read once per forward: during an active scheduled denoise step this is
        # the candidate the layer dispatches to, and the packed layout below
        # must match that backend rather than the baseline.
        backend = self.attention.effective_attention()[1]
        if num_requests > 1:
            if not _attention_isolates_packed_requests(self.attention, backend):
                backend_name = backend.get_name()
                raise ValueError(
                    f"MiniMax H3 packed a {num_requests}-request batch, but the resolved "
                    f"attention ({backend_name}, use_ring={getattr(self.attention, 'use_ring', False)}) "
                    "does not isolate multi-document packed cu_seqlens. Run one request "
                    "per forward on this backend."
                )
            used_q = packed_total
            used_kv = kv_total
        else:
            used_q = min(max_seqlen, packed_total)
            used_kv = min(kv_max_seqlen, kv_total)
            mask_free_packed_padding = not use_ring and (
                backend.supports_packed_mask_free()
                or (
                    reference_kv_compact
                    and backend.get_name() == "RAINFUSION_ATTN"
                    and FlashAttentionBackend.supports_packed_mask_free()
                )
            )
            no_mask = not use_ring and (backend.supports_prefix_kv_slicing or mask_free_packed_padding)
            # Hybrid Ulysses reshards Q to one ring partition before the ring
            # kernel runs, so a global key mask cannot pass its query-length
            # check. Ring consumes valid_kv_length directly.
            if used_kv < kv_total and not no_mask and not use_ring:
                attn_mask = torch.arange(kv_total, device=device)[None] < used_kv

        extra: dict[str, Any] = {
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_k": kv_cu_seqlens,
            "max_seqlen_q": max_seqlen,
            "max_seqlen_k": kv_max_seqlen,
            "valid_kv_length": used_kv,
            "npu_attn_varlen": not use_ring,
            "laser_input_scale": MINIMAX_H3_LASER_INPUT_SCALE,
            **({"vsa_h3_sparsity": self.vsa_sparsity} if self.vsa_sparsity is not None else {}),
            "vsa_h3_tile_size": self.vsa_tile_size,
            "vsa_h3_ref_policy": self.vsa_ref_policy,
            "vsa_h3_ref_keep_rate": self.vsa_ref_keep_rate,
        }
        if gate_compress is not None:
            extra["gate_compress"] = gate_compress if gate_is_batched else gate_compress.unsqueeze(0)
            if gate_ready_event is not None:
                extra["_gate_compress_ready_event"] = gate_ready_event
            if gate_done_event is not None:
                extra["_gate_compress_done_event"] = gate_done_event
            if video_layout is not None and video_layout.video_spans:
                extra["vsa_h3_prefix_segments"] = vsa_prefix_segments
        if vdn_window is not None:
            extra["vdn_window"] = vdn_window
        if reference_kv_compact:
            extra["minimax_h3_compact_reference_rows"] = reference_rows
        if reference_kv_state is not None:
            extra["minimax_h3_reference_kv_post_parallel"] = (
                reference_kv_state,
                reference_kv_layer_index,
                reference_kv_compact,
            )
            if reference_kv_compact:
                kv_video_layout = getattr(reference_kv_state, "_reference_kv_video_layout", None)
                if kv_video_layout is not None:
                    extra["minimax_h3_reference_kv_video_layout"] = kv_video_layout

        return AttentionMetadata(
            attn_mask=attn_mask,
            packed_padding=(
                PackedPaddingMetadata(
                    q_length=used_q,
                    kv_length=used_kv,
                    cu_seqlens_q=cu_seqlens[:2],
                    cu_seqlens_k=kv_cu_seqlens[:2],
                )
                if mask_free_packed_padding
                else None
            ),
            extra=extra,
            video_layout=video_layout,
        )

    def _run_packed_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        gate_compress: torch.Tensor | None = None,
        gate_ready_event: Any = None,
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_layer_index: int | None = None,
        reference_kv_compact: bool = False,
        vdn_window: VDNLayout | None = None,
    ) -> torch.Tensor:
        """Run packed attention as a small eager island.

        On a compact reuse step Q contains target rows only. Tier2 captures
        reference K/V after Ulysses has exchanged sequence rows for head shards,
        then prepends the balanced cached head shard as a K/V-only prefix. This
        avoids both rebuilding reference QKV and redistributing cached K/V.
        """
        metadata = self._build_packed_attention_metadata(
            device=q.device,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            num_requests=num_requests,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            gate_compress=gate_compress,
            gate_ready_event=gate_ready_event,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=reference_kv_layer_index,
            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        return self.attention(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            metadata,
        ).squeeze(0)

    def _project_qkv_prequant(self, x: torch.Tensor):
        if os.environ.get("FASTH3_SHARE_ACT_QUANT", "0") != "1":
            return None
        gate_layer = self.to_gate_compress
        if gate_layer is None or x.ndim != 2:
            return None
        try:
            qm = self.qkv_proj.quant_method
            gm = gate_layer.quant_method
            for name, layer, method in (
                ("qkv_proj", self.qkv_proj, qm),
                ("to_gate_compress", gate_layer, gm),
            ):
                if getattr(layer, "tp_size", 1) != 1:
                    return None
                if not hasattr(method, "_quantize_activation") or not hasattr(method, "_quant_matmul"):
                    return None
                if getattr(layer, "weight_scale", None) is None:
                    return None
            ori_shape = x.shape
            ori_dtype = x.dtype
            x_2d = x.reshape(-1, ori_shape[-1])
            x_q, x_scale = qm._quantize_activation(x_2d)
            logger.info_once("FastH3 shared activation MXFP8 quant active: qkv_proj + to_gate_compress")
            return x_q, x_scale, ori_shape, ori_dtype
        except Exception:
            return None

    def _linear_with_prequant(self, layer, x: torch.Tensor, prequant):
        if prequant is None:
            return layer(x)
        x_q, x_scale, ori_shape, ori_dtype = prequant
        qm = layer.quant_method
        out = qm._quant_matmul(x_q, x_scale, layer, None, ori_dtype)
        return out.reshape(*ori_shape[:-1], -1)

    def _ensure_qkv_q_kv_weights(self):
        cached = getattr(self, "_qkv_q_kv_weights", None)
        if cached is not None:
            return cached
        layer = self.qkv_proj
        weight = getattr(layer, "weight", None)
        scale = getattr(layer, "weight_scale", None)
        if (
            weight is None
            or scale is None
            or weight.ndim != 2
            or scale.ndim != 3
            or weight.device.type != "npu"
            or self.num_heads != self.num_kv_heads
        ):
            return None
        head_dim = self.head_dim
        q_size = self.num_heads * head_dim
        kv_size = self.num_kv_heads * head_dim
        total_n = q_size + 2 * kv_size
        if weight.shape[1] != total_n or scale.shape[1] != total_n:
            return None

        def _slice_cols(tensor, start, end):
            try:
                return tensor[:, start:end].contiguous()
            except Exception:
                try:
                    raw = tensor.view(torch.uint8)
                    return raw[:, start:end].contiguous().view(tensor.dtype)
                except Exception:
                    return tensor.to("cpu")[:, start:end].contiguous().to(tensor.device)

        try:
            q_proxy = _SplitWeightProxy(
                _slice_cols(weight, 0, q_size), _slice_cols(scale, 0, q_size)
            )
            kv_proxy = _SplitWeightProxy(
                _slice_cols(weight, q_size, total_n), _slice_cols(scale, q_size, total_n)
            )
        except Exception:
            return None
        self._qkv_q_kv_weights = (q_proxy, kv_proxy)
        logger.info_once("FastH3 split Q/KV QKV projection active")
        return self._qkv_q_kv_weights

    def _project_qkv_split_norm(self, x, rope_table, prequant):
        if prequant is None or x.ndim != 2:
            return None
        proxies = self._ensure_qkv_q_kv_weights()
        if proxies is None:
            return None
        qm = self.qkv_proj.quant_method
        if not hasattr(qm, "_quant_matmul"):
            return None
        x_q, x_scale, ori_shape, ori_dtype = prequant
        total = x.shape[0]
        q_proxy, kv_proxy = proxies
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        try:
            q_out = qm._quant_matmul(x_q, x_scale, q_proxy, None, ori_dtype)
            ev_q = torch.npu.Event()
            ev_q.record(torch.npu.current_stream(x.device))
            aux = _get_gate_overlap_stream(x.device)
            with torch.npu.stream(aux):
                aux.wait_event(ev_q)
                kv_out = qm._quant_matmul(x_q, x_scale, kv_proxy, None, ori_dtype)
                ev_kv = torch.npu.Event()
                ev_kv.record(aux)
        except Exception:
            return None
        q = q_out.view(total, self.num_heads, self.head_dim)
        k = kv_out[:, :kv_size].view(total, self.num_kv_heads, self.head_dim)
        v = kv_out[:, kv_size:].view(total, self.num_kv_heads, self.head_dim)
        q_raw, k_raw = q, k
        try:
            from vllm_omni.diffusion.attention.ops.h3_fused_qk_norm_rope import _norm_rope_one
        except Exception:
            return None
        q = _norm_rope_one(q, self.q_norm.weight, rope_table, self.q_norm.variance_epsilon, 64, 2)
        if os.environ.get("FASTH3_HEAD_CHUNK_VQ_PREFETCH", "0") == "1":
            _maybe_prefetch_qkv(self.attention, q, "q")
        compute = torch.npu.current_stream(x.device)
        compute.wait_event(ev_kv)
        if os.environ.get("FASTH3_HEAD_CHUNK_VQ_PREFETCH", "0") == "1":
            _maybe_prefetch_qkv(self.attention, v, "v")
        k = _norm_rope_one(k, self.k_norm.weight, rope_table, self.k_norm.variance_epsilon, 64, 2)
        self._qkv_gemm_done_event = ev_kv
        return q, k, v, q_raw, k_raw

    def _project_qkv(
        self,
        x: torch.Tensor,
        rope_table: torch.Tensor | None,
        vdn_window: VDNLayout | None = None,
        prequant=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project/normalize/rotate QKV, retaining raw Q/K for the VDN branch."""
        total = x.shape[0]
        if (
            os.environ.get("FASTH3_QKV_SPLIT_NORM", "0") == "1"
            and self.vdn is None
            and self.to_gate_compress is not None
            and self.rot_dim == 96
            and rope_table is not None
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and _gate_overlap_enabled()
        ):
            split_res = self._project_qkv_split_norm(x, rope_table, prequant)
            if split_res is not None:
                return split_res
        qkv = self._linear_with_prequant(self.qkv_proj, x, prequant)
        if isinstance(qkv, tuple):
            qkv = qkv[0]
        if (
            os.environ.get("FASTH3_OVERLAP_GATE", "1") == "1"
            and hasattr(torch, "npu")
            and x.device.type == "npu"
            and self.to_gate_compress is not None
        ):
            try:
                _ev = torch.npu.Event()
                _ev.record(torch.npu.current_stream(x.device))
                self._qkv_gemm_done_event = _ev
            except Exception:
                self._qkv_gemm_done_event = None
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(total, self.num_heads, self.head_dim)
        k = k.view(total, self.num_kv_heads, self.head_dim)
        v = v.view(total, self.num_kv_heads, self.head_dim)
        if (
            self.vdn is None
            and rope_table is not None
            and os.environ.get("FASTH3_HEAD_CHUNK_VQ_PREFETCH", "0") == "1"
        ):
            _maybe_prefetch_qkv(self.attention, v, "v")
        if self.vdn is not None and vdn_window is None:
            raise ValueError(f"{self._prefix} is VDN-H3 hybrid attention but received no VDN window")
        # The VDN linear branch reads the raw projections; norm/RoPE are out of place.
        q_raw, k_raw = q, k
        if rope_table is None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        elif (
            os.environ.get("FASTH3_UNEVEN_HEADS", "").strip() not in ("", "0")
            and os.environ.get("FASTH3_UNEVEN_FUSED_QK", "0") == "1"
            and self.vdn is None
            and self.to_gate_compress is not None
            and self.rot_dim == 96
            and q.dtype == torch.bfloat16
            and q.device.type == "npu"
        ):
            _fused_done = False
            try:
                from vllm_omni.diffusion.attention.h3_head_chunk_overlap import prepare_uneven_fused_qk

                _fused_done = prepare_uneven_fused_qk(
                    self.attention,
                    q,
                    k,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    rope_table,
                    self.q_norm.variance_epsilon,
                )
            except Exception:
                _fused_done = False
            if not _fused_done:
                try:
                    from vllm_omni.diffusion.attention.ops.h3_fused_qk_norm_rope import _norm_rope_one

                    q = _norm_rope_one(q, self.q_norm.weight, rope_table, self.q_norm.variance_epsilon, 64, 2)
                    _maybe_prefetch_qkv(self.attention, q, "q")
                    k = _norm_rope_one(k, self.k_norm.weight, rope_table, self.k_norm.variance_epsilon, 64, 2)
                except Exception:
                    q, k = fused_qk_norm_rope(
                        q,
                        k,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        rope_table,
                        self.q_norm.variance_epsilon,
                    )
        elif (
            os.environ.get("FASTH3_HEAD_CHUNK_VQ_PREFETCH", "0") == "1"
            and self.vdn is None
            and self.rot_dim == 96
            and q.dtype == torch.bfloat16
            and q.device.type == "npu"
        ):
            try:
                from vllm_omni.diffusion.attention.ops.h3_fused_qk_norm_rope import _norm_rope_one

                q = _norm_rope_one(q, self.q_norm.weight, rope_table, self.q_norm.variance_epsilon, 64, 2)
                _maybe_prefetch_qkv(self.attention, q, "q")
                k = _norm_rope_one(k, self.k_norm.weight, rope_table, self.k_norm.variance_epsilon, 64, 2)
            except Exception:
                q, k = fused_qk_norm_rope(
                    q,
                    k,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    rope_table,
                    self.q_norm.variance_epsilon,
                )
        else:
            q, k = fused_qk_norm_rope(
                q,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                rope_table,
                self.q_norm.variance_epsilon,
            )
        return q, k, v, q_raw, k_raw

    def _ensure_split_qkv_chunks(self):
        cached = getattr(self, "_split_qkv_chunks", None)
        if cached is not None:
            return cached
        layer = self.qkv_proj
        weight = getattr(layer, "weight", None)
        scale = getattr(layer, "weight_scale", None)
        if (
            weight is None
            or scale is None
            or weight.ndim != 2
            or scale.ndim != 3
            or weight.device.type != "npu"
            or self.num_heads != self.num_kv_heads
            or self.num_heads % 4 != 0
        ):
            return None
        world = 4
        head_dim = self.head_dim
        q_size = self.num_heads * head_dim
        kv_size = self.num_kv_heads * head_dim
        total_n = q_size + 2 * kv_size
        if weight.shape[1] != total_n or scale.shape[1] != total_n:
            return None
        h_local_full = self.num_heads // world
        if h_local_full % 2 != 0:
            return None
        h_chunk = h_local_full // 2
        chunks = []
        for chunk_index in range(2):
            c0 = chunk_index * h_chunk
            head_ids = [
                group * h_local_full + head
                for group in range(world)
                for head in range(c0, c0 + h_chunk)
            ]
            columns = []
            for base in (0, q_size, q_size + kv_size):
                for head in head_ids:
                    start = base + head * head_dim
                    columns.extend(range(start, start + head_dim))
            index = torch.tensor(columns, dtype=torch.long, device=weight.device)

            def _select_cols(tensor, idx):
                try:
                    return tensor.index_select(1, idx).contiguous()
                except Exception:
                    try:
                        raw = tensor.view(torch.uint8)
                        return raw.index_select(1, idx).contiguous().view(tensor.dtype)
                    except Exception:
                        return tensor.to("cpu").index_select(1, idx.to("cpu")).contiguous().to(tensor.device)

            chunk_weight = _select_cols(weight, index)
            chunk_scale = _select_cols(scale, index)
            chunks.append((chunk_weight, chunk_scale))
        self._split_qkv_chunks = tuple(chunks)
        logger.info_once("FastH3 split-projection QKV chunks built: heads=%d chunk_heads=%d", self.num_heads, world * h_chunk)
        return self._split_qkv_chunks

    def _ensure_split_qkv_chunks_contig(self):
        cached = getattr(self, "_split_qkv_chunks_contig", None)
        if cached is not None:
            return cached
        layer = self.qkv_proj
        weight = getattr(layer, "weight", None)
        scale = getattr(layer, "weight_scale", None)
        if (
            weight is None
            or scale is None
            or weight.ndim != 2
            or scale.ndim != 3
            or weight.device.type != "npu"
            or self.num_heads != self.num_kv_heads
            or self.num_heads % 4 != 0
        ):
            return None
        world = 4
        head_dim = self.head_dim
        q_size = self.num_heads * head_dim
        kv_size = self.num_kv_heads * head_dim
        total_n = q_size + 2 * kv_size
        if weight.shape[1] != total_n or scale.shape[1] != total_n:
            return None
        h_chunk_total = self.num_heads // 2
        if self.num_heads % (2 * world) != 0:
            return None
        chunks = []
        for chunk_index in range(2):
            h0 = chunk_index * h_chunk_total
            columns = []
            for base in (0, q_size, q_size + kv_size):
                start = base + h0 * head_dim
                columns.extend(range(start, start + h_chunk_total * head_dim))
            index = torch.tensor(columns, dtype=torch.long, device=weight.device)

            def _select_cols(tensor, idx):
                try:
                    return tensor.index_select(1, idx).contiguous()
                except Exception:
                    try:
                        raw = tensor.view(torch.uint8)
                        return raw.index_select(1, idx).contiguous().view(tensor.dtype)
                    except Exception:
                        return tensor.to("cpu").index_select(1, idx.to("cpu")).contiguous().to(tensor.device)

            chunks.append((_select_cols(weight, index), _select_cols(scale, index)))
        self._split_qkv_chunks_contig = tuple(chunks)
        logger.info_once("FastH3 split-projection v2 contiguous QKV chunks built: heads=%d chunk_heads=%d", self.num_heads, h_chunk_total)
        return self._split_qkv_chunks_contig

    def _forward_split_projection_v2(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None,
        num_requests: int,
        video_layout: VideoTokenLayout | None,
        vsa_prefix_segments: tuple[int, ...],
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None,
        reference_kv_layer_index: int | None,
        reference_kv_compact: bool,
        vdn_window: VDNLayout | None,
    ) -> torch.Tensor | None:
        if (
            self.vdn is not None
            or self.to_gate_compress is None
            or self.rot_dim != 96
            or rope_table is None
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or not _gate_overlap_enabled()
        ):
            return None
        try:
            strategy = self.attention._get_active_parallel_strategy()
        except Exception:
            return None
        if strategy is None or getattr(strategy, "name", "") != "ulysses":
            return None
        sp_group = getattr(strategy, "_sp_group", None)
        group = getattr(strategy, "_ulysses_pg", None)
        if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
            return None
        if not torch.distributed.is_initialized() or dist.get_world_size(group) != 4:
            return None
        if getattr(strategy, "_ulysses_a2a_permute", False):
            return None
        if getattr(self.qkv_proj, "tp_size", 1) != 1 or getattr(self.to_gate_compress, "tp_size", 1) != 1:
            return None
        qm = self.qkv_proj.quant_method
        gm = self.to_gate_compress.quant_method
        for method in (qm, gm):
            if not hasattr(method, "_quantize_activation") or not hasattr(method, "_quant_matmul"):
                return None
        chunks = self._ensure_split_qkv_chunks_contig()
        if chunks is None:
            return None
        prequant = self._project_qkv_prequant(x)
        if prequant is None:
            return None
        try:
            from vllm_omni.diffusion.attention import h3_head_chunk_overlap as hco
            from vllm_omni.diffusion.attention.ops.h3_fused_qk_norm_rope import _norm_rope_one
        except Exception:
            return None

        total = x.shape[0]
        device = x.device
        world = 4
        rank = dist.get_rank(group)
        dim = self.head_dim
        h_chunk = self.num_heads // (2 * world)
        h_chunk_total = self.num_heads // 2
        q_size_chunk = h_chunk_total * dim
        compute = torch.npu.current_stream(device)
        aux = _get_gate_overlap_stream(device)
        comm = hco._get_comm_stream(device)
        keepalive = []
        global _V2_PROF_COUNT
        _prof_enabled = os.environ.get("FASTH3_V2_PROFILE", "0") == "1"
        _prof = _prof_enabled and 402 <= _V2_PROF_COUNT < 404
        _prof_events = []
        if _prof_enabled:
            _V2_PROF_COUNT += 1

        def _prof_rec(label, stream=None):
            if _prof:
                ev = torch.npu.Event(enable_timing=True)
                ev.record(stream if stream is not None else torch.npu.current_stream(device))
                _prof_events.append((label, ev))

        def gemm_chunk(ci: int):
            w, sc = chunks[ci]
            proxy = _SplitWeightProxy(w, sc)
            out = qm._quant_matmul(prequant[0], prequant[1], proxy, None, prequant[3])
            q, k, v = out.split([q_size_chunk, q_size_chunk, q_size_chunk], dim=-1)
            return (
                out,
                q.view(total, h_chunk_total, dim),
                k.view(total, h_chunk_total, dim),
                v.view(total, h_chunk_total, dim),
            )

        # Chunk 0 GEMM on compute, then chunk 1 GEMM and the gate projection on
        # the aux stream so the compute stream can normalize/copy chunk 0 and
        # issue its AllToAll concurrently with chunk 1's GEMM.
        out0_raw, q0, k0, v0 = gemm_chunk(0)
        keepalive.extend([out0_raw, q0, k0, v0])
        ev0 = torch.npu.Event()
        ev0.record(compute)
        _prof_rec("gemm0", compute)
        with torch.npu.stream(aux):
            aux.wait_event(ev0)
            out1_raw, q1, k1, v1 = gemm_chunk(1)
            try:
                out1_raw.record_stream(compute)
            except Exception:
                pass
            ev1 = torch.npu.Event()
            ev1.record(aux)
            gate_result = self._linear_with_prequant(self.to_gate_compress, x, prequant)
            gate_full = gate_result[0] if isinstance(gate_result, tuple) else gate_result
            gate_full = gate_full.view(total, self.num_heads, dim)
            try:
                gate_full.record_stream(compute)
            except Exception:
                pass
            ev_gate = torch.npu.Event()
            ev_gate.record(aux)
            _prof_rec("gate_done", aux)
        keepalive.extend([out1_raw, q1, k1, v1, gate_full])

        send_shape = (world, total, 1, h_chunk, dim)
        buf0 = hco._get_prepared_send_buffers(device, send_shape, x.dtype, comm, slot=0)
        buf1 = hco._get_prepared_send_buffers(device, send_shape, x.dtype, comm, slot=1)
        s_q0, s_k0, s_v0 = buf0
        s_q1, s_k1, s_v1 = buf1

        def copy_to_send(src, dst):
            src4 = hco._head_group_view(src, world, h_chunk)
            dst.copy_(src4.permute(2, 1, 0, 3, 4))

        # Chunk 0 V is raw (no norm/RoPE): start its AllToAll immediately.
        copy_to_send(v0, s_v0)
        ev_v0 = torch.npu.Event()
        ev_v0.record(compute)
        with torch.npu.stream(comm):
            comm.wait_event(ev_v0)
            rv0, ka_v0 = hco._launch_fwd_chunk(
                s_v0, s_v0.reshape(world * total, 1, h_chunk, dim), h_chunk, dim, group
            )
            keepalive.append(ka_v0)
        # Chunk 0 Q/K norm+RoPE and layout copies on compute.
        q0n = _norm_rope_one(q0, self.q_norm.weight, rope_table, self.q_norm.variance_epsilon, 64, 2)
        k0n = _norm_rope_one(k0, self.k_norm.weight, rope_table, self.k_norm.variance_epsilon, 64, 2)
        copy_to_send(q0n, s_q0)
        copy_to_send(k0n, s_k0)
        ev_qk0 = torch.npu.Event()
        ev_qk0.record(compute)
        with torch.npu.stream(comm):
            comm.wait_event(ev_qk0)
            rq0, ka_q0 = hco._launch_fwd_chunk(
                s_q0, s_q0.reshape(world * total, 1, h_chunk, dim), h_chunk, dim, group
            )
            rk0, ka_k0 = hco._launch_fwd_chunk(
                s_k0, s_k0.reshape(world * total, 1, h_chunk, dim), h_chunk, dim, group
            )
            keepalive.extend([ka_q0, ka_k0])
            ev_qkv0 = torch.npu.Event()
            ev_qkv0.record(comm)
            _prof_rec("a2a0_done", comm)
        keepalive.extend([q0n, k0n, rq0, rk0, rv0])

        # Chunk 1 norm/copies/AllToAll after chunk 1 GEMM completes; this
        # AllToAll overlaps chunk 0's routing/BSA.
        compute.wait_event(ev1)
        _prof_rec("wait_gemm1", compute)
        q1n = _norm_rope_one(q1, self.q_norm.weight, rope_table, self.q_norm.variance_epsilon, 64, 2)
        k1n = _norm_rope_one(k1, self.k_norm.weight, rope_table, self.k_norm.variance_epsilon, 64, 2)
        copy_to_send(q1n, s_q1)
        copy_to_send(k1n, s_k1)
        copy_to_send(v1, s_v1)
        ev_qkv1_ready = torch.npu.Event()
        ev_qkv1_ready.record(compute)
        with torch.npu.stream(comm):
            comm.wait_event(ev_qkv1_ready)
            rq1, ka_q1 = hco._launch_fwd_chunk(
                s_q1, s_q1.reshape(world * total, 1, h_chunk, dim), h_chunk, dim, group
            )
            rk1, ka_k1 = hco._launch_fwd_chunk(
                s_k1, s_k1.reshape(world * total, 1, h_chunk, dim), h_chunk, dim, group
            )
            rv1, ka_v1 = hco._launch_fwd_chunk(
                s_v1, s_v1.reshape(world * total, 1, h_chunk, dim), h_chunk, dim, group
            )
            keepalive.extend([ka_q1, ka_k1, ka_v1])
            ev_qkv1 = torch.npu.Event()
            ev_qkv1.record(comm)
            _prof_rec("a2a1_done", comm)
        keepalive.extend([q1n, k1n, rq1, rk1, rv1])

        # Build deferred-gate metadata (gate is projected on aux and applied
        # after both chunks).
        meta = self._build_packed_attention_metadata(
            device=device,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total if packed_total is not None else total,
            num_requests=num_requests,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            gate_compress=gate_full,
            gate_is_batched=True,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=reference_kv_layer_index,
            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        extra_c = dict(meta.extra)
        extra_c.pop("gate_compress", None)
        extra_c.pop("_gate_compress_ready_event", None)
        extra_c.pop("_gate_compress_done_event", None)
        extra_c["_vsa_defer_gate"] = True
        meta = replace(meta, extra=extra_c)
        effective_impl, backend, _ = self.attention.effective_attention()
        if backend is None or backend.get_name() != "FASTVIDEO_VSA":
            return None
        packed = getattr(meta, "packed_padding", None)
        valid_len = int(packed.q_length) if packed is not None else total * world

        # Chunk 0 attention (BSA) and its reverse AllToAll / comp gather.
        compute.wait_event(ev_qkv0)
        _prof_rec("wait_a2a0", compute)
        out0 = effective_impl.forward(rq0, rk0, rv0, meta)
        _prof_rec("attn0_done", compute)
        comp0 = getattr(effective_impl, "_h3_deferred_compressed", None)
        setattr(effective_impl, "_h3_deferred_compressed", None)
        untile_ref = getattr(effective_impl, "_h3_deferred_untile", None)
        block_size_ref = int(getattr(effective_impl, "_h3_deferred_block_size", 128))
        if comp0 is None or untile_ref is None:
            return None
        comp0 = comp0.contiguous()
        keepalive.extend([out0, comp0])
        try:
            out0.record_stream(comm)
            comp0.record_stream(comm)
        except Exception:
            pass
        nb = int(comp0.shape[2])
        rev_shape = (out0.shape[1], 1, h_chunk, dim)
        rev_buf0 = hco._get_reverse_recv_buffer(device, rev_shape, out0.dtype, comm, 0)
        ev_out0 = torch.npu.Event()
        ev_out0.record(compute)
        out_flat0 = torch.empty((world * h_chunk * nb * dim,), dtype=comp0.dtype, device=device)
        with torch.npu.stream(comm):
            comm.wait_event(ev_out0)
            recv0, ka_rev0 = hco._rev_chunk_from_out(
                out0, world, group, materialize=False, recv_buffer=rev_buf0
            )
            keepalive.append(ka_rev0)
            ev_rev0 = torch.npu.Event()
            ev_rev0.record(comm)
            comm.wait_event(ev_out0)
            dist.all_gather_into_tensor(out_flat0, comp0.reshape(-1), group=group)
            ev_gather0 = torch.npu.Event()
            ev_gather0.record(comm)
        gathered0 = out_flat0.view(1, world * h_chunk, nb, dim)
        keepalive.extend([rev_buf0, recv0, out_flat0, gathered0])

        # Chunk 1 attention; reverse AllToAll runs after chunk 1 BSA and its
        # tail window hides chunk 0 materialize + deferred residual.
        compute.wait_event(ev_qkv1)
        _prof_rec("wait_a2a1", compute)
        out1 = effective_impl.forward(rq1, rk1, rv1, meta)
        _prof_rec("attn1_done", compute)
        comp1 = getattr(effective_impl, "_h3_deferred_compressed", None)
        setattr(effective_impl, "_h3_deferred_compressed", None)
        if comp1 is None:
            return None
        comp1 = comp1.contiguous()
        keepalive.extend([out1, comp1])
        try:
            out1.record_stream(comm)
            comp1.record_stream(comm)
        except Exception:
            pass
        rev_buf1 = hco._get_reverse_recv_buffer(device, rev_shape, out1.dtype, comm, 1)
        ev_out1 = torch.npu.Event()
        ev_out1.record(compute)
        out_flat1 = torch.empty((world * h_chunk * nb * dim,), dtype=comp1.dtype, device=device)
        with torch.npu.stream(comm):
            comm.wait_event(ev_out1)
            recv1, ka_rev1 = hco._rev_chunk_from_out(
                out1, world, group, materialize=False, recv_buffer=rev_buf1
            )
            keepalive.append(ka_rev1)
            ev_rev1 = torch.npu.Event()
            ev_rev1.record(comm)
            comm.wait_event(ev_out1)
            dist.all_gather_into_tensor(out_flat1, comp1.reshape(-1), group=group)
            ev_gather1 = torch.npu.Event()
            ev_gather1.record(comm)
        gathered1 = out_flat1.view(1, world * h_chunk, nb, dim)
        keepalive.extend([rev_buf1, recv1, out_flat1, gathered1])

        block_idx = hco._get_deferred_block_index(
            device, rank, total, valid_len, untile_ref, block_size_ref
        )
        out_buf = torch.empty((1, total, self.num_heads, dim), device=device, dtype=out0.dtype)

        # Chunk 0 materialize + residual overlap chunk 1 reverse AllToAll.
        compute.wait_event(ev_rev0)
        raw0 = (
            recv0.view(world, total, 1, h_chunk, dim)
            .permute(2, 1, 0, 3, 4)
            .reshape(1, total, world * h_chunk, dim)
            .contiguous()
        )
        out_buf[:, :, 0:h_chunk_total, :].copy_(raw0)
        compute.wait_event(ev_gather0)
        compute.wait_event(ev_gate)
        hco._deferred_gate_residual_chunk(
            out_buf, gate_full, gathered0, block_idx, rank, total, valid_len,
            self.num_heads, nb, 0, h_chunk_total,
        )
        compute.wait_event(ev_rev1)
        raw1 = (
            recv1.view(world, total, 1, h_chunk, dim)
            .permute(2, 1, 0, 3, 4)
            .reshape(1, total, world * h_chunk, dim)
            .contiguous()
        )
        out_buf[:, :, h_chunk_total:self.num_heads, :].copy_(raw1)
        compute.wait_event(ev_gather1)
        hco._deferred_gate_residual_chunk(
            out_buf, gate_full, gathered1, block_idx, rank, total, valid_len,
            self.num_heads, nb, h_chunk_total, h_chunk_total,
        )
        _prof_rec("residual_done", compute)
        out = out_buf.reshape(total, self.num_heads * dim)
        out, _ = self.out_proj(out)
        _prof_rec("outproj_done", compute)
        if _prof:
            torch.npu.synchronize()
            t0 = _prof_events[0][1]
            vals = []
            for label, ev in _prof_events[1:]:
                vals.append(f"{label}={t0.elapsed_time(ev):.2f}")
            logger.warning("V2 profile ms: %s", " ".join(vals))
        _ = keepalive
        return out

    def _forward_split_projection(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None,
        num_requests: int,
        video_layout: VideoTokenLayout | None,
        vsa_prefix_segments: tuple[int, ...],
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None,
        reference_kv_layer_index: int | None,
        reference_kv_compact: bool,
        vdn_window: VDNLayout | None,
    ) -> torch.Tensor | None:
        split_mode = os.environ.get("FASTH3_HEAD_SPLIT_PROJ", "0")
        if split_mode == "2":
            res = self._forward_split_projection_v2(
                x,
                rope_table=rope_table,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=packed_total,
                num_requests=num_requests,
                video_layout=video_layout,
                vsa_prefix_segments=vsa_prefix_segments,
                reference_kv_state=reference_kv_state,
                reference_kv_layer_index=reference_kv_layer_index,
                reference_kv_compact=reference_kv_compact,
                vdn_window=vdn_window,
            )
            if res is not None:
                return res
            split_mode = "1"
        if (
            split_mode != "1"
            or os.environ.get("FASTH3_HEAD_CHUNK_OVERLAP", "0") != "1"
            or os.environ.get("FASTH3_UNEVEN_HEADS", "").strip() not in ("", "0")
            or self.vdn is not None
            or self.to_gate_compress is None
            or self.rot_dim != 96
            or rope_table is None
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or not _gate_overlap_enabled()
        ):
            return None
        try:
            strategy = self.attention._get_active_parallel_strategy()
        except Exception:
            return None
        if strategy is None or getattr(strategy, "name", "") != "ulysses":
            return None
        sp_group = getattr(strategy, "_sp_group", None)
        group = getattr(strategy, "_ulysses_pg", None)
        if sp_group is None or group is None or getattr(sp_group, "ring_world_size", 1) != 1:
            return None
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size(group) != 4:
            return None
        if getattr(strategy, "_ulysses_a2a_permute", False):
            return None
        if getattr(self.qkv_proj, "tp_size", 1) != 1 or getattr(self.to_gate_compress, "tp_size", 1) != 1:
            return None
        qm = self.qkv_proj.quant_method
        gm = self.to_gate_compress.quant_method
        for method in (qm, gm):
            if not hasattr(method, "_quantize_activation") or not hasattr(method, "_quant_matmul"):
                return None
        chunks = self._ensure_split_qkv_chunks()
        if chunks is None:
            return None
        try:
            from vllm_omni.diffusion.attention.h3_head_chunk_overlap import run_prechunked_attention
            from vllm_omni.diffusion.attention.ops.h3_fused_qk_norm_rope import _norm_rope_one
        except Exception:
            return None

        total = x.shape[0]
        prequant = self._project_qkv_prequant(x)
        if prequant is None:
            return None

        def launch_gate():
            # Launch the gate projection on the aux stream only after chunk 1
            # projection/norm has been enqueued: the event recorded here makes
            # the GEMM overlap the vector-only chunk-1 layout copies, routing
            # and BSA start instead of contending with the QKV projections.
            cur_stream = torch.npu.current_stream(x.device)
            aux_stream = _get_gate_overlap_stream(x.device)
            gate_ready_event = torch.npu.Event()
            gate_ready_event.record(cur_stream)
            with torch.npu.stream(aux_stream):
                aux_stream.wait_event(gate_ready_event)
                gate_result = self._linear_with_prequant(self.to_gate_compress, x, prequant)
                gate_compress = gate_result[0] if isinstance(gate_result, tuple) else gate_result
                gate_compress = gate_compress.view(total, self.num_heads, self.head_dim)
                gate_done_event = torch.npu.Event()
                gate_done_event.record(aux_stream)
            try:
                gate_compress.record_stream(cur_stream)
            except Exception:
                pass
            return gate_compress, gate_done_event

        world = 4
        h_chunk_total = self.num_heads // 2
        q_size_chunk = h_chunk_total * self.head_dim
        head_dim = self.head_dim

        def project_chunk(chunk_index: int):
            chunk_weight, chunk_scale = chunks[chunk_index]
            proxy = _SplitWeightProxy(chunk_weight, chunk_scale)
            out = qm._quant_matmul(prequant[0], prequant[1], proxy, None, prequant[3])
            q, k, v = out.split([q_size_chunk, q_size_chunk, q_size_chunk], dim=-1)
            q = q.view(total, h_chunk_total, head_dim)
            k = k.view(total, h_chunk_total, head_dim)
            v = v.view(total, h_chunk_total, head_dim)
            q = _norm_rope_one(q, self.q_norm.weight, rope_table, self.q_norm.variance_epsilon, 64, 2)
            k = _norm_rope_one(k, self.k_norm.weight, rope_table, self.k_norm.variance_epsilon, 64, 2)
            return q, k, v

        def build_metadata(rg, ev_gate):
            return self._build_packed_attention_metadata(
                device=x.device,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=packed_total if packed_total is not None else total,
                num_requests=num_requests,
                video_layout=video_layout,
                vsa_prefix_segments=vsa_prefix_segments,
                gate_compress=rg,
                gate_done_event=ev_gate,
                gate_is_batched=True,
                reference_kv_state=reference_kv_state,
                reference_kv_layer_index=reference_kv_layer_index,
                reference_kv_compact=reference_kv_compact,
                vdn_window=vdn_window,
            )

        out4 = run_prechunked_attention(
            self.attention,
            project_chunk,
            launch_gate,
            build_metadata,
            x.device,
        )
        out = out4.squeeze(0).reshape(total, self.num_heads * self.head_dim)
        out, _ = self.out_proj(out)
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None = None,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_layer_index: int | None = None,
        reference_kv_compact: bool = False,
        vdn_window: VDNLayout | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] packed thd rows -> [T, hidden].

        Operation order: fused qkv projection -> per-head q/k RMSNorm -> RoPE
        on q/k -> variable-length non-causal flash attention -> output projection.

        With Ulysses sequence parallelism, x holds this rank's row shard;
        qkv/norm/RoPE run locally, an all-to-all trades sequence for heads.
        Each rank attends the full sequence with heads/world_size local heads,
        so cu_seqlens retains global packed-document semantics. The inverse
        all-to-all restores the row shard before the output projection.
        """
        total = x.shape[0]
        if reference_kv_compact:
            if reference_kv_state is None or reference_kv_layer_index is None:
                raise RuntimeError("compacted reference KV requires state and layer index")
            reference_kv_state.record_projection_skip(
                reference_kv_layer_index,
                reference_kv_state.local_sequence_rows,
                projected_rows=total,
            )
        split_out = self._forward_split_projection(
            x,
            rope_table=rope_table,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            num_requests=num_requests,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=reference_kv_layer_index,
            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        if split_out is not None:
            return split_out
        prequant = self._project_qkv_prequant(x)
        q, k, v, q_raw, k_raw = self._project_qkv(x, rope_table, vdn_window, prequant=prequant)

        # The gate is projected from the same local rows as Q. Pure Ulysses
        # reshards it alongside Q/K/V in UlyssesParallelAttention so each VSA
        # rank receives the full sequence for its local head shard.
        gate_compress = None
        gate_ready_event = None
        if self.to_gate_compress is not None:
            if _gate_overlap_enabled():
                try:
                    cur_stream = torch.npu.current_stream(x.device)
                    aux_stream = _get_gate_overlap_stream(x.device)
                    qkv_ready = getattr(self, "_qkv_gemm_done_event", None)
                    if qkv_ready is None:
                        qkv_ready = torch.npu.Event()
                        qkv_ready.record(cur_stream)
                    self._qkv_gemm_done_event = None
                    with torch.npu.stream(aux_stream):
                        aux_stream.wait_event(qkv_ready)
                        gate_result = self._linear_with_prequant(self.to_gate_compress, x, prequant)
                        gate_compress = gate_result[0] if isinstance(gate_result, tuple) else gate_result
                        gate_compress = gate_compress.view(total, self.num_heads, self.head_dim)
                        gate_ready_event = torch.npu.Event()
                        gate_ready_event.record(aux_stream)
                    try:
                        gate_compress.record_stream(cur_stream)
                    except Exception:
                        pass
                except Exception:
                    # Fall back to the original main-stream projection.
                    gate_compress = None
                    gate_ready_event = None
                    gate_result = self._linear_with_prequant(self.to_gate_compress, x, prequant)
                    gate_compress = gate_result[0] if isinstance(gate_result, tuple) else gate_result
                    gate_compress = gate_compress.view(total, self.num_heads, self.head_dim)
            else:
                gate_result = self._linear_with_prequant(self.to_gate_compress, x, prequant)
                gate_compress = gate_result[0] if isinstance(gate_result, tuple) else gate_result
                gate_compress = gate_compress.view(total, self.num_heads, self.head_dim)

        # Each request contributes a document for its rows plus one for any
        # nonempty alignment padding. Local/Ulysses backends unpad it, while
        # Ring keeps aligned rows for fixed-size P2P buffers.
        out = self._run_packed_attention(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            # Before Ulysses, q contains only this rank's row shard. The
            # backend receives the global sequence after all-to-all, so carry
            # its Python length explicitly instead of inferring it from q.
            packed_total=packed_total if packed_total is not None else q.shape[0],
            num_requests=num_requests,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            gate_compress=gate_compress,
            gate_ready_event=gate_ready_event,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=reference_kv_layer_index,
            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        if self.vdn is not None:
            out = self.vdn.gate_softmax(out, x)
        out = out.reshape(total, self.num_heads * self.head_dim)
        out, _ = self.out_proj(out)
        if self.vdn is not None:
            out = self.vdn.add_linear(out, x, q_raw, k_raw, v, vdn_window)
        return out


class MiniMaxH3MLP(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.fc1 = MergedColumnParallelLinear(
            arch.hidden_size,
            [arch.ffn_hidden_size, arch.ffn_hidden_size],
            bias=False,
            gather_output=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        self.act_fn = SiluAndMul()
        # Chunk the fused fc1 output as [gate, up], then compute
        # silu(gate) * up.
        self.fc2 = RowParallelLinear(
            arch.ffn_hidden_size,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )
        self._fused_mxfp8_ffn = os.environ.get("FASTH3_FUSED_MXFP8_FFN", "0") == "1"
        self._fused_mxfp8_fc2_grouped = os.environ.get("FASTH3_FUSED_MXFP8_FC2_GROUPED", "0") == "1"
        self._fused_group_lists: dict[tuple[str, int], torch.Tensor] = {}

    def _forward_fused_mxfp8(self, x: torch.Tensor) -> torch.Tensor:
        """Run the two MLP projections through the A5 MXFP8 SwiGLU path.

        ``npu_grouped_matmul_swiglu_quant_v2`` fuses fc1 and SwiGLU and emits
        MXFP8 activations.  fc2 consumes that output directly, avoiding the
        BF16 materialisation of the 28,672-wide gate/up projection.  This is
        deliberately opt-in: the public operator contract differs across CANN
        releases and the normal MXFP8 Linear path remains the safe default.
        """
        import torch_npu

        logger.info_once("FastH3 fused MXFP8 FFN active: fc1/SwiGLU grouped matmul + MXFP8 fc2")

        if x.ndim != 2:
            x = x.reshape(-1, x.shape[-1])
        x_q, x_scale = torch_npu.npu_dynamic_mx_quant(
            x, dst_type=torch_npu.float8_e4m3fn
        )
        # The grouped SwiGLU API takes the E8M0 scale as [M, groups, 2].
        if x_scale.ndim == 2:
            x_scale = x_scale.reshape(x_scale.shape[0], -1, 2)
        m = x_q.shape[0]
        group_key = (str(x.device), m)
        group_list = self._fused_group_lists.get(group_key)
        if group_list is None:
            group_list = torch.tensor([m], device=x.device, dtype=torch.int64)
            self._fused_group_lists[group_key] = group_list
        fc1_weight = self.fc1.weight.unsqueeze(0)
        fc1_scale = self.fc1.weight_scale.unsqueeze(0)
        swiglu_q, swiglu_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=x_q,
            weight=[fc1_weight],
            weight_scale=[fc1_scale],
            x_scale=x_scale,
            group_list=group_list,
            group_list_type=0,
            dequant_mode=2,
            quant_mode=2,
            dequant_dtype=torch.float32,
            quant_dtype=torch.float8_e4m3fn,
            x_dtype=None,
            weight_dtype=None,
            weight_scale_dtype=torch_npu.float8_e8m0fnu,
            x_scale_dtype=torch_npu.float8_e8m0fnu,
        )
        if self._fused_mxfp8_fc2_grouped:
            logger.info_once("FastH3 fused MXFP8 FFN using grouped fc2")
            out = torch_npu.npu_grouped_matmul(
                x=[swiglu_q],
                weight=[self.fc2.weight.unsqueeze(0)],
                scale=[self.fc2.weight_scale.unsqueeze(0)],
                per_token_scale=[swiglu_scale],
                split_item=2,
                group_list_type=0,
                group_type=0,
                group_list=group_list,
                output_dtype=x.dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                offset=None,
            )[0]
        else:
            out = torch_npu.npu_quant_matmul(
                swiglu_q,
                self.fc2.weight,
                self.fc2.weight_scale,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale=swiglu_scale,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                output_dtype=x.dtype,
                group_sizes=[1, 1, 32],
            )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._fused_mxfp8_ffn
            and not getattr(self, "_fused_mxfp8_ffn_failed", False)
            and x.device.type == "npu"
        ):
            try:
                return self._forward_fused_mxfp8(x)
            except Exception as exc:
                logger.warning("FastH3 fused MXFP8 FFN unavailable; falling back to Linear path: %s", exc)
                self._fused_mxfp8_ffn_failed = True
        hidden, _ = self.fc1(x)
        hidden = self.act_fn(hidden)
        out, _ = self.fc2(hidden)
        return out


class MiniMaxH3AdalnProj(nn.Module):
    """SiLU + zero-init linear over unique condition embeddings.

    Per block, three modalities each produce six H-wide vectors:
    [M, t_dim] -> [M, 3*6H] -> view(M*3, 6H) -> chunk(6).
    The final layer uses one modality and produces two H-wide vectors:
    [M, t_dim] -> [M, 2H] -> chunk(2).
    """

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        out_features: int,
        quant_config: QuantizationConfig | None,
        *,
        expand_ratio: int,
        modality_num: int,
        prefix: str,
        adaln_cache: MiniMaxH3RuntimeAdalnCache | None = None,
    ) -> None:
        super().__init__()
        if out_features != expand_ratio * arch.hidden_size * modality_num:
            raise ValueError(
                f"adaln out_features mismatch: {out_features} != {expand_ratio}*{arch.hidden_size}*{modality_num}"
            )
        self._adaln_cache = adaln_cache
        self._offload_weights = adaln_cache is not None and adaln_cache.offload_weights
        self._weight_stager: PinnedModuleStager | None = None
        self._host_signature: tuple[Any, ...] | None = None
        if self._offload_weights and quant_config is not None:
            raise ValueError("MiniMax H3 AdaLN offload requires unquantized BF16 weights")
        self._cache_name = prefix + ".linear"
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = arch.hidden_size
        # Allocate host weights from the start: moving them after construction
        # would still require enough VRAM for the complete resident model.
        with torch.device("cpu") if self._offload_weights else nullcontext():
            self.linear = ColumnParallelLinear(
                arch.time_embed_dim,
                out_features,
                bias=True,
                gather_output=True,
                params_dtype=_BF16_DTYPE,
                quant_config=quant_config,
                prefix=f"{prefix}.linear",
            )

    def _apply(self, fn, recurse=True):
        self._weight_stager = None
        self._host_signature = None
        if self._adaln_cache is not None:
            self._adaln_cache.clear()
        if not self._offload_weights:
            return super()._apply(fn, recurse=recurse)

        def keep_on_host(tensor):
            result = fn(tensor)
            return result if result.is_meta else result.cpu()

        return super()._apply(keep_on_host, recurse=recurse)

    def _offload_signature(self) -> tuple[Any, ...] | None:
        assert self._adaln_cache is not None
        try:
            return self._adaln_cache._signature(self.linear)
        except RuntimeError:
            # Weights created in inference_mode have no version counter.
            # Re-snapshot on every miss instead of trusting an immutable master.
            return None

    def _prepare_weight_stager(self, device: torch.device) -> None:
        if not self._offload_weights:
            return
        if device.type not in {"cuda", "npu"} or torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("MiniMax H3 AdaLN offload requires eager CUDA or NPU inference")
        assert self._adaln_cache is not None
        if self._adaln_cache._has_forward_hooks(self.linear):
            raise RuntimeError("MiniMax H3 AdaLN offload does not support projection forward hooks")
        signature = self._offload_signature()
        if (
            signature is None
            or self._weight_stager is None
            or self._weight_stager.device != device
            or self._host_signature != signature
        ):
            # Re-snapshot on parameter replacement, in-place edits or moves.
            # The CPU master remains the registered parameter storage between
            # calls, so normal cache version checks and weight loaders apply.
            self._weight_stager = PinnedModuleStager(self.linear, device, cache_retention=BoundedAllocatorCache(device))
            self._host_signature = self._offload_signature()

    def _project(self, t_emb: torch.Tensor) -> torch.Tensor:
        self._prepare_weight_stager(t_emb.device)

        def project() -> torch.Tensor:
            x = nn.functional.silu(t_emb)
            if self._weight_stager is None:
                return self.linear(x.to(_BF16_DTYPE))[0]
            self._weight_stager.load()
            try:
                return self.linear(x.to(_BF16_DTYPE))[0]
            finally:
                self._weight_stager.offload()

        return (
            project()
            if self._adaln_cache is None
            else self._adaln_cache.project(self._cache_name, self.linear, t_emb, project)
        )

    @torch.compiler.disable
    def _project_cached(self, t_emb: torch.Tensor) -> torch.Tensor:
        # Cache decisions, TP hit voting and CPU storage rebinding are host
        # control flow. Keep this small boundary eager while the surrounding
        # norms, attention projections and MLP remain eligible for compilation.
        return self._project(t_emb)

    def forward(self, t_emb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """t_emb: [M, t_dim] -> expand_ratio tensors of [M*modality_num, H]."""
        use_cache_boundary = self._adaln_cache is not None and (
            self._adaln_cache.max_bytes > 0 or self._offload_weights
        )
        x = self._project_cached(t_emb) if use_cache_boundary else self._project(t_emb)
        m = x.shape[0]
        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        layer_index: int,
        adaln_cache: MiniMaxH3RuntimeAdalnCache | None = None,
        attention_cls: type[MiniMaxH3Attention] = MiniMaxH3Attention,
    ) -> None:
        super().__init__()
        self.layer_index = int(layer_index)
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        # The prefix also carries the block index that block-sparse attention
        # backends match against their skip_layers selector.
        # ``attention_cls`` lets a derived model (for example the TaoMate-H3
        # streaming variant) swap in a subclass of ``MiniMaxH3Attention`` that
        # keeps the checkpoint layout but changes the attention kernel path.
        self.attn = attention_cls(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
        )
        # Startup checks for attention schedule candidates. Only DiT blocks see
        # padded packed documents and can carry a VSA gate. The token refiner's
        # text rows are unpadded, and FASTVIDEO_VSA falls back to dense SDPA
        # there for the baseline too, so the refiner registers neither check.
        self.attn.attention.add_schedule_candidate_check(_candidate_excludes_packed_padding)
        self.attn.attention.add_schedule_candidate_check(self.attn._vsa_candidate_needs_gate)
        self.mlp = MiniMaxH3MLP(
            arch,
            quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.adaln_out_features,
            quant_config,
            expand_ratio=6,
            modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            prefix=f"{prefix}.adaln_proj",
            adaln_cache=adaln_cache,
        )

    def _forward_msplit(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None,
        num_requests: int,
        sp_seq_lens: list[int] | None,
        video_layout: VideoTokenLayout | None,
        vsa_prefix_segments: tuple[int, ...],
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None,
        reference_kv_compact: bool,
        vdn_window: VDNLayout | None,
        t_emb: torch.Tensor,
        combined_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        if not _MSPLIT_CTX.get("active") or _MSPLIT_CTX.get("blocks") is None:
            return None
        if (
            os.environ.get("FASTH3_MSPLIT", "0") != "1"
            or x.ndim != 2
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
            or x.device.type != "npu"
            or reference_kv_compact
            or vdn_window is not None
            or video_layout is None
            or not vsa_prefix_segments
        ):
            return None
        total = int(x.shape[0])
        if total < 512:
            return None
        t0 = ((total // 2) // 128) * 128
        if t0 <= 0 or t0 >= total:
            return None
        device = x.device
        compute = torch.npu.current_stream(device)
        aux = _get_msplit_stream(device)
        blocks = _MSPLIT_CTX["blocks"]
        next_block = blocks[self.layer_index + 1] if self.layer_index + 1 < len(blocks) else None
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        pending_norm = _MSPLIT_CTX.get("pending_norm")
        pending_event = _MSPLIT_CTX.get("pending_norm_event")
        if pending_norm is not None:
            compute.wait_event(pending_event)
            h_attn = pending_norm
            _MSPLIT_CTX["pending_norm"] = None
            _MSPLIT_CTX["pending_norm_event"] = None
            _MSPLIT_CTX["keepalive"] = []
        else:
            h_attn = rms_norm_indexed_scale_shift(
                x,
                self.norm1.weight,
                shift_msa,
                scale_msa,
                combined_indices,
                self.norm1.variance_epsilon,
            )
        attn_out = self.attn(
            h_attn,
            rope_table=rope_table,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            num_requests=num_requests,
            sp_seq_lens=sp_seq_lens,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=self.layer_index,
            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        next_adaln = None
        next_ready_evt = None
        if next_block is not None:
            registry = getattr(self, "_hook_registry", None)
            if registry is not None:
                hook = registry._hooks.get("distributed_layerwise_offload")
                if hook is not None and getattr(hook, "_prefetched_slot", None) is not None:
                    next_ready_evt = hook.ready_events[hook._prefetched_slot]
                    if next_ready_evt is not None:
                        compute.wait_event(next_ready_evt)
            next_adaln = next_block.adaln_proj(t_emb)
        ev_next_adaln = torch.npu.Event()
        ev_next_adaln.record(compute)
        try:
            attn_out.record_stream(aux)
            x.record_stream(aux)
            combined_indices.record_stream(aux)
        except Exception:
            pass
        res_mlp = torch.empty_like(x)
        h_mlp = torch.empty_like(x)
        hidden_out = torch.empty_like(x)
        for tensor in (res_mlp, h_mlp, hidden_out):
            try:
                tensor.record_stream(aux)
            except Exception:
                pass
        _msplit_gate_rms_norm_rows(
            res_mlp, h_mlp, x, gate_msa, attn_out,
            self.norm2.weight, shift_mlp, scale_mlp, combined_indices,
            self.norm2.variance_epsilon, 0, t0,
        )
        ev_c0 = torch.npu.Event()
        ev_c0.record(compute)
        with torch.npu.stream(aux):
            aux.wait_event(ev_c0)
            _msplit_gate_rms_norm_rows(
                res_mlp, h_mlp, x, gate_msa, attn_out,
                self.norm2.weight, shift_mlp, scale_mlp, combined_indices,
                self.norm2.variance_epsilon, t0, total - t0,
            )
            ev_c1 = torch.npu.Event()
            ev_c1.record(aux)
        out0 = self.mlp(h_mlp[:t0])
        ev_mlp0 = torch.npu.Event()
        ev_mlp0.record(compute)
        compute.wait_event(ev_c1)
        out1 = self.mlp(h_mlp[t0:])
        ev_mlp1 = torch.npu.Event()
        ev_mlp1.record(compute)
        _msdebug = os.environ.get("FASTH3_MSPLIT_DEBUG", "0") == "1" and self.layer_index < 8
        if _msdebug:
            torch.npu.synchronize()
            logger.warning(
                "MSPLIT dbg block=%d h_attn_fin=%s attn_fin=%s res_fin=%s hmlp_fin=%s out0_fin=%s out1_fin=%s",
                self.layer_index,
                bool(torch.isfinite(h_attn).all().item()),
                bool(torch.isfinite(attn_out).all().item()),
                bool(torch.isfinite(res_mlp).all().item()),
                bool(torch.isfinite(h_mlp).all().item()),
                bool(torch.isfinite(out0).all().item()),
                bool(torch.isfinite(out1).all().item()),
            )
        try:
            out0.record_stream(aux)
            out1.record_stream(aux)
        except Exception:
            pass
        if next_block is not None:
            next_shift_msa, next_scale_msa, _, _, _, _ = next_adaln
            next_norm_buf = torch.empty_like(x)
            try:
                next_norm_buf.record_stream(aux)
            except Exception:
                pass
        else:
            next_shift_msa = next_scale_msa = next_norm_buf = None
        ev_next_norm = torch.npu.Event()
        with torch.npu.stream(aux):
            aux.wait_event(ev_mlp0)
            _msplit_indexed_gate_rows(
                hidden_out, res_mlp, gate_mlp, out0, combined_indices, 0, t0
            )
            if next_block is not None:
                if next_ready_evt is not None:
                    aux.wait_event(next_ready_evt)
                aux.wait_event(ev_next_adaln)
                _msplit_rms_norm_rows(
                    next_norm_buf, hidden_out, next_block.norm1.weight,
                    next_shift_msa, next_scale_msa, combined_indices,
                    next_block.norm1.variance_epsilon, 0, t0,
                )
            aux.wait_event(ev_mlp1)
            _msplit_indexed_gate_rows(
                hidden_out[t0:], res_mlp[t0:], gate_mlp, out1, combined_indices[t0:], 0, total - t0
            )
            if next_block is not None:
                _msplit_rms_norm_rows(
                    next_norm_buf[t0:], hidden_out[t0:], next_block.norm1.weight,
                    next_shift_msa, next_scale_msa, combined_indices[t0:],
                    next_block.norm1.variance_epsilon, 0, total - t0,
                )
            ev_next_norm.record(aux)
        compute.wait_event(ev_c1)
        if next_block is not None:
            _MSPLIT_CTX["pending_norm"] = next_norm_buf
            _MSPLIT_CTX["pending_norm_event"] = ev_next_norm
        else:
            compute.wait_event(ev_next_norm)
        _keep = _MSPLIT_CTX.get("keepalive")
        if _keep is not None:
            _keep.extend([
                x, attn_out, res_mlp, h_mlp, hidden_out, out0, out1,
                next_norm_buf, gate_msa, shift_mlp, scale_mlp, gate_mlp,
                shift_msa, scale_msa,
            ])
            if next_block is not None:
                _keep.extend([next_shift_msa, next_scale_msa, next_block.norm1.weight])
        if os.environ.get("FASTH3_MSPLIT_DEBUG", "0") == "1" and _MSPLIT_CTX.get("debug_left", 0) > 0:
            _MSPLIT_CTX["debug_left"] -= 1
            torch.npu.synchronize()
            _ok_h = bool(torch.isfinite(hidden_out).all().item())
            _ok_n = True if next_norm_buf is None else bool(torch.isfinite(next_norm_buf).all().item())
            if not _ok_h or not _ok_n or self.layer_index in (0, 49):
                logger.warning(
                    "MSPLIT end block=%d hidden_fin=%s next_norm_fin=%s",
                    self.layer_index, _ok_h, _ok_n,
                )
        return hidden_out

    def forward(
        self,
        x: torch.Tensor,
        *,
        t_emb: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_table: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_compact: bool = False,
        vdn_window: VDNLayout | None = None,
    ) -> torch.Tensor:
        """x: [T, H]; t_emb: [M, t_dim]; combined_indices: [T]
        (= inverse_indices * modality_num + token_tags.clamp(min=0)).

        Each block computes AdaLN parameters once, then applies
        norm1 -> scale/shift -> attention -> gated residual, followed by
        norm2 -> scale/shift -> MLP -> gated residual.
        """
        if _MSPLIT_CTX.get("active"):
            msplit_out = self._forward_msplit(
                x,
                rope_table=rope_table,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=packed_total,
                num_requests=num_requests,
                sp_seq_lens=sp_seq_lens,
                video_layout=video_layout,
                vsa_prefix_segments=vsa_prefix_segments,
                reference_kv_state=reference_kv_state,
                reference_kv_compact=reference_kv_compact,
                vdn_window=vdn_window,
                t_emb=t_emb,
                combined_indices=combined_indices,
            )
            if msplit_out is not None:
                return msplit_out
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaln_proj(t_emb)

        residual = x
        h = rms_norm_indexed_scale_shift(
            x,
            self.norm1.weight,
            shift_msa,
            scale_msa,
            combined_indices,
            self.norm1.variance_epsilon,
        )
        h = self.attn(
            h,
            rope_table=rope_table,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            num_requests=num_requests,
            sp_seq_lens=sp_seq_lens,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=self.layer_index,
            reference_kv_compact=reference_kv_compact,
            vdn_window=vdn_window,
        )
        x, h = indexed_gate_rms_norm_scale_shift(
            residual,
            gate_msa,
            h,
            self.norm2.weight,
            shift_mlp,
            scale_mlp,
            combined_indices,
            self.norm2.variance_epsilon,
        )
        residual = x
        h = self.mlp(h)
        return indexed_gate(residual, gate_mlp, h, combined_indices)


