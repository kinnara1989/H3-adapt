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


def _is_mxfp8_method(method: Any) -> bool:
    """Return whether a linear layer's quant method is MXFP8."""
    if method is None:
        return False
    if "mxfp8" in type(method).__name__.lower():
        return True
    quant_config = getattr(method, "quant_config", None)
    if quant_config is not None:
        get_name = getattr(quant_config, "get_name", None)
        if callable(get_name):
            try:
                if str(get_name()).lower() == "mxfp8":
                    return True
            except Exception:
                pass
        if str(getattr(quant_config, "quant_method", "")).lower() == "mxfp8":
            return True
    return False


def _gate_overlap_enabled() -> bool:
    import os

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
        gate_layer = self.to_gate_compress
        if gate_layer is None or x.ndim != 2:
            return None
        try:
            qm = self.qkv_proj.quant_method
            gm = gate_layer.quant_method
            if not (_is_mxfp8_method(qm) and _is_mxfp8_method(gm)):
                return None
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
        compute = torch.npu.current_stream(x.device)
        compute.wait_event(ev_kv)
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
            self.vdn is None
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
            hasattr(torch, "npu")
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
        if self.vdn is not None and vdn_window is None:
            raise ValueError(f"{self._prefix} is VDN-H3 hybrid attention but received no VDN window")
        # The VDN linear branch reads the raw projections; norm/RoPE are out of place.
        q_raw, k_raw = q, k
        if rope_table is None:
            q = self.q_norm(q)
            k = self.k_norm(k)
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
        self._fused_mxfp8_ffn = (
            _is_mxfp8_method(self.fc1.quant_method)
            and _is_mxfp8_method(self.fc2.quant_method)
        )
        self._fused_group_lists: dict[tuple[str, int], torch.Tensor] = {}

    def _forward_fused_mxfp8(self, x: torch.Tensor) -> torch.Tensor:
        """Run the two MLP projections through the A5 MXFP8 SwiGLU path.

        ``npu_grouped_matmul_swiglu_quant_v2`` fuses fc1 and SwiGLU and emits
        MXFP8 activations.  fc2 consumes that output directly, avoiding the
        BF16 materialisation of the 28,672-wide gate/up projection.  This is
        deliberately opt-in: the public operator contract differs across CANN
        releases and falls back to the normal MXFP8 Linear path on failure.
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
        return torch_npu.npu_quant_matmul(
            swiglu_q,
            self.fc2.weight,
            self.fc2.weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=swiglu_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=x.dtype,
            group_sizes=[1, 1, 32],
        )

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


