"""RL6 `MFast` model family: a GPU-batch contract, trunk and action readout.

Two first-class presets race head to head under the same entry point:

  * ``MFast-256``: 6 x 256, GELU FFN 1024, 4 heads x 64, 1 action cross layer;
  * ``MFast-192``: 6 x 192, GELU FFN 768, 3 heads x 64, 1 action cross layer.

The module is deliberately decoupled from the wire format: `Rl6GpuBatch` is the
dense, bucketed GPU layout (definitions / positions / numeric features / masks
and action operands), and `rl6_forward` owns packing and launch shape. Scene
tokens use Pre-RMSNorm (or Pre-LayerNorm), RoPE on ordered positions only (an
unordered set token with ``pos_mask=False`` gets angle zero, i.e. no rotation)
and ``F.scaled_dot_product_attention`` so 64-dim heads hit FlashAttention-2 on
A100 BF16. Actions are separate queries cross-attending to the encoded scene;
their score head always runs in strict FP32, so the learner, EMA and inference
read the same logits. Outcome/HP readouts live in `stpd.rl.rl6_heads`.

Analytical parameter and FLOP helpers mirror the implementation and are checked
by the suite, so a config change cannot silently drift the roofline estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from stpd.rl.rl6_heads import (
    BOSS_TOTALS,
    NUM_MASK_CODES,
    NUM_MISSING,
    NUM_NA,
    NUM_PRESENT,
    OUTCOME_CLASSES,
    Rl6OutcomeHpHeads,
    legal_outcome_mask_batch,
)

# A fixed-size position/default buffer: slicing it is a view, so a captured CUDA
# graph or a compiled forward no longer launches an ``arange``/``ones`` kernel
# for the common bucketed shapes.  Longer exact-tail scenes fall back to a real
# allocation (never truncated).
_DEFAULT_POSITION_BUFFER = 4096


def _small_init(module: nn.Module) -> None:
    """Small embedding init; linears keep PyTorch's default (needed for gradients)."""
    if isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


def _attention_mask(valid: Tensor, dtype: torch.dtype) -> Tensor:
    """A broadcast SDPA key mask: ``0`` participates, ``-inf`` is padding.

    On CUDA this is one additive float mask built once per forward and reused by
    every layer (SDPA's memory-efficient kernel consumes a broadcast float mask
    directly, and ``torch.compile`` fuses its construction).  The boolean path on
    CPU/MPS is an exact view: padded keys receive the same ``-inf`` weight, so
    masked/padded tokens are mathematically identical on both paths.
    """
    if valid.device.type != "cuda":
        return valid[:, None, None, :]
    return torch.where(
        valid[:, None, None, :],
        torch.zeros((), dtype=dtype, device=valid.device),
        torch.full((), float("-inf"), dtype=dtype, device=valid.device))


@dataclass(frozen=True)
class Rl6ModelConfig:
    """Architecture and contract widths of one MFast candidate."""

    name: str = "MFast-256"
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    ffn_dim: int = 1024
    ffn_type: str = "gelu"
    action_cross_layers: int = 1
    vocab_size: int = 16384
    num_kinds: int = 64
    num_zones: int = 32
    num_flag_bits: int = 16
    num_numeric_features: int = 36
    num_global_features: int = 22
    num_action_kinds: int = 64
    num_action_numeric_features: int = 15
    value_config_dim: int = 4
    norm: str = "rmsnorm"
    rope_theta: float = 10000.0
    use_rope: bool = True
    dropout: float = 0.0
    text_width: int = 128
    text_layers: int = 2
    text_heads: int = 4
    text_ffn: int = 512
    text_vocab_size: int = 4096
    action_hidden: int = 256
    head_hidden: int = 256
    head_heads: int = 4
    outcome_classes: int = OUTCOME_CLASSES
    strict_fp32_scores: bool = True

    def __post_init__(self) -> None:
        if self.ffn_type not in {"gelu", "swiglu"}:
            raise ValueError("rl6_unsupported_ffn_type")
        if self.norm not in {"rmsnorm", "layernorm"}:
            raise ValueError("rl6_unsupported_norm")
        if self.d_model <= 0 or self.n_layers <= 0 or self.n_heads <= 0:
            raise ValueError("rl6_invalid_model_shape")
        if self.d_model % self.n_heads:
            raise ValueError("rl6_model_width_not_divisible_by_heads")
        if (self.d_model // self.n_heads) % 2 or self.d_model // self.n_heads < 2:
            raise ValueError("rl6_rope_head_width_must_be_even")
        if self.ffn_dim <= 0 or self.action_cross_layers <= 0:
            raise ValueError("rl6_invalid_model_shape")
        if self.action_cross_layers != 1:
            # The brief froze one separate action cross layer; a different count
            # is a new architecture and must not be smuggled in by a config.
            raise ValueError("rl6_action_cross_layers_must_be_one")
        if self.d_model % self.head_heads:
            raise ValueError("rl6_head_width_not_divisible_by_heads")
        if self.text_width % self.text_heads:
            raise ValueError("rl6_text_width_not_divisible_by_heads")
        if (self.text_width // self.text_heads) % 2 or self.text_width // self.text_heads < 2:
            raise ValueError("rl6_text_rope_head_width_must_be_even")
        if self.value_config_dim < 0 or self.outcome_classes <= 0:
            raise ValueError("rl6_invalid_head_width")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("rl6_invalid_dropout")
        for name in ("vocab_size", "num_kinds", "num_zones", "num_flag_bits",
                     "num_numeric_features", "num_global_features", "num_action_kinds",
                     "num_action_numeric_features", "text_width", "text_layers",
                     "text_ffn", "text_vocab_size", "action_hidden", "head_hidden"):
            if getattr(self, name) <= 0:
                raise ValueError(f"rl6_invalid_{name}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def mfast_256(cls, **overrides: Any) -> Rl6ModelConfig:
        """6 x 256 GELU, 4 x 64 heads, independent 1-layer action cross."""
        base: dict[str, Any] = {
            "name": "MFast-256", "d_model": 256, "n_layers": 6, "n_heads": 4,
            "ffn_dim": 1024, "ffn_type": "gelu", "action_cross_layers": 1,
            "vocab_size": 16384}
        base.update(overrides)
        return cls(**base)

    @classmethod
    def mfast_192(cls, **overrides: Any) -> Rl6ModelConfig:
        """6 x 192 GELU, 3 x 64 heads, independent 1-layer action cross."""
        base: dict[str, Any] = {
            "name": "MFast-192", "d_model": 192, "n_layers": 6, "n_heads": 3,
            "ffn_dim": 768, "ffn_type": "gelu", "action_cross_layers": 1,
            "vocab_size": 16384}
        base.update(overrides)
        return cls(**base)


MFast256 = Rl6ModelConfig.mfast_256
MFast192 = Rl6ModelConfig.mfast_192


@dataclass
class Rl6GpuBatch:
    """Dense, bucketed GPU layout; no wire-format fields live here.

    Mask codes are explicit per feature: ``0`` N/A (feature not applicable),
    ``1`` present (a real value, including 0.0) and ``2`` missing (applicable
    but unknown). Action source/target indices are ``-1`` for an absent role.
    ``text_ids``/``text_valid``/``text_owner`` are optional and only present for
    unknown definitions; when they are None the text encoder is never called.
    ``entity_pos``/``pos_mask`` give RoPE an order only where the public layout
    is ordered. ``floor``/``bosses_cleared``/``ascension`` are public progress;
    None means A0, floor 0, no witnesses (a scores-only batch).
    """

    entity_kind: Tensor
    entity_def: Tensor
    entity_zone: Tensor
    entity_flags: Tensor
    entity_nums: Tensor
    entity_num_mask: Tensor
    scene_valid: Tensor
    global_nums: Tensor
    global_mask: Tensor
    action_kind: Tensor
    action_src_idx: Tensor
    action_dst_idx: Tensor
    action_nums: Tensor
    action_num_mask: Tensor
    action_valid: Tensor
    text_ids: Tensor | None = None
    text_valid: Tensor | None = None
    text_owner: Tensor | None = None
    entity_pos: Tensor | None = None
    pos_mask: Tensor | None = None
    floor: Tensor | None = None
    bosses_cleared: Tensor | None = None
    ascension: Tensor | None = None
    entity_aux_def: Tensor | None = None

    def to(self, device: torch.device | str) -> Rl6GpuBatch:
        """Move every present tensor, preserving None."""
        target = torch.device(device)
        moved = {name: (None if value is None else value.to(target))
                 for name, value in self.__dict__.items()}
        return replace(self, **moved)

    @property
    def batch_size(self) -> int:
        return int(self.entity_kind.shape[0])

    @property
    def scene_len(self) -> int:
        return int(self.entity_kind.shape[1])

    @property
    def action_len(self) -> int:
        return int(self.action_kind.shape[1])

    def validate(self, config: Rl6ModelConfig) -> None:
        """Static layout and range checks; raises before a gather can go astray."""
        scene_shapes: dict[str, tuple[int, ...]] = {}
        for name in ("entity_kind", "entity_def", "entity_zone", "entity_flags",
                     "scene_valid"):
            value = getattr(self, name)
            if value.ndim != 2:
                raise ValueError(f"rl6_batch_{name}_must_be_2d")
            scene_shapes[name] = tuple(value.shape)
        action_shapes: dict[str, tuple[int, ...]] = {}
        for name in ("action_kind", "action_src_idx", "action_dst_idx", "action_valid"):
            value = getattr(self, name)
            if value.ndim != 2:
                raise ValueError(f"rl6_batch_{name}_must_be_2d")
            action_shapes[name] = tuple(value.shape)
        batch, scene = scene_shapes["entity_kind"]
        if scene <= 0 or action_shapes["action_kind"][0] != batch or (
                action_shapes["action_kind"][1] <= 0):
            raise ValueError("rl6_batch_empty")
        if any(shape != (batch, scene) for shape in scene_shapes.values()):
            raise ValueError("rl6_batch_scene_shape_mismatch")
        if any(shape != action_shapes["action_kind"] for shape in action_shapes.values()):
            raise ValueError("rl6_batch_action_shape_mismatch")
        device = self.entity_kind.device
        for name, value in self.__dict__.items():
            if value is not None and value.device != device:
                raise ValueError(f"rl6_batch_{name}_device_mismatch")
        if self.entity_nums.shape != (batch, scene, config.num_numeric_features):
            raise ValueError("rl6_batch_entity_nums_shape")
        if self.entity_num_mask.shape != self.entity_nums.shape:
            raise ValueError("rl6_batch_entity_mask_shape")
        if self.global_nums.shape != (batch, config.num_global_features):
            raise ValueError("rl6_batch_global_shape")
        if self.global_mask.shape != self.global_nums.shape:
            raise ValueError("rl6_batch_global_mask_shape")
        action_len = action_shapes["action_kind"][1]
        if self.action_nums.shape != (batch, action_len,
                                     config.num_action_numeric_features):
            raise ValueError("rl6_batch_action_nums_shape")
        if self.action_num_mask.shape != self.action_nums.shape:
            raise ValueError("rl6_batch_action_mask_shape")
        for name, mask in (("entity", self.entity_num_mask),
                           ("global", self.global_mask),
                           ("action", self.action_num_mask)):
            if mask.dtype.is_floating_point or mask.dtype is torch.bool:
                raise ValueError(f"rl6_batch_{name}_mask_dtype")
            if bool(((mask < 0) | (mask > max(NUM_MASK_CODES))).any()):
                raise ValueError(f"rl6_batch_{name}_mask_code")
        if self.scene_valid.dtype is not torch.bool or self.action_valid.dtype is not torch.bool:
            raise ValueError("rl6_batch_valid_must_be_bool")
        # Moved here from the heads/forward hot path: a captured graph must not
        # call bool(tensor).  Every admitted row still needs a real token and a
        # legal action.
        if not bool(self.scene_valid.any(1).all()):
            raise ValueError("rl6_batch_scene_row_without_tokens")
        if not bool(self.action_valid.any(1).all()):
            raise ValueError("rl6_batch_action_row_without_legal_actions")
        if self.entity_flags.dtype.is_floating_point:
            raise ValueError("rl6_batch_flags_must_be_integer")
        if bool((self.entity_def < 0).any()) or bool(
                (self.entity_def >= config.vocab_size).any()):
            raise ValueError("rl6_batch_entity_def_out_of_range")
        if self.entity_aux_def is not None:
            if self.entity_aux_def.shape != (batch, scene):
                raise ValueError("rl6_batch_entity_aux_def_shape")
            if bool((self.entity_aux_def < 0).any()) or bool(
                    (self.entity_aux_def >= config.vocab_size).any()):
                raise ValueError("rl6_batch_entity_aux_def_out_of_range")
        if bool((self.entity_kind < 0).any()) or bool(
                (self.entity_kind >= config.num_kinds).any()):
            raise ValueError("rl6_batch_entity_kind_out_of_range")
        if bool((self.entity_zone < 0).any()) or bool(
                (self.entity_zone >= config.num_zones).any()):
            raise ValueError("rl6_batch_entity_zone_out_of_range")
        if bool((self.action_kind < 0).any()) or bool(
                (self.action_kind >= config.num_action_kinds).any()):
            raise ValueError("rl6_batch_action_kind_out_of_range")
        if bool((self.entity_flags < 0).any()):
            raise ValueError("rl6_batch_flags_negative")
        if bool((self.action_src_idx < -1).any()) or bool(
                (self.action_src_idx >= scene).any()):
            raise ValueError("rl6_batch_action_src_out_of_range")
        if bool((self.action_dst_idx < -1).any()) or bool(
                (self.action_dst_idx >= scene).any()):
            raise ValueError("rl6_batch_action_dst_out_of_range")
        if self.entity_pos is not None:
            if self.entity_pos.shape != (batch, scene):
                raise ValueError("rl6_batch_entity_pos_shape")
            if bool((self.entity_pos < 0).any()):
                raise ValueError("rl6_batch_entity_pos_negative")
            # The non-persistent RoPE lookup table holds positions 0..4095.
            # Rejecting an explicit out-of-table position at the batch boundary
            # prevents the fast path from silently clamping it.
            if bool((self.entity_pos >= _DEFAULT_POSITION_BUFFER).any()):
                raise ValueError("rl6_batch_entity_pos_exceeds_rope_table")
        if self.pos_mask is not None and (
                self.pos_mask.shape != (batch, scene)
                or self.pos_mask.dtype is not torch.bool):
            raise ValueError("rl6_batch_pos_mask_shape")
        text_ids, text_valid, text_owner = self.text_ids, self.text_valid, self.text_owner
        if (text_ids is None) != (text_valid is None) or (
                text_ids is None) != (text_owner is None):
            raise ValueError("rl6_batch_text_fields_must_be_all_or_none")
        if text_ids is not None:
            assert text_valid is not None and text_owner is not None
            if text_ids.ndim != 2 or text_ids.shape[0] == 0 or text_ids.shape[1] <= 0:
                raise ValueError("rl6_batch_text_shape")
            if text_valid.shape != text_ids.shape:
                raise ValueError("rl6_batch_text_shape")
            if text_valid.dtype is not torch.bool:
                raise ValueError("rl6_batch_text_valid_must_be_bool")
            if bool((text_ids < 0).any()) or bool(
                    (text_ids >= config.text_vocab_size).any()):
                raise ValueError("rl6_batch_text_id_out_of_range")
            if text_owner.shape != (text_ids.shape[0],):
                raise ValueError("rl6_batch_text_owner_shape")
            if bool((text_owner < 0).any()) or bool((text_owner >= batch * scene).any()):
                raise ValueError("rl6_batch_text_owner_out_of_range")
        for name in ("floor", "bosses_cleared", "ascension"):
            value = getattr(self, name)
            if value is not None and value.shape != (batch,):
                raise ValueError(f"rl6_batch_{name}_shape")
        if self.ascension is not None and (bool((self.ascension < 0).any()) or bool(
                (self.ascension > 10).any())):
            raise ValueError("rl6_batch_ascension")
        if self.floor is not None and bool((self.floor < 0).any()):
            raise ValueError("rl6_batch_floor")
        if self.bosses_cleared is not None:
            if bool((self.bosses_cleared < 0).any()):
                raise ValueError("rl6_batch_bosses")
            totals = torch.tensor([BOSS_TOTALS[int(level)] for level in range(11)],
                                  device=self.bosses_cleared.device, dtype=torch.long)
            ascension = (torch.zeros_like(self.bosses_cleared) if self.ascension is None
                         else self.ascension.long())
            if bool((self.bosses_cleared > totals[ascension]).any()):
                raise ValueError("rl6_batch_bosses")


def validate_batch_host(batch: Rl6GpuBatch, config: Rl6ModelConfig) -> None:
    """Run every range/shape admission check on the CPU batch assembly path.

    This must be called before the batch moves to a CUDA device; ``Rl6MFast``
    deliberately contains no value-range assertions in its forward hot path so a
    captured graph never performs a GPU->host synchronisation.
    """
    if not isinstance(batch, Rl6GpuBatch):
        raise TypeError("rl6_validate_batch_host_requires_Rl6GpuBatch")
    if not isinstance(config, Rl6ModelConfig):
        raise TypeError("rl6_validate_batch_host_requires_Rl6ModelConfig")
    if batch.entity_kind.device.type != "cpu":
        raise ValueError("rl6_validate_batch_host_requires_cpu_tensors")
    batch.validate(config)


def validate_text_host(batch: Rl6GpuBatch, config: Rl6ModelConfig) -> None:
    """The cheap tail of host admission used when the C99 decoder owns the
    dense-field checks.

    The native decoder validates every entity/action/range/mask invariant in
    one GIL-free pass before returning; repeating the 25 tensor-wide Python
    passes on every batch only because a dynamic text row exists costs ~0.5 ms
    per 256 rows.  Text ownership and the scalar progress arrays are not part
    of the native dense contract, so they are still checked here.
    """
    if not isinstance(batch, Rl6GpuBatch):
        raise TypeError("rl6_validate_text_host_requires_Rl6GpuBatch")
    if not isinstance(config, Rl6ModelConfig):
        raise TypeError("rl6_validate_text_host_requires_Rl6ModelConfig")
    if batch.entity_kind.device.type != "cpu":
        raise ValueError("rl6_validate_text_host_requires_cpu_tensors")
    batch_size, scene = batch.entity_kind.shape
    text_ids, text_valid, text_owner = batch.text_ids, batch.text_valid, batch.text_owner
    if (text_ids is None) != (text_valid is None) or (
            text_ids is None) != (text_owner is None):
        raise ValueError("rl6_batch_text_fields_must_be_all_or_none")
    if text_ids is not None:
        assert text_valid is not None and text_owner is not None
        if text_ids.ndim != 2 or text_ids.shape[0] == 0 or text_ids.shape[1] <= 0:
            raise ValueError("rl6_batch_text_shape")
        if text_valid.shape != text_ids.shape:
            raise ValueError("rl6_batch_text_shape")
        if text_valid.dtype is not torch.bool:
            raise ValueError("rl6_batch_text_valid_must_be_bool")
        if bool((text_ids < 0).any()) or bool(
                (text_ids >= config.text_vocab_size).any()):
            raise ValueError("rl6_batch_text_id_out_of_range")
        if text_owner.shape != (text_ids.shape[0],):
            raise ValueError("rl6_batch_text_owner_shape")
        if bool((text_owner < 0).any()) or bool(
                (text_owner >= batch_size * scene).any()):
            raise ValueError("rl6_batch_text_owner_out_of_range")
    for name in ("floor", "bosses_cleared", "ascension"):
        value = getattr(batch, name)
        if value is not None and value.shape != (batch_size,):
            raise ValueError(f"rl6_batch_{name}_shape")
    if batch.ascension is not None and (bool((batch.ascension < 0).any()) or bool(
            (batch.ascension > 10).any())):
        raise ValueError("rl6_batch_ascension")
    if batch.floor is not None and bool((batch.floor < 0).any()):
        raise ValueError("rl6_batch_floor")
    if batch.bosses_cleared is not None and bool((batch.bosses_cleared < 0).any()):
        raise ValueError("rl6_batch_bosses")


class _RmsNorm(nn.Module):
    """RMSNorm without a bias (the pre-norm stream's normalisation)."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value: Tensor) -> Tensor:
        return cast(Tensor, F.rms_norm(value, (value.shape[-1],), self.weight, self.eps))


def _norm(config: Rl6ModelConfig, width: int) -> nn.Module:
    return _RmsNorm(width) if config.norm == "rmsnorm" else nn.LayerNorm(width)


def _signed_log(value: Tensor) -> Tensor:
    return torch.sign(value) * torch.log1p(value.abs())


def _sinusoidal_positions(length: int, width: int, *, device: torch.device,
                          dtype: torch.dtype) -> Tensor:
    if width % 2:
        raise ValueError("rl6_sinusoid_width_must_be_even")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    inverse = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32)
                        * (-math.log(10000.0) / width))
    angles = position * inverse
    encoded = torch.empty(length, width, device=device, dtype=torch.float32)
    encoded[:, 0::2] = torch.sin(angles)
    encoded[:, 1::2] = torch.cos(angles)
    return encoded.to(dtype)


def _rope_cos_sin(positions: Tensor, pos_mask: Tensor, inverse: Tensor,
                  dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Compute RoPE ``(cos, sin)`` once per forward for all scene layers."""
    angles = positions.float().unsqueeze(-1) * inverse
    angles = torch.where(pos_mask.unsqueeze(-1), angles, torch.zeros_like(angles))
    return angles.cos().unsqueeze(2).to(dtype), angles.sin().unsqueeze(2).to(dtype)


def _apply_rope(value: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    half = value.shape[-1] // 2
    left, right = value[..., :half], value[..., half:]
    return torch.cat((left * cosine - right * sine, left * sine + right * cosine), dim=-1)


def _rope(value: Tensor, positions: Tensor, pos_mask: Tensor, inverse: Tensor) -> Tensor:
    """Rotate [B, L, H, hd] by position; masked tokens get angle exactly zero."""
    cosine, sine = _rope_cos_sin(positions, pos_mask, inverse, value.dtype)
    return _apply_rope(value, cosine, sine)


class _NumericTables(nn.Module):
    """Per-feature scalar projection with explicit N/A / present / missing terms."""

    def __init__(self, features: int, width: int) -> None:
        super().__init__()
        self.slope = nn.Embedding(features, width)
        self.bias = nn.Embedding(features, width)
        self.missing = nn.Embedding(features, width)
        self.not_applicable = nn.Embedding(features, width)

    def feature_matrix(self, numbers: Tensor, mask: Tensor) -> Tensor:
        """Build the ``[..., 4*F]`` dense input vector for fused GEMM."""
        present_bool = mask == NUM_PRESENT
        present = present_bool.to(numbers.dtype)
        missing = (mask == NUM_MISSING).to(numbers.dtype)
        absent = (mask == NUM_NA).to(numbers.dtype)
        values = _signed_log(numbers.float()).to(numbers.dtype)
        values = torch.where(present_bool, values, torch.zeros_like(values))
        return torch.cat((values, present, missing, absent), dim=-1)

    def packed_weight(self) -> Tensor:
        return torch.cat((self.slope.weight, self.bias.weight,
                          self.missing.weight, self.not_applicable.weight), dim=0)

    def forward(self, numbers: Tensor, mask: Tensor) -> Tensor:
        return cast(Tensor, self.feature_matrix(numbers, mask) @ self.packed_weight())


class _Rl6Layer(nn.Module):
    """Pre-norm scene block: RoPE self-attention + GELU/SwiGLU FFN."""

    def __init__(self, config: Rl6ModelConfig, width: int | None = None,
                 n_heads: int | None = None, ffn_dim: int | None = None,
                 ffn_type: str | None = None, *, use_rope: bool | None = None) -> None:
        super().__init__()
        self.width = config.d_model if width is None else width
        self.n_heads = config.n_heads if n_heads is None else n_heads
        self.head_dim = self.width // self.n_heads
        self.ffn_type = config.ffn_type if ffn_type is None else ffn_type
        self.dropout = config.dropout
        self.use_rope = config.use_rope if use_rope is None else use_rope
        inner = config.ffn_dim if ffn_dim is None else ffn_dim
        self.register_buffer(
            "rope_inverse",
            1.0 / (config.rope_theta ** (torch.arange(
                0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)),
            persistent=False)
        self.norm1 = _norm(config, self.width)
        self.qkv = nn.Linear(self.width, 3 * self.width)
        self.output = nn.Linear(self.width, self.width)
        self.norm2 = _norm(config, self.width)
        if self.ffn_type == "gelu":
            self.linear1 = nn.Linear(self.width, inner)
            self.linear2 = nn.Linear(inner, self.width)
        else:
            self.gate_up = nn.Linear(self.width, 2 * inner)
            self.down = nn.Linear(inner, self.width)

    def _feed_forward(self, value: Tensor) -> Tensor:
        if self.ffn_type == "gelu":
            return cast(Tensor, self.linear2(F.gelu(self.linear1(value))))
        gate, up = self.gate_up(value).chunk(2, dim=-1)
        return cast(Tensor, self.down(F.silu(gate) * up))

    def forward(self, value: Tensor, valid: Tensor, positions: Tensor,
                pos_mask: Tensor, attn_mask: Tensor | None = None,
                rope_cos_sin: tuple[Tensor, Tensor] | None = None) -> Tensor:
        batch, length, _ = value.shape
        hidden = self.norm1(value)
        query, key, val = self.qkv(hidden).view(
            batch, length, 3, self.n_heads, self.head_dim).unbind(2)
        if self.use_rope:
            if rope_cos_sin is not None:
                cosine, sine = rope_cos_sin
                query = _apply_rope(query, cosine, sine)
                key = _apply_rope(key, cosine, sine)
            else:
                query = _rope(query, positions, pos_mask, self.rope_inverse)
                key = _rope(key, positions, pos_mask, self.rope_inverse)
        if attn_mask is None:
            attn_mask = _attention_mask(valid, query.dtype)
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2),
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        attended = attended.transpose(1, 2).reshape(batch, length, self.width)
        value = value + self.output(attended)
        hidden = self._feed_forward(self.norm2(value))
        if self.training and self.dropout:
            hidden = F.dropout(hidden, self.dropout)
        return value + hidden


class _Rl6CrossLayer(nn.Module):
    """One action-query cross-attention block over the encoded scene."""

    def __init__(self, config: Rl6ModelConfig) -> None:
        super().__init__()
        self.width = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.norm_query = _norm(config, self.width)
        self.norm_scene = _norm(config, self.width)
        self.query = nn.Linear(self.width, self.width)
        self.key_value = nn.Linear(self.width, 2 * self.width)
        self.output = nn.Linear(self.width, self.width)
        self.norm_ffn = _norm(config, self.width)
        if config.ffn_type == "gelu":
            self.linear1 = nn.Linear(self.width, config.ffn_dim)
            self.linear2 = nn.Linear(config.ffn_dim, self.width)
        else:
            self.gate_up = nn.Linear(self.width, 2 * config.ffn_dim)
            self.down = nn.Linear(config.ffn_dim, self.width)

    def forward(self, action: Tensor, scene: Tensor, valid: Tensor,
                attn_mask: Tensor | None = None) -> Tensor:
        batch, actions, _ = action.shape
        keys = scene.shape[1]
        query = self.query(self.norm_query(action)).view(
            batch, actions, self.n_heads, self.head_dim).transpose(1, 2)
        key, value = self.key_value(self.norm_scene(scene)).view(
            batch, keys, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if attn_mask is None:
            attn_mask = _attention_mask(valid, query.dtype)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        attended = attended.transpose(1, 2).reshape(batch, actions, self.width)
        action = action + self.output(attended)
        hidden = self.norm_ffn(action)
        if hasattr(self, "gate_up"):
            gate, up = self.gate_up(hidden).chunk(2, dim=-1)
            hidden = self.down(F.silu(gate) * up)
        else:
            hidden = self.linear2(F.gelu(self.linear1(hidden)))
        if self.training and self.dropout:
            hidden = F.dropout(hidden, self.dropout)
        return action + hidden


@dataclass
class Rl6ForwardOutput:
    """Policy scores [B, A] (invalid = -inf), outcome logits [B, C], HP [B]."""

    scores: Tensor
    outcome_logits: Tensor
    hp: Tensor
    pooled: Tensor


# DDP's static-graph first-iteration sink flattens the forward output with
# ``torch.utils._pytree``; a plain dataclass is a single opaque leaf there, which
# disconnects the sink from autograd and silently skips that first all-reduce.
# Registering the output as a pytree node keeps ``find_unused_parameters`` /
# ``static_graph`` reductions attached to the actual output tensors.
try:  # pragma: no cover - registration has no data-dependent branch
    from torch.utils import _pytree as _torch_pytree

    _torch_pytree.register_dataclass(Rl6ForwardOutput)
except (ImportError, RuntimeError, ValueError):
    pass


class Rl6MFast(nn.Module):
    """The configurable MFast trunk, action readout and shared value heads."""

    def __init__(self, config: Rl6ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or Rl6ModelConfig.mfast_256()
        cfg = self.config
        self.entity_def = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.entity_kind = nn.Embedding(cfg.num_kinds, cfg.d_model)
        self.entity_zone = nn.Embedding(cfg.num_zones, cfg.d_model)
        self.flag_bits = nn.Embedding(cfg.num_flag_bits, cfg.d_model)
        self.entity_numbers = _NumericTables(cfg.num_numeric_features, cfg.d_model)
        self.global_base = nn.Parameter(torch.zeros(cfg.d_model))
        self.aux_def_scale = nn.Parameter(torch.full((cfg.d_model,), 0.25))
        self.global_numbers = _NumericTables(cfg.num_global_features, cfg.d_model)
        self.layers = nn.ModuleList([
            _Rl6Layer(cfg) for _ in range(cfg.n_layers)])
        self.action_kind = nn.Embedding(cfg.num_action_kinds, cfg.d_model)
        self.absent_source = nn.Parameter(torch.zeros(cfg.d_model))
        self.absent_target = nn.Parameter(torch.zeros(cfg.d_model))
        self.source_role_scale = nn.Parameter(torch.ones(cfg.d_model))
        self.target_role_scale = nn.Parameter(torch.full((cfg.d_model,), 0.95))
        self.action_numbers = _NumericTables(cfg.num_action_numeric_features, cfg.d_model)
        self.cross_layers = nn.ModuleList([
            _Rl6CrossLayer(cfg) for _ in range(cfg.action_cross_layers)])
        self.score_head = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.action_hidden), nn.GELU(),
            nn.Linear(cfg.action_hidden, 1))
        self.outcome_hp = Rl6OutcomeHpHeads(
            cfg.d_model, cfg.outcome_classes, cfg.value_config_dim,
            hidden=cfg.head_hidden, n_heads=cfg.head_heads)
        self.text_token = nn.Embedding(cfg.text_vocab_size, cfg.text_width,
                                       padding_idx=0)
        self.text_layers = nn.ModuleList([
            _Rl6Layer(cfg, width=cfg.text_width, n_heads=cfg.text_heads,
                      ffn_dim=cfg.text_ffn, ffn_type="gelu")
            for _ in range(cfg.text_layers)])
        self.text_projection = nn.Linear(cfg.text_width, cfg.d_model)
        # Hot-path constants: registered (not persistent, so `state_dict` keys and
        # checkpoints are unchanged) instead of re-allocating per forward.
        self.register_buffer(
            "flag_bit_shifts", torch.arange(cfg.num_flag_bits, dtype=torch.long),
            persistent=False)
        self.register_buffer(
            "entity_positions_default", torch.arange(_DEFAULT_POSITION_BUFFER,
                                                     dtype=torch.long),
            persistent=False)
        # Pre-computed RoPE trig lookup tables (non-persistent: state_dict is
        # unchanged).  Row 0 has angle 0 (cos=1, sin=0), so unordered tokens
        # map to index 0 and skip transcendental cos/sin kernels every forward.
        if cfg.use_rope and len(self.layers) > 0:
            rope_pos = torch.arange(4096, dtype=torch.float32).unsqueeze(1)
            rope_angles = rope_pos * self.layers[0].rope_inverse
            self.register_buffer("rope_cos_table", rope_angles.cos(), persistent=False)
            self.register_buffer("rope_sin_table", rope_angles.sin(), persistent=False)
        else:
            self.register_buffer("rope_cos_table", torch.empty(0), persistent=False)
            self.register_buffer("rope_sin_table", torch.empty(0), persistent=False)
        # Runtime diagnostic only (no state, no gradient): 0 when no text fallback.
        self.text_encoder_calls = 0
        self.apply(_small_init)
        with torch.no_grad():
            self.entity_def.weight[0].zero_()
            self.text_token.weight[0].zero_()

    def _flag_vectors(self, flags: Tensor) -> Tensor:
        values = ((flags.unsqueeze(-1) >> self.flag_bit_shifts) & 1).to(
            self.flag_bits.weight.dtype)
        return cast(Tensor, values @ self.flag_bits.weight)

    def _default_positions(self, rows: int, length: int, *, device: torch.device
                           ) -> Tensor:
        """``arange(length)`` as a slice/expand of the registered buffer."""
        if length <= self.entity_positions_default.numel():
            return self.entity_positions_default[:length].expand(rows, length)
        return torch.arange(length, device=device, dtype=torch.long).expand(rows, length)

    def _rope_table_lookup(self, positions: Tensor, pos_mask: Tensor,
                           dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """O(1) RoPE (cos, sin) gather with zero host sync (angle 0 when masked)."""
        limit = self.rope_cos_table.shape[0] - 1
        eff_pos = torch.where(pos_mask, positions, torch.zeros_like(positions))
        eff_pos = eff_pos.clamp(0, limit)
        cosine = F.embedding(eff_pos, self.rope_cos_table).unsqueeze(2).to(dtype)
        sine = F.embedding(eff_pos, self.rope_sin_table).unsqueeze(2).to(dtype)
        return cosine, sine

    def freeze_text_encoder_for_closed_vocab(self) -> tuple[str, ...]:
        """Freeze the unknown-definition text encoder for a closed vocabulary.

        When every definition is known, ``text_ids`` is never present and the
        encoder receives no gradient.  Freezing its parameters lets DDP run with
        ``find_unused_parameters=False`` (and ``static_graph=True``), removing the
        per-backward Python graph traversal that dominated the A100 step time.
        Returns the frozen parameter names for the caller's audit trail.
        """
        frozen: list[str] = []
        for module in (self.text_token, self.text_layers, self.text_projection):
            for name, parameter in module.named_parameters():
                parameter.requires_grad_(False)
                prefix = ("text_token" if module is self.text_token else
                          "text_layers" if module is self.text_layers
                          else "text_projection")
                frozen.append(prefix if not name else f"{prefix}.{name}")
        return tuple(frozen)

    def _encode_text(self, ids: Tensor, valid: Tensor) -> Tensor:
        rows, length = ids.shape
        vectors = self.text_token(ids)
        vectors = vectors + _sinusoidal_positions(
            length, self.config.text_width, device=ids.device, dtype=vectors.dtype)
        positions = self._default_positions(rows, length, device=ids.device)
        for layer in self.text_layers:
            vectors = layer(vectors, valid, positions, valid)
        denominator = valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (vectors * valid.unsqueeze(-1)).sum(1) / denominator
        return cast(Tensor, self.text_projection(pooled))

    def _scene_tokens(self, batch: Rl6GpuBatch) -> Tensor:
        cfg = self.config
        batch_size, length = batch.entity_kind.shape
        # Fuse numeric tables (4*36=144), flag bits (16), entity_kind (64) and
        # entity_zone (32) into one 256-wide Tensor Core GEMM.  This keeps the
        # exact same state_dict weights and math while eliminating 4 tiny
        # matmuls + atomicAdd contention in embedding_dense_backward on
        # entity_kind and entity_zone.
        num_feat = self.entity_numbers.feature_matrix(
            batch.entity_nums, batch.entity_num_mask)
        feat_dtype = num_feat.dtype
        flag_feat = ((batch.entity_flags.unsqueeze(-1) >> self.flag_bit_shifts) & 1).to(
            feat_dtype)
        kind_feat = F.one_hot(batch.entity_kind, cfg.num_kinds).to(feat_dtype)
        zone_feat = F.one_hot(batch.entity_zone, cfg.num_zones).to(feat_dtype)
        packed_in = torch.cat((num_feat, flag_feat, kind_feat, zone_feat), dim=-1)
        packed_w = torch.cat((
            self.entity_numbers.packed_weight(),
            self.flag_bits.weight,
            self.entity_kind.weight,
            self.entity_zone.weight,
        ), dim=0)
        tokens = self.entity_def(batch.entity_def) + (packed_in @ packed_w)
        if batch.entity_aux_def is not None:
            tokens = tokens + (
                self.entity_def(batch.entity_aux_def) * self.aux_def_scale.to(tokens.dtype)
            )
        else:
            tokens = tokens + (self.aux_def_scale.to(tokens.dtype) * 0.0)
        text_ids, text_valid, text_owner = (
            batch.text_ids, batch.text_valid, batch.text_owner)
        if text_ids is not None and text_ids.numel():
            if text_valid is None or text_owner is None:
                raise ValueError("rl6_batch_text_fields_must_be_all_or_none")
            self.text_encoder_calls += 1
            vectors = self._encode_text(text_ids, text_valid)
            tokens = tokens.reshape(batch_size * length, cfg.d_model).index_add(
                0, text_owner, vectors.to(tokens.dtype)).view(batch_size, length, cfg.d_model)
        global_token = self.global_base + self.global_numbers(
            batch.global_nums, batch.global_mask)
        return torch.cat((global_token[:, None], tokens), dim=1)

    def _gather_roles(self, scene: Tensor, index: Tensor, absent: Tensor) -> Tensor:
        safe = index.clamp(min=0)
        gathered = torch.gather(scene, 1, safe.unsqueeze(-1).expand(
            -1, -1, scene.shape[-1]))
        missing = (index < 0).unsqueeze(-1)
        return torch.where(missing, absent.view(1, 1, -1).expand_as(gathered), gathered)

    def score_actions(self, features: Tensor) -> Tensor:
        """Action scores; strict FP32 when configured (no BF16 common-offset loss)."""
        if not self.config.strict_fp32_scores:
            return self.score_head(features).squeeze(-1).float()
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.score_head(features.float()).squeeze(-1).float()

    @staticmethod
    def _progress(batch: Rl6GpuBatch, size: int, device: torch.device
                  ) -> tuple[Tensor, Tensor, Tensor]:
        values = []
        for name in ("ascension", "floor", "bosses_cleared"):
            field_value = getattr(batch, name)
            values.append(torch.zeros(size, dtype=torch.long, device=device)
                          if field_value is None
                          else field_value.to(device=device, dtype=torch.long))
        return values[0], values[1], values[2]

    def forward(self, batch: Rl6GpuBatch, *, value_config: Tensor | None = None,
                validate: bool = False) -> Rl6ForwardOutput:
        """One dense forward; `validate` is an explicit admission-boundary choice.

        The default hot path performs no host synchronisation. Call
        `batch.validate(config)` once where the batch is built (the wire/prepare
        boundary); pass `validate=True` only for one-off diagnostics.
        """
        cfg = self.config
        device = self.entity_def.weight.device
        if batch.entity_kind.device != device:
            raise ValueError("rl6_batch_device_mismatch")
        if validate:
            batch.validate(cfg)
        batch_size, length = batch.entity_kind.shape
        actions = batch.action_kind.shape[1]
        tokens = self._scene_tokens(batch)
        scene_valid = torch.cat((
            torch.ones(batch_size, 1, dtype=torch.bool, device=device),
            batch.scene_valid), dim=1)
        if batch.entity_pos is None:
            positions = self._default_positions(batch_size, length, device=device)
        else:
            positions = batch.entity_pos.to(device=device, dtype=torch.long)
        if batch.pos_mask is None:
            ordered = torch.ones(batch_size, length, dtype=torch.bool, device=device)
        else:
            ordered = batch.pos_mask.to(device=device)
        ordered = ordered & batch.scene_valid
        positions = torch.cat((
            torch.zeros(batch_size, 1, dtype=torch.long, device=device), positions), dim=1)
        ordered = torch.cat((
            torch.zeros(batch_size, 1, dtype=torch.bool, device=device), ordered), dim=1)
        # Build the broadcast key mask and RoPE trig tables once and reuse them
        # across every scene layer (avoiding 12x redundant sin/cos kernels).
        mask_dtype = (torch.get_autocast_dtype(device.type)
                      if torch.is_autocast_enabled(device.type) else tokens.dtype)
        attention_mask = _attention_mask(scene_valid, mask_dtype)
        rope_table = self.rope_cos_table.shape[0]
        if cfg.use_rope and len(self.layers) > 0:
            if positions.shape[1] <= rope_table:
                # Zero-sync 4096-row lookup fast path for every real STS2 frame.
                rope_cos_sin = self._rope_table_lookup(positions, ordered, mask_dtype)
            else:
                # Never clamp a longer sequence into the table: compute the exact
                # angles for this forward instead (correct, slightly slower).
                rope_cos_sin = _rope_cos_sin(
                    positions, ordered, self.layers[0].rope_inverse, mask_dtype)
        else:
            rope_cos_sin = None
        hidden = tokens
        for layer in self.layers:
            hidden = layer(hidden, scene_valid, positions, ordered,
                           attention_mask, rope_cos_sin=rope_cos_sin)
        entity_hidden = hidden[:, 1:]
        denominator = scene_valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (hidden * scene_valid.unsqueeze(-1)).sum(1) / denominator
        act_num_feat = self.action_numbers.feature_matrix(
            batch.action_nums, batch.action_num_mask)
        act_kind_feat = F.one_hot(batch.action_kind, cfg.num_action_kinds).to(
            act_num_feat.dtype)
        action = torch.cat((act_num_feat, act_kind_feat), dim=-1) @ torch.cat((
            self.action_numbers.packed_weight(),
            self.action_kind.weight,
        ), dim=0)
        action = action + self._gather_roles(
            entity_hidden, batch.action_src_idx, self.absent_source
        ) * self.source_role_scale.to(action.dtype)
        action = action + self._gather_roles(
            entity_hidden, batch.action_dst_idx, self.absent_target
        ) * self.target_role_scale.to(action.dtype)
        for layer in self.cross_layers:
            action = layer(action, hidden, scene_valid, attention_mask)
        features = torch.cat((
            action, pooled[:, None, :].expand(-1, actions, -1)), dim=-1)
        scores = self.score_actions(features)
        scores = scores.masked_fill(~batch.action_valid, -torch.inf)
        logits, hp = self.outcome_hp(hidden, scene_valid, pooled, value_config)
        ascension, floor, bosses = self._progress(batch, batch_size, device)
        legal = legal_outcome_mask_batch(
            ascension, floor, bosses, device=device,
            class_floors=self.outcome_hp._outcome_floor,
            class_witnesses=self.outcome_hp._outcome_clears,
            boss_totals=self.outcome_hp._outcome_boss_totals)
        logits = logits.masked_fill(~legal, -torch.inf)
        if scores.shape != (batch_size, actions) or logits.shape != (
                batch_size, cfg.outcome_classes) or hp.shape != (batch_size,):
            raise ValueError("rl6_forward_output_shape")
        if cfg.outcome_classes != logits.shape[1]:
            raise ValueError("rl6_outcome_class_width_mismatch")
        return Rl6ForwardOutput(scores=scores, outcome_logits=logits, hp=hp,
                                pooled=pooled)

    def parameter_groups(self, actor_lr: float, head_lr: float
                         ) -> list[dict[str, object]]:
        """Actor/head split for Cooling v2.1's decoupled `head_lr`."""
        head_parameters = list(self.outcome_hp.parameters())
        head_ids = {id(parameter) for parameter in head_parameters}
        actor_parameters = [parameter for parameter in self.parameters()
                            if id(parameter) not in head_ids]
        covered = [id(parameter) for parameter in actor_parameters + head_parameters]
        expected = [id(parameter) for parameter in self.parameters()]
        if len(covered) != len(set(covered)) or set(covered) != set(expected):
            raise RuntimeError("rl6_parameter_groups_not_a_partition")
        return [
            {"name": "actor", "lr": actor_lr, "params": actor_parameters},
            {"name": "heads", "lr": head_lr, "params": head_parameters},
        ]


def _ffn_parameter_count(width: int, ffn_dim: int, ffn_type: str) -> int:
    if ffn_type == "gelu":
        return 2 * width * ffn_dim + ffn_dim + width
    return 3 * width * ffn_dim + 2 * ffn_dim + width


def _cross_layer_parameter_count(config: Rl6ModelConfig) -> int:
    """One action cross layer: three norms, q/kv/out projections and the FFN."""
    width = config.d_model
    total = (3 * width if config.norm == "rmsnorm" else 6 * width)
    total += width * width + width
    total += 2 * width * width + 2 * width
    total += width * width + width
    return total + _ffn_parameter_count(width, config.ffn_dim, config.ffn_type)


def _layer_parameter_count(config: Rl6ModelConfig, width: int, n_heads: int,
                           ffn_dim: int, ffn_type: str) -> int:
    """One pre-norm block: two norms, qkv+out, FFN (no position parameters)."""
    del n_heads  # head count does not change the parameter count
    total = (2 * width if config.norm == "rmsnorm" else 4 * width)
    total += 3 * width * width + 3 * width
    total += width * width + width
    if ffn_type == "gelu":
        total += 2 * width * ffn_dim + ffn_dim + width
    else:
        total += 3 * width * ffn_dim + 2 * ffn_dim + width
    return total


def analytical_parameter_count(config: Rl6ModelConfig) -> int:
    """Parameter count of the module this file builds, term by term."""
    width = config.d_model
    total = config.vocab_size * width + width
    total += config.num_kinds * width + config.num_zones * width
    total += config.num_flag_bits * width
    total += 4 * config.num_numeric_features * width
    total += 4 * config.num_global_features * width + width
    total += config.n_layers * _layer_parameter_count(
        config, width, config.n_heads, config.ffn_dim, config.ffn_type)
    total += config.num_action_kinds * width + 4 * width
    total += 4 * config.num_action_numeric_features * width
    total += config.action_cross_layers * _cross_layer_parameter_count(config)
    # Score head: [2d -> action_hidden] then [action_hidden -> 1].
    total += 2 * width * config.action_hidden + config.action_hidden
    total += config.action_hidden + 1
    # Outcome and HP readouts: query, multi-head attention, 2-layer MLP.
    for out_features in (config.outcome_classes, 1):
        total += width
        total += 4 * width * width + 4 * width
        total += 2 * width * config.head_hidden + config.head_hidden
        total += config.head_hidden * config.head_hidden + config.head_hidden
        total += config.head_hidden * out_features + out_features
    if config.value_config_dim:
        total += 2 * config.head_hidden * config.value_config_dim
    total += config.text_vocab_size * config.text_width
    total += config.text_layers * _layer_parameter_count(
        config, config.text_width, config.text_heads, config.text_ffn, "gelu")
    total += config.text_width * width + width
    return total


def _ffn_flops_per_token(config: Rl6ModelConfig) -> int:
    return (4 if config.ffn_type == "gelu" else 6) * config.d_model * config.ffn_dim


def estimate_flops_breakdown(config: Rl6ModelConfig, scene_len: int, action_len: int,
                             text_tokens: int = 0) -> dict[str, int]:
    """FLOPs of one row's forward, following Codex audit section 4's accounting.

    Counts multiply-adds as two FLOPs for the four projections (``8 d^2`` per
    token), attention's two ``L x L x d`` products (``4 d L^2``) and the FFN
    (``4 d h`` GELU / ``6 d h`` SwiGLU). Norms, softmax and activations are
    excluded, as in the audit's roofline. `text_tokens` defaults to zero: a row
    whose definitions are all known runs the text encoder zero times.
    """
    if type(scene_len) is not int or scene_len < 0 or type(action_len) is not int or (
            action_len < 0) or type(text_tokens) is not int or text_tokens < 0:
        raise ValueError("rl6_invalid_flop_shape")
    width = config.d_model
    ffn = _ffn_flops_per_token(config)
    scene = config.n_layers * (scene_len * (8 * width * width + ffn)
                               + 4 * width * scene_len * scene_len)
    action = config.action_cross_layers * (
        action_len * (8 * width * width + ffn)
        + 4 * width * action_len * scene_len)
    score = action_len * (4 * width * config.action_hidden + 2 * config.action_hidden)
    heads = 0
    for out_features in (config.outcome_classes, 1):
        heads += 8 * width * width + 4 * width * scene_len
        heads += 4 * width * config.head_hidden
        heads += 2 * config.head_hidden * config.head_hidden
        heads += 2 * config.head_hidden * out_features
    value_config = 0
    if config.value_config_dim:
        value_config = 4 * config.value_config_dim * config.head_hidden
    text = 0
    if text_tokens:
        text_width = config.text_width
        text = config.text_layers * (
            text_tokens * (8 * text_width * text_width + 4 * text_width * config.text_ffn)
            + 4 * text_width * text_tokens * text_tokens)
        text += 2 * text_width * width * text_tokens
    return {"scene": scene, "action": action, "score": score, "heads": heads,
            "value_config": value_config, "text": text,
            "total": scene + action + score + heads + value_config + text}


def estimate_flops_per_row(config: Rl6ModelConfig, scene_len: int, action_len: int,
                           text_tokens: int = 0) -> int:
    """Total analytical forward FLOPs of one row (see `estimate_flops_breakdown`)."""
    return estimate_flops_breakdown(config, scene_len, action_len, text_tokens)["total"]
