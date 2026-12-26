"""CPU actor from RL6 MFast-192 (e8d2853ad).

Parameter names and operations follow the published model. Only the shared
trunk and action readout are needed for choosing from a public catalog.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

NUM_NA, NUM_PRESENT, NUM_MISSING = 0, 1, 2
POSITION_LIMIT = 4096
TEXT_LIMIT = 512


@dataclass(frozen=True)
class ActorConfig:
    """Architecture and contract widths of one MFast candidate."""

    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 3
    ffn_dim: int = 768
    action_cross_layers: int = 1
    vocab_size: int = 16384
    num_kinds: int = 64
    num_zones: int = 32
    num_flag_bits: int = 16
    num_numeric_features: int = 36
    num_global_features: int = 22
    num_action_kinds: int = 64
    num_action_numeric_features: int = 15
    rope_theta: float = 10000.0
    text_width: int = 128
    text_layers: int = 2
    text_heads: int = 4
    text_ffn: int = 512
    text_vocab_size: int = 4096
    action_hidden: int = 256

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class DenseBatch:
    """Dense, bucketed actor layout; no wire-format fields live here.

    Mask codes are explicit per feature: ``0`` N/A (feature not applicable),
    ``1`` present (a real value, including 0.0) and ``2`` missing (applicable
    but unknown). Action source/target indices are ``-1`` for an absent role.
    ``text_ids``/``text_valid``/``text_owner`` are optional and only present for
    unknown definitions; when they are None the text encoder is never called.
    Public input preparation checks model limits before
    padding, while the P1 reader checks public references and tri-state codes.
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
    entity_pos: Tensor
    pos_mask: Tensor
    entity_aux_def: Tensor
    text_ids: Tensor | None = None
    text_valid: Tensor | None = None
    text_owner: Tensor | None = None
    step_fraction: Tensor | None = None  # completed decisions / episode limit

    # Only the critic needs the public facts for the outcome mask.
    floor: Tensor | None = None
    ascension: Tensor | None = None
    bosses_cleared: Tensor | None = None

    def validate(self, config: ActorConfig) -> None:
        """Validate directly supplied tensors (native training rows bypass P1)."""
        if self.entity_kind.ndim != 2 or self.action_kind.ndim != 2:
            raise ValueError("rl6_batch_expected_2d")
        batch, scene = self.entity_kind.shape
        actions = self.action_kind.shape[1]
        if not batch or not scene or not actions:
            raise ValueError("rl6_batch_empty")

        def check(name: str, shape: tuple[int, ...], dtype: torch.dtype,
                  limit: int | None = None, low: int = 0) -> Tensor:
            value = getattr(self, name)
            if value is None or value.shape != shape or value.dtype != dtype:
                raise ValueError(f"rl6_batch_{name}_shape_or_dtype")
            if value.device != self.entity_kind.device:
                raise ValueError(f"rl6_batch_{name}_device_mismatch")
            if limit is not None and not ((value >= low) & (value < limit)).all():
                raise ValueError(f"rl6_batch_{name}_out_of_range")
            return value

        entities = (batch, scene)
        catalog = (batch, actions)
        for name, limit in (("entity_kind", config.num_kinds),
                            ("entity_def", config.vocab_size),
                            ("entity_aux_def", config.vocab_size),
                            ("entity_zone", config.num_zones),
                            ("entity_flags", 1 << config.num_flag_bits),
                            ("entity_pos", POSITION_LIMIT)):
            check(name, entities, torch.long, limit)
        check("pos_mask", entities, torch.bool)
        check("action_kind", catalog, torch.long, config.num_action_kinds)
        for name in ("action_src_idx", "action_dst_idx"):
            check(name, catalog, torch.long, scene, -1)
        for name, shape in (("scene_valid", entities), ("action_valid", catalog)):
            if not check(name, shape, torch.bool).any(1).all():
                raise ValueError(f"rl6_batch_{name}_empty_row")
        for numbers, mask, shape in (
                ("entity_nums", "entity_num_mask", (*entities, config.num_numeric_features)),
                ("global_nums", "global_mask", (batch, config.num_global_features)),
                ("action_nums", "action_num_mask", (*catalog, config.num_action_numeric_features))):
            check(numbers, shape, torch.float32)
            check(mask, shape, torch.int8, NUM_MISSING + 1)
        if self.step_fraction is not None:
            check("step_fraction", (batch,), torch.float32, 1)
        if self.text_ids is None:
            if self.text_valid is not None or self.text_owner is not None:
                raise ValueError("rl6_batch_text_fields_must_be_all_or_none")
        else:
            rows, width = self.text_ids.shape
            if not rows or not 0 < width <= TEXT_LIMIT:
                raise ValueError("rl6_batch_text_shape")
            check("text_ids", (rows, width), torch.long, config.text_vocab_size)
            check("text_valid", (rows, width), torch.bool)
            check("text_owner", (rows,), torch.long, batch * scene)


class _RmsNorm(nn.Module):
    """RMSNorm without a bias (the pre-norm stream's normalisation)."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value: Tensor) -> Tensor:
        return F.rms_norm(value, (value.shape[-1],), self.weight, self.eps)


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


def _apply_rope(value: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    half = value.shape[-1] // 2
    left, right = value[..., :half], value[..., half:]
    return torch.cat((left * cosine - right * sine, left * sine + right * cosine), dim=-1)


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
        return self.feature_matrix(numbers, mask) @ self.packed_weight()


class _Rl6Layer(nn.Module):
    """Pre-norm scene block: RoPE self-attention + GELU FFN."""

    def __init__(self, config: ActorConfig, width: int | None = None,
                 n_heads: int | None = None, ffn_dim: int | None = None) -> None:
        super().__init__()
        self.width = config.d_model if width is None else width
        self.n_heads = config.n_heads if n_heads is None else n_heads
        self.head_dim = self.width // self.n_heads
        inner = config.ffn_dim if ffn_dim is None else ffn_dim
        self.norm1 = _RmsNorm(self.width)
        self.qkv = nn.Linear(self.width, 3 * self.width)
        self.output = nn.Linear(self.width, self.width)
        self.norm2 = _RmsNorm(self.width)
        self.linear1 = nn.Linear(self.width, inner)
        self.linear2 = nn.Linear(inner, self.width)

    def forward(self, value: Tensor, attn_mask: Tensor,
                rope_cos_sin: tuple[Tensor, Tensor]) -> Tensor:
        batch, length, _ = value.shape
        hidden = self.norm1(value)
        query, key, val = self.qkv(hidden).view(
            batch, length, 3, self.n_heads, self.head_dim).unbind(2)
        cosine, sine = rope_cos_sin
        query = _apply_rope(query, cosine, sine)
        key = _apply_rope(key, cosine, sine)
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2),
            attn_mask=attn_mask)
        attended = attended.transpose(1, 2).reshape(batch, length, self.width)
        value = value + self.output(attended)
        hidden = self.linear2(F.gelu(self.linear1(self.norm2(value))))
        return value + hidden


class _Rl6CrossLayer(nn.Module):
    """One action-query cross-attention block over the encoded scene."""

    def __init__(self, config: ActorConfig) -> None:
        super().__init__()
        self.width = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.norm_query = _RmsNorm(self.width)
        self.norm_scene = _RmsNorm(self.width)
        self.query = nn.Linear(self.width, self.width)
        self.key_value = nn.Linear(self.width, 2 * self.width)
        self.output = nn.Linear(self.width, self.width)
        self.norm_ffn = _RmsNorm(self.width)
        self.linear1 = nn.Linear(self.width, config.ffn_dim)
        self.linear2 = nn.Linear(config.ffn_dim, self.width)

    def forward(self, action: Tensor, scene: Tensor, attn_mask: Tensor) -> Tensor:
        batch, actions, _ = action.shape
        keys = scene.shape[1]
        query = self.query(self.norm_query(action)).view(
            batch, actions, self.n_heads, self.head_dim).transpose(1, 2)
        key, value = self.key_value(self.norm_scene(scene)).view(
            batch, keys, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask)
        attended = attended.transpose(1, 2).reshape(batch, actions, self.width)
        action = action + self.output(attended)
        hidden: Tensor = self.norm_ffn(action)
        hidden = self.linear2(F.gelu(self.linear1(hidden)))
        return action + hidden


class Scene(NamedTuple):
    hidden: Tensor
    valid: Tensor
    entities: Tensor
    mean: Tensor


class Actor(nn.Module):
    """MFast-192 transformer and action readout."""

    step_direction: Tensor
    flag_bit_shifts: Tensor
    scene_cos: Tensor
    scene_sin: Tensor
    text_cos: Tensor
    text_sin: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.config = ActorConfig()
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
        self.text_token = nn.Embedding(cfg.text_vocab_size, cfg.text_width,
                                       padding_idx=0)
        self.text_layers = nn.ModuleList([
            _Rl6Layer(cfg, width=cfg.text_width, n_heads=cfg.text_heads,
                      ffn_dim=cfg.text_ffn)
            for _ in range(cfg.text_layers)])
        self.text_projection = nn.Linear(cfg.text_width, cfg.d_model)
        self.register_buffer(
            "step_direction", (torch.arange(cfg.d_model) % 2 * 2 - 1).float() * 0.04,
            persistent=False)
        self.register_buffer(
            "flag_bit_shifts", torch.arange(cfg.num_flag_bits, dtype=torch.long),
            persistent=False)
        # Position 0 is the identity rotation for unordered and padded tokens.
        # All layers in each stack use the same frequencies.
        for name, width, limit in (("scene", cfg.head_dim, POSITION_LIMIT),
                                   ("text", cfg.text_width // cfg.text_heads, TEXT_LIMIT)):
            inverse = 1.0 / (cfg.rope_theta ** (
                torch.arange(0, width, 2, dtype=torch.float32) / width))
            angles = torch.arange(limit, dtype=torch.float32)[:, None] * inverse
            self.register_buffer(name + "_cos", angles.cos(), persistent=False)
            self.register_buffer(name + "_sin", angles.sin(), persistent=False)

    def _encode_text(self, ids: Tensor, valid: Tensor) -> Tensor:
        length = ids.shape[1]
        vectors = _lookup(self.text_token, ids)
        vectors = vectors + _sinusoidal_positions(
            length, self.config.text_width, device=ids.device, dtype=vectors.dtype)
        # Valid bytes are a contiguous prefix. Padding is masked as a key
        # throughout the stack and is excluded from pooling.
        angles = (self.text_cos[:length].unsqueeze(1), self.text_sin[:length].unsqueeze(1))
        for layer in self.text_layers:
            vectors = layer(vectors, valid[:, None, None, :], angles)
        denominator = valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (vectors * valid.unsqueeze(-1)).sum(1) / denominator
        return cast(Tensor, self.text_projection(pooled))

    def _scene_tokens(self, batch: DenseBatch) -> Tensor:
        cfg = self.config
        batch_size, length = batch.entity_kind.shape
        # Keep the reference operation order by projecting all four groups together.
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
        tokens = _lookup(self.entity_def, batch.entity_def) + (packed_in @ packed_w)
        tokens = tokens + _lookup(self.entity_def, batch.entity_aux_def) * self.aux_def_scale
        text_ids, text_valid, text_owner = (
            batch.text_ids, batch.text_valid, batch.text_owner)
        if text_ids is not None and text_ids.numel():
            if text_valid is None or text_owner is None:
                raise ValueError("rl6_batch_text_fields_must_be_all_or_none")
            vectors = self._encode_text(text_ids, text_valid)
            tokens = tokens.reshape(batch_size * length, cfg.d_model).index_add(
                0, text_owner, vectors.to(tokens.dtype)).view(batch_size, length, cfg.d_model)
        global_token = self.global_base + self.global_numbers(
            batch.global_nums, batch.global_mask)
        if batch.step_fraction is not None:
            global_token = torch.addcmul(
                global_token, batch.step_fraction[:, None], self.step_direction)
        return torch.cat((global_token[:, None], tokens), dim=1)

    def _gather_roles(self, scene: Tensor, index: Tensor, absent: Tensor) -> Tensor:
        safe = index.clamp(min=0)
        if scene.device.type == 'mps' and torch.is_grad_enabled():
            gathered = F.one_hot(safe, scene.shape[1]).to(scene.dtype) @ scene
        else:
            gathered = torch.gather(scene, 1, safe.unsqueeze(-1).expand(
                -1, -1, scene.shape[-1]))
        missing = (index < 0).unsqueeze(-1)
        return torch.where(missing, absent.view(1, 1, -1).expand_as(gathered), gathered)

    def encode_scene(self, batch: DenseBatch) -> Scene:
        """Keep the entity view before mean pooling for joint gradient accumulation."""
        tokens = self._scene_tokens(batch)
        scene_valid = F.pad(batch.scene_valid, (1, 0), value=True)
        attention_mask = scene_valid[:, None, None, :]
        positions = F.pad(torch.where(batch.pos_mask, batch.entity_pos, 0), (1, 0))
        angles = (F.embedding(positions, self.scene_cos).unsqueeze(2),
                  F.embedding(positions, self.scene_sin).unsqueeze(2))
        hidden = tokens
        for layer in self.layers:
            hidden = layer(hidden, attention_mask, angles)
        entity_hidden = hidden[:, 1:]
        denominator = scene_valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (hidden * scene_valid.unsqueeze(-1)).sum(1) / denominator
        return Scene(hidden, scene_valid, entity_hidden, pooled)

    def score_scene(self, batch: DenseBatch, scene: Scene) -> Tensor:
        cfg = self.config
        actions = batch.action_kind.shape[1]
        hidden, scene_valid, entity_hidden, pooled = scene
        attention_mask = scene_valid[:, None, None, :]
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
            action = layer(action, hidden, attention_mask)
        features = torch.cat((
            action, pooled[:, None, :].expand(-1, actions, -1)), dim=-1)
        return self.score_head(features.float()).squeeze(-1)

    def forward(self, batch: DenseBatch) -> Tensor:
        return self.score_scene(batch, self.encode_scene(batch))


def _lookup(table: nn.Embedding, ids: Tensor) -> Tensor:
    # Repeated IDs require a reduction. Metal accumulates these gradients
    # in nondeterministic order even under use_deterministic_algorithms.
    if ids.device.type == "mps" and torch.is_grad_enabled():
        return F.embedding(ids.cpu(), table.weight.cpu(), padding_idx=table.padding_idx).to(ids.device)
    return table(ids)
