"""Live RL6 training: shard ingestion, GAE/soft-TD targets, PPO/distillation, DDP.

Three layers, each independently testable:

* :class:`Rl6ShardDataset` ingests immutable :class:`ColumnarWirePage` shards and
  their ``.rollout.json`` sidecars directly.  No raw JSON round trip: the page's
  own CRC and SHA-256 are checked against the sidecar, the decoded row goes
  through :func:`stpd.p1.v3.batch.wire_rows_to_gpu_batch`, and the rollout
  metadata only contributes the fields a wire row cannot know (the sampled
  action, the sampling log-probability, reward/value, terminal facts and the
  sampling outcome distribution).
* :class:`Rl6ReplayBuffer` owns B2 natural-problem replay weighting: rows from a
  marked natural problem get the configured sampling weight, and the buffer
  reports the realised problem-slice mass instead of guessing it.
* :class:`Rl6LiveTrainer` owns the loop the two A0 -> A10 entry points share:
  fresh white-paper MFast (``step_ppo``) and 5M-row short policy distillation
  warm-start (``step_distill``).  It wraps :func:`stpd.rl.rl6_trainer.rl6_ppo_step`
  and :func:`stpd.rl.rl6_trainer.rl6_distill_step` -- the frozen loss owners --
  with EMA, strict-FP32 score-head publication, Cooling v2.1 (decoupled
  ``head_lr``, verified unscaled at step 0), optional ``torch.nn.parallel.
  DistributedDataParallel`` and atomic versioned checkpoints.

Why DDP is attached the way it is: the two frozen step functions are the single
owner of the RL6 loss shape and type-check their model as ``Rl6MFast``.  The
trainer therefore keeps the real ``DistributedDataParallel`` wrapper (its reducer
averages gradients during ``backward`` exactly as on any DDP run) and exposes it
as an ``Rl6MFast`` *view* of the same module for those two calls.  If a torch
release refuses that view, the trainer falls back to an explicit pre-optimizer
all-reduce of every parameter gradient; both paths leave every rank with the
same ``theta``.

The CLI is the operator entry point::

    python -m stpd.rl.rl6_runner --mode ppo --model mfast_256 --device cuda ...
    python -m stpd.rl.rl6_runner --mode distill --rows 5000000 ...
    python -m stpd.rl.rl6_runner --mode bench --device cuda --model mfast_256
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast, Rl6ModelConfig, analytical_parameter_count
from stpd.p1.rl6_sidecar import (
    RL6_LEGACY_SIDECAR_SCHEMAS,
    RL6_SIDECAR_SCHEMA,
    RL6_SIDECAR_SCHEMAS,
)
from stpd.p1.v3 import schema
from stpd.p1.v3.batch import (
    ColumnarWirePage,
    open_page,
    wire_rows_to_gpu_batch,
)
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import (
    RL6_MODEL_ARCHES,
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6Contract,
    Rl6WeightPublisher,
    arch_for_config,
    model_config_for_arch,
)
from stpd.rl.rl6_heads import (
    OUTCOME_CLASSES,
    discrete_lambda_targets,
    legal_outcome_mask_batch,
)
from stpd.rl.rl6_trainer import (
    Rl6PpoTargets,
    Rl6TrainConfig,
    rl6_distill_step,
    rl6_ppo_step,
)

RL6_RUN_SCHEMA = "stpd/rl6-live-run-1"
RL6_FIXTURE_SCHEMA = "stpd/rl6-fixture-run-1"
_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")

# `MFast-256`: 1.437 GFLOP/row forward and 4.311 fwd+bwd, `MFast-192`: 0.832 /
# 2.496, both at the canonical 128-scene / 64-action bucket.  The benchmark
# re-derives them from `estimate_flops_per_row` and reports any drift.
RL6_CANONICAL_SCENE_LEN = 128
RL6_CANONICAL_ACTION_LEN = 64
A100_BF16_TFLOPS = 312.0
A100_HBM_BYTES_PER_S = 2.0e12
TEN_GIGABIT_BYTES_PER_S = 1.25e9
RL6_ARCHITECTURE_FLOPS: dict[str, tuple[float, float]] = {
    "mfast_256": (1.437e9, 4.311e9),
    "mfast_192": (0.832e9, 2.496e9),
}
MAX_SIDECAR_BYTES = 256 * 1024 * 1024
MAX_PAGES = 100_000
MODEL_FAMILY_RL6 = "rl6_mfast"
_TERMINAL_BOOTSTRAP = 0.0


class Rl6RunnerError(ValueError):
    """A live-runner refusal with one stable code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


# ---------------------------------------------------------------------------
# roofline arithmetic shared with the Friday benchmark


def rl6_flops_per_row(arch: str, *, forward_and_backward: bool) -> float:
    """The published per-row FLOP constant of one MFast candidate."""
    if arch not in RL6_ARCHITECTURE_FLOPS:
        raise Rl6RunnerError("rl6_unknown_model_arch", repr(arch))
    forward, backward = RL6_ARCHITECTURE_FLOPS[arch]
    return backward if forward_and_backward else forward


def mfu_percent(arch: str, rows_per_second: float, cards: int) -> float:
    """Model-FLOPs utilisation: measured fwd+bwd FLOPs over dense BF16 peak."""
    if type(cards) is not int or cards < 1:
        raise Rl6RunnerError("rl6_invalid_card_count", repr(cards))
    if not math.isfinite(rows_per_second) or rows_per_second < 0:
        raise Rl6RunnerError("rl6_invalid_throughput", repr(rows_per_second))
    peak = A100_BF16_TFLOPS * 1e12 * cards
    return 100.0 * rows_per_second * rl6_flops_per_row(
        arch, forward_and_backward=True) / peak


def release_roofline_estimate(arch: str, scene_len: int = RL6_CANONICAL_SCENE_LEN,
                              action_len: int = RL6_CANONICAL_ACTION_LEN
                              ) -> dict[str, float]:
    """Analytic FLOPs against the published constants (the drift check)."""
    from stpd.p1.rl6_model import estimate_flops_per_row

    config = model_config_for_arch(arch)
    analytic = float(estimate_flops_per_row(config, scene_len, action_len))
    published = rl6_flops_per_row(arch, forward_and_backward=False)
    return {
        "analytic_fwd_flops_per_row": analytic,
        "published_fwd_flops_per_row": published,
        "drift_pct": 100.0 * (analytic - published) / published,
        "parameter_count": float(analytical_parameter_count(config)),
    }


# ---------------------------------------------------------------------------
# rollout sidecars


def _finite(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise Rl6RunnerError("rl6_invalid_rollout_field", name)
    return float(value)


def _integer(value: Any, name: str, *, low: int, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        raise Rl6RunnerError("rl6_invalid_rollout_field", name)
    return value


def _probability_row(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != OUTCOME_CLASSES:
        raise Rl6RunnerError("rl6_invalid_outcome_probabilities", name)
    row = tuple(_finite(item, f"{name}[]") for item in value)
    if any(item < 0.0 or item > 1.0 for item in row):
        raise Rl6RunnerError("rl6_invalid_outcome_probabilities", name)
    if not math.isclose(sum(row), 1.0, abs_tol=1e-5):
        raise Rl6RunnerError("rl6_invalid_outcome_probabilities", f"{name} mass")
    return row


@dataclass(frozen=True)
class Rl6RolloutRow:
    """One row's rollout facts (the part the immutable wire page cannot carry)."""

    trajectory_id: str
    step: int
    action: int
    old_logp: float
    reward: float
    value: float
    terminal: bool
    combat: bool
    outcome_class: int
    hp_target: float
    outcome_probs: tuple[float, ...] | None
    boundary_probs: tuple[float, ...] | None
    natural_problem: str | None
    problem: bool
    weight: float
    policy_version: int
    ascension: int

    def validate(self) -> None:
        if not isinstance(self.trajectory_id, str) or not self.trajectory_id:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "trajectory_id")
        if type(self.step) is not int or self.step < 0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "step")
        if type(self.action) is not int or self.action < 0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "action")
        if not math.isfinite(self.old_logp) or self.old_logp > 0.0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "old_logp")
        for name in ("reward", "value", "hp_target"):
            if not math.isfinite(float(getattr(self, name))):
                raise Rl6RunnerError("rl6_invalid_rollout_field", name)
        if self.hp_target < 0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "hp_target")
        if type(self.terminal) is not bool or type(self.combat) is not bool \
                or type(self.problem) is not bool:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "boolean flags")
        if type(self.outcome_class) is not int or not 0 <= self.outcome_class < OUTCOME_CLASSES:
            raise Rl6RunnerError("rl6_invalid_outcome_class", repr(self.outcome_class))
        for name in ("outcome_probs", "boundary_probs"):
            row = getattr(self, name)
            if row is not None and (
                    not isinstance(row, tuple) or len(row) != OUTCOME_CLASSES
                    or not math.isclose(sum(row), 1.0, abs_tol=1e-5)):
                raise Rl6RunnerError("rl6_invalid_outcome_probabilities", name)
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise Rl6RunnerError("rl6_invalid_replay_weight", repr(self.weight))
        if type(self.ascension) is not int or not 0 <= self.ascension <= 10:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "ascension")

    @classmethod
    def from_json(cls, value: Any, *, default_policy_version: int = 0,
                  default_ascension: int = 0) -> Rl6RolloutRow:
        if not isinstance(value, dict):
            raise Rl6RunnerError("rl6_invalid_rollout_row")

        def pick(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in value:
                    return value[name]
            return default

        terminal = pick("terminal", "done", default=False)
        combat = pick("combat", "in_combat", default=True)
        problem = pick("problem", "is_problem", default=False)
        if type(terminal) is not bool or type(combat) is not bool or type(problem) is not bool:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "boolean flags")
        outcome_probs = pick("outcome_probs", "probabilities")
        boundary_probs = pick("boundary_probs", "boundary")
        natural_problem = pick("natural_problem", "problem_slice")
        row = cls(
            trajectory_id=cast(str, pick("trajectory_id", "episode_id", "trajectory")),
            step=_integer(pick("step", "step_index", "index"), "step", low=0),
            action=_integer(pick("action", "action_index"), "action", low=0),
            old_logp=_finite(pick("old_logp", "behavior_logp", "policy_log_prob"),
                             "old_logp"),
            reward=_finite(pick("reward", "rewards", default=0.0), "reward"),
            value=_finite(pick("value", "values", default=0.0), "value"),
            terminal=terminal,
            combat=combat,
            outcome_class=_integer(pick("outcome_class", "label", default=0),
                                   "outcome_class", low=0, high=OUTCOME_CLASSES - 1),
            hp_target=_finite(pick("hp_target", "hp", default=0.0), "hp_target"),
            outcome_probs=(None if outcome_probs is None
                           else _probability_row(outcome_probs, "outcome_probs")),
            boundary_probs=(None if boundary_probs is None
                            else _probability_row(boundary_probs, "boundary_probs")),
            natural_problem=(None if natural_problem is None else str(natural_problem)),
            problem=problem,
            weight=_finite(pick("weight", "replay_weight", default=1.0), "weight"),
            policy_version=_integer(pick("policy_version", default=default_policy_version),
                                    "policy_version", low=0),
            ascension=_integer(pick("ascension", default=default_ascension), "ascension",
                               low=0, high=10),
        )
        row.validate()
        return row


@dataclass
class Rl6RolloutSidecar:
    """The parsed ``<page>.rollout.json`` record for one immutable page."""

    page_id: str
    page_sha256: str
    vocab_digest: str
    policy_version: int
    rows: list[Rl6RolloutRow]
    schema_hash_u64: int = schema.SCHEMA_HASH_U64
    encoder_sha_u64: int = schema.ENCODER_SHA_U64

    @classmethod
    def from_json(cls, value: Any) -> Rl6RolloutSidecar:
        if not isinstance(value, dict) or value.get("schema") not in RL6_SIDECAR_SCHEMAS:
            raise Rl6RunnerError("rl6_unsupported_sidecar_schema")
        page_id = value.get("page_id")
        digest = value.get("page_sha256")
        vocab = value.get("vocab_digest")
        if not isinstance(page_id, str) or not page_id:
            raise Rl6RunnerError("rl6_invalid_sidecar_page_id")
        if not isinstance(digest, str) or not _HEX_DIGEST.fullmatch(digest):
            raise Rl6RunnerError("rl6_invalid_sidecar_page_digest")
        if not isinstance(vocab, str) or not _HEX_DIGEST.fullmatch(vocab):
            raise Rl6RunnerError("rl6_invalid_sidecar_vocab_digest")
        schema_hash = value.get("schema_hash_u64", schema.SCHEMA_HASH_U64)
        encoder_sha = value.get("encoder_sha_u64", schema.ENCODER_SHA_U64)
        if type(schema_hash) is not int or not 0 < schema_hash < 1 << 64:
            raise Rl6RunnerError("rl6_invalid_sidecar_schema_hash")
        if type(encoder_sha) is not int or not 0 < encoder_sha < 1 << 64:
            raise Rl6RunnerError("rl6_invalid_sidecar_encoder_sha")
        policy_version = _integer(value.get("policy_version", 0), "policy_version", low=0)
        raw_rows = value.get("rows")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise Rl6RunnerError("rl6_invalid_sidecar_rows")
        row_count = value.get("row_count")
        if row_count is not None and (
                type(row_count) is not int or row_count != len(raw_rows)):
            raise Rl6RunnerError("rl6_sidecar_row_count_mismatch", repr(row_count))
        rows = [Rl6RolloutRow.from_json(row, default_policy_version=policy_version)
                for row in raw_rows]
        sidecar = cls(page_id=page_id, page_sha256=digest.lower(),
                      vocab_digest=vocab.lower(), policy_version=policy_version,
                      rows=rows, schema_hash_u64=schema_hash,
                      encoder_sha_u64=encoder_sha)
        sidecar.validate()
        return sidecar

    def validate(self) -> None:
        grouped: dict[str, list[Rl6RolloutRow]] = {}
        for row in self.rows:
            rows = grouped.setdefault(row.trajectory_id, [])
            # A live page may be a contiguous *segment* of a lease: its first
            # row can start at any step, but the segment itself cannot skip.
            if rows and row.step != rows[0].step + len(rows):
                raise Rl6RunnerError(
                    "rl6_non_contiguous_trajectory",
                    f"{row.trajectory_id}:{row.step}!={len(rows)}")
            rows.append(row)
        for trajectory, rows in grouped.items():
            terminals = [index for index, row in enumerate(rows) if row.terminal]
            if len(terminals) > 1:
                raise Rl6RunnerError("rl6_duplicate_terminal_row", trajectory)
            if terminals and terminals[0] != len(rows) - 1:
                raise Rl6RunnerError("rl6_terminal_row_must_be_last", trajectory)
            last = rows[-1]
            if last.terminal:
                if last.boundary_probs is not None:
                    raise Rl6RunnerError("rl6_terminal_row_has_a_boundary", trajectory)
            else:
                if last.boundary_probs is None:
                    raise Rl6RunnerError("rl6_nonterminal_trajectory_requires_boundary",
                                         trajectory)
            for row in rows[:-1]:
                if row.outcome_probs is None:
                    raise Rl6RunnerError("rl6_td_row_requires_outcome_probs",
                                         f"{trajectory}:{row.step}")
            if not last.terminal and last.outcome_probs is None:
                raise Rl6RunnerError("rl6_td_row_requires_outcome_probs",
                                     f"{trajectory}:{last.step}")

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> Rl6RolloutSidecar:
        source = Path(path)
        try:
            size = source.stat().st_size
        except OSError as error:
            raise Rl6RunnerError("rl6_sidecar_unreadable", str(error)) from None
        if size > MAX_SIDECAR_BYTES:
            raise Rl6RunnerError("rl6_sidecar_too_large", str(size))
        try:
            return cls.from_json(json.loads(source.read_bytes()))
        except (ValueError, UnicodeDecodeError) as error:
            if isinstance(error, Rl6RunnerError):
                raise
            raise Rl6RunnerError("rl6_corrupt_sidecar", str(error)) from None

    def to_json(self) -> dict[str, Any]:
        def encode_row(row: Rl6RolloutRow) -> dict[str, Any]:
            return {
                "trajectory_id": row.trajectory_id,
                "step": row.step,
                "action": row.action,
                "old_logp": row.old_logp,
                "reward": row.reward,
                "value": row.value,
                "terminal": row.terminal,
                "combat": row.combat,
                "outcome_class": row.outcome_class,
                "hp_target": row.hp_target,
                "outcome_probs": (None if row.outcome_probs is None
                                  else list(row.outcome_probs)),
                "boundary_probs": (None if row.boundary_probs is None
                                   else list(row.boundary_probs)),
                "natural_problem": row.natural_problem,
                "problem": row.problem,
                "weight": row.weight,
                "policy_version": row.policy_version,
                "ascension": row.ascension,
            }

        return {
            "schema": RL6_SIDECAR_SCHEMA,
            "page_id": self.page_id,
            "page_sha256": self.page_sha256,
            "vocab_digest": self.vocab_digest,
            "schema_hash_u64": self.schema_hash_u64,
            "encoder_sha_u64": self.encoder_sha_u64,
            "policy_version": self.policy_version,
            "row_count": len(self.rows),
            "rows": [encode_row(row) for row in self.rows],
        }


@dataclass(frozen=True)
class Rl6AdvantageConfig:
    """The frozen rollout advantage recipe.

    ``norm`` is ``joint`` or ``by_combat`` (class statistics for a class with at
    least ``class_min_rows`` rows, joint statistics for a smaller class).
    ``combat_end_kappa`` blends, on combat rows, the in-battle lambda trace
    ended at the value head with the full game GAE:
    ``A = (1 - kappa) * A_battle + kappa * A_game``; noncombat rows use A_game.
    """

    norm: str = "by_combat"
    gae_lambda: float = 0.99
    combat_end_kappa: float = 0.5
    class_min_rows: int = 32

    def __post_init__(self) -> None:
        if self.norm not in ("joint", "by_combat"):
            raise Rl6RunnerError("rl6_invalid_advantage_norm", repr(self.norm))
        if not 0.0 <= float(self.gae_lambda) <= 1.0:
            raise Rl6RunnerError("rl6_invalid_gae_lambda")
        if not 0.0 <= float(self.combat_end_kappa) <= 1.0:
            raise Rl6RunnerError("rl6_invalid_combat_end_kappa")
        if type(self.class_min_rows) is not int or self.class_min_rows < 1:
            raise Rl6RunnerError("rl6_invalid_class_min_rows")


def compute_gae_advantages(rewards: Tensor, values: Tensor, terminals: Tensor,
                           combat: Tensor, *, config: Rl6AdvantageConfig,
                           bootstrap_value: float = 0.0) -> tuple[Tensor, Tensor]:
    """Return ``(game_gae, blended)`` for one ordered trajectory.

    ``gamma = 1`` (the RL6 frozen target recursion).  The in-battle trace ends
    at the value head, so it never borrows a post-battle reward for a combat row;
    the game trace bootstraps the trajectory's confirmed boundary value.
    """
    if rewards.ndim != 1 or values.shape != rewards.shape or terminals.shape != rewards.shape \
            or combat.shape != rewards.shape or rewards.numel() == 0:
        raise Rl6RunnerError("rl6_invalid_trajectory_tensors")
    count = rewards.numel()
    gae = torch.zeros_like(rewards, dtype=torch.float32)
    trace = torch.zeros_like(rewards, dtype=torch.float32)
    next_gae = 0.0
    next_trace = 0.0
    for index in range(count - 1, -1, -1):
        terminal = bool(terminals[index])
        if terminal:
            next_value = _TERMINAL_BOOTSTRAP
        elif index == count - 1:
            next_value = float(bootstrap_value)
        else:
            next_value = float(values[index + 1])
        delta = float(rewards[index]) + next_value - float(values[index])
        next_gae = delta + float(config.gae_lambda) * (0.0 if terminal else next_gae)
        gae[index] = next_gae
        next_trace = (delta + float(config.gae_lambda) * next_trace
                      if bool(combat[index]) else 0.0)
        trace[index] = next_trace
    blended = torch.where(
        combat,
        (1.0 - float(config.combat_end_kappa)) * trace
        + float(config.combat_end_kappa) * gae,
        gae,
    )
    return gae, blended


def normalize_advantages(advantages: Tensor, combat: Tensor,
                         config: Rl6AdvantageConfig) -> tuple[Tensor, dict[str, Any]]:
    """``joint`` or ``by_combat`` normalisation over the learning rows."""
    if advantages.ndim != 1 or combat.shape != advantages.shape:
        raise Rl6RunnerError("rl6_invalid_advantage_tensors")
    if advantages.numel() == 0:
        raise Rl6RunnerError("rl6_empty_advantage_batch")
    values = advantages.double()
    mean = float(values.mean())
    scale = max(float(values.std(unbiased=False)), 1e-8)
    normalized = (values - mean) / scale
    stats: dict[str, Any] = {"rows": int(values.numel()), "mean": mean, "std": scale,
                             "normalization": config.norm}
    if config.norm == "by_combat":
        selected = combat.bool()
        for label, mask in (("combat", selected), ("noncombat", ~selected)):
            group = values[mask]
            entry: dict[str, Any] = {"rows": int(group.numel())}
            if group.numel():
                entry["mean"] = float(group.mean())
                entry["std"] = float(group.std(unbiased=False))
            if group.numel() >= config.class_min_rows:
                entry["used_class_statistics"] = True
                normalized[mask] = (group - group.mean()) / max(
                    float(group.std(unbiased=False)), 1e-8)
            else:
                entry["used_class_statistics"] = False
            stats[label] = entry
    return normalized.float(), stats


# ---------------------------------------------------------------------------
# shard dataset


@dataclass(frozen=True)
class Rl6DatasetRow:
    """One fully derived training row (page coordinates + rollout + targets)."""

    page_index: int
    page_row: int
    trajectory_id: str
    step: int
    action: int
    old_logp: float
    advantage: float
    outcome_advantage: float
    outcome_class: int
    hp_target: float
    terminal: bool
    combat: bool
    outcome_soft: tuple[float, ...]
    natural_problem: str | None
    problem: bool
    weight: float
    policy_version: int


@dataclass
class Rl6TrainingBatch:
    """One packed microbatch plus its PPO supervision (CPU or device tensors)."""

    batch: Rl6GpuBatch
    targets: Rl6PpoTargets
    rows: int
    decode_ms: float = 0.0
    page_ids: tuple[str, ...] = ()

    def to(self, device: torch.device | str) -> Rl6TrainingBatch:
        target = torch.device(device)

        def move(value: Tensor | None) -> Tensor | None:
            return None if value is None else value.to(target)

        targets = replace(
            self.targets,
            actions=move(self.targets.actions),
            old_logp=move(self.targets.old_logp),
            advantages=move(self.targets.advantages),
            outcome_classes=move(self.targets.outcome_classes),
            hp_targets=move(self.targets.hp_targets),
            policy_mask=move(self.targets.policy_mask),
            terminal_mask=move(self.targets.terminal_mask),
            td_mask=move(self.targets.td_mask),
            hp_mask=move(self.targets.hp_mask),
            noncombat=move(self.targets.noncombat),
            outcome_soft=move(self.targets.outcome_soft),
        )
        return replace(self, batch=self.batch.to(target), targets=targets)


@dataclass
class Rl6DistillBatch:
    """One packed microbatch plus the fixed teacher distribution and true labels."""

    batch: Rl6GpuBatch
    teacher_probs: Tensor
    outcome_targets: Tensor
    hp_targets: Tensor
    outcome_mask: Tensor | None = None
    hp_mask: Tensor | None = None
    decode_ms: float = 0.0
    rows: int = 0

    def to(self, device: torch.device | str) -> Rl6DistillBatch:
        target = torch.device(device)

        def move(value: Tensor | None) -> Tensor | None:
            return None if value is None else value.to(target)

        return replace(
            self,
            batch=self.batch.to(target),
            teacher_probs=self.teacher_probs.to(target),
            outcome_targets=self.outcome_targets.to(target),
            hp_targets=self.hp_targets.to(target),
            outcome_mask=move(self.outcome_mask),
            hp_mask=move(self.hp_mask),
        )


def _sidecar_for(page_path: Path) -> Path:
    """The rollout sidecar of one page: ``<page>.rollout.json`` (canonical) or
    the shorter ``<stem>.rollout.json`` / ``<page>.json`` names an operator may
    already have written.  The first existing candidate wins; the canonical name
    is returned when none exists so the error names the expected file."""
    candidates = (
        page_path.with_name(page_path.name + ".rollout.json"),
        page_path.with_suffix(".rollout.json"),
        page_path.with_name(page_path.name + ".json"),
        page_path.with_suffix(".json"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


class Rl6ShardDataset:
    """Immutable ``ColumnarWirePage`` shards + rollout sidecars, decoded on demand.

    Pages are opened with their CRC/header/index validation and never mutated.
    The sidecar's ``page_sha256``/``page_id``/``vocab_digest`` are checked against
    the page and the vocabulary, so a stale sidecar can never be applied to
    another page's bytes.  Rows are grouped by ``trajectory_id`` and receive the
    GAE (by-combat + combat-end kappa) advantage and the 53-class soft lambda
    target before any GPU work.
    """

    def __init__(self, page_paths: Sequence[str | os.PathLike[str]], *,
                 vocabulary: Vocabulary | None = None,
                 metadata_paths: Sequence[str | os.PathLike[str]] | None = None,
                 model_config: Rl6ModelConfig | None = None,
                 bucket_spec: BucketSpec | None = None,
                 advantage: Rl6AdvantageConfig | None = None,
                 verify_pages: bool = True) -> None:
        if isinstance(page_paths, (str, os.PathLike)):
            single = Path(page_paths)
            found = (sorted({*single.glob("*.p1v3"), *single.glob("*.p1v3page")})
                     if single.is_dir() else [single])
            paths = [Path(path) for path in found]
        else:
            paths = [Path(path) for path in page_paths]
        if not paths:
            raise Rl6RunnerError("rl6_no_shards")
        if len(paths) > MAX_PAGES:
            raise Rl6RunnerError("rl6_too_many_shards", str(len(paths)))
        sidecars = ([Path(path) for path in metadata_paths]
                    if metadata_paths is not None
                    else [_sidecar_for(path) for path in paths])
        if len(sidecars) != len(paths):
            raise Rl6RunnerError("rl6_sidecar_count_mismatch")
        self.advantage_config = advantage or Rl6AdvantageConfig()
        self.model_config = model_config or Rl6ModelConfig.mfast_256()
        self.bucket_spec = bucket_spec or BucketSpec.common()
        self._pages: list[ColumnarWirePage] = []
        self._page_paths = paths
        self._decoded: dict[tuple[int, int], schema.P1v3Row] = {}
        self._vocabulary = vocabulary
        self.rows: list[Rl6DatasetRow] = []
        self.page_ids: list[str] = []
        self.page_bytes_per_row: list[float] = []
        self.sidecars: list[Rl6RolloutSidecar] = []
        try:
            for page_path, sidecar_path in zip(paths, sidecars, strict=True):
                page = open_page(page_path)
                try:
                    sidecar = Rl6RolloutSidecar.from_path(sidecar_path)
                    self._admit_page(page, sidecar, verify=verify_pages)
                except BaseException:
                    page.close()
                    raise
                self._pages.append(page)
                self.page_ids.append(page.page_id)
                self.sidecars.append(sidecar)
                self.page_bytes_per_row.append(page.bytes_total / page.row_count)
            self._derive()
        except BaseException:
            self.close()
            raise

    # -- construction ---------------------------------------------------
    @classmethod
    def from_directory(cls, root: str | os.PathLike[str], **kwargs: Any
                       ) -> Rl6ShardDataset:
        directory = Path(root)
        pages = sorted({*directory.glob("*.p1v3"), *directory.glob("*.p1v3page")})
        pages = [path for path in pages if path.is_file()]
        if not pages:
            raise Rl6RunnerError("rl6_no_shards", str(directory))
        return cls(pages, **kwargs)

    def _admit_page(self, page: ColumnarWirePage, sidecar: Rl6RolloutSidecar, *,
                    verify: bool) -> None:
        if sidecar.schema_hash_u64 != schema.SCHEMA_HASH_U64:
            raise Rl6RunnerError("rl6_sidecar_schema_hash_mismatch", page.page_id)
        if sidecar.encoder_sha_u64 != schema.ENCODER_SHA_U64:
            raise Rl6RunnerError("rl6_sidecar_encoder_sha_mismatch", page.page_id)
        if page.page_id != sidecar.page_id:
            raise Rl6RunnerError("rl6_sidecar_page_id_mismatch", page.page_id)
        if page.page_sha256.hex() != sidecar.page_sha256:
            raise Rl6RunnerError("rl6_sidecar_page_digest_mismatch", page.page_id)
        if page.row_count != len(sidecar.rows):
            raise Rl6RunnerError("rl6_sidecar_row_count_mismatch", page.page_id)
        if self._vocabulary is not None and sidecar.vocab_digest != self._vocabulary.digest:
            raise Rl6RunnerError("rl6_sidecar_vocab_digest_mismatch", page.page_id)
        if verify:
            page.verify(vocabulary=self._vocabulary, full=False)

    def _derive(self) -> None:
        rows: list[Rl6DatasetRow] = []
        for page_index, sidecar in enumerate(self.sidecars):
            grouped: dict[str, list[tuple[int, Rl6RolloutRow]]] = {}
            for index, row in enumerate(sidecar.rows):
                grouped.setdefault(row.trajectory_id, []).append((index, row))
            for trajectory, entries in grouped.items():
                rewards = torch.tensor([row.reward for _, row in entries], dtype=torch.float32)
                values = torch.tensor([row.value for _, row in entries], dtype=torch.float32)
                terminals = torch.tensor([row.terminal for _, row in entries], dtype=torch.bool)
                combat = torch.tensor([row.combat for _, row in entries], dtype=torch.bool)
                gae, blended = compute_gae_advantages(
                    rewards, values, terminals, combat,
                    config=self.advantage_config, bootstrap_value=0.0)
                ascension = entries[-1][1].ascension
                raw_probs = torch.zeros(len(entries), OUTCOME_CLASSES)
                for position, (_, row) in enumerate(entries):
                    if row.outcome_probs is not None:
                        raw_probs[position] = torch.tensor(row.outcome_probs)
                    elif row.terminal:
                        raw_probs[position, row.outcome_class] = 1.0
                    else:
                        raise Rl6RunnerError("rl6_td_row_requires_outcome_probs",
                                             f"{trajectory}:{row.step}")
                if bool(terminals[-1]):
                    soft, outcome_advantage = discrete_lambda_targets(
                        raw_probs, None, terminal_class=entries[-1][1].outcome_class,
                        gae_lambda=self.advantage_config.gae_lambda,
                        ascension=ascension)
                else:
                    boundary = torch.tensor(entries[-1][1].boundary_probs)
                    soft, outcome_advantage = discrete_lambda_targets(
                        raw_probs, boundary,
                        gae_lambda=self.advantage_config.gae_lambda,
                        ascension=ascension)
                for position, (page_row, row) in enumerate(entries):
                    rows.append(Rl6DatasetRow(
                        page_index=page_index,
                        page_row=page_row,
                        trajectory_id=trajectory,
                        step=row.step,
                        action=row.action,
                        old_logp=row.old_logp,
                        advantage=float(blended[position]),
                        outcome_advantage=float(outcome_advantage[position]),
                        outcome_class=row.outcome_class,
                        hp_target=row.hp_target,
                        terminal=row.terminal,
                        combat=row.combat,
                        outcome_soft=tuple(float(value) for value in soft[position]),
                        natural_problem=row.natural_problem,
                        problem=row.problem,
                        weight=row.weight,
                        policy_version=row.policy_version,
                    ))
        if not rows:
            raise Rl6RunnerError("rl6_empty_dataset")
        advantages = torch.tensor([row.advantage for row in rows], dtype=torch.float32)
        combat_flags = torch.tensor([row.combat for row in rows], dtype=torch.bool)
        normalized, self.advantage_stats = normalize_advantages(
            advantages, combat_flags, self.advantage_config)
        self.rows = [replace(row, advantage=float(normalized[index]))
                     for index, row in enumerate(rows)]
        self.outcome_advantage = [row.outcome_advantage for row in rows]

    # -- read side ------------------------------------------------------
    def __len__(self) -> int:
        return len(self.rows)

    @property
    def page_count(self) -> int:
        return len(self._pages)

    @property
    def vocabulary(self) -> Vocabulary | None:
        return self._vocabulary

    @property
    def wire_bytes_per_row(self) -> float:
        return sum(self.page_bytes_per_row) / max(1, len(self.page_bytes_per_row))

    def rank_indices(self, rank: int, world: int) -> list[int]:
        if type(world) is not int or world < 1 or not 0 <= rank < world:
            raise Rl6RunnerError("rl6_invalid_rank")
        return list(range(rank, len(self.rows), world))

    def decoded_row(self, page_index: int, page_row: int) -> schema.P1v3Row:
        key = (page_index, page_row)
        cached = self._decoded.get(key)
        if cached is None:
            cached = self._pages[page_index].decode(page_row, vocabulary=self._vocabulary)
            self._decoded[key] = cached
        return cached

    def batch(self, indices: Sequence[int], *, device: str | torch.device = "cpu"
              ) -> Rl6TrainingBatch:
        """Decode/pack the selected rows into one microbatch (all CPU first)."""
        chosen = [self.rows[index] for index in indices]
        if not chosen:
            raise Rl6RunnerError("rl6_empty_batch")
        started = time.perf_counter()
        decoded = [self.decoded_row(row.page_index, row.page_row) for row in chosen]
        batch = wire_rows_to_gpu_batch(
            decoded, self.bucket_spec, config=self.model_config,
            vocabulary=self._vocabulary, verify_digests=True, validate=False)
        decode_ms = (time.perf_counter() - started) * 1000.0
        if batch.batch_size != len(chosen):
            raise Rl6RunnerError("rl6_batch_row_count_mismatch")
        batch_device = torch.device(device)
        if batch_device.type != "cpu":
            batch = batch.to(batch_device)
        valid = batch.action_valid
        actions = torch.tensor([row.action for row in chosen], dtype=torch.long,
                               device=batch_device)
        if bool((actions >= valid.shape[1]).any()):
            raise Rl6RunnerError("rl6_rollout_action_outside_catalog")
        action_ok = valid.gather(1, actions[:, None])[:, 0]
        if not bool(action_ok.all()):
            raise Rl6RunnerError("rl6_rollout_action_outside_catalog")
        terminal = torch.tensor([row.terminal for row in chosen], dtype=torch.bool,
                                device=batch_device)
        soft = torch.tensor([row.outcome_soft for row in chosen], dtype=torch.float32,
                            device=batch_device)
        rows_count = len(chosen)
        ascension = (batch.ascension if batch.ascension is not None
                     else torch.zeros(rows_count, dtype=torch.long, device=batch_device))
        floor = (batch.floor if batch.floor is not None
                 else torch.zeros(rows_count, dtype=torch.long, device=batch_device))
        bosses = (batch.bosses_cleared if batch.bosses_cleared is not None
                  else torch.zeros(rows_count, dtype=torch.long, device=batch_device))
        legal = legal_outcome_mask_batch(
            ascension, floor, bosses, device=batch_device, validate=True)
        classes = torch.tensor([row.outcome_class for row in chosen],
                               dtype=torch.long, device=batch_device)
        # A pure TD row's hard class is never consumed when ``outcome_soft`` is
        # set, but it still has to be a class legal at the row's public progress
        # (the distillation entry point checks every hard label).  Fill the
        # placeholder with the first legal class, never with class 0 by accident.
        placeholder = legal.to(torch.int8).argmax(-1)
        classes = torch.where(terminal, classes, placeholder)
        unsafe = terminal & ~legal.gather(1, classes[:, None])[:, 0]
        if bool(unsafe.any()):
            raise Rl6RunnerError("rl6_terminal_class_illegal_at_progress")
        # Terminal rows consume the hard class label; keep a legal one-hot in the
        # soft slot so the ``[B, 53]`` contract stays row-wise well formed.
        if bool(terminal.any()):
            one_hot = torch.nn.functional.one_hot(classes, OUTCOME_CLASSES).float()
            soft = torch.where(terminal[:, None], one_hot, soft)
        targets = Rl6PpoTargets(
            actions=actions,
            old_logp=torch.tensor([row.old_logp for row in chosen], dtype=torch.float32,
                                  device=batch_device),
            advantages=torch.tensor([row.advantage for row in chosen], dtype=torch.float32,
                                    device=batch_device),
            outcome_classes=classes,
            hp_targets=torch.tensor([row.hp_target for row in chosen],
                                    dtype=torch.float32, device=batch_device),
            policy_mask=valid.any(-1),
            terminal_mask=terminal,
            td_mask=~terminal,
            hp_mask=torch.ones(len(chosen), dtype=torch.bool, device=batch_device),
            noncombat=~torch.tensor([row.combat for row in chosen], dtype=torch.bool,
                                    device=batch_device),
            outcome_soft=soft,
        )
        page_ids = tuple(self.page_ids[row.page_index] for row in chosen)
        return Rl6TrainingBatch(batch=batch, targets=targets, rows=len(chosen),
                                decode_ms=decode_ms, page_ids=page_ids)

    def close(self) -> None:
        for page in self._pages:
            with contextlib.suppress(BufferError):
                page.close()
        self._pages = []
        self._decoded = {}


# ---------------------------------------------------------------------------
# B2 natural-problem replay weighting


class Rl6ReplayBuffer:
    """Weighted replay over dataset rows with B2 natural-problem slice weighting.

    A row from a marked natural problem (``problem`` true, or a non-empty
    ``natural_problem`` slice) draws with ``problem_replay_weight`` times the
    weight of an ordinary row.  ``slice_weights`` reports the realised sampling
    mass per natural problem so the readout can show the B2 dose instead of
    inferring it.
    """

    def __init__(self, rows: Sequence[Rl6DatasetRow], *,
                 problem_replay_weight: float = 2.0, seed: int = 1) -> None:
        if not rows:
            raise Rl6RunnerError("rl6_empty_replay_buffer")
        if not math.isfinite(problem_replay_weight) or problem_replay_weight <= 0:
            raise Rl6RunnerError("rl6_invalid_problem_replay_weight")
        self.rows = list(rows)
        self.problem_replay_weight = float(problem_replay_weight)
        weights = []
        for row in self.rows:
            base = row.weight
            natural = float(problem_replay_weight) if (row.problem or row.natural_problem) else 1.0
            weights.append(base * natural)
        self.weights = torch.tensor(weights, dtype=torch.float64)
        if not torch.isfinite(self.weights).all() or float(self.weights.sum()) <= 0:
            raise Rl6RunnerError("rl6_invalid_replay_weights")
        self.generator = torch.Generator().manual_seed(int(seed))

    def __len__(self) -> int:
        return len(self.rows)

    def slice_weights(self) -> dict[str, float]:
        total = float(self.weights.sum())
        masses: dict[str, float] = {}
        for row, weight in zip(self.rows, self.weights.tolist(), strict=True):
            key = row.natural_problem or ("unmarked" if not row.problem else "problem")
            masses[key] = masses.get(key, 0.0) + weight / total
        return dict(sorted(masses.items()))

    def sample(self, count: int) -> list[int]:
        if type(count) is not int or count <= 0:
            raise Rl6RunnerError("rl6_invalid_replay_count", repr(count))
        drawn = torch.multinomial(self.weights, count, replacement=True,
                                  generator=self.generator)
        return [int(index) for index in drawn]

    def epoch(self, *, shuffle: bool = True) -> list[int]:
        order = list(range(len(self.rows)))
        if shuffle:
            permutation = torch.randperm(len(order), generator=self.generator).tolist()
            order = [order[index] for index in permutation]
        return order


# ---------------------------------------------------------------------------
# live trainer


@dataclass(frozen=True)
class Rl6LiveConfig:
    """One live RL6 run: architecture, recipe, device and publication policy."""

    model_arch: str = "mfast_256"
    train: Rl6TrainConfig = field(default_factory=Rl6TrainConfig)
    device: str = "cpu"
    seed: int = 1
    world_size: int = 1
    rank: int = 0
    backend: str | None = None
    publish_dir: str | None = None
    keep_recent: int = 5
    milestone_every: int = 0
    publish_every: int = 1
    advantage: Rl6AdvantageConfig = field(default_factory=Rl6AdvantageConfig)
    problem_replay_weight: float = 2.0
    sync_timing: bool = True
    threads: int = 0

    def __post_init__(self) -> None:
        if self.model_arch not in RL6_MODEL_ARCHES:
            raise Rl6RunnerError("rl6_unknown_model_arch", repr(self.model_arch))
        if not isinstance(self.train, Rl6TrainConfig):
            raise Rl6RunnerError("rl6_live_config_requires_a_train_config")
        if self.device not in ("cpu", "cuda", "mps"):
            raise Rl6RunnerError("rl6_invalid_device", repr(self.device))
        if type(self.seed) is not int:
            raise Rl6RunnerError("rl6_invalid_seed")
        if type(self.world_size) is not int or self.world_size < 1:
            raise Rl6RunnerError("rl6_invalid_world_size")
        if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
            raise Rl6RunnerError("rl6_invalid_rank")
        if type(self.publish_every) is not int or self.publish_every < 1:
            raise Rl6RunnerError("rl6_invalid_publish_every")
        if type(self.threads) is not int or not 0 <= self.threads <= 1024:
            raise Rl6RunnerError("rl6_invalid_threads")
        if self.problem_replay_weight <= 0:
            raise Rl6RunnerError("rl6_invalid_problem_replay_weight")


def _ddp_view_class(model_class: type[torch.nn.Module]) -> type[torch.nn.Module]:
    """A DDP wrapper that also satisfies ``isinstance(model, Rl6MFast)``.

    ``rl6_ppo_step``/``rl6_distill_step`` type-check their model so a caller
    cannot pass a scalar-value model by mistake.  The wrapper is still the real
    ``DistributedDataParallel`` object (same instances, same reducer, same
    ``forward``); only its class chain gains the frozen model class so the two
    loss owners accept it.  DDP's own ``__getattr__`` only serves its registered
    parameters/buffers/modules, so the view adds the missing fallback to
    ``self.module``: every Rl6MFast attribute then resolves against the same
    weights the reducer owns.
    """

    def __getattr__(self: torch.nn.Module, name: str) -> Any:
        try:
            return cast(Any, DistributedDataParallel.__getattr__)(self, name)
        except AttributeError:
            module = self.__dict__.get("_modules", {}).get("module")
            if module is not None:
                return getattr(module, name)
            raise

    return type(f"Rl6Ddp{model_class.__name__}", (DistributedDataParallel, model_class),
                {"__getattr__": __getattr__})


class Rl6LiveTrainer:
    """One live RL6 training process: MFast + EMA + AdamW + DDP + publication."""

    def __init__(self, config: Rl6LiveConfig, *, checkpoint: Rl6Checkpoint | None = None,
                 vocabulary: Vocabulary | None = None,
                 expected_contract: Rl6Contract | None = None) -> None:
        if not isinstance(config, Rl6LiveConfig):
            raise TypeError("Rl6LiveTrainer requires an Rl6LiveConfig")
        self.config = config
        self.train_config = config.train
        torch.manual_seed(config.seed)
        if config.threads:
            torch.set_num_threads(config.threads)
        self.world_size = config.world_size
        self.rank = config.rank
        self.local_rank = (int(os.environ.get("LOCAL_RANK", config.rank))
                           if config.device == "cuda" else config.rank)
        self.device = self._resolve_device(config)
        self.module = Rl6MFast(model_config_for_arch(config.model_arch))
        self.model_config = self.module.config
        self.model_arch = arch_for_config(self.model_config)
        self.optimizer = torch.optim.AdamW(
            self.module.parameter_groups(self.train_config.learning_rate,
                                         self.train_config.head_lr))
        self._check_head_lr_uncoupled()
        self.head_lr_at_step_zero = float(self.optimizer.param_groups[1]["lr"])
        self.optimizer_step = 0
        self.total_rows = 0
        self.policy_version = 0
        self.published_version = -1
        self.distill_rows = 0
        self._last_opt_ms = 0.0
        self._last_allreduce_ms = 0.0
        self._last_telemetry: dict[str, Any] = {}
        self.publisher: Rl6WeightPublisher | None = None
        self._distributed = False
        self.module.to(self.device)
        self.ema = copy.deepcopy(self.module).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.ddp: DistributedDataParallel | None = None
        self.model: torch.nn.Module = self.module
        if config.world_size > 1:
            self._init_distributed()
        elif _distributed_initialized():
            # A torchrun launcher with world_size=1 still needs a clean rank.
            self.world_size = 1
            self.rank = 0
        self.optimizer.register_step_pre_hook(self._step_pre_hook)
        self.optimizer.register_step_post_hook(self._step_post_hook)
        self.cooling_state: dict[str, Any] = {
            "config": asdict(self.train_config),
            "step_zero": {"actor_lr": float(self.optimizer.param_groups[0]["lr"]),
                          "head_lr": float(self.optimizer.param_groups[1]["lr"])},
            "head_lr_decoupled": True,
        }
        self.contract = Rl6Contract(
            model_arch=self.model_arch,
            vocab_digest=(vocabulary.digest if vocabulary is not None
                          else (expected_contract.vocab_digest if expected_contract else "")),
        )
        if expected_contract is not None:
            problems = expected_contract.problems_with(self.contract)
            if problems:
                raise Rl6CheckpointError(problems[0], "; ".join(problems))
        if checkpoint is not None:
            self.restore(checkpoint)
        if config.publish_dir is not None:
            self.publisher = Rl6WeightPublisher(
                config.publish_dir, keep_recent=config.keep_recent,
                milestone_every=config.milestone_every)

    # -- construction helpers -------------------------------------------
    @staticmethod
    def _resolve_device(config: Rl6LiveConfig) -> torch.device:
        if config.device == "cuda":
            if not torch.cuda.is_available():
                raise Rl6RunnerError("rl6_cuda_unavailable")
            index = int(os.environ.get("LOCAL_RANK", config.rank))
            torch.cuda.set_device(index)
            return torch.device("cuda", index)
        if config.device == "mps":
            if not torch.backends.mps.is_available():
                raise Rl6RunnerError("rl6_mps_unavailable")
            return torch.device("mps")
        return torch.device("cpu")

    def _check_head_lr_uncoupled(self) -> None:
        groups = self.optimizer.param_groups
        if len(groups) != 2:
            raise Rl6RunnerError("rl6_optimizer_needs_actor_and_head_groups")
        actor = float(groups[0]["lr"])
        head = float(groups[1]["lr"])
        if not math.isclose(actor, float(self.train_config.learning_rate), rel_tol=0.0,
                            abs_tol=0.0):
            raise Rl6RunnerError("rl6_actor_lr_not_unscaled_at_step_zero")
        if not math.isclose(head, float(self.train_config.head_lr), rel_tol=0.0, abs_tol=0.0):
            raise Rl6RunnerError("rl6_head_lr_not_unscaled_at_step_zero")
        if self.train_config.decay_head or self.train_config.warmup_head:
            raise Rl6RunnerError("rl6_cooling_v21_head_group_must_stay_decoupled")

    def _init_distributed(self) -> None:
        if not torch.distributed.is_available():
            raise Rl6RunnerError("rl6_torch_distributed_unavailable")
        if not torch.distributed.is_initialized():
            backend = self.config.backend or ("nccl" if self.device.type == "cuda"
                                              else "gloo")
            torch.distributed.init_process_group(
                backend=backend, world_size=self.world_size, rank=self.rank)
        actual_world = torch.distributed.get_world_size()
        actual_rank = torch.distributed.get_rank()
        if actual_world != self.world_size or actual_rank != self.rank:
            raise Rl6RunnerError("rl6_process_group_rank_mismatch",
                                 f"{actual_rank}/{actual_world}")
        device_ids = [self.local_rank] if self.device.type == "cuda" else None
        # The text encoder is intentionally unused when every definition is
        # known, so DDP must tolerate unused parameters rather than abort the
        # second backwards pass.
        self.ddp = DistributedDataParallel(
            self.module, device_ids=device_ids,
            output_device=(self.local_rank if device_ids is not None else None),
            find_unused_parameters=True)
        try:
            self.ddp.__class__ = _ddp_view_class(Rl6MFast)
            self.model = self.ddp
        except TypeError:
            # A torch build that refuses the view still trains correctly: the
            # pre-step hook all-reduces every gradient explicitly.
            self.model = self.module
        self._distributed = True

    # -- restoration / publication --------------------------------------
    # The fields that actually define the Cooling v2.1 schedule.  A changed
    # reward/coefficient/distillation knob is not a schedule change: restoring
    # the weights and continuing with a new recipe is the documented handoff,
    # while a changed warm-up/decay shape would reinterpret the stored step.
    _COOLING_FIELDS = ("warmup_steps", "warmup_head", "decay_mode",
                       "decay_start_fraction", "decay_min_ratio", "decay_steps",
                       "decay_seconds", "decay_head")

    def restore(self, checkpoint: Rl6Checkpoint) -> None:
        problems = self.contract.problems_with(checkpoint.contract)
        if problems:
            raise Rl6CheckpointError(problems[0], "; ".join(problems))
        cooling = checkpoint.cooling_state.get("config")
        if cooling is not None:
            if not isinstance(cooling, dict):
                raise Rl6CheckpointError("rl6_checkpoint_cooling_config_mismatch")
            current = asdict(self.train_config)
            for name in self._COOLING_FIELDS:
                if cooling.get(name) != current.get(name):
                    raise Rl6CheckpointError(
                        "rl6_checkpoint_cooling_config_mismatch", name)
        if not self.contract.vocab_digest and checkpoint.vocab_digest:
            self.contract = replace(self.contract, vocab_digest=checkpoint.vocab_digest)
        self.module.load_state_dict(checkpoint.model_state, strict=True)
        self.ema.load_state_dict(checkpoint.ema_state, strict=True)
        self.optimizer.load_state_dict(cast(Any, checkpoint.optimizer_state))
        # The checkpoint carries the rates it was trained with; this run's
        # recipe (and its Cooling schedule) owns the next step's rates.
        self.optimizer.param_groups[0]["lr"] = float(self.train_config.learning_rate)
        self.optimizer.param_groups[1]["lr"] = float(self.train_config.head_lr)
        self.optimizer_step = checkpoint.optimizer_step
        self.policy_version = checkpoint.policy_version
        self.total_rows = checkpoint.total_rows
        self._check_head_lr_uncoupled()

    def snapshot(self) -> Rl6Checkpoint:
        model_state = {name: parameter.detach().to("cpu").clone()
                       for name, parameter in self.module.state_dict().items()}
        ema_state = {name: parameter.detach().to("cpu").clone()
                     for name, parameter in self.ema.state_dict().items()}
        metrics = {key: value for key, value in self._last_telemetry.items()
                   if isinstance(value, (bool, int, float, str)) and not (
                       isinstance(value, float) and not math.isfinite(value))}
        if not self.contract.vocab_digest:
            raise Rl6CheckpointError("rl6_vocabulary_contract_required")
        return Rl6Checkpoint(
            model_arch=self.model_arch,
            schema_hash_u64=self.contract.schema_hash_u64,
            encoder_sha_u64=self.contract.encoder_sha_u64,
            vocab_digest=self.contract.vocab_digest,
            policy_version=self.policy_version,
            optimizer_step=self.optimizer_step,
            total_rows=self.total_rows,
            model_state=model_state,
            ema_state=ema_state,
            optimizer_state=self.optimizer.state_dict(),
            cooling_state={
                **self.cooling_state,
                "policy_version": self.policy_version,
                "optimizer_step": self.optimizer_step,
            },
            metrics=metrics,
        )

    def publish(self, *, milestone: bool | None = None) -> dict[str, Any]:
        if self.publisher is None:
            raise Rl6RunnerError("rl6_publish_requires_a_publish_dir")
        if self.rank != 0:
            raise Rl6RunnerError("rl6_only_rank_zero_publishes")
        checkpoint = self.snapshot()
        if checkpoint.policy_version == self.published_version:
            raise Rl6CheckpointError("rl6_version_already_published",
                                     str(checkpoint.policy_version))
        record = self.publisher.publish(checkpoint, milestone=milestone)
        self.published_version = checkpoint.policy_version
        return record

    # -- optimizer instrumentation --------------------------------------
    def _step_pre_hook(self, optimizer: torch.optim.Optimizer,
                       _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        if self._distributed and self.model is self.module:
            started = time.perf_counter()
            for parameter in self.module.parameters():
                if parameter.grad is not None:
                    torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                    parameter.grad.div_(self.world_size)
            self._last_allreduce_ms = (time.perf_counter() - started) * 1000.0
        self._opt_started = time.perf_counter()

    def _step_post_hook(self, optimizer: torch.optim.Optimizer,
                        _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        self._last_opt_ms = (time.perf_counter() - getattr(
            self, "_opt_started", time.perf_counter())) * 1000.0

    def _sync(self) -> None:
        if self.config.sync_timing and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _update_ema(self) -> None:
        decay = float(self.train_config.ema_decay)
        targets = dict(self.ema.named_parameters())
        with torch.no_grad():
            for name, parameter in self.module.named_parameters():
                target = targets.get(name)
                if target is None or target.shape != parameter.shape:
                    raise Rl6RunnerError("rl6_ema_parameter_mismatch", name)
                target.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
            buffers = dict(self.ema.named_buffers())
            for name, buffer in self.module.named_buffers():
                destination = buffers.get(name)
                if destination is not None and destination.shape == buffer.shape:
                    destination.copy_(buffer.detach())

    # -- one step --------------------------------------------------------
    @staticmethod
    def _unpack(value: Rl6TrainingBatch | tuple[Rl6GpuBatch, Rl6PpoTargets]
                ) -> Rl6TrainingBatch:
        if isinstance(value, Rl6TrainingBatch):
            return value
        if isinstance(value, tuple) and len(value) == 2:
            batch, targets = value
            if isinstance(batch, Rl6GpuBatch) and isinstance(targets, Rl6PpoTargets):
                return Rl6TrainingBatch(batch=batch, targets=targets,
                                        rows=batch.batch_size)
        raise TypeError("step_ppo requires Rl6TrainingBatch or (Rl6GpuBatch, Rl6PpoTargets)")

    def step_ppo(self, shard_batch: Rl6TrainingBatch | tuple[Rl6GpuBatch, Rl6PpoTargets]
                 | Rl6GpuBatch,
                 targets: Rl6PpoTargets | None = None, *, publish: bool = False,
                 milestone: bool | None = None, elapsed_seconds: float = 0.0
                 ) -> dict[str, Any]:
        """One E2 PPO update over one packed microbatch; no host sync inside it."""
        if isinstance(shard_batch, Rl6GpuBatch) and targets is not None:
            shard_batch = (shard_batch, targets)
        prepared = self._unpack(shard_batch)
        if prepared.rows > self.train_config.microbatch_rows:
            raise Rl6RunnerError("rl6_batch_exceeds_microbatch_rows")
        self._last_opt_ms = 0.0
        self._last_allreduce_ms = 0.0
        h2d_began = time.perf_counter()
        moved = prepared.to(self.device)
        h2d_ms = (time.perf_counter() - h2d_began) * 1000.0
        self._sync()
        update_began = time.perf_counter()
        # A100 BF16 trunk stream (the model's strict-FP32 score head and outcome
        # readout disable autocast internally).  CPU stays FP32: autocast there
        # is slower and is not the roofline the benchmark projects.
        context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if self.device.type == "cuda" else contextlib.nullcontext())
        with context:
            diagnostics = rl6_ppo_step(
                self.model, self.optimizer, None, moved.batch, moved.targets,
                self.train_config, update=self.optimizer_step,
                elapsed_seconds=elapsed_seconds, validate_batch=False)
        self._sync()
        update_ms = (time.perf_counter() - update_began) * 1000.0
        stepped = bool(diagnostics.get("stepped"))
        if stepped:
            self._update_ema()
            self.optimizer_step += 1
            self.total_rows += moved.rows
            self.policy_version = self.optimizer_step
        snapshot_ms = 0.0
        if publish and stepped and self.policy_version > self.published_version:
            began = time.perf_counter()
            self.publish(milestone=milestone)
            snapshot_ms = (time.perf_counter() - began) * 1000.0
        rows_per_second = moved.rows / (update_ms / 1000.0) if update_ms > 0 else 0.0
        telemetry = self._telemetry(
            diagnostics, moved, update_ms=update_ms, decode_ms=prepared.decode_ms,
            h2d_ms=h2d_ms, snapshot_ms=snapshot_ms, rows_per_second=rows_per_second)
        self._last_telemetry = telemetry
        return telemetry

    def step_distill(self, teacher_batch: Rl6DistillBatch, *, publish: bool = False,
                     milestone: bool | None = None, elapsed_seconds: float = 0.0
                     ) -> dict[str, Any]:
        """One short-policy distillation update (same optimizer/EMA/publication)."""
        self._last_opt_ms = 0.0
        self._last_allreduce_ms = 0.0
        h2d_began = time.perf_counter()
        moved = teacher_batch.to(self.device)
        h2d_ms = (time.perf_counter() - h2d_began) * 1000.0
        self._sync()
        update_began = time.perf_counter()
        context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if self.device.type == "cuda" else contextlib.nullcontext())
        with context:
            diagnostics = rl6_distill_step(
                self.model, self.optimizer, moved.batch, moved.teacher_probs,
                moved.outcome_targets, moved.hp_targets, config=self.train_config,
                ema=None, outcome_mask=moved.outcome_mask, hp_mask=moved.hp_mask,
                update=self.optimizer_step, elapsed_seconds=elapsed_seconds,
                validate_batch=False)
        self._sync()
        update_ms = (time.perf_counter() - update_began) * 1000.0
        if bool(diagnostics.get("stepped")):
            self._update_ema()
            self.optimizer_step += 1
            self.total_rows += moved.rows
            self.distill_rows += moved.rows
            self.policy_version = self.optimizer_step
        snapshot_ms = 0.0
        if publish and bool(diagnostics.get("stepped")) \
                and self.policy_version > self.published_version:
            began = time.perf_counter()
            self.publish(milestone=milestone)
            snapshot_ms = (time.perf_counter() - began) * 1000.0
        rows_per_second = moved.rows / (update_ms / 1000.0) if update_ms > 0 else 0.0
        telemetry = {
            "mode": "distill",
            "rows": moved.rows,
            "rows_per_second": rows_per_second,
            "rows_per_hour": rows_per_second * 3600.0,
            "update_ms": update_ms,
            "decode_ms": moved.decode_ms,
            "h2d_ms": h2d_ms,
            "fwd_bwd_ms": max(0.0, update_ms - self._last_opt_ms),
            "opt_ms": self._last_opt_ms,
            "allreduce_ms": self._last_allreduce_ms,
            "snapshot_ms": snapshot_ms,
            "mfu_pct": mfu_percent(self.model_arch, rows_per_second, self.world_size),
            "policy_version": self.policy_version,
            "clip_frac": 0.0,
            "entropy_ratio": float(diagnostics.get("teacher_entropy", 0.0))
            / max(1.0, math.log(max(2, moved.batch.action_len))),
            "outcome_loss": float(diagnostics.get("outcome_loss", float("nan"))),
            "value_loss": float(diagnostics.get("outcome_loss", float("nan"))),
            "ema_decay": float(self.train_config.ema_decay),
            "student_kl": float(diagnostics.get("student_kl", float("nan"))),
            "distill_weight": float(diagnostics.get("distill_weight", float("nan"))),
            "grad_norm": float(diagnostics.get("grad_norm", 0.0)),
            "stepped": bool(diagnostics.get("stepped")),
            "lr_actor": float(diagnostics.get("lr_actor", 0.0)),
            "lr_head": float(diagnostics.get("lr_head", 0.0)),
            "head_lr_decoupled": bool(diagnostics.get("head_lr_decoupled", False)),
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
        }
        self._last_telemetry = telemetry
        return telemetry

    def _telemetry(self, diagnostics: dict[str, Any], moved: Rl6TrainingBatch, *,
                   update_ms: float, decode_ms: float, h2d_ms: float,
                   snapshot_ms: float, rows_per_second: float) -> dict[str, Any]:
        opt_ms = self._last_opt_ms
        allreduce_ms = self._last_allreduce_ms
        clip_frac = (float(diagnostics.get("clip_low_fraction", 0.0))
                     + float(diagnostics.get("clip_high_fraction", 0.0)))
        return {
            "mode": "ppo",
            "rows": moved.rows,
            "rows_per_second": rows_per_second,
            "rows_per_hour": rows_per_second * 3600.0,
            "update_ms": update_ms,
            "decode_ms": decode_ms,
            "h2d_ms": h2d_ms,
            "fwd_bwd_ms": max(0.0, update_ms - opt_ms - allreduce_ms),
            "opt_ms": opt_ms,
            "allreduce_ms": allreduce_ms,
            "allreduce_mode": ("ddp_reducer_fused" if self.ddp is not None
                               else ("explicit" if self._distributed else "single_process")),
            "snapshot_ms": snapshot_ms,
            "mfu_pct": mfu_percent(self.model_arch, rows_per_second, self.world_size),
            "policy_version": self.policy_version,
            "clip_frac": clip_frac,
            "entropy_ratio": float(diagnostics.get("entropy_normalized", 0.0)),
            "entropy_nats": float(diagnostics.get("entropy_nats", 0.0)),
            "outcome_loss": float(diagnostics.get("value_loss", 0.0))
            + float(diagnostics.get("terminal_loss", 0.0)),
            "value_loss": float(diagnostics.get("value_loss", 0.0)),
            "terminal_loss": float(diagnostics.get("terminal_loss", 0.0)),
            "loss": float(diagnostics.get("loss", 0.0)),
            "ema_decay": float(self.train_config.ema_decay),
            "approx_kl": float(diagnostics.get("approx_kl", 0.0)),
            "grad_norm": float(diagnostics.get("grad_norm", 0.0)),
            "stepped": bool(diagnostics.get("stepped")),
            "kl_gate_triggered": bool(diagnostics.get("kl_gate_triggered", False)),
            "lr_actor": float(diagnostics.get("lr_actor", 0.0)),
            "lr_head": float(diagnostics.get("lr_head", 0.0)),
            "head_lr_decoupled": bool(diagnostics.get("head_lr_decoupled", False)),
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
            "microbatch_rows": moved.rows,
            "world_size": self.world_size,
        }

    # -- loops -----------------------------------------------------------
    def run(self, *, dataset: Rl6ShardDataset, rows: int | None = None,
            steps: int | None = None, wall_seconds: float | None = None,
            publish_every: int | None = None, seed: int = 1,
            progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """The white-paper PPO loop over a shard dataset (B2 replay sampling)."""
        if not isinstance(dataset, Rl6ShardDataset):
            raise TypeError("run requires an Rl6ShardDataset")
        indices = dataset.rank_indices(self.rank, self.world_size)
        buffer = Rl6ReplayBuffer([dataset.rows[index] for index in indices],
                                 problem_replay_weight=self.config.problem_replay_weight,
                                 seed=seed + self.rank)
        # Dataset indices stay global; rebuild the mapping for sampled positions.
        global_indices = [indices[index] for index in buffer.epoch(shuffle=False)]
        target_rows = rows if rows is not None else self.train_config.dataset_rows
        max_steps = (steps if steps is not None else
                     max(1, math.ceil(target_rows / self.train_config.microbatch_rows)))
        every = publish_every or self.config.publish_every
        began = time.monotonic()
        start_rows = self.total_rows
        history: list[dict[str, Any]] = []
        step = 0
        while step < max_steps:
            if wall_seconds is not None and time.monotonic() - began >= wall_seconds:
                break
            sampled = buffer.sample(self.train_config.microbatch_rows)
            batch = dataset.batch([global_indices[index] for index in sampled],
                                  device="cpu")
            telemetry = self.step_ppo(
                batch, publish=(self.rank == 0 and self.publisher is not None
                                and (self.policy_version + 1) % every == 0),
                elapsed_seconds=time.monotonic() - began)
            history.append(telemetry)
            if progress is not None and self.rank == 0:
                progress(telemetry)
            step += 1
        elapsed = time.monotonic() - began
        produced = self.total_rows - start_rows
        summary = {
            "schema": RL6_RUN_SCHEMA,
            "mode": "ppo",
            "model_arch": self.model_arch,
            "device": str(self.device),
            "world_size": self.world_size,
            "rank": self.rank,
            "steps": step,
            "rows": produced,
            "elapsed_seconds": elapsed,
            "rows_per_hour": (produced / elapsed * 3600.0) if elapsed > 0 else 0.0,
            "mfu_pct": (mfu_percent(self.model_arch, produced / elapsed, self.world_size)
                        if elapsed > 0 else 0.0),
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "total_rows": self.total_rows,
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
            "head_lr_decoupled": True,
            "advantage": asdict(self.config.advantage),
            "advantage_stats": dataset.advantage_stats,
            "replay_slice_weights": buffer.slice_weights(),
            "replay_problem_weight": self.config.problem_replay_weight,
            "published_version": self.published_version,
            "last": history[-1] if history else None,
        }
        if self.publisher is not None and self.rank == 0:
            summary["latest_publication"] = self.publisher.latest()
        return summary

    def run_distillation(self, *, dataset: Rl6ShardDataset, rows: int,
                         wall_seconds: float | None = None,
                         publish_every: int | None = None, seed: int = 1,
                         teacher: Callable[[Rl6GpuBatch], Tensor] | None = None,
                         progress: Callable[[dict[str, Any]], None] | None = None
                         ) -> dict[str, Any]:
        """The 5M-row warm-start loop, handing the same state to a later PPO run."""
        if not isinstance(dataset, Rl6ShardDataset):
            raise TypeError("run_distillation requires an Rl6ShardDataset")
        if type(rows) is not int or rows < 0:
            raise Rl6RunnerError("rl6_invalid_distillation_rows")
        indices = dataset.rank_indices(self.rank, self.world_size)
        order = list(range(len(indices)))
        every = publish_every or self.config.publish_every
        began = time.monotonic()
        produced = 0
        step = 0
        history: list[dict[str, Any]] = []
        while produced < rows:
            if wall_seconds is not None and time.monotonic() - began >= wall_seconds:
                break
            wanted = min(self.train_config.microbatch_rows, rows - produced)
            chunk = [indices[order[(step * self.train_config.microbatch_rows + offset)
                                   % len(order)]] for offset in range(wanted)]
            prepared = dataset.batch(chunk)
            teacher_probs = (teacher(prepared.batch) if teacher is not None
                             else default_teacher_distribution(prepared.batch))
            # ``prepared.targets.outcome_classes`` already carries a class legal
            # at the row's progress for a TD placeholder, so the distill entry
            # point accepts the whole microbatch (it checks every hard label).
            labels = prepared.targets.outcome_classes.detach().to("cpu").clone()
            hp_targets = torch.tensor([dataset.rows[index].hp_target for index in chunk],
                                      dtype=torch.float32)
            terminal = torch.tensor([dataset.rows[index].terminal for index in chunk],
                                    dtype=torch.bool)
            distill = Rl6DistillBatch(
                batch=prepared.batch, teacher_probs=teacher_probs,
                outcome_targets=labels, hp_targets=hp_targets,
                outcome_mask=terminal, hp_mask=torch.ones(len(chunk), dtype=torch.bool),
                decode_ms=prepared.decode_ms, rows=len(chunk))
            telemetry = self.step_distill(
                distill, publish=(self.rank == 0 and self.publisher is not None
                                  and (self.policy_version + 1) % every == 0),
                elapsed_seconds=time.monotonic() - began)
            history.append(telemetry)
            produced += len(chunk)
            step += 1
            if progress is not None and self.rank == 0:
                progress(telemetry)
        elapsed = time.monotonic() - began
        return {
            "schema": RL6_RUN_SCHEMA,
            "mode": "distill",
            "model_arch": self.model_arch,
            "device": str(self.device),
            "world_size": self.world_size,
            "rank": self.rank,
            "steps": step,
            "rows": produced,
            "elapsed_seconds": elapsed,
            "rows_per_hour": (produced / elapsed * 3600.0) if elapsed > 0 else 0.0,
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "distill_rows": self.distill_rows,
            "total_rows": self.total_rows,
            "first_kl": history[0].get("student_kl") if history else None,
            "last_kl": history[-1].get("student_kl") if history else None,
            "published_version": self.published_version,
            "latest_publication": (self.publisher.latest()
                                   if self.publisher is not None and self.rank == 0 else None),
        }


def _distributed_initialized() -> bool:
    return bool(torch.distributed.is_available() and torch.distributed.is_initialized())


# ---------------------------------------------------------------------------
# fixtures (benchmark, CLI and tests share the exact wire path)


def synthetic_decision_observation(*, ascension: int = 10, floor: int = 5,
                                  seed: int = 0) -> dict[str, Any]:
    """A minimal but real public combat decision (encoded through the wire codec)."""
    if not 0 <= ascension <= 10 or floor < 0:
        raise Rl6RunnerError("rl6_invalid_fixture_progress")
    enemy_hp = 40 + (seed % 7)

    def card(entity_id: str, definition_id: str, name: str, *, cost: int,
             damage: float | None = None, block: float | None = None) -> dict[str, Any]:
        value: dict[str, Any] = {
            "entity_id": entity_id, "definition_id": definition_id, "name": name,
            "type": "Attack" if damage is not None else "Skill",
            "cost": cost, "description": "A public card.",
        }
        if damage is not None:
            value["damage"] = damage
        if block is not None:
            value["block"] = block
        return value

    return {
        "schema": "sts2.p1/observation-1",
        "profile": "p1-global-r1",
        "revision": "r1.9",
        "status": "decision",
        "run": {"content": {"act": 1, "floor": floor, "ascension": ascension}},
        "player": {"content": {
            "entity_id": "p1", "character_definition_id": "IRONCLAD",
            "character_name": "Ironclad", "hp": 70, "max_hp": 80, "gold": 99,
            "max_potion_slots": 2}},
        "scene": {"family": "combat", "native_kind": "combat_turn", "content": {
            "round_number": 1, "turn_number": 1, "energy": 3, "stars": 0,
            "player": {"entity_id": "p1", "hp": 70, "max_hp": 80, "block": 0},
            "enemies": [{"entity_id": "e1", "definition_id": "CULTIST",
                         "name": "Cultist", "hp": enemy_hp, "max_hp": enemy_hp,
                         "block": 0,
                         "intent": {"kind": "attack", "damage": 6, "hits": 1}}],
            "hand": [
                card("c1", "STRIKE_IRONCLAD", "Strike", cost=1, damage=6),
                card("c2", "BASH", "Bash", cost=2, damage=8),
                card("c3", "DEFEND_IRONCLAD", "Defend", cost=1, block=5),
            ],
            "surface": {"playable_cards": [
                {"entity_id": "c1", "target_entity_ids": ["e1"]},
                {"entity_id": "c2", "target_entity_ids": ["e1"]},
                {"entity_id": "c3", "can_play": True},
            ]},
        }},
        "piles": {"content": {"zones": [
            {"zone": "draw", "ordering": "unordered_multiset", "cards": [
                card("d1", "STRIKE_IRONCLAD", "Strike", cost=1, damage=6)]},
            {"zone": "discard", "ordering": "native_visible_order", "cards": []},
            {"zone": "exhaust", "ordering": "native_visible_order", "cards": []},
        ]}},
        "deck": {"content": {"cards": [
            card("c1", "STRIKE_IRONCLAD", "Strike", cost=1, damage=6),
            card("c2", "BASH", "Bash", cost=2, damage=8),
            card("c3", "DEFEND_IRONCLAD", "Defend", cost=1, block=5),
        ]}},
        "catalog": [
            {"choice_id": "a0", "kind": "combat.play_card", "subject": "c1",
             "target": "e1", "label": "Strike -> Cultist", "mapped": True,
             "previews": [{"target_entity_id": "e1", "damage": 6}]},
            {"choice_id": "a1", "kind": "combat.play_card", "subject": "c2",
             "target": "e1", "label": "Bash -> Cultist", "mapped": True,
             "previews": [{"target_entity_id": "e1", "damage": 8}]},
            {"choice_id": "a2", "kind": "combat.end_turn", "label": "End Turn",
             "mapped": True},
            {"choice_id": "a3", "kind": "combat.play_card", "subject": "c3",
             "label": "Defend", "mapped": True},
        ],
    }


def fixture_vocabulary(*, ascension: int = 10, floor: int = 5) -> Vocabulary:
    """The deterministic vocabulary of the synthetic decision observation.

    It is explicit (not inferred) so the fixture carries no unknown definition
    and therefore no text-encoder call: the Friday eager/graph parity gate needs
    a static-shape forward, and an unknown definition would force the data
    dependent fallback in ``CudaGraphBucketRunner``.
    """
    del ascension, floor  # the definitions do not depend on public progress
    return Vocabulary({
        "card": ["STRIKE_IRONCLAD", "BASH", "DEFEND_IRONCLAD"],
        "enemy": ["CULTIST"],
        "character": ["IRONCLAD"],
        "action": ["combat.play_card", "combat.end_turn"],
    })


def build_fixture_page(rows: int, *, ascension: int = 10, floor: int = 5,
                       page_id: str = "rl6-fixture",
                       vocabulary: Vocabulary | None = None
                       ) -> tuple[ColumnarWirePage, Vocabulary]:
    """Pack ``rows`` real encoded wire rows into one immutable page."""
    if type(rows) is not int or rows <= 0:
        raise Rl6RunnerError("rl6_invalid_fixture_rows", repr(rows))
    vocab = vocabulary or fixture_vocabulary(ascension=ascension, floor=floor)
    encoded = encode_observation(
        synthetic_decision_observation(ascension=ascension, floor=floor), vocabulary=vocab)
    page = ColumnarWirePage.build([encoded.wire] * rows, page_id=page_id)
    return page, vocab


def fixture_outcome_distribution(*, ascension: int = 10, floor: int = 5,
                                 bias: int = 0) -> tuple[float, ...]:
    """A legal-only 53-class distribution (all mass on reachable classes)."""
    from stpd.rl.rl6_heads import legal_outcome_mask

    legal = legal_outcome_mask(ascension, floor, 0)
    indices = [int(index) for index in legal.nonzero()[:, 0]]
    weights = torch.linspace(1.0, 2.0, len(indices))
    if bias:
        weights[(bias + floor) % len(indices)] += 2.0
    weights = weights / weights.sum()
    row = [0.0] * OUTCOME_CLASSES
    for index, weight in zip(indices, weights.tolist(), strict=True):
        row[index] = weight
    return tuple(row)


def build_fixture_sidecar(page: ColumnarWirePage, *, vocabulary: Vocabulary,
                          trajectories: int = 4, trajectory_rows: int = 4,
                          policy_version: int = 0,
                          problem_share: float = 0.5) -> Rl6RolloutSidecar:
    """A valid sidecar: TD rows + one hard terminal row per terminal trajectory."""
    if type(trajectories) is not int or trajectories <= 0:
        raise Rl6RunnerError("rl6_invalid_fixture_trajectories")
    if page.row_count != trajectories * trajectory_rows:
        raise Rl6RunnerError("rl6_fixture_row_count_mismatch",
                             f"{page.row_count}!={trajectories * trajectory_rows}")
    probs = fixture_outcome_distribution()
    boundary = fixture_outcome_distribution(bias=1)
    rows: list[Rl6RolloutRow] = []
    row_index = 0
    for trajectory in range(trajectories):
        terminal = trajectory % 2 == 0
        problem = (trajectory / trajectories) < problem_share
        for step in range(trajectory_rows):
            last = step == trajectory_rows - 1
            outcome_class = (49 if terminal and last
                             else 0)
            rows.append(Rl6RolloutRow(
                trajectory_id=f"t{trajectory}",
                step=step,
                action=step % 3 + (trajectory % 2),
                old_logp=-math.log(4.0) - 0.01 * step,
                reward=(0.25 if last else 0.0),
                value=0.1 * step,
                terminal=terminal and last,
                combat=trajectory % 3 != 2,
                outcome_class=outcome_class,
                hp_target=10.0 + 0.5 * step,
                outcome_probs=probs,
                boundary_probs=(None if terminal else (boundary if last else None)),
                natural_problem=(f"act{1 + trajectory % 3}" if problem else None),
                problem=problem,
                weight=1.0,
                policy_version=policy_version,
                ascension=10,
            ))
            row_index += 1
    sidecar = Rl6RolloutSidecar(
        page_id=page.page_id, page_sha256=page.page_sha256.hex(),
        vocab_digest=vocabulary.digest, policy_version=policy_version, rows=rows)
    sidecar.validate()
    return sidecar


@dataclass(frozen=True)
class Rl6FixtureRun:
    """Paths of a self-contained on-disk fixture run."""

    root: Path
    pages: tuple[Path, ...]
    sidecars: tuple[Path, ...]
    vocabulary: Vocabulary

    def dataset(self, **kwargs: Any) -> Rl6ShardDataset:
        return Rl6ShardDataset(self.pages, vocabulary=self.vocabulary, **kwargs)


def write_fixture_run(root: str | os.PathLike[str], *, rows: int = 64,
                      page_size: int = 64, trajectory_rows: int = 4,
                      policy_version: int = 0) -> Rl6FixtureRun:
    """Write real ``ColumnarWirePage`` + sidecar fixtures under ``root``."""
    from stpd.p1.v3.batch import write_page

    if type(page_size) is not int or page_size <= 0:
        raise Rl6RunnerError("rl6_invalid_fixture_page_size")
    pages: list[Path] = []
    sidecars: list[Path] = []
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    vocabulary: Vocabulary | None = None
    remaining = rows
    index = 0
    while remaining > 0:
        count = min(page_size, remaining)
        count -= count % trajectory_rows
        if count <= 0:
            count = trajectory_rows
        page, vocabulary = build_fixture_page(
            count, page_id=f"rl6-fixture-{index:03d}", vocabulary=vocabulary)
        page_path = write_page(page, directory / f"page-{index:03d}.p1v3")
        sidecar = build_fixture_sidecar(
            page, vocabulary=vocabulary, trajectories=count // trajectory_rows,
            trajectory_rows=trajectory_rows, policy_version=policy_version)
        sidecar_path = directory / f"page-{index:03d}.p1v3.rollout.json"
        sidecar_path.write_bytes(json.dumps(sidecar.to_json(), sort_keys=True).encode())
        pages.append(page_path)
        sidecars.append(sidecar_path)
        remaining -= count
        index += 1
    assert vocabulary is not None
    return Rl6FixtureRun(root=directory, pages=tuple(pages), sidecars=tuple(sidecars),
                         vocabulary=vocabulary)


def default_teacher_distribution(batch: Rl6GpuBatch) -> Tensor:
    """The CLI's fixed teacher: a peaked but legal distribution over the catalog."""
    valid = batch.action_valid
    weights = torch.linspace(0.25, 1.0, batch.action_len)
    weights = weights.masked_fill(~valid, 0.0)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    return weights.detach().float()


# ---------------------------------------------------------------------------
# learner-config dispatch bridge (segment_learner.py hook)


def live_config_from_learner(config: Any, work: Path, dataplane: dict[str, Any] | None
                             ) -> Rl6LiveConfig:
    """Map a ``LearnerConfig`` + its free-form dataplane dict to an RL6 run."""
    rl6 = dict((dataplane or {}).get("rl6") or {})
    if not rl6:
        raise Rl6RunnerError("rl6_dispatch_requires_dataplane_rl6")
    train = Rl6TrainConfig(
        dataset_rows=rl6.get("dataset_rows", 16384),
        microbatch_rows=rl6.get("microbatch_rows", 256),
        entropy_coef=rl6.get("entropy_coef", 0.01),
        entropy_normalization=rl6.get("entropy_normalization", "ln_k"),
        noncombat_log_barrier_coef=rl6.get("noncombat_log_barrier_coef", 0.005),
        clip=rl6.get("clip", 0.20),
        value_coef=rl6.get("value_coef", 0.2),
        terminal_coef=rl6.get("terminal_coef", 0.1),
        hp_coef=rl6.get("hp_coef", 0.1),
        target_kl=rl6.get("target_kl", 0.03),
        ema_decay=rl6.get("ema_decay", 0.999),
        learning_rate=rl6.get("learning_rate", getattr(config, "lr", 3.0e-4)),
        head_lr=rl6.get("head_lr", 1.0e-3),
        max_grad_norm=rl6.get("max_grad_norm", 1.0),
        warmup_steps=rl6.get("warmup_steps", 0),
        decay_mode=rl6.get("decay_mode", "none"),
        decay_start_fraction=rl6.get("decay_start_fraction", 0.6),
        decay_min_ratio=rl6.get("decay_min_ratio", 0.1),
        decay_steps=rl6.get("decay_steps", 0),
        decay_seconds=rl6.get("decay_seconds", 0.0),
        distill_temperature=rl6.get("distill_temperature", 3.0),
        distill_decay_steps=rl6.get("distill_decay_steps", 1000),
    )
    world_size = int(rl6.get("world_size", os.environ.get("WORLD_SIZE", "1")))
    rank = (int((dataplane or {}).get("rank", os.environ.get("RANK", "0")))
            if world_size > 1 else 0)
    publish = rl6.get("publish_dir")
    if publish is None:
        publish = str(work / "rl6-publish")
    return Rl6LiveConfig(
        model_arch=str(rl6.get("model_arch", "mfast_256")),
        train=train,
        device=str(rl6.get("device", getattr(config, "device", "cpu"))),
        seed=int(getattr(config, "seed", 1)),
        world_size=world_size,
        rank=rank,
        backend=rl6.get("backend"),
        publish_dir=str(publish),
        keep_recent=int(rl6.get("keep_recent", 5)),
        milestone_every=int(rl6.get("milestone_every", 0)),
        publish_every=int(rl6.get("publish_every", 1)),
        advantage=Rl6AdvantageConfig(
            norm=str(rl6.get("advantage_norm", "by_combat")),
            gae_lambda=float(rl6.get("gae_lambda", 0.99)),
            combat_end_kappa=float(rl6.get("combat_end_kappa", 0.5)),
        ),
        problem_replay_weight=float(rl6.get("problem_replay_weight", 2.0)),
        sync_timing=bool(rl6.get("sync_timing", True)),
        threads=int(getattr(config, "threads", 1)),
    )


def run_learner(config: Any, work: Path, io: Any, *, initialize_only: bool = False
                ) -> dict[str, Any]:
    """Run RL6 from a ``SegmentLearner`` dispatch (see ``segment_learner.py``)."""
    dataplane = getattr(io, "dataplane", None) or {}
    live = live_config_from_learner(config, work, dataplane)
    rl6 = dict(dataplane.get("rl6") or {})
    shard_root = rl6.get("shard_root")
    if not isinstance(shard_root, str) or not shard_root:
        raise Rl6RunnerError("rl6_dispatch_requires_shard_root")
    dataset = Rl6ShardDataset.from_directory(
        shard_root, vocabulary=None, advantage=live.advantage)
    trainer = Rl6LiveTrainer(live)
    if initialize_only:
        summary = {
            "schema": RL6_RUN_SCHEMA, "mode": "initialize_only",
            "model_arch": trainer.model_arch, "rows": 0,
            "policy_version": trainer.policy_version,
        }
    else:
        mode = str(rl6.get("entry", "ppo"))
        if mode in ("distill", "distill_5m"):
            summary = trainer.run_distillation(
                dataset=dataset, rows=int(rl6.get("distill_rows", 5_000_000)),
                wall_seconds=float(getattr(config, "wall_seconds", 0.0)) or None)
        else:
            summary = trainer.run(
                dataset=dataset, steps=rl6.get("steps"),
                wall_seconds=float(getattr(config, "wall_seconds", 0.0)) or None)
    (work / "learner-summary.json").write_bytes(
        json.dumps(summary, sort_keys=True).encode("utf-8"))
    return summary


# ---------------------------------------------------------------------------
# CLI


def _default_run_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def _ppo_cli(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_root:
        dataset = Rl6ShardDataset.from_directory(args.shard_root)
        vocabulary = dataset.vocabulary
    else:
        fixture = write_fixture_run(_default_run_dir("rl6-ppo-"), rows=args.fixture_rows,
                                    page_size=args.microbatch_rows)
        dataset = fixture.dataset()
        vocabulary = fixture.vocabulary
    train = Rl6TrainConfig(
        dataset_rows=args.dataset_rows, microbatch_rows=args.microbatch_rows,
        target_kl=args.target_kl, ema_decay=args.ema_decay)
    config = Rl6LiveConfig(
        model_arch=args.model, train=train, device=args.device, seed=args.seed,
        world_size=max(1, int(os.environ.get("WORLD_SIZE", "1"))),
        rank=int(os.environ.get("RANK", "0")),
        publish_dir=args.publish_dir, publish_every=args.publish_every,
        milestone_every=args.milestone_every, keep_recent=args.keep_recent,
        advantage=Rl6AdvantageConfig(
            norm=args.advantage_norm, gae_lambda=args.gae_lambda,
            combat_end_kappa=args.combat_end_kappa))
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    if args.checkpoint:
        trainer.restore(_load_checkpoint_for_cli(args.checkpoint, trainer))
    return trainer.run(dataset=dataset, rows=args.rows, steps=args.steps or None,
                       wall_seconds=args.wall_seconds or None, seed=args.seed)


def _distill_cli(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_root:
        dataset = Rl6ShardDataset.from_directory(args.shard_root)
        vocabulary = dataset.vocabulary
    else:
        fixture = write_fixture_run(_default_run_dir("rl6-distill-"),
                                    rows=min(args.rows, args.fixture_rows),
                                    page_size=args.microbatch_rows)
        dataset = fixture.dataset()
        vocabulary = fixture.vocabulary
    train = Rl6TrainConfig(
        dataset_rows=args.dataset_rows, microbatch_rows=args.microbatch_rows,
        target_kl=args.target_kl, ema_decay=args.ema_decay,
        distill_temperature=args.distill_temperature,
        distill_decay_steps=args.distill_decay_steps)
    config = Rl6LiveConfig(
        model_arch=args.model, train=train, device=args.device, seed=args.seed,
        publish_dir=args.publish_dir, publish_every=args.publish_every,
        milestone_every=args.milestone_every, keep_recent=args.keep_recent)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    if args.checkpoint:
        trainer.restore(_load_checkpoint_for_cli(args.checkpoint, trainer))
    return trainer.run_distillation(dataset=dataset, rows=args.rows,
                                    wall_seconds=args.wall_seconds or None,
                                    seed=args.seed)


def _load_checkpoint_for_cli(path: str, trainer: Rl6LiveTrainer) -> Rl6Checkpoint:
    from stpd.rl.rl6_checkpoint import load_checkpoint

    return load_checkpoint(path, expected=trainer.contract)


def _bench_cli(args: argparse.Namespace, argv: Sequence[str]) -> int:
    root = Path(__file__).resolve().parents[3]
    benchmark = root / "tools" / "friday" / "fastchain" / "rl6_benchmark.py"
    if not benchmark.is_file():
        raise Rl6RunnerError("rl6_benchmark_script_missing", str(benchmark))
    forwarded = [sys.executable, str(benchmark), "--mode", "all", "--model", args.model,
                 "--device", args.device, "--rows", str(args.benchmark_rows)]
    if args.output:
        forwarded += ["--output-dir", args.output]
    return subprocess.run(forwarded, check=False).returncode  # noqa: S603 -- fixed argv


def build_parser() -> argparse.ArgumentParser:
    """The operator CLI (``python -m stpd.rl.rl6_runner``)."""
    parser = argparse.ArgumentParser(description="Live RL6 training / distillation / bench")
    parser.add_argument("--mode", choices=("ppo", "distill", "bench"), default="ppo")
    parser.add_argument("--model", choices=RL6_MODEL_ARCHES, default="mfast_256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=0,
                        help="rows to consume (0 = dataset_rows for ppo / 5M for distill)")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--dataset-rows", type=int, default=16384)
    parser.add_argument("--microbatch-rows", type=int, default=256)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--distill-temperature", type=float, default=3.0)
    parser.add_argument("--distill-decay-steps", type=int, default=1000)
    parser.add_argument("--advantage-norm", choices=("joint", "by_combat"),
                        default="by_combat")
    parser.add_argument("--gae-lambda", type=float, default=0.99)
    parser.add_argument("--combat-end-kappa", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--wall-seconds", type=float, default=0.0)
    parser.add_argument("--shard-root", type=str, default=None)
    parser.add_argument("--fixture-rows", type=int, default=64)
    parser.add_argument("--publish-dir", type=str, default=None)
    parser.add_argument("--publish-every", type=int, default=1)
    parser.add_argument("--milestone-every", type=int, default=0)
    parser.add_argument("--keep-recent", type=int, default=5)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--benchmark-rows", type=int, default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; prints one JSON summary and returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "bench":
        return _bench_cli(args, sys.argv[1:] if argv is None else list(argv))
    if args.rows == 0:
        args.rows = (args.dataset_rows if args.mode == "ppo" else 5_000_000)
    try:
        summary = _ppo_cli(args) if args.mode == "ppo" else _distill_cli(args)
    except (Rl6RunnerError, Rl6CheckpointError) as error:
        print(json.dumps({"schema": RL6_RUN_SCHEMA, "failed": getattr(error, "code",
                                                                    type(error).__name__),
                          "detail": str(error)}))
        return 2
    if args.output:
        Path(args.output).write_bytes(json.dumps(summary, indent=2, sort_keys=True).encode())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())


__all__ = [
    "A100_BF16_TFLOPS",
    "A100_HBM_BYTES_PER_S",
    "MODEL_FAMILY_RL6",
    "RL6_ARCHITECTURE_FLOPS",
    "RL6_CANONICAL_ACTION_LEN",
    "RL6_CANONICAL_SCENE_LEN",
    "RL6_MODEL_ARCHES",
    "RL6_RUN_SCHEMA",
    "RL6_LEGACY_SIDECAR_SCHEMAS",
    "RL6_SIDECAR_SCHEMA",
    "RL6_SIDECAR_SCHEMAS",
    "TEN_GIGABIT_BYTES_PER_S",
    "Rl6AdvantageConfig",
    "Rl6DatasetRow",
    "Rl6DistillBatch",
    "Rl6FixtureRun",
    "Rl6LiveConfig",
    "Rl6LiveTrainer",
    "Rl6PpoTargets",
    "Rl6ReplayBuffer",
    "Rl6RolloutRow",
    "Rl6RolloutSidecar",
    "Rl6RunnerError",
    "Rl6ShardDataset",
    "Rl6TrainConfig",
    "Rl6TrainingBatch",
    "build_fixture_page",
    "build_fixture_sidecar",
    "compute_gae_advantages",
    "default_teacher_distribution",
    "fixture_outcome_distribution",
    "fixture_vocabulary",
    "live_config_from_learner",
    "main",
    "mfu_percent",
    "normalize_advantages",
    "release_roofline_estimate",
    "rl6_flops_per_row",
    "run_learner",
    "synthetic_decision_observation",
    "write_fixture_run",
]
