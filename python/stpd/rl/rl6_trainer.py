"""RL6 E2-style PPO step, audited short policy distillation and Cooling v2.1.

The two entry points are deliberately *one optimizer step each* so a caller owns
the loop, the data order and the microbatcher:

* :func:`rl6_ppo_step` -- one MFast forward/backward over a dense
  :class:`~stpd.p1.rl6_model.Rl6GpuBatch`, with the frozen RL6 loss shape:
  H/lnK-normalised entropy, the noncombat log barrier, symmetric PPO clipping,
  the 53-class A0-A10 discrete outcome CE split into TD/terminal rows and the HP
  Huber term. TD rows may carry the generator's ``[B, 53]`` soft categorical
  lambda target; terminal rows keep the hard true class. Illegal outcome logits
  are masked before ``log_softmax``. It measures the policy KL *before* the
  optimizer step and skips the update when it exceeds ``target_kl`` (PPO's early
  stop), then clips the gradient and updates the EMA.
* :func:`rl6_distill_step` -- short policy distillation from a *fixed teacher
  distribution over the complete valid action catalog*, temperature scaled to
  ``T in [2, 4]`` with a linearly decaying weight. The outcome and HP heads are
  trained **only** from the supplied true labels, never from teacher values, so
  a weak teacher cannot inject value bias.

Cooling v2.1's :func:`stpd.rl.loss.scheduled_learning_rates` is applied to the
actor group only. ``head_lr`` is decoupled: by default the head group stays at
its configured rate from optimizer step 0 while the actor warms up/decays; set
``warmup_head=True`` only when the caller explicitly wants the head group to
share the warm-up. An optimizer passed here must carry exactly the two groups
produced by ``Rl6MFast.parameter_groups``.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast
from stpd.p1.v3.batch import GLOBAL_SCENE_FAMILY_INDEX
from stpd.p1.v3.schema import SceneFamily
from stpd.rl.loss import (
    barrier_log_probabilities,
    scheduled_learning_rates,
)
from stpd.rl.rl6_heads import (
    OUTCOME_CLASSES,
    legal_outcome_mask_batch,
)

_ENTROPY_NORMALIZATIONS = ("nats", "ln_k")
_DATASET_ROWS = (8192, 16384, 32768, 65536)
_LR_DECAY_MODES = ("none", "steps", "time")
_HUBER_DELTA = 0.1
_TEACHER_EPS = 1.0e-12


@dataclass(frozen=True)
class Rl6TrainConfig:
    """One RL6 training recipe (defaults are the Wave-2 E2 recipe).

    ``dataset_rows`` is the training-set size the schedule is anchored to
    (8192 / 16384 / 32768); ``microbatch_rows`` is the dense microbatch width
    (256). ``learning_rate`` is the actor group and ``head_lr`` the decoupled
    outcome/HP group. ``warmup_steps`` warms the actor only by default; set
    ``warmup_head=True`` to also warm the head group. ``target_kl`` is the PPO
    pre-step gate (0 disables it).
    """

    dataset_rows: int = 8192
    microbatch_rows: int = 256
    entropy_coef: float = 0.01
    entropy_normalization: str = "ln_k"
    noncombat_log_barrier_coef: float = 0.005
    clip: float = 0.20
    # Optional B3 Clip-Higher upper clip bound (0.0 = symmetric `clip`).
    clip_high: float = 0.0
    # Explicit AdamW weight decay (0.0 matches RL5-E2; PyTorch's bare AdamW
    # defaults to 0.01 if omitted).
    weight_decay: float = 0.0
    # Optional B4 forward KL(pi_EMA || pi_theta) anchor coefficient (0.0 = off).
    ema_kl_coef: float = 0.0
    value_coef: float = 0.2
    terminal_coef: float = 0.1
    hp_coef: float = 0.1
    target_kl: float = 0.03
    ema_decay: float = 0.999
    # Optional early-step bias calibration: eff_decay =
    # min(ema_decay, (1 + step) / (10 + step)).  Off by default so every
    # frozen recipe and unit assertion keeps its exact historical EMA.
    ema_warmup: bool = False
    learning_rate: float = 3.0e-4
    head_lr: float = 1.0e-3
    max_grad_norm: float = 1.0
    warmup_steps: int = 0
    warmup_head: bool = False
    decay_mode: str = "none"
    decay_start_fraction: float = 0.6
    decay_min_ratio: float = 0.1
    decay_steps: int = 0
    decay_seconds: float = 0.0
    decay_head: bool = False
    distill_temperature: float = 3.0
    distill_weight: float = 1.0
    distill_min_weight: float = 0.0
    distill_decay_steps: int = 1000

    def __post_init__(self) -> None:
        if type(self.dataset_rows) is not int or self.dataset_rows not in _DATASET_ROWS:
            raise ValueError("rl6_dataset_rows_must_be_8192_16384_32768_or_65536")
        if type(self.microbatch_rows) is not int or self.microbatch_rows <= 0:
            raise ValueError("rl6_invalid_microbatch_rows")
        if not isinstance(self.entropy_coef, (int, float)) or float(self.entropy_coef) < 0:
            raise ValueError("rl6_invalid_entropy_coef")
        if self.entropy_normalization not in _ENTROPY_NORMALIZATIONS:
            raise ValueError("rl6_invalid_entropy_normalization")
        for name in ("noncombat_log_barrier_coef", "value_coef", "terminal_coef",
                     "hp_coef"):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"rl6_invalid_{name}")
        if not 0.0 < float(self.clip) < 1.0:
            raise ValueError("rl6_invalid_clip")
        if not (float(self.clip_high) == 0.0 or 0.0 < float(self.clip_high) < 1.0):
            raise ValueError("rl6_invalid_clip_high")
        if not math.isfinite(float(self.weight_decay)) or float(self.weight_decay) < 0.0:
            raise ValueError("rl6_invalid_weight_decay")
        if not math.isfinite(float(self.ema_kl_coef)) or float(self.ema_kl_coef) < 0.0:
            raise ValueError("rl6_invalid_ema_kl_coef")
        if float(self.ema_kl_coef) > 0.0 and self.effective_clip_high > float(self.clip):
            raise ValueError("rl6_clip_high_conflicts_with_ema_kl")
        if float(self.target_kl) < 0:
            raise ValueError("rl6_invalid_target_kl")
        if not 0.0 <= float(self.ema_decay) < 1.0:
            raise ValueError("rl6_invalid_ema_decay")
        if not isinstance(self.ema_warmup, bool):
            raise ValueError("rl6_invalid_ema_warmup")
        if float(self.learning_rate) <= 0 or float(self.head_lr) <= 0:
            raise ValueError("rl6_invalid_learning_rate")
        if float(self.max_grad_norm) <= 0:
            raise ValueError("rl6_invalid_max_grad_norm")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("rl6_invalid_warmup_steps")
        if not isinstance(self.warmup_head, bool):
            raise ValueError("rl6_invalid_warmup_head")
        if self.decay_mode not in _LR_DECAY_MODES:
            raise ValueError("rl6_invalid_decay_mode")
        if not 0.0 <= float(self.decay_start_fraction) < 1.0:
            raise ValueError("rl6_invalid_decay_start_fraction")
        if not 0.0 <= float(self.decay_min_ratio) <= 1.0:
            raise ValueError("rl6_invalid_decay_min_ratio")
        if type(self.decay_steps) is not int or self.decay_steps < 0:
            raise ValueError("rl6_invalid_decay_steps")
        if float(self.decay_seconds) < 0:
            raise ValueError("rl6_invalid_decay_seconds")
        if self.decay_mode == "steps" and self.decay_steps <= 0:
            raise ValueError("rl6_decay_steps_must_be_positive")
        if self.decay_mode == "time" and float(self.decay_seconds) <= 0:
            raise ValueError("rl6_decay_seconds_must_be_positive")
        if not 2.0 <= float(self.distill_temperature) <= 4.0:
            raise ValueError("rl6_distill_temperature_must_be_2_to_4")
        if float(self.distill_weight) < 0 or float(self.distill_min_weight) < 0:
            raise ValueError("rl6_invalid_distill_weight")
        if type(self.distill_decay_steps) is not int or self.distill_decay_steps < 0:
            raise ValueError("rl6_invalid_distill_decay_steps")

    @property
    def effective_clip_high(self) -> float:
        return float(self.clip_high) if float(self.clip_high) > 0.0 else float(self.clip)

    @property
    def updates_per_epoch(self) -> int:
        return max(1, self.dataset_rows // max(1, self.microbatch_rows))

    def learning_rates(self, update: int, *, elapsed_seconds: float = 0.0
                       ) -> tuple[float, float]:
        """Cooling v2.1 rates ``(actor_lr, head_lr)`` for optimizer step ``update + 1``.

        Only the actor group follows the warm-up/tail-decay schedule.  ``head_lr``
        stays exactly at its configured value from step 0 unless the caller
        explicitly opts into ``warmup_head`` / ``decay_head``.
        """
        actor = scheduled_learning_rates(
            (float(self.learning_rate),), update,
            self.warmup_steps, decay_mode=self.decay_mode,
            decay_start_fraction=float(self.decay_start_fraction),
            decay_min_ratio=float(self.decay_min_ratio),
            decay_steps=self.decay_steps, decay_seconds=float(self.decay_seconds),
            elapsed_seconds=float(elapsed_seconds), decay_head=False)[0]
        head = scheduled_learning_rates(
            (float(self.head_lr),), update,
            self.warmup_steps if self.warmup_head else 0,
            decay_mode=self.decay_mode if self.decay_head else "none",
            decay_start_fraction=float(self.decay_start_fraction),
            decay_min_ratio=float(self.decay_min_ratio),
            decay_steps=self.decay_steps, decay_seconds=float(self.decay_seconds),
            elapsed_seconds=float(elapsed_seconds), decay_head=False)[0]
        return actor, head

    def apply_learning_rates(self, optimizer: torch.optim.Optimizer, update: int, *,
                             elapsed_seconds: float = 0.0) -> tuple[float, ...]:
        """Apply :meth:`learning_rates` to the actor/head optimizer groups."""
        rates = self.learning_rates(update, elapsed_seconds=elapsed_seconds)
        groups = optimizer.param_groups
        if len(groups) != len(rates):
            raise ValueError("rl6_optimizer_needs_actor_and_head_groups")
        for group, rate in zip(groups, rates, strict=True):
            group["lr"] = rate
        return rates

    def distill_weight_at(self, update: int) -> float:
        """Linear teacher-weight decay from ``distill_weight`` to ``distill_min_weight``."""
        if self.distill_decay_steps <= 0:
            return float(self.distill_weight)
        progress = min(1.0, max(0.0, update / self.distill_decay_steps))
        start, end = float(self.distill_weight), float(self.distill_min_weight)
        return start + (end - start) * progress


@dataclass
class Rl6PpoTargets:
    """Supervision for one PPO step.

    ``actions`` is the sampled action index per row, ``old_logp`` the sampling
    policy's log-probability of it (so the first update starts at ratio 1) and
    ``outcome_classes`` the true 53-class A0-A10 terminal labels.  ``outcome_soft``
    optionally carries a ``[B, 53]`` categorical lambda target for TD rows (the
    exact frozen-gamma recursion output); terminal rows keep the hard class label
    in ``outcome_classes``.  ``noncombat`` is the public decision-domain flag;
    when omitted it is derived from the bridge's scene-family global feature.
    """

    actions: Tensor
    old_logp: Tensor
    advantages: Tensor
    outcome_classes: Tensor
    hp_targets: Tensor
    policy_mask: Tensor | None = None
    terminal_mask: Tensor | None = None
    td_mask: Tensor | None = None
    hp_mask: Tensor | None = None
    noncombat: Tensor | None = None
    outcome_soft: Tensor | None = None
    # Optional per-row loss weight (B2 problem rows in a single fresh pass).
    # The loss renormalizes it to a mean of one, so the overall effective
    # learning rate is unchanged and no row is duplicated or replayed.
    sample_weights: Tensor | None = None

    def validate(self, batch: Rl6GpuBatch, config: Rl6TrainConfig) -> None:
        del config  # the validation is contract-level, not recipe-level
        rows = batch.batch_size
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if not isinstance(value, Tensor):
                raise TypeError(f"rl6_targets_{field.name}_must_be_a_tensor")
            if value.device != batch.entity_kind.device:
                raise ValueError(f"rl6_targets_{field.name}_device_mismatch")
        if self.actions.shape != (rows,) or self.old_logp.shape != (rows,) \
                or self.advantages.shape != (rows,) \
                or self.outcome_classes.shape != (rows,) \
                or self.hp_targets.shape != (rows,):
            raise ValueError("rl6_targets_row_shape_mismatch")
        if self.actions.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("rl6_targets_actions_must_be_integer")
        if bool((self.actions < 0).any()) or bool(
                (self.actions >= batch.action_kind.shape[1]).any()):
            raise ValueError("rl6_targets_action_outside_the_catalog")
        if not bool(self.batch_action_mask(batch).all()):
            raise ValueError("rl6_targets_action_outside_the_catalog")
        if not bool(torch.isfinite(self.old_logp).all()):
            raise ValueError("rl6_targets_old_logp_not_finite")
        if not bool(torch.isfinite(self.advantages).all()):
            raise ValueError("rl6_targets_advantages_not_finite")
        if not bool(torch.isfinite(self.hp_targets).all()):
            raise ValueError("rl6_targets_hp_not_finite")
        classes = self.outcome_classes
        if classes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("rl6_targets_outcome_classes_must_be_integer")
        if bool((classes < 0).any()) or bool((classes >= OUTCOME_CLASSES).any()):
            raise ValueError("rl6_targets_outcome_class_out_of_range")
        soft = self.outcome_soft
        if soft is not None:
            if soft.shape != (rows, OUTCOME_CLASSES):
                raise ValueError("rl6_targets_outcome_soft_shape_mismatch")
            if not soft.is_floating_point():
                raise ValueError("rl6_targets_outcome_soft_must_float")
            if not bool(torch.isfinite(soft).all()) or bool((soft < 0).any()):
                raise ValueError("rl6_targets_outcome_soft_invalid")
            mass = soft.sum(-1)
            if not bool(torch.allclose(mass, torch.ones_like(mass), atol=1.0e-5)):
                raise ValueError("rl6_targets_outcome_soft_mass")
        for name in ("policy_mask", "terminal_mask", "td_mask", "hp_mask"):
            mask = getattr(self, name)
            if mask is None:
                continue
            if mask.shape != (rows,):
                raise ValueError(f"rl6_targets_{name}_shape_mismatch")
            if mask.dtype is not torch.bool:
                raise ValueError(f"rl6_targets_{name}_must_be_bool")
        legal = legal_outcome_mask_batch(
            batch.ascension if batch.ascension is not None
            else torch.zeros(rows, dtype=torch.long, device=classes.device),
            batch.floor if batch.floor is not None
            else torch.zeros(rows, dtype=torch.long, device=classes.device),
            batch.bosses_cleared if batch.bosses_cleared is not None
            else torch.zeros(rows, dtype=torch.long, device=classes.device),
            device=classes.device, validate=True)
        selected = legal.gather(1, classes[:, None].long())[:, 0]
        # A pure TD row's hard class is an unused placeholder; only rows that
        # actually consume hard supervision (the full batch when no soft target
        # exists, else the terminal rows) must carry a legal hard label.
        if soft is None:
            hard_rows = torch.ones(rows, dtype=torch.bool, device=classes.device)
        elif self.terminal_mask is not None:
            hard_rows = self.terminal_mask
        else:
            hard_rows = torch.zeros(rows, dtype=torch.bool, device=classes.device)
        if not bool(selected[hard_rows].all()):
            raise ValueError("rl6_targets_outcome_class_illegal_at_progress")
        if soft is not None:
            legal_mass = soft.masked_fill(~legal, 0.0).sum(-1)
            if self.td_mask is not None and not bool((legal_mass[self.td_mask] > 0).all()):
                raise ValueError("rl6_targets_outcome_soft_has_no_legal_mass")
        if self.noncombat is not None and (
                self.noncombat.shape != (rows,) or self.noncombat.dtype is not torch.bool):
            raise ValueError("rl6_targets_noncombat_must_be_bool")
        if self.sample_weights is not None:
            weights = self.sample_weights
            if weights.shape != (rows,) or not weights.is_floating_point():
                raise ValueError("rl6_targets_sample_weights_shape_or_dtype")
            if not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
                raise ValueError("rl6_targets_sample_weights_invalid")

    def batch_action_mask(self, batch: Rl6GpuBatch) -> Tensor:
        index = self.actions.long().clamp(min=0, max=batch.action_kind.shape[1] - 1)
        return batch.action_valid.gather(1, index[:, None])[:, 0]

    def policy_mask_or_default(self, batch: Rl6GpuBatch) -> Tensor:
        if self.policy_mask is not None:
            return self.policy_mask
        return batch.action_valid.sum(-1) >= 2

    def terminal_mask_or_empty(self, batch: Rl6GpuBatch) -> Tensor:
        return (torch.zeros(batch.batch_size, dtype=torch.bool, device=self.actions.device)
                if self.terminal_mask is None else self.terminal_mask)

    def td_mask_or_empty(self, batch: Rl6GpuBatch) -> Tensor:
        return (torch.zeros(batch.batch_size, dtype=torch.bool, device=self.actions.device)
                if self.td_mask is None else self.td_mask)

    def hp_mask_or_default(self, batch: Rl6GpuBatch) -> Tensor:
        return (torch.ones(batch.batch_size, dtype=torch.bool, device=self.hp_targets.device)
                if self.hp_mask is None else self.hp_mask)

    def noncombat_rows(self, batch: Rl6GpuBatch, *, validate: bool = True) -> Tensor:
        """Public domain flag: explicit, else the bridge's scene-family feature.

        ``validate=False`` keeps the zero-sync live path: the scene-family mask
        was already checked when the page was assembled, so the GPU step must not
        call ``bool((present == 1).all())`` again.
        """
        if self.noncombat is not None:
            return self.noncombat
        if batch.global_nums is None or batch.global_mask is None:
            raise ValueError("rl6_ppo_targets_need_noncombat_rows")
        family = batch.global_nums[:, GLOBAL_SCENE_FAMILY_INDEX]
        present = batch.global_mask[:, GLOBAL_SCENE_FAMILY_INDEX]
        if validate and not bool((present == 1).all()):
            raise ValueError("rl6_ppo_targets_need_noncombat_rows")
        return family.long() != int(SceneFamily.COMBAT)


def _check_optimizer_partition(model: Rl6MFast,
                               optimizer: torch.optim.Optimizer) -> None:
    groups = optimizer.param_groups
    if len(groups) != 2:
        raise ValueError("rl6_optimizer_needs_actor_and_head_groups")
    expected = model.parameter_groups(0.0, 0.0)
    for group, reference in zip(groups, expected, strict=True):
        actual_ids = {id(parameter) for parameter in group["params"]}
        expected_ids = {id(parameter) for parameter in cast(list[Any], reference["params"])}
        if actual_ids != expected_ids:
            raise ValueError("rl6_optimizer_groups_do_not_match_the_model_partition")
    covered = [id(parameter) for group in groups for parameter in group["params"]]
    if len(covered) != len(set(covered)) or set(covered) != {
            id(parameter) for parameter in model.parameters()}:
        raise ValueError("rl6_optimizer_does_not_cover_the_model_parameters")


def _update_ema(ema: nn.Module | None, model: nn.Module, decay: float) -> None:
    if ema is None:
        return
    if ema is model:
        raise ValueError("rl6_ema_must_be_a_separate_model")
    targets = dict(ema.named_parameters())
    with torch.no_grad():
        live: list[Tensor] = []
        shadow: list[Tensor] = []
        for name, parameter in model.named_parameters():
            target = targets.get(name)
            if target is None or target.shape != parameter.shape:
                raise ValueError(f"rl6_ema_parameter_mismatch:{name}")
            shadow.append(target.detach())
            live.append(parameter.detach())
        # One fused kernel per op instead of ~150 Python-loop launches.
        if shadow:
            torch._foreach_mul_(shadow, decay)
            torch._foreach_add_(shadow, live, alpha=1.0 - decay)
        buffers = dict(ema.named_buffers())
        for name, buffer in model.named_buffers():
            buffer_target = buffers.get(name)
            if buffer_target is not None and buffer_target.shape == buffer.shape:
                buffer_target.detach().copy_(buffer.detach())


def _policy_diagnostics(probability: Tensor, valid: Tensor, weights: Tensor,
                        policy_rows: Tensor, noncombat: Tensor,
                        valid_count: Tensor | None = None) -> dict[str, Tensor]:
    """Detached domain telemetry as raw sums, so one pack can form ratios.

    Returning numerators/denominators (instead of already-divided ratios) lets
    multi-microbatch accumulation sum them on the GPU and divide once, matching
    the single-batch value without any extra host synchronization.  The caller
    may pass the already-computed per-row catalog size to avoid a duplicate
    reduction.
    """
    policy = weights > 0
    top_p = probability.detach().amax(-1)
    high = top_p > 0.99
    combat_rows = policy & ~noncombat
    noncombat_rows = policy & noncombat
    # Four integer counts in one reduction. Counts are exact in FP32, so the
    # packed reduction is bit-identical to four separate ``sum().float()``
    # launches. The two weighted means stay separate to preserve the original
    # FP32 reduction order of their numerators.
    counts = torch.stack((high & combat_rows, combat_rows,
                          high & noncombat_rows, noncombat_rows)).sum(-1).float()
    if valid_count is None:
        valid_count = valid.sum(-1)
    return {
        "combat_top_p_gt_99_num": counts[0],
        "combat_top_p_gt_99_den": counts[1],
        "noncombat_top_p_gt_99_num": counts[2],
        "noncombat_top_p_gt_99_den": counts[3],
        "combat_rows": counts[1],
        "noncombat_rows": counts[3],
        "top_p_sum": (top_p * policy).sum().float(),
        "catalog_size_sum": (valid_count.float() * policy).sum().float(),
        "policy_rows_sum": policy_rows.float(),
    }


def _scalar(value: Tensor | float | int) -> float:
    return float(value.detach()) if isinstance(value, Tensor) else float(value)


def _pack_float_scalars(values: Mapping[str, Tensor | float]) -> dict[str, float]:
    """One packed GPU->CPU copy for every *device* diagnostic scalar.

    Each tensor value is widened to float64 before the stack (an exact widening
    from float32), so the returned Python floats are bit-identical to the
    previous individual ``float(tensor)`` calls while the step performs exactly
    one D2H synchronization after ``optimizer.step()``.

    Already-host scalars (the KL gate value / its global row count) are copied
    straight through.  The old code wrapped those two Python floats into fresh
    CUDA tensors only to stack them back into this one host copy, which cost two
    unnecessary device allocations and two H2D copies per step without changing
    a single bit of the result.
    """
    if not values:
        return {}
    device_values = [(name, value) for name, value in values.items()
                     if isinstance(value, Tensor)]
    host_values = {name: float(value) for name, value in values.items()
                   if not isinstance(value, Tensor)}
    packed_scalars: dict[str, float] = {}
    if device_values:
        packed = torch.stack(
            [value.detach().double().reshape(()) for _, value in device_values])
        packed_scalars = dict(zip(
            [name for name, _ in device_values],
            packed.to("cpu").tolist(), strict=True))
    # Preserve the caller's key order; the two sources are disjoint.
    return {name: (packed_scalars[name] if name in packed_scalars
                   else host_values[name]) for name in values}


def _distributed_world_size() -> int:
    if (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return int(torch.distributed.get_world_size())
    return 1


def _term_denominator(mask: Tensor, sample_weights: Tensor | None) -> Tensor:
    """The exact raw denominator of one row-mean loss term.

    Without ``sample_weights`` this is the row count; with them it is the sum of
    the per-row weights over the masked rows.  Multi-microbatch accumulation
    sums these *raw* denominators (so an empty term contributes zero, not a
    fake one) and scales each microbatch by its share of the global total.
    """
    masked = mask.float()
    if sample_weights is None:
        return masked.sum()
    return (masked * sample_weights.float()).sum()


@dataclass(frozen=True)
class _PpoTermPrepass:
    """Masks, raw denominators and integer row counts of one microbatch.

    The accumulated step needs all four before the first backward so it can
    scale each microbatch by its share of the global denominator.  Computing
    them once here lets :func:`_ppo_loss_state` reuse the same tensors instead
    of issuing the four denominator reductions a second time.
    """

    policy_mask: Tensor
    td_mask: Tensor
    terminal_mask: Tensor
    hp_mask: Tensor
    # (policy, td, terminal, hp) raw denominators, matching _term_denominator.
    denominators: tuple[Tensor, Tensor, Tensor, Tensor]
    # (policy, td, terminal, hp) integer row counts.
    row_counts: tuple[Tensor, Tensor, Tensor, Tensor]


def _ppo_term_prepass(
        items: Sequence[tuple[Rl6GpuBatch, Rl6PpoTargets]], device: torch.device
) -> tuple[list[_PpoTermPrepass], tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Build one microbatch's term masks/denominators and the global totals.

    Without ``sample_weights`` every denominator is an integer row count, so
    the four per-microbatch counts are produced by one packed reduction and the
    global totals by one more.  Counts up to the 65,536-row recipe are exactly
    representable in FP32, hence this is bit-identical to summing four separate
    ``mask.float().sum()`` scalars.  With optional weights the per-term sums are
    kept separate (and added in microbatch order) to preserve the original FP32
    reduction order exactly.
    """
    prepared: list[_PpoTermPrepass] = []
    weighted = False
    for batch, targets in items:
        if batch.entity_kind.device != device:
            raise ValueError("rl6_batch_device_mismatch")
        policy_mask = targets.policy_mask_or_default(batch)
        td_mask = targets.td_mask_or_empty(batch)
        terminal_mask = targets.terminal_mask_or_empty(batch)
        hp_mask = targets.hp_mask_or_default(batch)
        masks = (policy_mask, td_mask, terminal_mask, hp_mask)
        counts = torch.stack(masks).sum(-1)
        row_counts = cast(tuple[Tensor, Tensor, Tensor, Tensor], tuple(counts.unbind()))
        sample_weights = targets.sample_weights
        if sample_weights is None:
            denominators = cast(tuple[Tensor, Tensor, Tensor, Tensor],
                                tuple(count.float() for count in row_counts))
        else:
            weighted = True
            denominators = cast(tuple[Tensor, Tensor, Tensor, Tensor],
                                tuple(_term_denominator(mask, sample_weights)
                                      for mask in masks))
        prepared.append(_PpoTermPrepass(
            policy_mask=policy_mask, td_mask=td_mask,
            terminal_mask=terminal_mask, hp_mask=hp_mask,
            denominators=denominators, row_counts=row_counts))
    if weighted:
        # Mixed weighted/unweighted microbatches keep the exact legacy order.
        totals = [torch.zeros((), device=device) for _ in range(4)]
        for info in prepared:
            for index in range(4):
                totals[index] = totals[index] + info.denominators[index]
    else:
        packed = torch.stack([torch.stack(info.denominators) for info in prepared])
        totals = list(packed.sum(0).unbind())
    return prepared, cast(tuple[Tensor, Tensor, Tensor, Tensor], tuple(totals))


def _synchronized_kl_gate(approx_kl: Tensor, policy_rows: Tensor, target_kl: float
                          ) -> tuple[float, float, bool]:
    """Reduce KL numerator/count over DDP ranks, then make one shared decision.

    A rank-local batch can straddle ``target_kl``: if one rank returns before
    ``backward`` while its peer enters DDP's gradient collectives, the job hangs.
    Every rank therefore all-reduces ``(kl_sum, policy_rows)`` *before* comparing
    against the target and every rank receives the exact same skip/continue.
    """
    numerator = approx_kl.detach().to(torch.float64)
    count = policy_rows.detach().to(torch.float64)
    if _distributed_world_size() > 1:
        packed = torch.stack((numerator, count))
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        numerator, count = packed[0], packed[1]
    # One packed device->host read for both the KL value and its denominator.
    # The two Python floats are identical to separate ``float(...)`` calls, but
    # the gate performs one synchronization instead of two.
    value, count_value = torch.stack(
        (numerator / count.clamp_min(1.0), count)).to("cpu").tolist()
    gate = bool(target_kl > 0 and value > target_kl)
    return value, count_value, gate


@dataclass
class _PpoLossState:
    """One microbatch's exact E2 loss plus the raw sums a pack can aggregate."""

    loss: Tensor
    policy_component: Tensor
    policy_loss: Tensor
    value_loss: Tensor
    terminal_loss: Tensor
    hp_loss: Tensor
    barrier: Tensor
    ema_kl: Tensor
    entropy_nats: Tensor
    entropy_normalized: Tensor
    approx_kl: Tensor
    clipped_low: Tensor
    clipped_high: Tensor
    rare_clipped_high: Tensor
    rare_policy_rows: Tensor
    correct_labeled: Tensor
    labeled_rows: Tensor
    policy_rows: Tensor
    td_rows: Tensor
    terminal_rows: Tensor
    hp_rows: Tensor
    # Weighted (or plain-count) denominators used by this microbatch's means.
    policy_weight: Tensor
    td_weight: Tensor
    terminal_weight: Tensor
    hp_weight: Tensor
    domain: dict[str, Tensor]
    entropy_all_sum: Tensor | None = None
    approx_kl_all_sum: Tensor | None = None
    all_valid_rows: Tensor | None = None


def _ppo_loss_state(model: Rl6MFast, batch: Rl6GpuBatch, targets: Rl6PpoTargets,
                    config: Rl6TrainConfig, *, validate_batch: bool,
                    validate_targets: bool, value_config: Tensor | None,
                    prepass: _PpoTermPrepass | None = None,
                    ema_anchor: nn.Module | None = None
                    ) -> _PpoLossState:
    """Compute one microbatch's frozen RL6 PPO loss (no host synchronization).

    ``validate_targets=False`` is the live-loop contract: ``Rl6ShardDataset``
    already validated actions/classes/soft masses on the CPU before the H2D
    copy, so the GPU step must not re-run any ``bool(tensor.any())`` check.

    ``prepass`` carries masks/denominators already built by the accumulated
    step.  Supplying it removes four duplicate denominator reductions per
    microbatch without changing any value; the single-batch path leaves it
    ``None`` and computes the same terms inline.
    """
    if validate_batch:
        batch.validate(model.config)
    if validate_targets:
        targets.validate(batch, config)
    device = next(model.parameters()).device
    if batch.entity_kind.device != device:
        raise ValueError("rl6_batch_device_mismatch")
    rows = batch.batch_size
    valid = batch.action_valid
    if validate_targets and not bool(valid.any(-1).all()):
        raise ValueError("rl6_ppo_rows_without_legal_actions")
    output = model(batch, value_config=value_config, validate=False)
    scores = output.scores
    logp = scores.float().masked_fill(~valid, -torch.inf).log_softmax(-1)
    probability = logp.exp().masked_fill(~valid, 0.0)
    safe_logp = logp.masked_fill(~valid, 0.0)
    action = targets.actions.long()
    chosen = logp.gather(1, action[:, None])[:, 0]
    log_ratio = chosen - targets.old_logp
    ratio = log_ratio.exp()
    if prepass is None:
        policy_mask = targets.policy_mask_or_default(batch)
        policy_rows = policy_mask.sum()
        sample_weights = targets.sample_weights
        policy_weight = _term_denominator(policy_mask, sample_weights)
    else:
        policy_mask = prepass.policy_mask
        policy_rows = prepass.row_counts[0]
        sample_weights = targets.sample_weights
        policy_weight = prepass.denominators[0]
    if policy_mask.dtype is not torch.bool:
        raise ValueError("rl6_ppo_policy_mask_must_be_bool")
    policy_den = policy_weight.clamp_min(
        1.0 if sample_weights is None else 1.0e-12)
    # Mean-one renormalization keeps the total policy gradient (and the
    # effective learning rate) identical to the unweighted batch.
    weights = policy_mask.float() * (1.0 if sample_weights is None
                                     else sample_weights.float())
    weights = weights / policy_den
    advantage = targets.advantages
    clip_high = config.effective_clip_high
    surrogate = torch.minimum(
        ratio * advantage,
        ratio.clamp(1.0 - config.clip, 1.0 + clip_high) * advantage)
    policy_loss = -(surrogate * weights).sum()
    clipped_low = (ratio.detach() < 1.0 - config.clip) & policy_mask
    clipped_high = (ratio.detach() > 1.0 + clip_high) & policy_mask
    rare_mask = (targets.old_logp.detach().exp() < 0.10) & policy_mask
    rare_clipped_high = clipped_high & rare_mask
    row_entropy = -(probability * safe_logp).sum(-1)
    valid_count = valid.sum(-1)
    catalog_k = valid_count.clamp_min(2).float()
    row_entropy_norm = row_entropy / catalog_k.log()
    entropy_nats = (row_entropy * weights).sum()
    entropy_normalized = (row_entropy_norm * weights).sum()
    entropy = (entropy_normalized if config.entropy_normalization == "ln_k"
               else entropy_nats)
    policy_component = policy_loss - config.entropy_coef * entropy
    noncombat = targets.noncombat_rows(batch, validate=validate_targets)
    barrier = scores.new_zeros(())
    if config.noncombat_log_barrier_coef:
        barrier_logp = barrier_log_probabilities(scores, logp, probability, valid)
        mean_logp = barrier_logp.sum(-1) / valid.sum(-1).clamp_min(1)
        barrier = -(mean_logp * weights * noncombat.float()).sum()
        policy_component = policy_component + config.noncombat_log_barrier_coef * barrier
    ema_kl = scores.new_zeros(())
    if config.ema_kl_coef > 0.0:
        if ema_anchor is None:
            raise ValueError("rl6_ema_kl_requires_ema_anchor")
        with torch.no_grad():
            anchor_scores = ema_anchor(
                batch, value_config=value_config, validate=False).scores
            anchor_logp = anchor_scores.float().masked_fill(
                ~valid, -torch.inf).log_softmax(-1)
            anchor_prob = anchor_logp.exp().masked_fill(~valid, 0.0)
            safe_anchor_logp = anchor_logp.masked_fill(~valid, 0.0)
        row_ema_kl = (anchor_prob * (safe_anchor_logp - safe_logp)).sum(-1)
        ema_kl = (row_ema_kl * weights).sum()
        policy_component = policy_component + config.ema_kl_coef * ema_kl
    outcome_logits = output.outcome_logits
    legal = legal_outcome_mask_batch(
        batch.ascension if batch.ascension is not None
        else torch.zeros(rows, dtype=torch.long, device=outcome_logits.device),
        batch.floor if batch.floor is not None
        else torch.zeros(rows, dtype=torch.long, device=outcome_logits.device),
        batch.bosses_cleared if batch.bosses_cleared is not None
        else torch.zeros(rows, dtype=torch.long, device=outcome_logits.device),
        device=outcome_logits.device)
    # Mask illegal classes *before* log_softmax: they get exactly zero
    # probability and exactly zero gradient, never a finite -inf-logit path.
    masked_logits = outcome_logits.float().masked_fill(~legal, -torch.inf)
    outcome_logp = masked_logits.log_softmax(-1)
    classes = targets.outcome_classes.long()
    hard_ce = -outcome_logp.gather(1, classes[:, None])[:, 0]
    if prepass is None:
        terminal_mask = targets.terminal_mask_or_empty(batch)
        td_mask = targets.td_mask_or_empty(batch)
        hp_mask = targets.hp_mask_or_default(batch)
    else:
        terminal_mask = prepass.terminal_mask
        td_mask = prepass.td_mask
        hp_mask = prepass.hp_mask
    if targets.outcome_soft is not None:
        weights_soft = targets.outcome_soft.detach().float().masked_fill(~legal, 0.0)
        soft_mass = weights_soft.sum(-1, keepdim=True)
        if validate_targets and bool((td_mask & (soft_mass[:, 0] <= 0)).any()):
            raise ValueError("rl6_targets_outcome_soft_has_no_legal_mass")
        weights_soft = weights_soft / soft_mass.clamp_min(1.0e-12)
        safe_soft_logp = outcome_logp.masked_fill(~legal, 0.0)
        soft_ce = -(weights_soft * safe_soft_logp).sum(-1)
        td_ce = torch.where(td_mask, soft_ce, torch.zeros_like(soft_ce))
    else:
        td_ce = torch.where(td_mask, hard_ce, torch.zeros_like(hard_ce))
    # A pure TD row may carry a placeholder class whose hard CE is +inf; it is
    # not part of hard/terminal supervision, so never let it poison the loss.
    terminal_ce = torch.where(terminal_mask, hard_ce, torch.zeros_like(hard_ce))
    if prepass is None:
        terminal_weight = _term_denominator(terminal_mask, sample_weights)
        td_weight = _term_denominator(td_mask, sample_weights)
        hp_weight = _term_denominator(hp_mask, sample_weights)
    else:
        td_weight = prepass.denominators[1]
        terminal_weight = prepass.denominators[2]
        hp_weight = prepass.denominators[3]
    terminal_den = terminal_weight.clamp_min(
        1.0 if sample_weights is None else 1.0e-12)
    td_den = td_weight.clamp_min(
        1.0 if sample_weights is None else 1.0e-12)
    hp_den = hp_weight.clamp_min(
        1.0 if sample_weights is None else 1.0e-12)
    if sample_weights is None:
        terminal_loss = terminal_ce.sum() / terminal_den
        value_loss = td_ce.sum() / td_den
    else:
        terminal_loss = (terminal_ce * sample_weights.float()).sum() / terminal_den
        value_loss = (td_ce * sample_weights.float()).sum() / td_den
    hp_huber = F.huber_loss(output.hp.float(), targets.hp_targets.float(),
                            delta=_HUBER_DELTA, reduction="none")
    hp_numerator = (hp_huber * hp_mask.float()).sum() \
        if sample_weights is None else \
        (hp_huber * hp_mask.float() * sample_weights.float()).sum()
    hp_loss = hp_numerator / hp_den
    loss = (policy_component + config.value_coef * value_loss
            + config.terminal_coef * terminal_loss + config.hp_coef * hp_loss)
    with torch.no_grad():
        # Raw sum over policy rows; the DDP gate reduces this numerator and the
        # row count, so ranks with different local batch sizes still average
        # over the true global row count.
        row_kl = ratio - 1.0 - log_ratio
        approx_kl = (row_kl * policy_mask.float()).sum()
        all_valid_mask = valid_count > 0
        all_valid_rows = all_valid_mask.sum().float()
        approx_kl_all_sum = row_kl.masked_fill(~all_valid_mask, 0.0).sum()
        entropy_all_sum = row_entropy_norm.masked_fill(~all_valid_mask, 0.0).sum()
        labeled = terminal_mask | td_mask
        target_class = classes
        if targets.outcome_soft is not None:
            soft_class = targets.outcome_soft.masked_fill(~legal, -torch.inf).argmax(-1)
            target_class = torch.where(td_mask, soft_class, classes)
        correct = (outcome_logits.argmax(-1) == target_class)
        # Six integer counts in one reduction: both clip fractions, rare-action
        # high-clip numerator/denominator, and labeled accuracy counts.
        counts = torch.stack((clipped_low, clipped_high,
                              correct & labeled, labeled,
                              rare_clipped_high, rare_mask)).sum(-1).float()
        correct_labeled = counts[2]
        labeled_rows = counts[3]
        rare_clipped_high_count = counts[4]
        rare_policy_rows_count = counts[5]
        domain = _policy_diagnostics(probability, valid, weights, policy_rows,
                                     noncombat, valid_count=valid_count)
    if prepass is None:
        row_counts = (policy_rows, td_mask.sum(), terminal_mask.sum(), hp_mask.sum())
    else:
        row_counts = (policy_rows,) + prepass.row_counts[1:]
    return _PpoLossState(
        loss=loss, policy_component=policy_component, policy_loss=policy_loss,
        value_loss=value_loss, terminal_loss=terminal_loss, hp_loss=hp_loss,
        barrier=barrier, ema_kl=ema_kl, entropy_nats=entropy_nats,
        entropy_normalized=entropy_normalized,
        entropy_all_sum=entropy_all_sum,
        approx_kl=approx_kl,
        approx_kl_all_sum=approx_kl_all_sum,
        all_valid_rows=all_valid_rows,
        clipped_low=counts[0], clipped_high=counts[1],
        rare_clipped_high=rare_clipped_high_count,
        rare_policy_rows=rare_policy_rows_count,
        correct_labeled=correct_labeled, labeled_rows=labeled_rows,
        policy_rows=row_counts[0].float(), td_rows=row_counts[1].float(),
        terminal_rows=row_counts[2].float(), hp_rows=row_counts[3].float(),
        policy_weight=policy_weight.detach(),
        td_weight=td_weight.detach(),
        terminal_weight=terminal_weight.detach(),
        hp_weight=hp_weight.detach(),
        domain=domain)


def _ppo_diagnostics(state: _PpoLossState, *, global_policy_rows: float | None,
                     approx_kl_value: float | None
                     ) -> dict[str, Tensor | float]:
    """The float diagnostics of one PPO step, packed by the caller.

    ``approx_kl`` / ``policy_rows`` are already exact host scalars after the
    synchronized KL gate; returning them as Python floats (instead of wrapping
    them in fresh CUDA tensors) removes the pointless H2D round trip that the
    packed D2H copy below would immediately read back.
    """
    denom = state.policy_rows.double().clamp_min(1.0)
    all_denom = (state.all_valid_rows.double().clamp_min(1.0)
                 if state.all_valid_rows is not None else denom)
    domain = state.domain
    approx_kl_k2 = (state.approx_kl.double() / denom if approx_kl_value is None
                    else float(approx_kl_value))
    entropy_all_val = (state.entropy_all_sum.double() / all_denom
                       if state.entropy_all_sum is not None
                       else state.entropy_normalized)
    approx_kl_all_val = (state.approx_kl_all_sum.double() / all_denom
                         if state.approx_kl_all_sum is not None
                         else approx_kl_k2)
    return {
        "loss": state.loss,
        "policy_loss": state.policy_loss,
        "value_loss": state.value_loss,
        "terminal_loss": state.terminal_loss,
        "hp_loss": state.hp_loss,
        "barrier_loss": state.barrier,
        "ema_kl": state.ema_kl,
        "entropy_nats": state.entropy_nats,
        "entropy_normalized": state.entropy_normalized,
        "entropy_k2": state.entropy_normalized,
        "entropy_all": entropy_all_val,
        "approx_kl": approx_kl_k2,
        "approx_kl_k2": approx_kl_k2,
        "approx_kl_all": approx_kl_all_val,
        "clip_low_fraction": state.clipped_low.double() / denom,
        "clip_high_fraction": state.clipped_high.double() / denom,
        "rare_clip_high_fraction": (
            state.rare_clipped_high.double()
            / state.rare_policy_rows.double().clamp_min(1.0)),
        "rare_policy_rows": state.rare_policy_rows.double(),
        "outcome_accuracy": (state.correct_labeled
                             / state.labeled_rows.clamp_min(1)),
        "policy_rows": (float(global_policy_rows)
                        if global_policy_rows is not None
                        else state.policy_rows.double()),
        "combat_top_p_gt_99": (domain["combat_top_p_gt_99_num"]
                               / domain["combat_top_p_gt_99_den"].clamp_min(1)),
        "noncombat_top_p_gt_99": (domain["noncombat_top_p_gt_99_num"]
                                  / domain["noncombat_top_p_gt_99_den"].clamp_min(1)),
        "combat_rows": domain["combat_rows"],
        "noncombat_rows": domain["noncombat_rows"],
        "top_p_mean": domain["top_p_sum"] / domain["policy_rows_sum"].clamp_min(1),
        "catalog_size_mean": (domain["catalog_size_sum"]
                              / domain["policy_rows_sum"].clamp_min(1)),
    }


def rl6_ppo_step(model: Rl6MFast, optimizer: torch.optim.Optimizer,
                 ema: nn.Module | None, batch: Rl6GpuBatch, targets: Rl6PpoTargets,
                 config: Rl6TrainConfig, *, update: int = 0,
                 elapsed_seconds: float = 0.0, value_config: Tensor | None = None,
                 ema_anchor: nn.Module | None = None,
                 validate_batch: bool = False, validate_targets: bool = True
                 ) -> dict[str, Any]:
    """One E2-style PPO optimizer step; returns detached diagnostics.

    The policy term is the symmetric clipped surrogate over the rows selected by
    ``targets.policy_mask``; entropy is ``H/lnK`` (or raw nats), the noncombat
    barrier uses the same floored log-probabilities as the RL5 loss, and the
    value term is the 53-class outcome loss split into TD and terminal rows plus
    the HP Huber term. A soft ``outcome_soft`` target supplies the TD rows;
    terminal rows always use the hard ``outcome_classes`` label. Illegal classes
    are masked before ``log_softmax`` so they receive zero probability and zero
    gradient. When the measured pre-step KL exceeds ``config.target_kl`` the step
    is skipped (``stepped=False``) and the model/EMA are untouched.

    ``validate_targets=False`` is the live trainer's zero-sync contract: the shard
    dataset validated the same targets on the CPU before H2D, so the GPU step
    performs no ``bool(tensor.any())``/``.item()`` synchronization before
    ``backward``.  All scalar diagnostics are packed into one D2H copy *after*
    ``optimizer.step()`` (and after ``clip_grad_norm_``).
    """
    if not isinstance(model, Rl6MFast):
        raise TypeError("rl6_ppo_step requires an Rl6MFast model")
    if not isinstance(config, Rl6TrainConfig):
        raise TypeError("rl6_ppo_step requires an Rl6TrainConfig")
    if not isinstance(targets, Rl6PpoTargets):
        raise TypeError("rl6_ppo_step requires Rl6PpoTargets")
    if batch.batch_size > config.microbatch_rows:
        raise ValueError("rl6_batch_exceeds_microbatch_rows")
    _check_optimizer_partition(model, optimizer)
    device = next(model.parameters()).device
    if batch.entity_kind.device != device:
        raise ValueError("rl6_batch_device_mismatch")
    rows = batch.batch_size
    optimizer.zero_grad(set_to_none=True)
    anchor = ema_anchor if ema_anchor is not None else ema
    state = _ppo_loss_state(
        model, batch, targets, config, validate_batch=validate_batch,
        validate_targets=validate_targets, value_config=value_config,
        ema_anchor=anchor)
    target_kl = float(config.target_kl)
    if target_kl > 0:
        approx_kl_value, global_policy_rows, gate = _synchronized_kl_gate(
            state.approx_kl, state.policy_rows, target_kl)
    else:
        # No gate decision is needed: skip the all-reduce and its host sync.
        approx_kl_value, global_policy_rows, gate = None, None, False
    lr_actor, lr_head = (float(optimizer.param_groups[0]["lr"]),
                         float(optimizer.param_groups[1]["lr"]))
    diagnostics: dict[str, Any] = {
        "rows": rows,
        "target_kl": target_kl,
        "kl_gate_triggered": gate,
        "stepped": False,
        "grad_norm": 0.0,
        "lr_actor": lr_actor,
        "lr_head": lr_head,
        "head_lr_decoupled": math.isclose(lr_head, float(config.head_lr), rel_tol=1e-9),
        "entropy_normalization": config.entropy_normalization,
        "kl_synchronized": bool(_distributed_world_size() > 1),
        "kl_sync_skipped_target_zero": bool(
            _distributed_world_size() > 1 and target_kl == 0),
        "validate_targets": bool(validate_targets),
    }
    if gate:
        optimizer.zero_grad(set_to_none=True)
        diagnostics.update(_pack_float_scalars(
            _ppo_diagnostics(state, global_policy_rows=global_policy_rows,
                             approx_kl_value=approx_kl_value)))
        return diagnostics
    rates = config.apply_learning_rates(optimizer, update,
                                        elapsed_seconds=elapsed_seconds)
    world_size = _distributed_world_size()
    if world_size > 1:
        global_totals = torch.stack(
            (state.policy_weight, state.td_weight,
             state.terminal_weight, state.hp_weight)).detach().clone()
        torch.distributed.all_reduce(
            global_totals, op=torch.distributed.ReduceOp.SUM)
        world_scale = float(world_size)
        p_scale = (state.policy_weight * world_scale) / global_totals[0].clamp_min(1.0e-12)
        td_scale = (state.td_weight * world_scale) / global_totals[1].clamp_min(1.0e-12)
        term_scale = (state.terminal_weight * world_scale) / global_totals[2].clamp_min(1.0e-12)
        hp_scale = (state.hp_weight * world_scale) / global_totals[3].clamp_min(1.0e-12)
        backward_loss = (state.policy_component * p_scale
                         + config.value_coef * state.value_loss * td_scale
                         + config.terminal_coef * state.terminal_loss * term_scale
                         + config.hp_coef * state.hp_loss * hp_scale)
        backward_loss.backward()
    else:
        state.loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    _update_ema(ema, model, float(config.ema_decay))
    packed = _ppo_diagnostics(state, global_policy_rows=global_policy_rows,
                              approx_kl_value=approx_kl_value)
    packed["grad_norm"] = grad_norm.detach().reshape(())
    diagnostics.update(_pack_float_scalars(packed))
    diagnostics.update({
        "stepped": True,
        "lr_actor": float(rates[0]),
        "lr_head": float(rates[1]),
        "head_lr_decoupled": math.isclose(float(rates[1]), float(config.head_lr),
                                          rel_tol=1e-9),
    })
    return diagnostics


def rl6_ppo_step_accumulated(
        model: Rl6MFast, optimizer: torch.optim.Optimizer, ema: nn.Module | None,
        microbatches: Sequence[tuple[Rl6GpuBatch, Rl6PpoTargets]],
        config: Rl6TrainConfig, *, update: int = 0, elapsed_seconds: float = 0.0,
        value_config: Tensor | None = None,
        ema_anchor: nn.Module | None = None,
        validate_batch: bool = False,
        validate_targets: bool = True) -> dict[str, Any]:
    """One optimizer step over ``K`` microbatches (the 8k/16k/32k PPO recipe).

    Under DDP every microbatch except the last is backwarded inside
    ``model.no_sync()``, so the reducer performs exactly one gradient AllReduce
    per optimizer step instead of one per 256-row microbatch.  The KL numerator
    and policy-row count are summed on the GPU, so there is still exactly one
    synchronized gate decision before one ``clip_grad_norm_`` / ``optimizer.step``
    / EMA update.

    Each microbatch loss is weighted by its share of the global denominator
    (policy rows, TD rows, terminal rows, HP rows), which makes the accumulated
    gradient and loss equal to one step over the concatenated microbatches.
    A single-element call is delegated to :func:`rl6_ppo_step` for exact parity.

    The step first builds one :class:`_PpoTermPrepass` per microbatch (four
    masks, four raw denominators and four exact integer row counts) with one
    packed reduction, folds the per-microbatch denominators into the global
    totals with one more packed reduction on the unweighted path, then reuses
    those tensors in every loss.  This removes the four separate denominator
    reductions from both the prepass and the loss loop; the remaining
    per-microbatch scalar work is one packed count reduction plus the fused
    scale products.  The single DDP gradient AllReduce and the single KL gate
    AllReduce are unchanged.
    """
    items = list(microbatches)
    if not items:
        raise ValueError("rl6_ppo_step_accumulated_requires_microbatches")
    if len(items) == 1:
        return rl6_ppo_step(
            model, optimizer, ema, items[0][0], items[0][1], config,
            update=update, elapsed_seconds=elapsed_seconds,
            value_config=value_config, ema_anchor=ema_anchor,
            validate_batch=validate_batch,
            validate_targets=validate_targets)
    if not isinstance(model, Rl6MFast):
        raise TypeError("rl6_ppo_step requires an Rl6MFast model")
    if not isinstance(config, Rl6TrainConfig):
        raise TypeError("rl6_ppo_step requires an Rl6TrainConfig")
    for batch, targets in items:
        if not isinstance(batch, Rl6GpuBatch) or not isinstance(targets, Rl6PpoTargets):
            raise TypeError("rl6_ppo_step_accumulated requires (Rl6GpuBatch, "
                            "Rl6PpoTargets) microbatches")
        if batch.batch_size > config.microbatch_rows:
            raise ValueError("rl6_batch_exceeds_microbatch_rows")
    _check_optimizer_partition(model, optimizer)
    device = next(model.parameters()).device
    total_rows = sum(batch.batch_size for batch, _ in items)
    # One vectorized prepass builds every microbatch's masks/denominators and
    # the global totals.  The loss loop then reuses them instead of repeating
    # four denominator reductions per microbatch.
    term_inputs, (policy_total, td_total, terminal_total, hp_total) = (
        _ppo_term_prepass(items, device))
    policy_denom = policy_total.clamp_min(1.0e-12)
    td_denom = td_total.clamp_min(1.0e-12)
    terminal_denom = terminal_total.clamp_min(1.0e-12)
    hp_denom = hp_total.clamp_min(1.0e-12)
    world_size = _distributed_world_size()
    if world_size > 1:
        global_totals = torch.stack(
            (policy_total, td_total, terminal_total, hp_total)).detach().clone()
        torch.distributed.all_reduce(
            global_totals, op=torch.distributed.ReduceOp.SUM)
        loss_policy_denom = global_totals[0].clamp_min(1.0e-12)
        loss_td_denom = global_totals[1].clamp_min(1.0e-12)
        loss_terminal_denom = global_totals[2].clamp_min(1.0e-12)
        loss_hp_denom = global_totals[3].clamp_min(1.0e-12)
        world_scale = float(world_size)
    else:
        loss_policy_denom = policy_denom
        loss_td_denom = td_denom
        loss_terminal_denom = terminal_denom
        loss_hp_denom = hp_denom
        world_scale = 1.0
    optimizer.zero_grad(set_to_none=True)
    diagnostic_sum: Tensor | None = None
    losses: list[Tensor] = []
    distributed = world_size > 1 and hasattr(model, "no_sync")
    anchor = ema_anchor if ema_anchor is not None else ema
    for index, (batch, targets) in enumerate(items):
        sync = (model.no_sync() if distributed and index < len(items) - 1
                else contextlib.nullcontext())
        # DDP decides whether to reduce during forward, so the context must
        # cover the loss's forward call as well as backward.
        with sync:
            state = _ppo_loss_state(
                model, batch, targets, config, validate_batch=validate_batch,
                validate_targets=validate_targets, value_config=value_config,
                prepass=term_inputs[index], ema_anchor=anchor)
            # Local denominator shares keep rank-local diagnostics on [0, 1] scale;
            # global denominator shares * world_size make DDP's /world_size exact
            # even when K>=2 policy rows or terminal/HP counts differ across ranks.
            policy_scale, td_scale, terminal_scale, hp_scale = torch._foreach_div(
                (state.policy_weight, state.td_weight, state.terminal_weight,
                 state.hp_weight),
                (policy_denom, td_denom, terminal_denom, hp_denom))
            if world_size > 1:
                loss_p_scale, loss_td_scale, loss_term_scale, loss_hp_scale = (
                    torch._foreach_div(
                        (state.policy_weight * world_scale,
                         state.td_weight * world_scale,
                         state.terminal_weight * world_scale,
                         state.hp_weight * world_scale),
                        (loss_policy_denom, loss_td_denom,
                         loss_terminal_denom, loss_hp_denom)))
            else:
                loss_p_scale, loss_td_scale, loss_term_scale, loss_hp_scale = (
                    policy_scale, td_scale, terminal_scale, hp_scale)
            policy_terms = torch._foreach_mul(
                (state.policy_component, state.policy_loss, state.barrier,
                 state.ema_kl, state.entropy_nats, state.entropy_normalized),
                policy_scale)
            value_terms = torch._foreach_mul(
                (state.value_loss, state.terminal_loss, state.hp_loss),
                (td_scale, terminal_scale, hp_scale))
            if world_size > 1:
                loss = (state.policy_component * loss_p_scale
                        + config.value_coef * state.value_loss * loss_td_scale
                        + config.terminal_coef * state.terminal_loss * loss_term_scale
                        + config.hp_coef * state.hp_loss * loss_hp_scale)
            else:
                loss = (policy_terms[0]
                        + config.value_coef * value_terms[0]
                        + config.terminal_coef * value_terms[1]
                        + config.hp_coef * value_terms[2])
            loss.backward()
        losses.append((policy_terms[0]
                       + config.value_coef * value_terms[0]
                       + config.terminal_coef * value_terms[1]
                       + config.hp_coef * value_terms[2]).detach()
                      if world_size > 1 else loss.detach())
        terms = {
            "policy_component": policy_terms[0],
            "policy_loss": policy_terms[1],
            "value_loss": value_terms[0],
            "terminal_loss": value_terms[1],
            "hp_loss": value_terms[2],
            "barrier": policy_terms[2],
            "ema_kl": policy_terms[3],
            "entropy_nats": policy_terms[4],
            "entropy_normalized": policy_terms[5],
            "entropy_all_sum": state.entropy_all_sum,
            "approx_kl": state.approx_kl,
            "approx_kl_all_sum": state.approx_kl_all_sum,
            "all_valid_rows": state.all_valid_rows,
            "clipped_low": state.clipped_low,
            "clipped_high": state.clipped_high,
            "rare_clipped_high": state.rare_clipped_high,
            "rare_policy_rows": state.rare_policy_rows,
            "correct_labeled": state.correct_labeled,
            "labeled_rows": state.labeled_rows,
            "policy_rows": state.policy_rows,
            "td_rows": state.td_rows,
            "terminal_rows": state.terminal_rows,
            "hp_rows": state.hp_rows,
        }
        # Keep the exact microbatch addition order used by the KL gate.
        # A packed vector needs one add per microbatch instead of one launch
        # per scalar. All terms are detached FP32 diagnostics.
        terms.update((f"domain_{name}", value) for name, value in state.domain.items())
        packed_terms = torch.stack(tuple(terms.values())).detach()
        diagnostic_sum = (packed_terms if diagnostic_sum is None
                          else diagnostic_sum + packed_terms)
    assert diagnostic_sum is not None
    accumulation = dict(zip(terms, diagnostic_sum.unbind(), strict=True))
    target_kl = float(config.target_kl)
    if target_kl > 0:
        approx_kl_value, global_policy_rows, gate = _synchronized_kl_gate(
            accumulation["approx_kl"], accumulation["policy_rows"], target_kl)
    else:
        approx_kl_value, global_policy_rows, gate = None, None, False
    lr_actor, lr_head = (float(optimizer.param_groups[0]["lr"]),
                         float(optimizer.param_groups[1]["lr"]))
    diagnostics: dict[str, Any] = {
        "rows": total_rows,
        "microbatches": len(items),
        "target_kl": target_kl,
        "kl_gate_triggered": gate,
        "stepped": False,
        "grad_norm": 0.0,
        "lr_actor": lr_actor,
        "lr_head": lr_head,
        "head_lr_decoupled": math.isclose(lr_head, float(config.head_lr), rel_tol=1e-9),
        "entropy_normalization": config.entropy_normalization,
        "kl_synchronized": bool(_distributed_world_size() > 1),
        "kl_sync_skipped_target_zero": bool(
            _distributed_world_size() > 1 and target_kl == 0),
        "validate_targets": bool(validate_targets),
        "grad_accum_steps": len(items),
        "no_sync_microbatches": (len(items) - 1) if distributed else 0,
        # One gradient all-reduce per optimizer step, whether DDP's reducer does
        # it on the final backward or the explicit pre-step hook does it.
        "allreduce_per_optimizer_step": 1 if _distributed_world_size() > 1 else 0,
    }
    domain = {name[len("domain_"):]: value
              for name, value in accumulation.items() if name.startswith("domain_")}
    state = _PpoLossState(
        loss=torch.stack(losses).sum(),
        policy_component=accumulation["policy_component"],
        policy_loss=accumulation["policy_loss"], value_loss=accumulation["value_loss"],
        terminal_loss=accumulation["terminal_loss"], hp_loss=accumulation["hp_loss"],
        barrier=accumulation["barrier"], ema_kl=accumulation["ema_kl"],
        entropy_nats=accumulation["entropy_nats"],
        entropy_normalized=accumulation["entropy_normalized"],
        entropy_all_sum=accumulation["entropy_all_sum"],
        approx_kl=accumulation["approx_kl"],
        approx_kl_all_sum=accumulation["approx_kl_all_sum"],
        all_valid_rows=accumulation["all_valid_rows"],
        clipped_low=accumulation["clipped_low"],
        clipped_high=accumulation["clipped_high"],
        rare_clipped_high=accumulation["rare_clipped_high"],
        rare_policy_rows=accumulation["rare_policy_rows"],
        correct_labeled=accumulation["correct_labeled"],
        labeled_rows=accumulation["labeled_rows"],
        policy_rows=accumulation["policy_rows"], td_rows=accumulation["td_rows"],
        terminal_rows=accumulation["terminal_rows"], hp_rows=accumulation["hp_rows"],
        policy_weight=policy_total, td_weight=td_total,
        terminal_weight=terminal_total, hp_weight=hp_total,
        domain=domain)
    packed = _ppo_diagnostics(state, global_policy_rows=global_policy_rows,
                              approx_kl_value=approx_kl_value)
    if gate:
        optimizer.zero_grad(set_to_none=True)
        diagnostics.update(_pack_float_scalars(packed))
        return diagnostics
    rates = config.apply_learning_rates(optimizer, update,
                                        elapsed_seconds=elapsed_seconds)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    _update_ema(ema, model, float(config.ema_decay))
    packed["grad_norm"] = grad_norm.detach().reshape(())
    diagnostics.update(_pack_float_scalars(packed))
    diagnostics.update({
        "stepped": True,
        "lr_actor": float(rates[0]),
        "lr_head": float(rates[1]),
        "head_lr_decoupled": math.isclose(float(rates[1]), float(config.head_lr),
                                          rel_tol=1e-9),
    })
    return diagnostics


def rl6_distill_step(student: Rl6MFast, optimizer: torch.optim.Optimizer,
                     batch: Rl6GpuBatch, teacher_probs: Tensor,
                     outcome_targets: Tensor, hp_targets: Tensor, *,
                     config: Rl6TrainConfig | None = None,
                     ema: nn.Module | None = None,
                     temperature: float | None = None,
                     weight: float | None = None,
                     outcome_mask: Tensor | None = None,
                     hp_mask: Tensor | None = None,
                     update: int = 0, elapsed_seconds: float = 0.0,
                     validate_batch: bool = False,
                     validate_targets: bool = True) -> dict[str, Any]:
    """One short policy-distillation optimizer step on the complete catalog.

    The policy loss is ``weight * KL(teacher_probs^T || student_probs^T)`` with
    the temperature applied to both distributions over every *valid* action
    (no top-k truncation) and ``weight`` decaying linearly with ``update`` (see
    :meth:`Rl6TrainConfig.distill_weight_at`). The outcome and HP terms are the
    same supervised CE/Huber losses on ``outcome_targets`` / ``hp_targets``;
    ``teacher_probs`` is never read by either value head.  The supervised terms
    reuse :attr:`Rl6TrainConfig.value_coef` / :attr:`Rl6TrainConfig.hp_coef`.

    ``validate_targets=False`` skips the GPU ``bool(...)``/``allclose`` checks
    (the shard dataset already validated the same values on CPU) and defers every
    scalar diagnostic into one packed D2H copy after ``optimizer.step()``.
    """
    if not isinstance(student, Rl6MFast):
        raise TypeError("rl6_distill_step requires an Rl6MFast student")
    train_config = config or Rl6TrainConfig()
    if not isinstance(train_config, Rl6TrainConfig):
        raise TypeError("config must be an Rl6TrainConfig")
    if student.config.outcome_classes != OUTCOME_CLASSES:
        raise ValueError("rl6_student_outcome_head_width_mismatch")
    _check_optimizer_partition(student, optimizer)
    if validate_batch:
        batch.validate(student.config)
    device = next(student.parameters()).device
    if batch.entity_kind.device != device:
        raise ValueError("rl6_batch_device_mismatch")
    rows = batch.batch_size
    valid = batch.action_valid
    if validate_targets and not bool(valid.any(-1).all()):
        raise ValueError("rl6_distill_rows_without_legal_actions")
    if teacher_probs.shape != valid.shape:
        raise ValueError("rl6_teacher_shape_mismatch")
    teacher = teacher_probs.detach().float()
    if validate_targets:
        if not bool(torch.isfinite(teacher).all()) or bool((teacher < 0).any()):
            raise ValueError("rl6_teacher_probs_must_be_finite_and_nonnegative")
        if bool((teacher.masked_select(~valid) > 0).any()):
            raise ValueError("rl6_teacher_mass_on_an_illegal_action")
        mass = teacher.masked_fill(~valid, 0.0).sum(-1)
        if not bool(torch.allclose(mass, torch.ones_like(mass), atol=1.0e-5)):
            raise ValueError("rl6_teacher_probs_must_sum_to_one_over_the_catalog")
    chosen_temperature = (float(train_config.distill_temperature)
                          if temperature is None else float(temperature))
    if not 2.0 <= chosen_temperature <= 4.0:
        raise ValueError("rl6_distill_temperature_must_be_2_to_4")
    chosen_weight = (train_config.distill_weight_at(update)
                     if weight is None else float(weight))
    if chosen_weight < 0 or not math.isfinite(chosen_weight):
        raise ValueError("rl6_invalid_distill_weight")
    if batch.batch_size > train_config.microbatch_rows:
        raise ValueError("rl6_batch_exceeds_microbatch_rows")
    batch_device = batch.entity_kind.device
    for name, value in (("teacher_probs", teacher), ("outcome_targets", outcome_targets),
                        ("hp_targets", hp_targets), ("outcome_mask", outcome_mask),
                        ("hp_mask", hp_mask)):
        if value is not None and value.device != batch_device:
            raise ValueError(f"rl6_distill_{name}_device_mismatch")
    mask = (torch.ones(rows, dtype=torch.bool, device=batch_device)
            if outcome_mask is None else outcome_mask)
    target_mask = (torch.ones(rows, dtype=torch.bool, device=batch_device)
                   if hp_mask is None else hp_mask)
    if mask.dtype is not torch.bool or target_mask.dtype is not torch.bool:
        raise ValueError("rl6_distill_masks_must_be_bool")
    if outcome_targets.shape != (rows,) or mask.shape != (rows,):
        raise ValueError("rl6_distill_outcome_shape_mismatch")
    if hp_targets.shape != (rows,) or target_mask.shape != (rows,):
        raise ValueError("rl6_distill_hp_shape_mismatch")
    if outcome_targets.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("rl6_distill_outcome_targets_must_be_integer")
    classes = outcome_targets.long()
    if validate_targets and (bool((classes < 0).any()) or bool(
            (classes >= OUTCOME_CLASSES).any())):
        raise ValueError("rl6_distill_outcome_class_out_of_range")
    if validate_targets and not bool(torch.isfinite(hp_targets).all()):
        raise ValueError("rl6_distill_hp_targets_not_finite")
    legal = legal_outcome_mask_batch(
        batch.ascension if batch.ascension is not None
        else torch.zeros(rows, dtype=torch.long, device=classes.device),
        batch.floor if batch.floor is not None
        else torch.zeros(rows, dtype=torch.long, device=classes.device),
        batch.bosses_cleared if batch.bosses_cleared is not None
        else torch.zeros(rows, dtype=torch.long, device=classes.device),
        device=classes.device, validate=validate_targets)
    if validate_targets:
        selected = legal.gather(1, classes[:, None])[:, 0]
        if not bool(selected.all()):
            raise ValueError("rl6_distill_outcome_class_illegal_at_progress")

    student_out = student(batch, validate=False)
    scores = student_out.scores
    scaled_student = (scores.float() / chosen_temperature).masked_fill(
        ~valid, -torch.inf).log_softmax(-1)
    powered = torch.where(teacher > 0, teacher.pow(1.0 / chosen_temperature),
                          torch.zeros_like(teacher)).masked_fill(~valid, 0.0)
    teacher_scaled = powered / powered.sum(-1, keepdim=True).clamp_min(_TEACHER_EPS)
    cross = torch.where(teacher_scaled > 0, teacher_scaled * scaled_student,
                        torch.zeros_like(teacher_scaled))
    kl_rows = (torch.special.xlogy(teacher_scaled, teacher_scaled) - cross).sum(-1)
    student_kl = kl_rows.mean()
    distill_loss = chosen_weight * student_kl
    outcome_ce = F.cross_entropy(student_out.outcome_logits.float(), classes,
                                 reduction="none")
    outcome_loss = (outcome_ce * mask.float()).sum() / mask.sum().clamp_min(1).float()
    hp_huber = F.huber_loss(student_out.hp.float(), hp_targets.float(),
                            delta=_HUBER_DELTA, reduction="none")
    hp_loss = (hp_huber * target_mask.float()).sum() \
        / target_mask.sum().clamp_min(1).float()
    loss = (distill_loss + train_config.value_coef * outcome_loss
            + train_config.hp_coef * hp_loss)
    with torch.no_grad():
        correct_outcome = ((student_out.outcome_logits.argmax(-1) == classes) & mask)
        outcome_rows = mask.sum().float()
        accuracy = correct_outcome.sum().float() / outcome_rows.clamp_min(1).float()
        teacher_entropy = -(torch.special.xlogy(teacher_scaled, teacher_scaled)).sum(-1).mean()
    optimizer.zero_grad(set_to_none=True)
    rates = train_config.apply_learning_rates(optimizer, update,
                                              elapsed_seconds=elapsed_seconds)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(),
                                               train_config.max_grad_norm)
    optimizer.step()
    _update_ema(ema, student, float(train_config.ema_decay))
    score_layer = student.score_head[0]
    if not isinstance(score_layer, nn.Linear):
        raise TypeError("rl6_score_head_is_not_linear")
    if score_layer.weight.grad is not None:
        score_grad = score_layer.weight.grad.abs().sum()
    else:
        score_grad = torch.zeros((), device=batch_device)
    packed = _pack_float_scalars({
        "loss": loss,
        "student_kl": student_kl,
        "distill_loss": distill_loss,
        "outcome_loss": outcome_loss,
        "hp_loss": hp_loss,
        "teacher_entropy": teacher_entropy,
        "outcome_accuracy": accuracy,
        "outcome_rows": outcome_rows,
        "hp_rows": target_mask.sum().float(),
        "grad_norm": grad_norm.detach().reshape(()),
        "score_head_grad": score_grad,
    })
    return {
        **packed,
        "outcome_rows": int(packed["outcome_rows"]),
        "hp_rows": int(packed["hp_rows"]),
        "temperature": chosen_temperature,
        "distill_weight": chosen_weight,
        "rows": rows,
        "lr_actor": float(rates[0]),
        "lr_head": float(rates[1]),
        "head_lr_decoupled": math.isclose(float(rates[1]), float(train_config.head_lr),
                                          rel_tol=1e-9),
        "stepped": True,
        "validate_targets": bool(validate_targets),
    }


__all__ = [
    "Rl6PpoTargets",
    "Rl6TrainConfig",
    "rl6_distill_step",
    "rl6_ppo_step",
    "rl6_ppo_step_accumulated",
]
