"""RL4.1 prepared tensor loss; historical whole-episode objectives below.

Only prepared_update is the live segment optimizer edge. The old row interface
rejects callers. RlSample/rl_update retain historical engineering consumers and
must not be selected as another live learner implementation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

from spireagent.json_boundary import BoundaryError
from stpd.p1.execution import microbatches
from stpd.p1.input import Frame
from stpd.p1.model import MStd

from .loss_config import (
    ARM_POLICY_UPDATES as ARM_POLICY_UPDATES,
)
from .loss_config import (
    ENTROPY_NORMALIZATIONS as ENTROPY_NORMALIZATIONS,
)
from .loss_config import (
    HP_ADVANTAGE_SCOPES as HP_ADVANTAGE_SCOPES,
)
from .loss_config import (
    LossConfig as LossConfig,
)

if TYPE_CHECKING:
    from stpd.p1.tensor_input import ModelFrame, TensorFrame

    from .learning_diagnostics import ValueCells
    from .performance import PerformanceConfig


@dataclass(frozen=True)
class SegmentSample:
    frame: ModelFrame
    floor: int
    key: str
    action: int
    behavior_probability: float
    behavior_probabilities: list[float]
    advantage: float  # normalized once across this frozen dataset's multi-choice rows
    outcome_target: torch.Tensor


@dataclass(frozen=True)
class AuxiliarySample:
    frame: ModelFrame
    floor: int
    key: str
    outcome: int | None = None
    hp: float | None = None


# KL stop scope (`segments.kl_stop_scope`, RL5-METHODS K). "all": the stop compares the
# KL over every policy row of a minibatch (the rule before K). "control": over the rows
# of the control arm only, the arm without exploration change (fast chain:
# `exploration_ladder.control`; arms as `learning_diagnostics.row_arms` derives them).
# Its save starts (`control+save`, fast_source; arm ids never contain "+") count too:
# a save start changes the starting state, not the sampling policy (lead, #578 review).
KL_STOP_SCOPES = ("all", "control")
CONTROL_ARMS = frozenset(("control", "control+save"))


def minibatch_control_rows(minibatch: Any, arms: list[str | None] | None,
                           policy_mask: list[bool]) -> list[bool]:
    """Per row of `minibatch` in its tensor order (its groups' rows): True for a policy
    row (`policy_mask` = the dataset's `PreparedBatch.policy_mask` as a list) of the
    control arm. `arms` = `row_arms` of the dataset (None: no row has an arm)."""
    return [arms is not None and row < len(arms) and arms[row] in CONTROL_ARMS
            and policy_mask[row] for group in minibatch.groups for row in group.rows]


def minibatch_explore_rows(minibatch: Any, arms: list[str | None] | None,
                           policy_mask: list[bool]) -> list[bool] | None:
    """`loss.explore_ratio_floor`: per row of `minibatch` in tensor order, True for a policy
    row of an exploration arm (a named arm outside `CONTROL_ARMS`). Control rows and rows
    of a source without an arm are never floored. None when the dataset names no arm at
    all (`arms` None): `prepared_update` then refuses a floor > 0."""
    if arms is None:
        return None
    return [row < len(arms) and arms[row] is not None and arms[row] not in CONTROL_ARMS
            and policy_mask[row] for group in minibatch.groups for row in group.rows]


def with_value_config(minibatch: Any, configs: list[tuple[float, ...]], device: Any) -> Any:
    """`segments.value_config_input`: `minibatch` with tensor "value_config" ([rows, 4], its
    tensor order) from the dataset's `heads.batch_value_configs`. Added before the step (and
    an offline dump), so every rank, group slice and replay reads the same rows' configs."""
    value = torch.tensor([configs[row] for group in minibatch.groups for row in group.rows],
                         dtype=torch.float32).to(device)
    return replace(minibatch, tensors={**minibatch.tensors, "value_config": value})


# Arm policy update (`loss.arm_policy_update`, owner 2026-11-19). "normal": every PPO row
# updates the T = 1 policy, ratio pi(a) / mu(a) (the rule before it). "own": every row
# updates its own cell's policy, the one its game sampled from: for the row's decision
# class (T, m), pi_cell = (1 - m) softmax(logits / T) + m / |catalog| over the row's catalog
# (`stpd.p1.sampling.distribution`, the collection-side formula), so ratio = pi_cell(a) /
# mu(a) is 1 at unchanged weights for every arm. Clip, surrogate and the KL estimator are
# the same rule for all rows; the entropy bonus stays on the T = 1 policy.
NORMAL_SAMPLING = (1.0, 0.0)  # (T, m) of the T = 1 policy: auxiliary rows (no policy loss)


def _checked_sampling(value: Any) -> tuple[float, float]:
    from stpd.p1.sampling import (
        ARM_TEMPERATURE_FLOOR,
        ARM_TEMPERATURE_MAX,
        ARM_UNIFORM_MIX_MAX,
        is_greedy,
    )

    if value is not None and len(value) == 2 and is_greedy(value[0]):
        # A greedy class (T = 0) has no differentiable cell policy. Its rows carry no policy
        # weight (`refuse_greedy_learning_rows`: only observation cells may be greedy), so,
        # like the auxiliary rows, they take the T = 1 dummy.
        if type(value[1]) not in (int, float) or not 0 <= value[1] <= ARM_UNIFORM_MIX_MAX:
            raise ValueError("arm_sampling_missing_or_invalid")
        return NORMAL_SAMPLING
    if (value is None or len(value) != 2
            or type(value[0]) not in (int, float) or type(value[1]) not in (int, float)
            or not ARM_TEMPERATURE_FLOOR <= value[0] <= ARM_TEMPERATURE_MAX
            or not 0 <= value[1] <= ARM_UNIFORM_MIX_MAX):
        raise ValueError("arm_sampling_missing_or_invalid")
    return float(value[0]), float(value[1])


def batch_arm_sampling(metadata: Any, request: Any) -> list[tuple[float, float]]:
    """`loss.arm_policy_update` "own": every row of a prepared dataset in its row order, its
    (T, m): the PPO rows' from their metadata (`arm_sampling`, written by fast_source from
    the segment header's sampling class of the row), then `NORMAL_SAMPLING` for the
    auxiliary rows `n + local` (policy weight 0). A PPO row without one fails: "own" never
    falls back to the T = 1 policy."""
    if len(metadata) != sum(member.rows for member in request.members):
        raise ValueError(f"batch_arm_sampling: members cover "
                         f"{sum(member.rows for member in request.members)} rows, metadata "
                         f"has {len(metadata)}")
    out = [_checked_sampling(row.get("arm_sampling")) for row in metadata]
    out.extend([NORMAL_SAMPLING] * len(request.auxiliary))
    return out


def with_arm_sampling(minibatch: Any, sampling: list[tuple[float, float]], device: Any) -> Any:
    """`loss.arm_policy_update` "own": `minibatch` with tensor "arm_sampling" ([rows, 2]:
    T, m in its tensor order) from `batch_arm_sampling`. Added before the step (and an
    offline dump), so every rank, group slice and replay reads the same rows' cells."""
    value = torch.tensor([sampling[row] for group in minibatch.groups for row in group.rows],
                         dtype=torch.float32).to(device)
    return replace(minibatch, tensors={**minibatch.tensors, "arm_sampling": value})


def arm_log_probabilities(scores: torch.Tensor, sampling: torch.Tensor,
                          valid: torch.Tensor) -> torch.Tensor:
    """log pi_cell per catalog entry ([rows, width]); -inf outside the catalog. `sampling`
    [rows, 2] = (T, m). T = 1, m = 0 gives log_softmax(scores) on the catalog."""
    temperature, mix = sampling[:, :1], sampling[:, 1:]
    tempered = (scores.float().masked_fill(~valid, -torch.inf) / temperature).log_softmax(-1)
    # Outside the catalog: 0 before the mix (no -inf - -inf in value or gradient), -inf after.
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    mixed = torch.logaddexp(tempered.masked_fill(~valid, 0) + torch.log1p(-mix),
                            (mix / count).log())
    return mixed.masked_fill(~valid, -torch.inf)


# Observation cells (`segments.observe_arms`, user 2026-11-24): the rows of a named cell (an
# arm and its save starts `<arm>+save`) keep their value / HP targets but leave the policy
# part of the loss: no policy, entropy or noncombat-barrier term, and no weight in the KL
# stop, the clip fraction or the per-arm policy statistics. The policy denominator is the
# minibatch's learning policy rows. Empty (default): every policy row learns, as before.
def learning_policy_mask(arms: list[str | None] | None, policy_mask: list[bool],
                         observe: Any) -> list[bool]:
    """Per dataset row (`PreparedBatch.policy_mask` as a list): True for a policy row whose
    cell is not in `observe`. `arms` = the dataset's `row_arms` (None: no source names one).
    A policy row without an arm fails: an observation cell is never guessed."""
    out = []
    for row, policy in enumerate(policy_mask):
        if not policy:
            out.append(False)
            continue
        arm = arms[row] if arms is not None and row < len(arms) else None
        if arm is None:
            raise ValueError("observe_arms_need_row_arms")
        out.append(arm.split("+", 1)[0] not in observe)
    return out


def refuse_greedy_learning_rows(metadata: Any, learn: list[bool]) -> None:
    """A greedy class (T = 0, `stpd.p1.sampling.is_greedy`) records a one-hot q: its rows
    are observation rows only. Fails when one of the dataset's learning policy rows
    (`learn`: `learning_policy_mask`, or the policy mask without observation cells) was
    sampled greedily (`metadata["arm_sampling"]`, fast_source); rows without it pass."""
    from stpd.p1.sampling import is_greedy

    for row, meta in enumerate(metadata):
        cell = meta.get("arm_sampling")
        if learn[row] and cell is not None and is_greedy(cell[0]):
            raise ValueError("greedy_row_needs_an_observation_cell")


def minibatch_learn_rows(minibatch: Any, learn: list[bool]) -> list[bool]:
    """`learning_policy_mask` of the dataset in `minibatch`'s tensor order."""
    return [learn[row] for group in minibatch.groups for row in group.rows]


# Noncombat log barrier (`loss.noncombat_log_barrier_coef` beta, user 2026-11-24): on every
# learning policy row (>= 2 legal choices) outside combat, adds -beta * the mean over the
# row's legal catalog of log pi(a|s) (the T = 1 log_softmax on the catalog), with the
# policy term's row weight and denominator. Its gradient on a row's scores is
# beta * w * (pi(a) - 1 / N): it lifts the options below uniform, the rarest most. It needs
# each row's combat flag (`with_noncombat`). 0 = off (the loss before it exactly).
BARRIER_READOUT = ("noncombat_barrier", "noncombat_barrier_rows",
                   "noncombat_min_probability_p50", "noncombat_min_probability_p10")


# The barrier's log pi value is floored at BARRIER_LOG_FLOOR (= ln 1.8e-35, just above
# ln FLT_MIN = -87.3, where an FP32 probability stops being a normal number). FP32
# log_softmax is -inf on a legal entry only when the row's finite score spread overflows
# FP32 (> 3.4e38); without the floor that -inf would make the barrier term (and its
# readout) -inf / NaN. Below the floor the value is the floor but the gradient stays the
# exact log_softmax one (e_i - pi), so an option far below e^-80 is still lifted (a plain
# clamp would give it no gradient: a dead zone exactly where the barrier is meant to act).
# Only the barrier reads it; every other term keeps the plain log_softmax.
BARRIER_LOG_FLOOR = -80.0


def barrier_log_probabilities(scores: torch.Tensor, logp: torch.Tensor,
                              probability: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """log pi per catalog entry for the noncombat barrier ([rows, width], 0 outside the
    catalog): `logp` (= scores.float().log_softmax(-1)) with values below
    `BARRIER_LOG_FLOOR` (an overflow's -inf included) at the floor, gradient unchanged."""
    finite = scores.float().masked_fill(~valid, 0)
    delta = finite - finite.detach()  # 0 in value; d/dx = identity
    # value exactly 0, gradient the log_softmax Jacobian (e_i - pi) applied to d scores
    linear = delta - (probability.detach() * delta).sum(-1, keepdim=True)
    floored = torch.where(logp < BARRIER_LOG_FLOOR, BARRIER_LOG_FLOOR + linear, logp)
    return floored.masked_fill(~valid, 0)


def batch_noncombat_rows(metadata: Any, request: Any) -> list[bool]:
    """Every row of a prepared dataset in its row order: True for a PPO row outside combat
    (`metadata["in_combat"]`, fast_source), False for the auxiliary rows `n + local`. A PPO
    row without the flag fails (the barrier never guesses a decision class)."""
    if len(metadata) != sum(member.rows for member in request.members):
        raise ValueError("batch_noncombat_rows: members do not cover the metadata")
    out = []
    for row in metadata:
        flag = row.get("in_combat")
        if type(flag) is not bool:
            raise ValueError("noncombat_barrier_needs_row_in_combat")
        out.append(not flag)
    out.extend([False] * len(request.auxiliary))
    return out


def with_noncombat(minibatch: Any, rows: list[bool], device: Any) -> Any:
    """`minibatch` with tensor "noncombat" (float [rows], its tensor order) from
    `batch_noncombat_rows`. Added before the step (and an offline dump), like the cells."""
    value = torch.tensor([rows[row] for group in minibatch.groups for row in group.rows],
                         dtype=torch.float32).to(device)
    return replace(minibatch, tensors={**minibatch.tensors, "noncombat": value})


def _barrier_readout(rows: list[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    """`BARRIER_READOUT` in order: this rank's barrier term (sum over its rows), its rows,
    p50 / p10 of those rows' smallest legal probability (NaN without a row)."""
    if not rows:
        return like.new_tensor((0.0, 0.0, math.nan, math.nan), dtype=torch.float32)
    values = torch.cat(rows).float()
    present = ~torch.isnan(values[:, 0])
    return torch.cat((values[:, 0].nansum()[None], present.sum().float()[None],
                      values[:, 1].nanquantile(values.new_tensor((0.5, 0.1))))
                     ).to(like.dtype)


def scheduled_learning_rates(
    base: tuple[float, ...],
    updates: int,
    warmup_steps: int,
    *,
    start_updates: int = 0,
    decay_mode: str = "none",
    decay_start_fraction: float = 0.6,
    decay_min_ratio: float = 0.1,
    decay_steps: int = 0,
    decay_seconds: float = 0.0,
    elapsed_seconds: float = 0.0,
    decay_head: bool = False,
) -> tuple[float, ...]:
    """Compute per-group learning rates for step `updates + 1`.

    Warm-up (`warmup_steps` > 0) scales every param group linearly from `base / steps`
    to `base`, anchored at `start_updates`. Optional tail linear decay (`decay_mode`
    in {"time", "steps"}) holds 1.0 through `decay_start_fraction` of the horizon and
    decays linearly to `decay_min_ratio` at progress 1.0. By default (`decay_head=False`)
    only group 0 (actor `lr`) decays while group 1+ (critic `head_lr`) stays decoupled.
    """
    elapsed_steps = max(0, updates - start_updates)
    warmup_scale = (min(1.0, (elapsed_steps + 1) / warmup_steps)
                    if warmup_steps > 0 else 1.0)
    decay_scale = 1.0
    if decay_mode == "steps":
        if decay_steps <= 0:
            raise ValueError("lr_decay_steps_must_be_positive")
        progress = min(1.0, max(0.0, elapsed_steps / decay_steps))
    elif decay_mode == "time":
        if decay_seconds <= 0:
            raise ValueError("lr_decay_seconds_must_be_positive")
        progress = min(1.0, max(0.0, elapsed_seconds / decay_seconds))
    elif decay_mode == "none":
        progress = 0.0
    else:
        raise ValueError(f"invalid_lr_decay_mode: {decay_mode!r}")
    if decay_mode != "none" and progress > decay_start_fraction:
        tail = (progress - decay_start_fraction) / (1.0 - decay_start_fraction)
        decay_scale = 1.0 - min(1.0, max(0.0, tail)) * (1.0 - decay_min_ratio)
    return tuple(
        rate * warmup_scale * (decay_scale if (idx == 0 or decay_head) else 1.0)
        for idx, rate in enumerate(base)
    )


def apply_learning_rates(
    optimizer: torch.optim.Optimizer,
    base: tuple[float, ...],
    updates: int,
    warmup_steps: int,
    *,
    start_updates: int = 0,
    decay_mode: str = "none",
    decay_start_fraction: float = 0.6,
    decay_min_ratio: float = 0.1,
    decay_steps: int = 0,
    decay_seconds: float = 0.0,
    elapsed_seconds: float = 0.0,
    decay_head: bool = False,
) -> tuple[float, ...]:
    """Apply `scheduled_learning_rates` to `optimizer.param_groups` and return the rates."""
    if not warmup_steps and decay_mode == "none":
        return tuple(group["lr"] for group in optimizer.param_groups)
    rates = scheduled_learning_rates(
        base, updates, warmup_steps, start_updates=start_updates,
        decay_mode=decay_mode, decay_start_fraction=decay_start_fraction,
        decay_min_ratio=decay_min_ratio, decay_steps=decay_steps,
        decay_seconds=decay_seconds, elapsed_seconds=elapsed_seconds,
        decay_head=decay_head,
    )
    for group, rate in zip(optimizer.param_groups, rates, strict=True):
        group["lr"] = rate
    return rates


def warmup_learning_rates(optimizer: torch.optim.Optimizer, base: tuple[float, ...],
                          updates: int, steps: int, *, start_updates: int = 0) -> None:
    """`segments.lr_warmup_steps` (RL5-METHODS K): before optimizer step `updates + 1`
    every group's lr is its configured lr (`base`, in group order) times
    min(1, (max(0, updates - start_updates) + 1) / steps), i.e. linear from base/steps to
    base. `start_updates` (0 by default) is the update count where a continuation with
    fresh Adam state (`resume_from_ema`) anchored its warm-up. steps 0 leaves untouched."""
    apply_learning_rates(optimizer, base, updates, steps, start_updates=start_updates)


def segment_update(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    """Retired RL4 row interface, retained only to reject stale callers clearly."""
    raise ValueError("row_segment_update_retired_use_prepared_update")


def batched_segment_loss(
    scores: torch.Tensor,
    logits: torch.Tensor,
    hp: torch.Tensor,
    t: dict[str, torch.Tensor],
    *,
    clip: float,
    entropy_coef: float,
    value_coef: float,
    terminal_coef: float,
    hp_coef: float,
    multi: int,
    td_rows: int,
    terminal_rows: int,
    hp_rows: int,
    policy_coef: float = 1.0,
    clip_high: float = 0.0,
    entropy_normalization: str = "nats",
    row_diagnostics: list[torch.Tensor] | None = None,
    control_kl: list[torch.Tensor] | None = None,
    explore_ratio_floor: float = 0.0,
    logit_mean_penalty_coef: float = 0.0,
    score_rows: list[torch.Tensor] | None = None,
    noncombat_log_barrier_coef: float = 0.0,
    barrier_rows: list[torch.Tensor] | None = None,
    ema_kl_coef: float = 0.0,
    ema_logp: torch.Tensor | None = None,
    extra_totals: list[torch.Tensor] | None = None,
    catalog_rows: list[torch.Tensor] | None = None,
    combat_catalog_rows: list[torch.Tensor] | None = None,
    noncombat_catalog_rows: list[torch.Tensor] | None = None,
    observed_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
    """One tensor calculation for the entire optimizer batch, without row/group loops.

    All impossible classes and padded candidates are masked before normalization.
    Aux rows have harmless dummy policy distributions and policy weight zero.
    Only recorded multi-choice PPO rows contribute to policy/KL/entropy.
    `control_kl` (KL stop scope "control"): appends the KL sum weighted by
    `t["control_weight"]` (control-arm policy rows / their minibatch count).
    `explore_ratio_floor` (`LossConfig.explore_ratio_floor`, 0 = off): see there; it needs
    `t["explore_mask"]` (bool per row, `minibatch_explore_rows`). The KL, clip fraction and
    every other total are unchanged by it.
    `t["arm_sampling"]` (`loss.arm_policy_update` "own", `with_arm_sampling`): ratio, clip,
    KL and the KL diagnostics use each row's cell policy (`arm_log_probabilities`); the
    entropy stays the T = 1 policy's. Absent: the T = 1 policy for all of them.
    `logit_mean_penalty_coef` (`LossConfig.logit_mean_penalty_coef`, 0 = off): see there;
    added to the policy component. `score_rows` (readout): appends a [rows, 3] tensor of
    each row's raw catalog score mean, max |score| and max - min, NaN on rows that are not
    policy rows.
    `noncombat_log_barrier_coef` (`LossConfig.noncombat_log_barrier_coef`, 0 = off): see
    `BARRIER_READOUT`; it needs `t["noncombat"]` (`with_noncombat`) and is added to the
    policy component. `barrier_rows` (readout, coef > 0): appends a [rows, 2] tensor of each
    barrier row's term and smallest legal probability, NaN elsewhere.
    `observed_rows` (`segments.observe_arms` non-empty): the caller zeroed the policy weight
    of observation rows; their acting-KL terms are then dropped before the weight, so a
    greedy row's one-hot q (0 * inf) cannot turn the total into NaN.
    """
    valid = t["catalog_valid"]
    # Guard all-invalid rows (e.g., padded/aux rows with no legal action) before log_softmax
    # so -inf across an entire row cannot produce NaN in probability or entropy sums.
    has_valid = valid.any(-1, keepdim=True)
    safe_scores = torch.where(has_valid, scores.float().masked_fill(~valid, -torch.inf),
                              torch.zeros_like(scores, dtype=torch.float32))
    logp = safe_scores.log_softmax(-1)
    probability = logp.exp().masked_fill(~valid, 0)
    safe_logp = logp.masked_fill(~valid, 0)
    if "arm_sampling" in t:
        cell_logp = arm_log_probabilities(scores, t["arm_sampling"], valid)
        cell_probability = cell_logp.exp().masked_fill(~valid, 0)
        safe_cell = cell_logp.masked_fill(~valid, 0)
    else:
        cell_logp, cell_probability, safe_cell = logp, probability, safe_logp
    action = t["actions"][:, None]
    chosen = cell_logp.gather(1, action)[:, 0]
    row_has_valid = has_valid.squeeze(-1)
    old_chosen = torch.where(row_has_valid, t["old_probabilities"].gather(1, action)[:, 0],
                             torch.ones_like(chosen))
    log_ratio = torch.where(row_has_valid, chosen - old_chosen.log(), torch.zeros_like(chosen))
    ratio = log_ratio.exp()
    advantage = t["advantages"]
    policy_mask = t["policy_mask"] / max(multi, 1)
    upper_clip = clip if clip_high == 0 else clip_high
    surrogate = torch.minimum(ratio * advantage,
                              ratio.clamp(1 - clip, 1 + upper_clip) * advantage)
    floored = None
    if explore_ratio_floor:
        # `loss.explore_ratio_floor` c: an exploration-arm row (`t["explore_mask"]`) with
        # r < c keeps its surrogate value but takes the gradient c * A * grad log p(a),
        # both signs of A (no ratchet upwards). Control rows keep plain clipped PPO.
        floored = (ratio.detach() < explore_ratio_floor) & t["explore_mask"]
        surrogate = torch.where(floored, surrogate.detach() + explore_ratio_floor
                                * advantage * (chosen - chosen.detach()), surrogate)
    policy = -(surrogate * policy_mask).sum()
    row_h = -(probability * safe_logp).sum(-1)
    catalog_k = valid.sum(-1).clamp_min(2).float()
    entropy_nats = (row_h * policy_mask).sum()
    entropy_norm = ((row_h / catalog_k.log()) * policy_mask).sum()
    entropy = entropy_norm if entropy_normalization == "ln_k" else entropy_nats
    kl = ((ratio - 1 - log_ratio) * policy_mask).sum()
    if control_kl is not None:
        control_kl.append(((ratio.detach() - 1 - log_ratio.detach())
                           * t["control_weight"]).sum())
    detached_ratio = ratio.detach()
    clipped_low = detached_ratio < (1 - clip)
    clipped_high = detached_ratio > (1 + upper_clip)
    outside = clipped_low | clipped_high
    clipped = (outside.float() * policy_mask).sum()
    clip_low_frac = (clipped_low.float() * policy_mask).sum()
    clip_high_frac = (clipped_high.float() * policy_mask).sum()
    reverse_rows = (cell_probability * safe_cell
                    - torch.special.xlogy(cell_probability, t["old_probabilities"])).sum(-1)
    if observed_rows:
        reverse_rows = reverse_rows.masked_fill(t["policy_mask"] == 0, 0)
    reverse = (reverse_rows * policy_mask).sum()
    if row_diagnostics is not None:
        with torch.no_grad():
            old = t["old_probabilities"]
            forward = (torch.special.xlogy(old, old) - old * safe_cell.detach()).sum(-1)
            objective_clipped = (detached_ratio * advantage
                > detached_ratio.clamp(1 - clip, 1 + upper_clip) * advantage)
            columns: tuple[torch.Tensor, ...] = (
                forward, detached_ratio, outside.float(),
                objective_clipped.float(), detached_ratio.gt(1).float(), t["policy_mask"])
            if floored is not None:  # c > 0 only: the advantage and the floored flag
                columns += (advantage, floored.float())
            row_diagnostics.append(torch.stack(columns, dim=1))
    outcome_logp = logits.float().log_softmax(-1).masked_fill(~t["outcome_valid"], 0)
    ce = -(t["targets"] * outcome_logp).sum(-1)
    td = (ce * t["td_mask"]).sum() / max(td_rows, 1)
    terminal = (ce * t["terminal_mask"]).sum() / max(terminal_rows, 1)
    hp_loss = (
        (
            F.huber_loss(hp.float(), t["hp_targets"], delta=0.1, reduction="none") * t["hp_mask"]
        ).sum()
        / hp_rows
        if hp_rows
        else logits.new_zeros(())
    )
    policy_component = policy_coef * policy - entropy_coef * entropy
    if logit_mean_penalty_coef or score_rows is not None:
        # Raw (pre-temperature) catalog scores in FP32; the row mean is the common offset
        # every softmax ignores (#632).
        raw = scores.float().masked_fill(~valid, 0)
        row_mean = raw.sum(-1) / valid.sum(-1).clamp_min(1)
        if logit_mean_penalty_coef:
            policy_component = policy_component + logit_mean_penalty_coef * (
                row_mean.square() * policy_mask).sum()
        if score_rows is not None:
            with torch.no_grad():
                policy_row = t["policy_mask"] > 0
                real = scores.detach().float()
                spread = (real.masked_fill(~valid, -math.inf).amax(-1)
                          - real.masked_fill(~valid, math.inf).amin(-1))
                score_rows.append(torch.stack((
                    row_mean.detach(), raw.detach().abs().amax(-1), spread), 1).masked_fill(
                        ~policy_row[:, None], math.nan))
    if (catalog_rows is not None or combat_catalog_rows is not None
            or noncombat_catalog_rows is not None):
        with torch.no_grad():
            policy_row = t["policy_mask"] > 0
            k_real = valid.sum(-1).float()
            prob_det = probability.detach()
            top_p = prob_det.masked_fill(~valid, -math.inf).amax(-1)
            min_p = prob_det.masked_fill(~valid, math.inf).amin(-1)
            packed = torch.stack((k_real, min_p, (top_p > 0.99).float()), 1)
            if catalog_rows is not None:
                catalog_rows.append(packed.masked_fill(~policy_row[:, None], math.nan))
            if "noncombat" in t:
                if combat_catalog_rows is not None:
                    combat_row = policy_row & (t["noncombat"] == 0)
                    combat_catalog_rows.append(
                        packed.masked_fill(~combat_row[:, None], math.nan))
                if noncombat_catalog_rows is not None:
                    noncombat_row = policy_row & (t["noncombat"] == 1)
                    noncombat_catalog_rows.append(
                        packed.masked_fill(~noncombat_row[:, None], math.nan))
    if noncombat_log_barrier_coef:
        weight = policy_mask * t["noncombat"]  # the policy term's row weight, noncombat only
        barrier_logp = barrier_log_probabilities(scores, logp, probability, valid)
        mean_logp = barrier_logp.sum(-1) / valid.sum(-1).clamp_min(1)
        barrier = -(mean_logp * weight).sum()
        policy_component = policy_component + noncombat_log_barrier_coef * barrier
        if barrier_rows is not None:
            with torch.no_grad():
                row = (t["policy_mask"] * t["noncombat"]) > 0
                smallest = probability.detach().masked_fill(~valid, math.inf).amin(-1)
                barrier_rows.append(torch.stack((
                    -noncombat_log_barrier_coef * mean_logp.detach() * weight.detach(),
                    smallest), 1).masked_fill(~row[:, None], math.nan))
    ema_kl = policy.new_zeros(())
    if ema_kl_coef:
        if ema_logp is None:
            raise ValueError("ema_logp_required_for_ema_kl_coef")
        # Forward KL(pi_EMA || pi_theta) with pi_EMA detached (mass-covering viscous brake).
        # Mask entries where ema_prob == 0 so 0 * (-inf) cannot produce NaN.
        ema_prob = ema_logp.detach().exp().masked_fill(~valid, 0)
        active_ema = valid & (ema_prob > 0)
        ema_diff = torch.where(active_ema, ema_logp.detach() - logp, torch.zeros_like(logp))
        ema_kl = ((ema_prob * ema_diff).sum(-1) * policy_mask).sum()
        policy_component = policy_component + ema_kl_coef * ema_kl
    components = (
        policy_component,
        value_coef * td,
        terminal_coef * terminal,
        hp_coef * hp_loss,
    )
    totals = torch.stack((td, policy, entropy, kl, clipped, reverse, terminal, hp_loss))
    if extra_totals is not None:
        extra_totals.append(torch.stack((
            entropy_nats.detach(), entropy_norm.detach(),
            clip_low_frac.detach(), clip_high_frac.detach(), ema_kl.detach(),
        )))
    dynamic_valid = (
        torch.isfinite(scores.masked_fill(~valid, 0)).all()
        & torch.isfinite(logits.masked_fill(~t["outcome_valid"], 0)).all()
        & torch.isfinite(hp).all()
        & (torch.isfinite(ema_kl) if ema_kl_coef else torch.ones((), device=scores.device, dtype=torch.bool))
    )
    return (
        components[0] + components[1] + components[2] + components[3],
        totals,
        components,
        dynamic_valid,
    )


# Per optimizer attempt (#632): this rank's multi-choice policy rows, raw catalog scores
# (before any temperature): p50/p90 of each row's mean (the common offset the softmax
# ignores), of its max |score| and p50/p90/p95 of its max - min (catalog entries only);
# then, on diagnostics steps only (eager forward, None otherwise), p50/p90 of each row's
# mean over its catalog of |action + cross-attention read|, the part of the score head's
# input that carries the read (the rest is the row's scene mean). Under data parallel the
# record carries rank 0's rows.
SCORE_READOUT = ("score_row_mean_p50", "score_row_mean_p90",
                 "score_max_abs_p50", "score_max_abs_p90",
                 "score_range_p50", "score_range_p90", "score_range_p95",
                 "score_read_norm_p50", "score_read_norm_p90")
CATALOG_READOUT = ("policy_catalog_p50", "policy_catalog_p90",
                   "policy_min_probability_p10", "policy_top_p_gt_99")
COMBAT_CATALOG_READOUT = ("combat_catalog_p50", "combat_catalog_p90",
                          "combat_min_probability_p10", "combat_top_p_gt_99")
NONCOMBAT_CATALOG_READOUT = ("noncombat_catalog_p50", "noncombat_catalog_p90",
                             "noncombat_min_p_p10", "noncombat_top_p_gt_99")
_TOTALS_COUNT = 8
_EXTRA_TOTALS_COUNT = 5


def _catalog_readout(rows: list[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    """p50/p90 of catalog K, p10 of smallest legal prob, share of top p > 0.99 (NaN if empty)."""
    if not rows:
        return like.new_full((4,), math.nan, dtype=torch.float32)
    values = torch.cat(rows).float()
    if (~torch.isnan(values[:, 0])).sum() == 0:
        return like.new_full((4,), math.nan, dtype=torch.float32)
    k_q = values[:, 0].nanquantile(values.new_tensor((0.5, 0.9)))
    min_p10 = values[:, 1].nanquantile(values.new_tensor((0.1,)))
    top99 = values[:, 2].nanmean()[None]
    return torch.cat((k_q, min_p10, top99)).to(like.dtype)


def _score_quantiles(score_rows: list[torch.Tensor], read_rows: list[torch.Tensor],
                     like: torch.Tensor) -> torch.Tensor:
    """`SCORE_READOUT` in order (NaN where this rank has no such row), on device."""
    columns = ([torch.cat(score_rows).float()[:, index] for index in range(3)]
               if score_rows else [like.new_full((1,), math.nan, dtype=torch.float32)] * 3)
    columns.append(torch.cat(read_rows).float() if read_rows
                   else like.new_full((1,), math.nan, dtype=torch.float32))
    levels = columns[0].new_tensor((0.5, 0.9))
    spread_levels = columns[0].new_tensor((0.5, 0.9, 0.95))
    return torch.cat([*(column.nanquantile(levels) for column in columns[:2]),
                      columns[2].nanquantile(spread_levels),
                      columns[3].nanquantile(levels)]).to(like.dtype)


def prepared_update(
    model: MStd,
    optimizer: torch.optim.Optimizer,
    minibatch: Any,
    *,
    config: LossConfig,
    performance: PerformanceConfig,
    target_kl: float = 0.03,
    gpu_lock: Any = None,
    diagnostics: bool = False,
    collect_policy_rows: bool = False,
    gradient_sync: Any = None,
    shard: tuple[int, int] | None = None,
    control_rows: list[bool] | None = None,
    explore_rows: list[bool] | None = None,
    value_cells: ValueCells | None = None,
    learn_rows: list[bool] | None = None,
    ema_model: MStd | None = None,
) -> dict[str, Any]:
    """One optimizer minibatch, with physical groups as a memory parameter.

    `learn_rows` (`segments.observe_arms` non-empty): per row of this minibatch in tensor
    order (`minibatch_learn_rows`), True for a policy row of a learning cell. Every other
    row's policy weight is 0 (no policy, entropy or barrier gradient, no KL / clip weight)
    and the policy denominator is the count of True rows. None: every policy row learns.

    `value_cells` (diagnostics only, `learning_diagnostics.row_cells` of the dataset):
    on `diagnostics` steps adds `value_by_cell` and, with value-config heads,
    `value_cross_cell` (the outcome head at every cell's config on the same rows, from
    the first-layer activations of this forward: no extra trunk pass).

    `control_rows` (KL stop scope "control", RL5-METHODS K): per row of this
    minibatch in tensor order (`minibatch_control_rows`), True for a control-arm
    policy row. The stop then compares the KL over those rows only with
    `target_kl`; a minibatch without one falls back to the all-rows KL and says so
    (`kl_stop_basis`). None (scope "all", default) is the unchanged rule.

    `explore_rows` (`loss.explore_ratio_floor` > 0, required then): per row in tensor order
    (`minibatch_explore_rows`), True for an exploration-arm policy row, the only rows the
    floor may touch. None with a floor > 0 (no arm identity) is refused, never "all rows".

    `shard=(rank, world)` (data parallel, same update) runs only this rank's
    groups (`data_parallel.shard_groups`) with the minibatch's global
    denominators; `gradient_sync` must then sum the partial results.

    A full group needs one forward/backward. Smaller groups accumulate gradients
    with the same minibatch denominators, then share one clip/KL/Adam decision.
    No encoder graph survives into the next group and no forward is recomputed.
    """
    from contextlib import nullcontext

    from . import learning_diagnostics
    from .performance import prepared_precision

    if performance.compile_loss:
        raise ValueError("prepared_loss_compile_retired_after_G0")
    began = time.perf_counter()
    device = model.ids.weight.device
    if minibatch.tensors["targets"].device != device:
        raise ValueError("stage_complete_prepared_batch_before_GPU_update")
    lock = gpu_lock if gpu_lock is not None else nullcontext()
    optimizer.zero_grad(set_to_none=True)
    original_mode = model.training
    model.eval()
    phases = dict.fromkeys(("forward", "loss", "diagnostics", "backward",
                           "norm_and_decision", "optimizer"), 0.0)
    diagnostic = _PreparedGradientDiagnostics(model) if diagnostics else None
    row_diagnostics: list[torch.Tensor] | None = [] if collect_policy_rows else None
    row_values: list[float] = []
    hook = None  # the cross-cell query's capture (value_cells, diagnostics steps)
    head_hook = None  # the score head's input readout (diagnostics steps, #632)
    try:
        t = minibatch.tensors
        # `loss.arm_policy_update`: "own" needs every row's cell (`with_arm_sampling`); a
        # minibatch carrying cells under "normal" would silently change the rule. Both fail.
        if (config.arm_policy_update == "own") != ("arm_sampling" in t):
            raise ValueError("arm_sampling_must_match_arm_policy_update")
        # The barrier requires decision classes. EMA cooling can also supply
        # them for combat telemetry with the barrier coefficient at zero.
        has_noncombat = "noncombat" in t
        if (config.noncombat_log_barrier_coef and not has_noncombat
                or has_noncombat and not (config.noncombat_log_barrier_coef or config.ema_kl_coef)):
            raise ValueError("noncombat_rows_must_match_noncombat_log_barrier_coef")
        if bool(config.ema_kl_coef) != (ema_model is not None):
            raise ValueError("ema_model_must_match_ema_kl_coef")
        multi = minibatch.policy_rows
        if learn_rows is not None:
            if len(learn_rows) != len(t["targets"]):
                raise ValueError("learn_rows_must_cover_the_minibatch")
            multi = sum(learn_rows)
            t = {**t, "policy_mask": t["policy_mask"] * torch.tensor(
                learn_rows, dtype=torch.float32).to(device)}
        control_count = sum(control_rows) if control_rows is not None else 0
        control_parts: list[torch.Tensor] | None = None
        if control_rows is not None:
            if len(control_rows) != len(t["targets"]):
                raise ValueError("control_rows_must_cover_the_minibatch")
            control_parts = []
            t = {**t, "control_weight": torch.tensor(
                control_rows, dtype=torch.float32).div_(max(control_count, 1)).to(device)}
        if config.explore_ratio_floor:
            if explore_rows is None:
                raise ValueError("explore_ratio_floor_needs_row_arms")
            if len(explore_rows) != len(t["targets"]):
                raise ValueError("explore_rows_must_cover_the_minibatch")
            t = {**t, "explore_mask": torch.tensor(explore_rows, dtype=torch.bool).to(device)}
        totals = t["targets"].new_zeros(_TOTALS_COUNT)
        # Value/HP head sums (learning_diagnostics); never part of the loss or decision.
        value_sums = t["targets"].new_zeros(learning_diagnostics.SIZE)
        # Per cell (`value_cells`, diagnostics steps): the same sums split by cell, then
        # (value-config heads) the cross-cell query; they ride in value_sums' all-reduce.
        if not diagnostics:
            value_cells = None
        cell_count = len(value_cells.names) if value_cells is not None else 0
        queries = (torch.tensor(value_cells.configs, dtype=torch.float32, device=device)
                   if value_cells is not None and value_cells.configs is not None else None)
        cell_sums = t["targets"].new_zeros(cell_count * learning_diagnostics.CELL_SIZE)
        cross_sums = t["targets"].new_zeros(
            cell_count * (1 + len(queries)) if queries is not None else 0)
        captured: list[torch.Tensor] | None = None
        if value_cells is not None:
            t = {**t, "value_cell": torch.tensor(
                [value_cells.rows[row] for group in minibatch.groups for row in group.rows],
                dtype=torch.long).to(device)}
        if queries is not None:
            # Diagnostics steps run eager (no compiled block): the hook sees every bucket's
            # outcome first-layer output (before the config term), in bucket order.
            captured = store = []
            hook = model.rl4_heads.outcome.mlp[0].register_forward_hook(
                lambda module, inputs, output: store.append(output.detach()))
        dynamic_valid = torch.ones((), device=device, dtype=torch.bool)
        score_rows: list[torch.Tensor] = []  # readout: row score mean, max |score| (#632)
        barrier_rows: list[torch.Tensor] = []  # readout: noncombat barrier rows (beta > 0)
        extra_totals = t["targets"].new_zeros(_EXTRA_TOTALS_COUNT)
        catalog_rows: list[torch.Tensor] = []  # readout: policy catalog K, min_p, top_p>0.99
        combat_catalog_rows: list[torch.Tensor] = []  # readout: combat split when noncombat flag present
        noncombat_catalog_rows: list[torch.Tensor] = []  # readout: noncombat split (same batch)
        read_rows: list[torch.Tensor] = []  # diagnostics steps: per row mean |action + read|
        head_inputs: list[torch.Tensor] | None = None
        if diagnostics:
            # Diagnostics steps run eager: the score head's input of every bucket, in bucket
            # order, as |action + read| per catalog entry ([bucket rows, catalog]).
            head_inputs = head_store = []
            head_hook = model.head.register_forward_pre_hook(
                lambda module, inputs: head_store.append(
                    inputs[0].detach()[..., :inputs[0].shape[-1] // 2].float().norm(dim=-1)))
        offset = 0
        rows_forward = performance.prepared_forward == "rows-v2"
        # Per-head diagnostics take retain_graph gradients, which a compiled backward
        # (donated buffers) refuses; those occasional steps run the same block eager.
        compile_rows = performance.prepared_compile and diagnostic is None
        # EMA forward runs under no_grad (never takes backward), so it can stay compiled
        # even on diagnostic steps and omits the backward-only "embed" kernel lever.
        ema_kernels = "+".join(
            lever for lever in performance.prepared_kernels.split("+")
            if lever and lever != "embed")
        rows_path: str | None = None
        local_groups: tuple[int, ...] | None = None
        if shard is not None:
            from .data_parallel import shard_groups

            if gradient_sync is None:
                raise ValueError("data_parallel_shard_requires_gradient_sync")
            local_groups = shard_groups([len(g.rows) for g in minibatch.groups], *shard)
        executed: list[Any] = []
        with lock, prepared_precision(model, performance,
                                      extra_models=(ema_model,) if ema_model is not None else ()):
            if rows_forward:
                from stpd.p1.rows_forward import varlen_supported

                # "packed" = every attention on flash varlen (C-SCALE step 2); the
                # pre-step-2 "varlen" (scene encoder only) no longer exists, so a
                # report never mixes the two paths under one name.
                rows_path = "packed" if varlen_supported(device) else "masked"
            for group_index, group in enumerate(minibatch.groups):
                if local_groups is not None and group_index not in local_groups:
                    # Another rank's rows of this minibatch; that rank checks its
                    # layout and may have staged only `data_parallel.RemoteGroup`.
                    offset += len(group.rows)
                    continue
                if (getattr(group, "layout", None) is not None) != rows_forward:
                    raise BoundaryError("rl_performance",
                                        "prepared_layout_does_not_match_selected_forward")
                executed.append(group)
                phase = time.perf_counter()
                # `segments.value_config_input`: the heads read the rows' sampling config
                # (`with_value_config`); heads without the input never see it.
                value_input = ({"value_config": t["value_config"][offset:offset + len(group.rows)]}
                               if "value_config" in t else {})
                # Forward KL-to-EMA: run no_grad EMA forward on policy groups only,
                # BEFORE theta's autograd graph so EMA activations are freed prior to
                # theta forward (no VRAM overlap). Value-only groups have policy_mask == 0.
                ema_logp_group: torch.Tensor | None = None
                if ema_model is not None and group.policy:
                    with torch.no_grad():
                        ema_scores, _, _ = (
                            ema_model.forward_prepared_rl4(
                                group, compile_rows=performance.prepared_compile,
                                kernels=ema_kernels, **value_input)
                            if rows_forward else ema_model.forward_prepared_rl4(group, **value_input))
                        ema_scores = F.pad(
                            ema_scores, (0, t["old_probabilities"].shape[1] - ema_scores.shape[1]),
                            value=-torch.inf)
                        g_valid = t["catalog_valid"][offset:offset + len(group.rows)]
                        g_has = g_valid.any(-1, keepdim=True)
                        ema_safe = torch.where(
                            g_has, ema_scores.float().masked_fill(~g_valid, -torch.inf),
                            torch.zeros_like(ema_scores, dtype=torch.float32))
                        ema_logp_group = ema_safe.log_softmax(-1)
                        del ema_scores, ema_safe
                scores, logits, hp = (
                    model.forward_prepared_rl4(group, compile_rows=compile_rows,
                                               kernels=performance.prepared_kernels,
                                               **value_input)
                    if rows_forward else model.forward_prepared_rl4(group, **value_input))
                scores = F.pad(scores, (0, t["old_probabilities"].shape[1] - scores.shape[1]),
                               value=-torch.inf if group.policy else 0)
                phases["forward"] += time.perf_counter() - phase
                rows = len(group.rows)
                group_tensors = {key: value[offset:offset + rows]
                                 for key, value in t.items() if not key.endswith("_indices")}
                offset += rows
                phase = time.perf_counter()
                group_extra: list[torch.Tensor] = []
                loss, partial, components, valid = batched_segment_loss(
                    scores, logits, hp, group_tensors, clip=config.clip,
                    clip_high=config.clip_high,
                    entropy_coef=config.entropy_coef,
                    entropy_normalization=config.entropy_normalization,
                    value_coef=config.value_coef,
                    policy_coef=config.policy_coef,
                    terminal_coef=config.terminal_coef, hp_coef=config.hp_coef,
                    multi=multi, td_rows=minibatch.td_rows,
                    terminal_rows=minibatch.terminal_rows, hp_rows=minibatch.hp_rows,
                    row_diagnostics=row_diagnostics, control_kl=control_parts,
                    explore_ratio_floor=config.explore_ratio_floor,
                    logit_mean_penalty_coef=config.logit_mean_penalty_coef,
                    score_rows=score_rows,
                    noncombat_log_barrier_coef=config.noncombat_log_barrier_coef,
                    barrier_rows=barrier_rows,
                    ema_kl_coef=config.ema_kl_coef if group.policy else 0.0,
                    ema_logp=ema_logp_group,
                    extra_totals=group_extra,
                    catalog_rows=catalog_rows,
                    combat_catalog_rows=combat_catalog_rows,
                    noncombat_catalog_rows=noncombat_catalog_rows,
                    observed_rows=learn_rows is not None)
                totals = totals + partial.detach()
                extra_totals = extra_totals + group_extra[0]
                del ema_logp_group, group_extra
                dynamic_valid = dynamic_valid & valid
                if head_inputs:
                    read_norms = torch.cat(head_inputs)
                    head_inputs.clear()
                    if rows_forward:  # buckets back to group row order, as forward_rows
                        read_norms = read_norms.index_select(
                            0, group.layout.scene_inverse.to(device))
                    read_norms = read_norms[:rows]
                    catalog = group_tensors["catalog_valid"][:, :read_norms.shape[1]]
                    per_row = (read_norms * catalog).sum(-1) / catalog.sum(-1).clamp_min(1)
                    read_rows.append(per_row.masked_fill(
                        ~(group_tensors["policy_mask"] > 0), math.nan))
                value_sums = value_sums + learning_diagnostics.value_statistics(
                    logits.detach(), hp.detach(), group_tensors)
                if value_cells is not None:
                    cell_sums = cell_sums + learning_diagnostics.value_statistics_by_cell(
                        logits.detach(), hp.detach(), group_tensors,
                        group_tensors["value_cell"], cell_count)
                if captured is not None and queries is not None:
                    hidden = torch.cat(captured)
                    captured.clear()
                    if rows_forward:  # buckets back to group row order, as forward_rows
                        hidden = hidden.index_select(0, group.layout.scene_inverse.to(device))
                    cross_sums = cross_sums + learning_diagnostics.cross_cell_sums(
                        model.rl4_heads, hidden[:rows], group_tensors["outcome_valid"],
                        group_tensors["value_cell"], queries, cell_count)
                phases["loss"] += time.perf_counter() - phase
                if diagnostic is not None:
                    phase = time.perf_counter()
                    diagnostic.add(components, (multi, minibatch.td_rows,
                                               minibatch.terminal_rows, minibatch.hp_rows))
                    phases["diagnostics"] += time.perf_counter() - phase
                phase = time.perf_counter()
                loss.backward()
                phases["backward"] += time.perf_counter() - phase
                # Metric-only branches are not traversed by loss.backward().
                # Drop their small graphs before the next encoder allocation.
                del loss, partial, components, valid, scores, logits, hp
            phase = time.perf_counter()
            # Control-row KL (scope "control"): the sum over this rank's groups (none
            # on a rank without groups), in the same all-reduce and unit as totals[3].
            scope = None
            if control_parts is not None:
                scope = (torch.stack(control_parts).sum()[None] if control_parts
                         else totals.new_zeros(1))
            if gradient_sync is not None:
                # Data parallel (C-SCALE): every rank holds the same theta/Adam and
                # one minibatch; after this all ranks share the mean gradient and
                # totals, so clip, KL stop and Adam make one identical decision.
                # The value sums ride in the same all-reduce as the totals.
                cells = torch.cat((cell_sums, cross_sums))
                parts_to_sync = [totals, value_sums, cells]
                if config.ema_kl_coef:
                    parts_to_sync.append(extra_totals[4:5])
                if scope is not None:
                    parts_to_sync.append(scope)
                joined, dynamic_valid = gradient_sync(
                    model, torch.cat(parts_to_sync), dynamic_valid)
                totals, value_sums = (joined[:_TOTALS_COUNT],
                                      joined[_TOTALS_COUNT:_TOTALS_COUNT + learning_diagnostics.SIZE])
                end = _TOTALS_COUNT + learning_diagnostics.SIZE + cells.numel()
                cell_sums = joined[_TOTALS_COUNT + learning_diagnostics.SIZE:end - cross_sums.numel()]
                cross_sums = joined[end - cross_sums.numel():end]
                cursor = end
                if config.ema_kl_coef:
                    extra_totals = torch.cat((extra_totals[:4], joined[cursor:cursor + 1]))
                    cursor += 1
                if scope is not None:
                    scope = joined[cursor:]
                phases["gradient_sync"] = time.perf_counter() - phase
                phase = time.perf_counter()
            diagnostic_values = diagnostic.result(totals) if diagnostic is not None else None
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            valid = (dynamic_valid & torch.isfinite(norm)
                     & torch.isfinite(totals[[0, 1, 2, 3, 4, 6, 7]]).all()
                     & (torch.isfinite(extra_totals[4]) if config.ema_kl_coef
                        else torch.ones((), device=device, dtype=torch.bool)))
            decision = torch.cat((totals.detach().float(), norm.detach().float()[None],
                                  valid.float()[None]))
            if diagnostic_values is not None:
                decision = torch.cat((decision, diagnostic_values))
            extra_at = decision.numel()
            decision = torch.cat((decision, extra_totals.detach().float()))
            # Readout (#632): p50/p90 of this rank's policy rows' score mean and max |score|
            # (NaN without one); in the one pre-step transfer, before the parts read from
            # the end.
            score_at = decision.numel()
            decision = torch.cat((decision, _score_quantiles(score_rows, read_rows,
                                                             decision)))
            catalog_at = decision.numel()
            decision = torch.cat((decision, _catalog_readout(catalog_rows, decision)))
            combat_catalog_at = decision.numel()
            has_combat_catalog = "noncombat" in t
            noncombat_catalog_at = combat_catalog_at
            if has_combat_catalog:
                decision = torch.cat((decision, _catalog_readout(combat_catalog_rows, decision)))
                noncombat_catalog_at = decision.numel()
                decision = torch.cat((decision, _catalog_readout(noncombat_catalog_rows, decision)))
            barrier_at = decision.numel()
            if config.noncombat_log_barrier_coef:  # readout, rank-local like the scores
                decision = torch.cat((decision, _barrier_readout(barrier_rows, decision)))
            cell_size = cell_sums.numel() + cross_sums.numel()
            decision = torch.cat((decision, cell_sums.detach().float(),
                                  cross_sums.detach().float(), value_sums.detach().float()))
            if scope is not None:
                decision = torch.cat((decision, scope.detach().float()))  # last fixed part
            decision_size = decision.numel()
            values_end = decision_size - (scope is not None)
            if row_diagnostics:
                decision = torch.cat((decision, torch.cat(row_diagnostics).flatten()))
            measured = decision.cpu().tolist()  # one pre-step device synchronization
            row_values, measured = measured[decision_size:], measured[:decision_size]
            phases["norm_and_decision"] += time.perf_counter() - phase
            phase = time.perf_counter()
            if not measured[_TOTALS_COUNT + 1]:
                optimizer.zero_grad(set_to_none=True)
                raise ValueError("non_finite_prepared_outputs_loss_or_gradient")
            basis = None
            if control_rows is None:
                stopped = measured[3] > target_kl
            elif control_count:
                basis = "control"
                stopped = measured[decision_size - 1] > target_kl
            else:
                # No control-arm policy row in this minibatch: the all-rows rule,
                # counted per attempt (`kl_stop_basis`), never a silent pass.
                basis = "all_rows_no_control"
                stopped = measured[3] > target_kl
            if stopped:
                optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.step()
            phases["optimizer"] += time.perf_counter() - phase
        extra_measured = measured[extra_at:extra_at + _EXTRA_TOTALS_COUNT]
        result = {
            "stepped": not stopped,
            "kl_stopped": stopped,
            "rows": minibatch.td_rows,
            "multi_rows": minibatch.policy_rows,
            **dict(
                zip(
                    (
                        "td_loss",
                        "policy_loss",
                        "entropy",
                        "approx_kl_mu_theta",
                        "clip_fraction",
                        "acting_kl_theta_mu",
                        "terminal_loss",
                        "hp_loss",
                    ),
                    measured[:_TOTALS_COUNT],
                    strict=True,
                )
            ),
            "entropy_nats": extra_measured[0],
            "entropy_normalized": extra_measured[1],
            "clip_low_fraction": extra_measured[2],
            "clip_high_fraction": extra_measured[3],
            **({"ema_kl": extra_measured[4]} if config.ema_kl_coef else {}),
            "acting_kl_infinite": not math.isfinite(measured[5]),
            "gradient_norm": measured[_TOTALS_COUNT],
            "terminal_rows": minibatch.terminal_rows,
            "hp_rows": minibatch.hp_rows,
            "value_statistics": learning_diagnostics.statistics_fields(
                measured[values_end - learning_diagnostics.SIZE:values_end]),
            "value_calibration": learning_diagnostics.calibration_fields(
                measured[values_end - learning_diagnostics.SIZE:values_end]),
            "seconds": time.perf_counter() - began,
            "host_timing": {
                **phases,
            },
        }
        result.update(learning_diagnostics.headline(result["value_statistics"]))
        result.update({name: value if math.isfinite(value) else None for name, value in zip(
            SCORE_READOUT, measured[score_at:score_at + len(SCORE_READOUT)], strict=True)})
        result.update({name: value if math.isfinite(value) else None for name, value in zip(
            CATALOG_READOUT, measured[catalog_at:catalog_at + len(CATALOG_READOUT)], strict=True)})
        if has_combat_catalog:
            result.update({name: value if math.isfinite(value) else None for name, value in zip(
                COMBAT_CATALOG_READOUT,
                measured[combat_catalog_at:combat_catalog_at + len(COMBAT_CATALOG_READOUT)],
                strict=True)})
            noncombat_measured = measured[
                noncombat_catalog_at:noncombat_catalog_at + len(NONCOMBAT_CATALOG_READOUT)]
            result.update({name: value if math.isfinite(value) else None for name, value in zip(
                NONCOMBAT_CATALOG_READOUT, noncombat_measured, strict=True)})
        if config.noncombat_log_barrier_coef:
            barrier = measured[barrier_at:barrier_at + len(BARRIER_READOUT)]
            result.update({name: value if math.isfinite(value) else None
                           for name, value in zip(BARRIER_READOUT, barrier, strict=True)})
            result["noncombat_barrier_rows"] = round(barrier[1])
        if learn_rows is not None:
            result["policy_learning_rows"] = multi
            result["policy_observed_rows"] = minibatch.policy_rows - multi
        if value_cells is not None:
            start = values_end - learning_diagnostics.SIZE - cell_size
            split = start + cell_count * learning_diagnostics.CELL_SIZE
            result["value_by_cell"] = learning_diagnostics.cell_fields(
                measured[start:split], value_cells.names)
            if queries is not None:
                result["value_cross_cell"] = learning_diagnostics.cross_cell_fields(
                    measured[split:start + cell_size], value_cells)
        if basis is not None:
            result.update(kl_stop_basis=basis, kl_control_rows=control_count,
                          approx_kl_control=measured[decision_size - 1]
                          if control_count else None)
        if shard is not None:
            result["data_parallel"] = {
                "rank": shard[0], "world": shard[1], "groups": len(executed),
                "rows": sum(len(group.rows) for group in executed),
                "minibatch_groups": len(minibatch.groups)}
        if rows_path is not None:
            # Which attention path ran (device-chosen, not a fallback) and the
            # process's dynamo counters: a cache-limit fall back to eager shows here.
            result["rows_forward"] = {"path": rows_path, "compiled": compile_rows,
                                      **({"kernels": performance.prepared_kernels}
                                         if performance.prepared_kernels else {})}
            if performance.prepared_compile:
                from stpd.p1.rows_forward import compile_counters

                result["rows_forward"].update(compile_counters())
        if result["acting_kl_infinite"]:
            result["acting_kl_theta_mu"] = None
        if collect_policy_rows:
            # Logical row indices pair these transient pre-update observations
            # with generation time/actual mu. The learner persists summaries only.
            logical_rows = [row for group in executed for row in group.rows]
            # c > 0 (`explore_ratio_floor`): two more columns, the row's advantage and
            # whether its ratio was below c (learning_diagnostics.explore_floor_by_arm).
            width = 8 if config.explore_ratio_floor else 6
            result["_policy_rows"] = [
                {"row": row, "kl_mu_theta": value[0] if math.isfinite(value[0]) else None,
                 "ratio": value[1] if math.isfinite(value[1]) else None,
                 "outside_clip": bool(value[2]), "ppo_objective_clipped": bool(value[3]),
                 "ratio_above_one": bool(value[4]),
                 **({"advantage": value[6], "explore_floored": bool(value[7])}
                    if width == 8 else {})}
                for row, value in zip(logical_rows, (row_values[i:i + width]
                    for i in range(0, len(row_values), width)), strict=True) if value[5] > 0
            ]
        if diagnostic_values is not None:
            diag_at = _TOTALS_COUNT + 2
            norms = dict(zip(("policy", "td", "terminal", "hp"),
                             measured[diag_at:diag_at + 4], strict=True))
            aux_norm, dot = measured[diag_at + 4:diag_at + 6]
            policy_norm = norms["policy"]
            result["trunk_gradients"] = {
                "weighted_head_norms": norms,
                "auxiliary_norm": aux_norm,
                "policy_norm": policy_norm,
                "auxiliary_norm_share": aux_norm / (aux_norm + policy_norm)
                if aux_norm + policy_norm
                else 0,
                "auxiliary_policy_cosine": dot / (aux_norm * policy_norm)
                if aux_norm * policy_norm
                else None,
            }
        return result
    finally:
        if hook is not None:
            hook.remove()
        if head_hook is not None:
            head_hook.remove()
        model.train(original_mode)



class _PreparedGradientDiagnostics:
    """Accumulate occasional per-head trunk gradients across physical groups."""

    def __init__(self, model: MStd) -> None:
        self.trunk = [p for name, p in model.named_parameters()
                      if p.requires_grad and not name.startswith("rl4_heads.")]
        self.parts: list[list[torch.Tensor | None]] = [[None] * len(self.trunk) for _ in range(4)]
        self.reachable: set[int] = set()

    def add(self, components: tuple[torch.Tensor, ...], counts: tuple[int, ...]) -> None:
        for index, count in enumerate(counts):
            if not count:
                continue
            gradients = torch.autograd.grad(components[index], self.trunk,
                                             retain_graph=True, allow_unused=True)
            for position, gradient in enumerate(gradients):
                if gradient is None:
                    continue
                if index:
                    self.reachable.add(position)
                current = self.parts[index][position]
                if current is None:
                    self.parts[index][position] = gradient.detach().clone()
                else:
                    current.add_(gradient.detach())

    def result(self, reference: torch.Tensor) -> torch.Tensor:
        shared = sorted(self.reachable)
        if not shared:
            return reference.new_zeros(6)
        parts: list[list[torch.Tensor]] = []
        for source in self.parts:
            row = []
            for i in shared:
                gradient = source[i]
                row.append(gradient if gradient is not None else torch.zeros_like(self.trunk[i]))
            parts.append(row)
        norms = [torch.stack([g.square().sum() for g in part]).sum().sqrt() for part in parts]
        auxiliary = [sum((part[i] for part in parts[1:]), torch.zeros_like(parts[0][i]))
                     for i in range(len(shared))]
        aux_norm = torch.stack([g.square().sum() for g in auxiliary]).sum().sqrt()
        dot = sum(((g * parts[0][i]).sum() for i, g in enumerate(auxiliary)),
                  reference.new_zeros(()))
        return torch.stack((*norms, aux_norm, dot)).detach().float()

@dataclass(frozen=True)
class RlSample:
    frame: ModelFrame
    action: int
    behavior_probability: float
    old_probability: float
    advantage: float
    model_version: int
    key: str
    value_target: float | None = None
    action_kind: str = "unknown"
    acting_kl: float | None = None
    value_scale: float = 1.0
    behavior_probabilities: list[float] | None = None


def _scores(model: MStd, frames: list[ModelFrame]) -> torch.Tensor:
    scores = model.forward_batch(frames)
    return torch.nn.utils.rnn.pad_sequence(scores, batch_first=True, padding_value=-torch.inf)


def _reference(reference: MStd, batch: list[RlSample],
               cache: dict[str, torch.Tensor] | None, width: int,
               device: torch.device, *, resident: bool = False,
               defer_sync: bool = False) -> torch.Tensor:
    missing = [s for s in batch if cache is None or s.key not in cache]
    computed: dict[str, torch.Tensor] = {}
    if missing:
        with torch.no_grad():
            scores = reference.forward_batch([s.frame for s in missing],
                                             check_finite=not defer_sync)
        for sample, value in zip(missing, scores, strict=True):
            row = F.log_softmax(value.detach().float(), dim=-1)
            computed[sample.key] = row if resident else row.cpu()
        if cache is not None:
            cache.update(computed)
    rows = [(computed if cache is None else cache)[s.key] for s in batch]
    target = device if resident else torch.device("cpu")
    padded = torch.full((len(batch), width), -torch.inf, device=target)
    for index, row in enumerate(rows):
        padded[index, :row.shape[0]] = row.to(target)
    return padded.to(device)


def _policy_objective(packed: torch.Tensor, reference_log: torch.Tensor,
                      batch: list[RlSample], config: LossConfig, sample_count: int
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                               torch.Tensor, torch.Tensor]:
    """One learning objective shared by execution plans; retain legacy operation order."""
    device = packed.device
    log_probabilities = F.log_softmax(packed, dim=-1)
    actions = torch.tensor([s.action for s in batch], device=device)
    chosen = log_probabilities.gather(1, actions[:, None]).squeeze(1)
    old = torch.tensor([math.log(s.old_probability) for s in batch],
                       device=device, dtype=chosen.dtype)
    weight = torch.tensor([min(s.old_probability / s.behavior_probability, config.rho_max)
                           for s in batch], device=device, dtype=chosen.dtype)
    advantage = torch.tensor([s.advantage for s in batch], device=device, dtype=chosen.dtype)
    ratio = torch.exp(chosen - old)
    clipped = torch.clamp(ratio, 1 - config.clip, 1 + config.clip)
    policy = -weight * torch.minimum(ratio * advantage, clipped * advantage)
    probabilities = log_probabilities.exp()
    # Padded positions have probability 0; zero them before subtracting so
    # neither the value nor its gradient ever sees (-inf) - (-inf).
    valid = torch.isfinite(log_probabilities) & torch.isfinite(reference_log)
    difference = (log_probabilities.masked_fill(~valid, 0)
                  - reference_log.masked_fill(~valid, 0))
    kl = (probabilities * difference).sum(-1)
    objective = (policy.sum() + config.kl_coef * kl.sum()) / sample_count
    entropy = -(probabilities.detach()
                * log_probabilities.detach().masked_fill(~valid, 0)).sum(-1)
    choices = valid.sum(-1)
    normalized = torch.where(choices > 1, entropy / choices.clamp(min=2).float().log(), 0)
    return objective, policy, kl, ratio, entropy, normalized


def rl_update(model: MStd, reference: MStd, optimizer: torch.optim.Optimizer,
              samples: list[RlSample], anchor: list[tuple[Frame, int]], learning_rate: float,
              config: LossConfig, reference_cache: dict[str, torch.Tensor] | None = None,
              *, performance: PerformanceConfig | None = None,
              frame_cache: dict[object, TensorFrame] | None = None
              ) -> dict[str, Any]:
    """``reference_cache`` keeps each sample's start-model log-probabilities across reuses."""
    if config.explore_ratio_floor:  # implemented by prepared_update only, never ignored
        raise BoundaryError("rl_loss", "explore_ratio_floor_needs_prepared_update")
    if config.arm_policy_update != "normal":  # the same: prepared_update only
        raise BoundaryError("rl_loss", "arm_policy_update_needs_prepared_update")
    if config.logit_mean_penalty_coef:  # the same: prepared_update only
        raise BoundaryError("rl_loss", "logit_mean_penalty_needs_prepared_update")
    if config.noncombat_log_barrier_coef:  # the same: prepared_update only
        raise BoundaryError("rl_loss", "noncombat_log_barrier_needs_prepared_update")
    if config.entropy_normalization != "nats":
        raise BoundaryError("rl_loss", "entropy_normalization_needs_prepared_update")
    if config.clip_high:
        raise BoundaryError("rl_loss", "clip_high_needs_prepared_update")
    if config.ema_kl_coef:
        raise BoundaryError("rl_loss", "ema_kl_coef_needs_prepared_update")
    if config.mode == "ppo":
        if performance is not None:
            from .performance import prepare_models

            with prepare_models(model, reference, performance):
                return _ppo_update(model, reference, optimizer, samples, learning_rate,
                                   config, reference_cache, performance, frame_cache)
        return _ppo_update(model, reference, optimizer, samples, learning_rate,
                           config, reference_cache)
    if performance is not None:
        from .performance import prepare_models

        with prepare_models(model, reference, performance):
            return _execution_update(model, reference, optimizer, samples, anchor, learning_rate,
                                     config, reference_cache, performance, frame_cache)
    if not samples:
        raise BoundaryError("rl_loss", "empty_rl_batch")
    began = time.perf_counter()
    device = model.ids.weight.device
    for parameters in optimizer.param_groups:
        parameters["lr"] = learning_rate
    optimizer.zero_grad(set_to_none=True)
    model.train()
    totals = {"policy": 0.0, "kl": 0.0, "anchor": 0.0, "ratio": 0.0, "clipped": 0,
              "entropy": 0.0, "normalized_entropy": 0.0}
    phases = {"forward": 0.0, "reference": 0.0, "backward": 0.0,
              "anchor": 0.0, "optimizer": 0.0}
    frames = [s.frame for s in samples]
    for group in microbatches(frames, list(range(len(frames))), model):
        batch = [samples[i] for i in group]
        phase_began = time.perf_counter()
        packed = _scores(model, [s.frame for s in batch])
        phases["forward"] += time.perf_counter() - phase_began
        phase_began = time.perf_counter()
        reference_log = _reference(reference, batch, reference_cache, packed.shape[1], device)
        objective, policy, kl, ratio, entropy, normalized = _policy_objective(
            packed, reference_log, batch, config, len(samples))
        phases["reference"] += time.perf_counter() - phase_began
        phase_began = time.perf_counter()
        objective.backward()
        phases["backward"] += time.perf_counter() - phase_began
        totals["policy"] += float(policy.detach().sum())
        totals["kl"] += float(kl.detach().sum())
        totals["ratio"] += float(ratio.detach().sum())
        totals["entropy"] += float(entropy.detach().sum())
        totals["normalized_entropy"] += float(normalized.detach().sum())
        totals["clipped"] += int(((ratio.detach() - 1).abs() > config.clip).sum())
    phase_began = time.perf_counter()
    if anchor and config.anchor_coef > 0:
        anchor_frames = [frame for frame, _ in anchor]
        for group in microbatches(anchor_frames, list(range(len(anchor))), model):
            packed = _scores(model, [anchor_frames[i] for i in group])
            labels = torch.tensor([anchor[i][1] for i in group], device=device)
            loss = F.cross_entropy(packed, labels, reduction="sum")
            (config.anchor_coef * loss / len(anchor)).backward()
            totals["anchor"] += float(loss.detach())
    phases["anchor"] += time.perf_counter() - phase_began
    phase_began = time.perf_counter()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
    if not gradients or not math.isfinite(norm) or not all(
            math.isfinite(totals[k]) for k in ("policy", "kl", "anchor")):
        raise BoundaryError("rl_loss", "non_finite_update")
    optimizer.step()
    phases["optimizer"] += time.perf_counter() - phase_began
    count = len(samples)
    return {"phase_seconds": phases,
            "timing_semantics": "host elapsed including encountered device waits",
            "policy_entropy": totals["entropy"] / count,
            "policy_normalized_entropy": totals["normalized_entropy"] / count,
            "policy_loss": totals["policy"] / count, "kl": totals["kl"] / count,
            "anchor_loss": totals["anchor"] / len(anchor) if anchor else None,
            "mean_ratio": totals["ratio"] / count, "clipped_fraction": totals["clipped"] / count,
            "gradient_norm": norm, "rl_samples": count, "anchor_samples": len(anchor),
            "update_seconds": time.perf_counter() - began}


def _execution_update(model: MStd, reference: MStd, optimizer: torch.optim.Optimizer,
                      samples: list[RlSample], anchor: list[tuple[Frame, int]],
                      learning_rate: float, config: LossConfig,
                      reference_cache: dict[str, torch.Tensor] | None,
                      performance: PerformanceConfig,
                      frame_cache: dict[object, TensorFrame] | None) -> dict[str, Any]:
    """Same optimizer membership/objective; opt-in execution may change dropout order.

    All losses use FP32 under autocast. Delayed checks still reject invalid
    scores, reference distributions, losses or gradients before optimizer.step.
    """
    from stpd.p1.tensor_input import TensorFrame, compile_frame

    from .performance import cache_on_device

    if not samples:
        raise BoundaryError("rl_loss", "empty_rl_batch")
    began = time.perf_counter()
    device = model.ids.weight.device
    cache = frame_cache if frame_cache is not None else {}

    def frame(value: ModelFrame, key: object) -> Any:
        if not performance.tensor_cache:
            return value
        if key not in cache:
            cache[key] = value if isinstance(value, TensorFrame) else compile_frame(value, model)
        if performance.device_cache and cache[key].tensors["actions"].device != device:
            cache[key] = cache_on_device(cache[key], device)
        return cache[key]

    frames = [frame(s.frame, ("rl", s.key)) for s in samples]
    anchor_frames = [frame(f, ("anchor", id(f))) for f, _ in anchor]

    def groups(values: list[Any]) -> Any:
        indices = list(range(len(values)))
        if performance.bucket:
            indices.sort(key=lambda i: (values[i].entity_count if hasattr(
                values[i], "entity_count") else len(values[i].entities)))
        return microbatches(values, indices, model)

    valid_scores = torch.ones((), device=device, dtype=torch.bool)

    def scores(member: MStd, values: list[Any]) -> list[torch.Tensor]:
        nonlocal valid_scores
        output = member.forward_batch(values, check_finite=not performance.defer_sync)
        if performance.defer_sync:
            valid_scores = valid_scores & torch.isfinite(torch.cat(output)).all()
        return [row.float() for row in output]

    for parameters in optimizer.param_groups:
        parameters["lr"] = learning_rate
    optimizer.zero_grad(set_to_none=True)
    model.train()
    metric_rows = []
    phases = {"forward": 0.0, "reference": 0.0, "backward": 0.0,
              "anchor": 0.0, "optimizer": 0.0}
    zero = torch.zeros((), device=device)
    for group in groups(frames):
        batch = [samples[i] for i in group]
        phase_began = time.perf_counter()
        output = scores(model, [frames[i] for i in group])
        phases["forward"] += time.perf_counter() - phase_began
        phase_began = time.perf_counter()
        packed = torch.nn.utils.rnn.pad_sequence(output, batch_first=True,
                                                 padding_value=-torch.inf)
        missing = [i for i in group if reference_cache is None
                   or samples[i].key not in reference_cache]
        computed: dict[str, torch.Tensor] = {}
        if missing:
            with torch.no_grad():
                reference_rows = scores(reference, [frames[i] for i in missing])
                # Optional resident reference cache avoids draining the GPU
                # queue for each new reference microbatch. Rows remain FP32.
                logs = torch.nn.utils.rnn.pad_sequence(
                    [F.log_softmax(row, -1) for row in reference_rows],
                    batch_first=True, padding_value=-torch.inf)
                if not performance.reference_device_cache:
                    logs = logs.cpu()
            computed = {samples[i].key: logs[row, :len(frames[i].choices)]
                        for row, i in enumerate(missing)}
            if reference_cache is not None:
                reference_cache.update(computed)
        rows = [(computed if reference_cache is None else reference_cache)[s.key]
                for s in batch]
        reference_log = torch.nn.utils.rnn.pad_sequence(
            rows, batch_first=True, padding_value=-torch.inf).to(device)
        # Inspect only actual catalog entries: padding is intentionally -inf.
        # A corrupt/non-finite cached reference must not disappear in KL masking.
        valid_scores = valid_scores & (torch.isfinite(reference_log).sum()
                                       == sum(row.numel() for row in rows))
        # The current batch can have a wider action catalog than missing rows.
        if reference_log.shape[1] < packed.shape[1]:
            reference_log = F.pad(reference_log, (0, packed.shape[1] - reference_log.shape[1]),
                                  value=-torch.inf)
        objective, policy, kl, ratio, entropy, normalized = _policy_objective(
            packed, reference_log, batch, config, len(samples))
        phases["reference"] += time.perf_counter() - phase_began
        phase_began = time.perf_counter()
        objective.backward()
        phases["backward"] += time.perf_counter() - phase_began
        metric_rows.append(torch.stack((policy.detach().sum(), kl.detach().sum(), zero,
                                        ratio.detach().sum(),
                                        ((ratio.detach() - 1).abs() > config.clip).sum(),
                                        entropy.detach().sum(), normalized.detach().sum())))
    phase_began = time.perf_counter()
    if anchor and config.anchor_coef > 0:
        for group in groups(anchor_frames):
            packed = torch.nn.utils.rnn.pad_sequence(
                scores(model, [anchor_frames[i] for i in group]), batch_first=True,
                padding_value=-torch.inf)
            labels = torch.tensor([anchor[i][1] for i in group], device=device)
            loss = F.cross_entropy(packed, labels, reduction="sum")
            (config.anchor_coef * loss / len(anchor)).backward()
            metric_rows.append(torch.stack((zero, zero, loss.detach(), zero, zero, zero, zero)))
    phases["anchor"] += time.perf_counter() - phase_began
    phase_began = time.perf_counter()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    # Transfer once, then retain the original microbatch-order host accumulation
    # rather than replacing Python double accumulation with a device FP32 sum.
    status = torch.cat((torch.stack(metric_rows).flatten(), norm.detach().reshape(1),
                        valid_scores.float().reshape(1))).cpu().tolist()
    totals = [sum(status[offset:-2:7]) for offset in range(7)]
    (policy_total, kl_total, anchor_total, ratio_total, clipped_total,
     entropy_total, norm_entropy) = totals
    norm_value, valid_value = status[-2:]
    if (not gradients or not valid_value or not all(math.isfinite(value) for value in (
            policy_total, kl_total, anchor_total, norm_value))):
        raise BoundaryError("rl_loss", "non_finite_update")
    optimizer.step()
    count = len(samples)
    phases["optimizer"] += time.perf_counter() - phase_began
    return {"phase_seconds": phases,
            "timing_semantics": "host elapsed including encountered device waits",
            "policy_entropy": entropy_total / count,
            "policy_normalized_entropy": norm_entropy / count,
            "policy_loss": policy_total / count, "kl": kl_total / count,
            "anchor_loss": anchor_total / len(anchor) if anchor else None,
            "mean_ratio": ratio_total / count, "clipped_fraction": clipped_total / count,
            "gradient_norm": norm_value, "rl_samples": count, "anchor_samples": len(anchor),
            "update_seconds": time.perf_counter() - began}


def _ppo_update(
    model: MStd,
    reference: MStd,
    optimizer: torch.optim.Optimizer,
    samples: list[RlSample],
    learning_rate: float,
    config: LossConfig,
    reference_cache: dict[str, torch.Tensor] | None,
    performance: PerformanceConfig | None = None,
    frame_cache: dict[object, TensorFrame] | None = None,
) -> dict[str, Any]:
    """Clipped PPO + unweighted value MSE - entropy, one shared encoder forward.

    eval() disables dropout/id masking, exactly as the actor; it does not disable
    autograd. Truncated future trace correction is already in detached targets.
    There is no additional exploration importance factor in the PPO loss.
    """
    if not samples or not model.value_heads or config.value_coef <= 0:
        raise BoundaryError("rl_loss", "PPO_requires_samples_and_value_head")
    if any(s.value_target is None or not math.isfinite(s.value_target)
           or not math.isfinite(s.value_scale) or s.value_scale <= 0 for s in samples):
        raise BoundaryError("rl_loss", "PPO_requires_finite_value_targets")
    began = time.perf_counter()
    for group in optimizer.param_groups:
        group["lr"] = group.get("fixed_lr", learning_rate)
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    device = model.ids.weight.device
    if performance is not None and performance.tensor_cache:
        from stpd.p1.tensor_input import TensorFrame, compile_frame

        from .performance import cache_on_device

        cache = frame_cache if frame_cache is not None else {}
        prepared = []
        for sample in samples:
            key = ("rl", sample.key)
            if key not in cache:
                cache[key] = (sample.frame if isinstance(sample.frame, TensorFrame)
                              else compile_frame(sample.frame, model))
            if performance.device_cache and cache[key].tensors["actions"].device != device:
                cache[key] = cache_on_device(cache[key], device)
            prepared.append(replace(sample, frame=cache[key]))
        samples = prepared
    frames = [s.frame for s in samples]
    deferred = bool(performance and performance.defer_sync)
    valid_update = torch.ones((), device=device, dtype=torch.bool)
    sizes = []
    phases = {name: 0.0 for name in ("forward", "reference", "backward", "optimizer")}
    rows: list[tuple[RlSample, float, float, float, float, float]] = []
    policy_total = value_total = 0.0
    shared = [p for name, p in model.named_parameters()
              if p.requires_grad and not name.startswith(
                  ("win_head.", "progress_head.", "progress_residual."))]
    component_gradients: list[list[torch.Tensor | None]] = [[], []]
    catalogs: dict[str, dict[str, float]] = {}
    from .performance import grouped_indices

    for indices in grouped_indices(frames, model, performance):
        sizes.append(len(indices))
        batch = [samples[i] for i in indices]
        phase = time.perf_counter()
        scores, values = model.forward_with_values(
            [frames[i] for i in indices], check_finite=not deferred)
        valid_update = valid_update & torch.isfinite(torch.cat(scores)).all()
        valid_update = valid_update & torch.isfinite(values).all()
        packed = torch.nn.utils.rnn.pad_sequence(
            [v.float() for v in scores], batch_first=True, padding_value=-torch.inf
        )
        phases["forward"] += time.perf_counter() - phase
        phase = time.perf_counter()
        reference_log = _reference(reference, batch, reference_cache, packed.shape[1], device,
            resident=bool(performance and performance.reference_device_cache), defer_sync=deferred)
        logs = F.log_softmax(packed, -1)
        # Fresh full-catalog acting KL belongs to this optimizer forward, including
        # when V/GAE targets came from an earlier admission estimate.
        if any(sample.behavior_probabilities is not None for sample in batch):
            catalogs_old = []
            for sample in batch:
                old_catalog = sample.behavior_probabilities
                width = len(sample.frame.choices)
                if (old_catalog is None or len(old_catalog) != width
                        or any(not math.isfinite(v) or v < 0 for v in old_catalog)
                        or not math.isclose(sum(old_catalog), 1, abs_tol=1e-6)
                        or not math.isclose(old_catalog[sample.action],
                            sample.behavior_probability, rel_tol=1e-6, abs_tol=1e-10)):
                    raise BoundaryError("rl_loss", "invalid_behavior_catalog")
                catalogs_old.append(old_catalog + [0.0] * (logs.shape[1] - width))
            current = logs.detach().double()
            old_log = current.new_tensor(catalogs_old).log()
            terms = torch.where(current.exp() > 0,
                                current.exp() * (current - old_log), 0)
            acting = terms.sum(-1)
            valid_update = valid_update & torch.isfinite(acting).all()
            batch = [replace(sample, acting_kl=value) for sample, value in
                     zip(batch, acting.cpu().tolist(), strict=True)]
        valid = torch.arange(logs.shape[1], device=device)[None, :] < logs.new_tensor(
            [len(sample.frame.choices) for sample in batch])[:, None]
        reference_valid = torch.isfinite(reference_log[valid]).all()
        valid_update = valid_update & reference_valid
        if not deferred and not bool(reference_valid):
            raise BoundaryError("rl_loss", "non_finite_reference")
        actions = torch.tensor([s.action for s in batch], device=device)
        chosen = logs.gather(1, actions[:, None]).squeeze(1)
        old = chosen.new_tensor([math.log(s.behavior_probability) for s in batch])
        ratio = (chosen - old).exp()
        advantage = chosen.new_tensor([s.advantage for s in batch])
        policy = -torch.minimum(
            ratio * advantage, ratio.clamp(1 - config.clip, 1 + config.clip) * advantage
        )
        probabilities = logs.exp()
        finite_logs = logs.masked_fill(~valid, 0)
        kl = (probabilities * (finite_logs - reference_log.masked_fill(~valid, 0))).sum(-1)
        entropy = -(probabilities * finite_logs).sum(-1)
        targets = values.new_tensor([s.value_target for s in batch])
        scales = values.new_tensor([s.value_scale for s in batch])
        value_loss = ((values[:, 1].float() - targets) / scales) ** 2
        objective = (
            policy.sum()
            + config.value_coef * value_loss.sum()
            + config.kl_coef * kl.sum()
            - config.entropy_coef * entropy.sum()
        ) / len(samples)
        phases["reference"] += time.perf_counter() - phase
        phase = time.perf_counter()
        valid_update = valid_update & torch.isfinite(objective)
        if not deferred and not bool(torch.isfinite(objective)):
            raise BoundaryError("rl_loss", "non_finite_update")
        if config.gradient_diagnostics and shared:
            for index, component in enumerate((policy.sum() / len(samples),
                    config.value_coef * value_loss.sum() / len(samples))):
                partial_gradients = torch.autograd.grad(component, shared, retain_graph=True,
                                                        allow_unused=True)
                if not component_gradients[index]:
                    component_gradients[index] = [g.detach().clone() if g is not None else None
                                                   for g in partial_gradients]
                else:
                    for position, gradient in enumerate(partial_gradients):
                        if gradient is not None:
                            total = component_gradients[index][position]
                            if total is None:
                                component_gradients[index][position] = gradient.detach().clone()
                            else:
                                total.add_(gradient.detach())
        objective.backward()
        phases["backward"] += time.perf_counter() - phase
        policy_total += float(policy.detach().sum())
        value_total += float(value_loss.detach().sum())
        # One bounded transfer per tensor; no per-kind CUDA synchronization.
        masses = probabilities.detach().cpu().tolist()
        current_logs = finite_logs.detach().cpu().tolist()
        reference_logs = reference_log.detach().cpu().tolist()
        # Include legal opportunities even when that action kind is never selected.
        for row_index, sample in enumerate(batch):
            frame = sample.frame
            kinds = ([c["kind"] for c in frame.choices] if isinstance(frame, Frame) else
                     [model.vocabulary["actions"][i]
                      for i in (frame.host or frame).tensors["actions"].tolist()])
            for kind in set(kinds):
                indices = [i for i, value in enumerate(kinds) if value == kind]
                row = catalogs.setdefault(kind, dict.fromkeys(
                    ("opportunities", "selected", "probability_mass", "reference_mass",
                     "entropy_contribution", "kl_contribution"), 0.0))
                row["opportunities"] += 1
                row["selected"] += float(kinds[sample.action] == kind)
                row["probability_mass"] += sum(masses[row_index][i] for i in indices)
                row["reference_mass"] += sum(
                    math.exp(reference_logs[row_index][i]) for i in indices)
                row["entropy_contribution"] -= sum(
                    masses[row_index][i] * current_logs[row_index][i] for i in indices)
                row["kl_contribution"] += sum(masses[row_index][i] * (
                    current_logs[row_index][i] - reference_logs[row_index][i]) for i in indices)
        choices = valid.sum(-1)
        normalized = torch.where(choices > 1, entropy / choices.clamp(min=2).float().log(), 0)
        detached = (
            torch.stack(
                (ratio.detach(), kl.detach(), entropy.detach(), normalized.detach(), choices)
            )
            .cpu()
            .tolist()
        )
        rows.extend(
            (sample, *metrics)
            for sample, metrics in zip(batch, zip(*detached, strict=True), strict=True)
        )
    phase = time.perf_counter()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
    if not gradients or not math.isfinite(norm) or not bool(valid_update):
        raise BoundaryError("rl_loss", "non_finite_update")
    optimizer.step()
    phases["optimizer"] += time.perf_counter() - phase
    ratios = sorted(r[1] for r in rows)

    def statistics(
        group: list[tuple[RlSample, float, float, float, float, float]],
    ) -> dict[str, Any]:
        acting_values = [value for row in group if (value := row[0].acting_kl) is not None]
        return {
            "rows": len(group),
            "kl": sum(r[2] for r in group) / len(group),
            "entropy": sum(r[3] for r in group) / len(group),
            "normalized_entropy": sum(r[4] for r in group) / len(group),
            "clipped_fraction": sum(abs(r[1] - 1) > config.clip for r in group) / len(group),
            "ratio_min": min(r[1] for r in group),
            "ratio_max": max(r[1] for r in group),
            "acting_kl": (
                sum(acting_values) / len(group)
                if len(acting_values) == len(group)
                else None
            ),
        }

    by_kind = {
        kind: statistics([r for r in rows if r[0].action_kind == kind])
        for kind in sorted({r[0].action_kind for r in rows})
    }
    totals = statistics(rows)
    multi = [r for r in rows if r[5] >= 2]
    acting_values = sorted(value for row in rows
                           if (value := row[0].acting_kl) is not None)
    # Only tensors reached by the value loss are shared; action-only readout
    # parameters must not inflate the policy denominator.
    norms = [math.sqrt(sum(float(g.square().sum())
             for g, value_g in zip(gradients, component_gradients[1], strict=True)
             if g is not None and value_g is not None))
             for gradients in component_gradients] if config.gradient_diagnostics else None
    return {
        "shared_trunk_gradient_norms": ({"policy": norms[0], "weighted_value": norms[1],
            "value_to_policy": norms[1] / norms[0] if norms[0] > 0 else None}
            if norms else None),
        "execution_microbatches": {"count": len(sizes), "rows": sum(sizes),
            "min": min(sizes), "max": max(sizes), "mean": sum(sizes) / len(sizes)},
        "phase_seconds": phases,
        "timing_semantics": "host elapsed including device waits",
        "policy_loss": policy_total / len(samples),
        "value_loss": value_total / len(samples),
        "kl": totals["kl"],
        "anchor_loss": None,
        "gradient_norm": norm,
        "policy_entropy": totals["entropy"],
        "policy_normalized_entropy": totals["normalized_entropy"],
        "mean_ratio": sum(ratios) / len(ratios),
        "clipped_fraction": totals["clipped_fraction"],
        "ratio_quantiles": {
            str(q): ratios[int(q * (len(ratios) - 1))] for q in (0, 0.05, 0.5, 0.9, 0.99, 1)
        },
        "clipped_fraction_multichoice": statistics(multi)["clipped_fraction"] if multi else None,
        "by_action_kind": by_kind,
        "by_catalog_kind": {kind: {key: (value if key == "opportunities" else
            value / row["opportunities"]) for key, value in row.items()}
            for kind, row in sorted(catalogs.items())},
        "rl_samples": len(samples),
        "anchor_samples": 0,
        "acting_policy_kl": totals["acting_kl"],
        "acting_policy_kl_multichoice": statistics(multi)["acting_kl"] if multi else None,
        "acting_kl_measurement": ("full_catalog_pre_optimizer_forward"
            if all(s.behavior_probabilities is not None for s in samples) else "caller_supplied"),
        "acting_kl_quantiles": (
            {
                str(q): acting_values[int(q * (len(samples) - 1))]
                for q in (0, 0.5, 0.9, 0.99, 1)
            }
            if len(acting_values) == len(samples)
            else None
        ),
        "value_coef": config.value_coef,
        "entropy_coef": config.entropy_coef,
        "update_seconds": time.perf_counter() - began,
    }
