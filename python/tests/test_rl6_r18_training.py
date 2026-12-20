"""R18: exact-equivalence and launch-count tests for 16-microbatch PPO.

The accumulated step must remain bit-identical to the frozen cbede1cb1
implementation while doing less per-microbatch scalar work:

* one vectorized prepass computes every microbatch's four masks/denominators
  and the global totals (instead of repeating four denominator reductions in
  the loss loop and again in the prepass);
* integer row/clip/accuracy counts are packed into one reduction per
  microbatch;
* the eight per-microbatch diagnostic scale products and four denominator
  shares use fused ``_foreach`` launches;
* the KL gate reads its value and row count with one packed device-to-host
  copy, and still performs exactly one packed AllReduce.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import math
from dataclasses import replace
from typing import Any
from unittest import mock

import pytest
import torch
from test_rl6_live_trainer import _config, _consistent_batch, write_fixture_run
from test_rl6_trainer import SCALAR_KEYS, _split
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast
from stpd.rl import rl6_trainer as trainer_mod
from stpd.rl.loss import barrier_log_probabilities
from stpd.rl.rl6_heads import legal_outcome_mask_batch
from stpd.rl.rl6_runner import Rl6LiveTrainer
from stpd.rl.rl6_trainer import (
    _HUBER_DELTA,
    _pack_float_scalars,
    _policy_diagnostics,
    _ppo_diagnostics,
    _ppo_loss_state,
    _PpoLossState,
    _term_denominator,
    rl6_ppo_step,
    rl6_ppo_step_accumulated,
)

# ---------------------------------------------------------------------------
# Frozen cbede1cb1 reference.  Do not "improve" this copy: it is the oracle
# that proves the optimized path is bit-identical.
# ---------------------------------------------------------------------------


def _legacy_policy_diagnostics(probability: Tensor, valid: Tensor, weights: Tensor,
                               policy_rows: Tensor,
                               noncombat: Tensor) -> dict[str, Tensor]:
    policy = weights > 0
    top_p = probability.detach().amax(-1)
    high = top_p > 0.99
    combat_rows = policy & ~noncombat
    noncombat_rows = policy & noncombat
    combat_count = combat_rows.sum().float()
    noncombat_count = noncombat_rows.sum().float()
    return {
        "combat_top_p_gt_99_num": (high & combat_rows).sum().float(),
        "combat_top_p_gt_99_den": combat_count,
        "noncombat_top_p_gt_99_num": (high & noncombat_rows).sum().float(),
        "noncombat_top_p_gt_99_den": noncombat_count,
        "combat_rows": combat_count,
        "noncombat_rows": noncombat_count,
        "top_p_sum": (top_p * policy).sum().float(),
        "catalog_size_sum": (valid.sum(-1).float() * policy).sum().float(),
        "policy_rows_sum": policy_rows.float(),
    }


def _legacy_loss_state(model: Rl6MFast, batch: Rl6GpuBatch,
                       targets: Any, config: Any, *, validate_batch: bool,
                       validate_targets: bool,
                       value_config: Tensor | None) -> _PpoLossState:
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
    policy_mask = targets.policy_mask_or_default(batch)
    if policy_mask.dtype is not torch.bool:
        raise ValueError("rl6_ppo_policy_mask_must_be_bool")
    policy_rows = policy_mask.sum().clamp_min(1)
    sample_weights = targets.sample_weights
    policy_weight = _term_denominator(policy_mask, sample_weights)
    policy_den = policy_weight.clamp_min(
        1.0 if sample_weights is None else 1.0e-12)
    weights = policy_mask.float() * (1.0 if sample_weights is None
                                     else sample_weights.float())
    weights = weights / policy_den
    advantage = targets.advantages
    surrogate = torch.minimum(
        ratio * advantage,
        ratio.clamp(1.0 - config.clip, 1.0 + config.clip) * advantage)
    policy_loss = -(surrogate * weights).sum()
    clipped_low = (ratio.detach() < 1.0 - config.clip) & policy_mask
    clipped_high = (ratio.detach() > 1.0 + config.clip) & policy_mask
    row_entropy = -(probability * safe_logp).sum(-1)
    catalog_k = valid.sum(-1).clamp_min(2).float()
    entropy_nats = (row_entropy * weights).sum()
    entropy_normalized = ((row_entropy / catalog_k.log()) * weights).sum()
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
    outcome_logits = output.outcome_logits
    legal = legal_outcome_mask_batch(
        batch.ascension if batch.ascension is not None
        else torch.zeros(rows, dtype=torch.long, device=outcome_logits.device),
        batch.floor if batch.floor is not None
        else torch.zeros(rows, dtype=torch.long, device=outcome_logits.device),
        batch.bosses_cleared if batch.bosses_cleared is not None
        else torch.zeros(rows, dtype=torch.long, device=outcome_logits.device),
        device=outcome_logits.device)
    masked_logits = outcome_logits.float().masked_fill(~legal, -torch.inf)
    outcome_logp = masked_logits.log_softmax(-1)
    classes = targets.outcome_classes.long()
    hard_ce = -outcome_logp.gather(1, classes[:, None])[:, 0]
    terminal_mask = targets.terminal_mask_or_empty(batch)
    td_mask = targets.td_mask_or_empty(batch)
    hp_mask = targets.hp_mask_or_default(batch)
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
    terminal_ce = torch.where(terminal_mask, hard_ce, torch.zeros_like(hard_ce))
    terminal_weight = _term_denominator(terminal_mask, sample_weights)
    td_weight = _term_denominator(td_mask, sample_weights)
    hp_weight = _term_denominator(hp_mask, sample_weights)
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
        approx_kl = ((ratio - 1.0 - log_ratio) * policy_mask.float()).sum()
        labeled = terminal_mask | td_mask
        target_class = classes
        if targets.outcome_soft is not None:
            soft_class = targets.outcome_soft.masked_fill(~legal, -torch.inf).argmax(-1)
            target_class = torch.where(td_mask, soft_class, classes)
        correct = (outcome_logits.argmax(-1) == target_class)
        correct_labeled = (correct & labeled).sum().float()
        labeled_rows = labeled.sum().float()
        domain = _legacy_policy_diagnostics(probability, valid, weights, policy_rows,
                                            noncombat)
    # Preserve the legacy reductions while comparing the same diagnostics.
    assert config.ema_kl_coef == 0 and config.effective_clip_high == config.clip
    rare = (targets.old_logp.detach().exp() < .10) & policy_mask
    return _PpoLossState(
        ema_kl=scores.new_zeros(()),
        rare_clipped_high=(clipped_high & rare).sum().float(),
        rare_policy_rows=rare.sum().float(),
        loss=loss, policy_component=policy_component, policy_loss=policy_loss,
        value_loss=value_loss, terminal_loss=terminal_loss, hp_loss=hp_loss,
        barrier=barrier, entropy_nats=entropy_nats,
        entropy_normalized=entropy_normalized, approx_kl=approx_kl,
        clipped_low=clipped_low.sum().float(), clipped_high=clipped_high.sum().float(),
        correct_labeled=correct_labeled, labeled_rows=labeled_rows,
        policy_rows=policy_rows.float(), td_rows=td_mask.sum().float(),
        terminal_rows=terminal_mask.sum().float(), hp_rows=hp_mask.sum().float(),
        policy_weight=policy_weight.detach(),
        td_weight=td_weight.detach(),
        terminal_weight=terminal_weight.detach(),
        hp_weight=hp_weight.detach(),
        domain=domain)


def _legacy_kl_gate(approx_kl: Tensor, policy_rows: Tensor, target_kl: float
                    ) -> tuple[float, float, bool]:
    numerator = approx_kl.detach().to(torch.float64)
    count = policy_rows.detach().to(torch.float64)
    if trainer_mod._distributed_world_size() > 1:
        packed = torch.stack((numerator, count))
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        numerator, count = packed[0], packed[1]
    value = float(numerator / count.clamp_min(1.0))
    gate = bool(target_kl > 0 and value > target_kl)
    return value, float(count), gate


def _legacy_accumulated(
        model: Rl6MFast, optimizer: torch.optim.Optimizer, ema: nn.Module | None,
        microbatches: list[tuple[Rl6GpuBatch, Any]], config: Any, *,
        update: int = 0, elapsed_seconds: float = 0.0,
        value_config: Tensor | None = None, validate_batch: bool = False,
        validate_targets: bool = True) -> dict[str, Any]:
    items = list(microbatches)
    if len(items) == 1:
        return rl6_ppo_step(
            model, optimizer, ema, items[0][0], items[0][1], config,
            update=update, elapsed_seconds=elapsed_seconds,
            value_config=value_config, validate_batch=validate_batch,
            validate_targets=validate_targets)
    trainer_mod._check_optimizer_partition(model, optimizer)
    device = next(model.parameters()).device
    total_rows = 0
    policy_total = torch.zeros((), device=device)
    td_total = torch.zeros((), device=device)
    terminal_total = torch.zeros((), device=device)
    hp_total = torch.zeros((), device=device)
    for batch, targets in items:
        if batch.entity_kind.device != device:
            raise ValueError("rl6_batch_device_mismatch")
        total_rows += batch.batch_size
        weights = targets.sample_weights
        policy_total = policy_total + _term_denominator(
            targets.policy_mask_or_default(batch), weights)
        td_total = td_total + _term_denominator(
            targets.td_mask_or_empty(batch), weights)
        terminal_total = terminal_total + _term_denominator(
            targets.terminal_mask_or_empty(batch), weights)
        hp_total = hp_total + _term_denominator(
            targets.hp_mask_or_default(batch), weights)
    optimizer.zero_grad(set_to_none=True)
    diagnostic_sum: Tensor | None = None
    losses: list[Tensor] = []
    distributed = trainer_mod._distributed_world_size() > 1 and hasattr(model, "no_sync")
    for index, (batch, targets) in enumerate(items):
        sync = (model.no_sync() if distributed and index < len(items) - 1
                else contextlib.nullcontext())
        with sync:
            state = _legacy_loss_state(
                model, batch, targets, config, validate_batch=validate_batch,
                validate_targets=validate_targets, value_config=value_config)
            policy_scale = state.policy_weight / policy_total.clamp_min(1.0e-12)
            td_scale = state.td_weight / td_total.clamp_min(1.0e-12)
            terminal_scale = state.terminal_weight / terminal_total.clamp_min(1.0e-12)
            hp_scale = state.hp_weight / hp_total.clamp_min(1.0e-12)
            loss = (state.policy_component * policy_scale
                    + config.value_coef * state.value_loss * td_scale
                    + config.terminal_coef * state.terminal_loss * terminal_scale
                    + config.hp_coef * state.hp_loss * hp_scale)
            loss.backward()
        losses.append(loss.detach())
        terms = {
            "policy_component": state.policy_component * policy_scale,
            "policy_loss": state.policy_loss * policy_scale,
            "value_loss": state.value_loss * td_scale,
            "terminal_loss": state.terminal_loss * terminal_scale,
            "hp_loss": state.hp_loss * hp_scale,
            "barrier": state.barrier * policy_scale,
            "entropy_nats": state.entropy_nats * policy_scale,
            "entropy_normalized": state.entropy_normalized * policy_scale,
            "ema_kl": state.ema_kl * policy_scale,
            "rare_clipped_high": state.rare_clipped_high,
            "rare_policy_rows": state.rare_policy_rows,
            "approx_kl": state.approx_kl,
            "clipped_low": state.clipped_low,
            "clipped_high": state.clipped_high,
            "correct_labeled": state.correct_labeled,
            "labeled_rows": state.labeled_rows,
            "policy_rows": state.policy_rows,
            "td_rows": state.td_rows,
            "terminal_rows": state.terminal_rows,
            "hp_rows": state.hp_rows,
        }
        terms.update((f"domain_{name}", value) for name, value in state.domain.items())
        packed_terms = torch.stack(tuple(terms.values())).detach()
        diagnostic_sum = (packed_terms if diagnostic_sum is None
                          else diagnostic_sum + packed_terms)
    assert diagnostic_sum is not None
    accumulation = dict(zip(terms, diagnostic_sum.unbind(), strict=True))
    target_kl = float(config.target_kl)
    if target_kl > 0:
        approx_kl_value, global_policy_rows, gate = _legacy_kl_gate(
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
        "kl_synchronized": bool(trainer_mod._distributed_world_size() > 1),
        "kl_sync_skipped_target_zero": bool(
            trainer_mod._distributed_world_size() > 1 and target_kl == 0),
        "validate_targets": bool(validate_targets),
        "grad_accum_steps": len(items),
        "no_sync_microbatches": (len(items) - 1) if distributed else 0,
        "allreduce_per_optimizer_step": (
            1 if trainer_mod._distributed_world_size() > 1 else 0),
    }
    domain = {name[len("domain_"):]: value
              for name, value in accumulation.items() if name.startswith("domain_")}
    state = _PpoLossState(
        ema_kl=accumulation["ema_kl"],
        rare_clipped_high=accumulation["rare_clipped_high"],
        rare_policy_rows=accumulation["rare_policy_rows"],
        loss=torch.stack(losses).sum(),
        policy_component=accumulation["policy_component"],
        policy_loss=accumulation["policy_loss"], value_loss=accumulation["value_loss"],
        terminal_loss=accumulation["terminal_loss"], hp_loss=accumulation["hp_loss"],
        barrier=accumulation["barrier"], entropy_nats=accumulation["entropy_nats"],
        entropy_normalized=accumulation["entropy_normalized"],
        approx_kl=accumulation["approx_kl"], clipped_low=accumulation["clipped_low"],
        clipped_high=accumulation["clipped_high"],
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


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-r18")
    return write_fixture_run(root, rows=32, page_size=32, trajectory_rows=4)


@pytest.fixture()
def dataset(fixture_run):
    dataset = fixture_run.dataset()
    try:
        yield dataset
    finally:
        dataset.close()


def _pair(fixture_run, *, target_kl: float = 0.0):
    first = Rl6LiveTrainer(_config(fixture_run, target_kl=target_kl),
                           vocabulary=fixture_run.vocabulary)
    second = Rl6LiveTrainer(_config(fixture_run, target_kl=target_kl),
                            vocabulary=fixture_run.vocabulary)
    second.module.load_state_dict(first.module.state_dict())
    return first, second


def _case(prepared, name: str):
    if name == "default":
        return prepared
    rows = prepared.rows
    weights = torch.ones(rows, dtype=torch.float32)
    weights[: rows // 2] = 10.0
    return replace(prepared, targets=replace(
        prepared.targets,
        sample_weights=weights,
        policy_mask=torch.ones(rows, dtype=torch.bool),
        terminal_mask=torch.zeros(rows, dtype=torch.bool),
        td_mask=torch.ones(rows, dtype=torch.bool),
        hp_mask=torch.ones(rows, dtype=torch.bool)))


def _snapshot_grads(trainer: Rl6LiveTrainer) -> dict[str, Tensor | None]:
    snapshot: dict[str, Tensor | None] = {}
    original = trainer.optimizer.step

    def step(*args, **kwargs):
        for name, parameter in trainer.module.named_parameters():
            snapshot[name] = (None if parameter.grad is None
                              else parameter.grad.detach().clone())
        return original(*args, **kwargs)

    trainer.optimizer.step = step  # type: ignore[method-assign]
    return snapshot


class _AtenCounter(TorchDispatchMode):
    def __init__(self) -> None:
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


def _total(counts: collections.Counter[str]) -> int:
    return sum(counts.values())


def _sum_calls(counts: collections.Counter[str]) -> int:
    return sum(value for name, value in counts.items()
               if name.startswith("aten.sum"))


# ---------------------------------------------------------------------------
# Exact equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["default", "weighted_explicit_masks"])
def test_accumulated_matches_frozen_baseline_bitwise(
        fixture_run, dataset, case):
    legacy, optimized = _pair(fixture_run)
    prepared = _case(
        _consistent_batch(legacy, dataset, list(range(32))), case)
    items = [(item.batch, item.targets) for item in _split(prepared, 16)]
    assert len(items) == 16

    legacy_grads = _snapshot_grads(legacy)
    new_grads = _snapshot_grads(optimized)
    expected = _legacy_accumulated(
        legacy.module, legacy.optimizer, None, copy.deepcopy(items),
        legacy.train_config, validate_targets=False)
    actual = rl6_ppo_step_accumulated(
        optimized.module, optimized.optimizer, None, items,
        optimized.train_config, validate_targets=False)

    assert expected.keys() == actual.keys()
    for key in expected:
        if key in ("entropy_all", "approx_kl_all"):
            continue
        if isinstance(expected[key], float):
            assert actual[key] == expected[key], (case, key)
        else:
            assert actual[key] == expected[key], (case, key)
    assert expected["stepped"] is True and actual["stepped"] is True
    assert expected["grad_accum_steps"] == actual["grad_accum_steps"] == 16

    assert legacy_grads.keys() == new_grads.keys()
    for name in legacy_grads:
        expected_grad, actual_grad = legacy_grads[name], new_grads[name]
        if expected_grad is None or actual_grad is None:
            assert expected_grad is None and actual_grad is None, (case, name)
            continue
        assert torch.equal(expected_grad, actual_grad), (case, name)
    for (name, expected_parameter), (_, actual_parameter) in zip(
            legacy.module.named_parameters(),
            optimized.module.named_parameters(), strict=True):
        assert torch.equal(expected_parameter, actual_parameter), (case, name)


def test_sixteen_microbatches_match_one_concatenated_step(fixture_run, dataset):
    single, accumulated = _pair(fixture_run)
    prepared = _consistent_batch(single, dataset, list(range(32)))
    items = _split(prepared, 16)
    one = rl6_ppo_step(
        single.module, single.optimizer, None, prepared.batch,
        prepared.targets, single.train_config, validate_targets=False)
    many = rl6_ppo_step_accumulated(
        accumulated.module, accumulated.optimizer, None,
        [(item.batch, item.targets) for item in items],
        accumulated.train_config, validate_targets=False)
    assert one["stepped"] is True and many["stepped"] is True
    assert many["rows"] == 32 and many["grad_accum_steps"] == 16
    for key in SCALAR_KEYS:
        assert many[key] == pytest.approx(one[key], rel=1e-5, abs=1e-6), key
    for (name, left), (_, right) in zip(
            single.module.named_parameters(),
            accumulated.module.named_parameters(), strict=True):
        if left.grad is None or right.grad is None:
            assert left.grad is None and right.grad is None, name
            continue
        assert torch.allclose(left.grad, right.grad, rtol=1e-4, atol=1e-7), name


# ---------------------------------------------------------------------------
# Quantifiable launch/synchronization count
# ---------------------------------------------------------------------------


def test_sixteen_microbatches_issue_fewer_aten_launches(fixture_run, dataset):
    legacy, optimized = _pair(fixture_run)
    prepared = _consistent_batch(legacy, dataset, list(range(32)))
    items = [(item.batch, item.targets) for item in _split(prepared, 16)]

    old_counts = _AtenCounter()
    with old_counts:
        _legacy_accumulated(
            legacy.module, legacy.optimizer, None, copy.deepcopy(items),
            legacy.train_config, validate_targets=False)
    new_counts = _AtenCounter()
    with new_counts:
        rl6_ppo_step_accumulated(
            optimized.module, optimized.optimizer, None, items,
            optimized.train_config, validate_targets=False)

    old_total, new_total = _total(old_counts.counts), _total(new_counts.counts)
    old_sums, new_sums = _sum_calls(old_counts.counts), _sum_calls(new_counts.counts)
    old_default = old_counts.counts["aten.sum.default"]
    new_default = new_counts.counts["aten.sum.default"]
    old_mul = old_counts.counts["aten.mul.Tensor"]
    new_mul = new_counts.counts["aten.mul.Tensor"]
    old_div = old_counts.counts["aten.div.Tensor"]
    new_div = new_counts.counts["aten.div.Tensor"]

    # Measured on the frozen fixture: 16 microbatches go from 38,982 to 38,489
    # total ATen dispatches (-493), with 287 fewer reductions, 144 fewer
    # elementwise multiplies and 64 fewer divisions.  Thresholds are kept below
    # the measured values so a torch-version change does not hide a regression.
    assert new_total <= old_total - 400, (old_total, new_total)
    assert new_sums <= old_sums - 250, (old_sums, new_sums)
    assert new_default <= old_default - 300, (old_default, new_default)
    assert new_mul <= old_mul - 120, (old_mul, new_mul)
    assert new_div <= old_div - 48, (old_div, new_div)


def test_policy_diagnostics_count_pack_is_exact():
    torch.manual_seed(0)
    rows, width = 37, 11
    probability = torch.rand(rows, width)
    valid = torch.rand(rows, width) > 0.2
    weights = torch.rand(rows)
    policy_rows = (weights > 0).sum().clamp_min(1)
    noncombat = torch.rand(rows) > 0.4
    got = _policy_diagnostics(probability, valid, weights, policy_rows, noncombat)
    got_cached = _policy_diagnostics(probability, valid, weights, policy_rows,
                                     noncombat, valid_count=valid.sum(-1))
    policy = weights > 0
    high = probability.detach().amax(-1) > 0.99
    combat = policy & ~noncombat
    noncombat_rows = policy & noncombat
    expected = {
        "combat_top_p_gt_99_num": (high & combat).sum().float(),
        "combat_top_p_gt_99_den": combat.sum().float(),
        "noncombat_top_p_gt_99_num": (high & noncombat_rows).sum().float(),
        "noncombat_top_p_gt_99_den": noncombat_rows.sum().float(),
        "combat_rows": combat.sum().float(),
        "noncombat_rows": noncombat_rows.sum().float(),
        "top_p_sum": (probability.detach().amax(-1) * policy).sum().float(),
        "catalog_size_sum": (valid.sum(-1).float() * policy).sum().float(),
        "policy_rows_sum": policy_rows.float(),
    }
    for key, value in expected.items():
        assert torch.equal(got[key], value), key
        assert torch.equal(got_cached[key], value), key


def test_loss_state_adds_no_host_scalar_reads(fixture_run, dataset):
    trainer, _ = _pair(fixture_run)
    prepared = _consistent_batch(trainer, dataset, list(range(8)))
    forward_counts = _AtenCounter()
    with forward_counts:
        trainer.module(prepared.batch, value_config=None, validate=False)
    loss_counts = _AtenCounter()
    with loss_counts:
        _ppo_loss_state(
            trainer.module, prepared.batch, prepared.targets,
            trainer.train_config, validate_batch=False, validate_targets=False,
            value_config=None)
    key = "aten._local_scalar_dense.default"
    assert loss_counts.counts[key] == forward_counts.counts[key]


def test_kl_gate_allreduces_once_for_sixteen_microbatches(fixture_run, dataset):
    trainer, _ = _pair(fixture_run, target_kl=0.03)
    prepared = _consistent_batch(trainer, dataset, list(range(32)))
    microbatches = [
        replace(batch, targets=replace(batch.targets,
                                       old_logp=batch.targets.old_logp - 2.0))
        for batch in _split(prepared, 16)]
    calls: list[int] = []

    def counting(packed, op=None):
        calls.append(int(packed.numel()))

    with mock.patch("stpd.rl.rl6_trainer._distributed_world_size", lambda: 2), \
            mock.patch("torch.distributed.all_reduce", counting):
        diagnostics = trainer.step_ppo(microbatches)
    assert diagnostics["kl_gate_triggered"] is True
    assert diagnostics["stepped"] is False
    assert calls == [4, 2]  # one 4-scalar DDP denominator AllReduce + one 2-scalar KL-gate AllReduce
    assert trainer.optimizer_step == 0
    assert trainer.total_rows == 0
