"""Sprint 4C: zero-sync PPO/distillation and multi-microbatch accumulation.

These tests pin the two properties the A100 step relies on:

* ``validate_targets=False`` performs the identical math as the fully validated
  path while skipping the target ``bool(tensor.any())`` checks (validated once on
  CPU by ``Rl6ShardDataset``);
* ``K`` accumulated microbatches are one optimizer step whose diagnostics and
  gradients match one step over the concatenated batch, with exactly one
  packed D2H copy.
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace
from unittest import mock

import pytest
import torch
from test_rl6_live_trainer import _config, _consistent_batch, write_fixture_run

from stpd.rl.rl6_runner import Rl6LiveTrainer
from stpd.rl.rl6_trainer import (
    rl6_distill_step,
    rl6_ppo_step,
    rl6_ppo_step_accumulated,
)

SCALAR_KEYS = (
    "loss", "policy_loss", "value_loss", "terminal_loss", "hp_loss",
    "barrier_loss", "ema_kl", "entropy_nats", "entropy_normalized",
    "entropy_k2", "entropy_all", "approx_kl", "approx_kl_k2", "approx_kl_all",
    "clip_low_fraction", "clip_high_fraction", "rare_clip_high_fraction",
    "rare_policy_rows", "outcome_accuracy",
    "policy_rows", "combat_top_p_gt_99", "noncombat_top_p_gt_99", "combat_rows",
    "noncombat_rows", "top_p_mean", "catalog_size_mean", "grad_norm",
)


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-trainer")
    return write_fixture_run(root, rows=32, page_size=32, trajectory_rows=4)


@pytest.fixture()
def dataset(fixture_run):
    dataset = fixture_run.dataset()
    try:
        yield dataset
    finally:
        dataset.close()


def _pair(fixture_run, *, target_kl: float = 0.0) -> tuple[Rl6LiveTrainer,
                                                           Rl6LiveTrainer]:
    first = Rl6LiveTrainer(_config(fixture_run, target_kl=target_kl),
                           vocabulary=fixture_run.vocabulary)
    second = Rl6LiveTrainer(_config(fixture_run, target_kl=target_kl),
                            vocabulary=fixture_run.vocabulary)
    second.module.load_state_dict(first.module.state_dict())
    return first, second


def _split(prepared, chunks: int):
    """Split one 8-row ``Rl6TrainingBatch`` into equal row slices."""
    rows = prepared.rows
    assert rows % chunks == 0
    width = rows // chunks
    out = []
    for index in range(chunks):
        window = slice(index * width, (index + 1) * width)

        def cut(value, window=window):
            return None if value is None else value[window]

        targets = prepared.targets
        out.append(replace(
            prepared, rows=width,
            batch=replace(
                prepared.batch,
                entity_kind=cut(prepared.batch.entity_kind),
                entity_def=cut(prepared.batch.entity_def),
                entity_aux_def=cut(prepared.batch.entity_aux_def),
                entity_zone=cut(prepared.batch.entity_zone),
                entity_flags=cut(prepared.batch.entity_flags),
                entity_nums=cut(prepared.batch.entity_nums),
                entity_num_mask=cut(prepared.batch.entity_num_mask),
                scene_valid=cut(prepared.batch.scene_valid),
                global_nums=cut(prepared.batch.global_nums),
                global_mask=cut(prepared.batch.global_mask),
                action_kind=cut(prepared.batch.action_kind),
                action_src_idx=cut(prepared.batch.action_src_idx),
                action_dst_idx=cut(prepared.batch.action_dst_idx),
                action_nums=cut(prepared.batch.action_nums),
                action_num_mask=cut(prepared.batch.action_num_mask),
                action_valid=cut(prepared.batch.action_valid),
                text_ids=cut(prepared.batch.text_ids),
                text_valid=cut(prepared.batch.text_valid),
                text_owner=cut(prepared.batch.text_owner),
                entity_pos=cut(prepared.batch.entity_pos),
                pos_mask=cut(prepared.batch.pos_mask),
                floor=cut(prepared.batch.floor),
                bosses_cleared=cut(prepared.batch.bosses_cleared),
                ascension=cut(prepared.batch.ascension)),
            targets=replace(
                targets, actions=cut(targets.actions),
                old_logp=cut(targets.old_logp),
                advantages=cut(targets.advantages),
                outcome_classes=cut(targets.outcome_classes),
                hp_targets=cut(targets.hp_targets),
                policy_mask=cut(targets.policy_mask),
                terminal_mask=cut(targets.terminal_mask),
                td_mask=cut(targets.td_mask), hp_mask=cut(targets.hp_mask),
                noncombat=cut(targets.noncombat),
                outcome_soft=cut(targets.outcome_soft),
                sample_weights=cut(targets.sample_weights))))
    return out


def test_validate_targets_false_is_numerically_identical_and_skips_checks(fixture_run):
    first, second = _pair(fixture_run)
    prepared = _consistent_batch(first, fixture_run.dataset(), list(range(8)))
    other = copy.deepcopy(prepared)

    validated = rl6_ppo_step(
        first.module, first.optimizer, None, prepared.batch, prepared.targets,
        first.train_config, validate_targets=True)
    unvalidated = rl6_ppo_step(
        second.module, second.optimizer, None, other.batch, other.targets,
        second.train_config, validate_targets=False)
    for key in SCALAR_KEYS:
        assert unvalidated[key] == pytest.approx(validated[key], rel=1e-12,
                                                 abs=1e-12), key
    for left, right in zip(first.module.parameters(), second.module.parameters(),
                           strict=True):
        assert torch.equal(left, right)

    # The validated entry point still calls the target contract; the live path
    # does not.  A rejected target therefore fails closed only where requested.
    called: list[int] = []
    original = type(prepared.targets).validate

    def counting(self, batch, config):
        called.append(1)
        return original(self, batch, config)

    fresh = _consistent_batch(first, fixture_run.dataset(), list(range(8)))
    with mock.patch.object(type(fresh.targets), "validate", counting):
        rl6_ppo_step(first.module, first.optimizer, None, fresh.batch,
                     fresh.targets, first.train_config, validate_targets=False)
        assert called == []
        rl6_ppo_step(first.module, first.optimizer, None, fresh.batch,
                     fresh.targets, first.train_config, validate_targets=True)
        assert called == [1]


def test_ppo_step_packs_all_diagnostics_into_one_host_copy(fixture_run):
    trainer, _ = _pair(fixture_run)
    prepared = _consistent_batch(trainer, fixture_run.dataset(), list(range(8)))
    copies: list[int] = []
    from stpd.rl.rl6_trainer import _pack_float_scalars as original

    def counting(values):
        result = original(values)
        copies.append(len(result))
        return result

    with mock.patch("stpd.rl.rl6_trainer._pack_float_scalars", counting):
        diagnostics = trainer.step_ppo(prepared)
    assert copies == [len(SCALAR_KEYS)]
    assert diagnostics["stepped"] is True


def test_grad_accumulation_matches_single_step_and_counts_one_step(fixture_run):
    single, accumulated = _pair(fixture_run)
    prepared = _consistent_batch(single, fixture_run.dataset(), list(range(8)))
    microbatches = _split(prepared, 4)
    assert [batch.rows for batch in microbatches] == [2, 2, 2, 2]

    one = rl6_ppo_step(single.module, single.optimizer, None, prepared.batch,
                       prepared.targets, single.train_config)
    many = rl6_ppo_step_accumulated(
        accumulated.module, accumulated.optimizer, None,
        [(batch.batch, batch.targets) for batch in microbatches],
        accumulated.train_config)
    assert one["stepped"] is True and many["stepped"] is True
    assert one["rows"] == many["rows"] == 8
    assert many["grad_accum_steps"] == 4
    assert many["no_sync_microbatches"] == 0  # single process: no DDP context
    for key in ("loss", "policy_loss", "value_loss", "terminal_loss", "hp_loss",
                "barrier_loss", "entropy_nats", "entropy_normalized", "approx_kl",
                "outcome_accuracy", "policy_rows"):
        assert many[key] == pytest.approx(one[key], rel=1e-5,
                                          abs=1e-6), (key, one[key], many[key])
    # Gradients are the accumulated derivative: compare them directly (AdamW's
    # sign-like update would amplify last-bit forward differences).  The closed
    # vocabulary fixture never touches the text encoder, so those parameters
    # legitimately have no gradient in both runs.
    for (name, left), right in zip(single.module.named_parameters(),
                                   accumulated.module.parameters(), strict=True):
        if left.grad is None or right.grad is None:
            assert left.grad is None and right.grad is None, name
            continue
        assert torch.allclose(left.grad, right.grad, rtol=1e-4, atol=1e-7), name

    # The trainer-level path is one optimizer step and one row-count increment.
    count_single, count_accumulated = _pair(fixture_run)
    prepared = _consistent_batch(count_single, fixture_run.dataset(),
                                 list(range(8)))
    count_single.step_ppo(prepared)
    count_accumulated.step_ppo(_split(prepared, 4))
    assert count_single.optimizer_step == count_accumulated.optimizer_step == 1
    assert count_single.total_rows == count_accumulated.total_rows == 8


@pytest.mark.parametrize("scene,action", [(192, 32), (48, 242)])
def test_weighted_grad_accumulation_matches_one_global_weighted_mean(
        fixture_run, scene, action):
    """Two microbatches with a heavily uneven problem-row share must accumulate
    to the same gradient as one big batch's exact global weighted mean."""
    single, accumulated = _pair(fixture_run)
    from stpd.rl.rl6_runner import BucketSpec, _bounded_ppo_items
    dataset = fixture_run.dataset()
    dataset.bucket_spec = BucketSpec(scene=(scene,), action=(action,))
    prepared = _consistent_batch(single, dataset, list(range(8)))
    # First half is all ordinary rows, second half is all B2 problem rows.
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0],
                           dtype=torch.float32)
    prepared = replace(prepared, targets=replace(
        prepared.targets, sample_weights=weights))
    microbatches = _bounded_ppo_items([prepared], 4)
    if action == 242:
        # The same four rows gathered without wide padding must contribute
        # the same gradient as they did inside the original wide tensor.
        dataset.bucket_spec = BucketSpec(scene=(scene,), action=(16,))
        narrow = dataset.batch(list(range(4))).batch
        assert narrow.action_len == 16
        microbatches[0] = (narrow, microbatches[0][1])
    assert [targets.sample_weights.tolist() for _, targets in microbatches] == [
        [1.0, 1.0, 1.0, 1.0], [10.0, 10.0, 10.0, 10.0]]

    one = rl6_ppo_step(single.module, single.optimizer, None, prepared.batch,
                       prepared.targets, single.train_config)
    many = rl6_ppo_step_accumulated(
        accumulated.module, accumulated.optimizer, None,
        microbatches,
        accumulated.train_config)
    assert one["stepped"] is True and many["stepped"] is True
    for (name, left), right in zip(single.module.named_parameters(),
                                   accumulated.module.parameters(), strict=True):
        if left.grad is None or right.grad is None:
            assert left.grad is None and right.grad is None, name
            continue
        assert torch.allclose(left.grad, right.grad, rtol=1e-4, atol=1e-5), name


def test_accumulated_step_can_force_the_kl_gate_and_skips_optimizer(fixture_run):
    trainer, _ = _pair(fixture_run, target_kl=0.03)
    prepared = _consistent_batch(trainer, fixture_run.dataset(), list(range(8)))
    microbatches = _split(prepared, 2)
    # Old log-probabilities far below the current ones make the KL gate fire.
    microbatches = [
        replace(batch, targets=replace(batch.targets,
                                       old_logp=batch.targets.old_logp - 2.0))
        for batch in microbatches]
    diagnostics = trainer.step_ppo(microbatches)
    assert diagnostics["kl_gate_triggered"] is True
    assert diagnostics["stepped"] is False
    assert trainer.optimizer_step == 0
    assert trainer.total_rows == 0


def test_target_kl_zero_skips_the_all_reduce_and_target_kl_positive_keeps_it(
        fixture_run):
    trainer, _ = _pair(fixture_run)
    prepared = _consistent_batch(trainer, fixture_run.dataset(), list(range(8)))
    calls: list[int] = []

    def counting(packed, op=None):
        calls.append(int(packed.numel()))

    config = replace(trainer.train_config, target_kl=0.0)
    with mock.patch("stpd.rl.rl6_trainer._distributed_world_size", lambda: 2), \
            mock.patch("torch.distributed.all_reduce", counting):
        zero = rl6_ppo_step(trainer.module, trainer.optimizer, None,
                            prepared.batch, prepared.targets, config)
    assert 2 not in calls
    assert zero["approx_kl"] >= 0.0
    assert zero["kl_sync_skipped_target_zero"] is True

    calls.clear()
    gated = replace(trainer.train_config, target_kl=0.03)
    prepared = _consistent_batch(trainer, fixture_run.dataset(), list(range(8)))
    with mock.patch("stpd.rl.rl6_trainer._distributed_world_size", lambda: 2), \
            mock.patch("torch.distributed.all_reduce", counting):
        checked = rl6_ppo_step(trainer.module, trainer.optimizer, None,
                               prepared.batch, prepared.targets, gated)
    assert calls.count(2) == 1
    assert math.isfinite(checked["approx_kl"])


def test_distillation_validate_targets_false_matches_and_packs_once(fixture_run):
    first = Rl6LiveTrainer(_config(fixture_run, target_kl=0.0),
                           vocabulary=fixture_run.vocabulary)
    second = Rl6LiveTrainer(_config(fixture_run, target_kl=0.0),
                            vocabulary=fixture_run.vocabulary)
    second.module.load_state_dict(first.module.state_dict())
    prepared = _consistent_batch(first, fixture_run.dataset(), list(range(8)))
    teacher = prepared.batch.action_valid.float()
    teacher = teacher / teacher.sum(-1, keepdim=True)
    labels = prepared.targets.outcome_classes
    terminal = prepared.targets.terminal_mask
    mask = terminal
    hp_mask = torch.ones(8, dtype=torch.bool)
    kwargs = dict(config=first.train_config, outcome_mask=mask, hp_mask=hp_mask)

    validated = rl6_distill_step(
        first.module, first.optimizer, prepared.batch, teacher, labels,
        prepared.targets.hp_targets, validate_targets=True, **kwargs)
    unvalidated = rl6_distill_step(
        second.module, second.optimizer, prepared.batch, teacher, labels,
        prepared.targets.hp_targets, validate_targets=False, **kwargs)
    for key in ("loss", "student_kl", "distill_loss", "outcome_loss", "hp_loss",
                "teacher_entropy", "outcome_accuracy", "grad_norm",
                "score_head_grad"):
        assert unvalidated[key] == pytest.approx(validated[key], rel=1e-12,
                                                 abs=1e-12), key
    assert unvalidated["outcome_rows"] == validated["outcome_rows"] == int(
        mask.sum())
    for left, right in zip(first.module.parameters(), second.module.parameters(),
                           strict=True):
        assert torch.equal(left, right)
