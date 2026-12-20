"""Wave 4C: live RL6 shard ingestion, live trainer, distillation, CP publication.

The fixtures are real ``ColumnarWirePage`` bytes encoded through the production
``stpd/p1-v3-wire-1`` codec, so the dataset path exercised here is the same one
Friday runs: immutable page + sidecar -> GAE/soft-TD targets -> packed dense
microbatch -> E2 PPO or short policy distillation -> EMA -> atomic versioned
checkpoint publication.  The Friday harness is run as a subprocess on CPU so the
report schema, the Roofline audit and the portable profile cannot drift apart.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import tomllib
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from stpd.p1.rl6_model import estimate_flops_per_row
from stpd.p1.v3.batch import write_page
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import (
    RL6_LATEST_SCHEMA,
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6WeightPublisher,
    load_checkpoint,
    model_config_for_arch,
    save_checkpoint,
)
from stpd.rl.rl6_runner import (
    RL6_DEFAULT_VOCAB_PATH,
    Rl6AdvantageConfig,
    Rl6DistillBatch,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6ReplayBuffer,
    Rl6RolloutRow,
    Rl6RolloutSidecar,
    Rl6RunnerError,
    Rl6ShardDataset,
    Rl6TeacherSample,
    Rl6TrainConfig,
    build_fixture_page,
    build_fixture_sidecar,
    compute_gae_advantages,
    fixture_outcome_distribution,
    normalize_advantages,
    run_learner,
    write_fixture_run,
)
from stpd.rl.segment_learner import (
    RL6_MODEL_FAMILY,
    SegmentLearner,
    SegmentLearnerIO,
    rl6_dispatch_requested,
)
from stpd.rl.sgd_process import rl6_dispatch_requested as sgd_rl6_dispatch_requested

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "tools" / "friday" / "fastchain" / "rl6_benchmark.py"
PROFILE = ROOT / "tools" / "friday" / "fastchain" / "rl6-100m.toml"
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"

TELEMETRY_KEYS = (
    "rows_per_hour", "update_ms", "decode_ms", "h2d_ms", "fwd_bwd_ms", "opt_ms",
    "mfu_pct", "policy_version", "clip_frac", "entropy_ratio", "outcome_loss",
    "value_loss", "ema_decay",
)


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-run")
    return write_fixture_run(root, rows=48, page_size=24, trajectory_rows=4)


@pytest.fixture()
def dataset(fixture_run):
    dataset = fixture_run.dataset()
    try:
        yield dataset
    finally:
        dataset.close()


def _config(fixture_run, *, publish_dir: Path | None = None, **train_overrides
            ) -> Rl6LiveConfig:
    values: dict[str, object] = {
        "dataset_rows": 8192, "microbatch_rows": 256, "learning_rate": 1e-3,
        "head_lr": 1e-3, "target_kl": 0.0,
    }
    values.update(train_overrides)
    train = Rl6TrainConfig(**values)  # type: ignore[arg-type]
    return Rl6LiveConfig(
        model_arch="mfast_192", train=train, device="cpu", seed=3,
        publish_dir=None if publish_dir is None else str(publish_dir),
        keep_recent=2, milestone_every=2)


def _consistent_batch(trainer: Rl6LiveTrainer, dataset: Rl6ShardDataset, indices):
    prepared = dataset.batch(indices)
    with torch.no_grad():
        output = trainer.module(prepared.batch)
    logp = output.scores.float().masked_fill(
        ~prepared.batch.action_valid, -torch.inf).log_softmax(-1)
    actions = prepared.targets.actions.long()
    old_logp = logp.gather(1, actions[:, None])[:, 0]
    return replace(prepared, targets=replace(prepared.targets, old_logp=old_logp))


def _checkpoint_for(fixture_run, *, version: int = 1, optimizer_step: int = 1
                    ) -> Rl6Checkpoint:
    trainer = Rl6LiveTrainer(_config(fixture_run), vocabulary=fixture_run.vocabulary)
    dataset = fixture_run.dataset()
    try:
        prepared = _consistent_batch(trainer, dataset, list(range(8)))
        trainer.step_ppo(prepared)
    finally:
        dataset.close()
    snapshot = trainer.snapshot()
    return replace(snapshot, policy_version=version, optimizer_step=optimizer_step,
                   total_rows=version * 256)


def _frozen_vocabulary() -> Vocabulary:
    return Vocabulary.loads((ROOT / RL6_DEFAULT_VOCAB_PATH).read_text())


def _episode_row(*, trajectory: str, step: int, terminal: bool, reward: float,
                 value: float = 0.0, boundary: tuple[float, ...] | None = None,
                 outcome: tuple[float, ...] | None = None,
                 outcome_class: int = 49) -> Rl6RolloutRow:
    return Rl6RolloutRow(
        trajectory_id=trajectory, step=step, action=step % 4, old_logp=-1.0,
        reward=reward, value=value, terminal=terminal, combat=False,
        outcome_class=outcome_class, hp_target=10.0,
        outcome_probs=outcome, boundary_probs=boundary, natural_problem=None,
        problem=False, weight=1.0, policy_version=1, ascension=10)


def _write_episode_page(root: Path, name: str, rows: list[Rl6RolloutRow], *,
                        vocabulary: Vocabulary) -> Path:
    page, _ = build_fixture_page(len(rows), page_id=f"page-{name}",
                                 vocabulary=vocabulary)
    sidecar = Rl6RolloutSidecar(
        page_id=page.page_id, page_sha256=page.page_sha256.hex(),
        vocab_digest=vocabulary.digest, policy_version=1, rows=rows)
    sidecar.validate()
    path = write_page(page, root / f"page-{name}.p1v3")
    (root / f"page-{name}.p1v3.rollout.json").write_bytes(
        json.dumps(sidecar.to_json(), sort_keys=True).encode())
    return path


def _fastchain(name: str):
    sys.path.insert(0, str(FASTCHAIN))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(FASTCHAIN))


# ---------------------------------------------------------------------------
# checkpoint contract, atomic publication and retention


def test_checkpoint_roundtrip_and_fail_closed_contracts(fixture_run, tmp_path):
    checkpoint = _checkpoint_for(fixture_run)
    path = save_checkpoint(checkpoint, tmp_path / "rl6.safetensors")
    assert not list(tmp_path.glob(".*tmp*"))
    restored = load_checkpoint(path, expected=checkpoint.contract)
    assert restored.model_arch == "mfast_192"
    assert restored.vocab_digest == fixture_run.vocabulary.digest
    assert restored.optimizer_step == checkpoint.optimizer_step
    for name, tensor in checkpoint.model_state.items():
        assert torch.equal(restored.model_state[name], tensor)
    assert restored.optimizer_state["param_groups"][0]["lr"] == pytest.approx(
        checkpoint.optimizer_state["param_groups"][0]["lr"])

    cases = {
        "rl6_checkpoint_schema_hash_mismatch": replace(
            checkpoint.contract, schema_hash_u64=checkpoint.schema_hash_u64 + 1),
        "rl6_checkpoint_encoder_sha_mismatch": replace(
            checkpoint.contract, encoder_sha_u64=checkpoint.encoder_sha_u64 + 1),
        "rl6_checkpoint_vocab_digest_mismatch": replace(
            checkpoint.contract, vocab_digest="f" * 64),
        "rl6_checkpoint_model_arch_mismatch": replace(
            checkpoint.contract, model_arch="mfast_256"),
    }
    for code, expected in cases.items():
        with pytest.raises(Rl6CheckpointError) as raised:
            load_checkpoint(path, expected=expected)
        assert raised.value.code == code

    # The on-disk checkpoint is contract-bound too, not just the caller's copy.
    mismatched = replace(checkpoint, vocab_digest="e" * 64)
    other = save_checkpoint(mismatched, tmp_path / "other.safetensors")
    with pytest.raises(Rl6CheckpointError, match="vocab_digest"):
        load_checkpoint(other, expected=checkpoint.contract)


def test_weight_publication_is_atomic_and_keeps_recent_plus_milestones(
        fixture_run, tmp_path):
    root = tmp_path / "publish"
    publisher = Rl6WeightPublisher(root, keep_recent=2, milestone_every=2)
    base = _checkpoint_for(fixture_run)
    records = []
    for version in range(1, 7):
        checkpoint = replace(base, policy_version=version, optimizer_step=version,
                             total_rows=version * 256)
        records.append(publisher.publish(checkpoint))
    assert [record["policy_version"] for record in records] == [1, 2, 3, 4, 5, 6]
    assert [record["milestone"] for record in records] == [
        False, True, False, True, False, True]
    latest = publisher.latest()
    assert latest is not None and latest["schema"] == RL6_LATEST_SCHEMA
    assert latest["policy_version"] == 6
    assert latest["checkpoint"] == "versions/rl6-00000006/checkpoint.safetensors"
    loaded = publisher.load_latest(expected=base.contract)
    assert loaded is not None and loaded.policy_version == 6
    # Newest two plus every milestone; versions 1 and 3 are neither.
    assert publisher.published_versions() == [2, 4, 5, 6]
    assert not list((root / "versions").glob(".tmp-*"))
    assert (root / "versions" / "rl6-00000002" / "MILESTONE").is_file()

    duplicate = replace(base, policy_version=6, optimizer_step=6, total_rows=1536)
    with pytest.raises(Rl6CheckpointError, match="already_published"):
        publisher.publish(duplicate)

    # A publisher bound to the frozen vocabulary refuses another contract before
    # any bytes are written (the live trainer creates it this way).
    guarded = Rl6WeightPublisher(tmp_path / "guarded",
                                 expected_contract=base.contract)
    wrong_vocab = replace(base, policy_version=1, vocab_digest="f" * 64)
    if base.vocab_digest == "f" * 64:
        wrong_vocab = replace(base, policy_version=1, vocab_digest="e" * 64)
    with pytest.raises(Rl6CheckpointError, match="vocab_digest"):
        guarded.publish(wrong_vocab)
    assert not (tmp_path / "guarded" / "latest.json").exists()

    # A rewritten pointer to a missing/edited file fails closed.
    pointer = root / "latest.json"
    record = json.loads(pointer.read_bytes())
    record["sha256"] = "0" * 64
    pointer.write_bytes(json.dumps(record).encode())
    with pytest.raises(Rl6CheckpointError, match="digest"):
        publisher.latest()


# ---------------------------------------------------------------------------
# advantage / soft lambda targets


def test_gae_by_combat_and_combat_end_kappa_are_exact():
    rewards = torch.tensor([0.0, 0.0, 5.0])
    values = torch.tensor([0.5, 0.5, 0.5])
    terminals = torch.tensor([False, False, True])
    combat = torch.tensor([True, True, False])
    gae, blended = compute_gae_advantages(
        rewards, values, terminals, combat,
        config=Rl6AdvantageConfig(norm="by_combat", gae_lambda=0.9,
                                  combat_end_kappa=0.5),
        bootstrap_value=0.0)
    # game GAE: 5 - 0.5 = 4.5, then 0.9 * 4.5 = 4.05, then 0.9 * 4.05 = 3.645
    assert gae.tolist() == pytest.approx([3.645, 4.05, 4.5])
    # the in-battle trace ends at the noncombat row: 0, so combat rows blend to
    # (1 - 0.5) * 0 + 0.5 * game_gae, and the noncombat row keeps the game GAE.
    assert blended.tolist() == pytest.approx([1.8225, 2.025, 4.5])

    # by_combat: a class with >= 32 rows uses class statistics, a smaller class
    # keeps joint statistics (the frozen RL5 rule).
    advantages = torch.cat((torch.arange(32, dtype=torch.float32) + 100.0,
                            torch.tensor([5.0, 7.0])))
    flags = torch.cat((torch.ones(32, dtype=torch.bool),
                       torch.zeros(2, dtype=torch.bool)))
    normalized, stats = normalize_advantages(
        advantages, flags, Rl6AdvantageConfig(norm="by_combat", class_min_rows=32))
    assert stats["combat"]["used_class_statistics"] is True
    assert stats["noncombat"]["used_class_statistics"] is False
    assert float(normalized[32:].mean()) == pytest.approx(
        float(((advantages - advantages.mean()) / advantages.std(unbiased=False))[32:].mean()))


def test_sidecar_validation_is_fail_closed(fixture_run):
    page, vocabulary = build_fixture_page(8, page_id="rl6-sidecar-check")
    sidecar = build_fixture_sidecar(page, vocabulary=vocabulary, trajectories=2)
    raw = sidecar.to_json()
    assert Rl6RolloutSidecar.from_json(raw).rows[0].trajectory_id == "t0"

    broken = json.loads(json.dumps(raw))
    broken["rows"][1]["step"] = 2  # trajectory steps are 0,1,... contiguous
    with pytest.raises(Rl6RunnerError, match="non_contiguous"):
        Rl6RolloutSidecar.from_json(broken)
    broken = json.loads(json.dumps(raw))
    # t1 is the non-terminal trajectory; making its first row terminal leaves a
    # later row after it, which must be refused.
    broken["rows"][4]["terminal"] = True
    with pytest.raises(Rl6RunnerError, match="terminal_row_must_be_last"):
        Rl6RolloutSidecar.from_json(broken)
    broken = json.loads(json.dumps(raw))
    broken["rows"][0]["outcome_probs"] = [0.0] * 53
    with pytest.raises(Rl6RunnerError, match="outcome_probabilities"):
        Rl6RolloutSidecar.from_json(broken)


def test_multi_page_episode_bootstraps_terminal_reward_and_lambda_targets(tmp_path):
    """BLOCKER 1: a 4-step episode split 2+2 across pages keeps its terminal +1.

    The step-3 terminal row (page 2) must propagate through the assembled GAE and
    the distributional lambda target back to steps 0, 1 and 2.  A page-local
    derivation would see two truncated segments and lose it.
    """
    vocabulary = _frozen_vocabulary()
    probs = fixture_outcome_distribution()
    split = tmp_path / "split"
    split.mkdir()
    first = _write_episode_page(split, "first", [
        _episode_row(trajectory="episode", step=0, terminal=False, reward=0.0,
                     outcome=probs),
        _episode_row(trajectory="episode", step=1, terminal=False, reward=0.0,
                     outcome=probs),
    ], vocabulary=vocabulary)
    second = _write_episode_page(split, "second", [
        _episode_row(trajectory="episode", step=2, terminal=False, reward=0.0,
                     outcome=probs),
        _episode_row(trajectory="episode", step=3, terminal=True, reward=1.0,
                     outcome_class=49),
    ], vocabulary=vocabulary)
    dataset = Rl6ShardDataset([first, second], vocabulary=vocabulary,
                              require_committed=True)
    try:
        assert len(dataset) == 4
        assert [row.step for row in dataset.rows] == [0, 1, 2, 3]
        assert [row.terminal for row in dataset.rows] == [False, False, False, True]
        # gamma=1, lambda=0.99, zero values: delta_3=1 and the tail propagates
        # backwards as 0.99, 0.9801, 0.970299; normalisation keeps the order.
        normalized = [row.advantage for row in dataset.rows]
        assert normalized[0] < normalized[1] < normalized[2] < normalized[3]
        # Distributional lambda target: the terminal class mass propagates back.
        terminal_mass = [row.outcome_soft[49] for row in dataset.rows]
        assert terminal_mass[2] == pytest.approx(1.0)
        assert 0.97 < terminal_mass[1] < 1.0
        assert 0.96 < terminal_mass[0] < 1.0
        assert terminal_mass[0] < terminal_mass[1] < terminal_mass[2]
        assert dataset.outcome_advantage[0] > 0.0
        assert dataset.outcome_advantage[3] == pytest.approx(0.0, abs=1e-6)
    finally:
        dataset.close()

    # The same four contiguous rows on one page give identical targets: the page
    # boundary must be invisible to the learner.
    whole = tmp_path / "whole"
    whole.mkdir()
    single = _write_episode_page(whole, "all", [
        _episode_row(trajectory="episode", step=0, terminal=False, reward=0.0,
                     outcome=probs),
        _episode_row(trajectory="episode", step=1, terminal=False, reward=0.0,
                     outcome=probs),
        _episode_row(trajectory="episode", step=2, terminal=False, reward=0.0,
                     outcome=probs),
        _episode_row(trajectory="episode", step=3, terminal=True, reward=1.0,
                     outcome_class=49),
    ], vocabulary=vocabulary)
    whole_dataset = Rl6ShardDataset([single], vocabulary=vocabulary,
                                    require_committed=True)
    try:
        assert [row.step for row in whole_dataset.rows] == [0, 1, 2, 3]
        for split_row, whole_row in zip(dataset.rows, whole_dataset.rows,
                                        strict=True):
            assert whole_row.outcome_soft == pytest.approx(split_row.outcome_soft)
            assert whole_row.advantage == pytest.approx(split_row.advantage)
            assert whole_row.outcome_advantage == pytest.approx(
                split_row.outcome_advantage)
    finally:
        whole_dataset.close()


def test_require_committed_refuses_a_self_bootstrapped_singleton(tmp_path):
    """A one-row non-terminal page whose boundary is its own distribution is not
    a committed transition: with ``require_committed=True`` it is refused rather
    than trained against a synthetic zero-reward self-bootstrap."""
    vocabulary = _frozen_vocabulary()
    probs = fixture_outcome_distribution()
    root = tmp_path / "bogus"
    root.mkdir()
    path = _write_episode_page(root, "bogus", [
        _episode_row(trajectory="uncommitted", step=0, terminal=False, reward=0.0,
                     boundary=probs, outcome=probs),
    ], vocabulary=vocabulary)
    with pytest.raises(Rl6RunnerError, match="uncommitted_synthetic_row"):
        Rl6ShardDataset([path], vocabulary=vocabulary, require_committed=True)
    # The legacy default keeps reading old shards; only the live dispatch is strict.
    legacy = Rl6ShardDataset([path], vocabulary=vocabulary)
    try:
        assert len(legacy) == 1
    finally:
        legacy.close()


def test_shard_dataset_derives_soft_td_targets_and_hard_terminal_labels(dataset):
    assert len(dataset) == 48
    assert dataset.page_count == 2
    terminal = [row for row in dataset.rows if row.terminal]
    td = [row for row in dataset.rows if not row.terminal]
    assert terminal and td
    for row in terminal:
        assert sum(row.outcome_soft) == pytest.approx(1.0)
        assert row.outcome_soft[row.outcome_class] == pytest.approx(1.0)
        assert row.outcome_class == 49  # the fixture's checked natural victory
    for row in td:
        assert sum(row.outcome_soft) == pytest.approx(1.0)
        assert max(row.outcome_soft) < 1.0  # a soft lambda target, not one-hot
    assert all(math.isfinite(row.advantage) for row in dataset.rows)
    assert dataset.advantage_stats["normalization"] == "by_combat"

    # t0 (combat, terminal), t1 (combat), t2 (noncombat): every mask has a row.
    prepared = dataset.batch(list(range(12)))
    batch, targets = prepared.batch, prepared.targets
    assert batch.batch_size == 12 and prepared.rows == 12
    assert targets.outcome_soft.shape == (12, 53)
    assert targets.terminal_mask.any() and targets.td_mask.any()
    assert targets.noncombat is not None
    assert bool(targets.noncombat.any()) and bool((~targets.noncombat).any())
    assert batch.text_ids is None  # the fixture has a complete vocabulary
    # Hard labels are legal at every row's public progress (TD placeholders too).
    from stpd.rl.rl6_heads import legal_outcome_mask_batch

    legal = legal_outcome_mask_batch(
        batch.ascension, batch.floor, batch.bosses_cleared, validate=True)
    assert bool(legal.gather(1, targets.outcome_classes[:, None])[:, 0].all())


def test_replay_buffer_b2_problem_weight_reaches_the_draw(dataset):
    buffer = Rl6ReplayBuffer(dataset.rows, problem_replay_weight=3.0, seed=5)
    slices = buffer.slice_weights()
    assert slices
    problem_mass = sum(
        mass for name, mass in slices.items() if name != "unmarked")
    assert problem_mass == pytest.approx(3.0 / 4.0, abs=0.02)
    sample = buffer.sample(4000)
    problem_rows = sum(dataset.rows[index].problem for index in sample)
    assert problem_rows / len(sample) == pytest.approx(problem_mass, abs=0.03)
    assert buffer.slice_weights() == slices


# ---------------------------------------------------------------------------
# live PPO step: EMA, telemetry, Cooling v2.1 head_lr, publication


def test_step_ppo_updates_model_and_ema_and_publishes_atomically(fixture_run, tmp_path):
    publish_dir = tmp_path / "weights"
    trainer = Rl6LiveTrainer(_config(fixture_run, publish_dir=publish_dir),
                             vocabulary=fixture_run.vocabulary)
    dataset = fixture_run.dataset()
    try:
        prepared = _consistent_batch(trainer, dataset, list(range(8)))
        before = {name: parameter.detach().clone()
                  for name, parameter in trainer.module.named_parameters()}
        ema_before = {name: parameter.detach().clone()
                      for name, parameter in trainer.ema.named_parameters()}
        telemetry = trainer.step_ppo(prepared)
    finally:
        dataset.close()
    assert telemetry["stepped"] is True
    for key in TELEMETRY_KEYS:
        assert key in telemetry, key
        assert math.isfinite(float(telemetry[key])) or key == "entropy_ratio", key
    assert telemetry["head_lr_decoupled"] is True
    assert telemetry["head_lr_at_step_zero"] == pytest.approx(
        trainer.config.train.head_lr)
    assert telemetry["policy_version"] == 1
    assert telemetry["ema_decay"] == pytest.approx(trainer.config.train.ema_decay)
    assert telemetry["rows_per_hour"] > 0.0
    assert telemetry["update_ms"] > 0.0
    assert 0.0 <= telemetry["clip_frac"] <= 1.0
    assert telemetry["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert any(not torch.equal(parameter.detach(), before[name])
               for name, parameter in trainer.module.named_parameters())
    decay = float(trainer.config.train.ema_decay)
    ema_parameters = dict(trainer.ema.named_parameters())
    model_parameters = dict(trainer.module.named_parameters())
    name = next(name for name in ema_parameters
                if not torch.equal(ema_parameters[name].detach(), ema_before[name]))
    expected = decay * ema_before[name] + (1.0 - decay) * model_parameters[name].detach()
    assert torch.allclose(ema_parameters[name].detach(), expected, atol=1e-7, rtol=0.0)
    assert any(not torch.equal(model_parameters[name].detach(),
                               ema_parameters[name].detach()) for name in model_parameters)

    record = trainer.publish()
    assert record["policy_version"] == 1
    assert (publish_dir / "latest.json").is_file()
    latest = trainer.publisher.latest()
    assert latest is not None and latest["policy_version"] == 1
    assert trainer.publisher.load_latest(expected=trainer.contract).policy_version == 1


def test_cooling_v21_head_lr_is_unscaled_at_step_zero_while_actor_warms(fixture_run):
    trainer = Rl6LiveTrainer(
        _config(fixture_run, warmup_steps=10), vocabulary=fixture_run.vocabulary)
    dataset = fixture_run.dataset()
    try:
        prepared = _consistent_batch(trainer, dataset, list(range(8)))
        telemetry = trainer.step_ppo(prepared)
    finally:
        dataset.close()
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(
        trainer.config.train.learning_rate / 10.0)
    assert trainer.optimizer.param_groups[1]["lr"] == pytest.approx(
        trainer.config.train.head_lr)
    assert telemetry["lr_actor"] == pytest.approx(
        trainer.config.train.learning_rate / 10.0)
    assert telemetry["lr_head"] == pytest.approx(trainer.config.train.head_lr)
    assert telemetry["head_lr_decoupled"] is True


def test_kl_gate_skips_the_step_without_touching_ema(fixture_run):
    trainer = Rl6LiveTrainer(
        _config(fixture_run, target_kl=1e-6), vocabulary=fixture_run.vocabulary)
    dataset = fixture_run.dataset()
    try:
        prepared = _consistent_batch(trainer, dataset, list(range(8)))
        # A shifted old_logprob guarantees a KL above the gate.
        shifted = replace(prepared.targets, old_logp=prepared.targets.old_logp - 0.5)
        before = {name: parameter.detach().clone()
                  for name, parameter in trainer.module.named_parameters()}
        ema_before = {name: parameter.detach().clone()
                      for name, parameter in trainer.ema.named_parameters()}
        telemetry = trainer.step_ppo(replace(prepared, targets=shifted))
    finally:
        dataset.close()
    assert telemetry["kl_gate_triggered"] is True
    assert telemetry["stepped"] is False
    assert trainer.optimizer_step == 0 and trainer.policy_version == 0
    # No successful optimizer step means no TD row may enter the rows/h
    # numerator, even though the micro-batch was decoded and evaluated.
    assert trainer.total_rows == 0
    launch = _fastchain("rl6_launch")
    assert launch.learner_successful_td_rows(
        {"mode": "ppo", "rows": trainer.total_rows}) == 0
    assert all(torch.equal(parameter.detach(), before[name])
               for name, parameter in trainer.module.named_parameters())
    assert all(torch.equal(parameter.detach(), ema_before[name])
               for name, parameter in trainer.ema.named_parameters())


# ---------------------------------------------------------------------------
# short policy distillation and the handoff into PPO


def _one_hot_teacher(batch, action: int = 1) -> torch.Tensor:
    probabilities = torch.zeros(batch.batch_size, batch.action_len)
    probabilities[:, action] = 1.0
    probabilities = probabilities.masked_fill(~batch.action_valid, 0.0)
    return probabilities / probabilities.sum(-1, keepdim=True)


def test_distillation_drives_kl_down_and_hands_off_via_checkpoint(fixture_run, tmp_path):
    train = Rl6TrainConfig(
        dataset_rows=8192, microbatch_rows=256, learning_rate=1e-4, head_lr=1e-4,
        target_kl=0.0, distill_temperature=2.0, value_coef=0.0, hp_coef=0.0)
    config = Rl6LiveConfig(model_arch="mfast_192", train=train, device="cpu",
                           publish_dir=str(tmp_path / "weights"))
    trainer = Rl6LiveTrainer(config, vocabulary=fixture_run.vocabulary)
    dataset = fixture_run.dataset()
    try:
        prepared = dataset.batch(list(range(16)))
        batch = prepared.batch
        teacher = _one_hot_teacher(batch, action=1)
        zero_mask = torch.zeros(batch.batch_size, dtype=torch.bool)
        kls: list[float] = []
        for _ in range(40):
            distill = Rl6DistillBatch(
                batch=batch, teacher_probs=teacher,
                outcome_targets=prepared.targets.outcome_classes,
                hp_targets=prepared.targets.hp_targets,
                outcome_mask=zero_mask, hp_mask=zero_mask, rows=prepared.rows)
            telemetry = trainer.step_distill(distill)
            kls.append(float(telemetry["student_kl"]))
            assert telemetry["stepped"] is True
        for previous, current in zip(kls[:-1], kls[1:], strict=True):
            assert current <= previous + 1e-9
        assert kls[-1] < 0.85 * kls[0]
        assert trainer.distill_rows == 40 * 16
        record = trainer.publish()
        checkpoint = trainer.publisher.load_latest(expected=trainer.contract)
    finally:
        dataset.close()
    assert record["policy_version"] == trainer.optimizer_step
    assert checkpoint is not None

    # Seamless handoff: the restored trainer continues the same counters and a
    # PPO step accepts the distilled policy without any conversion.
    probe = Rl6LiveTrainer(config, checkpoint=checkpoint,
                           vocabulary=fixture_run.vocabulary)
    assert probe.optimizer_step == trainer.optimizer_step
    assert probe.total_rows == trainer.total_rows
    assert probe.policy_version == trainer.policy_version
    dataset = fixture_run.dataset()
    try:
        prepared = _consistent_batch(probe, dataset, list(range(8)))
        telemetry = probe.step_ppo(prepared)
    finally:
        dataset.close()
    assert telemetry["stepped"] is True
    assert telemetry["policy_version"] == checkpoint.policy_version + 1
    assert not torch.equal(probe.module.state_dict()["score_head.0.weight"],
                           trainer.module.state_dict()["score_head.0.weight"])


def test_distillation_requires_a_teacher_bound_to_the_exact_catalog(fixture_run):
    trainer = Rl6LiveTrainer(_config(fixture_run, microbatch_rows=8),
                             vocabulary=fixture_run.vocabulary)
    dataset = fixture_run.dataset()
    try:
        with pytest.raises(Rl6RunnerError, match="rl6_teacher_required"):
            trainer.run_distillation(dataset=dataset, rows=8)
        with pytest.raises(Rl6RunnerError, match="rl6_teacher_catalog_mismatch"):
            trainer.run_distillation(
                dataset=dataset, rows=8,
                teacher=lambda rows, batch: [
                    Rl6TeacherSample(catalog_len=3, action=0) for _ in rows])
        catalog_len, digest = dataset.catalog(0)
        wrong_digest = "f" * 64 if digest != "f" * 64 else "e" * 64
        with pytest.raises(Rl6RunnerError, match="catalog_digest_mismatch"):
            trainer.run_distillation(
                dataset=dataset, rows=8,
                teacher=lambda rows, batch: [
                    Rl6TeacherSample(catalog_len=catalog_len, action=0,
                                     catalog_digest=wrong_digest) for _ in rows])
        assert trainer.optimizer_step == 0
    finally:
        dataset.close()


# ---------------------------------------------------------------------------
# dispatch hooks


def test_rl6_dispatch_is_opt_in_and_keeps_rl5_defaults():
    assert rl6_dispatch_requested(SimpleNamespace()) is False
    assert rl6_dispatch_requested(SimpleNamespace(), {}) is False
    assert rl6_dispatch_requested(SimpleNamespace(), {"model_family": "mstd"}) is False
    assert rl6_dispatch_requested(SimpleNamespace(model_family=RL6_MODEL_FAMILY)) is True
    assert rl6_dispatch_requested(SimpleNamespace(), {"rl6_mode": True}) is True
    assert rl6_dispatch_requested(SimpleNamespace(), {"rl6": {"mode": "rl6_mfast"}}) is True
    assert rl6_dispatch_requested(
        SimpleNamespace(), {"rl6": {"model_family": RL6_MODEL_FAMILY}}) is True
    with pytest.raises(Exception, match="unsupported_rl6_mode"):
        rl6_dispatch_requested(SimpleNamespace(), {"rl6_mode": "unknown"})

    assert sgd_rl6_dispatch_requested({}) is False
    assert sgd_rl6_dispatch_requested({"model": {"family": "mstd"}}) is False
    assert sgd_rl6_dispatch_requested({"model_family": RL6_MODEL_FAMILY}) is True
    assert sgd_rl6_dispatch_requested({"rl6_mode": True}) is True
    assert sgd_rl6_dispatch_requested({"model": {"family": RL6_MODEL_FAMILY}}) is True


def test_segment_learner_dispatches_rl6_before_building_rl5_state(fixture_run, tmp_path):
    dataplane = {"rl6": {"mode": RL6_MODEL_FAMILY, "model_arch": "mfast_192",
                         "shard_root": str(fixture_run.root), "entry": "ppo"}}
    config = SimpleNamespace(rl6_mode=True, device="cpu", seed=2, threads=1,
                             lr=3.0e-4, wall_seconds=0.0)
    learner = SegmentLearner(config, tmp_path,
                             SegmentLearnerIO(None, None, dataplane=dataplane))
    assert learner.rl6_dispatch is not None
    assert learner.rl6_configured["model_family"] == RL6_MODEL_FAMILY
    summary = learner.run(initialize_only=True)
    assert summary["mode"] == "initialize_only"
    assert summary["model_arch"] == "mfast_192"
    assert (tmp_path / "learner-summary.json").is_file()

    without_root = SegmentLearnerIO(None, None, dataplane={"rl6": {"mode": "rl6"}})
    with pytest.raises(Exception, match="shard_root"):
        SegmentLearner(config, tmp_path, without_root)
    with_sgd = SegmentLearnerIO(None, None, dataplane={
        "rl6": {"mode": "rl6", "shard_root": str(fixture_run.root)},
        "sgd_process": True})
    with pytest.raises(Exception, match="owns_its_own_ddp_loop"):
        SegmentLearner(config, tmp_path, with_sgd)


def test_run_learner_live_directory_ingests_growing_shards_and_publishes(tmp_path):
    """BLOCKER 2: the live loop rescans the shard directory, defers an uncommitted
    page, then ingests the terminal continuation exactly once and publishes."""
    vocabulary = _frozen_vocabulary()
    probs = fixture_outcome_distribution()
    shard_root = tmp_path / "live-shards"
    shard_root.mkdir()
    _write_episode_page(shard_root, "0", [
        _episode_row(trajectory="live", step=0, terminal=False, reward=0.0,
                     boundary=probs, outcome=probs),
    ], vocabulary=vocabulary)
    work = tmp_path / "work"
    work.mkdir()
    dataplane = {"rl6": {
        "mode": RL6_MODEL_FAMILY, "model_arch": "mfast_192",
        "shard_root": str(shard_root), "entry": "ppo",
        "microbatch_rows": 1, "steps": 2, "poll_seconds": 0.01,
        "publish_every": 1, "target_kl": 0.0,
        "vocab_path": str(ROOT / RL6_DEFAULT_VOCAB_PATH),
    }}
    config = SimpleNamespace(rl6_mode=True, device="cpu", seed=2, threads=1,
                             lr=3.0e-4, wall_seconds=60.0)
    failures: list[str] = []

    def grow() -> None:
        try:
            time.sleep(0.25)
            _write_episode_page(shard_root, "1", [
                _episode_row(trajectory="live", step=1, terminal=True, reward=1.0),
            ], vocabulary=vocabulary)
        except Exception:  # pragma: no cover - thread failure is reported below
            failures.append(traceback.format_exc())

    writer = threading.Thread(target=grow)
    writer.start()
    try:
        summary = run_learner(
            config, work, SimpleNamespace(dataplane=dataplane))
    finally:
        writer.join(30.0)
    assert not writer.is_alive()
    assert failures == []
    assert summary["mode"] == "ppo"
    assert summary["steps"] == 2
    assert summary["live_shards"]["pages_consumed"] == 2
    assert summary["live_shards"]["dedupe_key"] == "page_id"
    assert summary["policy_version"] == 2
    assert (work / "rl6-publish" / "latest.json").is_file()
    assert (work / "learner-summary.json").is_file()


def test_run_learner_distills_with_a_real_teacher_then_hands_off_to_ppo(tmp_path):
    """MAJOR 6: no catalog-index fallback; a real teacher runs the 5M-style
    warm-start and the same trainer state continues into live PPO."""
    fixture = write_fixture_run(tmp_path / "shards", rows=8, page_size=8,
                                trajectory_rows=4, policy_version=1)
    vocab_path = str(ROOT / RL6_DEFAULT_VOCAB_PATH)
    work = tmp_path / "work"
    work.mkdir()
    rl6 = {
        "mode": RL6_MODEL_FAMILY, "model_arch": "mfast_192",
        "shard_root": str(fixture.root), "entry": "distill_5m",
        "microbatch_rows": 4, "distill_rows": 4, "ppo_steps": 1,
        "poll_seconds": 0.01, "publish_every": 1, "target_kl": 0.0,
        "vocab_path": vocab_path,
    }
    config = SimpleNamespace(rl6_mode=True, device="cpu", seed=2, threads=1,
                             lr=3.0e-4, wall_seconds=60.0)
    io = SimpleNamespace(dataplane={"rl6": rl6})
    with pytest.raises(Rl6RunnerError, match="rl6_teacher_required"):
        run_learner(config, work, io)

    def teacher(rows, batch):
        del batch
        return [Rl6TeacherSample(catalog_len=4, action=1) for _ in rows]

    rl6 = dict(rl6, teacher=teacher)
    summary = run_learner(config, work, SimpleNamespace(dataplane={"rl6": rl6}))
    assert summary["mode"] == "distill_then_ppo"
    assert summary["distillation"]["rows"] == 4
    assert summary["distillation"]["steps"] == 1
    assert summary["handoff"]["verified"] is True
    assert summary["ppo"]["steps"] == 1
    assert summary["policy_version"] > summary["distillation"]["policy_version"]
    assert summary["published_version"] >= summary["policy_version"]
    latest = json.loads((work / "rl6-publish" / "latest.json").read_text())
    assert latest["vocab_digest"] == fixture.vocabulary.digest


# ---------------------------------------------------------------------------
# Friday profile and benchmark harness


def test_rl6_100m_profile_is_portable_and_pins_the_hard_targets():
    raw = PROFILE.read_text()
    data = tomllib.loads(raw)
    assert data["schema"] == "spireagent/friday-fastchain-profile-1"
    assert data["base"] == "rl5-fastchain.toml"
    rl6 = data["rl6"]
    assert rl6["schema"] == "spireagent/friday-fastchain-rl6-profile-1"
    assert rl6["mode"] == "rl6_mfast" and rl6["model_family"] == "rl6_mfast"
    assert rl6["layout"] == "1i+2t"
    assert rl6["primary_model"] == "mfast_256"
    assert rl6["fallback_model"] == "mfast_192"
    assert rl6["batch_rows"] == 16384
    assert rl6["microbatch_rows"] == 256
    assert rl6["dataset_steps"] == [8192, 16384, 32768]
    assert rl6["gradient_accumulation"] is True
    assert rl6["strict_fp32_score_head"] is True
    assert rl6["entropy_normalization"] == "ln_k"
    assert rl6["noncombat_log_barrier"] == pytest.approx(0.005)
    assert rl6["clip"] == pytest.approx(0.20)
    assert rl6["advantage_norm"] == "by_combat"
    assert rl6["combat_end_kappa"] == pytest.approx(0.5)
    assert rl6["ema_kl"] == pytest.approx(0.0)
    assert rl6["head_lr"] == pytest.approx(1.0e-3)
    assert rl6["head_lr_decoupled"] is True
    assert rl6["outcome_classes"] == 53
    assert rl6["ascensions"] == "A0-A10"
    assert rl6["soft_td"] is True and rl6["discrete_lambda_targets"] is True
    assert rl6["white_paper_from_scratch"] is True
    assert rl6["distillation_enabled"] is True
    assert rl6["distill_rows"] == 5_000_000
    assert rl6["target_roofline_pct"] == pytest.approx(80.0)
    assert rl6["reference_rows_per_hour"] == 100_000_000
    assert rl6["reference_is_baseline_only"] is True
    assert rl6["target_env_core_ms"] == pytest.approx(5.0)
    assert rl6["continue_past_80_if_high_roi"] is True
    assert rl6["entry"] == "ppo"
    assert rl6["vocab_path"] == "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
    # No hostname, IP or absolute path in the portable profile.
    assert not re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", raw)
    assert not re.search(r"(/Users/|/home/|/mnt/|[A-Za-z]:\\\\)", raw)
    assert not re.search(r"(password|secret|api[_-]?key)\s*=", raw, re.IGNORECASE)
    assert "site.example.toml" in raw  # the site-override pattern is documented

    sys.path.insert(0, str(FASTCHAIN))
    try:
        import run_profile

        profile = run_profile.load_profile(PROFILE)
        assert "rl6" in profile
        rl6_profile = profile["rl6"]["value"]
        assert rl6_profile["schema"] == "spireagent/friday-fastchain-rl6-profile-1"
        assert rl6_profile["entry"] == "ppo"
        assert rl6_profile["model"] == "mfast_256"
        assert rl6_profile["vocab_path"] == RL6_DEFAULT_VOCAB_PATH
        assert rl6_profile["distill_rows"] == 5_000_000
        overridden = run_profile.load_profile(
            PROFILE, ["rl6.entry=distill_5m", "rl6.model=mfast_192",
                      "rl6.vocab_path=components/direct-host/fixtures/other.json"])
        assert overridden["rl6"]["value"]["entry"] == "distill_5m"
        assert overridden["rl6"]["value"]["model"] == "mfast_192"
        assert overridden["rl6"]["value"]["vocab_path"].endswith("other.json")
        assert overridden["rl6"]["overridden_from"]["entry"] == "ppo"
        assert overridden["rl6"]["overridden_from"]["model"] == "mfast_256"
        with pytest.raises(run_profile.ProfileError, match="rl6.entry"):
            run_profile.load_profile(PROFILE, ["rl6.entry=not_an_entry"])
        with pytest.raises(run_profile.ProfileError, match="unknown rl6 key"):
            run_profile.load_profile(PROFILE, ["rl6.no_such_key=1"])
        measured = run_profile.load_profile(
            PROFILE, ["rl6.nic_interface=eth0",
                      "rl6.ncu_dram_json=/scratch/USER/ncu.json"])
        assert measured["rl6"]["value"]["nic_interface"] == "eth0"
        assert measured["rl6"]["value"]["ncu_dram_json"].endswith("ncu.json")
    finally:
        sys.path.remove(str(FASTCHAIN))
    assert profile["score_head_fp32"]["value"] is True
    assert profile["score_head_fp32"]["default"] is False


def test_friday_benchmark_cpu_all_emits_roofline_json_and_markdown(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    output = tmp_path / "bench"
    completed = subprocess.run(
        [sys.executable, str(BENCHMARK), "--mode", "all", "--device", "cpu",
         "--model", "mfast_192", "--rows", "8", "--train-steps", "1",
         "--output-dir", str(output), "--allow-projected-exit-zero"],
        capture_output=True, text=True, env=env, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["schema"] == "stpd/rl6-benchmark-1"
    assert summary["passed"] is False
    assert summary["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    report = json.loads((output / "rl6-benchmark.json").read_text())
    assert report["schema"] == "stpd/rl6-benchmark-1"
    assert report["passed"] is False
    assert report["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert report["targets"]["target_roofline_pct"] == pytest.approx(80.0)
    assert report["targets"]["reference_rows_per_hour"] == pytest.approx(1e8)
    assert report["targets"]["reference_is_baseline_only"] is True
    assert report["targets"]["continue_past_80_if_high_roi"] is True
    assert set(report["gates"]) == {
        "gate1_inference", "gate2_training", "gate3_roofline"}
    gate1 = report["gates"]["gate1_inference"]
    assert gate1["eager_graph_parity"]["passed"] is True
    assert gate1["eager_graph_parity"]["max_abs_logp_delta"] <= 1e-4
    assert gate1["rows_per_hour"] > 0
    assert gate1["queue_bounded_rows_per_hour"] > 0
    assert gate1["compute_util_pct"] >= 0 and gate1["hbm_util_pct"] >= 0
    # MFU uses the measured 128x32 fixture bucket, never the 128x64 constant.
    assert (gate1["scene_len"], gate1["action_len"]) == (128, 32)
    config = model_config_for_arch("mfast_192")
    expected_fwd = float(estimate_flops_per_row(config, 128, 32))
    assert gate1["computing_flops_per_row"] == pytest.approx(expected_fwd)
    assert gate1["compute_util_pct"] == pytest.approx(
        100.0 * gate1["rows_per_second"] * expected_fwd / (312.0e12))
    assert gate1["hbm_evidence"]["kind"] == "analytical_estimate"
    assert gate1["hbm_evidence"]["admitted"] is False
    gate2 = report["gates"]["gate2_training"]
    for key in ("decode_ms", "h2d_ms", "fwd_bwd_ms", "allreduce_ms",
                "snapshot_ms", "opt_ms"):
        assert key in gate2["step_breakdown_ms"]
    assert gate2["mfu_pct"] >= 0 and gate2["hbm_util_pct"] >= 0
    assert (gate2["scene_len"], gate2["action_len"]) == (128, 32)
    assert gate2["computing_flops_per_row"] == pytest.approx(3.0 * expected_fwd)
    assert gate2["hbm_evidence"]["kind"] == "analytical_estimate"
    assert gate2["hbm_evidence"]["admitted"] is False
    assert gate2["optimizer_rows_per_step"] == 16384
    gate3 = report["gates"]["gate3_roofline"]
    assert gate3["layout"] == "1i+2t"
    assert gate3["reference_is_baseline_only"] is True
    assert gate3["reference_rows_per_hour"] == pytest.approx(1e8)
    assert gate3["target_roofline_pct"] == pytest.approx(80.0)
    assert set(gate3["bounds"]) == {"compute", "hbm", "ethernet", "env_cpu"}
    assert gate3["tightest_bound"] in gate3["bounds"]
    assert gate3["tightest_util_pct"] == pytest.approx(
        gate3["bounds"][gate3["tightest_bound"]]["util_pct"])
    assert gate3["gap_to_target_pct"] == pytest.approx(
        80.0 - gate3["hardware_roofline_util_pct"])
    assert gate3["system_rows_per_hour"] > 0
    assert gate3["next_bottleneck_headroom"]
    assert gate3["recommendations"]
    assert gate3["passed"] is False
    assert gate3["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert gate3["admission"]["missing"]
    assert gate3["bounds"]["hbm"]["evidence"] == "analytical_estimate"
    assert report["roofline_model"]["hardware"] == "a100"
    assert report["roofline_model"]["bf16_tflops"] == pytest.approx(312.0)
    for arch, values in report["roofline_model"]["flops_per_row"].items():
        assert values["fwd"] > 0 and values["fwd_bwd"] > values["fwd"], arch
    markdown = (output / "rl6-benchmark.md").read_text()
    assert "Gate 3 - 1i+2t Roofline audit" in markdown
    assert "reference milestone" in markdown
    assert "PROJECTED_ONLY_NOT_ADMITTED" in markdown


def test_system_gate_never_admits_codex_synthetic_projection():
    """The exact trap: 50k synthetic inference + 25k single-rank training was
    doubled to 50k and reported as an 82.24% Env-CPU pass with zero measurements.
    It must now stay projected-only and fail."""
    benchmark = _fastchain("rl6_benchmark")
    inference = {
        "model_arch": "mfast_256", "rows_per_second": 50_000.0,
        "rows_per_hour": 50_000.0 * 3600.0,
        "computing_flops_per_row": 1.437e9,
        "inference_bytes_per_row": 1.0e6, "admitted_bytes_per_row": 1.0e6,
        "wire_bytes_per_row": 4096.0,
        "evidence_kind": "synthetic_cpu_projection",
        "hbm_evidence": {"kind": "analytical_estimate", "admitted": False},
    }
    training = {
        "model_arch": "mfast_256", "rows_per_second": 25_000.0,
        "rows_per_hour": 25_000.0 * 3600.0, "world_size": 1,
        "ddp_active": False, "computing_flops_per_row": 4.311e9,
        "training_bytes_per_row": 1.0e7, "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "synthetic_cpu_projection",
        "hbm_evidence": {"kind": "analytical_estimate", "admitted": False},
    }
    profile = {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 304.0, "target_env_core_ms": 5.0,
        "continue_past_80_if_high_roi": True, "fallback_model": "mfast_192",
        "wire_bytes_per_row": 4096.0,
    }
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile)
    # The old code reached 82.24% here; synthetic evidence can never pass now.
    assert report["tightest_bound"] == "env_cpu"
    assert report["tightest_util_pct"] > 80.0
    assert report["passed"] is False
    assert report["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert report["admission"]["admitted"] is False
    assert "training gate did not measure a real multi-rank run" in \
        report["admission"]["reasons"]

    # Even a claimed evidence kind with missing measurements stays refused.
    claimed = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile,
        evidence={"kind": "measured_concurrent_1i2t",
                  "committed_rows_per_second": 50_000.0})
    assert claimed["passed"] is False
    assert claimed["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert "env_core_ms" in claimed["admission"]["missing"]
    assert "successful_optimizer_td_rows" in claimed["admission"]["missing"]


def test_training_hbm_accounting_is_fused_and_optimizer_once_per_step():
    benchmark = _fastchain("rl6_benchmark")
    config = model_config_for_arch("mfast_192")
    fused = benchmark._activation_bytes_per_row(config, 128, 32)
    materialized = benchmark._activation_bytes_per_row(
        config, 128, 32, fused_attention=False)
    assert fused < materialized  # no L x L attention matrix in HBM
    model_bytes = 20_000_000
    micro = benchmark._training_bytes_per_row(
        config, model_bytes, 256, 128, 32, rows_per_optimizer_step=256)
    step = benchmark._training_bytes_per_row(
        config, model_bytes, 256, 128, 32, rows_per_optimizer_step=16384)
    assert micro > step
    # The only difference is optimizer traffic charged once per optimizer step.
    assert micro - step == pytest.approx(
        6.0 * model_bytes * (1.0 / 256.0 - 1.0 / 16384.0))


def test_system_gate_admits_only_a_fully_measured_concurrent_run():
    benchmark = _fastchain("rl6_benchmark")
    inference = {
        "model_arch": "mfast_256", "rows_per_second": 120_000.0,
        "rows_per_hour": 120_000.0 * 3600.0,
        "computing_flops_per_row": 1.437e9,
        "inference_bytes_per_row": 1.0e6, "admitted_bytes_per_row": 1.0e6,
        "wire_bytes_per_row": 4096.0, "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    training = {
        "model_arch": "mfast_256", "rows_per_second": 60_000.0,
        "rows_per_hour": 60_000.0 * 3600.0, "world_size": 2,
        "ddp_active": True, "computing_flops_per_row": 4.311e9,
        "training_bytes_per_row": 1.0e7, "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    profile = {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 304.0, "target_env_core_ms": 5.0,
        "continue_past_80_if_high_roi": True, "fallback_model": "mfast_192",
        "wire_bytes_per_row": 4096.0,
    }
    evidence = {
        "kind": "measured_concurrent_1i2t",
        "window_seconds": 60.0,
        "successful_optimizer_td_rows": 120_000 * 60,
        "successful_optimizer_td_rows_per_second": 120_000.0,
        "commit_ack_delivered": 120_000 * 60,
        "commit_ack_per_s": 120_000.0,
        "committed_rows_per_second": 120_000.0,
        "env_core_ms": 0.1,
        "env_cpu_source": "proc_stat_worker_cpu",
        "env_cores": 304,
        "nic_counter_source": "sysfs_delta",
        "nic_peak_dir_bytes_per_s": 120_000.0 * 4096.0,
        "nic_rx_bytes_per_s": 120_000.0 * 4096.0,
        "nic_tx_bytes_per_s": 1.0e6,
        "ethernet_bytes_per_second": 120_000.0 * 4096.0,
        "training_rows_per_second": 120_000.0,
    }
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile, evidence=evidence)
    assert report["passed"] is True
    assert report["verdict"] == "ADMITTED"
    assert report["admission"]["admitted"] is True
    assert report["admission"]["hbm_counters"] is True
    assert report["admission"]["env_cpu_counters"] is True
    assert report["admission"]["nic_counters"] is True
    assert report["bounds"]["env_cpu"]["evidence"] == "measured_env_core_ms"
    assert report["bounds"]["hbm"]["evidence"] == "measured_ncu_dram"
    assert report["bounds"]["ethernet"]["evidence"] == "measured_10gbe_sysfs"
    assert report["hardware_roofline_util_pct"] >= 80.0
    assert report["env_cpu_util_pct"] < 80.0
    assert report["system_rows_per_hour"] == pytest.approx(120_000.0 * 3600.0)
    assert report["successful_optimizer_td_rows"] == 120_000 * 60
    assert report["commit_ack_delivered"] == 120_000 * 60
    assert report["commit_ack_rows_per_hour"] == pytest.approx(120_000.0 * 3600.0)
    assert report["td_conversion_ratio"] == pytest.approx(1.0)


def test_benchmark_cli_exits_nonzero_when_the_gate_is_not_admitted(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    output = tmp_path / "bench"
    completed = subprocess.run(
        [sys.executable, str(BENCHMARK), "--mode", "train", "--device", "cpu",
         "--model", "mfast_192", "--rows", "2", "--train-steps", "1",
         "--output-dir", str(output)],
        capture_output=True, text=True, env=env, timeout=600, check=False)
    assert completed.returncode == 1, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["passed"] is False
    report = json.loads((output / "rl6-benchmark.json").read_text())
    assert report["passed"] is False
    assert report["gates"]["gate2_training"]["passed"] is False
    assert report["gates"]["gate2_training"]["hbm_evidence"]["admitted"] is False


# ---------------------------------------------------------------------------
# synchronized two-rank KL gate (zero NCCL/gloo hang)


def _ddp_kl_worker(rank: int, fixture_root: str, init_file: str, messages) -> None:
    import torch.distributed as dist

    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = _frozen_vocabulary()
        dataset = Rl6ShardDataset(fixture_root, vocabulary=vocabulary)
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=4, target_kl=0.03,
                                 learning_rate=1.0e-4, head_lr=1.0e-4),
            device="cpu", seed=5, world_size=2, rank=rank, backend="gloo")
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        try:
            prepared = dataset.batch([rank * 4 + offset for offset in range(4)])
            with torch.no_grad():
                output = trainer.module(prepared.batch)
            logp = output.scores.float().masked_fill(
                ~prepared.batch.action_valid, -torch.inf).log_softmax(-1)
            actions = prepared.targets.actions.long()
            old_logp = logp.gather(1, actions[:, None])[:, 0]
            if rank == 1:
                # Deliberately put rank 1 above target_kl while rank 0 stays near 0.
                old_logp = old_logp - 1.0
            prepared = replace(
                prepared, targets=replace(prepared.targets, old_logp=old_logp))
            telemetry = trainer.step_ppo(prepared)
            messages.put({
                "rank": rank,
                "error": None,
                "kl_gate_triggered": telemetry["kl_gate_triggered"],
                "stepped": telemetry["stepped"],
                "approx_kl": telemetry["approx_kl"],
                "kl_synchronized": telemetry["kl_synchronized"],
                "policy_rows": telemetry["policy_rows"],
            })
        finally:
            dataset.close()
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_kl_gate_makes_one_synchronized_skip_decision(tmp_path):
    """BLOCKER 3: rank 0 KL < target while rank 1 KL > target.  Both ranks must
    all-reduce before the gate and return the same skip without entering a
    mismatched DDP backward (the old code hung here)."""
    fixture = write_fixture_run(tmp_path / "ddp", rows=8, page_size=8,
                                trajectory_rows=4, policy_version=1)
    init_file = tmp_path / "ddp-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _ddp_kl_worker,
        args=(str(fixture.root), str(init_file), messages),
        nprocs=2, start_method="spawn", join=False).processes
    deadline = time.monotonic() + 300.0
    while any(process.is_alive() for process in processes) \
            and time.monotonic() < deadline:
        time.sleep(0.2)
    alive = [process for process in processes if process.is_alive()]
    if alive:
        for process in alive:
            process.terminate()
        for process in processes:
            process.join(10.0)
        pytest.fail("two-rank gloo KL gate hung instead of synchronizing")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=30.0))
        except Exception:  # pragma: no cover - a crashed worker is a failure
            pytest.fail("a DDP rank exited without reporting its KL decision")
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    assert sorted(result["rank"] for result in results) == [0, 1]
    for result in results:
        assert result["kl_gate_triggered"] is True
        assert result["stepped"] is False
        assert result["kl_synchronized"] is True
        assert result["policy_rows"] == pytest.approx(8.0)
    assert results[0]["approx_kl"] == pytest.approx(results[1]["approx_kl"])
    assert results[0]["approx_kl"] > 0.03


def test_cpu_saturation_alone_can_never_pass_the_hardware_roofline_gate():
    """64 cores at 95% with the GPU at 20% (20M rows/h) is CPU_STARVING_GPU.

    The Env-CPU bound is a supply diagnostic only: it may be the tightest bound,
    but a saturating CPU cannot stand in for the GPU/NIC hardware Roofline.
    """
    benchmark = _fastchain("rl6_benchmark")
    rate = 20_000_000.0 / 3600.0  # 20M successful TD rows/h
    hardware_capacity = rate / 0.20
    core_ms = 0.95 * 64.0 * 1000.0 / rate
    inference = {
        "model_arch": "mfast_256", "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0,
        "computing_flops_per_row": 312.0e12 / hardware_capacity,
        "inference_bytes_per_row": 1.0e6, "admitted_bytes_per_row": 1.0e6,
        "wire_bytes_per_row": 4096.0, "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    training = {
        "model_arch": "mfast_256", "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0, "world_size": 2,
        "ddp_active": True,
        "computing_flops_per_row": 2.0 * 312.0e12 / hardware_capacity,
        "training_bytes_per_row": 1.0e7, "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    profile = {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 64.0, "target_env_core_ms": 5.0,
        "continue_past_80_if_high_roi": True, "fallback_model": "mfast_192",
        "wire_bytes_per_row": 4096.0,
    }
    evidence = {
        "kind": "measured_concurrent_1i2t",
        "window_seconds": 3600.0,
        "successful_optimizer_td_rows": 20_000_000,
        "successful_optimizer_td_rows_per_second": rate,
        "commit_ack_delivered": 20_000_000,
        "commit_ack_per_s": rate,
        "committed_rows_per_second": rate,
        "env_core_ms": core_ms,
        "env_cpu_source": "proc_stat_worker_cpu",
        "env_cores": 64,
        "nic_counter_source": "sysfs_delta",
        "nic_peak_dir_bytes_per_s": rate * 4096.0 * 1.2,
        "nic_rx_bytes_per_s": rate * 4096.0 * 1.2,
        "nic_tx_bytes_per_s": 1.0e6,
        "training_rows_per_second": rate,
    }
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile, evidence=evidence)
    assert report["passed"] is False
    assert report["verdict"] == "CPU_STARVING_GPU"
    assert report["hardware_roofline_util_pct"] == pytest.approx(20.0)
    assert report["env_cpu_util_pct"] == pytest.approx(95.0)
    assert report["tightest_bound"] == "env_cpu"
    assert report["hardware_tightest_bound"] == "gpu_compute_mfu_pct"
    starvation = report["cpu_starvation"]
    assert starvation["detected"] is True
    # 80% of the GPU capacity needs 243.2 cores at the measured 10.944 ms/CPU-request;
    # 64 are installed, so 180 whole additional cores are required.
    assert starvation["required_fast_cores"] == pytest.approx(243.2, abs=0.01)
    assert starvation["additional_fast_cores_ceil"] == 180
    assert starvation["target_env_core_ms_at_current_cores"] == pytest.approx(
        2.88, abs=0.001)
    assert any("CPU_STARVING_GPU" in item for item in report["recommendations"])


def test_fully_measured_hardware_roofline_at_83pct_passes_180m_rows_per_hour():
    """A real 1i+2t run with 83% GPU compute/HBM, ncu + /sys NIC + /proc CPU and
    180M rows/h clears both the hardware ≥80% gate and the 100M reference floor."""
    benchmark = _fastchain("rl6_benchmark")
    rate = 180_000_000.0 / 3600.0  # 180M successful TD rows/h
    hardware_capacity = rate / 0.83
    inference = {
        "model_arch": "mfast_256", "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0,
        "computing_flops_per_row": 312.0e12 / hardware_capacity,
        "inference_bytes_per_row": 1.0e6, "admitted_bytes_per_row": 1.0e6,
        "wire_bytes_per_row": 4096.0, "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    training = {
        "model_arch": "mfast_256", "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0, "world_size": 2,
        "ddp_active": True,
        "computing_flops_per_row": 2.0 * 312.0e12 / hardware_capacity,
        "training_bytes_per_row": 1.0e7, "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    profile = {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 304.0, "target_env_core_ms": 5.0,
        "continue_past_80_if_high_roi": True, "fallback_model": "mfast_192",
        "wire_bytes_per_row": 4096.0,
    }
    nic_peak = rate * 4096.0 * 1.1
    evidence = {
        "kind": "measured_concurrent_1i2t",
        "window_seconds": 3600.0,
        "successful_optimizer_td_rows": 180_000_000,
        "successful_optimizer_td_rows_per_second": rate,
        "commit_ack_delivered": 180_000_000,
        "commit_ack_per_s": rate,
        "committed_rows_per_second": rate,
        "env_core_ms": 0.5,
        "env_cpu_source": "proc_stat_worker_cpu",
        "env_cores": 304,
        "nic_interface": "eth0",
        "nic_counter_source": "sysfs_delta",
        "nic_peak_dir_bytes_per_s": nic_peak,
        "nic_rx_bytes_per_s": nic_peak,
        "nic_tx_bytes_per_s": 1.0e6,
        "training_rows_per_second": rate,
    }
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile, evidence=evidence)
    assert report["passed"] is True
    assert report["verdict"] == "ADMITTED"
    assert report["hardware_roofline_util_pct"] == pytest.approx(83.0)
    assert report["hardware_tightest_bound"] == "gpu_compute_mfu_pct"
    assert report["gpu_hbm_ncu_util_pct"] is not None
    assert report["nic_10gbe_util_pct"] == pytest.approx(100.0 * nic_peak / 1.25e9)
    assert report["system_rows_per_hour"] == pytest.approx(180_000_000.0)
    assert report["reference_cleared"] is True
    assert report["env_cpu_util_pct"] < 80.0
    assert report["cpu_starving_gpu"] is False
    assert report["admission"]["env_cpu_counters"] is True
    assert report["admission"]["nic_counters"] is True

    # A run at 83% of a smaller hardware bound but below 100M rows/h must not
    # pass either: clearing the Roofline percentage is not enough on its own.
    slow_rate = 20_000_000.0 / 3600.0
    slow_capacity = slow_rate / 0.83
    slow_inference = dict(
        inference, rows_per_second=slow_rate, rows_per_hour=slow_rate * 3600.0,
        computing_flops_per_row=312.0e12 / slow_capacity)
    slow_training = dict(
        training, rows_per_second=slow_rate, rows_per_hour=slow_rate * 3600.0,
        computing_flops_per_row=2.0 * 312.0e12 / slow_capacity)
    slow_nic = slow_rate * 4096.0 * 1.1
    slow_evidence = {
        **evidence,
        "window_seconds": 3600.0,
        "successful_optimizer_td_rows": 20_000_000,
        "successful_optimizer_td_rows_per_second": slow_rate,
        "commit_ack_delivered": 20_000_000,
        "commit_ack_per_s": slow_rate,
        "committed_rows_per_second": slow_rate,
        "nic_peak_dir_bytes_per_s": slow_nic,
        "nic_rx_bytes_per_s": slow_nic,
        "training_rows_per_second": slow_rate,
    }
    slow = benchmark.run_system_gate(
        inference=slow_inference, training=slow_training, profile=profile,
        evidence=slow_evidence)
    assert slow["hardware_roofline_util_pct"] == pytest.approx(83.0)
    assert slow["passed"] is False
    assert slow["verdict"] == "REFERENCE_BASELINE_NOT_CLEARED"
    assert slow["reference_cleared"] is False


def test_high_commit_ack_but_low_successful_td_fails_the_100m_reference():
    """Codex report.md:41: CommitAck/s must not stand in for successful TD rows.

    A measured run can deliver 120M CommitAck rows/h while KL skips / failed
    optimizer steps leave only 60M successful TD rows/h.  The system numerator
    is the TD count, so the 100M reference floor is not cleared even though the
    hardware Roofline is above 80%.
    """
    benchmark = _fastchain("rl6_benchmark")
    td_rate = 60_000_000.0 / 3600.0
    commit_rate = 120_000_000.0 / 3600.0
    hardware_capacity = td_rate / 0.83
    inference = {
        "model_arch": "mfast_256", "rows_per_second": commit_rate,
        "rows_per_hour": commit_rate * 3600.0,
        "computing_flops_per_row": 312.0e12 / hardware_capacity,
        "inference_bytes_per_row": 1.0e6, "admitted_bytes_per_row": 1.0e6,
        "wire_bytes_per_row": 4096.0, "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    training = {
        "model_arch": "mfast_256", "rows_per_second": commit_rate,
        "rows_per_hour": commit_rate * 3600.0, "world_size": 2,
        "ddp_active": True,
        "computing_flops_per_row": 2.0 * 312.0e12 / hardware_capacity,
        "training_bytes_per_row": 1.0e7, "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "measured_ncu_dram", "admitted": True},
    }
    profile = {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 304.0, "target_env_core_ms": 5.0,
        "continue_past_80_if_high_roi": True, "fallback_model": "mfast_192",
        "wire_bytes_per_row": 4096.0,
    }
    nic_peak = commit_rate * 4096.0 * 1.1
    evidence = {
        "kind": "measured_concurrent_1i2t",
        "window_seconds": 3600.0,
        "successful_optimizer_td_rows": 60_000_000,
        "successful_optimizer_td_rows_per_second": td_rate,
        "commit_ack_delivered": 120_000_000,
        "commit_ack_per_s": commit_rate,
        "committed_rows_per_second": commit_rate,
        "env_core_ms": 0.5,
        "env_cpu_source": "proc_stat_worker_cpu",
        "env_cores": 304,
        "nic_interface": "eth0",
        "nic_counter_source": "sysfs_delta",
        "nic_peak_dir_bytes_per_s": nic_peak,
        "nic_rx_bytes_per_s": nic_peak,
        "nic_tx_bytes_per_s": 1.0e6,
        "training_rows_per_second": commit_rate,
    }
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile, evidence=evidence)
    assert report["passed"] is False
    assert report["verdict"] == "REFERENCE_BASELINE_NOT_CLEARED"
    assert report["system_rows_per_hour"] == pytest.approx(60_000_000.0)
    assert report["successful_optimizer_td_rows"] == 60_000_000
    assert report["commit_ack_delivered"] == 120_000_000
    assert report["commit_ack_per_s"] == pytest.approx(commit_rate)
    assert report["commit_ack_rows_per_hour"] == pytest.approx(120_000_000.0)
    assert report["td_conversion_ratio"] == pytest.approx(0.5)
    assert report["reference_cleared"] is False
    assert report["hardware_roofline_util_pct"] == pytest.approx(83.0)
