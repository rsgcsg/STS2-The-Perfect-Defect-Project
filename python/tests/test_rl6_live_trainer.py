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
import tomllib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from stpd.rl.rl6_checkpoint import (
    RL6_LATEST_SCHEMA,
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6WeightPublisher,
    load_checkpoint,
    save_checkpoint,
)
from stpd.rl.rl6_runner import (
    Rl6AdvantageConfig,
    Rl6DistillBatch,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6ReplayBuffer,
    Rl6RolloutSidecar,
    Rl6RunnerError,
    Rl6ShardDataset,
    Rl6TrainConfig,
    build_fixture_page,
    build_fixture_sidecar,
    compute_gae_advantages,
    normalize_advantages,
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
    # No hostname, IP or absolute path in the portable profile.
    assert not re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", raw)
    assert not re.search(r"(/Users/|/home/|/mnt/|[A-Za-z]:\\\\)", raw)
    assert not re.search(r"(password|secret|api[_-]?key)\s*=", raw, re.IGNORECASE)
    assert "site.example.toml" in raw  # the site-override pattern is documented

    sys.path.insert(0, str(FASTCHAIN))
    try:
        import run_profile

        profile = run_profile.load_profile(PROFILE)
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
         "--output-dir", str(output)],
        capture_output=True, text=True, env=env, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["schema"] == "stpd/rl6-benchmark-1"
    report = json.loads((output / "rl6-benchmark.json").read_text())
    assert report["schema"] == "stpd/rl6-benchmark-1"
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
    gate2 = report["gates"]["gate2_training"]
    for key in ("decode_ms", "h2d_ms", "fwd_bwd_ms", "allreduce_ms",
                "snapshot_ms", "opt_ms"):
        assert key in gate2["step_breakdown_ms"]
    assert gate2["mfu_pct"] >= 0 and gate2["hbm_util_pct"] >= 0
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
        80.0 - gate3["tightest_util_pct"])
    assert gate3["system_rows_per_hour"] > 0
    assert gate3["next_bottleneck_headroom"]
    assert gate3["recommendations"]
    assert report["roofline_model"]["a100_bf16_tflops"] == pytest.approx(312.0)
    for arch, values in report["roofline_model"]["flops_per_row"].items():
        assert values["fwd"] > 0 and values["fwd_bwd"] > values["fwd"], arch
    markdown = (output / "rl6-benchmark.md").read_text()
    assert "Gate 3 - 1i+2t Roofline audit" in markdown
    assert "reference milestone" in markdown
