"""RL6 Stage-3 chassis: full-checkpoint resume, greedy arm, flags and readout."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from stpd.p1.inference_service import rl6_dhr1_parser
from stpd.p1.rl6_inference import (
    Rl6InferenceRuntime,
    greedy_connection,
)
from stpd.p1.rl6_sidecar import _FLAG_PROBLEM, decode_binary_sidecar
from stpd.p1.v3.transport import (
    COMMIT_ACK_HAS_SUCCESSOR_FLAG,
    COMMIT_ACK_NEXT_FLAGS_MASK,
    COMMIT_ACK_PROBLEM_SAVE_FLAG,
    COMMIT_ACK_SAVE_START_FLAG,
    CommitAckPayload,
    DirectReceiptStatus,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import (
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6WeightPublisher,
    save_checkpoint,
)
from stpd.rl.rl6_runner import (
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6RunnerError,
    Rl6ShardDataset,
    Rl6TrainConfig,
    write_fixture_run,
)
from stpd.rl.rl6_trainer import _ppo_loss_state

ROOT = Path(__file__).resolve().parents[2]
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"
if str(FASTCHAIN) not in sys.path:
    sys.path.insert(0, str(FASTCHAIN))

import rl6_eval  # noqa: E402
import rl6_launch  # noqa: E402
import supervise  # noqa: E402
from test_p1_v3_contract import combat_observation, map_observation  # noqa: E402

VOCAB_FILE = ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_sts2_v01110.json"


@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_FILE.read_bytes())


def _frame(observation) -> bytes:
    from stpd.p1.v3.encode import encode_observation

    return encode_observation(observation, vocabulary=vocabulary()).wire


@pytest.fixture(scope="module")
def combat_frame(vocabulary: Vocabulary) -> bytes:
    from stpd.p1.v3.encode import encode_observation

    return encode_observation(combat_observation(), vocabulary=vocabulary).wire


@pytest.fixture(scope="module")
def map_frame(vocabulary: Vocabulary) -> bytes:
    from stpd.p1.v3.encode import encode_observation

    return encode_observation(map_observation(), vocabulary=vocabulary).wire


def _trainer(tmp_path: Path, vocabulary: Vocabulary, **live_options) -> Rl6LiveTrainer:
    train = Rl6TrainConfig(dataset_rows=8192, microbatch_rows=64, target_kl=0.0)
    config = Rl6LiveConfig(
        model_arch="mfast_192", train=train, device="cpu", seed=7,
        publish_dir=str(tmp_path / "publish") if live_options.pop(
            "publish", False) else None,
        keep_recent=2, publish_every=1,
        **live_options)
    return Rl6LiveTrainer(config, vocabulary=vocabulary)


def _snapshot(tmp_path: Path, vocabulary: Vocabulary) -> Rl6Checkpoint:
    trainer = _trainer(tmp_path, vocabulary)
    return trainer.snapshot()


# ---------------------------------------------------------------------------
# 1. full-checkpoint publication, prune and resume


def test_publish_writes_full_pointer_and_async_never_overwrites(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    checkpoint = _snapshot(tmp_path, vocabulary)
    publisher = Rl6WeightPublisher(tmp_path / "publish", keep_recent=2,
                                   expected_contract=checkpoint.contract)
    try:
        record = publisher.publish(checkpoint)
        assert record["full"] is True
        full = publisher.latest_full()
        assert full is not None and full["full"] is True
        assert full["policy_version"] == checkpoint.policy_version
        assert publisher.load_latest_full() is not None

        next_version = checkpoint.policy_version + 1
        publisher.publish_weights_async(
            policy_version=next_version,
            optimizer_step=checkpoint.optimizer_step + 1,
            total_rows=checkpoint.total_rows,
            model_state=checkpoint.model_state,
            contract=checkpoint.contract)
        publisher.flush_async()
        latest = json.loads((publisher.root / "latest.json").read_text())
        assert latest["full"] is False
        assert latest["policy_version"] == next_version
        full = publisher.latest_full()
        assert full is not None
        assert full["policy_version"] == checkpoint.policy_version
    finally:
        publisher.close()


def test_prune_protects_both_latest_pointers_and_milestones(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    checkpoint = _snapshot(tmp_path, vocabulary)
    publisher = Rl6WeightPublisher(tmp_path / "publish", keep_recent=1,
                                   expected_contract=checkpoint.contract)
    try:
        first = replace(checkpoint, policy_version=1, optimizer_step=1)
        publisher.publish(first, milestone=True)
        second = replace(checkpoint, policy_version=2, optimizer_step=2)
        publisher.publish(second)
        # A weights-only v3 becomes latest.json while latest-full still names v2.
        publisher.publish_weights_async(
            policy_version=3, optimizer_step=3, total_rows=1,
            model_state=second.model_state, contract=checkpoint.contract)
        publisher.flush_async()
        stale = publisher.versions / "rl6-00000000"
        stale.mkdir()
        (stale / "checkpoint.safetensors").write_bytes(b"stale")
        publisher.keep_recent = 1
        removed = publisher.prune()
        assert 0 in removed  # unprotected old version really is removed
        assert 2 not in removed  # latest-full target
        assert 3 not in removed  # latest.json target
        assert 1 not in removed  # MILESTONE
        assert publisher.latest_full()["policy_version"] == 2
    finally:
        publisher.close()


def test_run_live_writes_a_final_full_checkpoint(tmp_path: Path,
                                                 vocabulary: Vocabulary) -> None:
    fixture = write_fixture_run(tmp_path / "shards", rows=64, page_size=64)
    dataset = fixture.dataset()
    dataset.close()
    trainer = _trainer(tmp_path, vocabulary, publish=True)
    summary = trainer.run_live(
        shard_root=fixture.root, vocabulary=vocabulary, steps=1,
        fresh_only=True, no_wrap=True, seed=3)
    assert summary["steps"] == 1
    assert summary["final_full_checkpoint"]["published"] is True
    publisher = Rl6WeightPublisher(tmp_path / "publish")
    try:
        latest = publisher.latest()
        full = publisher.latest_full()
        assert latest is not None and full is not None
        assert latest["full"] is True
        assert full["policy_version"] == summary["policy_version"]
        assert publisher.load_latest_full() is not None
    finally:
        publisher.close()


def test_restore_restores_step_adam_moments_and_ema(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    trainer = _trainer(tmp_path, vocabulary)
    # One real Adam step gives the checkpoint non-empty first/second moments.
    parameter = next(trainer.module.parameters())
    parameter.grad = torch.ones_like(parameter)
    trainer.optimizer.step()
    trainer.optimizer_step = 11
    trainer.policy_version = 11
    trainer.total_rows = 123
    snapshot = trainer.snapshot()
    assert snapshot.optimizer_state["state"]

    restored = _trainer(tmp_path / "resumed", vocabulary)
    restored.restore(snapshot)
    assert restored.optimizer_step == 11
    assert restored.policy_version == 11
    assert restored.total_rows == 123
    for name, value in snapshot.ema_state.items():
        assert torch.equal(restored.ema.state_dict()[name], value)
    expected = snapshot.optimizer_state["state"]
    actual = restored.optimizer.state_dict()["state"]
    assert set(actual) == set(expected)
    for index, state in expected.items():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual[index][key], value)


def test_restore_rejects_a_weights_only_checkpoint(tmp_path: Path,
                                                   vocabulary: Vocabulary) -> None:
    trainer = _trainer(tmp_path, vocabulary)
    weights_only = replace(trainer.snapshot(), optimizer_state={})
    with pytest.raises(Rl6RunnerError) as raised:
        trainer.restore(weights_only)
    assert raised.value.code == "rl6_resume_requires_full_checkpoint"


def test_supervise_skips_weights_only_latest(tmp_path: Path) -> None:
    run = tmp_path / "run-g1"
    published = run / "published"
    published.mkdir(parents=True)
    (published / "weights.safetensors").write_bytes(b"weights")
    (published / "full.safetensors").write_bytes(b"full")
    (published / "latest.json").write_text(json.dumps({
        "schema": "stpd/rl6-latest-1", "policy_version": 2,
        "full": False, "checkpoint": "weights.safetensors",
        "created_unix": 10.0}))
    chain = object.__new__(supervise.Chain)
    chain.state = {"generations": [{"run": str(run)}],
                   "start_checkpoint": "start.safetensors"}
    assert chain.newest_rl6_checkpoint() == "start.safetensors"
    (published / "latest-full.json").write_text(json.dumps({
        "schema": "stpd/rl6-latest-1", "policy_version": 2,
        "full": True, "checkpoint": "full.safetensors",
        "created_unix": 11.0}))
    assert chain.newest_rl6_checkpoint() == str(published / "full.safetensors")
    (published / "latest-full.json").unlink()
    (published / "latest.json").write_text(json.dumps({
        "schema": "stpd/rl6-latest-1", "policy_version": 2,
        "full": True, "checkpoint": "full.safetensors",
        "created_unix": 11.0}))
    assert chain.newest_rl6_checkpoint() == str(published / "full.safetensors")


# ---------------------------------------------------------------------------
# 2. greedy arm, episode log, eval CLI statistics


def test_greedy_fraction_is_exact_bresenham() -> None:
    for slots, fraction, expected in ((20, 0.05, 1), (1664, 0.05, 83),
                                      (20, 0.5, 10), (7, 1.0, 7),
                                      (7, 0.0, 0)):
        assert sum(greedy_connection(index, fraction)
                   for index in range(1, slots + 1)) == expected
    assert greedy_connection(0, 0.05) is True
    with pytest.raises(ValueError):
        greedy_connection(1, 1.5)


def test_greedy_rows_never_enter_the_training_buffer(
        tmp_path: Path, vocabulary: Vocabulary, combat_frame: bytes) -> None:
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        require_commit_ack=True, max_batch_rows=2, max_wait_ms=1.0,
        shard_dir=None, greedy_worker_fraction=0.5, use_cuda_graph=False)
    try:
        control = runtime.process(combat_frame, connection_id=1)
        control_ack = runtime.acknowledge_commit(
            CommitAckPayload(
                receipt_id=control.receipt_id,
                commit_status=DirectReceiptStatus.Delivered, terminal=True,
                outcome_class=49, ascension=0, combat=True, reward=1.0,
                hp_target=1.0, episode_id=7, step_index=0,
                next_flags=COMMIT_ACK_SAVE_START_FLAG),
            connection_id=1)
        assert control_ack["trained"] is True
        assert runtime._stats["rows"] == 1
        greedy = runtime.process(combat_frame, connection_id=2)
        greedy_ack = runtime.acknowledge_commit(
            CommitAckPayload(
                receipt_id=greedy.receipt_id,
                commit_status=DirectReceiptStatus.Delivered, terminal=True,
                outcome_class=49, ascension=0, combat=True, reward=1.0,
                hp_target=1.0, episode_id=8, step_index=0,
                next_flags=COMMIT_ACK_PROBLEM_SAVE_FLAG),
            connection_id=2)
        assert greedy_ack["arm"] == "greedy"
        assert greedy_ack["trained"] is False
    finally:
        runtime.close()


def test_episode_log_records_arm_and_flags(tmp_path: Path,
                                           vocabulary: Vocabulary,
                                           combat_frame: bytes) -> None:
    log = tmp_path / "rl6-episodes.jsonl"
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        require_commit_ack=True, max_batch_rows=2, max_wait_ms=1.0,
        shard_dir=None, greedy_worker_fraction=0.5, episode_log=log,
        use_cuda_graph=False)
    try:
        for connection in (1, 2):
            decision = runtime.process(combat_frame, connection_id=connection)
            runtime.acknowledge_commit(
                CommitAckPayload(
                    receipt_id=decision.receipt_id,
                    commit_status=DirectReceiptStatus.Delivered, terminal=True,
                    outcome_class=49 if connection == 1 else 10,
                    ascension=0, combat=True, reward=1.0 if connection == 1 else 0.2,
                    hp_target=1.0, episode_id=connection, step_index=3,
                    next_flags=COMMIT_ACK_SAVE_START_FLAG
                    if connection == 1 else COMMIT_ACK_PROBLEM_SAVE_FLAG),
                connection_id=connection)
    finally:
        runtime.close()
    records = rl6_eval.read_episodes(log)
    assert {record["arm"] for record in records} == {"control", "greedy"}
    control = next(record for record in records if record["arm"] == "control")
    greedy = next(record for record in records if record["arm"] == "greedy")
    assert control["save_start"] is True and control["problem"] is False
    assert control["won"] is True and control["steps"] == 4
    assert greedy["problem"] is True and greedy["won"] is False
    assert greedy["outcome_class"] == 10


def test_eval_checkpoint_raw_and_ema_are_distinct(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    checkpoint = _snapshot(tmp_path, vocabulary)
    zeros = {name: torch.zeros_like(value)
             for name, value in checkpoint.model_state.items()}
    raw_only = replace(checkpoint, ema_state=zeros)
    ema_only = replace(checkpoint, model_state=zeros)
    raw_path = save_checkpoint(raw_only, tmp_path / "raw.safetensors")
    ema_path = save_checkpoint(ema_only, tmp_path / "ema.safetensors")
    runtime = Rl6InferenceRuntime("MFast-192", device="cpu",
                                  vocabulary=vocabulary, shard_dir=None,
                                  require_commit_ack=False, use_cuda_graph=False)
    try:
        key = next(iter(raw_only.model_state))
        runtime.load_initial_checkpoint(raw_path, use_ema=False)
        assert torch.equal(runtime.model.state_dict()[key],
                           raw_only.model_state[key])
        runtime.load_initial_checkpoint(ema_path, use_ema=True)
        assert torch.equal(runtime.model.state_dict()[key],
                           ema_only.ema_state[key])
    finally:
        runtime.close()


def test_eval_checkpoint_contract_mismatch_is_refused(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    checkpoint = _snapshot(tmp_path, vocabulary)
    bad = replace(checkpoint, schema_hash_u64=1)
    path = save_checkpoint(bad, tmp_path / "bad.safetensors")
    runtime = Rl6InferenceRuntime("MFast-192", device="cpu",
                                  vocabulary=vocabulary, shard_dir=None,
                                  require_commit_ack=False, use_cuda_graph=False)
    try:
        with pytest.raises(Rl6CheckpointError):
            runtime.load_initial_checkpoint(path)
    finally:
        runtime.close()


def test_eval_parser_accepts_eval_only_and_flags() -> None:
    args = rl6_dhr1_parser().parse_args([
        "--socket", "unix:///tmp/unused.sock", "--eval-only",
        "--episode-log", "/tmp/episodes.jsonl", "--checkpoint", "/tmp/cp",
        "--use-ema", "--greedy-worker-fraction", "0.05"])
    assert args.eval_only is True
    assert args.use_ema is True
    assert args.checkpoint == "/tmp/cp"
    assert args.greedy_worker_fraction == pytest.approx(0.05)


def test_summarize_episodes_excludes_unknown_and_maps_classes() -> None:
    episodes = [
        {"outcome_class": 49, "reward": 1.0, "arm": "greedy"},
        {"outcome_class": 10, "reward": 0.2, "arm": "control"},
        {"outcome_class": 33, "reward": 0.4, "arm": "control"},
        {"outcome_class": None, "arm": "control"},
        {"outcome_class": 99, "arm": "control"},
    ]
    summary = rl6_eval.summarize_episodes(episodes, ascension=0)
    assert summary["games"] == 5
    assert summary["completed"] == 3
    assert summary["wins"] == 1
    assert summary["unknown"] == 2
    assert summary["win_rate"] == pytest.approx(1 / 3)
    assert summary["mean_floor"] == pytest.approx((49 + 10 + 33) / 3)
    assert summary["median_floor"] == pytest.approx(33)
    assert summary["acts"] == {"act1": 1, "act2": 1, "win": 1}
    assert summary["arms"]["greedy"]["wins"] == 1


def test_paired_bootstrap_uses_only_shared_seeds() -> None:
    treatment = {"a": 1, "b": 1, "c": 0}
    control = {"a": 0, "b": 1, "c": 0, "d": 1}
    report = rl6_eval.paired_bootstrap(treatment, control, resamples=500, seed=1)
    assert report["pairs"] == 3
    assert report["delta_pp"] == pytest.approx(100 / 3)
    assert report["ci95_low_pp"] <= report["delta_pp"] <= report["ci95_high_pp"]


def test_rolling_window_keeps_natural_new_runs_only() -> None:
    now = 1_000_000.0
    episodes = [
        {"t": now - 60, "arm": "control", "outcome_class": 49, "save_start": False,
         "reward": 1.0, "steps": 10},
        {"t": now - 120, "arm": "control", "outcome_class": 10, "save_start": True,
         "reward": 0.0},
        {"t": now - 900, "arm": "greedy", "outcome_class": 10, "save_start": False,
         "reward": 0.5, "steps": 12},
        {"t": now - 4000, "arm": "greedy", "outcome_class": 10, "save_start": False},
    ]
    report = rl6_eval.summarize_rolling(episodes, window_minutes=30, now=now)
    assert report["arms"]["control"]["completed"] == 1
    assert report["arms"]["control"]["win_rate"] == 1.0
    assert report["arms"]["greedy"]["completed"] == 1
    assert report["arms"]["greedy"]["win_rate"] == 0.0
    assert report["arms"]["greedy"]["mean_steps"] == 12


def test_seed_spec_is_exact_and_ordered(tmp_path: Path) -> None:
    path = tmp_path / "seeds.txt"
    path.write_text("# comment\nS1\nS2\n\nS3\n")
    assert rl6_eval.parse_seed_spec(seeds_file=str(path), seed_prefix=None,
                                    num_seeds=0) == ["S1", "S2", "S3"]
    assert rl6_eval.parse_seed_spec(seeds_file=None, seed_prefix="Q",
                                    num_seeds=3) == ["Q000001", "Q000002", "Q000003"]


# ---------------------------------------------------------------------------
# 3. next_flags, binary sidecar problem bit and fresh-only loss weighting


def test_commit_ack_next_flags_round_trip_and_unknown_bits() -> None:
    for flags in (0, COMMIT_ACK_HAS_SUCCESSOR_FLAG,
                  COMMIT_ACK_PROBLEM_SAVE_FLAG, COMMIT_ACK_SAVE_START_FLAG,
                  COMMIT_ACK_NEXT_FLAGS_MASK):
        payload = CommitAckPayload(
            receipt_id=1, commit_status=DirectReceiptStatus.Delivered,
            terminal=False, outcome_class=0, ascension=0, combat=False,
            reward=0.0, hp_target=1.0, episode_id=2, step_index=3,
            next_flags=flags)
        assert CommitAckPayload.unpack(payload.pack()) == payload
    for flags in (8, 16):
        with pytest.raises(ValueError):
            CommitAckPayload(
                receipt_id=1, commit_status=DirectReceiptStatus.Delivered,
                terminal=False, outcome_class=0, ascension=0, combat=False,
                reward=0.0, hp_target=1.0, episode_id=2, step_index=3,
                next_flags=flags)


def test_problem_flag_reaches_binary_sidecar(tmp_path: Path,
                                            vocabulary: Vocabulary,
                                            combat_frame: bytes) -> None:
    shards = tmp_path / "shards"
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        require_commit_ack=True, max_batch_rows=1, max_wait_ms=1.0,
        shard_dir=shards, sidecar_format="bin", episode_chunk_steps=1,
        use_cuda_graph=False)
    try:
        decision = runtime.process(combat_frame, connection_id=1)
        runtime.acknowledge_commit(
            CommitAckPayload(
                receipt_id=decision.receipt_id,
                commit_status=DirectReceiptStatus.Delivered, terminal=True,
                outcome_class=49, ascension=0, combat=True, reward=1.0,
                hp_target=1.0, episode_id=1, step_index=0,
                next_flags=COMMIT_ACK_PROBLEM_SAVE_FLAG),
            connection_id=1)
        runtime.flush()
    finally:
        runtime.close()
    sidecars = sorted(shards.glob("*.rollout.bin"))
    assert sidecars
    header, columns = decode_binary_sidecar(sidecars[0].read_bytes())
    assert int(columns["flags"][0]) & _FLAG_PROBLEM
    assert header["schema"].startswith("stpd/rl6-rollout")


def _loss_for(batch, targets, vocabulary: Vocabulary, weights):
    trainer = Rl6LiveTrainer(
        Rl6LiveConfig(model_arch="mfast_192", device="cpu", seed=5,
                      train=Rl6TrainConfig(dataset_rows=8192, microbatch_rows=64,
                                           target_kl=0.0)),
        vocabulary=vocabulary)
    with torch.no_grad():
        output = trainer.module(batch)
    logp = output.scores.float().masked_fill(
        ~batch.action_valid, -torch.inf).log_softmax(-1)
    actions = targets.actions.long()
    old_logp = logp.gather(1, actions[:, None])[:, 0]
    targets = replace(targets, old_logp=old_logp,
                      sample_weights=None if weights is None else torch.tensor(
                          weights, dtype=torch.float32))
    return _ppo_loss_state(trainer.module, batch, targets, trainer.train_config,
                           validate_batch=False, validate_targets=False,
                           value_config=None).loss


def test_dataset_batch_attaches_problem_loss_weights(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    fixture = write_fixture_run(tmp_path / "shards", rows=64, page_size=64)
    sidecar = fixture.sidecars[0]
    payload = json.loads(sidecar.read_text())
    payload["rows"][0]["problem"] = True
    sidecar.write_text(json.dumps(payload, sort_keys=True))
    dataset = Rl6ShardDataset.from_directory(fixture.root, vocabulary=vocabulary)
    try:
        assert dataset.rows[0].problem is True
        assert dataset.rows[32].problem is False
        prepared = dataset.batch([0, 32], problem_replay_weight=1.5)
        weights = prepared.targets.sample_weights
        assert weights is not None
        assert weights.tolist() == [1.5, 1.0]
        plain = dataset.batch([0, 32])
        assert plain.targets.sample_weights is None
    finally:
        dataset.close()


def test_fresh_only_problem_weight_is_normalized_and_effective(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    fixture = write_fixture_run(tmp_path / "shards", rows=64, page_size=64)
    dataset = Rl6ShardDataset.from_directory(fixture.root, vocabulary=vocabulary)
    try:
        prepared = dataset.batch([0, 1, 2, 3])
        plain = _loss_for(prepared.batch, prepared.targets, vocabulary, None)
        scaled = _loss_for(prepared.batch, prepared.targets, vocabulary,
                           [2.0, 2.0, 2.0, 2.0])
        problem = _loss_for(prepared.batch, prepared.targets, vocabulary,
                            [1.5, 1.0, 1.0, 1.0])
        assert torch.allclose(plain, scaled, rtol=1e-6, atol=1e-7)
        assert not torch.allclose(plain, problem, rtol=1e-6, atol=1e-7)
    finally:
        dataset.close()


# ---------------------------------------------------------------------------
# 4. launch health warnings and both profiles


def test_health_warns_on_stall_and_dropped_tail(tmp_path: Path) -> None:
    run = tmp_path / "run"
    published = run / "published"
    published.mkdir(parents=True)
    latest = published / "latest.json"
    latest.write_text(json.dumps({"policy_version": 4}))
    old = time.time() - 3600
    os.utime(latest, (old, old))
    (run / "rl6-steps-rank0.jsonl").write_text(json.dumps({
        "step": 10, "rows": 64, "stale_pages_skipped": 9,
        "dropped_tail_rows": 5000}) + "\n")
    report = rl6_launch.health(run, {}, now=time.time())
    assert report["ok"] is True
    assert report["warnings"]
    assert "stale_pages_skipped" in report["warnings"][0]
    assert any("dropped_tail_rows" in warning for warning in report["warnings"])


def test_health_does_not_flag_a_fresh_start(tmp_path: Path) -> None:
    run = tmp_path / "run"
    published = run / "published"
    published.mkdir(parents=True)
    (published / "latest.json").write_text(json.dumps({"policy_version": 1}))
    report = rl6_launch.health(run, {}, now=time.time())
    assert report["ok"] is True
    assert report["warnings"] == []


@pytest.mark.parametrize("profile", ("rl6-100m.toml", "rl6-stage3.toml"))
def test_launch_dry_run_both_profiles(profile: str) -> None:
    result = subprocess.run(
        [sys.executable, str(FASTCHAIN / "launch.py"),
         "--profile", str(FASTCHAIN / profile),
         "--site", str(FASTCHAIN / "site.example.toml"), "--dry-run"],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["valid"] is True
