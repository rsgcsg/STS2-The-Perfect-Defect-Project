"""RL6 Stage-3 chassis: full-checkpoint resume, greedy arm, flags and readout."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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
    Rl6LiveShardSource,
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


def test_resume_publishes_current_version_into_an_empty_hot_root(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    checkpoint = replace(_snapshot(tmp_path, vocabulary), policy_version=7,
                         optimizer_step=70, total_rows=700)
    trainer = _trainer(tmp_path, vocabulary, publish=True)
    trainer.restore(checkpoint)
    assert trainer.publisher is not None
    assert trainer.publisher.latest(verify=False) is None
    record = trainer._publish_resumed_version_if_empty()
    assert record is not None and record["policy_version"] == 7
    assert record["async"] is True
    trainer.publisher.flush_async()
    latest = trainer.publisher.latest()
    assert latest["policy_version"] == 7
    assert latest["full"] is False  # hot weights-only, never a milestone
    assert latest["milestone"] is False
    assert trainer.publisher.latest_full(verify=False) is None
    assert trainer._publish_resumed_version_if_empty() is None


def test_local_publish_keeps_hot_prunable_and_milestones_persistent(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    """With local_publish the hot (/dev/shm) root must stay a bounded recent
    window with no MILESTONE lock files; only the NFS root retains milestones."""
    hot_dir = tmp_path / "publish"
    milestone_dir = tmp_path / "milestones"
    trainer = _trainer(tmp_path, vocabulary, publish=True,
                       milestone_dir=str(milestone_dir))
    try:
        for version in range(1, 5):
            trainer.policy_version = version
            trainer.optimizer_step = version
            record = trainer.publish(milestone=True)
            assert record["milestone"] is False  # the hot record is prunable
    finally:
        if trainer.publisher is not None:
            trainer.publisher.close()
        if trainer.milestone_publisher is not None:
            trainer.milestone_publisher.close()

    hot = Rl6WeightPublisher(hot_dir, keep_recent=2)
    try:
        assert hot.published_versions() == [3, 4]
        for version in hot.published_versions():
            assert not (hot.version_directory(version) / "MILESTONE").is_file()
        assert hot.latest()["policy_version"] == 4
        hot_bytes = sum(path.stat().st_size for path in hot.root.rglob("*")
                        if path.is_file())
        assert hot_bytes < 500_000_000
    finally:
        hot.close()

    persistent = Rl6WeightPublisher(milestone_dir, keep_recent=2)
    try:
        assert persistent.published_versions() == [1, 2, 3, 4]
        for version in persistent.published_versions():
            assert (persistent.version_directory(version) / "MILESTONE").is_file()
        full = persistent.latest_full()
        assert full is not None and full["policy_version"] == 4
        assert full["full"] is True
    finally:
        persistent.close()


def test_run_live_final_full_checkpoint_only_lands_in_the_persistent_root(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    fixture = write_fixture_run(tmp_path / "shards", rows=64, page_size=64)
    dataset = fixture.dataset()
    dataset.close()
    hot_dir = tmp_path / "publish"
    milestone_dir = tmp_path / "milestones"
    trainer = _trainer(tmp_path, vocabulary, publish=True,
                       milestone_dir=str(milestone_dir))
    summary = trainer.run_live(
        shard_root=fixture.root, vocabulary=vocabulary, steps=1,
        fresh_only=True, no_wrap=True, seed=3)
    assert summary["final_full_checkpoint"]["published"] is True
    assert summary["final_full_checkpoint"]["publishers"] == 1
    hot = Rl6WeightPublisher(hot_dir, keep_recent=2)
    try:
        assert hot.latest() is not None
        assert hot.latest()["full"] is False
        # The final resumable copy lives on the persistent root only.
        assert hot.latest_full() is None
        for version in hot.published_versions():
            assert not (hot.version_directory(version) / "MILESTONE").is_file()
    finally:
        hot.close()
    persistent = Rl6WeightPublisher(milestone_dir, keep_recent=2)
    try:
        full = persistent.latest_full()
        assert full is not None
        assert full["policy_version"] == summary["policy_version"]
        assert full["full"] is True
    finally:
        persistent.close()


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


def test_supervise_resumes_newest_persistent_full_across_generations(
        tmp_path: Path) -> None:
    """`local_publish=true` writes hot weights to /dev/shm but every full
    milestone stays in the persistent run/published directory.  A later
    generation must resume from the newest such pointer, never a weights-only
    hot `latest.json` or a stale earlier generation."""
    generations = []
    for number, version in ((0, 500), (1, 1000)):
        run = tmp_path / f"run-g{number}"
        published = run / "published"
        published.mkdir(parents=True)
        checkpoint = published / f"rl6-{version:08d}-full" / "checkpoint.safetensors"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"full")
        (published / "latest-full.json").write_text(json.dumps({
            "schema": "stpd/rl6-latest-1", "full": True,
            "policy_version": version, "created_unix": float(version),
            "checkpoint": str(checkpoint.relative_to(published))}))
        # The hot weights-only pointer is newer by wall clock but not resumable.
        (published / "latest.json").write_text(json.dumps({
            "schema": "stpd/rl6-latest-1", "full": False,
            "policy_version": version + 1, "created_unix": float(version + 1),
            "checkpoint": "hot/weights.safetensors"}))
        generations.append({"run": str(run)})
    chain = object.__new__(supervise.Chain)
    chain.state = {"generations": generations,
                   "start_checkpoint": "start.safetensors"}
    newest = chain.newest_rl6_checkpoint()
    assert newest == str(tmp_path / "run-g1" / "published"
                         / "rl6-00001000-full" / "checkpoint.safetensors")
    assert chain.newest_rl6_checkpoint(produced_only=True) == newest


def test_resume_inference_command_gets_the_full_checkpoint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A resumed generation's inference role must load the same full checkpoint
    the learner restored from, so its first pages are already at vN (not v0)."""
    import importlib.util

    run = tmp_path / "run"
    run.mkdir()
    (run / "effective-profile.json").write_text(json.dumps({"knobs": {}}))
    checkpoint = tmp_path / "resume.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    for name, value in {
        "FC_RESUME_CHECKPOINT": str(checkpoint),
        "FC_RL6_SOCKET": str(tmp_path / "dhr1.sock"),
        "FC_RL6_SHARD_DIR": str(tmp_path / "shards"),
        "FC_RL6_PUBLISH_DIR": str(tmp_path / "published"),
        "FC_RL6_VOCAB_PATH": str(VOCAB_FILE),
        "FC_RL6_SERVICE_MODEL": "MFast-192",
        "FC_RL6_CONFIG": json.dumps({"episode_chunk_steps": 32}),
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("FC_RL6_CHECKPOINT", "FC_RL6_WEIGHTS", "FC_RL6_MILESTONE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["roles.py", "inference", str(run)])
    spec = importlib.util.spec_from_file_location("roles_resume_under_test",
                                                  FASTCHAIN / "roles.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured: list[list[str]] = []

    def capture(argv: list[str], rc_path: Path) -> int:
        captured.append(list(argv))
        return 0

    monkeypatch.setattr(module, "rl6_forwarded", capture)
    assert module.rl6_inference() == 0
    argv = captured[0]
    assert argv[argv.index("--checkpoint") + 1] == str(checkpoint)
    assert "--weights" not in argv
    # Ordinary training resume: model_state, never the EMA shadow.
    assert "--use-ema" not in argv

    # The learner-side env name is also accepted for a resume generation.
    monkeypatch.delenv("FC_RESUME_CHECKPOINT")
    monkeypatch.setenv("FC_RL6_CHECKPOINT", str(checkpoint))
    captured.clear()
    assert module.rl6_inference() == 0
    assert captured[0][captured[0].index("--checkpoint") + 1] == str(checkpoint)


def test_loaded_resume_checkpoint_serves_its_version_and_page_is_not_stale(
        tmp_path: Path, vocabulary: Vocabulary, combat_frame: bytes) -> None:
    """Loading the full checkpoint (without --eval-only) must install
    ``model_state`` and the checkpoint version, so a v7 page passes the learner's
    max_policy_lag=6 stale-page filter instead of deadlocking at v0."""
    checkpoint = replace(_snapshot(tmp_path, vocabulary), policy_version=7,
                         optimizer_step=70, total_rows=700)
    path = save_checkpoint(checkpoint, tmp_path / "resume.safetensors")
    shards = tmp_path / "shards"
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        require_commit_ack=True, max_batch_rows=1, max_wait_ms=1.0,
        shard_dir=shards, sidecar_format="bin", episode_chunk_steps=1,
        policy_version=0, use_cuda_graph=False)
    try:
        assert runtime.policy_version == 0
        report = runtime.load_initial_checkpoint(path)
        assert report["policy_version"] == 7
        assert runtime.policy_version == 7
        decision = runtime.process(combat_frame, connection_id=1)
        runtime.acknowledge_commit(
            CommitAckPayload(
                receipt_id=decision.receipt_id,
                commit_status=DirectReceiptStatus.Delivered, terminal=True,
                outcome_class=49, ascension=0, combat=True, reward=1.0,
                hp_target=1.0, episode_id=1, step_index=0),
            connection_id=1)
        runtime.flush()
    finally:
        runtime.close()

    source = Rl6LiveShardSource(shards, vocabulary=vocabulary,
                                require_committed=True, min_new_rows=1)
    # Learner at v7 with max_policy_lag=6: min accepted version is v1.
    dropped_pages, dropped_rows = source.drop_stale_pages(7 - 6)
    assert (dropped_pages, dropped_rows) == (0, 0)
    dataset, new_rows = source.refresh()
    try:
        assert len(new_rows) == 1
        assert dataset is not None
        assert {row.policy_version for row in dataset.rows} == {7}
    finally:
        if dataset is not None:
            dataset.close()


# ---------------------------------------------------------------------------
# 2. greedy arm, episode log, eval CLI statistics


def test_greedy_fraction_is_exact_bresenham() -> None:
    for slots, fraction, expected in ((20, 0.05, 1), (21, 0.05, 2),
                                      (41, 0.05, 3), (1664, 0.05, 84),
                                      (20, 0.5, 10), (7, 1.0, 7),
                                      (7, 0.0, 0)):
        assert sum(greedy_connection(index, fraction)
                   for index in range(1, slots + 1)) == expected
    # 1, 21, 41, ... are the greedy connections at 5%; 0 is never greedy.
    assert [index for index in range(1, 42)
            if greedy_connection(index, 0.05)] == [1, 21, 41]
    assert greedy_connection(0, 0.05) is False
    assert greedy_connection(0, 1.0) is False
    with pytest.raises(ValueError):
        greedy_connection(1, 1.5)


def test_greedy_rows_never_enter_the_training_buffer(
        tmp_path: Path, vocabulary: Vocabulary, combat_frame: bytes) -> None:
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        require_commit_ack=True, max_batch_rows=2, max_wait_ms=1.0,
        shard_dir=None, greedy_worker_fraction=0.5, use_cuda_graph=False)
    try:
        # At 50%, connection 1 is greedy and connection 2 is control.
        control = runtime.process(combat_frame, connection_id=2)
        control_ack = runtime.acknowledge_commit(
            CommitAckPayload(
                receipt_id=control.receipt_id,
                commit_status=DirectReceiptStatus.Delivered, terminal=True,
                outcome_class=49, ascension=0, combat=True, reward=1.0,
                hp_target=1.0, episode_id=7, step_index=0,
                next_flags=COMMIT_ACK_SAVE_START_FLAG),
            connection_id=2)
        assert control_ack["trained"] is True
        assert runtime._stats["rows"] == 1
        greedy = runtime.process(combat_frame, connection_id=1)
        greedy_ack = runtime.acknowledge_commit(
            CommitAckPayload(
                receipt_id=greedy.receipt_id,
                commit_status=DirectReceiptStatus.Delivered, terminal=True,
                outcome_class=49, ascension=0, combat=True, reward=1.0,
                hp_target=1.0, episode_id=8, step_index=0,
                next_flags=COMMIT_ACK_PROBLEM_SAVE_FLAG),
            connection_id=1)
        assert greedy_ack["arm"] == "greedy"
        assert greedy_ack["trained"] is False
        stats = runtime.stats()
        assert stats["commits_acked"] == 2
        assert stats["trained_commits_acked"] == 1
        assert stats["greedy_commits_acked"] == 1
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
        # Connection 1 is greedy at 50%, connection 2 is control.
        for connection, won in ((2, True), (1, False)):
            decision = runtime.process(combat_frame, connection_id=connection)
            runtime.acknowledge_commit(
                CommitAckPayload(
                    receipt_id=decision.receipt_id,
                    commit_status=DirectReceiptStatus.Delivered, terminal=True,
                    outcome_class=49 if won else 10,
                    ascension=0, combat=True, reward=1.0 if won else 0.2,
                    hp_target=1.0, episode_id=connection, step_index=3,
                    next_flags=COMMIT_ACK_SAVE_START_FLAG
                    if won else COMMIT_ACK_PROBLEM_SAVE_FLAG),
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


def test_max_steps_exit_is_an_unknown_never_an_error() -> None:
    text = "\n".join([
        json.dumps({"type": "direct_episode", "episode_id": 1,
                    "seed": "SEED-A"}),
        json.dumps({"type": "direct_exit", "status": "max_steps",
                    "episode": 1, "episode_id": 1, "seed": "SEED-A",
                    "steps": 4096}),
        json.dumps({"type": "direct_episode", "episode_id": 2,
                    "seed": "SEED-B"}),
        json.dumps({"type": "direct_exit", "status": "terminal",
                    "episode_id": 2, "outcome_class": 49, "victory": True,
                    "seed": "SEED-B", "floor": 49, "reward": 1.0}),
    ])
    episodes, errors = rl6_eval._parse_worker_output(text)
    assert errors == []
    assert len(episodes) == 2
    assert episodes[0]["max_steps"] is True and episodes[0]["steps"] == 4096
    summary = rl6_eval.summarize_episodes(episodes, ascension=0)
    assert summary["games"] == 2
    assert summary["completed"] == 1
    assert summary["unknown"] == 1
    assert summary["max_steps"] == 1
    assert summary["max_steps_seeds"] == ["SEED-A"]
    assert summary["win_rate"] == 1.0
    assert summary["arms"]["greedy"]["max_steps"] == 1


def test_markdown_lists_both_weight_variants() -> None:
    summary = {
        "wins": 0, "completed": 4, "unknown": 8, "max_steps": 8,
        "win_rate": 0.0, "mean_floor": 7.25, "median_floor": 7.0,
        "mean_reward": 0.01, "acts": {"act1": 4},
        "bosses_cleared": {"0": 4},
    }
    report = {
        "checkpoint": "/tmp/cp", "weights": "both", "ascension": 0,
        "summary": summary,
        "variants": [
            {"variant": "raw", "summary": summary},
            {"variant": "ema", "summary": {**summary, "completed": 0,
                                           "win_rate": None, "unknown": 12,
                                           "max_steps": 12}},
        ],
    }
    text = rl6_eval._markdown(report)
    assert "| raw | 0.00% (0/4) | 8 | 8 | 7.250 |" in text
    assert "| ema | 未量 (0/0) | 12 | 12 | 7.250 |" in text


def test_worker_env_passes_the_episode_step_guard() -> None:
    env = rl6_eval._worker_env(
        Path("/tmp/dhr1.sock"), VOCAB_FILE, ["SEED-A"],
        ascension=0, character="Defect", timeout_ms=1000,
        max_steps_per_episode=4096)
    assert env["STS2_HEADLESS_DIRECT_MAX_STEPS_PER_EPISODE"] == "4096"
    args = rl6_eval.build_parser().parse_args(
        ["eval", "--checkpoint", "/tmp/cp", "--output-dir", "/tmp/out"])
    assert args.max_steps_per_episode == 4096


def test_win_fallback_uses_the_witness_cap_not_the_boss_total() -> None:
    # A win witnesses the last required Boss: A0 cap 2, A10 cap 3.
    assert rl6_eval._class_bosses(49, 0) == 2
    assert rl6_eval._class_bosses(49, 10) == 3
    assert rl6_eval._class_bosses(49, 3) == 2


def test_eval_service_command_scales_max_connections_with_workers() -> None:
    args = SimpleNamespace(checkpoint=Path("/tmp/cp"), model="MFast-192",
                           device="cpu", vocab=VOCAB_FILE, workers=1000)
    command = rl6_eval._service_command(
        args, Path("/tmp/dhr1.sock"), Path("/tmp/ready.json"),
        Path("/tmp/episodes.jsonl"), "ema")
    assert command[command.index("--max-connections") + 1] == "1032"
    assert "--use-ema" in command
    small = SimpleNamespace(**{**vars(args), "workers": 1})
    command = rl6_eval._service_command(
        small, Path("/tmp/dhr1.sock"), Path("/tmp/ready.json"),
        Path("/tmp/episodes.jsonl"), "raw")
    assert command[command.index("--max-connections") + 1] == "256"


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


def _suite_manifest() -> dict:
    return {
        "schema": "stpd/evaluation-suite-v1",
        "suite_id": "managed-rl5-holdout-600-a0",
        "version": "1.0.0",
        "game_version": "v0.111.0",
        "character": "Defect",
        "ascension": 0,
        "episode_count": 2,
        "seeds": ["STPD-A", "STPD-B"],
    }


def test_json_seed_manifest_is_loaded_with_sha_and_suite(tmp_path: Path) -> None:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(_suite_manifest()))
    seeds = rl6_eval.parse_seed_spec(seeds_file=str(path), seed_prefix=None,
                                     num_seeds=0)
    assert seeds == ["STPD-A", "STPD-B"]
    parsed, manifest = rl6_eval._seed_spec(
        seeds_file=str(path), seed_prefix=None, num_seeds=0,
        ascension=0, character="Defect")
    assert parsed == seeds
    assert manifest == {
        "schema": "stpd/evaluation-suite-v1",
        "suite_id": "managed-rl5-holdout-600-a0",
        "version": "1.0.0",
        "game_version": "v0.111.0",
        "ascension": 0,
        "character": "Defect",
        "episode_count": 2,
        "seeds": ["STPD-A", "STPD-B"],
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    # A suffixless file whose first non-space byte is `{` is a manifest too.
    bare = tmp_path / "suite-list"
    bare.write_text("\n  " + json.dumps(_suite_manifest()))
    assert rl6_eval.parse_seed_spec(seeds_file=str(bare), seed_prefix=None,
                                    num_seeds=0) == seeds


def test_json_seed_manifest_refuses_a_different_arm(tmp_path: Path) -> None:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(_suite_manifest()))
    with pytest.raises(ValueError, match="ascension_mismatch"):
        rl6_eval.parse_seed_spec(seeds_file=str(path), seed_prefix=None,
                                 num_seeds=0, ascension=10)
    with pytest.raises(ValueError, match="character_mismatch"):
        rl6_eval.parse_seed_spec(seeds_file=str(path), seed_prefix=None,
                                 num_seeds=0, character="Ironclad")


def test_json_seed_manifest_validates_nonempty_and_unique(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({**_suite_manifest(), "seeds": []}))
    with pytest.raises(ValueError, match="empty"):
        rl6_eval.parse_seed_spec(seeds_file=str(empty), seed_prefix=None,
                                 num_seeds=0)
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps(
        {**_suite_manifest(), "seeds": ["S", "S"]}))
    with pytest.raises(ValueError, match="duplicates"):
        rl6_eval.parse_seed_spec(seeds_file=str(duplicate), seed_prefix=None,
                                 num_seeds=0)


def test_evaluate_records_the_seed_manifest_sha_on_disk(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "suite.json"
    manifest.write_text(json.dumps(_suite_manifest()))
    dll = tmp_path / "Sts2Headless.dll"
    dll.write_bytes(b"stub")

    def fake_variant(args, seeds, dll_path, variant, output):
        return {"variant": variant, "summary": {
            "wins": 0, "completed": 0, "unknown": 2, "max_steps": 0,
            "win_rate": None, "mean_floor": None},
            "episodes": [], "paired_vs_baseline": None}

    monkeypatch.setattr(rl6_eval, "_evaluate_variant", fake_variant)
    args = SimpleNamespace(
        output_dir=str(tmp_path / "out"), seeds_file=str(manifest),
        seed_prefix=None, num_seeds=0, max_steps_per_episode=4096,
        headless_dll=str(dll), weights="raw", checkpoint="cp.safetensors",
        ascension=0, character="Defect")
    rl6_eval.evaluate(args)
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["manifest_sha256"] == hashlib.sha256(
        manifest.read_bytes()).hexdigest()
    assert report["suite_id"] == "managed-rl5-holdout-600-a0"
    assert report["seed_schema"] == "stpd/evaluation-suite-v1"
    assert report["seed_manifest"]["seeds"] == ["STPD-A", "STPD-B"]


@pytest.mark.parametrize("shape", ("table-games", "results", "aligned", "seeds-map"))
def test_paired_bootstrap_reads_rl5_permanent_result_shapes(
        tmp_path: Path, shape: str) -> None:
    if shape == "table-games":
        payload = {"table": {"games": {
            "S1": {"status": "finished", "result": "win"},
            "S2": {"status": "finished", "result": "loss"},
            "S3": {"status": "unknown"}}}}
    elif shape == "results":
        payload = {"results": {
            "S1": {"won": True}, "S2": {"outcome_class": 10},
            "S3": {"result": "win"}}}
    elif shape == "seeds-map":
        payload = {"seeds": {
            "S1": {"won": True}, "S2": {"outcome_class": 10},
            "S3": {"result": "win"}}}
    else:
        payload = {"seeds": ["S1", "S2", "S3"],
                   "results": ["win", "loss", "win"]}
    path = tmp_path / f"{shape}.json"
    path.write_text(json.dumps(payload))
    baseline = rl6_eval._parse_baseline(path)
    assert {record["seed"] for record in baseline} >= {"S1", "S2"}
    treatment = {"S1": {"won": False}, "S2": {"won": True},
                 "S3": {"won": True}}
    report = rl6_eval.paired_bootstrap(treatment, baseline, resamples=200,
                                       seed=1)
    if shape == "table-games":
        # S3 has neither a result nor an outcome_class: it can never be paired.
        assert report["pairs"] == 2
    else:
        assert report["pairs"] == 3


# ---------------------------------------------------------------------------
# 3. next_flags, binary sidecar problem bit and fresh-only loss weighting


def test_commit_ack_next_flags_round_trip_and_unknown_bits() -> None:
    for flags in (0, COMMIT_ACK_HAS_SUCCESSOR_FLAG,
                  COMMIT_ACK_PROBLEM_SAVE_FLAG, COMMIT_ACK_SAVE_START_FLAG,
                  8, COMMIT_ACK_NEXT_FLAGS_MASK):
        payload = CommitAckPayload(
            receipt_id=1, commit_status=DirectReceiptStatus.Delivered,
            terminal=False, outcome_class=0, ascension=0, combat=False,
            reward=0.0, hp_target=1.0, episode_id=2, step_index=3,
            next_flags=flags)
        assert CommitAckPayload.unpack(payload.pack()) == payload
    for flags in (16, 32):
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
    payload["rows"][32]["natural_problem"] = "act1"
    payload["rows"][32]["problem"] = False
    sidecar.write_text(json.dumps(payload, sort_keys=True))
    dataset = Rl6ShardDataset.from_directory(fixture.root, vocabulary=vocabulary)
    try:
        assert dataset.rows[0].problem is True
        assert dataset.rows[32].problem is False
        assert dataset.rows[32].natural_problem == "act1"
        prepared = dataset.batch([0, 32], problem_replay_weight=1.5)
        weights = prepared.targets.sample_weights
        assert weights is not None
        # Both the explicit problem flag and a natural-problem slice qualify.
        assert weights.tolist() == [1.5, 1.5]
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


def test_health_falls_back_to_the_persistent_full_and_step_metrics(
        tmp_path: Path) -> None:
    """`local_publish=true` puts the hot pointer on a node-local /dev/shm path
    the login node cannot read; the hourly readout must still show the version
    from the persistent `published/latest-full.json`, then from rank-0 steps."""
    run = tmp_path / "run"
    published = run / "published"
    published.mkdir(parents=True)
    (run / "rl6-active-publish-dir").write_text(str(tmp_path / "dev-shm-gone") + "\n")
    (published / "latest-full.json").write_text(json.dumps({
        "schema": "stpd/rl6-latest-1", "full": True,
        "policy_version": 3, "checkpoint": "v3/checkpoint.safetensors"}))
    config = {"publish_dir": str(published), "shard_dir": str(run / "shards"),
              "socket_path": str(run / "dhr1.sock")}
    report = rl6_launch.health(run, config, now=time.time())
    assert report["policy"]["version"] == 3

    (published / "latest-full.json").unlink()
    (run / "rl6-steps-rank0.jsonl").write_text(json.dumps({
        "step": 4, "rows": 8, "policy_version": 2,
        "stale_pages_skipped": 0}) + "\n")
    report = rl6_launch.health(run, config, now=time.time())
    assert report["policy"]["version"] == 2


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


def test_stage3_save_pool_stays_bound_per_worker() -> None:
    import tomllib

    profile = tomllib.loads((FASTCHAIN / "rl6-stage3.toml").read_text())
    # 16 x 1,664 workers = 26,624 pooled saves; each is well under 1 MB.
    assert profile["rl6"]["save_pool_max"] == 16


def test_read_episodes_skips_only_a_trailing_partial_json_line(
        tmp_path: Path) -> None:
    """P2: a concurrently written w0/w1 line must not break the rolling readout."""
    first = json.dumps({"t": 100.0, "arm": "control", "steps": 10})
    second = json.dumps({"t": 101.0, "arm": "greedy", "steps": 20})
    complete = tmp_path / "complete.jsonl"
    complete.write_text(first + "\n" + second + "\n")
    stats: dict[str, int] = {}
    assert rl6_eval.read_episodes(complete, stats) == [
        json.loads(first), json.loads(second)]
    assert stats == {}

    partial = tmp_path / "partial.jsonl"
    partial.write_text(first + "\n" + '{"t": 102.0, "arm": "con')
    stats = {}
    assert rl6_eval.read_episodes(partial, stats) == [json.loads(first)]
    assert stats["partial_lines_skipped"] == 1

    many_stats: dict[str, int] = {}
    records = rl6_eval.read_episodes_many([complete, partial], many_stats)
    assert len(records) == 3
    assert many_stats["partial_lines_skipped"] == 1
    report = rl6_eval.summarize_rolling(
        records, now=103.0, partial_lines_skipped=1)
    assert report["partial_lines_skipped"] == 1

    # Corruption before the last line is still a hard error.
    broken = tmp_path / "broken.jsonl"
    broken.write_text(first + "\n{bad\n" + second + "\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        rl6_eval.read_episodes(broken, {})
