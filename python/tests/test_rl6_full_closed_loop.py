"""Wave 4 cross-seam closed loop: C# -> DHR1 -> inference -> trainer -> reload.

The tests here deliberately cross the producer/consumer seam that Wave 4B and
Wave 4C authored in parallel.  A real C# ``DirectHost.ParityTool`` row goes over
a real Unix socket into :class:`Rl6InferenceRuntime`; the emitted
``*.p1v3page`` + ``*.rollout.json`` bytes are opened directly by
:class:`Rl6ShardDataset` with no adapter; the live trainer publishes a
checkpoint; and the same runtime hot-reloads it before serving the next socket
request.  Test 2 covers the distillation -> checkpoint -> PPO -> publish ->
inference handoff; Test 3 proves a tampered sidecar/checkpoint fails closed
without disturbing the serving model.
"""
from __future__ import annotations

import asyncio
import json
import math
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_p1_v3_contract import (
    combat_observation,
    event_observation,
    map_observation,
    shop_observation,
)
from test_rl6_live_inference import (
    SCENARIOS,
    _dotnet,
    _free_socket_path,
    _pages,
    _run,
    _sidecars,
)

from stpd.p1.fast_aggregator import Dhr1Aggregator
from stpd.p1.inference_service import _poll_rl6_publications, rl6_dhr1_parser
from stpd.p1.rl6_inference import LOGPROB_TOLERANCE, Rl6InferenceRuntime
from stpd.p1.rl6_model import Rl6GpuBatch
from stpd.p1.rl6_sidecar import RL6_SIDECAR_SCHEMA
from stpd.p1.v3 import schema
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.transport import CommitAckPayload, Dhr1UnixClient, DirectReceiptStatus
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import (
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6WeightPublisher,
    load_checkpoint,
    save_checkpoint,
)
from stpd.rl.rl6_heads import WIN_CLASS, outcome_reward_table
from stpd.rl.rl6_runner import (
    RL6_SIDECAR_SCHEMAS,
    Rl6DistillBatch,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6RolloutSidecar,
    Rl6RunnerError,
    Rl6ShardDataset,
    Rl6TrainConfig,
)

ROOT = Path(__file__).resolve().parents[2]
DIRECT_HOST = ROOT / "components" / "direct-host"
TOOL_PROJECT = DIRECT_HOST / "DirectHost.ParityTool" / "DirectHost.ParityTool.csproj"
VOCAB_FILE = DIRECT_HOST / "fixtures" / "p1v3_vocab_v1.json"


@pytest.fixture(scope="module")
def frozen_vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_FILE.read_bytes())


@pytest.fixture(scope="module")
def csharp_frames(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, bytes], dict]:
    """Real C# P1v3 rows, or skip when no .NET SDK is installed."""
    dotnet = _dotnet()
    if dotnet is None:
        pytest.skip("dotnet SDK is unavailable for the full closed-loop test")
    output = tmp_path_factory.mktemp("rl6-full-closed-loop-csharp")
    binaries = output / "bin"
    data = output / "data"
    _run([dotnet, "build", str(TOOL_PROJECT), "-c", "Release", "--nologo", "-v:q",
          "--output", str(binaries), "-p:NuGetAudit=false"], timeout=240)
    _run([dotnet, str(binaries / "EmitParityFixture.dll"), "--output", str(data)],
         timeout=120)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    frames = {entry["name"]: (data / entry["file"]).read_bytes()
              for entry in manifest["scenarios"]}
    assert tuple(frames) == SCENARIOS
    return frames, manifest


def _live_config(*, publish_dir: Path | None = None,
                 learning_rate: float = 1e-3, head_lr: float = 1e-3,
                 seed: int = 7) -> Rl6LiveConfig:
    train = Rl6TrainConfig(
        dataset_rows=8192, microbatch_rows=64, learning_rate=learning_rate,
        head_lr=head_lr, target_kl=0.0)
    return Rl6LiveConfig(
        model_arch="mfast_256", train=train, device="cpu", seed=seed,
        publish_dir=None if publish_dir is None else str(publish_dir))


def _serve_in_thread(runtime: Rl6InferenceRuntime, path: Path) -> tuple[
        threading.Thread, threading.Event, threading.Event, list[BaseException],
        dict[str, object]]:
    """Run a real Dhr1Aggregator in its own event loop until ``stop`` is set."""
    ready = threading.Event()
    stop = threading.Event()
    failure: list[BaseException] = []
    report: dict[str, object] = {}

    async def serve() -> None:
        aggregator = Dhr1Aggregator(runtime, path)
        await aggregator.start()
        ready.set()
        try:
            while not stop.is_set():
                await asyncio.sleep(0.01)
        finally:
            report.update(await aggregator.close())

    def thread_main() -> None:
        try:
            asyncio.run(serve())
        except BaseException as error:  # noqa: BLE001 - delivered to the test
            failure.append(error)

    thread = threading.Thread(target=thread_main, name="rl6-full-closed-loop")
    thread.start()
    return thread, ready, stop, failure, report


def _checkpoint_from_runtime(runtime: Rl6InferenceRuntime, *,
                             version: int = 2, vocab_digest: str | None = None
                             ) -> Rl6Checkpoint:
    model_state = {name: tensor.detach().cpu().clone()
                   for name, tensor in runtime.model.state_dict().items()}
    ema_state = {name: tensor.detach().cpu().clone()
                 for name, tensor in model_state.items()}
    return Rl6Checkpoint(
        model_arch="mfast_256" if runtime.config.d_model == 256 else "mfast_192",
        schema_hash_u64=schema.SCHEMA_HASH_U64,
        encoder_sha_u64=runtime.encoder_sha_u64,
        vocab_digest=(runtime.vocabulary.digest
                      if vocab_digest is None else vocab_digest),
        policy_version=version, optimizer_step=version, total_rows=version * 8,
        model_state=model_state, ema_state=ema_state, optimizer_state={},
        cooling_state={}, metrics={})


def _copy_shards(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.suffix in (".p1v3page", ".json"):
            shutil.copy2(path, target / path.name)


def _one_hot_teacher(batch: Rl6GpuBatch) -> torch.Tensor:
    valid = batch.action_valid
    actions = valid.float().argmax(-1)
    teacher = torch.zeros(valid.shape[0], valid.shape[1])
    teacher.scatter_(1, actions[:, None], 1.0)
    teacher = teacher * valid.float()
    return teacher / teacher.sum(-1, keepdim=True)


# ---------------------------------------------------------------------------
# Test 1: full C# -> socket -> inference -> shard -> PPO -> publish -> reload


def test_full_csharp_socket_to_live_ppo_and_hot_reload(
        tmp_path: Path, frozen_vocabulary: Vocabulary,
        csharp_frames: tuple[dict[str, bytes], dict]) -> None:
    frames, manifest = csharp_frames
    assert manifest["encoder_sha_u64"] == schema.ENCODER_SHA_U64
    assert manifest["schema_hash_u64"] == schema.SCHEMA_HASH_U64
    assert manifest["vocab_version"] == frozen_vocabulary.version_token

    shard_dir = tmp_path / "shards"
    publish_dir = tmp_path / "published"
    trainer = Rl6LiveTrainer(
        _live_config(publish_dir=publish_dir),
        vocabulary=frozen_vocabulary)
    runtime = Rl6InferenceRuntime(
        "MFast-256", device="cpu", vocabulary=frozen_vocabulary,
        state_dict=trainer.module.state_dict(), policy_version=0,
        shard_dir=shard_dir, max_batch_rows=8, max_wait_ms=5.0,
        action_selection="greedy", seed=7)
    path = _free_socket_path(tmp_path)
    thread, ready, stop, failure, server_report = _serve_in_thread(runtime, path)
    assert ready.wait(10.0)
    names = ("combat", "map", "shop", "event", "select", "reward")
    v0_rows: list[dict] = []
    try:
        with Dhr1UnixClient(path, timeout_s=120.0) as client:
            # First send a refused commit and prove it is discarded (never admitted).
            refused = client.exchange(frames["combat"], 900, 9999)
            assert refused.status is DirectReceiptStatus.Delivered
            refused_ack = client.send_commit_ack(
                CommitAckPayload(
                    receipt_id=refused.receipt_id,
                    commit_status=DirectReceiptStatus.NotStarted,
                    terminal=False, outcome_class=0, ascension=0, combat=True,
                    reward=0.0, hp_target=50.0, episode_id=9999, step_index=0,
                ),
                next_snapshot_id=900, control_token=9999,
            )
            assert refused_ack.status is DirectReceiptStatus.Delivered

            # Send a real 6-step contiguous episode ending with a terminal +1.0 win.
            for index, name in enumerate(names):
                receipt = client.exchange(frames[name], index + 1, 1000)
                assert receipt.status is DirectReceiptStatus.Delivered, name
                assert receipt.receipt_id > 0
                is_last = index == len(names) - 1
                ack = client.send_commit_ack(
                    CommitAckPayload(
                        receipt_id=receipt.receipt_id,
                        commit_status=DirectReceiptStatus.Delivered,
                        terminal=is_last,
                        outcome_class=WIN_CLASS if is_last else 0,
                        ascension=0,
                        combat=(name == "combat"),
                        reward=1.0 if is_last else 0.0,
                        hp_target=42.0,
                        episode_id=1001,
                        step_index=index,
                    ),
                    next_snapshot_id=index + 2,
                    control_token=1000,
                )
                assert ack.status is DirectReceiptStatus.Delivered, name
            runtime.flush()

            stats = runtime.stats()
            assert stats["rows"] == len(names)
            assert stats["commits_failed"] == 1
            assert stats["pages_flushed"] >= 1
            sidecars = _sidecars(shard_dir)
            assert len(sidecars) >= 1
            pages = _pages(shard_dir)
            assert len(pages) == len(sidecars)
            for sidecar in sidecars:
                assert sidecar["schema"] == RL6_SIDECAR_SCHEMA
                assert sidecar["vocab_digest"] == frozen_vocabulary.digest
                assert sidecar["schema_hash_u64"] == schema.SCHEMA_HASH_U64
                assert sidecar["encoder_sha_u64"] == schema.ENCODER_SHA_U64
                assert sidecar["policy_version"] == 0
                assert sidecar["row_count"] == len(sidecar["rows"])
                for row in sidecar["rows"]:
                    for key in ("action", "old_logp", "step", "trajectory_id",
                                "outcome_probs", "value", "combat", "ascension",
                                "terminal", "reward", "outcome_class", "hp_target",
                                "action_index", "behavior_logp", "step_index",
                                "episode_id", "receipt_id", "row_index",
                                "value_logits", "committed", "next_snapshot_id"):
                        assert key in row, key
                    assert row["committed"] is True
                    assert row["action"] == row["action_index"]
                    assert row["old_logp"] == pytest.approx(row["behavior_logp"])
                    assert row["step"] == row["step_index"]
                    assert row["trajectory_id"] == row["episode_id"]
                    assert len(row["outcome_probs"]) == 53
                    assert sum(row["outcome_probs"]) == pytest.approx(1.0, abs=1e-5)
                    assert all(value >= 0.0 for value in row["outcome_probs"])
                    assert row["receipt_id"] > 0
                    expected_value = float(
                        torch.tensor(row["outcome_probs"], dtype=torch.float64)
                        @ outcome_reward_table(dtype=torch.float64)[row["ascension"]])
                    assert row["value"] == pytest.approx(expected_value, abs=1e-6)
                    v0_rows.append(row)
            assert len(v0_rows) == len(names)
            assert v0_rows[-1]["terminal"] is True and v0_rows[-1]["reward"] == pytest.approx(1.0)
            assert all(row["terminal"] is False for row in v0_rows[:-1])

            # Directly open the emitter's own committed bytes: no adapter, no conversion.
            dataset = Rl6ShardDataset(shard_dir, vocabulary=frozen_vocabulary,
                                      require_committed=True)
            try:
                assert len(dataset) == len(names)
                assert all(sidecar.vocab_digest == frozen_vocabulary.digest
                           for sidecar in dataset.sidecars)
                prepared = dataset.batch(list(range(len(dataset))))
            finally:
                dataset.close()
            assert all(float(value) <= 0.0 for value in prepared.targets.old_logp)
            # Terminal +1.0 win class mass propagates backward into earlier step soft targets!
            assert prepared.targets.terminal_mask is not None
            assert prepared.targets.terminal_mask[-1].item() is True
            assert prepared.targets.outcome_soft is not None
            assert (
                float(prepared.targets.outcome_soft[0, WIN_CLASS])
                > float(v0_rows[0]["outcome_probs"][WIN_CLASS])
            )
            expected_logps = [row["behavior_logp"] for row in v0_rows]
            for expected, emitted in zip(expected_logps, prepared.targets.old_logp,
                                         strict=True):
                assert emitted.item() == pytest.approx(expected, abs=1e-6)

            before_parameters = {
                name: parameter.detach().clone()
                for name, parameter in trainer.module.named_parameters()}
            before_ema = {
                name: parameter.detach().clone()
                for name, parameter in trainer.ema.named_parameters()}
            first = trainer.step_ppo(prepared)
            assert first["stepped"] is True
            assert math.isfinite(float(first["loss"]))
            assert first["policy_version"] == 1
            assert first["head_lr_decoupled"] is True
            assert first["head_lr_at_step_zero"] == pytest.approx(
                trainer.config.train.head_lr)
            assert first["lr_head"] == pytest.approx(trainer.config.train.head_lr)
            assert any(not torch.equal(parameter.detach(), before_parameters[name])
                       for name, parameter in trainer.module.named_parameters())
            ema_after = dict(trainer.ema.named_parameters())
            changed = [name for name in before_ema
                       if not torch.equal(ema_after[name].detach(), before_ema[name])]
            assert changed
            decay = float(trainer.config.train.ema_decay)
            name = changed[0]
            expected = decay * before_ema[name] + (
                1.0 - decay) * dict(trainer.module.named_parameters())[name].detach()
            assert torch.allclose(ema_after[name].detach(), expected,
                                  atol=1e-7, rtol=0.0)

            second = trainer.step_ppo(prepared)
            assert second["stepped"] is True
            assert second["policy_version"] == 2
            assert math.isfinite(float(second["loss"]))
            record = trainer.publish()
            assert record["policy_version"] == 2
            assert (publish_dir / "latest.json").is_file()

            reloaded = runtime.reload_from_published(publish_dir)
            assert reloaded["reloaded"] is True
            assert reloaded["policy_version"] == 2
            assert reloaded["max_abs_logp_delta"] <= LOGPROB_TOLERANCE
            assert reloaded["parity"] is not None
            assert runtime.policy_version == 2

            # Same frame, same Unix socket -> v2 committed episode.
            receipt_v2 = client.exchange(frames["combat"], 99, 1000)
            assert receipt_v2.status is DirectReceiptStatus.Delivered
            ack_v2 = client.send_commit_ack(
                CommitAckPayload(
                    receipt_id=receipt_v2.receipt_id,
                    commit_status=DirectReceiptStatus.Delivered,
                    terminal=True, outcome_class=WIN_CLASS, ascension=0, combat=True,
                    reward=1.0, hp_target=42.0, episode_id=1002, step_index=0,
                ),
                next_snapshot_id=100, control_token=1000,
            )
            assert ack_v2.status is DirectReceiptStatus.Delivered
            runtime.flush()
        v2_sidecars = [sidecar for sidecar in _sidecars(shard_dir)
                       if sidecar["policy_version"] == 2]
        assert len(v2_sidecars) == 1
        v2_row = v2_sidecars[0]["rows"][0]
        assert v2_sidecars[0]["vocab_digest"] == frozen_vocabulary.digest
        assert v2_row["policy_version"] == 2
        assert v2_row["step"] == 0
        assert v2_row["action"] == receipt_v2.action_index
        # The v2 page was actually emitted by the reloaded weights.
        v0_combat = v0_rows[0]
        assert v2_row["behavior_logp"] != pytest.approx(
            v0_combat["behavior_logp"], abs=1e-6)
        assert v2_row["value_logits"] != v0_combat["value_logits"]
        # A later opener sees both the v0 episode and the v2 episode.
        dataset = Rl6ShardDataset(shard_dir, vocabulary=frozen_vocabulary,
                                  require_committed=True)
        try:
            assert len(dataset) == len(names) + 1
        finally:
            dataset.close()
    finally:
        stop.set()
        thread.join(30.0)
        runtime.close()
    assert not thread.is_alive()
    assert failure == []
    assert server_report["server"]["decisions"] == len(names) + 2
    assert server_report["server"]["commit_acks"] == len(names) + 2
    assert server_report["runtime"]["reloads"] == 1


# ---------------------------------------------------------------------------
# Test 2: distillation -> checkpoint handoff -> PPO -> publish -> inference


def test_distillation_checkpoint_ppo_publish_and_inference_reload(
        tmp_path: Path, frozen_vocabulary: Vocabulary) -> None:
    observations = {
        "combat": combat_observation(),
        "shop": shop_observation(),
        "event": event_observation(),
        "map": map_observation(),
    }
    frames = {name: encode_observation(observation,
                                       vocabulary=frozen_vocabulary).wire
              for name, observation in observations.items()}
    publish_dir = tmp_path / "published"
    config = _live_config(publish_dir=publish_dir,
                          learning_rate=1e-4, head_lr=1e-4, seed=11)
    trainer = Rl6LiveTrainer(config, vocabulary=frozen_vocabulary)
    v1_dir = tmp_path / "shards-v1"
    runtime = Rl6InferenceRuntime(
        "MFast-256", device="cpu", vocabulary=frozen_vocabulary,
        state_dict=trainer.module.state_dict(), policy_version=1,
        shard_dir=v1_dir, max_batch_rows=8, max_wait_ms=5.0,
        action_selection="greedy")
    try:
        for index, name in enumerate(frames):
            decision = runtime.process(frames[name], snapshot_id=index + 1,
                                       control_token=2000)
            is_last = index == len(frames) - 1
            runtime.acknowledge_commit(CommitAckPayload(
                receipt_id=decision.receipt_id,
                commit_status=DirectReceiptStatus.Delivered,
                terminal=is_last, outcome_class=WIN_CLASS if is_last else 0,
                ascension=0, combat=(name == "combat"),
                reward=1.0 if is_last else 0.0, hp_target=40.0,
                episode_id=2001, step_index=index,
            ), next_snapshot_id=index + 2)
        runtime.flush()
        dataset = Rl6ShardDataset(v1_dir, vocabulary=frozen_vocabulary,
                                  require_committed=True)
        try:
            prepared = dataset.batch(list(range(len(dataset))))
        finally:
            dataset.close()
        teacher = _one_hot_teacher(prepared.batch)
        zero = torch.zeros(prepared.batch.batch_size, dtype=torch.bool)
        kls: list[float] = []
        for _ in range(3):
            telemetry = trainer.step_distill(Rl6DistillBatch(
                batch=prepared.batch, teacher_probs=teacher,
                outcome_targets=prepared.targets.outcome_classes,
                hp_targets=prepared.targets.hp_targets,
                outcome_mask=zero, hp_mask=zero, rows=prepared.rows))
            assert telemetry["stepped"] is True
            assert math.isfinite(float(telemetry["student_kl"]))
            kls.append(float(telemetry["student_kl"]))
        assert kls[-1] <= kls[0]
        assert trainer.policy_version == 3

        checkpoint_path = save_checkpoint(trainer.snapshot(), tmp_path / "distilled.safetensors")
        restored = load_checkpoint(checkpoint_path,
                                   expected=trainer.contract)
        assert restored.policy_version == 3
        ppo_trainer = Rl6LiveTrainer(config, checkpoint=restored,
                                     vocabulary=frozen_vocabulary)
        assert ppo_trainer.policy_version == restored.policy_version
        assert ppo_trainer.optimizer_step == restored.optimizer_step
    finally:
        runtime.close()

    # The inference service starts from exactly the handed-off checkpoint, so
    # the old_logp it emits is the trainer's own policy.
    v2_dir = tmp_path / "shards-v2"
    runtime = Rl6InferenceRuntime(
        "MFast-256", device="cpu", vocabulary=frozen_vocabulary,
        state_dict=restored.model_state,
        policy_version=restored.policy_version,
        shard_dir=v2_dir, max_batch_rows=8, max_wait_ms=5.0,
        action_selection="greedy")
    try:
        served = runtime.process(frames["combat"], snapshot_id=1, control_token=3000)
        runtime.acknowledge_commit(CommitAckPayload(
            receipt_id=served.receipt_id,
            commit_status=DirectReceiptStatus.Delivered,
            terminal=True, outcome_class=WIN_CLASS, ascension=0, combat=True,
            reward=1.0, hp_target=40.0, episode_id=3001, step_index=0,
        ), next_snapshot_id=2)
        runtime.flush()
        dataset = Rl6ShardDataset(v2_dir, vocabulary=frozen_vocabulary,
                                  require_committed=True)
        try:
            prepared = dataset.batch([0])
        finally:
            dataset.close()
        assert prepared.targets.old_logp[0].item() == pytest.approx(
            served.behavior_logp, abs=1e-6)
        telemetry = ppo_trainer.step_ppo(prepared)
        assert telemetry["stepped"] is True
        assert telemetry["policy_version"] == restored.policy_version + 1
        assert math.isfinite(float(telemetry["loss"]))
        record = ppo_trainer.publish()
        assert record["policy_version"] == telemetry["policy_version"]
        reloaded = runtime.reload_from_published(publish_dir)
        assert reloaded["reloaded"] is True
        assert reloaded["policy_version"] == record["policy_version"]
        assert reloaded["max_abs_logp_delta"] <= LOGPROB_TOLERANCE

        # The EMA path is the same atomic handoff with the EMA weights.
        snapshot = ppo_trainer.snapshot()
        ema_checkpoint = replace(snapshot, policy_version=snapshot.policy_version + 1)
        ema_path = save_checkpoint(ema_checkpoint, tmp_path / "ema.safetensors")
        ema_reload = runtime.reload_from_checkpoint(ema_path, use_ema=True)
        assert ema_reload["reloaded"] is True
        assert ema_reload["policy_version"] == ema_checkpoint.policy_version
        assert ema_reload["max_abs_logp_delta"] <= LOGPROB_TOLERANCE
        assert runtime.policy_version == ema_checkpoint.policy_version
    finally:
        runtime.close()


# ---------------------------------------------------------------------------
# Test 3: contract tamper fail-closed across the seam


def test_tampered_sidecar_and_checkpoint_fail_closed(
        tmp_path: Path, frozen_vocabulary: Vocabulary) -> None:
    frame = encode_observation(combat_observation(),
                               vocabulary=frozen_vocabulary).wire
    shard_dir = tmp_path / "shards"
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=frozen_vocabulary,
        policy_version=1, shard_dir=shard_dir, action_selection="greedy")
    try:
        before = runtime.process(frame, snapshot_id=1, control_token=77)
        runtime.acknowledge_commit(CommitAckPayload(
            receipt_id=before.receipt_id,
            commit_status=DirectReceiptStatus.Delivered,
            terminal=True, outcome_class=WIN_CLASS, ascension=0, combat=True,
            reward=1.0, hp_target=40.0, episode_id=77, step_index=0,
        ), next_snapshot_id=2)
        runtime.flush()
        model_before = runtime.model
        dataset = Rl6ShardDataset(shard_dir, vocabulary=frozen_vocabulary,
                                  require_committed=True)
        try:
            assert len(dataset) == 1
        finally:
            dataset.close()

        def _tampered(name: str, mutate: Callable[[dict], None]) -> Path:
            target = tmp_path / name
            _copy_shards(shard_dir, target)
            for sidecar_path in target.glob("*.rollout.json"):
                record = json.loads(sidecar_path.read_bytes())
                mutate(record)
                sidecar_path.write_bytes(json.dumps(record).encode("utf-8"))
            return target

        def _bad_vocab(record: dict) -> None:
            record["vocab_digest"] = "0" * 64

        def _bad_page(record: dict) -> None:
            digest = record["page_sha256"]
            record["page_sha256"] = ("1" if digest[0] != "1" else "2") + digest[1:]

        def _bad_schema(record: dict) -> None:
            record["schema_hash_u64"] = int(record["schema_hash_u64"]) + 1

        def _bad_hex(record: dict) -> None:
            record["page_sha256"] = "z" * 64

        for name, mutate, code in (
                ("vocab", _bad_vocab, "vocab_digest"),
                ("page", _bad_page, "page_digest"),
                ("schema", _bad_schema, "schema_hash"),
                ("hex", _bad_hex, "page_digest")):
            directory = _tampered(f"tampered-{name}", mutate)
            with pytest.raises(Rl6RunnerError, match=code):
                Rl6ShardDataset(directory, vocabulary=frozen_vocabulary)

        # A plain alias-only row (Wave 4B names) is accepted by the reader.
        sidecar_path = next(shard_dir.glob("*.rollout.json"))
        original = json.loads(sidecar_path.read_bytes())
        legacy = dict(original, schema="stpd/p1-rl6-rollout-1")
        parsed = Rl6RolloutSidecar.from_json(legacy)
        assert parsed.page_id == original["page_id"]
        assert "stpd/p1-rl6-rollout-1" in RL6_SIDECAR_SCHEMAS
        aliased = json.loads(json.dumps(original))
        row = aliased["rows"][0]
        row["action"] = row.pop("action_index")
        row["old_logp"] = row.pop("behavior_logp")
        row["step"] = row.pop("step_index")
        row["trajectory_id"] = row.pop("episode_id")
        parsed = Rl6RolloutSidecar.from_json(aliased)
        assert parsed.rows[0].action == row["action"]
        assert parsed.rows[0].step == row["step"]

        # A missing publication is an exact idempotent no-op for polling.
        assert runtime.reload_from_published(tmp_path / "missing") == {
            "reloaded": False, "policy_version": 1}
        same_version = Rl6WeightPublisher(tmp_path / "same-version")
        same_version.publish(_checkpoint_from_runtime(runtime, version=1))
        assert runtime.reload_from_published(same_version.root) == {
            "reloaded": False, "policy_version": 1}

        # Tampered checkpoint contract: both APIs reject it, the serving v1
        # model keeps producing identical decisions.
        good = _checkpoint_from_runtime(runtime, version=2)
        bad_checkpoints = (
            replace(good, vocab_digest="e" * 64),
            replace(good, schema_hash_u64=good.schema_hash_u64 + 1),
            replace(good, encoder_sha_u64=good.encoder_sha_u64 + 1),
        )
        for index, bad in enumerate(bad_checkpoints):
            path = save_checkpoint(bad, tmp_path / f"bad-{index}.safetensors")
            with pytest.raises(Rl6CheckpointError):
                runtime.reload_from_checkpoint(path)
            assert runtime.policy_version == 1
        publisher = Rl6WeightPublisher(tmp_path / "bad-published")
        publisher.publish(bad_checkpoints[0])
        with pytest.raises(Rl6CheckpointError, match="vocab_digest"):
            runtime.reload_from_published(publisher.root)
        assert runtime.policy_version == 1
        assert runtime.model is model_before

        after = runtime.process(frame, snapshot_id=1, control_token=77)
        assert after.action_index == before.action_index
        assert after.behavior_logp == pytest.approx(before.behavior_logp, abs=1e-12)
        assert after.value_logits == before.value_logits
    finally:
        runtime.close()


# ---------------------------------------------------------------------------
# Service wiring: the GPU-0 poller hot-reloads latest.json


def test_publication_poller_hot_reloads_latest_without_restart(
        tmp_path: Path, frozen_vocabulary: Vocabulary) -> None:
    frame = encode_observation(combat_observation(),
                               vocabulary=frozen_vocabulary).wire
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=frozen_vocabulary,
        action_selection="greedy")
    try:
        before = runtime.process(frame, snapshot_id=1, control_token=5)
        publisher = Rl6WeightPublisher(tmp_path / "published")
        checkpoint = _checkpoint_from_runtime(runtime, version=2)
        generator = torch.Generator().manual_seed(13)
        perturbed = {
            name: value + torch.randn(value.shape, generator=generator) * 1e-3
            for name, value in checkpoint.model_state.items()}
        checkpoint = replace(
            checkpoint, model_state=perturbed,
            ema_state={name: value.clone() for name, value in perturbed.items()})
        publisher.publish(checkpoint)
        report: dict[str, object] = {
            "polls": 0, "reloads": 0, "consecutive_errors": 0,
            "policy_version": 1, "last_error": None}
        stop = threading.Event()
        thread = threading.Thread(
            target=_poll_rl6_publications,
            args=(runtime, str(publisher.root)),
            kwargs={"interval_s": 0.01, "stop": stop, "report": report},
            daemon=True)
        thread.start()
        deadline = time.monotonic() + 10.0
        try:
            while time.monotonic() < deadline and not report["reloads"]:
                time.sleep(0.02)
        finally:
            stop.set()
            thread.join(10.0)
        assert report["last_error"] is None
        assert report["reloads"] == 1
        assert runtime.policy_version == 2
        after = runtime.process(frame, snapshot_id=2, control_token=6)
        assert after.policy_version == 2
        assert after.behavior_logp != pytest.approx(before.behavior_logp, abs=1e-9)
    finally:
        runtime.close()


def test_rl6_dhr1_cli_accepts_publish_dir_and_poll_interval(tmp_path: Path) -> None:
    namespace = rl6_dhr1_parser().parse_args(
        ["--socket", str(tmp_path / "dhr1.sock"),
         "--shard-dir", str(tmp_path / "shards"),
         "--publish-dir", str(tmp_path / "published"),
         "--poll-interval-s", "0.25"])
    assert namespace.publish_dir == str(tmp_path / "published")
    assert namespace.poll_interval_s == pytest.approx(0.25)
    assert rl6_dhr1_parser().parse_args(
        ["--socket", "/tmp/dhr1.sock",
         "--shard-dir", "/tmp/shards"]).publish_dir is None
