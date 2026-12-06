"""RL5 -> RL6 real-teacher distillation exporter: integrity and live-learner E2E.

The fixtures are real public P1 observations encoded through the frozen P1v3
vocabulary and, in the checkpoint tests, a real (tiny) RL5 ``MStd`` instantiated
from the public v2 vocabulary.  The end-to-end tests feed the exporter's own
directory straight into ``run_learner(..., entry="distill_5m")``; there is no
teacher-file rewrite, index mapping or page/sidecar adaptation in between.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from test_p1_v3_contract import (
    combat_observation,
    event_observation,
    map_observation,
    select_observation,
    shop_observation,
)

from stpd.p1.data import digest as sha256_hex
from stpd.p1.data import json_bytes
from stpd.p1.execution import MStdExecution
from stpd.p1.export import input_spec
from stpd.p1.input import V2_R19_INPUT_SPEC
from stpd.p1.model import MStd
from stpd.p1.v3.batch import open_page
from stpd.p1.v3.vocab import Vocabulary
from stpd.p1.vocabulary import public_vocabulary
from stpd.rl.rl6_checkpoint import load_checkpoint, save_checkpoint
from stpd.rl.rl6_heads import OUTCOME_CLASSES
from stpd.rl.rl6_runner import (
    RL6_DEFAULT_VOCAB_PATH,
    RL6_TEACHER_FILENAME,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6ShardDataset,
    Rl6TrainConfig,
    _resolve_teacher,
    run_learner,
)
from stpd.rl.rl6_teacher_export import (
    MANIFEST_FILENAME,
    TEACHER_EXPORT_SCHEMA,
    TEACHER_SUPERVISION_SCHEMA,
    CallableTeacherScorer,
    Rl5CheckpointTeacherScorer,
    TeacherExportError,
    TeacherScore,
    export_teacher_distillation_shards,
    main,
    observe_catalog_binding,
    validate_teacher_probabilities,
)
from stpd.workers.checkpoint_codec import encode_checkpoint

ROOT = Path(__file__).resolve().parents[2]
SURFACES = {
    "combat": combat_observation,
    "map": map_observation,
    "shop": shop_observation,
    "event": event_observation,
    "select": select_observation,
}


# ---------------------------------------------------------------------------
# fixtures and helpers


@pytest.fixture(scope="module")
def p1v3_vocabulary() -> Vocabulary:
    return Vocabulary.loads((ROOT / RL6_DEFAULT_VOCAB_PATH).read_bytes())


def _semantic_teacher(vocabulary: Vocabulary) -> CallableTeacherScorer:
    """A test teacher whose logits come from public catalog semantics, not indices."""

    def score(observation: dict[str, Any]) -> TeacherScore:
        binding = observe_catalog_binding(observation, vocabulary=vocabulary)
        logits = []
        for entry in observation["catalog"]:
            payload = json.dumps({key: entry.get(key) for key in (
                "kind", "subject", "target", "label", "previews", "targets",
            )}, sort_keys=True).encode()
            logits.append(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64)
        probabilities = torch.softmax(torch.tensor(logits), -1).tolist()
        return TeacherScore(tuple(probabilities), binding.catalog_digest,
                            binding.action_count, "semantic-test-teacher")

    return CallableTeacherScorer(score)


def _record(observation: dict[str, Any], trajectory: str, step: int, *,
            terminal: bool = True, **overrides: Any) -> dict[str, Any]:
    scene = observation.get("scene")
    family = scene.get("family") if isinstance(scene, dict) else None
    value: dict[str, Any] = {
        "observation": observation,
        "trajectory_id": trajectory,
        "step": step,
        "action": 0,
        "terminal": terminal,
        "outcome_class": 49,  # natural victory: legal at every public progress
        "combat": family == "combat",
        "reward": 1.0 if terminal else 0.0,
        "value": 0.5,
        "hp_target": 10.0,
        "old_logp": -1.0,
        "policy_version": 1,
    }
    value.update(overrides)
    return value


def _one_hot_outcome(index: int) -> list[float]:
    row = [0.0] * OUTCOME_CLASSES
    row[index] = 1.0
    return row


def _export(tmp_path: Path, records: list[dict[str, Any]], vocabulary: Vocabulary, *,
            teacher: Any | None = None, **options: Any) -> tuple[Path, dict[str, Any]]:
    output = tmp_path / "export"
    manifest = export_teacher_distillation_shards(
        records, teacher=teacher or _semantic_teacher(vocabulary),
        vocabulary=vocabulary, output_dir=output, **options)
    return output, manifest


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


# ---------------------------------------------------------------------------
# exported artifacts


def test_export_five_public_surfaces_writes_immutable_bound_shards(tmp_path,
                                                                   p1v3_vocabulary):
    records: list[dict[str, Any]] = []
    for name, factory in SURFACES.items():
        observation = factory()
        records.append(_record(observation, f"surface-{name}", 0))
        assert observation["catalog"]
    # A real two-step episode, split across a page boundary, proves the assembled
    # sidecar path (a non-terminal first row and a terminal last row).
    records.append(_record(combat_observation(), "episode", 0, terminal=False,
                           outcome_probs=_one_hot_outcome(49)))
    records.append(_record(map_observation(), "episode", 1))
    output, manifest = _export(tmp_path, records, p1v3_vocabulary, page_rows=2)

    assert manifest["schema"] == TEACHER_EXPORT_SCHEMA
    assert manifest["total_rows"] == len(records)
    assert manifest["rejected_rows"] == 0
    assert manifest["rejections"] == []
    assert manifest["vocab_digest"] == p1v3_vocabulary.digest
    assert manifest["schema_hash_u64"] > 0
    assert manifest["encoder_sha_u64"] > 0
    assert manifest["temperature"] == 1.0
    assert manifest["teacher_id"] == "semantic-test-teacher"
    assert manifest["teacher_file"] == RL6_TEACHER_FILENAME
    assert math.isfinite(manifest["mean_teacher_entropy"])
    assert manifest["mean_teacher_entropy"] > 0.0
    assert len(manifest["pages"]) == 4
    assert sum(page["rows"] for page in manifest["pages"]) == len(records)
    assert (output / MANIFEST_FILENAME).is_file()
    assert not list(output.glob(".teacher-rows.jsonl"))
    assert not list(output.glob(".*tmp*"))

    page_paths = sorted(output.glob("*.p1v3page"))
    assert [path.name for path in page_paths] == manifest["page_files"]
    from stpd.p1.v3 import schema
    for path, meta in zip(page_paths, sorted(manifest["pages"],
                                             key=lambda item: item["page"]), strict=True):
        sidecar_path = output / meta["sidecar"]
        assert sidecar_path.name.endswith(".p1v3page.rollout.json")
        sidecar = _read_json(sidecar_path)
        assert sidecar["schema"] == "stpd/rl6-rollout-sidecar-1"
        assert sidecar["page_id"] == meta["page_id"]
        assert sidecar["page_sha256"] == meta["page_sha256"]
        assert sidecar["row_count"] == meta["rows"]
        assert sidecar["vocab_digest"] == p1v3_vocabulary.digest
        assert sidecar["schema_hash_u64"] == schema.SCHEMA_HASH_U64
        assert sidecar["encoder_sha_u64"] == schema.ENCODER_SHA_U64
        page = open_page(path)
        try:
            page.verify(vocabulary=p1v3_vocabulary, full=True)
            assert page.page_sha256.hex() == meta["page_sha256"]
            with pytest.raises(AttributeError):
                page.page_id = "mutated"  # type: ignore[misc]
        finally:
            page.close()

    teacher = _read_json(output / RL6_TEACHER_FILENAME)
    assert teacher["schema"] == TEACHER_SUPERVISION_SCHEMA
    assert teacher["teacher_id"] == "semantic-test-teacher"
    assert teacher["vocab_digest"] == p1v3_vocabulary.digest
    assert teacher["temperature"] == 1.0
    table = {(row["trajectory_id"], row["step"]): row for row in teacher["rows"]}
    assert len(table) == len(teacher["rows"]) == len(records)
    assert set(table) == {(record["trajectory_id"], record["step"]) for record in records}
    entropies = []
    for row in teacher["rows"]:
        probabilities = validate_teacher_probabilities(
            row["probabilities"], row["catalog_len"])
        entropies.append(-math.fsum(value * math.log(value)
                                    for value in probabilities if value > 0))
    assert manifest["mean_teacher_entropy"] == pytest.approx(
        math.fsum(entropies) / len(entropies), rel=1e-12)

    dataset = Rl6ShardDataset.from_directory(
        output, vocabulary=p1v3_vocabulary, require_committed=True)
    try:
        assert len(dataset) == len(records)
        assert dataset.page_count == len(page_paths)
        for index, row in enumerate(dataset.rows):
            record = table[(row.trajectory_id, row.step)]
            count, catalog_digest = dataset.catalog(index)
            assert record["catalog_len"] == count
            assert record["catalog_digest"] == catalog_digest
            assert math.isclose(math.fsum(record["probabilities"]), 1.0, abs_tol=1e-5)
    finally:
        dataset.close()


def test_export_is_atomic_and_refuses_a_non_empty_output(tmp_path, p1v3_vocabulary):
    output, _manifest = _export(tmp_path, [_record(combat_observation(), "t0", 0)],
                                p1v3_vocabulary)
    assert output.is_dir()
    with pytest.raises(TeacherExportError, match="output_not_empty"):
        export_teacher_distillation_shards(
            [_record(combat_observation(), "t1", 0)],
            teacher=_semantic_teacher(p1v3_vocabulary),
            vocabulary=p1v3_vocabulary, output_dir=output)


# ---------------------------------------------------------------------------
# direct end-to-end integration with the live learner


def _run_learner_from_export(tmp_path: Path, output: Path, *,
                             monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any],
                                                                       list[float]]:
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    dataplane = {"rl6": {
        "mode": "rl6_mfast", "model_arch": "mfast_192",
        "shard_root": str(output), "entry": "distill_5m",
        "microbatch_rows": 10, "distill_rows": 100, "ppo_steps": 1,
        "poll_seconds": 0.01, "publish_every": 1, "target_kl": 0.0,
        "value_coef": 0.0, "hp_coef": 0.0,
        "learning_rate": 1e-5, "head_lr": 1e-5,
        "distill_temperature": 2.0, "distill_decay_steps": 0,
        "vocab_path": str(ROOT / RL6_DEFAULT_VOCAB_PATH),
    }}
    config = SimpleNamespace(rl6_mode=True, device="cpu", seed=2, threads=1,
                             lr=3.0e-4, wall_seconds=180.0)
    kls: list[float] = []
    original = Rl6LiveTrainer.step_distill

    def recording_step_distill(self: Rl6LiveTrainer, batch: Any, **kwargs: Any
                               ) -> dict[str, Any]:
        telemetry = original(self, batch, **kwargs)
        kls.append(float(telemetry["student_kl"]))
        return telemetry

    monkeypatch.setattr(Rl6LiveTrainer, "step_distill", recording_step_distill)
    summary = run_learner(config, work, SimpleNamespace(dataplane=dataplane))
    return summary, kls


def test_exported_directory_feeds_run_learner_and_kl_decreases_monotonically(
        tmp_path, p1v3_vocabulary, monkeypatch):
    records = [_record(factory(), f"run-{index}-{name}", 0)
               for index in range(2)
               for name, factory in SURFACES.items()]
    output, manifest = _export(tmp_path, records, p1v3_vocabulary, page_rows=10)
    assert manifest["total_rows"] == 10

    summary, kls = _run_learner_from_export(tmp_path, output, monkeypatch=monkeypatch)

    assert summary["mode"] == "distill_then_ppo"
    assert summary["distillation"]["rows"] == 100
    assert summary["distillation"]["steps"] == 10
    assert len(kls) == 10
    assert all(later <= earlier for earlier, later in zip(kls, kls[1:], strict=False))
    assert kls[-1] < kls[0]
    assert summary["distillation"]["first_kl"] == pytest.approx(kls[0], rel=1e-6)
    assert summary["distillation"]["last_kl"] == pytest.approx(kls[-1], rel=1e-6)
    # The same trainer state handed off to live PPO, with no converter in between.
    assert summary["handoff"]["verified"] is True
    assert summary["handoff"]["vocab_digest"] == p1v3_vocabulary.digest
    assert summary["ppo"]["steps"] == 1
    assert summary["policy_version"] > summary["distillation"]["policy_version"]
    latest = json.loads((tmp_path / "work" / "rl6-publish" / "latest.json").read_bytes())
    assert latest["vocab_digest"] == p1v3_vocabulary.digest
    assert (tmp_path / "work" / "learner-summary.json").is_file()


def test_handoff_checkpoint_saves_and_reloads_into_live_ppo(tmp_path, p1v3_vocabulary):
    records = [_record(factory(), f"handoff-{name}", 0)
               for name, factory in SURFACES.items()]
    output, _manifest = _export(tmp_path, records, p1v3_vocabulary, page_rows=5)
    dataset = Rl6ShardDataset.from_directory(
        output, vocabulary=p1v3_vocabulary, require_committed=True)
    try:
        teacher = _resolve_teacher({}, shard_root=str(output))
        assert teacher is not None
        config = Rl6LiveConfig(
            model_arch="mfast_192", device="cpu", seed=7, publish_dir=None,
            train=Rl6TrainConfig(
                microbatch_rows=5, target_kl=0.0, value_coef=0.0, hp_coef=0.0,
                learning_rate=1e-5, head_lr=1e-5, distill_temperature=2.0,
                distill_decay_steps=0))
        trainer = Rl6LiveTrainer(config, vocabulary=p1v3_vocabulary)
        result = trainer.run_distillation(dataset=dataset, rows=20, teacher=teacher)
        assert result["rows"] == 20 and result["steps"] == 4
        handoff = trainer.snapshot()
        assert handoff.policy_version == 4
        path = save_checkpoint(handoff, tmp_path / "handoff.safetensors")
        loaded = load_checkpoint(path, expected=trainer.contract)
        assert loaded.vocab_digest == p1v3_vocabulary.digest
        assert loaded.policy_version == handoff.policy_version
        restored = Rl6LiveTrainer(config, checkpoint=loaded,
                                  vocabulary=p1v3_vocabulary)
        assert restored.policy_version == handoff.policy_version
        assert restored.optimizer_step == handoff.optimizer_step
        assert restored.total_rows == handoff.total_rows
        prepared = dataset.batch(list(range(len(dataset.rows))))
        telemetry = restored.step_ppo(prepared)
        assert telemetry["stepped"] is True
        assert telemetry["mode"] == "ppo"
        assert restored.policy_version == handoff.policy_version + 1
    finally:
        dataset.close()


# ---------------------------------------------------------------------------
# fail-closed contracts


def _single_record(*, step: int = 0, **overrides: Any) -> dict[str, Any]:
    return _record(combat_observation(), "reject", step, **overrides)


@pytest.mark.parametrize(("name", "factory"), [
    ("digest", lambda binding, good: TeacherScore(
        tuple(good), "0" * 64, binding.action_count, "bad-teacher")),
    ("action_count", lambda binding, good: TeacherScore(
        tuple([1.0 / (binding.action_count + 1)] * (binding.action_count + 1)),
        binding.catalog_digest, binding.action_count + 1, "bad-teacher")),
    ("not_normalized", lambda binding, good: TeacherScore(
        tuple([good[0] + 0.5] + good[1:]), binding.catalog_digest,
        binding.action_count, "bad-teacher")),
    ("nan", lambda binding, good: TeacherScore(
        (float("nan"), *good[1:]), binding.catalog_digest,
        binding.action_count, "bad-teacher")),
    ("negative", lambda binding, good: TeacherScore(
        (-0.1, *good[1:]), binding.catalog_digest,
        binding.action_count, "bad-teacher")),
])
def test_mismatched_teacher_rows_are_rejected_and_counted(tmp_path, p1v3_vocabulary,
                                                          name, factory):
    observation = combat_observation()
    binding = observe_catalog_binding(observation, vocabulary=p1v3_vocabulary)
    good = [1.0 / binding.action_count] * binding.action_count
    bad = factory(binding, good)
    output, manifest = _export(tmp_path, [_single_record()], p1v3_vocabulary,
                               teacher=lambda _observation: bad)
    assert manifest["total_rows"] == 0
    assert manifest["rejected_rows"] == 1
    assert manifest["pages"] == []
    assert manifest["rejections"][0]["code"] in {
        "teacher_catalog_digest_mismatch", "teacher_action_count_mismatch",
        "teacher_probabilities_not_normalized", "non_finite_teacher_probability",
        "negative_teacher_probability",
    }
    assert not list(output.glob("*.p1v3page"))
    assert _read_json(output / RL6_TEACHER_FILENAME)["rows"] == []


def test_strict_mode_raises_on_a_mismatched_teacher(tmp_path, p1v3_vocabulary):
    observation = combat_observation()
    binding = observe_catalog_binding(observation, vocabulary=p1v3_vocabulary)
    bad = TeacherScore((1.0,) + (0.0,) * (binding.action_count - 1),
                       "0" * 64, binding.action_count, "bad-teacher")
    with pytest.raises(TeacherExportError, match="teacher_catalog_digest_mismatch"):
        export_teacher_distillation_shards(
            [_single_record()], teacher=lambda _observation: bad,
            vocabulary=p1v3_vocabulary, output_dir=tmp_path / "strict",
            strict=True)


def test_rejecting_a_row_after_accepted_steps_breaks_the_trajectory(
        tmp_path, p1v3_vocabulary):
    observation = combat_observation()
    binding = observe_catalog_binding(observation, vocabulary=p1v3_vocabulary)
    good = TeacherScore(tuple([1.0 / binding.action_count] * binding.action_count),
                        binding.catalog_digest, binding.action_count, "good-teacher")
    bad = TeacherScore(tuple(good.action_probs), "1" * 64, binding.action_count,
                       "bad-teacher")
    calls = {"count": 0}

    def teacher(_observation: dict[str, Any]) -> TeacherScore:
        calls["count"] += 1
        return good if calls["count"] == 1 else bad

    records = [
        _single_record(terminal=False, outcome_probs=_one_hot_outcome(49)),
        _single_record(step=1),
    ]
    with pytest.raises(TeacherExportError, match="rejected_row_breaks_trajectory"):
        export_teacher_distillation_shards(
            records, teacher=teacher, vocabulary=p1v3_vocabulary,
            output_dir=tmp_path / "gap")


def test_rejected_first_row_poisons_the_remaining_steps(tmp_path, p1v3_vocabulary):
    observation = combat_observation()
    binding = observe_catalog_binding(observation, vocabulary=p1v3_vocabulary)
    good = TeacherScore(tuple([1.0 / binding.action_count] * binding.action_count),
                        binding.catalog_digest, binding.action_count, "good-teacher")
    bad = TeacherScore(tuple(good.action_probs), "2" * 64, binding.action_count,
                       "bad-teacher")
    calls = {"count": 0}

    def teacher(_observation: dict[str, Any]) -> TeacherScore:
        calls["count"] += 1
        return bad if calls["count"] == 1 else good

    records = [
        _single_record(terminal=False, outcome_probs=_one_hot_outcome(49)),
        _single_record(step=1),
        _record(combat_observation(), "other", 0),
    ]
    output, manifest = _export(tmp_path, records, p1v3_vocabulary, teacher=teacher,
                               page_rows=10)
    assert manifest["total_rows"] == 1
    assert manifest["rejected_rows"] == 2
    assert [row["code"] for row in manifest["rejections"]] == [
        "teacher_catalog_digest_mismatch", "trajectory_after_rejection"]
    teacher_payload = _read_json(output / RL6_TEACHER_FILENAME)
    assert [(row["trajectory_id"], row["step"]) for row in teacher_payload["rows"]] == [
        ("other", 0)]


def test_unfinished_trajectory_tail_is_refused(tmp_path, p1v3_vocabulary):
    with pytest.raises(TeacherExportError, match="trajectory_tail_requires_boundary"):
        _export(tmp_path, [_single_record(terminal=False,
                                         outcome_probs=_one_hot_outcome(49))],
                p1v3_vocabulary)


def test_temperature_is_recorded_and_probabilities_stay_normalized(
        tmp_path, p1v3_vocabulary):
    _output, manifest = _export(
        tmp_path, [_single_record()], p1v3_vocabulary, temperature=2.0)
    assert manifest["temperature"] == 2.0
    teacher = _read_json(tmp_path / "export" / RL6_TEACHER_FILENAME)
    assert teacher["temperature"] == 2.0
    for row in teacher["rows"]:
        validate_teacher_probabilities(row["probabilities"], row["catalog_len"])


# ---------------------------------------------------------------------------
# real frozen RL5 checkpoint scorers


@dataclass(frozen=True)
class _TinyRl5:
    vocabulary: dict[str, Any]
    state: dict[str, torch.Tensor]
    identity: dict[str, Any]
    execution: MStdExecution


@pytest.fixture(scope="module")
def tiny_rl5() -> _TinyRl5:
    vocabulary = public_vocabulary(V2_R19_INPUT_SPEC)
    execution = MStdExecution(
        implementation="experimental-packed-v1", microbatch_size=4,
        scene_attention_area=1 << 26, text_attention_area=1 << 26, cpu_threads=1)
    torch.manual_seed(3)
    model = MStd(vocabulary, execution).eval()
    state = {name: value.detach().clone()
             for name, value in model.state_dict().items()}
    identity = {
        "vocabulary_sha256": sha256_hex(json_bytes(vocabulary)),
        "architecture": model.architecture,
        "input_spec": input_spec(vocabulary),
        "execution": execution.to_dict(),
        "config": {"value_heads": False, "model_size": "standard"},
    }
    return _TinyRl5(vocabulary, state, identity, execution)


def _write_tiny_checkpoint(root: Path, fmt: str, tiny: _TinyRl5) -> Path:
    directory = root / f"tiny-rl5-{fmt}"
    directory.mkdir()
    if fmt == "tensor-tree":
        (directory / "checkpoint.tensor-tree").write_bytes(encode_checkpoint({
            "schema": "stpd/p1-mstd-formal-checkpoint-1",
            "model": tiny.state,
            "vocabulary": tiny.vocabulary,
            "identity": tiny.identity,
        }))
    elif fmt == "pt":
        torch.save({
            "model": tiny.state,
            "vocabulary": tiny.vocabulary,
            "identity": tiny.identity,
        }, directory / "checkpoint.pt")
    elif fmt == "safetensors":
        from safetensors.torch import save_file

        save_file({name: value.contiguous() for name, value in tiny.state.items()},
                  str(directory / "weights.safetensors"))
        (directory / "vocabulary.json").write_bytes(json_bytes(tiny.vocabulary))
    else:  # pragma: no cover - parametrization guard
        raise AssertionError(fmt)
    return directory


@pytest.mark.parametrize("fmt", ["tensor-tree", "pt", "safetensors"])
def test_real_rl5_checkpoint_scorer_loads_and_binds_the_catalog(tmp_path,
                                                                p1v3_vocabulary,
                                                                tiny_rl5, fmt):
    directory = _write_tiny_checkpoint(tmp_path, fmt, tiny_rl5)
    scorer = Rl5CheckpointTeacherScorer(
        directory, p1v3_vocabulary=p1v3_vocabulary, teacher_checkpoint_id="tiny-rl5")
    for factory in (combat_observation, shop_observation, map_observation):
        observation = factory()
        score = scorer.score(observation)
        binding = observe_catalog_binding(observation, vocabulary=p1v3_vocabulary)
        assert score.teacher_checkpoint_id == "tiny-rl5"
        assert score.action_count == binding.action_count
        assert score.catalog_digest == binding.catalog_digest
        assert len(score.action_probs) == binding.action_count
        assert math.isclose(math.fsum(score.action_probs), 1.0, abs_tol=1e-5)
        assert all(math.isfinite(value) and value >= 0.0
                   for value in score.action_probs)
    assert len(scorer.checkpoint_sha256) == 64


def test_real_rl5_checkpoint_export_feeds_the_live_learner(tmp_path, p1v3_vocabulary,
                                                           tiny_rl5):
    directory = _write_tiny_checkpoint(tmp_path, "tensor-tree", tiny_rl5)
    scorer = Rl5CheckpointTeacherScorer(
        directory, p1v3_vocabulary=p1v3_vocabulary, teacher_checkpoint_id="tiny-rl5")
    records = [_record(factory(), f"rl5-{name}", 0)
               for name, factory in (("combat", combat_observation),
                                     ("shop", shop_observation),
                                     ("map", map_observation))]
    output, manifest = _export(tmp_path, records, p1v3_vocabulary, teacher=scorer,
                               page_rows=3)
    assert manifest["teacher_id"] == "tiny-rl5"
    assert manifest["total_rows"] == 3
    assert manifest["rejected_rows"] == 0

    teacher = _resolve_teacher({}, shard_root=str(output))
    assert teacher is not None
    dataset = Rl6ShardDataset.from_directory(
        output, vocabulary=p1v3_vocabulary, require_committed=True)
    try:
        prepared = dataset.batch(list(range(len(dataset.rows))))
        samples = teacher([dataset.rows[index] for index in range(len(dataset.rows))],
                          prepared.batch)
        assert len(samples) == 3
        for index, sample in enumerate(samples):
            count, catalog_digest = dataset.catalog(index)
            assert sample.catalog_len == count
            assert sample.catalog_digest == catalog_digest
            assert math.isclose(math.fsum(sample.probabilities), 1.0, abs_tol=1e-5)
    finally:
        dataset.close()

    work = tmp_path / "work"
    work.mkdir()
    config = SimpleNamespace(rl6_mode=True, device="cpu", seed=4, threads=1,
                             lr=3.0e-4, wall_seconds=180.0)
    dataplane = {"rl6": {
        "mode": "rl6_mfast", "model_arch": "mfast_192",
        "shard_root": str(output), "entry": "distill_5m",
        "microbatch_rows": 3, "distill_rows": 3, "ppo_steps": 1,
        "poll_seconds": 0.01, "publish_every": 1, "target_kl": 0.0,
        "vocab_path": str(ROOT / RL6_DEFAULT_VOCAB_PATH),
    }}
    summary = run_learner(config, work, SimpleNamespace(dataplane=dataplane))
    assert summary["mode"] == "distill_then_ppo"
    assert summary["distillation"]["rows"] == 3
    assert summary["handoff"]["verified"] is True


def test_cli_exports_a_jsonl_record_stream(tmp_path, p1v3_vocabulary, tiny_rl5):
    directory = _write_tiny_checkpoint(tmp_path, "tensor-tree", tiny_rl5)
    records = [_record(combat_observation(), "cli-0", 0),
               _record(shop_observation(), "cli-1", 0)]
    source = tmp_path / "decisions.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    output = tmp_path / "cli-export"
    code = main([
        "--input", str(source), "--output-dir", str(output),
        "--teacher-checkpoint", str(directory),
        "--vocab-path", str(ROOT / RL6_DEFAULT_VOCAB_PATH),
        "--teacher-id", "cli-tiny-rl5", "--page-rows", "2",
    ])
    assert code == 0
    manifest = _read_json(output / MANIFEST_FILENAME)
    assert manifest["teacher_id"] == "cli-tiny-rl5"
    assert manifest["total_rows"] == 2
    assert manifest["rejected_rows"] == 0
    assert (output / RL6_TEACHER_FILENAME).is_file()
