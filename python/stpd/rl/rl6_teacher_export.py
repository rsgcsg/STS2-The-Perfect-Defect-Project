"""RL5 -> RL6 real-teacher distillation shard exporter (Debt #7).

This module turns a stream of *public* P1 decision records into the exact
artifact pair the live RL6 learner already consumes:

* immutable ``*.p1v3page`` shards built by :mod:`stpd.p1.v3.batch`;
* matching ``*.p1v3page.rollout.json`` sidecars (the canonical
  :class:`stpd.rl.rl6_runner.Rl6RolloutSidecar` contract);
* one ``teacher.json`` binding every exported ``(trajectory_id, step)`` to the
  teacher distribution on **that row's exact action catalog**; and
* an atomic ``manifest.json`` audit record.

The teacher is never asked to guess from a catalog position.  A scorer returns
``(action_probs, catalog_digest, action_count, teacher_checkpoint_id)`` and the
exporter independently re-encodes the same observation through the frozen
``P1v3`` vocabulary, recomputes the learner's canonical action-catalog digest
(:func:`action_catalog_digest`) and requires exact agreement on:

* the catalog digest (either the learner digest or the wire catalog SHA-256);
* the action count;
* every probability being finite, non-negative and summing to one.

A row whose teacher does not agree is rejected and counted; it is never
index-shifted or silently repaired.  If a rejected row belongs to a trajectory
that already contributed an accepted row, the export stops: emitting the
remaining prefix would create an inadmissible step gap.

RL5 checkpoint loading reuses the existing ``stpd.p1`` package/checkpoint
loaders, the RL5 :class:`~stpd.p1.rows_encoder.RowsEncoder` and :class:`MStd`.
Scoring always runs the action head in strict FP32 with the frozen packed
execution path.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import numbers
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast, runtime_checkable

import torch

from stpd.p1.data import digest as sha256_hex
from stpd.p1.data import json_bytes
from stpd.p1.execution import MStdExecution
from stpd.p1.export import input_spec, load_model
from stpd.p1.frame_compiler import FrameCompiler
from stpd.p1.input import is_v2_encoding
from stpd.p1.model import ARCHITECTURE, MStd, architecture
from stpd.p1.rows_encoder import RowsEncoder
from stpd.p1.rows_encoder_wire import decode_row
from stpd.p1.spec import EXECUTION_PACKAGE_SCHEMA, PACKAGE_SCHEMA
from stpd.p1.v3 import schema
from stpd.p1.v3.batch import ColumnarWirePage, write_page
from stpd.p1.v3.encode import EncodedP1v3, encode_observation
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_heads import OUTCOME_CLASSES
from stpd.rl.rl6_runner import (
    RL6_SIDECAR_SCHEMA,
    Rl6RolloutRow,
    Rl6RolloutSidecar,
    Rl6RunnerError,
)
from stpd.workers.checkpoint_codec import decode_checkpoint

TEACHER_EXPORT_SCHEMA = "stpd/rl6-teacher-export-1"
TEACHER_SUPERVISION_SCHEMA = "stpd/rl6-teacher-supervision-1"
TEACHER_FILENAME = "teacher.json"
MANIFEST_FILENAME = "manifest.json"
# Convenience aliases for operators importing the names as constants.
TEACHER_FILE = TEACHER_FILENAME
MANIFEST_FILE = MANIFEST_FILENAME
DEFAULT_TARGET_ROWS = 5_000_000
DEFAULT_PAGE_ROWS = 4096
DEFAULT_PAGE_PREFIX = "rl6-teacher"
CATALOG_DIGEST_PREFIX = b"stpd/rl6-action-catalog-1"
CATALOG_DIGEST_COLUMNS = (
    "kind_id",
    "kind_known",
    "mapped",
    "label_ref",
    "kind_ref",
    "operand_count",
    "preview_count",
    "extra_ref",
)
PROBABILITY_TOLERANCE = 1e-5
MAX_REJECTION_DETAILS = 1000
RL6_DEFAULT_VOCAB_PATH = "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
_PAGE_PREFIX = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}")
_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_SELECTOR_KEYS = frozenset({
    "observation",
    "record",
    "trajectory_id",
    "episode_id",
    "trajectory",
    "step",
    "step_index",
    "action",
    "action_index",
    "old_logp",
    "behavior_logp",
    "policy_log_prob",
    "reward",
    "value",
    "terminal",
    "done",
    "combat",
    "in_combat",
    "outcome_class",
    "label",
    "hp_target",
    "hp",
    "outcome_probs",
    "probabilities",
    "boundary_probs",
    "boundary",
    "bootstrap_value",
    "successor_value",
    "natural_problem",
    "problem_slice",
    "problem",
    "is_problem",
    "weight",
    "replay_weight",
    "policy_version",
    "ascension",
})


class TeacherExportError(ValueError):
    """A stable-code refusal from the teacher exporter."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


class TeacherScore(NamedTuple):
    """One row's teacher distribution and the catalog it is bound to."""

    action_probs: tuple[float, ...]
    catalog_digest: str
    action_count: int
    teacher_checkpoint_id: str


@runtime_checkable
class TeacherScorer(Protocol):
    """The exact same-catalog teacher contract every scorer implements."""

    def score(self, observation: Mapping[str, Any]) -> TeacherScore:
        """Return probabilities over the observation's public catalog order."""


@dataclass(frozen=True)
class CatalogBinding:
    """The P1v3 row's exact action catalog identity."""

    action_count: int
    catalog_digest: str
    wire_catalog_digest: str
    choice_ids: tuple[str, ...]
    action_kinds: tuple[str, ...]


@dataclass(frozen=True)
class DecisionRecord:
    """One public decision plus the rollout facts the wire page cannot carry.

    ``observation`` is the frozen public P1 observation.  The remaining fields are
    the same rollout facts :class:`stpd.rl.rl6_runner.Rl6RolloutRow` consumes.
    A trajectory's final row must be terminal, or carry successor boundary
    probabilities / a bootstrap value; the exporter fails closed otherwise.
    """

    observation: Mapping[str, Any]
    trajectory_id: str
    step: int
    action: int
    terminal: bool
    combat: bool
    ascension: int
    outcome_class: int = 0
    reward: float = 0.0
    value: float = 0.0
    hp_target: float = 0.0
    old_logp: float | None = None
    outcome_probs: tuple[float, ...] | None = None
    boundary_probs: tuple[float, ...] | None = None
    bootstrap_value: float | None = None
    natural_problem: str | None = None
    problem: bool = False
    weight: float = 1.0
    policy_version: int = 0


# ---------------------------------------------------------------------------
# public catalog binding (the learner's exact digest, not an index guess)


def action_catalog_digest(actions: Any) -> str:
    """SHA-256 of one P1v3 action table in the learner's canonical form.

    This is byte-for-byte the digest ``Rl6ShardDataset.catalog`` computes, so an
    exported teacher record is directly admissible by ``_teacher_tensor`` without
    a conversion step.
    """
    hasher = hashlib.sha256()
    hasher.update(CATALOG_DIGEST_PREFIX)
    for name in CATALOG_DIGEST_COLUMNS:
        column = getattr(actions, name)
        hasher.update(column.dtype.str.encode("ascii"))
        hasher.update(column.tobytes())
    return hasher.hexdigest()


def catalog_binding(encoded: EncodedP1v3) -> CatalogBinding:
    """Bind the encoded row's catalog and verify the receipt's catalog order."""
    actions = encoded.row.actions
    choices = tuple(encoded.receipt.choice_ids)
    kinds = tuple(encoded.receipt.action_kinds)
    if actions.count != len(choices):
        raise TeacherExportError(
            "p1v3_catalog_length_mismatch",
            f"{actions.count} actions for {len(choices)} choices")
    if len(kinds) != actions.count:
        raise TeacherExportError("p1v3_catalog_receipt_corrupt")
    return CatalogBinding(
        action_count=int(actions.count),
        catalog_digest=action_catalog_digest(actions),
        wire_catalog_digest=bytes(encoded.row.header.catalog_sha256).hex(),
        choice_ids=choices,
        action_kinds=kinds,
    )


def _expected_catalog(observation: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    catalog = observation.get("catalog")
    if not isinstance(catalog, list) or not catalog:
        raise TeacherExportError("observation_catalog_missing")
    choices: list[str] = []
    kinds: list[str] = []
    for index, entry in enumerate(catalog):
        if not isinstance(entry, dict):
            raise TeacherExportError("observation_catalog_invalid", f"catalog[{index}]")
        choice = entry.get("choice_id")
        kind = entry.get("kind")
        if not isinstance(choice, str) or not choice:
            raise TeacherExportError("observation_choice_id_missing", f"catalog[{index}]")
        if not isinstance(kind, str):
            raise TeacherExportError("observation_action_kind_missing", f"catalog[{index}]")
        choices.append(choice)
        kinds.append(kind)
    return tuple(choices), tuple(kinds)


def observe_catalog_binding(observation: Mapping[str, Any], *,
                            vocabulary: Vocabulary) -> CatalogBinding:
    """Encode one public observation and return its exact catalog binding."""
    encoded = encode_observation(observation, vocabulary=vocabulary)
    binding = catalog_binding(encoded)
    choices, kinds = _expected_catalog(observation)
    if binding.choice_ids != choices:
        raise TeacherExportError("p1v3_choice_order_mismatch")
    if binding.action_kinds != kinds:
        raise TeacherExportError("p1v3_action_kind_order_mismatch")
    return binding


# ---------------------------------------------------------------------------
# probability contracts


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TeacherExportError("invalid_teacher_probability", name)
    result = float(value)
    if not math.isfinite(result):
        raise TeacherExportError("non_finite_teacher_probability", name)
    return result


def validate_teacher_probabilities(value: Any, action_count: int, *,
                                   name: str = "teacher probabilities") -> tuple[float, ...]:
    """Strict finite/legal/normalized probability check; never renormalizes."""
    if type(action_count) is not int or action_count < 1:
        raise TeacherExportError("teacher_action_count_invalid", repr(action_count))
    value = _probability_sequence(value)
    if len(value) != action_count:
        raise TeacherExportError(
            "teacher_action_count_mismatch",
            f"{name}: {len(value)} probabilities for {action_count} actions")
    probabilities = tuple(_as_float(item, f"{name}[{index}]")
                          for index, item in enumerate(value))
    if any(item < 0.0 for item in probabilities):
        raise TeacherExportError("negative_teacher_probability", name)
    if any(item > 1.0 + PROBABILITY_TOLERANCE for item in probabilities):
        raise TeacherExportError("teacher_probability_above_one", name)
    total = math.fsum(probabilities)
    if not math.isclose(total, 1.0, abs_tol=PROBABILITY_TOLERANCE):
        raise TeacherExportError(
            "teacher_probabilities_not_normalized",
            f"{name}: mass {total!r}")
    return probabilities


def _validate_temperature(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TeacherExportError("invalid_teacher_temperature", repr(value))
    temperature = float(value)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise TeacherExportError("invalid_teacher_temperature", repr(value))
    return temperature


def _temper(probabilities: Sequence[float], temperature: float) -> tuple[float, ...]:
    """Explicit temperature calibration ``p^(1/T)`` renormalized on the catalog."""
    if temperature == 1.0:
        return tuple(float(value) for value in probabilities)
    powered = [0.0 if value == 0.0 else math.pow(float(value), 1.0 / temperature)
               for value in probabilities]
    mass = math.fsum(powered)
    if not math.isfinite(mass) or mass <= 0.0:
        raise TeacherExportError("teacher_temperature_degenerate")
    scaled = tuple(value / mass for value in powered)
    return validate_teacher_probabilities(scaled, len(scaled), name="tempered teacher")


def _teacher_entropy(probabilities: Sequence[float]) -> float:
    return -math.fsum(value * math.log(value) for value in probabilities if value > 0.0)


# ---------------------------------------------------------------------------
# concrete scorers


def _probability_sequence(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim != 1:
            raise TeacherExportError("teacher_probabilities_not_one_dimensional")
        return value.detach().cpu().tolist()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TeacherExportError("teacher_probabilities_not_a_sequence")
    return value


def _coerce_teacher_score(value: Any) -> TeacherScore:
    if isinstance(value, TeacherScore):
        return value
    if isinstance(value, Mapping):
        try:
            return TeacherScore(
                _probability_sequence(value["action_probs"]),
                value["catalog_digest"],
                value["action_count"],
                value["teacher_checkpoint_id"],
            )
        except KeyError as error:
            raise TeacherExportError("teacher_score_fields_missing", str(error)) from None
        except TypeError as error:
            raise TeacherExportError("teacher_score_invalid", str(error)) from None
    if isinstance(value, (tuple, list)) and len(value) == 4:
        probabilities, identifier, count, teacher = value
        try:
            return TeacherScore(_probability_sequence(probabilities), identifier, count,
                                teacher)
        except TypeError as error:
            raise TeacherExportError("teacher_score_invalid", str(error)) from None
    raise TeacherExportError("teacher_score_invalid", type(value).__name__)


class CallableTeacherScorer:
    """Wrap any callable obeying :class:`TeacherScorer`'s exact contract.

    ``temperature`` applies an explicit ``p^(1/T)`` calibration to the returned
    probabilities.  A multi-teacher ensemble is a callable that averages its
    members' distributions; the wrapper validates and calibrates the result like
    any other scorer.  The wrapped callable must return all four contract fields
    (a :class:`TeacherScore`, a 4-tuple or a mapping); there is no catalog-index
    fallback.
    """

    def __init__(self, function: Callable[[Mapping[str, Any]], Any], *,
                 temperature: float = 1.0,
                 teacher_checkpoint_id: str | None = None) -> None:
        if not callable(function):
            raise TypeError("CallableTeacherScorer requires a callable")
        self._function = function
        self.temperature = _validate_temperature(temperature)
        self._teacher_id = teacher_checkpoint_id
        if teacher_checkpoint_id is not None and (
                not isinstance(teacher_checkpoint_id, str) or not teacher_checkpoint_id):
            raise TeacherExportError("invalid_teacher_checkpoint_id",
                                     repr(teacher_checkpoint_id))

    @property
    def teacher_id(self) -> str:
        return self._teacher_id or ""

    def score(self, observation: Mapping[str, Any]) -> TeacherScore:
        score = _coerce_teacher_score(self._function(observation))
        probabilities = validate_teacher_probabilities(
            score.action_probs, score.action_count)
        if self.temperature != 1.0:
            probabilities = _temper(probabilities, self.temperature)
        teacher_id = score.teacher_checkpoint_id or self._teacher_id or ""
        if not isinstance(teacher_id, str) or not teacher_id:
            raise TeacherExportError("teacher_checkpoint_id_missing")
        return TeacherScore(probabilities, str(score.catalog_digest),
                            int(score.action_count), teacher_id)


# ---------------------------------------------------------------------------
# RL5 checkpoint loading (existing stpd.p1 package / checkpoint codecs)


@dataclass(frozen=True)
class _LoadedTeacher:
    model: MStd
    vocabulary: dict[str, Any]
    checkpoint_id: str
    execution: dict[str, Any]
    fingerprint: str


def _source_sha256(source: Path) -> str:
    hasher = hashlib.sha256()
    paths = (sorted(path for path in source.iterdir() if path.is_file())
             if source.is_dir() else [source])
    for path in paths:
        hasher.update((path.name if source.is_dir() else "").encode("utf-8"))
        hasher.update(b"\0")
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
        hasher.update(b"\0")
    return hasher.hexdigest()


def _read_json_object(path: Path, code: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise TeacherExportError(code, f"{path}: {error}") from None
    if not isinstance(value, dict):
        raise TeacherExportError(code, f"{path}: expected a JSON object")
    return value


def _load_vocabulary_value(value: Any, code: str) -> dict[str, Any]:
    if isinstance(value, dict):
        if not isinstance(value.get("input_spec"), dict) or not is_v2_encoding(
                value["input_spec"]):
            raise TeacherExportError(code, "RL5 teacher vocabulary must be v2")
        return cast(dict[str, Any], value)
    if isinstance(value, (str, os.PathLike)):
        loaded = _read_json_object(Path(value), code)
        if not isinstance(loaded.get("input_spec"), dict) or not is_v2_encoding(
                loaded["input_spec"]):
            raise TeacherExportError(code, "RL5 teacher vocabulary must be v2")
        return loaded
    raise TeacherExportError(code, type(value).__name__)


def _sibling_vocabulary(source: Path) -> dict[str, Any] | None:
    directory = source if source.is_dir() else source.parent
    for name in ("vocabulary.json", "public_vocabulary_v1.json", "model.json"):
        candidate = directory / name
        if not candidate.is_file():
            continue
        value = _read_json_object(candidate, "teacher_vocabulary_invalid")
        nested = value.get("vocabulary")
        if isinstance(nested, dict) and isinstance(nested.get("input_spec"), dict):
            return _load_vocabulary_value(nested, "teacher_vocabulary_invalid")
        if isinstance(value.get("input_spec"), dict):
            return _load_vocabulary_value(value, "teacher_vocabulary_invalid")
    return None


def _metadata_for(source: Path) -> dict[str, Any]:
    directory = source if source.is_dir() else source.parent
    for name in ("model.json", "metadata.json"):
        candidate = directory / name
        if candidate.is_file():
            with contextlib.suppress(TeacherExportError):
                return _read_json_object(candidate, "teacher_metadata_invalid")
    return {}


def _infer_model_options(weights: Mapping[str, Any], metadata: Mapping[str, Any]
                         ) -> tuple[bool, str]:
    config = metadata.get("config") if isinstance(metadata.get("config"), dict) else {}
    identity = metadata.get("identity")
    if isinstance(identity, dict):
        declared_config = identity.get("config")
        if isinstance(declared_config, dict):
            config = {**declared_config, **config}
    value_heads = metadata.get("value_heads", config.get("value_heads"))
    model_size = metadata.get("model_size", config.get("model_size"))
    declared = metadata.get("architecture")
    if isinstance(declared, dict):
        for heads in (False, True):
            for size in ("standard", "large"):
                if declared == architecture(heads, size):
                    value_heads = heads
                    model_size = size
    if type(value_heads) is not bool:
        value_heads = "win_head.weight" in weights or "progress_head.weight" in weights
    if model_size not in {"standard", "large"}:
        text_layers = {int(name.split(".")[2]) for name in weights
                       if name.startswith("text_blocks.layers.")
                       and len(name.split(".")) > 2 and name.split(".")[2].isdigit()}
        scene_layers = {int(name.split(".")[2]) for name in weights
                        if name.startswith("scene.layers.")
                        and len(name.split(".")) > 2 and name.split(".")[2].isdigit()}
        model_size = "large" if (max(text_layers, default=-1) >= 3
                                 or max(scene_layers, default=-1) >= 5) else "standard"
    return value_heads, cast(str, model_size)


def _execution_for(*metadata: Mapping[str, Any]) -> MStdExecution:
    candidates: list[Any] = []
    for item in metadata:
        if not isinstance(item, Mapping):
            continue
        candidates.extend((item.get("execution"), item.get("inference_execution")))
        identity = item.get("identity")
        if isinstance(identity, dict):
            candidates.append(identity.get("execution"))
    for raw in candidates:
        if raw is None:
            continue
        with contextlib.suppress(ValueError, KeyError, TypeError):
            execution = MStdExecution.decode(raw)
            if execution.implementation in {"experimental-packed-v1",
                                            "experimental-joint-nodes-v1"}:
                return execution
    # The rows-v2 teacher path requires packed execution.  A checkpoint that
    # declared the reference implementation still carries the same weights; the
    # packed path is the RL5 learner's own row forward and is recorded in the
    # manifest as the scoring execution.
    return MStdExecution(implementation="experimental-packed-v1", microbatch_size=4,
                         scene_attention_area=1 << 26, text_attention_area=1 << 26,
                         cpu_threads=1)


def _state_weights(value: Mapping[str, Any], selection: str) -> Mapping[str, Any]:
    weights = (value.get("best_model") if selection == "best_model"
               else value.get("model"))
    if weights is None:
        weights = value.get("weights")
    if not isinstance(weights, Mapping):
        raise TeacherExportError("teacher_checkpoint_weights_missing",
                                 f"no {selection!r}/model/weights mapping")
    return weights


def _load_state_into_model(model: MStd, weights: Mapping[str, Any]) -> None:
    reference = model.state_dict()
    missing = set(reference) - set(weights)
    if missing:
        raise TeacherExportError("teacher_checkpoint_parameter_missing",
                                 ", ".join(sorted(missing)[:8]))
    allowed_aux = ("rl4_heads.", "progress_residual.", "next_fact", "value_config")
    unknown = {name for name in weights if name not in reference
               and not name.startswith(allowed_aux)}
    if unknown:
        raise TeacherExportError("teacher_checkpoint_parameter_unknown",
                                 ", ".join(sorted(unknown)[:8]))
    selected: dict[str, torch.Tensor] = {}
    for name, expected in reference.items():
        value = weights[name]
        if (not isinstance(value, torch.Tensor) or value.shape != expected.shape
                or value.dtype != expected.dtype or value.layout != torch.strided
                or not bool(torch.isfinite(value).all())):
            raise TeacherExportError("teacher_checkpoint_tensor_mismatch", name)
        selected[name] = value
    model.load_state_dict(selected, strict=True)


def _validate_declared_identity(metadata: Mapping[str, Any], *,
                                vocabulary: dict[str, Any], model: MStd) -> None:
    identity = metadata.get("identity")
    if not isinstance(identity, dict):
        return
    expected_vocabulary = identity.get("vocabulary_sha256")
    if expected_vocabulary is not None and expected_vocabulary != sha256_hex(
            json_bytes(vocabulary)):
        raise TeacherExportError("teacher_checkpoint_vocabulary_mismatch")
    declared_architecture = identity.get("architecture")
    if declared_architecture is not None and declared_architecture != model.architecture:
        raise TeacherExportError("teacher_checkpoint_architecture_mismatch")
    declared_input = identity.get("input_spec")
    if declared_input is not None and declared_input != input_spec(vocabulary):
        raise TeacherExportError("teacher_checkpoint_input_spec_mismatch")


def _package_model(path: Path, descriptor: Mapping[str, Any],
                   explicit_vocabulary: dict[str, Any] | None) -> _LoadedTeacher:
    package_sha256 = descriptor.get("package_sha256")
    if not isinstance(package_sha256, str):
        raise TeacherExportError("teacher_package_invalid", "package_sha256 missing")
    tensor_tree = path / "model.tensor-tree"
    if not tensor_tree.is_file():
        raise TeacherExportError("teacher_package_invalid", "model.tensor-tree missing")
    model, payload = load_model(tensor_tree, package_sha256)
    vocabulary = _load_vocabulary_value(payload.get("vocabulary"),
                                        "teacher_vocabulary_invalid")
    if explicit_vocabulary is not None and explicit_vocabulary != vocabulary:
        raise TeacherExportError("teacher_vocabulary_overrides_checkpoint")
    execution = _execution_for(payload, descriptor)
    # Legacy packages may declare the reference forward; the rows-v2 teacher
    # path needs the packed forward, which is recorded in the manifest.
    model.execution = execution
    model = model.cpu().eval().requires_grad_(False)
    model.score_head_fp32 = True
    fingerprint = _source_sha256(path)
    return _LoadedTeacher(model, vocabulary, fingerprint, execution.to_dict(),
                          fingerprint)


def _package_payload_model(value: Mapping[str, Any], *,
                           explicit_vocabulary: dict[str, Any] | None,
                           metadata: Mapping[str, Any]) -> tuple[MStd, dict[str, Any],
                                                                 MStdExecution]:
    vocabulary = _load_vocabulary_value(value.get("vocabulary"),
                                        "teacher_vocabulary_invalid")
    if explicit_vocabulary is not None and explicit_vocabulary != vocabulary:
        raise TeacherExportError("teacher_vocabulary_overrides_checkpoint")
    declared_architecture = value.get("architecture")
    if declared_architecture not in (ARCHITECTURE,
                                     {**architecture(True, "large"),
                                      "auxiliary_heads": []}):
        raise TeacherExportError("teacher_package_architecture_unsupported")
    if value.get("input_spec") != input_spec(vocabulary):
        raise TeacherExportError("teacher_package_input_spec_mismatch")
    weights = value.get("weights")
    if not isinstance(weights, Mapping):
        raise TeacherExportError("teacher_package_weights_missing")
    execution = _execution_for(value, metadata)
    model_size = ("large" if declared_architecture.get("text_layers") == 4
                  else "standard")
    model = MStd(vocabulary, execution, model_size=model_size)
    _load_state_into_model(model, weights)
    return model, vocabulary, execution


def _load_rl5_checkpoint(source: str | os.PathLike[str], *,
                         vocabulary: dict[str, Any] | str | os.PathLike[str] | None,
                         selection: str) -> _LoadedTeacher:
    path = Path(source)
    if not path.exists():
        raise TeacherExportError("teacher_checkpoint_missing", str(path))
    if selection not in {"model", "best_model"}:
        raise TeacherExportError("teacher_checkpoint_selection_invalid", repr(selection))
    explicit_vocabulary = (None if vocabulary is None
                           else _load_vocabulary_value(vocabulary,
                                                       "teacher_vocabulary_invalid"))

    if path.is_dir() and (path / "model.tensor-tree").is_file() \
            and (path / "model.json").is_file():
        descriptor = _read_json_object(path / "model.json", "teacher_package_invalid")
        return _package_model(path, descriptor, explicit_vocabulary)

    directory = path if path.is_dir() else None
    if directory is not None:
        candidates = ("checkpoint.tensor-tree", "model.tensor-tree", "checkpoint.pt",
                      "model.pt", "weights.pt", "checkpoint.pth", "weights.pth",
                      "weights.safetensors", "model.safetensors")
        resolved = next((directory / name for name in candidates
                         if (directory / name).is_file()), None)
        if resolved is None:
            raise TeacherExportError("teacher_checkpoint_format_unsupported", str(path))
        path = resolved

    suffix = path.suffix.lower()
    metadata: dict[str, Any] = _metadata_for(path)
    if suffix == ".tensor-tree":
        value = decode_checkpoint(path.read_bytes())
        schema_name = value.get("schema")
        if schema_name in {PACKAGE_SCHEMA, EXECUTION_PACKAGE_SCHEMA}:
            model, loaded_vocabulary, execution = _package_payload_model(
                value, explicit_vocabulary=explicit_vocabulary, metadata=metadata)
            model = model.cpu().eval().requires_grad_(False)
            model.score_head_fp32 = True
            fingerprint = _source_sha256(path)
            return _LoadedTeacher(model, loaded_vocabulary, fingerprint,
                                  execution.to_dict(), fingerprint)
        metadata = {**metadata, **{key: value[key] for key in
                                   ("identity", "architecture", "config")
                                   if key in value}}
        if explicit_vocabulary is not None:
            loaded_vocabulary: dict[str, Any] | None = explicit_vocabulary
        elif value.get("vocabulary") is not None:
            loaded_vocabulary = _load_vocabulary_value(value["vocabulary"],
                                                       "teacher_vocabulary_invalid")
        else:
            loaded_vocabulary = _sibling_vocabulary(path)
        weights = _state_weights(value, selection)
    elif suffix in {".pt", ".pth"}:
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as error:
            raise TeacherExportError("teacher_checkpoint_unreadable", str(error)) from None
        if not isinstance(value, Mapping):
            raise TeacherExportError("teacher_checkpoint_format_unsupported", str(path))
        metadata = {**metadata, **{key: value[key] for key in
                                   ("identity", "architecture", "config")
                                   if key in value}}
        if any(key in value for key in ("model", "weights", "best_model")):
            weights = _state_weights(value, selection)
            if explicit_vocabulary is not None:
                loaded_vocabulary = explicit_vocabulary
            elif value.get("vocabulary") is not None:
                loaded_vocabulary = _load_vocabulary_value(
                    value["vocabulary"], "teacher_vocabulary_invalid")
            else:
                loaded_vocabulary = _sibling_vocabulary(path)
        else:
            weights = value
            loaded_vocabulary = explicit_vocabulary or _sibling_vocabulary(path)
    elif suffix in {".safetensors", ".sft"}:
        from safetensors.torch import load_file

        try:
            weights = load_file(str(path), device="cpu")
        except (OSError, RuntimeError, ValueError) as error:
            raise TeacherExportError("teacher_checkpoint_unreadable", str(error)) from None
        loaded_vocabulary = explicit_vocabulary or _sibling_vocabulary(path)
    else:
        raise TeacherExportError("teacher_checkpoint_format_unsupported", str(path))

    if loaded_vocabulary is None:
        raise TeacherExportError("teacher_checkpoint_vocabulary_missing", str(path))
    value_heads, model_size = _infer_model_options(weights, metadata)
    execution = _execution_for(metadata)
    try:
        model = MStd(loaded_vocabulary, execution, value_heads=value_heads,
                     model_size=model_size)
    except (ValueError, KeyError, TypeError) as error:
        raise TeacherExportError("teacher_checkpoint_architecture_invalid",
                                 str(error)) from None
    _load_state_into_model(model, weights)
    _validate_declared_identity(metadata, vocabulary=loaded_vocabulary, model=model)
    model = model.cpu().eval().requires_grad_(False)
    model.score_head_fp32 = True
    fingerprint = _source_sha256(path)
    return _LoadedTeacher(model, loaded_vocabulary, fingerprint, execution.to_dict(),
                          fingerprint)


class Rl5CheckpointTeacherScorer:
    """Score public observations with one frozen RL5 ``MStd`` checkpoint.

    Loading reuses the existing ``stpd.p1`` package/tensor-tree loaders and the
    RL5 :class:`~stpd.p1.rows_encoder.RowsEncoder`.  The returned distribution is
    the softmax of the action head over the observation's exact catalog order,
    computed in strict FP32 with the frozen packed row forward.
    """

    def __init__(self, checkpoint: str | os.PathLike[str],
                 p1v3_vocabulary: Vocabulary | str | os.PathLike[str] | None = None,
                 *,
                 vocabulary_path: str | os.PathLike[str] | None = None,
                 vocabulary: dict[str, Any] | str | os.PathLike[str] | None = None,
                 teacher_checkpoint_id: str | None = None,
                 selection: str = "model",
                 device: str | torch.device = "cpu",
                 verify_every: int = 0) -> None:
        if vocabulary_path is not None:
            if p1v3_vocabulary is not None:
                raise TypeError("pass p1v3_vocabulary or vocabulary_path, not both")
            p1v3_vocabulary = Vocabulary.loads(Path(vocabulary_path).read_bytes())
        if p1v3_vocabulary is None:
            p1v3_vocabulary = Vocabulary.loads(
                (_repository_root() / RL6_DEFAULT_VOCAB_PATH).read_bytes())
        elif isinstance(p1v3_vocabulary, (str, os.PathLike)):
            p1v3_vocabulary = Vocabulary.loads(Path(p1v3_vocabulary).read_bytes())
        if not isinstance(p1v3_vocabulary, Vocabulary):
            raise TypeError("p1v3_vocabulary must be a stpd.p1.v3 Vocabulary")
        if type(verify_every) is not int or verify_every < 0:
            raise TeacherExportError("invalid_verify_every", repr(verify_every))
        loaded = _load_rl5_checkpoint(checkpoint, vocabulary=vocabulary,
                                      selection=selection)
        self._p1v3_vocabulary = p1v3_vocabulary
        self._model = loaded.model
        self._vocabulary = loaded.vocabulary
        self._compiler = FrameCompiler(self._vocabulary)
        self._encoder = RowsEncoder(self._vocabulary, verify_every=verify_every)
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise TeacherExportError("teacher_cuda_unavailable")
        self._model.to(self._device)
        self._model.score_head_fp32 = True
        self._checkpoint_sha256 = loaded.fingerprint
        self._teacher_id = teacher_checkpoint_id or loaded.checkpoint_id
        if not isinstance(self._teacher_id, str) or not self._teacher_id:
            raise TeacherExportError("teacher_checkpoint_id_missing")
        self.execution = dict(loaded.execution)

    @property
    def teacher_id(self) -> str:
        return self._teacher_id

    @property
    def teacher_checkpoint_id(self) -> str:
        return self._teacher_id

    @property
    def checkpoint_sha256(self) -> str:
        return self._checkpoint_sha256

    def score(self, observation: Mapping[str, Any]) -> TeacherScore:
        choices, _kinds = _expected_catalog(observation)
        encoded = self._encoder.encode_parsed(dict(observation))
        frame = decode_row(encoded.row, validator=self._compiler,
                           expected_sha256=encoded.row_sha256)
        if frame.choices != choices:
            raise TeacherExportError(
                "teacher_catalog_choice_order_mismatch",
                f"{frame.choices!r} != {choices!r}")
        binding = observe_catalog_binding(observation, vocabulary=self._p1v3_vocabulary)
        if binding.action_count != len(frame.choices):
            raise TeacherExportError(
                "teacher_catalog_length_mismatch",
                f"{binding.action_count} != {len(frame.choices)}")
        with torch.inference_mode():
            scores = self._model.forward_batch([frame], check_finite=True)[0]
            if scores.shape != (len(frame.choices),):
                raise TeacherExportError("teacher_score_shape_mismatch",
                                         str(tuple(scores.shape)))
            probabilities = torch.softmax(scores.detach().float(), dim=-1).cpu()
        values = tuple(float(value) for value in probabilities.tolist())
        validated = validate_teacher_probabilities(values, binding.action_count)
        return TeacherScore(validated, binding.catalog_digest, binding.action_count,
                            self._teacher_id)


# ---------------------------------------------------------------------------
# decision-record decoding


def _number(value: Any, name: str, *, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise TeacherExportError("record_field_missing", name)
        return default
    return _as_float(value, name)


def _integer_field(value: Any, name: str, *, default: int | None = None,
                   low: int | None = None) -> int:
    if value is None:
        if default is None:
            raise TeacherExportError("record_field_missing", name)
        value = default
    if type(value) is not int or (low is not None and value < low):
        raise TeacherExportError("record_field_invalid", name)
    return value


def _probability_vector(value: Any, name: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TeacherExportError("record_field_invalid", name)
    if len(value) != OUTCOME_CLASSES:
        raise TeacherExportError("record_outcome_width_mismatch",
                                 f"{name}: {len(value)} != {OUTCOME_CLASSES}")
    row = tuple(_as_float(item, f"{name}[{index}]") for index, item in enumerate(value))
    if any(item < 0.0 for item in row) or not math.isclose(
            math.fsum(row), 1.0, abs_tol=PROBABILITY_TOLERANCE):
        raise TeacherExportError("record_outcome_probabilities_invalid", name)
    return row


def _public_progress(observation: Mapping[str, Any]) -> int:
    run = observation.get("run")
    content = run.get("content") if isinstance(run, dict) else None
    content = content if isinstance(content, dict) else {}
    ascension = content.get("ascension", 0)
    floor = content.get("floor", 0)
    if type(ascension) is not int or not 0 <= ascension <= 10:
        raise TeacherExportError("record_ascension_invalid", repr(ascension))
    if type(floor) is not int or floor < 0:
        raise TeacherExportError("record_floor_invalid", repr(floor))
    return ascension


def _in_combat(observation: Mapping[str, Any]) -> bool:
    scene = observation.get("scene")
    family = scene.get("family") if isinstance(scene, dict) else None
    if family == "combat":
        return True
    combat = observation.get("combat")
    return isinstance(combat, dict) and combat.get("availability") == "available"


def decision_record(value: Any) -> DecisionRecord:
    """Decode one public decision record (nested ``observation`` or flat)."""
    if not isinstance(value, Mapping):
        raise TeacherExportError("decision_record_not_an_object")
    nested = value.get("observation")
    record = value.get("record")
    if isinstance(nested, Mapping):
        observation = nested
        metadata: Mapping[str, Any] = value
    elif isinstance(record, Mapping) and isinstance(record.get("observation"), Mapping):
        observation = cast(Mapping[str, Any], record["observation"])
        metadata = {**value, **record}
    else:
        observation = {key: item for key, item in value.items()
                       if key not in _SELECTOR_KEYS}
        metadata = value
    if not isinstance(observation.get("catalog"), list) or not observation["catalog"]:
        raise TeacherExportError("decision_record_catalog_missing")
    trajectory = metadata.get("trajectory_id", metadata.get("episode_id",
                                                           metadata.get("trajectory")))
    if not isinstance(trajectory, str) or not trajectory:
        raise TeacherExportError("decision_record_trajectory_missing")
    step = _integer_field(metadata.get("step", metadata.get("step_index")), "step", low=0)
    action = _integer_field(metadata.get("action", metadata.get("action_index")),
                            "action", low=0)
    terminal = metadata.get("terminal", metadata.get("done", False))
    problem = metadata.get("problem", metadata.get("is_problem", False))
    if type(terminal) is not bool or type(problem) is not bool:
        raise TeacherExportError("decision_record_boolean_invalid")
    inferred_ascension = _public_progress(observation)
    ascension = _integer_field(metadata.get("ascension"), "ascension",
                               default=inferred_ascension, low=0)
    if ascension > 10:
        raise TeacherExportError("record_ascension_invalid", repr(ascension))
    combat = metadata.get("combat", metadata.get("in_combat"))
    if combat is None:
        combat = _in_combat(observation)
    if type(combat) is not bool:
        raise TeacherExportError("decision_record_boolean_invalid", "combat")
    outcome_class = _integer_field(metadata.get("outcome_class", metadata.get("label")),
                                   "outcome_class", default=0, low=0)
    if outcome_class >= OUTCOME_CLASSES:
        raise TeacherExportError("record_outcome_class_invalid", repr(outcome_class))
    old_logp_value = metadata.get("old_logp", metadata.get("behavior_logp",
                                                          metadata.get("policy_log_prob")))
    old_logp = (None if old_logp_value is None
                else _number(old_logp_value, "old_logp"))
    if old_logp is not None and old_logp > 0.0:
        raise TeacherExportError("record_old_logp_invalid", repr(old_logp))
    natural_problem = metadata.get("natural_problem", metadata.get("problem_slice"))
    if natural_problem is not None and not isinstance(natural_problem, str):
        raise TeacherExportError("record_field_invalid", "natural_problem")
    bootstrap_value = metadata.get("bootstrap_value", metadata.get("successor_value"))
    if bootstrap_value is not None:
        bootstrap_value = _number(bootstrap_value, "bootstrap_value")
    return DecisionRecord(
        observation=observation,
        trajectory_id=trajectory,
        step=step,
        action=action,
        terminal=terminal,
        combat=combat,
        ascension=ascension,
        outcome_class=outcome_class,
        reward=_number(metadata.get("reward"), "reward", default=0.0),
        value=_number(metadata.get("value"), "value", default=0.0),
        hp_target=_number(metadata.get("hp_target", metadata.get("hp")), "hp_target",
                          default=0.0),
        old_logp=old_logp,
        outcome_probs=_probability_vector(
            metadata.get("outcome_probs", metadata.get("probabilities")),
            "outcome_probs"),
        boundary_probs=_probability_vector(
            metadata.get("boundary_probs", metadata.get("boundary")), "boundary_probs"),
        bootstrap_value=bootstrap_value,
        natural_problem=natural_problem,
        problem=problem,
        weight=_number(metadata.get("weight", metadata.get("replay_weight")), "weight",
                       default=1.0),
        policy_version=_integer_field(metadata.get("policy_version"), "policy_version",
                                      default=0, low=0),
    )


def iter_decision_records(source: str | os.PathLike[str] | Any) -> Iterator[Mapping[str, Any]]:
    """Yield decision records from a JSONL/JSON file, a directory or stdin (``-``)."""
    if isinstance(source, Mapping):
        yield source
        return
    if isinstance(source, (str, os.PathLike)):
        if str(source) == "-":
            for line_number, line in enumerate(sys.stdin, start=1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise TeacherExportError("decision_record_json_invalid",
                                             f"line {line_number}: {error}") from None
            return
        path = Path(source)
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and child.suffix in {".json", ".jsonl", ".ndjson"}:
                    yield from iter_decision_records(child)
            return
        if path.suffix.lower() == ".json":
            try:
                value = json.loads(path.read_bytes())
            except (OSError, ValueError, UnicodeDecodeError) as error:
                raise TeacherExportError("decision_record_json_invalid",
                                         f"{path}: {error}") from None
            if isinstance(value, list):
                yield from value
                return
            if isinstance(value, dict) and isinstance(value.get("records"), list):
                yield from value["records"]
                return
            if isinstance(value, dict):
                yield value
                return
            raise TeacherExportError("decision_record_json_invalid",
                                     f"{path}: expected an object or array")
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError as error:
                        raise TeacherExportError(
                            "decision_record_json_invalid",
                            f"{path}:{line_number}: {error}") from None
        except OSError as error:
            raise TeacherExportError("decision_record_unreadable", str(error)) from None
        return
    yield from source


read_decision_records = iter_decision_records

# ---------------------------------------------------------------------------
# exporter


@dataclass
class _PendingPage:
    rows: list[bytes] = field(default_factory=list)
    sidecar_rows: list[Rl6RolloutRow] = field(default_factory=list)
    teacher_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _TrajectoryState:
    last_step: int
    last_terminal: bool
    last_boundary: bool


def _atomic_write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _page_id(prefix: str, index: int) -> str:
    return f"{prefix}-{index:06d}"


def _default_old_logp(action_count: int) -> float:
    return -math.log(float(action_count))


def _teacher_row(row: Rl6RolloutRow, probabilities: Sequence[float],
                 catalog_digest: str, wire_catalog_digest: str) -> dict[str, Any]:
    return {
        "trajectory_id": row.trajectory_id,
        "step": row.step,
        "catalog_len": len(probabilities),
        "action_count": len(probabilities),
        "catalog_digest": catalog_digest,
        "wire_catalog_digest": wire_catalog_digest,
        "probabilities": [float(value) for value in probabilities],
    }


def export_teacher_distillation_shards(
    records: Iterable[Mapping[str, Any]] | Mapping[str, Any]
    | str | os.PathLike[str],
    teacher: TeacherScorer | Callable[[Mapping[str, Any]], Any],
    vocabulary: Vocabulary | str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    target_rows: int = DEFAULT_TARGET_ROWS,
    page_rows: int = DEFAULT_PAGE_ROWS,
    temperature: float = 1.0,
    teacher_id: str | None = None,
    page_prefix: str = DEFAULT_PAGE_PREFIX,
    strict: bool = False,
    fsync: bool = True,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Export public decision records into learner-admissible teacher shards.

    ``teacher`` implements :class:`TeacherScorer` (a plain callable returning the
    same four fields is wrapped in :class:`CallableTeacherScorer`).  ``strict``
    turns the first rejected row into a :class:`TeacherExportError`; otherwise the
    row is omitted, counted in the manifest and its trajectory is poisoned.
    ``target_rows`` of zero means "all records"; otherwise the exporter may accept
    the rest of the last trajectory so the shard never ends mid-episode.
    """
    if isinstance(vocabulary, (str, os.PathLike)):
        vocabulary = Vocabulary.loads(Path(vocabulary).read_bytes())
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a stpd.p1.v3 Vocabulary")
    if type(target_rows) is not int or target_rows < 0:
        raise TeacherExportError("invalid_target_rows", repr(target_rows))
    if type(page_rows) is not int or page_rows < 1:
        raise TeacherExportError("invalid_page_rows", repr(page_rows))
    if not _PAGE_PREFIX.fullmatch(page_prefix):
        raise TeacherExportError("invalid_page_prefix", repr(page_prefix))
    if type(strict) is not bool or type(fsync) is not bool:
        raise TeacherExportError("invalid_boolean_option")
    if teacher_id is not None and (not isinstance(teacher_id, str) or not teacher_id):
        raise TeacherExportError("invalid_teacher_checkpoint_id", repr(teacher_id))
    temperature = _validate_temperature(temperature)
    scorer: TeacherScorer = (teacher if hasattr(teacher, "score")
                             else CallableTeacherScorer(cast(Callable[..., Any], teacher)))
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise TeacherExportError("output_not_empty", str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    teacher_rows_path = staging / ".teacher-rows.jsonl"
    teacher_rows_path.touch()
    page_meta: list[dict[str, Any]] = []
    trajectories: dict[str, _TrajectoryState] = {}
    poisoned: set[str] = set()
    rejections: list[dict[str, Any]] = []
    rejected_rows = 0
    total_rows = 0
    entropy_sum = 0.0
    resolved_teacher_id: str | None = teacher_id
    pending = _PendingPage()
    page_index = 0
    source_iter = iter_decision_records(records)
    closing: set[str] | None = None

    def reject(record_index: int, trajectory: str | None, code: str,
               detail: str = "") -> None:
        nonlocal rejected_rows
        rejected_rows += 1
        if len(rejections) < MAX_REJECTION_DETAILS:
            rejections.append({"record_index": record_index,
                               "trajectory_id": trajectory,
                               "code": code, "detail": detail})
        if strict:
            raise TeacherExportError(code, detail)
        state = trajectories.get(trajectory) if trajectory is not None else None
        if state is not None:
            raise TeacherExportError(
                "rejected_row_breaks_trajectory",
                f"{trajectory}: accepted steps cannot continue after a rejected row")
        if trajectory is not None:
            poisoned.add(trajectory)

    def flush() -> None:
        nonlocal pending, page_index
        if not pending.rows:
            return
        identifier = _page_id(page_prefix, page_index)
        page = ColumnarWirePage.build(pending.rows, page_id=identifier, verify=True)
        page_path = write_page(page, staging / f"{identifier}.p1v3page", fsync=fsync)
        policy_version = max((row.policy_version for row in pending.sidecar_rows),
                             default=0)
        sidecar = Rl6RolloutSidecar(
            page_id=page.page_id, page_sha256=page.page_sha256.hex(),
            vocab_digest=vocabulary.digest, policy_version=policy_version,
            rows=list(pending.sidecar_rows),
            schema_hash_u64=int(schema.SCHEMA_HASH_U64),
            encoder_sha_u64=int(schema.ENCODER_SHA_U64))
        try:
            sidecar.validate()
        except Rl6RunnerError as error:
            raise TeacherExportError("exported_sidecar_invalid", str(error)) from None
        sidecar_path = page_path.with_name(page_path.name + ".rollout.json")
        _atomic_write(sidecar_path, json_bytes(sidecar.to_json()))
        with teacher_rows_path.open("a", encoding="utf-8") as handle:
            for teacher_row in pending.teacher_rows:
                handle.write(json.dumps(teacher_row, sort_keys=True,
                                        separators=(",", ":"), allow_nan=False))
                handle.write("\n")
        page_meta.append({
            "page": page_path.name,
            "sidecar": sidecar_path.name,
            "page_id": page.page_id,
            "page_sha256": page.page_sha256.hex(),
            "rows": page.row_count,
            "bytes": page.bytes_total,
            "sidecar_schema": RL6_SIDECAR_SCHEMA,
        })
        pending = _PendingPage()
        page_index += 1
        if progress is not None:
            progress({"pages": len(page_meta), "rows": total_rows,
                      "rejected_rows": rejected_rows})

    try:
        for record_index, raw in enumerate(source_iter):
            record = decision_record(raw)
            trajectory = record.trajectory_id
            if closing is not None and trajectory not in closing:
                break
            state = trajectories.get(trajectory)
            if trajectory in poisoned:
                reject(record_index, trajectory, "trajectory_after_rejection")
                continue
            if state is not None:
                if state.last_terminal:
                    raise TeacherExportError("trajectory_after_terminal",
                                             f"{trajectory}:{record.step}")
                if record.step != state.last_step + 1:
                    raise TeacherExportError(
                        "trajectory_step_not_contiguous",
                        f"{trajectory}:{state.last_step}->{record.step}")
            try:
                encoded = encode_observation(record.observation, vocabulary=vocabulary)
                binding = catalog_binding(encoded)
                choices, kinds = _expected_catalog(record.observation)
                if binding.choice_ids != choices:
                    raise TeacherExportError("p1v3_choice_order_mismatch")
                if binding.action_kinds != kinds:
                    raise TeacherExportError("p1v3_action_kind_order_mismatch")
                if record.action >= binding.action_count:
                    raise TeacherExportError("record_action_outside_catalog",
                                             f"{record.action} >= {binding.action_count}")
            except TeacherExportError as error:
                reject(record_index, trajectory, error.code, str(error))
                continue
            except (ValueError, KeyError, TypeError) as error:
                reject(record_index, trajectory, "observation_encode_failed", str(error))
                continue
            try:
                score = _coerce_teacher_score(scorer.score(record.observation))
            except TeacherExportError as error:
                reject(record_index, trajectory, error.code, str(error))
                continue
            except (ValueError, KeyError, TypeError, RuntimeError) as error:
                reject(record_index, trajectory, "teacher_score_failed", str(error))
                continue
            try:
                if not isinstance(score.catalog_digest, str) or not _HEX_DIGEST.fullmatch(
                        score.catalog_digest):
                    raise TeacherExportError("teacher_catalog_digest_invalid",
                                             repr(score.catalog_digest))
                if score.catalog_digest.lower() not in {
                        binding.catalog_digest, binding.wire_catalog_digest}:
                    raise TeacherExportError(
                        "teacher_catalog_digest_mismatch",
                        f"{score.catalog_digest} != {binding.catalog_digest}")
                if type(score.action_count) is not int or \
                        score.action_count != binding.action_count:
                    raise TeacherExportError(
                        "teacher_action_count_mismatch",
                        f"{score.action_count!r} != {binding.action_count}")
                probabilities = validate_teacher_probabilities(
                    score.action_probs, binding.action_count)
                if not isinstance(score.teacher_checkpoint_id, str) \
                        or not score.teacher_checkpoint_id:
                    raise TeacherExportError("teacher_checkpoint_id_missing")
                if resolved_teacher_id is None:
                    resolved_teacher_id = score.teacher_checkpoint_id
                elif resolved_teacher_id != score.teacher_checkpoint_id:
                    raise TeacherExportError(
                        "teacher_checkpoint_id_mismatch",
                        f"{score.teacher_checkpoint_id} != {resolved_teacher_id}")
                if temperature != 1.0:
                    probabilities = _temper(probabilities, temperature)
            except TeacherExportError as error:
                reject(record_index, trajectory, error.code, str(error))
                continue
            old_logp = (record.old_logp if record.old_logp is not None
                        else _default_old_logp(binding.action_count))
            try:
                sidecar_row = Rl6RolloutRow(
                    trajectory_id=trajectory,
                    step=record.step,
                    action=record.action,
                    old_logp=old_logp,
                    reward=record.reward,
                    value=record.value,
                    terminal=record.terminal,
                    combat=record.combat,
                    outcome_class=record.outcome_class,
                    hp_target=record.hp_target,
                    outcome_probs=record.outcome_probs,
                    boundary_probs=record.boundary_probs,
                    natural_problem=record.natural_problem,
                    problem=record.problem,
                    weight=record.weight,
                    policy_version=record.policy_version,
                    ascension=record.ascension,
                    bootstrap_value=record.bootstrap_value,
                )
                sidecar_row.validate()
            except Rl6RunnerError as error:
                raise TeacherExportError("rollout_row_invalid", str(error)) from None
            if not sidecar_row.terminal and sidecar_row.outcome_probs is None:
                raise TeacherExportError(
                    "nonterminal_row_requires_outcome_probs",
                    f"{trajectory}:{record.step}")
            if sidecar_row.terminal and sidecar_row.boundary_probs is not None:
                raise TeacherExportError("terminal_row_has_a_boundary",
                                         f"{trajectory}:{record.step}")
            pending.rows.append(encoded.wire)
            pending.sidecar_rows.append(sidecar_row)
            teacher_row = _teacher_row(sidecar_row, probabilities,
                                       binding.catalog_digest,
                                       binding.wire_catalog_digest)
            pending.teacher_rows.append(teacher_row)
            entropy_sum += _teacher_entropy(probabilities)
            total_rows += 1
            if state is None:
                trajectories[trajectory] = _TrajectoryState(
                    last_step=record.step, last_terminal=record.terminal,
                    last_boundary=(record.boundary_probs is not None
                                   or record.bootstrap_value is not None))
            else:
                state.last_step = record.step
                state.last_terminal = record.terminal
                state.last_boundary = (record.boundary_probs is not None
                                       or record.bootstrap_value is not None)
            if len(pending.rows) >= page_rows:
                flush()
            if target_rows and total_rows >= target_rows and closing is None:
                closing = set(trajectories)
            if closing is not None and all(
                    state.last_terminal or state.last_boundary
                    for name, state in trajectories.items() if name in closing):
                break
        if total_rows == 0 and rejected_rows == 0:
            raise TeacherExportError("no_decision_records")
        for trajectory, state in trajectories.items():
            if state.last_terminal or state.last_boundary:
                continue
            raise TeacherExportError(
                "trajectory_tail_requires_boundary",
                f"{trajectory}:{state.last_step} is neither terminal nor carries "
                "successor boundary probabilities/bootstrap_value")
        flush()
        teacher_json = staging / TEACHER_FILENAME
        with teacher_json.open("wb") as handle:
            header = {
                "schema": TEACHER_SUPERVISION_SCHEMA,
                "teacher_id": resolved_teacher_id or "",
                "vocab_digest": vocabulary.digest,
                "temperature": temperature,
            }
            prefix = json.dumps(header, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":"), allow_nan=False)
            handle.write(prefix[:-1].encode("utf-8"))
            handle.write(b',"rows":[')
            first = True
            with teacher_rows_path.open("r", encoding="utf-8") as rows_handle:
                for line in rows_handle:
                    if not line.strip():
                        continue
                    if not first:
                        handle.write(b",")
                    handle.write(line.strip().encode("utf-8"))
                    first = False
            handle.write(b"]}\n")
            handle.flush()
            os.fsync(handle.fileno())
        teacher_rows_path.unlink(missing_ok=True)
        mean_entropy = entropy_sum / total_rows if total_rows else 0.0
        manifest: dict[str, Any] = {
            "schema": TEACHER_EXPORT_SCHEMA,
            "teacher_id": resolved_teacher_id or "",
            "teacher_checkpoint_sha256": getattr(scorer, "checkpoint_sha256", None),
            "teacher_execution": getattr(scorer, "execution", None),
            "vocab_digest": vocabulary.digest,
            "schema_hash_u64": int(schema.SCHEMA_HASH_U64),
            "encoder_sha_u64": int(schema.ENCODER_SHA_U64),
            "total_rows": total_rows,
            "pages": page_meta,
            "pages_by_file": {entry["page"]: entry for entry in page_meta},
            "page_count": len(page_meta),
            "page_files": [entry["page"] for entry in page_meta],
            "temperature": temperature,
            "mean_teacher_entropy": mean_entropy,
            "rejected_rows": rejected_rows,
            "rejections": rejections,
            "rejection_details_truncated": rejected_rows > len(rejections),
            "teacher_file": TEACHER_FILENAME,
            "teacher_file_sha256": sha256_hex(teacher_json.read_bytes()),
            "target_rows": target_rows,
            "page_rows": page_rows,
            "catalog_digest_scheme": CATALOG_DIGEST_PREFIX.decode("ascii"),
            "sidecar_schema": RL6_SIDECAR_SCHEMA,
        }
        _atomic_write(staging / MANIFEST_FILENAME, json_bytes(manifest))
        if output.exists():
            output.rmdir()
        os.replace(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# CLI


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stpd.rl.rl6_teacher_export",
        description="Export real-teacher distillation shards for the RL6 learner.")
    parser.add_argument("--input", required=True,
                        help="JSONL/JSON decision records, a directory, or '-' for stdin")
    parser.add_argument("--output-dir", required=True,
                        help="new (or empty) directory for immutable pages + manifest")
    parser.add_argument("--teacher-checkpoint", required=True,
                        help="frozen RL5 checkpoint directory/file (package, tensor-tree, "
                             ".pt or .safetensors)")
    parser.add_argument("--vocab-path",
                        default=str(_repository_root() / RL6_DEFAULT_VOCAB_PATH),
                        help="frozen P1v3 vocabulary JSON (components/direct-host/fixtures)")
    parser.add_argument("--teacher-vocabulary", default=None,
                        help="explicit RL5 v2 vocabulary JSON when the checkpoint omits it")
    parser.add_argument("--teacher-id", default=None,
                        help="stable teacher checkpoint id (default: checkpoint content hash)")
    parser.add_argument("--teacher-selection", choices=("model", "best_model"),
                        default="model")
    parser.add_argument("--target-rows", type=int, default=DEFAULT_TARGET_ROWS)
    parser.add_argument("--page-rows", type=int, default=DEFAULT_PAGE_ROWS)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--page-prefix", default=DEFAULT_PAGE_PREFIX)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--strict", action="store_true",
                        help="raise on the first rejected row instead of counting it")
    parser.add_argument("--output", default=None,
                        help="optional path for the JSON export summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        vocabulary = Vocabulary.loads(Path(args.vocab_path).read_bytes())
        scorer = Rl5CheckpointTeacherScorer(
            args.teacher_checkpoint, p1v3_vocabulary=vocabulary,
            vocabulary=args.teacher_vocabulary, teacher_checkpoint_id=args.teacher_id,
            selection=args.teacher_selection, device=args.device)
        manifest = export_teacher_distillation_shards(
            iter_decision_records(args.input), teacher=scorer, vocabulary=vocabulary,
            output_dir=args.output_dir, target_rows=args.target_rows,
            page_rows=args.page_rows, temperature=args.temperature,
            teacher_id=args.teacher_id, page_prefix=args.page_prefix, strict=args.strict)
    except (TeacherExportError, ValueError, OSError) as error:
        code = getattr(error, "code", type(error).__name__)
        print(json.dumps({"schema": TEACHER_EXPORT_SCHEMA, "failed": code,
                          "detail": str(error)}))
        return 2
    if args.output:
        Path(args.output).write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode())
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())


__all__ = [
    "CATALOG_DIGEST_PREFIX",
    "DEFAULT_PAGE_ROWS",
    "DEFAULT_TARGET_ROWS",
    "MANIFEST_FILE",
    "MANIFEST_FILENAME",
    "TEACHER_EXPORT_SCHEMA",
    "TEACHER_FILE",
    "TEACHER_FILENAME",
    "TEACHER_SUPERVISION_SCHEMA",
    "CallableTeacherScorer",
    "CatalogBinding",
    "DecisionRecord",
    "Rl5CheckpointTeacherScorer",
    "TeacherExportError",
    "TeacherScore",
    "TeacherScorer",
    "action_catalog_digest",
    "build_parser",
    "catalog_binding",
    "decision_record",
    "export_teacher_distillation_shards",
    "iter_decision_records",
    "main",
    "observe_catalog_binding",
    "read_decision_records",
    "validate_teacher_probabilities",
]
