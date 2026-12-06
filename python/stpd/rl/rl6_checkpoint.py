"""Versioned RL6 checkpoints and the atomic weight publication the services read.

One :class:`Rl6Checkpoint` is the complete state needed to continue an RL6 MFast
run: the architecture identity (``mfast_256`` / ``mfast_192``), the wire contract
(``schema_hash_u64`` / ``encoder_sha_u64`` / ``vocab_digest``), a monotone
``policy_version``, training counters, the model and EMA state dicts, the AdamW
state, the Cooling v2.1 state and the last step's metrics.

Two failure rules are enforced here, not by the caller:

* loading fails closed on a mismatched ``schema_hash_u64``, ``encoder_sha_u64``,
  ``vocab_digest`` or ``model_arch`` -- a checkpoint is never silently re-bound
  to another wire contract or architecture;
* the on-disk form is a bounded safetensors tensor tree plus a canonical JSON
  metadata tensor.  No pickle, no executable payload, every tensor finite.

:class:`Rl6WeightPublisher` owns the inference-service handoff.  A publication
writes one version directory with ``tmp`` + ``fsync`` + ``os.replace`` and only
then atomically replaces ``latest.json``, so a service either sees the previous
complete version or the next complete version, never a partial file.  Retention
keeps the newest ``keep_recent`` versions plus every milestone checkpoint and
never removes the version ``latest.json`` points at.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from torch import Tensor

from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.p1.v3 import schema

RL6_CHECKPOINT_SCHEMA = "stpd/rl6-checkpoint-1"
RL6_LATEST_SCHEMA = "stpd/rl6-latest-1"
RL6_VERSION_SCHEMA = "stpd/rl6-version-1"
RL6_MODEL_ARCHES = ("mfast_256", "mfast_192")
ARCH_TO_SIZE = {"mfast_256": 256, "mfast_192": 192}

MAX_CHECKPOINT_BYTES = 2 * 1024 * 1024 * 1024
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_STATE_TENSORS = 100_000
_VERSION_DIR = re.compile(r"^rl6-(\d{8})$")
_VOCAB_DIGEST = re.compile(r"^\S{1,128}$")


class Rl6CheckpointError(ValueError):
    """A checkpoint/publication refused with one stable code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def model_config_for_arch(arch: str) -> Rl6ModelConfig:
    """The one architecture preset a checkpoint/family name may mean."""
    if arch == "mfast_256":
        return Rl6ModelConfig.mfast_256()
    if arch == "mfast_192":
        return Rl6ModelConfig.mfast_192()
    raise Rl6CheckpointError("rl6_unknown_model_arch", repr(arch))


def arch_for_config(config: Rl6ModelConfig) -> str:
    """The checkpoint name of a built config; anything else is not MFast."""
    if config.d_model == 256 and config.n_layers == 6 and config.n_heads == 4 \
            and config.ffn_dim == 1024:
        return "mfast_256"
    if config.d_model == 192 and config.n_layers == 6 and config.n_heads == 3 \
            and config.ffn_dim == 768:
        return "mfast_192"
    raise Rl6CheckpointError("rl6_unsupported_model_shape", config.name)


@dataclass(frozen=True)
class Rl6Contract:
    """Everything a checkpoint must agree with before its weights may be loaded."""

    model_arch: str
    schema_hash_u64: int = schema.SCHEMA_HASH_U64
    encoder_sha_u64: int = schema.ENCODER_SHA_U64
    vocab_digest: str = ""

    def __post_init__(self) -> None:
        if self.model_arch not in RL6_MODEL_ARCHES:
            raise Rl6CheckpointError("rl6_unknown_model_arch", repr(self.model_arch))
        for name in ("schema_hash_u64", "encoder_sha_u64"):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < 1 << 64:
                raise Rl6CheckpointError(f"rl6_invalid_{name}", repr(value))
        if self.vocab_digest and not _VOCAB_DIGEST.match(self.vocab_digest):
            raise Rl6CheckpointError("rl6_invalid_vocab_digest", repr(self.vocab_digest))

    @classmethod
    def for_vocabulary(cls, model_arch: str, vocabulary: Any) -> Rl6Contract:
        digest = getattr(vocabulary, "digest", None)
        if not isinstance(digest, str):
            raise Rl6CheckpointError("rl6_vocabulary_has_no_digest")
        return cls(model_arch=model_arch, vocab_digest=digest)

    def problems_with(self, other: Rl6Contract, *, require_encoder: bool = True
                      ) -> list[str]:
        problems: list[str] = []
        if self.model_arch != other.model_arch:
            problems.append("rl6_checkpoint_model_arch_mismatch")
        if self.schema_hash_u64 != other.schema_hash_u64:
            problems.append("rl6_checkpoint_schema_hash_mismatch")
        if require_encoder and self.encoder_sha_u64 != other.encoder_sha_u64:
            problems.append("rl6_checkpoint_encoder_sha_mismatch")
        if self.vocab_digest and other.vocab_digest != self.vocab_digest:
            problems.append("rl6_checkpoint_vocab_digest_mismatch")
        return problems


@dataclass
class Rl6Checkpoint:
    """The complete, contract-bound state of one RL6 training run."""

    model_arch: str
    schema_hash_u64: int
    encoder_sha_u64: int
    vocab_digest: str
    policy_version: int
    optimizer_step: int
    total_rows: int
    model_state: dict[str, Tensor]
    ema_state: dict[str, Tensor]
    optimizer_state: dict[str, Any]
    cooling_state: dict[str, Any]
    metrics: dict[str, Any]
    created_unix: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        # Construction itself is an admission boundary: a half-built checkpoint
        # must never reach a publisher or a resume path.
        self.validate()

    @property
    def contract(self) -> Rl6Contract:
        return Rl6Contract(
            model_arch=self.model_arch, schema_hash_u64=self.schema_hash_u64,
            encoder_sha_u64=self.encoder_sha_u64, vocab_digest=self.vocab_digest)

    def save(self, path: str | os.PathLike[str], *, fsync: bool = True) -> Path:
        """Write this checkpoint atomically (see :func:`save_checkpoint`)."""
        return save_checkpoint(self, path, fsync=fsync)

    @classmethod
    def load(cls, path: str | os.PathLike[str], *,
             expected: Rl6Contract | None = None) -> Rl6Checkpoint:
        """Read one checkpoint, failing closed on a contract mismatch."""
        return load_checkpoint(path, expected=expected)

    def validate(self) -> None:
        if self.model_arch not in RL6_MODEL_ARCHES:
            raise Rl6CheckpointError("rl6_unknown_model_arch", repr(self.model_arch))
        for name in ("schema_hash_u64", "encoder_sha_u64"):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < 1 << 64:
                raise Rl6CheckpointError(f"rl6_invalid_{name}", repr(value))
        if not isinstance(self.vocab_digest, str) or not _VOCAB_DIGEST.match(
                self.vocab_digest):
            raise Rl6CheckpointError("rl6_invalid_vocab_digest", repr(self.vocab_digest))
        for name in ("policy_version", "optimizer_step", "total_rows"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise Rl6CheckpointError(f"rl6_invalid_{name}", repr(value))
        if not isinstance(self.created_unix, (int, float)) or not (
                self.created_unix == self.created_unix):
            raise Rl6CheckpointError("rl6_invalid_created_unix")
        self._validate_states()
        if not isinstance(self.optimizer_state, dict):
            raise Rl6CheckpointError("rl6_invalid_optimizer_state")
        for name in ("cooling_state", "metrics"):
            value = getattr(self, name)
            if not isinstance(value, dict):
                raise Rl6CheckpointError(f"rl6_invalid_{name}")
            _json_bytes(value, f"rl6_invalid_{name}")

    def _validate_states(self) -> None:
        if not isinstance(self.model_state, dict) or not self.model_state:
            raise Rl6CheckpointError("rl6_missing_model_state")
        if not isinstance(self.ema_state, dict) or not self.ema_state:
            raise Rl6CheckpointError("rl6_missing_ema_state")
        if set(self.model_state) != set(self.ema_state):
            raise Rl6CheckpointError("rl6_model_and_ema_keys_differ")
        for name, tensor in self.model_state.items():
            if not isinstance(name, str) or not name:
                raise Rl6CheckpointError("rl6_invalid_state_key", repr(name))
            if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
                raise Rl6CheckpointError("rl6_invalid_state_tensor", name)
            if not bool(torch.isfinite(tensor).all()):
                raise Rl6CheckpointError("rl6_non_finite_state", name)
            ema = self.ema_state[name]
            if not isinstance(ema, Tensor) or ema.shape != tensor.shape \
                    or ema.dtype != tensor.dtype:
                raise Rl6CheckpointError("rl6_ema_state_mismatch", name)
            if not bool(torch.isfinite(ema).all()):
                raise Rl6CheckpointError("rl6_non_finite_state", f"ema.{name}")
        # The optimizer state is normalized here: tensor leaves stay tensors,
        # scalar leaves must be JSON.  A stray object (e.g. a Parameter) would
        # otherwise only fail at serialization time.
        _flatten_optimizer(self.optimizer_state)


def _json_bytes(value: Any, code: str) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise Rl6CheckpointError(code, str(error)) from None


def _flatten_optimizer(state: dict[str, Any]) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Split one ``Optimizer.state_dict()`` into tensor leaves and JSON scalars.

    PyTorch's state dict already keys ``state`` and every group's ``params`` by
    the optimizer's parameter index, so the split is process-portable as long as
    the model's parameter order is unchanged (the trainer verifies that order).
    """
    tensors: dict[str, Tensor] = {}
    scalars: dict[str, Any] = {"state": {}, "param_groups": []}
    if not state:
        # A weights-only checkpoint (e.g. an inference handoff or a unit test of
        # the contract) may carry no optimizer at all; a resume then refuses it
        # rather than inventing empty Adam state.
        return tensors, scalars
    raw_state = state.get("state")
    if not isinstance(raw_state, dict):
        raise Rl6CheckpointError("rl6_invalid_optimizer_state", "state must be a mapping")
    for key, entry in raw_state.items():
        index = int(key)
        if index < 0:
            raise Rl6CheckpointError("rl6_invalid_optimizer_state", "negative parameter index")
        if not isinstance(entry, dict):
            raise Rl6CheckpointError("rl6_invalid_optimizer_state", "state entry must map")
        bucket: dict[str, Any] = {}
        for name, value in entry.items():
            if not isinstance(name, str):
                raise Rl6CheckpointError("rl6_invalid_optimizer_state", "non-string field")
            if isinstance(value, Tensor):
                if value.layout != torch.strided or not bool(torch.isfinite(value).all()):
                    raise Rl6CheckpointError("rl6_non_finite_optimizer_state",
                                             f"{index}.{name}")
                field_name = f"optimizer/{index}/{name}"
                tensors[field_name] = value.detach().cpu().contiguous()
                bucket[name] = {"tensor": field_name}
            else:
                _json_bytes(value, "rl6_invalid_optimizer_state")
                bucket[name] = {"scalar": value}
        scalars["state"][str(index)] = bucket
    groups = state.get("param_groups")
    if not isinstance(groups, list):
        raise Rl6CheckpointError("rl6_invalid_optimizer_state", "param_groups must be a list")
    if not groups:
        return tensors, scalars
    for group in groups:
        if not isinstance(group, dict):
            raise Rl6CheckpointError("rl6_invalid_optimizer_state", "group must map")
        clean: dict[str, Any] = {}
        for name, value in group.items():
            if isinstance(value, Tensor):
                raise Rl6CheckpointError("rl6_invalid_optimizer_state",
                                         "param group values must be scalars")
            _json_bytes(value, "rl6_invalid_optimizer_state")
            clean[name] = value
        scalars["param_groups"].append(clean)
    return tensors, scalars


def _unflatten_optimizer(scalars: dict[str, Any],
                         tensors: dict[str, Tensor]) -> dict[str, Any]:
    state: dict[int, dict[str, Any]] = {}
    raw_state = scalars.get("state")
    if not isinstance(raw_state, dict):
        raise Rl6CheckpointError("rl6_corrupt_optimizer_state", "state")
    for key, entry in raw_state.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            raise Rl6CheckpointError("rl6_corrupt_optimizer_state", key) from None
        if index < 0 or not isinstance(entry, dict):
            raise Rl6CheckpointError("rl6_corrupt_optimizer_state", key)
        bucket: dict[str, Any] = {}
        for name, value in entry.items():
            if not isinstance(value, dict) or len(value) != 1:
                raise Rl6CheckpointError("rl6_corrupt_optimizer_state", f"{key}.{name}")
            if "tensor" in value:
                tensor_name = value["tensor"]
                if tensor_name not in tensors:
                    raise Rl6CheckpointError("rl6_missing_optimizer_tensor", tensor_name)
                bucket[name] = tensors[tensor_name]
            elif "scalar" in value:
                bucket[name] = value["scalar"]
            else:
                raise Rl6CheckpointError("rl6_corrupt_optimizer_state", f"{key}.{name}")
        state[index] = bucket
    groups = scalars.get("param_groups")
    if not isinstance(groups, list):
        raise Rl6CheckpointError("rl6_corrupt_optimizer_state", "param_groups")
    return {"state": state, "param_groups": groups}


def _meta(checkpoint: Rl6Checkpoint) -> dict[str, Any]:
    _, optimizer_scalars = _flatten_optimizer(checkpoint.optimizer_state)
    return {
        "schema": RL6_CHECKPOINT_SCHEMA,
        "model_arch": checkpoint.model_arch,
        "schema_hash_u64": checkpoint.schema_hash_u64,
        "encoder_sha_u64": checkpoint.encoder_sha_u64,
        "vocab_digest": checkpoint.vocab_digest,
        "policy_version": checkpoint.policy_version,
        "optimizer_step": checkpoint.optimizer_step,
        "total_rows": checkpoint.total_rows,
        "cooling_state": checkpoint.cooling_state,
        "metrics": checkpoint.metrics,
        "created_unix": float(checkpoint.created_unix),
        "optimizer": optimizer_scalars,
    }


def encode_checkpoint(checkpoint: Rl6Checkpoint) -> bytes:
    """The bounded safetensors payload of one checkpoint."""
    if not isinstance(checkpoint, Rl6Checkpoint):
        raise Rl6CheckpointError("rl6_checkpoint_required")
    checkpoint.validate()
    payload: dict[str, Tensor] = {}
    # Clone: two state-dict values may legitimately share storage (e.g. an EMA
    # initialized from the same tensors); safetensors refuses aliased inputs.
    for name, tensor in checkpoint.model_state.items():
        payload[f"model/{name}"] = tensor.detach().cpu().contiguous().clone()
    for name, tensor in checkpoint.ema_state.items():
        payload[f"ema/{name}"] = tensor.detach().cpu().contiguous().clone()
    optimizer_tensors, _ = _flatten_optimizer(checkpoint.optimizer_state)
    payload.update(optimizer_tensors)
    meta = _json_bytes(_meta(checkpoint), "rl6_invalid_metadata")
    if len(meta) > MAX_METADATA_BYTES:
        raise Rl6CheckpointError("rl6_metadata_too_large", str(len(meta)))
    payload["__meta__"] = torch.frombuffer(bytearray(meta), dtype=torch.uint8).clone()
    if len(payload) > MAX_STATE_TENSORS:
        raise Rl6CheckpointError("rl6_too_many_state_tensors", str(len(payload)))
    raw = save_safetensors(payload)
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise Rl6CheckpointError("rl6_checkpoint_too_large", str(len(raw)))
    return raw


def decode_checkpoint(raw: bytes, *, expected: Rl6Contract | None = None) -> Rl6Checkpoint:
    """Decode and contract-check one checkpoint payload (no file access)."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise Rl6CheckpointError("rl6_checkpoint_requires_bytes")
    blob = bytes(raw)
    if not blob:
        raise Rl6CheckpointError("rl6_empty_checkpoint")
    if len(blob) > MAX_CHECKPOINT_BYTES:
        raise Rl6CheckpointError("rl6_checkpoint_too_large", str(len(blob)))
    try:
        tensors = load_safetensors(blob)
    except (ValueError, RuntimeError) as error:
        raise Rl6CheckpointError("rl6_corrupt_checkpoint", str(error)) from None
    meta_tensor = tensors.pop("__meta__", None)
    if meta_tensor is None or meta_tensor.dtype != torch.uint8 \
            or meta_tensor.ndim != 1 or meta_tensor.numel() > MAX_METADATA_BYTES:
        raise Rl6CheckpointError("rl6_corrupt_metadata")
    try:
        meta = json.loads(bytes(meta_tensor.cpu().numpy().tobytes()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Rl6CheckpointError("rl6_corrupt_metadata") from None
    if not isinstance(meta, dict) or meta.get("schema") != RL6_CHECKPOINT_SCHEMA:
        raise Rl6CheckpointError("rl6_unsupported_checkpoint_schema")
    model_state: dict[str, Tensor] = {}
    ema_state: dict[str, Tensor] = {}
    optimizer_tensors: dict[str, Tensor] = {}
    for name, tensor in tensors.items():
        if name.startswith("model/"):
            model_state[name[len("model/"):]] = tensor
        elif name.startswith("ema/"):
            ema_state[name[len("ema/"):]] = tensor
        elif name.startswith("optimizer/"):
            optimizer_tensors[name] = tensor
        else:
            raise Rl6CheckpointError("rl6_unknown_state_field", name)
    optimizer_scalars = meta.get("optimizer")
    if not isinstance(optimizer_scalars, dict):
        raise Rl6CheckpointError("rl6_corrupt_optimizer_state", "missing")
    checkpoint = Rl6Checkpoint(
        model_arch=cast(str, meta.get("model_arch")),
        schema_hash_u64=cast(int, meta.get("schema_hash_u64")),
        encoder_sha_u64=cast(int, meta.get("encoder_sha_u64")),
        vocab_digest=cast(str, meta.get("vocab_digest")),
        policy_version=cast(int, meta.get("policy_version")),
        optimizer_step=cast(int, meta.get("optimizer_step")),
        total_rows=cast(int, meta.get("total_rows")),
        model_state=model_state,
        ema_state=ema_state,
        optimizer_state=_unflatten_optimizer(optimizer_scalars, optimizer_tensors),
        cooling_state=cast(dict[str, Any], meta.get("cooling_state")),
        metrics=cast(dict[str, Any], meta.get("metrics")),
        created_unix=float(meta.get("created_unix") or 0.0),
    )
    if expected is not None:
        problems = expected.problems_with(checkpoint.contract)
        if problems:
            raise Rl6CheckpointError(problems[0], "; ".join(problems))
    return checkpoint


def save_checkpoint(checkpoint: Rl6Checkpoint, path: str | os.PathLike[str], *,
                    fsync: bool = True) -> Path:
    """Write one checkpoint atomically (temporary file, fsync, ``os.replace``)."""
    target = Path(path)
    raw = encode_checkpoint(checkpoint)
    _atomic_write_bytes(target, raw, fsync=fsync)
    return target


def load_checkpoint(path: str | os.PathLike[str], *,
                    expected: Rl6Contract | None = None) -> Rl6Checkpoint:
    """Read one checkpoint with a byte bound, then decode/contract-check it."""
    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError as error:
        raise Rl6CheckpointError("rl6_checkpoint_unreadable", str(error)) from None
    if size > MAX_CHECKPOINT_BYTES:
        raise Rl6CheckpointError("rl6_checkpoint_too_large", str(size))
    try:
        raw = source.read_bytes()
    except OSError as error:
        raise Rl6CheckpointError("rl6_checkpoint_unreadable", str(error)) from None
    return decode_checkpoint(raw, expected=expected)


def checkpoint_sha256(checkpoint: Rl6Checkpoint) -> str:
    """Content digest of the exact published payload (inference verifies it)."""
    return hashlib.sha256(encode_checkpoint(checkpoint)).hexdigest()


def _sha256_file(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_bytes(path: Path, data: bytes, *, fsync: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(temporary, path)
        if fsync:
            _fsync_directory(path.parent)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, value: dict[str, Any], *, fsync: bool) -> bytes:
    raw = _json_bytes(value, "rl6_invalid_publication_metadata")
    _atomic_write_bytes(path, raw, fsync=fsync)
    return raw


class Rl6WeightPublisher:
    """Atomic versioned weight publication with recent + milestone retention.

    Layout (all relative to ``root``)::

        root/versions/rl6-00000007/checkpoint.safetensors
        root/versions/rl6-00000007/version.json
        root/versions/rl6-00000007/MILESTONE          (milestone only)
        root/latest.json
    The version directory is renamed into place only after its file and its
    ``fsync`` are complete; ``latest.json`` is replaced only after that rename.
    A reader therefore observes one complete version at every instant.
    """

    def __init__(self, root: str | os.PathLike[str], *, keep_recent: int = 5,
                 milestone_every: int = 0, fsync: bool = True,
                 expected_contract: Rl6Contract | None = None) -> None:
        if type(keep_recent) is not int or keep_recent < 1:
            raise Rl6CheckpointError("rl6_invalid_keep_recent", repr(keep_recent))
        if type(milestone_every) is not int or milestone_every < 0:
            raise Rl6CheckpointError("rl6_invalid_milestone_every", repr(milestone_every))
        if expected_contract is not None and not isinstance(
                expected_contract, Rl6Contract):
            raise Rl6CheckpointError("rl6_invalid_expected_contract")
        self.root = Path(root)
        self.versions = self.root / "versions"
        self.keep_recent = keep_recent
        self.milestone_every = milestone_every
        self.fsync = bool(fsync)
        # The publisher carries the same frozen contract (model arch + vocabulary
        # digest) as the trainer, so the first scheduled publication cannot
        # silently write weights another role's vocabulary cannot load.
        self.expected_contract = expected_contract

    @property
    def latest_path(self) -> Path:
        return self.root / "latest.json"

    def version_directory(self, version: int) -> Path:
        if type(version) is not int or version < 0:
            raise Rl6CheckpointError("rl6_invalid_policy_version", repr(version))
        return self.versions / f"rl6-{version:08d}"

    def publish(self, checkpoint: Rl6Checkpoint, *, milestone: bool | None = None
                ) -> dict[str, Any]:
        """Publish one complete checkpoint; returns the ``latest.json`` record."""
        if not isinstance(checkpoint, Rl6Checkpoint):
            raise Rl6CheckpointError("rl6_checkpoint_required")
        checkpoint.validate()
        if self.expected_contract is not None:
            problems = self.expected_contract.problems_with(checkpoint.contract)
            if problems:
                raise Rl6CheckpointError(problems[0], "; ".join(problems))
        version = checkpoint.policy_version
        final = self.version_directory(version)
        if final.exists():
            raise Rl6CheckpointError("rl6_version_already_published", str(version))
        decided = (version % self.milestone_every == 0
                   if milestone is None and self.milestone_every > 0
                   else bool(milestone))
        self.versions.mkdir(parents=True, exist_ok=True)
        temporary = self.versions / f".tmp-{uuid.uuid4().hex}"
        temporary.mkdir()
        try:
            raw = encode_checkpoint(checkpoint)
            checkpoint_path = temporary / "checkpoint.safetensors"
            with open(checkpoint_path, "wb") as handle:
                handle.write(raw)
                handle.flush()
                if self.fsync:
                    os.fsync(handle.fileno())
            digest = hashlib.sha256(raw).hexdigest()
            record = {
                "schema": RL6_VERSION_SCHEMA,
                "model_arch": checkpoint.model_arch,
                "schema_hash_u64": checkpoint.schema_hash_u64,
                "encoder_sha_u64": checkpoint.encoder_sha_u64,
                "vocab_digest": checkpoint.vocab_digest,
                "policy_version": version,
                "optimizer_step": checkpoint.optimizer_step,
                "total_rows": checkpoint.total_rows,
                "milestone": decided,
                "sha256": digest,
                "bytes": len(raw),
                "created_unix": float(checkpoint.created_unix),
                "checkpoint": f"versions/{final.name}/checkpoint.safetensors",
                "metrics": checkpoint.metrics,
            }
            _atomic_write_json(temporary / "version.json", record, fsync=self.fsync)
            if decided:
                (temporary / "MILESTONE").write_bytes(b"milestone\n")
                with open(temporary / "MILESTONE", "rb") as handle:
                    if self.fsync:
                        os.fsync(handle.fileno())
            if self.fsync:
                _fsync_directory(temporary)
            if final.exists():
                raise Rl6CheckpointError("rl6_version_already_published", str(version))
            os.replace(temporary, final)
            if self.fsync:
                _fsync_directory(self.versions)
            latest = {
                **record,
                "schema": RL6_LATEST_SCHEMA,
            }
            _atomic_write_json(self.latest_path, latest, fsync=self.fsync)
            self.prune()
            return latest
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def latest(self, *, verify: bool = True) -> dict[str, Any] | None:
        """The atomically published pointer, verified against the file on disk."""
        path = self.latest_path
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_bytes())
        except (OSError, ValueError):
            raise Rl6CheckpointError("rl6_corrupt_latest_pointer") from None
        if not isinstance(record, dict) or record.get("schema") != RL6_LATEST_SCHEMA:
            raise Rl6CheckpointError("rl6_unsupported_latest_schema")
        relative = record.get("checkpoint")
        if not isinstance(relative, str) or relative.startswith("/") or ".." in Path(
                relative).parts:
            raise Rl6CheckpointError("rl6_invalid_latest_pointer")
        target = (self.root / relative).resolve()
        if self.root.resolve() not in target.parents:
            raise Rl6CheckpointError("rl6_latest_pointer_escapes_root")
        if not target.is_file():
            raise Rl6CheckpointError("rl6_latest_checkpoint_missing", relative)
        if not verify:
            return record
        if target.stat().st_size != record.get("bytes"):
            raise Rl6CheckpointError("rl6_latest_size_mismatch")
        if _sha256_file(target) != record.get("sha256"):
            raise Rl6CheckpointError("rl6_latest_digest_mismatch")
        return record

    def load_latest(self, *, expected: Rl6Contract | None = None) -> Rl6Checkpoint | None:
        record = self.latest()
        if record is None:
            return None
        checkpoint = load_checkpoint(self.root / cast(str, record["checkpoint"]))
        contract = expected if expected is not None else self.expected_contract
        if contract is not None:
            problems = contract.problems_with(checkpoint.contract)
            if problems:
                raise Rl6CheckpointError(problems[0], "; ".join(problems))
        return checkpoint

    def published_versions(self) -> list[int]:
        if not self.versions.is_dir():
            return []
        found: list[int] = []
        for entry in self.versions.iterdir():
            match = _VERSION_DIR.match(entry.name)
            if match and entry.is_dir():
                found.append(int(match.group(1)))
        return sorted(found)

    def prune(self) -> list[int]:
        """Delete versions outside the newest window, never milestones or latest.

        Returns the policy versions removed.  The target of ``latest.json`` is
        resolved first and always kept, even if a stale pointer names an old
        version (an operator replaced versions out of order).
        """
        latest = self.latest(verify=False)
        keep_path: Path | None = None
        if latest is not None:
            keep_path = (self.root / latest["checkpoint"]).resolve().parent
        versions = self.published_versions()
        recent = set(sorted(versions, reverse=True)[:self.keep_recent])
        removed: list[int] = []
        for version in versions:
            directory = self.version_directory(version)
            if version in recent:
                continue
            if (directory / "MILESTONE").is_file():
                continue
            if keep_path is not None and directory.resolve() == keep_path:
                continue
            resolved = directory.resolve()
            if resolved.parent != self.versions.resolve():
                raise Rl6CheckpointError("rl6_refused_to_prune_outside_versions")
            shutil.rmtree(resolved)
            removed.append(version)
        return removed


__all__ = [
    "ARCH_TO_SIZE",
    "MAX_CHECKPOINT_BYTES",
    "RL6_CHECKPOINT_SCHEMA",
    "RL6_LATEST_SCHEMA",
    "RL6_MODEL_ARCHES",
    "RL6_VERSION_SCHEMA",
    "Rl6Checkpoint",
    "Rl6CheckpointError",
    "Rl6Contract",
    "Rl6WeightPublisher",
    "arch_for_config",
    "checkpoint_sha256",
    "decode_checkpoint",
    "encode_checkpoint",
    "load_checkpoint",
    "model_config_for_arch",
    "save_checkpoint",
]
