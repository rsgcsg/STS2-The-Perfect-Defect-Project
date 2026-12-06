"""Live RL6 batched inference runtime for the ``DHR1`` binary data plane.

One :class:`Rl6InferenceRuntime` owns a frozen ``MFast-256`` / ``MFast-192``
model, the exact P1v3 vocabulary contract and a bounded queue.  Incoming
``DHR1`` request frames are validated on the host **before** any device
transfer, decoded with the frozen vocabulary, packed into Track 2's dense
``Rl6GpuBatch`` and scored by :class:`~stpd.p1.rl6_forward.CudaGraphBucketRunner`
(static-shape CUDA graphs on CUDA, eager everywhere else).

The runtime is deliberately independent of the RL5 JSON aggregator: a C#
``DirectHost`` worker can send a P1v3 row over a Unix socket and receive a
``DHR1`` action receipt without a JSON parse or re-encode.  Every delivered row
is also written to an immutable ``ColumnarWirePage`` shard plus an atomically
renamed rollout sidecar, so the learner consumes the exact public bytes that
produced the action.

``DHR1`` carries only ``snapshot_id`` and ``control_token``; it has no game id.
The default sidecar ``episode_id`` therefore labels the control lease
(``control-<token>``) and ``step_index`` is the per-lease request ordinal.  A
direct caller that does know the game can pass explicit values to
:meth:`submit` / :meth:`process`.

Fail-closed rules:

* bad magic/version/length/schema/encoder/vocabulary headers never reach the
  model; the request resolves ``NotStarted`` with a typed detail;
* the device forward always runs ``validate=False`` (the host-admission checks
  already ran in ``wire_rows_to_gpu_batch``), so a captured graph performs no
  GPU->host synchronisation;
* a page/sidecar write failure refuses the whole batch rather than reporting a
  delivered action whose training row was silently lost.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import queue
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import (
    BridgeError,
    ColumnarWirePage,
    wire_rows_to_gpu_batch,
    write_page,
)
from stpd.p1.v3.transport import (
    MAX_FRAME_BYTES,
    Dhr1Receipt,
    Dhr1Request,
    DirectReceiptStatus,
)
from stpd.p1.v3.vocab import Vocabulary

from .rl6_forward import BucketSpec, CudaGraphBucketRunner
from .rl6_model import Rl6GpuBatch, Rl6MFast, Rl6ModelConfig
from .rl6_sidecar import RL6_SIDECAR_SCHEMA

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VOCABULARY_PATH = (
    REPO_ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json")
# Backwards-compatible public name; the canonical value lives in one module.
ROLLOUT_SCHEMA = RL6_SIDECAR_SCHEMA
LOGPROB_TOLERANCE = 1e-4
DEFAULT_MAX_BATCH_ROWS = 256
DEFAULT_MAX_WAIT_MS = 2.0
DEFAULT_REQUEST_TIMEOUT_S = 60.0
_PROBE_ROWS = 4
_ERROR_DETAIL_CHARS = 4096


class Rl6InferenceError(ValueError):
    """Typed live-inference refusal; ``fatal`` maps to ``EnvCrash`` receipts."""

    def __init__(self, code: str, detail: str = "", *, fatal: bool = False) -> None:
        self.code = code
        self.detail = detail
        self.fatal = bool(fatal)
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class Rl6Decision:
    """One scored row, including the immutable shard that carries it."""

    action_index: int
    behavior_logp: float
    value_logits: tuple[float | None, ...]
    hp: float
    policy_version: int
    snapshot_id: int
    control_token: int
    episode_id: str
    step_index: int
    receipt_id: int
    row_index: int
    catalog_len: int
    page_id: str | None = None
    page_path: str | None = None
    sidecar_path: str | None = None


@dataclass
class _PendingRow:
    frame: bytes
    snapshot_id: int
    control_token: int
    episode_id: str
    step_index: int
    terminal: bool
    reward: float
    outcome_class: int | None
    future: Future[Rl6Decision]


@dataclass(frozen=True)
class _PageEmission:
    page_id: str
    page_path: Path
    sidecar_path: Path


def _model_config(model: Rl6ModelConfig | str | None) -> Rl6ModelConfig:
    if model is None:
        return Rl6ModelConfig.mfast_256()
    if isinstance(model, Rl6ModelConfig):
        return model
    if isinstance(model, str):
        lowered = model.lower()
        if lowered in {"mfast-256", "mfast256"}:
            return Rl6ModelConfig.mfast_256()
        if lowered in {"mfast-192", "mfast192"}:
            return Rl6ModelConfig.mfast_192()
    raise ValueError("rl6_model_must_be_MFast-256_or_MFast-192")


def _normalise_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        raise TypeError("rl6_state_dict_must_be_a_mapping")
    selected: Mapping[str, Any] = state
    for key in ("state_dict", "model_state_dict", "model"):
        nested = selected.get(key)
        if isinstance(nested, Mapping):
            selected = nested
            break
    normalised: dict[str, Any] = {}
    for key, value in selected.items():
        if not isinstance(key, str):
            raise TypeError("rl6_state_dict_keys_must_be_strings")
        name = key[len("module."):] if key.startswith("module.") else key
        normalised[name] = value
    return normalised


def _move_model(model: Rl6MFast, device: torch.device) -> Rl6MFast:
    if device.type == "cuda":
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            model.to(device)
        stream.synchronize()
    else:
        model.to(device)
    return model.eval().requires_grad_(False)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write JSON through a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class Rl6InferenceRuntime:
    """Batched live scorer plus immutable ``ColumnarWirePage`` shard emitter."""

    def __init__(self, model: Rl6ModelConfig | str | None = None, *,
                 device: str | None = None,
                 vocabulary: Vocabulary | None = None,
                 vocabulary_path: str | os.PathLike[str] | None = None,
                 state_dict: Mapping[str, Any] | None = None,
                 policy_version: int = 1,
                 encoder_sha_u64: int | None = None,
                 max_batch_rows: int = DEFAULT_MAX_BATCH_ROWS,
                 max_wait_ms: float = DEFAULT_MAX_WAIT_MS,
                 queue_capacity: int | None = None,
                 buckets: BucketSpec | None = None,
                 use_cuda_graph: bool = True,
                 shard_dir: str | os.PathLike[str] | None = None,
                 page_prefix: str = "rl6",
                 action_selection: str = "sample",
                 temperature: float = 1.0,
                 seed: int = 0,
                 request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 start: bool = True) -> None:
        self.config = _model_config(model)
        if not self.config.strict_fp32_scores:
            raise ValueError("rl6_strict_fp32_action_scores_required")
        if type(max_batch_rows) is not int or not 1 <= max_batch_rows <= 4096:
            raise ValueError("rl6_max_batch_rows_must_be_1_to_4096")
        if isinstance(max_wait_ms, bool) or not isinstance(max_wait_ms, (int, float)) \
                or not math.isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("rl6_max_wait_ms_must_be_non_negative")
        if queue_capacity is None:
            queue_capacity = max(1, max_batch_rows * 8)
        if type(queue_capacity) is not int or queue_capacity <= 0:
            raise ValueError("rl6_queue_capacity_must_be_positive")
        if type(request_timeout_s) not in (int, float) or request_timeout_s <= 0:
            raise ValueError("rl6_request_timeout_must_be_positive")
        if type(max_frame_bytes) is not int or max_frame_bytes <= 0:
            raise ValueError("rl6_max_frame_bytes_must_be_positive")
        if action_selection not in {"sample", "greedy"}:
            raise ValueError("rl6_action_selection_must_be_sample_or_greedy")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) \
                or temperature <= 0:
            raise ValueError("rl6_temperature_must_be_positive")
        if type(policy_version) is not int or policy_version < 0:
            raise ValueError("rl6_policy_version_must_be_non_negative")
        if type(seed) is not int:
            raise ValueError("rl6_seed_must_be_an_integer")
        if not isinstance(page_prefix, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,29}", page_prefix):
            raise ValueError("rl6_page_prefix_must_be_1_to_30_safe_characters")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.buckets = buckets or BucketSpec.common()
        if not isinstance(self.buckets, BucketSpec):
            raise ValueError("rl6_buckets_must_be_a_BucketSpec")
        self.max_batch_rows = max_batch_rows
        self.max_wait_s = float(max_wait_ms) / 1000.0
        self.queue_capacity = queue_capacity
        self.request_timeout_s = float(request_timeout_s)
        self.max_frame_bytes = max_frame_bytes
        self.action_selection = action_selection
        self.temperature = float(temperature)
        self.seed = seed
        self.policy_version = int(policy_version)
        self._use_cuda_graph = bool(use_cuda_graph)

        if vocabulary is not None and vocabulary_path is not None:
            raise ValueError("rl6_vocabulary_or_vocabulary_path_not_both")
        if vocabulary is None:
            path = (Path(vocabulary_path) if vocabulary_path is not None
                    else DEFAULT_VOCABULARY_PATH)
            try:
                vocabulary = Vocabulary.loads(path.read_bytes())
            except (OSError, ValueError) as error:
                raise ValueError(f"rl6_vocabulary_load_failed:{type(error).__name__}") \
                    from error
        if not isinstance(vocabulary, Vocabulary):
            raise TypeError("rl6_vocabulary_must_be_a_Vocabulary")
        if vocabulary.version_token == 0:
            raise ValueError("rl6_vocabulary_version_token_is_zero")
        self.vocabulary = vocabulary
        self.encoder_sha_u64 = (schema.ENCODER_SHA_U64 if encoder_sha_u64 is None
                                else int(encoder_sha_u64))
        if self.encoder_sha_u64 == 0:
            raise ValueError("rl6_encoder_sha_must_be_non_zero")

        self.model = Rl6MFast(self.config)
        if state_dict is not None:
            self.model.load_state_dict(_normalise_state_dict(state_dict), strict=True)
        _move_model(self.model, self.device)
        self.runner = self._new_runner(self.model)

        self.shard_dir = None if shard_dir is None else Path(shard_dir)
        self.page_prefix = page_prefix
        self._run_id = os.urandom(4).hex()
        self._shard_sequence = 0
        self._emit_lock = threading.Lock()
        self._model_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._receipt_lock = threading.Lock()
        self._step_lock = threading.Lock()
        self._episode_steps: dict[int, int] = {}
        self._closed_lock = threading.Lock()
        self._receipt_sequence = 0
        self._probe: Rl6GpuBatch | None = None
        self._stopping = threading.Event()
        self._closed = False
        self._queue: queue.Queue[_PendingRow] = queue.Queue(maxsize=queue_capacity)
        self._stats: dict[str, Any] = {
            "requests": 0,
            "rows": 0,
            "rows_forwarded": 0,
            "rows_refused": 0,
            "batches": 0,
            "decode_ms": 0.0,
            "forward_ms": 0.0,
            "pages_flushed": 0,
            "wire_bytes": 0,
            "queue_wait_ms": 0.0,
            "max_queue_depth": 0,
            "reloads": 0,
            "last_reload_parity": None,
            "refused": {},
        }
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._batch_loop, daemon=True,
                                            name="rl6-inference-batch")
            self._thread.start()

    # -- model lifecycle -------------------------------------------------
    def _new_runner(self, model: Rl6MFast) -> CudaGraphBucketRunner:
        return CudaGraphBucketRunner(
            model, self.buckets, device=self.device,
            enabled=self._use_cuda_graph and self.device.type == "cuda")

    @property
    def strict_fp32_scores(self) -> bool:
        return bool(self.config.strict_fp32_scores)

    def _bucket_parity(self, model: Rl6MFast, runner: CudaGraphBucketRunner,
                       probe: Rl6GpuBatch) -> dict[str, Any]:
        batch = probe.to(self.device)
        with torch.no_grad():
            eager = model(batch, validate=False)
            bucketed = runner.run(batch, validate=False, clone=True)
        valid = batch.action_valid
        logp_eager = F.log_softmax(eager.scores.float(), dim=-1)
        logp_bucketed = F.log_softmax(bucketed.scores.float(), dim=-1)
        if not bool(torch.isfinite(logp_eager[valid]).all()) or not bool(
                torch.isfinite(logp_bucketed[valid]).all()):
            raise Rl6InferenceError("reload_parity", "non-finite probe logp", fatal=True)
        delta = (logp_eager - logp_bucketed).abs().masked_fill(~valid, 0.0)
        maximum = float(delta.max()) if bool(valid.any()) else 0.0
        greedy_eager = eager.scores.masked_fill(~valid, -torch.inf).argmax(-1)
        greedy_bucketed = bucketed.scores.masked_fill(~valid, -torch.inf).argmax(-1)
        agreement = float((greedy_eager == greedy_bucketed).float().mean())
        if maximum > LOGPROB_TOLERANCE or agreement < 1.0:
            raise Rl6InferenceError(
                "reload_parity",
                f"eager/bucketed max|dlogp|={maximum:.3e} agreement={agreement:.4f}",
                fatal=True)
        return {"max_abs_logp_delta": maximum, "greedy_agreement": agreement,
                "rows": int(valid.shape[0]), "valid_actions": int(valid.sum()),
                "graph_captures": runner.captures, "graph_replays": runner.replays,
                "capture_failures": runner.capture_failures}

    def reload_weights(self, state_dict: Mapping[str, Any],
                       policy_version: int) -> dict[str, Any]:
        """Atomically install new weights and refresh per-version graph bindings.

        The replacement module is built and moved on the side, then an
        eager/bucketed probe (same new weights) must agree within
        ``max|dlogp| <= 1e-4`` before the swap.  A failed gate leaves the old
        model serving; nothing is partially bound.
        """
        if type(policy_version) is not int or policy_version <= self.policy_version:
            raise Rl6InferenceError(
                "reload_policy_version",
                "policy_version must increase on a weight reload")
        replacement = Rl6MFast(self.config)
        replacement.load_state_dict(_normalise_state_dict(state_dict), strict=True)
        _move_model(replacement, self.device)
        runner = self._new_runner(replacement)
        parity: dict[str, Any] | None = None
        probe = self._probe
        if probe is not None:
            parity = self._bucket_parity(replacement, runner, probe)
        with self._model_lock:
            self.model = replacement
            self.runner = runner
            self.policy_version = policy_version
        with self._stats_lock:
            self._stats["reloads"] += 1
            self._stats["last_reload_parity"] = parity
        return {"policy_version": policy_version,
                "parity": parity,
                "graph_captures": runner.captures}

    # -- published checkpoint hot reload --------------------------------
    def _checkpoint_contract(self) -> Any:
        """The exact contract a published RL6 checkpoint must satisfy."""
        from stpd.rl.rl6_checkpoint import Rl6Contract, arch_for_config

        return Rl6Contract(
            model_arch=arch_for_config(self.config),
            schema_hash_u64=schema.SCHEMA_HASH_U64,
            encoder_sha_u64=self.encoder_sha_u64,
            vocab_digest=self.vocabulary.digest)

    def reload_from_checkpoint(self, checkpoint_path: str | os.PathLike[str], *,
                               use_ema: bool = False) -> dict[str, Any]:
        """Atomically hot-load one checkpoint, refusing any contract mismatch.

        The checkpoint's ``model_arch`` / ``schema_hash_u64`` / ``encoder_sha_u64``
        / ``vocab_digest`` are verified against this runtime *before* the version
        comparison, so a tampered file never reaches the model.  A version that
        does not advance the service is an idempotent no-op; a newer version goes
        through :meth:`reload_weights` and its eager/bucketed parity gate.
        """
        if type(use_ema) is not bool:
            raise ValueError("rl6_use_ema_must_be_boolean")
        from stpd.rl.rl6_checkpoint import load_checkpoint

        checkpoint = load_checkpoint(checkpoint_path,
                                     expected=self._checkpoint_contract())
        if checkpoint.policy_version <= self.policy_version:
            return {"reloaded": False, "policy_version": self.policy_version}
        previous = self.policy_version
        state = checkpoint.ema_state if use_ema else checkpoint.model_state
        report = self.reload_weights(state, checkpoint.policy_version)
        parity = report.get("parity")
        return {"reloaded": True,
                "policy_version": report["policy_version"],
                "previous_policy_version": previous,
                "checkpoint_policy_version": checkpoint.policy_version,
                "max_abs_logp_delta": (None if parity is None
                                       else parity["max_abs_logp_delta"]),
                "parity": parity,
                "graph_captures": report.get("graph_captures", 0),
                "checkpoint": os.fspath(checkpoint_path),
                "use_ema": use_ema}

    def reload_from_published(self, publish_dir: str | os.PathLike[str], *,
                              use_ema: bool = False) -> dict[str, Any]:
        """Poll one :class:`Rl6WeightPublisher` root and hot-load a newer version.

        The cheap pointer read runs on every poll; the checkpoint payload is
        decoded only when ``latest.json`` advances.  A missing publication is a
        clean no-op so a service may start before the learner's first publish.
        Any contract/tamper/parity failure propagates and leaves the serving
        model untouched.
        """
        if type(use_ema) is not bool:
            raise ValueError("rl6_use_ema_must_be_boolean")
        from stpd.rl.rl6_checkpoint import (
            Rl6CheckpointError,
            Rl6WeightPublisher,
        )

        publisher = Rl6WeightPublisher(publish_dir)
        latest = publisher.latest(verify=False)
        if latest is None:
            return {"reloaded": False, "policy_version": self.policy_version}
        version = latest.get("policy_version")
        if type(version) is not int or version < 0:
            raise Rl6CheckpointError("rl6_invalid_policy_version", repr(version))
        if version <= self.policy_version:
            return {"reloaded": False, "policy_version": self.policy_version}
        # The pointer is not trusted merely because its version advanced:
        # re-verify the payload digest and the record's contract identity.
        latest = publisher.latest()
        if latest is None:
            return {"reloaded": False, "policy_version": self.policy_version}
        expected = self._checkpoint_contract()
        if latest.get("model_arch") != expected.model_arch:
            raise Rl6CheckpointError(
                "rl6_checkpoint_model_arch_mismatch",
                f"{latest.get('model_arch')!r} != {expected.model_arch!r}")
        if latest.get("schema_hash_u64") != expected.schema_hash_u64:
            raise Rl6CheckpointError(
                "rl6_checkpoint_schema_hash_mismatch",
                f"{latest.get('schema_hash_u64')!r} != {expected.schema_hash_u64}")
        if latest.get("encoder_sha_u64") != expected.encoder_sha_u64:
            raise Rl6CheckpointError(
                "rl6_checkpoint_encoder_sha_mismatch",
                f"{latest.get('encoder_sha_u64')!r} != {expected.encoder_sha_u64}")
        if latest.get("vocab_digest") != expected.vocab_digest:
            raise Rl6CheckpointError(
                "rl6_checkpoint_vocab_digest_mismatch",
                f"{latest.get('vocab_digest')!r} != {expected.vocab_digest}")
        report = self.reload_from_checkpoint(
            publisher.root / str(latest["checkpoint"]), use_ema=use_ema)
        if report.get("checkpoint_policy_version") != version:
            raise Rl6CheckpointError(
                "rl6_latest_version_mismatch",
                f"latest.json says {version}, checkpoint says "
                f"{report.get('checkpoint_policy_version')}")
        report["publish_dir"] = os.fspath(publish_dir)
        return report


    # -- submission ------------------------------------------------------
    def _validate_frame_header(self, frame: bytes) -> tuple[Any, ...]:
        if not isinstance(frame, (bytes, bytearray, memoryview)):
            raise Rl6InferenceError("wire_type", "frame must be bytes-like")
        raw = bytes(frame)
        if not raw:
            raise Rl6InferenceError("wire_empty", "empty frame")
        if len(raw) > self.max_frame_bytes:
            raise Rl6InferenceError(
                "wire_oversized", f"frame is {len(raw)} bytes, limit is "
                f"{self.max_frame_bytes}")
        if len(raw) < wire.HEADER_BYTES:
            raise Rl6InferenceError(
                "wire_truncated", f"need {wire.HEADER_BYTES} header bytes, got {len(raw)}")
        header = wire.HEADER_STRUCT.unpack_from(raw, 0)
        magic, version, header_bytes, table_count, numeric_format, _flags, schema_hash, \
            encoder_sha, vocab_version, _observation, _catalog, payload_bytes, \
            total_bytes, _checksum = header
        if magic != schema.MAGIC:
            raise Rl6InferenceError("wire_magic", "not a P1v3 row")
        if version != schema.FORMAT_VERSION:
            raise Rl6InferenceError("wire_version", f"unsupported P1v3 version {version}")
        if header_bytes != wire.HEADER_BYTES:
            raise Rl6InferenceError(
                "wire_header_size", f"header {header_bytes} != {wire.HEADER_BYTES}")
        if table_count != len(schema.TABLES):
            raise Rl6InferenceError(
                "wire_table_count", f"{table_count} tables != {len(schema.TABLES)}")
        if numeric_format != schema.NUMERIC_FORMAT_ID:
            raise Rl6InferenceError(
                "wire_numeric_format", f"unsupported numeric format {numeric_format}")
        if schema_hash != schema.SCHEMA_HASH_U64:
            raise Rl6InferenceError("wire_schema_hash", "unknown P1v3 schema hash")
        if encoder_sha != self.encoder_sha_u64:
            raise Rl6InferenceError(
                "wire_encoder_sha",
                f"encoder {encoder_sha} != contract {self.encoder_sha_u64}")
        if vocab_version != self.vocabulary.version_token:
            raise Rl6InferenceError(
                "wire_vocabulary",
                f"vocabulary {vocab_version} != frozen {self.vocabulary.version_token}")
        if total_bytes != len(raw):
            raise Rl6InferenceError(
                "wire_length", f"total {total_bytes} != frame {len(raw)}")
        if payload_bytes != len(raw) - wire.HEADER_BYTES:
            raise Rl6InferenceError("wire_length", "payload length mismatch")
        return header

    def submit(self, frame: bytes | bytearray | memoryview, *, snapshot_id: int = 0,
               control_token: int = 0, episode_id: str | None = None,
               step_index: int | None = None, terminal: bool = False,
               reward: float = 0.0, outcome_class: int | None = None,
               timeout_s: float | None = None) -> Future[Rl6Decision]:
        """Queue one frame and return a future resolved by the batch worker.

        ``terminal=False`` / ``reward=0.0`` are the live default: a served
        action is an intermediate step until an episode closer says otherwise.
        A terminal row must name its explicit 53-class ``outcome_class``; a
        non-terminal row may omit it and receives the first class legal at the
        decoded public progress.
        """
        if self._stopping.is_set() or self._closed:
            raise Rl6InferenceError("runtime_stopped", "runtime is closed", fatal=True)
        try:
            self._validate_frame_header(frame)
        except Rl6InferenceError as error:
            self._count_refusal(error.code)
            raise
        if type(snapshot_id) is not int or not 0 <= snapshot_id < 1 << 64:
            raise Rl6InferenceError("snapshot_id", "snapshot id must be a uint64")
        if type(control_token) is not int or not 0 <= control_token < 1 << 64:
            raise Rl6InferenceError("control_token", "control token must be a uint64")
        if step_index is not None and (type(step_index) is not int or step_index < 0):
            raise Rl6InferenceError("step_index", "step index must be non-negative")
        if type(terminal) is not bool:
            raise Rl6InferenceError("terminal", "terminal must be a boolean")
        if type(reward) not in (int, float) or not math.isfinite(float(reward)):
            raise Rl6InferenceError("reward", "reward must be finite")
        if outcome_class is not None and (type(outcome_class) is not int
                                          or outcome_class < 0):
            raise Rl6InferenceError(
                "outcome_class", "outcome class must be a non-negative integer")
        if terminal and outcome_class is None:
            raise Rl6InferenceError(
                "terminal_outcome_class",
                "a terminal row must name its explicit outcome class")
        if episode_id is None:
            # DHR1 carries no game id.  The control token is the stable lease
            # label available on this wire; snapshot ids advance every step.
            episode = f"control-{control_token:016x}"
            step = self._next_step(control_token) if step_index is None else step_index
        elif not isinstance(episode_id, str) or not episode_id:
            raise Rl6InferenceError("episode_id", "episode id must be a non-empty string")
        else:
            episode = episode_id
            step = 0 if step_index is None else step_index
        raw = bytes(frame)
        future: Future[Rl6Decision] = Future()
        item = _PendingRow(raw, snapshot_id, control_token, episode, step,
                           terminal, float(reward), outcome_class, future)
        wait_s = self.request_timeout_s if timeout_s is None else float(timeout_s)
        started = time.perf_counter()
        try:
            self._queue.put(item, timeout=max(0.0, wait_s))
        except queue.Full as error:
            raise Rl6InferenceError(
                "queue_full", f"bounded queue ({self.queue_capacity}) is full",
                fatal=True) from error
        with self._stats_lock:
            self._stats["requests"] += 1
            self._stats["wire_bytes"] += len(raw)
            self._stats["queue_wait_ms"] += (time.perf_counter() - started) * 1000.0
            self._stats["max_queue_depth"] = max(self._stats["max_queue_depth"],
                                                 self._queue.qsize())
        return future

    def process(self, frame: bytes | bytearray | memoryview, *,
                snapshot_id: int = 0, control_token: int = 0,
                episode_id: str | None = None, step_index: int | None = None,
                terminal: bool = False, reward: float = 0.0,
                outcome_class: int | None = None,
                timeout_s: float | None = None) -> Rl6Decision:
        """Blocking convenience wrapper around :meth:`submit`."""
        future = self.submit(frame, snapshot_id=snapshot_id, control_token=control_token,
                             episode_id=episode_id, step_index=step_index,
                             terminal=terminal, reward=reward,
                             outcome_class=outcome_class, timeout_s=timeout_s)
        try:
            return future.result(timeout=self.request_timeout_s if timeout_s is None
                                 else timeout_s)
        except TimeoutError as error:
            raise Rl6InferenceError("inference_timeout", "no batch result in time") from error

    def handle_request(self, request: Dhr1Request) -> Dhr1Receipt:
        """Serve one ``DHR1`` request; the server calls this off the event loop."""
        try:
            decision = self.process(request.frame, snapshot_id=request.snapshot_id,
                                    control_token=request.control_token)
        except Rl6InferenceError as error:
            status = (DirectReceiptStatus.EnvCrash if error.fatal
                      else DirectReceiptStatus.NotStarted)
            return Dhr1Receipt(status, 0, 0, self._receipt_detail(error))
        except Exception as error:  # noqa: BLE001 - never leak an unframed failure
            return Dhr1Receipt(
                DirectReceiptStatus.EnvCrash, 0, 0,
                f"inference_failed:{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}")
        return Dhr1Receipt(DirectReceiptStatus.Delivered, decision.action_index,
                           decision.receipt_id, "")

    async def async_handle_request(self, request: Dhr1Request) -> Dhr1Receipt:
        """Async variant for an in-loop ``Dhr1UnixServer`` handler."""
        try:
            future = self.submit(request.frame, snapshot_id=request.snapshot_id,
                                 control_token=request.control_token)
            decision = await asyncio.wrap_future(future)
        except Rl6InferenceError as error:
            status = (DirectReceiptStatus.EnvCrash if error.fatal
                      else DirectReceiptStatus.NotStarted)
            return Dhr1Receipt(status, 0, 0, self._receipt_detail(error))
        except Exception as error:  # noqa: BLE001
            return Dhr1Receipt(
                DirectReceiptStatus.EnvCrash, 0, 0,
                f"inference_failed:{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}")
        return Dhr1Receipt(DirectReceiptStatus.Delivered, decision.action_index,
                           decision.receipt_id, "")

    @staticmethod
    def _receipt_detail(error: Rl6InferenceError) -> str:
        detail = f"{error.code}: {error.detail}" if error.detail else error.code
        return detail[:_ERROR_DETAIL_CHARS]

    # -- batch worker ----------------------------------------------------
    def _batch_loop(self) -> None:
        pending: list[_PendingRow] = []
        while not self._stopping.is_set() or not self._queue.empty():
            if not pending:
                try:
                    pending.append(self._queue.get(timeout=0.05))
                except queue.Empty:
                    continue
                deadline = time.perf_counter() + self.max_wait_s
            while len(pending) < self.max_batch_rows:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    pending.append(self._queue.get(timeout=remaining))
                except queue.Empty:
                    break
            batch, pending = pending, []
            try:
                self._run_batch(batch)
            except BaseException as error:  # noqa: BLE001 - refuse, never wedge a future
                for item in batch:
                    self._refuse(item, "batch_failed",
                                 f"{type(error).__name__}:{str(error)[:512]}", fatal=True)

    def _decode(self, item: _PendingRow) -> Any:
        try:
            row = wire.unpack_wire_row(item.frame, vocabulary=self.vocabulary,
                                       verify_digests=True)
        except (wire.WireError, BridgeError, ValueError) as error:
            code = getattr(error, "code", "wire_invalid")
            raise Rl6InferenceError(str(code), str(error)[:512]) from error
        if int(row.header.encoder_sha) != self.encoder_sha_u64:
            raise Rl6InferenceError(
                "wire_encoder_sha",
                f"encoder {row.header.encoder_sha} != contract {self.encoder_sha_u64}")
        if int(row.header.vocab_version) != self.vocabulary.version_token:
            raise Rl6InferenceError("wire_vocabulary", "vocabulary version token mismatch")
        return row

    def _build_batch(self, rows: list[Any]) -> Rl6GpuBatch:
        return wire_rows_to_gpu_batch(
            rows, self.buckets, device="cpu", config=self.config,
            vocabulary=self.vocabulary, verify_digests=True)

    def _remember_probe(self, rows: list[Any]) -> None:
        if self._probe is not None or not rows:
            return
        try:
            probe = self._build_batch(rows[:_PROBE_ROWS])
        except (wire.WireError, BridgeError, ValueError):
            return
        # The graph key is static only without the data-dependent text fallback.
        # Parity checks graph mechanics on the same static probe; real rows keep
        # their text tokens on the eager/store path.
        self._probe = replace(probe, text_ids=None, text_valid=None, text_owner=None)

    def _run_batch(self, items: list[_PendingRow]) -> None:
        decoded: list[tuple[_PendingRow, Any]] = []
        started = time.perf_counter()
        for item in items:
            try:
                decoded.append((item, self._decode(item)))
            except Rl6InferenceError as error:
                self._refuse(item, error.code, error.detail)
        with self._stats_lock:
            self._stats["decode_ms"] += (time.perf_counter() - started) * 1000.0
        if not decoded:
            return

        rows = [row for _, row in decoded]
        try:
            batch = self._build_batch(rows)
        except (wire.WireError, BridgeError, ValueError):
            # Isolate the bad row(s) instead of failing the whole batch.
            accepted: list[tuple[_PendingRow, Any]] = []
            for item, row in decoded:
                try:
                    self._build_batch([row])
                except (wire.WireError, BridgeError, ValueError) as row_error:
                    self._refuse(item, "bridge_failed", str(row_error)[:512])
                else:
                    accepted.append((item, row))
            if not accepted:
                return
            decoded = accepted
            try:
                batch = self._build_batch([row for _, row in accepted])
            except (wire.WireError, BridgeError, ValueError) as batch_error:
                for item, _ in accepted:
                    self._refuse(item, "bridge_failed", str(batch_error)[:512], fatal=True)
                return
        self._remember_probe([row for _, row in decoded])

        with self._model_lock:
            runner = self.runner
            version = self.policy_version
            device_batch = batch.to(self.device)
            forward_started = time.perf_counter()
            try:
                with torch.no_grad():
                    output = runner.run(device_batch, validate=False)
            except Exception as error:  # noqa: BLE001 - device failure is fatal
                forward_ms = (time.perf_counter() - forward_started) * 1000.0
                with self._stats_lock:
                    self._stats["forward_ms"] += forward_ms
                for item, _ in decoded:
                    self._refuse(item, "forward_failed",
                                 f"{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}",
                                 fatal=True)
                return
            forward_ms = (time.perf_counter() - forward_started) * 1000.0
        scores = output.scores.detach().float().cpu()
        outcome = output.outcome_logits.detach().float().cpu()
        hp = output.hp.detach().float().cpu()
        valid = batch.action_valid
        choices = self._choose(scores, valid, version)
        # The forward already masks classes that the decoded public progress
        # cannot reach with ``-inf``; softmax therefore yields exact zeros there.
        outcome_probs = F.softmax(outcome, dim=-1)
        # Imported lazily so the p1 serving path does not pull the research
        # package at module import; the table is still the one frozen RL6 owner.
        from stpd.rl.rl6_heads import outcome_reward_table

        reward_table = outcome_reward_table(dtype=torch.float64)
        # Receipt ids are allocated before the page so the sidecar row and the
        # DHR1 response describe the same delivered action.
        receipt_ids = self._next_receipts(len(decoded))
        drafts: list[dict[str, Any]] = []
        for index, ((item, row), (action, logp)) in enumerate(
                zip(decoded, choices, strict=True)):
            ascension = (int(batch.ascension[index])
                         if batch.ascension is not None else 0)
            legal = torch.isfinite(outcome[index])
            if item.outcome_class is None:
                if item.terminal:
                    raise Rl6InferenceError(
                        "terminal_outcome_class",
                        "a terminal row must name its explicit outcome class")
                outcome_class = int(legal.to(torch.int8).argmax())
            else:
                outcome_class = item.outcome_class
                if outcome_class >= legal.shape[0] or not bool(legal[outcome_class]):
                    raise Rl6InferenceError(
                        "outcome_class_illegal",
                        f"class {outcome_class} is not legal at ascension {ascension}")
            probability_row = outcome_probs[index]
            value = float(probability_row.double() @ reward_table[ascension])
            probabilities = [float(value) for value in probability_row]
            hp_target = float(hp[index])
            combat = (int(row.scene.count) > 0
                      and int(row.scene.family[0]) == int(schema.SceneFamily.COMBAT))
            drafts.append({
                # Canonical 4C aliases.
                "action": action,
                "old_logp": logp,
                "step": item.step_index,
                "trajectory_id": item.episode_id,
                "outcome_probs": probabilities,
                "value": value,
                "combat": combat,
                "ascension": ascension,
                "terminal": item.terminal,
                "reward": item.reward,
                "outcome_class": outcome_class,
                "hp_target": hp_target,
                # Live TD segments bootstrap from their own current outcome
                # distribution; a terminal row has no successor boundary.
                "boundary_probs": None if item.terminal else list(probabilities),
                # Existing 4B fields stay present for operators and tests.
                "action_index": action,
                "behavior_logp": logp,
                "value_logits": [None if not math.isfinite(float(value)) else float(value)
                                 for value in outcome[index]],
                "hp": hp_target,
                "policy_version": version,
                "snapshot_id": item.snapshot_id,
                "control_token": item.control_token,
                "episode_id": item.episode_id,
                "step_index": item.step_index,
                "receipt_id": receipt_ids[index],
                "row_index": index,
                "catalog_len": int(row.actions.count),
                "frame_sha256": hashlib.sha256(item.frame).hexdigest(),
            })
        with self._stats_lock:
            self._stats["batches"] += 1
            self._stats["rows_forwarded"] += len(decoded)
            self._stats["forward_ms"] += forward_ms
        emission = self._emit_page([item.frame for item, _ in decoded], drafts, version)
        for index, ((item, _row), draft) in enumerate(zip(decoded, drafts, strict=True)):
            decision = Rl6Decision(
                action_index=draft["action_index"],
                behavior_logp=draft["behavior_logp"],
                value_logits=tuple(draft["value_logits"]),
                hp=draft["hp"],
                policy_version=version,
                snapshot_id=item.snapshot_id,
                control_token=item.control_token,
                episode_id=item.episode_id,
                step_index=item.step_index,
                receipt_id=receipt_ids[index],
                row_index=index,
                catalog_len=draft["catalog_len"],
                page_id=None if emission is None else emission.page_id,
                page_path=None if emission is None else str(emission.page_path),
                sidecar_path=None if emission is None else str(emission.sidecar_path),
            )
            if not item.future.done():
                item.future.set_result(decision)
        with self._stats_lock:
            self._stats["rows"] += len(decoded)

    def _choose(self, scores: torch.Tensor, valid: torch.Tensor,
                policy_version: int) -> list[tuple[int, float]]:
        logits = scores / self.temperature
        logp = F.log_softmax(logits, dim=-1)
        choices: list[tuple[int, float]] = []
        for index in range(logits.shape[0]):
            legal = torch.nonzero(valid[index], as_tuple=False).flatten().tolist()
            if not legal:
                raise Rl6InferenceError("no_legal_actions", f"row {index} has no action")
            if self.action_selection == "greedy":
                masked = logits[index].masked_fill(~valid[index], -torch.inf)
                action = int(masked.argmax())
            else:
                uniform = self._uniform(index, policy_version)
                action = legal[-1]
                cumulative = 0.0
                for candidate in legal:
                    cumulative += math.exp(float(logp[index, candidate]))
                    if uniform < cumulative:
                        action = candidate
                        break
            choices.append((action, float(logp[index, action])))
        return choices

    def _uniform(self, row_index: int, policy_version: int) -> float:
        material = (f"{self.seed}:{policy_version}:{row_index}").encode()
        digest = hashlib.sha256(material).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    def _next_step(self, control_token: int) -> int:
        with self._step_lock:
            step = self._episode_steps.get(control_token, 0)
            self._episode_steps[control_token] = step + 1
            if len(self._episode_steps) > 4096:
                self._episode_steps.pop(next(iter(self._episode_steps)))
            return step

    def _next_receipts(self, count: int) -> list[int]:
        with self._receipt_lock:
            start = self._receipt_sequence + 1
            self._receipt_sequence += count
        return list(range(start, start + count))

    def _count_refusal(self, code: str) -> None:
        with self._stats_lock:
            self._stats["rows_refused"] += 1
            refused = self._stats["refused"]
            refused[code] = refused.get(code, 0) + 1

    def _refuse(self, item: _PendingRow, code: str, detail: str = "", *,
                fatal: bool = False) -> None:
        self._count_refusal(code)
        if not item.future.done():
            item.future.set_exception(Rl6InferenceError(code, detail, fatal=fatal))

    # -- immutable shard emission ---------------------------------------
    def _emit_page(self, frames: list[bytes], drafts: list[dict[str, Any]],
                   policy_version: int) -> _PageEmission | None:
        if self.shard_dir is None:
            return None
        if len(frames) != len(drafts) or not frames:
            raise Rl6InferenceError("page_shape", "frames and drafts disagree", fatal=True)
        with self._emit_lock:
            sequence = self._shard_sequence
            self._shard_sequence += 1
            page_id = (f"{self.page_prefix}-{self._run_id}-v{policy_version}-"
                       f"{sequence:08d}")
            try:
                page = ColumnarWirePage.build(frames, page_id=page_id)
            except (BridgeError, ValueError) as error:
                raise Rl6InferenceError("page_build", str(error)[:512], fatal=True) from error
            page_path = self.shard_dir / f"{page_id}.p1v3page"
            sidecar_path = self.shard_dir / f"{page_id}.rollout.json"
            sidecar = {
                "schema": ROLLOUT_SCHEMA,
                "page_id": page_id,
                "page_file": page_path.name,
                "page_sha256": page.page_sha256.hex(),
                "vocab_digest": self.vocabulary.digest,
                "schema_hash_u64": schema.SCHEMA_HASH_U64,
                "encoder_sha_u64": self.encoder_sha_u64,
                "row_count": len(frames),
                "policy_version": policy_version,
                "temperature": self.temperature,
                "action_selection": self.action_selection,
                "created_at": time.time(),
                "rows": drafts,
            }
            temporary_page = self.shard_dir / f".{page_id}.p1v3page.tmp-{os.getpid()}"
            try:
                write_page(page, temporary_page, fsync=True)
                # Sidecar first: a visible page always has its labels.
                _atomic_json(sidecar_path, sidecar)
                os.replace(temporary_page, page_path)
            except BaseException as error:
                temporary_page.unlink(missing_ok=True)
                sidecar_path.unlink(missing_ok=True)
                raise Rl6InferenceError(
                    "page_flush_failed", f"{type(error).__name__}:{str(error)[:512]}",
                    fatal=True) from error
        with self._stats_lock:
            self._stats["pages_flushed"] += 1
        return _PageEmission(page_id, page_path, sidecar_path)

    # -- lifecycle / stats ----------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            snapshot = dict(self._stats)
            snapshot["refused"] = dict(self._stats["refused"])
            forwarded = int(snapshot["rows_forwarded"])
            batches = int(snapshot["batches"])
            snapshot["avg_batch_size"] = (forwarded / batches) if batches else 0.0
            snapshot["queue_depth"] = self._queue.qsize()
            snapshot["queue_capacity"] = self.queue_capacity
            snapshot["policy_version"] = self.policy_version
            snapshot["device"] = str(self.device)
            snapshot["model"] = self.config.name
            snapshot["pages_flushed"] = int(snapshot["pages_flushed"])
        return snapshot

    def close(self) -> dict[str, Any]:
        with self._closed_lock:
            if self._closed:
                return self.stats()
            self._closed = True
            self._stopping.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=60.0)
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            self._refuse(item, "runtime_stopped", "runtime closed before batching")
        return self.stats()

    def __enter__(self) -> Rl6InferenceRuntime:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_MAX_BATCH_ROWS",
    "DEFAULT_MAX_WAIT_MS",
    "DEFAULT_VOCABULARY_PATH",
    "LOGPROB_TOLERANCE",
    "REPO_ROOT",
    "ROLLOUT_SCHEMA",
    "Rl6Decision",
    "Rl6InferenceError",
    "Rl6InferenceRuntime",
]
