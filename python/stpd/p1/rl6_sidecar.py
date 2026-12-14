"""Canonical RL6 rollout sidecar contract shared by inference and training.

Wave 4B's ``Rl6InferenceRuntime`` wrote ``stpd/p1-rl6-rollout-1`` while Wave
4C's :class:`~stpd.rl.rl6_runner.Rl6ShardDataset` read
``stpd/rl6-rollout-sidecar-1``.  That parallel-authoring gap meant the live
emitter's own bytes were not directly admissible by the learner.  One schema is
canonical now; readers still admit the historical Wave 4B name so shards that
were already written remain readable, but nothing emits it any more.

This module also owns the compact binary rollout sidecar codec (``.rollout.bin``,
magic ``RL6S``) shared by the inference writer and the learner reader.  Binary
sidecars preserve the exact same contract fields as ``.rollout.json`` while
eliminating ~300 MB/poll pure-Python JSON serialization/parsing stalls.
"""
from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

RL6_SIDECAR_SCHEMA = "stpd/rl6-rollout-sidecar-1"
# Historical Wave 4B emitter name.  Read-only compatibility, never emitted.
RL6_LEGACY_SIDECAR_SCHEMAS = ("stpd/p1-rl6-rollout-1",)
RL6_SIDECAR_SCHEMAS = (RL6_SIDECAR_SCHEMA, *RL6_LEGACY_SIDECAR_SCHEMAS)

# Commit-verified rows carry the native successor identity that admitted them.
# The fields are additive: historical readers ignore unknown keys and offline
# scoring rows emit ``committed=False`` with no successor snapshot.
RL6_SIDECAR_COMMITTED_FIELD = "committed"
RL6_SIDECAR_NEXT_SNAPSHOT_FIELD = "next_snapshot_id"
RL6_SIDECAR_COMMIT_STATUS_FIELD = "commit_status"

# Binary sidecar format:
#   [16B prefix: magic "RL6S" | version u16=1 | flags u16=0 | header_len u32 | row_count u32]
#   [header_len bytes: UTF-8 compact JSON header with string tables]
#   [contiguous little-endian columns for N rows + K boundary_probs rows]
RL6_BINARY_SIDECAR_MAGIC = b"RL6S"
RL6_BINARY_SIDECAR_VERSION = 1
_BIN_PREFIX = struct.Struct("<4sHHII")
_F4_DTYPE = np.dtype("<f4")

_FLAG_TERMINAL = 1 << 0
_FLAG_COMBAT = 1 << 1
_FLAG_PROBLEM = 1 << 2
_FLAG_HAS_OUTCOME_PROBS = 1 << 3
_FLAG_HAS_BOUNDARY_PROBS = 1 << 4
_FLAG_HAS_BOOTSTRAP_VALUE = 1 << 5
_FLAG_HAS_SNAPSHOT_PAIR = 1 << 6
_FLAG_HAS_NATURAL_PROBLEM = 1 << 7


@dataclass(slots=True)
class _LiveDraft:
    """Slotted live Decide row; replaces 18-key dicts on the bin hot path.

    The live TCP binary-sidecar path builds one of these per Decide and mutates
    it in place in :meth:`Rl6InferenceRuntime.acknowledge_commit`.  Every other
    path (JSON sidecars, offline scoring, ``Future``-based calls) keeps using
    plain ``dict`` rows, so external callers see no schema change.  Read-only
    ``__getitem__`` exists for diagnostics/tests that still index a draft.
    """

    trajectory_id: str
    step: int
    action: int
    old_logp: float
    outcome_probs: Any
    value: float
    combat: bool
    ascension: int
    policy_version: int
    snapshot_id: int
    action_index: int
    row_index: int
    catalog_len: int
    arm: str
    committed: bool = False
    commit_status: int | None = None
    next_snapshot_id: int | None = None
    next_flags: int = 0
    terminal: bool = False
    reward: float = 0.0
    outcome_class: int = 0
    hp_target: float = 0.0
    weight: float = 1.0
    problem: bool = False
    save_start: bool = False
    natural_problem: str | None = None
    boundary_probs: Any = None
    bootstrap_value: float | None = None
    bootstrap_successor_snapshot_id: int | None = None
    receipt_id: int = 0
    connection_id: int = 0

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as error:
            raise KeyError(key) from error


def is_binary_sidecar_bytes(raw: bytes | memoryview) -> bool:
    return len(raw) >= _BIN_PREFIX.size and bytes(raw[:4]) == RL6_BINARY_SIDECAR_MAGIC


def read_binary_sidecar_header(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read only the small JSON header of a ``.rollout.bin`` file (< 1 KiB).

    Returns ``None`` if the file does not start with the ``RL6S`` magic.
    Raises ``ValueError`` if the binary header is truncated or malformed.
    """
    source = Path(path)
    with source.open("rb") as handle:
        prefix = handle.read(_BIN_PREFIX.size)
        if len(prefix) < 4 or prefix[:4] != RL6_BINARY_SIDECAR_MAGIC:
            return None
        if len(prefix) < _BIN_PREFIX.size:
            raise ValueError("rl6_binary_sidecar_truncated_prefix")
        _magic, version, _flags, header_len, row_count = _BIN_PREFIX.unpack(prefix)
        if version != RL6_BINARY_SIDECAR_VERSION:
            raise ValueError(f"rl6_binary_sidecar_unsupported_version:{version}")
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            raise ValueError("rl6_binary_sidecar_invalid_header_len")
        raw_header = handle.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError("rl6_binary_sidecar_truncated_header")
    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("rl6_binary_sidecar_header_not_dict")
    if int(header.get("row_count", -1)) != int(row_count):
        raise ValueError("rl6_binary_sidecar_row_count_mismatch")
    return header


def encode_binary_sidecar(meta: Mapping[str, Any],
                          rows: Sequence[Mapping[str, Any] | _LiveDraft],
                          *, outcome_classes: int = 53) -> bytes:
    """Encode sidecar metadata + rows into compact little-endian ``RL6S`` bytes.

    ``rows`` may be plain mappings or slotted :class:`_LiveDraft` rows (a mixed
    page is accepted).  ``_LiveDraft`` rows use direct attribute reads and skip
    ``np.asarray`` when ``outcome_probs`` is already a contiguous little-endian
    float32 vector; the bytes are identical to the mapping path.
    """
    count = len(rows)
    if count <= 0:
        raise ValueError("rl6_binary_sidecar_empty_rows")
    traj_index: dict[str, int] = {}
    trajectories: list[str] = []
    prob_index: dict[str, int] = {}
    natural_problems: list[str] = []

    traj_idx = np.empty(count, dtype="<u4")
    step = np.empty(count, dtype="<i8")
    action = np.empty(count, dtype="<i4")
    outcome_class = np.empty(count, dtype="<i2")
    ascension = np.empty(count, dtype="<u1")
    flags = np.zeros(count, dtype="<u1")
    natural_problem_idx = np.full(count, -1, dtype="<i4")
    old_logp = np.empty(count, dtype="<f4")
    reward = np.empty(count, dtype="<f4")
    value = np.empty(count, dtype="<f4")
    hp_target = np.empty(count, dtype="<f4")
    weight = np.empty(count, dtype="<f4")
    bootstrap_value = np.zeros(count, dtype="<f4")
    policy_version = np.empty(count, dtype="<i4")
    snap_current = np.zeros(count, dtype="<u8")
    snap_successor = np.zeros(count, dtype="<u8")
    outcome_probs = np.zeros((count, outcome_classes), dtype="<f4")
    boundary_list: list[np.ndarray] = []

    default_pv = int(meta.get("policy_version", 0))
    for i, row in enumerate(rows):
        if isinstance(row, _LiveDraft):
            tid = row.trajectory_id
            if not isinstance(tid, str) or not tid:
                raise ValueError("rl6_binary_sidecar_missing_trajectory_id")
            t_i = traj_index.get(tid)
            if t_i is None:
                t_i = len(trajectories)
                traj_index[tid] = t_i
                trajectories.append(tid)
            traj_idx[i] = t_i
            step[i] = row.step
            action[i] = row.action
            old_logp[i] = row.old_logp
            reward[i] = row.reward
            value[i] = row.value
            hp_target[i] = row.hp_target
            weight[i] = row.weight
            outcome_class[i] = row.outcome_class
            ascension[i] = row.ascension
            policy_version[i] = row.policy_version
            f = 0
            if row.terminal:
                f |= _FLAG_TERMINAL
            if row.combat:
                f |= _FLAG_COMBAT
            if row.problem:
                f |= _FLAG_PROBLEM
            np_slice = row.natural_problem
            if np_slice is not None:
                np_str = str(np_slice)
                p_i = prob_index.get(np_str)
                if p_i is None:
                    p_i = len(natural_problems)
                    prob_index[np_str] = p_i
                    natural_problems.append(np_str)
                natural_problem_idx[i] = p_i
                f |= _FLAG_HAS_NATURAL_PROBLEM
            op = row.outcome_probs
            if op is not None:
                if isinstance(op, np.ndarray):
                    if op.shape != (outcome_classes,):
                        raise ValueError("rl6_binary_sidecar_outcome_probs_shape")
                    if op.dtype == _F4_DTYPE and op.flags.c_contiguous:
                        outcome_probs[i] = op
                    else:
                        outcome_probs[i] = np.asarray(op, dtype="<f4")
                else:
                    arr = np.asarray(op, dtype="<f4")
                    if arr.shape != (outcome_classes,):
                        raise ValueError("rl6_binary_sidecar_outcome_probs_shape")
                    outcome_probs[i] = arr
                f |= _FLAG_HAS_OUTCOME_PROBS
            bp = row.boundary_probs
            if bp is not None:
                if isinstance(bp, np.ndarray):
                    if bp.shape != (outcome_classes,):
                        raise ValueError("rl6_binary_sidecar_boundary_probs_shape")
                    arr = (bp if bp.dtype == _F4_DTYPE and bp.flags.c_contiguous
                           else np.asarray(bp, dtype="<f4"))
                else:
                    arr = np.asarray(bp, dtype="<f4")
                    if arr.shape != (outcome_classes,):
                        raise ValueError("rl6_binary_sidecar_boundary_probs_shape")
                boundary_list.append(arr)
                f |= _FLAG_HAS_BOUNDARY_PROBS
            bv = row.bootstrap_value
            if bv is not None:
                bv_f = float(bv)
                if not math.isfinite(bv_f):
                    raise ValueError("rl6_binary_sidecar_bootstrap_value_not_finite")
                bootstrap_value[i] = bv_f
                f |= _FLAG_HAS_BOOTSTRAP_VALUE
            witness = row.bootstrap_successor_snapshot_id
            if witness is not None:
                succ = int(witness)
                ack_snap = (int(row.next_snapshot_id)
                            if row.next_snapshot_id is not None else 0)
                curr = int(row.snapshot_id)
                if ack_snap != succ or curr <= 0 or succ <= 0 or succ == curr:
                    raise ValueError("rl6_invalid_bootstrap_snapshot_witness")
                snap_current[i] = curr
                snap_successor[i] = succ
                f |= _FLAG_HAS_SNAPSHOT_PAIR
            flags[i] = f
            continue

        tid = row.get("trajectory_id") or row.get("episode_id") or row.get("trajectory")
        if not isinstance(tid, str) or not tid:
            raise ValueError("rl6_binary_sidecar_missing_trajectory_id")
        t_i = traj_index.get(tid)
        if t_i is None:
            t_i = len(trajectories)
            traj_index[tid] = t_i
            trajectories.append(tid)
        traj_idx[i] = t_i

        s_val = row.get("step", row.get("step_index", row.get("index")))
        a_val = row.get("action", row.get("action_index"))
        lp_val = row.get("old_logp", row.get("behavior_logp", row.get("policy_log_prob")))
        step[i] = int(s_val)
        action[i] = int(a_val)
        old_logp[i] = float(lp_val)
        reward[i] = float(row.get("reward", row.get("rewards", 0.0)))
        value[i] = float(row.get("value", row.get("values", 0.0)))
        hp_target[i] = float(row.get("hp_target", row.get("hp", 0.0)))
        weight[i] = float(row.get("weight", row.get("replay_weight", 1.0)))
        outcome_class[i] = int(row.get("outcome_class", row.get("label", 0)))
        ascension[i] = int(row.get("ascension", 0))
        policy_version[i] = int(row.get("policy_version", default_pv))

        f = 0
        if bool(row.get("terminal", row.get("done", False))):
            f |= _FLAG_TERMINAL
        if bool(row.get("combat", row.get("in_combat", True))):
            f |= _FLAG_COMBAT
        if bool(row.get("problem", row.get("is_problem", False))):
            f |= _FLAG_PROBLEM

        np_slice = row.get("natural_problem", row.get("problem_slice"))
        if np_slice is not None:
            np_str = str(np_slice)
            p_i = prob_index.get(np_str)
            if p_i is None:
                p_i = len(natural_problems)
                prob_index[np_str] = p_i
                natural_problems.append(np_str)
            natural_problem_idx[i] = p_i
            f |= _FLAG_HAS_NATURAL_PROBLEM

        op = row.get("outcome_probs", row.get("probabilities"))
        if op is not None:
            if (isinstance(op, np.ndarray) and op.dtype == _F4_DTYPE
                    and op.flags.c_contiguous
                    and op.shape == (outcome_classes,)):
                outcome_probs[i] = op
            else:
                arr = np.asarray(op, dtype="<f4")
                if arr.shape != (outcome_classes,):
                    raise ValueError("rl6_binary_sidecar_outcome_probs_shape")
                outcome_probs[i] = arr
            f |= _FLAG_HAS_OUTCOME_PROBS

        bp = row.get("boundary_probs", row.get("boundary"))
        if bp is not None:
            if (isinstance(bp, np.ndarray) and bp.dtype == _F4_DTYPE
                    and bp.flags.c_contiguous
                    and bp.shape == (outcome_classes,)):
                arr = bp
            else:
                arr = np.asarray(bp, dtype="<f4")
                if arr.shape != (outcome_classes,):
                    raise ValueError("rl6_binary_sidecar_boundary_probs_shape")
            boundary_list.append(arr)
            f |= _FLAG_HAS_BOUNDARY_PROBS

        bv = row.get("bootstrap_value", row.get("successor_value"))
        if bv is not None:
            bv_f = float(bv)
            if not math.isfinite(bv_f):
                raise ValueError("rl6_binary_sidecar_bootstrap_value_not_finite")
            bootstrap_value[i] = bv_f
            f |= _FLAG_HAS_BOOTSTRAP_VALUE

        witness = row.get("bootstrap_successor_snapshot_id")
        if witness is not None:
            succ = int(witness)
            ack_snap = int(row.get("next_snapshot_id", 0))
            curr = int(row.get("snapshot_id", 0))
            if ack_snap != succ or curr <= 0 or succ <= 0 or succ == curr:
                raise ValueError("rl6_invalid_bootstrap_snapshot_witness")
            snap_current[i] = curr
            snap_successor[i] = succ
            f |= _FLAG_HAS_SNAPSHOT_PAIR

        flags[i] = f

    boundary_probs = (np.stack(boundary_list, axis=0).astype("<f4", copy=False)
                      if boundary_list else np.zeros((0, outcome_classes), dtype="<f4"))

    header = {
        "schema": str(meta.get("schema", RL6_SIDECAR_SCHEMA)),
        "page_id": str(meta["page_id"]),
        "page_file": str(meta.get("page_file", "")),
        "page_sha256": str(meta["page_sha256"]).lower(),
        "vocab_digest": str(meta["vocab_digest"]).lower(),
        "schema_hash_u64": int(meta["schema_hash_u64"]),
        "encoder_sha_u64": int(meta["encoder_sha_u64"]),
        "policy_version": default_pv,
        "row_count": count,
        "outcome_classes": int(outcome_classes),
        "boundary_count": int(boundary_probs.shape[0]),
        "committed": bool(meta.get("committed", True)),
        "trajectories": trajectories,
        "natural_problems": natural_problems,
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":"),
                              allow_nan=False).encode("utf-8")
    prefix = _BIN_PREFIX.pack(
        RL6_BINARY_SIDECAR_MAGIC, RL6_BINARY_SIDECAR_VERSION, 0,
        len(header_bytes), count)
    chunks = [
        prefix,
        header_bytes,
        traj_idx.tobytes(),
        step.tobytes(),
        action.tobytes(),
        outcome_class.tobytes(),
        ascension.tobytes(),
        flags.tobytes(),
        natural_problem_idx.tobytes(),
        old_logp.tobytes(),
        reward.tobytes(),
        value.tobytes(),
        hp_target.tobytes(),
        weight.tobytes(),
        bootstrap_value.tobytes(),
        policy_version.tobytes(),
        snap_current.tobytes(),
        snap_successor.tobytes(),
        outcome_probs.tobytes(),
        boundary_probs.tobytes(),
    ]
    return b"".join(chunks)


def decode_binary_sidecar(raw: bytes | memoryview) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Zero-copy decode ``RL6S`` binary sidecar into ``(header, columns)``."""
    view = memoryview(raw)
    if len(view) < _BIN_PREFIX.size:
        raise ValueError("rl6_binary_sidecar_truncated_prefix")
    magic, version, _flags, header_len, count = _BIN_PREFIX.unpack_from(view, 0)
    if magic != RL6_BINARY_SIDECAR_MAGIC:
        raise ValueError("rl6_binary_sidecar_bad_magic")
    if version != RL6_BINARY_SIDECAR_VERSION:
        raise ValueError(f"rl6_binary_sidecar_unsupported_version:{version}")
    offset = _BIN_PREFIX.size
    if header_len <= 0 or offset + header_len > len(view):
        raise ValueError("rl6_binary_sidecar_truncated_header")
    header = json.loads(bytes(view[offset:offset + header_len]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("rl6_binary_sidecar_header_not_dict")
    offset += header_len
    if int(header.get("row_count", -1)) != int(count) or count <= 0:
        raise ValueError("rl6_binary_sidecar_row_count_mismatch")
    outcome_classes = int(header.get("outcome_classes", 53))
    boundary_count = int(header.get("boundary_count", 0))
    if outcome_classes <= 0 or boundary_count < 0 or boundary_count > count:
        raise ValueError("rl6_binary_sidecar_invalid_shape")

    def take(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal offset
        dt = np.dtype(dtype)
        elems = 1
        for dim in shape:
            elems *= dim
        nbytes = elems * dt.itemsize
        if offset + nbytes > len(view):
            raise ValueError("rl6_binary_sidecar_truncated_body")
        arr = np.frombuffer(view, dtype=dt, count=elems, offset=offset).reshape(shape)
        offset += nbytes
        return arr

    columns = {
        "traj_idx": take("<u4", (count,)),
        "step": take("<i8", (count,)),
        "action": take("<i4", (count,)),
        "outcome_class": take("<i2", (count,)),
        "ascension": take("<u1", (count,)),
        "flags": take("<u1", (count,)),
        "natural_problem_idx": take("<i4", (count,)),
        "old_logp": take("<f4", (count,)),
        "reward": take("<f4", (count,)),
        "value": take("<f4", (count,)),
        "hp_target": take("<f4", (count,)),
        "weight": take("<f4", (count,)),
        "bootstrap_value": take("<f4", (count,)),
        "policy_version": take("<i4", (count,)),
        "snap_current": take("<u8", (count,)),
        "snap_successor": take("<u8", (count,)),
        "outcome_probs": take("<f4", (count, outcome_classes)),
        "boundary_probs": take("<f4", (boundary_count, outcome_classes)),
    }
    if offset != len(view):
        raise ValueError("rl6_binary_sidecar_trailing_bytes")
    return header, columns


def write_binary_sidecar_atomic(path: Path, payload: bytes, *, fsync: bool = False) -> None:
    """Write binary sidecar bytes atomically via same-directory temp + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


__all__ = [
    "RL6_BINARY_SIDECAR_MAGIC",
    "RL6_BINARY_SIDECAR_VERSION",
    "RL6_LEGACY_SIDECAR_SCHEMAS",
    "RL6_SIDECAR_COMMIT_STATUS_FIELD",
    "RL6_SIDECAR_COMMITTED_FIELD",
    "RL6_SIDECAR_NEXT_SNAPSHOT_FIELD",
    "RL6_SIDECAR_SCHEMA",
    "RL6_SIDECAR_SCHEMAS",
    "_FLAG_COMBAT",
    "_LiveDraft",
    "_FLAG_HAS_BOOTSTRAP_VALUE",
    "_FLAG_HAS_BOUNDARY_PROBS",
    "_FLAG_HAS_NATURAL_PROBLEM",
    "_FLAG_HAS_OUTCOME_PROBS",
    "_FLAG_HAS_SNAPSHOT_PAIR",
    "_FLAG_PROBLEM",
    "_FLAG_TERMINAL",
    "decode_binary_sidecar",
    "encode_binary_sidecar",
    "is_binary_sidecar_bytes",
    "read_binary_sidecar_header",
    "write_binary_sidecar_atomic",
]
