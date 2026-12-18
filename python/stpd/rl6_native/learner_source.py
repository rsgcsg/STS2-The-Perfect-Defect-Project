"""Zero-re-decode RL6 R20 SHM learner source.

Consumes the native gateway's immutable ``Rl6ChunkDescriptor`` ring directly
from the mapped SHM arena (``rl6_shm_reader_*`` C ABI) without touching page
files or decoding wire bytes a second time:

* Rank 0 polls descriptors, enforces the exact policy-version freshness window
  (``0 <= current_policy_version - chunk.policy_version <= max_policy_lag``),
  extracts all selected rows in ONE GIL-free C++ call and runs the exact shared
  vectorised GAE / discrete-lambda / by-combat + kappa derivation
  (``_derive_binary_trajectories_arrays`` from ``rl6_runner``).
* Both ranks receive the compact step plan descriptors (Rank 0 broadcasts over
  DDP) and gather every microbatch directly from SHM through the multi-threaded
  ``rl6_shm_reader_gather_microbatch`` C++ call (ZERO Python GIL, ZERO GC).
* A background prefetch thread populates all microbatches of step ``S+1`` into
  a 3-slot pinned staging pool while the GPU executes step ``S``.  Only after
  both ranks finish step ``S`` does Rank 0 release-store ``consumed_chunk_seq``
  and ``arena_safe_tail`` so the gateway can recycle arena memory safely.
* ``action_bucket_8=True`` enables the six-tier shape grouping
  ``(scene <=31 / 32..48 / >48) x (action <=8 / 9..16 / >16)`` strictly AFTER
  the exact legal one-pass step row set was selected, and preserves the exact
  B2 ``problem_replay_weight`` global per-row loss weighting (no resampling).
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_model import Rl6GpuBatch, Rl6ModelConfig
from stpd.p1.v3 import schema
from stpd.rl.rl6_heads import OUTCOME_CLASSES, legal_outcome_mask_batch
from stpd.rl.rl6_runner import (
    Rl6AdvantageConfig,
    Rl6RunnerError,
    Rl6TrainingBatch,
    _derive_binary_trajectories_arrays,
    normalize_advantages,
)
from stpd.rl.rl6_trainer import Rl6PpoTargets
from stpd.rl6_native.build import load_native_library

# ---------------------------------------------------------------------------
# ABI mirrors (must match python/stpd/rl6_native/core/abi.h exactly)

RL6_NATIVE_MAGIC = 0x303252364C525053
RL6_NATIVE_ABI_VERSION = 1
RL6_OUTCOME_CLASSES = OUTCOME_CLASSES
RL6_MAX_CHUNK_ROWS = 32
RL6_ENTITY_NUM_DIM = 28
RL6_GLOBAL_NUM_DIM = 14
RL6_ACTION_NUM_DIM = 15

RL6_ROW_FLAG_COMMITTED = 1 << 0
RL6_ROW_FLAG_TERMINAL = 1 << 1
RL6_ROW_FLAG_COMBAT = 1 << 2
RL6_ROW_FLAG_PROBLEM = 1 << 3
RL6_ROW_FLAG_SAVE_START = 1 << 4
RL6_ROW_FLAG_HAS_BOOTSTRAP = 1 << 5
RL6_ROW_FLAG_GREEDY = 1 << 6
RL6_ROW_FLAG_HAS_OUTCOME = 1 << 7

RL6_CHUNK_FLAG_TERMINAL = 1 << 0
RL6_CHUNK_FLAG_HAS_BOUNDARY = 1 << 1
RL6_CHUNK_FLAG_HAS_SNAPSHOT = 1 << 2
RL6_CHUNK_FLAG_AUDIT_SAMPLED = 1 << 3

RL6_SHM_OK = 0


class Rl6RegionHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("abi_version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("schema_hash_u64", ctypes.c_uint64),
        ("encoder_sha_u64", ctypes.c_uint64),
        ("vocab_version_token", ctypes.c_uint64),
        ("run_id_hi", ctypes.c_uint64),
        ("run_id_lo", ctypes.c_uint64),
        ("region_bytes", ctypes.c_uint64),
        ("chunk_ring_offset", ctypes.c_uint64),
        ("chunk_ring_capacity", ctypes.c_uint64),
        ("arena_offset", ctypes.c_uint64),
        ("arena_bytes", ctypes.c_uint64),
        ("created_monotonic_ns", ctypes.c_uint64),
        ("max_policy_lag", ctypes.c_uint32),
        ("outcome_classes", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint64 * 4),
        ("write_chunk_seq", ctypes.c_uint64),
        ("arena_write_cursor", ctypes.c_uint64),
        ("published_policy_version", ctypes.c_uint64),
        ("state", ctypes.c_uint32),
        ("producer_pid", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint64 * 4),
        ("consumed_chunk_seq", ctypes.c_uint64),
        ("arena_safe_tail", ctypes.c_uint64),
        ("_pad2", ctypes.c_uint64 * 6),
        ("_trailing_pad", ctypes.c_uint8 * 48),
    ]


class Rl6RowMeta(ctypes.Structure):
    _fields_ = [
        ("connection_epoch", ctypes.c_uint64),
        ("receipt_id", ctypes.c_uint64),
        ("episode_key", ctypes.c_uint64),
        ("snapshot_id", ctypes.c_uint64),
        ("next_snapshot_id", ctypes.c_uint64),
        ("control_token", ctypes.c_uint64),
        ("policy_version", ctypes.c_uint64),
        ("step_index", ctypes.c_uint32),
        ("action_index", ctypes.c_uint32),
        ("generation", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("next_flags", ctypes.c_uint32),
        ("entity_count", ctypes.c_uint16),
        ("action_count", ctypes.c_uint16),
        ("catalog_len", ctypes.c_uint16),
        ("outcome_class", ctypes.c_uint16),
        ("arm", ctypes.c_uint8),
        ("ascension", ctypes.c_uint8),
        ("commit_status", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("floor", ctypes.c_int32),
        ("bosses_cleared", ctypes.c_int32),
        ("old_logp", ctypes.c_float),
        ("value", ctypes.c_float),
        ("reward", ctypes.c_float),
        ("hp_target", ctypes.c_float),
        ("weight", ctypes.c_float),
        ("source_shard", ctypes.c_uint32),
        ("_reserved", ctypes.c_uint32 * 3),
        ("_trailing_pad", ctypes.c_uint8 * 56),
    ]


class Rl6ChunkDescriptor(ctypes.Structure):
    _fields_ = [
        ("chunk_id", ctypes.c_uint64),
        ("episode_key", ctypes.c_uint64),
        ("policy_version", ctypes.c_uint64),
        ("first_step", ctypes.c_uint64),
        ("created_ns", ctypes.c_uint64),
        ("successor_snapshot_id", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("descriptor_crc32", ctypes.c_uint32),
        ("source_shard", ctypes.c_uint32),
        ("row_offsets", ctypes.c_uint64 * RL6_MAX_CHUNK_ROWS),
        ("row_generations", ctypes.c_uint32 * RL6_MAX_CHUNK_ROWS),
        ("row_total_bytes", ctypes.c_uint32 * RL6_MAX_CHUNK_ROWS),
        ("boundary_probs", ctypes.c_float * RL6_OUTCOME_CLASSES),
        ("bootstrap_value", ctypes.c_float),
        ("episode_id", ctypes.c_char * 64),
        ("_trailing_pad", ctypes.c_uint8 * 40),
    ]


def _page_min_offset(descriptors: Any, count: int) -> int:
    """Scan all live offsets, excluding unused slots and stale page entries."""
    stride = ctypes.sizeof(Rl6ChunkDescriptor)
    lengths = np.ndarray((count,), dtype=np.uint32, buffer=descriptors,
                         offset=Rl6ChunkDescriptor.row_count.offset, strides=(stride,))
    if not count or lengths.min() == 0 or lengths.max() > RL6_MAX_CHUNK_ROWS:
        raise Rl6RunnerError("rl6_shm_invalid_chunk_length")
    offsets = np.ndarray((count, RL6_MAX_CHUNK_ROWS), dtype=np.uint64,
                         buffer=descriptors, offset=Rl6ChunkDescriptor.row_offsets.offset,
                         strides=(stride, ctypes.sizeof(ctypes.c_uint64)))
    valid = np.arange(RL6_MAX_CHUNK_ROWS) < lengths[:, None]
    return int(offsets.min(where=valid, initial=np.iinfo(np.uint64).max))


class Rl6DenseBatchPtrs(ctypes.Structure):
    _fields_ = [
        ("entity_kind", ctypes.c_void_p),
        ("entity_def", ctypes.c_void_p),
        ("entity_zone", ctypes.c_void_p),
        ("entity_flags", ctypes.c_void_p),
        ("entity_nums", ctypes.c_void_p),
        ("entity_num_mask", ctypes.c_void_p),
        ("scene_valid", ctypes.c_void_p),
        ("entity_pos", ctypes.c_void_p),
        ("pos_mask", ctypes.c_void_p),
        ("global_nums", ctypes.c_void_p),
        ("global_mask", ctypes.c_void_p),
        ("action_kind", ctypes.c_void_p),
        ("action_src_idx", ctypes.c_void_p),
        ("action_dst_idx", ctypes.c_void_p),
        ("action_nums", ctypes.c_void_p),
        ("action_num_mask", ctypes.c_void_p),
        ("action_valid", ctypes.c_void_p),
        ("floor", ctypes.c_void_p),
        ("bosses_cleared", ctypes.c_void_p),
        ("ascension", ctypes.c_void_p),
    ]


class Rl6ExtractedRowPtrs(ctypes.Structure):
    _fields_ = [
        ("step", ctypes.c_void_p),
        ("action", ctypes.c_void_p),
        ("old_logp", ctypes.c_void_p),
        ("reward", ctypes.c_void_p),
        ("value", ctypes.c_void_p),
        ("hp_target", ctypes.c_void_p),
        ("weight", ctypes.c_void_p),
        ("outcome_class", ctypes.c_void_p),
        ("ascension", ctypes.c_void_p),
        ("policy_version", ctypes.c_void_p),
        ("flags", ctypes.c_void_p),
        ("entity_count", ctypes.c_void_p),
        ("action_count", ctypes.c_void_p),
        ("snapshot_id", ctypes.c_void_p),
        ("next_snapshot_id", ctypes.c_void_p),
        ("outcome_probs", ctypes.c_void_p),
        ("row_offsets", ctypes.c_void_p),
        ("row_generations", ctypes.c_void_p),
    ]


_LIBRARY_LOCK = threading.Lock()
_CONFIGURED_LIBRARY: ctypes.CDLL | None = None


def shm_reader_lib() -> ctypes.CDLL:
    """Load and configure the ctypes prototype for ``_rl6_native``."""
    global _CONFIGURED_LIBRARY
    with _LIBRARY_LOCK:
        if _CONFIGURED_LIBRARY is not None:
            return _CONFIGURED_LIBRARY
        lib = load_native_library()
        lib.rl6_shm_reader_open.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_char_p, ctypes.c_size_t]
        lib.rl6_shm_reader_open.restype = ctypes.c_void_p
        lib.rl6_shm_reader_open_ex.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        lib.rl6_shm_reader_open_ex.restype = ctypes.c_void_p
        lib.rl6_shm_reader_poll_chunks.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
            ctypes.POINTER(Rl6ChunkDescriptor), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32)]
        lib.rl6_shm_reader_poll_chunks.restype = ctypes.c_int32
        lib.rl6_shm_reader_extract_chunk_rows.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(Rl6ChunkDescriptor),
            ctypes.c_int32, ctypes.POINTER(Rl6ExtractedRowPtrs)]
        lib.rl6_shm_reader_extract_chunk_rows.restype = ctypes.c_int32
        lib.rl6_shm_reader_gather_microbatch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.POINTER(Rl6DenseBatchPtrs), ctypes.c_int32]
        lib.rl6_shm_reader_gather_microbatch.restype = ctypes.c_int32
        lib.rl6_shm_reader_advance_consumed.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        lib.rl6_shm_reader_advance_consumed.restype = ctypes.c_int32
        lib.rl6_shm_reader_close.argtypes = [ctypes.c_void_p]
        lib.rl6_shm_reader_close.restype = None
        lib.rl6_shm_reader_chunk_crc32.argtypes = [
            ctypes.POINTER(Rl6ChunkDescriptor)]
        lib.rl6_shm_reader_chunk_crc32.restype = ctypes.c_uint32
        lib.rl6_shm_reader_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.rl6_shm_reader_crc32.restype = ctypes.c_uint32
        lib.rl6_shm_reader_last_error.argtypes = [ctypes.c_void_p]
        lib.rl6_shm_reader_last_error.restype = ctypes.c_char_p
        _CONFIGURED_LIBRARY = lib
        return lib


def descriptor_episode_id(descriptor: Rl6ChunkDescriptor) -> str:
    """Decode the NUL-terminated exact trajectory id from a descriptor."""
    offset = Rl6ChunkDescriptor.episode_id.offset
    raw = ctypes.string_at(ctypes.addressof(descriptor) + offset, 64)
    raw = raw.split(b"\0", 1)[0]
    return raw.decode("utf-8", errors="replace")


def descriptor_crc32(descriptor: Rl6ChunkDescriptor) -> int:
    """IEEE CRC-32 matching ``rl6_shm_reader_chunk_crc32`` / Track A."""
    return int(shm_reader_lib().rl6_shm_reader_chunk_crc32(ctypes.byref(descriptor)))


def descriptor_bytes(descriptor: Rl6ChunkDescriptor) -> bytes:
    return ctypes.string_at(ctypes.addressof(descriptor),
                           ctypes.sizeof(Rl6ChunkDescriptor))


def descriptor_from_bytes(raw: bytes) -> Rl6ChunkDescriptor:
    if len(raw) != ctypes.sizeof(Rl6ChunkDescriptor):
        raise Rl6RunnerError("rl6_shm_descriptor_size_mismatch",
                             f"{len(raw)}!={ctypes.sizeof(Rl6ChunkDescriptor)}")
    return Rl6ChunkDescriptor.from_buffer_copy(raw)


@dataclass(frozen=True)
class Rl6ShmChunk:
    """One polled immutable chunk descriptor plus its ring sequence number."""

    seq: int
    descriptor: Rl6ChunkDescriptor
    episode_id: str

    @property
    def policy_version(self) -> int:
        return int(self.descriptor.policy_version)

    @property
    def row_count(self) -> int:
        return int(self.descriptor.row_count)

    @property
    def flags(self) -> int:
        return int(self.descriptor.flags)

    @property
    def terminal(self) -> bool:
        return bool(self.flags & RL6_CHUNK_FLAG_TERMINAL)

    @property
    def has_boundary(self) -> bool:
        return bool(self.flags & RL6_CHUNK_FLAG_HAS_BOUNDARY)


class Rl6ExtractedRows:
    """Flat NumPy arrays filled by one GIL-free C++ extract call."""

    __slots__ = (
        "rows", "step", "action", "old_logp", "reward", "value", "hp_target",
        "weight", "outcome_class", "ascension", "policy_version", "flags",
        "entity_count", "action_count", "snapshot_id", "next_snapshot_id",
        "outcome_probs", "row_offsets", "row_generations")

    def __init__(self, rows: int) -> None:
        self.rows = int(rows)
        n = int(rows)
        i64 = np.int64
        self.step = np.empty(n, dtype=i64)
        self.action = np.empty(n, dtype=i64)
        self.old_logp = np.empty(n, dtype=np.float32)
        self.reward = np.empty(n, dtype=np.float32)
        self.value = np.empty(n, dtype=np.float32)
        self.hp_target = np.empty(n, dtype=np.float32)
        self.weight = np.empty(n, dtype=np.float32)
        self.outcome_class = np.empty(n, dtype=i64)
        self.ascension = np.empty(n, dtype=i64)
        self.policy_version = np.empty(n, dtype=i64)
        self.flags = np.empty(n, dtype=i64)
        self.entity_count = np.empty(n, dtype=i64)
        self.action_count = np.empty(n, dtype=i64)
        self.snapshot_id = np.empty(n, dtype=i64)
        self.next_snapshot_id = np.empty(n, dtype=i64)
        self.outcome_probs = np.empty((n, RL6_OUTCOME_CLASSES), dtype=np.float32)
        self.row_offsets = np.empty(n, dtype=i64)
        self.row_generations = np.empty(n, dtype=np.uint32)

    def ptrs(self) -> Rl6ExtractedRowPtrs:
        ptrs = Rl6ExtractedRowPtrs()
        for name in Rl6ExtractedRowPtrs._fields_:
            array = getattr(self, name[0])
            setattr(ptrs, name[0], int(array.ctypes.data))
        return ptrs


class Rl6ShmDerivedStep:
    """Derived supervision arrays in the exact ``Rl6ShardDataset`` row order."""

    __slots__ = (
        "rows", "gather", "trajectory_ids", "steps", "actions", "old_logp",
        "weights", "reward", "value", "advantages", "outcome_advantages",
        "outcome_adv", "outcome_classes", "outcome_soft", "hp_targets",
        "hp_valid", "terminal", "combat", "problem", "save_start",
        "policy_versions", "flags", "ascension", "entity_counts",
        "action_counts", "snapshot_ids", "next_snapshot_ids", "row_offsets",
        "row_generations", "chunk_labels", "advantage_stats",
        "sample_weights", "chunks_consumed", "stale_chunks_dropped")

    def __init__(self, **kwargs: Any) -> None:
        for name in self.__slots__:
            setattr(self, name, kwargs.get(name))


@dataclass
class Rl6ShmStepPlan:
    """Compact deterministic microbatch plan for one SHM optimizer step."""

    step: int
    epoch: int
    seed: int
    rank: int
    world_size: int
    chunks: tuple[Rl6ShmChunk, ...]
    derived: Rl6ShmDerivedStep
    groups: tuple[tuple[int, ...], ...]
    microbatch_shapes: tuple[tuple[int, int], ...]
    dropped_tail_rows: int
    local_len: int
    use_balanced: bool
    loss_problem_weight: float
    has_problem_rows: bool
    consumed_seq: int
    consumed_rows_end: int
    advantage_stats: dict[str, Any] = field(default_factory=dict)
    fresh_seqs: tuple[int, ...] = ()
    poll_ms: float = 0.0
    derive_ms: float = 0.0
    stale_dropped: int = 0

    @property
    def total_rows(self) -> int:
        return self.derived.rows

    @property
    def rows_per_rank(self) -> int:
        return sum(len(group) for group in self.groups)

    def microbatch_shape_labels(self) -> list[str]:
        return [f"{scene}x{action}" for scene, action in self.microbatch_shapes]

    @property
    def descriptors(self) -> tuple[Rl6ChunkDescriptor, ...]:
        return tuple(chunk.descriptor for chunk in self.chunks)

    @property
    def advantages(self) -> np.ndarray:
        return self.derived.advantages

    @property
    def outcome_adv(self) -> np.ndarray:
        return self.derived.outcome_adv

    @property
    def outcome_advantages(self) -> np.ndarray:
        return self.derived.outcome_advantages

    @property
    def outcome_soft(self) -> np.ndarray:
        return self.derived.outcome_soft

    @property
    def hp_targets(self) -> np.ndarray:
        return self.derived.hp_targets

    @property
    def hp_valid(self) -> np.ndarray:
        return self.derived.hp_valid

    @property
    def weights(self) -> np.ndarray:
        return self.derived.weights

    @property
    def old_logp(self) -> np.ndarray:
        return self.derived.old_logp

    @property
    def steps(self) -> np.ndarray:
        return self.derived.steps

    @property
    def actions(self) -> np.ndarray:
        return self.derived.actions

    @property
    def terminal(self) -> np.ndarray:
        return self.derived.terminal

    @property
    def combat(self) -> np.ndarray:
        return self.derived.combat

    @property
    def outcome_classes(self) -> np.ndarray:
        return self.derived.outcome_classes

    @property
    def policy_versions(self) -> np.ndarray:
        return self.derived.policy_versions

    @property
    def problems(self) -> np.ndarray:
        return self.derived.problem

    @property
    def sample_weights(self) -> np.ndarray | None:
        return self.derived.sample_weights

    @property
    def entity_counts(self) -> np.ndarray:
        return self.derived.entity_counts

    @property
    def action_counts(self) -> np.ndarray:
        return self.derived.action_counts

    @property
    def row_offsets(self) -> np.ndarray:
        return self.derived.row_offsets

    @property
    def row_generations(self) -> np.ndarray:
        return self.derived.row_generations


@dataclass
class Rl6ShmPrefetch:
    """Handle for one background microbatch gather of a step plan."""

    plan: Rl6ShmStepPlan | None
    slot_id: int
    thread: threading.Thread
    batches: list[Rl6TrainingBatch] | None = None
    error: BaseException | None = None
    gather_ms: float = 0.0
    derive_ms: float = 0.0
    poll_ms: float = 0.0
    shapes: tuple[tuple[int, int], ...] = ()
    consumed: bool = False
    waited: bool = False

    def wait(self) -> list[Rl6TrainingBatch]:
        if not self.waited:
            self.thread.join()
            self.waited = True
        if self.error is not None:
            raise self.error
        if self.batches is None:
            raise Rl6RunnerError("rl6_shm_prefetch_no_batches")
        return self.batches


class _MicrobatchBuffers:
    """Reusable pinned host tensors for one microbatch slot position."""

    __slots__ = ("key", "tensors", "arrays", "batch", "ptrs")

    def __init__(self, rows: int, scene_len: int, action_len: int, *,
                 pin_memory: bool) -> None:
        self.key = (int(rows), int(scene_len), int(action_len))
        rows_i = int(rows)
        s = int(scene_len)
        a = int(action_len)

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
            if pin_memory and torch.cuda.is_available():
                return torch.empty(shape, dtype=dtype, pin_memory=True)
            return torch.empty(shape, dtype=dtype)

        tensors: dict[str, Tensor] = {
            "entity_kind": make((rows_i, s), torch.int64),
            "entity_def": make((rows_i, s), torch.int64),
            "entity_zone": make((rows_i, s), torch.int64),
            "entity_flags": make((rows_i, s), torch.int64),
            "entity_nums": make((rows_i, s, RL6_ENTITY_NUM_DIM), torch.float32),
            "entity_num_mask": make((rows_i, s, RL6_ENTITY_NUM_DIM), torch.int8),
            "scene_valid": make((rows_i, s), torch.bool),
            "entity_pos": make((rows_i, s), torch.int64),
            "pos_mask": make((rows_i, s), torch.bool),
            "global_nums": make((rows_i, RL6_GLOBAL_NUM_DIM), torch.float32),
            "global_mask": make((rows_i, RL6_GLOBAL_NUM_DIM), torch.int8),
            "action_kind": make((rows_i, a), torch.int64),
            "action_src_idx": make((rows_i, a), torch.int64),
            "action_dst_idx": make((rows_i, a), torch.int64),
            "action_nums": make((rows_i, a, RL6_ACTION_NUM_DIM), torch.float32),
            "action_num_mask": make((rows_i, a, RL6_ACTION_NUM_DIM), torch.int8),
            "action_valid": make((rows_i, a), torch.bool),
            "floor": make((rows_i,), torch.int64),
            "bosses_cleared": make((rows_i,), torch.int64),
            "ascension": make((rows_i,), torch.int64),
        }
        arrays = {name: tensor.numpy() for name, tensor in tensors.items()}
        ptrs = Rl6DenseBatchPtrs()
        for field_name, _kind in Rl6DenseBatchPtrs._fields_:
            setattr(ptrs, field_name, int(arrays[field_name].ctypes.data))
        self.tensors = tensors
        self.arrays = arrays
        self.batch = Rl6GpuBatch(
            entity_kind=tensors["entity_kind"],
            entity_def=tensors["entity_def"],
            entity_zone=tensors["entity_zone"],
            entity_flags=tensors["entity_flags"],
            entity_nums=tensors["entity_nums"],
            entity_num_mask=tensors["entity_num_mask"],
            scene_valid=tensors["scene_valid"],
            entity_pos=tensors["entity_pos"],
            pos_mask=tensors["pos_mask"],
            global_nums=tensors["global_nums"],
            global_mask=tensors["global_mask"],
            action_kind=tensors["action_kind"],
            action_src_idx=tensors["action_src_idx"],
            action_dst_idx=tensors["action_dst_idx"],
            action_nums=tensors["action_nums"],
            action_num_mask=tensors["action_num_mask"],
            action_valid=tensors["action_valid"],
            floor=tensors["floor"],
            bosses_cleared=tensors["bosses_cleared"],
            ascension=tensors["ascension"],
        )
        self.ptrs = ptrs


class _PinnedStepSlot:
    """One of the three pre-allocated pinned microbatch staging slots."""

    __slots__ = ("slot_id", "microbuffers", "plan_step", "in_use")

    def __init__(self, slot_id: int) -> None:
        self.slot_id = int(slot_id)
        self.microbuffers: list[_MicrobatchBuffers | None] = []
        self.plan_step = -1
        self.in_use = False

    def buffer(self, index: int, rows: int, scene_len: int, action_len: int, *,
               pin_memory: bool) -> _MicrobatchBuffers:
        while len(self.microbuffers) <= index:
            self.microbuffers.append(None)
        current = self.microbuffers[index]
        key = (int(rows), int(scene_len), int(action_len))
        if current is None or current.key != key:
            current = _MicrobatchBuffers(rows, scene_len, action_len,
                                         pin_memory=pin_memory)
            self.microbuffers[index] = current
        return current


def _group_short_scenes_arrays(local: Sequence[int], rows_per_step: int,
                               entity_counts: np.ndarray,
                               action_counts: np.ndarray, *,
                               action_bucket_8: bool) -> np.ndarray:
    """Array-backed exact mirror of ``Rl6ShardDataset.group_short_scenes``."""
    indices = np.asarray(local, dtype=np.int64).reshape(-1, rows_per_step)
    scenes = np.maximum(entity_counts[indices], 1)
    actions = np.maximum(action_counts[indices], 1)
    tier = np.where(scenes <= 31, 0, np.where(scenes <= 48, 1, 2))
    if action_bucket_8:
        action_tier = np.where(
            actions <= 8, 0, np.where(actions <= 16, 1, 2)).astype(np.int64)
    else:
        action_tier = (actions > 16).astype(np.int64)
    order = np.lexsort((action_tier, tier), axis=1)
    return np.take_along_axis(indices, order, axis=1).ravel()


def _sort_indices_by_bucket_arrays(indices: Sequence[int],
                                   entity_counts: np.ndarray,
                                   action_counts: np.ndarray,
                                   bucket_spec: BucketSpec) -> np.ndarray:
    """Stable bucket sort using row entity/action counts (no wire decode)."""
    selected = np.asarray(indices, dtype=np.int64)
    spec = bucket_spec
    if spec.scene and spec.scene[0] == 31:
        spec = BucketSpec(scene=spec.scene[1:], action=spec.action)
    counts = np.stack((np.maximum(entity_counts[selected], 1),
                       np.maximum(action_counts[selected], 1)), axis=1)
    keys = []
    for width, buckets in zip(counts.T, (spec.scene, spec.action), strict=True):
        bounds = np.asarray(buckets)
        slots = np.searchsorted(bounds, width).clip(max=len(bounds) - 1)
        keys.append(np.maximum(width, bounds[slots]))
    return selected[np.lexsort((keys[1], keys[0]))]


class Rl6ShmChunkSource:
    """Read-only SHM chunk source implementing the R20 learner ingest path."""

    def __init__(self, shm_name: str, *,
                 rank: int = 0, world_size: int = 1,
                 advantage: Rl6AdvantageConfig | None = None,
                 model_config: Rl6ModelConfig | None = None,
                 bucket_spec: BucketSpec | None = None,
                 microbatch_rows: int = 2048,
                 grad_accum_steps: int = 16,
                 step_rows: int | None = None,
                 action_bucket_8: bool = False,
                 short_scenes: bool = True,
                 compiled: bool = True,
                 problem_replay_weight: float = 1.5,
                 max_policy_lag: int = 6,
                 schema_hash_u64: int | None = None,
                 encoder_sha_u64: int | None = None,
                 allow_consume_ack: bool | None = None,
                 require_committed: bool = True,
                 staging_slots: int = 3,
                 gather_threads: int = 4,
                 pin_memory: bool | None = None,
                 current_policy_version: int = 0,
                 rows_per_step: int | None = None) -> None:
        if not isinstance(shm_name, str) or not shm_name.strip():
            raise Rl6RunnerError("rl6_shm_name_required")
        if type(rank) is not int or type(world_size) is not int or world_size < 1 \
                or not 0 <= rank < world_size:
            raise Rl6RunnerError("rl6_shm_invalid_rank")
        if type(microbatch_rows) is not int or microbatch_rows <= 0:
            raise Rl6RunnerError("rl6_shm_invalid_microbatch_rows")
        if type(grad_accum_steps) is not int or grad_accum_steps < 1:
            raise Rl6RunnerError("rl6_shm_invalid_grad_accum_steps")
        if type(staging_slots) is not int or staging_slots < 1:
            raise Rl6RunnerError("rl6_shm_invalid_staging_slots")
        if type(max_policy_lag) is not int or max_policy_lag < 0:
            raise Rl6RunnerError("rl6_shm_invalid_max_policy_lag")
        if not math.isfinite(problem_replay_weight) or problem_replay_weight <= 0:
            raise Rl6RunnerError("rl6_shm_invalid_problem_replay_weight")
        self.shm_name = shm_name
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.advantage_config = advantage or Rl6AdvantageConfig()
        self.model_config = model_config or Rl6ModelConfig.mfast_256()
        if bucket_spec is None:
            scene = ((31, 48, 64, 96, 128, 192, 256) if short_scenes
                     else (48, 64, 96, 128, 192, 256))
            action = ((8, 16, 32, 64) if action_bucket_8
                      else (16, 32, 64))
            bucket_spec = BucketSpec(scene=scene, action=action)
        self.bucket_spec = bucket_spec
        self.microbatch_rows = int(microbatch_rows)
        self.grad_accum_steps = int(grad_accum_steps)
        self.action_bucket_8 = bool(action_bucket_8)
        self.short_scenes = bool(short_scenes)
        self.compiled = bool(compiled)
        self.problem_replay_weight = float(problem_replay_weight)
        self.max_policy_lag = int(max_policy_lag)
        self.require_committed = bool(require_committed)
        self.gather_threads = int(gather_threads)
        self.pin_memory = (bool(torch.cuda.is_available())
                           if pin_memory is None else bool(pin_memory))
        self.schema_hash_u64 = (int(schema.SCHEMA_HASH_U64)
                                if schema_hash_u64 is None
                                else int(schema_hash_u64))
        self.encoder_sha_u64 = (int(schema.ENCODER_SHA_U64)
                                if encoder_sha_u64 is None
                                else int(encoder_sha_u64))
        self.allow_consume_ack = (self.rank == 0
                                  if allow_consume_ack is None
                                  else bool(allow_consume_ack))
        if rows_per_step is not None and step_rows is None:
            step_rows = int(rows_per_step)
        self.current_policy_version = int(current_policy_version)
        self.step_rows_global = int(
            step_rows if step_rows is not None
            else self.microbatch_rows * self.grad_accum_steps * self.world_size)
        if self.step_rows_global <= 0:
            raise Rl6RunnerError("rl6_shm_invalid_step_rows")
        self.rows_per_step_local = self.microbatch_rows * self.grad_accum_steps
        self._lib = shm_reader_lib()
        self._lock = threading.RLock()
        self._diag_lock = threading.Lock()
        err = ctypes.create_string_buffer(1024)
        name_bytes = self.shm_name.encode("utf-8")
        if self.allow_consume_ack:
            handle = self._lib.rl6_shm_reader_open_ex(
                name_bytes, self.schema_hash_u64, self.encoder_sha_u64, 1,
                err, ctypes.sizeof(err))
        else:
            handle = self._lib.rl6_shm_reader_open(
                name_bytes, self.schema_hash_u64, self.encoder_sha_u64,
                err, ctypes.sizeof(err))
        if not handle:
            message = err.value.decode("utf-8", errors="replace")
            raise Rl6RunnerError("rl6_shm_reader_open_failed",
                                 message or self.shm_name)
        self._handle = ctypes.c_void_p(handle)
        self._closed = False
        self._next_poll_seq = 1
        self._expired_rows = 0
        self._future_rows = 0
        self._selected_rows = 0
        self._pending_fresh: list[Rl6ShmChunk] = []
        self._pending_rows = 0
        self._examined_max_end = 0
        self._last_consumed_seq = 0
        self._last_safe_tail = 0
        self._staging_pool = [_PinnedStepSlot(i)
                              for i in range(int(staging_slots))]
        self._active_slots: set[int] = set()
        self._poll_buffers = (Rl6ChunkDescriptor * 4096)()
        self._diagnostics = {
            "shm_poll_ms": 0.0,
            "shm_derive_ms": 0.0,
            "shm_gather_ms": 0.0,
            "shm_chunks_consumed": 0,
            "shm_stale_chunks_dropped": 0,
            "shm_microbatch_shapes": [],
            "shm_rank_skew_ms": 0.0,
        }
        self._last_step_stats: dict[str, Any] = {
            "shm_poll_ms": 0.0, "shm_derive_ms": 0.0,
            "shm_gather_ms": 0.0, "shm_chunks_consumed": 0,
            "shm_stale_chunks_dropped": 0, "shm_microbatch_shapes": [],
            "shm_rank_skew_ms": 0.0}
        self._last_plan: Rl6ShmStepPlan | None = None
        self._last_extract: tuple[tuple[Rl6ShmChunk, ...], Rl6ExtractedRows] | None = None

    # -- lifecycle ------------------------------------------------------
    @property
    def handle(self) -> ctypes.c_void_p:
        return self._handle

    @property
    def staging_slots(self) -> int:
        return len(self._staging_pool)

    @property
    def staging_pool_size(self) -> int:
        return len(self._staging_pool)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._handle is not None:
                for slot in self._staging_pool:
                    slot.microbuffers.clear()
                self._lib.rl6_shm_reader_close(self._handle)
                self._handle = ctypes.c_void_p(None)

    def __enter__(self) -> Rl6ShmChunkSource:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _error_text(self) -> str:
        raw = self._lib.rl6_shm_reader_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _raise(self, code: str, default: str) -> None:
        detail = self._error_text() or default
        raise Rl6RunnerError(code, detail)

    # -- diagnostics ----------------------------------------------------
    def _add_diag(self, *, poll_ms: float = 0.0, derive_ms: float = 0.0,
                  gather_ms: float = 0.0, chunks: int = 0,
                  stale: int = 0) -> None:
        with self._diag_lock:
            self._diagnostics["shm_poll_ms"] += float(poll_ms)
            self._diagnostics["shm_derive_ms"] += float(derive_ms)
            self._diagnostics["shm_gather_ms"] += float(gather_ms)
            self._diagnostics["shm_chunks_consumed"] += int(chunks)
            self._diagnostics["shm_stale_chunks_dropped"] += int(stale)

    def _record_step_stats(self, *, poll_ms: float, derive_ms: float,
                           gather_ms: float, chunks: int, stale: int,
                           shapes: Sequence[tuple[int, int]],
                           rank_skew_ms: float | None = None) -> None:
        labels = [f"{int(s)}x{int(a)}" for s, a in shapes]
        with self._diag_lock:
            skew = (float(self._diagnostics["shm_rank_skew_ms"])
                    if rank_skew_ms is None else float(rank_skew_ms))
            self._diagnostics["shm_microbatch_shapes"] = list(labels)
            self._diagnostics["shm_rank_skew_ms"] = skew
            self._last_step_stats = {
                "shm_poll_ms": float(poll_ms),
                "shm_derive_ms": float(derive_ms),
                "shm_gather_ms": float(gather_ms),
                "shm_chunks_consumed": int(chunks),
                "shm_stale_chunks_dropped": int(stale),
                "shm_microbatch_shapes": list(labels),
                "shm_microbatch_shape_counts": _shape_counts(labels),
                "shm_rank_skew_ms": skew,
            }

    def note_stale_dropped(self, count: int) -> None:
        if int(count) > 0:
            self._add_diag(stale=int(count))

    def set_rank_skew_ms(self, value: float) -> None:
        with self._diag_lock:
            self._diagnostics["shm_rank_skew_ms"] = float(value)
            self._last_step_stats["shm_rank_skew_ms"] = float(value)

    def diagnostics(self) -> dict[str, Any]:
        with self._diag_lock:
            result = dict(self._diagnostics)
            # Only the polling rank owns these counters. A partial poll can
            # age out before the next step, without ever creating a plan.
            result.update(expired_rows=self._expired_rows,
                          future_rows=self._future_rows,
                          selected_rows=self._selected_rows,
                          pending_rows=self._pending_rows)
            result["shm_microbatch_shapes"] = list(
                self._diagnostics["shm_microbatch_shapes"])
            result["last_step"] = dict(self._last_step_stats)
            return result

    def last_step_stats(self) -> dict[str, Any]:
        with self._diag_lock:
            result = dict(self._last_step_stats)
            result["shm_microbatch_shapes"] = list(
                self._last_step_stats["shm_microbatch_shapes"])
            return result

    # -- low-level C++ calls -------------------------------------------
    def poll_chunks(self, from_seq: int | None = None,
                    max_chunks: int = 4096
                    ) -> tuple[list[Rl6ShmChunk], int, int]:
        """Poll descriptors; returns ``(chunks, write_seq, state)``."""
        if self._closed:
            raise Rl6RunnerError("rl6_shm_reader_closed")
        start = self._next_poll_seq if from_seq is None else int(from_seq)
        if max_chunks <= 0 or max_chunks > 4096:
            raise Rl6RunnerError("rl6_shm_invalid_poll_max_chunks",
                                 repr(max_chunks))
        began = time.perf_counter()
        out_write = ctypes.c_uint64(0)
        out_state = ctypes.c_uint32(0)
        with self._lock:
            count = int(self._lib.rl6_shm_reader_poll_chunks(
                self._handle, ctypes.c_uint64(max(0, start)),
                ctypes.c_int32(max_chunks), self._poll_buffers,
                ctypes.byref(out_write), ctypes.byref(out_state)))
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        if count < 0:
            self._raise("rl6_shm_poll_failed", f"code={count}")
        self._add_diag(poll_ms=elapsed_ms)
        chunks: list[Rl6ShmChunk] = []
        base_seq = max(1, int(start))
        for index in range(count):
            descriptor = Rl6ChunkDescriptor.from_buffer_copy(
                self._poll_buffers[index])
            seq = base_seq + index
            episode_id = descriptor_episode_id(descriptor)
            if not episode_id:
                episode_id = f"chunk-{descriptor.chunk_id or seq}"
            chunks.append(Rl6ShmChunk(seq=seq, descriptor=descriptor,
                                      episode_id=episode_id))
        return chunks, int(out_write.value), int(out_state.value)

    @property
    def last_plan(self) -> Rl6ShmStepPlan | None:
        return self._last_plan

    def extract_chunks(
            self, chunks: Sequence[Rl6ShmChunk], *,
            descriptor_array: Any | None = None
    ) -> tuple[Rl6ExtractedRows, float]:
        """Extract all rows of ``chunks`` in ONE GIL-free parallel C++ call."""
        if self._closed:
            raise Rl6RunnerError("rl6_shm_reader_closed")
        if not chunks:
            raise Rl6RunnerError("rl6_shm_empty_chunks")
        total_rows = 0
        if descriptor_array is None:
            descriptor_array = (Rl6ChunkDescriptor * len(chunks))()
            desc_size = ctypes.sizeof(Rl6ChunkDescriptor)
            base_addr = ctypes.addressof(descriptor_array)
            for index, chunk in enumerate(chunks):
                if chunk.row_count < 1 or chunk.row_count > RL6_MAX_CHUNK_ROWS:
                    raise Rl6RunnerError("rl6_shm_chunk_invalid_row_count",
                                         f"{chunk.seq}:{chunk.row_count}")
                total_rows += chunk.row_count
                ctypes.memmove(base_addr + index * desc_size,
                               ctypes.addressof(chunk.descriptor),
                               desc_size)
        else:
            for chunk in chunks:
                if chunk.row_count < 1 or chunk.row_count > RL6_MAX_CHUNK_ROWS:
                    raise Rl6RunnerError("rl6_shm_chunk_invalid_row_count",
                                         f"{chunk.seq}:{chunk.row_count}")
                total_rows += chunk.row_count
        extracted = Rl6ExtractedRows(total_rows)
        ptrs = extracted.ptrs()
        began = time.perf_counter()
        with self._lock:
            rc = int(self._lib.rl6_shm_reader_extract_chunk_rows(
                self._handle, descriptor_array, ctypes.c_int32(len(chunks)),
                ctypes.byref(ptrs)))
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        if rc < 0 or rc != total_rows:
            self._raise("rl6_shm_extract_failed", f"code={rc}")
        self._add_diag(derive_ms=elapsed_ms)
        self._last_extract = (tuple(chunks), extracted)
        return extracted, elapsed_ms

    def extract_chunk_rows(self, chunks: Sequence[Rl6ShmChunk]
                           ) -> tuple[Rl6ExtractedRows, float]:
        """Alias of :meth:`extract_chunks` (one GIL-free C++ call)."""
        return self.extract_chunks(chunks)

    # -- exact derivation ----------------------------------------------
    def derive_step(self, chunks: Sequence[Rl6ShmChunk],
                    extracted: Rl6ExtractedRows, *,
                    require_committed: bool | None = None
                    ) -> tuple[Rl6ShmDerivedStep, float]:
        """Run the shared vectorised GAE/lambda/B2 target derivation."""
        committed = (self.require_committed
                     if require_committed is None else bool(require_committed))
        began = time.perf_counter()
        total_rows = extracted.rows
        # Validate every chunk's terminal/boundary contract before deriving.
        boundary_rows: list[np.ndarray] = []
        boundary_chunk_refs: list[Rl6ShmChunk] = []
        boundary_slots_raw = np.full(total_rows, -1, dtype=np.int64)
        all_bootstrap_value: list[float | None] = [None] * total_rows
        all_has_snapshot = np.zeros(total_rows, dtype=bool)
        row_cursor = 0
        chunk_seqs = np.empty(total_rows, dtype=np.int64)
        raw_flags = extracted.flags
        raw_terminal = (raw_flags & RL6_ROW_FLAG_TERMINAL) != 0
        for chunk in chunks:
            count = chunk.row_count
            start = row_cursor
            stop = start + count
            chunk_seqs[start:stop] = chunk.seq
            descriptor = chunk.descriptor
            terminal = chunk.terminal
            has_boundary = chunk.has_boundary
            if terminal and has_boundary:
                raise Rl6RunnerError(
                    "rl6_shm_chunk_terminal_boundary_conflict",
                    f"{chunk.episode_id}:{chunk.seq}")
            if not terminal and not has_boundary:
                raise Rl6RunnerError(
                    "rl6_shm_chunk_missing_boundary",
                    f"{chunk.episode_id}:{chunk.seq}")
            if bool(raw_terminal[stop - 1]) != terminal:
                raise Rl6RunnerError(
                    "rl6_shm_chunk_terminal_flag_mismatch",
                    f"{chunk.episode_id}:{chunk.seq}")
            if has_boundary:
                probs = np.ctypeslib.as_array(descriptor.boundary_probs)
                slot = len(boundary_rows)
                boundary_rows.append(probs)
                boundary_chunk_refs.append(chunk)
                boundary_slots_raw[stop - 1] = slot
                bootstrap = float(descriptor.bootstrap_value)
                if not math.isfinite(bootstrap):
                    raise Rl6RunnerError(
                        "rl6_shm_invalid_bootstrap_value",
                        f"{chunk.episode_id}:{chunk.seq}")
                all_bootstrap_value[stop - 1] = bootstrap
                if (bool(chunk.flags & RL6_CHUNK_FLAG_HAS_SNAPSHOT)
                        and int(descriptor.successor_snapshot_id) != 0):
                    all_has_snapshot[stop - 1] = True
            row_cursor = stop
        if row_cursor != total_rows:
            raise Rl6RunnerError("rl6_shm_row_count_mismatch",
                                 f"{row_cursor}!={total_rows}")
        if boundary_rows:
            boundary_matrix = np.asarray(boundary_rows, dtype=np.float32)
            if (boundary_matrix.ndim != 2
                    or boundary_matrix.shape[1] != RL6_OUTCOME_CLASSES
                    or not bool(np.isfinite(boundary_matrix).all())
                    or float(boundary_matrix.min()) < 0.0
                    or float(np.abs(boundary_matrix.sum(axis=1) - 1.0).max()) > 1e-4):
                for bad_idx, bad_chunk in enumerate(boundary_chunk_refs):
                    row_p = boundary_matrix[bad_idx]
                    if (not bool(np.isfinite(row_p).all())
                            or float(row_p.min()) < 0.0
                            or abs(float(row_p.sum()) - 1.0) > 1e-4):
                        raise Rl6RunnerError(
                            "rl6_shm_invalid_boundary_probs",
                            f"{bad_chunk.episode_id}:{bad_chunk.seq}")
                raise Rl6RunnerError("rl6_shm_invalid_boundary_probs")
        else:
            boundary_matrix = np.zeros((0, RL6_OUTCOME_CLASSES),
                                       dtype=np.float32)
        # Group by exact trajectory id and sort by step (mirrors _derive()).
        grouped: dict[str, list[int]] = {}
        all_steps = extracted.step.tolist()
        cursor = 0
        for chunk in chunks:
            start = cursor
            stop = start + chunk.row_count
            cursor = stop
            entries = grouped.setdefault(chunk.episode_id, [])
            entries.extend(range(start, stop))
        for entries in grouped.values():
            entries.sort(key=all_steps.__getitem__)
        output_ids: list[int] = []
        for entries in grouped.values():
            output_ids.extend(entries)
        gather = np.asarray(output_ids, dtype=np.int64)
        flags = extracted.flags
        arr_steps = extracted.step[gather]
        arr_actions = extracted.action[gather]
        arr_old_logp = extracted.old_logp[gather].astype(np.float32, copy=False)
        arr_weights = extracted.weight[gather].astype(np.float64, copy=False)
        arr_reward = extracted.reward[gather]
        arr_value = extracted.value[gather]
        arr_policy_version = extracted.policy_version[gather]
        arr_flags = flags[gather]
        arr_terminal = (arr_flags & RL6_ROW_FLAG_TERMINAL) != 0
        arr_combat = (arr_flags & RL6_ROW_FLAG_COMBAT) != 0
        arr_problem = (arr_flags & RL6_ROW_FLAG_PROBLEM) != 0
        arr_save_start = (arr_flags & RL6_ROW_FLAG_SAVE_START) != 0
        arr_outcome_class = extracted.outcome_class[gather]
        arr_ascension = extracted.ascension[gather]
        arr_has_outcome = (flags & RL6_ROW_FLAG_HAS_OUTCOME) != 0
        arr_entity_count = extracted.entity_count[gather]
        arr_action_count = extracted.action_count[gather]
        arr_snapshot = extracted.snapshot_id[gather]
        arr_next_snapshot = extracted.next_snapshot_id[gather]
        arr_row_offsets = extracted.row_offsets[gather]
        arr_row_generations = extracted.row_generations[gather]
        outcome_matrix = extracted.outcome_probs
        arr_blended = np.empty(total_rows, dtype=np.float32)
        arr_outcome_adv = np.empty(total_rows, dtype=np.float32)
        arr_hp_targets = np.empty(total_rows, dtype=np.float32)
        arr_hp_valid = np.empty(total_rows, dtype=np.bool_)
        arr_soft = np.empty((total_rows, RL6_OUTCOME_CLASSES),
                            dtype=np.float32)
        raw_terminal = (flags & RL6_ROW_FLAG_TERMINAL) != 0
        raw_combat = (flags & RL6_ROW_FLAG_COMBAT) != 0
        _derive_binary_trajectories_arrays(
            self.advantage_config, committed, grouped, total_rows,
            all_steps=all_steps, all_rewards=extracted.reward,
            all_values=extracted.value, all_terminal=raw_terminal,
            all_combat=raw_combat, all_outcome_class=extracted.outcome_class,
            all_hp_target=extracted.hp_target,
            all_ascension=extracted.ascension,
            all_bootstrap_value=all_bootstrap_value,
            all_has_snapshot=all_has_snapshot,
            all_has_outcome=arr_has_outcome,
            outcome_matrix=outcome_matrix, boundary_matrix=boundary_matrix,
            all_boundary_slots=boundary_slots_raw, gather=gather,
            arr_blended=arr_blended, arr_outcome_adv=arr_outcome_adv,
            arr_hp_targets=arr_hp_targets, arr_hp_valid=arr_hp_valid,
            arr_soft=arr_soft)
        normalized, advantage_stats = normalize_advantages(
            torch.from_numpy(arr_blended), torch.from_numpy(arr_combat),
            self.advantage_config)
        arr_advantages = normalized.numpy().astype(np.float32, copy=True)
        # Row-level trajectory ids in derived order; the dict order is the
        # insertion order of first appearance.
        row_trajectory_ids: list[str] = []
        for trajectory, entries in grouped.items():
            row_trajectory_ids.extend([trajectory] * len(entries))
        derived = Rl6ShmDerivedStep(
            rows=total_rows, gather=gather,
            trajectory_ids=row_trajectory_ids,
            steps=arr_steps, actions=arr_actions, old_logp=arr_old_logp,
            weights=arr_weights, reward=arr_reward, value=arr_value,
            advantages=arr_advantages, outcome_advantages=arr_outcome_adv,
            outcome_adv=arr_outcome_adv,
            outcome_classes=arr_outcome_class,
            outcome_soft=arr_soft, hp_targets=arr_hp_targets,
            hp_valid=arr_hp_valid, terminal=arr_terminal,
            combat=arr_combat, problem=arr_problem,
            save_start=arr_save_start,
            policy_versions=arr_policy_version, flags=arr_flags,
            ascension=arr_ascension, entity_counts=arr_entity_count,
            action_counts=arr_action_count, snapshot_ids=arr_snapshot,
            next_snapshot_ids=arr_next_snapshot,
            row_offsets=arr_row_offsets,
            row_generations=arr_row_generations,
            chunk_labels=chunk_seqs[gather],
            advantage_stats=dict(advantage_stats),
            sample_weights=(
                np.where(arr_problem, self.problem_replay_weight, 1.0)
                .astype(np.float32, copy=False)
                if (not math.isclose(self.problem_replay_weight, 1.0)
                    and bool(arr_problem.any()))
                else None),
            chunks_consumed=len(chunks),
            stale_chunks_dropped=0)
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        self._add_diag(derive_ms=elapsed_ms)
        return derived, elapsed_ms

    # -- grouping & plan ------------------------------------------------
    def _bucket_shape(self, scene_len: int, action_len: int
                      ) -> tuple[int, int]:
        return (int(self.bucket_spec.scene_bucket(max(1, int(scene_len)))),
                int(self.bucket_spec.action_bucket(max(1, int(action_len)))))

    def _group_rows(self, derived: Rl6ShmDerivedStep, *, seed: int, step: int,
                    epoch: int, required_rows: int
                    ) -> tuple[list[list[int]], list[tuple[int, int]],
                               int, int, bool]:
        total_rows = derived.rows
        if total_rows < required_rows:
            raise Rl6RunnerError("rl6_shm_step_insufficient_rows",
                                 f"{total_rows}<{required_rows}")
        generator = torch.Generator().manual_seed(int(seed) + int(step) + int(epoch))
        permutation = torch.randperm(total_rows, generator=generator)
        shuffled = permutation.numpy()
        entity_counts = derived.entity_counts
        action_counts = derived.action_counts
        if (self.bucket_spec.scene[0] < 128
                and len(shuffled) > self.microbatch_rows):
            shuffled = _sort_indices_by_bucket_arrays(
                shuffled, entity_counts, action_counts, self.bucket_spec)
        local = shuffled[self.rank::self.world_size]
        if not len(local):
            local = shuffled
        rows_per_step = self.rows_per_step_local
        dropped_tail_rows = 0
        if (self.compiled
                and total_rows >= self.world_size * rows_per_step):
            static_full_rounds = total_rows // (self.world_size * rows_per_step)
            local_static = local[:static_full_rounds * rows_per_step]
            dropped_tail_rows = len(local) - len(local_static)
            if self.short_scenes and self.bucket_spec.scene[0] == 31:
                local_static = _group_short_scenes_arrays(
                    local_static, rows_per_step, entity_counts, action_counts,
                    action_bucket_8=self.action_bucket_8)
            rounds = static_full_rounds
            use_balanced = True
            if rounds > 1:
                # One SHM plan consumes one exact optimizer step; any extra
                # full-selected rows are reported as an accounted tail.
                extra = len(local_static) - rows_per_step
                local_static = local_static[:rows_per_step]
                dropped_tail_rows += extra
            matrix = local_static.reshape(self.grad_accum_steps, self.microbatch_rows)
            shapes = [self._bucket_shape(s, a) for s, a in zip(
                entity_counts[matrix].max(axis=1), action_counts[matrix].max(axis=1),
                strict=True)]
            return matrix.tolist(), shapes, dropped_tail_rows, len(local), use_balanced
        else:
            use_balanced = (total_rows >= self.world_size
                            and (self.world_size == 1 or self.microbatch_rows >= 2))
            common_microbatches = math.ceil(
                total_rows / (self.world_size * self.microbatch_rows))
            groups = []
            for micro in range(min(self.grad_accum_steps, common_microbatches)):
                begin = micro * len(local) // common_microbatches
                end = (micro + 1) * len(local) // common_microbatches
                groups.append([int(index) for index in local[begin:end]])
        shapes: list[tuple[int, int]] = []
        for group in groups:
            if group:
                group_index = np.asarray(group, dtype=np.int64)
                scene_len = int(entity_counts[group_index].max())
                action_len = int(action_counts[group_index].max())
                shapes.append(self._bucket_shape(scene_len, action_len))
            else:
                shapes.append((self.bucket_spec.scene[0],
                               self.bucket_spec.action[0]))
        return groups, shapes, dropped_tail_rows, len(local), use_balanced

    def _consume_poll_into_pending(
            self, *, current_policy_version: int, max_policy_lag: int,
            required_rows: int, stale_counter: list[int]
            ) -> tuple[int, int, int]:
        """Poll and append fresh chunks; returns ``(write_seq, state, polled)``."""
        chunks, write_seq, state = self.poll_chunks(self._next_poll_seq, 4096)
        cursor = self._next_poll_seq
        for chunk in chunks:
            lag = int(current_policy_version) - chunk.policy_version
            if lag < 0 or lag > int(max_policy_lag):
                stale_counter[0] += 1
                if lag < 0:
                    self._future_rows += chunk.row_count
                else:
                    self._expired_rows += chunk.row_count
                seq_after = chunk.seq + 1
                self._next_poll_seq = max(self._next_poll_seq, seq_after)
                self._examined_max_end = max(
                    self._examined_max_end,
                    _chunk_rows_end(chunk.descriptor))
                cursor = seq_after
                continue
            self._pending_fresh.append(chunk)
            self._pending_rows += chunk.row_count
            cursor = chunk.seq + 1
            self._next_poll_seq = max(self._next_poll_seq, cursor)
            self._examined_max_end = max(
                self._examined_max_end,
                _chunk_rows_end(chunk.descriptor))
            if self._pending_rows >= int(required_rows):
                # Stop consuming from this poll; remaining descriptors stay in
                # the ring at self._next_poll_seq.
                break
        return write_seq, state, len(chunks)

    def _poll_fresh_chunks(
            self, *, current_policy_version: int | None = None,
            required_rows: int | None = None
    ) -> tuple[tuple[Rl6ShmChunk, ...], int, int, float, int, int] | None:
        """Poll fresh chunks up to ``required_rows`` without running derive."""
        if self._closed:
            raise Rl6RunnerError("rl6_shm_reader_closed")
        if current_policy_version is None:
            current_policy_version = self.current_policy_version
        self.current_policy_version = int(current_policy_version)
        required = (self.step_rows_global if required_rows is None
                    else int(required_rows))
        if required <= 0:
            raise Rl6RunnerError("rl6_shm_invalid_required_rows", repr(required))
        stale_counter = [0]
        if self._pending_fresh:
            kept: list[Rl6ShmChunk] = []
            for chunk in self._pending_fresh:
                lag = int(current_policy_version) - chunk.policy_version
                if lag < 0 or lag > self.max_policy_lag:
                    stale_counter[0] += 1
                    if lag < 0:
                        self._future_rows += chunk.row_count
                    else:
                        self._expired_rows += chunk.row_count
                else:
                    kept.append(chunk)
            self._pending_fresh = kept
            self._pending_rows = sum(chunk.row_count for chunk in kept)
            if stale_counter[0]:
                self._add_diag(stale=stale_counter[0])
                with self._diag_lock:
                    self._last_step_stats["shm_stale_chunks_dropped"] = int(
                        self._last_step_stats.get(
                            "shm_stale_chunks_dropped", 0)) + stale_counter[0]
                stale_counter[0] = 0
        poll_started = self._diagnostics["shm_poll_ms"]
        while self._pending_rows < required:
            write_seq, state, polled = self._consume_poll_into_pending(
                current_policy_version=current_policy_version,
                max_policy_lag=self.max_policy_lag,
                required_rows=required,
                stale_counter=stale_counter)
            del state
            if self._pending_rows >= required:
                break
            if polled == 0 or self._next_poll_seq > write_seq:
                if stale_counter[0]:
                    self._add_diag(stale=stale_counter[0])
                    with self._diag_lock:
                        self._last_step_stats["shm_stale_chunks_dropped"] = int(
                            self._last_step_stats.get(
                                "shm_stale_chunks_dropped", 0)) + stale_counter[0]
                    stale_counter[0] = 0
                return None
        poll_ms = self._diagnostics["shm_poll_ms"] - poll_started
        stale_dropped = stale_counter[0]
        stale_counter[0] = 0
        self._selected_rows += self._pending_rows
        chunks = tuple(self._pending_fresh)
        self._pending_fresh = []
        self._pending_rows = 0
        self._add_diag(stale=stale_dropped)
        self._add_diag(chunks=len(chunks))
        consumed_seq = self._next_poll_seq - 1
        consumed_rows_end = self._examined_max_end
        return (chunks, int(consumed_seq), int(consumed_rows_end),
                float(poll_ms), int(stale_dropped), int(required))

    def poll_step_wire(
            self, *, step: int, epoch: int = 0, seed: int = 1,
            current_policy_version: int | None = None,
            required_rows: int | None = None
    ) -> dict[str, Any] | None:
        """Fast (~5 ms) Rank-0 poll that packs raw descriptors for async prefetch.

        Skips synchronous ``extract_chunks`` / ``derive_step`` / ``_group_rows``
        on the training thread so BOTH Rank 0 and Rank > 0 run derive+gather in
        their background prefetch threads concurrently with ``step_ppo()``.
        """
        polled = self._poll_fresh_chunks(
            current_policy_version=current_policy_version,
            required_rows=required_rows)
        if polled is None:
            return None
        (chunks, consumed_seq, consumed_rows_end, poll_ms, stale_dropped,
         required) = polled
        descriptors_blob = b"".join(
            descriptor_bytes(chunk.descriptor) for chunk in chunks)
        fresh_seqs_bytes = np.asarray(
            [int(chunk.seq) for chunk in chunks], dtype=np.uint64).tobytes()
        return {
            "step": int(step),
            "epoch": int(epoch),
            "seed": int(seed),
            "consumed_seq": int(consumed_seq),
            "consumed_rows_end": int(consumed_rows_end),
            "chunk_count": len(chunks),
            "descriptors_blob": descriptors_blob,
            "fresh_seqs_bytes": fresh_seqs_bytes,
            "poll_ms": float(poll_ms),
            "stale_dropped": int(stale_dropped),
            "required_rows": int(required),
            "from_poll_wire": True,
        }

    def select_step(self, *, step: int, epoch: int = 0, seed: int = 1,
                    current_policy_version: int | None = None,
                    required_rows: int | None = None,
                    allow_idle_poll: bool = True) -> Rl6ShmStepPlan | None:
        """Poll/store fresh chunks, derive and build one exact step plan.

        Rank 0 only in a distributed run.  Returns ``None`` when fewer than the
        required exact step rows are available yet.  Stale chunks outside the
        freshness window are dropped and counted before any PPO row is selected.
        """
        del allow_idle_poll
        polled = self._poll_fresh_chunks(
            current_policy_version=current_policy_version,
            required_rows=required_rows)
        if polled is None:
            return None
        (chunks, consumed_seq, consumed_rows_end, poll_ms, stale_dropped,
         required) = polled
        extracted, extract_ms = self.extract_chunks(chunks)
        derived, derive_elapsed = self.derive_step(chunks, extracted)
        derived.stale_chunks_dropped = int(stale_dropped)
        groups, shapes, dropped_tail_rows, local_len, use_balanced = (
            self._group_rows(derived, seed=seed, step=step, epoch=epoch,
                             required_rows=required))
        problem_rows = (not math.isclose(self.problem_replay_weight, 1.0)
                        and bool(derived.problem.any()))
        loss_problem_weight = (self.problem_replay_weight if problem_rows
                               else 1.0)
        plan = Rl6ShmStepPlan(
            step=int(step), epoch=int(epoch), seed=int(seed),
            rank=self.rank, world_size=self.world_size, chunks=chunks,
            derived=derived, groups=tuple(tuple(int(i) for i in group)
                                          for group in groups),
            microbatch_shapes=tuple(shapes),
            dropped_tail_rows=int(dropped_tail_rows),
            local_len=int(local_len), use_balanced=bool(use_balanced),
            loss_problem_weight=float(loss_problem_weight),
            has_problem_rows=False,
            consumed_seq=int(consumed_seq),
            consumed_rows_end=int(consumed_rows_end),
            advantage_stats=dict(derived.advantage_stats),
            fresh_seqs=tuple(chunk.seq for chunk in chunks),
            poll_ms=float(poll_ms),
            derive_ms=float(extract_ms + derive_elapsed),
            stale_dropped=int(stale_dropped))
        self._last_plan = plan
        self._record_step_stats(
            poll_ms=float(poll_ms),
            derive_ms=float(extract_ms + derive_elapsed),
            gather_ms=0.0, chunks=len(chunks), stale=stale_dropped,
            shapes=shapes)
        return plan

    # -- wire broadcast -------------------------------------------------
    def serialize_plan(self, plan: Rl6ShmStepPlan) -> dict[str, Any]:
        """Compact wire payload carrying descriptors + plan identity."""
        return {
            "step": int(plan.step),
            "epoch": int(plan.epoch),
            "seed": int(plan.seed),
            "consumed_seq": int(plan.consumed_seq),
            "consumed_rows_end": int(plan.consumed_rows_end),
            "chunk_count": len(plan.chunks),
            "descriptors_blob": b"".join(
                descriptor_bytes(chunk.descriptor) for chunk in plan.chunks),
            "fresh_seqs_bytes": np.asarray(
                [int(seq) for seq in plan.fresh_seqs],
                dtype=np.uint64).tobytes(),
            "advantage_stats": dict(plan.advantage_stats),
        }

    @staticmethod
    def peer_wire(wire: dict[str, Any]) -> dict[str, Any]:
        """Peers already map the same ring. Send selection and identity only."""
        peer = wire.copy()
        peer["descriptor_sha256"] = hashlib.sha256(peer.pop("descriptors_blob")).digest()
        return peer

    def _read_selected(self, payload: dict[str, Any], *, page_size: int = 4096) -> bytes:
        seqs = np.frombuffer(payload["fresh_seqs_bytes"], dtype=np.uint64)
        if (not len(seqs) or len(seqs) != payload["chunk_count"]
                or seqs[0] < 1 or np.any(seqs[1:] <= seqs[:-1])
                or int(seqs[-1]) > payload["consumed_seq"]):
            raise Rl6RunnerError("rl6_shm_invalid_peer_selection")
        # Copy each selected descriptor before the consumer can advance.
        page = (Rl6ChunkDescriptor * page_size)()
        stride = ctypes.sizeof(Rl6ChunkDescriptor)
        raw = np.ndarray((page_size, stride), np.uint8, buffer=page)
        dst = np.empty((len(seqs), stride), np.uint8)
        i = 0
        while i < len(seqs):
            first = int(seqs[i])
            end = min(first + page_size - 1, int(seqs[-1]))
            j = int(np.searchsorted(seqs, np.uint64(end), side="right"))
            size = int(seqs[j - 1]) - first + 1
            write, state = ctypes.c_uint64(), ctypes.c_uint32()
            with self._lock:
                count = self._lib.rl6_shm_reader_poll_chunks(
                    self._handle, ctypes.c_uint64(first), ctypes.c_int32(size),
                    page, ctypes.byref(write), ctypes.byref(state))
            if count != size:
                raise Rl6RunnerError("rl6_shm_incomplete_peer_selection")
            dst[i:j] = raw[seqs[i:j] - np.uint64(first)]
            i = j
        if hashlib.sha256(dst).digest() != payload["descriptor_sha256"]:
            raise Rl6RunnerError("rl6_shm_peer_descriptor_mismatch")
        return dst.tobytes()

    def rebuild_plan_from_wire(self, payload: dict[str, Any], *,
                               expected_step: int | None = None
                               ) -> Rl6ShmStepPlan:
        """Rebuild the deterministic step plan from broadcast descriptors."""
        descriptor_array: Any | None = None
        chunks: list[Rl6ShmChunk] = []
        blob = (self._read_selected(payload) if "descriptor_sha256" in payload
                else payload.get("descriptors_blob"))
        if blob is not None:
            desc_size = ctypes.sizeof(Rl6ChunkDescriptor)
            blob_bytes = bytes(blob)
            count = int(payload.get("chunk_count") or (len(blob_bytes) // desc_size))
            if count <= 0 or len(blob_bytes) != count * desc_size:
                raise Rl6RunnerError("rl6_shm_empty_wire_plan")
            descriptor_array = (Rl6ChunkDescriptor * count).from_buffer_copy(
                blob_bytes)
            seqs_raw = payload.get("fresh_seqs_bytes")
            fresh_seqs_arr = (
                np.frombuffer(seqs_raw, dtype=np.uint64)
                if seqs_raw is not None else None)
            for index in range(count):
                descriptor = descriptor_array[index]
                episode_id = descriptor_episode_id(descriptor)
                if not episode_id:
                    episode_id = f"chunk-{descriptor.chunk_id or index + 1}"
                seq = (int(fresh_seqs_arr[index])
                       if fresh_seqs_arr is not None and index < len(fresh_seqs_arr)
                       else int(descriptor.chunk_id))
                chunks.append(Rl6ShmChunk(seq=seq, descriptor=descriptor,
                                          episode_id=episode_id))
        else:
            descriptors = payload.get("descriptors") or []
            if not descriptors:
                raise Rl6RunnerError("rl6_shm_empty_wire_plan")
            fresh_seqs = [int(seq) for seq in payload.get("fresh_seqs") or []]
            for index, raw in enumerate(descriptors):
                descriptor = descriptor_from_bytes(bytes(raw))
                episode_id = descriptor_episode_id(descriptor)
                if not episode_id:
                    episode_id = f"chunk-{descriptor.chunk_id or index + 1}"
                seq = (fresh_seqs[index] if index < len(fresh_seqs)
                       else int(descriptor.chunk_id))
                chunks.append(Rl6ShmChunk(seq=seq, descriptor=descriptor,
                                          episode_id=episode_id))
        extracted, extract_ms = self.extract_chunks(
            chunks, descriptor_array=descriptor_array)
        derived, derive_elapsed = self.derive_step(chunks, extracted)
        step = int(payload["step"])
        epoch = int(payload.get("epoch", 0))
        seed = int(payload.get("seed", 1))
        if expected_step is not None and step != int(expected_step):
            raise Rl6RunnerError("rl6_shm_wire_step_mismatch",
                                 f"{step}!={expected_step}")
        required_rows = int(payload.get("required_rows") or self.step_rows_global)
        groups, shapes, dropped_tail_rows, local_len, use_balanced = (
            self._group_rows(derived, seed=seed, step=step, epoch=epoch,
                             required_rows=required_rows))
        problem_rows = (not math.isclose(self.problem_replay_weight, 1.0)
                        and bool(derived.problem.any()))
        loss_problem_weight = (self.problem_replay_weight if problem_rows
                               else 1.0)
        is_rank0_wire = (self.rank == 0 and bool(payload.get("from_poll_wire")))
        poll_ms = float(payload.get("poll_ms", 0.0)) if is_rank0_wire else 0.0
        stale_dropped = int(payload.get("stale_dropped", 0)) if is_rank0_wire else 0
        derived.stale_chunks_dropped = stale_dropped
        plan = Rl6ShmStepPlan(
            step=step, epoch=epoch, seed=seed, rank=self.rank,
            world_size=self.world_size, chunks=tuple(chunks), derived=derived,
            groups=tuple(tuple(int(i) for i in group) for group in groups),
            microbatch_shapes=tuple(shapes),
            dropped_tail_rows=int(dropped_tail_rows),
            local_len=int(local_len), use_balanced=bool(use_balanced),
            loss_problem_weight=float(loss_problem_weight),
            has_problem_rows=False,
            consumed_seq=int(payload.get("consumed_seq", 0)),
            consumed_rows_end=int(payload.get("consumed_rows_end", 0)),
            advantage_stats=dict(derived.advantage_stats),
            fresh_seqs=tuple(chunk.seq for chunk in chunks),
            poll_ms=poll_ms,
            derive_ms=float(extract_ms + derive_elapsed),
            stale_dropped=stale_dropped)
        if not is_rank0_wire:
            self._next_poll_seq = max(self._next_poll_seq,
                                      plan.consumed_seq + 1)
            self._add_diag(chunks=len(chunks))
        self._last_plan = plan
        self._record_step_stats(
            poll_ms=poll_ms, derive_ms=float(extract_ms + derive_elapsed),
            gather_ms=0.0, chunks=len(chunks), stale=stale_dropped,
            shapes=shapes)
        return plan

    def validate_plan_freshness(self, plan: Rl6ShmStepPlan,
                                current_policy_version: int) -> tuple[bool, int]:
        """True when every chunk obeys ``0 <= lag <= max_policy_lag``."""
        stale = 0
        for chunk in plan.chunks:
            lag = int(current_policy_version) - chunk.policy_version
            if lag < 0 or lag > self.max_policy_lag:
                stale += 1
        return (stale == 0), stale

    # -- dense gather ---------------------------------------------------
    def _gather_microbatch_arrays(
            self, row_offsets: np.ndarray, row_generations: np.ndarray,
            rows: int, scene_len: int, action_len: int,
            buffers: _MicrobatchBuffers) -> float:
        offsets = np.ascontiguousarray(row_offsets, dtype=np.uint64)
        generations = np.ascontiguousarray(row_generations, dtype=np.uint32)
        began = time.perf_counter()
        with self._lock:
            rc = int(self._lib.rl6_shm_reader_gather_microbatch(
                self._handle,
                offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                generations.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_int32(rows), ctypes.c_int32(scene_len),
                ctypes.c_int32(action_len), ctypes.byref(buffers.ptrs),
                ctypes.c_int32(self.gather_threads)))
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        if rc < 0:
            self._raise("rl6_shm_gather_failed", f"code={rc}")
        return elapsed_ms

    def gather_dense_rows(self, row_offsets: Sequence[int],
                          row_generations: Sequence[int], rows: int,
                          scene_len: int, action_len: int, *,
                          num_threads: int | None = None) -> Rl6GpuBatch:
        """Public single-call C++ gather (tests / diagnostics)."""
        if self._closed:
            raise Rl6RunnerError("rl6_shm_reader_closed")
        if rows <= 0 or scene_len <= 0 or action_len <= 0:
            raise Rl6RunnerError("rl6_shm_gather_invalid_shape")
        buffers = _MicrobatchBuffers(rows, scene_len, action_len,
                                     pin_memory=False)
        offsets = np.ascontiguousarray(row_offsets, dtype=np.uint64)
        generations = np.ascontiguousarray(row_generations, dtype=np.uint32)
        if offsets.shape != (rows,) or generations.shape != (rows,):
            raise Rl6RunnerError("rl6_shm_gather_invalid_row_count")
        threads = self.gather_threads if num_threads is None else int(num_threads)
        began = time.perf_counter()
        with self._lock:
            rc = int(self._lib.rl6_shm_reader_gather_microbatch(
                self._handle,
                offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                generations.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_int32(rows), ctypes.c_int32(scene_len),
                ctypes.c_int32(action_len), ctypes.byref(buffers.ptrs),
                ctypes.c_int32(threads)))
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        if rc < 0:
            self._raise("rl6_shm_gather_failed", f"code={rc}")
        self._add_diag(gather_ms=elapsed_ms)
        return buffers.batch

    def _build_training_batch(
            self, plan: Rl6ShmStepPlan, derived: Rl6ShmDerivedStep,
            group: Sequence[int], scene_len: int, action_len: int,
            buffers: _MicrobatchBuffers, elapsed_gather_ms: float
            ) -> tuple[Rl6TrainingBatch, float]:
        idx = np.asarray(group, dtype=np.int64)
        rows = int(idx.size)
        offsets = derived.row_offsets[idx].astype(np.uint64, copy=False)
        generations = derived.row_generations[idx].astype(np.uint32, copy=False)
        gather_ms = self._gather_microbatch_arrays(
            offsets, generations, rows, scene_len, action_len, buffers)
        del elapsed_gather_ms
        batch = buffers.batch
        action_valid = batch.action_valid
        actions = torch.from_numpy(
            np.ascontiguousarray(derived.actions[idx], dtype=np.int64))
        if bool((actions >= action_valid.shape[1]).any()):
            raise Rl6RunnerError("rl6_rollout_action_outside_catalog")
        action_ok = action_valid.gather(1, actions[:, None])[:, 0]
        if not bool(action_ok.all()):
            raise Rl6RunnerError("rl6_rollout_action_outside_catalog")
        terminal = torch.from_numpy(
            np.ascontiguousarray(derived.terminal[idx], dtype=np.bool_))
        soft = torch.from_numpy(
            np.ascontiguousarray(derived.outcome_soft[idx], dtype=np.float32))
        ascension = (batch.ascension if batch.ascension is not None
                     else torch.zeros(rows, dtype=torch.long))
        floor = (batch.floor if batch.floor is not None
                 else torch.zeros(rows, dtype=torch.long))
        bosses = (batch.bosses_cleared
                  if batch.bosses_cleared is not None
                  else torch.zeros(rows, dtype=torch.long))
        legal = legal_outcome_mask_batch(
            ascension, floor, bosses, device="cpu", validate=True)
        classes = torch.from_numpy(
            np.ascontiguousarray(derived.outcome_classes[idx], dtype=np.int64))
        placeholder = legal.to(torch.int8).argmax(-1)
        classes = torch.where(terminal, classes, placeholder)
        unsafe = terminal & ~legal.gather(1, classes[:, None])[:, 0]
        if bool(unsafe.any()):
            raise Rl6RunnerError("rl6_terminal_class_illegal_at_progress")
        if bool(terminal.any()):
            one_hot = torch.nn.functional.one_hot(
                classes, OUTCOME_CLASSES).float()
            soft = torch.where(terminal[:, None], one_hot, soft)
        problem_flags = derived.problem[idx]
        sample_weights: Tensor | None = None
        if (not math.isclose(plan.loss_problem_weight, 1.0)
                and bool(problem_flags.any())):
            samples = np.where(problem_flags, plan.loss_problem_weight, 1.0)
            sample_weights = torch.from_numpy(
                np.ascontiguousarray(samples, dtype=np.float32))
        targets = Rl6PpoTargets(
            actions=actions,
            old_logp=torch.from_numpy(np.ascontiguousarray(
                derived.old_logp[idx], dtype=np.float32)),
            advantages=torch.from_numpy(np.ascontiguousarray(
                derived.advantages[idx], dtype=np.float32)),
            outcome_classes=classes,
            hp_targets=torch.from_numpy(np.ascontiguousarray(
                derived.hp_targets[idx], dtype=np.float32)),
            policy_mask=action_valid.any(-1),
            terminal_mask=terminal,
            td_mask=~terminal,
            hp_mask=torch.from_numpy(np.ascontiguousarray(
                derived.hp_valid[idx], dtype=np.bool_)),
            noncombat=~torch.from_numpy(np.ascontiguousarray(
                derived.combat[idx], dtype=np.bool_)),
            outcome_soft=soft,
            sample_weights=sample_weights,
        )
        return (Rl6TrainingBatch(
            batch=batch, targets=targets, rows=rows, decode_ms=0.0,
            page_ids=(), pin_memory=self.pin_memory,
            pin_ms=0.0, pool_slot=None), gather_ms)

    def build_microbatches(self, plan: Rl6ShmStepPlan, *,
                           slot: _PinnedStepSlot | None = None
                           ) -> tuple[list[Rl6TrainingBatch], int, float]:
        """Synchronously gather every microbatch of ``plan`` into a slot."""
        if slot is None:
            slot = self._acquire_slot()
        derived = plan.derived
        batches: list[Rl6TrainingBatch] = []
        gather_total_ms = 0.0
        for micro_index, group in enumerate(plan.groups):
            if not group:
                continue
            scene_len, action_len = plan.microbatch_shapes[micro_index]
            buffers = slot.buffer(
                micro_index, len(group), scene_len, action_len,
                pin_memory=self.pin_memory)
            batch, gather_ms = self._build_training_batch(
                plan, derived, group, scene_len, action_len, buffers, 0.0)
            batches.append(batch)
            gather_total_ms += gather_ms
        slot.plan_step = int(plan.step)
        slot.in_use = True
        self._active_slots.add(slot.slot_id)
        self._add_diag(gather_ms=gather_total_ms)
        with self._diag_lock:
            labels = plan.microbatch_shape_labels()
            self._diagnostics["shm_microbatch_shapes"] = labels
            self._last_step_stats.update({
                "shm_gather_ms": float(gather_total_ms),
                "shm_chunks_consumed": len(plan.chunks),
                "shm_microbatch_shapes": labels,
                "shm_microbatch_shape_counts": _shape_counts(labels),
            })
        return batches, slot.slot_id, gather_total_ms

    def _acquire_slot(self) -> _PinnedStepSlot:
        for slot in self._staging_pool:
            if not slot.in_use and slot.slot_id not in self._active_slots:
                return slot
        raise Rl6RunnerError("rl6_shm_no_free_staging_slot")

    def release_slot(self, slot_id: int) -> None:
        for slot in self._staging_pool:
            if slot.slot_id == int(slot_id):
                slot.in_use = False
                self._active_slots.discard(slot.slot_id)
                return

    def prefetch(self, plan: Rl6ShmStepPlan | None, *,
                 wire_payload: dict[str, Any] | None = None
                 ) -> Rl6ShmPrefetch:
        """Start background C++ gather (and rank>0 derive) for ``plan``.

        When ``wire_payload`` is given on a non-zero rank, the background thread
        rebuilds the plan from the broadcast descriptors first and then gathers
        every microbatch; either way all 16 microbatches of the next step are
        populated into pinned host tensors while the GPU runs the current step.
        """
        if plan is None and wire_payload is None:
            raise Rl6RunnerError("rl6_shm_prefetch_requires_plan")
        slot = self._acquire_slot()
        self._active_slots.add(slot.slot_id)
        result = Rl6ShmPrefetch(plan=plan, slot_id=slot.slot_id,
                                thread=threading.Thread(name="rl6-shm-prefetch"))
        result.thread.daemon = True
        derive_began = 0.0
        gather_began = 0.0
        if wire_payload is not None and plan is None:
            derive_began = time.perf_counter()

        def worker() -> None:
            nonlocal derive_began, gather_began
            try:
                active_plan = plan
                if active_plan is None:
                    assert wire_payload is not None
                    active_plan = self.rebuild_plan_from_wire(wire_payload)
                    result.plan = active_plan
                result.derive_ms = ((time.perf_counter() - derive_began) * 1000.0
                                    if derive_began else 0.0)
                gather_began = time.perf_counter()
                derived = active_plan.derived
                batches: list[Rl6TrainingBatch] = []
                gather_sum_ms = 0.0
                for micro_index, group in enumerate(active_plan.groups):
                    if not group:
                        continue
                    scene_len, action_len = active_plan.microbatch_shapes[
                        micro_index]
                    buffers = slot.buffer(
                        micro_index, len(group), scene_len, action_len,
                        pin_memory=self.pin_memory)
                    batch, gather_ms = self._build_training_batch(
                        active_plan, derived, group, scene_len, action_len,
                        buffers, 0.0)
                    batches.append(batch)
                    gather_sum_ms += gather_ms
                slot.plan_step = int(active_plan.step)
                slot.in_use = True
                result.batches = batches
                result.shapes = tuple(active_plan.microbatch_shapes)
                result.gather_ms = gather_sum_ms
            except BaseException as error:  # noqa: BLE001 - re-raised on wait
                result.error = error
        result.thread = threading.Thread(target=worker,
                                         name="rl6-shm-prefetch", daemon=True)
        result.thread.start()
        return result

    def complete_prefetch(self, handle: Rl6ShmPrefetch,
                          poll_ms: float = 0.0) -> list[Rl6TrainingBatch]:
        """Join a prefetch, account its diagnostics, and return its batches."""
        if handle.consumed:
            return list(handle.batches or ())
        try:
            batches = handle.wait()
        except BaseException:
            self.release_slot(handle.slot_id)
            raise
        handle.consumed = True
        self._add_diag(poll_ms=poll_ms, gather_ms=handle.gather_ms)
        plan = handle.plan
        if plan is not None:
            labels = plan.microbatch_shape_labels()
            with self._diag_lock:
                self._diagnostics["shm_microbatch_shapes"] = list(labels)
                existing = self._last_step_stats
                existing_poll = float(existing.get("shm_poll_ms", 0.0))
                existing_derive = float(existing.get("shm_derive_ms", 0.0))
                existing["shm_poll_ms"] = existing_poll + float(poll_ms)
                if handle.derive_ms > 0.0:
                    existing["shm_derive_ms"] = max(existing_derive,
                                                     float(handle.derive_ms))
                existing["shm_gather_ms"] = float(handle.gather_ms)
                existing["shm_chunks_consumed"] = len(plan.chunks)
                existing["shm_microbatch_shapes"] = list(labels)
                existing["shm_microbatch_shape_counts"] = _shape_counts(labels)
        self._last_plan = plan
        return batches

    def abort_prefetch(self, handle: Rl6ShmPrefetch | None) -> None:
        if handle is None:
            return
        with contextlib.suppress(BaseException):
            if handle.thread.is_alive():
                handle.thread.join()
        if not handle.consumed:
            self.release_slot(handle.slot_id)
            handle.consumed = True

    # -- consumption ack -------------------------------------------------
    def _unconsumed_min_offset(self, consumed_seq: int,
                               write_seq: int) -> int | None:
        """Minimum monotonic row offset among ALL published chunks after consumed."""
        if write_seq <= consumed_seq:
            return None
        cursor = max(1, int(consumed_seq) + 1)
        end_seq = int(write_seq)
        if cursor > end_seq:
            return None
        page_cap = 4096
        descriptor_array = (Rl6ChunkDescriptor * page_cap)()
        out_write = ctypes.c_uint64(0)
        out_state = ctypes.c_uint32(0)
        minimum: int | None = None
        while cursor <= end_seq:
            batch = min(page_cap, end_seq - cursor + 1)
            with self._lock:
                count = int(self._lib.rl6_shm_reader_poll_chunks(
                    self._handle, ctypes.c_uint64(cursor),
                    ctypes.c_int32(int(batch)), descriptor_array,
                    ctypes.byref(out_write), ctypes.byref(out_state)))
            if count < 0:
                self._raise("rl6_shm_poll_failed", f"code={count}")
            if count == 0:
                break
            page_min = _page_min_offset(descriptor_array, count)
            minimum = page_min if minimum is None else min(minimum, page_min)
            cursor += count
        return minimum

    def advance_consumed(self, consumed_seq: int | None = None,
                         safe_arena_tail: int | None = None, *,
                         plan: Rl6ShmStepPlan | None = None,
                         consumed_rows_end: int | None = None) -> int:
        """Rank-0 release-store of consumed sequence + safe arena tail."""
        if self._closed:
            raise Rl6RunnerError("rl6_shm_reader_closed")
        if consumed_seq is None:
            active_plan = plan if plan is not None else self._last_plan
            if active_plan is None:
                raise Rl6RunnerError("rl6_shm_no_consumed_plan")
            target_seq = int(active_plan.consumed_seq)
            consumed_end = (int(consumed_rows_end)
                            if consumed_rows_end is not None
                            else int(active_plan.consumed_rows_end))
        else:
            target_seq = int(consumed_seq)
            consumed_end = (int(self._examined_max_end)
                            if consumed_rows_end is None else int(consumed_rows_end))
            if safe_arena_tail is None and consumed_rows_end is None \
                    and plan is not None:
                consumed_end = int(plan.consumed_rows_end)
        if not self.allow_consume_ack:
            raise Rl6RunnerError("rl6_shm_advance_requires_rank_zero")
        out_write = ctypes.c_uint64(0)
        out_state = ctypes.c_uint32(0)
        with self._lock:
            raw = self._lib.rl6_shm_reader_poll_chunks(
                self._handle, ctypes.c_uint64(max(1, target_seq)),
                ctypes.c_int32(0), None, ctypes.byref(out_write),
                ctypes.byref(out_state))
            del raw
            write_seq = int(out_write.value)
        if safe_arena_tail is None:
            safe_tail = consumed_end
            minimum = self._unconsumed_min_offset(target_seq, write_seq)
            if minimum is not None and minimum < safe_tail:
                safe_tail = minimum
        else:
            safe_tail = int(safe_arena_tail)
        rc = int(self._lib.rl6_shm_reader_advance_consumed(
            self._handle, ctypes.c_uint64(target_seq),
            ctypes.c_uint64(safe_tail)))
        if rc < 0:
            self._raise("rl6_shm_advance_failed", f"code={rc}")
        self._last_consumed_seq = target_seq
        self._last_safe_tail = safe_tail
        return rc

    # -- introspection ---------------------------------------------------
    def read_header(self) -> dict[str, int]:
        """Snapshot header fields (for tests/telemetry)."""
        with self._lock:
            out_write = ctypes.c_uint64(0)
            out_state = ctypes.c_uint32(0)
            raw = self._lib.rl6_shm_reader_poll_chunks(
                self._handle, ctypes.c_uint64(1), ctypes.c_int32(0), None,
                ctypes.byref(out_write), ctypes.byref(out_state))
            del raw
        # Header directly from a read-only mapping via ctypes is not exposed by
        # the C API; tests can mmap the region themselves.  Return observed
        # sequence/state values.
        return {"write_chunk_seq": int(out_write.value),
                "state": int(out_state.value)}


def _shape_counts(labels: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _chunk_rows_end(descriptor: Rl6ChunkDescriptor) -> int:
    highest = 0
    for index in range(int(descriptor.row_count)):
        end = (int(descriptor.row_offsets[index]) +
               int(descriptor.row_total_bytes[index]))
        if end > highest:
            highest = end
    return highest


__all__ = [
    "RL6_ACTION_NUM_DIM",
    "RL6_CHUNK_FLAG_AUDIT_SAMPLED",
    "RL6_CHUNK_FLAG_HAS_BOUNDARY",
    "RL6_CHUNK_FLAG_HAS_SNAPSHOT",
    "RL6_CHUNK_FLAG_TERMINAL",
    "RL6_ENTITY_NUM_DIM",
    "RL6_GLOBAL_NUM_DIM",
    "RL6_NATIVE_ABI_VERSION",
    "RL6_NATIVE_MAGIC",
    "RL6_OUTCOME_CLASSES",
    "RL6_ROW_FLAG_COMMITTED",
    "RL6_ROW_FLAG_COMBAT",
    "RL6_ROW_FLAG_PROBLEM",
    "RL6_ROW_FLAG_TERMINAL",
    "Rl6ChunkDescriptor",
    "Rl6DenseBatchPtrs",
    "Rl6ExtractedRowPtrs",
    "Rl6ExtractedRows",
    "Rl6RegionHeader",
    "Rl6RowMeta",
    "Rl6ShmChunk",
    "Rl6ShmChunkSource",
    "Rl6ShmDerivedStep",
    "Rl6ShmPrefetch",
    "Rl6ShmStepPlan",
    "descriptor_bytes",
    "descriptor_crc32",
    "descriptor_episode_id",
    "descriptor_from_bytes",
    "shm_reader_lib",
]
