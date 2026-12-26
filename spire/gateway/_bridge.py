"""Clean ``ctypes`` bridge for the RL6 R20 native C API.

This module owns the Python-side ABI mirror of ``abi.h``/``c_api.h``.  Every
call goes through ``ctypes.CDLL`` so the native gateway/poller/decoder runs
without holding the Python GIL.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spire.p1.schema import SCHEMA_HASH_U64 as RL6_P1V3_SCHEMA_HASH_U64
from spire.p1.vocab import NAMESPACES

from .build import RL6_NATIVE_ABI_VERSION, load_native_library

# ---------------------------------------------------------------------------
# ABI mirrors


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
        ("step_fraction", ctypes.c_float),
        ("_reserved", ctypes.c_uint32 * 2),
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
        ("row_offsets", ctypes.c_uint64 * 32),
        ("row_generations", ctypes.c_uint32 * 32),
        ("row_total_bytes", ctypes.c_uint32 * 32),
        ("boundary_probs", ctypes.c_float * 53),
        ("bootstrap_value", ctypes.c_float),
        ("max_policy_version", ctypes.c_uint64),
        ("episode_id", ctypes.c_char * 64),
        ("_trailing_pad", ctypes.c_uint8 * 32),
    ]


class Rl6DenseBatchPtrs(ctypes.Structure):
    _fields_ = [
        ("entity_kind", ctypes.c_void_p),
        ("entity_def", ctypes.c_void_p),
        ("entity_aux_def", ctypes.c_void_p),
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
        ("step_fraction", ctypes.c_void_p),
    ]


class Rl6ReadyBatch(ctypes.Structure):
    _fields_ = [
        ("batch_id", ctypes.c_uint64),
        ("slot_index", ctypes.c_int32),
        ("scene_len", ctypes.c_int32),
        ("action_len", ctypes.c_int32),
        ("padded_rows", ctypes.c_int32),
        ("valid_rows", ctypes.c_int32),
        ("policy_version", ctypes.c_uint64),
    ]


class Rl6GatewayConfig(ctypes.Structure):
    _fields_ = [
        ("bind_host", ctypes.c_char_p),
        ("bind_port", ctypes.c_uint16),
        ("unix_path", ctypes.c_char_p),
        ("shm_name", ctypes.c_char_p),
        ("shm_arena_bytes", ctypes.c_uint64),
        ("chunk_ring_capacity", ctypes.c_uint64),
        ("schema_hash_u64", ctypes.c_uint64),
        ("encoder_sha_u64", ctypes.c_uint64),
        ("vocab_version_token", ctypes.c_uint64),
        ("vocab_namespace_sizes", ctypes.c_void_p),
        ("vocab_field_paths", ctypes.c_void_p),
        ("vocab_field_count", ctypes.c_int32),
        ("num_io_shards", ctypes.c_int32),
        ("num_decode_workers", ctypes.c_int32),
        ("max_batch_rows", ctypes.c_int32),
        ("hot_target_rows", ctypes.c_int32),
        ("hot_max_wait_ms", ctypes.c_double),
        ("cold_max_wait_ms", ctypes.c_double),
        ("action_bucket_8", ctypes.c_int32),
        ("episode_chunk_steps", ctypes.c_int32),
        ("max_policy_lag", ctypes.c_uint32),
        ("temperature", ctypes.c_double),
        ("greedy_worker_fraction", ctypes.c_double),
        ("all_greedy", ctypes.c_int32),
        ("sampling_seed", ctypes.c_uint64),
        ("page_prefix", ctypes.c_char_p),
        ("reward_table_11x53", ctypes.c_void_p),
        ("verify_crc", ctypes.c_int32),
        ("verify_digests", ctypes.c_int32),
        ("audit_sample_modulus", ctypes.c_int32),
        ("step_budget", ctypes.c_uint32),
        ("episode_log_path", ctypes.c_char_p),
    ]


class Rl6GatewayStats(ctypes.Structure):
    _fields_ = [
        ("connections_accepted", ctypes.c_uint64),
        ("connections_active", ctypes.c_uint64),
        ("decides_received", ctypes.c_uint64),
        ("decides_delivered", ctypes.c_uint64),
        ("decides_refused", ctypes.c_uint64),
        ("commit_acks_received", ctypes.c_uint64),
        ("commit_acks_delivered", ctypes.c_uint64),
        ("commit_acks_rejected", ctypes.c_uint64),
        ("greedy_commits_acked", ctypes.c_uint64),
        ("trained_commits_acked", ctypes.c_uint64),
        ("chunks_published", ctypes.c_uint64),
        ("chunk_rows_published", ctypes.c_uint64),
        ("unanchored_tail_rows_dropped", ctypes.c_uint64),
        ("episode_gaps", ctypes.c_uint64),
        ("batches_dispatched", ctypes.c_uint64),
        ("batches_completed", ctypes.c_uint64),
        ("total_valid_rows_forwarded", ctypes.c_uint64),
        ("total_padded_rows_forwarded", ctypes.c_uint64),
        ("policy_version", ctypes.c_uint64),
        ("backpressure_events", ctypes.c_uint64),
        ("arena_bytes_used", ctypes.c_uint64),
        ("arena_bytes_capacity", ctypes.c_uint64),
        ("episode_log_rows", ctypes.c_uint64),
        ("audit_chunks_emitted", ctypes.c_uint64),
        ("protocol_errors", ctypes.c_uint64),
        ("unknown_text_fallbacks", ctypes.c_uint64),
        ("sum_decode_us", ctypes.c_uint64),
        ("sum_queue_wait_us", ctypes.c_uint64),
        ("sum_gather_us", ctypes.c_uint64),
        ("sum_gpu_wait_us", ctypes.c_uint64),
        ("sum_score_reply_us", ctypes.c_uint64),
        ("sum_frame_to_write_us", ctypes.c_uint64),
        ("max_frame_to_write_us", ctypes.c_uint64),
        ("sum_commit_ack_us", ctypes.c_uint64),
        ("sum_reply_to_ack_us", ctypes.c_uint64),
        ("sum_ack_to_next_decide_us", ctypes.c_uint64),
        ("timeline_reply_to_ack_count", ctypes.c_uint64),
        ("timeline_ack_to_decide_count", ctypes.c_uint64),
        ("bucket_batch_counts", ctypes.c_uint64 * 16),
        ("bucket_row_counts", ctypes.c_uint64 * 16),
        ("refused_protocol", ctypes.c_uint64),
        ("refused_unknown_text", ctypes.c_uint64),
        ("refused_oversize", ctypes.c_uint64),
        ("refused_backpressure", ctypes.c_uint64),
        ("refused_scheduler", ctypes.c_uint64),
        ("refused_scorer", ctypes.c_uint64),
        ("refused_oversize_entities", ctypes.c_uint64),
        ("refused_oversize_actions", ctypes.c_uint64),
        ("max_entity_count", ctypes.c_uint64),
        ("max_action_count", ctypes.c_uint64),
    ]


class Rl6NativeDecodeResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("p1v3_error", ctypes.c_int32),
        ("error_row", ctypes.c_int32),
        ("total_row_bytes", ctypes.c_uint32),
        ("entities", ctypes.c_uint16),
        ("actions", ctypes.c_uint16),
    ]


class Rl6NativeScoreRow(ctypes.Structure):
    _fields_ = [
        ("action_index", ctypes.c_uint32),
        ("catalog_len", ctypes.c_uint32),
        ("arm", ctypes.c_uint8),
        ("ascension", ctypes.c_uint8),
        ("error_code", ctypes.c_uint8),
        ("old_logp", ctypes.c_float),
        ("value", ctypes.c_float),
        ("hp", ctypes.c_float),
        ("outcome_probs", ctypes.c_float * 53),
    ]


# Constants mirrored from abi.h
RL6_NATIVE_MAGIC = 0x303252364C525053
RL6_DHR1_FLAG_GREEDY_ARM = 0x0004
RL6_DHR1_FLAG_CONTROL_ARM = 0x0008
RL6_MAX_CHUNK_ROWS = 32
RL6_OUTCOME_CLASSES = 53
RL6_MAX_EPISODE_ID_BYTES = 64
RL6_MAX_STAGING_SLOTS = 8
RL6_REGION_INIT = 0
RL6_REGION_RUNNING = 1
RL6_REGION_DRAINING = 2
RL6_REGION_CLOSED = 3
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
RL6_ARM_CONTROL = 0
RL6_ARM_GREEDY = 1


class NativeBridgeError(RuntimeError):
    """Raised for native gateway creation/operation failures."""


_LIB: ctypes.CDLL | None = None


def _configure(library: ctypes.CDLL) -> ctypes.CDLL:
    library.rl6_gateway_create.argtypes = [
        ctypes.POINTER(Rl6GatewayConfig),
        ctypes.c_int32,
        ctypes.POINTER(Rl6DenseBatchPtrs),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.rl6_gateway_create.restype = ctypes.c_void_p
    library.rl6_gateway_start.argtypes = [ctypes.c_void_p]
    library.rl6_gateway_start.restype = ctypes.c_int32
    library.rl6_gateway_bound_port.argtypes = [ctypes.c_void_p]
    library.rl6_gateway_bound_port.restype = ctypes.c_int32
    library.rl6_gateway_set_policy_version.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    library.rl6_gateway_set_policy_version.restype = ctypes.c_int32
    library.rl6_gateway_poll_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(Rl6ReadyBatch),
    ]
    library.rl6_gateway_poll_batch.restype = ctypes.c_int32
    library.rl6_gateway_complete_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    library.rl6_gateway_complete_batch.restype = ctypes.c_int32
    library.rl6_gateway_fail_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    library.rl6_gateway_fail_batch.restype = ctypes.c_int32
    library.rl6_gateway_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Rl6GatewayStats),
    ]
    library.rl6_gateway_get_stats.restype = ctypes.c_int32
    library.rl6_gateway_drain_and_stop.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    library.rl6_gateway_drain_and_stop.restype = ctypes.c_int32
    library.rl6_gateway_destroy.argtypes = [ctypes.c_void_p]
    library.rl6_gateway_destroy.restype = None
    library.rl6_native_decode_one_compact.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(Rl6NativeDecodeResult),
    ]
    library.rl6_native_decode_one_compact.restype = ctypes.c_int32
    library.rl6_native_gather_dense.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(Rl6DenseBatchPtrs),
    ]
    library.rl6_native_gather_dense.restype = ctypes.c_int32
    library.rl6_native_score_batch_ref.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.POINTER(Rl6NativeScoreRow),
    ]
    library.rl6_native_score_batch_ref.restype = ctypes.c_int32
    library.rl6_native_greedy_connection.argtypes = [ctypes.c_uint64, ctypes.c_double]
    library.rl6_native_greedy_connection.restype = ctypes.c_int32
    library.rl6_native_chunk_crc.argtypes = [ctypes.POINTER(Rl6ChunkDescriptor)]
    library.rl6_native_chunk_crc.restype = ctypes.c_uint32
    return library


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _configure(load_native_library())
    return _LIB


def native_abi_version() -> int:
    return int(lib().rl6_native_abi_version())


# ---------------------------------------------------------------------------
# Compact layout/parsing helpers


@dataclass(frozen=True)
class CompactLayout:
    off_entity_kind: int
    off_entity_def: int
    off_entity_aux_def: int
    off_entity_zone: int
    off_entity_flags: int
    off_entity_pos: int
    off_pos_mask: int
    off_scene_valid: int
    off_entity_nums: int
    off_entity_num_mask: int
    off_global_nums: int
    off_global_mask: int
    off_action_kind: int
    off_action_src: int
    off_action_dst: int
    off_action_valid: int
    off_action_nums: int
    off_action_num_mask: int
    off_outcome_probs: int
    payload_bytes: int
    total_row_bytes: int


def _align8(n: int) -> int:
    return (n + 7) & ~7


def compact_layout(entities: int, actions: int) -> CompactLayout:
    cur = 0

    def put(size: int) -> int:
        nonlocal cur
        offset = cur
        cur = _align8(cur + size)
        return offset

    e = entities
    a = actions
    off_entity_kind = put(e * 2)
    off_entity_def = put(e * 4)
    off_entity_aux_def = put(e * 4)
    off_entity_zone = put(e * 2)
    off_entity_flags = put(e * 4)
    off_entity_pos = put(e * 4)
    off_pos_mask = put(e * 1)
    off_scene_valid = put(e * 1)
    off_entity_nums = put(e * 36 * 4)
    off_entity_num_mask = put(e * 36 * 1)
    off_global_nums = put(22 * 4)
    off_global_mask = put(22 * 1)
    off_action_kind = put(a * 2)
    off_action_src = put(a * 4)
    off_action_dst = put(a * 4)
    off_action_valid = put(a * 1)
    off_action_nums = put(a * 15 * 4)
    off_action_num_mask = put(a * 15 * 1)
    off_outcome_probs = put(53 * 4)
    return CompactLayout(
        off_entity_kind, off_entity_def, off_entity_aux_def, off_entity_zone, off_entity_flags,
        off_entity_pos, off_pos_mask, off_scene_valid, off_entity_nums,
        off_entity_num_mask, off_global_nums, off_global_mask, off_action_kind,
        off_action_src, off_action_dst, off_action_valid, off_action_nums,
        off_action_num_mask, off_outcome_probs, cur,
        (ctypes.sizeof(Rl6RowMeta) + cur + 63) & ~63,
    )


def parse_compact_row(raw: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode one compact ``Rl6RowMeta + payload`` buffer into Python fields."""
    data = bytes(raw)
    if len(data) < ctypes.sizeof(Rl6RowMeta):
        raise ValueError("compact row too short")
    meta = Rl6RowMeta.from_buffer_copy(data)
    layout = compact_layout(meta.entity_count, meta.action_count)
    if meta.payload_bytes != layout.payload_bytes:
        raise ValueError("compact row payload_bytes mismatch")
    if len(data) < layout.total_row_bytes:
        raise ValueError("compact row total_row_bytes mismatch")
    payload = memoryview(data)[ctypes.sizeof(Rl6RowMeta):]
    e = meta.entity_count
    a = meta.action_count

    def u16(off: int, n: int) -> np.ndarray:
        return np.frombuffer(payload, dtype="<u2", count=n, offset=off).astype(np.int64)

    def u32(off: int, n: int) -> np.ndarray:
        return np.frombuffer(payload, dtype="<u4", count=n, offset=off).astype(np.int64)

    def i32(off: int, n: int) -> np.ndarray:
        return np.frombuffer(payload, dtype="<i4", count=n, offset=off).astype(np.int64)

    def i8(off: int, n: int) -> np.ndarray:
        return np.frombuffer(payload, dtype=np.int8, count=n, offset=off).copy()

    def u8(off: int, n: int) -> np.ndarray:
        return np.frombuffer(payload, dtype=np.uint8, count=n, offset=off).copy()

    def f32(off: int, n: int) -> np.ndarray:
        return np.frombuffer(payload, dtype="<f4", count=n, offset=off).copy()

    return {
        "meta": meta,
        "layout": layout,
        "payload": payload,
        "entity_kind": u16(layout.off_entity_kind, e),
        "entity_def": u32(layout.off_entity_def, e),
        "entity_aux_def": u32(layout.off_entity_aux_def, e),
        "entity_zone": u16(layout.off_entity_zone, e),
        "entity_flags": u32(layout.off_entity_flags, e),
        "entity_pos": i32(layout.off_entity_pos, e),
        "pos_mask": u8(layout.off_pos_mask, e).astype(bool),
        "scene_valid": u8(layout.off_scene_valid, e).astype(bool),
        "entity_nums": f32(layout.off_entity_nums, e * 36).reshape(e, 36),
        "entity_num_mask": i8(layout.off_entity_num_mask, e * 36).reshape(e, 36),
        "global_nums": f32(layout.off_global_nums, 22),
        "global_mask": i8(layout.off_global_mask, 22),
        "action_kind": u16(layout.off_action_kind, a),
        "action_src": i32(layout.off_action_src, a),
        "action_dst": i32(layout.off_action_dst, a),
        "action_valid": u8(layout.off_action_valid, a).astype(bool),
        "action_nums": f32(layout.off_action_nums, a * 15).reshape(a, 15),
        "action_num_mask": i8(layout.off_action_num_mask, a * 15).reshape(a, 15),
        "outcome_probs": f32(layout.off_outcome_probs, 53),
    }


# ---------------------------------------------------------------------------
# Standalone helper wrappers


def _vocab_pack(vocabulary: Any) -> tuple[Any, Any, list[bytes], int, int]:
    # Both sides count the reserved UNKNOWN slot at index zero. The
    # Python vocabulary represents that field id as None, the C ABI as "".
    fields = vocabulary.identifiers["field"]
    ns_arr = (ctypes.c_int32 * 16)(*(len(vocabulary.identifiers[ns]) for ns in NAMESPACES))
    path_bytes = [(field or "").encode("utf-8") for field in fields]
    paths_arr = (ctypes.c_char_p * max(1, len(path_bytes)))(*path_bytes)
    return ns_arr, paths_arr, path_bytes, len(path_bytes), int(vocabulary.version_token)


def _decode_compact(
    frame: bytes | bytearray | memoryview,
    *,
    vocabulary: Any | None = None,
    schema_hash_u64: int | None = None,
    expected_vocab_version: int | None = None,
    verify_crc: bool = True,
    verify_digests: bool = True,
) -> tuple[int, Rl6NativeDecodeResult, Any]:
    """Decode one wire frame into a compact SHM-layout row buffer."""
    raw = bytes(frame)
    keepalive: list[Any] = [raw]
    ns_ptr: Any = None
    paths_ptr: Any = None
    field_count = 0
    if vocabulary is not None:
        ns_arr, paths_arr, path_bytes, field_count, version_token = _vocab_pack(vocabulary)
        keepalive.extend([ns_arr, paths_arr, path_bytes])
        ns_ptr = ctypes.cast(ns_arr, ctypes.POINTER(ctypes.c_int32))
        paths_ptr = ctypes.cast(paths_arr, ctypes.POINTER(ctypes.c_char_p))
        if expected_vocab_version is None:
            expected_vocab_version = version_token
    if schema_hash_u64 is None:
        schema_hash_u64 = RL6_P1V3_SCHEMA_HASH_U64
    if expected_vocab_version is None:
        expected_vocab_version = 0
    result = Rl6NativeDecodeResult()
    frame_ptr = ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p)

    def decode(capacity: int) -> tuple[int, Any]:
        out = (ctypes.c_uint8 * capacity)()
        status = lib().rl6_native_decode_one_compact(
            frame_ptr, len(raw), schema_hash_u64, expected_vocab_version,
            ns_ptr, paths_ptr, field_count, 1 if verify_crc else 0,
            1 if verify_digests else 0, ctypes.cast(out, ctypes.c_void_p),
            capacity, ctypes.byref(result),
        )
        return int(status), out

    # The packed row can be larger than the wire frame. Only the native
    # decoder knows the exact size after validation and projection.
    capacity = 1 << 20
    status, out = decode(capacity)
    if status == -5 and result.total_row_bytes > capacity:  # kCompactErrBufferTooSmall
        status, out = decode(result.total_row_bytes)
    return status, result, out


def decode_one_compact(
    frame: bytes | bytearray | memoryview,
    *,
    vocabulary: Any | None = None,
    schema_hash_u64: int | None = None,
    expected_vocab_version: int | None = None,
    verify_crc: bool = True,
    verify_digests: bool = True,
) -> bytes:
    """Decode one wire frame into a compact SHM-layout row buffer."""
    status, result, out = _decode_compact(
        frame, vocabulary=vocabulary, schema_hash_u64=schema_hash_u64,
        expected_vocab_version=expected_vocab_version, verify_crc=verify_crc,
        verify_digests=verify_digests)
    if status != 0:
        raise NativeBridgeError(
            f"decode_one_compact_failed:status={status}:"
            f"p1v3={result.p1v3_error}:row={result.error_row}:"
            f"bytes={result.total_row_bytes}"
        )
    return ctypes.string_at(out, result.total_row_bytes)


def decode_one_compact_result(
    frame: bytes | bytearray | memoryview,
    **kwargs: Any,
) -> tuple[int, Rl6NativeDecodeResult]:
    """Non-raising variant returning ``(status, result)``."""
    status, result, _ = _decode_compact(frame, **kwargs)
    return status, result


def _alloc_dense_arrays(
    padded_rows: int, scene_len: int, action_len: int,
) -> dict[str, np.ndarray]:
    return {
        "entity_kind": np.zeros((padded_rows, scene_len), dtype=np.int64),
        "entity_def": np.zeros((padded_rows, scene_len), dtype=np.int64),
        "entity_aux_def": np.zeros((padded_rows, scene_len), dtype=np.int64),
        "entity_zone": np.zeros((padded_rows, scene_len), dtype=np.int64),
        "entity_flags": np.zeros((padded_rows, scene_len), dtype=np.int64),
        "entity_nums": np.zeros((padded_rows, scene_len, 36), dtype=np.float32),
        "entity_num_mask": np.zeros((padded_rows, scene_len, 36), dtype=np.int8),
        "scene_valid": np.zeros((padded_rows, scene_len), dtype=np.uint8),
        "entity_pos": np.zeros((padded_rows, scene_len), dtype=np.int64),
        "pos_mask": np.zeros((padded_rows, scene_len), dtype=np.uint8),
        "global_nums": np.zeros((padded_rows, 22), dtype=np.float32),
        "global_mask": np.zeros((padded_rows, 22), dtype=np.int8),
        "action_kind": np.zeros((padded_rows, action_len), dtype=np.int64),
        "action_src_idx": np.full((padded_rows, action_len), -1, dtype=np.int64),
        "action_dst_idx": np.full((padded_rows, action_len), -1, dtype=np.int64),
        "action_nums": np.zeros((padded_rows, action_len, 15), dtype=np.float32),
        "action_num_mask": np.zeros((padded_rows, action_len, 15), dtype=np.int8),
        "action_valid": np.zeros((padded_rows, action_len), dtype=np.uint8),
        "floor": np.zeros(padded_rows, dtype=np.int64),
        "bosses_cleared": np.zeros(padded_rows, dtype=np.int64),
        "ascension": np.zeros(padded_rows, dtype=np.int64),
        "step_fraction": np.zeros(padded_rows, dtype=np.float32),
    }


def _dense_ptrs(arrays: dict[str, np.ndarray]) -> Rl6DenseBatchPtrs:
    ptrs = Rl6DenseBatchPtrs()
    for name in Rl6DenseBatchPtrs._fields_:
        field_name = name[0]
        arr = arrays[field_name]
        if not arr.flags.c_contiguous:
            raise ValueError(f"dense array {field_name} is not contiguous")
        setattr(ptrs, field_name, ctypes.c_void_p(int(arr.ctypes.data)))
    return ptrs


def gather_dense(
    rows: list[bytes] | list[bytearray] | list[memoryview],
    *,
    valid_rows: int | None = None,
    padded_rows: int | None = None,
    scene_len: int,
    action_len: int,
) -> dict[str, np.ndarray]:
    """Gather compact rows into freshly allocated dense arrays."""
    raw_rows = [bytes(row) for row in rows]
    if valid_rows is None:
        valid_rows = len(raw_rows)
    if padded_rows is None:
        padded_rows = valid_rows
    if len(raw_rows) < valid_rows:
        raise ValueError("not enough compact rows")
    buffers = [ctypes.create_string_buffer(row, len(row)) for row in raw_rows[:valid_rows]]
    ptrs = (ctypes.c_void_p * max(1, valid_rows))()
    totals = (ctypes.c_uint32 * max(1, valid_rows))()
    for i, (buf, row) in enumerate(zip(buffers, raw_rows, strict=False)):
        if i >= valid_rows:
            break
        ptrs[i] = ctypes.cast(buf, ctypes.c_void_p).value
        totals[i] = len(row)
    arrays = _alloc_dense_arrays(padded_rows, scene_len, action_len)
    dst = _dense_ptrs(arrays)
    rc = lib().rl6_native_gather_dense(
        ptrs if valid_rows else None, totals if valid_rows else None,
        valid_rows, padded_rows, scene_len, action_len, ctypes.byref(dst),
    )
    if rc != 0:
        raise NativeBridgeError(f"gather_dense_failed:{rc}")
    arrays["scene_valid"] = arrays["scene_valid"].astype(bool)
    arrays["pos_mask"] = arrays["pos_mask"].astype(bool)
    arrays["action_valid"] = arrays["action_valid"].astype(bool)
    return arrays


def score_batch_ref(
    scores: np.ndarray,
    outcome_logits: np.ndarray,
    hp: np.ndarray,
    action_valid: np.ndarray,
    *,
    ascension: np.ndarray | None = None,
    arm: np.ndarray | None = None,
    receipt_ids: np.ndarray | None = None,
    policy_version: int = 0,
    sampling_seed: int = 20261206,
    temperature: float = 1.0,
    reward_table_11x53: np.ndarray | None = None,
    action_stride: int | None = None,
) -> dict[str, np.ndarray]:
    """Reference scorer parity helper mirroring ``_score_batch_cpu``."""
    scores_np = np.ascontiguousarray(scores, dtype=np.float32)
    if scores_np.ndim != 2:
        raise ValueError("scores must be 2D")
    rows, action_len = scores_np.shape
    outcome_np = np.ascontiguousarray(outcome_logits, dtype=np.float32)
    hp_np = np.ascontiguousarray(hp, dtype=np.float32)
    valid_np = np.ascontiguousarray(action_valid, dtype=np.uint8)
    if outcome_np.shape != (rows, 53) or hp_np.shape != (rows,):
        raise ValueError("shape mismatch")
    if valid_np.shape != (rows, action_len):
        raise ValueError("action_valid shape mismatch")
    asc_np = (np.zeros(rows, dtype=np.uint8) if ascension is None
              else np.ascontiguousarray(ascension, dtype=np.uint8))
    arm_np = (np.zeros(rows, dtype=np.uint8) if arm is None
              else np.ascontiguousarray(arm, dtype=np.uint8))
    receipt_np = (np.arange(1, rows + 1, dtype=np.uint64) if receipt_ids is None
                  else np.ascontiguousarray(receipt_ids, dtype=np.uint64))
    stride = action_len if action_stride is None else action_stride
    reward_np = None
    reward_ptr = None
    if reward_table_11x53 is not None:
        reward_np = np.ascontiguousarray(reward_table_11x53, dtype=np.float32)
        if reward_np.shape != (11, 53):
            raise ValueError("reward table must be 11x53")
        reward_ptr = ctypes.c_void_p(int(reward_np.ctypes.data))
    out = (Rl6NativeScoreRow * max(1, rows))()
    rc = lib().rl6_native_score_batch_ref(
        rows, action_len, stride,
        ctypes.c_void_p(int(scores_np.ctypes.data)),
        ctypes.c_void_p(int(outcome_np.ctypes.data)),
        ctypes.c_void_p(int(hp_np.ctypes.data)),
        ctypes.c_void_p(int(valid_np.ctypes.data)),
        ctypes.c_void_p(int(asc_np.ctypes.data)),
        ctypes.c_void_p(int(arm_np.ctypes.data)),
        ctypes.c_void_p(int(receipt_np.ctypes.data)),
        policy_version, sampling_seed, temperature, reward_ptr, out,
    )
    if rc != 0:
        raise NativeBridgeError(f"score_batch_ref_failed:{rc}")
    result: dict[str, np.ndarray] = {
        "action_index": np.zeros(rows, dtype=np.int64),
        "catalog_len": np.zeros(rows, dtype=np.int64),
        "arm": np.zeros(rows, dtype=np.uint8),
        "ascension": np.zeros(rows, dtype=np.uint8),
        "error_code": np.zeros(rows, dtype=np.uint8),
        "old_logp": np.zeros(rows, dtype=np.float32),
        "value": np.zeros(rows, dtype=np.float32),
        "hp": np.zeros(rows, dtype=np.float32),
        "outcome_probs": np.zeros((rows, 53), dtype=np.float32),
    }
    for i in range(rows):
        row = out[i]
        result["action_index"][i] = row.action_index
        result["catalog_len"][i] = row.catalog_len
        result["arm"][i] = row.arm
        result["ascension"][i] = row.ascension
        result["error_code"][i] = row.error_code
        result["old_logp"][i] = row.old_logp
        result["value"][i] = row.value
        result["hp"][i] = row.hp
        result["outcome_probs"][i, :] = np.ctypeslib.as_array(
            row.outcome_probs, shape=(53,))[:]
    return result


def greedy_connection(connection_id: int, fraction: float) -> bool:
    return bool(lib().rl6_native_greedy_connection(connection_id, fraction))


def chunk_crc(descriptor: Rl6ChunkDescriptor) -> int:
    return int(lib().rl6_native_chunk_crc(ctypes.byref(descriptor)))


# ---------------------------------------------------------------------------
# Gateway config bundle + lifecycle


@dataclass
class GatewayConfigBundle:
    struct: Rl6GatewayConfig
    keepalive: list[Any] = field(default_factory=list)


def build_gateway_config(
    *,
    bind_host: str | None = None,
    bind_port: int = 0,
    unix_path: str | os.PathLike[str] | None = None,
    shm_name: str | os.PathLike[str],
    shm_arena_bytes: int = 8 << 20,
    chunk_ring_capacity: int = 1024,
    schema_hash_u64: int | None = None,
    encoder_sha_u64: int = 0,
    vocab_version_token: int | None = None,
    vocabulary: Any | None = None,
    vocab_namespace_sizes: list[int] | None = None,
    vocab_field_paths: list[str] | None = None,
    num_io_shards: int = 8,
    num_decode_workers: int = 6,
    max_batch_rows: int = 256,
    hot_target_rows: int = 192,
    hot_max_wait_ms: float = 2.5,
    cold_max_wait_ms: float = 5.0,
    action_bucket_8: int = 1,
    episode_chunk_steps: int = 32,
    max_policy_lag: int = 6,
    temperature: float = 1.0,
    greedy_worker_fraction: float = 0.05,
    all_greedy: int = 0,
    sampling_seed: int = 20261206,
    page_prefix: str = "r20",
    reward_table_11x53: np.ndarray | None = None,
    verify_crc: int = 1,
    verify_digests: int = 1,
    audit_sample_modulus: int = 256,
    episode_log_path: str | os.PathLike[str] | None = None,
) -> GatewayConfigBundle:
    cfg = Rl6GatewayConfig()
    keepalive: list[Any] = []
    if unix_path is not None:
        unix_b: str | bytes = os.fspath(unix_path)
        if isinstance(unix_b, str):
            unix_b = unix_b.encode("utf-8")
        cfg.unix_path = unix_b
        keepalive.append(unix_b)
        if bind_host is not None:
            host_b = bind_host.encode("utf-8")
            cfg.bind_host = host_b
            keepalive.append(host_b)
    else:
        host_b = (bind_host if bind_host is not None else "127.0.0.1").encode("utf-8")
        cfg.bind_host = host_b
        keepalive.append(host_b)
    cfg.bind_port = int(bind_port)
    shm_b: str | bytes = os.fspath(shm_name)
    if isinstance(shm_b, str):
        shm_b = shm_b.encode("utf-8")
    cfg.shm_name = shm_b
    keepalive.append(shm_b)
    cfg.shm_arena_bytes = int(shm_arena_bytes)
    cfg.chunk_ring_capacity = int(chunk_ring_capacity)
    if schema_hash_u64 is None:
        schema_hash_u64 = RL6_P1V3_SCHEMA_HASH_U64
    cfg.schema_hash_u64 = int(schema_hash_u64)
    cfg.encoder_sha_u64 = int(encoder_sha_u64)

    if vocabulary is not None:
        ns_arr, paths_arr, path_bytes, field_count, version_token = _vocab_pack(vocabulary)
        keepalive.extend([ns_arr, paths_arr, path_bytes])
        cfg.vocab_namespace_sizes = ctypes.cast(ns_arr, ctypes.c_void_p)
        cfg.vocab_field_paths = ctypes.cast(paths_arr, ctypes.c_void_p)
        cfg.vocab_field_count = field_count
        if vocab_version_token is None:
            vocab_version_token = version_token
    elif vocab_field_paths is not None and vocab_namespace_sizes is not None:
        ns_list = list(vocab_namespace_sizes)
        if len(ns_list) < 16:
            ns_list.extend([0] * (16 - len(ns_list)))
        ns_arr = (ctypes.c_int32 * 16)(*ns_list[:16])
        path_bytes = [str(p).encode("utf-8") for p in vocab_field_paths]
        paths_arr = (ctypes.c_char_p * max(1, len(path_bytes)))(*path_bytes)
        keepalive.extend([ns_arr, paths_arr, path_bytes])
        cfg.vocab_namespace_sizes = ctypes.cast(ns_arr, ctypes.c_void_p)
        cfg.vocab_field_paths = ctypes.cast(paths_arr, ctypes.c_void_p)
        cfg.vocab_field_count = len(path_bytes)
    if vocab_version_token is None:
        vocab_version_token = 0
    cfg.vocab_version_token = int(vocab_version_token)

    cfg.num_io_shards = int(num_io_shards)
    cfg.num_decode_workers = int(num_decode_workers)
    cfg.max_batch_rows = int(max_batch_rows)
    cfg.hot_target_rows = int(hot_target_rows)
    cfg.hot_max_wait_ms = float(hot_max_wait_ms)
    cfg.cold_max_wait_ms = float(cold_max_wait_ms)
    cfg.action_bucket_8 = int(action_bucket_8)
    if int(episode_chunk_steps) < 1 or int(episode_chunk_steps) > RL6_MAX_CHUNK_ROWS:
        raise ValueError(
            f"rl6_native_chunk_steps_out_of_range: requested {episode_chunk_steps}, "
            f"supported range is 1..{RL6_MAX_CHUNK_ROWS}"
        )
    cfg.episode_chunk_steps = int(episode_chunk_steps)
    cfg.max_policy_lag = int(max_policy_lag)
    cfg.temperature = float(temperature)
    cfg.greedy_worker_fraction = float(greedy_worker_fraction)
    cfg.all_greedy = int(all_greedy)
    cfg.sampling_seed = int(sampling_seed)
    page_b = page_prefix.encode("utf-8")
    cfg.page_prefix = page_b
    keepalive.append(page_b)
    if reward_table_11x53 is not None:
        reward_np = np.ascontiguousarray(reward_table_11x53, dtype=np.float32)
        if reward_np.shape != (11, 53):
            raise ValueError("reward_table_11x53 must be shape (11, 53)")
        keepalive.append(reward_np)
        cfg.reward_table_11x53 = ctypes.c_void_p(int(reward_np.ctypes.data))
    cfg.verify_crc = int(verify_crc)
    cfg.verify_digests = int(verify_digests)
    cfg.audit_sample_modulus = int(audit_sample_modulus)
    if episode_log_path is not None:
        log_b: str | bytes = os.fspath(episode_log_path)
        if isinstance(log_b, str):
            log_b = log_b.encode("utf-8")
        cfg.episode_log_path = log_b
        keepalive.append(log_b)
    return GatewayConfigBundle(struct=cfg, keepalive=keepalive)


@dataclass
class StagingSlot:
    arrays: dict[str, np.ndarray]
    ptrs: Rl6DenseBatchPtrs


def _allocate_slot(max_rows: int, max_scene: int, max_action: int) -> StagingSlot:
    arrays = _alloc_dense_arrays(max_rows, max_scene, max_action)
    arrays["scene_valid"] = arrays["scene_valid"].astype(bool)
    arrays["pos_mask"] = arrays["pos_mask"].astype(bool)
    arrays["action_valid"] = arrays["action_valid"].astype(bool)
    # Rebuild raw uint8 views for C pointers while keeping bool views available.
    raw_arrays = dict(arrays)
    raw_arrays["scene_valid"] = arrays["scene_valid"].view(np.uint8)
    raw_arrays["pos_mask"] = arrays["pos_mask"].view(np.uint8)
    raw_arrays["action_valid"] = arrays["action_valid"].view(np.uint8)
    ptrs = _dense_ptrs(raw_arrays)
    return StagingSlot(arrays=arrays, ptrs=ptrs)


class Gateway:
    """Owns one native gateway handle plus preallocated AOT staging slots."""

    def __init__(
        self,
        config: GatewayConfigBundle | Rl6GatewayConfig | None = None,
        *,
        step_budget: int = 0,
        staging_slots: int = 2,
        max_rows: int = 256,
        max_scene: int = 256,
        max_action: int = 64,
        external_slot_ptrs: Sequence[tuple[int, ...]] | None = None,
        **config_overrides: Any,
    ) -> None:
        if type(step_budget) is not int or not 0 <= step_budget <= 1_000_000:
            raise ValueError("step_budget must be an integer in 0..1000000")
        if config is None:
            bundle = build_gateway_config(**config_overrides)
        elif isinstance(config, GatewayConfigBundle):
            bundle = config
        elif isinstance(config, Rl6GatewayConfig):
            bundle = GatewayConfigBundle(struct=config, keepalive=[config])
        else:
            raise TypeError("config must be a GatewayConfigBundle or Rl6GatewayConfig")
        # One bundle can configure multiple owners. Copy its pointer table,
        # retaining the original storage for the lifetime of this handle.
        self._config = Rl6GatewayConfig.from_buffer_copy(bundle.struct)
        self._config.step_budget = step_budget
        self.config_bundle = GatewayConfigBundle(struct=self._config, keepalive=[bundle])
        if external_slot_ptrs is not None:
            staging_slots = len(external_slot_ptrs)
        if not 1 <= int(staging_slots) <= RL6_MAX_STAGING_SLOTS:
            raise ValueError("staging_slots must be 1..8")
        self.num_staging_slots = int(staging_slots)
        self.max_rows = int(max_rows)
        self.max_scene = int(max_scene)
        self.max_action = int(max_action)
        self._slot_structs = (Rl6DenseBatchPtrs * self.num_staging_slots)()
        if external_slot_ptrs is not None:
            self.slots: list[StagingSlot] = []
            expected_ptrs = len(Rl6DenseBatchPtrs._fields_)
            for i, ptrs in enumerate(external_slot_ptrs):
                if len(ptrs) != expected_ptrs:
                    raise ValueError(
                        f"external_slot_ptrs must provide {expected_ptrs} pointers per slot"
                    )
                self._slot_structs[i] = Rl6DenseBatchPtrs(*[int(p) for p in ptrs])
        else:
            self.slots = [
                _allocate_slot(self.max_rows, self.max_scene, self.max_action)
                for _ in range(self.num_staging_slots)
            ]
            for i, slot in enumerate(self.slots):
                self._slot_structs[i] = slot.ptrs
        err = ctypes.create_string_buffer(512)
        self._handle = lib().rl6_gateway_create(
            ctypes.byref(self._config),
            self.num_staging_slots,
            self._slot_structs,
            self.max_rows,
            self.max_scene,
            self.max_action,
            err,
            ctypes.sizeof(err),
        )
        if not self._handle:
            message = err.value.decode("utf-8", errors="replace")
            raise NativeBridgeError(message or "rl6_gateway_create_failed")
        self._stopped = False
        self._destroyed = False
        self._started = False

    def __enter__(self) -> Gateway:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def start(self) -> int:
        rc = int(lib().rl6_gateway_start(self._handle))
        if rc != 0:
            raise NativeBridgeError(f"rl6_gateway_start_failed:{rc}")
        self._started = True
        return rc

    def bound_port(self) -> int:
        rc = int(lib().rl6_gateway_bound_port(self._handle))
        if rc < 0:
            raise NativeBridgeError(f"rl6_gateway_bound_port_failed:{rc}")
        return rc

    def set_policy_version(self, version: int) -> int:
        return int(lib().rl6_gateway_set_policy_version(self._handle, int(version)))

    def poll_batch(self, timeout_ms: int = 100) -> Rl6ReadyBatch | None:
        batch = Rl6ReadyBatch()
        rc = int(lib().rl6_gateway_poll_batch(self._handle, int(timeout_ms), ctypes.byref(batch)))
        if rc == 1:
            return batch
        if rc == 0:
            return None
        raise NativeBridgeError(f"rl6_gateway_poll_batch_failed:{rc}")

    def complete_batch(
        self,
        batch_id: int | Rl6ReadyBatch,
        scores: np.ndarray,
        outcome_logits: np.ndarray,
        hp: np.ndarray,
        action_stride: int | None = None,
    ) -> int:
        scores_np = np.ascontiguousarray(scores, dtype=np.float32)
        outcome_np = np.ascontiguousarray(outcome_logits, dtype=np.float32)
        hp_np = np.ascontiguousarray(hp, dtype=np.float32)
        if action_stride is None:
            if scores_np.ndim != 2:
                raise ValueError("action_stride required for 1-D scores")
            action_stride = int(scores_np.shape[1])
        bid = int(batch_id.batch_id if isinstance(batch_id, Rl6ReadyBatch) else batch_id)
        rc = int(lib().rl6_gateway_complete_batch(
            self._handle,
            bid,
            ctypes.c_void_p(int(scores_np.ctypes.data)),
            ctypes.c_void_p(int(outcome_np.ctypes.data)),
            ctypes.c_void_p(int(hp_np.ctypes.data)),
            int(action_stride),
        ))
        return rc

    def complete_batch_ptrs(
        self,
        batch_id: int,
        scores_ptr: int,
        outcome_logits_ptr: int,
        hp_ptr: int,
        action_stride: int,
    ) -> int:
        """Zero-copy pointer handoff for pinned GPU-owner D2H output buffers."""
        return int(lib().rl6_gateway_complete_batch(
            self._handle,
            int(batch_id),
            ctypes.c_void_p(int(scores_ptr)),
            ctypes.c_void_p(int(outcome_logits_ptr)),
            ctypes.c_void_p(int(hp_ptr)),
            int(action_stride),
        ))

    def fail_batch(self, batch_id: int | Rl6ReadyBatch, reason: str = "") -> int:
        bid = int(batch_id.batch_id if isinstance(batch_id, Rl6ReadyBatch) else batch_id)
        rc = lib().rl6_gateway_fail_batch(
            self._handle, bid, str(reason).encode("utf-8"))
        return int(rc)

    def stats(self) -> Rl6GatewayStats:
        stats = Rl6GatewayStats()
        rc = int(lib().rl6_gateway_get_stats(self._handle, ctypes.byref(stats)))
        if rc != 0:
            raise NativeBridgeError(f"rl6_gateway_get_stats_failed:{rc}")
        return stats

    def stats_dict(self) -> dict[str, Any]:
        stats = self.stats()
        out: dict[str, Any] = {}
        for name, *_ in Rl6GatewayStats._fields_:
            value = getattr(stats, name)
            if name.startswith("bucket_"):
                out[name] = [int(value[i]) for i in range(16)]
            else:
                out[name] = int(value)
        return out

    def drain_and_stop(self, drain_timeout_ms: int = 1000) -> int:
        if self._destroyed:
            return 0
        rc = int(lib().rl6_gateway_drain_and_stop(self._handle, int(drain_timeout_ms)))
        if rc == 0:
            self._stopped = True
        return rc

    def destroy(self) -> None:
        if self._destroyed or not self._handle:
            return
        lib().rl6_gateway_destroy(self._handle)
        self._handle = None
        self._destroyed = True
        self._stopped = True

    def close(self) -> None:
        if self._destroyed:
            return
        try:
            self.drain_and_stop(1000)
        finally:
            self.destroy()


# ---------------------------------------------------------------------------
# Read-only/writable SHM region reader for tests and Track C previews


_HEADER_FIELDS: dict[str, tuple[int, int, str]] = {}


def _init_header_fields() -> None:
    scalar_codes = {
        ctypes.c_uint64: "Q",
        ctypes.c_int64: "q",
        ctypes.c_uint32: "I",
        ctypes.c_int32: "i",
        ctypes.c_uint16: "H",
        ctypes.c_int16: "h",
        ctypes.c_uint8: "B",
        ctypes.c_int8: "b",
        ctypes.c_float: "f",
        ctypes.c_double: "d",
    }
    for name, ctype, *_ in Rl6RegionHeader._fields_:
        descriptor = getattr(Rl6RegionHeader, name)
        offset = int(descriptor.offset)
        size = int(descriptor.size)
        if ctype in scalar_codes:
            fmt = "<" + scalar_codes[ctype]
        elif isinstance(ctype, ctypes.Array) and ctype._type_ in scalar_codes:
            fmt = f"<{ctype._length_}{scalar_codes[ctype._type_]}"
        else:
            continue
        _HEADER_FIELDS[name] = (offset, size, fmt)


_init_header_fields()


class _LiveHeaderProxy:
    """Attribute proxy over the mapped ``Rl6RegionHeader`` bytes."""

    __slots__ = ("_reader",)

    def __init__(self, reader: ShmRegionReader) -> None:
        object.__setattr__(self, "_reader", reader)

    def __getattr__(self, name: str) -> Any:
        info = _HEADER_FIELDS.get(name)
        if info is None:
            raise AttributeError(name)
        reader = object.__getattribute__(self, "_reader")
        offset, size, fmt = info
        value = struct.unpack(fmt, reader._mmap[offset:offset + size])
        return value[0] if len(value) == 1 else value

    def __setattr__(self, name: str, value: Any) -> None:
        info = _HEADER_FIELDS.get(name)
        if info is None:
            raise AttributeError(name)
        reader = object.__getattribute__(self, "_reader")
        if not reader._writable:
            raise TypeError("SHM region was opened read-only")
        offset, size, fmt = info
        if fmt[1:2].isdigit() or (len(fmt) > 2 and fmt[1].isdigit()):
            values = tuple(int(v) for v in value)
            packed = struct.pack(fmt, *values)
        elif fmt[-1] in "fd":
            packed = struct.pack(fmt, float(value))
        else:
            packed = struct.pack(fmt, int(value))
        if len(packed) != size:
            raise ValueError("header field size mismatch")
        reader._mmap[offset:offset + size] = packed


class ShmRegionReader:
    """Map a filesystem-backed RL6 SHM region for inspection."""

    def __init__(self, path: str | os.PathLike[str], *, writable: bool = False) -> None:
        self.path = Path(path)
        self._writable = bool(writable)
        access_mode = mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ
        fd = os.open(self.path, os.O_RDWR if writable else os.O_RDONLY)
        try:
            self.size = os.fstat(fd).st_size
            self._mmap = mmap.mmap(fd, self.size, access=access_mode)
        finally:
            os.close(fd)
        self._header_proxy = _LiveHeaderProxy(self)
        self._chunk_desc_size = ctypes.sizeof(Rl6ChunkDescriptor)
        self._row_meta_size = ctypes.sizeof(Rl6RowMeta)

    @property
    def header(self) -> Any:
        return self._header_proxy

    def close(self) -> None:
        self._mmap.close()

    def __enter__(self) -> ShmRegionReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def chunk_slot(self, seq: int) -> Rl6ChunkDescriptor:
        capacity = int(self.header.chunk_ring_capacity)
        offset = int(self.header.chunk_ring_offset)
        slot = seq & (capacity - 1)
        base = offset + slot * self._chunk_desc_size
        return Rl6ChunkDescriptor.from_buffer_copy(self._mmap[base:base + self._chunk_desc_size])

    def chunks(self, start_seq: int | None = None) -> list[Rl6ChunkDescriptor]:
        if start_seq is None:
            start_seq = int(self.header.consumed_chunk_seq) + 1
        write_seq = int(self.header.write_chunk_seq)
        out = []
        for seq in range(int(start_seq), write_seq + 1):
            descriptor = self.chunk_slot(seq)
            if int(descriptor.chunk_id) == seq:
                out.append(descriptor)
        return out

    def row_pos(self, monotonic_offset: int) -> int:
        arena_bytes = int(self.header.arena_bytes)
        arena_offset = int(self.header.arena_offset)
        return arena_offset + (int(monotonic_offset) % arena_bytes)

    def row_bytes(self, monotonic_offset: int, total_row_bytes: int) -> bytes:
        base = self.row_pos(monotonic_offset)
        return bytes(self._mmap[base:base + int(total_row_bytes)])

    def row_meta(self, monotonic_offset: int) -> Rl6RowMeta:
        base = self.row_pos(monotonic_offset)
        return Rl6RowMeta.from_buffer_copy(self._mmap[base:base + self._row_meta_size])

    def row(self, monotonic_offset: int, total_row_bytes: int) -> dict[str, Any]:
        return parse_compact_row(self.row_bytes(monotonic_offset, total_row_bytes))

    def chunk_row_raw(self, descriptor: Rl6ChunkDescriptor, index: int) -> bytes:
        return self.row_bytes(
            int(descriptor.row_offsets[index]),
            int(descriptor.row_total_bytes[index]),
        )

    def chunk_row(self, descriptor: Rl6ChunkDescriptor, index: int) -> dict[str, Any]:
        return parse_compact_row(self.chunk_row_raw(descriptor, index))


def episode_id_of(descriptor: Rl6ChunkDescriptor) -> str:
    return bytes(descriptor.episode_id).split(b"\x00", 1)[0].decode("utf-8")


__all__ = [
    "CompactLayout",
    "Gateway",
    "GatewayConfigBundle",
    "NativeBridgeError",
    "RL6_ARM_CONTROL",
    "RL6_ARM_GREEDY",
    "RL6_CHUNK_FLAG_AUDIT_SAMPLED",
    "RL6_CHUNK_FLAG_HAS_BOUNDARY",
    "RL6_CHUNK_FLAG_HAS_SNAPSHOT",
    "RL6_CHUNK_FLAG_TERMINAL",
    "RL6_DHR1_FLAG_CONTROL_ARM",
    "RL6_DHR1_FLAG_GREEDY_ARM",
    "RL6_NATIVE_ABI_VERSION",
    "RL6_NATIVE_MAGIC",
    "RL6_OUTCOME_CLASSES",
    "RL6_P1V3_SCHEMA_HASH_U64",
    "RL6_REGION_CLOSED",
    "RL6_REGION_DRAINING",
    "RL6_REGION_RUNNING",
    "RL6_ROW_FLAG_COMMITTED",
    "RL6_ROW_FLAG_HAS_BOOTSTRAP",
    "RL6_ROW_FLAG_PROBLEM",
    "RL6_ROW_FLAG_SAVE_START",
    "Rl6ChunkDescriptor",
    "Rl6DenseBatchPtrs",
    "Rl6GatewayConfig",
    "Rl6GatewayStats",
    "Rl6NativeDecodeResult",
    "Rl6NativeScoreRow",
    "Rl6ReadyBatch",
    "Rl6RegionHeader",
    "Rl6RowMeta",
    "ShmRegionReader",
    "StagingSlot",
    "build_gateway_config",
    "chunk_crc",
    "compact_layout",
    "decode_one_compact",
    "decode_one_compact_result",
    "episode_id_of",
    "gather_dense",
    "greedy_connection",
    "lib",
    "native_abi_version",
    "parse_compact_row",
    "score_batch_ref",
]
