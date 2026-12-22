"""RL6 R20 Track C: native SHM reader, zero-re-decode learner source & launcher.

Verification coverage:
  1. C++17 ``shm_reader`` compiles warning-free under ``-Wall -Wextra`` and
     exports the clean ``extern "C"`` ABI into ``_rl6_native``.
  2. Synthetic SHM producer writes valid region headers, compact rows and
     chunk descriptors (terminal, 32-step boundary/bootstrap, policy-version
     switch, B2 problem, save_start, mixed actions <=8 / >8).
  3. T5 bit-exact PPO/GAE/B2 parity between ``Rl6ShmChunkSource`` and the
     equivalent ``.p1v3page + .rollout.bin`` loaded via ``Rl6ShardDataset``.
  4. Staleness filtering (lag <= 6 accepted, lag == 7 dropped), corrupt
     descriptor/payload CRC rejection, generation mismatch rejection and
     ``consumed_chunk_seq`` / ``arena_safe_tail`` advancement.
  5. 6-tier ``group_short_scenes`` pure ``(31,8)/(48,8)`` packing and
     ``rl6_warmup_shapes(short_scenes=True, action_bucket_8=True)``.
  6. R20 profile/launcher dry-run validation (legacy profiles stay valid).
  7. Background C++ microbatch prefetcher + CPU trainer ``run_live`` end-to-end.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.p1.rl6_sidecar import encode_binary_sidecar
from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import (
    BucketSpec,
    ColumnarWirePage,
    wire_rows_to_gpu_batch,
    write_page,
)
from stpd.rl.rl6_runner import (
    Rl6AdvantageConfig,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6RunnerError,
    Rl6ShardDataset,
    build_fixture_page,
    fixture_outcome_distribution,
    fixture_vocabulary,
    rl6_missing_warmup_shapes,
    rl6_warmup_shapes,
)
from stpd.rl.rl6_trainer import Rl6TrainConfig
from stpd.rl6_native import learner_source as ls
from stpd.rl6_native.build import build_native_library

REPO = Path(__file__).resolve().parents[2]
FASTCHAIN = REPO / "tools" / "friday" / "fastchain"
ACTION8_SPEC = BucketSpec(
    scene=(31, 48, 64, 96, 128, 192, 256), action=(8, 16, 32, 64))
FIXTURE_DENSE_SPEC = BucketSpec(scene=(256,), action=(64,))
FIELDS = (
    "entity_kind", "entity_def", "entity_aux_def", "entity_zone", "entity_flags",
    "entity_pos", "pos_mask", "scene_valid", "entity_nums",
    "entity_num_mask", "global_nums", "global_mask", "action_kind",
    "action_src_idx", "action_dst_idx", "action_valid", "action_nums",
    "action_num_mask",
)


# ---------------------------------------------------------------------------
# Synthetic SHM producer helpers (mirror abi.h exactly)


def rl6_layout(entities: int, actions: int) -> dict[str, int]:
    def align8(n: int) -> int:
        return (n + 7) // 8 * 8

    cur = 0
    out: dict[str, int] = {}
    specs = [
        ("off_entity_kind", entities * 2),
        ("off_entity_def", entities * 4),
        ("off_entity_aux_def", entities * 4),
        ("off_entity_zone", entities * 2),
        ("off_entity_flags", entities * 4),
        ("off_entity_pos", entities * 4),
        ("off_pos_mask", entities * 1),
        ("off_scene_valid", entities * 1),
        ("off_entity_nums", entities * ls.RL6_ENTITY_NUM_DIM * 4),
        ("off_entity_num_mask", entities * ls.RL6_ENTITY_NUM_DIM),
        ("off_global_nums", ls.RL6_GLOBAL_NUM_DIM * 4),
        ("off_global_mask", ls.RL6_GLOBAL_NUM_DIM),
        ("off_action_kind", actions * 2),
        ("off_action_src", actions * 4),
        ("off_action_dst", actions * 4),
        ("off_action_valid", actions * 1),
        ("off_action_nums", actions * 15 * 4),
        ("off_action_num_mask", actions * 15),
        ("off_outcome_probs", 53 * 4),
    ]
    for name, size in specs:
        out[name] = cur
        cur = align8(cur + size)
    out["payload_bytes"] = cur
    out["total_row_bytes"] = (192 + cur + 63) // 64 * 64
    return out


def _flat(values: object) -> np.ndarray:
    return np.asarray(values).reshape(-1)


def build_compact_row(md: dict, fields: dict[str, np.ndarray],
                      entities: int, actions: int,
                      probs: np.ndarray) -> tuple[bytes, dict[str, int]]:
    layout = rl6_layout(entities, actions)
    payload = bytearray(layout["payload_bytes"])

    def put_u16(off: int, vals: object) -> None:
        for i, v in enumerate(_flat(vals)):
            struct.pack_into("<H", payload, off + i * 2, int(v) & 0xFFFF)

    def put_u32(off: int, vals: object) -> None:
        for i, v in enumerate(_flat(vals)):
            struct.pack_into("<I", payload, off + i * 4, int(v) & 0xFFFFFFFF)

    def put_i32(off: int, vals: object) -> None:
        for i, v in enumerate(_flat(vals)):
            struct.pack_into("<i", payload, off + i * 4, int(v))

    def put_u8(off: int, vals: object) -> None:
        for i, v in enumerate(_flat(vals)):
            payload[off + i] = 1 if isinstance(v, (bool, np.bool_)) and bool(v) \
                else (0 if isinstance(v, (bool, np.bool_)) else int(v) & 0xFF)

    def put_bytes(off: int, arr: object, dtype: np.dtype) -> None:
        a = np.ascontiguousarray(arr, dtype=dtype).reshape(-1)
        payload[off:off + a.nbytes] = a.tobytes()

    put_u16(layout["off_entity_kind"], fields["entity_kind"][:entities])
    put_u32(layout["off_entity_def"], fields["entity_def"][:entities])
    aux = fields.get("entity_aux_def")
    if aux is not None:
        put_u32(layout["off_entity_aux_def"], aux[:entities])
    put_u16(layout["off_entity_zone"], fields["entity_zone"][:entities])
    put_u32(layout["off_entity_flags"], fields["entity_flags"][:entities])
    put_i32(layout["off_entity_pos"], fields["entity_pos"][:entities])
    put_u8(layout["off_pos_mask"], fields["pos_mask"][:entities])
    put_u8(layout["off_scene_valid"], fields["scene_valid"][:entities])
    put_bytes(layout["off_entity_nums"], fields["entity_nums"][:entities],
              np.float32)
    put_bytes(layout["off_entity_num_mask"],
              fields["entity_num_mask"][:entities], np.int8)
    put_bytes(layout["off_global_nums"], fields["global_nums"], np.float32)
    put_bytes(layout["off_global_mask"], fields["global_mask"], np.int8)
    put_u16(layout["off_action_kind"], fields["action_kind"][:actions])
    put_i32(layout["off_action_src"], fields["action_src_idx"][:actions])
    put_i32(layout["off_action_dst"], fields["action_dst_idx"][:actions])
    put_u8(layout["off_action_valid"], fields["action_valid"][:actions])
    put_bytes(layout["off_action_nums"], fields["action_nums"][:actions],
              np.float32)
    put_bytes(layout["off_action_num_mask"],
              fields["action_num_mask"][:actions], np.int8)
    put_bytes(layout["off_outcome_probs"],
              np.asarray(probs, dtype=np.float32), np.float32)

    meta = ls.Rl6RowMeta()
    meta.step_index = int(md["step"])
    meta.action_index = int(md["action"])
    meta.generation = int(md["generation"])
    meta.payload_bytes = layout["payload_bytes"]
    meta.payload_crc32 = zlib.crc32(bytes(payload)) & 0xFFFFFFFF
    meta.entity_count = entities
    meta.action_count = actions
    meta.catalog_len = actions
    meta.outcome_class = int(md["outcome_class"])
    meta.ascension = int(md.get("ascension", 10))
    meta.flags = int(md["flags"])
    meta.floor = int(md.get("floor", 5))
    meta.bosses_cleared = int(md.get("bosses", 0))
    meta.old_logp = float(md["old_logp"])
    meta.value = float(md["value"])
    meta.reward = float(md["reward"])
    meta.hp_target = float(md["hp_target"])
    meta.weight = float(md.get("weight", 1.0))
    meta.policy_version = int(md["policy_version"])
    meta.snapshot_id = int(md.get("snapshot_id", 0))
    meta.next_snapshot_id = int(md.get("next_snapshot_id", 0))
    raw = bytearray(layout["total_row_bytes"])
    raw[:192] = bytes(meta)
    raw[192:192 + len(payload)] = payload
    return bytes(raw), layout


def descriptor_crc(desc: ls.Rl6ChunkDescriptor) -> int:
    raw = bytearray(ls.descriptor_bytes(desc))
    raw[56:60] = b"\x00\x00\x00\x00"  # descriptor_crc32 field zeroed
    return zlib.crc32(bytes(raw[:800])) & 0xFFFFFFFF


class SyntheticShmRegion:
    """Producer-side writer of the exact Track A region layout."""

    def __init__(self, path: Path, *, arena_bytes: int = 8 * 1024 * 1024,
                 capacity: int = 64, max_policy_lag: int = 6,
                 schema_hash: int | None = None,
                 encoder_sha: int | None = None) -> None:
        self.path = Path(path)
        self.capacity = int(capacity)
        self.header_bytes = 320
        self.ring_offset = (self.header_bytes + 63) // 64 * 64
        self.arena_offset = (self.ring_offset + self.capacity * 896 + 63) // 64 * 64
        self.arena_bytes = int(arena_bytes)
        self.region_bytes = self.arena_offset + self.arena_bytes
        self.buf = bytearray(self.region_bytes)
        header = ls.Rl6RegionHeader.from_buffer(self.buf, 0)
        header.magic = ls.RL6_NATIVE_MAGIC
        header.abi_version = ls.RL6_NATIVE_ABI_VERSION
        header.header_bytes = self.header_bytes
        header.schema_hash_u64 = int(
            schema_hash if schema_hash is not None else schema.SCHEMA_HASH_U64)
        header.encoder_sha_u64 = int(
            encoder_sha if encoder_sha is not None else schema.ENCODER_SHA_U64)
        header.vocab_version_token = 0
        header.region_bytes = self.region_bytes
        header.chunk_ring_offset = self.ring_offset
        header.chunk_ring_capacity = self.capacity
        header.arena_offset = self.arena_offset
        header.arena_bytes = self.arena_bytes
        header.max_policy_lag = int(max_policy_lag)
        header.outcome_classes = 53
        header.state = 1
        self.cursor = 0
        self.seq = 0
        self.generation = 0
        self._flush()

    def _flush(self) -> None:
        self.path.write_bytes(self.buf)

    def alloc_row(self, raw: bytes) -> tuple[int, int, int]:
        total = len(raw)
        position = self.cursor % self.arena_bytes
        if position + total > self.arena_bytes:
            self.cursor += self.arena_bytes - position
        offset = self.cursor
        self.cursor += total
        pos = self.arena_offset + (offset % self.arena_bytes)
        self.buf[pos:pos + total] = raw
        self.generation += 1
        self._flush()
        return offset, total, self.generation

    def publish_chunk(self, desc: ls.Rl6ChunkDescriptor,
                      *, corrupt_crc: bool = False) -> tuple[int, ls.Rl6ChunkDescriptor]:
        self.seq += 1
        desc.chunk_id = self.seq
        desc.descriptor_crc32 = (0 if corrupt_crc else descriptor_crc(desc))
        slot = self.seq & (self.capacity - 1)
        pos = self.ring_offset + slot * 896
        self.buf[pos:pos + 896] = ls.descriptor_bytes(desc)
        header = ls.Rl6RegionHeader.from_buffer(self.buf, 0)
        header.write_chunk_seq = self.seq
        header.arena_write_cursor = self.cursor
        self._flush()
        return self.seq, desc

    def header(self) -> ls.Rl6RegionHeader:
        raw = self.path.read_bytes()[:self.header_bytes]
        return ls.Rl6RegionHeader.from_buffer_copy(raw)


def synthetic_row_fields(entities: int, actions: int, *,
                         action_index: int = 0) -> dict[str, np.ndarray]:
    """Deterministic dense fields for arbitrary scene/action widths."""
    e = int(entities)
    a = int(actions)
    entity_kind = np.full(e, 1, dtype=np.int64)
    entity_def = (np.arange(e, dtype=np.int64) % 3) + 1
    entity_zone = np.zeros(e, dtype=np.int64)
    entity_flags = np.zeros(e, dtype=np.int64)
    entity_pos = np.arange(e, dtype=np.int64)
    pos_mask = np.ones(e, dtype=np.bool_)
    scene_valid = np.ones(e, dtype=np.bool_)
    rng = np.random.default_rng(e * 1000 + a)
    entity_nums = rng.standard_normal((e, 28)).astype(np.float32) * 0.05
    entity_num_mask = np.ones((e, 28), dtype=np.int8)
    global_nums = np.zeros(14, dtype=np.float32)
    global_nums[0] = float(e)
    global_mask = np.ones(14, dtype=np.int8)
    action_kind = np.zeros(a, dtype=np.int64)
    action_src = np.full(a, -1, dtype=np.int64)
    action_dst = np.full(a, -1, dtype=np.int64)
    action_src[0] = 0
    action_dst[0] = min(1, e - 1)
    action_valid = np.ones(a, dtype=np.bool_)
    action_nums = np.zeros((a, 15), dtype=np.float32)
    action_num_mask = np.zeros((a, 15), dtype=np.int8)
    return {
        "entity_kind": entity_kind, "entity_def": entity_def,
        "entity_zone": entity_zone, "entity_flags": entity_flags,
        "entity_pos": entity_pos, "pos_mask": pos_mask,
        "scene_valid": scene_valid, "entity_nums": entity_nums,
        "entity_num_mask": entity_num_mask, "global_nums": global_nums,
        "global_mask": global_mask, "action_kind": action_kind,
        "action_src_idx": action_src, "action_dst_idx": action_dst,
        "action_valid": action_valid, "action_nums": action_nums,
        "action_num_mask": action_num_mask,
    }


def fixture_row_fields(batch: object, row: int) -> dict[str, np.ndarray]:
    return {name: getattr(batch, name)[row].numpy() for name in FIELDS}


def publish_spec_chunk(region: SyntheticShmRegion, spec: dict,
                       probs: np.ndarray, boundary: np.ndarray, *,
                       corrupt_crc: bool = False) -> ls.Rl6ChunkDescriptor:
    """Write one chunk from a row spec list."""
    desc = ls.Rl6ChunkDescriptor()
    desc.episode_key = zlib.crc32(spec["episode"].encode()) & 0xFFFFFFFF
    desc.policy_version = int(spec.get("policy_version", 0))
    desc.first_step = int(spec.get("start_step", 0))
    terminal = bool(spec["terminal"])
    desc.flags = (ls.RL6_CHUNK_FLAG_TERMINAL if terminal
                  else ls.RL6_CHUNK_FLAG_HAS_BOUNDARY
                  | ls.RL6_CHUNK_FLAG_HAS_SNAPSHOT)
    if not terminal:
        for i, value in enumerate(spec.get("boundary_probs", boundary)):
            desc.boundary_probs[i] = float(value)
        desc.bootstrap_value = float(spec.get("bootstrap_value", 0.77))
        desc.successor_snapshot_id = int(spec.get("successor_snapshot_id", 999))
    ep = spec["episode"].encode()[:63]
    ctypes.memmove(ctypes.addressof(desc) +
                   ls.Rl6ChunkDescriptor.episode_id.offset,
                   ep + b"\0" * (64 - len(ep)), 64)
    rows = spec["rows"]
    desc.row_count = len(rows)
    offsets: list[int] = []
    generations: list[int] = []
    totals: list[int] = []
    for index, row in enumerate(rows):
        last = index == len(rows) - 1
        terminal_row = bool(row.get("terminal", terminal and last))
        entities = int(row["entities"])
        actions = int(row["actions"])
        fields = row.get("fields")
        if fields is None:
            fields = synthetic_row_fields(entities, actions,
                                          action_index=int(row.get("action", 0)))
        flags = (ls.RL6_ROW_FLAG_COMMITTED | ls.RL6_ROW_FLAG_HAS_OUTCOME)
        if row.get("combat", True):
            flags |= ls.RL6_ROW_FLAG_COMBAT
        if row.get("problem", False):
            flags |= ls.RL6_ROW_FLAG_PROBLEM
        if row.get("save_start", False):
            flags |= ls.RL6_ROW_FLAG_SAVE_START
        if row.get("greedy", False):
            flags |= ls.RL6_ROW_FLAG_GREEDY
        if terminal_row:
            flags |= ls.RL6_ROW_FLAG_TERMINAL
        if (not terminal) and last:
            flags |= ls.RL6_ROW_FLAG_HAS_BOOTSTRAP
        if row.get("without_outcome", False):
            flags &= ~ls.RL6_ROW_FLAG_HAS_OUTCOME
        if row.get("without_committed", False):
            flags &= ~ls.RL6_ROW_FLAG_COMMITTED
        if row.get("flags_override") is not None:
            flags = int(row["flags_override"])
        step = int(row.get("step", spec.get("start_step", 0) + index))
        snapshot = int(row.get("snapshot_id", 1000 + region.generation + index + 1))
        next_snapshot = int(row.get("next_snapshot_id", snapshot + 1))
        predicted_generation = region.generation + 1
        meta_generation = (predicted_generation + 1
                           if row.get("mismatch_generation", False)
                           else predicted_generation)
        md = {
            "step": step,
            "action": int(row.get("action", 0)),
            "generation": meta_generation,
            "outcome_class": int(row.get(
                "outcome_class", 49 if terminal_row else 0)),
            "flags": flags,
            "old_logp": float(row.get("old_logp",
                                      -math.log(4.0) - 0.01 * (index + 1))),
            "value": float(row.get("value", 0.1 * index + 0.2 * (index + 1))),
            "reward": float(row.get("reward", 0.25 if last else 0.0)),
            "hp_target": float(row.get("hp_target", 10.0 + index)),
            "weight": float(row.get("weight", 1.0)),
            "policy_version": int(spec.get("policy_version", 0)),
            "snapshot_id": snapshot,
            "next_snapshot_id": next_snapshot,
            "ascension": int(row.get("ascension", 10)),
            "floor": int(row.get("floor", 5)),
            "bosses": int(row.get("bosses", 0)),
        }
        row_probs = row.get("probs")
        row_probs = probs if row_probs is None else row_probs
        raw, layout = build_compact_row(md, fields, entities, actions,
                                        row_probs)
        if row.get("corrupt_payload_crc", False):
            mutated = bytearray(raw)
            mutated[192 + 4] ^= 0x5A
            raw = bytes(mutated)
        offset, total, allocated_generation = region.alloc_row(raw)
        offsets.append(offset)
        generations.append(allocated_generation)
        totals.append(total)
    for index in range(len(rows)):
        desc.row_offsets[index] = offsets[index]
        desc.row_generations[index] = generations[index]
        desc.row_total_bytes[index] = totals[index]
    _, published = region.publish_chunk(desc, corrupt_crc=corrupt_crc)
    return published


def _read_region_header(path: Path) -> ls.Rl6RegionHeader:
    raw = Path(path).read_bytes()[:ctypes.sizeof(ls.Rl6RegionHeader)]
    return ls.Rl6RegionHeader.from_buffer_copy(raw)


# ---------------------------------------------------------------------------
# 1. build / ABI symbols / warning-free compile


def test_shm_reader_builds_warning_free_and_exports_abi() -> None:
    library = build_native_library(force=True)
    assert library.is_file()
    # Explicit -Wall -Wextra check over shm_reader.cpp itself.
    core = REPO / "python" / "stpd" / "rl6_native" / "core"
    cc = os.environ.get("CXX") or "c++"
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [cc, "-std=c++17", "-O2", "-fPIC", "-Wall", "-Wextra",
             f"-I{core}", "-c", str(core / "shm_reader.cpp"),
             "-o", str(Path(tmp) / "shm_reader.o")],
            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip() == "", result.stderr
    lib = ls.shm_reader_lib()
    for symbol in (
            "rl6_shm_reader_open", "rl6_shm_reader_open_ex",
            "rl6_shm_reader_poll_chunks",
            "rl6_shm_reader_extract_chunk_rows",
            "rl6_shm_reader_gather_microbatch",
            "rl6_shm_reader_advance_consumed", "rl6_shm_reader_close",
            "rl6_shm_reader_chunk_crc32", "rl6_shm_reader_last_error"):
        assert hasattr(lib, symbol), symbol
    # ABI struct sizes match the frozen header.
    assert ctypes.sizeof(ls.Rl6RegionHeader) == 320
    assert ctypes.sizeof(ls.Rl6RowMeta) == 192
    assert ctypes.sizeof(ls.Rl6ChunkDescriptor) == 896
    crc = ls.descriptor_crc32(ls.Rl6ChunkDescriptor())
    assert crc == descriptor_crc(ls.Rl6ChunkDescriptor())


# ---------------------------------------------------------------------------
# 2. synthetic producer including terminal, 32-row boundary, policy switch,
#    B2 problem, save_start and mixed actions <=8 / >8


def test_synthetic_region_round_trip_and_32step_boundary(tmp_path: Path) -> None:
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1),
                          dtype=np.float32)
    path = tmp_path / "r20-shm"
    region = SyntheticShmRegion(path, max_policy_lag=6)
    # 32-step non-terminal chunk with boundary/bootstrap, mixed actions, B2
    # problem and save_start flags.
    rows32 = []
    for index in range(32):
        actions = 8 if index < 16 else 10
        rows32.append({
            "entities": 31 if index < 16 else 48,
            "actions": actions,
            "problem": index in (0, 20),
            "save_start": index == 3,
            "outcome_probs": probs,
        })
    publish_spec_chunk(region, {
        "episode": "ep-32", "terminal": False, "policy_version": 0,
        "start_step": 0, "rows": rows32, "boundary_probs": boundary,
        "bootstrap_value": 0.42, "successor_snapshot_id": 2024,
    }, probs, boundary)
    # Terminal chunk at policy version 1.
    publish_spec_chunk(region, {
        "episode": "ep-term", "terminal": True, "policy_version": 1,
        "start_step": 0,
        "rows": [
            {"entities": 6, "actions": 4, "outcome_class": 0,
             "outcome_probs": probs},
            {"entities": 6, "actions": 4, "outcome_class": 49,
             "outcome_probs": probs, "terminal": True},
        ],
    }, probs, boundary)
    source = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=1,
        bucket_spec=ACTION8_SPEC, microbatch_rows=16, grad_accum_steps=2,
        action_bucket_8=True, short_scenes=True, compiled=True,
        problem_replay_weight=1.5, max_policy_lag=6, pin_memory=False)
    try:
        chunks, write_seq, state = source.poll_chunks()
        assert write_seq == 2 and state == 1
        assert len(chunks) == 2
        assert chunks[0].row_count == 32 and not chunks[0].terminal
        assert chunks[0].has_boundary
        assert chunks[1].terminal and chunks[1].policy_version == 1
        extracted, _ms = source.extract_chunks(chunks)
        assert extracted.rows == 34
        assert extracted.flags[0] & ls.RL6_ROW_FLAG_PROBLEM
        assert extracted.flags[3] & ls.RL6_ROW_FLAG_SAVE_START
        assert int(extracted.entity_count[0]) == 31
        assert int(extracted.action_count[20]) == 10
        derived, _ = source.derive_step(chunks, extracted)
        assert derived.rows == 34
        assert np.allclose(derived.outcome_soft.sum(axis=1), 1.0, atol=1e-4)
    finally:
        source.close()


# ---------------------------------------------------------------------------
# 3. T5 bit-exact PPO/GAE/B2 parity against .p1v3page + .rollout.bin


def _write_fixture_parity_chunks(
        tmp_path: Path, *, corrupted: tuple[int, ...] = ()) -> tuple[
            Path, list[Path], ls.Rl6ShmChunkDescriptor, np.ndarray, np.ndarray]:
    vocab = fixture_vocabulary()
    config = Rl6ModelConfig.mfast_256()
    page, _ = build_fixture_page(8, vocabulary=vocab, page_id="p-source")
    frames = [page.row(i) for i in range(8)]
    dense = wire_rows_to_gpu_batch(
        frames, FIXTURE_DENSE_SPEC, config=config, vocabulary=vocab,
        verify_digests=False)
    decoded = [wire.unpack_wire_row(f, vocabulary=vocab,
                                    verify_digests=False) for f in frames]
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1), dtype=np.float32)
    region_path = tmp_path / "parity-shm"
    region = SyntheticShmRegion(region_path, max_policy_lag=6)
    dense_rows = [fixture_row_fields(dense, index) for index in range(8)]

    def make_chunk(start: int, episode: str, *, terminal: bool,
                   problem_index: int = 0) -> ls.Rl6ChunkDescriptor:
        rows = []
        for offset in range(4):
            global_index = start + offset
            last = offset == 3
            entities = int(decoded[global_index].entities.entity_kind.shape[0])
            actions = int(decoded[global_index].actions.kind_id.shape[0])
            snapshot = 100 * (start + 1) + offset
            rows.append({
                "entities": entities, "actions": actions,
                "fields": dense_rows[global_index],
                "step": offset, "terminal": terminal and last,
                "problem": offset == problem_index,
                "save_start": offset == 1,
                "reward": 0.25 if last else 0.0,
                "value": 0.1 * offset + 0.2 * (global_index + 1),
                "old_logp": -math.log(4.0) - 0.01 * (offset + 1),
                "hp_target": 10.0 + offset,
                "outcome_class": 49 if (terminal and last) else 0,
                "outcome_probs": probs,
                "snapshot_id": snapshot,
                "next_snapshot_id": snapshot + 1,
                "corrupt_payload_crc": global_index in corrupted,
            })
        return publish_spec_chunk(region, {
            "episode": episode, "terminal": terminal, "policy_version": 0,
            "start_step": 0, "rows": rows,
            "boundary_probs": boundary, "bootstrap_value": 0.77,
            "successor_snapshot_id": 100 * (start + 1) + 4,
        }, probs, boundary)

    first = make_chunk(0, "ep-a", terminal=False)
    second = make_chunk(4, "ep-b", terminal=True)
    assert first.row_count == 4 and second.row_count == 4

    # Equivalent pages + binary .rollout.bin sidecars.
    pages: list[Path] = []
    for chunk_index, (chunk_terminal, start, episode) in enumerate(
            ((False, 0, "ep-a"), (True, 4, "ep-b"))):
        sub_frames = frames[start:start + 4]
        sub_page = ColumnarWirePage.build(
            sub_frames, page_id=f"parity-page-{chunk_index}")
        page_path = write_page(
            sub_page, tmp_path / f"parity-{chunk_index}.p1v3page",
            verify=False, atomic=False)
        rows_side = []
        for offset in range(4):
            last = offset == 3
            term = chunk_terminal and last
            bprob = None if term else (boundary if last else None)
            bval = None if term else (0.77 if last else None)
            snapshot = 100 * (start + 1) + offset
            extra: dict[str, object] = {}
            if not chunk_terminal and last:
                extra = {
                    "bootstrap_successor_snapshot_id": snapshot + 1,
                    "snapshot_id": snapshot,
                    "next_snapshot_id": snapshot + 1,
                }
            rows_side.append({
                "trajectory_id": episode, "step": offset,
                "action": 0, "old_logp": -math.log(4.0) - 0.01 * (offset + 1),
                "reward": 0.25 if last else 0.0,
                "value": 0.1 * offset + 0.2 * (start + offset + 1),
                "terminal": term, "combat": True,
                "outcome_class": 49 if term else 0,
                "hp_target": 10.0 + offset, "outcome_probs": probs,
                "boundary_probs": bprob, "problem": offset == 0,
                "weight": 1.0, "policy_version": 0, "ascension": 10,
                "bootstrap_value": bval, **extra,
            })
        sidecar_bytes = encode_binary_sidecar({
            "page_id": sub_page.page_id,
            "page_sha256": sub_page.page_sha256.hex(),
            "vocab_digest": vocab.digest,
            "schema_hash_u64": schema.SCHEMA_HASH_U64,
            "encoder_sha_u64": schema.ENCODER_SHA_U64,
            "policy_version": 0,
        }, rows_side)
        sidecar_path = page_path.with_name(page_path.name + ".rollout.bin")
        sidecar_path.write_bytes(sidecar_bytes)
        pages.append(page_path)
    return region_path, pages, first, probs, boundary


def test_t5_bit_exact_ppo_gae_b2_parity(tmp_path: Path) -> None:
    region_path, pages, _first, _probs, _boundary = (
        _write_fixture_parity_chunks(tmp_path))
    vocab = fixture_vocabulary()
    config = Rl6ModelConfig.mfast_256()
    advantage = Rl6AdvantageConfig(norm="by_combat", gae_lambda=0.99,
                                   combat_end_kappa=0.5)
    dataset = Rl6ShardDataset(
        pages, vocabulary=vocab, model_config=config,
        bucket_spec=ACTION8_SPEC, advantage=advantage,
        require_committed=True)
    source = ls.Rl6ShmChunkSource(
        str(region_path), rank=0, world_size=1, advantage=advantage,
        model_config=config, bucket_spec=ACTION8_SPEC,
        microbatch_rows=4, grad_accum_steps=2, action_bucket_8=True,
        short_scenes=True, compiled=True, problem_replay_weight=1.5,
        max_policy_lag=6, pin_memory=False)
    try:
        plan = source.select_step(
            step=0, epoch=0, seed=7, current_policy_version=0)
        assert plan is not None and plan.total_rows == 8
        derived = plan.derived
        assert derived.rows == len(dataset)
        assert derived.steps.tolist() == dataset._arr_steps.tolist()
        assert derived.actions.tolist() == dataset._arr_actions.tolist()
        # The exact shared derivation guarantees < 1e-6 (in fact bit-identical).
        for ours, theirs in (
                (derived.advantages, dataset._arr_advantages),
                (derived.outcome_adv, dataset._arr_outcome_adv),
                (derived.outcome_soft, dataset._arr_outcome_soft),
                (derived.hp_targets, dataset._arr_hp_targets),
                (derived.weights, dataset._arr_weights),
                (derived.old_logp, dataset._arr_old_logp)):
            np.testing.assert_allclose(
                np.asarray(ours, dtype=np.float64),
                np.asarray(theirs, dtype=np.float64),
                rtol=0.0, atol=1e-6)
        assert np.array_equal(derived.terminal, dataset._arr_terminal)
        assert np.array_equal(derived.combat, dataset._arr_combat)
        assert np.array_equal(derived.outcome_classes,
                              dataset._arr_outcome_classes)
        assert np.array_equal(derived.hp_valid, dataset._arr_hp_valid)
        for key, expected_val in dataset.advantage_stats.items():
            assert derived.advantage_stats[key] == expected_val, key
        # Dense C++ multi-threaded gather + targets parity per microbatch.
        batches, slot, gather_ms = source.build_microbatches(plan)
        assert len(batches) == 2 and gather_ms >= 0.0
        for micro, batch in enumerate(batches):
            indices = list(plan.groups[micro])
            reference = dataset.batch(indices, problem_replay_weight=1.5)
            for field_name in FIELDS:
                assert torch.equal(
                    getattr(batch.batch, field_name),
                    getattr(reference.batch, field_name)), field_name
            for field_name in (
                    "actions", "old_logp", "advantages", "outcome_classes",
                    "hp_targets", "policy_mask", "terminal_mask", "td_mask",
                    "hp_mask", "noncombat", "outcome_soft", "sample_weights"):
                ours_target = getattr(batch.targets, field_name)
                ref_target = getattr(reference.targets, field_name)
                if ref_target is None:
                    assert ours_target is None, field_name
                else:
                    assert ours_target is not None, field_name
                    assert torch.equal(ours_target, ref_target), field_name
        source.release_slot(slot)
    finally:
        source.close()
        dataset.close()


# ---------------------------------------------------------------------------
# 4. staleness, corrupt CRC, generation mismatch, consumed advancement


def _simple_region(path: Path, *, policy_version: int = 0,
                   row_count: int = 4, max_policy_lag: int = 6,
                   corrupt_crc: bool = False,
                   corrupt_payload: bool = False,
                   mismatch_generation: bool = False,
                   ) -> SyntheticShmRegion:
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1), dtype=np.float32)
    region = SyntheticShmRegion(path, max_policy_lag=max_policy_lag)
    rows = [
        {"entities": 6, "actions": 4, "problem": index == 0,
         "corrupt_payload_crc": corrupt_payload and index == 0,
         "mismatch_generation": mismatch_generation and index == 0,
         "outcome_probs": probs}
        for index in range(row_count)
    ]
    publish_spec_chunk(region, {
        "episode": f"pv{policy_version}", "terminal": True,
        "policy_version": policy_version, "start_step": 0, "rows": rows,
    }, probs, boundary, corrupt_crc=corrupt_crc)
    return region


def test_staleness_filtering_and_policy_version_switch(tmp_path: Path) -> None:
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1), dtype=np.float32)
    path = tmp_path / "stale-shm"
    region = SyntheticShmRegion(path, max_policy_lag=6)
    # pv=0 (stale at current 7, lag 7), pv=1 (lag 6 accepted), pv=0 terminal.
    for episode, pv, terminal in (("stale-old", 0, True),
                                  ("fresh-edge", 1, True)):
        rows = [
            {"entities": 6, "actions": 4, "outcome_class": 0,
             "outcome_probs": probs}
            for _ in range(4)
        ]
        rows[-1] = {"entities": 6, "actions": 4, "outcome_class": 49,
                    "outcome_probs": probs, "terminal": True}
        publish_spec_chunk(region, {
            "episode": episode, "terminal": terminal,
            "policy_version": pv, "start_step": 0, "rows": rows,
        }, probs, boundary)
    source = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=1, microbatch_rows=4,
        grad_accum_steps=1, action_bucket_8=True, short_scenes=True,
        compiled=False, max_policy_lag=6, pin_memory=False)
    try:
        # current=6: lag 6 accepted for pv=0; max_lag boundary.
        edge_region = _simple_region(tmp_path / "edge-shm", policy_version=0)
        edge_source = ls.Rl6ShmChunkSource(
            str(tmp_path / "edge-shm"), rank=0, world_size=1,
            microbatch_rows=4, grad_accum_steps=1, compiled=False,
            max_policy_lag=6, pin_memory=False)
        try:
            plan_edge = edge_source.select_step(
                step=0, current_policy_version=6)
            assert plan_edge is not None
            assert edge_source.diagnostics()["shm_stale_chunks_dropped"] == 0
        finally:
            edge_source.close()
        del edge_region, edge_source
        assert source.poll_chunks(from_seq=1, max_chunks=1)[0][0].seq == 1
        # Reset poll cursor on a fresh source at lag 7: chunk 1 is stale, chunk
        # 2 (pv=1) is accepted at lag 6.
        source.close()
        source = ls.Rl6ShmChunkSource(
            str(path), rank=0, world_size=1, microbatch_rows=4,
            grad_accum_steps=1, action_bucket_8=True, short_scenes=True,
            compiled=False, max_policy_lag=6, pin_memory=False)
        plan = source.select_step(step=0, current_policy_version=7)
        assert plan is not None
        assert len(plan.chunks) == 1 and plan.chunks[0].seq == 2
        assert plan.chunks[0].policy_version == 1
        assert source.diagnostics()["shm_stale_chunks_dropped"] == 1
        assert source.diagnostics()["expired_rows"] == 4
        assert source.diagnostics()["selected_rows"] == 4
        assert source.diagnostics()["pending_rows"] == 0
        # No fresh rows available after consuming the edge chunk.
        assert source.select_step(step=1, current_policy_version=7) is None
    finally:
        source.close()
    # lag == 7 dropped entirely.
    stale_region = _simple_region(tmp_path / "lag7-shm", policy_version=0)
    del stale_region
    stale_source = ls.Rl6ShmChunkSource(
        str(tmp_path / "lag7-shm"), rank=0, world_size=1,
        microbatch_rows=4, grad_accum_steps=1, compiled=False,
        max_policy_lag=6, pin_memory=False)
    try:
        assert stale_source.select_step(step=0, current_policy_version=7) is None
        assert stale_source.diagnostics()["shm_stale_chunks_dropped"] == 1
    finally:
        stale_source.close()


def test_corrupt_crc_generation_and_advance_consumed(tmp_path: Path) -> None:
    # Descriptor CRC corrupt -> poll fails closed.
    _simple_region(tmp_path / "bad-desc", corrupt_crc=True)
    source = ls.Rl6ShmChunkSource(
        str(tmp_path / "bad-desc"), rank=0, world_size=1,
        microbatch_rows=4, grad_accum_steps=1, pin_memory=False)
    try:
        with pytest.raises(Rl6RunnerError, match="rl6_shm_poll_failed"):
            source.select_step(step=0, current_policy_version=0)
    finally:
        source.close()
    # Payload CRC corrupt -> extract fails closed.
    _simple_region(tmp_path / "bad-payload", corrupt_payload=True)
    source = ls.Rl6ShmChunkSource(
        str(tmp_path / "bad-payload"), rank=0, world_size=1,
        microbatch_rows=4, grad_accum_steps=1, pin_memory=False)
    try:
        with pytest.raises(Rl6RunnerError, match="rl6_shm_extract_failed"):
            source.select_step(step=0, current_policy_version=0)
    finally:
        source.close()
    # Row generation mismatch -> extract fails closed.
    _simple_region(tmp_path / "bad-gen", mismatch_generation=True)
    source = ls.Rl6ShmChunkSource(
        str(tmp_path / "bad-gen"), rank=0, world_size=1,
        microbatch_rows=4, grad_accum_steps=1, pin_memory=False)
    try:
        with pytest.raises(Rl6RunnerError, match="rl6_shm_extract_failed"):
            source.select_step(step=0, current_policy_version=0)
    finally:
        source.close()
    # Gather generation mismatch -> negative error from C++ path.
    good = _simple_region(tmp_path / "good-gen", row_count=4)
    source = ls.Rl6ShmChunkSource(
        str(tmp_path / "good-gen"), rank=0, world_size=1,
        microbatch_rows=4, grad_accum_steps=1, pin_memory=False)
    try:
        plan = source.select_step(step=0, current_policy_version=0)
        assert plan is not None
        offsets = plan.derived.row_offsets[:4]
        generations = plan.derived.row_generations[:4]
        bad_generations = generations.copy()
        bad_generations[0] += 1
        with pytest.raises(Rl6RunnerError, match="rl6_shm_gather_failed"):
            source.gather_dense_rows(offsets, bad_generations, 4, 31, 8)
        batch = source.gather_dense_rows(offsets, generations, 4, 31, 8)
        assert batch.scene_len == 31 and batch.action_len == 8
        assert int(batch.entity_kind.shape[0]) == 4
        # Consumed sequence and safe arena tail advance on rank 0.
        source.advance_consumed(plan=plan)
        header = _read_region_header(tmp_path / "good-gen")
        assert int(header.consumed_chunk_seq) == 1
        expected_tail = max(
            int(plan.chunks[0].descriptor.row_offsets[i]) +
            int(plan.chunks[0].descriptor.row_total_bytes[i])
            for i in range(plan.chunks[0].row_count))
        assert int(header.arena_safe_tail) == expected_tail
        assert int(good.header().consumed_chunk_seq) == 1
    finally:
        source.close()
    # Rank 1 opens pure PROT_READ and cannot advance consumed.
    read_only = ls.Rl6ShmChunkSource(
        str(tmp_path / "good-gen"), rank=1, world_size=2,
        microbatch_rows=4, grad_accum_steps=1, pin_memory=False)
    try:
        with pytest.raises(Rl6RunnerError,
                           match="rl6_shm_advance_requires_rank_zero"):
            read_only.advance_consumed(consumed_seq=0, safe_arena_tail=0)
        lib = ls.shm_reader_lib()
        rc = int(lib.rl6_shm_reader_advance_consumed(
            read_only.handle, ctypes.c_uint64(1), ctypes.c_uint64(1)))
        assert rc == -6
    finally:
        read_only.close()


# ---------------------------------------------------------------------------
# 5. 6-tier grouping and warmup shapes


def test_six_tier_group_short_scenes_and_warmup_shapes(tmp_path: Path) -> None:
    # A tiny fake page view lets the dataset's grouping permutation run on
    # arbitrary shape counts without touching wire bytes.
    counts = np.zeros((16, 2), dtype=np.int64)
    # 8 rows (31,8) and 8 rows (48,8), interleaved in the input order.
    for index in range(16):
        counts[index] = (31, 8) if index % 2 == 0 else (48, 8)

    class _Page:
        row_count = 16

        def row_shape_counts(self):
            return counts

    class _FakeDataset:
        _pages = [_Page()]
        _arr_page_index = np.zeros(16, dtype=np.int64)
        _arr_page_row = np.arange(16, dtype=np.int64)

    local = list(range(16))
    grouped = Rl6ShardDataset.group_short_scenes(
        _FakeDataset(), local, rows_per_step=16, action_bucket_8=True)
    assert sorted(grouped) == list(range(16))
    assert len(grouped) == 16
    # Four-row microbatches: first two are pure (31,8), last two pure (48,8).
    for micro in range(4):
        rows = grouped[micro * 4:(micro + 1) * 4]
        entities = {int(counts[index, 0]) for index in rows}
        actions = {int(counts[index, 1]) for index in rows}
        if micro < 2:
            assert entities == {31} and actions == {8}
        else:
            assert entities == {48} and actions == {8}
    # 6-tier action ordering <=8 / 9..16 / >16 inside one scene tier.
    counts2 = np.array([[31, 20], [31, 8], [31, 12], [31, 8],
                        [31, 3], [31, 16], [31, 9]], dtype=np.int64)

    class _Page2:
        row_count = 7

        def row_shape_counts(self):
            return counts2

    class _FakeDataset2:
        _pages = [_Page2()]
        _arr_page_index = np.zeros(7, dtype=np.int64)
        _arr_page_row = np.arange(7, dtype=np.int64)

    ordered = Rl6ShardDataset.group_short_scenes(
        _FakeDataset2(), list(range(7)), rows_per_step=7,
        action_bucket_8=True)
    assert [int(counts2[i, 1]) for i in ordered[:3]] == [8, 8, 3]
    assert [int(counts2[i, 1]) for i in ordered[3:6]] == [12, 16, 9]
    assert int(counts2[ordered[6], 1]) == 20
    # Legacy 3-tier ordering is unchanged by default.
    legacy = Rl6ShardDataset.group_short_scenes(
        _FakeDataset2(), list(range(7)), rows_per_step=7)
    assert sorted(legacy) == list(range(7))
    action_tiers = [0 if counts2[i, 1] <= 16 else 1 for i in legacy]
    assert action_tiers == sorted(action_tiers)

    shapes = rl6_warmup_shapes(short_scenes=True, action_bucket_8=True)
    for required in ((31, 8), (48, 8), (96, 8)):
        assert required in shapes
    assert rl6_missing_warmup_shapes(
        shapes, action_bucket_8=True) == []
    legacy_shapes = rl6_warmup_shapes(short_scenes=True)
    assert (31, 8) not in legacy_shapes
    assert (31, 16) in legacy_shapes


def test_six_tier_shm_plan_packs_pure_31x8_and_48x8_microbatches(
        tmp_path: Path) -> None:
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1),
                          dtype=np.float32)
    path = tmp_path / "six-tier-shm"
    region = SyntheticShmRegion(path, max_policy_lag=6)
    rows = []
    for index in range(16):
        entities = 31 if index < 8 else 48
        rows.append({"entities": entities, "actions": 8,
                     "outcome_probs": probs})
    publish_spec_chunk(region, {
        "episode": "tier-ep", "terminal": True, "policy_version": 0,
        "start_step": 0, "rows": rows,
    }, probs, boundary)
    source = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=1, microbatch_rows=4,
        grad_accum_steps=4, bucket_spec=ACTION8_SPEC,
        action_bucket_8=True, short_scenes=True, compiled=True,
        pin_memory=False)
    try:
        plan = source.select_step(step=0, epoch=0, seed=3,
                                  current_policy_version=0)
        assert plan is not None
        assert plan.total_rows == 16
        assert plan.microbatch_shapes == (
            (31, 8), (31, 8), (48, 8), (48, 8))
        flattened = [row for group in plan.groups for row in group]
        assert sorted(flattened) == list(range(16))
        assert len(flattened) == len(set(flattened))
        # Each pure microbatch gathers into its exact bucketed shape.
        batches, slot, _ms = source.build_microbatches(plan)
        assert [b.batch.scene_len for b in batches] == [31, 31, 48, 48]
        assert [b.batch.action_len for b in batches] == [8, 8, 8, 8]
        source.release_slot(slot)
    finally:
        source.close()


# ---------------------------------------------------------------------------
# 6. launcher dry-run + R20 gpu.sh wiring + benchmark calibration helper


def test_r20_profile_and_legacy_profiles_dry_run_valid(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    site = FASTCHAIN / "site.example.toml"
    r20 = subprocess.run(
        [sys.executable, str(FASTCHAIN / "launch.py"),
         "--profile", str(FASTCHAIN / "rl6-r20.toml"),
         "--dry-run", "--site", str(site)],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=180)
    assert r20.returncode == 0, r20.stderr
    summary = json.loads(r20.stdout)
    assert summary["valid"] is True
    assert summary["checks_ok"] is True and summary["ok"] is True
    assert summary["inference_workers"] == 1
    assert summary["r20_native"] is True
    assert summary["mps"] is False and summary["mps_enabled"] is False
    assert "/dev/shm/rl6-r20-" in summary["shm_name"]
    assert summary["r20"]["graph_preset"] == "r20_native"
    inference = next(role for role in summary["roles"]
                     if role["role"] == "rl6-inference")
    learner = next(role for role in summary["roles"]
                   if role["role"] == "rl6-learner")
    assert "--r20-shm-name" in inference["command"]
    assert "--r20-native" in inference["command"]
    assert "--action-bucket-8" in learner["command"]
    assert "--shm-name" in learner["command"]
    assert "--tight-buckets" in learner["command"]
    checks = {item["name"]: item for item in summary["checks"]}
    assert checks["r20.mps-disabled"]["ok"]
    assert checks["r20.shm-path"]["ok"]
    assert checks["inference.mps-scope"]["ok"]
    assert "MPS disabled" in checks["inference.mps-scope"]["detail"]

    # Legacy profiles stay valid and never opt into R20/SHM.
    for name in ("rl6-r19.toml", "rl6-stage3.toml", "rl6-100m.toml"):
        done = subprocess.run(
            [sys.executable, str(FASTCHAIN / "launch.py"),
             "--profile", str(FASTCHAIN / name), "--dry-run",
             "--site", str(site)],
            capture_output=True, text=True, env=env, cwd=tmp_path,
            timeout=180)
        assert done.returncode == 0, (name, done.stderr)
        legacy = json.loads(done.stdout)
        assert legacy["valid"] is True, name
        assert legacy.get("r20_native") is False, name


def test_r20_gpu_sh_disables_mps_and_passes_shm_flags(tmp_path: Path) -> None:
    text = (FASTCHAIN / "gpu.sh").read_text()
    block = text[text.index("# --- RL6 opt-in branch"):
                 text.index("# --- end RL6 branch ---")]
    run = tmp_path / "run"
    run.mkdir()
    harness = tmp_path / "harness"
    harness.mkdir()
    shm_path = tmp_path / "rl6-r20-77"
    args_log = tmp_path / "roles-args.jsonl"
    (harness / "roles.py").write_text(
        f'''import json, os, signal, sys, time
from pathlib import Path
role = sys.argv[1]
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
with open({str(args_log)!r}, "a") as log:
    log.write(json.dumps({{"role": role, "argv": sys.argv[2:]}}) + "\\n")
if role == "rl6-inference":
    print(json.dumps({{"gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                      "shm": os.environ.get("FC_RL6_SHM_NAME"),
                      "mps": os.environ.get("CUDA_MPS_PIPE_DIRECTORY")}}), flush=True)
    Path(os.environ["FC_RL6_LISTENING_FILE"]).write_text("ready\\n")
    shm = os.environ.get("FC_RL6_SHM_NAME") or os.environ["FC_RL6_SHM_NAME"]
    Path(shm).write_bytes(b"shm")
    while True:
        time.sleep(0.05)
if role == "rl6-learner":
    admission = Path(os.environ["FC_RL6_SHM_ADMISSION_FILE"])
    assert not admission.exists()
    admission.touch()
    Path(os.environ["FC_RUN"], "learner-report.json").write_text(
        '{{"failure": null}}\\n')
    raise SystemExit(0)
if role == "rl6-nic-sampler":
    while True:
        time.sleep(0.05)
raise SystemExit(0)
''')
    shard = tmp_path / "shards"
    shard.mkdir()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    date_stub = bin_dir / "date"
    date_stub.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "+%s.%N" ]; then /usr/bin/python3 -c '
        '\'import time; print("%.9f" % time.time())\'; exit 0; fi\n'
        'if [ "$1" = "+%s%3N" ]; then /usr/bin/python3 -c '
        '\'import time; print("%d" % (time.time() * 1000))\'; exit 0; fi\n'
        'if [ "$1" = "-Is" ]; then shift; exec /bin/date "+%Y-%m-%dT%H:%M:%S%z" "$@"; fi\n'
        'exec /bin/date "$@"\n')
    date_stub.chmod(0o755)
    python_path = str(bin_dir / "python3")
    Path(python_path).write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "-c" ]; then\n'
        '  case "$2" in *sched_getaffinity*)\n'
        '    echo "0 1 2 3 4 5 6 7"; exit 0;; esac\n'
        'fi\n'
        'exec /usr/bin/python3 "$@"\n')
    Path(python_path).chmod(0o755)
    (bin_dir / "taskset").write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
    (bin_dir / "taskset").chmod(0o755)
    (bin_dir / "nvidia-smi").write_text(
        '#!/bin/sh\n'
        'case "$1" in\n'
        '  --query-gpu=index,name,memory.total)\n'
        '    printf "0, A100, 40960\\n1, A100, 40960\\n2, A100, 40960\\n";;\n'
        '  *) exit 0;;\n'
        'esac\n')
    (bin_dir / "nvidia-smi").chmod(0o755)
    psm = bin_dir / "ps"
    psm.write_text(
        '#!/bin/sh\npid=""\nwhile [ $# -gt 0 ]; do case "$1" in -p) pid=$2; shift 2;; '
        '*) shift;; esac; done\n[ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || exit 1\n'
        'echo S\n')
    psm.chmod(0o755)
    mps_log = tmp_path / "mps.log"
    mps = bin_dir / "nvidia-cuda-mps-control"
    mps.write_text(
        '#!/bin/sh\n'
        f'echo "$@" >> {str(mps_log)!r}\n'
        'exit 0\n')
    mps.chmod(0o755)
    listening = tmp_path / "listening-0"
    report = tmp_path / "report-0.json"
    log = tmp_path / "inference-0.log"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmpdir),
        "RUN": str(run),
        "FC_RUN": str(run),
        "FC_RL6": "1",
        "FC_RL6_R20_NATIVE": "1",
        "FC_RL6_SHM_NAME": str(shm_path),
        "FC_RL6_ACTION_BUCKET_8": "1",
        "FC_SERVICE_CARD": "0",
        "FC_LEARNER_VISIBLE": "1,2",
        "CUDA_VISIBLE_DEVICES": "0,1,2",
        "SLURM_JOB_ID": "77",
        "USER": "tester",
        "FC_LAUNCHER_STALE_SECONDS": "120",
        "FC_RL6_SHARD_DIR": str(shard),
        "FC_RL6_LOCAL_SHARDS": "0",
        "FC_RL6_LOCAL_PUBLISH": "0",
        "FC_RL6_INFERENCE_WORKERS": "1",
        "FC_RL6_LISTENING_FILES": str(listening),
        "FC_RL6_INFERENCE_REPORT_FILES": str(report),
        "FC_RL6_INFERENCE_EPISODE_FILES": "-",
        "FC_RL6_INFERENCE_PAGE_PREFIXES": "rl6",
        "FC_RL6_INFERENCE_LOG_FILES": str(log),
        "FC_RL6_INFERENCE_ENDPOINTS": f"unix://{tmp_path}/dhr1.sock",
        "FC_RL6_READY_FILE": str(run / "ready"),
        "FC_RL6_READY_TIMEOUT_S": "10",
        "FC_RL6_BENCHMARK": "0",
        "FC_RL6_ENV_NODES": "0",
        "FC_RL6_ENV_WORKERS_PER_NODE": "1",
        "FC_RL6_SERVICE_CORES": "2",
        "FC_RL6_RANK_CORES": "2",
        "FC_RL6_MILESTONE_EVERY": "0",
    }
    prefix = ("set -u\n"
              f"stop_once() {{ printf '%s\\n' \"$1\" > \"$RUN/STOP\"; }}\n"
              f"PY={python_path}\n"
              f"H={harness}\n")
    completed = subprocess.run(
        ["bash", "-c", prefix + block],
        env=env, capture_output=True, text=True, timeout=120)
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output[-4000:]
    assert "unbound variable" not in output
    assert "rl6 r20 native: single GPU owner" in completed.stdout
    assert "MPS disabled" in completed.stdout
    assert "mps daemon" not in completed.stdout
    assert not (tmp_path / "mps.log").exists()
    records = [json.loads(line) for line in args_log.read_text().splitlines()]
    inference_rec = next(r for r in records if r["role"] == "rl6-inference")
    learner_rec = next(r for r in records if r["role"] == "rl6-learner")
    assert "--r20-shm-name" in inference_rec["argv"]
    assert str(shm_path) in inference_rec["argv"]
    assert "--shm-name" in learner_rec["argv"]
    assert str(shm_path) in learner_rec["argv"]
    assert "--action-bucket-8" in learner_rec["argv"]
    # EXIT trap cleaned the SHM path.
    assert not shm_path.exists()
    # Syntax check separately.
    syntax = subprocess.run(["bash", "-n", str(FASTCHAIN / "gpu.sh")],
                            capture_output=True, text=True, timeout=30)
    assert syntax.returncode == 0, syntax.stderr


def test_r20_benchmark_calibration_and_steady_window_helper() -> None:
    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_benchmark as benchmark
    finally:
        sys.path.remove(str(FASTCHAIN))
    assert benchmark.R20_CALIBRATION_SHAPES == (
        (31, 8), (48, 8), (96, 8))
    report = benchmark.run_full_step_calibration(
        model_arch="mfast_192", device_name="cpu", total_rows=8,
        scene_lens=(31, 48, 96), action_len=8,
        action_bucket_8=True, microbatch_styles=((4, 2),), steps=1)
    assert report["action_bucket_8"] is True
    assert report["shapes"] == [[31, 8], [48, 8], [96, 8]]
    assert len(report["reports"]) == 3
    for entry in report["reports"]:
        assert entry["action_len"] == 8
        assert entry["scene_len"] in (31, 48, 96)
    steady = benchmark.evaluate_r20_steady_window(
        steady_window_seconds=60.0, steady_td_rows=120000,
        profile={"reference_rows_per_hour": 100_000_000.0})
    assert steady["schema"] == "stpd/rl6-r20-steady-window-1"
    assert steady["steady_window_seconds"] == 60.0
    assert steady["steady_td_rows"] == 120000
    assert steady["steady_td_rows_per_second"] == pytest.approx(2000.0)
    assert steady["steady_td_rows_per_hour"] == pytest.approx(7_200_000.0)
    assert steady["calibration_shapes"] == [[31, 8], [48, 8], [96, 8]]
    assert steady["reference_cleared"] is False
    with pytest.raises(Rl6RunnerError,
                       match="rl6_benchmark_invalid_steady_window"):
        benchmark.evaluate_r20_steady_window(
            steady_window_seconds=0.0, steady_td_rows=10)


# ---------------------------------------------------------------------------
# 7. background prefetch + CPU trainer end-to-end


def test_prefetch_background_gather_and_cpu_trainer_run_live(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gc

    previous = gc.get_threshold()
    callbacks = list(gc.callbacks)
    monkeypatch.setenv("FC_RL6_SHM_GC_BATCH", "1")
    admission = tmp_path / "admit"
    window = tmp_path / "window"
    monkeypatch.setenv("FC_RL6_WINDOW_START_FILE", str(window))
    monkeypatch.setenv("FC_RL6_SHM_ADMISSION_FILE", str(admission))
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1),
                          dtype=np.float32)
    path = tmp_path / "trainer-shm"
    region = SyntheticShmRegion(path, max_policy_lag=6)
    rows = []
    for index in range(8):
        rows.append({
            "entities": 6, "actions": 4,
            "problem": index == 0,
            "save_start": index == 2,
            "outcome_class": 49 if index == 7 else 0,
            "terminal": index == 7,
            "outcome_probs": probs,
        })
    publish_spec_chunk(region, {
        "episode": "train-ep", "terminal": True, "policy_version": 0,
        "start_step": 0, "rows": rows,
    }, probs, boundary)
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=4, dataset_rows=8192),
        device="cpu", seed=1, world_size=1, rank=0,
        publish_dir=None, compile_model=False, compile_mode="default",
        tight_buckets=True, short_scenes=True, action_bucket_8=True,
        shm_name=str(path), problem_replay_weight=1.5,
        max_policy_lag=6, grad_accum_steps=2, prefetch_workers=0,
        advantage=Rl6AdvantageConfig(norm="by_combat", gae_lambda=0.99,
                                     combat_end_kappa=0.5))
    vocabulary = fixture_vocabulary()
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    drain = tmp_path / "DRAIN"
    monkeypatch.setenv("FC_RL6_SHM_DRAIN_FILE", str(drain))
    checkpoint = trainer._ensure_final_full_checkpoint

    def checkpoint_after_drain():
        assert drain.is_file()
        assert admission.read_text() == "drain\n"
        return checkpoint()

    monkeypatch.setattr(trainer, "_ensure_final_full_checkpoint", checkpoint_after_drain)
    try:
        summary = trainer.run_live(
            shard_root=None, vocabulary=vocabulary, steps=1,
            wall_seconds=None, seed=1, fresh_only=True, no_wrap=True,
            step_metrics_dir=tmp_path)
    finally:
        trainer.close()
    assert summary["steps"] == 1
    assert summary["r20_native"] is True
    assert admission.is_file()
    metrics = json.loads((tmp_path / "rl6-steps-rank0.jsonl").read_text())
    assert float(drain.read_text()) >= metrics["t"]
    assert gc.get_threshold() == previous
    assert gc.callbacks == callbacks
    assert metrics["gc_threshold"] == [max(7000, previous[0]), previous[1], max(60, previous[2])]
    for key in ("opt_ms", "allreduce_ms", "fwd_bwd_ms", "loss", "value_loss",
                "terminal_loss", "entropy_ratio", "entropy_k2", "entropy_all",
                "approx_kl_k2", "approx_kl_all", "grad_norm", "lr_actor", "lr_head",
                "ema_decay", "clip_frac", "policy_rows"):
        assert metrics[key] == summary["last"][key]
    for key in ("chunk_len_mean", "effective_trajectory_len_mean",
                "chunk_version_span_mean", "chunk_version_span_max",
                "combat_hp_valid_rate", "k2_policy_row_rate"):
        assert metrics[key] is not None and math.isfinite(float(metrics[key])), key
    for key in ("shm_expired_rows", "shm_future_rows",
                "shm_selected_rows", "shm_pending_rows",
                "combat_rows", "noncombat_rows"):
        assert isinstance(metrics[key], int) and metrics[key] >= 0, key
    assert len(metrics["gc_collections"]) == len(gc.get_stats())
    assert metrics["gc_step_ms"] >= metrics["gc_update_ms"] >= 0
    assert metrics["h2d_ms"] >= 0 and metrics["h2d_issue_ms"] >= 0
    assert 0 < float(window.read_text()) <= metrics["t"]
    for key in ("weight_decay", "clip_high", "rare_policy_rows", "rare_clip_high_fraction"):
        assert metrics[key] == summary["last"][key]
    assert summary["shm_name"] == str(path)
    assert summary["shm_chunks_consumed"] == 1
    assert summary["shm_stale_chunks_dropped"] == 0
    assert summary["shm_gather_ms"] >= 0.0
    assert summary["shm_microbatch_shapes"] == ["31x8", "31x8"]
    assert summary["shm"]["shm_microbatch_shapes"] == ["31x8", "31x8"]
    assert summary["last"]["shm_chunks_consumed"] == 1
    assert summary["last"]["shm_prefetched_next"] is False
    header = _read_region_header(path)
    assert int(header.consumed_chunk_seq) == 1
    assert int(header.arena_safe_tail) > 0

    # Background prefetch thread populates microbatches and frees its slot.
    source = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=1, microbatch_rows=4,
        grad_accum_steps=2, bucket_spec=ACTION8_SPEC,
        action_bucket_8=True, short_scenes=True, compiled=True,
        problem_replay_weight=1.5, max_policy_lag=6, pin_memory=False)
    # Recreate a fresh region because consumed_chunk_seq advanced; poll from 1
    # still returns immutable descriptors in the ring for this test.
    plan = source.select_step(step=0, epoch=0, seed=5,
                              current_policy_version=0)
    assert plan is None or plan.total_rows == 8
    if plan is None:
        # New queue target: use a second fresh region for the prefetch check.
        path2 = tmp_path / "prefetch-shm"
        region2 = SyntheticShmRegion(path2, max_policy_lag=6)
        publish_spec_chunk(region2, {
            "episode": "prefetch-ep", "terminal": True, "policy_version": 0,
            "start_step": 0, "rows": rows,
        }, probs, boundary)
        source.close()
        source = ls.Rl6ShmChunkSource(
            str(path2), rank=0, world_size=1, microbatch_rows=4,
            grad_accum_steps=2, bucket_spec=ACTION8_SPEC,
            action_bucket_8=True, short_scenes=True, compiled=True,
            problem_replay_weight=1.5, max_policy_lag=6, pin_memory=False)
        plan = source.select_step(step=0, epoch=0, seed=5,
                                  current_policy_version=0)
    assert plan is not None
    handle = source.prefetch(plan)
    batches = source.complete_prefetch(handle)
    assert len(batches) == 2
    assert all(b.rows == 4 for b in batches)
    assert handle.gather_ms >= 0.0
    assert source.last_step_stats()["shm_gather_ms"] >= 0.0
    assert len(source._staging_pool) == 3
    source.release_slot(handle.slot_id)
    source.close()


def test_rank1_wire_rebuild_read_only_and_non_self_bootstrap(tmp_path: Path) -> None:
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1), dtype=np.float32)
    path = tmp_path / "wire-shm"
    region = SyntheticShmRegion(path, max_policy_lag=6)
    rows = [{"entities": 31 if i < 8 else 48, "actions": 8,
             "problem": i in (0, 9), "outcome_probs": probs}
            for i in range(16)]
    publish_spec_chunk(region, {
        "episode": "wire-ep", "terminal": True, "policy_version": 0,
        "start_step": 0, "rows": rows,
    }, probs, boundary)
    rank0 = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=2, microbatch_rows=4,
        grad_accum_steps=2, bucket_spec=ACTION8_SPEC,
        action_bucket_8=True, short_scenes=True, compiled=True,
        problem_replay_weight=1.5, max_policy_lag=6, pin_memory=False)
    rank1 = ls.Rl6ShmChunkSource(
        str(path), rank=1, world_size=2, microbatch_rows=4,
        grad_accum_steps=2, bucket_spec=ACTION8_SPEC,
        action_bucket_8=True, short_scenes=True, compiled=True,
        problem_replay_weight=1.5, max_policy_lag=6, pin_memory=False)
    try:
        plan0 = rank0.select_step(step=0, epoch=0, seed=11,
                                  current_policy_version=0)
        assert plan0 is not None
        payload = rank0.serialize_plan(plan0)
        plan1 = rank1.rebuild_plan_from_wire(payload)
        np.testing.assert_array_equal(plan0.derived.advantages,
                                      plan1.derived.advantages)
        np.testing.assert_array_equal(plan0.derived.outcome_soft,
                                      plan1.derived.outcome_soft)
        assert all(shape in ((31, 8), (48, 8)) for shape in
                   plan0.microbatch_shapes)
        flat0 = [i for group in plan0.groups for i in group]
        flat1 = [i for group in plan1.groups for i in group]
        assert sorted(flat0 + flat1) == list(range(16))
        assert len(set(flat0) & set(flat1)) == 0
        # Both ranks can gather their own microbatches directly from SHM.
        batches0, slot0, _ = rank0.build_microbatches(plan0)
        batches1, slot1, _ = rank1.build_microbatches(plan1)
        assert len(batches0) == 2 and len(batches1) == 2
        rank0.release_slot(slot0)
        rank1.release_slot(slot1)
        # Rank 1 cannot advance consumed.
        with pytest.raises(Rl6RunnerError,
                           match="rl6_shm_advance_requires_rank_zero"):
            rank1.advance_consumed(plan=plan1)
    finally:
        rank0.close()
        rank1.close()

    # Non-self-bootstrap invariant: boundary equals the last row's own outcome
    # distribution without HAS_SNAPSHOT must be rejected before PPO.
    bad_path = tmp_path / "self-bootstrap-shm"
    bad_region = SyntheticShmRegion(bad_path, max_policy_lag=6)
    rows_bad = [
        {"entities": 6, "actions": 4, "outcome_probs": probs}
        for _ in range(4)
    ]
    publish_spec_chunk(bad_region, {
        "episode": "self-bootstrap", "terminal": False,
        "policy_version": 0, "start_step": 0, "rows": rows_bad,
        "boundary_probs": probs, "bootstrap_value": 0.5,
    }, probs, probs)
    # Clear HAS_SNAPSHOT from the descriptor to make the self-boundary visible.
    desc = bad_region.buf[
        bad_region.ring_offset + (1 & (bad_region.capacity - 1)) * 896:
        bad_region.ring_offset + (1 & (bad_region.capacity - 1)) * 896 + 896]
    copied = ls.Rl6ChunkDescriptor.from_buffer_copy(bytes(desc))
    copied.flags &= ~ls.RL6_CHUNK_FLAG_HAS_SNAPSHOT
    copied.descriptor_crc32 = descriptor_crc(copied)
    bad_region.buf[
        bad_region.ring_offset + (1 & (bad_region.capacity - 1)) * 896:
        bad_region.ring_offset + (1 & (bad_region.capacity - 1)) * 896 + 896] = \
        ls.descriptor_bytes(copied)
    bad_region._flush()
    bad_source = ls.Rl6ShmChunkSource(
        str(bad_path), rank=0, world_size=1, microbatch_rows=4,
        grad_accum_steps=1, pin_memory=False)
    try:
        with pytest.raises(Rl6RunnerError, match="bootstrap_requires_successor"):
            bad_source.select_step(step=0, current_policy_version=0)
    finally:
        bad_source.close()

    # Terminal vs HAS_BOUNDARY conflict is rejected.
    conflict_path = tmp_path / "terminal-boundary-shm"
    conflict_region = SyntheticShmRegion(conflict_path, max_policy_lag=6)
    publish_spec_chunk(conflict_region, {
        "episode": "conflict", "terminal": True, "policy_version": 0,
        "start_step": 0,
        "rows": [{"entities": 6, "actions": 4, "outcome_class": 49,
                  "terminal": True, "outcome_probs": probs}],
    }, probs, boundary)
    conflict_slot = 1 & (conflict_region.capacity - 1)
    conflict_pos = conflict_region.ring_offset + conflict_slot * 896
    conflict_desc = ls.Rl6ChunkDescriptor.from_buffer_copy(
        bytes(conflict_region.buf[conflict_pos:conflict_pos + 896]))
    conflict_desc.flags |= ls.RL6_CHUNK_FLAG_HAS_BOUNDARY
    conflict_desc.descriptor_crc32 = descriptor_crc(conflict_desc)
    conflict_region.buf[conflict_pos:conflict_pos + 896] = \
        ls.descriptor_bytes(conflict_desc)
    conflict_region._flush()
    conflict_source = ls.Rl6ShmChunkSource(
        str(conflict_path), rank=0, world_size=1, microbatch_rows=1,
        grad_accum_steps=1, pin_memory=False)
    try:
        with pytest.raises(Rl6RunnerError,
                           match="rl6_shm_chunk_terminal_boundary_conflict"):
            conflict_source.select_step(step=0, current_policy_version=0)
    finally:
        conflict_source.close()


def test_two_step_prefetched_live_loop_advances_consumed_each_step(
        tmp_path: Path) -> None:
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1), dtype=np.float32)
    path = tmp_path / "two-step-shm"
    region = SyntheticShmRegion(path, max_policy_lag=6)
    for chunk_index in range(2):
        rows = [
            {"entities": 6, "actions": 4,
             "problem": index == 0,
             "outcome_class": 49 if index == 7 else 0,
             "terminal": index == 7,
             "outcome_probs": probs}
            for index in range(8)
        ]
        publish_spec_chunk(region, {
            "episode": f"two-step-{chunk_index}", "terminal": True,
            "policy_version": 0, "start_step": 0, "rows": rows,
        }, probs, boundary)
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=4, dataset_rows=8192),
        device="cpu", seed=2, world_size=1, rank=0, publish_dir=None,
        compile_model=False, compile_mode="default", tight_buckets=True,
        short_scenes=True, action_bucket_8=True, shm_name=str(path),
        problem_replay_weight=1.5, max_policy_lag=6, grad_accum_steps=2,
        prefetch_workers=0,
        advantage=Rl6AdvantageConfig(norm="by_combat", gae_lambda=0.99,
                                     combat_end_kappa=0.5))
    vocabulary = fixture_vocabulary()
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    try:
        summary = trainer.run_live(
            shard_root=None, vocabulary=vocabulary, steps=2,
            wall_seconds=None, seed=2, fresh_only=True, no_wrap=True)
    finally:
        trainer.close()
    assert summary["steps"] == 2
    assert summary["shm_chunks_consumed"] == 2
    assert summary["shm"]["shm_chunks_consumed"] == 2
    assert summary["last"]["shm_advanced_consumed_seq"] == 2
    assert summary["advantage_stats"] is not None
    header = _read_region_header(path)
    assert int(header.consumed_chunk_seq) == 2
    assert int(header.arena_safe_tail) > 0


def test_module_entry_uses_same_batch_class_as_shm(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    from stpd.rl import rl6_runner
    from stpd.rl6_native import learner_source

    def check_entry():
        assert rl6_runner.Rl6TrainingBatch is learner_source.Rl6TrainingBatch
        assert rl6_runner.Rl6RunnerError is learner_source.Rl6RunnerError
        return 73

    monkeypatch.setattr(rl6_runner, "main", check_entry)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(rl6_runner.__file__, run_name="__main__")
    assert exit_info.value.code == 73


def test_r22_poll_step_wire_parallel_extract_parity_and_corrupt_crc(
        tmp_path: Path) -> None:
    """R22: fast poll_step_wire + 8-thread parallel extract matches select_step
    bit-identically across rank 0 and rank 1, and fails closed on corrupt CRC."""
    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=2), dtype=np.float32)
    path = tmp_path / "r22-wire-shm"
    region = SyntheticShmRegion(path, max_policy_lag=4, capacity=256,
                                arena_bytes=16 << 20)
    # 2 stale chunks (v=0 when current=6, lag=6 > 4) + 36 fresh chunks (432 rows >= 256)
    for idx in range(2):
        rows = [
            {"entities": 6, "actions": 4, "problem": False,
             "outcome_class": 49 if r == 7 else 0, "terminal": r == 7,
             "outcome_probs": probs}
            for r in range(8)
        ]
        publish_spec_chunk(region, {
            "episode": f"stale-{idx}", "terminal": True,
            "policy_version": 0, "start_step": 0, "rows": rows,
        }, probs, boundary)
    for idx in range(36):
        is_term = (idx % 2 == 0)
        rows = [
            {"entities": 6 if idx % 3 else 18, "actions": 4 if idx % 4 else 10,
             "problem": (r == 0 and idx % 5 == 0),
             "outcome_class": 49 if (is_term and r == 11) else 0,
             "terminal": (is_term and r == 11),
             "outcome_probs": probs}
            for r in range(12)
        ]
        spec: dict[str, object] = {
            "episode": f"fresh-{idx}", "terminal": is_term,
            "policy_version": 5, "start_step": 0, "rows": rows,
        }
        if not is_term:
            spec["bootstrap_value"] = 0.25
            spec["has_snapshot"] = True
            spec["successor_snapshot_id"] = 9000 + idx
        publish_spec_chunk(region, spec, probs, boundary)

    ref_r0 = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=2, microbatch_rows=16,
        grad_accum_steps=8, pin_memory=False, max_policy_lag=4)
    fast_r0 = ls.Rl6ShmChunkSource(
        str(path), rank=0, world_size=2, microbatch_rows=16,
        grad_accum_steps=8, pin_memory=False, max_policy_lag=4)
    fast_r1 = ls.Rl6ShmChunkSource(
        str(path), rank=1, world_size=2, microbatch_rows=16,
        grad_accum_steps=8, pin_memory=False, max_policy_lag=4)
    try:
        ref_plan = ref_r0.select_step(
            step=7, epoch=0, seed=123, current_policy_version=6,
            required_rows=256)
        assert ref_plan is not None
        assert ref_plan.stale_dropped == 2

        wire = fast_r0.poll_step_wire(
            step=7, epoch=0, seed=123, current_policy_version=6,
            required_rows=256)
        assert wire is not None
        assert wire["stale_dropped"] == 2
        assert isinstance(wire["descriptors_blob"], bytes)
        assert isinstance(wire["fresh_seqs_bytes"], bytes)

        h0 = fast_r0.prefetch(None, wire_payload=wire)
        peer = fast_r0.peer_wire(wire)
        assert "descriptors_blob" not in peer
        assert fast_r1._read_selected(peer, page_size=3) == wire["descriptors_blob"]
        stride = len(wire["descriptors_blob"]) // wire["chunk_count"]
        sparse = dict(wire, chunk_count=2,
                      fresh_seqs_bytes=wire["fresh_seqs_bytes"][:8]
                      + wire["fresh_seqs_bytes"][-8:],
                      descriptors_blob=wire["descriptors_blob"][:stride]
                      + wire["descriptors_blob"][-stride:])
        assert fast_r1._read_selected(fast_r0.peer_wire(sparse)) == sparse["descriptors_blob"]
        with pytest.raises(Rl6RunnerError, match="peer_descriptor_mismatch"):
            fast_r1._read_selected(dict(peer, descriptor_sha256=b"wrong"))
        h1 = fast_r1.prefetch(None, wire_payload=peer)
        b0 = fast_r0.complete_prefetch(h0)
        b1 = fast_r1.complete_prefetch(h1)
        p0 = h0.plan
        p1 = h1.plan
        assert p0 is not None and p1 is not None
        assert p0.stale_dropped == 2
        assert p1.stale_dropped == 0  # rank > 0 must not double-count rank 0 poll stale drops
        assert p0.consumed_seq == ref_plan.consumed_seq == p1.consumed_seq
        assert p0.consumed_rows_end == ref_plan.consumed_rows_end == p1.consumed_rows_end
        assert p0.microbatch_shapes == ref_plan.microbatch_shapes
        assert p0.groups == ref_plan.groups
        assert np.array_equal(p0.derived.advantages, ref_plan.derived.advantages)
        assert np.array_equal(p1.derived.advantages, ref_plan.derived.advantages)
        assert np.array_equal(p0.derived.outcome_soft, ref_plan.derived.outcome_soft)
        assert np.array_equal(p0.derived.hp_targets, ref_plan.derived.hp_targets)
        assert p0.advantage_stats == ref_plan.advantage_stats == p1.advantage_stats
        assert len(b0) == 8 and len(b1) == 8
        fast_r0.release_slot(h0.slot_id)
        fast_r1.release_slot(h1.slot_id)

        # Corrupt one row payload byte inside parallel extract range; verify fail-closed
        bad_offset = int(p0.derived.row_offsets[200]) % region.arena_bytes
        payload_byte = region.arena_offset + bad_offset + ctypes.sizeof(ls.Rl6RowMeta) + 8
        region.buf[payload_byte] ^= 0xFF
        region._flush()
        with pytest.raises(Rl6RunnerError, match="rl6_shm_extract_failed"):
            fast_r0.rebuild_plan_from_wire(wire)
    finally:
        ref_r0.close()
        fast_r0.close()
        fast_r1.close()


def test_unconsumed_page_min_masks_unused_rows_and_descriptors():
    page = (ls.Rl6ChunkDescriptor * 3)()
    page[0].row_count = 1
    page[0].row_offsets[0] = 2**63 + 50
    page[1].row_count = 32
    page[1].row_offsets[:] = [2**63 + 90] * 31 + [2**63 + 7]
    assert ls._page_min_offset(page, 2) == 2**63 + 7
    page[1].row_offsets[18] = 0
    assert ls._page_min_offset(page, 2) == 0
    for invalid in (0, 33):
        page[1].row_count = invalid
        with pytest.raises(Rl6RunnerError, match="invalid_chunk_length"):
            ls._page_min_offset(page, 2)


def test_poll_preserves_page_boundary_and_ages_partial_chunks(tmp_path, monkeypatch):
    path = tmp_path / "partial-shm"
    region = SyntheticShmRegion(path, arena_bytes=65536, capacity=8192, max_policy_lag=4)
    # Publish in one write. Deliberately disorder the row offsets, leave junk
    # in unused slots, and place the largest live end in an expired chunk.
    monkeypatch.setattr(region, "_flush", lambda: None)
    expected = []
    for seq in range(1, 4101):
        d = ls.Rl6ChunkDescriptor()
        d.row_count = 2
        d.policy_version = {1: 0, 2: 11, 4099: 6}.get(seq, 10)
        d.row_offsets[0] = 2**60 if seq == 1 else seq
        d.row_offsets[1] = 2**61 if seq == 4099 else seq + 10
        d.row_offsets[2] = 2**64 - 1
        d.row_total_bytes[0] = 101
        d.row_total_bytes[1] = 50
        region.publish_chunk(d)
        if 3 <= seq <= 4098:
            expected.append(ls.descriptor_bytes(d))
    path.write_bytes(region.buf)
    with ls.Rl6ShmChunkSource(
            str(path), rank=0, world_size=1, microbatch_rows=4, grad_accum_steps=1,
            max_policy_lag=4, pin_memory=False) as src:
        first = src.poll_step_wire(step=0, current_policy_version=10, required_rows=8191)
        assert first["consumed_seq"] == 4098
        assert first["consumed_rows_end"] == 2**60 + 101
        assert first["descriptors_blob"] == b"".join(expected)
        assert first["stale_dropped"] == 2
        assert src.poll_step_wire(step=1, current_policy_version=10, required_rows=5) is None
        assert src.diagnostics()["pending_rows"] == 4
        last = src.poll_step_wire(step=1, current_policy_version=11, required_rows=2)
        assert last["consumed_seq"] == 4100
        assert last["consumed_rows_end"] == 2**61 + 50
        assert np.frombuffer(last["fresh_seqs_bytes"], dtype=np.uint64).tolist() == [4100]
        stats = src.diagnostics()
        assert stats["pending_rows"] == 0
        assert stats["selected_rows"] == 8194
        assert stats["expired_rows"] == 4
        assert stats["future_rows"] == 2
        assert stats["shm_stale_chunks_dropped"] == 3


def test_wide_tail_keeps_row_order_and_only_pads_last_slice(tmp_path):
    path = tmp_path / "wide-group"
    _simple_region(path)
    with ls.Rl6ShmChunkSource(
            str(path), rank=0, world_size=1, microbatch_rows=2048, grad_accum_steps=2,
            compiled=True, short_scenes=True, action_bucket_8=True, pin_memory=False) as src:
        scenes = np.full(4096, 85)
        actions = np.full(4096, 16)
        scenes[-1], actions[-1] = 177, 242
        data = ls.Rl6ShmDerivedStep(rows=4096, entity_counts=scenes, action_counts=actions)
        groups, shapes, dropped, local, _ = src._group_rows(
            data, seed=0, step=0, epoch=0, required_rows=4096)
        assert (dropped, local) == (0, 4096)
        assert list(map(len, groups)) == [2048, 1920, 128]
        assert shapes == [(96, 16), (96, 16), (192, 242)]
        actions[-1] = 64
        regular, *_ = src._group_rows(data, seed=0, step=0, epoch=0, required_rows=4096)
        assert groups[0] == regular[0]
        assert groups[1] + groups[2] == regular[1]
        actions[-129:] = 242
        dense, shapes, *_ = src._group_rows(data, seed=0, step=0, epoch=0, required_rows=4096)
        assert list(map(len, dense)) == [2048, 1792, 128, 128]
        assert sorted(i for g in dense for i in g) == list(range(4096))
        assert shapes[-1] == (192, 242)


def test_wide_scene_with_narrow_actions_stays_in_tail(tmp_path):
    path = tmp_path / "scene-tail"
    _simple_region(path)
    with ls.Rl6ShmChunkSource(
            str(path), rank=0, world_size=1, microbatch_rows=2048, grad_accum_steps=2,
            compiled=True, short_scenes=True, action_bucket_8=True, pin_memory=False) as src:
        scenes, actions = np.full(4096, 85), np.full(4096, 16)
        scenes[0], actions[0] = 336, 1
        data = ls.Rl6ShmDerivedStep(rows=4096, entity_counts=scenes, action_counts=actions)
        groups, shapes, dropped, local, _ = src._group_rows(
            data, seed=0, step=0, epoch=0, required_rows=4096)
        assert (dropped, local) == (0, 4096)
        assert list(map(len, groups)) == [2048, 1920, 128]
        assert shapes == [(96, 16), (96, 16), (336, 16)]
        assert groups[-1][-1] == 0
        assert sorted(i for group in groups for i in group) == list(range(4096))


@pytest.mark.parametrize("compiled", [True, False])
def test_scattered_long_rows_preserve_one_step(tmp_path, compiled):
    path = tmp_path / "scattered"
    _simple_region(path)
    with ls.Rl6ShmChunkSource(
            str(path), rank=0, world_size=1, microbatch_rows=2048, grad_accum_steps=1,
            compiled=compiled, short_scenes=False, pin_memory=False) as src:
        scenes = np.full(2048, 85)
        actions = np.full(2048, 16)
        data = ls.Rl6ShmDerivedStep(rows=2048, entity_counts=scenes, action_counts=actions)
        args = dict(seed=4, step=0, epoch=0, required_rows=2048)
        (original,), *_ = src._group_rows(data, **args)
        scenes[original[6]] = 2048
        actions[original[955]] = 1024
        scenes[original[-1]] = 385
        groups, shapes, dropped, local, _ = src._group_rows(data, **args)
        assert (dropped, local) == (0, 2048)
        assert [i for group in groups for i in group] == original
        assert len(groups[0]) == 4 and len(groups[-1]) == 64
        for group, (scene, action) in zip(groups, shapes, strict=True):
            assert scene >= scenes[group].max() and action >= actions[group].max()
            if scene > 256 or action > 64:
                assert len(group) * max(scene, action)**2 <= 128 * 384**2
