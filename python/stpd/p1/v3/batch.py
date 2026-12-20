"""Immutable columnar wire pages and the fast wire -> ``Rl6GpuBatch`` bridge.

The Track 1 wire codec (:mod:`stpd.p1.v3.wire`) is the single source of truth
for a public decision row.  This module adds the two things the Track 2 learner
needs without duplicating that contract:

* :class:`ColumnarWirePage` -- a *packed*, immutable page of ``N`` self-delimited
  ``stpd/p1-v3-wire-1`` rows.  Inference and training mmap the exact same bytes,
  and :meth:`ColumnarWirePage.row` returns a zero-copy read-only memoryview, so
  a prepared row never crosses a 10GbE raw-packet round trip again.  Pages carry
  a CRC-32 over the data *and* the index, per-row SHA-256 digests and a whole
  page SHA-256; :func:`open_page` fails closed on any of them.
* :func:`wire_rows_to_gpu_batch` -- a vectorised NumPy conversion from decoded
  rows (or the raw wire bytes) into Track 2's dense :class:`Rl6GpuBatch`
  tensors.  It preserves the explicit tri-state numeric contract (``N/A`` vs
  ``missing`` vs a present value), the ordered/unordered view semantics that
  drive RoPE (``draw``/``deck`` get ``pos_mask=False``), variable-length action
  operands and per-target previews, and bucket-aligned padding.  A row is never
  truncated: beyond the last common bucket the exact length is used.

Dense-batch feature layout
--------------------------
Track 2's batch contract is fixed-width, so this bridge defines the semantic
projection once and both the learner and inference read it:

Wire tri-state codes are ``0`` N/A, ``1`` missing and ``2`` value; Track 2's
dense mask codes are ``0`` N/A, ``1`` present and ``2`` missing.  The bridge
translates them explicitly (:func:`_model_mask`); a wire byte is never copied
through as a mask.

``entity_nums`` (36 features)::

    0 hp            1 max_hp        2 block         3 incoming
    4 incoming_hits 5 cost          6 damage        7 hits
    8 enchant_amount 9 gold         10 counter      11 passive
    12 evoke        13 charges      14 slot         15 status_stacks
    16 preview_damage_to_entity  17 preview_block_to_entity
    18 intent_history_length     19 intent_history_attack_count
    20..23 intent_history_slot{0..3}_kind
    24..27 intent_history_slot{0..3}_signature
    28 map_x        29 map_y        30 map_reach_monster 31 map_reach_elite
    32 map_reach_rest 33 map_reach_shop 34 map_reach_event 35 map_reach_treasure

``global_nums`` (22 features)::

    0 energy  1 stars  2 round  3 turn  4 floor  5 ascension  6 act  7 scene_family
    8 cards_played_this_turn   9 attacks_played_this_turn
    10 skills_played_this_turn 11 powers_played_this_turn
    12 free_travel_times_used   13 free_travel_used_up
    14 shop_purge_cost          15 shop_available
    16 select_min               17 select_max
    18 select_count             19 select_mode
    20 select_can_confirm       21 select_can_skip

``action_nums`` (15 features)::

    0 operand_count  1 preview_count  2 target_count  3 mapped
    4 subject_kind   5 target_kind    6 preview_damage_total  7 preview_block_total
    8 preview_target_count  9 preview_damage_max  10 preview_damage_min
    11 preview_damage_sumsq 12 preview_block_max  13 preview_block_min
    14 preview_signature

Per-target previews stay complete in the immutable page.  Besides the aggregate
damage/block totals they also feed the distinct-target count, the per-action
min/max and sum-of-squares of the public damage/block previews, and the summed
incoming preview damage/block on each preview target entity.  A change in the
distribution of per-target damage therefore changes the model input even when
the total is identical.

The public combat-turn counters, ``turn_number``, ``free_travel`` and enemy
``intent_history`` are produced by the encoder as versioned extension facts
(``scene.content.context`` / ``run.content``) and projected here into the dense
tensors.  They are not hidden fields: the extension path is public and a private
``move_id``/draw-order/RNG field is dropped before the wire.
``bosses_cleared`` is the confirmed cumulative public witness count (a named
Boss absorbs the anonymous act-advance witness for the same act, while a
second anonymous Boss with ``is_second_boss``/``boss_slot`` stays distinct); the
act's ``run_bosses`` roster is kept separate and never counted as cleared
progress.

``entity_flags`` is a per-kind bitfield: card ``CardFlag`` bits for ``CARD`` and
``intent_kind | intent_known << 8 | def_known << 9`` for ``ENEMY`` (other kinds
are zero). ``entity_zone``/``entity_pos`` come from one primary view per entity,
chosen by ``hand > usable potions > discard/exhaust > shop > select > reward >
playable > preview > deck > draw``; only the ordered roles (hand, discard,
exhaust, usable potions) set ``pos_mask``. ``bosses_cleared`` is the public
``run_bosses`` witness count -- the wire's only public Boss-progress fact.

Unknown definitions keep their text on the wire and are surfaced through
``text_ids``/``text_valid``/``text_owner`` only when at least one entity has an
unknown definition.  Text is byte-tokenised (``byte + 1``, ``0`` is padding) with
``TEXT_SEPARATOR_ID`` between name and description; the model's text encoder is
therefore called exactly zero times for a fully known page.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import mmap
import os
import re
import struct
import tempfile
import zlib
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_model import Rl6GpuBatch, Rl6ModelConfig, validate_batch_host
from stpd.rl.rl6_heads import BOSS_TOTALS, NUM_MISSING, NUM_NA, NUM_PRESENT

from . import schema, wire
from .schema import EntityKind, P1v3Row, TriState, ViewRole

PAGE_MAGIC = b"P1PG"
PAGE_VERSION = 1
PAGE_ID_BYTES = 64
# magic, version, header_bytes, flags, row_count, index_bytes, reserved,
# data_bytes, total_bytes, data_crc32, index_crc32, page_sha256, page_id
PAGE_HEADER = struct.Struct("<4sHHIIIIQQII32s64s")
PAGE_HEADER_BYTES = PAGE_HEADER.size
U64 = np.dtype("<u8")

TEXT_SEPARATOR_ID = 257
TEXT_FALLBACK_ID = 1
_TINY_TEXT = b"?"

DENSE_ENTITY_KIND_STATUS = 13
DENSE_ENTITY_KIND_BOSS = 14
DENSE_ENTITY_KIND_EVENT = 15

DENSE_ZONE_STATUS_PLAYER = 12
DENSE_ZONE_STATUS_ENEMY = 13
DENSE_ZONE_STATUS_COMPANION = 14
DENSE_ZONE_STATUS_OTHER = 15
DENSE_ZONE_BOSS = 16
DENSE_ZONE_EVENT = 17

ENTITY_NUMERIC_FEATURES: tuple[str, ...] = (
    "hp", "max_hp", "block", "incoming", "incoming_hits", "cost", "damage",
    "hits", "enchant_amount", "gold", "counter", "passive", "evoke", "charges",
    "slot", "status_stacks",
    "preview_damage_to_entity", "preview_block_to_entity",
    "intent_history_length", "intent_history_attack_count",
    "intent_history_slot0_kind", "intent_history_slot1_kind",
    "intent_history_slot2_kind", "intent_history_slot3_kind",
    "intent_history_slot0_signature", "intent_history_slot1_signature",
    "intent_history_slot2_signature", "intent_history_slot3_signature",
    "map_x", "map_y", "map_reach_monster", "map_reach_elite",
    "map_reach_rest", "map_reach_shop", "map_reach_event", "map_reach_treasure",
)
GLOBAL_NUMERIC_FEATURES: tuple[str, ...] = (
    "energy", "stars", "round", "turn", "floor", "ascension", "act", "scene_family",
    "cards_played_this_turn", "attacks_played_this_turn",
    "skills_played_this_turn", "powers_played_this_turn",
    "free_travel_times_used", "free_travel_used_up",
    "shop_purge_cost", "shop_available",
    "select_min", "select_max", "select_count", "select_mode",
    "select_can_confirm", "select_can_skip",
)
ACTION_NUMERIC_FEATURES: tuple[str, ...] = (
    "operand_count", "preview_count", "target_count", "mapped", "subject_kind",
    "target_kind", "preview_damage_total", "preview_block_total",
    "preview_target_count", "preview_damage_max", "preview_damage_min",
    "preview_damage_sumsq", "preview_block_max", "preview_block_min",
    "preview_signature",
)
GLOBAL_SCENE_FAMILY_INDEX = GLOBAL_NUMERIC_FEATURES.index("scene_family")
GLOBAL_TURN_INDEX = GLOBAL_NUMERIC_FEATURES.index("turn")
GLOBAL_CARDS_PLAYED_INDEX = GLOBAL_NUMERIC_FEATURES.index("cards_played_this_turn")
GLOBAL_TURN_COUNTER_FEATURES = (
    "cards_played_this_turn", "attacks_played_this_turn",
    "skills_played_this_turn", "powers_played_this_turn",
)
GLOBAL_FREE_TRAVEL_FEATURES = (
    "free_travel_times_used", "free_travel_used_up",
)
ENTITY_PREVIEW_DAMAGE_INDEX = ENTITY_NUMERIC_FEATURES.index("preview_damage_to_entity")
ENTITY_PREVIEW_BLOCK_INDEX = ENTITY_NUMERIC_FEATURES.index("preview_block_to_entity")
ENTITY_INTENT_HISTORY_LENGTH_INDEX = ENTITY_NUMERIC_FEATURES.index(
    "intent_history_length")
ENTITY_INTENT_HISTORY_ATTACKS_INDEX = ENTITY_NUMERIC_FEATURES.index(
    "intent_history_attack_count")
ENTITY_INTENT_HISTORY_SLOT_KIND_INDEX = ENTITY_NUMERIC_FEATURES.index(
    "intent_history_slot0_kind")
ENTITY_INTENT_HISTORY_SLOT_SIGNATURE_INDEX = ENTITY_NUMERIC_FEATURES.index(
    "intent_history_slot0_signature")
ACTION_PREVIEW_TARGET_COUNT_INDEX = ACTION_NUMERIC_FEATURES.index(
    "preview_target_count")
ACTION_PREVIEW_DAMAGE_MAX_INDEX = ACTION_NUMERIC_FEATURES.index("preview_damage_max")
ACTION_PREVIEW_DAMAGE_MIN_INDEX = ACTION_NUMERIC_FEATURES.index("preview_damage_min")
ACTION_PREVIEW_DAMAGE_SUMSQ_INDEX = ACTION_NUMERIC_FEATURES.index(
    "preview_damage_sumsq")
ACTION_PREVIEW_BLOCK_MAX_INDEX = ACTION_NUMERIC_FEATURES.index("preview_block_max")
ACTION_PREVIEW_BLOCK_MIN_INDEX = ACTION_NUMERIC_FEATURES.index("preview_block_min")
ACTION_PREVIEW_SIGNATURE_INDEX = ACTION_NUMERIC_FEATURES.index("preview_signature")

_VIEW_PRIORITY = {
    int(ViewRole.HAND): 100,
    int(ViewRole.USABLE_POTIONS): 95,
    int(ViewRole.DISCARD): 90,
    int(ViewRole.EXHAUST): 90,
    int(ViewRole.SHOP): 85,
    int(ViewRole.SELECT): 84,
    int(ViewRole.REWARD): 82,
    int(ViewRole.PLAYABLE): 80,
    int(ViewRole.PREVIEW): 70,
    int(ViewRole.DECK): 60,
    int(ViewRole.DRAW): 50,
}
_ORDERED_VIEWS = frozenset(int(role) for role in ViewRole if role.ordered)

# kind -> (table, entity index column, definition column, known column)
_DEFINITION_SOURCES: dict[int, tuple[str, str, str, str | None]] = {
    int(EntityKind.CARD): ("cards", "entity_idx", "def_id", "def_known"),
    int(EntityKind.ENEMY): ("enemies", "entity_idx", "def_id", "def_known"),
    int(EntityKind.PLAYER): ("player", "entity_idx", "character_def_id",
                             "character_known"),
    int(EntityKind.ORB): ("orbs", "entity_idx", "def_id", "def_known"),
    int(EntityKind.COMPANION): ("companions", "entity_idx", "def_id", "def_known"),
    int(EntityKind.POTION): ("potions", "entity_idx", "def_id", "def_known"),
    int(EntityKind.RELIC): ("relics", "entity_idx", "def_id", "def_known"),
    int(EntityKind.OPTION): ("event_options", "entity_idx", "def_id", "def_known"),
    int(EntityKind.OFFER): ("shop_offers", "entity_idx", "def_id", "def_known"),
}
# kind -> (table, name text column or None, description text column)
_TEXT_SOURCES: dict[int, tuple[str, str | None, str]] = {
    int(EntityKind.CARD): ("cards", "name_ref", "text_ref"),
    int(EntityKind.ENEMY): ("enemies", "name_ref", "text_ref"),
    int(EntityKind.PLAYER): ("player", "name_ref", "text_ref"),
    int(EntityKind.ORB): ("orbs", None, "text_ref"),
    int(EntityKind.COMPANION): ("companions", None, "text_ref"),
    int(EntityKind.POTION): ("potions", None, "text_ref"),
    int(EntityKind.RELIC): ("relics", None, "text_ref"),
    int(EntityKind.OPTION): ("event_options", "name_ref", "text_ref"),
    int(EntityKind.OFFER): ("shop_offers", None, "text_ref"),
}
# entity kind -> (wire table, state column, value column) for each numeric slot
_NUMERIC_SOURCES: tuple[tuple[int, str, str, str], ...] = (
    (0, "enemies", "hp_state", "hp"),
    (0, "player", "hp_state", "hp"),
    (0, "companions", "hp_state", "hp"),
    (1, "enemies", "max_hp_state", "max_hp"),
    (1, "player", "max_hp_state", "max_hp"),
    (2, "enemies", "block_state", "block"),
    (2, "companions", "block_state", "block"),
    (2, "cards", "block_state", "block"),
    (3, "enemies", "incoming_state", "incoming"),
    (4, "enemies", "incoming_hits_state", "incoming_hits"),
    (5, "cards", "cost_state", "cost"),
    (6, "cards", "damage_state", "damage"),
    (7, "cards", "hits_state", "hits"),
    (8, "cards", "enchant_amount_state", "enchant_amount"),
    (9, "player", "gold_state", "gold"),
    (9, "shop_offers", "price_state", "price"),
    (10, "relics", "counter_state", "counter"),
    (10, "shop_offers", "stock_state", "stock"),
    (10, "player", "max_potions_state", "max_potions"),
    (11, "orbs", "passive_state", "passive"),
    (12, "orbs", "evoke_state", "evoke"),
    (13, "potions", "charges_state", "charges"),
    (14, "potions", "slot_state", "slot"),
)


class BridgeError(ValueError):
    """Fail-closed page-store or dense-batch bridge violation."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


class PageError(wire.WireError):
    """Corrupt page container (as opposed to a corrupt wire row)."""


def _align(value: int) -> int:
    return (value + 7) & ~7


def _page_sha256(data: memoryview, index: memoryview) -> bytes:
    hasher = hashlib.sha256()
    hasher.update(data)
    hasher.update(index)
    return hasher.digest()


def _read_page_header(raw: memoryview | bytes | mmap.mmap) -> tuple[
        int, int, int, int, int, int, bytes, bytes]:
    """(version, row_count, index_bytes, data_bytes, total_bytes, flags,
    page_sha256, page_id)."""
    if len(raw) < PAGE_HEADER_BYTES:
        raise PageError("page_truncated", "page header is truncated")
    (magic, version, header_bytes, flags, row_count, index_bytes, reserved, data_bytes,
     total_bytes, _data_crc, _index_crc, page_sha, page_id) = PAGE_HEADER.unpack_from(
        raw, 0)
    if magic != PAGE_MAGIC:
        raise PageError("page_magic", "not a p1v3 columnar page")
    if version != PAGE_VERSION:
        raise PageError("page_version", f"unsupported page version {version}")
    if header_bytes != PAGE_HEADER_BYTES:
        raise PageError("page_header_size", f"header {header_bytes} != {PAGE_HEADER_BYTES}")
    if reserved != 0:
        raise PageError("page_reserved", "reserved header field must be zero")
    expected = _align(PAGE_HEADER_BYTES) + data_bytes + index_bytes
    if total_bytes != expected:
        raise PageError("page_length", f"total {total_bytes} != {expected}")
    if index_bytes != 8 * (row_count + 1) + 32 * row_count:
        raise PageError("page_index_size", "index length does not match the row count")
    return version, row_count, index_bytes, data_bytes, total_bytes, flags, page_sha, \
        page_id.rstrip(b"\x00")


def _check_row_frame(raw: memoryview | bytes) -> int:
    """Validate one wire row's fixed header; return its total byte length."""
    if len(raw) < wire.HEADER_BYTES:
        raise PageError("page_row_truncated", "wire row header is truncated")
    magic, version, header_bytes, table_count, numeric_format, _flags, schema_hash, \
        _encoder, _vocab, _obs, _cat, payload_bytes, total_bytes, _crc = \
        wire.HEADER_STRUCT.unpack_from(raw, 0)
    if magic != schema.MAGIC:
        raise PageError("page_row_magic", "page member is not a p1v3 wire row")
    if version != schema.FORMAT_VERSION:
        raise PageError("page_row_version", f"unsupported wire version {version}")
    if header_bytes != wire.HEADER_BYTES or table_count != len(schema.TABLES):
        raise PageError("page_row_header", "wire row header layout mismatch")
    if numeric_format != schema.NUMERIC_FORMAT_ID or schema_hash != schema.SCHEMA_HASH_U64:
        raise PageError("page_row_schema", "wire row schema identity mismatch")
    if total_bytes != len(raw):
        raise PageError("page_row_length", f"row {len(raw)} != header {total_bytes}")
    if payload_bytes != len(raw) - wire.HEADER_BYTES:
        raise PageError("page_row_length", "wire row payload length mismatch")
    return int(total_bytes)


# Compare the same fixed fields as _check_row_frame, leaving flags, IDs,
# digests and CRC to their existing validators. Rows need not be aligned.
_ROW_PREFIX = struct.pack("<4sHHHB", schema.MAGIC, schema.FORMAT_VERSION,
                          wire.HEADER_BYTES, len(schema.TABLES), schema.NUMERIC_FORMAT_ID)
_ROW_FRAME_FIELDS = np.dtype({
    "names": ["prefix", "schema", "payload", "total"],
    "formats": [f"V{len(_ROW_PREFIX)}", "<u8", "<u4", "<u4"],
    "offsets": [0, len(_ROW_PREFIX) + 1, wire.HEADER_FIXED - 12, wire.HEADER_FIXED - 8],
    "itemsize": wire.HEADER_FIXED,
})


def _verify_row_frames(data: memoryview, offsets: Sequence[int]) -> None:
    """Scan valid pages in bulk; preserve the first scalar diagnostic on error."""
    # Below 32 rows the scalar scan costs less than building NumPy views.
    if len(offsets) <= 32:
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            _check_row_frame(data[int(start):int(end)])
        return
    starts = np.asarray(offsets, dtype=np.intp)
    lengths = np.diff(starts)
    if np.all(lengths >= wire.HEADER_BYTES):
        # This is only a view. Advanced indexing gathers one header per row.
        headers = np.ndarray((len(data) - wire.HEADER_FIXED + 1,), _ROW_FRAME_FIELDS,
                             buffer=data, strides=(1,))[starts[:-1]]
        if (np.all(headers["prefix"] == np.void(_ROW_PREFIX))
                and np.all(headers["schema"] == schema.SCHEMA_HASH_U64)
                and np.array_equal(headers["total"], lengths)
                and np.array_equal(headers["payload"], lengths - wire.HEADER_BYTES)):
            return
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        _check_row_frame(data[start:end])


_ROW_SHAPE_COUNT_OFFSETS = tuple(
    wire.COUNT_OFFSET + index * wire.COUNT_STRUCT.size
    for index, table in enumerate(schema.TABLES)
    if table.name in ("entities", "statuses", "run_bosses", "event", "actions")
)


class ColumnarWirePage:
    """An immutable packed page of ``stpd/p1-v3-wire-1`` rows.

    ``row_offsets`` are byte offsets into the concatenated data section
    (``row_offsets[i]`` .. ``row_offsets[i + 1]``), ``row_digests`` are the
    SHA-256 of each row's exact wire bytes and ``bytes_total`` is the data
    section size.  Slicing is zero-copy: :meth:`row` returns a read-only
    ``memoryview`` over the same bytes inference and training read.
    """

    page_id: str
    row_offsets: tuple[int, ...]
    row_digests: tuple[bytes, ...]
    bytes_total: int
    page_sha256: bytes
    _data: memoryview
    _owner: mmap.mmap | None
    _data_crc32: int
    _index_crc32: int
    _cached_index_blob: memoryview | None
    _closed: bool
    _frozen: bool

    __slots__ = ("page_id", "row_offsets", "row_digests", "bytes_total", "page_sha256",
                 "_data", "_owner", "_data_crc32", "_index_crc32",
                 "_cached_index_blob", "_closed", "_frozen")

    def __init__(self, *, page_id: str, row_offsets: Sequence[int],
                 row_digests: Sequence[bytes], bytes_total: int, page_sha256: bytes,
                 data: memoryview, data_crc32: int, index_crc32: int,
                 owner: mmap.mmap | None = None,
                 index_blob: memoryview | None = None) -> None:
        if not isinstance(page_id, str) or not page_id:
            raise BridgeError("bridge_page_id", "page_id must be a non-empty string")
        if len(page_id.encode("utf-8")) > PAGE_ID_BYTES or "\x00" in page_id:
            raise BridgeError("bridge_page_id",
                              f"page_id must be non-empty UTF-8 of at most {PAGE_ID_BYTES} "
                              "bytes and contain no NUL")
        offsets = tuple(int(value) for value in row_offsets)
        digests = tuple(bytes(value) for value in row_digests)
        if not offsets or len(offsets) != len(digests) + 1:
            raise BridgeError("bridge_page_index", "row offsets/digests disagree")
        if offsets[0] != 0 or offsets[-1] != bytes_total:
            raise BridgeError("bridge_page_index", "row offsets do not span the data")
        previous = 0
        for offset in offsets[1:]:
            if offset <= previous:
                raise BridgeError("bridge_page_index", "row offsets are not increasing")
            previous = offset
        if any(len(digest) != 32 for digest in digests):
            raise BridgeError("bridge_page_index", "row digests must be SHA-256")
        if len(page_sha256) != 32:
            raise BridgeError("bridge_page_index", "page digest must be SHA-256")
        if data.nbytes != bytes_total:
            raise BridgeError("bridge_page_index", "data view does not match bytes_total")
        if index_blob is not None:
            if (not isinstance(index_blob, memoryview)
                    or index_blob.nbytes != 8 * len(offsets) + 32 * len(digests)):
                raise BridgeError("bridge_page_index",
                                  "cached index blob does not match the row index")
            if not index_blob.readonly:
                index_blob = index_blob.toreadonly()
        object.__setattr__(self, "page_id", page_id)
        object.__setattr__(self, "row_offsets", offsets)
        object.__setattr__(self, "row_digests", digests)
        object.__setattr__(self, "bytes_total", int(bytes_total))
        object.__setattr__(self, "page_sha256", bytes(page_sha256))
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_data_crc32", int(data_crc32))
        object.__setattr__(self, "_index_crc32", int(index_crc32))
        object.__setattr__(self, "_cached_index_blob", index_blob)
        object.__setattr__(self, "_closed", False)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("ColumnarWirePage is immutable")
        object.__setattr__(self, name, value)

    # -- identity -------------------------------------------------------
    def __len__(self) -> int:
        return len(self.row_offsets) - 1

    @property
    def row_count(self) -> int:
        return len(self)

    @property
    def data(self) -> memoryview:
        """The read-only concatenated wire data (zero-copy)."""
        return self._data

    def __repr__(self) -> str:
        return (f"ColumnarWirePage(page_id={self.page_id!r}, rows={self.row_count}, "
                f"bytes_total={self.bytes_total})")

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, ColumnarWirePage)
                and self.page_id == other.page_id
                and self.row_offsets == other.row_offsets
                and self.row_digests == other.row_digests
                and self.bytes_total == other.bytes_total
                and self.page_sha256 == other.page_sha256)

    def __hash__(self) -> int:
        return hash((self.page_id, self.row_offsets, self.row_digests, self.bytes_total))

    # -- slicing --------------------------------------------------------
    def _check_index(self, index: int) -> int:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("page row index must be an int")
        if not 0 <= index < self.row_count:
            raise IndexError(f"page row {index} outside 0..{self.row_count - 1}")
        return index

    def row(self, index: int) -> memoryview:
        """Zero-copy read-only view of one packed wire row."""
        index = self._check_index(index)
        start, end = self.row_offsets[index], self.row_offsets[index + 1]
        return self._data[start:end].toreadonly()

    def rows(self) -> Iterator[memoryview]:
        for index in range(self.row_count):
            yield self.row(index)

    def row_shape_counts(self) -> np.ndarray:
        """Read the entity and action counts in row order from fixed headers."""
        if self._closed:
            raise PageError("page_closed", "page is closed")
        offsets = np.asarray(self.row_offsets, dtype=np.intp)
        if np.any(np.diff(offsets) < wire.HEADER_BYTES):
            raise PageError("page_row_truncated", "wire row header is truncated")
        fields = np.asarray(_ROW_SHAPE_COUNT_OFFSETS)
        data = np.frombuffer(self.data, dtype=np.uint8)
        starts = offsets[:-1, None] + fields
        # Counts are little-endian uint16: entities, statuses, run_bosses, event, actions.
        raw_counts = (
            data[starts].astype(np.int64) | (data[starts + 1].astype(np.int64) << 8)
        )
        total_entities = raw_counts[:, 0] + raw_counts[:, 1] + raw_counts[:, 2] + raw_counts[:, 3]
        return np.column_stack((total_entities, raw_counts[:, 4]))

    def digest(self, index: int) -> bytes:
        return self.row_digests[self._check_index(index)]

    def decode(self, index: int, *, vocabulary: Any | None = None,
               verify_digests: bool = True) -> P1v3Row:
        return wire.unpack_wire_row(self.row(index), vocabulary=vocabulary,
                                    verify_digests=verify_digests)

    def decode_rows_to_batch(self, indices: Any, bucket_spec: BucketSpec | None = None,
                             *, config: Rl6ModelConfig | None = None,
                             vocabulary: Any | None = None,
                             verify_digests: bool = False, device: str = "cpu",
                             max_text_tokens: int = 512, validate: bool = False,
                             pin_memory: bool = False) -> Rl6GpuBatch:
        """Decode only ``indices`` from this page, without ``page.decode()``.

        Raw, zero-copy ``memoryview`` row slices go straight to the native
        decoder; a page that was CRC/header verified at ``open_page`` can leave
        ``verify_digests=False`` (the default) because its per-row SHA-256 was
        already bound into the page identity.
        """
        if isinstance(indices, slice):
            selected = range(*indices.indices(self.row_count))
        else:
            selected = indices
        frames = [self.row(self._check_index(int(index))) for index in selected]
        return wire_rows_to_gpu_batch(
            frames, bucket_spec, device, config=config, vocabulary=vocabulary,
            verify_digests=verify_digests, max_text_tokens=max_text_tokens,
            validate=validate, pin_memory=pin_memory)

    # -- verification ---------------------------------------------------
    def verify(self, *, vocabulary: Any | None = None, full: bool = False,
               check_crc: bool = True) -> None:
        """Re-check CRCs (unless ``check_crc``) and digests/semantics (`full`).

        ``open_page`` already validated the data CRC, index CRC and page digest
        while opening the mmap.  A hot ingest path may therefore pass
        ``check_crc=False`` to keep only the row-frame scan; ``full=True``
        always keeps the complete checks unchanged.
        """
        if self._closed:
            raise PageError("page_closed", "page is closed")
        data = self._data
        if (full or check_crc) and zlib.crc32(data) & 0xFFFFFFFF != self._data_crc32:
            raise PageError("page_crc", "page data CRC mismatch")
        if not full:
            _verify_row_frames(data, self.row_offsets)
            return
        for index in range(self.row_count):
            view = self.row(index)
            length = _check_row_frame(view)
            if length != len(view):
                raise PageError("page_row_length", "wire row length mismatch")
            if full:
                if hashlib.sha256(view).digest() != self.row_digests[index]:
                    raise PageError("page_digest", f"row {index} digest mismatch")
                wire.unpack_wire_row(view, vocabulary=vocabulary)
        if full:
            index_blob = self._index_blob()
            if _page_sha256(data, index_blob) != self.page_sha256:
                raise PageError("page_digest", "page digest mismatch")
            if zlib.crc32(index_blob) & 0xFFFFFFFF != self._index_crc32:
                raise PageError("page_index_crc", "page index CRC mismatch")

    def _index_blob(self) -> memoryview:
        cached = self._cached_index_blob
        if cached is not None:
            return cached
        offsets = np.asarray(self.row_offsets, dtype=U64)
        digests = np.frombuffer(b"".join(self.row_digests), dtype=np.uint8)
        blob = memoryview(offsets.tobytes() + digests.tobytes()).toreadonly()
        object.__setattr__(self, "_cached_index_blob", blob)
        return blob

    # -- lifecycle ------------------------------------------------------
    def close(self) -> None:
        """Release an mmap-backed page (raise ``BufferError`` if rows are still held)."""
        owner = self._owner
        if owner is not None and not self._closed:
            data = self._data
            object.__setattr__(self, "_data", memoryview(b""))
            object.__setattr__(self, "_closed", True)
            data.release()
            try:
                owner.close()
            except BufferError:
                # A caller still holds a row slice: drop our reference so the
                # mmap is released with the last view, and report the misuse.
                object.__setattr__(self, "_owner", None)
                raise
        object.__setattr__(self, "_closed", True)

    def __enter__(self) -> ColumnarWirePage:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- construction ---------------------------------------------------
    @classmethod
    def build(cls, rows: Iterable[P1v3Row | bytes | bytearray | memoryview], *,
              page_id: str | None = None, verify: bool = False) -> ColumnarWirePage:
        """Pack row objects or exact wire bytes into one immutable page.

        Header-level validation always runs; ``verify=True`` additionally
        decodes every row through the fail-closed wire codec (semantic
        validation and digest verification).  With ``verify=False`` a
        materialized sequence of bytes-like frames takes the GIL-free C99 page
        artifact builder when available; any rejected frame falls back to the
        exact Python header checker so public error codes never change.
        """
        if not verify:
            candidate = _page_frame_sequence(rows)
            if candidate is not None:
                from . import _fast_bridge

                if _fast_bridge.fast_bridge_available():
                    try:
                        artifacts = _fast_bridge.build_page_artifacts(candidate)
                    except BufferError:
                        artifacts = None
                    if artifacts is not None:
                        (data_view, index_view, offsets, digests, page_sha,
                         data_crc32, index_crc32) = artifacts
                        identifier = page_id or f"p1v3-{page_sha.hex()[:16]}"
                        return cls(page_id=identifier, row_offsets=offsets,
                                   row_digests=digests,
                                   bytes_total=data_view.nbytes,
                                   page_sha256=page_sha, data=data_view,
                                   data_crc32=data_crc32,
                                   index_crc32=index_crc32,
                                   index_blob=index_view)
        parts: list[bytes] = []
        for item in rows:
            if isinstance(item, P1v3Row):
                raw = wire.pack_wire_row(item)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                raw = bytes(item)
            else:
                raise BridgeError("bridge_row_type",
                                  f"unsupported page row {type(item).__name__}")
            _check_row_frame(memoryview(raw))
            if verify:
                wire.unpack_wire_row(raw)
            parts.append(raw)
        data = b"".join(parts)
        offsets = np.zeros(len(parts) + 1, dtype=U64)
        if parts:
            offsets[1:] = np.cumsum(np.fromiter((len(part) for part in parts),
                                                dtype=np.uint64, count=len(parts)))
        digests = tuple(hashlib.sha256(part).digest() for part in parts)
        index_blob = _index_bytes(offsets, digests)
        view = memoryview(data).toreadonly()
        page_sha = _page_sha256(view, memoryview(index_blob))
        identifier = page_id or f"p1v3-{page_sha.hex()[:16]}"
        return cls(page_id=identifier, row_offsets=tuple(int(value) for value in offsets),
                   row_digests=digests, bytes_total=len(data), page_sha256=page_sha,
                   data=view, data_crc32=zlib.crc32(data) & 0xFFFFFFFF,
                   index_crc32=zlib.crc32(index_blob) & 0xFFFFFFFF)


def _index_bytes(offsets: np.ndarray, digests: Sequence[bytes]) -> bytes:
    digest_blob = b"".join(digests)
    return offsets.astype(U64, copy=False).tobytes() + digest_blob


def _page_frame_sequence(rows: object) -> Sequence[Any] | None:
    """Return ``rows`` when it is a materialized sequence of wire-byte frames."""
    if isinstance(rows, (str, bytes, bytearray, memoryview)):
        return None
    if not isinstance(rows, Sequence):
        return None
    if not all(isinstance(item, (bytes, bytearray, memoryview)) for item in rows):
        return None
    return rows


def write_page(page: ColumnarWirePage, path: str | os.PathLike[str], *,
               fsync: bool = True, verify: bool = True,
               atomic: bool = True) -> Path:
    """Write ``page`` atomically and return the final path.

    The container is ``header | data | index`` with a CRC-32 over the data and
    the index inside the header, so :func:`open_page` never returns partial or
    corrupted bytes.  ``verify``/``atomic`` default to the original fail-closed
    behavior; a hot caller that just built the page may pass
    ``verify=False`` to skip the redundant row-frame scan, and a caller that
    writes to its own private temporary path may pass ``atomic=False`` to skip
    the inner ``mkstemp`` + ``os.replace`` round trip.
    """
    if not isinstance(page, ColumnarWirePage):
        raise TypeError("write_page requires a ColumnarWirePage")
    if page._closed:
        raise PageError("page_closed", "page is closed")
    if verify:
        page.verify()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    index_blob = page._index_blob()
    header = PAGE_HEADER.pack(
        PAGE_MAGIC, PAGE_VERSION, PAGE_HEADER_BYTES, 0, page.row_count,
        len(index_blob), 0, page.bytes_total, PAGE_HEADER_BYTES + page.bytes_total
        + len(index_blob), page._data_crc32, page._index_crc32, page.page_sha256,
        page.page_id.encode("utf-8").ljust(PAGE_ID_BYTES, b"\x00"))
    if not atomic:
        opened = False
        try:
            with open(target, "wb") as handle:
                opened = True
                handle.write(header)
                handle.write(page.data)
                handle.write(index_blob)
                if fsync:
                    handle.flush()
                    os.fsync(handle.fileno())
        except BaseException:
            if opened:
                target.unlink(missing_ok=True)
            raise
        return target
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.tmp-",
                                             dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(header)
            handle.write(page.data)
            handle.write(index_blob)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def open_page(path: str | os.PathLike[str], *, vocabulary: Any | None = None,
              full: bool = False,
              check_rows: bool = True) -> ColumnarWirePage:
    """Open a page read-only via ``mmap`` with CRC/header/index validation.

    ``check_rows=False`` keeps every header/CRC/index check but defers the
    per-row frame scan to an explicit :meth:`ColumnarWirePage.verify` call.  The
    RL6 learner uses it to scan each row frame exactly once (``open_page`` used
    to scan them and ``verify`` scanned them again on the same ingest path).
    """
    source = Path(path)
    size = source.stat().st_size
    if size < PAGE_HEADER_BYTES:
        raise PageError("page_truncated", f"file is only {size} bytes")
    with open(source, "rb") as handle:
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if len(mapped) < PAGE_HEADER_BYTES:
            raise PageError("page_truncated", "mmap is shorter than the header")
        _version, row_count, index_bytes, data_bytes, total_bytes, _flags, page_sha, \
            page_id = _read_page_header(mapped)
        if total_bytes != len(mapped):
            raise PageError("page_length", f"header {total_bytes} != file {len(mapped)}")
        data_start = PAGE_HEADER_BYTES
        data_end = data_start + data_bytes
        index_end = data_end + index_bytes
        data = memoryview(mapped)[data_start:data_end].toreadonly()
        index_view = memoryview(mapped)[data_end:index_end].toreadonly()
        header = PAGE_HEADER.unpack_from(mapped, 0)
        data_crc, index_crc = int(header[9]), int(header[10])
        if zlib.crc32(data) & 0xFFFFFFFF != data_crc:
            raise PageError("page_crc", "page data CRC mismatch")
        if zlib.crc32(index_view) & 0xFFFFFFFF != index_crc:
            raise PageError("page_index_crc", "page index CRC mismatch")
        offsets = np.frombuffer(index_view, dtype=U64, count=row_count + 1).copy()
        digest_view = np.frombuffer(index_view, dtype=np.uint8,
                                    count=32 * row_count,
                                    offset=8 * (row_count + 1)).copy()
        digests = tuple(bytes(digest_view[index * 32:(index + 1) * 32])
                        for index in range(row_count))
        if len(offsets) != row_count + 1 or int(offsets[0]) != 0 \
                or int(offsets[-1]) != data_bytes:
            raise PageError("page_index", "row offsets do not span the data")
        if np.any(np.diff(offsets.astype(np.int64)) <= 0):
            raise PageError("page_index", "row offsets are not increasing")
        if check_rows:
            _verify_row_frames(data, offsets)
        try:
            identifier = page_id.decode("utf-8")
        except UnicodeDecodeError as error:
            raise PageError("page_id", "page id is not UTF-8") from error
        page = ColumnarWirePage(
            page_id=identifier, row_offsets=tuple(int(value) for value in offsets),
            row_digests=digests, bytes_total=data_bytes, page_sha256=page_sha,
            data=data, data_crc32=data_crc, index_crc32=index_crc,
            owner=mapped)
    except BaseException:
        for view_name in ("data", "index_view"):
            view = locals().get(view_name)
            if view is not None:
                with contextlib.suppress(ValueError):
                    view.release()
        with contextlib.suppress(BufferError):
            mapped.close()
        raise
    if vocabulary is not None:
        for index in range(page.row_count):
            view = page.row(index)
            header = wire.HEADER_STRUCT.unpack_from(view, 0)
            if int(header[8]) != vocabulary.version_token:
                with contextlib.suppress(BufferError):
                    page.close()
                raise PageError("page_vocabulary", "page row vocabulary version mismatch")
    if full:
        try:
            page.verify(vocabulary=vocabulary, full=True)
        except BaseException:
            with contextlib.suppress(BufferError):
                page.close()
            raise
    return page


# ---------------------------------------------------------------------------
# dense batch bridge


def _check_entity_refs(name: str, values: np.ndarray, count: int) -> None:
    if values.size and (int(values.min()) < 0 or int(values.max()) >= count):
        raise BridgeError("bridge_entity_ref",
                          f"{name} references an entity outside the row ({count})")


def _byte_tokens(text: str) -> np.ndarray:
    """Byte-level tokens; ``0`` stays reserved for padding."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64) + 1


def _text_at(row: P1v3Row, ref: Any) -> str:
    index = int(ref)
    if index == 0:
        return ""
    if not 0 <= index < row.texts.count:
        raise BridgeError("bridge_text_ref", f"text ref {index} outside the row")
    return row.texts.text(index)


def _tri_state(table: Any, state_column: str) -> np.ndarray:
    return np.asarray(getattr(table, state_column), dtype=np.int8)


def _model_mask(state: np.ndarray) -> np.ndarray:
    """Translate wire tri-state codes into Track 2's mask codes.

    The wire (and :class:`stpd.p1.v3.schema.TriState`) is ``0`` N/A, ``1``
    missing, ``2`` value; Track 2's dense mask is ``0`` N/A, ``1`` present,
    ``2`` missing (``stpd.rl.rl6_heads.NUM_*``).  The two codes are not the
    same, so the bridge can never copy the wire byte through unchanged.
    """
    codes = np.asarray(state, dtype=np.int8)
    mapped = np.choose(codes, np.asarray((NUM_NA, NUM_MISSING, NUM_PRESENT),
                                         dtype=np.int8))
    return mapped.astype(np.int8, copy=False)


def _assign_tri(values: np.ndarray, masks: np.ndarray,
                entity_index: np.ndarray, feature: int, state: np.ndarray,
                number: np.ndarray) -> None:
    """Copy a wire tri-state column into one dense numeric slot."""
    if entity_index.size == 0:
        return
    present = state == int(TriState.VALUE)
    masks[entity_index, feature] = _model_mask(state)
    values[entity_index, feature] = np.where(
        present, number.astype(np.float32, copy=False), np.float32(0.0))


def _first_operand(operand_action: np.ndarray, operand_order: np.ndarray,
                   operand_entity: np.ndarray, condition: np.ndarray,
                   actions: int) -> np.ndarray:
    """Entity index of the first operand per action satisfying ``condition``."""
    sentinel = np.iinfo(np.int64).max
    positions = np.full(actions, sentinel, dtype=np.int64)
    selected = np.flatnonzero(condition)
    if selected.size:
        np.minimum.at(positions, operand_action[selected], operand_order[selected])
    result = np.full(actions, -1, dtype=np.int64)
    found = positions != sentinel
    result[found] = operand_entity[positions[found]]
    return result


def _preview_totals(states: np.ndarray, numbers: np.ndarray,
                    action_index: np.ndarray, actions: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Per-action (mask, total) of one preview column with tri-state aggregation."""
    masks = np.full(actions, NUM_NA, dtype=np.int8)
    totals = np.zeros(actions, dtype=np.float32)
    if states.size == 0:
        return masks, totals
    counts = np.bincount(action_index, minlength=actions)
    missing = np.bincount(action_index[states == int(TriState.MISSING)],
                          minlength=actions)
    value_rows = states == int(TriState.VALUE)
    sums = np.bincount(action_index[value_rows],
                       weights=numbers[value_rows].astype(np.float64),
                       minlength=actions).astype(np.float32)
    has = counts > 0
    masks[has & (missing == 0)] = NUM_PRESENT
    masks[missing > 0] = NUM_MISSING
    totals[has & (missing == 0)] = sums[has & (missing == 0)]
    return masks, totals


def _preview_sumsq(states: np.ndarray, numbers: np.ndarray,
                   action_index: np.ndarray, actions: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Per-action (mask, sum of squared known values).

    The aggregate total keeps the strict tri-state (``MISSING`` wins); these
    distribution facts stay present when at least one value is known, so a
    partial preview list can still distinguish [6, 2] from [4, 4].
    """
    masks = np.full(actions, NUM_NA, dtype=np.int8)
    values = np.zeros(actions, dtype=np.float32)
    if states.size == 0:
        return masks, values
    value_rows = states == int(TriState.VALUE)
    value_counts = np.bincount(action_index[value_rows], minlength=actions)
    missing = np.bincount(action_index[states == int(TriState.MISSING)],
                          minlength=actions)
    masks[value_counts > 0] = NUM_PRESENT
    masks[(value_counts == 0) & (missing > 0)] = NUM_MISSING
    values = np.bincount(
        action_index[value_rows],
        weights=np.square(numbers[value_rows].astype(np.float64)),
        minlength=actions).astype(np.float32)
    values[value_counts == 0] = 0.0
    return masks, values


def _preview_extreme(states: np.ndarray, numbers: np.ndarray,
                     action_index: np.ndarray, actions: int, *,
                     maximum: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-action (mask, max/min) over the known public preview values."""
    masks = np.full(actions, NUM_NA, dtype=np.int8)
    values = np.zeros(actions, dtype=np.float32)
    if states.size == 0:
        return masks, values
    value_rows = states == int(TriState.VALUE)
    value_counts = np.bincount(action_index[value_rows], minlength=actions)
    missing = np.bincount(action_index[states == int(TriState.MISSING)],
                          minlength=actions)
    masks[value_counts > 0] = NUM_PRESENT
    masks[(value_counts == 0) & (missing > 0)] = NUM_MISSING
    if value_rows.any():
        reduced = np.full(actions, -np.inf if maximum else np.inf, dtype=np.float32)
        if maximum:
            np.maximum.at(reduced, action_index[value_rows],
                          numbers[value_rows].astype(np.float32))
        else:
            np.minimum.at(reduced, action_index[value_rows],
                          numbers[value_rows].astype(np.float32))
        reduced[~np.isfinite(reduced)] = 0.0
        values = reduced
    return masks, values


def _extension_number(dtype: int, value: int, text: str | None) -> float | None:
    """Decode an extension payload into a finite float when it is numeric."""
    kind = int(dtype)
    if kind == int(schema.ExtensionDType.I64):
        return float(value - (1 << 64) if value >= (1 << 63) else value)
    if kind == int(schema.ExtensionDType.BOOL):
        return float(value)
    if kind == int(schema.ExtensionDType.F64):
        number = float(struct.unpack("<d", struct.pack("<Q", value))[0])
        return number if math.isfinite(number) else None
    if kind == int(schema.ExtensionDType.TEXT) and text is not None:
        try:
            number = float(text)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None
    return None


_EXTENSION_SLOT = re.compile(r"intent_history\.slot(\d+)\.(kind|signature)$")

# Exact canonical public fact paths.  A suffix match is not an identity: an
# extension at ``$.run.content.not_bosses_cleared`` or
# ``$.scene.content.context.foreign.cards_played_this_turn`` is a different
# field and must never feed (or conflict with) the declared public fact.
_BOSS_CLEARANCE_PATHS = frozenset({
    "$.run.content.boss_clearance.count",
    "$.run.boss_clearance.count",
    "$.run.content.bosses_cleared",
    "$.run.bosses_cleared",
})


def _combat_fact_paths(leaf: str) -> frozenset[str]:
    return frozenset({
        f"$.scene.content.context.{leaf}",
        f"$.combat.{leaf}",
        f"$.combat.content.{leaf}",
        f"$.combat.content.context.{leaf}",
    })


_CONTEXT_FACT_FEATURES: dict[str, str] = {}
for _leaf in GLOBAL_TURN_COUNTER_FEATURES:
    for _path in _combat_fact_paths(_leaf):
        _CONTEXT_FACT_FEATURES[_path] = _leaf
for _path in _combat_fact_paths("turn_number"):
    _CONTEXT_FACT_FEATURES[_path] = "turn_number"
_FREE_TRAVEL_PATHS = {
    "$.run.content.free_travel.times_used": "free_travel_times_used",
    "$.run.content.free_travel.is_used_up": "free_travel_used_up",
    "$.run.free_travel.times_used": "free_travel_times_used",
    "$.run.free_travel.is_used_up": "free_travel_used_up",
    "$.map.free_travel_times_used": "free_travel_times_used",
    "$.map.free_travel_is_used_up": "free_travel_used_up",
}
_CONTEXT_FACT_FEATURES.update(_FREE_TRAVEL_PATHS)


def _extension_entries(row: P1v3Row, vocabulary: Any | None) -> list[tuple[str, int,
                                                                          int, int, str | None]]:
    """Public extension rows as ``(path, owner, dtype, value, text)``."""
    extensions = row.extensions
    entries: list[tuple[str, int, int, int, str | None]] = []
    for index in range(extensions.count):
        field_id = int(extensions.field_id[index])
        if field_id:
            path = (vocabulary.identifier("field", field_id)
                    if vocabulary is not None else None)
        else:
            field_ref = int(extensions.field_ref[index])
            path = row.texts.text(field_ref) if field_ref else None
        if not path:
            continue
        text_ref = int(extensions.text_ref[index])
        text = row.texts.text(text_ref) if text_ref else None
        entries.append((path, int(extensions.owner_entity_idx[index]),
                        int(extensions.dtype[index]), int(extensions.value[index]),
                        text))
    return entries


def _confirmed_bosses(entries: list[tuple[str, int, int, int, str | None]]) -> int:
    """Read the confirmed cumulative witness count, never the act roster."""
    values: list[int] = []
    for path, _owner, dtype, value, text in entries:
        if path not in _BOSS_CLEARANCE_PATHS:
            continue
        number = _extension_number(dtype, value, text)
        if number is None:
            continue
        if not number.is_integer() or number < 0:
            raise BridgeError("bridge_boss_witnesses",
                              f"{path} is not a non-negative integer")
        values.append(int(number))
    if not values:
        return 0
    if len(set(values)) != 1:
        raise BridgeError("bridge_boss_witnesses",
                          f"conflicting confirmed Boss witness counts {sorted(set(values))}")
    return values[0]


def _apply_context_facts(columns: _RowColumns,
                         entries: list[tuple[str, int, int, int, str | None]]) -> None:
    """Project public extension facts (counters/free travel/turn) into globals."""
    counters = {name: GLOBAL_NUMERIC_FEATURES.index(name)
                for name in GLOBAL_TURN_COUNTER_FEATURES}
    free_travel = {name: GLOBAL_NUMERIC_FEATURES.index(name)
                   for name in GLOBAL_FREE_TRAVEL_FEATURES}
    seen_counters: dict[str, float] = {}
    seen_free: dict[str, float] = {}
    for path, _owner, dtype, value, text in entries:
        feature_name = _CONTEXT_FACT_FEATURES.get(path)
        if feature_name is None:
            continue
        number = _extension_number(dtype, value, text)
        if number is None:
            continue
        if feature_name in counters:
            previous = seen_counters.get(feature_name)
            if previous is not None and previous != number:
                raise BridgeError("bridge_context_fact_conflict",
                                  f"{path} repeats conflicting values")
            seen_counters[feature_name] = number
        elif feature_name == "turn_number":
            feature = GLOBAL_TURN_INDEX
            if int(columns.global_mask[feature]) == NUM_NA:
                columns.global_mask[feature] = NUM_PRESENT
                columns.global_numbers[feature] = number
        elif feature_name in free_travel:
            previous = seen_free.get(feature_name)
            if previous is not None and previous != number:
                raise BridgeError("bridge_context_fact_conflict",
                                  f"{path} repeats conflicting values")
            seen_free[feature_name] = number
    for leaf, number in seen_counters.items():
        feature = counters[leaf]
        columns.global_mask[feature] = NUM_PRESENT
        columns.global_numbers[feature] = number
    for name, number in seen_free.items():
        feature = free_travel[name]
        columns.global_mask[feature] = NUM_PRESENT
        columns.global_numbers[feature] = number


def _apply_intent_history(columns: _RowColumns,
                          entries: list[tuple[str, int, int, int, str | None]]) -> None:
    """Project public intent-history summary/slot extension facts per enemy."""
    owners: dict[int, dict[str, float]] = {}
    raw: dict[int, list[str]] = {}
    for path, owner, dtype, value, _text in entries:
        index = owner - 1
        if owner <= 0 or index >= columns.entities:
            continue
        lowered = path.casefold()
        if "intent_history" not in lowered:
            continue
        if lowered.endswith("intent_history.length"):
            owners.setdefault(index, {})["length"] = float(
                _extension_number(dtype, value, None) or 0.0)
            continue
        if lowered.endswith("intent_history.attack_count"):
            owners.setdefault(index, {})["attacks"] = float(
                _extension_number(dtype, value, None) or 0.0)
            continue
        match = _EXTENSION_SLOT.search(lowered)
        if match is not None:
            slot, field = int(match.group(1)), match.group(2)
            if 0 <= slot < 4:
                key = f"slot{slot}_{field}"
                owners.setdefault(index, {})[key] = float(
                    _extension_number(dtype, value, None) or 0.0)
            continue
        # Older rows may carry the raw rendered history only.  Its publication
        # order was canonicalised away, but length/attack count remain public.
        if lowered.endswith("intent_history[].type"):
            text_value = _text
            raw.setdefault(index, []).append(
                text_value.casefold() if isinstance(text_value, str) else "")
    for index, features in owners.items():
        mask = columns.number_mask[index]
        numbers = columns.numbers[index]
        for name, feature in (("length", ENTITY_INTENT_HISTORY_LENGTH_INDEX),
                              ("attacks", ENTITY_INTENT_HISTORY_ATTACKS_INDEX)):
            if name in features:
                mask[feature] = NUM_PRESENT
                numbers[feature] = features[name]
        for slot in range(4):
            kind = features.get(f"slot{slot}_kind")
            signature = features.get(f"slot{slot}_signature")
            if kind is not None:
                feature = ENTITY_INTENT_HISTORY_SLOT_KIND_INDEX + slot
                mask[feature] = NUM_PRESENT
                numbers[feature] = kind
            if signature is not None:
                feature = ENTITY_INTENT_HISTORY_SLOT_SIGNATURE_INDEX + slot
                mask[feature] = NUM_PRESENT
                numbers[feature] = signature
    for index, kinds in raw.items():
        mask = columns.number_mask[index]
        if int(mask[ENTITY_INTENT_HISTORY_LENGTH_INDEX]) == NUM_NA:
            mask[ENTITY_INTENT_HISTORY_LENGTH_INDEX] = NUM_PRESENT
            columns.numbers[index, ENTITY_INTENT_HISTORY_LENGTH_INDEX] = float(
                len(kinds))
            mask[ENTITY_INTENT_HISTORY_ATTACKS_INDEX] = NUM_PRESENT
            columns.numbers[index, ENTITY_INTENT_HISTORY_ATTACKS_INDEX] = float(
                sum(kind == "attack" for kind in kinds))


def _fnv1a_32_vocab_id(text: str, vocab_size: int) -> int:
    """Deterministic cross-language (Python/C99) FNV-1a 32-bit id in 1..vocab_size-1."""
    if vocab_size <= 1:
        return 0
    h = 2166136261
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return int(h % (vocab_size - 1)) + 1


def _apply_structured_extensions(
        columns: _RowColumns, row: P1v3Row,
        entries: list[tuple[str, int, int, int, str | None]],
        vocab_size: int, event_synth_start: int) -> None:
    """Project typed P1v3 structured/Markov extension facts into dense slots."""
    wire_count = row.entities.count
    orb_capacity: float | None = None
    event_finished = False
    for path, owner, dtype, value, text in entries:
        if path == "$.select.purpose":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.global_mask[19] = NUM_PRESENT
                columns.global_numbers[19] = float(num)
            continue
        if path == "$.orb.capacity":
            num = _extension_number(dtype, value, text)
            if num is not None:
                orb_capacity = float(num)
            continue
        if path == "$.event.is_finished":
            num = _extension_number(dtype, value, text)
            if num is not None and num != 0.0:
                event_finished = True
            continue
        idx = owner - 1
        if owner <= 0 or idx >= wire_count:
            continue
        if path == "$.card.cost_x":
            num = _extension_number(dtype, value, text)
            if num is not None and num != 0.0:
                columns.flags[idx] |= 1 << 10
        elif path == "$.card.replay_count":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 13] = NUM_PRESENT
                columns.numbers[idx, 13] = float(num)
                if num > 0.0:
                    columns.flags[idx] |= 1 << 2
        elif path == "$.card.affliction_amount":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 10] = NUM_PRESENT
                columns.numbers[idx, 10] = float(num)
        elif path == "$.card.affliction_id":
            aff_id = 0
            if int(dtype) == int(schema.ExtensionDType.TEXT) and text:
                aff_id = _fnv1a_32_vocab_id(text, vocab_size)
            else:
                num = _extension_number(dtype, value, text)
                if num is not None and 0 < int(num) < vocab_size:
                    aff_id = int(num)
            if aff_id > 0:
                # Bijective 2-slot encoding on Card-unused slots (11, 12) so
                # Affliction identity never collides with Enchantment aux_def.
                columns.number_mask[idx, 11] = NUM_PRESENT
                columns.numbers[idx, 11] = float((aff_id % 127) + 1)
                columns.number_mask[idx, 12] = NUM_PRESENT
                columns.numbers[idx, 12] = float((aff_id // 127) + 1)
                if columns.aux_def[idx] == 0:
                    columns.aux_def[idx] = aff_id
        elif path in ("$.card.group_slot", "$.option.group_slot"):
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 14] = NUM_PRESENT
                columns.numbers[idx, 14] = float(num)
        elif path == "$.orb.queue_index":
            num = _extension_number(dtype, value, text)
            if num is not None:
                pos = max(0, int(num))
                columns.position[idx] = pos
                columns.position_mask[idx] = True
                columns.number_mask[idx, 14] = NUM_PRESENT
                columns.numbers[idx, 14] = float(pos)
        elif path == "$.status.logical_amount":
            num = _extension_number(dtype, value, text)
            if num is not None and int(columns.number_mask[idx, 15]) != NUM_PRESENT:
                columns.number_mask[idx, 15] = NUM_PRESENT
                columns.numbers[idx, 15] = float(num)
        elif path in ("$.reward.gold_amount", "$.option.gold_delta"):
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 9] = NUM_PRESENT
                columns.numbers[idx, 9] = float(num)
        elif path in ("$.rest.heal_amount", "$.option.hp_delta"):
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 0] = NUM_PRESENT
                columns.numbers[idx, 0] = float(num)
        elif path in ("$.rest.net_heal_amount", "$.option.max_hp_delta"):
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 1] = NUM_PRESENT
                columns.numbers[idx, 1] = float(num)
        elif path == "$.option.quantity":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 10] = NUM_PRESENT
                columns.numbers[idx, 10] = float(num)
        elif path == "$.option.secondary_quantity":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 13] = NUM_PRESENT
                columns.numbers[idx, 13] = float(num)
        elif path == "$.option.x":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 28] = NUM_PRESENT
                columns.numbers[idx, 28] = float(num)
        elif path == "$.option.y":
            num = _extension_number(dtype, value, text)
            if num is not None:
                columns.number_mask[idx, 29] = NUM_PRESENT
                columns.numbers[idx, 29] = float(num)
        elif path == "$.option.was_chosen":
            num = _extension_number(dtype, value, text)
            if num is not None and num != 0.0:
                columns.flags[idx] |= 1 << 5
    if orb_capacity is not None and row.player.count > 0:
        player_e = int(row.player.entity_idx[0])
        if 0 <= player_e < wire_count:
            columns.number_mask[player_e, 14] = NUM_PRESENT
            columns.numbers[player_e, 14] = float(orb_capacity)
            empty_slots = max(0.0, float(orb_capacity) - float(row.orbs.count))
            columns.number_mask[player_e, 13] = NUM_PRESENT
            columns.numbers[player_e, 13] = empty_slots
    if event_finished and row.event.count > 0:
        for ei in range(row.event.count):
            columns.flags[event_synth_start + ei] |= 1 << 2


class _RowColumns:
    """Per-row dense columns before they are scattered into the batch."""

    __slots__ = ("entities", "kind", "definition", "aux_def", "known", "zone", "flags",
                 "numbers", "number_mask", "position", "position_mask", "global_numbers",
                 "global_mask", "floor", "bosses", "ascension", "action_kind",
                 "action_src", "action_dst", "action_numbers", "action_number_mask",
                 "texts", "text_owners")

    def __init__(self, entities: int) -> None:
        self.entities = entities
        self.kind = np.zeros(entities, dtype=np.int64)
        self.definition = np.zeros(entities, dtype=np.int64)
        self.aux_def = np.zeros(entities, dtype=np.int64)
        self.known = np.ones(entities, dtype=np.bool_)
        self.zone = np.zeros(entities, dtype=np.int64)
        self.flags = np.zeros(entities, dtype=np.int64)
        self.numbers = np.zeros((entities, len(ENTITY_NUMERIC_FEATURES)),
                                dtype=np.float32)
        self.number_mask = np.zeros((entities, len(ENTITY_NUMERIC_FEATURES)),
                                    dtype=np.int8)
        self.position = np.zeros(entities, dtype=np.int64)
        self.position_mask = np.zeros(entities, dtype=np.bool_)
        self.global_numbers = np.zeros(len(GLOBAL_NUMERIC_FEATURES), dtype=np.float32)
        self.global_mask = np.zeros(len(GLOBAL_NUMERIC_FEATURES), dtype=np.int8)
        self.floor = 0
        self.bosses = 0
        self.ascension = 0
        self.action_kind = np.zeros(0, dtype=np.int64)
        self.action_src = np.zeros(0, dtype=np.int64)
        self.action_dst = np.zeros(0, dtype=np.int64)
        self.action_numbers = np.zeros((0, len(ACTION_NUMERIC_FEATURES)),
                                       dtype=np.float32)
        self.action_number_mask = np.zeros((0, len(ACTION_NUMERIC_FEATURES)),
                                           dtype=np.int8)
        self.texts: list[np.ndarray] = []
        self.text_owners: list[int] = []


def _extract_row(row: P1v3Row, config: Rl6ModelConfig, *,
                 max_text_tokens: int, vocabulary: Any | None = None) -> _RowColumns:
    """Project one typed row into dense columns (no batch padding yet)."""
    wire_count = row.entities.count
    status_count = row.statuses.count
    boss_count = row.run_bosses.count
    event_count = row.event.count
    total_count = wire_count + status_count + boss_count + event_count
    count = wire_count
    columns = _RowColumns(total_count)
    extensions = _extension_entries(row, vocabulary)
    _apply_context_facts(columns, extensions)
    _apply_intent_history(columns, extensions)
    kind = np.asarray(row.entities.entity_kind, dtype=np.int64)
    _check_entity_refs("entities.entity_kind", kind, config.num_kinds)
    columns.kind[:count] = kind

    # Definitions, unknown flags and the per-kind bitfields.
    for _kind_value, (table_name, index_column, definition_column,
                      known_column) in _DEFINITION_SOURCES.items():
        table = getattr(row, table_name)
        index = np.asarray(getattr(table, index_column), dtype=np.int64)
        if index.size == 0:
            continue
        _check_entity_refs(f"{table_name}.{index_column}", index, count)
        definitions = np.asarray(getattr(table, definition_column), dtype=np.int64)
        if definitions.size and (int(definitions.min()) < 0
                                 or int(definitions.max()) >= config.vocab_size):
            raise BridgeError("bridge_definition",
                              f"{table_name}.{definition_column} exceeds vocab_size")
        columns.definition[index] = definitions
        if known_column is not None:
            known = np.asarray(getattr(table, known_column), dtype=np.bool_)
            columns.known[index] = known
            columns.definition[index[~known]] = 0
    cards = row.cards
    if cards.count:
        index = np.asarray(cards.entity_idx, dtype=np.int64)
        _check_entity_refs("cards.entity_idx", index, count)
        upgraded = (np.asarray(cards.upgraded, dtype=np.int64) != 0).astype(np.int64) << 8
        columns.flags[index] = np.asarray(cards.flags, dtype=np.int64) | upgraded
        enc_def = np.asarray(cards.enchant_def_id, dtype=np.int64)
        enc_known = np.asarray(cards.enchant_known, dtype=np.int64) != 0
        if enc_def.size and (int(enc_def.min()) < 0 or int(enc_def.max()) >= config.vocab_size):
            raise BridgeError("bridge_definition", "cards.enchant_def_id exceeds vocab_size")
        has_enc = enc_known & (enc_def > 0)
        if np.any(has_enc):
            columns.aux_def[index[has_enc]] = enc_def[has_enc]
    enemies = row.enemies
    if enemies.count:
        index = np.asarray(enemies.entity_idx, dtype=np.int64)
        _check_entity_refs("enemies.entity_idx", index, count)
        intent = (np.asarray(enemies.intent_kind, dtype=np.int64)
                  | (np.asarray(enemies.intent_known, dtype=np.int64) << 8)
                  | (np.asarray(enemies.def_known, dtype=np.int64) << 9))
        columns.flags[index] = intent
        int_def = np.asarray(enemies.intent_def_id, dtype=np.int64)
        int_known = np.asarray(enemies.intent_known, dtype=np.int64) != 0
        if int_def.size and (int(int_def.min()) < 0 or int(int_def.max()) >= config.vocab_size):
            raise BridgeError("bridge_definition", "enemies.intent_def_id exceeds vocab_size")
        has_int = int_known & (int_def > 0)
        if np.any(has_int):
            columns.aux_def[index[has_int]] = int_def[has_int]
    # Deterministic creature owner-slot binding (bits 12..15) so Status tokens
    # unambiguously bind to Player (0), Enemy (1..15), or Companion (1..15).
    owner_slots = np.zeros(count, dtype=np.int64)
    enemy_slot = 0
    companion_slot = 0
    for entity_idx in range(count):
        k = int(kind[entity_idx])
        if k == int(EntityKind.ENEMY):
            enemy_slot = min(enemy_slot + 1, 15)
            owner_slots[entity_idx] = enemy_slot
            columns.flags[entity_idx] |= enemy_slot << 12
        elif k == int(EntityKind.COMPANION):
            companion_slot = min(companion_slot + 1, 15)
            owner_slots[entity_idx] = companion_slot
            columns.flags[entity_idx] |= companion_slot << 12
    shop_offers = row.shop_offers
    if shop_offers.count:
        index = np.asarray(shop_offers.entity_idx, dtype=np.int64)
        _check_entity_refs("shop_offers.entity_idx", index, count)
        offer_flags = (
            (np.asarray(shop_offers.kind, dtype=np.int64) & 0x7)
            | ((np.asarray(shop_offers.purchasable, dtype=np.int64) != 0).astype(np.int64) << 4)
            | ((np.asarray(shop_offers.def_known, dtype=np.int64) != 0).astype(np.int64) << 5)
        )
        columns.flags[index] = offer_flags
    event_options = row.event_options
    if event_options.count:
        index = np.asarray(event_options.entity_idx, dtype=np.int64)
        _check_entity_refs("event_options.entity_idx", index, count)
        cont = np.asarray(event_options.continue_phase, dtype=np.int64)
        opt_flags = (
            (np.asarray(event_options.enabled, dtype=np.int64) != 0).astype(np.int64)
            | ((np.asarray(event_options.locked, dtype=np.int64) != 0).astype(np.int64) << 1)
            | (((cont & 1) != 0).astype(np.int64) << 2)
            | (((cont & 2) != 0).astype(np.int64) << 3)
            | ((np.asarray(event_options.def_known, dtype=np.int64) != 0).astype(np.int64) << 4)
        )
        columns.flags[index] = opt_flags
        cons_def = np.asarray(event_options.consequence_def_id, dtype=np.int64)
        if cons_def.size and (int(cons_def.min()) < 0 or int(cons_def.max()) >= config.vocab_size):
            raise BridgeError("bridge_definition", "event_options.consequence_def_id exceeds vocab_size")
        has_cons = cons_def > 0
        if np.any(has_cons):
            columns.aux_def[index[has_cons]] = cons_def[has_cons]
    select_candidates = row.select_candidates
    if select_candidates.count:
        index = np.asarray(select_candidates.entity_idx, dtype=np.int64)
        _check_entity_refs("select_candidates.entity_idx", index, count)
        sel = (np.asarray(select_candidates.selected, dtype=np.int64) != 0).astype(np.int64) << 4
        avail = (np.asarray(select_candidates.available, dtype=np.int64) != 0).astype(np.int64) << 9
        columns.flags[index] |= sel | avail

    # Typed numeric columns, tri-state preserved verbatim.
    for feature, table_name, state_column, value_column in _NUMERIC_SOURCES:
        table = getattr(row, table_name)
        if not table.count:
            continue
        index = np.asarray(table.entity_idx, dtype=np.int64)
        _check_entity_refs(f"{table_name}.entity_idx", index, count)
        _assign_tri(columns.numbers, columns.number_mask, index, feature,
                    _tri_state(table, state_column),
                    np.asarray(getattr(table, value_column), dtype=np.float32))
    # Propagate linked card stats (upgraded/modifier flags, aux_def, block, cost, damage, hits) onto card shop offers.
    if shop_offers.count:
        for i in range(shop_offers.count):
            card_idx = int(shop_offers.card_entity_idx[i])
            if card_idx == wire.NONE_ENTITY or card_idx >= count:
                continue
            offer_idx = int(shop_offers.entity_idx[i])
            card_mod_bits = int(columns.flags[card_idx]) & ((1 << 3) | (1 << 7) | (1 << 8) | (1 << 10))
            if card_mod_bits:
                columns.flags[offer_idx] |= card_mod_bits
            if int(columns.aux_def[offer_idx]) == 0 and int(columns.aux_def[card_idx]) > 0:
                columns.aux_def[offer_idx] = columns.aux_def[card_idx]
            for feat in (2, 5, 6, 7):
                if int(columns.number_mask[offer_idx, feat]) == NUM_NA and int(columns.number_mask[card_idx, feat]) != NUM_NA:
                    columns.number_mask[offer_idx, feat] = columns.number_mask[card_idx, feat]
                    columns.numbers[offer_idx, feat] = columns.numbers[card_idx, feat]
    # Shop & Select global surface features.
    if row.shop.count:
        p_state = _tri_state(row.shop, "purge_cost_state")
        columns.global_mask[14] = _model_mask(p_state)[0]
        if int(p_state[0]) == int(TriState.VALUE):
            columns.global_numbers[14] = float(row.shop.purge_cost[0])
        columns.global_mask[15] = NUM_PRESENT
        columns.global_numbers[15] = float(1 if int(row.shop.available[0]) != 0 else 0)
    if row.select.count:
        min_state = _tri_state(row.select, "min_state")
        columns.global_mask[16] = _model_mask(min_state)[0]
        if int(min_state[0]) == int(TriState.VALUE):
            columns.global_numbers[16] = float(row.select.min[0])
        max_state = _tri_state(row.select, "max_state")
        columns.global_mask[17] = _model_mask(max_state)[0]
        if int(max_state[0]) == int(TriState.VALUE):
            columns.global_numbers[17] = float(row.select.max[0])
        columns.global_mask[18] = NUM_PRESENT
        columns.global_numbers[18] = float(row.select.selected_count[0])
        columns.global_mask[19] = NUM_PRESENT
        columns.global_numbers[19] = float(row.select.mode[0])
        columns.global_mask[20] = NUM_PRESENT
        columns.global_numbers[20] = float(1 if int(row.select.can_confirm[0]) != 0 else 0)
        columns.global_mask[21] = NUM_PRESENT
        columns.global_numbers[21] = float(1 if int(row.select.can_skip[0]) != 0 else 0)
    # Map nodes & edges: kind/visited/available/current/1-hop-children + coords + DAG reachability.
    map_nodes = row.map_nodes
    if map_nodes.count:
        m = map_nodes.count
        node_entities = np.asarray(map_nodes.entity_idx, dtype=np.int64)
        _check_entity_refs("map_nodes.entity_idx", node_entities, count)
        current_entity = int(row.map.current_entity_idx[0]) if row.map.count else wire.NONE_ENTITY
        entity_to_node = np.full(count, -1, dtype=np.int64)
        for u in range(m):
            entity_to_node[int(node_entities[u])] = u
        adj: list[list[int]] = [[] for _ in range(m)]
        child_kind_masks = np.zeros(m, dtype=np.int64)
        map_edges = row.map_edges
        if map_edges.count:
            from_e = np.asarray(map_edges.from_entity_idx, dtype=np.int64)
            to_e = np.asarray(map_edges.to_entity_idx, dtype=np.int64)
            _check_entity_refs("map_edges.from_entity_idx", from_e, count)
            _check_entity_refs("map_edges.to_entity_idx", to_e, count)
            for ei in range(map_edges.count):
                u = int(entity_to_node[int(from_e[ei])])
                v = int(entity_to_node[int(to_e[ei])])
                if u >= 0 and v >= 0:
                    adj[u].append(v)
                    vk = int(map_nodes.kind[v])
                    if 1 <= vk <= 7:
                        child_kind_masks[u] |= 1 << (vk - 1)
        x_states = _tri_state(map_nodes, "x_state")
        y_states = _tri_state(map_nodes, "y_state")
        _assign_tri(columns.numbers, columns.number_mask, node_entities, 28,
                    x_states, np.asarray(map_nodes.x, dtype=np.float32))
        _assign_tri(columns.numbers, columns.number_mask, node_entities, 29,
                    y_states, np.asarray(map_nodes.y, dtype=np.float32))
        node_kinds = np.asarray(map_nodes.kind, dtype=np.int64)
        for u in range(m):
            e_u = int(node_entities[u])
            k_u = int(node_kinds[u])
            vis_u = 1 if int(map_nodes.visited[u]) != 0 else 0
            avail_u = 1 if int(map_nodes.available[u]) != 0 else 0
            cur_u = 1 if e_u == current_entity else 0
            columns.flags[e_u] = (
                (k_u & 0xF)
                | (vis_u << 4)
                | (avail_u << 5)
                | (cur_u << 6)
                | ((int(child_kind_masks[u]) & 0x7F) << 7)
            )
            # Cycle-safe BFS for strictly reachable descendants by room kind.
            seen = bytearray(m)
            queue = []
            for nxt in adj[u]:
                if nxt != u and not seen[nxt]:
                    seen[nxt] = 1
                    queue.append(nxt)
            head = 0
            reach = [0, 0, 0, 0, 0, 0]
            while head < len(queue):
                cur = queue[head]
                head += 1
                ck = int(node_kinds[cur])
                if ck == 1:
                    reach[0] += 1
                elif ck == 2:
                    reach[1] += 1
                elif ck == 4:
                    reach[2] += 1
                elif ck == 5:
                    reach[3] += 1
                elif ck == 7:
                    reach[4] += 1
                elif ck == 6:
                    reach[5] += 1
                for nxt in adj[cur]:
                    if nxt != u and not seen[nxt]:
                        seen[nxt] = 1
                        queue.append(nxt)
            for ri in range(6):
                columns.number_mask[e_u, 30 + ri] = NUM_PRESENT
                columns.numbers[e_u, 30 + ri] = float(reach[ri])

    # Combat overrides the player's current HP/block (the run-wide table is not
    # the in-combat state) and feeds the global combat counters.
    combat = row.combat
    if combat.count:
        index = np.asarray(combat.entity_idx, dtype=np.int64)
        _check_entity_refs("combat.entity_idx", index, count)
        for feature, state_column, value_column in (
                (0, "hp_state", "hp"), (1, "max_hp_state", "max_hp"),
                (2, "block_state", "block")):
            _assign_tri(columns.numbers, columns.number_mask, index, feature,
                        _tri_state(combat, state_column),
                        np.asarray(getattr(combat, value_column), dtype=np.float32))
        for feature, state_column, value_column in (
                (0, "energy_state", "energy"), (1, "stars_state", "stars"),
                (2, "round_state", "round"), (3, "turn_state", "turn")):
            state = _tri_state(combat, state_column)
            columns.global_mask[feature] = _model_mask(state)[0]
            if int(state[0]) == int(TriState.VALUE):
                columns.global_numbers[feature] = float(
                    np.asarray(getattr(combat, value_column))[0])

    # Status stacks aggregate on owner + synthetic Status entities (def_id + owner_slot).
    statuses = row.statuses
    synth_cursor = count
    if statuses.count:
        owner = np.asarray(statuses.owner_entity_idx, dtype=np.int64)
        _check_entity_refs("statuses.owner_entity_idx", owner, count)
        state = _tri_state(statuses, "stacks_state")
        stacks = np.asarray(statuses.stacks, dtype=np.float32)
        any_status = np.bincount(owner, minlength=count) > 0
        any_missing = np.bincount(owner[state == int(TriState.MISSING)],
                                  minlength=count) > 0
        value_rows = state == int(TriState.VALUE)
        totals = np.bincount(owner[value_rows], weights=stacks[value_rows],
                             minlength=count).astype(np.float32)
        feature = ENTITY_NUMERIC_FEATURES.index("status_stacks")
        columns.number_mask[:count][any_status, feature] = NUM_PRESENT
        columns.number_mask[:count][any_missing, feature] = NUM_MISSING
        complete = any_status & ~any_missing
        columns.numbers[:count][complete, feature] = totals[complete]
        if DENSE_ENTITY_KIND_STATUS >= config.num_kinds:
            raise BridgeError("bridge_kind", "status entity kind exceeds num_kinds")
        for si in range(statuses.count):
            dest = synth_cursor + si
            o_idx = int(owner[si])
            s_def = int(statuses.def_id[si])
            s_known = int(statuses.def_known[si]) != 0
            if s_def >= config.vocab_size:
                raise BridgeError("bridge_definition", "statuses.def_id exceeds vocab_size")
            o_kind = int(kind[o_idx])
            if o_kind == int(EntityKind.PLAYER):
                s_zone = DENSE_ZONE_STATUS_PLAYER
            elif o_kind == int(EntityKind.ENEMY):
                s_zone = DENSE_ZONE_STATUS_ENEMY
            elif o_kind == int(EntityKind.COMPANION):
                s_zone = DENSE_ZONE_STATUS_COMPANION
            else:
                s_zone = DENSE_ZONE_STATUS_OTHER
            columns.kind[dest] = DENSE_ENTITY_KIND_STATUS
            columns.definition[dest] = s_def if s_known else 0
            columns.known[dest] = s_known
            columns.zone[dest] = s_zone
            columns.flags[dest] = (1 if s_known else 0) | ((int(owner_slots[o_idx]) & 0xF) << 12)
            st_code = int(state[si])
            columns.number_mask[dest, feature] = _model_mask(np.asarray([st_code], dtype=np.int64))[0]
            if st_code == int(TriState.VALUE):
                columns.numbers[dest, feature] = float(stacks[si])
        synth_cursor += statuses.count

    # Synthetic Act Boss entities from run_bosses.
    run_bosses = row.run_bosses
    if run_bosses.count:
        if DENSE_ENTITY_KIND_BOSS >= config.num_kinds:
            raise BridgeError("bridge_kind", "boss entity kind exceeds num_kinds")
        slot_feature = ENTITY_NUMERIC_FEATURES.index("slot")
        for bi in range(run_bosses.count):
            dest = synth_cursor + bi
            b_def = int(run_bosses.def_id[bi])
            b_known = int(run_bosses.def_known[bi]) != 0
            if b_def >= config.vocab_size:
                raise BridgeError("bridge_definition", "run_bosses.def_id exceeds vocab_size")
            columns.kind[dest] = DENSE_ENTITY_KIND_BOSS
            columns.definition[dest] = b_def if b_known else 0
            columns.known[dest] = b_known
            columns.zone[dest] = DENSE_ZONE_BOSS
            columns.flags[dest] = 1 if b_known else 0
            columns.number_mask[dest, slot_feature] = NUM_PRESENT
            columns.numbers[dest, slot_feature] = float(run_bosses.order_index[bi])
        synth_cursor += run_bosses.count

    # Synthetic Event identity entity from event table.
    event_synth_start = synth_cursor
    event_tbl = row.event
    if event_tbl.count:
        if DENSE_ENTITY_KIND_EVENT >= config.num_kinds:
            raise BridgeError("bridge_kind", "event entity kind exceeds num_kinds")
        for ei in range(event_tbl.count):
            dest = synth_cursor + ei
            e_def = int(event_tbl.event_def_id[ei])
            e_known = int(event_tbl.def_known[ei]) != 0
            if e_def >= config.vocab_size:
                raise BridgeError("bridge_definition", "event.event_def_id exceeds vocab_size")
            columns.kind[dest] = DENSE_ENTITY_KIND_EVENT
            columns.definition[dest] = e_def if e_known else 0
            columns.known[dest] = e_known
            columns.zone[dest] = DENSE_ZONE_EVENT
            columns.flags[dest] = (
                (1 if e_known else 0)
                | ((1 if int(event_tbl.continued[ei]) != 0 else 0) << 1)
                | ((int(event_tbl.phase[ei]) & 0xF) << 4)
            )
        synth_cursor += event_tbl.count

    # Run Act biome identity onto Player entity aux_def (distinguishes alternate Acts).
    if row.run.count and row.player.count:
        act_def = int(row.run.act_def_id[0])
        act_known = int(row.run.act_known[0]) != 0
        if act_def >= config.vocab_size:
            raise BridgeError("bridge_definition", "run.act_def_id exceeds vocab_size")
        if act_known and act_def > 0:
            p_idx = int(row.player.entity_idx[0])
            if 0 <= p_idx < count:
                columns.aux_def[p_idx] = act_def

    # Map boots fallback if free_travel extension was not emitted.
    if row.map.count and int(columns.global_mask[12]) == NUM_NA:
        if int(row.map.boots_state[0]) == int(TriState.VALUE):
            columns.global_mask[12] = NUM_PRESENT
            columns.global_numbers[12] = float(row.map.boots[0])

    # Apply structured fidelity & Markov extensions (orbs, gold, rest, event, card, select).
    _apply_structured_extensions(columns, row, extensions, config.vocab_size, event_synth_start)

    # Re-propagate card cost_x / affliction_id aux_def onto linked shop offers after extensions.
    if shop_offers.count:
        for i in range(shop_offers.count):
            card_idx = int(shop_offers.card_entity_idx[i])
            if card_idx == wire.NONE_ENTITY or card_idx >= count:
                continue
            offer_idx = int(shop_offers.entity_idx[i])
            if int(columns.flags[card_idx]) & (1 << 10):
                columns.flags[offer_idx] |= 1 << 10
            if int(columns.aux_def[offer_idx]) == 0 and int(columns.aux_def[card_idx]) > 0:
                columns.aux_def[offer_idx] = columns.aux_def[card_idx]

    if columns.flags.size and int(columns.flags.max()) >= (1 << config.num_flag_bits):
        raise BridgeError("bridge_flags", "entity flags exceed num_flag_bits")

    # Run progress (public): floor / ascension / boss witnesses.
    run = row.run
    if run.count:
        for feature, state_column, value_column in (
                (4, "floor_state", "floor"), (5, "ascension_state", "ascension"),
                (6, "act_state", "act")):
            state = _tri_state(run, state_column)
            columns.global_mask[feature] = _model_mask(state)[0]
            if int(state[0]) == int(TriState.VALUE):
                columns.global_numbers[feature] = float(
                    np.asarray(getattr(run, value_column))[0])
        if int(run.floor_state[0]) == int(TriState.VALUE):
            columns.floor = int(run.floor[0])
        if int(run.ascension_state[0]) == int(TriState.VALUE):
            columns.ascension = int(run.ascension[0])
    if int(row.scene.count):
        columns.global_mask[GLOBAL_SCENE_FAMILY_INDEX] = NUM_PRESENT
        columns.global_numbers[GLOBAL_SCENE_FAMILY_INDEX] = float(row.scene.family[0])
    # The act's Boss roster (`row.run_bosses`) is *not* cleared progress; only
    # confirmed cumulative public witnesses feed the outcome mask.
    columns.bosses = _confirmed_bosses(extensions)
    if columns.floor < 0:
        raise BridgeError("bridge_floor", "public floor cannot be negative")
    if columns.ascension not in BOSS_TOTALS:
        raise BridgeError("bridge_ascension", f"unsupported ascension {columns.ascension}")
    if columns.bosses > BOSS_TOTALS[columns.ascension]:
        raise BridgeError("bridge_bosses", "public boss witnesses exceed the ascension total")

    # Views choose one primary zone; ordered roles give RoPE a position and
    # unordered roles (draw/deck/preview/...) explicitly disable it.
    views = row.views
    if views.count:
        entity = np.asarray(views.entity_idx, dtype=np.int64)
        _check_entity_refs("views.entity_idx", entity, count)
        role = np.asarray(views.role, dtype=np.int64)
        priority = np.zeros_like(role)
        for role_value, value in _VIEW_PRIORITY.items():
            priority[role == role_value] = value
        best = np.zeros(count, dtype=np.int64)
        np.maximum.at(best, entity, priority)
        chosen = priority == best[entity]
        positions = np.flatnonzero(chosen)
        if positions.size:
            unique, first = np.unique(entity[positions], return_index=True)
            selected = positions[first]
            found = np.full(count, -1, dtype=np.int64)
            found[unique] = selected
            has = found >= 0
            zone = np.zeros(count, dtype=np.int64)
            zone[has] = role[found[has]]
            columns.zone[:count] = zone
            columns.position[:count][has] = np.asarray(views.order_index,
                                                       dtype=np.int64)[found[has]]
            ordered = np.isin(zone[has], list(_ORDERED_VIEWS))
            columns.position_mask[:count][has] = ordered
    if columns.zone.size and int(columns.zone.max()) >= config.num_zones:
        raise BridgeError("bridge_zone", "view role exceeds num_zones")

    # Defect Orb queue order: preserve exact queue position for RoPE + slot(14).
    if row.orbs.count:
        orb_entities = np.asarray(row.orbs.entity_idx, dtype=np.int64)
        _check_entity_refs("orbs.entity_idx", orb_entities, count)
        for oi in range(row.orbs.count):
            oe = int(orb_entities[oi])
            if not columns.position_mask[oe]:
                columns.position[oe] = oi
                columns.position_mask[oe] = True
            if int(columns.number_mask[oe, 14]) == NUM_NA:
                columns.number_mask[oe, 14] = NUM_PRESENT
                columns.numbers[oe, 14] = float(columns.position[oe])

    # Unknown definitions keep text; known rows never pay for the text encoder.
    for entity_index in np.flatnonzero(~columns.known[:count]):
        kind_value = int(columns.kind[entity_index])
        source = _TEXT_SOURCES.get(kind_value)
        if source is None:
            continue
        table_name, name_column, text_column = source
        table = getattr(row, table_name)
        positions = np.flatnonzero(np.asarray(table.entity_idx, dtype=np.int64)
                                   == entity_index)
        if positions.size == 0:
            continue
        position = int(positions[0])
        name = (_text_at(row, getattr(table, name_column)[position])
                if name_column is not None else "")
        description = _text_at(row, getattr(table, text_column)[position])
        if name or description:
            tokens = np.concatenate((
                _byte_tokens(name), np.asarray([TEXT_SEPARATOR_ID], dtype=np.int64),
                _byte_tokens(description)))
        else:
            tokens = np.frombuffer(_TINY_TEXT, dtype=np.uint8).astype(np.int64) + 1
        if len(tokens) > max_text_tokens:
            raise BridgeError("bridge_text_too_long",
                              f"unknown definition text needs {len(tokens)} tokens")
        columns.texts.append(tokens)
        columns.text_owners.append(int(entity_index))

    _extract_actions(row, config, columns)
    return columns


def _extract_actions(row: P1v3Row, config: Rl6ModelConfig,
                     columns: _RowColumns) -> None:
    actions = row.actions
    count = actions.count
    if count == 0:
        raise BridgeError("bridge_no_actions", "a decision row needs a non-empty catalog")
    operands = row.operands
    previews = row.previews
    if int(actions.operand_count.sum()) != operands.count:
        raise BridgeError("bridge_operands", "operand counts do not sum to operands")
    if int(actions.preview_count.sum()) != previews.count:
        raise BridgeError("bridge_previews", "preview counts do not sum to previews")
    kind = np.asarray(actions.kind_id, dtype=np.int64)
    known = np.asarray(actions.kind_known, dtype=np.bool_)
    if int(kind[known].max(initial=0)) >= config.num_action_kinds:
        raise BridgeError("bridge_action_kind", "action kind exceeds num_action_kinds")
    solid_kind = np.where(known, kind, 0).astype(np.int64)
    operand_count = np.asarray(actions.operand_count, dtype=np.int64)
    preview_count = np.asarray(actions.preview_count, dtype=np.int64)
    order = np.arange(operands.count, dtype=np.int64)
    operand_action = np.repeat(np.arange(count, dtype=np.int64), operand_count)
    role = np.asarray(operands.role, dtype=np.int64)
    entity = np.asarray(operands.entity_idx, dtype=np.int64)
    _check_entity_refs("operands.entity_idx", entity, columns.entities)
    subject = _first_operand(operand_action, order, entity,
                             role == int(schema.OperandRole.SUBJECT), count)
    target = _first_operand(operand_action, order, entity,
                            role == int(schema.OperandRole.TARGET), count)
    fallback = _first_operand(operand_action, order, entity,
                              role != int(schema.OperandRole.TARGET), count)
    source = np.where(subject >= 0, subject, fallback)
    target_count = np.bincount(operand_action[role == int(schema.OperandRole.TARGET)],
                               minlength=count).astype(np.float32)
    columns.action_kind = solid_kind
    columns.action_src = source
    columns.action_dst = target
    columns.action_numbers = np.zeros((count, len(ACTION_NUMERIC_FEATURES)),
                                      dtype=np.float32)
    columns.action_number_mask = np.zeros((count, len(ACTION_NUMERIC_FEATURES)),
                                          dtype=np.int8)
    columns.action_number_mask[:, :4] = NUM_PRESENT
    columns.action_numbers[:, 0] = operand_count
    columns.action_numbers[:, 1] = preview_count
    columns.action_numbers[:, 2] = target_count
    columns.action_numbers[:, 3] = np.asarray(actions.mapped, dtype=np.float32)
    subject_kind = np.full(count, -1, dtype=np.int64)
    found = source >= 0
    subject_kind[found] = columns.kind[source[found]]
    target_kind = np.full(count, -1, dtype=np.int64)
    found = target >= 0
    target_kind[found] = columns.kind[target[found]]
    for feature, values in ((4, subject_kind), (5, target_kind)):
        present = values >= 0
        columns.action_number_mask[present, feature] = NUM_PRESENT
        columns.action_numbers[present, feature] = values[present]
    if previews.count:
        preview_action = np.asarray(previews.action_idx, dtype=np.int64)
        if int(preview_action.min()) < 0 or int(preview_action.max()) >= count:
            raise BridgeError("bridge_previews", "preview action index outside the catalog")
        preview_target = np.asarray(previews.target_entity_idx, dtype=np.int64)
        targeted = preview_target != wire.NONE_ENTITY
        _check_entity_refs("previews.target_entity_idx",
                           preview_target[targeted], columns.entities)
        for feature, state_column, value_column in (
                (6, "damage_state", "damage"), (7, "block_state", "block")):
            masks, totals = _preview_totals(
                _tri_state(previews, state_column),
                np.asarray(getattr(previews, value_column), dtype=np.float32),
                preview_action, count)
            columns.action_number_mask[:, feature] = masks
            columns.action_numbers[:, feature] = totals
        # Per-action distribution facts: distinct target count, max/min and
        # sum-of-squares, so [6, 2] and [4, 4] are not the same model input.
        pair = np.stack((preview_action[targeted], preview_target[targeted]), axis=1)
        distinct = (np.unique(pair, axis=0) if pair.size
                    else np.zeros((0, 2), dtype=np.int64))
        distinct_count = np.bincount(distinct[:, 0], minlength=count) if distinct.size \
            else np.zeros(count, dtype=np.int64)
        has_preview = preview_count > 0
        columns.action_number_mask[has_preview, ACTION_PREVIEW_TARGET_COUNT_INDEX] = \
            NUM_PRESENT
        columns.action_numbers[has_preview, ACTION_PREVIEW_TARGET_COUNT_INDEX] = \
            distinct_count[has_preview]
        damage_state = _tri_state(previews, "damage_state")
        damage = np.asarray(previews.damage, dtype=np.float32)
        block_state = _tri_state(previews, "block_state")
        block = np.asarray(previews.block, dtype=np.float32)
        for feature, state, values, kind in (
                (ACTION_PREVIEW_DAMAGE_MAX_INDEX, damage_state, damage, "max"),
                (ACTION_PREVIEW_DAMAGE_MIN_INDEX, damage_state, damage, "min"),
                (ACTION_PREVIEW_DAMAGE_SUMSQ_INDEX, damage_state, damage, "sumsq"),
                (ACTION_PREVIEW_BLOCK_MAX_INDEX, block_state, block, "max"),
                (ACTION_PREVIEW_BLOCK_MIN_INDEX, block_state, block, "min")):
            if kind == "sumsq":
                masks, result = _preview_sumsq(state, values, preview_action, count)
            else:
                masks, result = _preview_extreme(
                    state, values, preview_action, count, maximum=kind == "max")
            columns.action_number_mask[:, feature] = masks
            columns.action_numbers[:, feature] = result
        # A deterministic digest of every public preview fact for the action.
        # It makes a changed target distribution distinguishable even when count,
        # total, max/min and sum-of-squares happen to collide.
        signature_rows: dict[int, list[bytes]] = {}
        preview_flags = np.asarray(previews.flags, dtype=np.int64)
        for row_index in range(previews.count):
            action_row = int(preview_action[row_index])
            signature_rows.setdefault(action_row, []).append(struct.pack(
                "<ii di d i",
                int(preview_target[row_index]), int(damage_state[row_index]),
                float(damage[row_index]), int(block_state[row_index]),
                float(block[row_index]), int(preview_flags[row_index])))
        for action_row, items in signature_rows.items():
            columns.action_number_mask[
                action_row, ACTION_PREVIEW_SIGNATURE_INDEX] = NUM_PRESENT
            columns.action_numbers[action_row, ACTION_PREVIEW_SIGNATURE_INDEX] = float(
                int.from_bytes(hashlib.sha256(b"|".join(sorted(items))).digest()[:3],
                               "big"))
        # Per preview target entity: the summed incoming preview damage/block.
        # A missing leaf keeps MISSING and contributes no fake zero.
        target_index = preview_target[targeted]
        for feature, state, values in (
                (ENTITY_PREVIEW_DAMAGE_INDEX, damage_state, damage),
                (ENTITY_PREVIEW_BLOCK_INDEX, block_state, block)):
            if target_index.size == 0:
                continue
            state_rows = state[targeted]
            value_rows = state_rows == int(TriState.VALUE)
            value_counts = np.bincount(
                target_index[value_rows], minlength=columns.entities)
            missing = np.bincount(
                target_index[state_rows == int(TriState.MISSING)],
                minlength=columns.entities) > 0
            present = value_counts > 0
            sums = np.bincount(target_index[value_rows],
                               weights=values[targeted][value_rows].astype(np.float64),
                               minlength=columns.entities).astype(np.float32)
            columns.number_mask[present, feature] = NUM_PRESENT
            columns.number_mask[missing & ~present, feature] = NUM_MISSING
            columns.numbers[present, feature] = sums[present]
        # The counts are also visible as features, including when no preview exists.
        columns.action_number_mask[:, 1] = NUM_PRESENT
        columns.action_numbers[:, 1] = preview_count


def _normalise_rows(rows: object, *, vocabulary: Any | None,
                    verify_digests: bool) -> list[P1v3Row]:
    if isinstance(rows, ColumnarWirePage):
        return [wire.unpack_wire_row(rows.row(index), vocabulary=vocabulary,
                                     verify_digests=verify_digests)
                for index in range(rows.row_count)]
    if isinstance(rows, P1v3Row):
        return [rows]
    if isinstance(rows, (bytes, bytearray, memoryview)):
        raw = bytes(rows)
        if raw[:4] == wire.BATCH_MAGIC:
            return wire.unpack_wire_batch(raw, vocabulary=vocabulary,
                                          verify_digests=verify_digests)
        return [wire.unpack_wire_row(raw, vocabulary=vocabulary,
                                     verify_digests=verify_digests)]
    if isinstance(rows, Iterable):
        decoded: list[P1v3Row] = []
        for item in rows:
            if isinstance(item, P1v3Row):
                decoded.append(item)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                decoded.append(wire.unpack_wire_row(item, vocabulary=vocabulary,
                                                    verify_digests=verify_digests))
            else:
                raise BridgeError("bridge_row_type",
                                  f"unsupported row {type(item).__name__}")
        return decoded
    raise BridgeError("bridge_row_type", f"unsupported rows {type(rows).__name__}")


def _wire_rows_to_gpu_batch_python(
        rows: object, bucket_spec: BucketSpec | None = None, device: str = "cpu", *,
        config: Rl6ModelConfig | None = None, vocabulary: Any | None = None,
        verify_digests: bool = True, max_text_tokens: int = 512,
        validate: bool = False, pin_memory: bool = False) -> Rl6GpuBatch:
    """Reference (pure Python/NumPy) conversion from decoded rows to a batch.

    This stays the authority for exact semantics; the C99 bridge is admitted
    only after it has proved bit-identical output on the same wire bytes.
    ``rows`` may be one :class:`~stpd.p1.v3.schema.P1v3Row`, one wire row, a wire
    batch frame, a :class:`ColumnarWirePage`, or an iterable of those.  Every row
    is padded to the smallest common scene/action bucket (``BucketSpec``) that
    fits the whole call; a long-tail row uses its exact length, never a
    truncated one.  Every range/shape assertion runs here on the host tensors
    via ``validate_batch_host`` before the optional device move, so the model's
    ``validate=False`` forward path stays free of GPU->host synchronisation.
    """
    model_config = config or Rl6ModelConfig()
    if not isinstance(model_config, Rl6ModelConfig):
        raise TypeError("config must be an Rl6ModelConfig")
    spec = bucket_spec or BucketSpec.common()
    if not isinstance(spec, BucketSpec):
        raise TypeError("bucket_spec must be a BucketSpec")
    if type(max_text_tokens) is not int or max_text_tokens <= 0:
        raise BridgeError("bridge_text_budget", "max_text_tokens must be positive")
    if model_config.text_vocab_size <= TEXT_SEPARATOR_ID:
        raise BridgeError("bridge_text_vocab", "text_vocab_size cannot hold byte tokens")
    if (model_config.num_numeric_features != len(ENTITY_NUMERIC_FEATURES)
            or model_config.num_global_features != len(GLOBAL_NUMERIC_FEATURES)
            or model_config.num_action_numeric_features != len(ACTION_NUMERIC_FEATURES)):
        raise BridgeError("bridge_feature_width_mismatch",
                          "config numeric feature widths do not match the dense layout")
    decoded = _normalise_rows(rows, vocabulary=vocabulary,
                              verify_digests=verify_digests)
    if not decoded:
        raise BridgeError("bridge_empty", "at least one row is required")
    if vocabulary is not None:
        # Decoding already binds raw bytes to the vocabulary; typed rows bypass
        # that path, so enforce the same identity on already-decoded inputs
        # before any table is interpreted through this vocabulary.
        expected_version = int(vocabulary.version_token)
        for index, row in enumerate(decoded):
            if int(row.header.vocab_version) != expected_version:
                raise BridgeError(
                    "wire_vocabulary",
                    f"row {index} vocabulary version token mismatch")
            if int(row.header.schema_hash) != int(schema.SCHEMA_HASH_U64):
                raise BridgeError(
                    "wire_vocabulary",
                    f"row {index} schema hash does not match this contract")
    columns = [_extract_row(row, model_config, max_text_tokens=max_text_tokens,
                            vocabulary=vocabulary)
               for row in decoded]
    batch = len(columns)
    scene_len = max(spec.scene_bucket(max(1, column.entities)) for column in columns)
    action_len = max(spec.action_bucket(column.action_kind.size) for column in columns)

    entity_kind = np.zeros((batch, scene_len), dtype=np.int64)
    entity_def = np.zeros((batch, scene_len), dtype=np.int64)
    entity_aux_def = np.zeros((batch, scene_len), dtype=np.int64)
    entity_zone = np.zeros((batch, scene_len), dtype=np.int64)
    entity_flags = np.zeros((batch, scene_len), dtype=np.int64)
    entity_nums = np.zeros((batch, scene_len, len(ENTITY_NUMERIC_FEATURES)),
                           dtype=np.float32)
    entity_num_mask = np.zeros(entity_nums.shape, dtype=np.int8)
    scene_valid = np.zeros((batch, scene_len), dtype=np.bool_)
    entity_pos = np.zeros((batch, scene_len), dtype=np.int64)
    pos_mask = np.zeros((batch, scene_len), dtype=np.bool_)
    global_nums = np.zeros((batch, len(GLOBAL_NUMERIC_FEATURES)), dtype=np.float32)
    global_mask = np.zeros(global_nums.shape, dtype=np.int8)
    action_kind = np.zeros((batch, action_len), dtype=np.int64)
    action_src = np.full((batch, action_len), -1, dtype=np.int64)
    action_dst = np.full((batch, action_len), -1, dtype=np.int64)
    action_nums = np.zeros((batch, action_len, len(ACTION_NUMERIC_FEATURES)),
                           dtype=np.float32)
    action_num_mask = np.zeros(action_nums.shape, dtype=np.int8)
    action_valid = np.zeros((batch, action_len), dtype=np.bool_)
    floor = np.zeros(batch, dtype=np.int64)
    bosses = np.zeros(batch, dtype=np.int64)
    ascension = np.zeros(batch, dtype=np.int64)
    text_rows: list[np.ndarray] = []
    text_owners: list[int] = []

    for row_index, column in enumerate(columns):
        entities = column.entities
        actions = column.action_kind.size
        entity_kind[row_index, :entities] = column.kind
        entity_def[row_index, :entities] = column.definition
        entity_aux_def[row_index, :entities] = column.aux_def
        entity_zone[row_index, :entities] = column.zone
        entity_flags[row_index, :entities] = column.flags
        entity_nums[row_index, :entities] = column.numbers
        entity_num_mask[row_index, :entities] = column.number_mask
        entity_pos[row_index, :entities] = column.position
        pos_mask[row_index, :entities] = column.position_mask
        scene_valid[row_index, :entities] = True
        global_nums[row_index] = column.global_numbers
        global_mask[row_index] = column.global_mask
        action_kind[row_index, :actions] = column.action_kind
        action_src[row_index, :actions] = column.action_src
        action_dst[row_index, :actions] = column.action_dst
        action_nums[row_index, :actions] = column.action_numbers
        action_num_mask[row_index, :actions] = column.action_number_mask
        action_valid[row_index, :actions] = True
        floor[row_index] = column.floor
        bosses[row_index] = column.bosses
        ascension[row_index] = column.ascension
        for tokens, entity_index in zip(column.texts, column.text_owners, strict=True):
            text_rows.append(tokens)
            text_owners.append(row_index * scene_len + entity_index)

    text_ids: np.ndarray | None = None
    text_valid: np.ndarray | None = None
    text_owner: np.ndarray | None = None
    if text_rows:
        width = max(len(tokens) for tokens in text_rows)
        text_ids = np.zeros((len(text_rows), width), dtype=np.int64)
        text_valid = np.zeros((len(text_rows), width), dtype=np.bool_)
        for index, tokens in enumerate(text_rows):
            text_ids[index, :len(tokens)] = tokens
            text_valid[index, :len(tokens)] = True
        text_owner = np.asarray(text_owners, dtype=np.int64)

    batch_value = Rl6GpuBatch(
        entity_kind=torch.from_numpy(entity_kind),
        entity_def=torch.from_numpy(entity_def),
        entity_zone=torch.from_numpy(entity_zone),
        entity_flags=torch.from_numpy(entity_flags),
        entity_nums=torch.from_numpy(entity_nums),
        entity_num_mask=torch.from_numpy(entity_num_mask),
        scene_valid=torch.from_numpy(scene_valid),
        global_nums=torch.from_numpy(global_nums),
        global_mask=torch.from_numpy(global_mask),
        action_kind=torch.from_numpy(action_kind),
        action_src_idx=torch.from_numpy(action_src),
        action_dst_idx=torch.from_numpy(action_dst),
        action_nums=torch.from_numpy(action_nums),
        action_num_mask=torch.from_numpy(action_num_mask),
        action_valid=torch.from_numpy(action_valid),
        text_ids=None if text_ids is None else torch.from_numpy(text_ids),
        text_valid=None if text_valid is None else torch.from_numpy(text_valid),
        text_owner=None if text_owner is None else torch.from_numpy(text_owner),
        entity_pos=torch.from_numpy(entity_pos),
        pos_mask=torch.from_numpy(pos_mask),
        floor=torch.from_numpy(floor),
        bosses_cleared=torch.from_numpy(bosses),
        ascension=torch.from_numpy(ascension),
        entity_aux_def=torch.from_numpy(entity_aux_def),
    )
    if pin_memory and torch.cuda.is_available():
        moved = {name: (None if value is None else value.pin_memory())
                 for name, value in batch_value.__dict__.items()}
        batch_value = cast(Rl6GpuBatch, Rl6GpuBatch(**moved))
    # Admission boundary: every range/shape assertion runs here on the CPU
    # tensors, before the batch can reach a CUDA graph capture.  The model's
    # forward hot path deliberately contains no host synchronisation.
    validate_batch_host(batch_value, model_config)
    if validate:
        batch_value.validate(model_config)
    return batch_value if device == "cpu" else batch_value.to(device)


def _fast_rows_candidate(rows: object) -> bool:
    """True when ``rows`` is a raw byte source the native decoder understands."""
    if isinstance(rows, ColumnarWirePage):
        return rows.row_count > 0
    if isinstance(rows, (bytes, bytearray, memoryview)):
        raw = bytes(rows) if not isinstance(rows, memoryview) else rows.tobytes()
        return len(raw) >= wire.HEADER_BYTES and raw[:4] != wire.BATCH_MAGIC
    if (isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray,
                                                             memoryview))
            and len(rows) > 0):
        return all(isinstance(item, (bytes, bytearray, memoryview)) for item in rows)
    return False


def scan_wire_frames(
        rows: object) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Native pass-1 scan of raw wire frames for the R19 split planner.

    Returns ``(entity_counts, action_counts, text_capacity)`` or ``None`` when
    the native decoder is disabled/unavailable or rejects a frame.  A rejection
    is not an error here: the caller falls back to the normal decode, which owns
    the public WireError/BridgeError mapping.
    """
    if (os.environ.get("RL6_DISABLE_FAST_DECODE") == "1"
            or not _fast_rows_candidate(rows)):
        return None
    from . import _fast_bridge

    if not _fast_bridge.fast_bridge_available():
        return None
    frames = _fast_bridge.frames_of(rows)
    if frames is None:
        return None
    try:
        return _fast_bridge.scan_frames(frames)
    except (_fast_bridge._FastDecodeError, BufferError):
        return None


def wire_rows_to_split_batches(
        rows: object, *, short_index: Any, long_index: Any,
        short_scene_len: int, long_scene_len: int, long_action_len: int,
        config: Rl6ModelConfig | None = None, vocabulary: Any | None = None,
        verify_digests: bool = True, max_text_tokens: int = 512,
        text_capacity: int = 0) -> tuple[Rl6GpuBatch, Rl6GpuBatch] | None:
    """R19 native split decode into the two narrow CPU halves.

    ``short_index``/``long_index`` are the planner's row partition; the native
    decoder writes short rows directly into a ``(n_short, short_scene_len, 16)``
    buffer and long rows into ``(n_long, long_scene_len, long_action_len)`` in
    one GIL-free pass.  Returns ``None`` for every fallback condition (disabled
    bridge, unavailable native library, native rejection, reference-only row) so
    the caller can use the existing full decode plus :class:`SceneSplit`.
    """
    model_config = config or Rl6ModelConfig()
    if not isinstance(model_config, Rl6ModelConfig):
        raise TypeError("config must be an Rl6ModelConfig")
    if (os.environ.get("RL6_DISABLE_FAST_DECODE") == "1"
            or not _fast_rows_candidate(rows)):
        return None
    from . import _fast_bridge

    if not _fast_bridge.fast_bridge_available():
        return None
    frames = _fast_bridge.frames_of(rows)
    if frames is None:
        return None
    try:
        return _fast_bridge.decode_frames_to_split_batches(
            frames, short_index=short_index, long_index=long_index,
            short_scene_len=short_scene_len,
            long_scene_len=long_scene_len, long_action_len=long_action_len,
            config=model_config, vocabulary=vocabulary,
            verify_digests=verify_digests, max_text_tokens=max_text_tokens,
            text_capacity=text_capacity)
    except (_fast_bridge._FastDecodeError, BufferError):
        return None


def wire_rows_to_gpu_batch(
        rows: object, bucket_spec: BucketSpec | None = None, device: str = "cpu", *,
        config: Rl6ModelConfig | None = None, vocabulary: Any | None = None,
        verify_digests: bool = True, max_text_tokens: int = 512,
        validate: bool = False, pin_memory: bool = False) -> Rl6GpuBatch:
    """Convert typed/raw p1v3 rows into Track 2's dense ``Rl6GpuBatch``.

    Raw wire bytes (a :class:`ColumnarWirePage`, a wire frame, or a sequence of
    frames) take the self-contained C99 decoder when it is available and
    ``RL6_DISABLE_FAST_DECODE != "1"``.  Every native rejection is re-decoded by
    the Python reference before the public exception is raised, and a row the
    native decoder cannot prove identical is transparently handed back to that
    same reference, so the fast path never changes semantics or error codes.
    """
    model_config = config or Rl6ModelConfig()
    if not isinstance(model_config, Rl6ModelConfig):
        raise TypeError("config must be an Rl6ModelConfig")
    spec = bucket_spec or BucketSpec.common()
    if not isinstance(spec, BucketSpec):
        raise TypeError("bucket_spec must be a BucketSpec")
    if type(max_text_tokens) is not int or max_text_tokens <= 0:
        raise BridgeError("bridge_text_budget", "max_text_tokens must be positive")
    if model_config.text_vocab_size <= TEXT_SEPARATOR_ID:
        raise BridgeError("bridge_text_vocab", "text_vocab_size cannot hold byte tokens")
    if (model_config.num_numeric_features != len(ENTITY_NUMERIC_FEATURES)
            or model_config.num_global_features != len(GLOBAL_NUMERIC_FEATURES)
            or model_config.num_action_numeric_features != len(ACTION_NUMERIC_FEATURES)):
        raise BridgeError("bridge_feature_width_mismatch",
                          "config numeric feature widths do not match the dense layout")
    if (os.environ.get("RL6_DISABLE_FAST_DECODE") != "1"
            and _fast_rows_candidate(rows)):
        from . import _fast_bridge

        if _fast_bridge.fast_bridge_available():
            try:
                fast = _fast_bridge.wire_bytes_to_gpu_batch(
                    rows, spec, device, config=model_config, vocabulary=vocabulary,
                    verify_digests=verify_digests, max_text_tokens=max_text_tokens,
                    validate=validate, pin_memory=pin_memory)
            except _fast_bridge.FastBridgeUnavailable:
                fast = None
            if fast is not None:
                return cast(Rl6GpuBatch, fast)
    return _wire_rows_to_gpu_batch_python(
        rows, spec, device, config=model_config, vocabulary=vocabulary,
        verify_digests=verify_digests, max_text_tokens=max_text_tokens,
        validate=validate, pin_memory=pin_memory)


__all__ = [
    "ACTION_NUMERIC_FEATURES",
    "BridgeError",
    "ColumnarWirePage",
    "ENTITY_NUMERIC_FEATURES",
    "GLOBAL_NUMERIC_FEATURES",
    "GLOBAL_SCENE_FAMILY_INDEX",
    "PAGE_HEADER_BYTES",
    "PAGE_MAGIC",
    "PAGE_VERSION",
    "PageError",
    "TEXT_SEPARATOR_ID",
    "open_page",
    "scan_wire_frames",
    "wire_rows_to_gpu_batch",
    "wire_rows_to_split_batches",
    "write_page",
]
