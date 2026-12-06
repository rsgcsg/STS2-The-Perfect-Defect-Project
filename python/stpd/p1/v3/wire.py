"""Compact columnar binary codec for ``stpd/p1-v3-wire-1``.

A row is

::

    header (fixed, 176 bytes) | payload (tables, columns contiguous)

The payload contains each table's columns in schema order, little-endian and
aligned to their natural size (``min(itemsize, 8)``).  Alignment padding is
zero.  There is no JSON, pickle or object graph on the wire.

The header carries row counts, a CRC-32 over the payload and two semantic
digests:

* ``observation_sha256`` -- SHA-256 of the model-visible observation payload.
* ``catalog_sha256`` -- SHA-256 of the action catalog payload.

The action catalog starts at the ``actions`` table.  Text is part of the
observation payload, so a changed public label still changes
``observation_sha256``; the catalog digest binds action kind/operand/preview
structure exactly.  Transport aliases and ``choice_id`` never enter either
payload, so hidden mutation and alias renaming leave the bytes identical.

Fail-closed rules: bad magic/version/numeric format/schema prefix, truncated or
over-long bytes, CRC mismatch, digest mismatch, out-of-bounds entity/action/text
references, non-finite floats, duplicate view ranks and a vocabulary-version
mismatch all raise :class:`WireError` rather than returning a partial row.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import replace
from enum import IntEnum
from typing import Any, cast

import numpy as np

from . import schema
from .schema import (
    FORMAT_VERSION,
    MAGIC,
    MAX_ROWS,
    NUMERIC_FORMAT_ID,
    SCHEMA_HASH_U64,
    TABLES,
    Header,
    P1v3Row,
    TextTable,
)
from .vocab import Vocabulary

BATCH_MAGIC = schema.BATCH_MAGIC
NONE_ENTITY = 0xFFFF

HEADER_STRUCT = struct.Struct("<4sHHHBBQQQ32s32sIII")
COUNT_STRUCT = struct.Struct("<H")
TEXT_BYTES_STRUCT = struct.Struct("<I")
BATCH_STRUCT = struct.Struct("<4sHHI")
HEADER_FIXED = HEADER_STRUCT.size  # 112
COUNT_OFFSET = HEADER_FIXED
COUNTS_BYTES = 2 * len(TABLES)
TEXT_BYTES_OFFSET = COUNT_OFFSET + COUNTS_BYTES
HEADER_BYTES = TEXT_BYTES_OFFSET + TEXT_BYTES_STRUCT.size  # 176


class WireError(ValueError):
    """Fail-closed wire or semantic-contract violation."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def _align(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def _column_span(count: int, dtype: str, offset: int) -> tuple[int, int, int]:
    size = np.dtype(dtype).itemsize
    start = _align(offset, min(size, 8))
    return start, size, start + size * count


def _layout(counts: list[int], text_bytes: int
            ) -> tuple[list[tuple[str, str, int, int, int]], int, int, int]:
    """Return (spans, payload_bytes, actions_offset, catalog_end).

    A span is ``(table, column, offset, itemsize, nbytes)``.  The catalog is the
    contiguous ``actions`` + ``operands`` + ``previews`` range; extensions,
    objects and text follow it and belong to the observation payload.
    """
    offset = 0
    spans: list[tuple[str, str, int, int, int]] = []
    actions_offset = 0
    catalog_end = 0
    for spec, count in zip(TABLES, counts, strict=True):
        if spec.name == "actions":
            actions_offset = _align(offset, 2)
            offset = actions_offset
        if spec.name == "extensions":
            catalog_end = _align(offset, min(np.dtype(spec.columns[0].dtype).itemsize, 8))
            offset = catalog_end
        if spec.text:
            if count > MAX_ROWS:
                raise WireError("wire_bounds", "text count exceeds u16")
            start, size, end = _column_span(count + 1, schema.U32, offset)
            spans.append((spec.name, "offsets", start, size, end - start))
            offset = end
            if text_bytes < 0:
                raise WireError("wire_bounds", "negative text blob")
            spans.append((spec.name, "blob", offset, 1, text_bytes))
            offset += text_bytes
            continue
        for column in spec.columns:
            start, size, end = _column_span(count, column.dtype, offset)
            spans.append((spec.name, column.name, start, size, end - start))
            offset = end
    return spans, offset, actions_offset, catalog_end


def _counts_of(row: P1v3Row) -> list[int]:
    counts: list[int] = []
    for spec in TABLES:
        table = getattr(row, spec.name)
        count = table.count
        if not isinstance(count, int) or count < 0 or count > MAX_ROWS:
            raise WireError("wire_bounds", f"{spec.name} count {count} exceeds u16")
        counts.append(count)
    return counts


def _check_array(spec: schema.TableSpec, column: schema.Column, array: object,
                 count: int) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise WireError("wire_type", f"{spec.name}.{column.name} is not a numpy array")
    expected = np.dtype(column.dtype)
    if array.dtype != expected:
        raise WireError("wire_type",
                        f"{spec.name}.{column.name} dtype {array.dtype} != {expected}")
    if array.ndim != 1:
        raise WireError("wire_type", f"{spec.name}.{column.name} is not one-dimensional")
    if len(array) != count:
        raise WireError("wire_bounds",
                        f"{spec.name}.{column.name} length {len(array)} != {count}")
    if np.dtype(column.dtype).kind == "f" and array.size and not np.isfinite(array).all():
        raise WireError("wire_number", f"{spec.name}.{column.name} has non-finite value")
    return array


def _enum_values(enum_type: type[IntEnum]) -> np.ndarray:
    return np.array([int(member) for member in enum_type], dtype=np.int64)


def _require_enum(name: str, values: np.ndarray, enum_type: type[IntEnum]) -> None:
    if values.size == 0:
        return
    if not np.isin(values, _enum_values(enum_type)).all():
        raise WireError("wire_enum", f"{name} has a value outside {enum_type.__name__}")


def _require_tristate(name: str, values: np.ndarray) -> None:
    if values.size and int(values.max()) > int(schema.TriState.VALUE):
        raise WireError("wire_enum", f"{name} has an invalid tri-state")


def _require_entity_ref(name: str, values: np.ndarray, entity_count: int,
                        *, none: bool = False) -> None:
    if values.size == 0:
        return
    high = int(values.max())
    if none:
        valid = (values == NONE_ENTITY) | (values < entity_count)
        if not bool(valid.all()):
            raise WireError("wire_bounds", f"{name} references an entity outside the row")
    elif high >= entity_count:
        raise WireError("wire_bounds", f"{name} references entity {high} >= {entity_count}")


def _require_text_ref(name: str, values: np.ndarray, text_count: int) -> None:
    if values.size and int(values.max()) >= text_count:
        raise WireError("wire_bounds", f"{name} references text beyond the row")


def _require_rank(name: str, roles: np.ndarray, order: np.ndarray) -> None:
    if roles.size == 0:
        return
    for role in np.unique(roles):
        selected = order[roles == role]
        if selected.size == 0:
            continue
        expected = np.arange(selected.size, dtype=selected.dtype)
        if not np.array_equal(np.sort(selected), expected):
            raise WireError("wire_rank", f"{name} role {int(role)} is not ranked 0..n-1")


def _definition_columns() -> list[tuple[str, str, str | None, str]]:
    """(table, id column, known column, vocabulary namespace)."""
    return [
        ("cards", "def_id", "def_known", "card"),
        ("cards", "enchant_def_id", "enchant_known", "enchant"),
        ("enemies", "def_id", "def_known", "enemy"),
        ("enemies", "intent_def_id", "intent_known", "intent"),
        ("statuses", "def_id", "def_known", "status"),
        ("orbs", "def_id", "def_known", "orb"),
        ("companions", "def_id", "def_known", "companion"),
        ("player", "character_def_id", "character_known", "character"),
        ("relics", "def_id", "def_known", "relic"),
        ("potions", "def_id", "def_known", "potion"),
        ("run", "act_def_id", "act_known", "event"),
        ("run_bosses", "def_id", "def_known", "enemy"),
        ("event", "event_def_id", "def_known", "event"),
        ("event_options", "def_id", "def_known", "option"),
        ("event_options", "consequence_def_id", None, "event"),
        ("actions", "kind_id", "kind_known", "action"),
    ]


def _validate_row(row: P1v3Row, vocabulary: Vocabulary | None) -> None:
    entity_count = row.entities.count
    text_count = row.texts.count
    if text_count < 1:
        raise WireError("wire_text", "text table must contain the empty string at index 0")
    if len(row.texts.offsets) != text_count + 1:
        raise WireError("wire_bounds", "text offsets length mismatch")
    if row.texts.offsets[0] != 0 or int(row.texts.offsets[-1]) != len(row.texts.blob):
        raise WireError("wire_text", "text offsets do not span the blob")
    if row.texts.count and (np.diff(row.texts.offsets.astype(np.int64)) < 0).any():
        raise WireError("wire_text", "text offsets are not monotonic")
    for index in range(text_count):
        start, end = int(row.texts.offsets[index]), int(row.texts.offsets[index + 1])
        try:
            row.texts.blob[start:end].decode("utf-8")
        except UnicodeDecodeError as error:
            raise WireError("wire_text", f"text {index} is not UTF-8") from error

    # Every table/column is one-dimensional with exactly its table's row count.
    for spec in TABLES:
        table = getattr(row, spec.name)
        count = table.count
        if not 0 <= count <= MAX_ROWS:
            raise WireError("wire_bounds", f"{spec.name} count out of range")
        if spec.text:
            if len(table.offsets) != count + 1:
                raise WireError("wire_bounds", f"{spec.name}.offsets length mismatch")
            continue
        for column in spec.columns:
            _check_array(spec, column, getattr(table, column.name), count)
        if spec.name in {"scene", "combat", "run", "shop", "event", "select", "map"} \
                and count > 1:
            raise WireError("wire_bounds", f"{spec.name} is a single-row surface")

    _require_enum("entities.entity_kind", row.entities.entity_kind, schema.EntityKind)
    _require_enum("views.role", row.views.role, schema.ViewRole)
    _require_enum("operands.role", row.operands.role, schema.OperandRole)
    for name in ("cards.cost_state", "cards.damage_state", "cards.block_state",
                 "cards.hits_state", "cards.enchant_amount_state",
                 "combat.round_state", "combat.turn_state", "combat.energy_state",
                 "combat.stars_state", "combat.hp_state", "combat.max_hp_state",
                 "combat.block_state", "enemies.hp_state", "enemies.max_hp_state",
                 "enemies.block_state", "enemies.incoming_state",
                 "enemies.incoming_hits_state", "statuses.stacks_state",
                 "orbs.passive_state", "orbs.evoke_state", "companions.hp_state",
                 "companions.block_state", "player.hp_state", "player.max_hp_state",
                 "player.gold_state", "player.max_potions_state", "relics.counter_state",
                 "potions.slot_state", "potions.charges_state", "run.act_state",
                 "run.floor_state", "run.ascension_state", "shop.purge_cost_state",
                 "shop_offers.price_state", "shop_offers.stock_state",
                 "select.min_state", "select.max_state", "map.boots_state",
                 "map.act_state", "map_nodes.x_state", "map_nodes.y_state",
                 "map_nodes.floor_state", "previews.damage_state",
                 "previews.block_state"):
        table_name, column_name = name.split(".", 1)
        _require_tristate(name, getattr(getattr(row, table_name), column_name))
    _require_enum("scene.family", row.scene.family, schema.SceneFamily)
    _require_enum("enemies.intent_kind", row.enemies.intent_kind, schema.IntentKind)
    _require_enum("shop_offers.kind", row.shop_offers.kind, schema.OfferKind)
    _require_enum("map_nodes.kind", row.map_nodes.kind, schema.MapNodeKind)
    _require_enum("select.mode", row.select.mode, schema.SelectMode)
    _require_enum("extensions.dtype", row.extensions.dtype, schema.ExtensionDType)

    _require_entity_ref("cards.entity_idx", row.cards.entity_idx, entity_count)
    _require_entity_ref("views.entity_idx", row.views.entity_idx, entity_count)
    _require_entity_ref("combat.entity_idx", row.combat.entity_idx, entity_count)
    _require_entity_ref("enemies.entity_idx", row.enemies.entity_idx, entity_count)
    _require_entity_ref("statuses.owner_entity_idx", row.statuses.owner_entity_idx, entity_count)
    _require_entity_ref("orbs.entity_idx", row.orbs.entity_idx, entity_count)
    _require_entity_ref("companions.entity_idx", row.companions.entity_idx, entity_count)
    _require_entity_ref("player.entity_idx", row.player.entity_idx, entity_count)
    _require_entity_ref("relics.entity_idx", row.relics.entity_idx, entity_count)
    _require_entity_ref("potions.entity_idx", row.potions.entity_idx, entity_count)
    _require_entity_ref("shop_offers.entity_idx", row.shop_offers.entity_idx, entity_count)
    _require_entity_ref("select_candidates.entity_idx", row.select_candidates.entity_idx,
                        entity_count)
    _require_entity_ref("map.current_entity_idx", row.map.current_entity_idx, entity_count,
                        none=True)
    _require_entity_ref("map_nodes.entity_idx", row.map_nodes.entity_idx, entity_count)
    _require_entity_ref("map_edges.from_entity_idx", row.map_edges.from_entity_idx,
                        entity_count)
    _require_entity_ref("map_edges.to_entity_idx", row.map_edges.to_entity_idx, entity_count)
    _require_entity_ref("targets.owner_entity_idx", row.targets.owner_entity_idx, entity_count)
    _require_entity_ref("targets.target_entity_idx", row.targets.target_entity_idx,
                        entity_count)
    _require_entity_ref("operands.entity_idx", row.operands.entity_idx, entity_count)
    _require_entity_ref("previews.target_entity_idx", row.previews.target_entity_idx,
                        entity_count, none=True)
    _require_entity_ref("shop_offers.card_entity_idx", row.shop_offers.card_entity_idx,
                        entity_count, none=True)
    if row.extensions.owner_entity_idx.size and \
            int(row.extensions.owner_entity_idx.max()) > entity_count:
        raise WireError("wire_bounds", "extension owner is outside the row")
    if row.actions.kind_known.size and int(row.actions.kind_known.max()) > 1:
        raise WireError("wire_enum", "actions.kind_known must be 0/1")
    if row.actions.operand_count.size:
        if int(row.actions.operand_count.sum()) != row.operands.count:
            raise WireError("wire_bounds", "action operand counts do not sum to operands")
        if int(row.actions.preview_count.sum()) != row.previews.count:
            raise WireError("wire_bounds", "action preview counts do not sum to previews")
        expected = np.repeat(np.arange(row.actions.count, dtype=np.uint16),
                             row.actions.preview_count.astype(np.int64))
        if not np.array_equal(row.previews.action_idx, expected):
            raise WireError("wire_bounds", "previews are not grouped by action")
    _require_rank("views", row.views.role, row.views.order_index)
    _require_rank("select_candidates", np.zeros(row.select_candidates.count, dtype=np.uint8),
                  row.select_candidates.order_index)

    # Every text-bearing column stays inside the interned text table.
    for table_name, column_name in schema.TEXT_REF_COLUMNS:
        _require_text_ref(f"{table_name}.{column_name}",
                          getattr(getattr(row, table_name), column_name), text_count)

    # Definition ids are registry indices; 0 means UNKNOWN and is explicit.
    for table, id_column, known_column, namespace in _definition_columns():
        ids = getattr(getattr(row, table), id_column)
        if known_column is not None:
            known = getattr(getattr(row, table), known_column)
            if known.size and int(known.max()) > 1:
                raise WireError("wire_enum", f"{table}.{known_column} must be 0/1")
            if not np.array_equal(ids != 0, known != 0):
                raise WireError("wire_definition",
                                f"{table}.{id_column} and {known_column} disagree")
        if vocabulary is not None:
            entries = len(vocabulary.entries(namespace))
            if ids.size and int(ids.max()) >= entries:
                raise WireError("wire_definition",
                                f"{table}.{id_column} references unknown {namespace} id")
            if known_column is not None:
                expected = np.array([vocabulary.is_known(namespace, int(value))
                                     for value in ids], dtype=np.uint8)
                known = getattr(getattr(row, table), known_column)
                if not np.array_equal(known, expected):
                    raise WireError("wire_definition",
                                    f"{table}.{known_column} disagrees with vocabulary")
        elif known_column is not None:
            known = getattr(getattr(row, table), known_column)
            if known.size and int(known.max()) > 1:
                raise WireError("wire_enum", f"{table}.{known_column} must be 0/1")
    if row.extensions.field_id.size and \
            ((row.extensions.field_id == 0) == (row.extensions.field_ref == 0)).any():
        raise WireError("wire_extension", "extension needs exactly one field id/ref")
    if row.extensions.dtype.size and int(row.extensions.dtype.max()) >= 1:
        text_rows = row.extensions.dtype == int(schema.ExtensionDType.TEXT)
        if text_rows.any():
            _require_text_ref("extensions.text_ref", row.extensions.text_ref[text_rows],
                              text_count)
        reference_rows = row.extensions.dtype == int(schema.ExtensionDType.REF)
        if reference_rows.any():
            references = row.extensions.value[reference_rows]
            if int(references.max()) >= entity_count:
                raise WireError("wire_bounds", "extension REF is outside the entity table")
    if row.shop_offers.count and \
            ((row.shop_offers.def_id != 0) != (row.shop_offers.def_known != 0)).any():
        raise WireError("wire_definition", "shop offer definition id/known disagree")
    if vocabulary is not None and row.shop_offers.count:
        for index in range(row.shop_offers.count):
            kind = int(row.shop_offers.kind[index])
            def_id = int(row.shop_offers.def_id[index])
            known = int(row.shop_offers.def_known[index])
            offer_namespace = {int(schema.OfferKind.CARD): "card",
                               int(schema.OfferKind.RELIC): "relic",
                               int(schema.OfferKind.POTION): "potion"}.get(kind)
            expected_known = 0
            if offer_namespace is not None and \
                    0 < def_id < len(vocabulary.entries(offer_namespace)):
                expected_known = 1
            if known != expected_known:
                raise WireError("wire_definition",
                                f"shop offer {index} definition disagrees with vocabulary")


def _header_digests(payload: bytes, actions_offset: int,
                    catalog_end: int) -> tuple[bytes, bytes]:
    observation_hasher = hashlib.sha256()
    observation_hasher.update(payload[:actions_offset])
    observation_hasher.update(payload[catalog_end:])
    observation = observation_hasher.digest()
    catalog = hashlib.sha256(payload[actions_offset:catalog_end]).digest()
    return observation, catalog


def _pack(row: P1v3Row) -> tuple[Header, bytes]:
    if row.header.schema_hash != SCHEMA_HASH_U64:
        raise WireError("wire_schema_hash", "row was built for another schema")
    _validate_row(row, None)
    counts = _counts_of(row)
    text_bytes = len(row.texts.blob)
    spans, payload_bytes, actions_offset, catalog_end = _layout(counts, text_bytes)
    if payload_bytes > 0xFFFFFFFF:
        raise WireError("wire_bounds", "payload exceeds u32")
    payload = bytearray(payload_bytes)
    for spec in TABLES:
        table = getattr(row, spec.name)
        if spec.text:
            offset_start = next(item[2] for item in spans if item[0] == spec.name
                                and item[1] == "offsets")
            payload[offset_start:offset_start + 4 * (table.count + 1)] = \
                np.ascontiguousarray(table.offsets, dtype=schema.U32).tobytes()
            blob_start = next(item[2] for item in spans if item[0] == spec.name
                              and item[1] == "blob")
            payload[blob_start:blob_start + text_bytes] = table.blob
            continue
        for column in spec.columns:
            span = next(item for item in spans
                        if item[0] == spec.name and item[1] == column.name)
            array = np.ascontiguousarray(getattr(table, column.name), dtype=column.dtype)
            payload[span[2]:span[2] + span[4]] = array.tobytes(order="C")
    observation, catalog = _header_digests(bytes(payload), actions_offset, catalog_end)
    header = replace(
        row.header,
        format_version=FORMAT_VERSION,
        schema_hash=SCHEMA_HASH_U64,
        numeric_format=schema.NUMERIC_FORMAT,
        observation_sha256=observation,
        catalog_sha256=catalog,
    )
    head = bytearray(HEADER_BYTES)
    HEADER_STRUCT.pack_into(head, 0, MAGIC, FORMAT_VERSION, HEADER_BYTES, len(TABLES),
                            NUMERIC_FORMAT_ID, 0, header.schema_hash, header.encoder_sha,
                            header.vocab_version, header.observation_sha256,
                            header.catalog_sha256, payload_bytes, HEADER_BYTES + payload_bytes,
                            zlib.crc32(payload) & 0xFFFFFFFF)
    for index, count in enumerate(counts):
        COUNT_STRUCT.pack_into(head, COUNT_OFFSET + 2 * index, count)
    TEXT_BYTES_STRUCT.pack_into(head, TEXT_BYTES_OFFSET, text_bytes)
    return header, bytes(head) + bytes(payload)


def seal(row: P1v3Row) -> tuple[P1v3Row, bytes]:
    """Pack a row and return it with the computed header digests plus the bytes."""
    header, raw = _pack(row)
    return row.with_header(header), raw


def pack_wire_row(row: P1v3Row) -> bytes:
    """Pack one :class:`P1v3Row` into self-delimiting wire bytes."""
    return _pack(row)[1]


def _parse_header(data: bytes) -> tuple[Header, list[int], int, int, int, int]:
    if len(data) < HEADER_BYTES:
        raise WireError("wire_truncated", f"need {HEADER_BYTES} bytes, got {len(data)}")
    (magic, version, header_bytes, table_count, numeric_format, _flags, schema_hash,
     encoder_sha, vocab_version, observation, catalog, payload_bytes, total_bytes,
     checksum) = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC:
        raise WireError("wire_magic", "not a p1v3 row")
    if version != FORMAT_VERSION:
        raise WireError("wire_version", f"unsupported format version {version}")
    if numeric_format != NUMERIC_FORMAT_ID:
        raise WireError("wire_numeric_format", f"unsupported numeric format {numeric_format}")
    if header_bytes != HEADER_BYTES:
        raise WireError("wire_header_size", f"header {header_bytes} != {HEADER_BYTES}")
    if table_count != len(TABLES):
        raise WireError("wire_table_count", f"{table_count} tables != {len(TABLES)}")
    if schema_hash != SCHEMA_HASH_U64:
        raise WireError("wire_schema_hash", "unknown p1v3 schema hash")
    if total_bytes != len(data):
        raise WireError("wire_length", f"total {total_bytes} != {len(data)}")
    if payload_bytes != len(data) - HEADER_BYTES:
        raise WireError("wire_length", "payload length mismatch")
    counts = [COUNT_STRUCT.unpack_from(data, COUNT_OFFSET + 2 * index)[0]
              for index in range(len(TABLES))]
    text_bytes = TEXT_BYTES_STRUCT.unpack_from(data, TEXT_BYTES_OFFSET)[0]
    header = Header(format_version=version, schema_hash=schema_hash,
                    vocab_version=vocab_version, encoder_sha=encoder_sha,
                    numeric_format=schema.NUMERIC_FORMAT,
                    observation_sha256=observation, catalog_sha256=catalog)
    return header, counts, text_bytes, payload_bytes, total_bytes, checksum


def unpack_wire_row(data: bytes | bytearray | memoryview, *,
                    vocabulary: Vocabulary | None = None,
                    verify_digests: bool = True) -> P1v3Row:
    """Decode and fully validate one wire row.

    Pass ``vocabulary`` to bind definition ids and the vocabulary version.  A
    mismatched :attr:`Vocabulary.version_token` fails closed; decoding without a
    vocabulary keeps raw ids (still bounds-checked against the header).
    """
    raw = bytes(data)
    header, counts, text_bytes, payload_bytes, _total, checksum = _parse_header(raw)
    if vocabulary is not None and header.vocab_version != vocabulary.version_token:
        raise WireError("wire_vocabulary", "vocabulary version token mismatch")
    spans, expected_bytes, actions_offset, catalog_end = _layout(counts, text_bytes)
    if expected_bytes != payload_bytes:
        raise WireError("wire_length",
                        f"layout needs {expected_bytes} payload bytes, header says {payload_bytes}")
    payload = raw[HEADER_BYTES:]
    if zlib.crc32(payload) & 0xFFFFFFFF != checksum:
        raise WireError("wire_crc", "payload checksum mismatch")
    if verify_digests:
        observation, catalog = _header_digests(payload, actions_offset, catalog_end)
        if observation != header.observation_sha256:
            raise WireError("wire_digest", "observation digest mismatch")
        if catalog != header.catalog_sha256:
            raise WireError("wire_digest", "catalog digest mismatch")

    values: dict[str, object] = {}
    for table_index, spec in enumerate(TABLES):
        count = counts[table_index]
        if spec.text:
            start = next(item[2] for item in spans
                         if item[0] == spec.name and item[1] == "offsets")
            offsets = np.frombuffer(payload, dtype=schema.U32, count=count + 1,
                                    offset=start).copy()
            blob_start = next(item[2] for item in spans
                              if item[0] == spec.name and item[1] == "blob")
            values[spec.name] = TextTable(offsets, payload[blob_start:blob_start + text_bytes])
            continue
        columns: dict[str, np.ndarray] = {}
        for column in spec.columns:
            span = next(item for item in spans
                        if item[0] == spec.name and item[1] == column.name)
            columns[column.name] = np.frombuffer(
                payload, dtype=column.dtype, count=count, offset=span[2]).copy()
        values[spec.name] = spec.row_type(**columns)
    row = P1v3Row(header=header, **cast(Any, values))
    _validate_row(row, vocabulary)
    return row


def pack_wire_batch(rows: list[P1v3Row]) -> bytes:
    """Pack rows into one batch frame (row bytes are individually self-delimited)."""
    if len(rows) > 0xFFFFFFFF:
        raise WireError("wire_bounds", "batch exceeds u32 row count")
    parts = [BATCH_STRUCT.pack(BATCH_MAGIC, FORMAT_VERSION, 0, len(rows))]
    for row in rows:
        parts.append(pack_wire_row(row))
    return b"".join(parts)


def unpack_wire_batch(data: bytes | bytearray | memoryview, *,
                      vocabulary: Vocabulary | None = None,
                      verify_digests: bool = True) -> list[P1v3Row]:
    raw = bytes(data)
    if len(raw) < BATCH_STRUCT.size:
        raise WireError("wire_truncated", "batch header is truncated")
    magic, version, _flags, count = BATCH_STRUCT.unpack_from(raw, 0)
    if magic != BATCH_MAGIC:
        raise WireError("wire_magic", "not a p1v3 batch")
    if version != FORMAT_VERSION:
        raise WireError("wire_version", f"unsupported batch version {version}")
    rows: list[P1v3Row] = []
    offset = BATCH_STRUCT.size
    for _ in range(count):
        if offset + HEADER_BYTES > len(raw):
            raise WireError("wire_truncated", "batch row header is truncated")
        total = HEADER_STRUCT.unpack_from(raw, offset)[12]
        if total < HEADER_BYTES or offset + total > len(raw):
            raise WireError("wire_length", "batch row length is invalid")
        rows.append(unpack_wire_row(raw[offset:offset + total], vocabulary=vocabulary,
                                    verify_digests=verify_digests))
        offset += total
    if offset != len(raw):
        raise WireError("wire_length", "trailing bytes after batch rows")
    return rows


def validate_row(row: P1v3Row, vocabulary: Vocabulary | None = None) -> None:
    """Validate a row against the contract without packing it."""
    _validate_row(row, vocabulary)


def wire_size(row: P1v3Row) -> int:
    return len(pack_wire_row(row))


__all__ = [
    "BATCH_MAGIC",
    "HEADER_BYTES",
    "NONE_ENTITY",
    "WireError",
    "pack_wire_batch",
    "pack_wire_row",
    "seal",
    "unpack_wire_batch",
    "unpack_wire_row",
    "validate_row",
    "wire_size",
]
