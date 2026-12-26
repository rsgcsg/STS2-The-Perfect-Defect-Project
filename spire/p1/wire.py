"""Read one released P1v3 frame, binding its payload to a vocabulary.

Both digests cover aligned bytes. The catalog starts at actions and stops
before extensions. The observation covers both remaining ranges, including
the UTF-8 text table. The frame contains no execution aliases.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from enum import IntEnum
from typing import Any

import numpy as np

from . import schema
from .schema import (
    FORMAT_VERSION,
    MAGIC,
    NUMERIC_FORMAT_ID,
    SCHEMA_HASH_U64,
    TABLES,
    Header,
    P1v3Row,
    TextTable,
)
from .vocab import Vocabulary

NONE_ENTITY = 0xFFFF

HEADER_STRUCT = struct.Struct("<4sHHHBBQQQ32s32sIII")
COUNT_STRUCT = struct.Struct("<H")
TEXT_BYTES_STRUCT = struct.Struct("<I")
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


def _enum_values(enum_type: type[IntEnum]) -> np.ndarray:
    return np.array([int(member) for member in enum_type], dtype=np.int64)


def _require_enum(name: str, values: np.ndarray, enum_type: type[IntEnum]) -> None:
    if values.size == 0:
        return
    if not np.isin(values, _enum_values(enum_type)).all():
        raise WireError("wire_enum", f"{name} has a value outside {enum_type.__name__}")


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


def _require_rank(name: str, roles: np.ndarray, order: np.ndarray) -> None:
    if roles.size == 0:
        return
    for role in np.unique(roles):
        selected = order[roles == role]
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


def _validate_row(row: P1v3Row, vocabulary: Vocabulary) -> None:
    entity_count = row.entities.count
    text_count = row.texts.count
    if text_count < 1:
        raise WireError("wire_text", "text table must contain the empty string at index 0")
    if row.texts.offsets[0] != 0 or row.texts.offsets[1] != 0 or int(row.texts.offsets[-1]) != len(row.texts.blob):
        raise WireError("wire_text", "text offsets do not span the blob")
    if (np.diff(row.texts.offsets.astype(np.int64)) < 0).any():
        raise WireError("wire_text", "text offsets are not monotonic")
    for index in range(text_count):
        start, end = int(row.texts.offsets[index]), int(row.texts.offsets[index + 1])
        try:
            row.texts.blob[start:end].decode("utf-8")
        except UnicodeDecodeError as error:
            raise WireError("wire_text", f"text {index} is not UTF-8") from error

    _validate_columns(row)
    _require_enum("entities.entity_kind", row.entities.entity_kind, schema.EntityKind)
    _require_enum("views.role", row.views.role, schema.ViewRole)
    _require_enum("operands.role", row.operands.role, schema.OperandRole)
    _require_enum("scene.family", row.scene.family, schema.SceneFamily)
    _require_enum("enemies.intent_kind", row.enemies.intent_kind, schema.IntentKind)
    _require_enum("shop_offers.kind", row.shop_offers.kind, schema.OfferKind)
    _require_enum("map_nodes.kind", row.map_nodes.kind, schema.MapNodeKind)
    _require_enum("select.mode", row.select.mode, schema.SelectMode)
    _require_enum("extensions.dtype", row.extensions.dtype, schema.ExtensionDType)

    if int(row.actions.operand_count.sum()) != row.operands.count:
        raise WireError("wire_bounds", "action operand counts do not sum to operands")
    if int(row.actions.preview_count.sum()) != row.previews.count:
        raise WireError("wire_bounds", "action preview counts do not sum to previews")
    if row.previews.count:
        expected = np.repeat(np.arange(row.actions.count, dtype=np.uint16),
                             row.actions.preview_count.astype(np.int64))
        if not np.array_equal(row.previews.action_idx, expected):
            raise WireError("wire_bounds", "previews are not grouped by action")
    _require_rank("views", row.views.role, row.views.order_index)
    _require_rank("select_candidates", np.zeros(row.select_candidates.count, dtype=np.uint8),
                  row.select_candidates.order_index)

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
        if ids.size and int(ids.max()) >= len(vocabulary.identifiers[namespace]):
            raise WireError("wire_definition", f"{table}.{id_column} references unknown {namespace} id")

    ext = row.extensions
    if ext.count:
        if int(ext.owner_entity_idx.max()) > entity_count:  # 0 = global, otherwise index + 1
            raise WireError("wire_bounds", "extension owner is outside the row")
        if ((ext.field_id == 0) == (ext.field_ref == 0)).any():
            raise WireError("wire_extension", "extension needs exactly one field id/ref")
        if int(ext.field_id.max()) >= len(vocabulary.identifiers["field"]):
            raise WireError("wire_definition", "extension references unknown field")
        references = ext.value[ext.dtype == schema.ExtensionDType.REF]
        if references.size and int(references.max()) >= entity_count:
            raise WireError("wire_bounds", "extension REF is outside the entity table")

    offers = row.shop_offers
    namespaces = {schema.OfferKind.CARD: "card", schema.OfferKind.RELIC: "relic",
                  schema.OfferKind.POTION: "potion"}
    for i in range(offers.count):
        namespace = namespaces.get(int(offers.kind[i]))
        definition = int(offers.def_id[i])
        if offers.def_known[i] != bool(definition) or (
            definition and (namespace is None or not vocabulary.identifier(namespace, definition))
        ):
            raise WireError("wire_definition", f"shop offer {i} definition disagrees with vocabulary")


def _validate_columns(row: P1v3Row) -> None:
    """Check column families defined by the pinned schema, including unused tables."""
    for name, cls in TABLES:
        table = getattr(row, name)
        if cls is TextTable or not table.count:
            continue
        if name in {"scene", "combat", "run", "shop", "event", "select", "map"} and table.count > 1:
            raise WireError("wire_bounds", f"{name} is a single-row surface")
        for column in cls.COLUMNS:
            field = f"{name}.{column.name}"
            values = getattr(table, column.name)
            if values.dtype.kind == "f" and not np.isfinite(values).all():
                raise WireError("wire_number", f"{field} has non-finite value")
            if field.endswith("_state") and int(values.max()) > schema.TriState.VALUE:
                raise WireError("wire_enum", f"{field} has an invalid tri-state")
            if field.endswith("_ref") and int(values.max()) >= row.texts.count:
                raise WireError("wire_bounds", f"{field} references text beyond the row")
            if field.endswith("entity_idx") and name != "extensions":
                optional = field in {"map.current_entity_idx", "previews.target_entity_idx",
                                     "shop_offers.card_entity_idx"}
                _require_entity_ref(field, values, row.entities.count, none=optional)


def _header_digests(payload: bytes, actions_offset: int,
                    catalog_end: int) -> tuple[bytes, bytes]:
    observation_hasher = hashlib.sha256()
    observation_hasher.update(payload[:actions_offset])
    observation_hasher.update(payload[catalog_end:])
    observation = observation_hasher.digest()
    catalog = hashlib.sha256(payload[actions_offset:catalog_end]).digest()
    return observation, catalog


def _parse_header(data: bytes) -> tuple[Header, list[int], int, int]:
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
    if encoder_sha != schema.ENCODER_SHA_U64:
        raise WireError("wire_encoder", "P1v3 encoder mismatch")
    counts = [COUNT_STRUCT.unpack_from(data, COUNT_OFFSET + 2 * index)[0]
              for index in range(len(TABLES))]
    text_bytes = TEXT_BYTES_STRUCT.unpack_from(data, TEXT_BYTES_OFFSET)[0]
    header = Header(format_version=version, schema_hash=schema_hash,
                    vocab_version=vocab_version, encoder_sha=encoder_sha,
                    numeric_format=schema.NUMERIC_FORMAT,
                    observation_sha256=observation, catalog_sha256=catalog)
    return header, counts, text_bytes, checksum


def unpack_wire_row(data: bytes, *, vocabulary: Vocabulary) -> P1v3Row:
    """Read immutable column views. Reject unbound, corrupt or malformed input."""
    raw = bytes(data)
    header, counts, text_bytes, checksum = _parse_header(raw)
    if header.vocab_version != vocabulary.version_token:
        raise WireError("wire_vocabulary", "vocabulary version token mismatch")
    payload = raw[HEADER_BYTES:]
    if zlib.crc32(payload) != checksum:
        raise WireError("wire_crc", "payload checksum mismatch")

    offset = 0

    def read(dtype: str, count: int) -> np.ndarray:
        nonlocal offset
        size = np.dtype(dtype).itemsize
        start = _align(offset, min(size, 8))
        offset = start + size * count
        if offset > len(payload):
            raise WireError("wire_length", "column exceeds payload")
        return np.frombuffer(payload, dtype=dtype, count=count, offset=start)

    values: dict[str, Any] = {}
    for (name, cls), count in zip(TABLES, counts, strict=True):
        # The first column alignment belongs to the preceding digest range,
        # including when the table has zero rows.
        if name == "actions":
            actions_offset = _align(offset, 2)
        if name == "extensions":
            catalog_end = _align(offset, 2)
        if cls is TextTable:
            offsets = read(schema.U32, count + 1)
            values[name] = TextTable(offsets, payload[offset:])
            offset += text_bytes
        else:
            values[name] = cls(**{c.name: read(c.dtype, count) for c in cls.COLUMNS})
    if offset != len(payload):
        raise WireError("wire_length", "layout does not match payload")
    observation, catalog = _header_digests(payload, actions_offset, catalog_end)
    if observation != header.observation_sha256:
        raise WireError("wire_digest", "observation digest mismatch")
    if catalog != header.catalog_sha256:
        raise WireError("wire_digest", "catalog digest mismatch")
    row = P1v3Row(header=header, **values)
    _validate_row(row, vocabulary)
    return row
