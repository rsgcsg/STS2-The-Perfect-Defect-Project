"""Typed public semantics + the compact columnar wire layout for ``p1-v3``.

The contract is split into two layers *inside this module* and must stay that
way:

* **Public semantics** -- :class:`P1v3Row` and its typed tables.  They describe
  what a fair player saw and which actions were legal, with no model, batch or
  executor assumptions.
* **Wire layout** -- :class:`Column`/:class:`TableSpec` plus the constants used
  by :mod:`stpd.p1.v3.wire`.  A table is a group of equal-length typed columns;
  there are no fixed ``values[16]``, ``history`` or ``extra[16]`` slots.

GPU batch layout (buckets, padding, index widths) is deliberately absent: it is
owned by Track 2 and may consume this contract without changing it.

Definitions, instances and views are separated.  A definition id is a registry
index (see :mod:`stpd.p1.v3.vocab`); an entity is one dense public instance; a
view edge says where that instance was visible.  ``entity_idx`` is local to the
row and derived from public content, never from a transport alias.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np

PROTOCOL = "stpd/p1-v3-wire-1"
FORMAT_VERSION = 1
MAGIC = b"P1V3"
BATCH_MAGIC = b"P1B1"
NUMERIC_FORMAT = "f32"
NUMERIC_FORMAT_ID = 1
MAX_ROWS = 0xFFFF

U8 = "<u1"
U16 = "<u2"
U32 = "<u4"
U64 = "<u8"
I16 = "<i2"
I32 = "<i4"
I64 = "<i8"
F32 = "<f4"
F64 = "<f8"


class EntityKind(IntEnum):
    UNKNOWN = 0
    CARD = 1
    ENEMY = 2
    PLAYER = 3
    ORB = 4
    COMPANION = 5
    POTION = 6
    RELIC = 7
    OPTION = 8
    NODE = 9
    OFFER = 10
    OTHER = 11
    REFERENCE_ONLY = 12


class ViewRole(IntEnum):
    HAND = 1
    DRAW = 2
    DISCARD = 3
    EXHAUST = 4
    DECK = 5
    PREVIEW = 6
    SHOP = 7
    REWARD = 8
    SELECT = 9
    USABLE_POTIONS = 10
    PLAYABLE = 11

    @property
    def ordered(self) -> bool:
        """Player-visible order is semantic for these roles."""
        return self in (ViewRole.HAND, ViewRole.DISCARD, ViewRole.EXHAUST,
                        ViewRole.USABLE_POTIONS)


class OperandRole(IntEnum):
    SUBJECT = 1
    TARGET = 2
    CARD = 3
    POTION = 4
    OPTION = 5
    REWARD = 6
    OFFER = 7
    NODE = 8
    ENEMY = 9
    ORB = 10
    PLAYER = 11
    REF = 12


class TriState(IntEnum):
    """Explicit absence semantics for every optional numeric column."""

    NOT_APPLICABLE = 0  # public field explicitly says "not applicable" (null)
    MISSING = 1         # public field was not reported at all
    VALUE = 2           # public field was reported; the value may be zero


class ExtensionDType(IntEnum):
    I64 = 1
    F64 = 2
    BOOL = 3
    TEXT = 4
    NULL = 5
    EMPTY = 6
    REF = 7


class SceneFamily(IntEnum):
    OTHER = 0
    COMBAT = 1
    EVENT = 2
    SHOP = 3
    SELECT = 4
    MAP = 5
    REWARD = 6
    REST = 7
    TREASURE = 8
    BOSS = 9


class IntentKind(IntEnum):
    NONE = 0
    ATTACK = 1
    DEFEND = 2
    BUFF = 3
    DEBUFF = 4
    UNKNOWN = 5


class OfferKind(IntEnum):
    OTHER = 0
    CARD = 1
    RELIC = 2
    POTION = 3
    PURGE = 4


class MapNodeKind(IntEnum):
    OTHER = 0
    MONSTER = 1
    ELITE = 2
    BOSS = 3
    REST = 4
    SHOP = 5
    TREASURE = 6
    EVENT = 7
    UNKNOWN = 8


class SelectMode(IntEnum):
    OTHER = 0
    CARD_SELECT = 1
    DECK_TRANSFORM = 2
    PILE_SELECT = 3
    REWARD = 4
    PURGE = 5


class CardFlag(IntEnum):
    SLY = 1 << 0
    RETAIN = 1 << 1
    REPLAY = 1 << 2
    AFFLICTED = 1 << 3
    SELECTED = 1 << 4
    PLAYABLE = 1 << 5
    UNPLAYABLE = 1 << 6
    HAS_ENCHANT = 1 << 7


class TargetFlag(IntEnum):
    LEGAL_TARGET = 1 << 0
    PLAYABLE = 1 << 1


class NodeFlag(IntEnum):
    VISITED = 1 << 0
    AVAILABLE = 1 << 1


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str


class _Table:
    COLUMNS: ClassVar[tuple[Column, ...]] = ()

    @classmethod
    def empty(cls) -> _Table:
        values = {column.name: np.zeros(0, dtype=column.dtype) for column in cls.COLUMNS}
        return cls(**values)

    @property
    def count(self) -> int:
        if not self.COLUMNS:
            return 0
        return len(getattr(self, self.COLUMNS[0].name))


def _columns(*pairs: tuple[str, str]) -> tuple[Column, ...]:
    return tuple(Column(name, dtype) for name, dtype in pairs)


@dataclass(frozen=True)
class EntityTable(_Table):
    entity_kind: np.ndarray
    COLUMNS = _columns(("entity_kind", U8))


@dataclass(frozen=True)
class CardTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    upgraded: np.ndarray
    flags: np.ndarray
    cost_state: np.ndarray
    cost: np.ndarray
    damage_state: np.ndarray
    damage: np.ndarray
    block_state: np.ndarray
    block: np.ndarray
    hits_state: np.ndarray
    hits: np.ndarray
    enchant_def_id: np.ndarray
    enchant_known: np.ndarray
    enchant_amount_state: np.ndarray
    enchant_amount: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("def_id", U16), ("def_known", U8),
        ("upgraded", U8), ("flags", U16), ("cost_state", U8), ("cost", I16),
        ("damage_state", U8), ("damage", F32), ("block_state", U8), ("block", F32),
        ("hits_state", U8), ("hits", I16), ("enchant_def_id", U16),
        ("enchant_known", U8), ("enchant_amount_state", U8), ("enchant_amount", I16),
        ("name_ref", U32), ("text_ref", U32))


@dataclass(frozen=True)
class ViewTable(_Table):
    role: np.ndarray
    entity_idx: np.ndarray
    order_index: np.ndarray
    COLUMNS = _columns(("role", U8), ("entity_idx", U16), ("order_index", U16))


@dataclass(frozen=True)
class SceneTable(_Table):
    family: np.ndarray
    family_ref: np.ndarray
    native_kind_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(("family", U8), ("family_ref", U32), ("native_kind_ref", U32),
                       ("text_ref", U32))


@dataclass(frozen=True)
class CombatTable(_Table):
    entity_idx: np.ndarray
    round_state: np.ndarray
    round: np.ndarray
    turn_state: np.ndarray
    turn: np.ndarray
    energy_state: np.ndarray
    energy: np.ndarray
    stars_state: np.ndarray
    stars: np.ndarray
    hp_state: np.ndarray
    hp: np.ndarray
    max_hp_state: np.ndarray
    max_hp: np.ndarray
    block_state: np.ndarray
    block: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("round_state", U8), ("round", I16),
        ("turn_state", U8), ("turn", I16), ("energy_state", U8), ("energy", I16),
        ("stars_state", U8), ("stars", I16), ("hp_state", U8), ("hp", I16),
        ("max_hp_state", U8), ("max_hp", I16), ("block_state", U8), ("block", I16))


@dataclass(frozen=True)
class EnemyTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    hp_state: np.ndarray
    hp: np.ndarray
    max_hp_state: np.ndarray
    max_hp: np.ndarray
    block_state: np.ndarray
    block: np.ndarray
    intent_kind: np.ndarray
    intent_def_id: np.ndarray
    intent_known: np.ndarray
    incoming_state: np.ndarray
    incoming: np.ndarray
    incoming_hits_state: np.ndarray
    incoming_hits: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("def_id", U16), ("def_known", U8),
        ("hp_state", U8), ("hp", I16), ("max_hp_state", U8), ("max_hp", I16),
        ("block_state", U8), ("block", I16), ("intent_kind", U8),
        ("intent_def_id", U16), ("intent_known", U8), ("incoming_state", U8),
        ("incoming", F32), ("incoming_hits_state", U8), ("incoming_hits", I16),
        ("name_ref", U32), ("text_ref", U32))


@dataclass(frozen=True)
class StatusTable(_Table):
    owner_entity_idx: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    stacks_state: np.ndarray
    stacks: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(("owner_entity_idx", U16), ("def_id", U16), ("def_known", U8),
                       ("stacks_state", U8), ("stacks", I16), ("text_ref", U32))


@dataclass(frozen=True)
class OrbTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    passive_state: np.ndarray
    passive: np.ndarray
    evoke_state: np.ndarray
    evoke: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("def_id", U16), ("def_known", U8),
        ("passive_state", U8), ("passive", I16), ("evoke_state", U8), ("evoke", I16),
        ("text_ref", U32))


@dataclass(frozen=True)
class CompanionTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    hp_state: np.ndarray
    hp: np.ndarray
    block_state: np.ndarray
    block: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("def_id", U16), ("def_known", U8),
        ("hp_state", U8), ("hp", I16), ("block_state", U8), ("block", I16),
        ("text_ref", U32))


@dataclass(frozen=True)
class PlayerTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    character_def_id: np.ndarray
    character_known: np.ndarray
    hp_state: np.ndarray
    hp: np.ndarray
    max_hp_state: np.ndarray
    max_hp: np.ndarray
    gold_state: np.ndarray
    gold: np.ndarray
    max_potions_state: np.ndarray
    max_potions: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("character_def_id", U16),
        ("character_known", U8), ("hp_state", U8), ("hp", I16),
        ("max_hp_state", U8), ("max_hp", I16), ("gold_state", U8), ("gold", I32),
        ("max_potions_state", U8), ("max_potions", U8), ("name_ref", U32),
        ("text_ref", U32))


@dataclass(frozen=True)
class RelicTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    counter_state: np.ndarray
    counter: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("def_id", U16), ("def_known", U8),
        ("counter_state", U8), ("counter", I16), ("text_ref", U32))


@dataclass(frozen=True)
class PotionTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    slot_state: np.ndarray
    slot: np.ndarray
    charges_state: np.ndarray
    charges: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("def_id", U16), ("def_known", U8),
        ("slot_state", U8), ("slot", U8), ("charges_state", U8), ("charges", I16),
        ("text_ref", U32))


@dataclass(frozen=True)
class RunTable(_Table):
    act_state: np.ndarray
    act: np.ndarray
    floor_state: np.ndarray
    floor: np.ndarray
    ascension_state: np.ndarray
    ascension: np.ndarray
    act_def_id: np.ndarray
    act_known: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("act_state", U8), ("act", U8), ("floor_state", U8), ("floor", I16),
        ("ascension_state", U8), ("ascension", U8), ("act_def_id", U16),
        ("act_known", U8), ("name_ref", U32), ("text_ref", U32))


@dataclass(frozen=True)
class RunBossTable(_Table):
    def_id: np.ndarray
    def_known: np.ndarray
    order_index: np.ndarray
    name_ref: np.ndarray
    COLUMNS = _columns(("def_id", U16), ("def_known", U8), ("order_index", U8),
                       ("name_ref", U32))


@dataclass(frozen=True)
class ShopTable(_Table):
    purge_cost_state: np.ndarray
    purge_cost: np.ndarray
    available: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(("purge_cost_state", U8), ("purge_cost", I32),
                       ("available", U8), ("text_ref", U32))


@dataclass(frozen=True)
class ShopOfferTable(_Table):
    entity_idx: np.ndarray
    card_entity_idx: np.ndarray
    kind: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    price_state: np.ndarray
    price: np.ndarray
    stock_state: np.ndarray
    stock: np.ndarray
    purchasable: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("card_entity_idx", U16), ("kind", U8),
        ("def_id", U16), ("def_known", U8), ("price_state", U8), ("price", I32),
        ("stock_state", U8), ("stock", I16), ("purchasable", U8), ("text_ref", U32))


@dataclass(frozen=True)
class EventTable(_Table):
    event_def_id: np.ndarray
    def_known: np.ndarray
    phase: np.ndarray
    continued: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(("event_def_id", U16), ("def_known", U8), ("phase", U8),
                       ("continued", U8), ("name_ref", U32), ("text_ref", U32))


@dataclass(frozen=True)
class EventOptionTable(_Table):
    entity_idx: np.ndarray
    def_id: np.ndarray
    def_known: np.ndarray
    enabled: np.ndarray
    locked: np.ndarray
    consequence_def_id: np.ndarray
    continue_phase: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("def_id", U16), ("def_known", U8), ("enabled", U8),
        ("locked", U8), ("consequence_def_id", U16), ("continue_phase", U8),
        ("name_ref", U32), ("text_ref", U32))


@dataclass(frozen=True)
class SelectTable(_Table):
    min_state: np.ndarray
    min: np.ndarray
    max_state: np.ndarray
    max: np.ndarray
    selected_count: np.ndarray
    can_confirm: np.ndarray
    can_skip: np.ndarray
    mode: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("min_state", U8), ("min", U16), ("max_state", U8), ("max", U16),
        ("selected_count", U16), ("can_confirm", U8), ("can_skip", U8), ("mode", U8),
        ("text_ref", U32))


@dataclass(frozen=True)
class SelectCandidateTable(_Table):
    entity_idx: np.ndarray
    selected: np.ndarray
    available: np.ndarray
    order_index: np.ndarray
    COLUMNS = _columns(("entity_idx", U16), ("selected", U8), ("available", U8),
                       ("order_index", U16))


@dataclass(frozen=True)
class MapTable(_Table):
    current_entity_idx: np.ndarray
    boots_state: np.ndarray
    boots: np.ndarray
    act_state: np.ndarray
    act: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(("current_entity_idx", U16), ("boots_state", U8), ("boots", U8),
                       ("act_state", U8), ("act", U8), ("text_ref", U32))


@dataclass(frozen=True)
class MapNodeTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    kind: np.ndarray
    x_state: np.ndarray
    x: np.ndarray
    y_state: np.ndarray
    y: np.ndarray
    floor_state: np.ndarray
    floor: np.ndarray
    visited: np.ndarray
    available: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("entity_idx", U16), ("public_key", U64), ("kind", U8),
        ("x_state", U8), ("x", I16), ("y_state", U8), ("y", I16),
        ("floor_state", U8), ("floor", I16), ("visited", U8), ("available", U8),
        ("text_ref", U32))


@dataclass(frozen=True)
class MapEdgeTable(_Table):
    from_entity_idx: np.ndarray
    to_entity_idx: np.ndarray
    kind: np.ndarray
    COLUMNS = _columns(("from_entity_idx", U16), ("to_entity_idx", U16), ("kind", U8))


@dataclass(frozen=True)
class TargetTable(_Table):
    owner_entity_idx: np.ndarray
    target_entity_idx: np.ndarray
    flags: np.ndarray
    COLUMNS = _columns(("owner_entity_idx", U16), ("target_entity_idx", U16),
                       ("flags", U16))


@dataclass(frozen=True)
class ActionTable(_Table):
    kind_id: np.ndarray
    kind_known: np.ndarray
    mapped: np.ndarray
    label_ref: np.ndarray
    kind_ref: np.ndarray
    operand_count: np.ndarray
    preview_count: np.ndarray
    extra_ref: np.ndarray
    COLUMNS = _columns(
        ("kind_id", U16), ("kind_known", U8), ("mapped", U8), ("label_ref", U32),
        ("kind_ref", U32), ("operand_count", U16), ("preview_count", U16),
        ("extra_ref", U32))


@dataclass(frozen=True)
class OperandTable(_Table):
    role: np.ndarray
    entity_idx: np.ndarray
    COLUMNS = _columns(("role", U8), ("entity_idx", U16))


@dataclass(frozen=True)
class PreviewTable(_Table):
    action_idx: np.ndarray
    target_entity_idx: np.ndarray
    damage_state: np.ndarray
    damage: np.ndarray
    block_state: np.ndarray
    block: np.ndarray
    flags: np.ndarray
    COLUMNS = _columns(
        ("action_idx", U16), ("target_entity_idx", U16), ("damage_state", U8),
        ("damage", F32), ("block_state", U8), ("block", F32), ("flags", U16))


@dataclass(frozen=True)
class ExtensionTable(_Table):
    field_id: np.ndarray
    field_ref: np.ndarray
    owner_entity_idx: np.ndarray
    dtype: np.ndarray
    value: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(
        ("field_id", U16), ("field_ref", U32), ("owner_entity_idx", U16),
        ("dtype", U8), ("value", U64), ("text_ref", U32))


@dataclass(frozen=True)
class ObjectTable(_Table):
    entity_idx: np.ndarray
    public_key: np.ndarray
    name_ref: np.ndarray
    text_ref: np.ndarray
    COLUMNS = _columns(("entity_idx", U16), ("public_key", U64), ("name_ref", U32),
                       ("text_ref", U32))


@dataclass(frozen=True)
class TextTable:
    """Interned variable-length text: offsets[count + 1] over a UTF-8 blob."""

    offsets: np.ndarray
    blob: bytes

    @classmethod
    def empty(cls) -> TextTable:
        # Index 0 is always the empty string; offsets[0] == offsets[1] == 0.
        return cls(np.zeros(2, dtype=U32), b"")

    @property
    def count(self) -> int:
        return len(self.offsets) - 1

    def text(self, ref: int) -> str:
        if not 0 <= ref < self.count:
            raise ValueError(f"text ref {ref} out of range")
        start, end = int(self.offsets[ref]), int(self.offsets[ref + 1])
        return self.blob[start:end].decode("utf-8")


@dataclass(frozen=True)
class TableSpec:
    name: str
    row_type: Any
    columns: tuple[Column, ...]
    text: bool = False


TABLES: tuple[TableSpec, ...] = (
    TableSpec("entities", EntityTable, EntityTable.COLUMNS),
    TableSpec("cards", CardTable, CardTable.COLUMNS),
    TableSpec("views", ViewTable, ViewTable.COLUMNS),
    TableSpec("scene", SceneTable, SceneTable.COLUMNS),
    TableSpec("combat", CombatTable, CombatTable.COLUMNS),
    TableSpec("enemies", EnemyTable, EnemyTable.COLUMNS),
    TableSpec("statuses", StatusTable, StatusTable.COLUMNS),
    TableSpec("orbs", OrbTable, OrbTable.COLUMNS),
    TableSpec("companions", CompanionTable, CompanionTable.COLUMNS),
    TableSpec("player", PlayerTable, PlayerTable.COLUMNS),
    TableSpec("relics", RelicTable, RelicTable.COLUMNS),
    TableSpec("potions", PotionTable, PotionTable.COLUMNS),
    TableSpec("run", RunTable, RunTable.COLUMNS),
    TableSpec("run_bosses", RunBossTable, RunBossTable.COLUMNS),
    TableSpec("shop", ShopTable, ShopTable.COLUMNS),
    TableSpec("shop_offers", ShopOfferTable, ShopOfferTable.COLUMNS),
    TableSpec("event", EventTable, EventTable.COLUMNS),
    TableSpec("event_options", EventOptionTable, EventOptionTable.COLUMNS),
    TableSpec("select", SelectTable, SelectTable.COLUMNS),
    TableSpec("select_candidates", SelectCandidateTable, SelectCandidateTable.COLUMNS),
    TableSpec("map", MapTable, MapTable.COLUMNS),
    TableSpec("map_nodes", MapNodeTable, MapNodeTable.COLUMNS),
    TableSpec("map_edges", MapEdgeTable, MapEdgeTable.COLUMNS),
    TableSpec("targets", TargetTable, TargetTable.COLUMNS),
    TableSpec("actions", ActionTable, ActionTable.COLUMNS),
    TableSpec("operands", OperandTable, OperandTable.COLUMNS),
    TableSpec("previews", PreviewTable, PreviewTable.COLUMNS),
    TableSpec("extensions", ExtensionTable, ExtensionTable.COLUMNS),
    TableSpec("objects", ObjectTable, ObjectTable.COLUMNS),
    TableSpec("texts", TextTable, (), text=True),
)

TABLE_BY_NAME = {spec.name: spec for spec in TABLES}
TABLE_NAMES = tuple(spec.name for spec in TABLES)
_ACTIONS_INDEX = TABLE_NAMES.index("actions")


TEXT_REF_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cards", "name_ref"), ("cards", "text_ref"), ("scene", "family_ref"),
    ("scene", "native_kind_ref"), ("scene", "text_ref"), ("enemies", "name_ref"),
    ("enemies", "text_ref"), ("statuses", "text_ref"), ("orbs", "text_ref"),
    ("companions", "text_ref"), ("player", "name_ref"), ("player", "text_ref"),
    ("relics", "text_ref"), ("potions", "text_ref"), ("run", "name_ref"),
    ("run", "text_ref"), ("run_bosses", "name_ref"), ("shop", "text_ref"),
    ("shop_offers", "text_ref"), ("event", "name_ref"), ("event", "text_ref"),
    ("event_options", "name_ref"), ("event_options", "text_ref"),
    ("select", "text_ref"), ("map", "text_ref"), ("map_nodes", "text_ref"),
    ("actions", "label_ref"), ("actions", "kind_ref"), ("actions", "extra_ref"),
    ("extensions", "field_ref"), ("extensions", "text_ref"),
    ("objects", "name_ref"), ("objects", "text_ref"),
)

def _validate_tables() -> None:
    for spec in TABLES:
        if spec.text:
            if spec.columns:
                raise AssertionError("text table has no fixed columns")
            continue
        fields = tuple(item.name for item in dataclasses.fields(spec.row_type))
        columns = tuple(column.name for column in spec.columns)
        if fields != columns:
            raise AssertionError(f"{spec.name}: dataclass fields {fields} != columns {columns}")
        if spec.columns != spec.row_type.COLUMNS:
            raise AssertionError(f"{spec.name}: table columns are not the declared schema")
    if len(set(TABLE_NAMES)) != len(TABLE_NAMES):
        raise AssertionError("duplicate table name")


_validate_tables()


# -- identity -------------------------------------------------------------

def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def _enum(name: str, value: type[IntEnum]) -> dict[str, dict[str, int]]:
    return {name: {member.name: int(member) for member in value}}


_SCHEMA_BODY: dict[str, Any] = {
    "protocol": PROTOCOL,
    "format_version": FORMAT_VERSION,
    "numeric_format": NUMERIC_FORMAT,
    "numeric_format_id": NUMERIC_FORMAT_ID,
    "tables": [
        {
            "name": spec.name,
            "text": spec.text,
            "columns": [{"name": column.name, "dtype": np.dtype(column.dtype).str}
                        for column in spec.columns],
        }
        for spec in TABLES
    ],
    "enums": {
        "entity_kind": _enum("entity_kind", EntityKind),
        "view_role": _enum("view_role", ViewRole),
        "operand_role": _enum("operand_role", OperandRole),
        "tri_state": _enum("tri_state", TriState),
        "extension_dtype": _enum("extension_dtype", ExtensionDType),
        "scene_family": _enum("scene_family", SceneFamily),
        "intent_kind": _enum("intent_kind", IntentKind),
        "offer_kind": _enum("offer_kind", OfferKind),
        "map_node_kind": _enum("map_node_kind", MapNodeKind),
        "select_mode": _enum("select_mode", SelectMode),
        "card_flag": _enum("card_flag", CardFlag),
        "target_flag": _enum("target_flag", TargetFlag),
        "node_flag": _enum("node_flag", NodeFlag),
    },
    "ordering": {
        "unordered_views": [ViewRole.DECK.name, ViewRole.DRAW.name, ViewRole.PREVIEW.name,
                            ViewRole.REWARD.name, ViewRole.SELECT.name,
                            ViewRole.SHOP.name],
        "ordered_views": [role.name for role in ViewRole if role.ordered],
    },
}

SCHEMA_HASH = hashlib.sha256(_canonical(_SCHEMA_BODY)).hexdigest()
SCHEMA_HASH_U64 = int.from_bytes(bytes.fromhex(SCHEMA_HASH)[:8], "little") or 1
ENCODER_SOURCES = ("__init__.py", "schema.py", "vocab.py", "wire.py", "encode.py", "audit.py")


def encoder_digest() -> str:
    """Hash the v3 codec sources; the wire header keeps a 64-bit prefix."""
    root = Path(__file__).parent
    body = {"protocol": PROTOCOL, "format_version": FORMAT_VERSION}
    for name in ENCODER_SOURCES:
        path = root / name
        body[name] = (hashlib.sha256(path.read_bytes()).hexdigest()
                      if path.is_file() else "missing")
    return hashlib.sha256(_canonical(body)).hexdigest()


ENCODER_SHA = encoder_digest()
ENCODER_SHA_U64 = int.from_bytes(bytes.fromhex(ENCODER_SHA)[:8], "little") or 1


@dataclass(frozen=True)
class Header:
    """Per-row wire header.

    ``schema_hash``/``encoder_sha`` are 64-bit prefixes of the full SHA-256
    identities; the full identities are :data:`SCHEMA_HASH`/:data:`ENCODER_SHA`.
    A 2**-64 collision is not a practical risk for fail-closed schema dispatch,
    and keeping the header small matters at 30k+ rows/s.  Observation/catalog
    digests are full 32-byte hashes.
    """

    protocol_version: str = PROTOCOL
    format_version: int = FORMAT_VERSION
    schema_hash: int = SCHEMA_HASH_U64
    vocab_version: int = 0
    encoder_sha: int = ENCODER_SHA_U64
    numeric_format: str = NUMERIC_FORMAT
    observation_sha256: bytes = b""
    catalog_sha256: bytes = b""

    def with_digests(self, observation: bytes, catalog: bytes) -> Header:
        if len(observation) != 32 or len(catalog) != 32:
            raise ValueError("observation/catalog digests must be 32 bytes")
        return dataclasses.replace(self, observation_sha256=observation,
                                   catalog_sha256=catalog)

    @property
    def schema_sha256(self) -> str:
        return SCHEMA_HASH

    @property
    def encoder_sha256(self) -> str:
        return ENCODER_SHA


@dataclass(frozen=True)
class P1v3Row:
    header: Header
    entities: EntityTable
    cards: CardTable
    views: ViewTable
    scene: SceneTable
    combat: CombatTable
    enemies: EnemyTable
    statuses: StatusTable
    orbs: OrbTable
    companions: CompanionTable
    player: PlayerTable
    relics: RelicTable
    potions: PotionTable
    run: RunTable
    run_bosses: RunBossTable
    shop: ShopTable
    shop_offers: ShopOfferTable
    event: EventTable
    event_options: EventOptionTable
    select: SelectTable
    select_candidates: SelectCandidateTable
    map: MapTable
    map_nodes: MapNodeTable
    map_edges: MapEdgeTable
    targets: TargetTable
    actions: ActionTable
    operands: OperandTable
    previews: PreviewTable
    extensions: ExtensionTable
    objects: ObjectTable
    texts: TextTable

    @classmethod
    def empty(cls, header: Header | None = None) -> P1v3Row:
        values = {spec.name: spec.row_type.empty() for spec in TABLES if not spec.text}
        return cls(header=header or Header(), texts=TextTable.empty(), **values)

    def with_header(self, header: Header) -> P1v3Row:
        return dataclasses.replace(self, header=header)


def table_of(row: P1v3Row, name: str) -> _Table:
    try:
        return cast(_Table, getattr(row, name))
    except AttributeError as error:
        raise ValueError(f"unknown p1v3 table {name!r}") from error


__all__ = [
    "BATCH_MAGIC",
    "ENCODER_SHA",
    "ENCODER_SHA_U64",
    "FORMAT_VERSION",
    "MAGIC",
    "MAX_ROWS",
    "NUMERIC_FORMAT",
    "NUMERIC_FORMAT_ID",
    "PROTOCOL",
    "SCHEMA_HASH",
    "SCHEMA_HASH_U64",
    "TABLES",
    "TABLE_BY_NAME",
    "TABLE_NAMES",
    "TEXT_REF_COLUMNS",
    "ActionTable",
    "CardFlag",
    "CardTable",
    "Column",
    "CombatTable",
    "CompanionTable",
    "EntityKind",
    "EntityTable",
    "EventOptionTable",
    "EventTable",
    "ExtensionDType",
    "ExtensionTable",
    "Header",
    "IntentKind",
    "MapEdgeTable",
    "MapNodeKind",
    "MapNodeTable",
    "MapTable",
    "ObjectTable",
    "OfferKind",
    "OperandRole",
    "OperandTable",
    "OrbTable",
    "P1v3Row",
    "PlayerTable",
    "PotionTable",
    "PreviewTable",
    "RelicTable",
    "RunBossTable",
    "RunTable",
    "SceneFamily",
    "SceneTable",
    "SelectCandidateTable",
    "SelectMode",
    "SelectTable",
    "ShopOfferTable",
    "ShopTable",
    "StatusTable",
    "TableSpec",
    "TargetFlag",
    "TargetTable",
    "TextTable",
    "TriState",
    "ViewRole",
    "ViewTable",
    "table_of",
]
