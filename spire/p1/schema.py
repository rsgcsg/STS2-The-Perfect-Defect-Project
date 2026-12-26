"""P1v3 public tables in wire order.

Definition ids index a vocabulary. Entity indices identify instances within
one frame. View edges describe where those instances are visible.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar, get_type_hints

import numpy as np


PROTOCOL = "stpd/p1-v3-wire-1"
FORMAT_VERSION = 1
MAGIC = b"P1V3"
NUMERIC_FORMAT = "f32"
NUMERIC_FORMAT_ID = 1

U8 = "<u1"
U16 = "<u2"
U32 = "<u4"
U64 = "<u8"
I16 = "<i2"
I32 = "<i4"
F32 = "<f4"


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

    @property
    def count(self) -> int:
        return len(self.offsets) - 1

    def text(self, ref: int) -> str:
        if not 0 <= ref < self.count:
            raise ValueError(f"text ref {ref} out of range")
        start, end = int(self.offsets[ref]), int(self.offsets[ref + 1])
        return self.blob[start:end].decode("utf-8")


@dataclass(frozen=True)
class Header:
    format_version: int
    schema_hash: int
    vocab_version: int
    encoder_sha: int
    numeric_format: str
    observation_sha256: bytes
    catalog_sha256: bytes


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


# P1v3Row declares both the order on the wire and the type of each table.
TABLES = tuple((name, cls) for name, cls in get_type_hints(P1v3Row).items()
               if cls is not Header)
for name, cls in TABLES:
    if cls is not TextTable and tuple(f.name for f in dataclasses.fields(cls)) != tuple(
        c.name for c in cls.COLUMNS
    ):
        raise AssertionError(f"{name}: fields differ from declared column layout")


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
            "name": name,
            "text": cls is TextTable,
            "columns": [{"name": column.name, "dtype": np.dtype(column.dtype).str}
                        for column in cls.COLUMNS] if cls is not TextTable else [],
        }
        for name, cls in TABLES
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

# Published producer identity shared by DirectHost and the reference encoder
# (de8f9d2cf). A reader edit cannot change which producer wrote a frame.
ENCODER_SHA = "72cdaaf6539b9d52d151d5600067f26e44961e6480c1ee26ebf338a9120cd45c"
ENCODER_SHA_U64 = int.from_bytes(bytes.fromhex(ENCODER_SHA)[:8], "little")
