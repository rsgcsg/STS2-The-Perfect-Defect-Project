"""Public P1v3 to RL6 feature projection.

The numerical slots and extension mappings are the reference Python decoder
at e8d2853ad. Only one validated row enters here. No page reader or native
bridge is involved.
"""
from __future__ import annotations

import hashlib
import math
import re
import struct
from typing import Any

import numpy as np
import torch

from spire.p1 import Vocabulary, schema, wire
from spire.p1.schema import EntityKind, P1v3Row, TriState, ViewRole

from .actor import (
    POSITION_LIMIT,
    TEXT_LIMIT,
    NUM_MISSING,
    NUM_NA,
    NUM_PRESENT,
    ActorConfig,
    DenseBatch,
)

TEXT_SEPARATOR_ID = 257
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
GLOBAL_TURN_COUNTER_FEATURES = (
    "cards_played_this_turn", "attacks_played_this_turn",
    "skills_played_this_turn", "powers_played_this_turn",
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
    """Fail-closed dense feature violation."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def _byte_tokens(text: str) -> np.ndarray:
    """Byte-level tokens; ``0`` stays reserved for padding."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64) + 1


def _tri_state(table: Any, state_column: str) -> np.ndarray:
    return np.asarray(getattr(table, state_column), dtype=np.int8)


# The P1 reader bounds-checks wire states (N/A, missing, value).
_MODEL_MASK = np.array([NUM_NA, NUM_MISSING, NUM_PRESENT], dtype=np.int8)


def _assign_tri(values: np.ndarray, masks: np.ndarray,
                entity_index: np.ndarray, feature: int, state: np.ndarray,
                number: np.ndarray) -> None:
    """Copy a wire tri-state column into one dense numeric slot."""
    if entity_index.size == 0:
        return
    present = state == int(TriState.VALUE)
    masks[entity_index, feature] = _MODEL_MASK[state]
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


def _preview_stats(columns: _RowColumns, action: np.ndarray, target: np.ndarray,
                   states: np.ndarray, values: np.ndarray, *, total: int,
                   maximum: int, minimum: int, entity_total: int,
                   sumsq: int | None = None) -> None:
    """Missing poisons action totals, but partial distributions keep known values.

    An all-N/A preview list has a present zero total. Distribution and target
    sums remain N/A unless at least one value or missing leaf is reported.
    """
    numbers = columns.action_numbers
    masks = columns.action_number_mask
    count = len(numbers)
    known = states == TriState.VALUE
    missing = states == TriState.MISSING
    groups = action[known]
    weights = values[known].astype(np.float64)
    has_missing = np.bincount(action[missing], minlength=count) > 0
    present = np.bincount(groups, minlength=count) > 0
    complete = (np.bincount(action, minlength=count) > 0) & ~has_missing
    masks[has_missing, total] = NUM_MISSING
    masks[complete, total] = NUM_PRESENT
    numbers[complete, total] = np.bincount(groups, weights, minlength=count)[complete]

    partial = np.where(present, NUM_PRESENT, np.where(has_missing, NUM_MISSING, NUM_NA))
    for feature, initial, reduce in ((maximum, -np.inf, np.maximum),
                                     (minimum, np.inf, np.minimum)):
        masks[:, feature] = partial
        extreme = np.full(count, initial, dtype=np.float32)
        reduce.at(extreme, groups, values[known])
        extreme[~np.isfinite(extreme)] = 0.0
        numbers[:, feature] = extreme
    if sumsq is not None:
        masks[:, sumsq] = partial
        numbers[:, sumsq] = np.bincount(groups, weights ** 2, minlength=count)

    targeted = target != wire.NONE_ENTITY
    usable = targeted & known
    present = np.bincount(target[usable], minlength=columns.entities) > 0
    missing_targets = np.bincount(target[targeted & missing], minlength=columns.entities) > 0
    columns.number_mask[missing_targets, entity_total] = NUM_MISSING
    columns.number_mask[present, entity_total] = NUM_PRESENT
    columns.numbers[:, entity_total] = np.bincount(
        target[usable], values[usable], minlength=columns.entities)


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


_Extensions = list[tuple[str, int, int, int, str | None]]


def _extension_entries(row: P1v3Row, vocabulary: Vocabulary) -> _Extensions:
    """Public extension rows as ``(path, owner, dtype, value, text)``."""
    extensions = row.extensions
    entries: _Extensions = []
    for index in range(extensions.count):
        field_id = int(extensions.field_id[index])
        if field_id:
            path = vocabulary.identifier("field", field_id)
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


def _confirmed_bosses(entries: _Extensions) -> int:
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
                         entries: _Extensions) -> None:
    """Project public extension facts (counters/free travel/turn) into globals."""
    seen: dict[str, float] = {}
    for path, _owner, dtype, value, text in entries:
        name = _CONTEXT_FACT_FEATURES.get(path)
        if name is None:
            continue
        number = _extension_number(dtype, value, text)
        if number is None:
            continue
        if name == "turn_number":
            # First reported turn wins here. The combat table overrides it.
            if columns.global_mask[GLOBAL_TURN_INDEX] == NUM_NA:
                columns.global_mask[GLOBAL_TURN_INDEX] = NUM_PRESENT
                columns.global_numbers[GLOBAL_TURN_INDEX] = number
        elif seen.setdefault(name, number) != number:
            raise BridgeError("bridge_context_fact_conflict",
                              f"{path} repeats conflicting values")
    for name, number in seen.items():
        feature = GLOBAL_NUMERIC_FEATURES.index(name)
        columns.global_mask[feature] = NUM_PRESENT
        columns.global_numbers[feature] = number


def _apply_intent_history(columns: _RowColumns,
                          entries: _Extensions) -> None:
    """Project public intent-history summary/slot extension facts per enemy."""
    raw: dict[int, list[str]] = {}
    for path, owner, dtype, value, text in entries:
        if not owner:
            continue
        index = owner - 1
        lowered = path.casefold()
        if "intent_history" not in lowered:
            continue
        if lowered.endswith("intent_history.length"):
            feature = ENTITY_INTENT_HISTORY_LENGTH_INDEX
        elif lowered.endswith("intent_history.attack_count"):
            feature = ENTITY_INTENT_HISTORY_ATTACKS_INDEX
        elif match := _EXTENSION_SLOT.search(lowered):
            slot = int(match[1])
            if slot >= 4:
                continue
            feature = (ENTITY_INTENT_HISTORY_SLOT_KIND_INDEX if match[2] == "kind"
                       else ENTITY_INTENT_HISTORY_SLOT_SIGNATURE_INDEX) + slot
        elif lowered.endswith("intent_history[].type"):
            raw.setdefault(index, []).append((text or "").casefold())
            continue
        else:
            continue
        columns.number_mask[index, feature] = NUM_PRESENT
        columns.numbers[index, feature] = _extension_number(dtype, value, None) or 0.0
    # Raw histories lack a reliable ordering. Only their counts are usable.
    for index, kinds in raw.items():
        if columns.number_mask[index, ENTITY_INTENT_HISTORY_LENGTH_INDEX] == NUM_NA:
            for feature, value in ((ENTITY_INTENT_HISTORY_LENGTH_INDEX, len(kinds)),
                                   (ENTITY_INTENT_HISTORY_ATTACKS_INDEX, kinds.count("attack"))):
                columns.number_mask[index, feature] = NUM_PRESENT
                columns.numbers[index, feature] = value


def _fnv1a_32_vocab_id(text: str, vocab_size: int) -> int:
    """Deterministic cross-language (Python/C99) FNV-1a 32-bit id in 1..vocab_size-1."""
    if vocab_size <= 1:
        return 0
    h = 2166136261
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return int(h % (vocab_size - 1)) + 1


# Slots are shared across entity kinds in the published weights.
_EXTENSION_SLOTS = {
    "$.card.affliction_amount": 10, "$.card.group_slot": 14, "$.option.group_slot": 14,
    "$.reward.gold_amount": 9, "$.option.gold_delta": 9,
    "$.rest.heal_amount": 0, "$.option.hp_delta": 0,
    "$.rest.net_heal_amount": 1, "$.option.max_hp_delta": 1,
    "$.option.quantity": 10, "$.option.secondary_quantity": 13,
    "$.option.x": 28, "$.option.y": 29,
}


def _apply_structured_extensions(
        columns: _RowColumns, row: P1v3Row,
        entries: _Extensions,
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
        elif path in _EXTENSION_SLOTS:
            num = _extension_number(dtype, value, text)
            if num is not None:
                slot = _EXTENSION_SLOTS[path]
                columns.number_mask[idx, slot] = NUM_PRESENT
                columns.numbers[idx, slot] = num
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
        self.texts: list[np.ndarray] = []
        self.text_owners: list[int] = []


def _extract_row(row: P1v3Row, config: ActorConfig, *, vocabulary: Vocabulary) -> _RowColumns:
    """Project one typed row into dense columns (no batch padding yet)."""
    count = row.entities.count
    total_count = count + row.statuses.count + row.run_bosses.count + row.event.count
    if not total_count:
        raise BridgeError("rl6_batch_scene_row_without_tokens")
    columns = _RowColumns(total_count)
    extensions = _extension_entries(row, vocabulary)
    _apply_context_facts(columns, extensions)
    _apply_intent_history(columns, extensions)
    owner_slots = _base_entities(row, config, columns)
    _copy_card_features(row.shop_offers, columns, extended=False)
    _shop_and_select(row, columns)
    _map(row, columns)
    _combat(row, columns)
    event_start = _synthetic_entities(row, config, columns, owner_slots)
    _progress(row, config, columns, extensions)

    # Select purpose overrides mode. X-cost and affliction become available
    # after the base card stats and may also affect the linked shop offer.
    _apply_structured_extensions(columns, row, extensions, config.vocab_size, event_start)
    _copy_card_features(row.shop_offers, columns, extended=True)
    if columns.flags.max() >= (1 << config.num_flag_bits):
        raise BridgeError("bridge_flags", "entity flags exceed num_flag_bits")

    _positions(row, config, columns)
    _unknown_text(row, columns)
    _extract_actions(row, config, columns)
    return columns


def _base_entities(row: P1v3Row, config: ActorConfig, columns: _RowColumns) -> np.ndarray:
    count = row.entities.count
    kind = row.entities.entity_kind
    if kind.size and kind.max() >= config.num_kinds:
        raise BridgeError("bridge_kind", "entity kind exceeds num_kinds")
    columns.kind[:count] = kind

    # Definitions, unknown flags and the per-kind bitfields.
    for table_name, index_column, definition_column, known_column in _DEFINITION_SOURCES.values():
        table = getattr(row, table_name)
        index = np.asarray(getattr(table, index_column), dtype=np.int64)
        if index.size == 0:
            continue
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
    for creature in (EntityKind.ENEMY, EntityKind.COMPANION):
        indices = np.flatnonzero(kind == creature)
        slots = np.minimum(np.arange(1, len(indices) + 1), 15)
        owner_slots[indices] = slots
        columns.flags[indices] |= slots << 12
    shop_offers = row.shop_offers
    if shop_offers.count:
        index = np.asarray(shop_offers.entity_idx, dtype=np.int64)
        offer_flags = (
            (np.asarray(shop_offers.kind, dtype=np.int64) & 0x7)
            | ((np.asarray(shop_offers.purchasable, dtype=np.int64) != 0).astype(np.int64) << 4)
            | ((np.asarray(shop_offers.def_known, dtype=np.int64) != 0).astype(np.int64) << 5)
        )
        columns.flags[index] = offer_flags
    event_options = row.event_options
    if event_options.count:
        index = np.asarray(event_options.entity_idx, dtype=np.int64)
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
            raise BridgeError("bridge_definition",
                              "event_options.consequence_def_id exceeds vocab_size")
        has_cons = cons_def > 0
        if np.any(has_cons):
            columns.aux_def[index[has_cons]] = cons_def[has_cons]
    select_candidates = row.select_candidates
    if select_candidates.count:
        index = np.asarray(select_candidates.entity_idx, dtype=np.int64)
        sel = (np.asarray(select_candidates.selected, dtype=np.int64) != 0).astype(np.int64) << 4
        avail = (np.asarray(select_candidates.available, dtype=np.int64) != 0).astype(np.int64) << 9
        columns.flags[index] |= sel | avail

    # Typed numeric columns, tri-state preserved verbatim.
    for feature, table_name, state_column, value_column in _NUMERIC_SOURCES:
        table = getattr(row, table_name)
        if not table.count:
            continue
        index = np.asarray(table.entity_idx, dtype=np.int64)
        _assign_tri(columns.numbers, columns.number_mask, index, feature,
                    _tri_state(table, state_column),
                    np.asarray(getattr(table, value_column), dtype=np.float32))
    return owner_slots


def _copy_card_features(offers: schema.ShopOfferTable, columns: _RowColumns, *,
                        extended: bool) -> None:
    """Keep the original precedence when a linked card has multiple modifiers."""
    bits = 1 << 10
    if not extended:
        bits |= (1 << 3) | (1 << 7) | (1 << 8)
    for card, offer in zip(offers.card_entity_idx, offers.entity_idx):
        if card == wire.NONE_ENTITY:
            continue
        columns.flags[offer] |= columns.flags[card] & bits
        if not columns.aux_def[offer]:
            columns.aux_def[offer] = columns.aux_def[card]
        if not extended:
            for slot in (2, 5, 6, 7):
                if (columns.number_mask[offer, slot] == NUM_NA
                        and columns.number_mask[card, slot] != NUM_NA):
                    columns.number_mask[offer, slot] = columns.number_mask[card, slot]
                    columns.numbers[offer, slot] = columns.numbers[card, slot]


def _shop_and_select(row: P1v3Row, columns: _RowColumns) -> None:
    # Shop & Select global surface features.
    if row.shop.count:
        p_state = _tri_state(row.shop, "purge_cost_state")
        columns.global_mask[14] = _MODEL_MASK[p_state[0]]
        if int(p_state[0]) == int(TriState.VALUE):
            columns.global_numbers[14] = float(row.shop.purge_cost[0])
        columns.global_mask[15] = NUM_PRESENT
        columns.global_numbers[15] = float(1 if int(row.shop.available[0]) != 0 else 0)
    if row.select.count:
        min_state = _tri_state(row.select, "min_state")
        columns.global_mask[16] = _MODEL_MASK[min_state[0]]
        if int(min_state[0]) == int(TriState.VALUE):
            columns.global_numbers[16] = float(row.select.min[0])
        max_state = _tri_state(row.select, "max_state")
        columns.global_mask[17] = _MODEL_MASK[max_state[0]]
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


def _map(row: P1v3Row, columns: _RowColumns) -> None:
    """Encode coordinates, direct child kinds and unique reachable rooms."""
    count = row.entities.count
    map_nodes = row.map_nodes
    if not map_nodes.count:
        return
    m = map_nodes.count
    node_entities = np.asarray(map_nodes.entity_idx, dtype=np.int64)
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
        # Include each descendant once, even if paths converge or cycle.
        seen = {u}
        pending = adj[u].copy()
        while pending:
            child = pending.pop()
            if child not in seen:
                seen.add(child)
                pending.extend(adj[child])
        seen.remove(u)
        counts = np.bincount(node_kinds[list(seen)], minlength=8)
        columns.number_mask[e_u, 30:36] = NUM_PRESENT
        columns.numbers[e_u, 30:36] = counts[[1, 2, 4, 5, 7, 6]]


def _combat(row: P1v3Row, columns: _RowColumns) -> None:
    # Combat overrides the player's current HP/block (the run-wide table is not
    # the in-combat state) and feeds the global combat counters.
    combat = row.combat
    if combat.count:
        index = np.asarray(combat.entity_idx, dtype=np.int64)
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
            columns.global_mask[feature] = _MODEL_MASK[state][0]
            if int(state[0]) == int(TriState.VALUE):
                columns.global_numbers[feature] = float(
                    np.asarray(getattr(combat, value_column))[0])


def _synthetic_entities(row: P1v3Row, config: ActorConfig, columns: _RowColumns,
                        owner_slots: np.ndarray) -> int:
    """Append statuses, act roster and event. Return the event token offset."""
    count = row.entities.count
    kind = row.entities.entity_kind
    # Status stacks aggregate on owner + synthetic Status entities (def_id + owner_slot).
    statuses = row.statuses
    synth_cursor = count
    if statuses.count:
        owner = np.asarray(statuses.owner_entity_idx, dtype=np.int64)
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
        if config.num_kinds <= DENSE_ENTITY_KIND_STATUS:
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
            columns.number_mask[dest, feature] = _MODEL_MASK[st_code]
            if st_code == int(TriState.VALUE):
                columns.numbers[dest, feature] = float(stacks[si])
        synth_cursor += statuses.count

    # Synthetic Act Boss entities from run_bosses.
    run_bosses = row.run_bosses
    if run_bosses.count:
        if config.num_kinds <= DENSE_ENTITY_KIND_BOSS:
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
        if config.num_kinds <= DENSE_ENTITY_KIND_EVENT:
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
    return event_synth_start


def _progress(row: P1v3Row, config: ActorConfig, columns: _RowColumns,
              extensions: _Extensions) -> None:
    # Run Act biome identity onto Player entity aux_def (distinguishes alternate Acts).
    if row.run.count and row.player.count:
        act_def = int(row.run.act_def_id[0])
        act_known = int(row.run.act_known[0]) != 0
        if act_def >= config.vocab_size:
            raise BridgeError("bridge_definition", "run.act_def_id exceeds vocab_size")
        if act_known and act_def > 0:
            columns.aux_def[row.player.entity_idx[0]] = act_def

    # Map boots fallback if free_travel extension was not emitted.
    if (row.map.count and int(columns.global_mask[12]) == NUM_NA
            and int(row.map.boots_state[0]) == int(TriState.VALUE)):
        columns.global_mask[12] = NUM_PRESENT
        columns.global_numbers[12] = float(row.map.boots[0])

    # Run progress (public): floor / ascension / boss witnesses.
    run = row.run
    if run.count:
        for feature, state_column, value_column in (
                (4, "floor_state", "floor"), (5, "ascension_state", "ascension"),
                (6, "act_state", "act")):
            state = _tri_state(run, state_column)
            columns.global_mask[feature] = _MODEL_MASK[state][0]
            if int(state[0]) == int(TriState.VALUE):
                columns.global_numbers[feature] = float(
                    np.asarray(getattr(run, value_column))[0])
    if int(row.scene.count):
        columns.global_mask[GLOBAL_SCENE_FAMILY_INDEX] = NUM_PRESENT
        columns.global_numbers[GLOBAL_SCENE_FAMILY_INDEX] = float(row.scene.family[0])
    # Preserve public witnesses separately from the act roster and floor.
    floor = int(run.floor[0]) if run.count and run.floor_state[0] == TriState.VALUE else 0
    ascension = int(run.ascension[0]) if run.count and run.ascension_state[0] == TriState.VALUE else 0
    bosses = _confirmed_bosses(extensions)
    if floor < 0:
        raise BridgeError("bridge_floor", "public floor cannot be negative")
    if not 0 <= ascension <= 10:
        raise BridgeError("bridge_ascension", f"unsupported ascension {ascension}")
    if bosses > (4 if ascension == 10 else 3):
        raise BridgeError("bridge_bosses", "public boss witnesses exceed the ascension total")
    columns.floor, columns.ascension, columns.bosses_cleared = floor, ascension, bosses


def _positions(row: P1v3Row, config: ActorConfig, columns: _RowColumns) -> None:
    count = row.entities.count
    # Views choose one primary zone; ordered roles give RoPE a position and
    # unordered roles (draw/deck/preview/...) explicitly disable it.
    views = row.views
    if views.count:
        entity = np.asarray(views.entity_idx, dtype=np.int64)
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
        for oi in range(row.orbs.count):
            oe = int(orb_entities[oi])
            if not columns.position_mask[oe]:
                columns.position[oe] = oi
                columns.position_mask[oe] = True
            if int(columns.number_mask[oe, 14]) == NUM_NA:
                columns.number_mask[oe, 14] = NUM_PRESENT
                columns.numbers[oe, 14] = float(columns.position[oe])

    if columns.position.max() >= POSITION_LIMIT:
        raise BridgeError("rl6_batch_entity_pos_exceeds_rope_table")


def _unknown_text(row: P1v3Row, columns: _RowColumns) -> None:
    count = row.entities.count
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
        name = (row.texts.text(int(getattr(table, name_column)[position]))
                if name_column is not None else "")
        description = row.texts.text(int(getattr(table, text_column)[position]))
        if name or description:
            tokens = np.concatenate((
                _byte_tokens(name), np.asarray([TEXT_SEPARATOR_ID], dtype=np.int64),
                _byte_tokens(description)))
        else:
            tokens = np.frombuffer(_TINY_TEXT, dtype=np.uint8).astype(np.int64) + 1
        if len(tokens) > TEXT_LIMIT:
            raise BridgeError("bridge_text_too_long",
                              f"unknown definition text needs {len(tokens)} tokens")
        columns.texts.append(tokens)
        columns.text_owners.append(int(entity_index))


def _extract_actions(row: P1v3Row, config: ActorConfig,
                     columns: _RowColumns) -> None:
    actions = row.actions
    count = actions.count
    if count == 0:
        raise BridgeError("bridge_no_actions", "a decision row needs a non-empty catalog")
    operands = row.operands
    previews = row.previews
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
    for feature, indices in ((4, source), (5, target)):
        present = indices >= 0
        columns.action_number_mask[present, feature] = NUM_PRESENT
        columns.action_numbers[present, feature] = columns.kind[indices[present]]
    if previews.count:
        preview_action = np.asarray(previews.action_idx, dtype=np.int64)
        preview_target = np.asarray(previews.target_entity_idx, dtype=np.int64)
        targeted = preview_target != wire.NONE_ENTITY
        pair = np.stack((preview_action[targeted], preview_target[targeted]), axis=1)
        distinct = np.unique(pair, axis=0)
        has_preview = preview_count > 0
        columns.action_number_mask[has_preview, ACTION_PREVIEW_TARGET_COUNT_INDEX] = NUM_PRESENT
        columns.action_numbers[:, ACTION_PREVIEW_TARGET_COUNT_INDEX] = np.bincount(
            distinct[:, 0], minlength=count)
        damage_state = previews.damage_state
        damage = previews.damage.astype(np.float32)
        block_state = previews.block_state
        block = previews.block.astype(np.float32)
        _preview_stats(columns, preview_action, preview_target, damage_state, damage,
                       total=6, maximum=ACTION_PREVIEW_DAMAGE_MAX_INDEX,
                       minimum=ACTION_PREVIEW_DAMAGE_MIN_INDEX,
                       sumsq=ACTION_PREVIEW_DAMAGE_SUMSQ_INDEX,
                       entity_total=ENTITY_PREVIEW_DAMAGE_INDEX)
        _preview_stats(columns, preview_action, preview_target, block_state, block,
                       total=7, maximum=ACTION_PREVIEW_BLOCK_MAX_INDEX,
                       minimum=ACTION_PREVIEW_BLOCK_MIN_INDEX,
                       entity_total=ENTITY_PREVIEW_BLOCK_INDEX)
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


def _bucket(length: int, sizes: tuple[int, ...]) -> int:
    """Match the service's common CPU buckets, retaining exact overlengths."""
    return next((size for size in sizes if size >= length), length)


def _pad(values: np.ndarray, width: int, fill: int = 0) -> torch.Tensor:
    padded = np.full((1, width, *values.shape[1:]), fill, dtype=values.dtype)
    padded[0, :len(values)] = values
    return torch.from_numpy(padded)


def prepare(frame: bytes, vocab: Vocabulary, config: ActorConfig, *,
            step: int, budget: int, include_progress: bool = False) -> DenseBatch:
    """Validate public input and add the service's completed-decision clock."""
    if type(step) is not int or step < 0:
        raise ValueError("expected a nonnegative zero-based step")
    if type(budget) is not int or budget < 0 or (budget and step >= budget):
        raise ValueError("invalid or exhausted step budget")
    row = wire.unpack_wire_row(frame, vocabulary=vocab)
    c = _extract_row(row, config, vocabulary=vocab)
    scene = _bucket(c.entities, (128, 192, 256))
    actions = _bucket(row.actions.count, (32, 64))
    ids = valid = owners = None
    if c.texts:
        width = max(map(len, c.texts))
        ids = torch.zeros((len(c.texts), width), dtype=torch.long)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, tokens in enumerate(c.texts):
            ids[i, :len(tokens)] = torch.from_numpy(tokens)
            valid[i, :len(tokens)] = True
        owners = torch.tensor(c.text_owners, dtype=torch.long)
    batch = DenseBatch(
        entity_kind=_pad(c.kind, scene),
        entity_def=_pad(c.definition, scene),
        entity_aux_def=_pad(c.aux_def, scene),
        entity_zone=_pad(c.zone, scene),
        entity_flags=_pad(c.flags, scene),
        entity_nums=_pad(c.numbers, scene),
        entity_num_mask=_pad(c.number_mask, scene),
        scene_valid=torch.arange(scene)[None, :] < c.entities,
        entity_pos=_pad(c.position, scene),
        pos_mask=_pad(c.position_mask, scene),
        global_nums=torch.from_numpy(c.global_numbers[None, :]),
        global_mask=torch.from_numpy(c.global_mask[None, :]),
        action_kind=_pad(c.action_kind, actions),
        action_src_idx=_pad(c.action_src, actions, -1),
        action_dst_idx=_pad(c.action_dst, actions, -1),
        action_nums=_pad(c.action_numbers, actions),
        action_num_mask=_pad(c.action_number_mask, actions),
        action_valid=torch.arange(actions)[None, :] < row.actions.count,
        text_ids=ids, text_valid=valid, text_owner=owners,
        step_fraction=torch.tensor([step], dtype=torch.float32).div_(budget) if budget else None,
        floor=torch.tensor([c.floor]) if include_progress else None,
        ascension=torch.tensor([c.ascension]) if include_progress else None,
        bosses_cleared=torch.tensor([c.bosses_cleared]) if include_progress else None,
    )
    if batch.step_fraction is not None and not 0 <= batch.step_fraction.item() < 1:
        raise ValueError("rl6_batch_step_fraction_out_of_range")
    return batch
