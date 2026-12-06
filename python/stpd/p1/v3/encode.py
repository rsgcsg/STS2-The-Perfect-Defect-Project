"""Public observation + action catalog -> typed :class:`P1v3Row` and wire bytes.

The encoder is deliberately conservative:

* transport aliases are used only to resolve references, never emitted;
* ``choice_id`` is kept in the receipt, not in model features;
* draw/deck views are canonicalised by public content key;
* hand/discard/exhaust/usable-potions views keep player-visible order;
* every public leaf path is recorded in :class:`FieldCoverageLedger` as
  ``encoded(target)`` or ``dropped(explicit_reason)``.  Unknown future fields
  become versioned typed extensions instead of disappearing.

The output is a pure function of the public model-visible facts.  Hidden
envelope/RNG/meta fields, transport aliases and choice bindings cannot change
the wire bytes -- the audit suite checks this.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from . import schema, wire
from .schema import (
    CardFlag,
    EntityKind,
    ExtensionDType,
    IntentKind,
    MapNodeKind,
    OfferKind,
    OperandRole,
    SceneFamily,
    SelectMode,
    TargetFlag,
    TriState,
    ViewRole,
)
from .vocab import Vocabulary

_IDENTIFIER = re.compile(r"[A-Za-z0-9_]+")
_INDEX = re.compile(r"\[\d+\]")
_PRIVATE_ROOT_KEYS = frozenset({"schema", "profile", "revision", "envelope"})
_PRIVATE_KEYS = frozenset({
    "envelope", "source_snapshot_id", "native_handle", "native_ref", "native_id",
    "native_object_id", "session_id", "timeline_id",
    "run_id", "rng", "rng_state", "random_state", "seed", "hidden", "hidden_state",
    "private", "cache_key", "source_content_id", "snapshot_id", "source_event_id",
    # Future enemy move identity / queued transitions: the rendered intent is the
    # public fact; the native move id and its sequence are hidden.
    "move", "move_id", "move_index", "move_sequence", "move_history", "move_state",
    "next_move", "next_move_id", "next_move_index", "queued_move", "queued_move_id",
    # Hidden per-relic cumulative bookkeeping (the public fact is the displayed
    # counter in the typed relic table).
    "relic_totals", "relic_total", "relic_total_count", "relic_counts",
    "cumulative_relics", "cumulative_relic_count", "lifetime_relics",
    "lifetime_relic_count", "private_relic_total",
    # Hidden draw/deck order and shuffles: the wire canonicalises a draw/deck
    # multiset, so a native ordering hint is never a public input.
    "draw_order", "draw_index", "draw_sequence", "deck_order", "deck_index",
    "deck_sequence", "shuffle_order", "shuffle_seed", "hidden_draw_order",
    # Hidden HP (display HP is the public fact).
    "hidden_hp", "private_hp", "true_hp", "exact_hp", "internal_hp", "hp_hidden",
    "total_counter", "cumulative_counter", "lifetime_counter",
})
_PRIVATE_SUFFIXES = (
    "_move_id", "_move_index", "_move_sequence", "_move_history",
    "_draw_order", "_draw_index", "_deck_order", "_deck_index",
    "_shuffle_order", "_rng", "_rng_state", "_random_state", "_seed",
    "_hidden_hp", "_private_hp", "_true_hp", "_exact_hp",
)
# Case- and underscore-insensitive key identities.  A native producer can spell
# the same hidden fact as ``RNG``/``Seed``/``MoveId``/``move_id``; the public
# boundary must not depend on that spelling.
_PRIVATE_COMPACT = frozenset(key.replace("_", "") for key in _PRIVATE_KEYS)
_PRIVATE_SUFFIX_COMPACT = tuple(suffix.replace("_", "") for suffix in _PRIVATE_SUFFIXES)
_RELIC_COUNTER_COMPACT = frozenset({"combatrewardsseen", "attacksplayedthisturn"})
_EXTENSION_PATH_KEYS = ("path", "field_path", "key")
_REFERENCE_KEYS = frozenset({
    "subject", "target", "owner", "owner_entity_id", "target_entity_id", "targets",
    "target_ids", "target_entity_ids", "use_target_entity_ids", "to", "from",
    "to_entity_id", "from_entity_id", "card_entity_id", "potion_entity_id",
    "option_entity_id", "reward_entity_id", "offer_entity_id", "node_entity_id",
    "enemy_entity_id", "orb_entity_id", "player_entity_id", "parent_option_entity_id",
    "selected_tool", "display_owner_entity_id",
    "selected_card_entity_ids", "selectable_card_entity_ids", "selected_entity_ids",
})
_PRIVATE_REFERENCE_KEYS = frozenset({"entity_id"})

_VIEW_PRIORITY = {
    ViewRole.HAND: 100,
    ViewRole.USABLE_POTIONS: 95,
    ViewRole.DISCARD: 90,
    ViewRole.EXHAUST: 90,
    ViewRole.SHOP: 85,
    ViewRole.REWARD: 82,
    ViewRole.SELECT: 80,
    ViewRole.PREVIEW: 70,
    ViewRole.DECK: 60,
    ViewRole.DRAW: 50,
    ViewRole.PLAYABLE: 75,
}
_DEFAULT_PRIORITY = 40
_INTENT_HISTORY_PATH = "$.scene.content.context.enemies[].intent_history"
_INTENT_KIND_CODES = {
    "none": 0, "attack": 1, "defend": 2, "buff": 3, "debuff": 4, "unknown": 5,
}
# Facts the dense GPU bridge reads back by extension path.  Keeping their path
# text (even when a vocabulary registers a field id) makes the projection work
# for raw wire bytes without a live vocabulary object.
_BRIDGE_PUBLIC_FACT_LEAVES = frozenset({
    "cards_played_this_turn", "attacks_played_this_turn",
    "skills_played_this_turn", "powers_played_this_turn",
    "turn_number", "times_used", "is_used_up",
})


def _intent_kind_code(intent: Mapping[str, Any]) -> int:
    name = intent.get("type") or intent.get("kind")
    return _INTENT_KIND_CODES.get(name.casefold() if isinstance(name, str) else "", 5)


_KIND_RANK = {
    int(EntityKind.REFERENCE_ONLY): 0,
    int(EntityKind.UNKNOWN): 0,
    int(EntityKind.OTHER): 1,
    int(EntityKind.CARD): 2,
    int(EntityKind.ENEMY): 3,
    int(EntityKind.PLAYER): 4,
    int(EntityKind.ORB): 5,
    int(EntityKind.COMPANION): 6,
    int(EntityKind.POTION): 7,
    int(EntityKind.RELIC): 8,
    int(EntityKind.OPTION): 9,
    int(EntityKind.NODE): 10,
    int(EntityKind.OFFER): 11,
}


class EncodeError(ValueError):
    """Fail-closed public-contract or encoding error."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def field_path(path: str, key: str) -> str:
    """Stable public path with literal extension keys unable to fake structure."""
    if _IDENTIFIER.fullmatch(key):
        return f"{path}.{key}"
    return path + "[" + json.dumps(key, ensure_ascii=False, separators=(",", ":")) + "]"


def canonical_path(path: str) -> str:
    return _INDEX.sub("[]", path)


def leaf_paths(value: Any, path: str = "$") -> Iterable[str]:
    """Every scalar/empty-container path, with list indices canonicalised."""
    if isinstance(value, dict):
        if not value:
            yield canonical_path(path)
            return
        for key, item in value.items():
            yield from leaf_paths(item, field_path(path, key))
    elif isinstance(value, list):
        if not value:
            yield canonical_path(path)
            return
        for item in value:
            yield from leaf_paths(item, path + "[]")
    else:
        yield canonical_path(path)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def _path_segments(path: str) -> tuple[str, ...]:
    """Best-effort field segments of a public path (``$.a.b[0].c`` -> a,b,0,c)."""
    return tuple(part for part in re.split(r"[.\[\]\"'$]+", path) if part)


def _in_relic_path(path: str | None) -> bool:
    return bool(path) and any(segment.casefold() in {"relic", "relics"}
                              for segment in _path_segments(path))


def _path_has_private_segment(path: str) -> bool:
    return any(is_private_key(segment) for segment in _path_segments(path))


def _is_private_extension_record(value: object) -> bool:
    """True for an extension record whose declared path names a private fact.

    Producers may describe dynamic extensions as ``{"path": ..., "value": ...}``
    (or ``field_path``/``key``).  The path itself is public text, so a hidden
    segment such as ``enemy.move_id`` must drop the whole record; keeping the
    record (or only its path value) would leak native bookkeeping into the wire.
    """
    if not isinstance(value, Mapping):
        return False
    for name in _EXTENSION_PATH_KEYS:
        candidate = value.get(name)
        if isinstance(candidate, str) and _path_has_private_segment(candidate):
            return True
    return False


def is_private_key(key: object, *, path: str | None = None) -> bool:
    """True for hidden/native bookkeeping keys that must never reach the wire.

    This is the public semantic boundary: ``RNG``/``Seed``/``MoveId``, hidden
    draw order, hidden HP and private cumulative relic totals are dropped from
    discovery, typed extraction, coverage and text regardless of case or
    underscore spelling.  ``attacksPlayedThisTurn`` is hidden only in relic
    context: the same fact is a public combat-level counter under combat state.
    Unknown *public* future keys deliberately stay eligible for a versioned
    extension.
    """
    if not isinstance(key, str):
        return False
    lowered = key.casefold()
    compact = lowered.replace("_", "")
    if lowered.startswith("_") or compact in _PRIVATE_COMPACT:
        return True
    if (path is not None and compact in _RELIC_COUNTER_COMPACT
            and _in_relic_path(path)):
        return True
    if any(token in lowered for token in ("hidden", "private", "secret")):
        return True
    if lowered.startswith(("lifetime_", "cumulative_")):
        return True
    if lowered.endswith(_PRIVATE_SUFFIXES) or compact.endswith(_PRIVATE_SUFFIX_COMPACT):
        return True
    if lowered.startswith(("lifetimerelic", "cumulativerelic")):
        return True
    if lowered.startswith(("rng_", "seed_", "random_")) or lowered in {"random"}:
        return True
    if "relic" in lowered and any(token in lowered for token in
                                  ("total", "cumulative", "lifetime")):
        return True
    if "draw" in lowered and any(token in lowered for token in
                                 ("order", "shuffle", "sequence")):
        return True
    return bool("hp" in lowered and any(token in lowered for token in
                                         ("exact", "true", "internal")))


class _DropPrivate:
    """Sentinel: drop the containing entry, not just its value."""


_DROP_PRIVATE = _DropPrivate()


def _strip_private(value: Any, path: str = "$") -> Any:
    """Recursively drop private keys/extension records (including aliases) from text."""
    if isinstance(value, dict):
        if _is_private_extension_record(value):
            return _DROP_PRIVATE
        out: dict[str, Any] = {}
        for key, item in value.items():
            if is_private_key(key, path=path) or key == "entity_id":
                continue
            cleaned = _strip_private(item, field_path(path, key))
            if cleaned is not _DROP_PRIVATE:
                out[key] = cleaned
        if value and not out:
            # The whole container existed only to hold private facts; keeping
            # an empty shell would still perturb the public identity/wire.
            return _DROP_PRIVATE
        return out
    if isinstance(value, list):
        items: list[Any] = []
        for item in value:
            cleaned = _strip_private(item, path + "[]")
            if cleaned is not _DROP_PRIVATE:
                items.append(cleaned)
        if value and not items:
            return _DROP_PRIVATE
        return items
    return value


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _as_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _bounded_int(value: object, low: int, high: int, name: str) -> int:
    number = _finite_number(value)
    if number is None:
        raise EncodeError("invalid_number", f"{name} is not a finite number")
    integer = int(round(number))
    if not low <= integer <= high:
        raise EncodeError("number_out_of_range", f"{name}={integer} outside {low}..{high}")
    return integer


def _tri(record: Mapping[str, Any], key: str) -> tuple[int, float]:
    if key not in record:
        return int(TriState.MISSING), 0.0
    value = record[key]
    if value is None:
        return int(TriState.NOT_APPLICABLE), 0.0
    number = _finite_number(value)
    if number is None:
        return int(TriState.NOT_APPLICABLE), 0.0
    return int(TriState.VALUE), number


def _tri_int(record: Mapping[str, Any], key: str, *, low: int = -32768,
             high: int = 32767) -> tuple[int, int]:
    state, value = _tri(record, key)
    if state != int(TriState.VALUE):
        return state, 0
    return state, _bounded_int(value, low, high, key)


def _boss_clearance_witnesses(clearance: Mapping[str, Any]) -> list[object]:
    for key in ("witnesses", "cleared_bosses", "cleared", "bosses"):
        value = clearance.get(key)
        if isinstance(value, list):
            return value
    cleared_acts = clearance.get("cleared_acts")
    if isinstance(cleared_acts, list):
        # Legacy per-act witnesses.  They cannot represent a second Boss in the
        # same act, but a missing count still gets the confirmed act count.
        return [{"act": act} for act in cleared_acts]
    return []


def _boss_slot_key(value: object) -> object | None:
    """Normalise an explicit anonymous Boss slot (``second_boss``/slot index)."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        if text.casefold() in {"second", "second_boss"}:
            return 1
        return text
    return None


def _boss_witness_identity(value: object) -> tuple[int, str, object, object] | None:
    """Canonical public witness identity: ``(act, kind, key, slot)``.

    Every witness occupies one Boss slot in its act.  A named witness keeps its
    explicit ``boss_slot``/``order_index`` (default ``0``; ``is_second_boss``
    implies ``1``), while an anonymous witness with no explicit slot is the
    first Boss slot ``0``.  Tracking the slot is what stops a repeat anonymous
    witness for slot 1 from adding a third clear after named slots 0 and 1 are
    already witnessed: a slot that already has a named Boss absorbs the
    anonymous copy.
    """
    if isinstance(value, str):
        act_text, _, boss_id = value.partition(":")
        if not act_text.isdigit():
            return None
        act = int(act_text)
        return (act, "named", boss_id, 0) if boss_id else (act, "slot", 0, 0)
    if not isinstance(value, Mapping):
        return None
    act = value.get("act")
    if isinstance(act, str):
        match = re.match(r"\d+", act)
        act = int(match.group(0)) if match else None
    if type(act) is not int:
        return None
    slot: object | None = None
    for slot_field in ("boss_slot", "order_index", "slot", "boss_order"):
        if slot_field in value:
            slot = _boss_slot_key(value.get(slot_field))
            if slot is not None:
                break
    if slot is None and (value.get("is_second_boss") is True
                         or value.get("second_boss") is True):
        slot = 1
    if slot is None:
        slot = 0
    boss_id = (value.get("boss_id") or value.get("definition_id")
               or value.get("id") or value.get("boss"))
    if isinstance(boss_id, str) and boss_id:
        return act, "named", boss_id, slot
    return act, "slot", slot, slot


def _confirmed_boss_count(clearance: object, scalar: object) -> int:
    """Return the confirmed cumulative Boss count after public witness dedupe."""
    declared: int | None = None
    witnesses: list[object] = []
    if isinstance(clearance, Mapping):
        value = clearance.get("count")
        if value is not None:
            if type(value) is not int or value < 0:
                raise EncodeError("invalid_boss_clearance_count", repr(value))
            declared = value
        witnesses = _boss_clearance_witnesses(clearance)
    elif isinstance(clearance, (list, tuple)):
        witnesses = list(clearance)
    elif clearance is not None:
        raise EncodeError("invalid_boss_clearance", "boss_clearance must be an object")
    named_by_act: dict[int, dict[object, object]] = {}
    slots_by_act: dict[int, set[object]] = {}
    for witness in witnesses:
        identity = _boss_witness_identity(witness)
        if identity is None:
            raise EncodeError("invalid_boss_witness", repr(witness))
        act, kind, key, slot = identity
        if kind == "named":
            named_by_act.setdefault(act, {}).setdefault(key, slot)
        else:
            slots_by_act.setdefault(act, set()).add(key)
    count = 0
    for act in set(named_by_act) | set(slots_by_act):
        named = named_by_act.get(act, {})
        named_slots = set(named.values())
        # A named Boss owns its slot; an anonymous witness for an already
        # named slot is the same clear and must not be counted again.
        anonymous = slots_by_act.get(act, set()) - named_slots
        count += len(named) + len(anonymous)
    if scalar is not None:
        if type(scalar) is not int or scalar < 0:
            raise EncodeError("invalid_bosses_cleared", repr(scalar))
        if declared is not None and declared != scalar:
            raise EncodeError("boss_clearance_count_mismatch",
                              f"declared {declared} != scalar {scalar}")
        if declared is None:
            declared = scalar
    if declared is not None and witnesses and declared != count:
        raise EncodeError("boss_clearance_witness_count_mismatch",
                          f"count {declared} != {count} deduped witnesses")
    if declared is None and witnesses:
        declared = count
    return 0 if declared is None else declared


def _flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return False


class _Texts:
    __slots__ = ("_index", "_values")

    def __init__(self) -> None:
        self._index: dict[str, int] = {"": 0}
        self._values: list[str] = [""]

    def add(self, value: object) -> int:
        text = value if isinstance(value, str) else ("" if value is None else str(value))
        if not text:
            return 0
        known = self._index.get(text)
        if known is not None:
            return known
        ref = len(self._values)
        if ref > 0xFFFFFFFF:
            raise EncodeError("text_overflow", "text table exceeds u32")
        self._index[text] = ref
        self._values.append(text)
        return ref

    def json(self, value: object) -> int:
        if value in (None, {}, []):
            return 0
        return self.add(_canonical_json(value).decode("utf-8"))

    def build_sorted(self) -> tuple[schema.TextTable, np.ndarray]:
        """Return a lexicographically ordered table plus old->new ref remap.

        Sorting makes text bytes independent of observation traversal order, so
        reordering an unordered view (or an auxiliary read list) cannot change
        the wire through text interning order.
        """
        old = self._values
        order = sorted(range(1, len(old)), key=lambda ref: (old[ref], ref))
        new_values = [""] + [old[ref] for ref in order]
        remap = np.zeros(len(old), dtype=schema.U32)
        for new_ref, old_ref in enumerate(order, start=1):
            remap[old_ref] = new_ref
        offsets = np.zeros(len(new_values) + 1, dtype=schema.U32)
        parts: list[bytes] = []
        total = 0
        for index, text in enumerate(new_values):
            offsets[index] = total
            raw = text.encode("utf-8")
            parts.append(raw)
            total += len(raw)
            if total > 0xFFFFFFFF:
                raise EncodeError("text_overflow", "text blob exceeds u32")
        offsets[len(new_values)] = total
        return schema.TextTable(offsets, b"".join(parts)), remap


@dataclass(frozen=True)
class CoverageEntry:
    encoded_targets: frozenset[str]
    dropped_reasons: frozenset[str]
    occurrences: int

    @property
    def status(self) -> str:
        if self.encoded_targets and not self.dropped_reasons:
            return "encoded"
        if self.dropped_reasons and not self.encoded_targets:
            return "dropped"
        return "mixed"

    def to_json(self) -> dict[str, Any]:
        value: dict[str, Any] = {"occurrences": self.occurrences, "status": self.status}
        if self.encoded_targets:
            value["encoded"] = sorted(self.encoded_targets)
        if self.dropped_reasons:
            value["dropped"] = sorted(self.dropped_reasons)
        return value


class FieldCoverageLedger:
    """Every observed leaf path, its target column(s) or explicit drop reason."""

    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: dict[str, CoverageEntry] = {}

    def _note(self, path: str, *, target: str | None, reason: str | None,
              occurrences: int = 1) -> None:
        if occurrences < 1:
            return
        current = self.entries.get(path)
        targets = set() if current is None else set(current.encoded_targets)
        reasons = set() if current is None else set(current.dropped_reasons)
        count = 0 if current is None else current.occurrences
        if target is not None:
            targets.add(target)
        if reason is not None:
            reasons.add(reason)
        self.entries[path] = CoverageEntry(frozenset(targets), frozenset(reasons),
                                           count + occurrences)

    def encode(self, path: str, target: str, occurrences: int = 1) -> None:
        self._note(canonical_path(path), target=target, reason=None, occurrences=occurrences)

    def drop(self, path: str, reason: str, occurrences: int = 1) -> None:
        self._note(canonical_path(path), target=None, reason=reason, occurrences=occurrences)

    def merge(self, other: FieldCoverageLedger) -> None:
        for path, entry in other.entries.items():
            for target in entry.encoded_targets:
                self._note(path, target=target, reason=None, occurrences=entry.occurrences)
            for reason in entry.dropped_reasons:
                self._note(path, target=None, reason=reason, occurrences=entry.occurrences)

    @property
    def paths(self) -> frozenset[str]:
        return frozenset(self.entries)

    def report(self) -> dict[str, Any]:
        counts = {"encoded": 0, "dropped": 0, "mixed": 0}
        for entry in self.entries.values():
            counts[entry.status] += 1
        return {"paths": len(self.entries), "status_counts": counts,
                "entries": {path: entry.to_json() for path, entry in sorted(self.entries.items())}}


@dataclass(frozen=True)
class P1v3Receipt:
    """Exact action/choice binding kept outside model features."""

    choice_ids: tuple[str, ...]
    action_kinds: tuple[str, ...]
    entity_refs: Mapping[str, int]
    schema_hash: str
    encoder_sha: str
    vocab_version: int
    catalog_sha256: str

    def to_json(self) -> dict[str, Any]:
        return {
            "choice_ids": list(self.choice_ids),
            "action_kinds": list(self.action_kinds),
            "entity_refs": dict(self.entity_refs),
            "schema_hash": self.schema_hash,
            "encoder_sha": self.encoder_sha,
            "vocab_version": self.vocab_version,
            "catalog_sha256": self.catalog_sha256,
        }


@dataclass(frozen=True)
class EncodedP1v3:
    row: schema.P1v3Row
    wire: bytes
    receipt: P1v3Receipt
    coverage: FieldCoverageLedger

    @property
    def byte_size(self) -> int:
        return len(self.wire)


@dataclass
class _Draft:
    alias: str
    kind: int = int(EntityKind.UNKNOWN)
    synthetic: bool = False
    records: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    entity_idx: int = -1
    merged: dict[str, Any] | None = None
    canonical: bytes = b""
    public_key: int = 0
    sequence: int = 0

    def add(self, kind: int, record: dict[str, Any], priority: int) -> None:
        if _KIND_RANK.get(kind, 0) > _KIND_RANK.get(self.kind, 0):
            self.kind = kind
        self.records.append((priority, record))


@dataclass(frozen=True)
class _View:
    role: int
    alias: str
    sequence: int
    position: int | None


@dataclass(frozen=True)
class _Target:
    owner: str
    target: str
    flags: int


@dataclass
class _Action:
    kind: str
    label: str
    mapped: bool
    operands: list[tuple[int, str]]
    previews: list[dict[str, Any]]
    extra: dict[str, Any]


@dataclass
class _Extension:
    owner: str | None
    field_id: int
    field_ref: int
    dtype: int
    value: int
    text_ref: int


class _Encoder:
    def __init__(self, observation: Mapping[str, Any], vocabulary: Vocabulary,
                 ledger: FieldCoverageLedger | None = None) -> None:
        if not isinstance(observation, Mapping):
            raise EncodeError("public_observation_required", "observation must be an object")
        catalog = observation.get("catalog")
        if not isinstance(catalog, list):
            raise EncodeError("public_observation_and_catalog_required",
                              "catalog must be a list")
        for _index, entry in enumerate(catalog):
            if not isinstance(entry, dict):
                raise EncodeError("invalid_public_catalog", f"catalog[{_index}] is not an object")
        if not isinstance(vocabulary, Vocabulary):
            raise EncodeError("vocabulary_required", "a Vocabulary is required")
        self.obs = observation
        self.vocab = vocabulary
        self.ledger = ledger if ledger is not None else FieldCoverageLedger()
        self.texts = _Texts()
        self.drafts: dict[str, _Draft] = {}
        self.aliases: set[str] = set()
        self.referenced: set[str] = set()
        self.owner_by_id: dict[int, str] = {}
        self.views: list[_View] = []
        self.targets: list[_Target] = []
        self.actions: list[_Action] = []
        self.extensions: list[_Extension] = []
        self.surface_sequence = 0
        self.synthetic_count = 0
        self._extracted_lists: set[int] = set()
        self._combat_paths: set[int] = set()
        self._event_paths: set[int] = set()
        self._shop_paths: set[int] = set()
        self._map_paths: set[int] = set()
        self.scene_row: dict[str, Any] | None = None
        self.combat_row: dict[str, Any] | None = None
        self.shop_row: dict[str, Any] | None = None
        self.shop_offers: list[dict[str, Any]] = []
        self.event_row: dict[str, Any] | None = None
        self.event_options: list[dict[str, Any]] = []
        self.select_row: dict[str, Any] | None = None
        self.select_candidates: list[dict[str, Any]] = []
        self.map_row: dict[str, Any] | None = None
        self.map_nodes: list[dict[str, Any]] = []
        self.map_edges: list[dict[str, Any]] = []
        self.run_row: dict[str, Any] | None = None
        self.run_bosses: list[dict[str, Any]] = []
        self._intent_history_owners: set[str] = set()
        self.player_row: dict[str, Any] | None = None
        self.enemies: list[dict[str, Any]] = []
        self.statuses: list[dict[str, Any]] = []
        self.orbs: list[dict[str, Any]] = []
        self.companions: list[dict[str, Any]] = []
        self.relics: list[dict[str, Any]] = []
        self.potions: list[dict[str, Any]] = []
        self._status_keys: set[tuple[str, str, int, int]] = set()

    # -- discovery -------------------------------------------------------
    def _discover(self) -> None:
        self._walk_discover(self.obs, "$", "")
        for alias in sorted(self.referenced):
            if alias not in self.drafts:
                self._new_draft(alias, int(EntityKind.REFERENCE_ONLY))

    def _walk_discover(self, value: Any, path: str, parent_key: str) -> None:
        if isinstance(value, dict):
            if _is_private_extension_record(value):
                return
            alias = value.get("entity_id")
            if isinstance(alias, str) and alias:
                self.aliases.add(alias)
                hint = _kind_hint(path, value)
                draft = self.drafts.get(alias)
                if draft is None:
                    draft = self._new_draft(alias, hint)
                elif _KIND_RANK.get(hint, 0) > _KIND_RANK.get(draft.kind, 0):
                    draft.kind = hint
                self.owner_by_id[id(value)] = alias
            for key, item in value.items():
                if path == "$" and key in _PRIVATE_ROOT_KEYS:
                    continue
                if is_private_key(key, path=path):
                    continue
                if isinstance(item, str) and (key in _REFERENCE_KEYS
                                              or key.endswith("_entity_id")):
                    self.aliases.add(item)
                    self.referenced.add(item)
                elif isinstance(item, list) and key in _REFERENCE_KEYS:
                    for element in item:
                        if isinstance(element, str):
                            self.aliases.add(element)
                            self.referenced.add(element)
                elif isinstance(item, dict) and key in _REFERENCE_KEYS:
                    nested = item.get("entity_id")
                    if isinstance(nested, str):
                        self.aliases.add(nested)
                        self.referenced.add(nested)
                self._walk_discover(item, field_path(path, key), key)
        elif isinstance(value, list):
            for item in value:
                self._walk_discover(item, path + "[]", parent_key)

    def _new_draft(self, alias: str, kind: int, *, synthetic: bool = False) -> _Draft:
        draft = _Draft(alias=alias, kind=kind, synthetic=synthetic,
                       sequence=len(self.drafts) + self.synthetic_count)
        self.drafts[alias] = draft
        return draft

    def _new_synthetic(self, kind: int, record: dict[str, Any], priority: int) -> _Draft:
        self.synthetic_count += 1
        alias = f"#synthetic:{self.synthetic_count}"
        draft = self._new_draft(alias, kind, synthetic=True)
        draft.add(kind, dict(record), priority)
        self.owner_by_id[id(record)] = alias
        return draft

    def _entity(self, alias: object, kind: int, record: Mapping[str, Any], priority: int
                ) -> _Draft:
        if not isinstance(alias, str) or not alias:
            return self._new_synthetic(kind, dict(record), priority)
        draft = self.drafts.get(alias)
        if draft is None:
            draft = self._new_draft(alias, kind)
        draft.add(kind, dict(record), priority)
        self.owner_by_id[id(record)] = alias
        return draft

    def _card(self, alias: object, record: dict[str, Any], priority: int,
              *, isolate: bool = False) -> _Draft:
        if not isinstance(alias, str) or not alias:
            return self._new_synthetic(int(EntityKind.CARD), record, priority)
        draft = self.drafts.get(alias)
        if draft is None:
            return self._entity(alias, int(EntityKind.CARD), record, priority)
        if isolate:
            current = self._merged(draft)
            if current and _canonical_json(_public_view(current, self.aliases)) != \
                    _canonical_json(_public_view(record, self.aliases)):
                return self._new_synthetic(int(EntityKind.CARD), record, priority)
        return self._entity(alias, int(EntityKind.CARD), record, priority)

    # -- merging / identity ---------------------------------------------
    @staticmethod
    def _merged(draft: _Draft) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        root = ("$.player.content.relics[]"
                if draft.kind == int(EntityKind.RELIC) else "$")
        records = sorted(draft.records or [], key=lambda item: item[0])
        for _, record in records:
            cleaned = _strip_private(record, root)
            if isinstance(cleaned, dict):
                merged.update(cleaned)
        return merged

    def _identity(self, draft: _Draft) -> tuple[bytes, int]:
        if draft.kind == int(EntityKind.REFERENCE_ONLY) or not draft.records:
            return b"", 0
        merged = self._merged(draft)
        root = ("$.player.content.relics[]"
                if draft.kind == int(EntityKind.RELIC) else "$")
        public = _public_view(merged, self.aliases, root)
        body = _canonical_json(public)
        key = int.from_bytes(hashlib.sha256(body).digest()[:8], "little") or 1
        return body, key

    def _resolve(self, alias: str) -> int:
        draft = self.drafts.get(alias)
        if draft is None or draft.entity_idx < 0:
            raise EncodeError("unresolved_entity",
                              f"entity {alias!r} was not finalized before row assembly")
        return draft.entity_idx

    def _resolve_optional(self, alias: object) -> int:
        if not isinstance(alias, str) or not alias:
            return wire.NONE_ENTITY
        index = self._resolve(alias)
        return index if index >= 0 else wire.NONE_ENTITY

    # -- typed extraction ------------------------------------------------
    def _extract(self) -> None:
        self._extract_piles()
        self._extract_deck()
        self._extract_root_player()
        self._extract_run()
        self._extract_map()
        self._extract_hand_containers()
        self._extract_extra_reads()
        self._extract_scene()
        self._extract_root_combat()
        self._extract_catalog()

    def _extract_card(self, card: dict[str, Any], role: ViewRole, path: str, *,
                      isolate: bool = False, priority: int | None = None,
                      sequence: int | None = None, position: int | None = None,
                      view: bool = True) -> _Draft:
        rank = _VIEW_PRIORITY.get(role, _DEFAULT_PRIORITY)
        draft = self._card(card.get("entity_id"), card, priority or rank, isolate=isolate)
        self._mark_card_fields(card, path, draft)
        if view:
            self.views.append(_View(int(role), draft.alias,
                                    self.surface_sequence if sequence is None else sequence,
                                    position if role.ordered else None))
        return draft

    def _extract_cards(self, cards: object, role: ViewRole, path: str,
                       *, isolate: bool = False, priority: int | None = None) -> None:
        if not isinstance(cards, list):
            return
        if id(cards) in self._extracted_lists:
            return
        self._extracted_lists.add(id(cards))
        sequence = self.surface_sequence
        self.surface_sequence += 1
        rank = _VIEW_PRIORITY.get(role, _DEFAULT_PRIORITY)
        for index, card in enumerate(cards):
            if not isinstance(card, dict):
                continue
            self._extract_card(card, role, path + "[]", isolate=isolate,
                               priority=priority or rank, sequence=sequence, position=index)

    def _mark_card_fields(self, card: Mapping[str, Any], path: str, draft: _Draft) -> None:
        identifier = card.get("definition_id")
        def_id = self.vocab.def_id("card", identifier)
        static = self.vocab.static_text("card", def_id)
        for key in ("definition_id",):
            if key in card:
                self.ledger.encode(field_path(path, key), "cards.def_id")
        if "name" in card:
            if static is not None and card.get("name") == static[0]:
                self.ledger.drop(field_path(path, "name"), "static_text_bound_to_definition")
            else:
                self.ledger.encode(field_path(path, "name"), "cards.name_ref")
        if "description" in card:
            if static is not None and card.get("description") == static[1]:
                self.ledger.drop(field_path(path, "description"),
                                 "static_text_bound_to_definition")
            else:
                self.ledger.encode(field_path(path, "description"), "cards.text_ref")
        for key, target in (("is_upgraded", "cards.upgraded"), ("upgraded", "cards.upgraded"),
                            ("cost", "cards.cost"),
                            ("damage", "cards.damage"), ("block", "cards.block"),
                            ("hits", "cards.hits"), ("is_selected", "cards.flags"),
                            ("can_play", "cards.flags"),
                            ("unplayable_reason", "cards.text_ref")):
            if key in card:
                self.ledger.encode(field_path(path, key), target)
        for key in ("existing_enchantment", "enchantment"):
            if isinstance(card.get(key), dict):
                enchantment = card[key]
                for field in ("definition_id", "amount"):
                    if field in enchantment:
                        target = ("cards.enchant_amount" if field == "amount"
                                  else "cards.enchant_def_id")
                        self.ledger.encode(field_path(field_path(path, key), field), target)
                for field in ("name", "description"):
                    if field in enchantment:
                        self.ledger.encode(field_path(field_path(path, key), field),
                                           "cards.text_ref")
        keywords = card.get("keywords")
        if isinstance(keywords, list):
            for keyword in keywords:
                if not isinstance(keyword, dict):
                    continue
                name = _text(keyword.get("name"))
                known = name is not None and name.casefold() in {
                    "sly", "retain", "replay", "afflicted"}
                if known:
                    self.ledger.encode(path + ".keywords[].name", "cards.flags")
                    if "description" in keyword:
                        self.ledger.drop(path + ".keywords[].description",
                                         "static_keyword_text")
                else:
                    self.ledger.encode(path + ".keywords[].name", "cards.text_ref")
                    if "description" in keyword:
                        self.ledger.encode(path + ".keywords[].description",
                                           "cards.text_ref")
        if isinstance(card.get("affliction"), dict):
            self.ledger.encode(field_path(path, "affliction"), "cards.flags")

    def _extract_piles(self) -> None:
        piles = self.obs.get("piles")
        if not isinstance(piles, dict):
            return
        content = _as_dict(piles.get("content")) or piles
        zones = content.get("zones")
        if not isinstance(zones, list):
            return
        for _zone_index, zone in enumerate(zones):
            if not isinstance(zone, dict):
                continue
            role_name = zone.get("zone") or zone.get("name")
            role = _view_role(role_name)
            if role is None:
                continue
            for key in ("zone", "name", "ordering"):
                if key in zone:
                    self.ledger.encode(f"$.piles.content.zones[].{key}", "views.role")
            self._extract_cards(zone.get("cards"), role, "$.piles.content.zones[].cards")

    def _extract_deck(self) -> None:
        deck = self.obs.get("deck")
        if not isinstance(deck, dict):
            return
        content = _as_dict(deck.get("content")) or deck
        self._extract_cards(content.get("cards"), ViewRole.DECK, "$.deck.content.cards")

    def _extract_hand_containers(self) -> None:
        paths = (
            ("$.combat.content.player.hand", ("combat", "content", "player", "hand")),
            ("$.combat.content.hand", ("combat", "content", "hand")),
            ("$.scene.content.player.hand", ("scene", "content", "player", "hand")),
            ("$.scene.content.hand", ("scene", "content", "hand")),
            ("$.scene.content.surface.hand", ("scene", "content", "surface", "hand")),
            ("$.player.content.hand", ("player", "content", "hand")),
        )
        for label, keys in paths:
            value: Any = self.obs
            for key in keys:
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, list):
                self._extract_cards(value, ViewRole.HAND, label)

    def _extract_root_player(self) -> None:
        player = self.obs.get("player")
        if not isinstance(player, dict):
            return
        content = _as_dict(player.get("content")) or player
        if not content:
            return
        alias = content.get("entity_id")
        draft = self._entity(alias, int(EntityKind.PLAYER), content, 100)
        self.player_row = {
            "alias": draft.alias,
            "character": content.get("character_definition_id"),
            "hp": _tri(content, "hp"),
            "max_hp": _tri(content, "max_hp"),
            "gold": _tri(content, "gold"),
            "max_potions": _tri(content, "max_potion_slots"),
            "name": content.get("character_name"),
            "text": _player_text(content),
        }
        for key, target in (("hp", "player.hp"), ("max_hp", "player.max_hp"),
                            ("gold", "player.gold"),
                            ("max_potion_slots", "player.max_potions"),
                            ("character_definition_id", "player.character_def_id"),
                            ("character_name", "player.name_ref")):
            if key in content:
                self.ledger.encode(f"$.player.content.{key}", target)
        self._extract_statuses(draft.alias, content.get("statuses"),
                               "$.player.content.statuses")
        for _index, relic in enumerate(_as_list(content.get("relics"))):
            if not isinstance(relic, dict):
                continue
            draft = self._entity(relic.get("entity_id"), int(EntityKind.RELIC), relic, 100)
            self.relics.append({
                "alias": draft.alias,
                "def": relic.get("definition_id"),
                "counter": _tri(relic, "counter"),
                "text": _relic_text(relic),
            })
            for key in ("definition_id", "counter", "name", "description"):
                if key in relic:
                    self.ledger.encode(
                        f"$.player.content.relics[].{key}",
                        "relics.def_id" if key == "definition_id" else
                        ("relics.counter" if key == "counter" else "relics.text_ref"))
        potions = _as_list(content.get("potions"))
        sequence = self.surface_sequence
        self.surface_sequence += 1
        for index, potion in enumerate(potions):
            if not isinstance(potion, dict):
                continue
            draft = self._entity(potion.get("entity_id"), int(EntityKind.POTION), potion, 100)
            self.potions.append({
                "alias": draft.alias,
                "def": potion.get("definition_id"),
                "slot": _tri(potion, "slot"),
                "charges": _tri(potion, "charges"),
                "text": _potion_text(potion),
            })
            self.views.append(_View(int(ViewRole.USABLE_POTIONS), draft.alias, sequence, index))
            for key, target in (("definition_id", "potions.def_id"),
                                ("slot", "potions.slot"),
                                ("charges", "potions.charges"),
                                ("name", "potions.text_ref"),
                                ("description", "potions.text_ref")):
                if key in potion:
                    self.ledger.encode(f"$.player.content.potions[].{key}", target)
        if potions:
            self.ledger.encode("$.player.content.potions", "views.role")

    def _extract_run(self) -> None:
        run = self.obs.get("run")
        if not isinstance(run, dict):
            return
        content = _as_dict(run.get("content")) or run
        if not content:
            return
        self.run_row = {
            "act": _tri(content, "act"),
            "floor": _tri(content, "floor"),
            "ascension": _tri(content, "ascension"),
            "act_def": content.get("act_definition_id"),
            "name": content.get("act_name"),
            "text": _run_text(content),
        }
        for key, target in (("act", "run.act"), ("floor", "run.floor"),
                            ("ascension", "run.ascension"),
                            ("act_definition_id", "run.act_def_id"),
                            ("act_name", "run.name_ref")):
            if key in content:
                self.ledger.encode(f"$.run.content.{key}", target)
        # The act's Boss roster is *not* a clearance record: it lists the Bosses
        # that may appear this act.  Confirmed cumulative progress comes only
        # from explicit public witnesses (or an explicit confirmed scalar).
        clearance = content.get("boss_clearance")
        scalar = content.get("bosses_cleared")
        if clearance is None:
            # A scene-level common context may carry the same public run facts.
            context_run = _as_dict(_as_dict(self.obs.get("scene")).get("content"))
            context_run = _as_dict(context_run.get("context")).get("run")
            if isinstance(context_run, Mapping):
                clearance = context_run.get("boss_clearance")
                if scalar is None:
                    scalar = context_run.get("bosses_cleared")
        declared = (clearance.get("count") if isinstance(clearance, Mapping) else None)
        count = _confirmed_boss_count(clearance, scalar)
        if (count or declared is not None or scalar is not None
                or isinstance(clearance, (Mapping, list, tuple))) and declared is None:
            # Canonical derived fact: a count witness that the GPU bridge can
            # read by path text even when the producer omitted an explicit
            # count leaf.
            self._add_contract_extension(
                None, "$.run.content.boss_clearance.count", count)
        for boss in _as_list(content.get("bosses")):
            if not isinstance(boss, dict):
                continue
            self.run_bosses.append({
                "def": boss.get("definition_id"),
                "order": boss.get("order"),
                "name": boss.get("name"),
            })
            for key in ("definition_id", "order", "name"):
                if key in boss:
                    self.ledger.encode(f"$.run.content.bosses[].{key}",
                                       "run_bosses.def_id" if key == "definition_id" else
                                       ("run_bosses.order_index" if key == "order"
                                        else "run_bosses.name_ref"))

    def _extract_map(self) -> None:
        map_value = self.obs.get("map")
        if not isinstance(map_value, dict):
            return
        content = _as_dict(map_value.get("content")) or map_value
        self._extract_map_content(content, "$.map.content")

    def _extract_map_content(self, content: Mapping[str, Any], path: str) -> None:
        if id(content) in self._map_paths:
            return
        self._map_paths.add(id(content))
        nodes = _as_list(content.get("nodes"))
        if not nodes:
            return
        aliases: list[str] = []
        pending_edges: list[tuple[str, int]] = []
        for _index, node in enumerate(nodes):
            if not isinstance(node, dict):
                aliases.append("")
                continue
            draft = self._entity(node.get("entity_id"), int(EntityKind.NODE), node, 100)
            aliases.append(draft.alias)
            self.map_nodes.append({
                "alias": draft.alias,
                "kind": _map_node_kind(node.get("kind")),
                "x": _tri(node, "x"),
                "y": _tri(node, "y"),
                "floor": _tri(node, "floor"),
                "visited": _flag(node.get("visited")),
                "available": _flag(node.get("available")),
                "text": _node_text(node),
            })
            for key, target in (("kind", "map_nodes.kind"), ("x", "map_nodes.x"),
                                ("y", "map_nodes.y"), ("floor", "map_nodes.floor"),
                                ("visited", "map_nodes.visited"),
                                ("available", "map_nodes.available"),
                                ("name", "map_nodes.text_ref"),
                                ("description", "map_nodes.text_ref")):
                if key in node:
                    self.ledger.encode(f"{path}.nodes[].{key}", target)
            for edge in _as_list(node.get("edges")):
                if not isinstance(edge, dict):
                    continue
                to_entity = edge.get("to_entity_id") or edge.get("entity_id")
                if isinstance(to_entity, str):
                    self.map_edges.append({"from": draft.alias, "to": to_entity,
                                           "kind": _finite_number(edge.get("kind"))})
                    self.ledger.encode(f"{path}.nodes[].edges[].to", "map_edges.to_entity_idx")
                    continue
                if isinstance(edge.get("to"), int):
                    pending_edges.append((draft.alias, int(edge["to"])))
                    self.ledger.encode(f"{path}.nodes[].edges[].to", "map_edges.to_entity_idx")
        for source, destination_index in pending_edges:
            if not 0 <= destination_index < len(aliases) or not aliases[destination_index]:
                raise EncodeError("invalid_map_edge", f"edge target {destination_index} is absent")
            self.map_edges.append({"from": source, "to": aliases[destination_index],
                                   "kind": None})
        current = content.get("current_entity_id") or content.get("current_node_id")
        current_alias: str | None = current if isinstance(current, str) else None
        if current_alias is not None:
            self.ledger.encode(field_path(path, "current_entity_id"), "map.current_entity_idx")
        elif isinstance(content.get("current_position"), int) and \
                0 <= int(content["current_position"]) < len(aliases):
            current_alias = aliases[int(content["current_position"])]
            self.ledger.encode(field_path(path, "current_position"), "map.current_entity_idx")
        boots = content.get("winged_boots_remaining", content.get("winged_boots_uses"))
        self.map_row = {
            "current": current_alias,
            "boots": _tri({"boots": boots}, "boots"),
            "act": _tri(content, "act"),
            "text": _map_text(content),
        }
        for key, target in (("winged_boots_remaining", "map.boots"),
                            ("winged_boots_uses", "map.boots"),
                            ("act", "map.act"),
                            ("name", "map.text_ref"),
                            ("act_name", "map.text_ref")):
            if key in content:
                self.ledger.encode(field_path(path, key), target)

    def _extract_extra_reads(self) -> None:
        reads = _as_list(self.obs.get("extra_reads"))
        for read in reads:
            if not isinstance(read, dict):
                continue
            kind = read.get("kind")
            content = _as_dict(read.get("content"))
            path = "$.extra_reads[].content"
            if kind == "surface_card" and content:
                self._extract_card(content, ViewRole.PREVIEW, path, isolate=True)
            elif kind == "shop_catalog":
                self._extract_shop_content(content, path, offers_key="cards")
            elif kind == "card_removal":
                self._extract_purge(content, path)
            if "kind" in read:
                self.ledger.encode("$.extra_reads[].kind", "extensions")

    def _extract_scene(self) -> None:
        scene = self.obs.get("scene")
        if not isinstance(scene, dict):
            return
        family = _scene_family(scene.get("family"))
        native = scene.get("native_kind")
        content = _as_dict(scene.get("content"))
        surface = _as_dict(content.get("surface"))
        self.scene_row = {
            "family": family,
            "family_ref": 0 if family != int(SceneFamily.OTHER) else self.texts.add(
                scene.get("family")),
            "native": native,
            "text": _scene_text(content),
        }
        for key in ("family", "native_kind"):
            if key in scene:
                self.ledger.encode(f"$.scene.{key}", "scene.family"
                                   if key == "family" else "scene.native_kind_ref")
        if "kind" in surface:
            self.ledger.encode("$.scene.content.surface.kind", "scene.text_ref")
        lower = " ".join(str(part).lower() for part in
                         (scene.get("family"), native, surface.get("kind")) if part)
        if "combat" in lower:
            self._extract_combat(content, "$.scene.content")
        if isinstance(content.get("player"), dict) or isinstance(content.get("enemies"), list):
            self._extract_combat(content, "$.scene.content")
        if "event" in lower or "options" in surface or "abandon_confirmation" in surface:
            self._extract_event(content, surface, "$.scene.content")
        if "shop" in lower or "offers" in surface or "prices" in surface:
            self._extract_shop_content(surface, "$.scene.content.surface")
        if any(token in lower for token in ("selector", "selection", "select")) or \
                "selectable_card_entity_ids" in surface or "selected_card_entity_ids" in surface:
            self._extract_select(content, surface, "$.scene.content")
        if "map" in lower or "nodes" in content:
            self._extract_map_content(content, "$.scene.content")
        self._extract_playable(surface, "$.scene.content.surface")
        self._extract_rewards(surface, "$.scene.content.surface")

    def _extract_playable(self, surface: Mapping[str, Any], path: str) -> None:
        playable = _as_list(surface.get("playable_cards"))
        for item in playable:
            if not isinstance(item, dict):
                continue
            alias = item.get("entity_id")
            if isinstance(alias, str):
                draft = self.drafts.get(alias)
                if draft is None:
                    draft = self._new_draft(alias, int(EntityKind.OTHER))
                self.owner_by_id[id(item)] = draft.alias
                if "can_play" in item:
                    self._entity(alias, int(EntityKind.CARD), item,
                                 _VIEW_PRIORITY[ViewRole.PLAYABLE])
                    self.ledger.encode(f"{path}.playable_cards[].can_play",
                                       "cards.flags")
                targets = item.get("target_entity_ids") or item.get("targets")
                if isinstance(targets, list):
                    for target in targets:
                        if isinstance(target, str):
                            self.targets.append(_Target(draft.alias, target,
                                                        int(TargetFlag.LEGAL_TARGET)
                                                        | int(TargetFlag.PLAYABLE)))
                    self.ledger.encode(f"{path}.playable_cards[].target_entity_ids",
                                       "targets.target_entity_idx")
            if "entity_id" in item:
                self.ledger.drop(f"{path}.playable_cards[].entity_id",
                                 "transport_alias")

    def _extract_rewards(self, surface: Mapping[str, Any], path: str) -> None:
        rewards = _as_list(surface.get("rewards"))
        for reward in rewards:
            if not isinstance(reward, dict):
                continue
            card = reward.get("card")
            if isinstance(card, dict):
                self._extract_card(card, ViewRole.REWARD, f"{path}.rewards[].card",
                               priority=_VIEW_PRIORITY[ViewRole.REWARD])

    def _extract_event(self, content: Mapping[str, Any], surface: Mapping[str, Any],
                       path: str) -> None:
        if id(surface) in self._event_paths:
            return
        self._event_paths.add(id(surface))
        context = _as_dict(content.get("context"))
        event_id = (context.get("event_id") or surface.get("event_definition_id")
                    or surface.get("event_id") or content.get("event_id"))
        options = _as_list(surface.get("options"))
        abandon = _as_dict(surface.get("abandon_confirmation"))
        if not event_id and not options and not abandon:
            return
        name = (context.get("name") or surface.get("event_name")
                or content.get("name"))
        phase = 2 if abandon else 1
        self.event_row = {
            "event": event_id,
            "phase": phase,
            "continued": bool(abandon),
            "name": name,
            "text": _event_text(surface, abandon, context),
        }
        for key, target in (("event_id", "event.event_def_id"),
                            ("kind", "event.text_ref"),
                            ("name", "event.name_ref"),
                            ("description", "event.text_ref")):
            if key in context:
                self.ledger.encode(field_path(path, "context") + f".{key}", target)
        for key, target in (("event_definition_id", "event.event_def_id"),
                            ("event_id", "event.event_def_id"),
                            ("event_name", "event.name_ref"),
                            ("title", "event.name_ref"),
                            ("body", "event.text_ref"),
                            ("description", "event.text_ref")):
            if key in surface:
                self.ledger.encode(field_path(path, "surface") + f".{key}", target)
        if abandon:
            for key, target in (("title", "event.name_ref"), ("body", "event.text_ref")):
                if key in abandon:
                    self.ledger.encode(field_path(path, "surface") + f".abandon_confirmation.{key}",
                                       target)
        for option in options:
            if not isinstance(option, dict):
                continue
            draft = self._entity(option.get("entity_id"), int(EntityKind.OPTION), option, 100)
            self.event_options.append({
                "alias": draft.alias,
                "def": option.get("definition_id"),
                "enabled": _flag(option.get("is_enabled", option.get("enabled", True))),
                "locked": _flag(option.get("is_locked", option.get("locked", False))),
                "consequence": option.get("consequence_definition_id"),
                "continue_phase": bool(option.get("continue_phase")),
                "name": option.get("title") or option.get("name"),
                "text": _option_text(option),
            })
            base = field_path(path, "surface") + ".options[]"
            for key, target in (("title", "event_options.name_ref"),
                                ("name", "event_options.name_ref"),
                                ("description", "event_options.text_ref"),
                                ("is_enabled", "event_options.enabled"),
                                ("enabled", "event_options.enabled"),
                                ("is_locked", "event_options.locked"),
                                ("locked", "event_options.locked"),
                                ("consequence_definition_id", "event_options.consequence_def_id"),
                                ("continue_phase", "event_options.continue_phase")):
                if key in option:
                    self.ledger.encode(f"{base}.{key}", target)

    def _extract_shop_content(self, content: Mapping[str, Any], path: str,
                              *, offers_key: str = "offers") -> None:
        if id(content) in self._shop_paths:
            return
        self._shop_paths.add(id(content))
        if not isinstance(content.get(offers_key), list):
            offers_key = "offers" if isinstance(content.get("offers"), list) else "cards"
        offers = _as_list(content.get(offers_key))
        removal = _as_dict(content.get("card_removal"))
        if not offers and not removal and not isinstance(content.get("purge_cost"), (int, float)):
            return
        available = _flag(content.get("available", True))
        purge_cost = content.get("purge_cost")
        if removal:
            purge_cost = removal.get("cost", removal.get("price", purge_cost))
        self.shop_row = {"purge_cost": _tri({"cost": purge_cost}, "cost"),
                         "available": available,
                         "text": _shop_text(content)}
        if "purge_cost" in content:
            self.ledger.encode(field_path(path, "purge_cost"), "shop.purge_cost")
        for key in ("name", "keeper"):
            if key in content:
                self.ledger.encode(field_path(path, key), "shop.text_ref")
        if available is not None and "available" in content:
            self.ledger.encode(field_path(path, "available"), "shop.available")
        for offer in offers:
            if not isinstance(offer, dict):
                continue
            card_body = _as_dict(offer.get("card"))
            draft = self._entity(offer.get("entity_id") or offer.get("slot_entity_id"),
                                 int(EntityKind.OFFER), offer, _VIEW_PRIORITY[ViewRole.SHOP])
            card_alias: str | None = None
            if card_body:
                card_draft = self._card(card_body.get("entity_id"), card_body,
                                        _VIEW_PRIORITY[ViewRole.SHOP])
                card_alias = card_draft.alias
                self._mark_card_fields(card_body, f"{path}.{offers_key}[].card",
                                       card_draft)
                self.views.append(_View(int(ViewRole.SHOP), card_draft.alias,
                                        self.surface_sequence, None))
                self.surface_sequence += 1
            kind = _offer_kind(offer.get("kind") or offer.get("type")
                               or ("card" if card_body else "other"))
            self.shop_offers.append({
                "alias": draft.alias,
                "card": card_alias,
                "kind": kind,
                "def": offer.get("definition_id"),
                "price": _tri(offer, "price"),
                "stock": _tri(offer, "stock"),
                "purchasable": _flag(offer.get("purchasable",
                                                offer.get("available", True))),
                "text": _offer_text(offer),
            })
            base = f"{path}.{offers_key}[]"
            for key, target in (("price", "shop_offers.price"),
                                ("stock", "shop_offers.stock"),
                                ("purchasable", "shop_offers.purchasable"),
                                ("available", "shop_offers.purchasable"),
                                ("kind", "shop_offers.kind"),
                                ("type", "shop_offers.kind"),
                                ("definition_id", "shop_offers.def_id"),
                                ("label", "shop_offers.text_ref"),
                                ("name", "shop_offers.text_ref"),
                                ("description", "shop_offers.text_ref")):
                if key in offer:
                    self.ledger.encode(f"{base}.{key}", target)
            self.ledger.encode(field_path(path, offers_key), "shop_offers.entity_idx")
        if removal:
            self._extract_purge(removal, field_path(path, "card_removal"))

    def _extract_purge(self, removal: Mapping[str, Any], path: str) -> None:
        draft = self._entity(removal.get("entity_id") or removal.get("slot_entity_id"),
                             int(EntityKind.OFFER), removal, 100)
        self.shop_offers.append({
            "alias": draft.alias,
            "card": None,
            "kind": int(OfferKind.PURGE),
            "def": removal.get("definition_id"),
            "price": _tri(removal, "cost") if "cost" in removal else _tri(removal, "price"),
            "stock": _tri(removal, "stock"),
            "purchasable": _flag(removal.get("purchasable", True)),
            "text": _offer_text(removal),
        })
        for key, target in (("cost", "shop_offers.price"), ("price", "shop_offers.price"),
                            ("stock", "shop_offers.stock")):
            if key in removal:
                self.ledger.encode(field_path(path, key), target)
        if self.shop_row is None:
            cost = removal.get("cost", removal.get("price"))
            self.shop_row = {"purge_cost": _tri({"cost": cost}, "cost"),
                             "available": 1, "text": 0}

    def _extract_select(self, content: Mapping[str, Any], surface: Mapping[str, Any],
                        path: str) -> None:
        if id(surface) in self._event_paths:
            return
        self._event_paths.add(id(surface))
        cards = _as_list(surface.get("cards"))
        selected = [value for value in _as_list(surface.get("selected_card_entity_ids"))
                    if isinstance(value, str)]
        selectable = [value for value in _as_list(surface.get("selectable_card_entity_ids"))
                      if isinstance(value, str)]
        if not cards and not selected and not selectable and \
                not isinstance(surface.get("min_selections"), (int, float)):
            return
        mode = SelectMode.DECK_TRANSFORM if "transform" in str(content.get("surface", {})) \
            or "transform" in str(surface).lower() else SelectMode.CARD_SELECT
        self.select_row = {
            "min": _tri_first(surface, ("min_selections", "minimum", "min")),
            "max": _tri_first(surface, ("max_selections", "maximum", "max")),
            "selected_count": int(surface.get("selected_count", len(selected))),
            "can_confirm": _flag(surface.get("can_confirm", surface.get("confirm", True))),
            "can_skip": _flag(surface.get("can_skip", surface.get("skip", True))),
            "mode": int(mode),
            "text": _select_text(surface),
        }
        if cards:
            self._extract_cards(cards, ViewRole.SELECT, path + ".surface.cards")
        base = field_path(path, "surface")
        for key, target in (("selected_card_entity_ids", "select_candidates.selected"),
                            ("selectable_card_entity_ids", "select_candidates.available"),
                            ("selected_count", "select.selected_count"),
                            ("min_selections", "select.min"),
                            ("max_selections", "select.max"),
                            ("minimum", "select.min"), ("maximum", "select.max"),
                            ("can_confirm", "select.can_confirm"),
                            ("can_skip", "select.can_skip"),
                            ("prompt", "select.text_ref"),
                            ("title", "select.text_ref"),
                            ("description", "select.text_ref")):
            if key in surface:
                self.ledger.encode(f"{base}.{key}", target)
        seen: set[str] = set()
        for index, alias in enumerate(selectable):
            if alias in seen:
                continue
            seen.add(alias)
            draft = self.drafts.get(alias)
            if draft is None:
                draft = self._new_draft(alias, int(EntityKind.REFERENCE_ONLY))
            self.select_candidates.append({
                "alias": draft.alias,
                "selected": 1 if alias in selected else 0,
                "available": 1,
                "order": index,
            })
        for alias in selected:
            if alias in seen:
                continue
            seen.add(alias)
            draft = self.drafts.get(alias)
            if draft is None:
                draft = self._new_draft(alias, int(EntityKind.REFERENCE_ONLY))
            self.select_candidates.append({"alias": draft.alias, "selected": 1,
                                           "available": 0, "order": len(seen) - 1})
        for preview in _as_list(surface.get("preview_options")):
            if not isinstance(preview, dict):
                continue
            before = preview.get("before")
            after = preview.get("after")
            if not isinstance(before, dict) or not isinstance(after, dict):
                continue
            before_draft = self._card(before.get("entity_id"), before,
                                      _VIEW_PRIORITY[ViewRole.PREVIEW])
            after_draft = self._card(after.get("entity_id"), after,
                                     _VIEW_PRIORITY[ViewRole.PREVIEW], isolate=True)
            if after_draft.alias == before_draft.alias:
                continue
            self._mark_card_fields(before, f"{base}.preview_options[].before", before_draft)
            self._mark_card_fields(after, f"{base}.preview_options[].after", after_draft)
            self.views.append(_View(int(ViewRole.PREVIEW), before_draft.alias,
                                    self.surface_sequence, None))
            self.views.append(_View(int(ViewRole.PREVIEW), after_draft.alias,
                                    self.surface_sequence, None))
            self.surface_sequence += 1
            self.targets.append(_Target(before_draft.alias, after_draft.alias,
                                        int(TargetFlag.LEGAL_TARGET) | 4))
            self.ledger.encode(f"{base}.preview_options[].before", "views.entity_idx")
            self.ledger.encode(f"{base}.preview_options[].after", "targets.target_entity_idx")

    def _intent_history_features(self, alias: object, history: object) -> None:
        """Derive bounded per-enemy intent-history summary/slot facts.

        The history entries are rendered public intents (no native move id).  A
        deterministic digest of each entry keeps a label-only change visible to
        the model while the slot order preserves publication order.
        """
        if not isinstance(alias, str) or alias not in self.drafts:
            return
        if alias in self._intent_history_owners:
            return
        entries = [entry for entry in _as_list(history) if isinstance(entry, Mapping)]
        if not entries:
            return
        self._intent_history_owners.add(alias)
        recent = entries[-4:]
        for index, intent in enumerate(recent):
            public_intent = _strip_private(intent)
            if public_intent is _DROP_PRIVATE:
                public_intent = {}
            signature = int.from_bytes(
                hashlib.sha256(_canonical_json(public_intent)).digest()[:3],
                "big")
            self._add_contract_extension(
                alias, f"{_INTENT_HISTORY_PATH}.slot{index}.kind",
                _intent_kind_code(intent))
            self._add_contract_extension(
                alias, f"{_INTENT_HISTORY_PATH}.slot{index}.signature", signature)
        self._add_contract_extension(alias, f"{_INTENT_HISTORY_PATH}.length", len(entries))
        self._add_contract_extension(
            alias, f"{_INTENT_HISTORY_PATH}.attack_count",
            sum(1 for intent in entries if _intent_kind_code(intent) == 1))

    def _extract_combat(self, content: Mapping[str, Any], path: str) -> None:
        if id(content) in self._combat_paths:
            return
        self._combat_paths.add(id(content))
        surface = _as_dict(content.get("surface"))
        player = _as_dict(content.get("player"))
        context = _as_dict(content.get("context"))
        enemies = _as_list(content.get("enemies")) or _as_list(surface.get("enemies"))
        orbs = _as_list(content.get("orbs")) or _as_list(surface.get("orbs"))
        companions = _as_list(content.get("companions")) or _as_list(surface.get("companions"))
        if not player and not enemies and not orbs and not companions and \
                not any(key in content for key in ("round", "round_number", "turn",
                                                   "turn_number", "energy", "stars")):
            for enemy in _as_list(context.get("enemies")):
                if isinstance(enemy, dict):
                    self._intent_history_features(enemy.get("entity_id"),
                                                  enemy.get("intent_history"))
            return
        player_alias: str | None = None
        if player:
            draft = self._entity(player.get("entity_id"), int(EntityKind.PLAYER), player, 90)
            player_alias = draft.alias
            for key, target in (("hp", "combat.hp"), ("max_hp", "combat.max_hp"),
                                ("block", "combat.block"), ("energy", "combat.energy"),
                                ("stars", "combat.stars")):
                if key in player:
                    self.ledger.encode(field_path(path, "player") + f".{key}", target)
            self._extract_statuses(draft.alias, player.get("statuses"),
                                   field_path(path, "player") + ".statuses")
        elif any(key in content for key in ("round", "round_number", "turn", "turn_number",
                                            "energy", "stars")):
            draft = self._new_synthetic(int(EntityKind.PLAYER), {}, 20)
            player_alias = draft.alias
        if player_alias is not None:
            self.combat_row = {
                "alias": player_alias,
                "round": _tri_first(content, ("round", "round_number")),
                "turn": _tri_first(content, ("turn", "turn_number")),
                "energy": (_tri_first(player, ("energy",)) if "energy" in player
                           else _tri_first(content, ("energy",))),
                "stars": (_tri_first(player, ("stars",)) if "stars" in player
                          else _tri_first(content, ("stars",))),
                "hp": _tri(player, "hp"),
                "max_hp": _tri(player, "max_hp"),
                "block": _tri(player, "block"),
            }
            for key, target in (("round", "combat.round"), ("round_number", "combat.round"),
                                ("turn", "combat.turn"), ("turn_number", "combat.turn"),
                                ("energy", "combat.energy"), ("stars", "combat.stars")):
                holder = content if key in content else (player if key in player else None)
                if holder is not None:
                    base = field_path(path, "player") if holder is player else path
                    self.ledger.encode(f"{base}.{key}", target)
        for enemy in enemies:
            if not isinstance(enemy, dict):
                continue
            draft = self._entity(enemy.get("entity_id"), int(EntityKind.ENEMY), enemy, 90)
            intent = _as_dict(enemy.get("intent"))
            incoming = intent.get("damage", enemy.get("incoming_damage"))
            incoming_hits = intent.get("hits", enemy.get("incoming_hits"))
            self.enemies.append({
                "alias": draft.alias,
                "def": enemy.get("definition_id"),
                "hp": _tri(enemy, "hp"),
                "max_hp": _tri(enemy, "max_hp"),
                "block": _tri(enemy, "block"),
                "intent_kind": _intent_kind(intent.get("kind") or intent.get("type")
                                            or enemy.get("intent_kind")),
                "intent_def": intent.get("definition_id") or intent.get("name"),
                "incoming": _tri({"value": incoming}, "value"),
                "incoming_hits": _tri({"value": incoming_hits}, "value"),
                "name": enemy.get("name"),
                "text": _enemy_text(enemy, intent),
            })
            self._intent_history_features(draft.alias, enemy.get("intent_history"))
            base = f"{path}.enemies[]"
            for key, target in (("definition_id", "enemies.def_id"), ("hp", "enemies.hp"),
                                ("max_hp", "enemies.max_hp"), ("block", "enemies.block"),
                                ("name", "enemies.name_ref"),
                                ("description", "enemies.text_ref")):
                if key in enemy:
                    self.ledger.encode(f"{base}.{key}", target)
            for key, target in (("kind", "enemies.intent_kind"),
                                ("type", "enemies.intent_kind"),
                                ("damage", "enemies.incoming"),
                                ("hits", "enemies.incoming"),
                                ("definition_id", "enemies.intent_def_id"),
                                ("name", "enemies.intent_def_id"),
                                ("description", "enemies.text_ref")):
                if key in intent:
                    self.ledger.encode(f"{base}.intent.{key}", target)
            self._extract_statuses(draft.alias, enemy.get("statuses"),
                                   f"{base}.statuses")
        for enemy in _as_list(context.get("enemies")):
            if not isinstance(enemy, dict):
                continue
            self._intent_history_features(enemy.get("entity_id"),
                                          enemy.get("intent_history"))
        for orb in orbs:
            if not isinstance(orb, dict):
                continue
            draft = self._entity(orb.get("entity_id"), int(EntityKind.ORB), orb, 90)
            self.orbs.append({
                "alias": draft.alias, "def": orb.get("definition_id"),
                "passive": _tri(orb, "passive"), "evoke": _tri(orb, "evoke"),
                "text": _orb_text(orb),
            })
            for key, target in (("definition_id", "orbs.def_id"),
                                ("passive", "orbs.passive"), ("evoke", "orbs.evoke"),
                                ("name", "orbs.text_ref"), ("description", "orbs.text_ref")):
                if key in orb:
                    self.ledger.encode(f"{path}.orbs[].{key}", target)
        for companion in companions:
            if not isinstance(companion, dict):
                continue
            draft = self._entity(companion.get("entity_id"),
                                 int(EntityKind.COMPANION), companion, 90)
            self.companions.append({
                "alias": draft.alias, "def": companion.get("definition_id"),
                "hp": _tri(companion, "hp"), "block": _tri(companion, "block"),
                "text": _companion_text(companion),
            })
            for key, target in (("definition_id", "companions.def_id"),
                                ("hp", "companions.hp"), ("block", "companions.block"),
                                ("name", "companions.text_ref"),
                                ("description", "companions.text_ref")):
                if key in companion:
                    self.ledger.encode(f"{path}.companions[].{key}", target)

    def _extract_statuses(self, owner: str, statuses: object, path: str) -> None:
        for status in _as_list(statuses):
            if not isinstance(status, dict):
                continue
            identifier = status.get("definition_id") or status.get("name")
            stacks = _tri_first(status, ("stacks", "amount", "value"))
            status_key = (owner, str(identifier), stacks[0], int(round(stacks[1])))
            if status_key in self._status_keys:
                continue
            self._status_keys.add(status_key)
            self.statuses.append({
                "owner": owner, "def": identifier,
                "stacks": stacks,
                "text": _status_text(status),
            })
            for field_name, target in (("definition_id", "statuses.def_id"),
                                       ("name", "statuses.def_id"),
                                       ("stacks", "statuses.stacks"),
                                       ("amount", "statuses.stacks"),
                                       ("value", "statuses.stacks"),
                                       ("description", "statuses.text_ref")):
                if field_name in status:
                    self.ledger.encode(f"{path}[]" + f".{field_name}", target)

    def _extract_root_combat(self) -> None:
        combat = self.obs.get("combat")
        if isinstance(combat, dict):
            content = _as_dict(combat.get("content")) or combat
            self._extract_combat(content, "$.combat.content")

    # -- action catalog --------------------------------------------------
    def _extract_catalog(self) -> None:
        catalog = self.obs["catalog"]
        if not catalog:
            self.ledger.encode("$.catalog", "actions")
        for _index, entry in enumerate(catalog):
            path = "$.catalog[]"
            kind = _text(entry.get("kind")) or ""
            label = _text(entry.get("label")) or ""
            mapped = _flag(entry.get("mapped"))
            operands: list[tuple[int, str]] = []
            previews: list[dict[str, Any]] = []
            extra: dict[str, Any] = {}
            for key, value in entry.items():
                key_path = field_path(path, key)
                if key == "choice_id":
                    self.ledger.drop(key_path, "binding_only")
                    continue
                if is_private_key(key):
                    self._drop_tree(value, key_path, "hidden_private_state")
                    continue
                if key == "kind":
                    self.ledger.encode(key_path, "actions.kind_id")
                    continue
                if key == "label":
                    self.ledger.encode(key_path, "actions.label_ref")
                    continue
                if key in ("mapped", "available", "enabled"):
                    self.ledger.encode(key_path, "actions.mapped" if key == "mapped"
                                       else "actions.extra_ref")
                    if key != "mapped":
                        extra[key] = value
                    continue
                role = _operand_role(key)
                if role is not None:
                    self._add_operand(role, value, key_path, operands, extra)
                    continue
                if key in ("previews", "target_previews", "preview"):
                    self._add_previews(value, key_path, previews, extra)
                    continue
                if key in ("targets", "target_ids", "target_entity_ids",
                           "target_entity_refs"):
                    self._add_target_list(value, key_path, operands, previews, extra)
                    continue
                extra[key] = value
                self._mark_tree(value, key_path, "actions.extra_ref")
            self.actions.append(_Action(kind=kind, label=label, mapped=mapped,
                                        operands=operands, previews=previews, extra=extra))

    def _add_operand(self, role: int, value: Any, path: str,
                     operands: list[tuple[int, str]],
                     extra: dict[str, Any] | None = None) -> None:
        if value is None:
            self.ledger.encode(path, "operands")
            return
        if isinstance(value, str):
            draft = self.drafts.get(value)
            if draft is None:
                draft = self._new_draft(value, int(EntityKind.REFERENCE_ONLY))
            operands.append((role, draft.alias))
            self.ledger.encode(path, "operands.entity_idx")
            return
        if isinstance(value, dict) and isinstance(value.get("entity_id"), str):
            draft = self._entity(value["entity_id"], int(EntityKind.OTHER), value, 20)
            operands.append((role, draft.alias))
            self.ledger.encode(path, "operands.entity_idx")
            return
        if isinstance(value, list):
            for element in value:
                self._add_operand(role, element, path + "[]", operands, extra)
            return
        if extra is not None:
            extra.setdefault("operand_extras", []).append(
                _public_view(value, self.aliases))
        self._mark_tree(value, path, "actions.extra_ref")

    def _add_target_list(self, value: Any, path: str,
                         operands: list[tuple[int, str]],
                         previews: list[dict[str, Any]],
                         extra: dict[str, Any] | None = None) -> None:
        for element in _as_list(value):
            if not isinstance(element, str):
                if extra is not None:
                    extra.setdefault("target_extras", []).append(
                        _public_view(element, self.aliases))
                continue
            draft = self.drafts.get(element)
            if draft is None:
                draft = self._new_draft(element, int(EntityKind.REFERENCE_ONLY))
            operands.append((int(OperandRole.TARGET), draft.alias))
            previews.append({"target": draft.alias, "damage": (int(TriState.MISSING), 0.0),
                             "block": (int(TriState.MISSING), 0.0),
                             "flags": int(TargetFlag.LEGAL_TARGET)})
        self._mark_tree(value, path, "operands.entity_idx")

    def _add_previews(self, value: Any, path: str,
                      previews: list[dict[str, Any]],
                      extra: dict[str, Any] | None = None) -> None:
        for _index, item in enumerate(_as_list(value)):
            if not isinstance(item, dict):
                continue
            target = (item.get("target_entity_id") or item.get("target")
                      or item.get("entity_id") or item.get("subject_entity_id"))
            alias: str | None = None
            if isinstance(target, str):
                draft = self.drafts.get(target)
                if draft is None:
                    draft = self._new_draft(target, int(EntityKind.REFERENCE_ONLY))
                alias = draft.alias
            damage = _tri(item, "damage")
            block = _tri(item, "block")
            flags = int(_finite_number(item.get("flags")) or 0)
            previews.append({"target": alias, "damage": damage, "block": block,
                             "flags": flags})
            base = path + "[]"
            for key in ("target_entity_id", "target", "entity_id", "subject_entity_id",
                        "damage", "block", "flags"):
                if key in item:
                    self.ledger.encode(f"{base}.{key}", "previews")
            for key, item_value in item.items():
                if key in ("target_entity_id", "target", "entity_id", "subject_entity_id",
                           "damage", "block", "flags"):
                    continue
                if extra is not None:
                    extra.setdefault("preview_extras", []).append(
                        {"index": _index, "field": key,
                         "value": _public_view(item_value, self.aliases)})
                self._mark_tree(item_value, f"{base}.{key}", "actions.extra_ref")
        self.ledger.encode(path, "actions.preview_count")

    def _mark_tree(self, value: Any, path: str, target: str) -> None:
        for leaf in leaf_paths(value, path):
            self.ledger.encode(leaf, target)

    # -- finalization ----------------------------------------------------
    def _finalize_entities(self) -> None:
        drafts = list(self.drafts.values())
        for draft in drafts:
            draft.canonical, draft.public_key = self._identity(draft)
            draft.merged = self._merged(draft) if draft.records else {}
        drafts.sort(key=lambda item: (item.kind, item.public_key, item.canonical,
                                      item.sequence))
        for index, draft in enumerate(drafts):
            if index > 0xFFFF:
                raise EncodeError("entity_overflow", "entity table exceeds u16")
            draft.entity_idx = index
        self._drafts_sorted = drafts

    def _cards(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for draft in self._drafts_sorted:
            if draft.kind != int(EntityKind.CARD):
                continue
            rows.append(self._card_row(draft))
        return rows

    def _card_row(self, draft: _Draft) -> dict[str, Any]:
        record = draft.merged or {}
        identifier = record.get("definition_id")
        def_id = self.vocab.def_id("card", identifier)
        static = self.vocab.static_text("card", def_id)
        name = _text(record.get("name"))
        description = _text(record.get("description"))
        body: dict[str, Any] = {}
        if description is not None and not (static is not None and description == static[1]):
            body["description"] = description
        reason = _text(record.get("unplayable_reason"))
        if reason:
            body["unplayable_reason"] = reason
        cost_state, cost = _cost(record)
        if cost_state != int(TriState.VALUE) and "cost" in record:
            body["cost"] = record.get("cost")
        keywords = record.get("keywords")
        flags = 0
        if isinstance(keywords, list):
            for keyword in keywords:
                name_value = _text(keyword.get("name")) if isinstance(keyword, dict) else None
                mapped = _keyword_flag(name_value)
                if mapped:
                    flags |= mapped
                elif isinstance(keyword, dict):
                    body.setdefault("keywords", []).append(keyword)
        if _flag(record.get("is_selected")):
            flags |= int(CardFlag.SELECTED)
        if "can_play" in record:
            flags |= int(CardFlag.PLAYABLE) if _flag(record["can_play"]) else \
                int(CardFlag.UNPLAYABLE)
        if _flag(record.get("afflicted")) or _flag(record.get("is_afflicted")) \
                or isinstance(record.get("affliction"), dict):
            flags |= int(CardFlag.AFFLICTED)
        enchantment = _as_dict(record.get("existing_enchantment")) or \
            _as_dict(record.get("enchantment"))
        if enchantment:
            for key in ("name", "description"):
                if _text(enchantment.get(key)):
                    body[f"enchantment_{key}"] = enchantment[key]
        enchant_def = enchantment.get("definition_id") if enchantment else None
        enchant_id = self.vocab.def_id("enchant", enchant_def)
        if enchantment:
            flags |= int(CardFlag.HAS_ENCHANT)
        enchant_state, enchant_amount = _tri(enchantment, "amount")
        if enchantment and "amount" not in enchantment:
            enchant_state = int(TriState.NOT_APPLICABLE)
        damage_state, damage = _tri(record, "damage")
        block_state, block = _tri(record, "block")
        hits_state, hits = _tri_int(record, "hits")
        upgraded = 1 if _flag(record.get("is_upgraded", record.get("upgraded"))) else 0
        name_ref = 0 if (static is not None and name == static[0]) else self.texts.add(name)
        return {
            "entity_idx": draft.entity_idx,
            "public_key": draft.public_key,
            "def_id": def_id,
            "def_known": 1 if self.vocab.is_known("card", def_id) else 0,
            "upgraded": upgraded,
            "flags": flags,
            "cost_state": cost_state,
            "cost": cost,
            "damage_state": damage_state,
            "damage": damage,
            "block_state": block_state,
            "block": block,
            "hits_state": hits_state,
            "hits": hits,
            "enchant_def_id": enchant_id,
            "enchant_known": 1 if self.vocab.is_known("enchant", enchant_id) else 0,
            "enchant_amount_state": enchant_state,
            "enchant_amount": _i16(enchant_amount),
            "name_ref": name_ref,
            "text_ref": self.texts.json(body),
        }

    def _enemies_rows(self) -> list[dict[str, Any]]:
        rows = []
        for item in self.enemies:
            draft = self.drafts[item["alias"]]
            record = draft.merged or {}
            def_id = self.vocab.def_id("enemy", item["def"])
            intent_id = self.vocab.def_id("intent", item["intent_def"])
            rows.append({
                "entity_idx": draft.entity_idx,
                "public_key": draft.public_key,
                "def_id": def_id,
                "def_known": 1 if self.vocab.is_known("enemy", def_id) else 0,
                "hp_state": item["hp"][0], "hp": _i16(item["hp"][1]),
                "max_hp_state": item["max_hp"][0], "max_hp": _i16(item["max_hp"][1]),
                "block_state": item["block"][0], "block": _i16(item["block"][1]),
                "intent_kind": item["intent_kind"],
                "intent_def_id": intent_id,
                "intent_known": 1 if self.vocab.is_known("intent", intent_id) else 0,
                "incoming_state": item["incoming"][0],
                "incoming": float(item["incoming"][1]),
                "incoming_hits_state": item["incoming_hits"][0],
                "incoming_hits": _i16(item["incoming_hits"][1]),
                "name_ref": self.texts.add(item["name"]),
                "text_ref": self.texts.json(_merge_text(item["text"], record)),
            })
        return rows

    def _player_rows(self) -> list[dict[str, Any]]:
        if self.player_row is None:
            return []
        row = self.player_row
        draft = self.drafts[row["alias"]]
        record = draft.merged or {}
        return [{
            "entity_idx": draft.entity_idx,
            "public_key": draft.public_key,
            "character_def_id": self.vocab.def_id("character", row["character"]),
            "character_known": 1 if self.vocab.is_known(
                "character", self.vocab.def_id("character", row["character"])) else 0,
            "hp_state": row["hp"][0], "hp": _i16(row["hp"][1]),
            "max_hp_state": row["max_hp"][0], "max_hp": _i16(row["max_hp"][1]),
            "gold_state": row["gold"][0], "gold": _i32(row["gold"][1]),
            "max_potions_state": row["max_potions"][0],
            "max_potions": _u8(row["max_potions"][1]),
            "name_ref": self.texts.add(row["name"]),
            "text_ref": self.texts.json(_merge_text(row["text"], record)),
        }]

    def _combat_rows(self) -> list[dict[str, Any]]:
        if self.combat_row is None:
            return []
        row = self.combat_row
        draft = self.drafts[row["alias"]]
        return [{
            "entity_idx": draft.entity_idx,
            "round_state": row["round"][0], "round": _i16(row["round"][1]),
            "turn_state": row["turn"][0], "turn": _i16(row["turn"][1]),
            "energy_state": row["energy"][0], "energy": _i16(row["energy"][1]),
            "stars_state": row["stars"][0], "stars": _i16(row["stars"][1]),
            "hp_state": row["hp"][0], "hp": _i16(row["hp"][1]),
            "max_hp_state": row["max_hp"][0], "max_hp": _i16(row["max_hp"][1]),
            "block_state": row["block"][0], "block": _i16(row["block"][1]),
        }]

    def _status_rows(self) -> list[dict[str, Any]]:
        rows = []
        for item in self.statuses:
            owner = self.drafts[item["owner"]]
            def_id = self.vocab.def_id("status", item["def"])
            rows.append({
                "owner_entity_idx": owner.entity_idx,
                "def_id": def_id,
                "def_known": 1 if self.vocab.is_known("status", def_id) else 0,
                "stacks_state": item["stacks"][0], "stacks": _i16(item["stacks"][1]),
                "text_ref": self.texts.json(item["text"]),
            })
        return rows

    def _orb_rows(self) -> list[dict[str, Any]]:
        return [{
            "entity_idx": self.drafts[item["alias"]].entity_idx,
            "public_key": self.drafts[item["alias"]].public_key,
            "def_id": self.vocab.def_id("orb", item["def"]),
            "def_known": 1 if self.vocab.is_known(
                "orb", self.vocab.def_id("orb", item["def"])) else 0,
            "passive_state": item["passive"][0], "passive": _i16(item["passive"][1]),
            "evoke_state": item["evoke"][0], "evoke": _i16(item["evoke"][1]),
            "text_ref": self.texts.json(item["text"]),
        } for item in self.orbs]

    def _companion_rows(self) -> list[dict[str, Any]]:
        return [{
            "entity_idx": self.drafts[item["alias"]].entity_idx,
            "public_key": self.drafts[item["alias"]].public_key,
            "def_id": self.vocab.def_id("companion", item["def"]),
            "def_known": 1 if self.vocab.is_known(
                "companion", self.vocab.def_id("companion", item["def"])) else 0,
            "hp_state": item["hp"][0], "hp": _i16(item["hp"][1]),
            "block_state": item["block"][0], "block": _i16(item["block"][1]),
            "text_ref": self.texts.json(item["text"]),
        } for item in self.companions]

    def _relic_rows(self) -> list[dict[str, Any]]:
        return [{
            "entity_idx": self.drafts[item["alias"]].entity_idx,
            "public_key": self.drafts[item["alias"]].public_key,
            "def_id": self.vocab.def_id("relic", item["def"]),
            "def_known": 1 if self.vocab.is_known(
                "relic", self.vocab.def_id("relic", item["def"])) else 0,
            "counter_state": item["counter"][0], "counter": _i16(item["counter"][1]),
            "text_ref": self.texts.json(item["text"]),
        } for item in self.relics]

    def _potion_rows(self) -> list[dict[str, Any]]:
        return [{
            "entity_idx": self.drafts[item["alias"]].entity_idx,
            "public_key": self.drafts[item["alias"]].public_key,
            "def_id": self.vocab.def_id("potion", item["def"]),
            "def_known": 1 if self.vocab.is_known(
                "potion", self.vocab.def_id("potion", item["def"])) else 0,
            "slot_state": item["slot"][0], "slot": _u8(item["slot"][1]),
            "charges_state": item["charges"][0], "charges": _i16(item["charges"][1]),
            "text_ref": self.texts.json(item["text"]),
        } for item in self.potions]

    def _run_rows(self) -> list[dict[str, Any]]:
        if self.run_row is None:
            return []
        row = self.run_row
        def_id = self.vocab.def_id("event", row["act_def"])
        return [{
            "act_state": row["act"][0], "act": _u8(row["act"][1]),
            "floor_state": row["floor"][0], "floor": _i16(row["floor"][1]),
            "ascension_state": row["ascension"][0], "ascension": _u8(row["ascension"][1]),
            "act_def_id": def_id,
            "act_known": 1 if self.vocab.is_known("event", def_id) else 0,
            "name_ref": self.texts.add(row["name"]),
            "text_ref": self.texts.json(row["text"]),
        }]

    def _run_boss_rows(self) -> list[dict[str, Any]]:
        rows = []
        for boss in self.run_bosses:
            def_id = self.vocab.def_id("enemy", boss["def"])
            rows.append({
                "def_id": def_id,
                "def_known": 1 if self.vocab.is_known("enemy", def_id) else 0,
                "order_index": _u8(boss["order"] or 0),
                "name_ref": self.texts.add(boss["name"]),
            })
        return rows

    def _shop_rows(self) -> list[dict[str, Any]]:
        if self.shop_row is None:
            return []
        return [{
            "purge_cost_state": self.shop_row["purge_cost"][0],
            "purge_cost": _i32(self.shop_row["purge_cost"][1]),
            "available": int(bool(self.shop_row["available"])),
            "text_ref": self.texts.json(self.shop_row["text"]),
        }]

    def _shop_offer_rows(self) -> list[dict[str, Any]]:
        rows = []
        for offer in self.shop_offers:
            draft = self.drafts[offer["alias"]]
            namespace = {int(OfferKind.CARD): "card",
                         int(OfferKind.RELIC): "relic",
                         int(OfferKind.POTION): "potion"}.get(offer["kind"])
            def_id = (self.vocab.def_id(namespace, offer.get("def"))
                      if namespace is not None else 0)
            rows.append({
                "entity_idx": draft.entity_idx,
                "card_entity_idx": (self._resolve_optional(offer["card"])
                                    if offer["card"] else wire.NONE_ENTITY),
                "kind": offer["kind"],
                "def_id": def_id,
                "def_known": (1 if namespace is not None
                              and self.vocab.is_known(namespace, def_id) else 0),
                "price_state": offer["price"][0], "price": _i32(offer["price"][1]),
                "stock_state": offer["stock"][0], "stock": _i16(offer["stock"][1]),
                "purchasable": int(bool(offer["purchasable"])),
                "text_ref": self.texts.json(offer["text"]),
            })
        return rows

    def _event_rows(self) -> list[dict[str, Any]]:
        if self.event_row is None:
            return []
        row = self.event_row
        def_id = self.vocab.def_id("event", row["event"])
        return [{
            "event_def_id": def_id,
            "def_known": 1 if self.vocab.is_known("event", def_id) else 0,
            "phase": int(row["phase"]),
            "continued": int(bool(row["continued"])),
            "name_ref": self.texts.add(row["name"]),
            "text_ref": self.texts.json(row["text"]),
        }]

    def _event_option_rows(self) -> list[dict[str, Any]]:
        rows = []
        for option in self.event_options:
            draft = self.drafts[option["alias"]]
            def_id = self.vocab.def_id("option", option["def"])
            consequence = self.vocab.def_id("event", option["consequence"])
            rows.append({
                "entity_idx": draft.entity_idx,
                "def_id": def_id,
                "def_known": 1 if self.vocab.is_known("option", def_id) else 0,
                "enabled": int(bool(option["enabled"])),
                "locked": int(bool(option["locked"])),
                "consequence_def_id": consequence,
                "continue_phase": int(bool(option["continue_phase"])),
                "name_ref": self.texts.add(option["name"]),
                "text_ref": self.texts.json(option["text"]),
            })
        return rows

    def _select_rows(self) -> list[dict[str, Any]]:
        if self.select_row is None:
            return []
        row = self.select_row
        return [{
            "min_state": row["min"][0], "min": _u16(row["min"][1]),
            "max_state": row["max"][0], "max": _u16(row["max"][1]),
            "selected_count": min(int(row["selected_count"]), 0xFFFF),
            "can_confirm": int(bool(row["can_confirm"])),
            "can_skip": int(bool(row["can_skip"])),
            "mode": row["mode"],
            "text_ref": self.texts.json(row["text"]),
        }]

    def _select_candidate_rows(self) -> list[dict[str, Any]]:
        rows = []
        ordered = sorted(self.select_candidates, key=lambda item: item["order"])
        for index, candidate in enumerate(ordered):
            rows.append({
                "entity_idx": self._resolve(candidate["alias"]),
                "selected": candidate["selected"],
                "available": candidate["available"],
                "order_index": index,
            })
        return rows

    def _map_rows(self) -> list[dict[str, Any]]:
        if self.map_row is None:
            return []
        return [{
            "current_entity_idx": self._resolve_optional(self.map_row["current"]),
            "boots_state": self.map_row["boots"][0],
            "boots": _u8(self.map_row["boots"][1]),
            "act_state": self.map_row["act"][0], "act": _u8(self.map_row["act"][1]),
            "text_ref": self.texts.json(self.map_row["text"]),
        }]

    def _map_node_rows(self) -> list[dict[str, Any]]:
        rows = []
        for node in self.map_nodes:
            draft = self.drafts[node["alias"]]
            rows.append({
                "entity_idx": draft.entity_idx, "public_key": draft.public_key,
                "kind": node["kind"],
                "x_state": node["x"][0], "x": _i16(node["x"][1]),
                "y_state": node["y"][0], "y": _i16(node["y"][1]),
                "floor_state": node["floor"][0], "floor": _i16(node["floor"][1]),
                "visited": int(bool(node["visited"])),
                "available": int(bool(node["available"])),
                "text_ref": self.texts.json(node["text"]),
            })
        return rows

    def _map_edge_rows(self) -> list[dict[str, Any]]:
        rows = []
        for edge in self.map_edges:
            rows.append({"from_entity_idx": self.drafts[edge["from"]].entity_idx,
                         "to_entity_idx": self.drafts[edge["to"]].entity_idx,
                         "kind": _u8(edge["kind"] or 0)})
        rows.sort(key=lambda row: (row["from_entity_idx"], row["to_entity_idx"], row["kind"]))
        return rows

    def _object_rows(self) -> list[dict[str, Any]]:
        rows = []
        for draft in self._drafts_sorted:
            if draft.kind not in (int(EntityKind.OTHER), int(EntityKind.REFERENCE_ONLY)):
                continue
            record = draft.merged or {}
            rows.append({
                "entity_idx": draft.entity_idx,
                "public_key": draft.public_key,
                "name_ref": self.texts.add(record.get("name")),
                "text_ref": self.texts.json(_object_text(record)),
            })
        return rows

    def _view_rows(self) -> list[dict[str, Any]]:
        grouped: dict[int, list[_View]] = {}
        for view in self.views:
            grouped.setdefault(view.role, []).append(view)
        rows: list[dict[str, Any]] = []
        for role_value in sorted(grouped):
            role = ViewRole(role_value)
            entries = grouped[role_value]
            if role.ordered:
                entries.sort(key=lambda item: (item.sequence, item.position
                                               if item.position is not None else 0))
            else:
                entries.sort(key=lambda item: (self.drafts[item.alias].public_key,
                                               self.drafts[item.alias].canonical,
                                               item.sequence))
            if len(entries) > 0xFFFF:
                raise EncodeError("view_overflow", "view exceeds u16")
            for order, entry in enumerate(entries):
                rows.append({"role": role_value, "entity_idx": self._resolve(entry.alias),
                             "order_index": order})
        return rows

    def _target_rows(self) -> list[dict[str, Any]]:
        rows = []
        for target in self.targets:
            rows.append({"owner_entity_idx": self.drafts[target.owner].entity_idx,
                         "target_entity_idx": self.drafts[target.target].entity_idx,
                         "flags": target.flags})
        rows.sort(key=lambda row: (row["owner_entity_idx"], row["target_entity_idx"],
                                   row["flags"]))
        return rows

    def _action_rows(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
                                    list[dict[str, Any]]]:
        actions = []
        operands = []
        previews = []
        for action in self.actions:
            kind_id = self.vocab.def_id("action", action.kind)
            kind_ref = 0 if self.vocab.is_known("action", kind_id) else self.texts.add(action.kind)
            actions.append({
                "kind_id": kind_id,
                "kind_known": 1 if self.vocab.is_known("action", kind_id) else 0,
                "mapped": int(bool(action.mapped)),
                "label_ref": self.texts.add(action.label),
                "kind_ref": kind_ref,
                "operand_count": len(action.operands),
                "preview_count": len(action.previews),
                "extra_ref": self.texts.json(_public_view(action.extra, self.aliases)),
            })
            for role, alias in action.operands:
                operands.append({"role": role, "entity_idx": self._resolve(alias)})
            for preview in action.previews:
                target = preview.get("target")
                previews.append({
                    "action_idx": len(actions) - 1,
                    "target_entity_idx": (self._resolve(target) if isinstance(target, str)
                                          else wire.NONE_ENTITY),
                    "damage_state": preview["damage"][0],
                    "damage": float(preview["damage"][1]),
                    "block_state": preview["block"][0],
                    "block": float(preview["block"][1]),
                    "flags": int(preview["flags"]),
                })
        return actions, operands, previews

    # -- coverage / extensions ------------------------------------------
    def _coverage_walk(self) -> None:
        self._walk_coverage(self.obs, "$", None)
        self._assert_catalog_covered()

    def _walk_coverage(self, value: Any, path: str, owner: str | None) -> None:
        if isinstance(value, dict):
            if _is_private_extension_record(value):
                self._drop_tree(value, path, "hidden_private_state")
                return
            entity = value.get("entity_id")
            if isinstance(entity, str) and entity in self.drafts:
                owner = entity
            if id(value) in self.owner_by_id:
                owner = self.owner_by_id[id(value)]
            if not value:
                self._coverage_leaf(path, owner, value)
                return
            for key, item in value.items():
                child = field_path(path, key)
                if path == "$" and key == "catalog":
                    continue
                if path == "$" and key in _PRIVATE_ROOT_KEYS:
                    self._drop_tree(item, child,
                                    "hidden_envelope" if key == "envelope"
                                    else "constant_metadata")
                    continue
                if key == "entity_id":
                    self._drop_tree(item, child, "transport_alias")
                    continue
                if is_private_key(key, path=path):
                    self._drop_tree(item, child, "hidden_private_state")
                    continue
                self._walk_coverage(item, child, owner)
            return
        if isinstance(value, list):
            if not value:
                self._coverage_leaf(path, owner, value)
                return
            for item in value:
                self._walk_coverage(item, path + "[]", owner)
            return
        self._coverage_leaf(path, owner, value)

    def _drop_tree(self, value: Any, path: str, reason: str) -> None:
        for leaf in leaf_paths(value, path):
            self.ledger.drop(leaf, reason)

    def _coverage_leaf(self, path: str, owner: str | None, value: Any) -> None:
        canonical = canonical_path(path)
        entry = self.ledger.entries.get(canonical)
        if entry is not None:
            if entry.dropped_reasons and not entry.encoded_targets:
                # Explicitly dropped for every occurrence (private/meta).
                return
            if entry.encoded_targets != frozenset({"extensions"}):
                # Consumed by a typed table; extension rows are per occurrence.
                return
        self._add_extension(owner, canonical, value)

    def _extension_payload(self, path: str, value: Any) -> tuple[int, int, int]:
        dtype: int
        payload = 0
        text_ref = 0
        if value is None:
            dtype = int(ExtensionDType.NULL)
        elif isinstance(value, bool):
            dtype = int(ExtensionDType.BOOL)
            payload = int(value)
        elif isinstance(value, int):
            dtype = int(ExtensionDType.I64)
            if not -2**63 <= value < 2**63:
                raise EncodeError("number_out_of_range", f"{path} integer is not i64")
            payload = value & 0xFFFFFFFFFFFFFFFF
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise EncodeError("invalid_number", f"{path} is not finite")
            dtype = int(ExtensionDType.F64)
            payload = struct.unpack("<Q", struct.pack("<d", value))[0]
        elif isinstance(value, str):
            if value in self.aliases:
                dtype = int(ExtensionDType.REF)
                payload = self._resolve(value)
            else:
                dtype = int(ExtensionDType.TEXT)
                text_ref = self.texts.add(value)
        elif isinstance(value, (dict, list)) and not value:
            dtype = int(ExtensionDType.EMPTY)
        else:
            dtype = int(ExtensionDType.EMPTY)
        return dtype, payload, text_ref

    def _add_extension(self, owner: str | None, path: str, value: Any) -> None:
        leaf = path.rsplit(".", 1)[-1]
        if (leaf in _BRIDGE_PUBLIC_FACT_LEAVES or "intent_history" in path
                or "boss_clearance" in path or leaf == "bosses_cleared"):
            self._add_contract_extension(owner, path, value)
            return
        field_id = self.vocab.field_id(path)
        field_ref = 0 if field_id else self.texts.add(path)
        dtype, payload, text_ref = self._extension_payload(path, value)
        self.extensions.append(_Extension(owner, field_id, field_ref, dtype, payload, text_ref))
        self.ledger.encode(path, "extensions")

    def _add_contract_extension(self, owner: str | None, path: str, value: Any) -> None:
        """A derived public contract fact that the GPU bridge reads by path text.

        ``field_ref`` is always the literal path (never a registered field id), so
        the assembler can recognise the fact without a live vocabulary object.
        """
        dtype, payload, text_ref = self._extension_payload(path, value)
        self.extensions.append(
            _Extension(owner, 0, self.texts.add(path), dtype, payload, text_ref))
        self.ledger.encode(path, "extensions")

    def _assert_catalog_covered(self) -> None:
        for path in leaf_paths(self.obs["catalog"], "$.catalog"):
            if path not in self.ledger.entries:
                raise EncodeError("catalog_coverage", f"catalog leaf {path} was not accounted")

    # -- row assembly ----------------------------------------------------
    def _build_row(self) -> schema.P1v3Row:
        extension_rows = []
        for extension in self.extensions:
            extension_rows.append({
                "field_id": extension.field_id,
                "field_ref": extension.field_ref,
                "owner_entity_idx": (0 if extension.owner is None
                                     else self.drafts[extension.owner].entity_idx + 1),
                "dtype": extension.dtype,
                "value": extension.value,
                "text_ref": extension.text_ref,
            })
        extension_rows.sort(key=lambda row: (row["owner_entity_idx"], row["field_id"],
                                             row["field_ref"], row["dtype"], row["value"],
                                             row["text_ref"]))
        actions, operands, previews = self._action_rows()
        # Build every table first: each row builder may intern new text.
        tables = {
            "entities": _table(schema.EntityTable, [
                {"entity_kind": draft.kind} for draft in self._drafts_sorted]),
            "cards": _table(schema.CardTable, self._cards()),
            "views": _table(schema.ViewTable, self._view_rows()),
            "scene": _table(schema.SceneTable, [self._scene_row()] if self.scene_row else []),
            "combat": _table(schema.CombatTable, self._combat_rows()),
            "enemies": _table(schema.EnemyTable, self._enemies_rows()),
            "statuses": _table(schema.StatusTable, self._status_rows()),
            "orbs": _table(schema.OrbTable, self._orb_rows()),
            "companions": _table(schema.CompanionTable, self._companion_rows()),
            "player": _table(schema.PlayerTable, self._player_rows()),
            "relics": _table(schema.RelicTable, self._relic_rows()),
            "potions": _table(schema.PotionTable, self._potion_rows()),
            "run": _table(schema.RunTable, self._run_rows()),
            "run_bosses": _table(schema.RunBossTable, self._run_boss_rows()),
            "shop": _table(schema.ShopTable, self._shop_rows()),
            "shop_offers": _table(schema.ShopOfferTable, self._shop_offer_rows()),
            "event": _table(schema.EventTable, self._event_rows()),
            "event_options": _table(schema.EventOptionTable, self._event_option_rows()),
            "select": _table(schema.SelectTable, self._select_rows()),
            "select_candidates": _table(schema.SelectCandidateTable,
                                        self._select_candidate_rows()),
            "map": _table(schema.MapTable, self._map_rows()),
            "map_nodes": _table(schema.MapNodeTable, self._map_node_rows()),
            "map_edges": _table(schema.MapEdgeTable, self._map_edge_rows()),
            "targets": _table(schema.TargetTable, self._target_rows()),
            "actions": _table(schema.ActionTable, actions),
            "operands": _table(schema.OperandTable, operands),
            "previews": _table(schema.PreviewTable, previews),
            "extensions": _table(schema.ExtensionTable, extension_rows),
            "objects": _table(schema.ObjectTable, self._object_rows()),
        }
        texts, remap = self.texts.build_sorted()
        if len(remap) > 1:
            for table_name, column_name in schema.TEXT_REF_COLUMNS:
                array = getattr(tables[table_name], column_name)
                if array.size:
                    array[:] = remap[array]
        return schema.P1v3Row(
            header=schema.Header(vocab_version=self.vocab.version_token),
            texts=texts, **tables)

    def _scene_row(self) -> dict[str, Any]:
        assert self.scene_row is not None
        return {
            "family": self.scene_row["family"],
            "family_ref": self.scene_row["family_ref"],
            "native_kind_ref": self.texts.add(self.scene_row["native"]),
            "text_ref": self.texts.json(self.scene_row["text"]),
        }

    # -- entry point -----------------------------------------------------
    def run(self) -> EncodedP1v3:
        self._discover()
        self._extract()
        self._finalize_entities()
        self._coverage_walk()
        row = self._build_row()
        wire.validate_row(row, self.vocab)
        sealed, raw = wire.seal(row)
        choice_ids = tuple(entry.get("choice_id") if isinstance(entry.get("choice_id"), str)
                           else "" for entry in self.obs["catalog"])
        receipt = P1v3Receipt(
            choice_ids=choice_ids,
            action_kinds=tuple(action.kind for action in self.actions),
            entity_refs=MappingProxyType({draft.alias: draft.entity_idx
                                          for draft in self._drafts_sorted
                                          if not draft.synthetic}),
            schema_hash=schema.SCHEMA_HASH,
            encoder_sha=schema.ENCODER_SHA,
            vocab_version=self.vocab.version_token,
            catalog_sha256=sealed.header.catalog_sha256.hex(),
        )
        return EncodedP1v3(row=sealed, wire=raw, receipt=receipt, coverage=self.ledger)


# -- small value helpers --------------------------------------------------

def _i16(value: float) -> int:
    return _bounded_int(value, -32768, 32767, "i16")


def _u8(value: float) -> int:
    return _bounded_int(value, 0, 255, "u8")


def _u16(value: float) -> int:
    return _bounded_int(value, 0, 65535, "u16")


def _i32(value: float) -> int:
    return _bounded_int(value, -2147483648, 2147483647, "i32")


def _cost(record: Mapping[str, Any]) -> tuple[int, int]:
    if "cost" not in record:
        return int(TriState.MISSING), 0
    value = record["cost"]
    if value is None:
        return int(TriState.NOT_APPLICABLE), 0
    number = _finite_number(value)
    if number is None:
        return int(TriState.NOT_APPLICABLE), 0
    return int(TriState.VALUE), _bounded_int(number, -32768, 32767, "cost")


def _tri_first(record: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[int, float]:
    for key in keys:
        if key in record:
            return _tri(record, key)
    return int(TriState.MISSING), 0.0


def _keyword_flag(name: str | None) -> int:
    if name is None:
        return 0
    return {
        "sly": int(CardFlag.SLY),
        "retain": int(CardFlag.RETAIN),
        "replay": int(CardFlag.REPLAY),
        "afflicted": int(CardFlag.AFFLICTED),
    }.get(name.casefold(), 0)


def _view_role(value: object) -> ViewRole | None:
    if not isinstance(value, str):
        return None
    return {
        "hand": ViewRole.HAND,
        "draw": ViewRole.DRAW,
        "draw_pile": ViewRole.DRAW,
        "discard": ViewRole.DISCARD,
        "discard_pile": ViewRole.DISCARD,
        "exhaust": ViewRole.EXHAUST,
        "exhaust_pile": ViewRole.EXHAUST,
        "deck": ViewRole.DECK,
        "preview": ViewRole.PREVIEW,
        "shop": ViewRole.SHOP,
        "reward": ViewRole.REWARD,
        "select": ViewRole.SELECT,
        "selection": ViewRole.SELECT,
        "usable_potions": ViewRole.USABLE_POTIONS,
        "potions": ViewRole.USABLE_POTIONS,
    }.get(value.casefold())


def _scene_family(value: object) -> int:
    if not isinstance(value, str):
        return int(SceneFamily.OTHER)
    return {
        "combat": SceneFamily.COMBAT,
        "event": SceneFamily.EVENT,
        "shop": SceneFamily.SHOP,
        "selector": SceneFamily.SELECT,
        "select": SceneFamily.SELECT,
        "map": SceneFamily.MAP,
        "reward": SceneFamily.REWARD,
        "rest": SceneFamily.REST,
        "treasure": SceneFamily.TREASURE,
        "boss": SceneFamily.BOSS,
    }.get(value.casefold(), SceneFamily.OTHER)


def _intent_kind(value: object) -> int:
    if not isinstance(value, str):
        return int(IntentKind.NONE)
    return {
        "attack": IntentKind.ATTACK,
        "defend": IntentKind.DEFEND,
        "buff": IntentKind.BUFF,
        "debuff": IntentKind.DEBUFF,
    }.get(value.casefold(), IntentKind.UNKNOWN)


def _offer_kind(value: object) -> int:
    if not isinstance(value, str):
        return int(OfferKind.OTHER)
    return {
        "card": OfferKind.CARD,
        "relic": OfferKind.RELIC,
        "potion": OfferKind.POTION,
        "purge": OfferKind.PURGE,
        "removal": OfferKind.PURGE,
    }.get(value.casefold(), OfferKind.OTHER)


def _map_node_kind(value: object) -> int:
    if not isinstance(value, str):
        return int(MapNodeKind.OTHER)
    return {
        "monster": MapNodeKind.MONSTER,
        "elite": MapNodeKind.ELITE,
        "boss": MapNodeKind.BOSS,
        "rest": MapNodeKind.REST,
        "shop": MapNodeKind.SHOP,
        "treasure": MapNodeKind.TREASURE,
        "event": MapNodeKind.EVENT,
    }.get(value.casefold(), MapNodeKind.UNKNOWN)


def _kind_hint(path: str, value: Mapping[str, Any]) -> int:
    lowered = path.lower()
    if "enem" in lowered or "monster" in lowered:
        return int(EntityKind.ENEMY)
    if "potion" in lowered:
        return int(EntityKind.POTION)
    if "relic" in lowered:
        return int(EntityKind.RELIC)
    if "orb" in lowered:
        return int(EntityKind.ORB)
    if "companion" in lowered:
        return int(EntityKind.COMPANION)
    if "option" in lowered:
        return int(EntityKind.OPTION)
    if "node" in lowered:
        return int(EntityKind.NODE)
    if "offer" in lowered:
        return int(EntityKind.OFFER)
    if "character_definition_id" in value or "max_potion_slots" in value:
        return int(EntityKind.PLAYER)
    if "hp" in value and "max_hp" in value and "character_definition_id" not in value:
        return int(EntityKind.ENEMY)
    if any(key in value for key in ("cost", "is_upgraded", "type", "rarity")):
        return int(EntityKind.CARD)
    if "definition_id" in value and "title" not in value:
        return int(EntityKind.CARD)
    return int(EntityKind.OTHER)


def _operand_role(key: str) -> int | None:
    if key == "subject":
        return int(OperandRole.SUBJECT)
    if key == "target":
        return int(OperandRole.TARGET)
    return {
        "card_entity_id": OperandRole.CARD,
        "card_id": OperandRole.CARD,
        "potion_entity_id": OperandRole.POTION,
        "option_entity_id": OperandRole.OPTION,
        "reward_entity_id": OperandRole.REWARD,
        "offer_entity_id": OperandRole.OFFER,
        "node_entity_id": OperandRole.NODE,
        "enemy_entity_id": OperandRole.ENEMY,
        "orb_entity_id": OperandRole.ORB,
        "player_entity_id": OperandRole.PLAYER,
    }.get(key)


def _public_view(value: Any, aliases: set[str], path: str = "$") -> Any:
    if isinstance(value, dict):
        if _is_private_extension_record(value):
            return {}
        out = {}
        for key, item in value.items():
            if is_private_key(key, path=path) or key in {"choice_id", "entity_id"}:
                continue
            if key in {"schema", "profile", "revision", "envelope"}:
                continue
            if _is_private_extension_record(item):
                continue
            out[key] = _public_view(item, aliases, field_path(path, key))
        return out
    if isinstance(value, list):
        return [_public_view(item, aliases, path + "[]") for item in value
                if not _is_private_extension_record(item)]
    if isinstance(value, str) and value in aliases:
        return "<REF>"
    return value


def _dynamic_text(values: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        if value in (None, "", [], {}):
            continue
        cleaned = _strip_private(value)
        if cleaned is _DROP_PRIVATE or cleaned in (None, "", [], {}):
            continue
        out[key] = cleaned
    return out


def _player_text(content: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"character_name": content.get("character_name")})


def _relic_text(relic: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": relic.get("name"), "description": relic.get("description"),
                          "keywords": relic.get("keywords")})


def _potion_text(potion: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": potion.get("name"),
                          "description": potion.get("description"),
                          "keywords": potion.get("keywords")})


def _run_text(content: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"act_name": content.get("act_name"),
                          "modifiers": _strip_private(content.get("modifiers"))})


def _node_text(node: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": node.get("name"),
                          "description": node.get("description")})


def _map_text(content: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": content.get("name"),
                          "act_name": content.get("act_name")})


def _event_text(surface: Mapping[str, Any], abandon: Mapping[str, Any],
                context: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"title": surface.get("title") or abandon.get("title"),
                          "body": surface.get("body") or abandon.get("body"),
                          "description": surface.get("description"),
                          "context_kind": context.get("kind"),
                          "context_description": context.get("description")})


def _shop_text(content: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": content.get("name"),
                          "keeper": content.get("keeper")})


def _offer_text(offer: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"label": offer.get("label"), "name": offer.get("name"),
                          "description": offer.get("description")})


def _select_text(surface: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"prompt": surface.get("prompt"),
                          "title": surface.get("title"),
                          "description": surface.get("description")})


def _option_text(option: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"description": option.get("description"),
                          "body": option.get("body")})


def _enemy_text(enemy: Mapping[str, Any], intent: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": enemy.get("name"),
                          "description": enemy.get("description"),
                          "intent": {key: intent[key] for key in ("name", "description")
                                     if key in intent}})


def _orb_text(orb: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": orb.get("name"), "description": orb.get("description")})


def _companion_text(companion: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": companion.get("name"),
                          "description": companion.get("description")})


def _status_text(status: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"description": status.get("description")})


def _object_text(record: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"name": record.get("name"),
                          "description": record.get("description"),
                          "label": record.get("label")})


def _merge_text(text: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(text)
    for key in ("name", "description", "label"):
        if key in record and key not in merged:
            merged[key] = record[key]
    return _dynamic_text(merged)


def _scene_text(content: Mapping[str, Any]) -> dict[str, Any]:
    return _dynamic_text({"context": _strip_private(content.get("context")),
                          "kind": _as_dict(content.get("surface")).get("kind")})


def _table(row_type: Any, rows: list[dict[str, Any]]) -> Any:
    columns = row_type.COLUMNS
    if not rows:
        return row_type.empty()
    values: dict[str, np.ndarray] = {}
    for column in columns:
        try:
            column_values = [row[column.name] for row in rows]
        except KeyError as error:
            raise EncodeError("internal_column", f"missing {row_type.__name__}.{column.name}") \
                from error
        values[column.name] = np.asarray(column_values, dtype=column.dtype)
    return row_type(**values)


def encode_observation(observation: Mapping[str, Any], *,
                       vocabulary: Vocabulary,
                       ledger: FieldCoverageLedger | None = None) -> EncodedP1v3:
    """Encode one public observation + catalog into a typed row and wire bytes."""
    return _Encoder(observation, vocabulary, ledger).run()


def encode_batch(observations: Iterable[Mapping[str, Any]], *,
                 vocabulary: Vocabulary,
                 ledger: FieldCoverageLedger | None = None) -> list[EncodedP1v3]:
    return [encode_observation(observation, vocabulary=vocabulary, ledger=ledger)
            for observation in observations]


__all__ = [
    "CoverageEntry",
    "EncodeError",
    "EncodedP1v3",
    "FieldCoverageLedger",
    "P1v3Receipt",
    "canonical_path",
    "encode_batch",
    "encode_observation",
    "field_path",
    "is_private_key",
    "leaf_paths",
]
