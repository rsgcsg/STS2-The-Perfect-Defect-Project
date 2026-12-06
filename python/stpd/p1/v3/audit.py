"""Semantic, fairness and permutation audits for ``stpd/p1-v3-wire-1``.

Four gates:

* :func:`audit_field_coverage` -- every public leaf path is encoded or explicitly
  dropped.  No silent field loss.
* :func:`audit_hidden_mutation_invariance` -- hidden envelope/RNG/meta, transport
  alias renaming and ``choice_id`` changes leave the model wire byte-identical.
* :func:`audit_ordering_semantics` -- draw/deck permutations do not change bytes;
  hand/discard/exhaust/usable-potion permutations do.
* :func:`audit_action_catalog_parity` -- action count, kind, operand order and
  preview fan-out exactly match the public catalog.

Audits raise :class:`AuditError`; they never repair or normalise silently.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from .encode import (
    _REFERENCE_KEYS,
    EncodedP1v3,
    FieldCoverageLedger,
    _operand_role,
    encode_observation,
    leaf_paths,
)
from .schema import OperandRole, ViewRole
from .vocab import Vocabulary, vocabulary_from_observations


def _is_reference_key(key: str | None) -> bool:
    return isinstance(key, str) and (key in _REFERENCE_KEYS or key.endswith("_entity_id"))


class AuditError(AssertionError):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class CoverageReport:
    paths: int
    encoded: int
    dropped: int
    mixed: int
    rows: int


@dataclass(frozen=True)
class MutationReport:
    observations: int
    checked: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class OrderingReport:
    unordered_checked: int
    ordered_checked: int
    ordered_skipped: int


@dataclass(frozen=True)
class ParityReport:
    actions: int
    operands: int
    previews: int


def _vocabulary(observations: list[dict[str, Any]],
                vocabulary: Vocabulary | None) -> Vocabulary:
    return vocabulary if vocabulary is not None else vocabulary_from_observations(observations)


def _encoded(observation: dict[str, Any], vocabulary: Vocabulary,
             ledger: FieldCoverageLedger | None = None) -> EncodedP1v3:
    return encode_observation(observation, vocabulary=vocabulary, ledger=ledger)


def audit_field_coverage(observations: list[dict[str, Any]] | tuple[dict[str, Any], ...],
                         *, vocabulary: Vocabulary | None = None) -> CoverageReport:
    """Assert 100% leaf-path accounting over every observation."""
    if not observations:
        raise AuditError("coverage_no_observations", "at least one observation is required")
    rows = [dict(observation) for observation in observations]
    vocab = _vocabulary(rows, vocabulary)
    ledger = FieldCoverageLedger()
    for index, observation in enumerate(rows):
        try:
            _encoded(observation, vocab, ledger)
        except Exception as error:  # noqa: BLE001 - audit reports the exact failing row
            raise AuditError("coverage_encode_failed", f"row {index}: {error}") from error
    expected: set[str] = set()
    for observation in rows:
        expected.update(leaf_paths(observation, "$"))
    missing = expected - set(ledger.paths)
    if missing:
        raise AuditError("coverage_missing_paths",
                         f"{len(missing)} paths absent: {sorted(missing)[:8]}")
    for path, entry in ledger.entries.items():
        if not entry.encoded_targets and not entry.dropped_reasons:
            raise AuditError("coverage_unaccounted_path", path)
        if entry.encoded_targets and entry.dropped_reasons and entry.status == "mixed":
            # Mixed status is legal for list elements with heterogeneous public
            # text; both branches are still explicit.
            continue
    report = ledger.report()
    counts = report["status_counts"]
    return CoverageReport(paths=report["paths"], encoded=counts["encoded"],
                          dropped=counts["dropped"], mixed=counts["mixed"],
                          rows=len(rows))


# -- hidden mutation ------------------------------------------------------

def _alias_set(observation: Any) -> set[str]:
    aliases: set[str] = set()

    def walk(value: Any, key: str | None = None) -> None:
        if isinstance(value, dict):
            entity = value.get("entity_id")
            if isinstance(entity, str):
                aliases.add(entity)
            for child_key, item in value.items():
                walk(item, child_key)
        elif isinstance(value, list):
            for item in value:
                walk(item, key)
        elif isinstance(value, str) and _is_reference_key(key):
            aliases.add(value)

    walk(observation)
    return aliases


def _rename_references(value: Any, mapping: dict[str, str], key: str | None = None) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for child_key, item in value.items():
            if child_key == "entity_id" and isinstance(item, str):
                out[child_key] = mapping.get(item, item)
            else:
                out[child_key] = _rename_references(item, mapping, child_key)
        return out
    if isinstance(value, list):
        if _is_reference_key(key):
            return [mapping.get(item, item) if isinstance(item, str) else item
                    for item in value]
        return [_rename_references(item, mapping, key) for item in value]
    if isinstance(value, str) and _is_reference_key(key):
        return mapping.get(value, value)
    return value


def _zone_lists(observation: dict[str, Any]) -> list[tuple[str, ViewRole, list[Any]]]:
    found: list[tuple[str, ViewRole, list[Any]]] = []
    piles = observation.get("piles")
    if isinstance(piles, dict):
        content = piles.get("content") if isinstance(piles.get("content"), dict) else piles
        for zone in content.get("zones", []) if isinstance(content, dict) else []:
            if not isinstance(zone, dict) or not isinstance(zone.get("cards"), list):
                continue
            name = zone.get("zone") or zone.get("name")
            role = ({
                "draw": ViewRole.DRAW, "draw_pile": ViewRole.DRAW,
                "discard": ViewRole.DISCARD, "discard_pile": ViewRole.DISCARD,
                "exhaust": ViewRole.EXHAUST, "exhaust_pile": ViewRole.EXHAUST,
                "deck": ViewRole.DECK, "hand": ViewRole.HAND,
            }.get(name) if isinstance(name, str) else None)
            if role is not None:
                found.append((f"zone:{name}", role, zone["cards"]))
    deck = observation.get("deck")
    if isinstance(deck, dict):
        content = deck.get("content") if isinstance(deck.get("content"), dict) else deck
        if isinstance(content, dict) and isinstance(content.get("cards"), list):
            found.append(("deck", ViewRole.DECK, content["cards"]))
    for label, keys in (
        ("$.combat.content.player.hand", ("combat", "content", "player", "hand")),
        ("$.combat.content.hand", ("combat", "content", "hand")),
        ("$.scene.content.player.hand", ("scene", "content", "player", "hand")),
        ("$.scene.content.hand", ("scene", "content", "hand")),
        ("$.scene.content.surface.hand", ("scene", "content", "surface", "hand")),
        ("$.player.content.hand", ("player", "content", "hand")),
    ):
        value: Any = observation
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, list):
            found.append((label, ViewRole.HAND, value))
    player = observation.get("player")
    if isinstance(player, dict):
        content = player.get("content") if isinstance(player.get("content"), dict) else player
        if isinstance(content, dict) and isinstance(content.get("potions"), list):
            found.append(("potions", ViewRole.USABLE_POTIONS, content["potions"]))
    return found


def _mutate_hidden(observation: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    changed = copy.deepcopy(observation)
    aliases = _alias_set(changed)
    mapping = {alias: f"transport-alias-{index}"
               for index, alias in enumerate(sorted(aliases))}
    changed = _rename_references(changed, mapping)
    fields = ["transport_aliases"]
    for name, role, values in _zone_lists(changed):
        if role in (ViewRole.DRAW, ViewRole.DECK) and len(values) > 1:
            values.reverse()
            fields.append(f"reverse:{name}")
    extra = changed.get("extra_reads")
    if isinstance(extra, list) and len(extra) > 1:
        extra.reverse()
        fields.append("reverse:extra_reads")
    catalog = changed.get("catalog")
    if isinstance(catalog, list):
        for index, entry in enumerate(catalog):
            if isinstance(entry, dict) and isinstance(entry.get("choice_id"), str):
                entry["choice_id"] = f"mutated-choice-{index}"
        fields.append("choice_ids")
    changed["envelope"] = {
        "source_snapshot_id": "hidden-snapshot",
        "rng_state": 0xDEADBEEF,
        "cache_key": "hidden-cache",
    }
    changed["rng"] = {"seed": 123456789, "counter": 7}
    changed["_hidden"] = {"private": True}
    changed["source_content_id"] = "hidden-source"
    fields.append("hidden_envelope_rng_meta")
    return changed, fields


def audit_hidden_mutation_invariance(observation: dict[str, Any],
                                     catalog: list[dict[str, Any]] | None = None, *,
                                     vocabulary: Vocabulary | None = None) -> MutationReport:
    """Assert hidden mutations cannot change model wire bytes."""
    original = dict(observation)
    if catalog is not None:
        original["catalog"] = copy.deepcopy(catalog)
    vocab = _vocabulary([original], vocabulary)
    left = _encoded(original, vocab)
    changed, fields = _mutate_hidden(original)
    right = _encoded(changed, vocab)
    if left.wire != right.wire:
        if len(left.wire) != len(right.wire):
            raise AuditError("hidden_mutation_wire_changed",
                             f"wire length {len(left.wire)} != {len(right.wire)}")
        for offset, (a, b) in enumerate(zip(left.wire, right.wire, strict=True)):
            if a != b:
                raise AuditError("hidden_mutation_wire_changed",
                                 f"first byte differs at {offset}: {a} != {b}")
        raise AuditError("hidden_mutation_wire_changed",
                         f"wire length {len(left.wire)} != {len(right.wire)}")
    if left.row.header.observation_sha256 != right.row.header.observation_sha256 or \
            left.row.header.catalog_sha256 != right.row.header.catalog_sha256:
        raise AuditError("hidden_mutation_digest_changed", "header digest changed")
    if original.get("catalog") and all(isinstance(entry, dict) for entry in original["catalog"]):
        mutated_ids = tuple(entry.get("choice_id") for entry in changed["catalog"])
        if mutated_ids == left.receipt.choice_ids:
            raise AuditError("hidden_mutation_choice_id_not_mutated",
                             "choice_id mutation did not reach the receipt")
    return MutationReport(observations=2, checked=1, fields=tuple(fields))


# -- ordering -------------------------------------------------------------

def _public_card_key(card: dict[str, Any]) -> bytes:
    from .encode import _canonical_json, _public_view
    return _canonical_json(_public_view(card, _alias_set(card)))


def audit_ordering_semantics(observation: dict[str, Any],
                             catalog: list[dict[str, Any]] | None = None, *,
                             vocabulary: Vocabulary | None = None) -> OrderingReport:
    """Unordered draw/deck views ignore list order; ordered views retain it."""
    original = dict(observation)
    if catalog is not None:
        original["catalog"] = copy.deepcopy(catalog)
    vocab = _vocabulary([original], vocabulary)
    base = _encoded(original, vocab)
    unordered_checked = 0
    ordered_checked = 0
    ordered_skipped = 0
    for name, role, values in _zone_lists(original):
        if len(values) < 2:
            continue
        distinct = {_public_card_key(value) for value in values if isinstance(value, dict)}
        if len(distinct) < 2:
            if role.ordered:
                ordered_skipped += 1
            continue
        changed = copy.deepcopy(original)
        for changed_name, _changed_role, changed_values in _zone_lists(changed):
            if changed_name == name:
                changed_values.reverse()
                break
        mutated = _encoded(changed, vocab)
        if role.ordered:
            if mutated.wire == base.wire:
                raise AuditError("ordering_not_visible", f"ordered view {name} is ignored")
            ordered_checked += 1
        else:
            if mutated.wire != base.wire:
                raise AuditError("ordering_not_canonical", f"unordered view {name} is visible")
            unordered_checked += 1
    if unordered_checked == 0:
        raise AuditError("ordering_no_unordered_view",
                         "an unordered draw/deck view with distinct cards is required")
    if ordered_checked == 0:
        raise AuditError("ordering_no_ordered_view",
                         "an ordered hand/discard/exhaust/potion view with distinct cards "
                         "is required")
    # Draw/deck ranks must be key-sorted, never raw array order.
    for role in (ViewRole.DRAW, ViewRole.DECK):
        indexes = np.nonzero(base.row.views.role == int(role))[0]
        if indexes.size == 0:
            continue
        entity_ids = base.row.views.entity_idx[indexes]
        by_entity = np.zeros(base.row.entities.count, dtype=np.uint64)
        if base.row.cards.count:
            by_entity[base.row.cards.entity_idx] = base.row.cards.public_key
        keys = by_entity[entity_ids]
        if len(keys) > 1 and not np.all(np.diff(keys) >= 0):
            raise AuditError("ordering_rank_not_public_key", f"{role.name} is not key-sorted")
    return OrderingReport(unordered_checked=unordered_checked,
                          ordered_checked=ordered_checked,
                          ordered_skipped=ordered_skipped)


# -- action catalog parity ------------------------------------------------

def _expected_operands(entry: dict[str, Any], refs: dict[str, int]
                       ) -> tuple[list[tuple[int, int]], int]:
    operands: list[tuple[int, int]] = []
    previews = 0
    for key, value in entry.items():
        role = _operand_role(key)
        if role is not None:
            for alias in ([value] if isinstance(value, str)
                          else ([element for element in value if isinstance(element, str)]
                                if isinstance(value, list) else [])):
                if alias in refs:
                    operands.append((role, refs[alias]))
            continue
        if key in ("targets", "target_ids", "target_entity_ids",
                   "target_entity_refs") and isinstance(value, list):
            for alias in value:
                if isinstance(alias, str) and alias in refs:
                    operands.append((int(OperandRole.TARGET), refs[alias]))
                    previews += 1
            continue
        if key in ("previews", "target_previews", "preview") and isinstance(value, list):
            previews += len(value)
    return operands, previews


def audit_action_catalog_parity(observation: dict[str, Any],
                                catalog: list[dict[str, Any]],
                                row: EncodedP1v3 | tuple[EncodedP1v3, Vocabulary],
                                *, vocabulary: Vocabulary | None = None) -> ParityReport:
    """Assert exact action count, kind, ordered operands and preview fan-out."""
    if isinstance(row, tuple):
        row, bound = row
        vocabulary = vocabulary or bound
    if not isinstance(row, EncodedP1v3):
        raise TypeError("catalog parity needs EncodedP1v3 (receipt carries the exact binding)")
    vocab = vocabulary or _vocabulary([dict(observation)], None)
    actual = row.row
    if actual.actions.count != len(catalog):
        raise AuditError("parity_action_count",
                         f"{actual.actions.count} actions != {len(catalog)} catalog entries")
    expected_choice_ids = tuple(entry.get("choice_id")
                                if isinstance(entry.get("choice_id"), str) else ""
                                for entry in catalog)
    if row.receipt.choice_ids != expected_choice_ids:
        raise AuditError("parity_choice_binding", "receipt choice_ids do not match catalog order")
    operand_offset = 0
    preview_offset = 0
    refs = dict(row.receipt.entity_refs)
    for index, entry in enumerate(catalog):
        kind = actual.actions.kind_id[index]
        kind_known = actual.actions.kind_known[index]
        observed_kind = (vocab.identifier("action", int(kind)) if kind_known
                         else actual.texts.text(int(actual.actions.kind_ref[index])))
        if observed_kind != entry.get("kind"):
            raise AuditError("parity_kind",
                             f"action {index}: {observed_kind!r} != {entry.get('kind')!r}")
        expected, expected_previews = _expected_operands(entry, refs)
        count = int(actual.actions.operand_count[index])
        observed = [(int(actual.operands.role[operand_offset + offset]),
                     int(actual.operands.entity_idx[operand_offset + offset]))
                    for offset in range(count)]
        if observed != expected:
            raise AuditError("parity_operands",
                             f"action {index}: {observed} != {expected}")
        operand_offset += count
        preview_count = int(actual.actions.preview_count[index])
        if preview_count != expected_previews:
            raise AuditError("parity_previews",
                             f"action {index}: {preview_count} != {expected_previews}")
        preview_offset += preview_count
    if operand_offset != actual.operands.count:
        raise AuditError("parity_operand_tail", "operand tail is not bound to an action")
    if preview_offset != actual.previews.count:
        raise AuditError("parity_preview_tail", "preview tail is not bound to an action")
    return ParityReport(actions=len(catalog), operands=operand_offset,
                        previews=preview_offset)


__all__ = [
    "AuditError",
    "CoverageReport",
    "MutationReport",
    "OrderingReport",
    "ParityReport",
    "audit_action_catalog_parity",
    "audit_field_coverage",
    "audit_hidden_mutation_invariance",
    "audit_ordering_semantics",
]
