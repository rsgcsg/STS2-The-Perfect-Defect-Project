"""Contract, fairness and performance tests for ``stpd/p1-v3-wire-1``.

The fixtures intentionally exercise real RL5 DTO shapes (catalog, piles, scene
surfaces, extra reads) rather than a private test-only schema.  The last group
also round-trips the real fixtures used by ``test_p1_rows_encoder.py``.
"""
from __future__ import annotations

import copy
import struct
import time

import numpy as np
import pytest

from stpd.p1.v3 import audit, schema, vocab, wire
from stpd.p1.v3.encode import FieldCoverageLedger, encode_observation, leaf_paths
from stpd.p1.v3.vocab import Vocabulary, can_extend, require_extension

# ---------------------------------------------------------------------------
# fixtures


def card(entity_id, definition_id, name, **values):
    value = {
        "entity_id": entity_id,
        "definition_id": definition_id,
        "name": name,
        "type": "Attack",
        "cost": 1,
        "description": "Deal 6 damage.",
    }
    value.update(values)
    return value


def combat_observation(cards=4):
    hand = [
        card("c1", "STRIKE_IRONCLAD", "Strike", is_upgraded=False, damage=6,
             keywords=[{"name": "Sly", "description": "Can be discarded."}]),
        card("c2", "STRIKE_IRONCLAD", "Strike", description="Deal 9 damage.",
             is_upgraded=True, cost=0, damage=9,
             existing_enchantment={"definition_id": "VENOM", "name": "Venom",
                                   "description": "Apply 2 Poison.", "amount": 2}),
        card("c3", "BASH", "Bash", description="Deal 8 damage. Apply 2 Vulnerable.",
             cost=2, damage=8, hits=1,
             keywords=[{"name": "Retain"}, {"name": "Replay"}, {"name": "Afflicted"}]),
        card("c4", "UNKNOWN_NEW_CARD", "Future Card",
             description="A future public card.", type="Skill", cost="X",
             keywords=[{"name": "Future Keyword", "description": "Will be public."}],
             can_play=False, unplayable_reason="Not enough energy."),
    ]
    if cards > 4:
        for index in range(4, cards):
            hand.append(card(f"extra{index}", "DEFEND_IRONCLAD", "Defend",
                             description="Gain 5 Block.", block=5))
    return {
        "schema": "sts2.p1/observation-1",
        "profile": "p1-global-r1",
        "revision": "r1.9",
        "envelope": {"source_snapshot_id": "private-binding", "rng_state": 7},
        "status": "decision",
        "run": {"content": {
            "act": 1, "floor": 5, "ascension": 10,
            "act_definition_id": "ACT_1", "act_name": "The Spire",
            "bosses": [{"definition_id": "HEXAGHOST", "name": "Hexaghost", "order": 1}],
            "free_travel": {"times_used": 1, "is_used_up": False},
        }},
        "player": {"content": {
            "entity_id": "p1", "character_definition_id": "IRONCLAD",
            "character_name": "Ironclad", "hp": 70, "max_hp": 80, "gold": 99,
            "max_potion_slots": 3,
            "statuses": [{"definition_id": "STRENGTH", "name": "Strength", "stacks": 2}],
            "relics": [{"entity_id": "r1", "definition_id": "BURNING_BLOOD",
                        "name": "Burning Blood", "counter": None}],
            "potions": [{"entity_id": "potion1", "definition_id": "FIRE_POTION",
                         "name": "Fire Potion", "description": "Deal 20 damage.",
                         "slot": 0, "charges": 1}],
        }},
        "scene": {"family": "combat", "native_kind": "combat_turn", "content": {
            "round_number": 2, "turn_number": 3, "energy": 3, "stars": 1,
            "context": {
                "kind": "combat", "turn_number": 3,
                "cards_played_this_turn": 1, "attacks_played_this_turn": 1,
                "skills_played_this_turn": 0, "powers_played_this_turn": 0,
                "enemies": [
                    {"entity_id": "e1", "intent_history": [
                        {"type": "Attack", "label": "Incantation",
                         "title": "Incantation", "description": "Deal 6 damage."}]},
                    {"entity_id": "e2", "intent_history": [
                        {"type": "Defend", "label": "Bellow",
                         "title": "Bellow", "description": "Gain 6 Block."}]},
                ],
            },
            "player": {"entity_id": "p1", "hp": 60, "max_hp": 80, "block": 5,
                       "statuses": [{"definition_id": "STRENGTH", "name": "Strength",
                                     "stacks": 2}]},
            "enemies": [
                {"entity_id": "e1", "definition_id": "CULTIST", "name": "Cultist",
                 "hp": 48, "max_hp": 50, "block": 0,
                 "intent": {"kind": "attack", "definition_id": "INCANTATION",
                            "damage": 6, "hits": 2},
                 "statuses": [{"definition_id": "WEAK", "name": "Weak", "stacks": 1}]},
                {"entity_id": "e2", "definition_id": "JAW_WORM", "name": "Jaw Worm",
                 "hp": 40, "max_hp": 44, "block": 4,
                 "intent": {"kind": "defend", "damage": None}},
                {"entity_id": "e3", "definition_id": "LOUSE", "name": "Louse",
                 "hp": 12, "max_hp": 12, "block": 0,
                 "intent": {"kind": "attack", "damage": 3, "hits": 1}},
            ],
            "orbs": [{"entity_id": "o1", "definition_id": "LIGHTNING",
                      "name": "Lightning", "passive": 3, "evoke": 8}],
            "companions": [{"entity_id": "comp1", "definition_id": "GHOST",
                            "name": "Ghost", "hp": 10, "block": 2}],
            "hand": hand,
            "surface": {"playable_cards": [
                {"entity_id": "c1", "target_entity_ids": ["e1", "e2"]},
                {"entity_id": "c2", "can_play": True},
            ]},
        }},
        "piles": {"content": {"zones": [
            {"zone": "draw", "ordering": "unordered_multiset", "cards": [
                card("d1", "DEFEND_IRONCLAD", "Defend", description="Gain 5 Block.",
                     cost=1, block=5),
                card("d2", "ZAP", "Zap", description="Channel 1 Lightning.", cost=1),
            ]},
            {"zone": "discard", "ordering": "native_visible_order", "cards": [
                card("d3", "DEFEND_IRONCLAD", "Defend", description="Gain 5 Block.",
                     cost=1, block=5),
                card("d4", "STRIKE_IRONCLAD", "Strike", description="Deal 6 damage.",
                     cost=1, damage=6),
            ]},
            {"zone": "exhaust", "ordering": "native_visible_order", "cards": []},
        ]}},
        "deck": {"content": {"cards": [
            card("c1", "STRIKE_IRONCLAD", "Strike", description="Deal 6 damage.",
                 cost=1, damage=6),
            card("c2", "STRIKE_IRONCLAD", "Strike", description="Deal 9 damage.",
                 cost=0, damage=9),
        ]}},
        "catalog": [
            {"choice_id": "a0", "kind": "combat.play_card", "subject": "c1",
             "target": "e1", "label": "Strike -> Cultist", "mapped": True,
             "previews": [{"target_entity_id": "e1", "damage": 6, "block": 2}]},
            {"choice_id": "a1", "kind": "combat.play_card", "subject": "c4",
             "target": None, "label": "Future Card", "mapped": True},
            {"choice_id": "a2", "kind": "combat.play_card", "subject": "c3",
             "targets": ["e1", "e2", "e3", "e4", "e5"], "label": "Bash all",
             "mapped": True},
            {"choice_id": "a3", "kind": "potion.use", "subject": "potion1",
             "target": "p1", "label": "Use Fire Potion", "mapped": True},
            {"choice_id": "a4", "kind": "combat.future_action", "subject": "c2",
             "label": "Future", "mapped": False, "future_field": {"nested": 1}},
        ],
        "terminal": None,
    }


COMBAT_DEFS = {
    "card": ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "ZAP"],
    "enemy": ["CULTIST", "JAW_WORM", "LOUSE", "HEXAGHOST"],
    "potion": ["FIRE_POTION"],
    "relic": ["BURNING_BLOOD"],
    "character": ["IRONCLAD"],
    "orb": ["LIGHTNING"],
    "companion": ["GHOST"],
    "status": ["STRENGTH", "WEAK"],
    "intent": ["INCANTATION"],
    "enchant": ["VENOM"],
    "action": ["combat.play_card", "potion.use"],
    "event": ["ACT_1"],
}


def combat_vocabulary():
    return Vocabulary(COMBAT_DEFS)


def shop_observation():
    return {
        "schema": "sts2.p1/observation-1", "profile": "p1-global-r1",
        "revision": "r1.9", "envelope": {"source_snapshot_id": "private"},
        "status": "decision",
        "player": {"content": {"entity_id": "p1", "hp": 70, "max_hp": 80,
                               "gold": 300, "max_potion_slots": 2}},
        "scene": {"family": "shop", "native_kind": "shop_screen", "content": {
            "surface": {
                "kind": "shop", "available": True, "purge_cost": 75,
                "offers": [
                    {"entity_id": "offer1", "slot_entity_id": "slot1", "kind": "card",
                     "price": 50, "stock": 1, "purchasable": True,
                     "card": card("shopc1", "SHIV", "Shiv",
                                  description="Deal 4 damage.", cost=0, damage=4)},
                    {"entity_id": "offer2", "kind": "relic", "price": 150,
                     "stock": 1, "purchasable": False, "definition_id": "ANCHOR",
                     "name": "Anchor", "description": "Gain 10 Block."},
                    {"entity_id": "offer3", "kind": "potion", "price": 75,
                     "stock": 2, "purchasable": True, "definition_id": "FIRE_POTION",
                     "name": "Fire Potion"},
                ],
                "card_removal": {"entity_id": "purge1", "cost": 75,
                                 "purchasable": True},
            }
        }},
        "catalog": [
            {"choice_id": "buy1", "kind": "shop.buy", "subject": "offer1",
             "label": "Buy Shiv", "mapped": True},
            {"choice_id": "buy2", "kind": "shop.buy", "subject": "offer3",
             "label": "Buy Fire Potion", "mapped": True},
            {"choice_id": "purge", "kind": "shop.purge", "subject": "purge1",
             "label": "Remove a card", "mapped": True},
        ],
    }


def event_observation():
    return {
        "schema": "sts2.p1/observation-1", "profile": "p1-global-r1",
        "revision": "r1.8", "envelope": {"source_snapshot_id": "private"},
        "status": "decision",
        "scene": {"family": "event", "native_kind": "event_option", "content": {
            "context": {"kind": "event", "event_id": "TRIAL",
                        "name": "The Trial"},
            "surface": {
                "kind": "event_option", "title": "The Trial",
                "body": "Choose your trial.",
                "options": [
                    {"entity_id": "opt1", "title": "Accept",
                     "description": "Accept the Trial", "is_enabled": True,
                     "is_locked": False, "consequence_definition_id": "FIGHT",
                     "continue_phase": True},
                    {"entity_id": "opt2", "title": "Leave",
                     "description": "Leave the Trial", "is_enabled": False,
                     "is_locked": True},
                ],
                "abandon_confirmation": {
                    "kind": "abandon_run_confirmation",
                    "event_entity_id": "event-owner",
                    "room_entity_id": "room-owner",
                    "parent_option_entity_id": "opt1",
                    "title": "Abandon this run?",
                    "body": "This ends the current run.",
                },
            },
        }},
        "catalog": [
            {"choice_id": "confirm", "kind": "event.choose", "subject": "opt1",
             "target": None, "label": "Confirm abandoning this run", "mapped": True},
            {"choice_id": "leave", "kind": "event.choose", "subject": "opt2",
             "target": None, "label": "Leave", "mapped": True},
        ],
    }


def select_observation():
    before = card("s1", "STRIKE_IRONCLAD", "Strike", description="Deal 6 damage.",
                  cost=1, damage=6)
    after = {**before, "definition_id": "MAUL", "description": "Deal 8 damage.",
             "is_upgraded": True, "damage": 8}
    return {
        "schema": "sts2.p1/observation-1", "profile": "p1-global-r1",
        "revision": "r1.8", "envelope": {"source_snapshot_id": "private"},
        "status": "decision",
        "scene": {"family": "selector", "native_kind": "deck_transform_selection",
                  "content": {"surface": {
                      "kind": "deck_transform_selection",
                      "cards": [before],
                      "screen_entity_id": "screen-owner",
                      "request_entity_id": "claws-request",
                      "stage": "selecting",
                      "selected_card_entity_ids": ["s1"],
                      "selected_count": 1,
                      "selectable_card_entity_ids": ["s1", "s2"],
                      "min_selections": 1, "max_selections": 2,
                      "can_confirm": False, "can_skip": True,
                      "preview_options": [{
                          "subject_entity_id": "s1", "before": before, "after": after,
                          "display_context": "native_deterministic_transform_after",
                      }],
                  }}},
        "catalog": [
            {"choice_id": "select", "kind": "selector.select", "subject": "s1",
             "target": None, "label": "Select", "mapped": True},
            {"choice_id": "finish", "kind": "selector.finish", "subject": None,
             "target": None, "label": "Finish", "mapped": True},
        ],
    }


def map_observation():
    return {
        "schema": "sts2.p1/observation-1", "profile": "p1-global-r1",
        "revision": "r1.9", "envelope": {"source_snapshot_id": "private"},
        "status": "decision",
        "map": {"content": {
            "current_entity_id": "m2",
            "winged_boots_remaining": 2,
            "nodes": [
                {"entity_id": "m0", "kind": "monster", "x": 0, "y": 0, "floor": 1,
                 "visited": True, "available": False,
                 "edges": [{"to": 1}, {"to": 2}]},
                {"entity_id": "m1", "kind": "shop", "x": 1, "y": 0, "floor": 2,
                 "visited": True, "available": True, "edges": [{"to": 3}]},
                {"entity_id": "m2", "kind": "elite", "x": 0, "y": 1, "floor": 2,
                 "visited": False, "available": True, "edges": [{"to": 3}]},
                {"entity_id": "m3", "kind": "boss", "x": 1, "y": 1, "floor": 3,
                 "visited": False, "available": False, "edges": []},
            ],
        }},
        "catalog": [
            {"choice_id": "go", "kind": "map.choose", "subject": "m2",
             "target": "m3", "label": "Travel", "mapped": True},
        ],
    }


def all_fixtures():
    from test_p1_input_r18 import claws, trial
    from test_p1_input_r19 import sphere
    from test_p1_input_v2 import combat_with_draw_pile, public_state

    return {
        "combat": combat_observation(),
        "shop": shop_observation(),
        "event": event_observation(),
        "select": select_observation(),
        "map": map_observation(),
        "public_state": public_state(),
        "trial": trial(),
        "claws": claws(),
        "draw": combat_with_draw_pile(),
        "sphere": sphere(),
    }


def fixture_vocabulary(observations):
    return vocab.vocabulary_from_observations(observations)


def assert_tables_equal(left, right):
    assert left.count == right.count
    for column in left.COLUMNS:
        assert np.array_equal(getattr(left, column.name), getattr(right, column.name)), \
            column.name


# ---------------------------------------------------------------------------
# contract / wire


def test_contract_identity_layers_and_no_fixed_padding():
    assert schema.PROTOCOL == "stpd/p1-v3-wire-1"
    assert len(schema.SCHEMA_HASH) == 64
    assert len(schema.ENCODER_SHA) == 64
    assert schema.Header().schema_hash == schema.SCHEMA_HASH_U64
    assert schema.Header().numeric_format == "f32"
    names = [spec.name for spec in schema.TABLES]
    assert "values" not in names and "extra" not in names
    for spec in schema.TABLES:
        for column in spec.columns:
            assert column.name not in {"values", "history"}
            assert not column.name.startswith("extra[")
    empty = schema.P1v3Row.empty()
    assert empty.entities.count == 0 and empty.texts.count == 1
    assert empty.texts.text(0) == ""
    # Header is fixed and compact: 112 fixed + 30 counts + text length.
    assert wire.HEADER_BYTES == 176
    # Every text-bearing column is in the one canonical remap list.
    declared = {(spec.name, column.name) for spec in schema.TABLES
                for column in spec.columns if column.name.endswith("_ref")}
    assert declared == set(schema.TEXT_REF_COLUMNS)


def test_empty_wire_and_batch_roundtrip():
    vocabulary = Vocabulary.empty()
    row = schema.P1v3Row.empty(schema.Header(vocab_version=vocabulary.version_token))
    raw = wire.pack_wire_row(row)
    assert len(raw) == 184
    decoded = wire.unpack_wire_row(raw, vocabulary=vocabulary)
    assert decoded.entities.count == 0 and decoded.texts.count == 1
    batch = wire.pack_wire_batch([row, row, row])
    decoded_batch = wire.unpack_wire_batch(batch, vocabulary=vocabulary)
    assert len(decoded_batch) == 3
    with pytest.raises(wire.WireError, match="wire_length"):
        wire.unpack_wire_batch(batch + b"x", vocabulary=vocabulary)


def test_vocabulary_is_explicit_and_append_only():
    empty = Vocabulary.empty()
    assert empty.def_id("card", "STRIKE_IRONCLAD") == vocab.UNKNOWN
    old = empty.extend({"card": ["STRIKE_IRONCLAD", "BASH"], "action": ["combat.play_card"]},
                       fields=["$.card.future_numeric"])
    strike = old.def_id("card", "STRIKE_IRONCLAD")
    bash = old.def_id("card", "BASH")
    assert strike == 1 and bash == 2 and old.def_id("card", "missing") == 0
    assert old.field_id("$.card.future_numeric") == 1
    new = old.extend({"card": [{"id": "STRIKE_IRONCLAD", "name": "Strike"}]},
                     fields=["$.card.future_text"])
    assert new.def_id("card", "STRIKE_IRONCLAD") == strike
    assert new.def_id("card", "BASH") == bash
    assert can_extend(old, new)
    assert not can_extend(new, old)  # truncation
    renamed = Vocabulary({"card": ["STRIKE_IRONCLAD_CHANGED", "BASH"]})
    assert not can_extend(old, renamed)
    with pytest.raises(ValueError, match="append-only"):
        require_extension(old, renamed)
    roundtrip = Vocabulary.loads(old.dumps())
    assert roundtrip == old and roundtrip.digest == old.digest
    assert roundtrip.version_token == old.version_token
    tampered = old.to_json()
    tampered["namespaces"]["card"][0]["id"] = "TAMPERED"
    with pytest.raises(ValueError, match="digest mismatch"):
        Vocabulary.from_json(tampered)


# ---------------------------------------------------------------------------
# typed surfaces


def test_combat_typed_columns_action_catalog_and_unknown_fallback():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row

    # Definitions are separated from instances; unknown definition keeps text.
    unknown = [index for index, known in enumerate(row.cards.def_known)
               if int(known) == 0]
    assert len(unknown) >= 1
    assert row.cards.def_id[unknown[0]] == 0
    assert int(row.cards.name_ref[unknown[0]]) != 0
    assert int(row.cards.text_ref[unknown[0]]) != 0
    upgraded = [index for index, value in enumerate(row.cards.upgraded) if int(value)]
    assert upgraded
    # Explicit missing / N/A / value: "X" cost is N/A, real cost is VALUE.
    assert set(int(value) for value in row.cards.cost_state) >= {
        int(schema.TriState.VALUE), int(schema.TriState.NOT_APPLICABLE)}
    # Keywords map to flags, not opaque text.
    flags = set(int(value) for value in row.cards.flags)
    for flag in (schema.CardFlag.SLY, schema.CardFlag.RETAIN,
                 schema.CardFlag.REPLAY, schema.CardFlag.AFFLICTED,
                 schema.CardFlag.HAS_ENCHANT, schema.CardFlag.UNPLAYABLE,
                 schema.CardFlag.PLAYABLE):
        assert any(int(value) & int(flag) for value in flags)
    assert row.cards.enchant_def_id.max() == vocabulary.def_id("enchant", "VENOM")
    assert row.cards.damage_state.max() == int(schema.TriState.VALUE)
    assert row.cards.hits.max() == 1

    # One instance can have several views without duplication.
    hand = row.views.role == int(schema.ViewRole.HAND)
    assert int(hand.sum()) == 4
    assert np.array_equal(row.views.order_index[hand], np.arange(4))
    assert int((row.views.role == int(schema.ViewRole.DRAW)).sum()) == 2
    assert int((row.views.role == int(schema.ViewRole.DECK)).sum()) == 2
    assert int((row.views.role == int(schema.ViewRole.DISCARD)).sum()) == 2

    # Typed combat surface, not a generic bag.
    assert row.combat.count == 1
    assert int(row.combat.round[0]) == 2 and int(row.combat.turn[0]) == 3
    assert int(row.combat.energy[0]) == 3 and int(row.combat.stars[0]) == 1
    assert int(row.combat.hp[0]) == 60 and int(row.combat.block[0]) == 5
    assert row.enemies.count == 3
    assert row.statuses.count == 2
    assert row.orbs.count == 1 and int(row.orbs.passive[0]) == 3
    assert row.companions.count == 1
    assert row.player.count == 1 and int(row.player.gold[0]) == 99
    assert row.relics.count == 1 and row.potions.count == 1
    # A10 metadata is explicit.
    assert row.run.count == 1 and int(row.run.ascension[0]) == 10
    assert row.run_bosses.count == 1
    # Surface-level legal targets are preserved as typed edges.
    assert row.targets.count == 2

    # Action catalog: variable operands and uncapped previews.
    assert row.actions.count == 5
    assert int(row.actions.preview_count[2]) == 5
    assert row.previews.count == 6
    assert row.operands.count == 12
    assert set(int(role) for role in row.operands.role) == {
        int(schema.OperandRole.SUBJECT), int(schema.OperandRole.TARGET)}
    # Exact choice binding is in the receipt, never in the wire.
    assert encoded.receipt.choice_ids == ("a0", "a1", "a2", "a3", "a4")
    assert b"a0" not in encoded.wire[:112]  # header has no binding text
    assert b"future_field" in encoded.wire  # public unknown action field is preserved
    # Unknown action kind keeps its text.
    unknown_action = int(row.actions.kind_known[4]) == 0
    assert unknown_action and row.texts.text(int(row.actions.kind_ref[4])) == \
        "combat.future_action"


def test_shop_surface_typed_offers_prices_stock_and_purge():
    observation = shop_observation()
    vocabulary = fixture_vocabulary([observation])
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    assert row.shop.count == 1
    assert int(row.shop.purge_cost[0]) == 75
    assert row.shop_offers.count == 4  # three offers + card removal
    prices = sorted(int(value) for value in row.shop_offers.price)
    assert prices == [50, 75, 75, 150]
    assert {1, 2} <= set(int(value) for value in row.shop_offers.stock)
    assert 0 in set(int(value) for value in row.shop_offers.purchasable)
    # The offered card is an entity and a typed shop card view, not duplicated.
    assert any(int(value) != wire.NONE_ENTITY for value in row.shop_offers.card_entity_idx)
    relic_offers = [index for index, kind in enumerate(row.shop_offers.kind)
                    if int(kind) == int(schema.OfferKind.RELIC)]
    assert relic_offers
    assert int(row.shop_offers.def_id[relic_offers[0]]) == \
        vocabulary.def_id("relic", "ANCHOR")
    potion_offers = [index for index, kind in enumerate(row.shop_offers.kind)
                     if int(kind) == int(schema.OfferKind.POTION)]
    assert potion_offers
    assert int(row.shop_offers.def_id[potion_offers[0]]) == \
        vocabulary.def_id("potion", "FIRE_POTION")
    assert int((row.views.role == int(schema.ViewRole.SHOP)).sum()) == 1


def test_event_surface_options_locks_consequences_and_continue_phase():
    observation = event_observation()
    vocabulary = fixture_vocabulary([observation])
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    assert row.event.count == 1
    assert row.event_options.count == 2
    by_name = {}
    for index in range(row.event_options.count):
        name = row.texts.text(int(row.event_options.name_ref[index]))
        by_name[name] = index
    assert set(by_name) == {"Accept", "Leave"}
    accept = by_name["Accept"]
    leave = by_name["Leave"]
    assert int(row.event_options.enabled[accept]) == 1
    assert int(row.event_options.locked[leave]) == 1
    assert int(row.event_options.continue_phase[accept]) == 1
    assert int(row.event_options.consequence_def_id[accept]) == \
        vocabulary.def_id("event", "FIGHT")


def test_card_select_surface_candidates_selected_constraints_and_preview():
    observation = select_observation()
    vocabulary = fixture_vocabulary([observation])
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    assert row.select.count == 1
    assert int(row.select.min[0]) == 1 and int(row.select.max[0]) == 2
    assert int(row.select.selected_count[0]) == 1
    assert int(row.select.can_confirm[0]) == 0 and int(row.select.can_skip[0]) == 1
    assert row.select_candidates.count == 2
    selected = [int(row.select_candidates.selected[index])
                for index in range(row.select_candidates.count)]
    assert sum(selected) == 1
    # before -> after transform preview is a typed target edge.
    assert row.targets.count == 1
    assert int(row.targets.flags[0]) & 4


def test_map_surface_nodes_edges_current_and_boots():
    observation = map_observation()
    vocabulary = fixture_vocabulary([observation])
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    assert row.map.count == 1
    assert int(row.map.boots[0]) == 2
    assert row.map_nodes.count == 4
    assert row.map_edges.count == 4
    assert int(row.map.current_entity_idx[0]) == row.map_nodes.entity_idx[2]
    kinds = set(int(value) for value in row.map_nodes.kind)
    assert int(schema.MapNodeKind.MONSTER) in kinds
    assert int(schema.MapNodeKind.BOSS) in kinds


# ---------------------------------------------------------------------------
# round-trip / corruption / vocabulary binding


def test_wire_roundtrip_preserves_every_typed_table():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    decoded = wire.unpack_wire_row(encoded.wire, vocabulary=vocabulary)
    assert decoded.header.observation_sha256 == encoded.row.header.observation_sha256
    assert decoded.header.catalog_sha256 == encoded.row.header.catalog_sha256
    assert decoded.header.vocab_version == vocabulary.version_token
    for spec in schema.TABLES:
        if spec.text:
            assert decoded.texts.count == encoded.row.texts.count
            assert decoded.texts.blob == encoded.row.texts.blob
            continue
        assert_tables_equal(getattr(decoded, spec.name), getattr(encoded.row, spec.name))
    again = wire.pack_wire_row(decoded)
    assert again == encoded.wire


def test_corrupt_truncated_and_unknown_schema_fail_closed():
    vocabulary = combat_vocabulary()
    raw = encode_observation(combat_observation(), vocabulary=vocabulary).wire
    with pytest.raises(wire.WireError, match="wire_magic"):
        wire.unpack_wire_row(b"XXXX" + raw[4:], vocabulary=vocabulary)
    with pytest.raises(wire.WireError, match="wire_truncated"):
        wire.unpack_wire_row(raw[:100], vocabulary=vocabulary)
    with pytest.raises(wire.WireError, match="wire_length"):
        wire.unpack_wire_row(raw[:-1], vocabulary=vocabulary)
    with pytest.raises(wire.WireError, match="wire_length"):
        wire.unpack_wire_row(raw + b"x", vocabulary=vocabulary)
    flipped = bytearray(raw)
    flipped[-1] ^= 0xFF
    with pytest.raises(wire.WireError, match="wire_crc"):
        wire.unpack_wire_row(bytes(flipped), vocabulary=vocabulary)
    unknown = bytearray(raw)
    struct.pack_into("<Q", unknown, 12, 0xDEADBEEFDEADBEEF)
    with pytest.raises(wire.WireError, match="wire_schema_hash"):
        wire.unpack_wire_row(bytes(unknown), vocabulary=vocabulary)
    with pytest.raises(wire.WireError, match="wire_vocabulary"):
        wire.unpack_wire_row(raw, vocabulary=Vocabulary.empty())


def test_header_catalog_digest_binds_action_structure_not_choice_id():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    first = encode_observation(observation, vocabulary=vocabulary)
    changed = copy.deepcopy(observation)
    changed["catalog"][0]["choice_id"] = "a-different-binding"
    second = encode_observation(changed, vocabulary=vocabulary)
    assert first.row.header.catalog_sha256 == second.row.header.catalog_sha256
    assert first.wire == second.wire
    assert first.receipt.choice_ids != second.receipt.choice_ids
    moved = copy.deepcopy(observation)
    moved["catalog"][0]["target"] = "e2"
    third = encode_observation(moved, vocabulary=vocabulary)
    assert first.row.header.catalog_sha256 != third.row.header.catalog_sha256
    assert first.wire != third.wire


# ---------------------------------------------------------------------------
# four audit gates


def test_boss_roster_and_confirmed_clearance_are_distinct_public_facts():
    from stpd.p1.v3.encode import EncodeError

    observation = combat_observation()
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    assert encoded.row.run_bosses.count == 1  # the Act-1 roster
    changed = copy.deepcopy(observation)
    changed["run"]["content"]["boss_clearance"] = {
        "witnesses": [{"act": 1, "boss_id": "HEXAGHOST"},
                      {"act": 4, "boss_id": "AWAKENED_ONE"},
                      {"act": 4, "boss_id": "DOUBLE_BOSS"}]}
    confirmed = encode_observation(changed, vocabulary=vocabulary)
    assert confirmed.row.run_bosses.count == 1
    paths = [confirmed.row.texts.text(int(confirmed.row.extensions.field_ref[index]))
             for index in range(confirmed.row.extensions.count)
             if int(confirmed.row.extensions.field_ref[index])]
    count_rows = [index for index, path in enumerate(paths)
                  if path.endswith("boss_clearance.count")]
    assert len(count_rows) == 1
    assert int(confirmed.row.extensions.value[count_rows[0]]) == 3
    contradictory = copy.deepcopy(changed)
    contradictory["run"]["content"]["boss_clearance"]["count"] = 2
    with pytest.raises(EncodeError, match="witness_count_mismatch"):
        encode_observation(contradictory, vocabulary=vocabulary)


def test_audit_field_coverage_has_no_silent_drops():
    observations = all_fixtures()
    vocabulary = fixture_vocabulary(list(observations.values()))
    report = audit.audit_field_coverage(list(observations.values()), vocabulary=vocabulary)
    assert report.rows == len(observations)
    assert report.paths > 50 and report.encoded > 0 and report.dropped > 0
    # Explicit drop reasons, never silence.
    ledger = FieldCoverageLedger()
    encode_observation(observations["combat"], vocabulary=vocabulary, ledger=ledger)
    reasons = {reason for entry in ledger.entries.values()
               for reason in entry.dropped_reasons}
    assert {"constant_metadata", "hidden_envelope", "transport_alias",
            "binding_only"} <= reasons


def test_audit_hidden_mutation_is_byte_identical():
    for name in ("combat", "public_state", "draw", "trial", "claws"):
        observation = all_fixtures()[name]
        vocabulary = fixture_vocabulary([observation])
        report = audit.audit_hidden_mutation_invariance(observation,
                                                        vocabulary=vocabulary)
        assert report.checked == 1
        assert "transport_aliases" in report.fields
        assert "choice_ids" in report.fields


def test_private_move_id_relic_totals_hidden_draw_and_hp_never_enter_the_wire():
    """BLOCKER: hidden native facts are stripped at the public boundary."""
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    base = encode_observation(observation, vocabulary=vocabulary)
    changed = copy.deepcopy(observation)
    secrets = (
        "PRIVATE-MOVE-42",
        "PRIVATE-NEXT-MOVE-43",
        "PRIVATE-HIDDEN-HP-999",
        "PRIVATE-RNG-777",
        "PRIVATE-RELIC-LIFETIME-555",
        "PRIVATE-CUMULATIVE-RELIC-556",
        "PRIVATE-DRAW-ORDER-D2",
        "PRIVATE-HIDDEN-CARD-HP-888",
        "PRIVATE-CATALOG-MOVE-99",
    )
    enemy = changed["scene"]["content"]["enemies"][0]
    enemy["move_id"] = "PRIVATE-MOVE-42"
    enemy["next_move_id"] = "PRIVATE-NEXT-MOVE-43"
    enemy["hidden_hp"] = "PRIVATE-HIDDEN-HP-999"
    enemy["_private_rng"] = "PRIVATE-RNG-777"
    # The same hidden fields inside the rendered combat context must be stripped
    # from both coverage and the scene text table.
    changed["scene"]["content"]["context"]["enemies"][0]["move_id"] = \
        "PRIVATE-MOVE-42"
    relic = changed["player"]["content"]["relics"][0]
    relic["lifetime_counter"] = "PRIVATE-RELIC-LIFETIME-555"
    relic["cumulative_relic_total"] = "PRIVATE-CUMULATIVE-RELIC-556"
    zone = changed["piles"]["content"]["zones"][0]
    zone["draw_order"] = ["PRIVATE-DRAW-ORDER-D2", "d1"]
    zone["cards"][0]["hidden_hp"] = "PRIVATE-HIDDEN-CARD-HP-888"
    changed["catalog"][0]["private_state"] = {
        "move_id": "PRIVATE-CATALOG-MOVE-99"}

    encoded = encode_observation(changed, vocabulary=vocabulary)
    assert encoded.wire == base.wire
    blob = encoded.row.texts.blob
    for value in secrets:
        assert value.encode() not in blob, value
    fields = [encoded.row.texts.text(int(encoded.row.extensions.field_ref[index]))
              for index in range(encoded.row.extensions.count)
              if int(encoded.row.extensions.field_ref[index])]
    for path in fields:
        assert "move_id" not in path and "lifetime_counter" not in path
        assert "cumulative_relic_total" not in path and "draw_order" not in path
        assert "hidden_hp" not in path
    ledger = FieldCoverageLedger()
    encode_observation(changed, vocabulary=vocabulary, ledger=ledger)
    reasons = {reason for entry in ledger.entries.values()
               for reason in entry.dropped_reasons}
    assert "hidden_private_state" in reasons


def test_private_boundary_is_case_insensitive_for_relics_and_extension_paths():
    """BLOCKER: RNG/Seed/MoveId, extension path records and relic counters stay hidden."""
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    base = encode_observation(observation, vocabulary=vocabulary)

    def assert_identical(changed):
        encoded = encode_observation(changed, vocabulary=vocabulary)
        assert encoded.wire == base.wire
        return encoded

    hidden_values = (
        ("RNG", 17),
        ("Seed", 23),
        ("MoveId", "PRIVATE-CAMEL-MOVE-ID"),
        ("move_id", "PRIVATE-SNAKE-MOVE-ID"),
        ("hidden_hp", "PRIVATE-HIDDEN-HP"),
        ("draw_order", ["PRIVATE-DRAW-ORDER"]),
    )
    for key, value in hidden_values:
        changed = copy.deepcopy(observation)
        changed["scene"]["content"]["enemies"][0][key] = value
        encoded = assert_identical(changed)
        if isinstance(value, str):
            assert value.encode() not in encoded.row.texts.blob

    # Extension records declare their own path; a hidden segment must drop the
    # whole record instead of leaking the path text or its value.
    changed = copy.deepcopy(observation)
    changed["scene"]["content"]["surface"]["future_extensions"] = [
        {"path": "enemy.move_id", "value": "PRIVATE-EXTENSION-MOVE"},
        {"field_path": "$.run.content.Seed", "value": "PRIVATE-EXTENSION-SEED"},
        {"key": "RNG", "value": "PRIVATE-EXTENSION-RNG"},
    ]
    encoded = assert_identical(changed)
    fields = [encoded.row.texts.text(int(encoded.row.extensions.field_ref[index]))
              for index in range(encoded.row.extensions.count)
              if int(encoded.row.extensions.field_ref[index])]
    assert not any("future_extensions" in path for path in fields)
    for secret in ("PRIVATE-EXTENSION-MOVE", "PRIVATE-EXTENSION-SEED",
                   "PRIVATE-EXTENSION-RNG"):
        assert secret.encode() not in encoded.row.texts.blob

    # LastingCandy/Kusarigama cumulative bookkeeping is private inside a relic,
    # including nested extras; the displayed counter is the public relic fact.
    for key, value in (("combat_rewards_seen", 3),
                      ("attacksPlayedThisTurn", 2),
                      ("attacks_played_this_turn", 2)):
        changed = copy.deepcopy(observation)
        changed["player"]["content"]["relics"][0][key] = value
        assert_identical(changed)
        nested = copy.deepcopy(observation)
        nested["player"]["content"]["relics"][0]["extras"] = {key: value}
        assert_identical(nested)

    # The same snake_case counter under combat state is public and must move the
    # dense bridge feature.
    from stpd.p1.v3.batch import GLOBAL_NUMERIC_FEATURES, wire_rows_to_gpu_batch

    changed = copy.deepcopy(observation)
    changed["scene"]["content"]["context"]["attacks_played_this_turn"] = 2
    public = encode_observation(changed, vocabulary=vocabulary)
    assert public.wire != base.wire
    batch = wire_rows_to_gpu_batch(public.row, vocabulary=vocabulary)
    attacks = GLOBAL_NUMERIC_FEATURES.index("attacks_played_this_turn")
    assert float(batch.global_nums[0, attacks]) == 2.0
    assert int(batch.global_mask[0, attacks]) == 1


def test_boss_witness_dedupe_absorbs_anonymous_advance_and_counts_second_anonymous_boss():
    """BLOCKER: same-act named absorption and second anonymous Boss must both hold."""
    from stpd.p1.v3.batch import wire_rows_to_gpu_batch

    vocabulary = combat_vocabulary()
    cases = (
        ([{"kind": "public_act_advance", "act": 1},
          {"kind": "completed_boss_reward", "act": 1, "boss_id": "HEXAGHOST"}], 1),
        ([{"kind": "completed_boss_reward", "act": 1},
          {"kind": "completed_boss_reward", "act": 1, "is_second_boss": True}], 2),
        ([{"kind": "completed_boss_reward", "act": 1, "boss_slot": 0},
          {"kind": "completed_boss_reward", "act": 1, "boss_slot": 1}], 2),
        ([{"kind": "completed_boss_reward", "act": 1},
          {"kind": "completed_boss_reward", "act": 1}], 1),
    )
    for witnesses, expected in cases:
        changed = combat_observation()
        changed["run"]["content"]["boss_clearance"] = {"witnesses": witnesses}
        row = encode_observation(changed, vocabulary=vocabulary).row
        batch = wire_rows_to_gpu_batch(row, vocabulary=vocabulary)
        assert batch.bosses_cleared.tolist() == [expected], witnesses


def test_boss_witness_named_slots_absorb_repeat_anonymous_witness():
    """MAJOR: named slots 0 and 1 plus an anonymous slot-1 copy stay two clears."""
    from stpd.p1.v3.batch import wire_rows_to_gpu_batch
    from stpd.p1.v3.encode import EncodeError

    vocabulary = combat_vocabulary()
    witnesses = [
        {"kind": "completed_boss_reward", "act": 3,
         "boss_id": "AWAKENED_ONE", "boss_slot": 0},
        {"kind": "completed_boss_reward", "act": 3,
         "boss_id": "DOUBLE_BOSS", "boss_slot": 1},
        # A repeat anonymous witness for the slot the named DOUBLE_BOSS owns is
        # absorbed, not a third clear.
        {"kind": "completed_boss_reward", "act": 3, "is_second_boss": True},
    ]
    changed = combat_observation()
    changed["run"]["content"]["boss_clearance"] = {"witnesses": witnesses}
    row = encode_observation(changed, vocabulary=vocabulary).row
    batch = wire_rows_to_gpu_batch(row, vocabulary=vocabulary)
    assert batch.bosses_cleared.tolist() == [2]
    changed["run"]["content"]["boss_clearance"]["count"] = 3
    with pytest.raises(EncodeError, match="witness_count_mismatch"):
        encode_observation(changed, vocabulary=vocabulary)


def test_gpu_bridge_rejects_decoded_row_with_wrong_vocabulary_identity():
    """BLOCKER: an already-decoded P1v3Row cannot bypass the vocabulary binding."""
    from stpd.p1.v3.batch import wire_rows_to_gpu_batch

    vocabulary = combat_vocabulary()
    encoded = encode_observation(combat_observation(), vocabulary=vocabulary)
    document = vocabulary.to_json()
    namespaces = {name: [dict(entry) for entry in entries]
                  for name, entries in document["namespaces"].items()}
    cards = namespaces["card"]
    cards[0], cards[1] = cards[1], cards[0]
    wrong = Vocabulary(namespaces, version=document["version"])
    assert wrong.digest != vocabulary.digest
    assert wrong.version_token != vocabulary.version_token
    with pytest.raises(ValueError, match="wire_vocabulary"):
        wire_rows_to_gpu_batch([encoded.row], vocabulary=wrong)
    with pytest.raises(wire.WireError, match="wire_vocabulary"):
        wire.unpack_wire_row(encoded.wire, vocabulary=wrong)
    from dataclasses import replace

    bad_schema = replace(encoded.row, header=replace(
        encoded.row.header, schema_hash=schema.SCHEMA_HASH_U64 ^ 1))
    with pytest.raises(ValueError, match="wire_vocabulary"):
        wire_rows_to_gpu_batch([bad_schema], vocabulary=vocabulary)


def test_extension_bridge_binds_exact_canonical_public_paths_only():
    """MAJOR: a look-alike foreign leaf never feeds progress or counters."""
    from stpd.p1.v3.batch import GLOBAL_CARDS_PLAYED_INDEX, wire_rows_to_gpu_batch

    vocabulary = combat_vocabulary()
    base = encode_observation(combat_observation(), vocabulary=vocabulary)
    base_batch = wire_rows_to_gpu_batch(base.row, vocabulary=vocabulary)
    base_cards = float(base_batch.global_nums[0, GLOBAL_CARDS_PLAYED_INDEX])

    foreign = copy.deepcopy(combat_observation())
    foreign["scene"]["content"]["context"]["foreign"] = {
        "cards_played_this_turn": 999,
    }
    foreign_batch = wire_rows_to_gpu_batch(
        encode_observation(foreign, vocabulary=vocabulary).row, vocabulary=vocabulary)
    assert float(foreign_batch.global_nums[0, GLOBAL_CARDS_PLAYED_INDEX]) == base_cards

    progress = copy.deepcopy(combat_observation())
    progress["run"]["content"]["not_bosses_cleared"] = 3
    progress_batch = wire_rows_to_gpu_batch(
        encode_observation(progress, vocabulary=vocabulary).row, vocabulary=vocabulary)
    assert progress_batch.bosses_cleared.tolist() == [0]


def test_public_markov_context_and_intent_history_are_visible_but_not_private():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    first = encode_observation(observation, vocabulary=vocabulary)
    changed = copy.deepcopy(observation)
    changed["scene"]["content"]["context"]["cards_played_this_turn"] = 2
    second = encode_observation(changed, vocabulary=vocabulary)
    assert first.wire != second.wire
    changed = copy.deepcopy(observation)
    changed["scene"]["content"]["context"]["enemies"][0]["intent_history"][0][
        "label"] = "A different public rendered intent"
    third = encode_observation(changed, vocabulary=vocabulary)
    assert first.wire != third.wire


def test_audit_ordering_semantics_unordered_vs_ordered():
    from test_p1_input_v2 import combat_with_draw_pile

    observation = combat_with_draw_pile()
    vocabulary = fixture_vocabulary([observation])
    report = audit.audit_ordering_semantics(observation, vocabulary=vocabulary)
    assert report.unordered_checked >= 1
    assert report.ordered_checked >= 1
    # Direct checks on the richer combat row.
    rich = combat_observation()
    rich_vocab = combat_vocabulary()
    base = encode_observation(rich, vocabulary=rich_vocab).wire
    draw = copy.deepcopy(rich)
    draw["piles"]["content"]["zones"][0]["cards"].reverse()
    assert encode_observation(draw, vocabulary=rich_vocab).wire == base
    hand = copy.deepcopy(rich)
    hand["scene"]["content"]["hand"].reverse()
    assert encode_observation(hand, vocabulary=rich_vocab).wire != base
    discard = copy.deepcopy(rich)
    discard["piles"]["content"]["zones"][1]["cards"].reverse()
    assert encode_observation(discard, vocabulary=rich_vocab).wire != base


def test_audit_action_catalog_parity_exact_count_kind_operands_and_previews():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    report = audit.audit_action_catalog_parity(observation, observation["catalog"],
                                               encoded, vocabulary=vocabulary)
    assert (report.actions, report.operands, report.previews) == (5, 12, 6)
    fewer = copy.deepcopy(observation)
    fewer["catalog"].pop()
    with pytest.raises(audit.AuditError, match="parity_action_count"):
        audit.audit_action_catalog_parity(fewer, fewer["catalog"], encoded,
                                          vocabulary=vocabulary)
    moved = copy.deepcopy(observation)
    moved["catalog"][0]["target"] = "e2"
    with pytest.raises(audit.AuditError, match="parity_operands"):
        audit.audit_action_catalog_parity(moved, moved["catalog"], encoded,
                                          vocabulary=vocabulary)


# ---------------------------------------------------------------------------
# text dictionary, sizes and speed


def test_known_static_text_is_dictionary_ized_dynamic_text_is_kept():
    observation = combat_observation()
    vocabulary = Vocabulary({
        **COMBAT_DEFS,
        "card": [
            {"id": "STRIKE_IRONCLAD", "name": "Strike", "description": "Deal 6 damage."},
            {"id": "DEFEND_IRONCLAD", "name": "Defend", "description": "Gain 5 Block."},
            {"id": "BASH", "name": "Bash", "description": "Deal 8 damage. Apply 2 Vulnerable."},
            "ZAP",
        ],
    })
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    strike = [index for index, def_id in enumerate(row.cards.def_id)
              if int(def_id) == vocabulary.def_id("card", "STRIKE_IRONCLAD")
              and not int(row.cards.upgraded[index])]
    assert strike and int(row.cards.name_ref[strike[0]]) == 0
    assert int(row.cards.text_ref[strike[0]]) == 0
    upgraded = [index for index, def_id in enumerate(row.cards.def_id)
                if int(def_id) == vocabulary.def_id("card", "STRIKE_IRONCLAD")
                and int(row.cards.upgraded[index])]
    assert upgraded and int(row.cards.text_ref[upgraded[0]]) != 0
    unknown = [index for index, known in enumerate(row.cards.def_known) if int(known) == 0]
    assert unknown and int(row.cards.name_ref[unknown[0]]) != 0
    reasons = {reason for entry in encoded.coverage.entries.values()
               for reason in entry.dropped_reasons}
    assert "static_text_bound_to_definition" in reasons


def test_wire_size_has_no_fixed_slot_padding():
    from test_p1_input_v2 import public_state

    small = combat_observation(cards=1)
    large = combat_observation(cards=24)
    small_vocab = fixture_vocabulary([small])
    large_vocab = fixture_vocabulary([large])
    small_size = encode_observation(small, vocabulary=small_vocab).byte_size
    large_size = encode_observation(large, vocabulary=large_vocab).byte_size
    assert small_size < 5200
    assert large_size > small_size
    # 23 extra cards add less than the old fixed 16-slot empty-padding cost.
    assert large_size - small_size < 23 * 160
    assert encode_observation(public_state(), vocabulary=fixture_vocabulary(
        [public_state()])).byte_size < 1200


def test_real_repo_fixtures_roundtrip_cover_and_report_sizes(capsys):
    observations = all_fixtures()
    vocabulary = fixture_vocabulary(list(observations.values()))
    sizes = {}
    for name, observation in observations.items():
        encoded = encode_observation(observation, vocabulary=vocabulary)
        wire.unpack_wire_row(encoded.wire, vocabulary=vocabulary)
        expected = set(leaf_paths(observation, "$"))
        assert not expected - set(encoded.coverage.paths), name
        sizes[name] = encoded.byte_size
    assert sizes["public_state"] < 1200
    assert sizes["combat"] < 6000
    assert sizes["draw"] < 6000
    with capsys.disabled():
        print("\np1v3 wire bytes/row:",
              ", ".join(f"{name}={size}" for name, size in sizes.items()))


def test_encode_decode_speed_report(capsys):
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    rounds = 20
    start = time.perf_counter()
    for _ in range(rounds):
        encoded = encode_observation(observation, vocabulary=vocabulary)
    encode_ms = (time.perf_counter() - start) * 1000 / rounds
    start = time.perf_counter()
    for _ in range(rounds):
        wire.unpack_wire_row(encoded.wire, vocabulary=vocabulary)
    decode_ms = (time.perf_counter() - start) * 1000 / rounds
    assert encode_ms < 200 and decode_ms < 40
    with capsys.disabled():
        print(f"\np1v3 combat row: encode={encode_ms:.3f} ms/row, "
              f"decode={decode_ms:.3f} ms/row, bytes={encoded.byte_size}")


# ---------------------------------------------------------------------------
# purity / mutation controls


def test_encode_is_a_pure_function_of_public_content():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    before = copy.deepcopy(observation)
    first = encode_observation(observation, vocabulary=vocabulary)
    second = encode_observation(observation, vocabulary=vocabulary)
    assert observation == before
    assert first.wire == second.wire
    assert first.receipt.choice_ids == second.receipt.choice_ids


def test_unknown_future_public_leaf_gets_typed_extension_not_a_drop():
    observation = combat_observation()
    observation["scene"]["content"]["surface"]["future_public_score"] = 17
    observation["scene"]["content"]["surface"]["future_public_note"] = "hello"
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    fields = [row.texts.text(int(row.extensions.field_ref[index]))
              if int(row.extensions.field_ref[index]) else ""
              for index in range(row.extensions.count)]
    assert any("future_public_score" in value for value in fields)
    numeric = [index for index, value in enumerate(fields)
               if "future_public_score" in value]
    assert numeric
    extension = row.extensions
    assert extension.dtype[numeric[0]] == int(schema.ExtensionDType.I64)
    assert int(extension.value[numeric[0]]) == 17
    assert any(path.endswith("future_public_score") for path in encoded.coverage.paths)
    assert any(path.endswith("future_public_note") for path in encoded.coverage.paths)
    wire.unpack_wire_row(encoded.wire, vocabulary=vocabulary)


def test_private_aliases_never_enter_the_wire():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    for alias in ("p1", "e1", "e2", "c1", "potion1"):
        assert alias.encode() not in encoded.wire
    # Labels are public text and remain.
    assert b"Strike -> Cultist" in encoded.wire


def test_deterministic_ascii_and_surrogate_public_text():
    observation = combat_observation()
    observation["scene"]["content"]["surface"]["future_public_note"] = "public \u4f60\u597d"
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    wire.unpack_wire_row(encoded.wire, vocabulary=vocabulary)
    assert "public \u4f60\u597d" in encoded.row.texts.blob.decode("utf-8")


def test_explicit_extension_field_registry_uses_stable_id_not_path_text():
    observation = combat_observation()
    observation["scene"]["content"]["surface"]["future_public_score"] = 17
    vocabulary = combat_vocabulary().extend(
        fields=["$.scene.content.surface.future_public_score"])
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    registered = [index for index in range(row.extensions.count)
                  if int(row.extensions.field_id[index]) ==
                  vocabulary.field_id("$.scene.content.surface.future_public_score")]
    assert len(registered) == 1
    index = registered[0]
    assert int(row.extensions.field_ref[index]) == 0
    assert int(row.extensions.dtype[index]) == int(schema.ExtensionDType.I64)
    assert int(row.extensions.value[index]) == 17


def test_unknown_action_preview_and_operand_extras_are_preserved():
    observation = combat_observation()
    observation["catalog"][0]["previews"][0]["future_preview_field"] = 9
    observation["catalog"][0]["future_operand_note"] = {"nested": "public"}
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    decoded = wire.unpack_wire_row(encoded.wire, vocabulary=vocabulary)
    assert decoded.actions.count == 5
    extra = decoded.texts.text(int(decoded.actions.extra_ref[0]))
    assert "future_preview_field" in extra
    assert "future_operand_note" in extra
    assert encoded.receipt.action_kinds[0] == "combat.play_card"


def test_action_label_changes_observation_digest_not_catalog_digest():
    observation = combat_observation()
    vocabulary = combat_vocabulary()
    first = encode_observation(observation, vocabulary=vocabulary)
    changed = copy.deepcopy(observation)
    changed["catalog"][0]["label"] = "Strike -> a different public label"
    second = encode_observation(changed, vocabulary=vocabulary)
    assert first.row.header.catalog_sha256 == second.row.header.catalog_sha256
    assert first.row.header.observation_sha256 != second.row.header.observation_sha256
    assert first.wire != second.wire
