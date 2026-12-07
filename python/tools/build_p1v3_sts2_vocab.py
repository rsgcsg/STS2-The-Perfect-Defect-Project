#!/usr/bin/env python3
"""Build the frozen full STS2 v0.111.0 ``stpd/p1-v3-vocab-1`` vocabulary.

Inputs are strictly repository-committed public artifacts (never proprietary
game binaries or translated prose):

1. ``components/direct-host/fixtures/p1v3_vocab_v1.json`` — preserved at the
   front of every namespace so existing synthetic/unit fixtures stay known.
2. ``python/stpd/p1/public_vocabulary_v1.json`` — the reviewed v0.111.0 public
   definition ID inventory (cards, monsters, relics, potions, powers, orbs,
   enchantments, characters, acts, events, keywords, afflictions, ancients).
3. The direct-host C# action kinds, ``IntentType`` names, and ``$.*`` extension
   field paths emitted by ``DirectHost.Core`` and ``Sts2Headless``.

The output is written in canonical ``Vocabulary.dumps()`` form so Python
``Vocabulary.loads()``, C99 ``_fast_bridge`` and C# ``DefVocab.LoadJson()``
compute the exact same SHA-256 ``digest`` and 64-bit ``version_token``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from stpd.p1.rl6_model import Rl6ModelConfig  # noqa: E402
from stpd.p1.v3.vocab import NAMESPACES, Definition, Vocabulary  # noqa: E402

BASE_VOCAB_PATH = REPO_ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"
PUBLIC_VOCAB_PATH = REPO_ROOT / "python" / "stpd" / "p1" / "public_vocabulary_v1.json"
DEFAULT_OUTPUT_PATH = (
    REPO_ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_sts2_v01110.json"
)
P1_GLOBAL_FIXTURES = (
    REPO_ROOT / "components" / "connector" / "sdk" / "typescript" / "test" / "fixtures" / "p1-global"
)

# Namespaces populated with the full v0.111.0 public definition inventory.
# C# looks up character + act IDs in "character" and companions/bosses in "enemy".
ENTITY_NAMESPACES: tuple[str, ...] = (
    "card",
    "relic",
    "potion",
    "enemy",
    "event",
    "orb",
    "companion",
    "status",
    "keyword",
    "enchant",
    "character",
)

# Exact C# DirectHost / P1ActionLowering / Sts2Headless action kinds.
# Must stay strictly below Rl6ModelConfig.num_action_kinds (64).
DIRECT_HOST_ACTIONS: tuple[str, ...] = (
    # Core P1v3 fixture & combat/reward/shop/event/select/map actions
    "combat.play_card",
    "combat.use_potion",
    "combat.end_turn",
    "potion.use",
    "potion.discard",
    "reward.take",
    "reward.take_card",
    "reward.skip",
    "shop.buy",
    "shop.purge",
    "shop.leave",
    "event.choose",
    "event.continue",
    "select.pick",
    "select.deselect",
    "select.confirm",
    "select.skip",
    "selector.select",
    "selector.finish",
    "map.move",
    "map.choose",
    # Relic / upgrade / deck / bundle / crystal_sphere / run actions
    "relic.choose",
    "relic.skip",
    "upgrade.choose",
    "upgrade.deselect",
    "upgrade.confirm",
    "upgrade.finish",
    "upgrade.cancel",
    "upgrade.cancel_preview",
    "upgrade.toggle_view",
    "deck.select_card",
    "deck.deselect_card",
    "deck.preview",
    "deck.confirm",
    "deck.cancel",
    "deck.cancel_preview",
    "deck.toggle_view",
    "bundle.select",
    "bundle.preview",
    "bundle.confirm",
    "bundle.cancel_preview",
    "crystal_sphere.click",
    "run.abandon",
    "run.abandon_cancel",
    # Native Sts2Headless fallback action kinds
    "native.proceed",
    "native.reward_alternative",
    "native.reward_skip",
    "native.reward_take",
    "native.shop_buy_card",
    "native.shop_buy_potion",
    "native.shop_buy_relic",
    "native.shop_close",
    "native.shop_open",
    "native.treasure_open",
    "native.treasure_relic",
    "native.treasure_skip",
)

# STS2 IntentType.ToString() values plus canonical uppercase/lowercase names.
STS2_INTENT_NAMES: tuple[str, ...] = (
    "Attack",
    "SingleAttack",
    "MultiAttack",
    "Defend",
    "Buff",
    "Debuff",
    "DebuffStrong",
    "Status",
    "CardDebuff",
    "Summon",
    "Sleep",
    "Stun",
    "Escape",
    "DeathBlow",
    "Heal",
    "Hidden",
    "Unknown",
    "AttackDefend",
    "AttackBuff",
    "AttackDebuff",
    "DefendBuff",
    "DefendDebuff",
    "Strategic",
    "Special",
    "attack",
    "defend",
    "buff",
    "debuff",
    "status",
    "unknown",
    "ATTACK",
    "BUFF",
    "DEBUFF",
    "STATUS",
    "SUMMON",
    "SLEEP",
    "STUN",
    "ESCAPE",
    "HEAL",
    "HIDDEN",
)

# All extension field paths emitted by C# Sts2Headless and recognized by batch.py.
EXTENSION_FIELDS: tuple[str, ...] = (
    "$.card.affliction_amount",
    "$.card.affliction_id",
    "$.card.cost_x",
    "$.card.replay_count",
    "$.combat.attacks_played_this_turn",
    "$.combat.cards_played_this_turn",
    "$.combat.powers_played_this_turn",
    "$.combat.skills_played_this_turn",
    "$.map.free_travel_is_used_up",
    "$.map.free_travel_times_used",
    "$.run.bosses_cleared",
    "$.status.logical_amount",
    "$.run.content.boss_clearance.count",
    "$.run.boss_clearance.count",
    "$.run.content.bosses_cleared",
    "$.scene.content.context.cards_played_this_turn",
    "$.scene.content.context.attacks_played_this_turn",
    "$.scene.content.context.skills_played_this_turn",
    "$.scene.content.context.powers_played_this_turn",
    "$.scene.content.context.turn_number",
    "$.run.content.free_travel.times_used",
    "$.run.content.free_travel.is_used_up",
    "$.enemy.intent_history.length",
    "$.enemy.intent_history.attack_count",
    "$.enemy.intent_history.slot0.kind",
    "$.enemy.intent_history.slot1.kind",
    "$.enemy.intent_history.slot2.kind",
    "$.enemy.intent_history.slot3.kind",
    "$.enemy.intent_history.slot0.signature",
    "$.enemy.intent_history.slot1.signature",
    "$.enemy.intent_history.slot2.signature",
    "$.enemy.intent_history.slot3.signature",
)


def _fixture_extra_ids() -> list[str]:
    """Collect any extra public definition_ids present in p1-global fixtures."""
    extra: set[str] = set()
    if not P1_GLOBAL_FIXTURES.is_dir():
        return []

    def walk(obj: object) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.endswith("definition_id") and isinstance(value, str) and value:
                    extra.add(value)
                walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    for path in sorted(P1_GLOBAL_FIXTURES.glob("*.json")):
        walk(json.loads(path.read_bytes()))
    extra.discard("UNKNOWN")
    return sorted(extra)


def build_sts2_vocabulary() -> Vocabulary:
    base = Vocabulary.loads(BASE_VOCAB_PATH.read_bytes())
    public_doc = json.loads(PUBLIC_VOCAB_PATH.read_bytes())
    public_ids = sorted({
        item for item in public_doc["ids"]
        if isinstance(item, str) and item and item not in ("[UNK]", "UNKNOWN")
    } | set(_fixture_extra_ids()) | {"ACT_1", "ACT_2", "ACT_3", "ACT_4"})

    namespaces: dict[str, list[Definition]] = {}
    for space in NAMESPACES:
        entries: list[Definition] = []
        seen: set[str] = set()

        def add(defn: Definition) -> None:
            if defn.id and defn.id not in seen:
                seen.add(defn.id)
                entries.append(defn)

        # Preserve every base fixture definition first (including name/description).
        for defn in base.entries(space)[1:]:
            add(defn)

        if space in ENTITY_NAMESPACES:
            for item in public_ids:
                add(Definition(item))
        elif space == "action":
            for item in DIRECT_HOST_ACTIONS:
                add(Definition(item))
        elif space == "intent":
            for item in STS2_INTENT_NAMES:
                add(Definition(item))
        elif space == "field":
            for item in EXTENSION_FIELDS:
                add(Definition(item))

        namespaces[space] = entries

    vocab = Vocabulary(namespaces, version=1)
    model_cfg = Rl6ModelConfig.mfast_256()
    action_count = len(vocab.entries("action")) - 1
    if action_count >= model_cfg.num_action_kinds:
        raise ValueError(
            f"action namespace count {action_count} >= "
            f"num_action_kinds {model_cfg.num_action_kinds}"
        )
    for space in ENTITY_NAMESPACES:
        space_count = len(vocab.entries(space)) - 1
        if space_count >= model_cfg.vocab_size:
            raise ValueError(
                f"{space} namespace count {space_count} >= "
                f"vocab_size {model_cfg.vocab_size}"
            )
    return vocab


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    vocab = build_sts2_vocabulary()
    raw = vocab.dumps()
    reloaded = Vocabulary.loads(raw)
    assert reloaded.digest == vocab.digest
    assert reloaded.version_token == vocab.version_token
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    counts = {space: len(vocab.entries(space)) - 1 for space in NAMESPACES}
    print(json.dumps({
        "output": str(args.output),
        "bytes": len(raw),
        "digest": vocab.digest,
        "version_token": vocab.version_token,
        "counts": counts,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
