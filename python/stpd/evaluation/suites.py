"""Versioned evaluation seed plans and the collection/training exclusion query."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..game_seed import derive_game_seed, require_canonical_game_seed

MANIFEST_ROOT = Path(__file__).resolve().parent / "suites"
FOUR_AGENT_SUITE_ID = "ref-first-four-10-20261023"
CHARACTERS = ("Defect", "Ironclad", "Silent", "Regent", "Necrobinder")
CHECKPOINT_SUITE_ID = "ref-checkpoints-20261024"
RL3_LEARNING_CURVE_SUITE_ID = "managed-rl3-learning-curve-100-20261030-Defect-a0"
# The fixed A10 learning-curve suite (owner D3, 2026-11-14): reported apart from the A0 100.
RL5_A10_CURVE_SUITE_ID = "managed-rl5-learning-curve-50-20261114-Defect-a10"
# The fixed A0 300 (#591): the A0 100 (ordinals 1..100, so results pair by seed with every
# A0 100 round) plus 200 new seeds of its own id. Never the sealed set (RL5_INT_SEALED_*).
RL5_A0_CURVE_300_SUITE_ID = "managed-rl5-learning-curve-300-20261117-Defect-a0"
RL5_INT_SEALED_PREFIX = "managed-rl5-int-sealed-20261112-Defect"
RL5_INT_SEALED_COUNTS = {0: 300, 10: 100}
RL5_RECIPE_A_HOLDOUT_SEED_NAMESPACE = "managed-rl5-recipe-a-holdout-600-20261128-Defect"
RL5_RECIPE_A_HOLDOUT_SUITE_IDS = {
    f"{RL5_RECIPE_A_HOLDOUT_SEED_NAMESPACE}-a{ascension}{suffix}": (ascension, start, end)
    for ascension in (0, 10)
    for suffix, start, end in (("", 1, 600), ("-part1", 1, 300), ("-part2", 301, 600))
}


def checkpoint_reference_manifest(game_version: str, character: str = "Defect",
                                  ascension: int = 0) -> dict[str, Any]:
    """One frozen fresh paired seed set; model selection is a separate input."""
    four_agent_reference_manifest(game_version)
    if (character not in CHARACTERS or type(ascension) is not int
            or ascension not in {0, 10} or ascension == 10 and character != "Defect"):
        raise ValueError("unsupported checkpoint evaluation scenario")
    count = 10 if character == "Defect" and ascension == 0 else 2
    name = f"{CHECKPOINT_SUITE_ID}-{character}-a{ascension}"
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": name, "version": "1.0.0",
            "game_version": game_version, "character": character, "ascension": ascension,
            "host": "Reference", "purpose": "checkpoint_reference", "episode_count": count,
            "seed_derivation": "derive_game_seed(suite_id, ordinal_1_based)",
            "seeds": [derive_game_seed(name, i) for i in range(1, count + 1)]}


def t2_managed_manifest(game_version: str, ascension: int = 0) -> dict[str, Any]:
    """Fixed T2+ evaluation set: preserve original 10/2, extend to 40/10."""
    original = checkpoint_reference_manifest(game_version, "Defect", ascension)
    count = 40 if ascension == 0 else 10
    name = f"managed-t2-fixed-20261028-Defect-a{ascension}"
    seeds = original["seeds"] + [derive_game_seed(name, i)
                                for i in range(len(original["seeds"]) + 1, count + 1)]
    return {**original, "suite_id": name, "host": "Managed", "purpose": "fixed_evaluation_only",
            "episode_count": count, "seeds": seeds,
            "seed_derivation": ("original checkpoint 10/2 prefix; "
                                "derive_game_seed(T2 suite, ordinal)"),
            "collection_training_RL": "forbidden"}


def rl3_learning_curve_manifest(game_version: str) -> dict[str, Any]:
    """Fresh 100-seed Managed set; never collect or train on these seeds."""
    four_agent_reference_manifest(game_version)
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": RL3_LEARNING_CURVE_SUITE_ID,
            "version": "1.0.0", "game_version": game_version, "character": "Defect",
            "ascension": 0, "host": "Managed", "purpose": "fixed_evaluation_only",
            "episode_count": 100,
            "seed_derivation": "derive_game_seed(suite_id, ordinal_1_based)",
            "seeds": [derive_game_seed(RL3_LEARNING_CURVE_SUITE_ID, i)
                      for i in range(1, 101)], "collection_training_RL": "forbidden"}


def rl5_a10_curve_manifest(game_version: str) -> dict[str, Any]:
    """Fresh 50-seed Managed A10 set; never collect or train on these seeds."""
    four_agent_reference_manifest(game_version)
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": RL5_A10_CURVE_SUITE_ID,
            "version": "1.0.0", "game_version": game_version, "character": "Defect",
            "ascension": 10, "host": "Managed", "purpose": "fixed_evaluation_only",
            "episode_count": 50,
            "seed_derivation": "derive_game_seed(suite_id, ordinal_1_based)",
            "seeds": [derive_game_seed(RL5_A10_CURVE_SUITE_ID, i) for i in range(1, 51)],
            "collection_training_RL": "forbidden"}


def rl5_a0_curve_300_manifest(game_version: str) -> dict[str, Any]:
    """The A0 100 seeds then 200 derived from this suite id; never collect or train on these."""
    first = rl3_learning_curve_manifest(game_version)
    return {**first, "suite_id": RL5_A0_CURVE_300_SUITE_ID, "episode_count": 300,
            "seed_derivation": ("ordinals 1..100: the A0 100 (RL3 suite); 101..300: "
                                "derive_game_seed(suite_id, ordinal_1_based)"),
            "seeds": first["seeds"] + [derive_game_seed(RL5_A0_CURVE_300_SUITE_ID, i)
                                       for i in range(101, 301)]}


def rl5_recipe_a_holdout_manifest(game_version: str, suite_id: str) -> dict[str, Any]:
    """Freeze the same 600 Defect seeds at A0 and A10, in two execution halves."""
    four_agent_reference_manifest(game_version)
    ascension, first, last = RL5_RECIPE_A_HOLDOUT_SUITE_IDS[suite_id]
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": suite_id, "version": "1.0.0",
            "game_version": game_version, "character": "Defect", "ascension": ascension,
            "host": "Managed", "purpose": "fixed_evaluation_only", "episode_count": last - first + 1,
            "seed_derivation": (
                f'derive_game_seed("{RL5_RECIPE_A_HOLDOUT_SEED_NAMESPACE}", ordinal_1_based), '
                f"ordinals {first}..{last}"),
            "seeds": [derive_game_seed(RL5_RECIPE_A_HOLDOUT_SEED_NAMESPACE, i)
                      for i in range(first, last + 1)],
            "collection_training_RL": "forbidden"}


def rl5_int_sealed_manifest(game_version: str, ascension: int = 0) -> dict[str, Any]:
    """RL5 INT acceptance seeds, sealed before the first fast-chain long run.

    Used only when the RL5 INT card closes; never collected, trained, tuned or
    used as a diagnostic set before that.
    """
    four_agent_reference_manifest(game_version)
    if type(ascension) is not int or ascension not in RL5_INT_SEALED_COUNTS:
        raise ValueError("unsupported RL5 INT sealed scenario")
    name = f"{RL5_INT_SEALED_PREFIX}-a{ascension}"
    count = RL5_INT_SEALED_COUNTS[ascension]
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": name, "version": "1.0.0",
            "game_version": game_version, "character": "Defect", "ascension": ascension,
            "host": "Managed", "purpose": "sealed_int_acceptance", "episode_count": count,
            "seed_derivation": "derive_game_seed(suite_id, ordinal_1_based)",
            "seeds": [derive_game_seed(name, i) for i in range(1, count + 1)],
            "collection_training_RL": "forbidden"}


def four_agent_reference_manifest(game_version: str) -> dict[str, Any]:
    """A new ten-seed reservation; bind the actual game version before use."""
    if (not isinstance(game_version, str) or not game_version.startswith("v")
            or not 2 <= len(game_version) <= 80
            or any(not (c.isascii() and (c.isalnum() or c in ".-+")) for c in game_version)):
        raise ValueError("explicit exact game version required")
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": FOUR_AGENT_SUITE_ID,
            "version": "1.0.0", "game_version": game_version, "character": "Defect",
            "ascension": 0, "host": "Reference", "purpose": "paired_reference",
            "episode_count": 10,
            "seed_derivation": "derive_game_seed(suite_id, ordinal_1_based)",
            "seeds": [derive_game_seed(FOUR_AGENT_SUITE_ID, i) for i in range(1, 11)]}


def diagnostic_reference_manifest(game_version: str, group_id: str, count: int) -> dict[str, Any]:
    """Small engineering group, separate from every reserved evaluation suite."""
    # Reuse the existing exact-version grammar, retaining the final suite unchanged.
    four_agent_reference_manifest(game_version)
    if (not isinstance(group_id, str) or len(group_id) != 32
            or any(c not in "0123456789abcdef" for c in group_id)
            or type(count) is not int or not 1 <= count <= 10):
        raise ValueError("diagnostic group identity and 1..10 seeds required")
    suite_id = "ref-diagnostic-" + group_id
    seeds = [derive_game_seed(suite_id, i) for i in range(1, count + 1)]
    if any(seed_membership(seed) for seed in seeds):
        raise ValueError("diagnostic seed overlaps a reserved evaluation seed")
    return {"schema": "stpd/evaluation-suite-v1", "suite_id": suite_id,
            "version": "1.0.0", "group_id": group_id, "game_version": game_version,
            "character": "Defect", "ascension": 0, "host": "Reference",
            "purpose": "diagnostic_reference", "episode_count": count,
            "seed_derivation": "derive_game_seed(suite_id, ordinal_1_based)", "seeds": seeds}


def load_suite(name: str) -> dict[str, Any]:
    if name not in suite_names():
        raise ValueError("unknown evaluation suite")
    value: dict[str, Any] = json.loads((MANIFEST_ROOT / f"{name}.json").read_text(encoding="utf-8"))
    character = name[4:-4] if name.startswith("gen-") else "Defect"
    count = (
        200
        if name.startswith("gen-")
        else {
            "smoke-20": 20,
            "dev-500": 500,
            "test-1000": 1000,
            "ref-20": 20,
        }[name]
    )
    purpose = (
        "generalization"
        if name.startswith("gen-")
        else {
            "smoke-20": "smoke",
            "dev-500": "development",
            "test-1000": "held_out",
            "ref-20": "paired_reference",
        }[name]
    )
    if (
        value.get("purpose") != purpose
        or value.get("version") != "1.0.0"
        or value.get("game_version") != "v0.111.0"
        or value.get("character") != character
        or value.get("ascension") != 0
        or value.get("episode_count") != count
        or value.get("host") != ("Reference" if name == "ref-20" else "Managed")
    ):
        raise ValueError("evaluation suite manifest configuration changed")
    expected = [derive_game_seed(name, i + 1) for i in range(count)]
    if (
        value["schema"] != "stpd/evaluation-suite-v1"
        or value["suite_id"] != name
        or value["seeds"] != expected
        or len(set(expected)) != len(expected)
    ):
        raise ValueError("evaluation suite manifest identity changed")
    return value


def suite_names() -> tuple[str, ...]:
    return (
        "smoke-20",
        "dev-500",
        "test-1000",
        "ref-20",
        *(f"gen-{character}-200" for character in CHARACTERS),
    )


def seed_membership(seed: str) -> tuple[str, ...]:
    """All reserved evaluation sets, including the sealed test set, without exposure."""
    return _membership_index().get(require_canonical_game_seed(seed), ())


@lru_cache(maxsize=1)
def _membership_index() -> dict[str, tuple[str, ...]]:
    # The reserved sets are frozen, versioned package facts. Build the seed ->
    # suites index once per process instead of rereading and revalidating every
    # manifest for each queried seed. Order per seed is the original order:
    # legacy suites, the four-agent reservation, checkpoint, T2, learning curve,
    # RL5 INT sealed.
    rl3 = rl3_learning_curve_manifest("v0.111.0")
    a10 = rl5_a10_curve_manifest("v0.111.0")
    a300 = rl5_a0_curve_300_manifest("v0.111.0")
    sets: list[tuple[str, list[str]]] = [
        *((name, load_suite(name)["seeds"]) for name in suite_names()),
        (FOUR_AGENT_SUITE_ID, [derive_game_seed(FOUR_AGENT_SUITE_ID, i) for i in range(1, 11)]),
        *((m["suite_id"], m["seeds"]) for m in (
            *(checkpoint_reference_manifest("v0.111.0", character) for character in CHARACTERS),
            checkpoint_reference_manifest("v0.111.0", "Defect", 10),
        )),
        *((m["suite_id"], m["seeds"]) for m in (t2_managed_manifest("v0.111.0", a)
                                                for a in (0, 10))),
        (rl3["suite_id"], rl3["seeds"]),
        (a10["suite_id"], a10["seeds"]),
        (a300["suite_id"], a300["seeds"]),
        *((m["suite_id"], m["seeds"]) for m in (rl5_int_sealed_manifest("v0.111.0", a)
                                                for a in RL5_INT_SEALED_COUNTS)),
        *((suite_id, rl5_recipe_a_holdout_manifest("v0.111.0", suite_id)["seeds"])
          for suite_id, (_, first, last) in RL5_RECIPE_A_HOLDOUT_SUITE_IDS.items()
          if first == 1 and last == 600),
    ]
    index: dict[str, list[str]] = {}
    for suite_id, seeds in sets:
        for member in dict.fromkeys(seeds):
            index.setdefault(member, []).append(suite_id)
    return {member: tuple(ids) for member, ids in index.items()}


def require_non_evaluation_seed(seed: str) -> str:
    if seed_membership(seed):
        raise ValueError("evaluation seed is reserved; collection/training is forbidden")
    return require_canonical_game_seed(seed)
