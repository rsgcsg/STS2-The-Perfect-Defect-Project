"""Explicit, bounded CUDA-graph capture plans for RL6 inference.

``CudaGraphBucketRunner`` keeps one static input batch, one static output and
one ``torch.cuda.CUDAGraph`` per ``(scene_len, action_len, padded_rows)`` key.
Its historical policy captures on the first live batch of every graphable key,
so rare shapes keep adding graphs and VRAM for the life of the process.  This
module describes an opt-in compact plan instead: a finite, explicit key set is
captured before serving, and every other key takes the runner's existing raw
eager path.  No dynamic capture and no extra Inductor compilation are involved.

The plan is pure host-side data (no ``torch`` import), so it can be validated
and unit-tested without CUDA.  ``CudaGraphBucketRunner(compact_plan=...)``
enforces it.  The constructor default is ``None``: the historical lazy-capture
behaviour is unchanged unless a caller explicitly passes a plan.

Evidence for the production default: the compiled inference warmup has
pre-captured ``(64, 16)`` and ``(96, 16)`` across the six production row tiers
``16, 32, 64, 128, 256, 512`` since the tenth RL6 round.  R14 workers recorded
``warmup_graph_captures == 12`` each and a further 28-32 lazy captures per
process.  The compact plan keeps exactly the twelve startup keys; the lazy tail
becomes explicit eager traffic and is counted as ``not_in_graph_plan`` or
``graph_not_captured`` rather than silently growing the graph set.

Integration contract: the serving entry point must capture exactly the planned
keys before serving.  The compiled warmup requests exactly these twelve keys
when ``max_batch_rows`` is in ``[512, 1024)``; any other value must align its
warmup row set with the plan (or the plan with it) before enabling compact mode.
Never retry capture from a hot weight update, parity probe or benchmark timing
loop -- ``run`` never captures in compact mode.  A benchmark that enables a
compact plan must call ``capture`` explicitly before timing.  A plan miss is
always explicit eager traffic, never a new graph.

This is a local candidate only: throughput and VRAM savings are unmeasured until
a CUDA/Friday run compares it with the current default.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

# The compiled production warmup core (R10-R14); see ``warmup_graphs`` in
# ``rl6_inference.py``.  Keep this list in sync with the serving warmup if a
# future round chooses different hot shapes.
PRODUCTION_SCENE_ACTION: tuple[tuple[int, int], ...] = ((64, 16), (96, 16))

# The six batch buckets the compiled warmup covers, capped at the stage-3
# ``max_batch_rows = 512``.  Rows above 512 are exact-length overflow and are
# deliberately not part of the compact production plan.
PRODUCTION_ROW_TIERS: tuple[int, ...] = (16, 32, 64, 128, 256, 512)

# ``Rl6InferenceRuntime`` accepts ``max_batch_rows`` up to 4096.  A plan tier
# above that can never be a production batch, so reject it at construction.
MAX_ROW_TIER = 4096

GraphKey = tuple[int, int, int]


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"rl6_compact_plan_{name}_must_be_positive_integers")
    return value


@dataclass(frozen=True)
class CompactGraphPlan:
    """A finite set of static ``(scene, action, padded_rows)`` graph keys.

    ``scene_action`` and ``row_tiers`` must be sorted and unique so two
    logically identical plans compare and describe identically.  The resulting
    key set is every cross product entry, which is what the runner can capture:
    a graph needs one fixed scene length, action length and padded row count.
    """

    scene_action: tuple[tuple[int, int], ...]
    row_tiers: tuple[int, ...]

    def __post_init__(self) -> None:
        pairs: list[tuple[int, int]] = []
        for pair in self.scene_action:
            if len(pair) != 2:
                raise ValueError("rl6_compact_plan_scene_action_must_be_pairs")
            scene = _positive_int(pair[0], "scene")
            action = _positive_int(pair[1], "action")
            pairs.append((scene, action))
        if not pairs:
            raise ValueError("rl6_compact_plan_scene_action_must_not_be_empty")
        if len(set(pairs)) != len(pairs):
            raise ValueError("rl6_compact_plan_scene_action_must_be_unique")
        if tuple(sorted(pairs)) != tuple(pairs):
            raise ValueError("rl6_compact_plan_scene_action_must_be_sorted")
        rows = tuple(_positive_int(value, "row") for value in self.row_tiers)
        if not rows:
            raise ValueError("rl6_compact_plan_row_tiers_must_not_be_empty")
        if len(set(rows)) != len(rows):
            raise ValueError("rl6_compact_plan_row_tiers_must_be_unique")
        if tuple(sorted(rows)) != rows:
            raise ValueError("rl6_compact_plan_row_tiers_must_be_sorted")
        if rows[-1] > MAX_ROW_TIER:
            raise ValueError("rl6_compact_plan_row_tier_exceeds_service_limit")
        object.__setattr__(self, "scene_action", tuple(pairs))
        object.__setattr__(self, "row_tiers", rows)

    @classmethod
    def production(cls) -> CompactGraphPlan:
        """The twelve evidence-based compiled-warmup keys (R10-R14)."""
        return cls(PRODUCTION_SCENE_ACTION, PRODUCTION_ROW_TIERS)

    @classmethod
    def from_keys(cls, keys: Iterable[Sequence[int]]) -> CompactGraphPlan:
        """Build the smallest plan that contains exactly ``keys``.

        Useful for tests, benchmark plans and a serving warmup that already has
        an explicit shape list: the plan is the sorted unique cross product of
        the observed ``(scene, action, rows)`` triples.
        """
        triples: set[tuple[int, int, int]] = set()
        for key in keys:
            if len(key) != 3:
                raise ValueError("rl6_compact_plan_keys_must_be_triples")
            triples.add((_positive_int(key[0], "scene"),
                         _positive_int(key[1], "action"),
                         _positive_int(key[2], "row")))
        if not triples:
            raise ValueError("rl6_compact_plan_keys_must_not_be_empty")
        pairs = tuple(sorted({(scene, action) for scene, action, _ in triples}))
        rows = tuple(sorted({rows for _, _, rows in triples}))
        plan = cls(pairs, rows)
        if set(plan.keys) != triples:
            # The cross product is intentional: a plan that mentions
            # (64, 16, 16) and (96, 16, 32) also plans (64, 16, 32) and
            # (96, 16, 16).  Refuse a caller that expected a sparse set instead
            # of silently capturing four keys.
            raise ValueError("rl6_compact_plan_keys_must_be_a_cross_product")
        return plan

    @property
    def keys(self) -> tuple[GraphKey, ...]:
        """Every planned key, sorted by scene, action and padded rows."""
        return tuple((scene, action, rows)
                     for scene, action in self.scene_action
                     for rows in self.row_tiers)

    @property
    def graph_count(self) -> int:
        return len(self.scene_action) * len(self.row_tiers)

    def contains(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 3:
            return False
        return (key[2] in self.row_tiers
                and (key[0], key[1]) in self.scene_action)

    def __contains__(self, key: object) -> bool:
        return self.contains(key)

    def describe(self) -> dict[str, Any]:
        """A JSON-safe summary for a startup report or a Friday readout."""
        return {
            "scene_action": [list(pair) for pair in self.scene_action],
            "row_tiers": list(self.row_tiers),
            "keys": [list(key) for key in self.keys],
            "graph_count": self.graph_count,
        }
