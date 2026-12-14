"""Explicit, bounded CUDA-graph capture plans for RL6 inference.

``CudaGraphBucketRunner`` keeps one static input batch, one static output and
one ``torch.cuda.CUDAGraph`` per ``(scene_len, action_len, padded_rows)`` key.
Its historical policy captures on the first live batch of every graphable key,
so rare shapes keep adding graphs and VRAM for the life of the process.  This
module describes an opt-in compact plan instead: a finite, explicit key set is
captured before serving, and every other key takes the runner's existing raw
eager path.  No dynamic capture and no extra Inductor compilation are involved.

``CompactGraphPreset`` adds the R18+ shape policy on top of that key set.  The
``r18plus_compact`` preset spends fine row tiers (16..256) only on the hot
``(31, 16)``, ``(96, 16)`` and ``(96, 32)`` shapes and leaves every other pair
on the coarse pre-R18 tiers, so a hot tier can never change a rare shape's
padded batch size and turn its graph hit into an eager fallback.  The runner
carries those overrides as ``per_shape_batch_buckets`` and shares one CUDA graph
pool across all of a runner's captured graphs (replays are serialized under the
runtime's model lock).

The plan is pure host-side data (no ``torch`` import), so it can be validated
and unit-tested without CUDA.  ``CudaGraphBucketRunner(compact_plan=...)``
enforces it.  The constructor default is ``None``: the historical lazy-capture
behaviour is unchanged unless a caller explicitly passes a plan.

Evidence for the production warmup: the compiled inference warmup has
pre-captured ``(64, 16)`` and ``(96, 16)`` across the six row tiers
``16, 32, 64, 128, 256, 512`` since the tenth RL6 round.  R14 workers recorded
``warmup_graph_captures == 12`` each.  Compact serving is narrower: the runtime
caps its compact row tiers at 256, so ``max_batch_rows=512`` produces the ten
keys actually observed in R15 W8 (five row tiers x two scene/action pairs).
``CompactGraphPlan.production()`` keeps the twelve warmup keys for that caller;
``CompactGraphPlan.serving(max_batch_rows)`` describes the compact runtime set.
R15 W8 attributed 44,188 of 281,379 batches to ``not_in_graph_plan``, but the
published per-process stats only count reasons, not the missed keys.

Integration contract: the serving entry point must capture exactly the planned
keys before serving.  Never retry capture from a hot weight update, parity probe
or benchmark timing loop -- ``run`` never captures in compact mode.  A benchmark
that enables a compact plan must call ``capture`` explicitly before timing.  A
plan miss is always explicit eager traffic, never a new graph.

``GraphShapeTally`` is the bounded, host-only counter that records which keys
actually hit or miss.  ``CompactGraphPlan.from_counts`` turns a previous run's
counters into a finite explicit plan.  Both are pure Python and do not capture,
compile or replay anything.  Plan selection is deliberately a startup decision:
collect counts in one bounded run, persist ``GraphShapeTally.traffic_rows()``,
then build and capture the next plan before serving.  ``run`` never adapts or
adds a graph on the hot path.

This is a local candidate only: throughput and VRAM savings are unmeasured until
a CUDA/Friday run compares it with the current default.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# The compiled production warmup core (R10-R14); see ``warmup_graphs`` in
# ``rl6_inference.py``.  Keep this list in sync with the serving warmup if a
# future round chooses different hot shapes.
PRODUCTION_SCENE_ACTION: tuple[tuple[int, int], ...] = ((64, 16), (96, 16))

# The six batch buckets the compiled warmup covers, capped at the stage-3
# ``max_batch_rows = 512``.  Rows above 512 are exact-length overflow and are
# deliberately not part of the compact production plan.  Compact serving caps
# the tier list at 256 (see ``Rl6InferenceRuntime``), which is why R15 W8
# captured ten, not twelve, graphs per process.
PRODUCTION_ROW_TIERS: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
SERVING_ROW_CAP = 256

# R18+ hot-shape split scene: 31 entities is the STS2 short-scene head (a
# 32-token attention block including the global token), and 96 is the wide
# production frame.  The finer row tiers below cut padded rows by ~8-9.7% on
# the R17 traffic mix, but they are *per shape*: applying them to every scene
# would silently change the padded batch size of rarer shapes like ``(48, 16)``
# and turn graph hits into eager fallbacks.
R18PLUS_HOT_SHAPES: tuple[tuple[int, int], ...] = ((31, 16), (96, 16), (96, 32))
R18PLUS_HOT_ROW_TIERS: tuple[int, ...] = (
    16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256)
# Every other graphable pair keeps the pre-R18 coarse tiers so its graph key is
# exactly what it was before this preset existed.
R18PLUS_BASE_ROW_TIERS: tuple[int, ...] = (16, 32, 64, 128, 256)

# R19 fixes the dominant R18+ eager-fallback key: the ``(48, 16)`` scene bucket
# (33..48 live entities) had no graph at all in ``r18plus_compact``, so every
# such batch padded to the coarse global tiers and missed (4,432 of 5,269
# ``not_in_graph_plan`` batches in the R18+ W0 tally).  It gets the eight tiers
# below; ``(31, 32)`` gets the coarse tiers because a 31-scene/32-action batch
# cannot reuse ``(96, 32, r)``: 128/63 = 2.03x exceeds the 2.0x reuse bound.
R19_EXTRA_ROW_TIERS: tuple[int, ...] = (16, 32, 48, 64, 96, 128, 192, 256)
R19_SHAPE_ROW_TIERS: tuple[tuple[tuple[int, int], tuple[int, ...]], ...] = (
    ((48, 16), R19_EXTRA_ROW_TIERS),
)

# R20 native single-GPU-owner plan.  The native gateway decodes actions into a
# static 8-action bucket (``action_bucket_8=1``) for the primary live shapes:
# ``(31, 8)`` (66.15%), ``(48, 8)`` (21.08%) and ``(96, 8)`` (6.54%) cover
# 93.8% of live traffic.  Each shape gets its own small tier list; the total is
# 34 graphs for the single GPU owner (vs W=8 x 51 = 408 graphs in R19), so
# startup capture and VRAM stay tiny.  The ``r20_native_a16`` preset is the
# exact A/B control without the 8-action buckets: the same live rows map <=8
# actions to 16 instead, for 23 graphs.
R20_NATIVE_SHAPE_ROW_TIERS: tuple[
        tuple[tuple[int, int], tuple[int, ...]], ...] = (
    ((31, 8), (16, 32, 64, 96, 128, 160, 192, 256)),
    ((48, 8), (16, 32, 64, 96, 128, 192, 256)),
    ((96, 8), (16, 32, 64, 96, 128)),
    ((31, 16), (16, 32, 64, 128)),
    ((48, 16), (16, 32, 64, 128)),
    ((96, 16), (16, 32, 64)),
    ((96, 32), (16, 32)),
    ((128, 32), (16,)),
)
R20_NATIVE_A16_SHAPE_ROW_TIERS: tuple[
        tuple[tuple[int, int], tuple[int, ...]], ...] = (
    ((31, 16), (16, 32, 64, 96, 128, 160, 192, 256)),
    ((48, 16), (16, 32, 64, 96, 128, 192, 256)),
    ((96, 16), (16, 32, 64, 96, 128)),
    ((96, 32), (16, 32)),
    ((128, 32), (16,)),
)

# ``Rl6InferenceRuntime`` accepts ``max_batch_rows`` up to 4096.  A plan tier
# above that can never be a production batch, so reject it at construction.
MAX_ROW_TIER = 4096

GraphKey = tuple[int, int, int]


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"rl6_compact_plan_{name}_must_be_positive_integers")
    return value


def _normalize_graph_key(key: Sequence[int]) -> GraphKey:
    """Validate one ``(scene, action, padded_rows)`` triple."""
    if len(key) != 3:
        raise ValueError("rl6_compact_plan_keys_must_be_triples")
    return (_positive_int(key[0], "scene"),
            _positive_int(key[1], "action"),
            _positive_int(key[2], "row"))


@dataclass(frozen=True)
class CompactGraphPlan:
    """A finite set of static ``(scene, action, padded_rows)`` graph keys.

    The historical constructor builds the full cross product of
    ``scene_action`` x ``row_tiers``.  ``explicit``/``from_counts`` instead keep
    an arbitrary sparse tuple of keys, which is what an observed-shape plan
    needs.  Both forms are immutable, sorted and unique so a plan is
    deterministic and comparable.
    """

    scene_action: tuple[tuple[int, int], ...]
    row_tiers: tuple[int, ...]
    _explicit_keys: tuple[GraphKey, ...] | None = field(
        default=None, repr=False, compare=False)
    _key_set: frozenset[GraphKey] = field(
        default=frozenset(), init=False, repr=False)

    def __post_init__(self) -> None:
        if self._explicit_keys is not None:
            keys = tuple(sorted({
                _normalize_graph_key(key) for key in self._explicit_keys}))
            if not keys:
                raise ValueError("rl6_compact_plan_keys_must_not_be_empty")
            if max(key[2] for key in keys) > MAX_ROW_TIER:
                raise ValueError("rl6_compact_plan_row_tier_exceeds_service_limit")
            object.__setattr__(self, "_explicit_keys", keys)
            object.__setattr__(self, "_key_set", frozenset(keys))
            # The bounding cross product remains a useful description even
            # when the actual key set is sparse.
            object.__setattr__(self, "scene_action", tuple(sorted({
                (scene, action) for scene, action, _ in keys})))
            object.__setattr__(self, "row_tiers", tuple(sorted({
                rows for _, _, rows in keys})))
            return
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
        keys = tuple((scene, action, tier)
                     for scene, action in pairs
                     for tier in rows)
        object.__setattr__(self, "_key_set", frozenset(keys))

    @classmethod
    def production(cls) -> CompactGraphPlan:
        """The twelve evidence-based compiled-warmup keys (R10-R15)."""
        return cls(PRODUCTION_SCENE_ACTION, PRODUCTION_ROW_TIERS)

    @classmethod
    def serving(cls, max_batch_rows: int = 512) -> CompactGraphPlan:
        """The compact serving plan the runtime can actually warm.

        ``Rl6InferenceRuntime`` caps its compact row tiers at 256 regardless of
        a larger ``max_batch_rows``.  At the stage-3 value 512 this is the ten
        keys R15 W8 captured (``(64,16)`` and ``(96,16)`` x 16/32/64/128/256).
        Calling this instead of duplicating the key construction keeps a future
        serving change in one place.
        """
        if type(max_batch_rows) is not int or max_batch_rows <= 0:
            raise ValueError("rl6_compact_plan_max_batch_rows_must_be_positive")
        rows = tuple(rows for rows in PRODUCTION_ROW_TIERS
                     if rows <= min(max_batch_rows, SERVING_ROW_CAP))
        if not rows:
            raise ValueError("rl6_compact_plan_needs_a_serving_row_tier")
        return cls(PRODUCTION_SCENE_ACTION, rows)

    @classmethod
    def from_keys(cls, keys: Iterable[Sequence[int]]) -> CompactGraphPlan:
        """Build the smallest cross-product plan that contains exactly ``keys``.

        Useful for tests, benchmark plans and a serving warmup that already has
        an explicit shape list: the plan is the sorted unique cross product of
        the observed ``(scene, action, rows)`` triples.  Use :meth:`explicit`
        when the caller really wants only those keys.
        """
        triples = {_normalize_graph_key(key) for key in keys}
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

    @classmethod
    def explicit(cls, keys: Iterable[Sequence[int]]) -> CompactGraphPlan:
        """Keep exactly ``keys`` (sorted, unique) instead of a cross product."""
        normalized = tuple(sorted({_normalize_graph_key(key) for key in keys}))
        if not normalized:
            raise ValueError("rl6_compact_plan_keys_must_not_be_empty")
        return cls((), (), _explicit_keys=normalized)

    @classmethod
    def from_counts(cls, counts: Mapping[Sequence[int], int], *,
                    max_graphs: int,
                    allowed: Iterable[Sequence[int]] | None = None,
                    required: Iterable[Sequence[int]] = ()) -> CompactGraphPlan:
        """Select a finite plan from observed per-key batch counts.

        ``counts`` is normally ``GraphShapeTally.traffic(by="target")`` from a
        previous run.  Do not feed ``by="requested"`` rows directly: those are
        raw live shapes with unpadded row counts, while a graph key needs the
        padded rows/action/scene buckets.  ``required`` keys are always kept
        (for example the current production plan); the remaining slots go to
        the highest-count keys, with a deterministic lexicographic tie-break.
        ``allowed``, when given, filters out keys the runner could not capture.
        Returns a sparse
        explicit plan, so a hot key does not drag in three cold cross-product
        neighbours.  Counting and selection are host-only; no graph is captured
        or replayed here.
        """
        if type(max_graphs) is not int or max_graphs <= 0:
            raise ValueError("rl6_compact_plan_max_graphs_must_be_positive")
        allowed_keys = (None if allowed is None
                        else {_normalize_graph_key(key) for key in allowed})
        required_keys = tuple(_normalize_graph_key(key) for key in required)
        if len(set(required_keys)) != len(required_keys):
            raise ValueError("rl6_compact_plan_required_must_be_unique")
        if len(required_keys) > max_graphs:
            raise ValueError("rl6_compact_plan_required_exceeds_max_graphs")
        if allowed_keys is not None and not set(required_keys) <= allowed_keys:
            raise ValueError("rl6_compact_plan_required_not_allowed")
        normalized: dict[GraphKey, int] = {}
        for key, count in counts.items():
            normalized_key = _normalize_graph_key(key)
            if type(count) is not int or count < 0:
                raise ValueError("rl6_compact_plan_counts_must_be_nonnegative_ints")
            if allowed_keys is not None and normalized_key not in allowed_keys:
                continue
            normalized[normalized_key] = count
        selected: list[GraphKey] = list(required_keys)
        selected_set = set(selected)
        for key, count in sorted(normalized.items(),
                                 key=lambda item: (-item[1], item[0])):
            if len(selected) >= max_graphs:
                break
            if count <= 0 or key in selected_set:
                continue
            selected.append(key)
            selected_set.add(key)
        if not selected:
            raise ValueError("rl6_compact_plan_from_counts_is_empty")
        return cls.explicit(selected)

    @property
    def keys(self) -> tuple[GraphKey, ...]:
        """Every planned key, sorted by scene, action and padded rows."""
        if self._explicit_keys is not None:
            return self._explicit_keys
        return tuple((scene, action, rows)
                     for scene, action in self.scene_action
                     for rows in self.row_tiers)

    @property
    def graph_count(self) -> int:
        return len(self._key_set)

    def contains(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 3:
            return False
        return key in self._key_set

    def __contains__(self, key: object) -> bool:
        return self.contains(key)

    def describe(self) -> dict[str, Any]:
        """A JSON-safe summary for a startup report or a Friday readout."""
        return {
            "scene_action": [list(pair) for pair in self.scene_action],
            "row_tiers": list(self.row_tiers),
            "keys": [list(key) for key in self.keys],
            "graph_count": self.graph_count,
            "cross_product": self._explicit_keys is None,
        }


@dataclass(frozen=True)
class CompactGraphPreset:
    """A named, bounded key recipe for one serving shape mix.

    A preset only *describes* host-side keys and row tiers; it never captures,
    compiles or touches CUDA.  ``graphable`` is supplied by the caller because
    the bucket set lives in :mod:`stpd.p1.rl6_forward` (importing it here would
    be circular).  ``hot_shapes`` gets ``hot_row_tiers`` and every other pair
    keeps ``base_row_tiers``; that asymmetry is the fix for the pre-R18 global
    row-tier pollution bug.
    """

    name: str
    scene_action: tuple[tuple[int, int], ...]
    base_row_tiers: tuple[int, ...]
    hot_shapes: tuple[tuple[int, int], ...] = ()
    hot_row_tiers: tuple[int, ...] = ()
    max_graphs: int = 128
    # R19: per-shape tiers for a shape that is neither "hot" (which needs the
    # same fine list on every hot shape) nor on the coarse base list.
    shape_row_tiers: tuple[tuple[tuple[int, int], tuple[int, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("rl6_compact_preset_needs_a_name")
        if not self.scene_action:
            raise ValueError("rl6_compact_preset_needs_scene_action_pairs")
        for pair in (*self.scene_action, *self.hot_shapes):
            if len(pair) != 2 or any(type(value) is not int or value <= 0
                                     for value in pair):
                raise ValueError("rl6_compact_preset_shapes_must_be_positive_pairs")
        for tiers in (self.base_row_tiers, self.hot_row_tiers):
            if any(type(value) is not int or value <= 0 for value in tiers):
                raise ValueError("rl6_compact_preset_row_tiers_must_be_positive")
            if tuple(sorted(set(tiers))) != tuple(tiers):
                raise ValueError(
                    "rl6_compact_preset_row_tiers_must_be_sorted_and_unique")
        if self.hot_shapes and not self.hot_row_tiers:
            raise ValueError("rl6_compact_preset_hot_shapes_need_hot_row_tiers")
        seen_shapes: set[tuple[int, int]] = set()
        for shape, tiers in self.shape_row_tiers:
            if len(shape) != 2 or any(type(value) is not int or value <= 0
                                      for value in shape):
                raise ValueError(
                    "rl6_compact_preset_shape_row_tiers_must_be_positive_pairs")
            if shape in seen_shapes:
                raise ValueError(
                    "rl6_compact_preset_shape_row_tiers_must_be_unique")
            seen_shapes.add(shape)
            if shape in self.hot_shapes:
                raise ValueError(
                    "rl6_compact_preset_shape_row_tiers_must_not_overlap_hot")
            if shape not in self.scene_action:
                raise ValueError(
                    "rl6_compact_preset_shape_row_tiers_must_be_in_scene_action")
            if not tiers or any(type(value) is not int or value <= 0 for value in tiers):
                raise ValueError("rl6_compact_preset_row_tiers_must_be_positive")
            if tuple(sorted(set(tiers))) != tuple(tiers):
                raise ValueError(
                    "rl6_compact_preset_row_tiers_must_be_sorted_and_unique")
        if type(self.max_graphs) is not int or self.max_graphs <= 0:
            raise ValueError("rl6_compact_preset_max_graphs_must_be_positive")

    def _tiers_for(self, shape: tuple[int, int],
                   max_batch_rows: int) -> tuple[int, ...]:
        per_shape = dict(self.shape_row_tiers)
        tiers = (per_shape.get(shape)
                 or (self.hot_row_tiers if shape in self.hot_shapes
                     else self.base_row_tiers))
        limit = min(max_batch_rows, SERVING_ROW_CAP)
        return tuple(rows for rows in tiers if rows <= limit)

    def planned_keys(self, *,
                     graphable: Callable[[int, int], bool],
                     max_batch_rows: int,
                     extra_keys: Iterable[Sequence[int]] = ()) -> tuple[GraphKey, ...]:
        """Every key this preset would capture under ``graphable``/``max_batch_rows``.

        Extra caller keys are appended verbatim (deduplicated by the plan).
        Returns ``()`` when the bucket set supports none of the preset pairs;
        the runtime turns that into its historical refusal.
        """
        keys: list[GraphKey] = []
        for scene, action in self.scene_action:
            if not graphable(scene, action):
                continue
            for rows in self._tiers_for((scene, action), max_batch_rows):
                keys.append((scene, action, rows))
        keys.extend(_normalize_graph_key(key) for key in extra_keys)
        return tuple(keys)

    def per_shape_buckets(self, *,
                          graphable: Callable[[int, int], bool],
                          max_batch_rows: int
                          ) -> dict[tuple[int, int], tuple[int, ...]]:
        """Per-shape padded row tiers; only explicitly tiered shapes appear."""
        shapes = [*self.hot_shapes, *(shape for shape, _tiers
                                      in self.shape_row_tiers)]
        return {
            shape: self._tiers_for(shape, max_batch_rows)
            for shape in shapes
            if graphable(*shape) and self._tiers_for(shape, max_batch_rows)
        }

    def plan(self, *, graphable: Callable[[int, int], bool],
             max_batch_rows: int,
             extra_keys: Iterable[Sequence[int]] = ()) -> CompactGraphPlan:
        """Build the explicit plan (raises when no preset pair is graphable)."""
        keys = self.planned_keys(graphable=graphable,
                                 max_batch_rows=max_batch_rows,
                                 extra_keys=extra_keys)
        if not keys:
            raise ValueError("rl6_compact_graphs_needs_supported_tight_buckets")
        plan = CompactGraphPlan.explicit(keys)
        if plan.graph_count > self.max_graphs:
            raise ValueError("rl6_compact_preset_exceeds_its_graph_budget")
        return plan

    def describe(self) -> dict[str, Any]:
        """A JSON-safe summary for a startup report or a Friday readout."""
        return {
            "name": self.name,
            "scene_action": [list(pair) for pair in self.scene_action],
            "base_row_tiers": list(self.base_row_tiers),
            "hot_shapes": [list(pair) for pair in self.hot_shapes],
            "hot_row_tiers": list(self.hot_row_tiers),
            "shape_row_tiers": [[list(shape), list(tiers)]
                                for shape, tiers in self.shape_row_tiers],
            "max_graphs": self.max_graphs,
        }


def production_compact_preset() -> CompactGraphPreset:
    """The R15/R17 production plan: two shapes, the coarse six row tiers."""
    return CompactGraphPreset(
        name="production",
        scene_action=PRODUCTION_SCENE_ACTION,
        base_row_tiers=PRODUCTION_ROW_TIERS,
        max_graphs=128)


def r18plus_compact_preset() -> CompactGraphPreset:
    """R18+ split-scene preset: fine row tiers only on the three hot shapes.

    ``(31, 16)`` / ``(96, 16)`` / ``(96, 32)`` x 11 tiers is 33 graphs, plus the
    coarse ``(64, 16)`` tiers (5) for a 38-graph ceiling.  With
    ``share_graph_pool=True`` one serialized runner keeps them in one CUDA
    graph pool, so the extra *row tiers* cost a graph object and its static
    input, not a second private memory pool.
    """
    return CompactGraphPreset(
        name="r18plus_compact",
        scene_action=(*PRODUCTION_SCENE_ACTION, (31, 16), (96, 32)),
        base_row_tiers=R18PLUS_BASE_ROW_TIERS,
        hot_shapes=R18PLUS_HOT_SHAPES,
        hot_row_tiers=R18PLUS_HOT_ROW_TIERS,
        max_graphs=64)


def r19_compact_preset() -> CompactGraphPreset:
    """R19 preset: R18+ hot tiers plus the missing ``(48, 16)`` bucket.

    ``(31, 16)`` / ``(96, 16)`` / ``(96, 32)`` keep the eleven R18+ tiers,
    ``(64, 16)`` keeps the five coarse tiers, and ``(48, 16)`` gets eight tiers
    (16..256, no 80/112/160) so the 33..48-entity bucket stops falling back
    eagerly.  ``(31, 32)`` is added with the coarse tiers because masked reuse
    cannot cover it (see ``R19_EXTRA_ROW_TIERS``).  The total is 51 graphs, under
    the 64-graph budget; they share one CUDA graph pool exactly like R18+.
    """
    return CompactGraphPreset(
        name="r19_compact",
        scene_action=(*PRODUCTION_SCENE_ACTION, (31, 16), (96, 32), (48, 16),
                      (31, 32)),
        base_row_tiers=R18PLUS_BASE_ROW_TIERS,
        hot_shapes=R18PLUS_HOT_SHAPES,
        hot_row_tiers=R18PLUS_HOT_ROW_TIERS,
        max_graphs=64,
        shape_row_tiers=R19_SHAPE_ROW_TIERS,
    )


def r20_native_preset() -> CompactGraphPreset:
    """R20 single-GPU-owner preset with ``actions=8`` primary hot buckets.

    ``(31, 8)`` / ``(48, 8)`` / ``(96, 8)`` carry the eight/nine/five fine row
    tiers that cover 93.8% of live traffic; the remaining A=16/32 shapes keep
    the 4/3/2/1-tier control plan.  The exact total is 34 static graphs, under
    the 64-graph budget.
    """
    return CompactGraphPreset(
        name="r20_native",
        scene_action=tuple(shape for shape, _tiers in R20_NATIVE_SHAPE_ROW_TIERS),
        base_row_tiers=R18PLUS_BASE_ROW_TIERS,
        max_graphs=64,
        shape_row_tiers=R20_NATIVE_SHAPE_ROW_TIERS,
    )


def r20_native_a16_preset() -> CompactGraphPreset:
    """R20 A/B control preset without ``actions=8`` (``<=8`` maps to 16).

    Same per-shape row tiers as ``r20_native`` after collapsing the three
    8-action shapes into their 16-action controls; exact total is 23 graphs.
    """
    return CompactGraphPreset(
        name="r20_native_a16",
        scene_action=tuple(
            shape for shape, _tiers in R20_NATIVE_A16_SHAPE_ROW_TIERS),
        base_row_tiers=R18PLUS_BASE_ROW_TIERS,
        max_graphs=64,
        shape_row_tiers=R20_NATIVE_A16_SHAPE_ROW_TIERS,
    )


_PRESET_FACTORIES: dict[str, Callable[[], CompactGraphPreset]] = {
    "production": production_compact_preset,
    "r18plus_compact": r18plus_compact_preset,
    "r19_compact": r19_compact_preset,
    "r20_native": r20_native_preset,
    "r20_native_a16": r20_native_a16_preset,
}
GRAPH_PRESET_NAMES: tuple[str, ...] = tuple(_PRESET_FACTORIES)


def graph_preset(name: str) -> CompactGraphPreset:
    """Resolve one named preset; unknown names fail closed."""
    try:
        factory = _PRESET_FACTORIES[name]
    except KeyError:
        raise ValueError(
            "rl6_graph_preset_must_be_one_of:" + ",".join(GRAPH_PRESET_NAMES)
        ) from None
    return factory()


def resolve_graph_preset(name: str = "auto", *,
                         split_scenes: bool = True) -> CompactGraphPreset:
    """``auto`` picks the split-scene preset exactly when split serving is on."""
    if type(split_scenes) is not bool:
        raise ValueError("rl6_split_scenes_must_be_boolean")
    if name == "auto":
        return r18plus_compact_preset() if split_scenes else production_compact_preset()
    return graph_preset(name)


_OUTCOME_INDEX = {"hit": 0, "miss": 1, "other": 2}
_OUTCOME_NAMES = ("hit", "miss", "other")


class GraphShapeTally:
    """Bounded host-side hit/miss counts for the graph routing decision.

    One ``observe`` is a dict lookup plus three integer increments: it never
    touches a tensor, synchronises CUDA, or captures a graph.  The table is
    capped at ``max_keys``; after that, later keys are counted only in
    ``overflow_batches`` so memory cannot grow with an adversarial shape stream.
    A realistic serving process has well under two hundred keys, so the cap is
    effectively exact for a bounded experiment.

    The runtime calls this under its existing model lock; this class itself is
    not internally locked.  ``report`` is JSON-safe and deliberately small
    (top-N rows) because ``graph_policy_report`` is copied into the periodic
    stats snapshot.
    """

    SCHEMA = "rl6-graph-shape-tally-1"

    def __init__(self, max_keys: int = 4096) -> None:
        if type(max_keys) is not int or max_keys <= 0:
            raise ValueError("rl6_graph_shape_tally_max_keys_must_be_positive")
        self.max_keys = max_keys
        self._requested: dict[GraphKey, list[int]] = {}
        self._target: dict[GraphKey, list[int]] = {}
        self._totals = [0, 0, 0]
        self._overflow_batches = 0
        self._target_overflow_batches = 0

    def _bump(self, table: dict[GraphKey, list[int]],
              key: GraphKey, index: int) -> bool:
        row = table.get(key)
        if row is None:
            if len(table) >= self.max_keys:
                return False
            row = [0, 0, 0]
            table[key] = row
        row[index] += 1
        return True

    def observe(self, requested_key: Sequence[int], outcome: str,
                target_key: Sequence[int] | None = None) -> None:
        """Count one batch; ``outcome`` is ``hit``, ``miss`` or ``other``."""
        if outcome not in _OUTCOME_INDEX:
            raise ValueError("rl6_graph_shape_tally_outcome_must_be_hit_miss_other")
        requested = _normalize_graph_key(requested_key)
        target = (None if target_key is None
                  else _normalize_graph_key(target_key))
        index = _OUTCOME_INDEX[outcome]
        self._totals[index] += 1
        if not self._bump(self._requested, requested, index):
            self._overflow_batches += 1
            return
        if target is not None and not self._bump(self._target, target, index):
            self._target_overflow_batches += 1

    def traffic(self, *, by: str = "target",
                outcomes: Sequence[str] = ("hit", "miss")) -> dict[GraphKey, int]:
        """Per-key counts, optionally filtered by outcome.

        ``by="target"`` keys are capturable graph keys and the only valid
        input to :meth:`CompactGraphPlan.from_counts`; ``by="requested"`` keys
        are raw live shapes (unpadded rows) and are diagnostic only.
        """
        if by not in ("requested", "target"):
            raise ValueError("rl6_graph_shape_tally_by_must_be_requested_or_target")
        if not outcomes or any(name not in _OUTCOME_INDEX for name in outcomes):
            raise ValueError("rl6_graph_shape_tally_invalid_outcomes")
        table = self._requested if by == "requested" else self._target
        indices = [_OUTCOME_INDEX[name] for name in outcomes]
        result: dict[GraphKey, int] = {}
        for key, row in table.items():
            count = sum(row[index] for index in indices)
            if count:
                result[key] = count
        return result

    def misses(self, *, by: str = "target") -> dict[GraphKey, int]:
        """Per-key miss counts.

        The default ``by="target"`` is the direct input for an eager-reduction
        plan.  ``by="requested"`` misses are raw live shapes and must be
        canonicalized to target keys before plan selection.
        """
        return self.traffic(by=by, outcomes=("miss",))

    def traffic_rows(self, *, by: str = "target",
                     outcomes: Sequence[str] = ("hit", "miss")
                     ) -> list[list[int]]:
        """JSON-safe ``[scene, action, rows, count]`` rows for persistence.

        A GPU job restarts its runtime; this is the lossless form to save and
        feed back through :meth:`CompactGraphPlan.from_counts` on the next job.
        Only ``by="target"`` (the default) rows are capturable plan keys.
        ``by="requested"`` rows are raw live shapes with unpadded rows and are
        diagnostic only; canonicalize them through the target table first.
        """
        return [[key[0], key[1], key[2], count]
                for key, count in sorted(
                    self.traffic(by=by, outcomes=outcomes).items())]

    def report(self, *, top: int = 16) -> dict[str, Any]:
        """A compact JSON-safe summary for a stats snapshot."""
        if type(top) is not int or top <= 0:
            raise ValueError("rl6_graph_shape_tally_top_must_be_positive")
        requested_total = sum(self._totals)
        top_requested = sorted(
            ((key, row) for key, row in self._requested.items()),
            key=lambda item: (-(item[1][0] + item[1][1] + item[1][2]), item[0]))
        top_missed = sorted(
            ((key, row) for key, row in self._target.items() if row[1]),
            key=lambda item: (-item[1][1], item[0]))
        return {
            "schema": self.SCHEMA,
            "max_keys": self.max_keys,
            "batches": requested_total,
            "hits": self._totals[0],
            "misses": self._totals[1],
            "other": self._totals[2],
            "hit_rate": (self._totals[0] / requested_total
                         if requested_total else 0.0),
            "requested_keys": len(self._requested),
            "overflow_batches": self._overflow_batches,
            "target_keys": len(self._target),
            "target_overflow_batches": self._target_overflow_batches,
            "top_requested": [
                [key[0], key[1], key[2], row[0], row[1], row[2]]
                for key, row in top_requested[:top]],
            "top_missed_targets": [
                [key[0], key[1], key[2], row[1]]
                for key, row in top_missed[:top]],
        }

    def __len__(self) -> int:
        """Number of distinct requested keys retained."""
        return len(self._requested)
