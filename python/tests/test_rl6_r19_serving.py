"""R19 serving contract: one-pass split decode, lock-free prefetch, r19 preset.

CPU-only tests.  They prove that the C99 split decoder is bit-identical to the
R18+ full decode + ``SceneSplit`` narrow path (31 and 48 short buckets, unknown
text and malformed frames included), that the R19 graph preset plus masked reuse
removes the four measured eager-fallback keys, that the next-batch host fill now
runs after the current packed D2H and outside ``_model_lock``, and that the
Decide reply is scheduled before finalize bookkeeping.  GPU timing/VRAM remains
a Friday-run claim, not something this file measures.
"""
from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import Future

import numpy as np
import pytest
import torch
from test_p1_v3_contract import combat_observation, combat_vocabulary

from stpd.p1 import rl6_inference
from stpd.p1.rl6_forward import BucketSpec, CudaGraphBucketRunner, SceneSplit
from stpd.p1.rl6_graph_policy import (
    R18PLUS_HOT_ROW_TIERS,
    R19_EXTRA_ROW_TIERS,
    graph_preset,
    r19_compact_preset,
)
from stpd.p1.rl6_inference import (
    Rl6InferenceRuntime,
    _DecodedBatch,
    _PendingRow,
    _PinnedBatchStaging,
)
from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.p1.rl6_sidecar import encode_binary_sidecar
from stpd.p1.v3 import _fast_bridge
from stpd.p1.v3.batch import (
    scan_wire_frames,
    wire_rows_to_gpu_batch,
    wire_rows_to_split_batches,
)
from stpd.p1.v3.encode import encode_observation

_FAST = _fast_bridge.fast_bridge_available()
requires_fast = pytest.mark.skipif(
    not _FAST, reason=f"C99 decoder unavailable: {_fast_bridge.fast_bridge_error()}")


# -- fixtures --------------------------------------------------------------


def _short_catalog(observation: dict, actions: int) -> None:
    base = copy.deepcopy(observation["catalog"][0])
    base.pop("previews", None)
    observation["catalog"] = [copy.deepcopy(base) for _ in range(actions)]


def _known_observation(cards: int, actions: int) -> dict:
    """A text-free combat row.

    The upstream fixture always carries one unknown-definition card and
    unknown-only enchant/intent columns; the unknown card is replaced with a
    known one and the catalog is rebuilt from its first (known) entry so the
    native decoder emits no text rows.
    """
    observation = combat_observation(cards=cards)
    for card in observation["scene"]["content"]["hand"]:
        if card["definition_id"] == "UNKNOWN_NEW_CARD":
            card["definition_id"] = "DEFEND_IRONCLAD"
            card["name"] = "Defend"
            card["can_play"] = True
            card.pop("unplayable_reason", None)
    _short_catalog(observation, actions)
    return observation


def _unknown_text_observation() -> dict:
    """A combat row whose catalog references the fixture's unknown card."""
    observation = combat_observation(cards=10)
    _short_catalog(observation, 8)
    observation["catalog"][0]["subject"] = "c4"
    return observation


def _mixed_frames(*, rows: int = 64, medium: int = 0,
                  actions_short: int = 8, actions_long: int = 20,
                  unknown: bool = False) -> tuple[list[bytes], object]:
    """64 rows: 32 short (22 entities) + ``medium`` 34-entity + long 72-entity.

    With ``medium=0`` the 31 bucket classifies 32 rows short; with ``medium=12``
    the 48 bucket classifies 44 rows short because 34 <= 48 while 72 stays long.
    """
    if unknown:
        return _unknown_text_frames(rows=rows)
    vocabulary = combat_vocabulary()
    observations: list[dict] = []
    short = rows // 2
    for index in range(rows):
        if index < short:
            observations.append(_known_observation(10, actions_short))
        elif index < short + medium:
            observations.append(_known_observation(20, 16))
        else:
            observations.append(_known_observation(60, actions_long))
    frames = [encode_observation(item, vocabulary=vocabulary).wire
              for item in observations]
    return frames, vocabulary


def _unknown_text_frames(*, rows: int = 64) -> tuple[list[bytes], object]:
    vocabulary = combat_vocabulary()
    observations = [_unknown_text_observation() for _ in range(rows)]
    frames = [encode_observation(item, vocabulary=vocabulary).wire
              for item in observations]
    return frames, vocabulary


def _runtime(vocabulary: object, **options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "device": "cpu",
        "vocabulary": vocabulary,
        "require_commit_ack": False,
        "start": False,
        "max_batch_rows": 256,
        "max_wait_ms": 2.0,
        "seed": 7,
    }
    values.update(options)
    return Rl6InferenceRuntime("MFast-192", **values)  # type: ignore[arg-type]


def _split_runtime(vocabulary: object, **options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "buckets": BucketSpec.tight(),
        "compact_graphs": True,
        "compile_inference": True,
        "use_cuda_graph": True,
        "split_scenes": True,
        "graph_preset": "r19_compact",
    }
    values.update(options)
    return _runtime(vocabulary, **values)


def _pending(frames: list[bytes], *, responders: bool = False
             ) -> list[_PendingRow]:
    rows: list[_PendingRow] = []
    for index, frame in enumerate(frames):
        rows.append(_PendingRow(
            frame=frame, snapshot_id=index, control_token=1,
            episode_id=f"episode-{index}", step_index=index, terminal=False,
            reward=0.0, outcome_class=None, future=Future(),
            responder=object() if responders else None))
    return rows


def _assert_tensors_bitwise(left: object, right: object, label: str = "") -> None:
    if left is None or right is None:
        assert (left is None) == (right is None), f"{label} None mismatch"
        return
    assert left.shape == right.shape, f"{label} shape"
    assert left.dtype == right.dtype, f"{label} dtype"
    assert torch.equal(left, right), f"{label} not bit-for-bit equal"


# -- 1. C99 one-pass split decode vs the full decode + SceneSplit path ------


@requires_fast
@pytest.mark.parametrize("short_entities", [31, 48])
def test_c99_split_decode_is_bit_identical_to_full_decode_plan(
        short_entities: int) -> None:
    frames, vocabulary = _mixed_frames(medium=28 if short_entities == 48 else 0)
    config = Rl6ModelConfig()
    spec = BucketSpec.tight(short_scenes=True)
    full = wire_rows_to_gpu_batch(
        frames, spec, "cpu", config=config, vocabulary=vocabulary)
    keys = ((31, 16, 32), (31, 16, 48), (48, 16, 32), (48, 16, 64),
            (96, 32, 16), (96, 32, 32), (96, 32, 64))
    tiers = (16, 32, 48, 64, 128, 256)
    reference, _packed = SceneSplit.plan(
        full, tiers, keys, long_tiers=tiers, narrow_staging=True,
        short_entities=short_entities)
    assert reference is not None and reference.short > 0
    assert reference.short < full.batch_size
    short_ref, long_ref = reference.narrow_batches(full)

    entity_counts, action_counts, capacity = scan_wire_frames(frames)  # type: ignore[misc]
    planned = SceneSplit.plan_counts(
        rows=len(frames), scene_len=full.scene_len, action_len=full.action_len,
        entity_counts=entity_counts, action_counts=action_counts,
        short_entities=short_entities, tiers=tiers, long_tiers=tiers,
        keys=keys)
    assert planned is not None and planned.short == reference.short
    assert np.array_equal(planned.restore, reference.restore)
    halves = wire_rows_to_split_batches(
        frames, short_index=planned.short_index, long_index=planned.long_index,
        short_scene_len=short_entities, long_scene_len=full.scene_len,
        long_action_len=full.action_len, config=config,
        vocabulary=vocabulary, text_capacity=int(capacity))
    assert halves is not None
    short, long = halves
    assert (short.batch_size, short.scene_len, short.action_len) == (
        reference.short, short_entities, 16)
    assert (long.batch_size, long.scene_len, long.action_len) == (
        full.batch_size - reference.short, full.scene_len, full.action_len)
    for candidate, expected, label in ((short, short_ref, "short"),
                                       (long, long_ref, "long")):
        for name in vars(expected):
            _assert_tensors_bitwise(
                getattr(candidate, name), getattr(expected, name),
                f"{label}.{name}")


@requires_fast
def test_native_split_decode_keeps_the_48_medium_rows_short() -> None:
    frames, vocabulary = _mixed_frames(medium=28)
    config = Rl6ModelConfig()
    spec = BucketSpec.tight(short_scenes=True)
    full = wire_rows_to_gpu_batch(
        frames, spec, "cpu", config=config, vocabulary=vocabulary)
    keys = ((48, 16, 64), (96, 32, 16))
    tiers = (16, 32, 48, 64, 128, 256)
    reference, _ = SceneSplit.plan(
        full, tiers, keys, long_tiers=tiers, narrow_staging=True,
        short_entities=48)
    assert reference is not None and reference.short == 60
    counts, actions, capacity = scan_wire_frames(frames)  # type: ignore[misc]
    planned = SceneSplit.plan_counts(
        rows=len(frames), scene_len=full.scene_len, action_len=full.action_len,
        entity_counts=counts, action_counts=actions, short_entities=48,
        tiers=tiers, long_tiers=tiers, keys=keys)
    assert planned is not None and planned.short == 60
    halves = wire_rows_to_split_batches(
        frames, short_index=planned.short_index, long_index=planned.long_index,
        short_scene_len=48, long_scene_len=96, long_action_len=32,
        config=config, vocabulary=vocabulary, text_capacity=int(capacity))
    assert halves is not None
    short, long = halves
    assert short.batch_size == 60 and short.scene_len == 48
    assert long.batch_size == 4 and long.scene_len == 96
    short_ref, long_ref = reference.narrow_batches(full)
    for name in vars(short_ref):
        _assert_tensors_bitwise(getattr(short, name), getattr(short_ref, name),
                                f"short.{name}")
    for name in vars(long_ref):
        _assert_tensors_bitwise(getattr(long, name), getattr(long_ref, name),
                                f"long.{name}")


def test_native_split_wrapper_rejects_non_partitions_and_empty_halves() -> None:
    frames, vocabulary = _mixed_frames()
    config = Rl6ModelConfig()
    assert wire_rows_to_split_batches(
        frames, short_index=[0, 1], long_index=[2, 3],
        short_scene_len=31, long_scene_len=96, long_action_len=32,
        config=config, vocabulary=vocabulary) is None
    assert wire_rows_to_split_batches(
        frames, short_index=[], long_index=list(range(len(frames))),
        short_scene_len=31, long_scene_len=96, long_action_len=32,
        config=config, vocabulary=vocabulary) is None
    assert wire_rows_to_split_batches(
        frames, short_index=[0, 0], long_index=list(range(1, len(frames))),
        short_scene_len=31, long_scene_len=96, long_action_len=32,
        config=config, vocabulary=vocabulary) is None


# -- 2. runtime equivalence (scores/logp/action/value/hp/order/CommitAck) ---


def _decode_and_forward(
        runtime: Rl6InferenceRuntime, frames: list[bytes], *,
        lightweight_responders: bool = False,
) -> tuple[list[_PendingRow], SceneSplit, torch.Tensor, tuple[object, ...]]:
    runtime._receipt_sequence = 0
    rows = _pending(frames, responders=lightweight_responders)
    if lightweight_responders:
        for row in rows:
            row.lightweight = True
    decoded = runtime._decode_batch(rows)
    assert decoded is not None
    retained, batch = decoded
    split = retained[0].scene_split
    assert split is not None
    prepared = runtime._forward_compute(retained, batch)
    assert prepared is not None
    raw_host = prepared[2]
    assert isinstance(raw_host, torch.Tensor)
    return retained, split, raw_host, prepared


@pytest.mark.parametrize("short_entities", [31, 48])
def test_native_split_runtime_matches_the_reference_split_decisions(
        monkeypatch: pytest.MonkeyPatch, short_entities: int) -> None:
    frames, vocabulary = _mixed_frames(medium=28 if short_entities == 48 else 0)
    native = _split_runtime(
        vocabulary, split_short_entities=short_entities,
        require_commit_ack=True)
    reference = _split_runtime(
        vocabulary, split_short_entities=short_entities,
        require_commit_ack=True)
    try:
        retained_a, split_a, raw_a, prepared_a = _decode_and_forward(
            native, frames)
        # Force the R18+ path on the second runtime only: the native split must
        # already have decoded before the scan is disabled.
        with monkeypatch.context() as patch:
            patch.setattr(rl6_inference, "scan_wire_frames", lambda frames: None)
            retained_b, split_b, raw_b, prepared_b = _decode_and_forward(
                reference, frames)
        # The native path split without ever building the 96-wide batch; the
        # reference path materialised it and planned the identical partition.
        assert split_a.has_cpu_halves() is True
        assert split_b.has_cpu_halves() is False
        assert np.array_equal(split_a.restore, split_b.restore)
        assert split_a.short == split_b.short
        assert native.stats()["native_split_batches"] == 1
        assert reference.stats()["native_split_batches"] == 0
        _assert_tensors_bitwise(raw_a, raw_b, "raw pack")
        # The logical batch carries the same full-width action mask and progress
        # rows the full decoder would have produced.
        for name in ("action_valid", "action_kind", "ascension",
                     "global_nums", "global_mask"):
            _assert_tensors_bitwise(
                getattr(prepared_a[1], name), getattr(prepared_b[1], name),
                f"batch.{name}")
        assert prepared_a[1].batch_size == len(frames)
        assert prepared_a[1].action_len == prepared_b[1].action_len
        assert prepared_a[4] == prepared_b[4]  # identical receipt ids
        assert prepared_a[5] == prepared_b[5]  # identical greedy arms
        # Finalization must produce identical Decide rows.
        native._finalize_batch(*prepared_a)
        reference._finalize_batch(*prepared_b)
        for left, right in zip(retained_a, retained_b, strict=True):
            assert left.draft is not None and right.draft is not None
            for key in ("action", "old_logp", "value", "hp", "combat",
                        "ascension", "receipt_id", "row_index", "catalog_len",
                        "step", "trajectory_id"):
                assert left.draft[key] == right.draft[key], key
            assert np.array_equal(left.draft["outcome_probs"],
                                  right.draft["outcome_probs"])
    finally:
        native.close()
        reference.close()


@pytest.mark.parametrize("sidecar_format", ["json", "bin"])
def test_commitack_sidecar_payload_is_identical_native_vs_reference(
        monkeypatch: pytest.MonkeyPatch, sidecar_format: str) -> None:
    frames, vocabulary = _mixed_frames(rows=64)
    native = _split_runtime(
        vocabulary, require_commit_ack=True, sidecar_format=sidecar_format)
    reference = _split_runtime(
        vocabulary, require_commit_ack=True, sidecar_format=sidecar_format)
    try:
        retained_a, split_a, _raw_a, prepared_a = _decode_and_forward(
            native, frames, lightweight_responders=sidecar_format == "bin")
        with monkeypatch.context() as patch:
            patch.setattr(rl6_inference, "scan_wire_frames", lambda frames: None)
            retained_b, split_b, _raw_b, prepared_b = _decode_and_forward(
                reference, frames,
                lightweight_responders=sidecar_format == "bin")
        assert split_a.has_cpu_halves() and not split_b.has_cpu_halves()
        native._finalize_batch(*prepared_a)
        reference._finalize_batch(*prepared_b)
        drafts_a = [item.draft for item in retained_a]
        drafts_b = [item.draft for item in retained_b]
        for left, right in zip(drafts_a, drafts_b, strict=True):
            assert left is not None and right is not None
            keys = ("action", "old_logp", "value", "catalog_len",
                    "policy_version", "snapshot_id", "row_index")
            if sidecar_format == "json":
                keys = (*keys, "hp", "combat", "ascension")
            for key in keys:
                assert left[key] == right[key], key
            assert np.array_equal(left["outcome_probs"],
                                  right["outcome_probs"])
            if sidecar_format == "bin":
                # The no-copy optimization leaves views of the packed batch;
                # the sidecar reader must see the same bytes and must not alias
                # a buffer that later rows overwrite.
                assert np.asarray(left["outcome_probs"]).base is not None
        if sidecar_format == "bin":
            meta = {
                "schema": "rl6-rollout-1", "page_id": "p1",
                "page_file": "p1.p1v3page", "page_sha256": "00" * 32,
                "vocab_digest": "00" * 32, "schema_hash_u64": 1,
                "encoder_sha_u64": 2, "policy_version": 0, "committed": False,
            }
            payload_a = encode_binary_sidecar(meta, drafts_a)
            payload_b = encode_binary_sidecar(meta, drafts_b)
            assert payload_a == payload_b
    finally:
        native.close()
        reference.close()


# -- 3. safe fallbacks -----------------------------------------------------


@requires_fast
def test_unknown_text_frames_fall_back_to_the_full_decode(
        monkeypatch: pytest.MonkeyPatch) -> None:
    frames, vocabulary = _unknown_text_frames()
    # The native split decoder must refuse: the scan's text capacity is only an
    # upper bound, so the actual pass-2 text count is the contract.
    entity_counts, action_counts, capacity = scan_wire_frames(frames)  # type: ignore[misc]
    halves = wire_rows_to_split_batches(
        frames, short_index=list(range(32)), long_index=list(range(32, 64)),
        short_scene_len=31, long_scene_len=96, long_action_len=32,
        config=Rl6ModelConfig(), vocabulary=vocabulary,
        text_capacity=int(capacity))
    assert halves is None
    runtime = _split_runtime(vocabulary)
    try:
        rows = _pending(frames)
        decoded = runtime._decode_batch(rows)
        assert decoded is not None
        retained, batch = decoded
        # Text means no native split and no SceneSplit plan either: the
        # historical text path owns dynamic definitions.
        assert retained[0].scene_split is None
        assert runtime.stats()["native_split_batches"] == 0
        assert batch.text_ids is not None
        prepared = runtime._forward_compute(retained, batch)
        assert prepared is not None
        runtime._finalize_batch(*prepared)
        assert all(item.future.done() for item in retained)
    finally:
        runtime.close()


@requires_fast
def test_all_short_all_long_and_single_row_batches_do_not_split() -> None:
    vocabulary = combat_vocabulary()
    for rows, cards in ((64, 10), (64, 60), (1, 10)):
        observations = [_known_observation(cards, 8) for _ in range(rows)]
        frames = [encode_observation(item, vocabulary=vocabulary).wire
                  for item in observations]
        runtime = _split_runtime(vocabulary)
        try:
            decoded = runtime._decode_batch(_pending(frames))
            assert decoded is not None
            retained, batch = decoded
            assert retained[0].scene_split is None
            assert runtime.stats()["native_split_batches"] == 0
            prepared = runtime._forward_compute(retained, batch)
            assert prepared is not None
            runtime._finalize_batch(*prepared)
        finally:
            runtime.close()


@requires_fast
def test_malformed_frame_in_a_mixed_batch_is_refused_alone() -> None:
    frames, vocabulary = _mixed_frames()
    truncated = frames[5][: max(8, len(frames[5]) // 2)]
    mixed = [*frames[:5], truncated, *frames[6:]]
    runtime = _split_runtime(vocabulary)
    rows = _pending(mixed)
    try:
        decoded = runtime._decode_batch(rows)
        assert decoded is not None
        retained, batch = decoded
        assert len(retained) == len(frames) - 1
        assert rows[5].future.done()
        with pytest.raises(rl6_inference.Rl6InferenceError):
            rows[5].future.result()
        # The cleaned batch goes through the reference full decode; correctness
        # first, the native split is allowed to miss on a repaired batch.
        prepared = runtime._forward_compute(retained, batch)
        assert prepared is not None
        runtime._finalize_batch(*prepared)
        decisions = [item.future.result(timeout=10) for item in retained]
        assert len(decisions) == len(frames) - 1
    finally:
        runtime.close()


# -- 4. r19 preset and zero eager fallback --------------------------------


def _planned_max_rows() -> int:
    return 256


def test_r19_preset_keys_tiers_and_budget() -> None:
    preset = r19_compact_preset()
    assert preset.name == "r19_compact"
    buckets = BucketSpec.tight(short_scenes=True)
    plan = preset.plan(graphable=buckets.graphable,
                       max_batch_rows=_planned_max_rows())
    by_shape: dict[tuple[int, int], set[int]] = {}
    for scene, action, rows in plan.keys:
        by_shape.setdefault((scene, action), set()).add(rows)
    assert set(by_shape) == {(31, 16), (96, 16), (96, 32), (64, 16),
                             (48, 16), (31, 32)}
    assert by_shape[(31, 16)] == set(R18PLUS_HOT_ROW_TIERS)
    assert by_shape[(96, 16)] == set(R18PLUS_HOT_ROW_TIERS)
    assert by_shape[(96, 32)] == set(R18PLUS_HOT_ROW_TIERS)
    assert by_shape[(48, 16)] == set(R19_EXTRA_ROW_TIERS)
    assert by_shape[(64, 16)] == {16, 32, 64, 128, 256}
    assert by_shape[(31, 32)] == {16, 32, 64, 128, 256}
    # 33 hot + 5 (64,16) + 8 (48,16) + 5 (31,32) = 51 <= max_graphs 64.
    assert plan.graph_count == 51
    assert preset.max_graphs == 64
    overrides = preset.per_shape_buckets(graphable=buckets.graphable,
                                         max_batch_rows=_planned_max_rows())
    assert overrides[(48, 16)] == R19_EXTRA_ROW_TIERS
    assert set(overrides) == {(31, 16), (96, 16), (96, 32), (48, 16)}
    # r18plus_compact stays byte-identical for existing callers.
    assert graph_preset("r18plus_compact").plan(
        graphable=buckets.graphable,
        max_batch_rows=_planned_max_rows()).graph_count == 38
    assert graph_preset("r19_compact").describe()["shape_row_tiers"] == [
        [[48, 16], list(R19_EXTRA_ROW_TIERS)]]


def _fake_cuda_batch(rows: int, *, scene_len: int,
                     action_len: int) -> object:
    from types import SimpleNamespace

    return SimpleNamespace(
        entity_kind=SimpleNamespace(device=torch.device("cuda")),
        text_ids=None, scene_len=scene_len, action_len=action_len,
        batch_size=rows)


def _fake_output(rows: int, action_len: int) -> object:
    from stpd.p1.rl6_model import Rl6ForwardOutput

    return Rl6ForwardOutput(
        scores=torch.zeros(rows, action_len),
        outcome_logits=torch.zeros(rows, 3),
        hp=torch.zeros(rows),
        pooled=torch.zeros(rows, 1))


@pytest.mark.parametrize("scene,action", [(48, 16), (48, 32), (64, 32),
                                          (31, 32)])
@pytest.mark.parametrize("rows", [64, 96])
def test_r19_split_reuse_has_zero_eager_fallback(
        monkeypatch: pytest.MonkeyPatch, scene: int, action: int,
        rows: int) -> None:
    from test_rl6_model_and_heads import tiny_config

    from stpd.p1.rl6_model import Rl6MFast

    preset = r19_compact_preset()
    buckets = BucketSpec.tight(short_scenes=True)
    plan = preset.plan(graphable=buckets.graphable,
                       max_batch_rows=_planned_max_rows())
    runner = CudaGraphBucketRunner(
        Rl6MFast(tiny_config()).eval(), buckets, device="cuda", enabled=True,
        compact_plan=plan, reuse_graph_shapes=True,
        batch_buckets=(16, 32, 64, 128, 256, 512),
        per_shape_batch_buckets=preset.per_shape_buckets(
            graphable=buckets.graphable, max_batch_rows=_planned_max_rows()))
    # Pretend every planned graph was captured by startup warmup.
    for key in plan.keys:
        runner.graphs[key] = type("_Graph", (), {"replay": lambda self: None})()
        runner._static_batches[key] = object()
        runner._static_outputs[key] = _fake_output(key[2], key[1])
    monkeypatch.setattr(runner, "_copy_batch", lambda source, target: None)
    batch = _fake_cuda_batch(rows, scene_len=scene, action_len=action)
    with torch.no_grad():
        output = runner.run(batch)
    assert output.scores.shape == (rows, action)
    assert runner.eager_fallbacks == 0
    assert runner.replays == 1
    key = runner._planned_key(batch)
    assert key is not None and key in plan
    if key[0] != scene:
        assert runner.reuse_replays == 1


def test_split_and_reuse_can_be_enabled_together() -> None:
    frames, vocabulary = _mixed_frames()
    runtime = _split_runtime(
        vocabulary, reuse_graph_shapes=True, graph_preset="auto")
    plain = _split_runtime(vocabulary, graph_preset="auto")
    try:
        assert runtime.split_scenes is True
        # auto + split + reuse is the R19 production profile; auto + split
        # without reuse keeps the byte-identical R18+ preset.
        assert runtime._graph_preset.name == "r19_compact"
        assert plain._graph_preset.name == "r18plus_compact"
        assert runtime.runner.reuse_graph_shapes is True
        assert runtime._compact_plan is not None
        assert runtime._compact_plan.contains((48, 16, 48))
        assert runtime._compact_plan.contains((31, 32, 64))
        # The four measured fallback keys resolve to a planned (exact or
        # masked-reuse) key on the real split runtime; none takes the eager
        # ``not_in_graph_plan`` path.
        for scene, action in ((48, 16), (48, 32), (64, 32), (31, 32)):
            for rows in (64, 96):
                batch = _fake_cuda_batch(
                    rows, scene_len=scene, action_len=action)
                assert runtime.runner._planned_key(batch) in runtime._compact_plan
    finally:
        runtime.close()
        plain.close()


def test_split_short_entities_validation_and_preset_fit() -> None:
    _frames, vocabulary = _mixed_frames()
    with pytest.raises(ValueError, match="31_or_48"):
        _split_runtime(vocabulary, split_short_entities=32)
    runtime = _split_runtime(vocabulary, split_short_entities=48)
    try:
        assert runtime.split_short_entities == 48
        assert runtime.split_scenes is True
    finally:
        runtime.close()
    # r18plus_compact has no (48, 16) graph, so a 48-short profile must refuse.
    with pytest.raises(ValueError, match="short_scene_graph"):
        _split_runtime(vocabulary, split_short_entities=48,
                       graph_preset="r18plus_compact")


# -- 5. prefetch ordering, lock freedom and reload concurrency --------------


def _lock_owned(lock: object) -> bool:
    owned = getattr(lock, "_is_owned", None)
    return bool(owned()) if owned is not None else False


def test_prefetch_runs_after_the_packed_d2h_and_outside_the_model_lock(
        monkeypatch: pytest.MonkeyPatch) -> None:
    frames, vocabulary = _mixed_frames(rows=8)
    runtime = _runtime(vocabulary, async_staging=True)
    try:
        retained, batch = runtime._decode_batch(_pending(frames))  # type: ignore[misc]
        assert runtime._async_staging is None
        # Prime one forward so the lazy stager exists and has a free slot pair.
        assert runtime._forward_compute(retained, batch, prefetch=False) is not None
        assert runtime._async_staging is not None
        next_retained, next_batch = runtime._decode_batch(_pending(frames))  # type: ignore[misc]
        runtime._decoded_queue.put(
            _DecodedBatch(next_retained, next_batch, 0, put_ns=10**12))
        observed: list[tuple[str, bool]] = []
        original_fetch = runtime._fetch_raw
        original_prefetch = runtime._prefetch_next

        def fetch(batch_arg: object, output: object, *, event: object = None
                  ) -> object:
            observed.append(("fetch", _lock_owned(runtime._model_lock)))
            return original_fetch(batch_arg, output, event=event)  # type: ignore[arg-type]

        def prefetch() -> None:
            observed.append(("prefetch", _lock_owned(runtime._model_lock)))
            original_prefetch()

        monkeypatch.setattr(runtime, "_fetch_raw", fetch)
        monkeypatch.setattr(runtime, "_prefetch_next", prefetch)
        prepared = runtime._forward_compute(retained, batch, prefetch=True)
        assert prepared is not None
        assert [name for name, _owned in observed] == ["fetch", "prefetch"]
        assert observed[0][1] is True   # D2H submitted under the model lock
        assert observed[1][1] is False  # host fill outside the model lock
        staged = runtime._staged_next
        assert staged is not None and staged[0] is not None
        assert staged[1] is not None
    finally:
        runtime._staged_next = None
        runtime.close()


def test_prefetch_fill_does_not_block_a_concurrent_weight_reload(
        monkeypatch: pytest.MonkeyPatch) -> None:
    frames, vocabulary = _mixed_frames(rows=8)
    runtime = _runtime(vocabulary, async_staging=True)
    fill_started = threading.Event()
    fill_release = threading.Event()
    lock_seen: list[bool] = []
    try:
        retained, batch = runtime._decode_batch(_pending(frames))  # type: ignore[misc]
        assert runtime._forward_compute(retained, batch, prefetch=False) is not None
        stager = runtime._async_staging
        assert stager is not None
        next_retained, next_batch = runtime._decode_batch(_pending(frames))  # type: ignore[misc]
        runtime._decoded_queue.put(
            _DecodedBatch(next_retained, next_batch, 0, put_ns=10**12))
        original_fill = _PinnedBatchStaging.fill

        def blocking_fill(self: _PinnedBatchStaging, value: object) -> None:
            lock_seen.append(_lock_owned(runtime._model_lock))
            fill_started.set()
            assert fill_release.wait(timeout=10.0)
            original_fill(self, value)  # type: ignore[arg-type]

        monkeypatch.setattr(_PinnedBatchStaging, "fill", blocking_fill)
        worker = threading.Thread(target=runtime._prefetch_next, daemon=True)
        worker.start()
        assert fill_started.wait(timeout=10.0)
        state = {name: value.clone()
                 for name, value in runtime.model.state_dict().items()}
        started = time.monotonic()
        report = runtime.reload_weights(state, 1)
        assert report["policy_version"] == 1
        assert time.monotonic() - started < 10.0
        # The reload completed while the prefetch fill was still parked: the
        # fill never needed the model lock.
        assert fill_release.is_set() is False
        assert worker.is_alive()
        fill_release.set()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        assert runtime._staged_next is not None
        assert lock_seen and lock_seen[0] is False
    finally:
        fill_release.set()
        runtime._staged_next = None
        runtime.close()


def test_prefetch_failure_refuses_the_next_batch_without_leaking_slots(
        monkeypatch: pytest.MonkeyPatch) -> None:
    frames, vocabulary = _mixed_frames()
    runtime = _split_runtime(vocabulary, async_staging=True)
    try:
        retained, batch = runtime._decode_batch(_pending(frames))  # type: ignore[misc]
        split = retained[0].scene_split
        assert split is not None and split.has_cpu_halves()
        assert runtime._forward_compute(retained, batch, prefetch=False) is not None
        stager = runtime._async_staging
        assert stager is not None
        next_retained, next_batch = runtime._decode_batch(_pending(frames))  # type: ignore[misc]
        runtime._decoded_queue.put(
            _DecodedBatch(next_retained, next_batch, 0, put_ns=10**12))

        def fail(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("prefetch fill boom")

        monkeypatch.setattr(stager, "prefetch_split", fail)
        runtime._prefetch_next()
        assert runtime._staged_next is None
        assert runtime.stats()["async_staging_bad_batches"] == 1
        assert runtime.stats()["refused"].get("batch_failed") == len(next_retained)
        assert not any(stager.debug_slots())
        for item in next_retained:
            assert item.future.done()
            with pytest.raises(rl6_inference.Rl6InferenceError):
                item.future.result()
    finally:
        runtime._staged_next = None
        runtime.close()


# -- 6. staging without meta tensors --------------------------------------


@requires_fast
def test_fill_selected_allocates_no_meta_tensor(
        monkeypatch: pytest.MonkeyPatch) -> None:
    frames, vocabulary = _mixed_frames()
    batch = wire_rows_to_gpu_batch(
        frames, BucketSpec.tight(short_scenes=True), "cpu",
        vocabulary=vocabulary)
    keys = ((31, 16, 32), (96, 32, 32))
    plan, _ = SceneSplit.plan(
        batch, (16, 32, 48, 64), keys, long_tiers=(16, 32, 48, 64),
        narrow_staging=True)
    assert plan is not None
    staging = _PinnedBatchStaging(
        max_rows=256, device=torch.device("cpu"), vectorized_copies=True)
    original_empty = torch.empty

    def no_meta_empty(*args: object, **kwargs: object) -> object:
        assert kwargs.get("device") != "meta", "meta tensor allocation returned"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", no_meta_empty)
    device_batch = staging.prepare_selected(
        batch, index=plan.short_index, widths=plan.short_widths)
    expected, _long = plan.narrow_batches(batch)
    for name in vars(expected):
        _assert_tensors_bitwise(
            getattr(device_batch, name), getattr(expected, name), name)
    assert staging.copy_calls == len(
        [name for name in vars(expected) if getattr(expected, name) is not None])


# -- 7. finalize reply ordering and the no-copy probability view -----------


def test_finalize_delivers_before_updating_batch_stats(
        monkeypatch: pytest.MonkeyPatch) -> None:
    frames, vocabulary = _mixed_frames(rows=8)
    runtime = _runtime(vocabulary, require_commit_ack=True)
    try:
        rows = _pending(frames, responders=True)
        retained, batch = runtime._decode_batch(rows)  # type: ignore[misc]
        prepared = runtime._forward_compute(retained, batch)
        assert prepared is not None
        observed: list[int] = []
        original = runtime._deliver_batch

        def deliver(deliveries: list[tuple[object, ...]]) -> None:
            observed.append(runtime.stats()["batches"])
            original(deliveries)

        monkeypatch.setattr(runtime, "_deliver_batch", deliver)
        runtime._finalize_batch(*prepared)
        assert observed == [0]
        assert runtime.stats()["batches"] == 1
        assert all(item.draft is not None for item in retained)
    finally:
        runtime.close()


def test_lightweight_bin_outcome_probs_is_a_read_only_slice() -> None:
    frames, vocabulary = _mixed_frames(rows=8)
    runtime = _runtime(vocabulary, require_commit_ack=True,
                       sidecar_format="bin")
    try:
        rows = _pending(frames, responders=True)
        for row in rows:
            row.lightweight = True
        retained, batch = runtime._decode_batch(rows)  # type: ignore[misc]
        prepared = runtime._forward_compute(retained, batch)
        assert prepared is not None
        runtime._finalize_batch(*prepared)
        drafts = [item.draft for item in retained]
        assert all(draft is not None for draft in drafts)
        first = drafts[0]["outcome_probs"]
        second = drafts[1]["outcome_probs"]
        assert isinstance(first, np.ndarray) and first.base is not None
        assert first.base is second.base  # one packed batch, per-row views
        before = first.copy()
        meta = {
            "schema": "rl6-rollout-1", "page_id": "p1",
            "page_file": "p1.p1v3page", "page_sha256": "00" * 32,
            "vocab_digest": "00" * 32, "schema_hash_u64": 1,
            "encoder_sha_u64": 2, "policy_version": 0, "committed": False,
        }
        encode_binary_sidecar(meta, drafts)
        assert np.array_equal(first, before)
    finally:
        runtime.close()


# -- 8. parallel-decode threshold and local CPU A/B -----------------------


@requires_fast
def test_92_row_batch_never_enters_the_decode_thread_pool(
        monkeypatch: pytest.MonkeyPatch) -> None:
    assert _fast_bridge._MIN_PARALLEL_ROWS == 160
    frames, vocabulary = _mixed_frames(rows=92)
    monkeypatch.setattr(_fast_bridge, "_DECODE_WORKERS", 4)
    monkeypatch.setattr(
        _fast_bridge, "_get_decode_pool",
        lambda: pytest.fail("92-row batch entered the Python decode pool"))
    batch = wire_rows_to_gpu_batch(
        frames, BucketSpec.tight(short_scenes=True), "cpu",
        vocabulary=vocabulary)
    assert batch.batch_size == 92


@requires_fast
@pytest.mark.parametrize("short_entities", [31, 48])
def test_cpu_decode_and_staging_ab_r18_fill_selected_vs_r19_split(
        capsys: pytest.CaptureFixture[str], short_entities: int) -> None:
    """Real 31/48/96-entity mix: 50 rows at 22, 28 at 34, 14 at 72 entities.

    With ``short_entities=31`` the 34-entity rows are long (50 short / 42 long);
    with 48 they are short (78 / 14).  Both pass the planner's >=20% token-drop
    gate with the keys below.
    """
    rows = 92
    medium_rows = 28
    observations = [
        _known_observation(10, 8) if index < 50
        else _known_observation(20, 16) if index < 50 + medium_rows
        else _known_observation(60, 20)
        for index in range(rows)
    ]
    vocabulary = combat_vocabulary()
    frames = [encode_observation(item, vocabulary=vocabulary).wire
              for item in observations]
    config = Rl6ModelConfig()
    spec = BucketSpec.tight(short_scenes=True)
    keys = ((31, 16, 64), (48, 16, 80), (96, 32, 48), (96, 32, 16))
    tiers = (16, 32, 48, 64, 80, 96, 128, 256)
    iterations = 20

    ref_staging = _PinnedBatchStaging(
        max_rows=256, device=torch.device("cpu"), vectorized_copies=True)
    full = wire_rows_to_gpu_batch(
        frames, spec, "cpu", config=config, vocabulary=vocabulary)
    plan, _ = SceneSplit.plan(
        full, tiers, keys, long_tiers=tiers, narrow_staging=True,
        short_entities=short_entities)
    assert plan is not None and plan.short == (78 if short_entities == 48 else 50)
    ref_staging.prepare_selected(
        full, index=plan.short_index, widths=plan.short_widths)
    ref_staging.prepare_selected(
        full, index=plan.long_index, widths=plan.long_widths)
    started = time.perf_counter()
    for _ in range(iterations):
        ref_staging.prepare_selected(
            full, index=plan.short_index, widths=plan.short_widths)
        ref_staging.prepare_selected(
            full, index=plan.long_index, widths=plan.long_widths)
    ref_stage_ms = (time.perf_counter() - started) * 1000.0 / iterations
    ref_copies = ref_staging.copy_calls

    started = time.perf_counter()
    for _ in range(iterations):
        wire_rows_to_gpu_batch(
            frames, spec, "cpu", config=config, vocabulary=vocabulary)
    ref_decode_ms = (time.perf_counter() - started) * 1000.0 / iterations

    new_staging = _PinnedBatchStaging(
        max_rows=256, device=torch.device("cpu"), vectorized_copies=True)
    split_decode_ms = 0.0
    split_stage_ms = 0.0
    for _ in range(iterations):
        started = time.perf_counter()
        counts, actions, capacity = scan_wire_frames(frames)  # type: ignore[misc]
        planned = SceneSplit.plan_counts(
            rows=rows, scene_len=full.scene_len, action_len=full.action_len,
            entity_counts=counts, action_counts=actions,
            short_entities=short_entities, tiers=tiers, long_tiers=tiers,
            keys=keys)
        assert planned is not None
        halves = wire_rows_to_split_batches(
            frames, short_index=planned.short_index,
            long_index=planned.long_index, short_scene_len=short_entities,
            long_scene_len=full.scene_len, long_action_len=full.action_len,
            config=config, vocabulary=vocabulary, text_capacity=int(capacity))
        assert halves is not None
        split_decode_ms += (time.perf_counter() - started) * 1000.0
        short, long = halves
        started = time.perf_counter()
        new_staging.prepare(short)
        new_staging.prepare(long)
        split_stage_ms += (time.perf_counter() - started) * 1000.0
    split_decode_ms /= iterations
    split_stage_ms /= iterations
    split_copies = new_staging.copy_calls
    # One ``index_select`` per dense field for each of the two R18+ halves;
    # R19 does one vectorized copy per dtype group (4) per half.
    assert ref_copies >= 2 * 15
    assert split_copies <= iterations * 2 * 4
    with capsys.disabled():
        print(
            "\nR19 CPU decode/staging A/B, 92 rows (22/34/72 entity mix), "
            f"short_entities={short_entities}, "
            f"{iterations} iterations, mean ms/iteration: "
            f"r18 decode={ref_decode_ms:.3f} staging(index_select)="
            f"{ref_stage_ms:.3f} total={ref_decode_ms + ref_stage_ms:.3f} "
            f"copies={ref_copies // (iterations + 1)}; "
            f"r19 scan+split decode={split_decode_ms:.3f} staging("
            f"_foreach_copy_)={split_stage_ms:.3f} total="
            f"{split_decode_ms + split_stage_ms:.3f} "
            f"copies={split_copies // iterations}")


def _acked_shard_files(
        runtime: Rl6InferenceRuntime, frames: list[bytes], shard_dir: object,
) -> dict[str, bytes]:
    from stpd.p1.v3.transport import CommitAckPayload, DirectReceiptStatus

    rows = [
        _PendingRow(
            frame=frame, snapshot_id=index, control_token=1,
            episode_id="episode-shard", step_index=index,
            terminal=False, reward=0.0, outcome_class=None,
            future=Future(), responder=object(),
            lightweight=True)
        for index, frame in enumerate(frames)
    ]
    retained, batch = runtime._decode_batch(rows)  # type: ignore[misc]
    prepared = runtime._forward_compute(retained, batch)
    assert prepared is not None
    runtime._finalize_batch(*prepared)
    receipt_ids = prepared[4]
    for index, receipt_id in enumerate(receipt_ids):
        runtime.acknowledge_commit(CommitAckPayload(
            receipt_id=int(receipt_id),
            commit_status=DirectReceiptStatus.Delivered,
            terminal=index == len(receipt_ids) - 1, outcome_class=0,
            ascension=10, combat=True, reward=0.0, hp_target=50.0,
            episode_id=0, step_index=0))
    runtime._run_id = "fedcba98"
    runtime._shard_sequence = 0
    runtime.flush()
    return {path.name: path.read_bytes()
            for path in sorted(shard_dir.rglob("*")) if path.is_file()}  # type: ignore[union-attr]


def test_commitack_shard_pages_and_sidecars_are_byte_identical(
        monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    frames, vocabulary = _mixed_frames(rows=16)
    native = _split_runtime(
        vocabulary, require_commit_ack=True, sidecar_format="bin",
        shard_dir=tmp_path / "native")
    reference = _split_runtime(
        vocabulary, require_commit_ack=True, sidecar_format="bin",
        shard_dir=tmp_path / "reference")
    try:
        native_files = _acked_shard_files(native, frames, native.shard_dir)
        with monkeypatch.context() as patch:
            patch.setattr(rl6_inference, "scan_wire_frames", lambda frames: None)
            reference_files = _acked_shard_files(
                reference, frames, reference.shard_dir)
        assert native_files, "no shard pages were written"
        assert native_files == reference_files
    finally:
        native.close()
        reference.close()


def test_legacy_non_narrow_split_supports_the_48_short_bucket() -> None:
    frames, vocabulary = _mixed_frames(rows=8)
    runtime = _split_runtime(vocabulary)
    try:
        batch = runtime._synthetic_batch(64, 96, 32)
        short_mask = torch.arange(64) < 56
        batch.scene_valid[short_mask, 48:] = False
        batch.action_valid[short_mask, 16:] = False
        batch.global_nums[:, 0] = torch.arange(64) / 64
        keys = ((48, 16, 64), (96, 32, 16))
        plan, packed = SceneSplit.plan(
            batch, (16, 32, 48, 64), keys, long_tiers=(16, 32, 64),
            narrow_staging=False, short_entities=48)
        assert plan is not None and plan.short == 56 and plan.narrow is False
        assert packed is not batch
        with torch.no_grad():
            reference = runtime.runner.run(batch)
            split = plan.run(runtime.runner, packed)
        for name in vars(reference):
            actual = getattr(split, name)[plan.restore]
            expected = getattr(reference, name)
            if not torch.isfinite(expected).all():
                continue
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    finally:
        runtime.close()
