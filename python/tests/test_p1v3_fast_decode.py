"""Parity, fail-closed and speed proofs for the C99 p1-v3 fast decoder.

The C library is the learner/inference hot path; the pure-Python bridge remains
the semantic reference.  These tests deliberately generate rows from the same
real RL5 observation fixtures used by the wire contract suite: combat with
statuses/orbs/potions/previews/multiple targets/intent history/extensions/turn
counters/free travel/boss witnesses, plus shop/event/select/map surfaces, an
unknown-definition text fallback and an unknown action kind.
"""
from __future__ import annotations

import copy
import dataclasses
import struct
import time
import zlib

import pytest
import torch
from test_p1_v3_contract import (
    combat_observation,
    event_observation,
    fixture_vocabulary,
    map_observation,
    select_observation,
    shop_observation,
)

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.p1.v3 import _fast_bridge, wire
from stpd.p1.v3.batch import (
    BridgeError,
    ColumnarWirePage,
    wire_rows_to_gpu_batch,
)
from stpd.p1.v3.encode import encode_observation

_FAST = _fast_bridge.fast_bridge_available()
requires_fast = pytest.mark.skipif(
    not _FAST, reason=f"C99 decoder unavailable: {_fast_bridge.fast_bridge_error()}")


def _diverse_observations() -> list[dict]:
    combat = combat_observation()
    # A confirmed cumulative Boss witness (not merely the act roster).
    witnessed = copy.deepcopy(combat)
    witnessed["run"]["content"]["boss_clearance"] = {"witnesses": [
        {"kind": "completed_boss_reward", "act": 1, "boss_id": "HEXAGHOST"},
        {"kind": "completed_boss_reward", "act": 1, "is_second_boss": True},
    ]}
    # Unknown-definition text fallback, including non-ASCII bytes, plus a fresh
    # free-travel fact and different public turn counters.
    unknown = copy.deepcopy(combat)
    unknown["run"]["content"]["free_travel"] = {"times_used": 2, "is_used_up": True}
    unknown["scene"]["content"]["context"]["cards_played_this_turn"] = 4
    unknown["scene"]["content"]["context"]["powers_played_this_turn"] = 1
    unknown["scene"]["content"]["hand"].append({
        "entity_id": "cx", "definition_id": "NEVER_SEEN_DEFINITION",
        "name": "Mystery ☃", "description": "An unknown future card — 未来",
        "type": "Skill", "cost": 1, "can_play": True,
    })
    return [combat, witnessed, unknown, shop_observation(),
            event_observation(), select_observation(), map_observation()]


def _encoded_rows() -> tuple[object, list[bytes]]:
    observations = _diverse_observations()
    vocabulary = fixture_vocabulary(observations)
    frames = [encode_observation(observation, vocabulary=vocabulary).wire
              for observation in observations]
    return vocabulary, frames


def _assert_batches_equal(reference, candidate) -> None:
    for name in reference.__dict__:
        left = getattr(reference, name)
        right = getattr(candidate, name)
        if left is None or right is None:
            assert (left is None) == (right is None), name
            continue
        assert left.shape == right.shape, name
        assert left.dtype == right.dtype, name
        assert torch.equal(left, right), f"{name} is not bit-for-bit equal"


@requires_fast
@pytest.mark.parametrize("verify_digests", [True, False])
def test_fast_decode_is_bit_for_bit_identical_to_python(monkeypatch,
                                                        verify_digests):
    vocabulary, frames = _encoded_rows()
    page = ColumnarWirePage.build(frames)
    assert _fast_bridge.fast_bridge_available()
    decoded = [page.decode(i, vocabulary=vocabulary) for i in range(page.row_count)]
    assert page.row_shape_counts().tolist() == [
        [row.entities.count + row.statuses.count + row.run_bosses.count + row.event.count,
         row.actions.count] for row in decoded]

    # The native bridge itself must handle this batch (not silently fall back).
    frames_view = [page.row(index) for index in range(page.row_count)]
    parts = _fast_bridge.decode_frames_to_numpy(
        frames_view, bucket_spec=BucketSpec.common(), config=Rl6ModelConfig(),
        vocabulary=vocabulary, verify_digests=verify_digests)
    assert isinstance(parts, dict)
    assert int(parts["has_unknown_text"].sum()) >= 1
    assert parts["text_ids"] is not None

    monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
    reference = wire_rows_to_gpu_batch(
        page, vocabulary=vocabulary, verify_digests=verify_digests)
    monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")
    fast = wire_rows_to_gpu_batch(
        page, vocabulary=vocabulary, verify_digests=verify_digests)
    _assert_batches_equal(reference, fast)

    # The page helper must produce the same dense tensors without page.decode().
    fast_page = page.decode_rows_to_batch(
        range(page.row_count), vocabulary=vocabulary,
        verify_digests=verify_digests)
    _assert_batches_equal(reference, fast_page)

    # The boss witness / unknown-text facts really were exercised.
    assert int(fast.bosses_cleared.max()) >= 1
    assert fast.text_ids is not None and int(fast.text_ids.shape[0]) >= 1


def test_learner_shape_order_preserves_stable_sort_across_pages(tmp_path):
    import json

    from stpd.p1.v3.batch import write_page
    from stpd.rl.rl6_runner import Rl6ShardDataset, build_fixture_sidecar

    vocabulary, frames = _encoded_rows()
    paths = []
    for index, selected in enumerate((frames[::2], frames[1::2])):
        page = ColumnarWirePage.build(selected, page_id=f"mixed-{index}")
        path = write_page(page, tmp_path / f"mixed-{index}.p1v3")
        sidecar = build_fixture_sidecar(
            page, vocabulary=vocabulary, trajectories=1, trajectory_rows=len(selected),
            trajectory_prefix=f"{index}-")
        path.with_name(path.name + ".rollout.json").write_text(
            json.dumps(sidecar.to_json()), encoding="utf-8")
        paths.append(path)

    # Tiny buckets deliberately exercise the exact-length overflow path.
    dataset = Rl6ShardDataset(
        paths, vocabulary=vocabulary, bucket_spec=BucketSpec(scene=(2, 4), action=(1, 2)))
    try:
        shuffled = [6, 2, 5, 3, 0, 4, 1, 2]
        assert len({dataset.row_bucket(index) for index in shuffled}) > 2
        assert dataset.sort_indices_by_bucket(shuffled) == sorted(
            shuffled, key=dataset.row_bucket)
    finally:
        dataset.close()


@requires_fast
def test_untracked_slice_never_reads_frames_after_pool_submit_fails(monkeypatch):
    vocabulary, frames = _encoded_rows()
    queued = []

    class FailingPool:
        def submit(self, task, *args):
            queued.append((task, args))
            raise RuntimeError("worker start failed")

    def forbidden_native_call(*_args):
        pytest.fail("untracked slice reached native decode after buffer release")

    library = _fast_bridge._ensure_loaded()
    assert library is not None
    monkeypatch.setattr(library, "p1v3_decode_batch_to_dense", forbidden_native_call)
    monkeypatch.setattr(_fast_bridge, "_DECODE_WORKERS", 2)
    monkeypatch.setattr(_fast_bridge, "_get_decode_pool", FailingPool)

    with pytest.raises(RuntimeError, match="worker start failed"):
        _fast_bridge.decode_frames_to_numpy(
            frames * 24, bucket_spec=BucketSpec.tight(),
            config=Rl6ModelConfig(), vocabulary=vocabulary)

    # A real ThreadPoolExecutor can enqueue the slice before trying to start a
    # worker. Emulate a surviving worker picking up that untracked slice later.
    assert len(queued) == 1
    task, args = queued[0]
    task(*args)


@requires_fast
def test_fast_decode_covers_boss_clearance_and_extension_paths():
    vocabulary, frames = _encoded_rows()
    page = ColumnarWirePage.build(frames)
    batch = wire_rows_to_gpu_batch(page, vocabulary=vocabulary,
                                   verify_digests=False)
    from stpd.p1.v3.batch import GLOBAL_CARDS_PLAYED_INDEX
    # The unknown-text row carries cards_played_this_turn=4.
    assert 4.0 in {float(value) for value in
                   batch.global_nums[:, GLOBAL_CARDS_PLAYED_INDEX]}
    assert int((batch.entity_num_mask[:, :, 18] == 1).sum()) >= 1  # intent length
    assert int((batch.entity_num_mask[:, :, 20:24] == 1).sum()) >= 1  # slot kind
    assert int((batch.entity_num_mask[:, :, 24:28] == 1).sum()) >= 1  # signature


@requires_fast
def test_fast_decode_fails_closed_with_reference_error_codes(monkeypatch):
    vocabulary, frames = _encoded_rows()
    good = frames[0]
    assert wire.unpack_wire_row(good, vocabulary=vocabulary)

    counts = list(wire._parse_header(good)[1])
    text_bytes = wire._parse_header(good)[2]  # type: ignore[index]
    spans, _payload, actions_offset, catalog_end = wire._layout(counts, text_bytes)
    span_by_name = {(table, column): (offset, size)
                    for table, column, offset, size, _nbytes in spans}

    def finish(payload: bytes) -> bytes:
        """Recompute the wire payload checksum after a semantic mutation."""
        frame = bytearray(good)
        frame[wire.HEADER_BYTES:] = payload
        checksum = zlib.crc32(payload) & 0xFFFFFFFF
        struct.pack_into("<I", frame, 108, checksum)
        return bytes(frame)

    payload = bytearray(good[wire.HEADER_BYTES:])
    cases: list[tuple[str, bytes, bool]] = []
    cases.append(("magic", b"BAD!" + good[4:], True))
    cases.append(("truncated", good[:-17], True))
    cases.append(("crc", good[:-1] + bytes([good[-1] ^ 0xFF]), True))

    bad_digest = bytearray(good)
    bad_digest[36] ^= 0xFF  # observation_sha256
    cases.append(("digest", bytes(bad_digest), True))

    bad_schema = bytearray(good)
    struct.pack_into("<Q", bad_schema, 12, 0)
    cases.append(("schema", bytes(bad_schema), True))

    bad_vocab = bytearray(good)
    version = struct.unpack_from("<Q", bad_vocab, 28)[0]
    struct.pack_into("<Q", bad_vocab, 28, version + 1)
    cases.append(("vocabulary", bytes(bad_vocab), True))

    entity_offset, _ = span_by_name[("cards", "entity_idx")]
    entity_payload = bytearray(payload)
    struct.pack_into("<H", entity_payload, entity_offset, 0xFFFF)
    cases.append(("bounds", finish(bytes(entity_payload)), False))

    damage_offset, _ = span_by_name[("cards", "damage")]
    damage_payload = bytearray(payload)
    struct.pack_into("<f", damage_payload, damage_offset, float("nan"))
    cases.append(("number", finish(bytes(damage_payload)), False))

    def captured(frame: bytes, verify: bool) -> tuple[type[BaseException], str | None]:
        monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
        with pytest.raises((wire.WireError, BridgeError)) as reference:
            wire_rows_to_gpu_batch([frame], vocabulary=vocabulary,
                                   verify_digests=verify)
        monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")
        with pytest.raises((wire.WireError, BridgeError)) as native:
            wire_rows_to_gpu_batch([frame], vocabulary=vocabulary,
                                   verify_digests=verify)
        assert type(native.value) is type(reference.value)
        assert getattr(native.value, "code", None) == getattr(reference.value, "code",
                                                              None)
        return type(native.value), getattr(native.value, "code", None)

    seen: dict[str, str | None] = {}
    for name, frame, verify in cases:
        _kind, code = captured(frame, verify)
        seen[name] = code
        assert code is not None
    assert len(set(seen.values())) >= 5

    # A row that passes the wire contract but violates a model-config bound must
    # surface the reference BridgeError, not a native-only exception.
    small = dataclasses.replace(Rl6ModelConfig(), num_action_kinds=1)
    monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
    with pytest.raises(BridgeError) as reference:
        wire_rows_to_gpu_batch([good], vocabulary=vocabulary, config=small)
    monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")
    with pytest.raises(BridgeError) as native:
        wire_rows_to_gpu_batch([good], vocabulary=vocabulary, config=small)
    assert native.value.code == reference.value.code == "bridge_action_kind"


@requires_fast
def test_fast_decode_is_at_least_15x_faster_than_python(monkeypatch, capsys):
    vocabulary, frames = _encoded_rows()
    # One real combat row repeated keeps the comparison to the decoder itself.
    page = ColumnarWirePage.build([frames[0]] * 256)
    spec = BucketSpec.common()

    def python_ms() -> float:
        monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
        try:
            start = time.perf_counter()
            wire_rows_to_gpu_batch(page, spec, "cpu", vocabulary=vocabulary,
                                   verify_digests=False)
            return (time.perf_counter() - start) * 1000.0
        finally:
            monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")

    # Warm the compiler/library load and first-touch allocations before timing.
    wire_rows_to_gpu_batch(page, spec, "cpu", vocabulary=vocabulary,
                           verify_digests=False)
    native = []
    for _ in range(5):
        start = time.perf_counter()
        wire_rows_to_gpu_batch(page, spec, "cpu", vocabulary=vocabulary,
                               verify_digests=False)
        native.append((time.perf_counter() - start) * 1000.0)
    native_ms = min(native)
    reference_ms = python_ms()
    ratio = reference_ms / native_ms
    with capsys.disabled():
        print(f"\np1v3 256-row decode: python={reference_ms:.2f} ms "
              f"native={native_ms:.2f} ms ratio={ratio:.1f}x")
    assert ratio >= 20.0, (reference_ms, native_ms)
    assert native_ms < 30.0, native_ms


@requires_fast
def test_full_sts2_v01110_vocab_decodes_defect_observation_with_zero_text(monkeypatch):
    from pathlib import Path

    from stpd.p1.v3.vocab import Vocabulary

    vocab_path = (Path(__file__).resolve().parents[2]
                  / "components" / "direct-host" / "fixtures"
                  / "p1v3_vocab_sts2_v01110.json")
    vocabulary = Vocabulary.loads(vocab_path.read_bytes())
    defect_obs = copy.deepcopy(combat_observation())
    defect_obs["player"]["content"]["character_definition_id"] = "DEFECT"
    defect_obs["player"]["content"]["character_name"] = "The Defect"
    defect_obs["player"]["content"]["relics"] = [
        {"entity_id": "r_core", "definition_id": "CRACKED_CORE",
         "name": "Cracked Core", "description": "Channel 1 Lightning."}
    ]
    defect_obs["scene"]["content"]["hand"] = [
        {"entity_id": "c_zap", "definition_id": "ZAP", "name": "Zap",
         "type": "Skill", "cost": 1, "description": "Channel 1 Lightning."},
        {"entity_id": "c_dual", "definition_id": "DUALCAST", "name": "Dualcast",
         "type": "Skill", "cost": 1, "description": "Evoke your next Orb twice."},
        {"entity_id": "c_strike", "definition_id": "STRIKE_DEFECT", "name": "Strike",
         "type": "Attack", "cost": 1, "damage": 6, "description": "Deal 6 damage."},
    ]
    defect_obs["scene"]["content"]["orbs"] = [
        {"entity_id": "o1", "definition_id": "LIGHTNING_ORB", "passive": 3, "evoke": 8}
    ]
    defect_obs["scene"]["content"]["enemies"][0]["definition_id"] = "VANTOM_BOSS"
    defect_obs["scene"]["content"]["enemies"][0]["intent"] = {
        "kind": "Attack", "damage": 11, "hits": 1
    }
    defect_obs["scene"]["content"]["surface"]["playable_cards"] = [
        {"entity_id": "c_zap", "can_play": True},
        {"entity_id": "c_dual", "can_play": True},
        {"entity_id": "c_strike", "target_entity_ids": [
            defect_obs["scene"]["content"]["enemies"][0]["entity_id"]
        ]},
    ]
    defect_obs["piles"]["content"]["zones"] = [
        {"zone": "draw", "ordering": "unordered_multiset", "cards": [
            {"entity_id": "d_def", "definition_id": "DEFEND_DEFECT", "name": "Defend",
             "type": "Skill", "cost": 1, "block": 5, "description": "Gain 5 Block."}
        ]},
        {"zone": "discard", "ordering": "native_visible_order", "cards": []},
        {"zone": "exhaust", "ordering": "native_visible_order", "cards": []},
    ]
    defect_obs["deck"]["content"]["cards"] = list(defect_obs["scene"]["content"]["hand"])
    defect_obs["catalog"] = [
        {"choice_id": "a0", "kind": "combat.play_card", "subject": "c_zap",
         "label": "Zap", "mapped": True},
        {"choice_id": "a1", "kind": "combat.end_turn", "label": "End Turn", "mapped": True},
    ]
    frame = encode_observation(defect_obs, vocabulary=vocabulary).wire
    fast = wire_rows_to_gpu_batch([frame], vocabulary=vocabulary, verify_digests=True)
    assert fast.text_ids is None
    assert fast.text_valid is None
    assert fast.text_owner is None
    monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
    reference = wire_rows_to_gpu_batch([frame], vocabulary=vocabulary, verify_digests=True)
    monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")
    _assert_batches_equal(reference, fast)


@requires_fast
def test_parallel_unknown_text_decode_is_bit_for_bit_identical(monkeypatch):
    """128 mixed rows exercise the shared atomic text cursor and owner sort."""
    vocabulary, frames = _encoded_rows()
    batch = [frames[index % len(frames)] for index in range(128)]
    fast = wire_rows_to_gpu_batch(
        batch, BucketSpec.tight(), "cpu", vocabulary=vocabulary,
        verify_digests=True)
    monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
    try:
        reference = wire_rows_to_gpu_batch(
            batch, BucketSpec.tight(), "cpu", vocabulary=vocabulary,
            verify_digests=True)
    finally:
        monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")
    _assert_batches_equal(reference, fast)
    assert fast.text_ids is not None
    assert int(fast.text_ids.shape[0]) >= 100
