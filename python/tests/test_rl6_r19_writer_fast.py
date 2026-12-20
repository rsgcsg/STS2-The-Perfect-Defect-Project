"""R19 pass 2: GIL-free page build, fast write_page flags and zero-init decode.

Every native shortcut is admitted only after proving byte/tensor identity with
the pure-Python reference path.  These tests pin:

* ``ColumnarWirePage.build`` C99 artifacts vs the Python builder for 0, 1 and
  700 mixed rows (bytes/bytearray/memoryview), including the cached zero-copy
  index blob and serialized ``.p1v3page`` bytes;
* ``write_page(..., verify=False, atomic=False, fsync=False)`` round-trips
  through ``open_page(..., full=True)`` and skips only the redundant work;
* malformed row frames keep the exact Python ``PageError`` type/code/message;
* dense decode outputs (full, parallel and split) stay bit-identical across
  every field including padding and action source/destination sentinels.
"""
from __future__ import annotations

import copy
import struct

import numpy as np
import pytest
import torch
from test_p1_v3_contract import (
    combat_observation,
    combat_vocabulary,
    event_observation,
    fixture_vocabulary,
    map_observation,
    select_observation,
    shop_observation,
)

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.p1.v3 import _fast_bridge, batch, wire
from stpd.p1.v3.batch import (
    BridgeError,
    ColumnarWirePage,
    PageError,
    open_page,
    scan_wire_frames,
    wire_rows_to_gpu_batch,
    wire_rows_to_split_batches,
    write_page,
)
from stpd.p1.v3.encode import encode_observation

_FAST = _fast_bridge.fast_bridge_available()
requires_fast = pytest.mark.skipif(
    not _FAST, reason=f"C99 decoder unavailable: {_fast_bridge.fast_bridge_error()}")


def _diverse_frames() -> tuple[object, list[bytes]]:
    """Real mixed rows: combat, boss witness, unknown text, shop/event/select/map."""
    combat = combat_observation()
    witnessed = copy.deepcopy(combat)
    witnessed["run"]["content"]["boss_clearance"] = {"witnesses": [
        {"kind": "completed_boss_reward", "act": 1, "boss_id": "HEXAGHOST"},
        {"kind": "completed_boss_reward", "act": 1, "is_second_boss": True},
    ]}
    unknown = copy.deepcopy(combat)
    unknown["run"]["content"]["free_travel"] = {"times_used": 2, "is_used_up": True}
    unknown["scene"]["content"]["context"]["cards_played_this_turn"] = 4
    unknown["scene"]["content"]["context"]["powers_played_this_turn"] = 1
    unknown["scene"]["content"]["hand"].append({
        "entity_id": "cx", "definition_id": "NEVER_SEEN_DEFINITION",
        "name": "Mystery ☃", "description": "An unknown future card — 未来",
        "type": "Skill", "cost": 1, "can_play": True,
    })
    observations = [combat, witnessed, unknown, shop_observation(),
                    event_observation(), select_observation(), map_observation()]
    vocabulary = fixture_vocabulary(observations)
    frames = [encode_observation(observation, vocabulary=vocabulary).wire
              for observation in observations]
    return vocabulary, frames


def _known_combat_frames(*, rows: int, medium: int = 0) -> tuple[object, list[bytes]]:
    """Text-free combat rows for the native split decoder."""
    vocabulary = combat_vocabulary()

    def known(cards: int, actions: int) -> dict:
        observation = combat_observation(cards=cards)
        for card in observation["scene"]["content"]["hand"]:
            if card["definition_id"] == "UNKNOWN_NEW_CARD":
                card["definition_id"] = "DEFEND_IRONCLAD"
                card["name"] = "Defend"
                card["can_play"] = True
                card.pop("unplayable_reason", None)
        base = copy.deepcopy(observation["catalog"][0])
        base.pop("previews", None)
        observation["catalog"] = [copy.deepcopy(base) for _ in range(actions)]
        return observation

    short = rows // 2
    observations = [
        known(10, 8) if index < short
        else known(20, 16) if index < short + medium
        else known(60, 20)
        for index in range(rows)
    ]
    frames = [encode_observation(item, vocabulary=vocabulary).wire
              for item in observations]
    return vocabulary, frames


def _assert_pages_equal(left: ColumnarWirePage, right: ColumnarWirePage) -> None:
    assert left.page_id == right.page_id
    assert left.row_count == right.row_count
    assert left.row_offsets == right.row_offsets
    assert left.row_digests == right.row_digests
    assert left.bytes_total == right.bytes_total
    assert left.page_sha256 == right.page_sha256
    assert bytes(left.data) == bytes(right.data)
    assert left.data.readonly
    assert left._data_crc32 == right._data_crc32
    assert left._index_crc32 == right._index_crc32
    assert bytes(left._index_blob()) == bytes(right._index_blob())
    assert left == right


def _assert_batches_equal(reference: object, candidate: object) -> None:
    for name in vars(reference):
        left = getattr(reference, name)
        right = getattr(candidate, name)
        if left is None or right is None:
            assert (left is None) == (right is None), name
            continue
        assert left.shape == right.shape, name
        assert left.dtype == right.dtype, name
        assert torch.equal(left, right), f"{name} is not bit-for-bit equal"


# -- 1. page build parity ---------------------------------------------------


@requires_fast
@pytest.mark.parametrize("input_kind", ["bytes", "bytearray", "memoryview"])
@pytest.mark.parametrize("count", [0, 1, 700])
def test_c99_page_build_is_bit_identical_to_python_reference(
        count: int, input_kind: str, tmp_path, monkeypatch) -> None:
    _, frames = _diverse_frames()
    base = [frames[index % len(frames)] for index in range(count)]
    if input_kind == "bytearray":
        rows: list[object] = [bytearray(row) for row in base]
    elif input_kind == "memoryview":
        rows = [memoryview(row) for row in base]
    else:
        rows = list(base)

    native = ColumnarWirePage.build(rows)
    assert native._cached_index_blob is not None
    assert native._index_blob() is native._cached_index_blob
    with monkeypatch.context() as patch:
        patch.setattr(_fast_bridge, "fast_bridge_available", lambda: False)
        reference = ColumnarWirePage.build(rows)
    assert reference._cached_index_blob is None
    _assert_pages_equal(native, reference)

    native_path = write_page(
        native, tmp_path / f"native-{input_kind}-{count}.p1v3",
        fsync=False, verify=False, atomic=False)
    reference_path = write_page(
        reference, tmp_path / f"reference-{input_kind}-{count}.p1v3",
        fsync=False)
    assert native_path.read_bytes() == reference_path.read_bytes()


@requires_fast
def test_c99_page_build_forces_native_attempt(monkeypatch) -> None:
    _, frames = _diverse_frames()
    original = _fast_bridge.build_page_artifacts
    calls: list[int] = []

    def tracked(rows):
        calls.append(len(rows))
        return original(rows)

    with monkeypatch.context() as patch:
        patch.setattr(_fast_bridge, "build_page_artifacts", tracked)
        page = ColumnarWirePage.build(frames[:3])
    assert calls == [3]
    assert page.row_count == 3


# -- 2. fast write_page flags ----------------------------------------------


@requires_fast
def test_write_page_fast_flags_round_trip_and_defaults(tmp_path, monkeypatch) -> None:
    vocabulary, frames = _diverse_frames()
    page = ColumnarWirePage.build(frames[:2], page_id="fast-flags")
    path = tmp_path / "nested" / "fast.p1v3"

    result = write_page(page, path, fsync=False, verify=False, atomic=False)
    assert result == path
    assert not list(path.parent.glob(".*tmp*"))
    with open_page(path, vocabulary=vocabulary, full=True) as opened:
        assert opened.page_id == page.page_id
        assert opened.row_offsets == page.row_offsets
        assert opened.row_digests == page.row_digests
        assert opened.page_sha256 == page.page_sha256
        assert bytes(opened.data) == bytes(page.data)
        opened.verify(vocabulary=vocabulary, full=True)

    default_path = write_page(page, tmp_path / "default.p1v3")
    assert path.read_bytes() == default_path.read_bytes()
    assert not list(default_path.parent.glob(".*tmp*"))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("page.verify was called")

    with monkeypatch.context() as patch:
        patch.setattr(ColumnarWirePage, "verify", forbidden)
        write_page(page, path, fsync=False, verify=False, atomic=False)
        with pytest.raises(AssertionError, match="page.verify was called"):
            write_page(page, path, fsync=False, verify=True, atomic=False)

    with monkeypatch.context() as patch:
        patch.setattr(
            batch.tempfile, "mkstemp",
            lambda *_a, **_k: pytest.fail("atomic=False called mkstemp"))
        write_page(page, path, fsync=False, verify=False, atomic=False)

    failure_path = tmp_path / "fail" / "page.p1v3"
    with monkeypatch.context() as patch:
        def broken_fsync(_descriptor):
            raise OSError("disk full")

        patch.setattr(batch.os, "fsync", broken_fsync)
        with pytest.raises(OSError, match="disk full"):
            write_page(page, failure_path, fsync=True, verify=False, atomic=False)
    assert not failure_path.exists()

    page.close()
    for verify_flag in (True, False):
        with pytest.raises(PageError) as raised:
            write_page(page, path, fsync=False, verify=verify_flag, atomic=False)
        assert raised.value.code == "page_closed"


# -- 3. malformed frame error parity ---------------------------------------


def _mutate(frame: bytes, offset: int, fmt: str, value: object) -> bytes:
    mutated = bytearray(frame)
    struct.pack_into(fmt, mutated, offset, value)
    return bytes(mutated)


@requires_fast
@pytest.mark.parametrize("case", [
    "truncated", "empty", "magic", "version", "header_size", "table_count",
    "numeric_format", "schema_hash", "total_length", "payload_length",
])
def test_malformed_page_frames_match_python_errors(case: str, monkeypatch) -> None:
    _, frames = _diverse_frames()
    good = frames[0]
    if case == "truncated":
        bad = good[:-17]
    elif case == "empty":
        bad = b""
    elif case == "magic":
        bad = b"BAD!" + good[4:]
    elif case == "version":
        bad = _mutate(good, 4, "<H", wire.FORMAT_VERSION + 1)
    elif case == "header_size":
        bad = _mutate(good, 6, "<H", wire.HEADER_BYTES - 1)
    elif case == "table_count":
        bad = _mutate(good, 8, "<H", 29)
    elif case == "numeric_format":
        bad = _mutate(good, 10, "<B", 2)
    elif case == "schema_hash":
        bad = _mutate(good, 12, "<Q", 0)
    elif case == "total_length":
        bad = _mutate(good, 104, "<I", len(good) + 1)
    else:
        bad = _mutate(good, 100, "<I", len(good) - wire.HEADER_BYTES + 1)
    rows = [good, bad]

    with monkeypatch.context() as patch:
        patch.setattr(_fast_bridge, "fast_bridge_available", lambda: False)
        with pytest.raises(PageError) as reference:
            ColumnarWirePage.build(rows)
    original = _fast_bridge.build_page_artifacts
    calls: list[int] = []

    def tracked(candidate):
        calls.append(len(candidate))
        return original(candidate)

    with monkeypatch.context() as patch:
        patch.setattr(_fast_bridge, "build_page_artifacts", tracked)
        with pytest.raises(PageError) as native:
            ColumnarWirePage.build(rows)
    assert calls == [2]
    assert type(native.value) is type(reference.value)
    assert native.value.code == reference.value.code
    assert str(native.value) == str(reference.value)


def test_unsupported_page_row_type_stays_bridge_error() -> None:
    with pytest.raises(BridgeError) as raised:
        ColumnarWirePage.build([123])  # type: ignore[list-item]
    assert raised.value.code == "bridge_row_type"


# -- 4. zero-init decode parity -------------------------------------------


@requires_fast
@pytest.mark.parametrize("row_count", [7, 192])
def test_full_decode_zero_init_is_bit_identical_including_padding(
        row_count: int, monkeypatch) -> None:
    vocabulary, base = _diverse_frames()
    frames = [base[index % len(base)] for index in range(row_count)]
    spec = BucketSpec.tight()
    config = Rl6ModelConfig()
    fast = wire_rows_to_gpu_batch(
        frames, spec, "cpu", config=config, vocabulary=vocabulary,
        verify_digests=True)
    with monkeypatch.context() as patch:
        patch.setenv("RL6_DISABLE_FAST_DECODE", "1")
        reference = wire_rows_to_gpu_batch(
            frames, spec, "cpu", config=config, vocabulary=vocabulary,
            verify_digests=True)
    _assert_batches_equal(reference, fast)

    counts, actions, _capacity = scan_wire_frames(frames)  # type: ignore[misc]
    scene_len, action_len = fast.scene_len, fast.action_len
    assert scene_len > int(counts.max()) and action_len > int(actions.max())
    for row in range(row_count):
        entities, action_count = int(counts[row]), int(actions[row])
        assert not fast.entity_kind[row, entities:scene_len].any()
        assert not fast.entity_nums[row, entities:scene_len].any()
        assert not fast.entity_num_mask[row, entities:scene_len].any()
        assert not fast.scene_valid[row, entities:scene_len].any()
        assert not fast.action_kind[row, action_count:action_len].any()
        assert not fast.action_nums[row, action_count:action_len].any()
        assert not fast.action_valid[row, action_count:action_len].any()
        assert (fast.action_src_idx[row, action_count:action_len] == -1).all()
        assert (fast.action_dst_idx[row, action_count:action_len] == -1).all()


@requires_fast
def test_split_decode_zero_init_is_bit_identical_including_padding(
        monkeypatch) -> None:
    vocabulary, frames = _known_combat_frames(rows=64, medium=0)
    config = Rl6ModelConfig()
    counts, actions, capacity = scan_wire_frames(frames)  # type: ignore[misc]
    short_index = np.arange(32, dtype=np.int64)
    long_index = np.arange(32, 64, dtype=np.int64)
    short_scene_len = 31
    short_action_len = 16
    long_scene_len = 96
    long_action_len = 32
    assert int(counts[short_index].max()) <= short_scene_len
    assert int(actions[short_index].max()) <= short_action_len
    assert int(counts[long_index].max()) <= long_scene_len
    assert int(actions[long_index].max()) <= long_action_len

    halves = wire_rows_to_split_batches(
        frames, short_index=short_index, long_index=long_index,
        short_scene_len=short_scene_len, long_scene_len=long_scene_len,
        long_action_len=long_action_len, config=config, vocabulary=vocabulary,
        text_capacity=int(capacity))
    assert halves is not None
    short, long_batch = halves

    spec = BucketSpec(scene=(long_scene_len,), action=(long_action_len,))
    with monkeypatch.context() as patch:
        patch.setenv("RL6_DISABLE_FAST_DECODE", "1")
        full = wire_rows_to_gpu_batch(
            frames, spec, "cpu", config=config, vocabulary=vocabulary,
            verify_digests=True)
    entity_names = {
        "entity_kind", "entity_def", "entity_aux_def", "entity_zone", "entity_flags",
        "entity_nums", "entity_num_mask", "scene_valid", "entity_pos",
        "pos_mask",
    }
    action_names = {
        "action_kind", "action_src_idx", "action_dst_idx", "action_nums",
        "action_num_mask", "action_valid",
    }
    for candidate, index, scene_len, action_len, label in (
            (short, short_index, short_scene_len, short_action_len, "short"),
            (long_batch, long_index, long_scene_len, long_action_len, "long")):
        assert candidate.batch_size == int(index.size)
        assert candidate.scene_len == scene_len
        assert candidate.action_len == action_len
        for name in vars(full):
            full_value = getattr(full, name)
            candidate_value = getattr(candidate, name)
            if full_value is None:
                assert candidate_value is None, f"{label}.{name}"
                continue
            expected = full_value[torch.as_tensor(index)]
            if name in entity_names:
                expected = expected[:, :scene_len]
            elif name in action_names:
                expected = expected[:, :action_len]
            assert candidate_value.shape == expected.shape, f"{label}.{name}"
            assert candidate_value.dtype == expected.dtype, f"{label}.{name}"
            assert torch.equal(candidate_value, expected), \
                f"{label}.{name} is not bit-for-bit equal"

    short_valid = int(counts[short_index].max())
    long_valid = int(counts[long_index].max())
    assert short_valid == 25  # 22 wire entities + 2 synthetic STATUS + 1 BOSS
    assert not short.entity_kind[:, short_valid:short_scene_len].any()
    assert not short.entity_nums[:, short_valid:short_scene_len].any()
    assert not short.action_kind[:, 8:short_action_len].any()
    assert (short.action_src_idx[:, 8:short_action_len] == -1).all()
    assert (short.action_dst_idx[:, 8:short_action_len] == -1).all()
    assert not long_batch.entity_kind[:, long_valid:long_scene_len].any()
    assert not long_batch.action_kind[:, 20:long_action_len].any()
    assert (long_batch.action_src_idx[:, 20:long_action_len] == -1).all()
    assert (long_batch.action_dst_idx[:, 20:long_action_len] == -1).all()
