"""Focused local coverage for opt-in double-buffered inference staging.

The production path is ``Rl6InferenceRuntime(async_staging=True)`` on CUDA:
a dedicated copy stream transfers batch N+1 while batch N is on the compute
stream.  These tests run the same lifecycle on CPU with two stand-ins:

* the real ``_PinnedBatchStaging`` buffers (synchronous when ``stream=None``);
* a fake copy stream/event pair for the ready/release/slot-reuse protocol.

CUDA throughput itself is deliberately not asserted here; it needs the site
A/B on real A100s.
"""
from __future__ import annotations

import time
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_p1_v3_contract import combat_observation

from stpd.p1 import rl6_inference
from stpd.p1.rl6_inference import (
    Rl6InferenceError,
    Rl6InferenceRuntime,
    _AsyncBatchStaging,
    _DecodedBatch,
    _PendingRow,
    _PinnedBatchStaging,
)
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.vocab import Vocabulary

ROOT = Path(__file__).resolve().parents[2]
VOCAB_FILE = ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"


@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_FILE.read_bytes())


@pytest.fixture(scope="module")
def frame(vocabulary: Vocabulary) -> bytes:
    return encode_observation(combat_observation(), vocabulary=vocabulary).wire


def _runtime(vocabulary: Vocabulary, *, async_staging: bool = False,
             start: bool = False, **options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "device": "cpu",
        "vocabulary": vocabulary,
        "require_commit_ack": False,
        "max_batch_rows": 4,
        "max_wait_ms": 2.0,
        "seed": 7,
        "start": start,
        "async_staging": async_staging,
    }
    values.update(options)
    return Rl6InferenceRuntime("MFast-192", **values)  # type: ignore[arg-type]


def _row(frame: bytes, *, snapshot_id: int = 0,
         future: Future[object] | None = None,
         responder: object | None = None) -> _PendingRow:
    return _PendingRow(
        frame=frame, snapshot_id=snapshot_id, control_token=1,
        episode_id="episode", step_index=0, terminal=False, reward=0.0,
        outcome_class=None, future=future, responder=responder)


def _run_direct(runtime: Rl6InferenceRuntime, frame: bytes,
                snapshot_id: int) -> object:
    future: Future[object] = Future()
    runtime._run_batch([_row(frame, snapshot_id=snapshot_id, future=future)])
    return future.result(timeout=20.0)


def test_split_fill_transfer_preserves_every_field_including_text(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, max_batch_rows=8)
    try:
        batch = runtime._build_batch([frame] * 8)
        rows = batch.batch_size
        text_ids = torch.arange(rows * 3, dtype=torch.int64).reshape(rows, 3) % 7
        batch = replace(
            batch, text_ids=text_ids,
            text_valid=text_ids.remainder(2).eq(0),
            text_owner=torch.arange(rows, dtype=torch.int64) % 2)
        staging = _PinnedBatchStaging(max_rows=8, device=torch.device("cpu"))

        prepared = staging.prepare(batch)
        staging.fill(batch)
        split = staging.transfer()

        for name, source in batch.__dict__.items():
            expected = getattr(prepared, name)
            actual = getattr(split, name)
            if source is None:
                assert expected is None and actual is None, name
                continue
            assert actual is not None, name
            assert torch.equal(actual, source), name
            assert torch.equal(actual, expected), name
        allocations = staging.allocations
        batches = staging.batches

        # A smaller later batch reuses the same allocation and only its prefix.
        # Drop its own (wider) text fields so this also exercises the no-text
        # prefix path against the existing text slot.
        small = replace(
            runtime._build_batch([frame] * 3),
            text_ids=None, text_valid=None, text_owner=None)
        staging.fill(small)
        smaller = staging.transfer()
        for name, source in small.__dict__.items():
            actual = getattr(smaller, name)
            if source is None:
                assert actual is None, name
            else:
                assert torch.equal(actual, source), name
        assert staging.allocations == allocations
        assert staging.batches == batches + 1
        with pytest.raises(RuntimeError, match="transfer_without_fill"):
            staging.transfer()
    finally:
        runtime.close()


class _FakeEvent:
    def __init__(self) -> None:
        self.records = 0
        self.done = True
        self.syncs = 0

    def record(self, _stream: object | None = None) -> None:
        self.records += 1
        self.done = True

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.syncs += 1
        self.done = True


class _FakeStream:
    def __init__(self) -> None:
        self.syncs = 0

    def synchronize(self) -> None:
        self.syncs += 1


class _FakeStreamContext:
    def __init__(self, stream: _FakeStream) -> None:
        self.stream = stream

    def __enter__(self) -> _FakeStream:
        return self.stream

    def __exit__(self, *_exc: object) -> None:
        return None


def test_double_buffer_uses_distinct_slots_and_event_wait(
        vocabulary: Vocabulary, frame: bytes,
        monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[object] = []
    monkeypatch.setattr(
        rl6_inference, "_copy_stream_context",
        lambda stream: _FakeStreamContext(stream))
    monkeypatch.setattr(
        rl6_inference, "_compute_waits_event",
        lambda _device, event: waits.append(event))

    runtime = _runtime(vocabulary, max_batch_rows=8)
    try:
        batch = runtime._build_batch([frame] * 8)
        stream = _FakeStream()
        stager = _AsyncBatchStaging(
            max_rows=8, device=torch.device("cpu"), stream=stream,
            event_factory=_FakeEvent)

        first = stager.stage(batch)
        assert stager.debug_slots() == (True, False)
        assert stager.wait(first).batch_size == batch.batch_size
        stager.release(first)
        assert stager.debug_slots() == (False, False)

        second = stager.prefetch(batch)
        # The prefetch must never reuse the slot the current batch just used
        # until that slot's release event says the compute stream is done.
        assert second.slot != first.slot
        assert stager.debug_slots() == (False, True)
        assert stager.wait(second).batch_size == batch.batch_size
        stager.release(second)

        # Force the slot chooser to observe an incomplete release event; it
        # must synchronize that event before overwriting the pinned buffer.
        stager._release[first.slot].done = False
        third = stager.prefetch(batch)
        assert third.slot == first.slot
        assert stager.slot_waits >= 1
        assert stager._release[first.slot].syncs >= 1
        assert stager.wait(third).batch_size == batch.batch_size
        stager.release(third)

        assert stager.misses == 1
        assert stager.prefetches == 2
        assert stager.hits == 2
        assert len(waits) == 3
        stager.close()
        assert stream.syncs == 1
        assert stager.closed is True
        with pytest.raises(RuntimeError, match="async_staging_closed"):
            stager.stage(batch)
    finally:
        runtime.close()


def test_cpu_default_path_is_unchanged_and_async_matches_exactly(
        vocabulary: Vocabulary, frame: bytes) -> None:
    results: dict[bool, list[object]] = {}
    stats: dict[bool, dict[str, object]] = {}
    for async_staging in (False, True):
        runtime = _runtime(vocabulary, async_staging=async_staging)
        try:
            results[async_staging] = [
                _run_direct(runtime, frame, snapshot_id=index)
                for index in range(6)
            ]
            stats[async_staging] = runtime.stats()
        finally:
            runtime.close()

    assert stats[False]["async_staging_active"] is False
    assert stats[False]["async_staging"] is False
    assert "async_staging_prefetches" not in stats[False]
    assert stats[True]["async_staging_active"] is True
    assert stats[True]["async_staging_misses"] == 6
    assert stats[True]["async_staging_prefetches"] == 0
    for sync, staged in zip(results[False], results[True], strict=True):
        assert staged.action_index == sync.action_index
        assert staged.behavior_logp == sync.behavior_logp
        assert staged.value_logits == sync.value_logits


def test_forward_thread_prefetches_while_current_gpu_is_busy(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(
        vocabulary, async_staging=True, start=True, max_wait_ms=6.0,
        simulated_forward_ms=1.0, simulated_forward_fixed_ms=2.0)
    try:
        futures = [
            runtime.submit(frame, snapshot_id=index, control_token=1)
            for index in range(24)
        ]
        decisions = [future.result(timeout=20.0) for future in futures]
        assert len(decisions) == 24
        stats = runtime.stats()
        assert stats["batches"] == 6
        assert stats["rows_forwarded"] == 24
        assert stats["async_staging_prefetches"] >= 1
        assert stats["async_staging_hits"] >= 1
        assert stats["async_staging_bad_batches"] == 0
        assert stats["refused"] == {}
    finally:
        runtime.close()


def test_bad_prefetched_batch_is_refused_without_failing_current(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, async_staging=True)
    try:
        # First direct batch creates the lazy stager.
        assert _run_direct(runtime, frame, snapshot_id=0) is not None
        stager = runtime._async_staging
        assert stager is not None

        bad_row = _row(frame, snapshot_id=1, responder=object())
        runtime._decoded_queue.put(
            _DecodedBatch([bad_row], runtime._build_batch([frame]), 0))

        def fail(_batch: object) -> object:
            raise ValueError("bad staged batch")

        stager.prefetch = fail  # type: ignore[method-assign]
        prepared = runtime._forward_compute(
            [_row(frame, snapshot_id=2, responder=object())],
            runtime._build_batch([frame]), prefetch=True)
        assert prepared is not None
        assert runtime._staged_next is None
        stats = runtime.stats()
        assert stats["async_staging_bad_batches"] == 1
        assert stats["refused"] == {"batch_failed": 1}
        # The next forward still works after the refused prefetch.
        assert _run_direct(runtime, frame, snapshot_id=3) is not None
    finally:
        runtime.close()


def test_close_refuses_prefetched_rows_and_releases_the_slot(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, async_staging=True)
    try:
        assert _run_direct(runtime, frame, snapshot_id=0) is not None
        stager = runtime._async_staging
        assert stager is not None
        prefetched_row = _row(frame, snapshot_id=1, responder=object())
        runtime._decoded_queue.put(
            _DecodedBatch([prefetched_row], runtime._build_batch([frame]), 0))
        runtime._prefetch_next_locked()
        assert runtime._staged_next is not None
        assert any(stager.debug_slots())
    finally:
        stats = runtime.close()

    assert stats["refused"] == {"runtime_stopped": 1}
    assert all(not busy for busy in stager.debug_slots())
    assert stager.closed is True


def test_close_while_forward_thread_has_queued_work_is_bounded(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(
        vocabulary, async_staging=True, start=True, max_wait_ms=6.0,
        simulated_forward_ms=0.5, simulated_forward_fixed_ms=1.0)
    try:
        futures = [
            runtime.submit(frame, snapshot_id=index, control_token=1)
            for index in range(32)
        ]
    finally:
        started = time.monotonic()
        stats = runtime.close()
        elapsed = time.monotonic() - started

    assert elapsed < 20.0
    assert all(future.done() for future in futures)
    assert stats["refused"].get("batch_failed", 0) <= 32
    assert stats["async_staging_active"] is True


def test_hot_reload_with_async_staging_keeps_in_place_and_reprojects(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, async_staging=True)
    try:
        before = _run_direct(runtime, frame, snapshot_id=0)
        model_id = id(runtime.model)
        runner_id = id(runtime.runner)
        captures = runtime.runner.captures

        def bump() -> dict[str, torch.Tensor]:
            state = {name: value.detach().clone()
                     for name, value in runtime.model.state_dict().items()}
            key = next(name for name in state if name.endswith("qkv.weight"))
            state[key] = state[key] + 0.01
            return state

        report = runtime.reload_weights(bump(), 1)
        assert report["in_place"] is True
        assert report["graph_captures_delta"] == 0
        assert id(runtime.model) == model_id
        assert id(runtime.runner) == runner_id
        assert runtime.runner.captures == captures
        after = _run_direct(runtime, frame, snapshot_id=1)
        assert runtime.policy_version == 1
        assert after.behavior_logp != before.behavior_logp
    finally:
        runtime.close()


def test_async_staging_requires_a_boolean(vocabulary: Vocabulary) -> None:
    with pytest.raises(ValueError, match="rl6_async_staging_must_be_boolean"):
        Rl6InferenceRuntime(
            "MFast-192", device="cpu", vocabulary=vocabulary,
            async_staging=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rl6_async_staging_rows_must_be_positive"):
        _AsyncBatchStaging(max_rows=0, device=torch.device("cpu"))


def test_rejection_path_still_bad_batches_the_whole_single_row(
        vocabulary: Vocabulary, frame: bytes) -> None:
    """A malformed frame must stay a typed refusal with async staging on."""
    runtime = _runtime(vocabulary, async_staging=True)
    try:
        with pytest.raises(Rl6InferenceError):
            runtime.submit(b"\x00" * 8)
        assert runtime.stats()["rows_refused"] == 1
    finally:
        runtime.close()
