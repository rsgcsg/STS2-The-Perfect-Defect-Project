"""R18 serving: opt-in asynchronous raw D2H handoff.

``async_fetch=True`` submits one packed D2H plus a completion event from the
forward thread and returns; the finalize thread waits that event, clones the
rows out of the bounded pinned slot and only then releases the slot.  These
tests run the production runtime on CPU with a gated stand-in event, so they
assert the real handoff order, receipt/model-version binding and numerics
without a GPU.  CUDA throughput is not measured here; the A100 A/B belongs to
the site run.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_p1_v3_contract import combat_observation

from stpd.p1 import rl6_inference
from stpd.p1.rl6_inference import (
    Rl6InferenceRuntime,
    _AsyncRawFetchPool,
    _PendingRawFetch,
    _PendingRow,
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


def _runtime(vocabulary: Vocabulary, *, async_fetch: bool,
             start: bool = False, **options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "device": "cpu",
        "vocabulary": vocabulary,
        "require_commit_ack": False,
        "max_batch_rows": 4,
        "max_wait_ms": 2.0,
        "seed": 7,
        "start": start,
        "async_fetch": async_fetch,
    }
    values.update(options)
    return Rl6InferenceRuntime("MFast-192", **values)  # type: ignore[arg-type]


def _pending_row(frame: bytes, *, snapshot_id: int, step_index: int,
                 future: Future[object]) -> _PendingRow:
    return _PendingRow(
        frame=frame, snapshot_id=snapshot_id, control_token=1,
        episode_id=f"episode-{snapshot_id}", step_index=step_index,
        terminal=False, reward=0.0, outcome_class=None,
        future=future, responder=None)


def _prepare(runtime: Rl6InferenceRuntime, frame: bytes, *,
             snapshot_id: int, rows: int = 1):
    pending: list[_PendingRow] = []
    futures: list[Future[object]] = []
    for offset in range(rows):
        future: Future[object] = Future()
        pending.append(_pending_row(
            frame, snapshot_id=snapshot_id + offset, step_index=offset,
            future=future))
        futures.append(future)
    prepared = runtime._forward_compute(pending, runtime._build_batch(
        [frame] * rows))
    assert prepared is not None
    assert isinstance(prepared[2], _PendingRawFetch)
    return prepared, futures


def _start_finalize(runtime: Rl6InferenceRuntime, prepared: object,
                    name: str = "r18-finalize"):
    errors: list[BaseException] = []

    def run() -> None:
        try:
            runtime._finalize_batch(*prepared)  # type: ignore[misc]
        except BaseException as error:  # noqa: BLE001 - surfaced by the test
            errors.append(error)

    thread = threading.Thread(target=run, name=name)
    thread.start()
    return thread, errors


def _run_direct(runtime: Rl6InferenceRuntime, frame: bytes, *,
                snapshot_id: int) -> object:
    future: Future[object] = Future()
    runtime._run_batch([_pending_row(
        frame, snapshot_id=snapshot_id, step_index=0, future=future)])
    return future.result(timeout=20.0)


def _run_batch_rows(runtime: Rl6InferenceRuntime, frame: bytes, *,
                    snapshot_id: int, rows: int) -> list[object]:
    pending: list[_PendingRow] = []
    futures: list[Future[object]] = []
    for offset in range(rows):
        future: Future[object] = Future()
        pending.append(_pending_row(
            frame, snapshot_id=snapshot_id + offset, step_index=offset,
            future=future))
        futures.append(future)
    runtime._run_batch(pending)
    return [future.result(timeout=20.0) for future in futures]


class _GatedEvent:
    """CPU stand-in whose completion is controlled by the test."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.reached = threading.Event()
        self.records = 0
        self.syncs = 0

    def record(self, *_args: object, **_kwargs: object) -> None:
        self.records += 1

    def query(self) -> bool:
        return self.done.is_set()

    def synchronize(self) -> None:
        self.syncs += 1
        if self.done.is_set():
            return
        assert threading.current_thread().name == "r18-finalize", (
            "forward synchronized the async D2H")
        self.reached.set()
        assert self.done.wait(5.0), "test did not release the gated event"

    def release(self) -> None:
        self.done.set()


@pytest.fixture
def gated_events(monkeypatch: pytest.MonkeyPatch) -> list[_GatedEvent]:
    events: list[_GatedEvent] = []

    def factory(_device: torch.device) -> _GatedEvent:
        event = _GatedEvent()
        events.append(event)
        return event

    monkeypatch.setattr(rl6_inference, "_create_raw_fetch_event", factory)
    return events


def test_async_fetch_requires_a_boolean(vocabulary: Vocabulary) -> None:
    with pytest.raises(ValueError, match="rl6_async_fetch_must_be_boolean"):
        Rl6InferenceRuntime(
            "MFast-192", device="cpu", vocabulary=vocabulary,
            async_fetch=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rl6_async_fetch_rows_must_be_positive"):
        _AsyncRawFetchPool(
            max_rows=0, width=8, device=torch.device("cpu"))


def test_cpu_default_is_unchanged_and_async_matches_exactly(
        vocabulary: Vocabulary, frame: bytes) -> None:
    results: dict[bool, list[object]] = {}
    stats: dict[bool, dict[str, object]] = {}
    for async_fetch in (False, True):
        runtime = _runtime(vocabulary, async_fetch=async_fetch)
        try:
            results[async_fetch] = [
                _run_direct(runtime, frame, snapshot_id=index)
                for index in range(6)
            ]
            stats[async_fetch] = runtime.stats()
        finally:
            runtime.close()

    assert stats[False]["async_fetch"] is False
    assert stats[False]["async_fetch_active"] is False
    assert "async_fetch_buffers" not in stats[False]
    assert stats[True]["async_fetch"] is True
    assert stats[True]["async_fetch_active"] is True
    assert stats[True]["async_fetch_buffers"] == 2
    assert stats[True]["async_fetch_batches"] == 6
    assert stats[True]["async_fetch_busy"] == 0
    for sync, fetched in zip(results[False], results[True], strict=True):
        assert fetched == sync


def test_async_raw_pack_is_byte_identical_to_sync(
        vocabulary: Vocabulary, frame: bytes,
        gated_events: list[_GatedEvent]) -> None:
    rows = 3
    sync_runtime = _runtime(vocabulary, async_fetch=False)
    async_runtime = _runtime(vocabulary, async_fetch=True)
    try:
        batch = sync_runtime._build_batch([frame] * rows)
        classes = sync_runtime.config.outcome_classes
        output = SimpleNamespace(
            scores=torch.randn(rows, batch.action_len),
            outcome_logits=torch.randn(rows, classes),
            hp=torch.randn(rows),
        )
        sync_raw = sync_runtime._fetch_raw(batch, output)
        handle = async_runtime._fetch_raw(batch, output)
        assert isinstance(handle, _PendingRawFetch)
        assert handle.slot.event.records == 1
        assert async_runtime.stats()["async_fetch_busy"] == 1
        handle.slot.event.release()
        async_raw = handle.wait()
        assert torch.equal(async_raw, sync_raw)
        assert sync_runtime._raw_pack_calls == async_runtime._raw_pack_calls == 3
        assert async_runtime.stats()["async_fetch_busy"] == 0
        width = batch.action_len + classes + 1
        assert async_runtime.stats()["async_fetch_host_bytes"] == (
            2 * async_runtime.max_batch_rows * width * 4)
    finally:
        sync_runtime.close()
        async_runtime.close()


def test_forward_returns_before_gated_d2h_and_finalize_waits(
        vocabulary: Vocabulary, frame: bytes,
        gated_events: list[_GatedEvent]) -> None:
    runtime = _runtime(vocabulary, async_fetch=True)
    try:
        first, first_futures = _prepare(runtime, frame, snapshot_id=10)
        event = first[2].slot.event
        assert event.records == 1
        assert event.query() is False

        thread, errors = _start_finalize(runtime, first)
        assert event.reached.wait(2.0)
        assert thread.is_alive()
        assert first_futures[0].done() is False

        # The second slot is free even though the first D2H has not completed:
        # the forward path submitted the next batch without synchronizing.
        second, second_futures = _prepare(
            runtime, frame, snapshot_id=20, rows=2)
        assert second[2].slot is not first[2].slot

        event.release()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert errors == []
        assert first_futures[0].result(timeout=5.0).snapshot_id == 10

        second[2].slot.event.release()
        runtime._finalize_batch(*second)
        assert [future.result(timeout=5.0).snapshot_id
                for future in second_futures] == [20, 21]
        assert runtime.stats()["async_fetch_busy"] == 0
    finally:
        runtime.close()


def test_bounded_pool_backpressures_a_third_submission(
        vocabulary: Vocabulary, frame: bytes,
        gated_events: list[_GatedEvent]) -> None:
    runtime = _runtime(vocabulary, async_fetch=True)
    try:
        first, first_futures = _prepare(runtime, frame, snapshot_id=10)
        second, second_futures = _prepare(runtime, frame, snapshot_id=20)
        assert runtime.stats()["async_fetch_busy"] == 2

        third: dict[str, object] = {}

        def prepare_third() -> None:
            third["prepared"], third["futures"] = _prepare(
                runtime, frame, snapshot_id=30)

        thread = threading.Thread(target=prepare_third, name="r18-third")
        thread.start()
        thread.join(timeout=0.3)
        assert thread.is_alive(), "a third slot was allocated past the bound"

        first_event = first[2].slot.event
        finalize_thread, errors = _start_finalize(runtime, first)
        assert first_event.reached.wait(2.0)
        first_event.release()
        finalize_thread.join(timeout=5.0)
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert errors == []
        assert "prepared" in third
        assert first_futures[0].result(timeout=5.0).snapshot_id == 10

        second[2].slot.event.release()
        runtime._finalize_batch(*second)
        third["prepared"][2].slot.event.release()
        runtime._finalize_batch(*third["prepared"])
        assert second_futures[0].result(timeout=5.0).snapshot_id == 20
        assert third["futures"][0].result(timeout=5.0).snapshot_id == 30
        assert runtime.stats()["async_fetch_waits"] >= 1
        assert runtime.stats()["async_fetch_busy"] == 0
    finally:
        runtime.close()


def test_out_of_order_finalize_preserves_numerics_and_receipts(
        vocabulary: Vocabulary, frame: bytes,
        gated_events: list[_GatedEvent]) -> None:
    baseline = _runtime(vocabulary, async_fetch=False)
    try:
        sync_first = _run_batch_rows(
            baseline, frame, snapshot_id=10, rows=2)
        sync_second = _run_batch_rows(
            baseline, frame, snapshot_id=20, rows=3)
    finally:
        baseline.close()

    runtime = _runtime(vocabulary, async_fetch=True)
    try:
        first, first_futures = _prepare(
            runtime, frame, snapshot_id=10, rows=2)
        second, second_futures = _prepare(
            runtime, frame, snapshot_id=20, rows=3)
        # Finalize the later batch first; each handle owns its own pinned slot.
        second[2].slot.event.release()
        runtime._finalize_batch(*second)
        first[2].slot.event.release()
        runtime._finalize_batch(*first)
        fetched_first = [future.result(timeout=5.0) for future in first_futures]
        fetched_second = [future.result(timeout=5.0) for future in second_futures]
        assert fetched_first == sync_first
        assert fetched_second == sync_second
        assert [decision.receipt_id for decision in fetched_first] == [1, 2]
        assert [decision.receipt_id for decision in fetched_second] == [3, 4, 5]
    finally:
        runtime.close()


def test_hot_reload_does_not_rebind_an_in_flight_fetch(
        vocabulary: Vocabulary, frame: bytes,
        gated_events: list[_GatedEvent]) -> None:
    baseline = _runtime(vocabulary, async_fetch=False)
    try:
        before = _run_direct(baseline, frame, snapshot_id=10)
    finally:
        baseline.close()

    runtime = _runtime(vocabulary, async_fetch=True)
    try:
        first, first_futures = _prepare(runtime, frame, snapshot_id=10)

        def bump() -> dict[str, torch.Tensor]:
            state = {name: value.detach().clone()
                     for name, value in runtime.model.state_dict().items()}
            key = next(name for name in state if name.endswith("qkv.weight"))
            state[key] = state[key] + 0.01
            return state

        report = runtime.reload_weights(bump(), 1)
        assert report["in_place"] is True
        first[2].slot.event.release()
        runtime._finalize_batch(*first)
        old = first_futures[0].result(timeout=5.0)
        assert old.policy_version == 0
        assert old == before

        second, second_futures = _prepare(runtime, frame, snapshot_id=20)
        second[2].slot.event.release()
        runtime._finalize_batch(*second)
        new = second_futures[0].result(timeout=5.0)
        assert new.policy_version == 1
        assert new.behavior_logp != old.behavior_logp
    finally:
        runtime.close()


def test_finalize_error_releases_the_slot_and_next_batch_serves(
        vocabulary: Vocabulary, frame: bytes,
        gated_events: list[_GatedEvent]) -> None:
    runtime = _runtime(vocabulary, async_fetch=True)
    original_score = runtime._score_batch_cpu
    try:
        first, _first_futures = _prepare(runtime, frame, snapshot_id=10)
        first[2].slot.event.release()

        def fail(*_args: object, **_kwargs: object) -> torch.Tensor:
            raise RuntimeError("score boom")

        runtime._score_batch_cpu = fail  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="score boom"):
            runtime._finalize_batch(*first)
        pool = runtime._async_fetch_pools[next(iter(runtime._async_fetch_pools))]
        assert pool.debug_slots() == (False, False)

        runtime._score_batch_cpu = original_score  # type: ignore[method-assign]
        second, second_futures = _prepare(runtime, frame, snapshot_id=20)
        second[2].slot.event.release()
        runtime._finalize_batch(*second)
        assert second_futures[0].result(timeout=5.0).snapshot_id == 20
    finally:
        runtime._score_batch_cpu = original_score  # type: ignore[method-assign]
        runtime.close()


class _CloseEvent:
    """Event whose completion is observed by pool.close()."""

    def __init__(self) -> None:
        self.done = False
        self.records = 0
        self.syncs = 0

    def record(self, *_args: object, **_kwargs: object) -> None:
        self.records += 1

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.syncs += 1
        self.done = True


def test_pool_close_quiesces_an_inflight_handle(
        vocabulary: Vocabulary, frame: bytes,
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[_CloseEvent] = []

    def factory(_device: torch.device) -> _CloseEvent:
        event = _CloseEvent()
        events.append(event)
        return event

    monkeypatch.setattr(rl6_inference, "_create_raw_fetch_event", factory)
    runtime = _runtime(vocabulary, async_fetch=True)
    try:
        prepared, _futures = _prepare(runtime, frame, snapshot_id=10)
        handle = prepared[2]
        pool = handle.pool
        assert pool.debug_slots() == (True, False)
        pool.close()
        assert handle.slot.event.syncs == 1
        assert pool.debug_slots() == (False, False)
        with pytest.raises(RuntimeError, match="async_fetch_closed"):
            pool.acquire()
        # A late handle wait is still safe: the event already completed and no
        # new submission can reuse the buffer.
        copied = handle.wait()
        assert torch.equal(copied, handle.host)
    finally:
        runtime.close()


def test_async_fetch_coexists_with_async_staging(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(
        vocabulary, async_fetch=True, start=True, max_wait_ms=6.0,
        async_staging=True, simulated_forward_ms=0.2,
        simulated_forward_fixed_ms=0.5)
    try:
        futures = [
            runtime.submit(frame, snapshot_id=index, control_token=1)
            for index in range(24)
        ]
        decisions = [future.result(timeout=20.0) for future in futures]
        stats = runtime.stats()
    finally:
        runtime.close()

    assert len(decisions) == 24
    assert stats["refused"] == {}
    assert stats["async_staging_prefetches"] >= 1
    assert stats["async_fetch_batches"] >= 1
    assert stats["async_fetch_busy"] == 0


def test_runtime_close_drains_async_fetch_handles(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(
        vocabulary, async_fetch=True, start=True, max_wait_ms=6.0,
        simulated_forward_ms=0.2, simulated_forward_fixed_ms=0.5)
    try:
        futures = [
            runtime.submit(frame, snapshot_id=index, control_token=1)
            for index in range(16)
        ]
    finally:
        started = time.monotonic()
        stats = runtime.close()
        elapsed = time.monotonic() - started

    assert elapsed < 20.0
    assert all(future.done() for future in futures)
    assert stats["async_fetch_active"] is True
    assert stats["async_fetch_busy"] == 0
