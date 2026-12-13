"""R18+ runtime contract: split staging, slot quarantine and stats telemetry.

CPU-only tests that drive the production ``Rl6InferenceRuntime`` forward and
finalize paths with synthetic dense batches.  They pin the narrow-scene split
end to end (decode -> stage -> replay -> finalize), the release-event quarantine
path, and the counters a Friday log needs to attribute async backpressure.
"""
from __future__ import annotations

import contextlib
import math
import threading
from concurrent.futures import Future
from pathlib import Path

import pytest
import torch
from test_rl6_model_and_heads import tiny_batch, tiny_config
from test_rl6_r17_serving import _repeat_rows

from stpd.p1 import inference_service, rl6_inference
from stpd.p1.rl6_forward import BucketSpec, SceneSplit
from stpd.p1.rl6_inference import (
    Rl6InferenceRuntime,
    _AsyncBatchStaging,
    _DecodedBatch,
    _PendingRow,
    _PinnedBatchStaging,
)


def _runtime(**options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "device": "cpu",
        "require_commit_ack": False,
        "start": False,
        "max_batch_rows": 64,
        "max_wait_ms": 2.0,
        "seed": 7,
    }
    values.update(options)
    return Rl6InferenceRuntime("MFast-192", **values)  # type: ignore[arg-type]


def _split_runtime(**options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "buckets": BucketSpec.tight(),
        "compact_graphs": True,
        "compile_inference": True,
        "use_cuda_graph": True,
        "split_scenes": True,
    }
    values.update(options)
    return _runtime(**values)


def _mixed_batch(runtime: Rl6InferenceRuntime, *, rows: int = 64,
                 short_rows: int = 48) -> object:
    """A synthetic (96, 32) batch with the first ``short_rows`` rows short."""
    batch = runtime._synthetic_batch(rows, 96, 32)
    mask = torch.arange(rows) < short_rows
    batch.scene_valid[mask, 31:] = False
    batch.action_valid[mask, 16:] = False
    batch.action_src_idx[:] = 3
    batch.action_dst_idx[:] = 5
    batch.action_valid[:, 0] = True
    batch.global_nums[:, 0] = torch.arange(rows) / rows
    return batch


def _pending(rows: int) -> tuple[list[_PendingRow], list[Future[object]]]:
    retained: list[_PendingRow] = []
    futures: list[Future[object]] = []
    for index in range(rows):
        future: Future[object] = Future()
        retained.append(_PendingRow(
            frame=b"", snapshot_id=index, control_token=1,
            episode_id=f"episode-{index}", step_index=index, terminal=False,
            reward=0.0, outcome_class=None, future=future))
        futures.append(future)
    return retained, futures


def _deliver(runtime: Rl6InferenceRuntime, batch: object,
             rows: int) -> list[object]:
    runtime._receipt_sequence = 0
    retained, futures = _pending(rows)
    prepared = runtime._forward_compute(retained, batch)  # type: ignore[arg-type]
    assert prepared is not None
    runtime._finalize_batch(*prepared)
    return [future.result(timeout=20.0) for future in futures]


# -- staging release-event quarantine --------------------------------------


class _FakeEvent:
    def __init__(self, *, fail_record: bool = False) -> None:
        self.fail_record = fail_record
        self.records = 0
        self.syncs = 0

    def record(self, *_args: object, **_kwargs: object) -> None:
        self.records += 1
        if self.fail_record:
            raise RuntimeError("record boom")

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self.syncs += 1


class _FakeStream:
    def __init__(self, *, fail_sync: bool = False) -> None:
        self.fail_sync = fail_sync
        self.syncs = 0

    def synchronize(self) -> None:
        self.syncs += 1
        if self.fail_sync:
            raise RuntimeError("copy stream sync boom")


def _stager(monkeypatch: pytest.MonkeyPatch, *, stream: _FakeStream | None = None,
            buffers: int = 2, fail_release: bool = True
            ) -> tuple[_AsyncBatchStaging, list[_FakeEvent]]:
    events: list[_FakeEvent] = []

    def factory() -> _FakeEvent:
        event = _FakeEvent()
        events.append(event)
        return event

    monkeypatch.setattr(rl6_inference, "_copy_stream_context",
                        lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(rl6_inference, "_compute_waits_event",
                        lambda device, event: None)
    stager = _AsyncBatchStaging(
        max_rows=8, device=torch.device("cpu"),
        stream=stream if stream is not None else _FakeStream(),
        event_factory=factory, buffers=buffers)
    # Factory order: ``buffers`` ready events, then ``buffers`` release events.
    if fail_release:
        for event in events[buffers:]:
            event.fail_record = True
    return stager, events


def _staging_batch() -> object:
    return _repeat_rows(tiny_batch(tiny_config()), 4)


def test_release_event_failure_quarantines_the_slot(
        monkeypatch: pytest.MonkeyPatch) -> None:
    stager, _events = _stager(monkeypatch)
    staged = stager.stage(_staging_batch())  # type: ignore[arg-type]

    def boom(_device: object) -> None:
        raise RuntimeError("compute sync boom")

    monkeypatch.setattr(rl6_inference, "_synchronize_compute", boom)
    assert stager.release(staged) is False
    assert stager.release_event_errors == 1
    assert stager.release_sync_errors == 1
    assert stager.release_event_recoveries == 0
    assert stager.debug_slots()[staged.slot] is True
    assert stager.quarantined_slots == [staged.slot]
    report = stager.report()
    assert report["staging_release_event_errors"] == 1
    assert report["staging_quarantined_slots"] == [staged.slot]
    assert report["staging_last_release_error"]
    # A second release never retries the failed event or frees the slot.
    assert stager.release(staged) is False
    assert stager.release_event_errors == 1
    assert stager.debug_slots()[staged.slot] is True

    # The quarantined slot is never acquired again: the other slot serves the
    # next batch, and a third stage is refused instead of overwriting live data.
    second = stager.stage(_staging_batch())  # type: ignore[arg-type]
    assert second.slot != staged.slot
    with pytest.raises(RuntimeError, match="no_free_slot"):
        stager.stage(_staging_batch())  # type: ignore[arg-type]


def test_release_event_failure_recovers_after_a_synchronize(
        monkeypatch: pytest.MonkeyPatch) -> None:
    stager, _events = _stager(monkeypatch)
    staged = stager.stage(_staging_batch())  # type: ignore[arg-type]
    calls: list[torch.device] = []
    monkeypatch.setattr(rl6_inference, "_synchronize_compute",
                        lambda device: calls.append(device))
    assert stager.release(staged) is True
    assert calls == [stager.device]
    assert stager.release_event_errors == 1
    assert stager.release_event_recoveries == 1
    assert stager.release_sync_errors == 0
    assert stager.quarantined_slots == []
    assert stager.debug_slots() == (False, False)


def test_stage_failure_frees_after_copy_stream_sync_or_quarantines(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # The warmup ``ready.record()`` raises, the fallback release record also
    # raises, and a copy-stream synchronize proves the H2D horizon: slot freed.
    stream = _FakeStream()
    stager, events = _stager(monkeypatch, stream=stream)
    events[0].fail_record = True
    with pytest.raises(RuntimeError, match="record boom"):
        stager.stage(_staging_batch())  # type: ignore[arg-type]
    assert stream.syncs >= 1
    assert stager.release_event_errors == 1
    assert stager.release_event_recoveries == 1
    assert stager.debug_slots() == (False, False)

    # When even the copy-stream synchronize fails the slot stays quarantined.
    failing = _FakeStream(fail_sync=True)
    stager2, events2 = _stager(monkeypatch, stream=failing)
    events2[0].fail_record = True
    with pytest.raises(RuntimeError, match="record boom"):
        stager2.stage(_staging_batch())  # type: ignore[arg-type]
    assert stager2.release_event_errors == 1
    assert stager2.release_sync_errors == 1
    assert stager2.quarantined_slots == [0]
    assert stager2.debug_slots()[0] is True


def test_split_staging_failure_does_not_leak_the_short_slot(
        monkeypatch: pytest.MonkeyPatch) -> None:
    stager, _events = _stager(monkeypatch, fail_release=False)
    original = stager._stage
    calls = {"count": 0}

    def flaky(batch: object, *, prefetched: bool, count: bool = True) -> object:
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("long staging boom")
        return original(batch, prefetched=prefetched, count=count)  # type: ignore[arg-type]

    monkeypatch.setattr(stager, "_stage", flaky)
    with pytest.raises(RuntimeError, match="long staging boom"):
        stager.stage_split(_staging_batch(), _staging_batch())  # type: ignore[arg-type]
    assert stager.debug_slots() == (False, False)


def test_staging_buffers_must_stay_bounded(
        monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in (0, 1, 9, True, "4"):
        with pytest.raises(ValueError, match="buffers_must_be_2_to_8"):
            _AsyncBatchStaging(max_rows=8, device=torch.device("cpu"),
                               buffers=bad)  # type: ignore[arg-type]


# -- runtime split path -----------------------------------------------------


def test_decode_plans_a_narrow_split_and_keeps_the_original_batch(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _split_runtime()
    try:
        batch = _mixed_batch(runtime)
        monkeypatch.setattr(runtime, "_build_batch", lambda frames: batch)
        retained, decoded = runtime._decode_batch(_pending(64)[0])
        assert decoded is batch
        split = retained[0].scene_split
        assert split is not None and split.narrow is True
        assert split.short == 48
        stats = runtime.stats()
        assert stats["scene_split_batches"] == 1
        assert stats["scene_split_short_rows"] == 48
        assert stats["narrow_split_staging"] is True
        assert stats["graph_preset"] == "r18plus_compact"
        short, long = split.narrow_batches(batch)
        assert (short.batch_size, short.scene_len, short.action_len) == (
            48, 31, 16)
        assert (long.batch_size, long.scene_len, long.action_len) == (16, 96, 32)
    finally:
        runtime.close()


@pytest.mark.parametrize("async_staging", [False, True])
def test_narrow_split_decisions_match_the_unsplit_runtime(
        monkeypatch: pytest.MonkeyPatch, async_staging: bool) -> None:
    split_runtime = _split_runtime(async_staging=async_staging)
    plain_runtime = _runtime(buckets=BucketSpec.tight())
    try:
        batch = _mixed_batch(split_runtime)
        monkeypatch.setattr(split_runtime, "_build_batch", lambda frames: batch)
        monkeypatch.setattr(plain_runtime, "_build_batch", lambda frames: batch)
        split_decisions = _deliver(split_runtime, batch, 64)
        plain_decisions = _deliver(plain_runtime, batch, 64)
    finally:
        split_runtime.close()
        plain_runtime.close()
    assert len(split_decisions) == len(plain_decisions) == 64
    for split_row, plain_row in zip(split_decisions, plain_decisions,
                                    strict=True):
        assert split_row.action_index == plain_row.action_index
        assert split_row.behavior_logp == plain_row.behavior_logp
        assert split_row.value_logits == plain_row.value_logits
        assert split_row.hp == plain_row.hp
        assert split_row.receipt_id == plain_row.receipt_id
        assert split_row.snapshot_id == plain_row.snapshot_id


def _narrow_plan(runtime: Rl6InferenceRuntime, batch: object):
    plan, unchanged = SceneSplit.plan(
        batch, runtime.runner.row_tiers_for((31, 16)),
        runtime._compact_plan.keys,
        long_tiers=runtime.runner.row_tiers_for((96, 32)),
        narrow_staging=True)
    assert plan is not None and unchanged is batch
    return plan


def test_direct_selected_staging_matches_the_materialized_narrow_batch() -> None:
    runtime = _split_runtime()
    try:
        batch = _mixed_batch(runtime)
        plan = _narrow_plan(runtime, batch)
        short, long = plan.narrow_batches(batch)
        materialized = _PinnedBatchStaging(
            max_rows=64, device=torch.device("cpu"))
        direct = _PinnedBatchStaging(max_rows=64, device=torch.device("cpu"))
        expected_short = materialized.prepare(short)
        expected_long = materialized.prepare(long)
        (short_index, short_widths), (long_index, long_widths) = (
            plan.select_specs())
        actual_short = direct.prepare_selected(
            batch, index=short_index, widths=short_widths)
        actual_long = direct.prepare_selected(
            batch, index=long_index, widths=long_widths)
        for name in vars(expected_short):
            left = getattr(expected_short, name)
            right = getattr(actual_short, name)
            if left is None:
                assert right is None, name
            else:
                assert left.shape == right.shape, name
                assert left.dtype == right.dtype, name
                assert torch.equal(left, right), name
        for name in vars(expected_long):
            left = getattr(expected_long, name)
            right = getattr(actual_long, name)
            if left is None:
                assert right is None, name
            else:
                assert torch.equal(left, right), name
        # Same pinned/device byte budget, same transfer count, no extra
        # intermediate row-select copies on the direct path.
        assert direct.host_bytes == materialized.host_bytes
        assert direct.batches == materialized.batches == 2
        assert direct.transfers == materialized.transfers
        assert actual_short.batch_size == 48 and actual_long.batch_size == 16
    finally:
        runtime.close()


def test_prefetch_split_uses_direct_selected_staging(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _split_runtime(async_staging=True)
    try:
        batch = _mixed_batch(runtime)
        monkeypatch.setattr(runtime, "_build_batch", lambda frames: batch)
        retained, decoded = runtime._decode_batch(_pending(64)[0])
        assert retained[0].scene_split is not None
        stager = _AsyncBatchStaging(
            max_rows=runtime.max_batch_rows, device=runtime.device,
            vectorized_copies=runtime.vectorized_copies,
            buffers=runtime._async_staging_buffers)
        runtime._async_staging = stager
        entry = _DecodedBatch(retained=retained, batch=decoded,
                              put_started_ns=0, put_ns=10**12)
        runtime._decoded_queue.put(entry)
        runtime._prefetch_next_locked()
        prefetched = runtime._staged_next
        assert prefetched is not None and prefetched[0] is entry
        staged = prefetched[1]
        assert isinstance(staged, rl6_inference._StagedSplit)
        short, long = stager.wait_split(staged)
        assert (short.batch_size, short.scene_len, short.action_len) == (
            48, 31, 16)
        assert (long.batch_size, long.scene_len, long.action_len) == (16, 96, 32)
        assert stager.release(staged) is True
        assert stager.debug_slots() == (False, False, False, False)
        assert stager.report()["async_staging_prefetches"] == 1
        assert stager.report()["async_staging_hits"] == 1
    finally:
        runtime._staged_next = None
        runtime.close()


def test_quarantined_release_surfaces_and_abandons_the_pending_fetch(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime(async_staging=True, async_fetch=True)
    try:
        batch = runtime._synthetic_batch(4, 96, 16)
        retained, futures = _pending(4)
        monkeypatch.setattr(_AsyncBatchStaging, "release",
                            lambda self, staged: False)
        prepared = runtime._forward_compute(retained, batch)
        assert prepared is None
        for future in futures:
            with pytest.raises(rl6_inference.Rl6InferenceError) as error:
                future.result(timeout=5.0)
            assert error.value.code == "staging_release_event"
            assert error.value.fatal is True
        stats = runtime.stats()
        assert stats["refused"]["staging_release_event"] == 4
        # The already-submitted packed D2H must not keep a pinned slot busy.
        assert stats["async_fetch_busy"] == 0
    finally:
        runtime.close()


def test_narrow_split_staging_is_derived_from_split_scenes() -> None:
    default = _split_runtime()
    legacy = _split_runtime(narrow_split_staging=False)
    try:
        assert default.narrow_split_staging is True
        assert default._async_staging_buffers == 4
        assert legacy.narrow_split_staging is False
        assert legacy._async_staging_buffers == 2
    finally:
        default.close()
        legacy.close()


def test_runtime_rejects_incoherent_r18plus_options() -> None:
    with pytest.raises(ValueError, match="narrow_split_staging_requires_split"):
        _runtime(narrow_split_staging=True)
    with pytest.raises(ValueError, match="share_graph_pool"):
        _runtime(share_graph_pool="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="graph_preset"):
        _runtime(graph_preset="nope")
    # A split-scene profile cannot select a preset without the (31, 16) graph.
    with pytest.raises(ValueError, match="short_scene_graph"):
        _split_runtime(graph_preset="production")
    with pytest.raises(ValueError, match="reduce_overhead"):
        _runtime(compile_mode="reduce-overhead")


def test_warmup_report_exposes_shared_pool_and_vram_fields() -> None:
    runtime = _split_runtime()
    plain = _runtime(buckets=BucketSpec.tight(), compact_graphs=True,
                     compile_inference=True, use_cuda_graph=True)
    try:
        report = runtime.warmup_graphs()
        assert report["enabled"] is False  # CPU: no capture
        assert report["share_graph_pool"] is True
        assert report["graph_pool_active"] is False
        assert report["graph_pool_error"] is None
        assert report["graph_preset"] == "r18plus_compact"
        assert report["graph_vram"] == []
        assert report["graph_vram_net_mib"] is None
        assert report["graph_vram_peak_mib"] is None
        assert report["per_shape_batch_buckets"]
        requested = {tuple(shape) for shape in report["requested"]}
        assert requested == {(31, 16), (64, 16), (96, 16), (96, 32)}
        assert plain.warmup_graphs()["graph_preset"] == "production"
    finally:
        runtime.close()
        plain.close()


# -- async fetch telemetry --------------------------------------------------


class _GatedEvent:
    def __init__(self) -> None:
        self.done = threading.Event()

    def record(self, *_args: object, **_kwargs: object) -> None:
        pass

    def query(self) -> bool:
        return self.done.is_set()

    def synchronize(self) -> None:
        assert self.done.wait(10.0), "test did not release the gated event"

    def release(self) -> None:
        self.done.set()


def test_stats_expose_per_width_async_fetch_backpressure(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[_GatedEvent] = []

    def factory(_device: torch.device) -> _GatedEvent:
        event = _GatedEvent()
        events.append(event)
        return event

    monkeypatch.setattr(rl6_inference, "_create_raw_fetch_event", factory)
    runtime = _runtime(async_fetch=True, max_batch_rows=4)
    try:
        batch = runtime._synthetic_batch(2, 96, 16)
        output = runtime._simulated_output(batch)
        first = runtime._fetch_raw(batch, output)
        second = runtime._fetch_raw(batch, output)
        width = str(int(output.scores.shape[-1])
                    + runtime.config.outcome_classes + 1)
        stats = runtime.stats()
        assert stats["async_fetch_active"] is True
        assert stats["async_fetch_waits"] == 0
        assert stats["async_fetch_by_width"][width]["busy"] == 2
        assert stats["async_fetch_by_width"][width]["batches"] == 2
        assert stats["async_fetch_max_wait_ms"] == 0.0

        result: dict[str, object] = {}

        def third() -> None:
            result["handle"] = runtime._fetch_raw(batch, output)

        thread = threading.Thread(target=third, name="r18plus-third-fetch")
        thread.start()
        thread.join(timeout=0.2)
        assert thread.is_alive(), "the third D2H allocated past the bound"
        first.slot.event.release()
        first.wait()
        thread.join(timeout=10.0)
        assert not thread.is_alive()
        stats = runtime.stats()
        assert stats["async_fetch_waits"] >= 1
        assert stats["async_fetch_wait_ms"] > 0.0
        assert stats["async_fetch_by_width"][width]["waits"] >= 1
        assert stats["staging_release_event_errors"] == 0
        assert stats["staging_quarantined_slots"] == []
        second.slot.event.release()
        second.wait()
        handle = result["handle"]
        handle.slot.event.release()  # type: ignore[union-attr]
        handle.wait()  # type: ignore[union-attr]
        assert runtime.stats()["async_fetch_busy"] == 0
    finally:
        runtime.close()


# -- service wiring ---------------------------------------------------------


def test_service_cli_flags_and_schedule_breakdown(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = inference_service.rl6_dhr1_parser()
    default = parser.parse_args(["--socket", str(tmp_path / "d.sock"),
                                 "--shard-dir", str(tmp_path / "shards")])
    assert default.compile_mode == "default"
    assert default.share_graph_pool is True
    assert default.narrow_split_staging is None
    assert default.graph_preset == "auto"
    configured = parser.parse_args([
        "--socket", str(tmp_path / "d.sock"),
        "--shard-dir", str(tmp_path / "shards"),
        "--compile-mode", "max-autotune-no-cudagraphs",
        "--no-share-graph-pool", "--narrow-split-staging",
        "--split-scenes", "--graph-preset", "production"])
    assert configured.share_graph_pool is False
    assert configured.narrow_split_staging is True

    breakdown = inference_service.schedule_breakdown({
        "enabled": True,
        "stages": {
            "reply_ready_to_schedule": [2, 1_000_000],
            "schedule_to_loop": [4, 25_120_000],
            "loop_to_write": [4, 2_000_000],
        },
    })
    assert breakdown["enabled"] is True
    assert breakdown["ready_to_schedule_ms"] == pytest.approx(0.5)
    assert breakdown["schedule_to_callback_ms"] == pytest.approx(6.28)
    assert breakdown["schedule_to_loop_ms"] == pytest.approx(6.28)
    assert breakdown["callback_to_write_ms"] == pytest.approx(0.5)
    assert breakdown["schedule_to_callback_ms_count"] == 4
    disabled = inference_service.schedule_breakdown({"enabled": False})
    assert disabled["enabled"] is False
    assert disabled["schedule_to_callback_ms"] == 0.0

    with pytest.raises(SystemExit, match="narrow-split-staging"):
        bad = parser.parse_args([
            "--socket", str(tmp_path / "d.sock"),
            "--shard-dir", str(tmp_path / "shards"),
            "--narrow-split-staging"])
        inference_service.serve_rl6_dhr1(bad)

    args = parser.parse_args([
        "--socket", str(tmp_path / "d.sock"),
        "--shard-dir", str(tmp_path / "shards"),
        "--compile-inference", "--compact-graphs", "--tight-buckets",
        "--split-scenes", "--narrow-split-staging", "--no-share-graph-pool",
        "--compile-mode", "max-autotune-no-cudagraphs",
        "--graph-preset", "production"])
    recorded: dict[str, object] = {}

    class _FakeRuntime:
        def __init__(self, model: object, **kwargs: object) -> None:
            recorded["model"] = model
            recorded.update(kwargs)
            self.policy_version = int(kwargs.get("policy_version", 0))

        def warmup_graphs(self) -> dict[str, object]:
            return {}

        def close(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(
        "stpd.p1.rl6_inference.Rl6InferenceRuntime", _FakeRuntime)

    def fake_run(coroutine: object) -> dict[str, object]:
        coroutine.close()  # type: ignore[attr-defined]
        return {"fake": True}

    monkeypatch.setattr(inference_service.asyncio, "run", fake_run)
    report = inference_service.serve_rl6_dhr1(args)
    assert recorded["compile_mode"] == "max-autotune-no-cudagraphs"
    assert recorded["share_graph_pool"] is False
    assert recorded["narrow_split_staging"] is True
    assert recorded["graph_preset"] == "production"
    assert report["schedule_breakdown"]["enabled"] is False
    assert math.isfinite(report["schedule_breakdown"]["schedule_to_callback_ms"])
