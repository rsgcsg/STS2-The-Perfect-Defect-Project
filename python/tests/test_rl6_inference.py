"""Focused live-inference regressions for multi-worker trajectory isolation.

The broad DHR1 runtime suite lives in ``test_rl6_live_inference.py``; this file
pins the Sprint A contract changes: connection-scoped trajectory ids, fail-closed
cross-connection receipts, the raw-frame bridge fast path with per-row error
attribution, and the new throughput defaults.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest
import torch
from test_p1_v3_contract import (
    combat_observation,
    event_observation,
    map_observation,
    select_observation,
    shop_observation,
)

from stpd.p1 import rl6_inference
from stpd.p1.rl6_inference import Rl6InferenceError, Rl6InferenceRuntime
from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.transport import CommitAckPayload, DirectReceiptStatus
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_runner import Rl6ShardDataset

ROOT = Path(__file__).resolve().parents[2]
VOCAB_FILE = ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"


@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_FILE.read_bytes())


@pytest.fixture(scope="module")
def frame(vocabulary: Vocabulary) -> bytes:
    return encode_observation(combat_observation(), vocabulary=vocabulary).wire


def _runtime(vocabulary: Vocabulary, **options: object) -> Rl6InferenceRuntime:
    values: dict[str, object] = {
        "device": "cpu",
        "vocabulary": vocabulary,
        "require_commit_ack": True,
        "max_batch_rows": 4,
        "max_wait_ms": 1.0,
    }
    values.update(options)
    return Rl6InferenceRuntime("MFast-192", **values)  # type: ignore[arg-type]


def _commit(decision: object, **overrides: object) -> CommitAckPayload:
    values: dict[str, object] = {
        "receipt_id": decision.receipt_id,  # type: ignore[attr-defined]
        "commit_status": DirectReceiptStatus.Delivered,
        "terminal": True,
        "outcome_class": 0,
        "ascension": 0,
        "combat": False,
        "reward": 1.0,
        "hp_target": 1.0,
        "episode_id": 1,
        "step_index": 0,
    }
    values.update(overrides)
    return CommitAckPayload(**values)  # type: ignore[arg-type]


def test_connection_scoped_trajectory_ids_keep_unit_test_fallbacks(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary)
    try:
        first = runtime.process(frame, snapshot_id=1, control_token=42,
                                connection_id=1)
        second = runtime.process(frame, snapshot_id=2, control_token=42,
                                 connection_id=2)
        outcome = runtime.acknowledge_commit(
            _commit(first, terminal=False, episode_id=1, step_index=0),
            connection_id=1, control_token=42)
        assert outcome["episode_id"] == "c00000001-ep0000000000000001"
        outcome = runtime.acknowledge_commit(
            _commit(second, terminal=False, episode_id=1, step_index=0),
            connection_id=2, control_token=42)
        assert outcome["episode_id"] == "c00000002-ep0000000000000001"

        # Direct unit-test callers with both ids zero keep the old spelling.
        direct = runtime.process(frame, snapshot_id=3, control_token=0)
        outcome = runtime.acknowledge_commit(
            _commit(direct, episode_id=0xABC, step_index=0))
        assert outcome["episode_id"] == "episode-0000000000000abc"

        # No connection, but a real control lease: token-scoped.
        leased = runtime.process(frame, snapshot_id=4, control_token=42)
        outcome = runtime.acknowledge_commit(
            _commit(leased, episode_id=0xABC, step_index=0), control_token=42)
        assert outcome["episode_id"] == "t000000000000002a-ep0000000000000abc"
    finally:
        runtime.close()


def test_cross_connection_ack_is_refused_without_consuming_the_row(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary)
    try:
        decision = runtime.process(frame, snapshot_id=1, control_token=5,
                                   connection_id=1)
        with pytest.raises(Rl6InferenceError,
                           match="commit_ack_connection_mismatch"):
            runtime.acknowledge_commit(_commit(decision), connection_id=2)
        assert runtime.stats()["commits_failed"] == 1
        # The legitimate owner can still finalize the same receipt.
        result = runtime.acknowledge_commit(_commit(decision), connection_id=1)
        assert result["committed"] is True
        assert runtime.stats()["commits_acked"] == 1
    finally:
        runtime.close()


def test_raw_batch_fast_path_refuses_only_the_bad_row(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, require_commit_ack=False,
                       max_batch_rows=8, max_wait_ms=50.0)
    try:
        corrupted = bytearray(frame)
        corrupted[-1] ^= 0xFF  # keep the header valid; break the row digest
        bad = runtime.submit(bytes(corrupted), snapshot_id=1, control_token=1,
                             episode_id="bad", step_index=0)
        good = runtime.submit(frame, snapshot_id=2, control_token=2,
                              episode_id="good", step_index=0)
        with pytest.raises(Rl6InferenceError) as refused:
            bad.result(timeout=30.0)
        assert refused.value.code not in ("batch_failed", "bridge_failed", "")
        decision = good.result(timeout=30.0)
        assert decision.action_index >= 0
        stats = runtime.stats()
        assert stats["rows_forwarded"] == 1
        assert stats["rows_refused"] >= 1
    finally:
        runtime.close()


def test_sprint_a_defaults_are_high_throughput_and_overrideable(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    assert rl6_inference.DEFAULT_EPISODE_CHUNK_STEPS == 64
    assert rl6_inference.DEFAULT_MAX_EPISODE_BUFFERS == 8192
    runtime = _runtime(vocabulary, shard_dir=tmp_path / "shards", start=False,
                       episode_chunk_steps=7, shard_fsync=True)
    try:
        assert runtime.episode_chunk_steps == 7
        assert runtime.shard_fsync is True
        assert rl6_inference.DEFAULT_EPISODE_CHUNK_STEPS == 64
    finally:
        runtime.close()
    with pytest.raises(ValueError, match="shard_fsync"):
        _runtime(vocabulary, start=False, shard_fsync=1)


def _varied_state_dict() -> dict[str, torch.Tensor]:
    model = Rl6MFast(Rl6ModelConfig.mfast_192())
    state = {name: value.detach().cpu().clone()
             for name, value in model.state_dict().items()}
    generator = torch.Generator().manual_seed(11)
    weight = state["outcome_hp.outcome.mlp.4.weight"]
    bias = state["outcome_hp.outcome.mlp.4.bias"]
    weight.copy_(torch.randn(weight.shape, generator=generator) * 0.1)
    bias.copy_(torch.randn(bias.shape, generator=generator) * 0.1)
    return state


def test_policy_change_continues_under_a_readable_segment(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    observations = (combat_observation(), shop_observation(),
                    event_observation(), select_observation(), map_observation())
    rows = [encode_observation(value, vocabulary=vocabulary).wire
            for value in observations]
    runtime = _runtime(
        vocabulary, shard_dir=tmp_path / "shards", start=True,
        episode_chunk_steps=8, max_batch_rows=8,
        state_dict=_varied_state_dict())
    try:
        for step in range(10):
            if step == 5:
                runtime.policy_version = 1  # close segment at the version change
            frame = rows[step % len(rows)]
            decision = runtime.process(frame, snapshot_id=step + 1,
                                       control_token=0, connection_id=1,
                                       episode_id="worker", step_index=step)
            ack = CommitAckPayload(
                receipt_id=decision.receipt_id,
                commit_status=DirectReceiptStatus.Delivered,
                terminal=step == 9, outcome_class=0, ascension=0,
                combat=False, reward=1.0 if step == 9 else 0.0,
                hp_target=1.0, episode_id=1, step_index=step)
            runtime.acknowledge_commit(
                ack, next_snapshot_id=step + 2, control_token=0,
                connection_id=1)
        stats = runtime.flush()
        # Step 5 (policy_version=1) is the contiguous real successor of step 4,
        # so it anchors the old-version segment cleanly with zero tail loss.
        assert stats["unanchored_tail_rows_dropped"] == 0
        assert stats["rows"] == 10
        dataset = Rl6ShardDataset.from_directory(
            tmp_path / "shards", vocabulary=vocabulary, require_committed=True)
        try:
            # All 10 steps (0-4 at v0 and 5-9 at v1) survive as two clean,
            # readable contiguous segments with zero dropped rows.
            assert [row.step for row in dataset.rows] == list(range(10))
            assert len({row.trajectory_id for row in dataset.rows}) == 2
        finally:
            dataset.close()
    finally:
        runtime.close()


def test_dense_batch_fast_path_preserves_scene_family_combat_flag(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    runtime = _runtime(vocabulary, require_commit_ack=False,
                       shard_dir=tmp_path / "shards")
    try:
        combat = encode_observation(combat_observation(),
                                    vocabulary=vocabulary).wire
        noncombat = encode_observation(map_observation(),
                                       vocabulary=vocabulary).wire
        first = runtime.process(combat, snapshot_id=1, control_token=1,
                                episode_id="combat", step_index=0)
        second = runtime.process(noncombat, snapshot_id=2, control_token=2,
                                 episode_id="map", step_index=0)
        assert first.sidecar_path is not None
        assert second.sidecar_path is not None
        assert json.loads(Path(first.sidecar_path).read_text())[
            "rows"][0]["combat"] is True
        assert json.loads(Path(second.sidecar_path).read_text())[
            "rows"][0]["combat"] is False
    finally:
        runtime.close()


def _state(runtime: Rl6InferenceRuntime) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone()
            for name, value in runtime.model.state_dict().items()}


def _bump(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    key = next(name for name in state if name.endswith("qkv.weight"))
    state[key] = state[key] + 0.01
    return state


def test_in_place_reload_keeps_model_runner_and_zero_new_graphs(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, max_batch_rows=8)
    try:
        baseline = runtime.process(frame, snapshot_id=1, control_token=1,
                                   connection_id=1)
        model_id = id(runtime.model)
        runner_id = id(runtime.runner)
        captures = runtime.runner.captures
        for version in range(1, 6):
            report = runtime.reload_weights(_bump(_state(runtime)), version)
            assert report["in_place"] is True
            assert report["graph_captures_delta"] == 0
            assert id(runtime.model) == model_id
            assert id(runtime.runner) == runner_id
            assert runtime.runner.captures == captures
            assert runtime.policy_version == version
        after = runtime.process(frame, snapshot_id=2, control_token=1,
                                connection_id=1)
        assert after.behavior_logp != baseline.behavior_logp
        stats = runtime.stats()
        assert stats["reloads"] == 5
        assert stats["reload_graph_captures"] == 0
    finally:
        runtime.close()


def test_reload_bad_weights_is_fail_closed_and_does_not_mutate(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, max_batch_rows=8)
    try:
        runtime.process(frame, snapshot_id=1, control_token=1, connection_id=1)
        before = _state(runtime)
        version = runtime.policy_version
        missing = _state(runtime)
        missing.pop(next(iter(missing)))
        with pytest.raises(Rl6InferenceError, match="reload_state_dict_keys"):
            runtime.reload_weights(missing, version + 1)
        nan = _state(runtime)
        key = next(name for name in nan if name.endswith("qkv.weight"))
        nan[key].view(-1)[0] = float("nan")
        with pytest.raises(Rl6InferenceError,
                           match="reload_state_dict_non_finite"):
            runtime.reload_weights(nan, version + 1)
        assert runtime.policy_version == version
        for name, value in before.items():
            assert torch.equal(runtime.model.state_dict()[name], value)
    finally:
        runtime.close()


def test_reload_parity_failure_rolls_back_exactly(
        vocabulary: Vocabulary, frame: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime(vocabulary, max_batch_rows=8)
    try:
        runtime.process(frame, snapshot_id=1, control_token=1, connection_id=1)
        before = _state(runtime)
        version = runtime.policy_version

        def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
            raise Rl6InferenceError("reload_parity", "synthetic", fatal=True)

        monkeypatch.setattr(runtime, "_bucket_parity", fail)
        with pytest.raises(Rl6InferenceError, match="reload_parity"):
            runtime.reload_weights(_bump(_state(runtime)), version + 1)
        assert runtime.policy_version == version
        assert id(runtime.model) is not None
        for name, value in before.items():
            assert torch.equal(runtime.model.state_dict()[name], value)
    finally:
        runtime.close()


def test_pinned_staging_reuses_allocations_and_copies_every_field(
        vocabulary: Vocabulary, frame: bytes,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from stpd.p1.rl6_inference import _PinnedBatchStaging

    runtime = _runtime(vocabulary, max_batch_rows=8, start=False)
    try:
        batch = runtime._build_batch([frame] * 8)
        original_empty = torch.empty

        def unpinned_empty(*args: object, **kwargs: object) -> torch.Tensor:
            kwargs.pop("pin_memory", None)
            return original_empty(*args, **kwargs)

        def forbidden_pin(*_args: object, **_kwargs: object) -> torch.Tensor:
            raise AssertionError("hot path called Tensor.pin_memory")

        monkeypatch.setattr(torch, "empty", unpinned_empty)
        monkeypatch.setattr(torch.Tensor, "pin_memory", forbidden_pin)
        staging = _PinnedBatchStaging(max_rows=8, device=torch.device("cpu"))
        allocations = None
        for _ in range(10):
            prepared = staging.prepare(batch)
            if allocations is None:
                allocations = staging.allocations
            assert staging.allocations == allocations
            for name in batch.__dict__:
                source = getattr(batch, name)
                target = getattr(prepared, name)
                if source is None:
                    assert target is None
                else:
                    assert torch.equal(target, source), name
        assert staging.batches == 10
        # Dense fields are coalesced by dtype: at most one H2D launch per dtype
        # (plus one per text field) instead of one launch per field.
        dtypes = {value.dtype for name, value in batch.__dict__.items()
                  if value is not None and name not in staging._TEXT_FIELDS}
        text_fields = sum(1 for name in staging._TEXT_FIELDS
                          if getattr(batch, name) is not None)
        assert staging.transfers <= 10 * (len(dtypes) + text_fields)
        # A smaller later batch must use its own prefix, not the capacity shape.
        small = runtime._build_batch([frame] * 3)
        prepared = staging.prepare(small)
        for name, source in small.__dict__.items():
            target = getattr(prepared, name)
            if source is None:
                assert target is None
            else:
                assert torch.equal(target, source), name
    finally:
        runtime.close()


def test_default_batch_aggregation_is_r11_inline(
        vocabulary: Vocabulary) -> None:
    runtime = _runtime(vocabulary, max_batch_rows=4, max_wait_ms=1.0)
    try:
        assert runtime.batch_aggregation == "inline"
        assert runtime._collect_thread is None
        assert runtime._thread is not None
        assert runtime.stats()["batch_aggregation"] == "inline"
    finally:
        runtime.close()


def test_backlog_collector_keeps_the_whole_batch_while_gpu_is_busy(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, start=False, require_commit_ack=False,
                       max_batch_rows=32, max_wait_ms=5.0,
                       batch_aggregation="backlog",
                       aggregation_target_rows=32,
                       aggregation_max_wait_ms=200.0)
    thread: threading.Thread | None = None
    try:
        runtime._gpu_ready.clear()  # downstream is busy, not merely empty
        for snapshot in range(12):
            runtime.submit(frame, snapshot_id=snapshot, control_token=1)
        thread = threading.Thread(target=runtime._collect_loop, daemon=True)
        thread.start()
        time.sleep(0.02)  # well past the 5 ms soft deadline
        assert runtime._collect_queue.empty()
        runtime._gpu_ready.set()  # GPU-ready is the release edge
        items = runtime._collect_queue.get(timeout=2.0)
        assert items is not None
        assert [item.snapshot_id for item in items] == list(range(12))
        runtime._stopping.set()
        assert runtime._collect_queue.get(timeout=2.0) is None
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        stats = runtime.stats()
        assert stats["aggregation_extended_batches"] == 1
        assert stats["collect_batches"] == 1
    finally:
        runtime._stopping.set()
        if thread is not None:
            thread.join(timeout=2.0)
        runtime.close()


def test_backlog_collector_drains_without_a_fragment_on_stop(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, start=False, require_commit_ack=False,
                       max_batch_rows=32, max_wait_ms=5.0,
                       batch_aggregation="backlog",
                       aggregation_target_rows=32,
                       aggregation_max_wait_ms=200.0)
    thread: threading.Thread | None = None
    try:
        runtime._gpu_ready.clear()
        for snapshot in range(9):
            runtime.submit(frame, snapshot_id=snapshot, control_token=1)
        thread = threading.Thread(target=runtime._collect_loop, daemon=True)
        thread.start()
        time.sleep(0.01)
        runtime._stopping.set()
        items = runtime._collect_queue.get(timeout=2.0)
        assert items is not None
        assert [item.snapshot_id for item in items] == list(range(9))
        assert runtime._collect_queue.get(timeout=2.0) is None
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert runtime._queue.empty()
    finally:
        runtime._stopping.set()
        if thread is not None:
            thread.join(timeout=2.0)
        runtime.close()


@pytest.mark.parametrize("rows", [140, 100])
def test_overlap_keeps_r12_cap_while_backlog_target_applies_iff_pending(
        vocabulary: Vocabulary, frame: bytes, rows: int) -> None:
    """Overlap caps at max_batch_rows; backlog's 128 target applies only when
    that many rows are actually pending."""

    def collect_first(mode: str) -> list[int]:
        runtime = _runtime(
            vocabulary, start=False, require_commit_ack=False,
            max_batch_rows=200, max_wait_ms=50.0,
            batch_aggregation=mode, aggregation_target_rows=128,
            aggregation_max_wait_ms=200.0)
        thread: threading.Thread | None = None
        try:
            for snapshot in range(rows):
                runtime.submit(frame, snapshot_id=snapshot, control_token=1)
            thread = threading.Thread(target=runtime._collect_loop, daemon=True)
            thread.start()
            items = runtime._collect_queue.get(timeout=2.0)
            assert items is not None
            first = [item.snapshot_id for item in items]
            runtime._stopping.set()
            seen = list(first)
            while True:
                rest = runtime._collect_queue.get(timeout=2.0)
                if rest is None:
                    break
                seen.extend(item.snapshot_id for item in rest)
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert seen == list(range(rows))
            return first
        finally:
            runtime._stopping.set()
            if thread is not None:
                thread.join(timeout=2.0)
            runtime.close()

    overlap_first = collect_first("overlap")
    backlog_first = collect_first("backlog")
    assert len(overlap_first) == rows
    assert len(backlog_first) == min(rows, 128)


def test_two_services_on_one_shard_dir_namespace_episode_ids(
        tmp_path: Path, vocabulary: Vocabulary, frame: bytes) -> None:
    """P0-3: inf0/inf1 both starting at connection=1/episode=1 never collide.

    This is the real learner read: ``Rl6ShardDataset._derive`` groups every
    sidecar row by ``trajectory_id`` and raises on a duplicate step or a
    non-contiguous run.
    """
    shard = tmp_path / "shards"
    episode_logs = [tmp_path / f"episodes-{worker}.jsonl" for worker in range(2)]
    runtimes = [
        _runtime(vocabulary, shard_dir=shard, page_prefix=f"inf{worker}",
                 max_batch_rows=4, max_wait_ms=1.0,
                 episode_log=episode_logs[worker])
        for worker in range(2)
    ]
    try:
        for step in range(3):
            terminal = step == 2
            for worker, runtime in enumerate(runtimes):
                decision = runtime.process(
                    frame, snapshot_id=step + 1, control_token=1,
                    connection_id=1, step_index=step)
                outcome = runtime.acknowledge_commit(
                    CommitAckPayload(
                        receipt_id=decision.receipt_id,
                        commit_status=DirectReceiptStatus.Delivered,
                        terminal=terminal, outcome_class=0, ascension=0,
                        combat=False, reward=1.0 if terminal else 0.0,
                        hp_target=1.0, episode_id=1, step_index=step),
                    connection_id=1, control_token=1)
                assert outcome["episode_id"].startswith(f"inf{worker}-")
        for runtime in runtimes:
            runtime.flush()
    finally:
        for runtime in runtimes:
            runtime.close()
    for worker, episode_log in enumerate(episode_logs):
        records = [json.loads(line) for line in episode_log.read_text().splitlines()]
        assert [record["episode_id"] for record in records] == [
            f"inf{worker}-c00000001-ep0000000000000001"]
    dataset = Rl6ShardDataset.from_directory(
        shard, vocabulary=vocabulary, require_committed=True)
    try:
        trajectory_ids = {row.trajectory_id for row in dataset.rows}
        assert trajectory_ids == {
            "inf0-c00000001-ep0000000000000001",
            "inf1-c00000001-ep0000000000000001",
        }
        assert len(dataset.rows) == 6
        for trajectory_id in trajectory_ids:
            steps = [row.step for row in dataset.rows
                     if row.trajectory_id == trajectory_id]
            assert steps == [0, 1, 2]
    finally:
        dataset.close()


def test_runtime_close_refuses_residual_queue_on_a_closed_loop(
        vocabulary: Vocabulary, frame: bytes) -> None:
    """P1-5: a drained queue after ``asyncio.run`` must not throw in close()."""
    loop = asyncio.new_event_loop()
    loop.close()
    runtime = _runtime(vocabulary, start=False)
    delivered: list[object] = []
    try:
        runtime._protocol_loop = loop
        runtime._protocol_deliver = delivered.append
        runtime.submit(frame, snapshot_id=1, control_token=1,
                       connection_id=1, responder=object())
        stats = runtime.close()
        assert stats["rows_refused"] >= 1
        assert delivered == []
    finally:
        runtime.close()

    class _RacingLoop:
        def is_closed(self) -> bool:
            return False

        def call_soon_threadsafe(self, *_args: object) -> None:
            raise RuntimeError("event loop is closed")

    runtime = _runtime(vocabulary, start=False)
    try:
        runtime._protocol_loop = _RacingLoop()
        runtime._protocol_deliver = delivered.append
        runtime.submit(frame, snapshot_id=2, control_token=2,
                       connection_id=1, responder=object())
        stats = runtime.close()
        assert stats["rows_refused"] >= 1
    finally:
        runtime.close()


def test_sampling_seed_decorrelates_draws_without_changing_initial_weights(
        vocabulary: Vocabulary) -> None:
    first = _runtime(vocabulary, seed=5, sampling_seed=5000, start=False)
    second = _runtime(vocabulary, seed=5, sampling_seed=5001, start=False)
    try:
        for name, value in first.model.state_dict().items():
            assert torch.equal(value, second.model.state_dict()[name])
        assert first._uniform(1, 0) != second._uniform(1, 0)
        # Omitting the new flag keeps the historical sampling sequence.
        legacy = _runtime(vocabulary, seed=5, start=False)
        try:
            assert legacy.sampling_seed == legacy.seed == 5
            assert legacy._uniform(1, 0) != first._uniform(1, 0)
        finally:
            legacy.close()
    finally:
        first.close()
        second.close()


def _pending_row(frame: bytes, *, responder: object | None = None,
                 future: object | None = None) -> rl6_inference._PendingRow:
    return rl6_inference._PendingRow(
        frame=frame, snapshot_id=1, control_token=1, episode_id="episode",
        step_index=0, terminal=False, reward=0.0, outcome_class=None,
        future=future, responder=responder)


def test_stats_expose_cuda_graph_eager_fallback_reasons(
        vocabulary: Vocabulary, frame: bytes) -> None:
    from concurrent.futures import Future

    runtime = _runtime(vocabulary, require_commit_ack=False, start=False)
    try:
        expected = {
            "value_config", "disabled_or_cpu", "grad_or_training",
            "text_ids", "ungraphable_shape", "capture_failed",
        }
        initial = runtime.stats()["cuda_graph_eager_fallback_reasons"]
        assert set(initial) == expected
        assert all(value == 0 for value in initial.values())

        future: Future[object] = Future()
        runtime._run_batch([_pending_row(frame, future=future)])
        assert future.result().action_index >= 0
        stats = runtime.stats()
        reasons = stats["cuda_graph_eager_fallback_reasons"]
        assert set(reasons) == expected
        assert reasons["disabled_or_cpu"] == 1
        assert sum(reasons.values()) == runtime.runner.eager_fallbacks == 1
        # The report owns a copy; mutating it cannot corrupt the live counters.
        reasons["disabled_or_cpu"] = 99
        assert runtime.runner.eager_fallback_reasons["disabled_or_cpu"] == 1
    finally:
        runtime.close()


def test_finalize_batch_delivery_is_safe_when_the_loop_closes(
        vocabulary: Vocabulary, frame: bytes) -> None:
    """A shutdown race must not turn a finished batch into batch_failed rows."""
    closed = asyncio.new_event_loop()
    closed.close()
    runtime = _runtime(vocabulary, start=False)
    delivered: list[object] = []
    try:
        runtime._protocol_loop = closed
        runtime._protocol_deliver = delivered.extend
        prepared = runtime._forward_compute(
            [_pending_row(frame, responder=object())], runtime._build_batch([frame]))
        assert prepared is not None
        runtime._finalize_batch(*prepared)  # old code raised RuntimeError here
        assert delivered == []
        assert "batch_failed" not in runtime.stats()["refused"]

        class _RacingLoop:
            def is_closed(self) -> bool:
                return False

            def call_soon_threadsafe(self, *_args: object) -> None:
                raise RuntimeError("event loop is closed")

        runtime._protocol_loop = _RacingLoop()
        prepared = runtime._forward_compute(
            [_pending_row(frame, responder=object())], runtime._build_batch([frame]))
        assert prepared is not None
        runtime._finalize_batch(*prepared)
        assert "batch_failed" not in runtime.stats()["refused"]

        class _OpenLoop:
            def __init__(self) -> None:
                self.calls: list[tuple[object, object]] = []

            def is_closed(self) -> bool:
                return False

            def call_soon_threadsafe(self, callback: object, payload: object) -> None:
                self.calls.append((callback, payload))
                callback(payload)  # type: ignore[operator]

        open_loop = _OpenLoop()
        runtime._protocol_loop = open_loop
        prepared = runtime._forward_compute(
            [_pending_row(frame, responder=object())], runtime._build_batch([frame]))
        assert prepared is not None
        runtime._finalize_batch(*prepared)
        assert len(open_loop.calls) == 1
        assert len(delivered) == 1
        assert "batch_failed" not in runtime.stats()["refused"]
        assert runtime.stats()["refused"] == {}
    finally:
        runtime.close()


def test_collector_dispatches_rows_without_running_the_decoder(
        vocabulary: Vocabulary, frame: bytes) -> None:
    """Collection is decoupled from decode; the decoder consumes a row list."""
    runtime = _runtime(vocabulary, start=False, require_commit_ack=False,
                       max_batch_rows=4, max_wait_ms=10.0)
    thread: threading.Thread | None = None
    try:
        for snapshot in range(3):
            runtime.submit(frame, snapshot_id=snapshot, control_token=1)
        thread = threading.Thread(target=runtime._collect_loop, daemon=True)
        thread.start()
        items = runtime._collect_queue.get(timeout=2.0)
        assert items is not None and len(items) == 3
        runtime._stopping.set()
        assert runtime._collect_queue.get(timeout=2.0) is None
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        # The collection stage is timed separately from decode/finalize.
        stats = runtime.stats()
        assert stats["collect_batches"] == 1
        assert stats["collect_ms"] >= 0.0
    finally:
        runtime._stopping.set()
        if thread is not None:
            thread.join(timeout=2.0)
        runtime.close()


def test_forward_compute_defers_cpu_scoring_to_finalize(
        vocabulary: Vocabulary, frame: bytes) -> None:
    runtime = _runtime(vocabulary, start=False)
    calls: list[int] = []
    original = runtime._score_batch_cpu

    def spy(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(1)
        return original(*args, **kwargs)

    runtime._score_batch_cpu = spy  # type: ignore[method-assign]
    try:
        prepared = runtime._forward_compute(
            [_pending_row(frame, responder=object())], runtime._build_batch([frame]))
        assert prepared is not None
        assert calls == []  # scoring never runs while the model lock is held
        runtime._finalize_batch(*prepared)
        assert calls == [1]
    finally:
        runtime.close()
