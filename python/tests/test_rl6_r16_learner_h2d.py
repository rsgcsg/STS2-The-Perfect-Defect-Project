"""R16 learner H2D prefetch: producer-side copies on one side stream.

R15 W8 separated ``update_ms`` 744.6/791.2 (rank0/1 median, 47 stepped updates)
from ``h2d_ms`` 34.2/42.0 ms: the next step's CPU decode was overlapped by the
R16 lookahead, but the 628 MB/rank host-to-device copy was still issued after
the previous update inside ``step_ppo``.  These tests pin the properties that
matter for moving that copy onto the producer thread:

* the runner-local batch mover preserves every dense field and applies the same
  non-blocking rule to batch and target tensors;
* ``step_ppo`` does not recopy a batch that is already on the target device;
* a CPU trainer never creates device batches (the normal path stays identical);
* the CUDA orchestration issues every microbatch on one side stream, records
  one event, and makes the consumer stream wait on it;
* a partial move falls back to the host batches instead of training on a
  partially copied step;
* the live metrics expose ``h2d_prefetched`` and the prefetch error.

They are CPU/Gloo only: the stream/event fakes prove ordering, not A100 PCIe
overlap.  That hardware claim remains unmeasured here.
"""
from __future__ import annotations

import contextlib
import json
import os
from dataclasses import MISSING, fields, replace
from pathlib import Path

import torch
from test_rl6_live_trainer import (
    _episode_row,
    _frozen_vocabulary,
    _write_episode_page,
)

from stpd.p1.rl6_model import Rl6GpuBatch
from stpd.rl.rl6_runner import (
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6PpoTargets,
    Rl6PreparedIngest,
    Rl6TrainConfig,
    Rl6TrainingBatch,
    _HostToDevicePrefetch,
    _move_gpu_batch,
    _prepare_ingest_task,
    _training_batch_on_device,
    write_fixture_run,
)


def _trainer(*, prefetch_workers: int = 2,
             prefetch_h2d: bool = True) -> Rl6LiveTrainer:
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=7, grad_accum_steps=1, ppo_epochs=1,
        prefetch_workers=prefetch_workers, prefetch_h2d=prefetch_h2d,
        async_publish=False)
    return Rl6LiveTrainer(config)


def _dataset(tmp_path: Path):
    fixture = write_fixture_run(tmp_path / "fixture", rows=4, page_size=4,
                                trajectory_rows=2)
    return fixture.dataset()


def _write_pages(root: Path, vocabulary, *, pages: int,
                 rows_per_page: int) -> None:
    root.mkdir()
    for index in range(pages):
        path = _write_episode_page(root, f"p{index}", [
            _episode_row(trajectory=f"p{index}-t{row}", step=0,
                         terminal=True, reward=1.0)
            for row in range(rows_per_page)
        ], vocabulary=vocabulary)
        stamp = (index + 1) * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))


def _fake_prefetch(move):
    stream = _FakeStream()
    current = _FakeCurrentStream()
    prefetch = _HostToDevicePrefetch(
        torch.device("cuda"), enabled=True, move=move,
        stream_factory=lambda: stream, event_factory=_FakeEvent,
        stream_context=lambda value: value,
        current_stream=lambda _device: current,
        device_context=contextlib.nullcontext)
    return prefetch, stream, current


class _FakeStream:
    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0
        self.synchronized = 0

    def synchronize(self) -> None:
        self.synchronized += 1

    def __enter__(self) -> _FakeStream:
        self.entered += 1
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.exited += 1


class _FakeEvent:
    def __init__(self) -> None:
        self.recorded_on: object | None = None

    def record(self, stream: object) -> None:
        self.recorded_on = stream


class _FakeCurrentStream:
    def __init__(self) -> None:
        self.waited: list[object] = []

    def wait_event(self, event: object) -> None:
        self.waited.append(event)


class _FakeTensor:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple[torch.device, bool]] = []

    def to(self, target, *, non_blocking: bool = False) -> _FakeTensor:
        self.calls.append((torch.device(target), non_blocking))
        return self


def _fake_dataclass(cls, *, optional_none: bool = True):
    values = {}
    for field in fields(cls):
        has_default = field.default is not MISSING or \
            field.default_factory is not MISSING
        values[field.name] = None if optional_none and has_default \
            else _FakeTensor(field.name)
    return cls(**values)


def test_training_batch_to_marks_every_cuda_copy_non_blocking():
    prepared = Rl6TrainingBatch(
        batch=_fake_dataclass(Rl6GpuBatch),
        targets=_fake_dataclass(Rl6PpoTargets),
        rows=1)
    moved = prepared.to("cuda")
    assert moved is not prepared
    tensor_fields = [
        *(getattr(moved.batch, field.name) for field in fields(Rl6GpuBatch)),
        *(getattr(moved.targets, field.name) for field in fields(Rl6PpoTargets)),
    ]
    moved_tensors = [value for value in tensor_fields
                     if isinstance(value, _FakeTensor)]
    assert moved_tensors
    for tensor in moved_tensors:
        assert tensor.calls == [(torch.device("cuda"), True)], tensor.name


def test_move_gpu_batch_preserves_every_dense_field_and_none(tmp_path):
    dataset = _dataset(tmp_path)
    try:
        batch = dataset.batch([0, 1], pin_memory=False)
        moved = _move_gpu_batch(batch.batch, torch.device("cpu"),
                                non_blocking=False)
        assert moved is not batch.batch
        assert tuple(moved.__dict__) == tuple(batch.batch.__dict__)
        for name in batch.batch.__dict__:
            source = getattr(batch.batch, name)
            target = getattr(moved, name)
            if source is None:
                assert target is None
                continue
            assert target is not None
            assert target.device == source.device
            assert target.dtype == source.dtype
            assert target.shape == source.shape
            assert torch.equal(target, source)
    finally:
        dataset.close()


def test_training_batch_to_preserves_targets_and_metadata(tmp_path):
    dataset = _dataset(tmp_path)
    try:
        batch = dataset.batch([0, 1], pin_memory=False)
        moved = batch.to("cpu")
        assert moved is not batch
        assert moved.rows == batch.rows
        assert moved.decode_ms == batch.decode_ms
        assert moved.page_ids == batch.page_ids
        assert moved.pin_memory == batch.pin_memory
        for field in fields(Rl6PpoTargets):
            source = getattr(batch.targets, field.name)
            target = getattr(moved.targets, field.name)
            if source is None:
                assert target is None
                continue
            assert target is not None
            assert target.dtype == source.dtype
            assert target.shape == source.shape
            assert torch.equal(target, source)
    finally:
        dataset.close()


def test_training_batch_on_device_requires_every_tensor(tmp_path):
    dataset = _dataset(tmp_path)
    try:
        batch = dataset.batch([0, 1], pin_memory=False)
        assert _training_batch_on_device(batch, torch.device("cpu"))
        assert not _training_batch_on_device(batch, torch.device("meta"))
        partial = replace(
            batch, targets=replace(
                batch.targets,
                old_logp=torch.empty(2, dtype=torch.float32,
                                     device="meta")))
        assert not _training_batch_on_device(partial, torch.device("cpu"))
    finally:
        dataset.close()


def test_step_ppo_skips_the_copy_for_device_batches(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path)
    try:
        batch = dataset.batch([0, 1], pin_memory=False)
        trainer = _trainer()

        def fail_copy(self: Rl6TrainingBatch, device):
            raise AssertionError("step_ppo recopied an on-device batch")

        monkeypatch.setattr(Rl6TrainingBatch, "to", fail_copy)
        telemetry = trainer.step_ppo([batch])
        assert telemetry["stepped"] is True
        assert telemetry["h2d_prefetched"] is True
        assert telemetry["h2d_ms"] < 50.0
    finally:
        dataset.close()


def test_cpu_lookahead_never_creates_device_batches(tmp_path):
    dataset = _dataset(tmp_path)
    try:
        trainer = _trainer()
        assert trainer._h2d_prefetch is None
        prepared = Rl6PreparedIngest(dataset=dataset,
                                     new_indices=list(range(len(dataset))))
        trainer._decode_live_step(
            prepared, step=0, epoch=0, seed=7, fresh_only=True, no_wrap=True)
        assert prepared.plan is not None
        assert prepared.batches
        assert all(item.batch.entity_kind.device.type == "cpu"
                   for item in prepared.batches)
        assert prepared.device_batches is None
        assert prepared.device_event is None
        assert prepared.h2d_issue_ms == 0.0
        assert prepared.h2d_prefetch_rows == 0
        assert prepared.h2d_prefetch_error is None
    finally:
        dataset.close()


def test_cuda_prefetch_uses_one_side_stream_and_event():
    stream = _FakeStream()
    current = _FakeCurrentStream()
    moved: list[object] = []

    def move(batch: Rl6TrainingBatch, device: torch.device) -> Rl6TrainingBatch:
        moved.append((batch, device))
        return batch

    prefetch = _HostToDevicePrefetch(
        torch.device("cuda"), enabled=True, move=move,
        stream_factory=lambda: stream, event_factory=_FakeEvent,
        stream_context=lambda value: value,
        current_stream=lambda _device: current,
        device_context=contextlib.nullcontext)
    batches = [
        Rl6TrainingBatch(batch=object(), targets=object(), rows=2),  # type: ignore[arg-type]
        Rl6TrainingBatch(batch=object(), targets=object(), rows=3),  # type: ignore[arg-type]
    ]
    side = prefetch.begin()
    assert side is stream
    assert prefetch.move_one(batches[0], side) is batches[0]
    assert prefetch.move_one(batches[1], side) is batches[1]
    event = prefetch.finish(side)
    assert isinstance(event, _FakeEvent)
    assert event.recorded_on is stream
    prefetch.wait(event)
    assert current.waited == [event]
    assert stream.entered == 2 and stream.exited == 2
    assert prefetch.last_error is None
    assert prefetch.last_rows == 5
    assert prefetch.last_issue_ms >= 0.0
    assert [batch for batch, _device in moved] == batches
    assert all(device == torch.device("cuda") for _batch, device in moved)


def test_partial_move_falls_back_to_host_batches(tmp_path):
    dataset = _dataset(tmp_path)
    prefetcher = None
    try:
        trainer = _trainer()
        stream = _FakeStream()

        def fail_move(_batch, _device):
            raise RuntimeError("synthetic copy failure")

        trainer._h2d_prefetch = _HostToDevicePrefetch(
            torch.device("cuda"), enabled=True, move=fail_move,
            stream_factory=lambda: stream, event_factory=_FakeEvent,
            stream_context=lambda value: value,
            current_stream=lambda _device: _FakeCurrentStream(),
            device_context=contextlib.nullcontext)
        prefetcher = trainer._prefetcher(dataset)
        prepared = Rl6PreparedIngest()
        jobs = prefetcher.submit_many([[0, 1], [2, 3]])
        host = trainer._collect_live_batches(jobs, prepared)
        assert len(host) == 2
        assert all(batch.batch.entity_kind.device.type == "cpu"
                   for batch in host)
        assert prepared.device_batches is None
        assert prepared.device_event is None
        assert prepared.h2d_prefetch_error is not None
        assert "synthetic copy failure" in prepared.h2d_prefetch_error
        assert trainer._h2d_prefetch.enabled is False
    finally:
        if prefetcher is not None:
            prefetcher.close()
        dataset.close()


def test_successful_collect_records_device_batches_and_rows(tmp_path):
    dataset = _dataset(tmp_path)
    prefetcher = None
    try:
        trainer = _trainer()
        stream = _FakeStream()
        current = _FakeCurrentStream()

        def identity(batch, _device):
            return batch

        trainer._h2d_prefetch = _HostToDevicePrefetch(
            torch.device("cuda"), enabled=True, move=identity,
            stream_factory=lambda: stream, event_factory=_FakeEvent,
            stream_context=lambda value: value,
            current_stream=lambda _device: current,
        device_context=contextlib.nullcontext)
        prefetcher = trainer._prefetcher(dataset)
        prepared = Rl6PreparedIngest()
        jobs = prefetcher.submit_many([[0, 1], [2, 3]])
        host = trainer._collect_live_batches(jobs, prepared)
        assert len(host) == 2
        assert prepared.device_batches is not None
        assert len(prepared.device_batches) == 2
        assert isinstance(prepared.device_event, _FakeEvent)
        assert prepared.h2d_prefetch_rows == 4
        assert prepared.h2d_prefetch_error is None
        assert stream.entered == 2
        assert current.waited == []
        trainer._h2d_prefetch.wait(prepared.device_event)
        assert current.waited == [prepared.device_event]
    finally:
        if prefetcher is not None:
            prefetcher.close()
        dataset.close()


def test_decode_failure_clears_prefetched_device_state(tmp_path):
    fixture = write_fixture_run(tmp_path / "failure", rows=2, page_size=2,
                                trajectory_rows=2)
    source = Rl6LiveShardSource(fixture.root, vocabulary=fixture.vocabulary,
                                require_committed=True)
    paths = source.select_next_paths()
    fake_batch = Rl6TrainingBatch(batch=object(), targets=object(),  # type: ignore[arg-type]
                                  rows=1)

    def fail(prepared: Rl6PreparedIngest) -> None:
        prepared.device_batches = [fake_batch]
        prepared.device_event = object()
        raise RuntimeError("synthetic decode failure")

    prepared = _prepare_ingest_task(source, paths, decode=fail)
    try:
        assert prepared.error is not None
        assert prepared.plan is None
        assert prepared.batches is None
        assert prepared.device_batches is None
        assert prepared.device_event is None
        assert source.pages_consumed == 0
    finally:
        if prepared.dataset is not None:
            prepared.dataset.close()


def test_live_step_metrics_expose_h2d_prefetch_fields(tmp_path):
    fixture = write_fixture_run(tmp_path / "live", rows=4, page_size=4,
                                trajectory_rows=2)
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    trainer = _trainer()
    summary = trainer.run_live(
        shard_root=fixture.root, vocabulary=fixture.vocabulary, steps=1,
        poll_seconds=0.01, seed=7, fresh_only=True, no_wrap=True,
        step_metrics_dir=str(metrics_dir))
    assert summary["steps"] == 1
    assert summary["prefetch_h2d"] is False
    lines = [json.loads(line) for line in (
        metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["h2d_prefetched"] is False
    assert lines[0]["h2d_prefetch_issue_ms"] == 0.0
    assert lines[0]["h2d_prefetch_rows"] == 0
    assert lines[0]["h2d_prefetch_error"] is None


def test_live_consumes_producer_prefetched_batches(tmp_path):
    """The main loop must hand the side-stream batches to ``step_ppo``."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "prefetch-shards"
    _write_pages(root, vocabulary, pages=3, rows_per_page=2)
    metrics_dir = tmp_path / "prefetch-metrics"
    metrics_dir.mkdir()
    trainer = _trainer()
    prefetch, stream, current = _fake_prefetch(
        lambda batch, _device: batch)
    trainer._h2d_prefetch = prefetch
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=3,
        poll_seconds=0.01, seed=7, fresh_only=True, no_wrap=True,
        step_metrics_dir=str(metrics_dir))
    assert summary["steps"] == 3
    assert summary["rows"] == 6
    assert summary["prefetch_h2d"] is True
    lines = [json.loads(line) for line in (
        metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    assert [line["prefetched_step"] for line in lines] == [False, True, True]
    assert [line["h2d_prefetched"] for line in lines] == [False, True, True]
    assert lines[0]["h2d_prefetch_rows"] == 0
    assert all(line["h2d_prefetch_rows"] == 2 for line in lines[1:])
    assert all(line["h2d_prefetch_error"] is None for line in lines)
    assert stream.entered >= 2
    assert stream.synchronized == 1
    assert len(current.waited) == 2


def test_live_falls_back_when_side_stream_copy_fails(tmp_path):
    """A failed copy cancels only the prefetch, never the PPO step."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "fallback-shards"
    _write_pages(root, vocabulary, pages=3, rows_per_page=2)
    metrics_dir = tmp_path / "fallback-metrics"
    metrics_dir.mkdir()
    trainer = _trainer()

    def fail_copy(_batch, _device):
        raise RuntimeError("synthetic side-stream failure")

    prefetch, _stream, _current = _fake_prefetch(fail_copy)
    trainer._h2d_prefetch = prefetch
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=3,
        poll_seconds=0.01, seed=7, fresh_only=True, no_wrap=True,
        step_metrics_dir=str(metrics_dir))
    assert summary["steps"] == 3
    assert summary["rows"] == 6
    lines = [json.loads(line) for line in (
        metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    assert [line["prefetched_step"] for line in lines] == [False, True, True]
    assert all(line["h2d_prefetched"] is False for line in lines)
    assert all(line["h2d_prefetch_rows"] == 0 for line in lines)
    assert lines[1]["h2d_prefetch_error"] is not None
    assert "synthetic side-stream failure" in lines[1]["h2d_prefetch_error"]
