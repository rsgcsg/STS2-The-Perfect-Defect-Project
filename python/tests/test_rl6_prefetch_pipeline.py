"""Producer/consumer overlap for the live RL6 learner.

The R15 evidence separated ``update_ms=809`` from ``prefetch_wait_ms=508``:
the old loop submitted every microbatch of a one-round page chunk and then
immediately collected it, so CPU decode could not overlap the GPU update.  These
tests pin the two properties that matter:

* the lookahead producer decodes the next step while the current ``step_ppo``
  is still running (single-rank overlap), and
* a real two-rank Gloo run adopts those prepared batches, keeps both ranks on
  the same row/page schema, and finishes without a deadlock.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from pathlib import Path

import pytest
import torch
from test_rl6_live_trainer import (
    _episode_row,
    _frozen_vocabulary,
    _write_episode_page,
    write_fixture_run,
)

from stpd.rl.rl6_checkpoint import Rl6WeightPublisher
from stpd.rl.rl6_runner import (
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6PreparedIngest,
    Rl6ShardDataset,
    Rl6TrainConfig,
    _prepare_ingest_task,
)


def _write_pages(root: Path, vocabulary, *, pages: int, rows_per_page: int) -> None:
    """Write final pages in a stable mtime order (oldest page first)."""
    for index in range(pages):
        path = _write_episode_page(root, f"p{index}", [
            _episode_row(trajectory=f"p{index}-t{row}", step=0,
                         terminal=True, reward=1.0)
            for row in range(rows_per_page)
        ], vocabulary=vocabulary)
        stamp = (index + 1) * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))


def _trainer(*, rank: int = 0, world_size: int = 1,
             prefetch_workers: int = 2) -> Rl6LiveTrainer:
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=7, world_size=world_size, rank=rank,
        grad_accum_steps=1, ppo_epochs=1,
        prefetch_workers=prefetch_workers, async_publish=False)
    return Rl6LiveTrainer(config, vocabulary=_frozen_vocabulary())


def _step_lines(metrics_dir: Path, rank: int) -> list[dict]:
    path = metrics_dir / f"rl6-steps-rank{rank}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_static_full_round_plan_prefetches_only_round_zero(tmp_path):
    """The compiled production shape keeps full static rounds and one chunk."""
    fixture = write_fixture_run(tmp_path / "static-plan", rows=8, page_size=8,
                                trajectory_rows=4)
    dataset = fixture.dataset()
    trainer = _trainer()
    trainer.compiled = True  # plan-only: no CUDA graph is captured on CPU
    prepared = Rl6PreparedIngest(dataset=dataset, new_indices=list(range(7)))
    try:
        trainer._decode_live_step(
            prepared, step=0, epoch=0, seed=7, fresh_only=True, no_wrap=True)
        assert prepared.plan is not None
        # Seven rows, two per optimizer round: the compiled path keeps three
        # full static rounds and accounts for one dropped tail row.  The
        # balanced non-compiled path would instead take four rounds.
        assert prepared.plan.rounds == 3
        assert prepared.plan.dropped_tail_rows == 1
        # Only the first optimizer round is decoded ahead; later rounds still
        # go through the bounded in-step prefetcher.
        assert len(prepared.batches) == 1
        assert prepared.batches[0].rows == 2
        assert len(prepared.plan.groups_at(0)[0]) == 2
        assert len(prepared.plan.groups_at(2)[0]) == 2
    finally:
        prepared.batches = None
        prepared.plan = None
        dataset.close()


def test_decode_failure_does_not_consume_the_page(tmp_path):
    """A producer failure is carried to adoption, never a silent fallback."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "decode-failure"
    root.mkdir()
    _write_pages(root, vocabulary, pages=1, rows_per_page=2)
    source = Rl6LiveShardSource(root, vocabulary=vocabulary,
                                require_committed=True)
    paths = source.select_next_paths()
    assert len(paths) == 1

    def fail(_prepared):
        raise RuntimeError("synthetic decode failure")

    prepared = _prepare_ingest_task(source, paths, decode=fail)
    try:
        assert isinstance(prepared.error, RuntimeError)
        assert prepared.dataset is not None
        assert prepared.plan is None
        assert prepared.batches is None
        with pytest.raises(RuntimeError, match="synthetic decode failure"):
            source.adopt_prepared(prepared)
        assert source.pages_consumed == 0
    finally:
        if prepared.dataset is not None:
            prepared.dataset.close()


def test_multi_epoch_lookahead_plan_matches_the_consuming_step(tmp_path):
    """A plan built for step n+1 must not be applied after a two-epoch chunk."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "multi-epoch-shards"
    root.mkdir()
    _write_pages(root, vocabulary, pages=2, rows_per_page=2)
    metrics_dir = tmp_path / "multi-epoch-metrics"
    metrics_dir.mkdir()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=7, grad_accum_steps=1, ppo_epochs=2,
        prefetch_workers=2, async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    source = Rl6LiveShardSource(root, vocabulary=vocabulary,
                                require_committed=True)
    source.max_batch_rows = 2
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=3,
        poll_seconds=0.01, seed=7, source=source, no_wrap=True,
        step_metrics_dir=str(metrics_dir))
    assert summary["steps"] == 3
    assert summary["rows"] == 6
    assert summary["live_shards"]["lookahead_ingests"] == 1
    lines = _step_lines(metrics_dir, 0)
    assert len(lines) == 3
    for line in lines:
        # plan_step/plan_epoch are 0-based; metrics step/epoch are 1-based.
        assert line["plan_step"] == line["step"] - 1
        assert line["plan_epoch"] == line["epoch"] - 1
    # The second chunk is a single one-round epoch; its lookahead was started
    # on the last epoch of the previous chunk, so it is consumed at step 3.
    assert lines[2]["prefetched_step"] is True


def test_normal_stop_saves_checkpoint_before_joining_pending_decode(tmp_path, monkeypatch):
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "shards"
    root.mkdir()
    _write_pages(root, vocabulary, pages=2, rows_per_page=2)
    trainer = _trainer()
    trainer.publisher = Rl6WeightPublisher(tmp_path / "published")
    stop_event = threading.Event()
    decode_started = threading.Event()
    decode_release = threading.Event()
    checkpoint_done = threading.Event()
    errors = []
    original_decode = trainer._decode_live_step
    original_checkpoint = trainer._ensure_final_full_checkpoint

    def wait_on_decode(*args, **kwargs):
        decode_started.set()
        assert decode_release.wait(15.0)
        original_decode(*args, **kwargs)

    def save():
        result = original_checkpoint()
        checkpoint_done.set()
        return result

    def stop_after_step(_update):
        assert decode_started.wait(10.0)
        stop_event.set()

    def train():
        try:
            trainer.run_live(
                shard_root=root, vocabulary=vocabulary, steps=3,
                poll_seconds=.01, seed=7, fresh_only=True, no_wrap=True,
                progress=stop_after_step, stop_event=stop_event)
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(trainer, "_decode_live_step", wait_on_decode)
    monkeypatch.setattr(trainer, "_ensure_final_full_checkpoint", save)
    training = threading.Thread(target=train, daemon=True)
    training.start()
    try:
        assert checkpoint_done.wait(10.0), errors
        checkpoint = trainer.publisher.load_latest_full()
        assert checkpoint is not None and checkpoint.optimizer_step == 1
        assert not decode_release.is_set()
    finally:
        decode_release.set()
        training.join(timeout=10.0)
    assert not training.is_alive() and not errors


def test_lookahead_decodes_next_step_during_current_update(tmp_path, monkeypatch):
    """A real live run must start next-step decode before ``step_ppo`` returns."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "overlap-shards"
    root.mkdir()
    _write_pages(root, vocabulary, pages=3, rows_per_page=2)
    metrics_dir = tmp_path / "overlap-metrics"
    metrics_dir.mkdir()
    trainer = _trainer()
    source = Rl6LiveShardSource(root, vocabulary=vocabulary,
                                require_committed=True)

    decode_started = threading.Event()
    allow_decode = threading.Event()
    block_once = [True]
    decode_windows: list[tuple[float, float]] = []
    update_windows: list[tuple[float, float]] = []
    original_batch = Rl6ShardDataset.batch

    def wrapped_batch(self, indices, **kwargs):
        live = source.dataset
        is_lookahead = live is not None and self is not live
        if is_lookahead and block_once[0]:
            block_once[0] = False
            decode_started.set()
            assert allow_decode.wait(20.0), "main loop never reached step_ppo"
        started = time.monotonic()
        try:
            return original_batch(self, indices, **kwargs)
        finally:
            if is_lookahead:
                decode_windows.append((started, time.monotonic()))

    monkeypatch.setattr(Rl6ShardDataset, "batch", wrapped_batch)
    original_step = trainer.step_ppo
    first_step = [True]

    def wrapped_step(batches, **kwargs):
        started = time.monotonic()
        if first_step[0]:
            first_step[0] = False
            allow_decode.set()
            assert decode_started.wait(20.0), "lookahead decode never started"
        try:
            return original_step(batches, **kwargs)
        finally:
            update_windows.append((started, time.monotonic()))

    monkeypatch.setattr(trainer, "step_ppo", wrapped_step)
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=3,
        poll_seconds=0.01, seed=7, source=source, fresh_only=True,
        no_wrap=True, step_metrics_dir=str(metrics_dir))

    assert summary["steps"] == 3
    assert summary["rows"] == 6
    assert summary["live_shards"]["lookahead_ingests"] == 2
    assert summary["live_shards"]["lookahead_rows"] == 4
    lines = _step_lines(metrics_dir, 0)
    assert [line["prefetched_step"] for line in lines] == [False, True, True]
    assert all(line["wrapped_rows"] == 0 for line in lines)
    # Prefetched steps never enter the collect path at all.
    assert all(line["prefetch_wait_ms"] == 0.0 for line in lines[1:])
    # The producer's decode was pending while the first update was in flight.
    assert decode_windows and update_windows
    assert any(
        decode_start < update_end and update_start < decode_end
        for decode_start, decode_end in decode_windows
        for update_start, update_end in update_windows), (
            decode_windows, update_windows)


def test_two_rank_gloo_run_live_adopts_prefetched_steps_and_shuts_down(
        tmp_path):
    """Real two-rank Gloo producer+consumer: same pages/rows, no deadlock."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "ddp-prefetch-shards"
    root.mkdir()
    _write_pages(root, vocabulary, pages=3, rows_per_page=4)
    metrics_dir = tmp_path / "ddp-prefetch-metrics"
    metrics_dir.mkdir()
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((Path(__file__).resolve().parents[2]
                            / "components/direct-host/fixtures/"
                              "p1v3_vocab_sts2_v01110.json").read_bytes())
    init_file = tmp_path / "ddp-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _prefetch_ddp_worker,
        args=(str(root), str(init_file), str(vocab_path), str(metrics_dir),
              messages),
        nprocs=2, start_method="spawn", join=False).processes
    deadline = time.monotonic() + 300.0
    while any(process.is_alive() for process in processes) \
            and time.monotonic() < deadline:
        time.sleep(0.2)
    alive = [process for process in processes if process.is_alive()]
    if alive:
        for process in alive:
            process.terminate()
        for process in processes:
            process.join(10.0)
        pytest.fail("two-rank prefetch run_live hung instead of synchronizing")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=30.0))
        except Exception:  # pragma: no cover - a crashed rank is a failure
            pytest.fail("a DDP rank exited without reporting its summary")
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    summaries = [result["summary"] for result in results]
    assert sorted(result["rank"] for result in results) == [0, 1]
    for summary in summaries:
        assert summary["steps"] == 3
        assert summary["rows"] == 6
        assert summary["global_rows"] == 12
        assert summary["successful_optimizer_td_rows"] == 12
        assert summary["live_shards"]["lookahead_ingests"] == 2
        assert summary["live_shards"]["lookahead_rows"] == 8
        assert summary["live_shards"]["ddp_rank_zero_broadcast"] is True
        assert summary["live_shards"]["pages_consumed"] == 3
    assert summaries[0]["global_rows"] == summaries[1]["global_rows"] == 12
    assert summaries[0]["policy_version"] == summaries[1]["policy_version"] == 3
    for rank in (0, 1):
        lines = _step_lines(metrics_dir, rank)
        assert len(lines) == 3
        assert [line["prefetched_step"] for line in lines] == [False, True, True]
        assert all(line["wrapped_rows"] == 0 for line in lines)
        assert all(line["prefetch_wait_ms"] == 0.0 for line in lines[1:])


def test_two_rank_gloo_producer_failure_hits_the_agreement_barrier(tmp_path):
    """A rank-local decode failure must fail both ranks, not hang a peer."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "ddp-failure-shards"
    root.mkdir()
    _write_pages(root, vocabulary, pages=2, rows_per_page=4)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((Path(__file__).resolve().parents[2]
                            / "components/direct-host/fixtures/"
                              "p1v3_vocab_sts2_v01110.json").read_bytes())
    init_file = tmp_path / "ddp-failure-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _prefetch_ddp_failure_worker,
        args=(str(root), str(init_file), str(vocab_path), messages),
        nprocs=2, start_method="spawn", join=False).processes
    deadline = time.monotonic() + 300.0
    while any(process.is_alive() for process in processes) \
            and time.monotonic() < deadline:
        time.sleep(0.2)
    alive = [process for process in processes if process.is_alive()]
    if alive:
        for process in alive:
            process.terminate()
        for process in processes:
            process.join(10.0)
        pytest.fail("two-rank producer failure hung instead of failing both ranks")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=30.0))
        except Exception:  # pragma: no cover - a crashed rank is a failure
            pytest.fail("a DDP rank exited without reporting its error")
    assert sorted(result["rank"] for result in results) == [0, 1]
    assert all(result["error"] is not None for result in results), results
    # Both ranks must surface the same barrier failure, with rank 1's synthetic
    # producer error carried through the agreement payload.
    by_rank = {result["rank"]: result["error"] for result in results}
    assert "rl6_live_shard_view_mismatch" in by_rank[0]
    assert "rl6_live_shard_view_mismatch" in by_rank[1]
    assert "synthetic rank-1 producer failure" in by_rank[1]


def _prefetch_ddp_failure_worker(rank: int, shard_root: str, init_file: str,
                                 vocabulary_path: str, messages) -> None:
    import torch.distributed as dist

    from stpd.p1.v3.vocab import Vocabulary

    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocabulary_path).read_bytes())
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                                 learning_rate=1e-3, head_lr=1e-3),
            device="cpu", seed=7, world_size=2, rank=rank, backend="gloo",
            grad_accum_steps=1, ppo_epochs=1, prefetch_workers=2,
            async_publish=False)
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        if rank == 1:
            def fail_decode(*_args, **_kwargs):
                raise RuntimeError("synthetic rank-1 producer failure")
            trainer._decode_live_step = fail_decode  # type: ignore[method-assign]
        try:
            trainer.run_live(
                shard_root=shard_root, vocabulary=vocabulary, steps=2,
                wall_seconds=120.0, poll_seconds=0.01, seed=7,
                fresh_only=True, no_wrap=True)
        except Exception:
            messages.put({"rank": rank, "error": traceback.format_exc(),
                          "summary": None})
            return
        messages.put({"rank": rank, "error": None, "summary": None})
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc(),
                      "summary": None})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _prefetch_ddp_worker(rank: int, shard_root: str, init_file: str,
                         vocabulary_path: str, metrics_dir: str,
                         messages) -> None:
    import torch.distributed as dist

    from stpd.p1.v3.vocab import Vocabulary

    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocabulary_path).read_bytes())
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                                 learning_rate=1e-3, head_lr=1e-3),
            device="cpu", seed=7, world_size=2, rank=rank, backend="gloo",
            grad_accum_steps=1, ppo_epochs=1, prefetch_workers=2,
            async_publish=False)
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        summary = trainer.run_live(
            shard_root=shard_root, vocabulary=vocabulary, steps=3,
            wall_seconds=120.0, poll_seconds=0.01, seed=7,
            step_metrics_dir=metrics_dir, fresh_only=True, no_wrap=True)
        messages.put({"rank": rank, "error": None, "summary": summary})
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
