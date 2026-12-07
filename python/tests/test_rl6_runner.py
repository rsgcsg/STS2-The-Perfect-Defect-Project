"""Sprint 4C: runner hot path, background prefetch and DDP-synchronized live shards.

The heavy test is a real two-rank ``gloo`` DDP ``run_live``: rank 0 alone scans
the shard directory, broadcasts the finalized page list, every rank ingests the
same pages and takes its strided slice, and a page that lands mid-run is learned
exactly once without deadlocking.  The summary must report both the per-rank and
the all-reduced global row counts.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback
from pathlib import Path

import pytest
import torch
from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.rl.rl6_runner import (
    Rl6BatchPrefetcher,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6ShardDataset,
    Rl6TrainConfig,
    build_parser,
)
from test_rl6_live_trainer import (
    _config,
    _episode_row,
    _frozen_vocabulary,
    _write_episode_page,
    write_fixture_run,
)


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-runner")
    return write_fixture_run(root, rows=32, page_size=32, trajectory_rows=4)


@pytest.fixture()
def dataset(fixture_run):
    dataset = fixture_run.dataset()
    try:
        yield dataset
    finally:
        dataset.close()


def test_raw_frame_fast_path_matches_the_decoded_row_path(dataset):
    indices = [0, 3, 5, 7]
    fast = dataset.batch(indices)
    chosen = [dataset.rows[index] for index in indices]
    slow = wire_rows_to_gpu_batch(
        [dataset.decoded_row(row.page_index, row.page_row) for row in chosen],
        dataset.bucket_spec, config=dataset.model_config,
        vocabulary=dataset.vocabulary, verify_digests=True, validate=False)
    for name, value in fast.batch.__dict__.items():
        reference = getattr(slow, name)
        if value is None:
            assert reference is None, name
        else:
            assert torch.equal(value, reference), name
    assert fast.rows == len(indices)
    assert fast.decode_ms >= 0.0
    # CPU builds cannot pin; the flag is a CUDA H2D contract and must not fail.
    assert dataset.batch([0], pin_memory=True).pinned is False


def test_prefetcher_preserves_order_and_surfaces_worker_errors(dataset):
    groups = [[index] for index in (0, 2, 4, 6)]
    direct = [dataset.batch(group) for group in groups]
    with Rl6BatchPrefetcher(dataset, workers=2, maxsize=4) as prefetcher:
        jobs = prefetcher.submit_many(groups)
        fetched = prefetcher.collect(jobs)
        assert prefetcher.submitted == 4
    for expected, actual in zip(direct, fetched, strict=True):
        for name, value in expected.batch.__dict__.items():
            reference = getattr(actual.batch, name)
            if value is None:
                assert reference is None, name
            else:
                assert torch.equal(value, reference), name

    with Rl6BatchPrefetcher(dataset, workers=1, maxsize=1) as prefetcher:
        bad = prefetcher.submit([10 ** 6])
        with pytest.raises(IndexError):
            bad.result(timeout=10.0)


def test_vectorized_foreach_ema_matches_the_scalar_formula(fixture_run):
    trainer = Rl6LiveTrainer(_config(fixture_run, target_kl=0.0),
                             vocabulary=fixture_run.vocabulary)
    decay = float(trainer.train_config.ema_decay)
    with torch.no_grad():
        for parameter in trainer.module.parameters():
            parameter.add_(0.25)
    before = {name: value.detach().clone()
              for name, value in trainer.ema.named_parameters()}
    trainer._update_ema()
    with torch.no_grad():
        for name, parameter in trainer.module.named_parameters():
            expected = before[name].mul(decay).add(parameter.detach(),
                                                   alpha=1.0 - decay)
            assert torch.allclose(trainer.ema.get_parameter(name), expected,
                                  rtol=0.0, atol=1e-7), name


def test_run_grad_accumulation_is_one_optimizer_step_per_group(fixture_run, dataset):
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(dataset_rows=8192, microbatch_rows=2,
                             target_kl=0.0, learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=3, grad_accum_steps=2, prefetch_workers=2)
    trainer = Rl6LiveTrainer(config, vocabulary=fixture_run.vocabulary)
    summary = trainer.run(dataset=dataset, steps=2, seed=3)
    assert summary["steps"] == 2
    assert summary["rows"] == 8  # 2 steps x 2 microbatches x 2 rows
    assert summary["grad_accum_steps"] == 2
    assert summary["prefetch_workers"] == 2
    assert trainer.optimizer_step == 2
    assert trainer.total_rows == 8
    assert summary["last"]["grad_accum_steps"] == 2
    assert summary["last"]["rows_per_optimizer_step"] == 4
    # Single process: no DDP all-reduce was performed for this run.
    assert summary["last"]["no_sync_microbatches"] == 0


def test_cli_parser_exposes_the_production_flags(tmp_path):
    args = build_parser().parse_args([
        "--mode", "ppo", "--shard-root", str(tmp_path), "--live",
        "--grad-accum-steps", "4", "--compile", "--prefetch-workers", "2",
        "--freeze-text-encoder", "--pin-memory"])
    assert args.live is True
    assert args.grad_accum_steps == 4
    assert args.compile_model is True
    assert args.prefetch_workers == 2
    assert args.freeze_text_encoder is True
    assert args.pin_memory is True
    defaults = build_parser().parse_args(["--mode", "ppo"])
    assert defaults.live is False
    assert defaults.grad_accum_steps == 1
    assert defaults.prefetch_workers == 2
    assert defaults.compile_model is False


# ---------------------------------------------------------------------------
# real two-rank gloo run_live with a page arriving mid-run


def _live_ddp_worker(rank: int, shard_root: str, init_file: str,
                     vocabulary_path: str, marker: str, messages) -> None:
    import torch.distributed as dist
    from stpd.p1.v3.vocab import Vocabulary

    torch.set_num_threads(1)

    def progress(_telemetry) -> None:
        if rank == 0 and not Path(marker).exists():
            Path(marker).write_text("first-step", encoding="utf-8")

    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocabulary_path).read_bytes())
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                                 learning_rate=1e-3, head_lr=1e-3),
            device="cpu", seed=7, world_size=2, rank=rank, backend="gloo",
            grad_accum_steps=1, prefetch_workers=2, async_publish=False)
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        summary = trainer.run_live(
            shard_root=shard_root, vocabulary=vocabulary, steps=2,
            wall_seconds=60.0, poll_seconds=0.01, seed=7, progress=progress)
        messages.put({"rank": rank, "error": None, "summary": summary})
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_run_live_broadcasts_dynamic_shards_and_counts_globally(tmp_path):
    vocabulary = _frozen_vocabulary()
    shard_root = tmp_path / "live-shards"
    shard_root.mkdir()
    _write_episode_page(shard_root, "a", [
        _episode_row(trajectory="alpha", step=0, terminal=True, reward=1.0),
    ], vocabulary=vocabulary)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((Path(__file__).resolve().parents[2]
                            / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
                            ).read_bytes())
    failures: list[str] = []
    marker = tmp_path / "first-step"

    def grow() -> None:
        try:
            deadline = time.monotonic() + 120.0
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not marker.exists():
                failures.append("rank 0 never completed a first step")
                return
            _write_episode_page(shard_root, "b", [
                _episode_row(trajectory="beta", step=0, terminal=True, reward=1.0),
            ], vocabulary=vocabulary)
        except Exception:  # pragma: no cover - thread failure is reported below
            failures.append(traceback.format_exc())

    writer = threading.Thread(target=grow)
    writer.start()
    init_file = tmp_path / "ddp-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    try:
        processes = torch.multiprocessing.start_processes(
            _live_ddp_worker,
            args=(str(shard_root), str(init_file), str(vocab_path), str(marker),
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
            pytest.fail("two-rank gloo run_live hung instead of synchronizing")
        for process in processes:
            process.join(10.0)
        results = []
        for _ in range(2):
            try:
                results.append(messages.get(timeout=30.0))
            except queue.Empty:  # pragma: no cover - a crashed rank is a failure
                pytest.fail("a DDP rank exited without reporting its summary")
    finally:
        writer.join(30.0)
    assert not writer.is_alive()
    assert failures == []
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    summaries = [result["summary"] for result in results]
    assert sorted(result["rank"] for result in results) == [0, 1]
    for summary in summaries:
        assert summary["steps"] == 2
        assert summary["rows"] == 4  # 2 steps x 2 padded rows per rank
        assert summary["global_rows"] == 8
        assert summary["successful_optimizer_td_rows"] == 8
        assert summary["live_shards"]["ddp_rank_zero_broadcast"] is True
        assert summary["live_shards"]["pages_consumed"] == 2
    assert summaries[0]["global_rows"] == summaries[1]["global_rows"] == 8
    assert summaries[0]["policy_version"] == summaries[1]["policy_version"] == 2



# ---------------------------------------------------------------------------
# two-rank gloo DDP accumulation: one reducer all-reduce on the last microbatch


def _ddp_accum_worker(rank: int, fixture_root: str, init_file: str,
                      vocabulary_path: str, messages) -> None:
    import torch.distributed as dist
    from stpd.p1.v3.vocab import Vocabulary

    torch.set_num_threads(1)
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocabulary_path).read_bytes())
        dataset = Rl6ShardDataset.from_directory(fixture_root, vocabulary=vocabulary)
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                                 learning_rate=1e-3, head_lr=1e-3),
            device="cpu", seed=9, world_size=2, rank=rank, backend="gloo",
            grad_accum_steps=2, freeze_text_encoder=True, async_publish=False)
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        indices = dataset.rank_indices(rank, 2)
        telemetry = None
        for base in (0, 4):
            batches = [dataset.batch(indices[offset:offset + 2])
                       for offset in (base, base + 2)]
            telemetry = trainer.step_ppo(batches)
        flat = torch.cat([parameter.detach().reshape(-1).double()
                          for parameter in trainer.module.parameters()])
        weights = Path(init_file).with_name(f"accum-rank{rank}.pt")
        torch.save(flat, weights)
        messages.put({
            "rank": rank, "error": None, "weights": str(weights),
            "stepped": telemetry["stepped"],
            "grad_accum_steps": telemetry["grad_accum_steps"],
            "no_sync_microbatches": telemetry["no_sync_microbatches"],
            "allreduce_per_optimizer_step": telemetry[
                "allreduce_per_optimizer_step"],
            "frozen_text_encoder": all(
                not parameter.requires_grad
                for parameter in trainer.module.text_layers.parameters()),
            "static_graph": bool(getattr(trainer.ddp, "static_graph", False)),
            "static_graph_primes": int(trainer.static_graph_primes),
            "optimizer_step": trainer.optimizer_step,
            "total_rows": trainer.total_rows,
        })
        dataset.close()
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_accumulation_uses_one_allreduce_and_syncs_weights(
        fixture_run, tmp_path):
    import shutil

    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    for path in fixture_run.pages:
        shutil.copy(path, shard_root / path.name)
    for sidecar in fixture_run.sidecars:
        shutil.copy(sidecar, shard_root / sidecar.name)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((Path(__file__).resolve().parents[2]
                            / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
                            ).read_bytes())
    init_file = tmp_path / "accum-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _ddp_accum_worker,
        args=(str(shard_root), str(init_file), str(vocab_path), messages),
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
        pytest.fail("two-rank gloo accumulation hung instead of synchronizing")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=30.0))
        except queue.Empty:  # pragma: no cover
            pytest.fail("a DDP rank exited without reporting its accumulation")
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    for result in results:
        assert result["stepped"] is True
        assert result["optimizer_step"] == 2
        assert result["total_rows"] == 8
        assert result["grad_accum_steps"] == 2
        assert result["no_sync_microbatches"] == 1
        assert result["allreduce_per_optimizer_step"] == 1
        assert result["frozen_text_encoder"] is True
    first, second = sorted(results, key=lambda item: item["rank"])
    for result in results:
        assert result["static_graph"] is True
        # DDP's static-graph first-iteration sink must be primed before the
        # accumulated step, otherwise its one-shot all-reduce lands on the first
        # ``no_sync`` microbatch and the final weights differ across ranks.
        assert result["static_graph_primes"] == 1
    assert torch.allclose(torch.load(first["weights"], weights_only=True),
                          torch.load(second["weights"], weights_only=True),
                          rtol=1e-6, atol=1e-7)


def test_run_live_multi_epoch_no_wrap_and_min_new_rows(tmp_path):
    import json

    from stpd.rl.rl6_runner import Rl6LiveShardSource

    vocabulary = _frozen_vocabulary()
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    _write_episode_page(shard_root, "p0", [
        _episode_row(trajectory="e0", step=0, terminal=True, reward=1.0),
        _episode_row(trajectory="e1", step=0, terminal=True, reward=1.0),
        _episode_row(trajectory="e2", step=0, terminal=True, reward=1.0),
    ], vocabulary=vocabulary)
    # With min_new_rows=6, the 3-row page must stay unconsumed in O(1).
    source = Rl6LiveShardSource(
        shard_root, vocabulary=vocabulary, require_committed=True, min_new_rows=6)
    ds_early, idx_early = source.refresh()
    assert ds_early is None and idx_early == []
    assert source.pages_consumed == 0

    _write_episode_page(shard_root, "p1", [
        _episode_row(trajectory="e3", step=0, terminal=True, reward=1.0),
        _episode_row(trajectory="e4", step=0, terminal=True, reward=1.0),
        _episode_row(trajectory="e5", step=0, terminal=True, reward=1.0),
    ], vocabulary=vocabulary)
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=8, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=11, grad_accum_steps=1, ppo_epochs=4,
        prefetch_workers=0, async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    summary = trainer.run_live(
        shard_root=shard_root, vocabulary=vocabulary, steps=4,
        poll_seconds=0.01, seed=11, step_metrics_dir=str(metrics_dir),
        min_new_rows=6, no_wrap=True)
    assert summary["steps"] == 4
    # 4 epochs x 6 real rows = 24 rows, ZERO wrapped padding despite microbatch=8.
    assert summary["rows"] == 24
    lines = [json.loads(line) for line in
             (metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    assert len(lines) == 4
    assert all(line["wrapped_rows"] == 0 for line in lines)
    assert [line["epoch"] for line in lines] == [1, 2, 3, 4]
