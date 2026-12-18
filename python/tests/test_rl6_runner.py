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
from types import SimpleNamespace

import pytest
import torch
from test_rl6_live_trainer import (
    _config,
    _episode_row,
    _frozen_vocabulary,
    _write_episode_page,
    write_fixture_run,
)

from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.rl.rl6_runner import (
    Rl6BatchPrefetcher,
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6ShardDataset,
    Rl6TrainConfig,
    _CompiledShapeRouter,
    build_parser,
    rl6_warmup_shapes,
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


def test_warmup_shapes_cover_the_observed_live_compile_misses():
    shapes = set(rl6_warmup_shapes())
    assert shapes == {
        (48, 16), (64, 16), (96, 16), (128, 16),
        (96, 32), (128, 32), (48, 32), (64, 64),
        (64, 32), (96, 64),
    }
    # R11 saw 48x32/64x64 and R12 saw 64x32/96x64 as live misses; all four are
    # warmed, and the bounded set is still 10 rather than the 18-shape Cartesian.
    assert {(48, 32), (64, 64), (64, 32), (96, 64)} <= shapes
    assert all(scene <= 128 for scene, _ in shapes)
    assert len(shapes) == 10


def _shape_batch(scene: int, action: int, *, rows: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        entity_kind=SimpleNamespace(shape=(rows, scene)),
        action_kind=SimpleNamespace(shape=(rows, action)))


def test_compiled_shape_router_uses_eager_for_every_unprepared_shape():
    routed: list[str] = []

    def compiled(*_args, **_kwargs):
        routed.append("compiled")
        return "compiled"

    def eager(*_args, **_kwargs):
        routed.append("eager")
        return "eager"

    router = _CompiledShapeRouter(
        compiled, eager, rl6_warmup_shapes(), rows=2)
    # Both R12 misses and an ordinary warmed shape stay on the compiled graph.
    assert router(_shape_batch(64, 32)) == "compiled"
    assert router(_shape_batch(96, 64)) == "compiled"
    assert router(_shape_batch(96, 32)) == "compiled"
    # All unseen shapes -- including a long-tail scene and an action-64 variant
    # that is not in the ten-shape set -- take raw eager before Dynamo sees them.
    assert router(_shape_batch(128, 64)) == "eager"
    assert router(_shape_batch(192, 32)) == "eager"
    # A warmed (scene, action) with the wrong static row count is still a new
    # tensor shape for torch.compile(dynamic=False), so it must go eager too.
    assert router(_shape_batch(96, 32, rows=3)) == "eager"
    assert routed == ["compiled", "compiled", "compiled", "eager", "eager",
                      "eager"]
    assert router.compiled_batches == 3
    assert router.rare_batches == 3
    assert router.rare_rows == 7
    assert router.rare_shapes == {"2x128x64": 1, "2x192x32": 1, "3x96x32": 1}


def test_ingest_lookahead_holds_pages_until_adopt_and_runs_two_steps(tmp_path):
    """The one-step lookahead must not consume pages before adoption, and the
    following live round must train the prepared snapshot exactly once."""
    fixture = write_fixture_run(tmp_path / "lookahead", rows=8, page_size=4,
                                trajectory_rows=4)
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=3e-4, head_lr=1e-3),
        device="cpu", seed=7, grad_accum_steps=2, ppo_epochs=1,
        prefetch_workers=0, async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=fixture.vocabulary)
    source = Rl6LiveShardSource(
        fixture.root, vocabulary=fixture.vocabulary, min_new_rows=4,
        require_committed=True)
    source.max_batch_rows = 4
    assert source.warm_page_cache(max_rows=4)[0] == 1
    summary = trainer.run_live(
        shard_root=fixture.root, vocabulary=fixture.vocabulary, steps=2,
        poll_seconds=0.01, seed=7, source=source, fresh_only=True,
        min_new_rows=4, no_wrap=True)
    assert summary["steps"] == 2
    assert summary["live_shards"]["cache_hit_rows"] == 4
    assert summary["rows"] == 8
    assert summary["optimizer_step"] == 2
    assert summary["live_shards"]["lookahead_ingests"] == 1
    assert summary["live_shards"]["lookahead_rows"] == 4
    assert source.pages_consumed == 2


def test_prepare_ingest_does_not_consume_or_close_the_live_snapshot(tmp_path):
    fixture = write_fixture_run(tmp_path / "prepare", rows=8, page_size=4,
                                trajectory_rows=4)
    source = Rl6LiveShardSource(
        fixture.root, vocabulary=fixture.vocabulary, min_new_rows=4,
        require_committed=True)
    source.max_batch_rows = 4
    try:
        first_paths = source.select_next_paths()
        live, first_indices = source.ingest(first_paths, preselected=True)
        assert live is not None and len(first_indices) == 4
        assert source.dataset is live
        assert source.pages_consumed == 1
        next_paths = source.select_next_paths()
        assert len(next_paths) == 1
        prepared = source.prepare_ingest(next_paths, preselected=True)
        assert prepared.dataset is not None
        assert prepared.dataset is not live
        assert len(prepared.new_indices) == 4
        # Preparation is invisible until adoption: no page is consumed and the
        # live snapshot still owns its open pages.
        assert source.dataset is live
        assert source.pages_consumed == 1
        adopted, adopted_indices = source.adopt_prepared(prepared)
        assert adopted is prepared.dataset
        assert source.dataset is adopted
        assert adopted_indices == prepared.new_indices
        assert source.pages_consumed == 2
    finally:
        if source.dataset is not None:
            source.dataset.close()


def test_idle_page_cache_serves_ingest_then_clear_releases_pages(tmp_path):
    fixture = write_fixture_run(tmp_path / "cache", rows=8, page_size=4,
                                trajectory_rows=4)
    source = Rl6LiveShardSource(
        fixture.root, vocabulary=fixture.vocabulary, min_new_rows=4,
        require_committed=True)
    source.max_batch_rows = 4
    try:
        warmed, cached_rows = source.warm_page_cache(max_rows=4)
        assert (warmed, cached_rows) == (1, 4)
        assert source.pages_cached == 1 and source.rows_cached == 4
        # Warming is not consumption: the page is still selectable.
        assert source.pages_consumed == 0
        dataset, indices = source.ingest(
            source.select_next_paths(), preselected=True)
        assert dataset is not None and len(indices) == 4
        assert source.cache_hit_pages == 1 and source.cache_hit_rows == 4
        assert source.pages_consumed == 1
        assert source._cached_rows == 0
    finally:
        source.clear_page_cache()
        if source.dataset is not None:
            source.dataset.close()
    assert source._cached_pages == {}


def test_page_cache_evicts_stale_pages_without_touching_the_live_dataset(tmp_path):
    fixture = write_fixture_run(tmp_path / "cache-stale", rows=8, page_size=4,
                                trajectory_rows=4, policy_version=3)
    source = Rl6LiveShardSource(
        fixture.root, vocabulary=fixture.vocabulary, min_new_rows=4,
        require_committed=True)
    source.max_batch_rows = 4
    try:
        warmed, cached_rows = source.warm_page_cache(max_rows=4)
        assert warmed == 1 and cached_rows == 4
        assert source.pages_cached == 1
        assert source._cached_rows == 4
        skipped_pages, skipped_rows = source.drop_stale_pages(4)
        assert (skipped_pages, skipped_rows) == (2, 8)
        assert source._cached_pages == {}
        assert source._cached_rows == 0
    finally:
        source.clear_page_cache()


def test_peer_cache_releases_pruned_versions_before_warming_new_hints(tmp_path):
    vocabulary = _frozen_vocabulary()
    old_page = _write_versioned_page(tmp_path, "old", 3, vocabulary=vocabulary)
    new_page = _write_versioned_page(tmp_path, "new", 4, vocabulary=vocabulary)
    peer = Rl6LiveShardSource(tmp_path, vocabulary=vocabulary, min_new_rows=4)
    try:
        assert peer.warm_page_cache([old_page], max_rows=4) == (1, 4)
        # A nonzero rank follows hints without scanning the directory. The
        # dropped page does not appear in rank 0's next hint.
        assert peer.warm_page_cache([new_page], max_rows=4, min_policy_version=4) == (1, 4)
        assert peer.page_paths == []
        dataset, indices = peer.ingest([new_page], preselected=True)
        assert dataset is not None and len(indices) == 4
        assert peer.cache_hit_rows == 4
    finally:
        peer.clear_page_cache()
        if peer.dataset is not None:
            peer.dataset.close()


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
                      vocabulary_path: str, frozen: bool, microbatches: int, messages) -> None:
    import torch.distributed as dist
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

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
            grad_accum_steps=microbatches, freeze_text_encoder=frozen, async_publish=False)
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        if microbatches == 3:
            from stpd.rl import rl6_runner
            rl6_runner._LONG_SCENE_ROWS = 1
            dataset.bucket_spec = rl6_runner.BucketSpec(scene=(192 if rank == 0 else 128,))
        reducer_rounds = []

        def count_completed_reducer_round(state, bucket):
            if bucket.is_last():
                reducer_rounds.append(bucket.index())
            return default_hooks.allreduce_hook(state, bucket)

        assert trainer.ddp is not None
        trainer.ddp.register_comm_hook(None, count_completed_reducer_round)
        indices = dataset.rank_indices(rank, 2)
        telemetry = None
        rounds_per_step = []
        rows_per_step = 2 * microbatches
        for base in (0, rows_per_step):
            batches = [dataset.batch(indices[offset:offset + 2])
                       for offset in range(base, base + rows_per_step, 2)]
            before = len(reducer_rounds)
            telemetry = trainer.step_ppo(batches)
            rounds_per_step.append(len(reducer_rounds) - before)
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
            "static_graph": trainer.ddp.static_graph,
            "reducer_rounds": rounds_per_step,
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


@pytest.mark.parametrize(
    ("frozen", "microbatches"), [(True, 2), (False, 16), (True, 3)],
    ids=["static", "dynamic-16", "asymmetric"])
def test_two_rank_gloo_accumulation_uses_one_allreduce_and_syncs_weights(
        tmp_path, frozen, microbatches):
    shard_root = tmp_path / "shards"
    write_fixture_run(shard_root, rows=8 * microbatches, page_size=8 * microbatches)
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
        args=(str(shard_root), str(init_file), str(vocab_path), frozen, microbatches, messages),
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
        assert result["total_rows"] == 4 * microbatches
        pieces = 6 if microbatches == 3 and result["rank"] == 0 else microbatches
        assert result["grad_accum_steps"] == pieces
        assert result["no_sync_microbatches"] == pieces - 1
        assert result["allreduce_per_optimizer_step"] == 1
        assert result["frozen_text_encoder"] is frozen
    first, second = sorted(results, key=lambda item: item["rank"])
    for result in results:
        assert result["static_graph"] is frozen
        # DDP's static-graph first-iteration sink must be primed before the
        # accumulated step, otherwise its one-shot all-reduce lands on the first
        # ``no_sync`` microbatch and the final weights differ across ranks.
        assert result["static_graph_primes"] == int(frozen)
        assert result["reducer_rounds"] == [1 + int(frozen), 1]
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
    # The step record must now expose the pre-update phases, not just update_ms.
    for key in ("step_wall_ms", "ingest_ms", "prefetch_wait_ms",
                "prefetch_submit_ms", "batch_build_ms", "h2d_ms", "decode_ms",
                "snapshot_ms"):
        assert key in lines[0], key
    assert lines[0]["ingest_ms"] > 0.0
    assert lines[0]["step_wall_ms"] >= lines[0]["update_ms"]


# ---------------------------------------------------------------------------
# chronological multi-worker ingest, 1-step cap and lazy dataset row view


def _write_versioned_page(root: Path, name: str, policy_version: int, *,
                          vocabulary, trajectories: int = 1,
                          rows_per_trajectory: int = 4) -> Path:
    from stpd.p1.v3.batch import write_page
    from stpd.rl.rl6_runner import (
        Rl6RolloutSidecar,
        build_fixture_page,
        fixture_outcome_distribution,
    )

    page, _ = build_fixture_page(
        trajectories * rows_per_trajectory, page_id=f"page-{name}",
        vocabulary=vocabulary)
    rows = []
    outcome = fixture_outcome_distribution()
    for trajectory in range(trajectories):
        for step in range(rows_per_trajectory):
            last = step == rows_per_trajectory - 1
            rows.append(_episode_row(
                trajectory=f"{name}-t{trajectory}", step=step,
                terminal=last, reward=1.0 if last else 0.0,
                outcome=outcome))
    sidecar = Rl6RolloutSidecar(
        page_id=page.page_id, page_sha256=page.page_sha256.hex(),
        vocab_digest=vocabulary.digest, policy_version=policy_version, rows=rows)
    sidecar.validate()
    path = write_page(page, root / f"{name}.p1v3")
    (root / f"{name}.p1v3.rollout.json").write_bytes(
        __import__("json").dumps(sidecar.to_json(), sort_keys=True).encode())
    return path


def _four_worker_pages(root: Path, vocabulary) -> dict[str, Path]:
    import os

    specs = {"inf0-page": 4, "inf1-page": 3, "inf2-page": 2, "inf3-page": 1}
    paths = {name: _write_versioned_page(root, name, version,
                                         vocabulary=vocabulary)
             for name, version in specs.items()}
    for index, (_name, path) in enumerate(paths.items()):
        # Reverse the mtime so alphabetical worker order is the WRONG order.
        stamp = (len(paths) - index) * 1_000_000
        os.utime(path, ns=(stamp, stamp))
    return paths


def test_interleaved_worker_pages_are_consumed_chronologically(tmp_path):
    """inf0..inf3 pages must be ordered by (policy_version, mtime, page_id).

    The historical ``sorted(candidates)`` scan inserted every inf0 page before
    every inf1/2/3 page; this test makes alphabetical order the exact reverse of
    chronological order so starvation is observable.
    """
    from collections.abc import Sequence

    from stpd.rl.rl6_runner import Rl6DatasetRow, Rl6LiveShardSource

    vocabulary = _frozen_vocabulary()
    root = tmp_path / "interleaved"
    root.mkdir()
    _four_worker_pages(root, vocabulary)
    source = Rl6LiveShardSource(
        root, vocabulary=vocabulary, require_committed=True)
    selected = source.select_next_paths()
    assert [Path(path).name for path in selected] == [
        "inf3-page.p1v3", "inf2-page.p1v3",
        "inf1-page.p1v3", "inf0-page.p1v3"]
    dataset, new_indices = source.refresh()
    try:
        assert dataset is not None
        assert len(new_indices) == 16
        # Dataset page order equals the chronological selection, proving the
        # ingest path (not just the selector) applies the same key.
        assert dataset.page_ids == [
            "page-inf3-page", "page-inf2-page",
            "page-inf1-page", "page-inf0-page"]
        assert isinstance(dataset.rows, Sequence)
        assert isinstance(dataset.rows[0], Rl6DatasetRow)
        assert len(dataset.rows) == 16
        assert [row.step for row in dataset.rows[:4]] == [0, 1, 2, 3]
        assert [row.terminal for row in dataset.rows[:4]] == [
            False, False, False, True]
        assert dataset.rows[-1].trajectory_id == "inf0-page-t0"
    finally:
        dataset.close()

    # Backlog trimming also uses chronological order: keep only the freshest
    # 8 rows after a fresh source has scanned all four pages.
    backlog = Rl6LiveShardSource(
        root, vocabulary=vocabulary, require_committed=True)
    skipped_pages, skipped_rows = backlog.fast_forward_backlog(keep_rows=8)
    assert (skipped_pages, skipped_rows) == (2, 8)
    assert [Path(path).name for path in backlog.select_next_paths()] == [
        "inf1-page.p1v3", "inf0-page.p1v3"]


def test_select_next_paths_caps_one_step_under_fresh_only(tmp_path):
    """A fresh-only refresh must never select more than one optimizer step."""
    from stpd.rl.rl6_runner import Rl6LiveShardSource

    vocabulary = _frozen_vocabulary()
    root = tmp_path / "capped"
    root.mkdir()
    _four_worker_pages(root, vocabulary)
    source = Rl6LiveShardSource(
        root, vocabulary=vocabulary, require_committed=True,
        min_new_rows=1)
    source.max_batch_rows = 4  # one page == exactly one 4-row optimizer step
    selected = source.select_next_paths()
    assert [Path(path).name for path in selected] == ["inf3-page.p1v3"]
    dataset, new_indices = source.ingest(selected)
    try:
        assert dataset is not None and len(new_indices) == 4
        assert source.pages_consumed == 1
        # The next refresh gets the following chronological page, not a second
        # step's worth of the same snapshot.
        assert [Path(path).name
                for path in source.select_next_paths()] == ["inf2-page.p1v3"]
    finally:
        dataset.close()


def test_broadcast_page_list_ingests_identically_without_local_scan(tmp_path):
    """Rank 0's select_next_paths output is sufficient for every other rank."""
    from stpd.rl.rl6_runner import Rl6LiveShardSource

    vocabulary = _frozen_vocabulary()
    root = tmp_path / "broadcast"
    root.mkdir()
    _four_worker_pages(root, vocabulary)
    rank0 = Rl6LiveShardSource(
        root, vocabulary=vocabulary, require_committed=True)
    paths = rank0.select_next_paths()
    rank0_dataset, rank0_indices = rank0.ingest(paths)
    # Rank 1 never scans; it receives exactly the broadcast path list.
    rank1 = Rl6LiveShardSource(
        root, vocabulary=vocabulary, require_committed=True)
    rank1_dataset, rank1_indices = rank1.ingest(paths)
    try:
        assert rank1.poll_cycles == 1
        assert rank1.page_paths == []
        assert rank1_dataset.page_ids == rank0_dataset.page_ids
        assert rank1_indices == rank0_indices == list(range(16))
        assert rank1.last_batch_paths == rank0.last_batch_paths == paths
        # A peer that already consumed a broadcast page can later scan during
        # stale-cache handling. Those paths must stay out of the pending index.
        assert rank1.select_next_paths() == []
        assert rank1.cache_candidates(16) == []
        assert rank1.drop_stale_pages(99) == (0, 0)
    finally:
        rank0_dataset.close()
        rank1_dataset.close()


def test_fresh_only_run_live_sets_a_one_step_max_batch_rows(tmp_path):
    """The production entrypoint wires the 1x cap, not only a helper unit."""
    from stpd.rl.rl6_runner import Rl6LiveShardSource

    vocabulary = _frozen_vocabulary()
    root = tmp_path / "fresh-live"
    root.mkdir()
    _write_episode_page(root, "fresh", [
        _episode_row(trajectory=f"fresh-{index}", step=0, terminal=True,
                     reward=1.0)
        for index in range(4)
    ], vocabulary=vocabulary)
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=19, grad_accum_steps=1, ppo_epochs=1,
        prefetch_workers=0, async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    source = Rl6LiveShardSource(
        root, vocabulary=vocabulary, require_committed=True)
    assert source.max_batch_rows == 0
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=1,
        poll_seconds=0.01, seed=19, source=source, fresh_only=True)
    assert summary["steps"] == 1
    assert source.max_batch_rows == 2  # rows_per_step * world_size, never 2x


def test_dataset_rows_view_is_lazy_and_sequence_compatible(tmp_path):
    """A binary dataset exposes Rl6DatasetRow on access, not during construction."""
    import json
    from collections.abc import Sequence

    import numpy as np

    from stpd.p1.rl6_sidecar import encode_binary_sidecar
    from stpd.rl.rl6_runner import (
        Rl6DatasetRow,
        Rl6RolloutSidecar,
        Rl6ShardDataset,
    )

    fixture = write_fixture_run(tmp_path / "json", rows=24, page_size=24,
                                trajectory_rows=4)
    payload = json.loads(fixture.sidecars[0].read_text())
    bin_root = tmp_path / "bin"
    bin_root.mkdir()
    bin_page = bin_root / fixture.pages[0].name
    bin_page.write_bytes(fixture.pages[0].read_bytes())
    meta = {key: value for key, value in payload.items() if key != "rows"}
    (bin_root / (bin_page.name + ".rollout.bin")).write_bytes(
        encode_binary_sidecar(meta, payload["rows"]))
    materialized: list[int] = []
    original = Rl6RolloutSidecar.materialize_row

    def tracking(self, index):
        materialized.append(index)
        return original(self, index)

    Rl6RolloutSidecar.materialize_row = tracking
    try:
        dataset = Rl6ShardDataset([bin_page], vocabulary=fixture.vocabulary)
    finally:
        Rl6RolloutSidecar.materialize_row = original
    try:
        assert dataset.sidecars[0].columns is not None
        assert isinstance(dataset.sidecars[0].rows, Sequence)
        assert materialized == []  # construction never built Rl6RolloutRow
        assert isinstance(dataset.rows, Sequence)
        assert len(dataset.rows) == 24
        first = dataset.rows[0]
        assert isinstance(first, Rl6DatasetRow)
        assert first.page_index == 0
        assert first.step == 0
        assert first.trajectory_id == "p000-t0"
        assert np.asarray(first.outcome_soft).shape == (53,)
        assert [row.step for row in dataset.rows[0:4]] == [0, 1, 2, 3]
        assert dataset.rows[-1].step == 3
        assert list(dataset.rows) == [dataset.rows[index] for index in range(24)]
        # Direct row access on the sidecar also materializes exactly one row.
        sidecar_row = dataset.sidecars[0].rows[5]
        assert sidecar_row.step == 1
        assert dataset.catalog(5) == dataset.catalog(5)
        assert dataset.row_bucket(5) == dataset.row_bucket(5)
    finally:
        dataset.close()


def test_page_verify_can_skip_only_the_duplicate_data_crc():
    """check_crc=False must skip the data CRC but keep the row-frame scan."""
    from stpd.p1.v3.batch import ColumnarWirePage, PageError
    from stpd.rl.rl6_runner import build_fixture_page

    fixture, _vocabulary = build_fixture_page(2, page_id="verify-crc-source")
    page = ColumnarWirePage.build(
        [fixture.row(index) for index in range(2)], page_id="verify-crc")
    fixture.close()
    assert page.row_count == 2
    object.__setattr__(page, "_data_crc32", int(page._data_crc32) ^ 0xFFFF)
    with pytest.raises(PageError, match="page_crc"):
        page.verify()
    with pytest.raises(PageError, match="page_crc"):
        page.verify(check_crc=False, full=True)  # full always keeps the CRC
    page.verify(check_crc=False)  # redundant CRC skipped, frames still valid

    # A malformed frame is still refused with check_crc=False.
    object.__setattr__(page, "row_offsets", (0, 1, 352))
    with pytest.raises(PageError, match="page_row_(truncated|length)"):
        page.verify(check_crc=False)


def test_open_page_defers_the_row_frame_scan_when_asked(tmp_path, monkeypatch):
    """open_page(check_rows=False) moves the one row scan into verify()."""
    import stpd.p1.v3.batch as batch
    from stpd.rl.rl6_runner import build_fixture_page

    page, _vocabulary = build_fixture_page(6, page_id="open-check-rows")
    path = batch.write_page(page, tmp_path / "rows.p1v3")
    calls: list[int] = []
    original = batch._check_row_frame

    def tracking(view):
        calls.append(1)
        return original(view)

    monkeypatch.setattr(batch, "_check_row_frame", tracking)
    with batch.open_page(path, check_rows=False) as opened:
        assert calls == []
        opened.verify(check_crc=False)
        assert len(calls) == opened.row_count


def test_binary_sidecar_fast_derive_matches_json_across_pages_and_lengths(tmp_path):
    """The vectorized binary path must equal the scalar JSON path, including
    trajectories assembled across pages with different lengths and ordering."""
    import json
    import math

    from stpd.p1.rl6_sidecar import encode_binary_sidecar
    from stpd.p1.v3.batch import write_page
    from stpd.rl.rl6_runner import (
        Rl6RolloutRow,
        Rl6RolloutSidecar,
        build_fixture_page,
        fixture_outcome_distribution,
    )

    vocabulary = _frozen_vocabulary()
    outcome = fixture_outcome_distribution()
    boundary = fixture_outcome_distribution(bias=2)

    def row(trajectory: str, step: int, *, terminal: bool = False,
            combat: bool = True, bnd=None, reward: float = 0.0) -> Rl6RolloutRow:
        return Rl6RolloutRow(
            trajectory_id=trajectory, step=step, action=step % 4,
            old_logp=-1.0 - 0.01 * step, reward=reward, value=0.0,
            terminal=terminal, combat=combat,
            outcome_class=49 if terminal else 0, hp_target=10.0 + step,
            outcome_probs=None if terminal else outcome,
            boundary_probs=bnd,
            natural_problem=("act1" if step % 2 else None),
            problem=(step % 3 == 0), weight=1.0, policy_version=1,
            ascension=10)

    # t0 spans pages a->b (steps 0..3); t1 terminates on page a; t2 is a
    # one-row non-combat tail on page b.  Grouped output order therefore moves
    # page b's t0 rows ahead of page a's t1 row, which the fast path must honour.
    specs = [
        ("a", 1, [row("t0", 0), row("t0", 1, bnd=boundary),
                  row("t1", 0, terminal=True, reward=1.0)]),
        ("b", 2, [row("t0", 2), row("t0", 3, terminal=True, reward=1.5),
                  row("t2", 0, bnd=boundary, combat=False)]),
    ]
    roots = {name: tmp_path / name for name in ("json", "bin")}
    for root in roots.values():
        root.mkdir()
    for name, version, rows in specs:
        page, vocabulary = build_fixture_page(
            len(rows), page_id=f"page-{name}", vocabulary=vocabulary)
        sidecar = Rl6RolloutSidecar(
            page_id=page.page_id, page_sha256=page.page_sha256.hex(),
            vocab_digest=vocabulary.digest, policy_version=version, rows=rows)
        sidecar.validate()
        payload = sidecar.to_json()
        write_page(page, roots["json"] / f"{name}.p1v3")
        (roots["json"] / f"{name}.p1v3.rollout.json").write_text(
            json.dumps(payload, sort_keys=True))
        write_page(page, roots["bin"] / f"{name}.p1v3")
        meta = {key: value for key, value in payload.items() if key != "rows"}
        (roots["bin"] / f"{name}.p1v3.rollout.bin").write_bytes(
            encode_binary_sidecar(meta, payload["rows"]))
    scalar = Rl6ShardDataset.from_directory(
        roots["json"], vocabulary=vocabulary, require_committed=True)
    fast = Rl6ShardDataset.from_directory(
        roots["bin"], vocabulary=vocabulary, require_committed=True)
    try:
        assert fast.page_ids == scalar.page_ids
        assert len(fast) == len(scalar) == 6
        assert [row.trajectory_id for row in fast.rows] == [
            "t0", "t0", "t0", "t0", "t1", "t2"]
        import numpy as np

        assert fast.advantage_stats == scalar.advantage_stats
        # Lazy row view must accept numpy integer indices just like a list.
        assert fast.rows[np.int64(0)] == fast.rows[0]
        assert fast.sidecars[0].rows[np.int64(0)] == fast.sidecars[0].rows[0]
        for index, (expected, actual) in enumerate(
                zip(scalar.rows, fast.rows, strict=True)):
            for field in ("page_index", "page_row", "trajectory_id", "step",
                          "action", "outcome_class", "terminal", "combat",
                          "hp_valid", "natural_problem", "problem",
                          "policy_version"):
                assert getattr(actual, field) == getattr(expected, field), (
                    index, field)
            for field in ("old_logp", "advantage", "outcome_advantage",
                          "hp_target", "weight"):
                assert math.isclose(getattr(actual, field),
                                    getattr(expected, field),
                                    rel_tol=0.0, abs_tol=1e-6), (index, field)
            assert all(
                math.isclose(actual_value, expected_value,
                             rel_tol=0.0, abs_tol=1e-6)
                for actual_value, expected_value
                in zip(actual.outcome_soft, expected.outcome_soft, strict=True)
            ), index
    finally:
        scalar.close()
        fast.close()


def test_select_next_paths_stops_before_overshooting_cap_when_min_met(
        tmp_path: Path) -> None:
    """Once min_new_rows is satisfied, never append a page that overshoots max_batch_rows."""
    import os

    from stpd.rl.rl6_runner import Rl6LiveShardSource

    vocabulary = _frozen_vocabulary()
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    p0 = _write_versioned_page(
        shard_dir, "inf0-000001", 1, vocabulary=vocabulary,
        trajectories=1, rows_per_trajectory=3)
    p1 = _write_versioned_page(
        shard_dir, "inf1-000001", 1, vocabulary=vocabulary,
        trajectories=1, rows_per_trajectory=3)
    os.utime(p0, ns=(1_000_000_000, 1_000_000_000))
    os.utime(p1, ns=(2_000_000_000, 2_000_000_000))
    source = Rl6LiveShardSource(
        shard_dir, vocabulary=vocabulary, require_committed=True, min_new_rows=2)
    source.max_batch_rows = 4
    selected = source.select_next_paths()
    # 3 rows already meets min_new_rows=2; adding p1 (3+3=6 > 4) must wait.
    assert [Path(p) for p in selected] == [p0]
    ds, idx = source.ingest(selected, preselected=True)
    assert ds is not None and len(idx) == 3
    ds.close()
    # Second poll gets p1 cleanly.
    selected2 = source.select_next_paths()
    assert [Path(p) for p in selected2] == [p1]
    ds2, idx2 = source.ingest(selected2, preselected=True)
    assert ds2 is not None and len(idx2) == 3
    ds2.close()


def test_bulk_frame_verification_keeps_scalar_errors():
    from stpd.p1.v3 import batch
    from stpd.rl.rl6_runner import build_fixture_page

    page, _ = build_fixture_page(40, page_id="bulk-headers")
    data = bytearray(page.data)
    row = page.row_offsets[37]
    for offset in (0, 4, 6, 8, 10, 12, 19, 100, 104):
        data[row + offset] ^= 1
        with pytest.raises(batch.PageError) as expected:
            batch._check_row_frame(memoryview(data)[row:page.row_offsets[38]])
        with pytest.raises(batch.PageError) as actual:
            batch._verify_row_frames(memoryview(data), page.row_offsets)
        assert actual.value.code == expected.value.code
        data[row + offset] ^= 1
    batch._verify_row_frames(memoryview(data), page.row_offsets)
