"""R17: a lookahead selected for the next successful version stays adoptable.

R16's combo arm adopted the prepared chunk on 64/99, 13/86 and 0/77 successful
updates in the three matched time blocks: the producer selected the oldest page
under the *current* lag window, then the update advanced the window and
``adopt_prepared`` rejected the whole chunk.  These tests pin the replacement
contract on CPU:

* selection uses ``next_version - max_policy_lag`` but never consumes or evicts
  the pages it filters out;
* a KL-skipped (version-unchanged) step still keeps the old legal edge page;
* a long backlog advances one complete block per successful version instead of
  losing the whole speculative chunk;
* the live loop reports, per step, why the ticket was not adopted and the time
  already paid, including a retry carried across an idle poll.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from test_rl6_live_trainer import _episode_row, _frozen_vocabulary

from stpd.p1.v3.batch import write_page
from stpd.rl.rl6_runner import (
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6RolloutSidecar,
    Rl6TrainConfig,
    _prepare_ingest_task,
    build_fixture_page,
)


def _write_versioned_page(root: Path, vocabulary, *, version: int,
                          rows: int = 4) -> Path:
    name = f"v{version:03d}-{len(list(root.glob('page-*.p1v3'))):02d}"
    episode_rows = [
        replace(_episode_row(trajectory=f"{name}-t{index}", step=0,
                     terminal=True, reward=1.0), policy_version=version)
        for index in range(rows)
    ]
    page, _ = build_fixture_page(len(episode_rows), page_id=f"page-{name}",
                                 vocabulary=vocabulary)
    sidecar = Rl6RolloutSidecar(
        page_id=page.page_id, page_sha256=page.page_sha256.hex(),
        vocab_digest=vocabulary.digest, policy_version=version,
        rows=episode_rows)
    sidecar.validate()
    path = write_page(page, root / f"page-{name}.p1v3")
    sidecar_path = root / f"page-{name}.p1v3.rollout.json"
    sidecar_path.write_bytes(json.dumps(sidecar.to_json(), sort_keys=True).encode())
    stamp = (version * 1000 + len(list(root.glob('page-*.p1v3')))) * 1_000_000
    os.utime(path, ns=(stamp, stamp))
    os.utime(sidecar_path, ns=(stamp, stamp))
    return path


def _source(root: Path, vocabulary, *, rows_per_page: int = 4,
            max_batch_rows: int = 8) -> Rl6LiveShardSource:
    source = Rl6LiveShardSource(
        root, vocabulary=vocabulary, min_new_rows=rows_per_page,
        require_committed=True)
    source.max_batch_rows = max_batch_rows
    return source


def _versions(source: Rl6LiveShardSource, paths) -> list[int]:
    resolved = [Path(path) for path in paths]
    source._ensure_page_meta(resolved)
    return [source._page_policy_versions[path] for path in resolved]


def test_next_version_floor_selects_a_fresh_block_without_consuming(tmp_path):
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "selection"
    root.mkdir()
    pages = {version: _write_versioned_page(root, vocabulary, version=version)
             for version in (3, 4, 5)}
    source = _source(root, vocabulary, max_batch_rows=4)

    observed = source.select_next_paths()
    assert _versions(source, observed) == [3]
    assert source.pages_consumed == 0

    next_version = source.select_next_paths(min_policy_version=4)
    assert _versions(source, next_version) == [4]
    # Filtering the old edge page is a selection decision only: it stays
    # pending for a step whose real version does not move.
    assert source.pages_consumed == 0
    assert pages[3].exists()

    speculative = _prepare_ingest_task(
        source, next_version, target_policy_version=6, min_policy_version=4)
    outcome = {}
    _, rows = source.adopt_prepared(
        speculative, min_policy_version=3, diagnostics=outcome)
    assert rows == [] and outcome["reason"] == "window_not_advanced"
    assert source.pages_consumed == 0
    assert _versions(source, source.select_next_paths(min_policy_version=3)) == [3]

    # A manually chosen (non-speculative) fresh subset remains admissible.
    prepared = _prepare_ingest_task(source, next_version)
    diagnostics: dict[str, object] = {}
    dataset, new_indices = source.adopt_prepared(
        prepared, min_policy_version=3, diagnostics=diagnostics)
    assert dataset is not None and len(new_indices) == 4
    assert diagnostics["status"] == "adopted"
    assert source.pages_consumed == 1
    # A KL skip keeps the observed floor at 3, so the old legal edge page is
    # still selectable rather than being evicted by the speculative chunk.
    source.drop_stale_pages(3, scan=False)
    assert _versions(source, source.select_next_paths(min_policy_version=3)) == [3]


def test_cpu_backlog_closed_loop_advances_one_fresh_block_per_version(tmp_path):
    """Old floor-at-selection loses the block; next-version floor adopts it."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "backlog"
    root.mkdir()
    for version in range(2, 10):
        _write_versioned_page(root, vocabulary, version=version)

    # R16 control: with current=5 and lag=2 the old selection takes v2/v3.
    # After the update succeeds (observed floor=4) the whole chunk is stale.
    old_source = _source(root, vocabulary)
    old_paths = old_source.select_next_paths()
    assert _versions(old_source, old_paths) == [2, 3]
    old_prepared = _prepare_ingest_task(old_source, old_paths)
    old_diagnostics: dict[str, object] = {}
    old_dataset, old_indices = old_source.adopt_prepared(
        old_prepared, min_policy_version=4, diagnostics=old_diagnostics)
    assert old_dataset is None and old_indices == []
    assert old_diagnostics["status"] == "rejected"
    assert old_diagnostics["reason"] == "stale_window"
    # No row reached a dataset; the two now-genuinely-stale pages are retired
    # and count in the existing stale/consumed accounting.
    assert old_source.dataset is None
    assert old_source.stale_pages_skipped == 2

    # The replacement selects the earliest block that is still legal after the
    # next successful version, and repeats for a backlogged CPU shard stream.
    source = _source(root, vocabulary, max_batch_rows=4)
    policy_version = 5
    adopted_rows = 0
    for _ in range(3):
        target = policy_version + 1
        floor = target - 2
        paths = source.select_next_paths(min_policy_version=floor)
        # Backlog pages below the next-version floor stay pending; the earliest
        # page still legal after the update is the complete block.
        assert _versions(source, paths) == [floor]
        prepared = _prepare_ingest_task(
            source, paths, target_policy_version=target,
            min_policy_version=floor)
        assert prepared.target_policy_version == target
        diagnostics = {}
        dataset, new_indices = source.adopt_prepared(
            prepared, min_policy_version=floor, diagnostics=diagnostics)
        assert dataset is not None and len(new_indices) == 4
        assert diagnostics["status"] == "adopted"
        source.drop_stale_pages(floor, scan=False)
        source.unlink_retired()
        adopted_rows += len(new_indices)
        policy_version = target
    assert adopted_rows == 12
    assert source.stale_pages_skipped == 2
    assert source.pages_consumed == 5


def test_empty_window_keeps_legal_page_for_the_synchronous_fallback(tmp_path):
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "empty"
    root.mkdir()
    _write_versioned_page(root, vocabulary, version=3)
    source = _source(root, vocabulary, max_batch_rows=4)

    # Speculating on version 6 with lag 2 leaves only v3, which is below the
    # speculative floor: no producer work, but the page is not consumed.
    assert source.select_next_paths(min_policy_version=4) == []
    assert source.pages_consumed == 0
    # If the step then KL-skips (version stays 5, observed floor 3), the
    # synchronous fallback still sees the real legal page.
    assert _versions(source, source.select_next_paths(min_policy_version=3)) == [3]


def test_missing_page_after_selection_fails_prepare_without_consuming(tmp_path):
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "missing"
    root.mkdir()
    first = _write_versioned_page(root, vocabulary, version=4)
    second = _write_versioned_page(root, vocabulary, version=5)
    source = _source(root, vocabulary, max_batch_rows=8)
    paths = source.select_next_paths(min_policy_version=4)
    assert len(paths) == 2
    Path(second).unlink()
    prepared = _prepare_ingest_task(source, paths)
    assert prepared.error is not None
    try:
        source.adopt_prepared(prepared)
    except BaseException as error:  # noqa: BLE001 - the exact code is below
        assert "no such file" in repr(error).lower()
    else:  # pragma: no cover - a missing page must never be adopted
        raise AssertionError("missing page was adopted")
    assert source.pages_consumed == 0
    assert 4 in _versions(source, source.select_next_paths(min_policy_version=4))
    assert first.exists()


def test_rejected_ticket_and_retry_cost_survive_an_idle_poll(tmp_path, monkeypatch):
    """A stale/consumed snapshot rejected on an idle poll must not lose its cost."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "carry"
    root.mkdir()
    _write_versioned_page(root, vocabulary, version=4, rows=2)
    _write_versioned_page(root, vocabulary, version=5, rows=2)
    metrics_dir = tmp_path / "carry-metrics"
    metrics_dir.mkdir()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=7, grad_accum_steps=1, ppo_epochs=1,
        prefetch_workers=2, async_publish=False, max_policy_lag=2)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    trainer.policy_version = 5
    trainer.optimizer_step = 5
    source = _source(root, vocabulary, rows_per_page=2, max_batch_rows=2)
    # Start with a two-page backlog; the production startup trim would keep
    # only the newest page before the first step.
    monkeypatch.setattr(source, "fast_forward_backlog",
                        lambda *_args, **_kwargs: (0, 0))
    original_start = trainer._start_ingest_lookahead
    original_warm = source.warm_page_cache
    rejected = [False]
    arrived = [False]

    def start(*args, **kwargs):
        ticket = original_start(*args, **kwargs)
        if ticket.started and not rejected[0]:
            rejected[0] = True
            prepared = ticket.future.result(timeout=20.0)
            # The producer finished, then this page became consumed before
            # adoption: the whole snapshot is rejected as already_consumed.
            for path in prepared.page_paths:
                source._consumed_paths.add(Path(path))
                source._pending_paths.pop(Path(path), None)
        return ticket

    def warm(*args, **kwargs):
        if not arrived[0]:
            arrived[0] = True
            _write_versioned_page(root, vocabulary, version=6, rows=2)
        return original_warm(*args, **kwargs)

    monkeypatch.setattr(trainer, "_start_ingest_lookahead", start)
    monkeypatch.setattr(source, "warm_page_cache", warm)
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=2, wall_seconds=20.0,
        poll_seconds=0.01, seed=7, source=source, fresh_only=True,
        no_wrap=True, step_metrics_dir=str(metrics_dir))
    assert summary["steps"] == 2
    shards = summary["live_shards"]
    assert shards["lookahead_rejections"] == 1
    assert shards["lookahead_reject_reasons"] == {"already_consumed": 1}
    assert shards["lookahead_retry_ingests"] == 1
    assert shards["lookahead_wasted_ms"] > 0.0
    lines = [json.loads(line) for line in
             (metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    assert len(lines) == 2
    # Step 1 has no ticket.  Step 2 is emitted only after the rejected ticket's
    # idle poll, and must carry both the rejection and its retry cost.
    assert lines[1]["lookahead_carried_rejections"] == 1
    assert lines[1]["lookahead_carried_reasons"] == {"already_consumed": 1}
    assert lines[1]["lookahead_carried_waste_ms"] > 0.0
    assert lines[1]["lookahead_wasted_ms"] >= lines[1]["lookahead_carried_waste_ms"]
    assert lines[1]["lookahead_carried_retry_ingest_ms"] > 0.0
    assert lines[1]["lookahead_retry_ingest_ms"] >= \
        lines[1]["lookahead_carried_retry_ingest_ms"]


def test_cpu_live_loop_reports_adoption_reason_and_zero_waste(tmp_path, monkeypatch):
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "live"
    root.mkdir()
    for version in range(3, 10):
        _write_versioned_page(root, vocabulary, version=version, rows=2)
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=7, grad_accum_steps=1, ppo_epochs=1,
        prefetch_workers=2, async_publish=False, max_policy_lag=2)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    trainer.policy_version = 5
    trainer.optimizer_step = 5
    source = _source(root, vocabulary, rows_per_page=2, max_batch_rows=2)
    # This test starts mid-generation (v5) with a real backlog; the production
    # compile-warmup trim would legitimately drop all but the newest page.
    monkeypatch.setattr(source, "fast_forward_backlog",
                        lambda *_args, **_kwargs: (0, 0))
    summary = trainer.run_live(
        shard_root=root, vocabulary=vocabulary, steps=3,
        poll_seconds=0.01, seed=7, source=source, fresh_only=True,
        no_wrap=True, step_metrics_dir=str(metrics_dir))
    assert summary["steps"] == 3
    assert summary["policy_version"] == 8
    shards = summary["live_shards"]
    assert shards["lookahead_ingests"] == 2
    assert shards["lookahead_rows"] == 4
    assert shards["lookahead_rejections"] == 0
    assert shards["lookahead_wasted_ms"] == 0.0
    lines = [json.loads(line) for line in
             (metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    assert [line["lookahead_status"] for line in lines] == [
        "not_started", "adopted", "adopted"]
    assert [line["lookahead_target_policy_version"] for line in lines] == [0, 6, 7]
    assert [line["lookahead_min_policy_version"] for line in lines] == [0, 4, 5]
    assert [line["lookahead_observed_min_policy_version"] for line in lines] == [
        0, 4, 5]
    assert [line["lookahead_plan_used"] for line in lines] == [False, True, True]
    assert [line["lookahead_adopted_rows"] for line in lines] == [0, 2, 2]
    assert all(line["lookahead_wasted_ms"] == 0.0 for line in lines)
    assert all(line["lookahead_retry_ingest_ms"] == 0.0 for line in lines)


def _lag_worker(rank, root):
    import torch
    import torch.distributed as dist
    from datetime import timedelta

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{root}/init",
                            world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        vocab = _frozen_vocabulary()
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=2, target_kl=1e-9),
            world_size=2, rank=rank, backend="gloo", device="cpu", seed=7,
            grad_accum_steps=1, ppo_epochs=1, prefetch_workers=2,
            async_publish=False, max_policy_lag=2)
        trainer = Rl6LiveTrainer(config, vocabulary=vocab)
        trainer.policy_version = trainer.optimizer_step = 5
        source = _source(root, vocab, max_batch_rows=4)
        seen = []

        def progress(metrics):
            assert metrics["kl_gate_triggered"] and not metrics["stepped"]
            seen.append(source.last_batch_paths[0])
            if len(seen) == 1:
                # Real arrivals after startup trimming. At step 2 prepare v4
                # for a possible advance, then preserve both eligible v3 pages.
                for version in (3, 3, 4):
                    _write_versioned_page(root, vocab, version=version)

        summary = trainer.run_live(
            shard_root=root, vocabulary=vocab, steps=3, wall_seconds=20,
            poll_seconds=0.01, seed=7, source=source, fresh_only=True,
            no_wrap=True, progress=progress)
        assert summary["steps"] == 3 and summary["policy_version"] == 5
        assert summary["live_shards"]["lookahead_reject_reasons"] == {
            "window_not_advanced": 1}
        if rank == 0:
            assert [Path(path).name[:9] for path in seen] == [
                "page-v005", "page-v003", "page-v003"]
            assert len(set(seen)) == 3
    finally:
        dist.destroy_process_group()


def test_gloo_kl_skip_consumes_oldest_eligible_page_first(tmp_path):
    import torch

    _write_versioned_page(tmp_path, _frozen_vocabulary(), version=5)
    torch.multiprocessing.spawn(_lag_worker, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("interrupt", [False, True])
def test_completed_unconsumed_snapshot_closes_on_exit(tmp_path, monkeypatch, interrupt):
    import time
    from types import SimpleNamespace

    from stpd.rl import rl6_runner

    vocab = _frozen_vocabulary()
    for version in (1, 2):
        _write_versioned_page(tmp_path, vocab, version=version)
    source = _source(tmp_path, vocab, max_batch_rows=4)
    config = Rl6LiveConfig(
        model_arch="mfast_192", device="cpu", seed=7, max_policy_lag=0,
        train=Rl6TrainConfig(microbatch_rows=4, target_kl=0.0),
        prefetch_workers=2, grad_accum_steps=1, ppo_epochs=1, async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=vocab)
    start = trainer._start_ingest_lookahead
    snapshots = []
    offset = 0
    clock = SimpleNamespace(**vars(time))
    clock.monotonic = lambda: time.monotonic() + offset
    monkeypatch.setattr(rl6_runner, "time", clock)

    def capture(*args, **kwargs):
        ticket = start(*args, **kwargs)
        result = ticket.future.result
        snapshots.append(result(timeout=15).dataset)
        if interrupt:
            def interrupted():
                monkeypatch.setattr(ticket.future, "result", result)
                raise KeyboardInterrupt

            monkeypatch.setattr(ticket.future, "result", interrupted)
        return ticket

    def expire(_metrics):
        nonlocal offset
        assert snapshots[0]._pages
        offset = 0 if interrupt else 90

    monkeypatch.setattr(trainer, "_start_ingest_lookahead", capture)
    def run():
        return trainer.run_live(
            shard_root=tmp_path, vocabulary=vocab, source=source, steps=2,
            wall_seconds=60, progress=expire, fresh_only=True, no_wrap=True)

    if interrupt:
        with pytest.raises(rl6_runner.Rl6RunnerError, match="KeyboardInterrupt"):
            run()
    else:
        assert run()["steps"] == 1
    assert source.pages_consumed == 1
    assert not snapshots[0]._pages
    assert source.dataset._pages
    source.dataset.close()
