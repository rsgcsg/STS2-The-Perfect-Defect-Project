"""R18+ spawned CPU producer: exact equivalence, errors, KL-skip and no leaks.

The producer moves page open/derive/pack into one long-lived spawned process so
it cannot hold the learner's GIL during a concurrent lookahead.  The child writes
dense arrays into a shared-memory ring; the parent copies each slot into pinned /
owned storage and returns the slot.  These tests prove the batches are identical
to the in-process decoder, that slots are released on a KL skip, that child errors
propagate, and that every shared-memory segment is unlinked on close.
"""
from __future__ import annotations

import queue
import time
import traceback
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_rl6_live_trainer import (
    _episode_row,
    _frozen_vocabulary,
    _write_episode_page,
    write_fixture_run,
)

import stpd.rl.rl6_runner as runner_mod
from stpd.rl.rl6_runner import (
    Rl6CpuProducer,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6ShardDataset,
    Rl6TrainConfig,
    _cpu_producer_shm_names,
    _live_problem_context,
    _live_step_grouping,
)

_TARGET_FIELDS = ("actions", "old_logp", "advantages", "outcome_classes",
                  "hp_targets", "policy_mask", "terminal_mask", "td_mask",
                  "hp_mask", "noncombat", "outcome_soft", "sample_weights")


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-r18plus-producer")
    return write_fixture_run(root, rows=16, page_size=16, trajectory_rows=4)


def _grouping(dataset: Rl6ShardDataset, indices, *, microbatch=4,
              accumulation=2, step=0, seed=3):
    rows_slice, has_problem, weight = _live_problem_context(
        dataset, indices, problem_replay_weight=2.0, fresh_only=False)
    grouping = _live_step_grouping(
        dataset, indices, rank=0, world_size=1, microbatch=microbatch,
        accumulation=accumulation, seed=seed, step=step, epoch=0,
        fresh_only=False, no_wrap=False, problem_replay_weight=2.0,
        compiled=False, short_scenes=False, batch_rows_slice=rows_slice,
        loss_problem_weight=weight, has_problem_rows=has_problem)
    return grouping, weight


def _producer(dataset, vocabulary, *, microbatch=4) -> Rl6CpuProducer:
    return Rl6CpuProducer(
        vocabulary=vocabulary, advantage=dataset.advantage_config,
        model_config=dataset.model_config, bucket_spec=dataset.bucket_spec,
        microbatch=microbatch, verify_pages=True, require_committed=False)


def _assert_same_batch(expected, actual) -> None:
    for name, value in expected.batch.__dict__.items():
        reference = getattr(actual.batch, name)
        assert (value is None) == (reference is None), name
        if value is not None:
            assert value.dtype == reference.dtype, name
            assert value.shape == reference.shape, name
            assert torch.equal(value, reference), name
    for name in _TARGET_FIELDS:
        value = getattr(expected.targets, name)
        reference = getattr(actual.targets, name)
        assert (value is None) == (reference is None), name
        if value is not None:
            assert value.dtype == reference.dtype, name
            assert value.shape == reference.shape, name
            assert torch.equal(value, reference), name
    assert expected.rows == actual.rows
    assert expected.page_ids == actual.page_ids


def _assert_no_shm_leak(producer: Rl6CpuProducer) -> None:
    names = producer.shm_names
    producer.close()
    assert producer._process is not None
    assert not producer._process.is_alive()
    for name in names:
        assert name not in _cpu_producer_shm_names
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir():
        for name in names:
            assert not Path(shm_dir / name).exists()


def test_cpu_producer_matches_in_process_decode_and_releases_shm(fixture_run):
    dataset = fixture_run.dataset()
    producer = _producer(dataset, fixture_run.vocabulary)
    try:
        indices = dataset.rank_indices(0, 1)
        grouping, weight = _grouping(dataset, indices)
        groups = grouping.groups_at(0)
        assert groups
        expected = [dataset.batch(group) for group in groups]
        job = producer.submit(
            page_paths=dataset._page_paths, new_indices=indices, rank=0,
            world_size=1, seed=3, step=0, epoch=0, round_index=0,
            accumulation=2, problem_replay_weight=2.0,
            loss_problem_weight=weight, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, groups=groups)
        actual = producer.collect(job)
        assert len(actual) == len(expected)
        for reference, produced in zip(expected, actual, strict=True):
            _assert_same_batch(reference, produced)
    finally:
        dataset.close()
        _assert_no_shm_leak(producer)


def test_cpu_producer_handles_empty_poll_and_propagates_child_errors(fixture_run):
    dataset = fixture_run.dataset()
    producer = _producer(dataset, fixture_run.vocabulary)
    try:
        empty = producer.submit(
            page_paths=dataset._page_paths, new_indices=[], rank=0,
            world_size=1, seed=3, step=0, epoch=0, round_index=0,
            accumulation=1, problem_replay_weight=1.0,
            loss_problem_weight=1.0, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, groups=[])
        assert producer.collect(empty) == []

        bad = producer.submit(
            page_paths=["/definitely/not/a/page.p1v3"], new_indices=[0],
            rank=0, world_size=1, seed=3, step=0, epoch=0, round_index=0,
            accumulation=1, problem_replay_weight=1.0,
            loss_problem_weight=1.0, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, groups=[[0]])
        with pytest.raises(runner_mod.Rl6RunnerError) as error:
            producer.collect(bad)
        assert error.value.code == "rl6_cpu_producer_failed"
    finally:
        dataset.close()
        _assert_no_shm_leak(producer)


def test_cpu_producer_kl_skip_releases_slots_then_next_job_steps(fixture_run):
    dataset = fixture_run.dataset()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=4, target_kl=1.0e-12,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=3, learner_cpu_producer=True,
        async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=fixture_run.vocabulary)
    producer = trainer._ensure_cpu_producer()
    assert producer is not None
    try:
        indices = dataset.rank_indices(0, 1)
        grouping, weight = _grouping(dataset, indices)
        groups = grouping.groups_at(0)
        producer_job = producer.submit(
            page_paths=dataset._page_paths, new_indices=indices, rank=0,
            world_size=1, seed=3, step=0, epoch=0, round_index=0,
            accumulation=2, problem_replay_weight=2.0,
            loss_problem_weight=weight, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, groups=groups)
        producer_batches = producer.collect(producer_job)
        biased = [
            replace(
                batch, targets=replace(
                    batch.targets, old_logp=batch.targets.old_logp - 2.0))
            for batch in producer_batches]
        skipped = trainer.step_ppo(biased)
        assert skipped["stepped"] is False
        assert skipped["kl_gate_triggered"] is True
        # The producer ring is already free (collect copies into owned storage),
        # so a fresh job must decode and train normally.
        assert producer._closed is False
        retry_job = producer.submit(
            page_paths=dataset._page_paths, new_indices=indices, rank=0,
            world_size=1, seed=3, step=0, epoch=0, round_index=0,
            accumulation=2, problem_replay_weight=2.0,
            loss_problem_weight=weight, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, groups=groups)
        retry_batches = _consistent_batches(
            trainer, producer.collect(retry_job))
        stepped = trainer.step_ppo(retry_batches)
        assert stepped["stepped"] is True
        assert trainer.optimizer_step == 1
    finally:
        dataset.close()
        names = producer.shm_names
        trainer.close()
        for name in names:
            assert name not in _cpu_producer_shm_names



def _consistent_batches(trainer, batches):
    """Replace sidecar ``old_logp`` with this model's exact log-probability."""
    consistent = []
    for batch in batches:
        with torch.no_grad():
            output = trainer.module(batch.batch)
        logp = output.scores.float().masked_fill(
            ~batch.batch.action_valid, -torch.inf).log_softmax(-1)
        old_logp = logp.gather(1, batch.targets.actions.long()[:, None])[:, 0]
        consistent.append(replace(
            batch, targets=replace(batch.targets, old_logp=old_logp)))
    return consistent


def test_one_rank_producer_step_matches_direct_step(fixture_run):
    dataset = fixture_run.dataset()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=4, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=3, async_publish=False)
    direct = Rl6LiveTrainer(config, vocabulary=fixture_run.vocabulary)
    produced = Rl6LiveTrainer(
        replace(config, learner_cpu_producer=True),
        vocabulary=fixture_run.vocabulary)
    produced.module.load_state_dict(direct.module.state_dict())
    producer = produced._ensure_cpu_producer()
    assert producer is not None
    try:
        indices = dataset.rank_indices(0, 1)
        grouping, weight = _grouping(dataset, indices)
        groups = grouping.groups_at(0)
        direct_batches = _consistent_batches(
            direct, [dataset.batch(group) for group in groups])
        job = producer.submit(
            page_paths=dataset._page_paths, new_indices=indices, rank=0,
            world_size=1, seed=3, step=0, epoch=0, round_index=0,
            accumulation=2, problem_replay_weight=2.0,
            loss_problem_weight=weight, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, groups=groups)
        producer_batches = _consistent_batches(produced, producer.collect(job))
        expected = direct.step_ppo(direct_batches)
        actual = produced.step_ppo(producer_batches)
        assert expected["stepped"] is True and actual["stepped"] is True
        for key in ("loss", "approx_kl", "grad_norm", "clip_frac",
                    "entropy_ratio", "outcome_loss"):
            assert expected[key] == actual[key], key
        for (name, left), (_, right) in zip(
                direct.module.named_parameters(),
                produced.module.named_parameters(), strict=True):
            if left.grad is None or right.grad is None:
                assert left.grad is None and right.grad is None, name
                continue
            assert torch.equal(left.grad, right.grad), name
            assert torch.equal(left, right), name
    finally:
        dataset.close()
        names = producer.shm_names
        direct.close()
        produced.close()
        for name in names:
            assert name not in _cpu_producer_shm_names

def _ddp_worker(rank: int, shard_root: str, init_file: str, vocab_path: str,
                messages) -> None:
    import torch.distributed as dist

    from stpd.p1.v3.vocab import Vocabulary

    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocab_path).read_bytes())
        dataset = Rl6ShardDataset.from_directory(shard_root,
                                                 vocabulary=vocabulary)
        indices = dataset.rank_indices(rank, 2)
        train = Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                               learning_rate=1e-3, head_lr=1e-3)
        common = dict(
            model_arch="mfast_192", train=train, device="cpu", seed=9,
            world_size=2, rank=rank, backend="gloo", grad_accum_steps=2,
            async_publish=False)
        direct_trainer = Rl6LiveTrainer(
            Rl6LiveConfig(**common), vocabulary=vocabulary)
        producer_trainer = Rl6LiveTrainer(
            Rl6LiveConfig(**{**common, "learner_cpu_producer": True}),
            vocabulary=vocabulary)
        producer_trainer.module.load_state_dict(
            direct_trainer.module.state_dict())
        try:
            rows_slice, has_problem, weight = _live_problem_context(
                dataset, indices, problem_replay_weight=2.0, fresh_only=False)
            grouping = _live_step_grouping(
                dataset, indices, rank=rank, world_size=2, microbatch=2,
                accumulation=2, seed=9, step=0, epoch=0, fresh_only=False,
                no_wrap=False, problem_replay_weight=2.0, compiled=False,
                short_scenes=False, batch_rows_slice=rows_slice,
                loss_problem_weight=weight, has_problem_rows=has_problem)
            groups = grouping.groups_at(0)
            direct_batches = [dataset.batch(group) for group in groups]
            producer = producer_trainer._ensure_cpu_producer()
            assert producer is not None
            job = producer.submit(
                page_paths=dataset._page_paths, new_indices=indices, rank=rank,
                world_size=2, seed=9, step=0, epoch=0, round_index=0,
                accumulation=2, problem_replay_weight=2.0,
                loss_problem_weight=weight, fresh_only=False, no_wrap=False,
                compiled=False, short_scenes=False, groups=groups)
            produced_batches = producer.collect(job)
            for reference, produced in zip(direct_batches, produced_batches,
                                           strict=True):
                _assert_same_batch(reference, produced)
            direct = direct_trainer.step_ppo(direct_batches)
            produced = producer_trainer.step_ppo(produced_batches)
            assert direct["stepped"] is True
            assert produced["stepped"] is True
            direct_flat = torch.cat([
                parameter.detach().reshape(-1)
                for parameter in direct_trainer.module.parameters()])
            produced_flat = torch.cat([
                parameter.detach().reshape(-1)
                for parameter in producer_trainer.module.parameters()])
            local_diff = float((direct_flat - produced_flat).abs().max())
            max_diff = torch.tensor([local_diff], dtype=torch.float64)
            dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
            messages.put({
                "rank": rank,
                "error": None,
                "loss_diff": abs(direct["loss"] - produced["loss"]),
                "kl_diff": abs(direct["approx_kl"] - produced["approx_kl"]),
                "grad_norm_diff": abs(direct["grad_norm"]
                                      - produced["grad_norm"]),
                "max_parameter_diff": float(max_diff[0]),
                "groups": [list(group) for group in groups],
                "shm_before_close": list(producer.shm_names),
            })
            producer_names = list(producer.shm_names)
            producer_trainer.close()
            for name in producer_names:
                assert name not in _cpu_producer_shm_names
        finally:
            direct_trainer.close()
            producer_trainer.close()
            dataset.close()
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_cpu_producer_matches_direct_training(tmp_path):
    shard_root = tmp_path / "shards"
    write_fixture_run(shard_root, rows=8, page_size=8, trajectory_rows=4)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((
        Path(__file__).resolve().parents[2]
        / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
    ).read_bytes())
    init_file = tmp_path / "producer-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _ddp_worker,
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
        pytest.fail("two-rank producer equivalence hung")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=60.0))
        except queue.Empty:  # pragma: no cover
            pytest.fail("a DDP rank exited without reporting producer equivalence")
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    for result in results:
        assert result["loss_diff"] < 1.0e-6
        assert result["kl_diff"] < 1.0e-6
        assert result["grad_norm_diff"] < 1.0e-6
        assert result["max_parameter_diff"] < 1.0e-6
        assert result["groups"]
        assert result["shm_before_close"]


def _ddp_live_worker(rank: int, shard_root: str, init_file: str,
                     vocab_path: str, messages) -> None:
    import torch.distributed as dist

    from stpd.p1.v3.vocab import Vocabulary

    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocab_path).read_bytes())
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                                 learning_rate=1e-3, head_lr=1e-3),
            device="cpu", seed=7, world_size=2, rank=rank, backend="gloo",
            grad_accum_steps=2, prefetch_workers=0, async_publish=False,
            learner_cpu_producer=True)
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        try:
            summary = trainer.run_live(
                shard_root=shard_root, vocabulary=vocabulary, steps=2,
                wall_seconds=120.0, poll_seconds=0.01, seed=7,
                fresh_only=True, no_wrap=True)
        finally:
            trainer.close()
        messages.put({
            "rank": rank,
            "error": None,
            "steps": summary["steps"],
            "rows": summary["rows"],
            "global_rows": summary["global_rows"],
            "policy_version": summary["policy_version"],
            "lookahead_ingests": summary["live_shards"]["lookahead_ingests"],
            "learner_cpu_producer": summary["learner_cpu_producer"],
            "shm_leaked": sorted(_cpu_producer_shm_names),
        })
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_run_live_with_cpu_producer(tmp_path):
    vocabulary = _frozen_vocabulary()
    shard_root = tmp_path / "live-producer-shards"
    shard_root.mkdir()
    _write_episode_page(shard_root, "a", [
        _episode_row(trajectory=f"a{index}", step=0, terminal=True, reward=1.0)
        for index in range(4)
    ], vocabulary=vocabulary)
    _write_episode_page(shard_root, "b", [
        _episode_row(trajectory=f"b{index}", step=0, terminal=True, reward=1.0)
        for index in range(4)
    ], vocabulary=vocabulary)
    _write_episode_page(shard_root, "c", [
        _episode_row(trajectory=f"c{index}", step=0, terminal=True, reward=1.0)
        for index in range(4)
    ], vocabulary=vocabulary)
    _write_episode_page(shard_root, "d", [
        _episode_row(trajectory=f"d{index}", step=0, terminal=True, reward=1.0)
        for index in range(4)
    ], vocabulary=vocabulary)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((
        Path(__file__).resolve().parents[2]
        / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
    ).read_bytes())
    init_file = tmp_path / "live-producer-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _ddp_live_worker,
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
        pytest.fail("two-rank run_live with the CPU producer hung")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=60.0))
        except queue.Empty:  # pragma: no cover
            pytest.fail("a DDP rank exited without reporting its producer run")
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    for result in results:
        assert result["steps"] == 2
        assert result["rows"] == 8
        assert result["global_rows"] == 16
        assert result["learner_cpu_producer"] is True
        assert result["lookahead_ingests"] >= 1
        assert result["shm_leaked"] == []
    assert results[0]["policy_version"] == results[1]["policy_version"] == 2
