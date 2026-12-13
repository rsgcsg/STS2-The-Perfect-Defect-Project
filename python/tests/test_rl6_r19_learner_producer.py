"""R19 learner: one-derive producer lookahead, pooled publication, scene tiers.

The producer-owned lookahead is the fix for the R18+ 209M/h wall: the spawned
child opens/derives the next chunk once, computes the same deterministic plan the
trainer would, and decodes all microbatches on a persistent thread pool.  These
tests pin that the child's plan/batches are bit-identical to the in-process
reference, that the parent never calls ``prepare_ingest`` for this path, that a
KL-rejected snapshot consumes no page, that the Rank-0 publisher reuses pinned
staging, and that the launcher accepts the R19 W=12/spread-job layout.
"""
from __future__ import annotations

import json
import queue
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_rl6_live_trainer import (
    _episode_row,
    _frozen_vocabulary,
    _write_episode_page,
    write_fixture_run,
)

import stpd.rl.rl6_checkpoint as checkpoint_mod
import stpd.rl.rl6_runner as runner_mod
from stpd.p1.rl6_forward import BucketSpec
from stpd.rl.rl6_checkpoint import (
    Rl6Contract,
    Rl6WeightPublisher,
    encode_weights_checkpoint,
)
from stpd.rl.rl6_runner import (
    Rl6CpuProducer,
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6ShardDataset,
    Rl6TrainConfig,
    _cpu_producer_shm_names,
    _live_problem_context,
    _live_step_grouping,
    rl6_missing_warmup_shapes,
    rl6_warmup_shapes,
)

_TARGET_FIELDS = ("actions", "old_logp", "advantages", "outcome_classes",
                  "hp_targets", "policy_mask", "terminal_mask", "td_mask",
                  "hp_mask", "noncombat", "outcome_soft", "sample_weights")


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-r19-producer")
    return write_fixture_run(root, rows=16, page_size=16, trajectory_rows=4)


def _reference(dataset, *, rank=0, world_size=1, microbatch=4, accumulation=2,
               seed=7, step=0, epoch=0, problem_replay_weight=2.0,
               fresh_only=True, no_wrap=False, compiled=False):
    indices = list(range(len(dataset)))
    rows_slice, has_problem, weight = _live_problem_context(
        dataset, indices, problem_replay_weight=problem_replay_weight,
        fresh_only=fresh_only)
    grouping = _live_step_grouping(
        dataset, indices, rank=rank, world_size=world_size,
        microbatch=microbatch, accumulation=accumulation, seed=seed,
        step=step, epoch=epoch, fresh_only=fresh_only, no_wrap=no_wrap,
        problem_replay_weight=problem_replay_weight, compiled=compiled,
        short_scenes=False, batch_rows_slice=rows_slice,
        loss_problem_weight=weight, has_problem_rows=has_problem)
    groups = [list(group) for group in grouping.groups_at(0)]
    batches = [dataset.batch(group, problem_replay_weight=weight)
               for group in groups]
    return grouping, weight, groups, batches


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


@pytest.mark.parametrize("fresh_only", [True, False])
def test_producer_prepare_derives_once_and_matches_reference(fixture_run,
                                                             fresh_only):
    """The child's plan/groups/batches equal the in-process reference exactly."""
    dataset = fixture_run.dataset()
    producer = _producer(dataset, fixture_run.vocabulary)
    try:
        grouping, weight, groups, expected = _reference(
            dataset, fresh_only=fresh_only)
        job = producer.prepare(
            page_paths=dataset._page_paths, rank=0, world_size=1, seed=7,
            step=0, epoch=0, round_index=0, accumulation=2,
            problem_replay_weight=2.0, fresh_only=fresh_only,
            no_wrap=False, compiled=False, short_scenes=False,
            min_new_rows=1)
        produced = producer.collect(job)
        meta = job.meta
        assert meta["new_rows"] == len(dataset)
        # Rank 0 selected only unconsumed paths, so the chunk's rows are all new
        # and equal to ``indices_for_page_ids(all page ids)`` = range(rows).
        assert meta["new_indices"] == list(range(len(dataset)))
        assert meta["page_ids"] == list(dataset.page_ids)
        assert meta["groups"] == groups
        assert meta["rounds"] == grouping.rounds
        assert meta["dropped_tail_rows"] == grouping.dropped_tail_rows
        assert meta["use_balanced"] == grouping.use_balanced
        assert meta["loss_problem_weight"] == pytest.approx(weight)
        assert meta["any_problem_rows"] is True
        # Stage split is real, ordered telemetry rather than one opaque wait.
        for name in ("open_derive_ms", "plan_ms", "decode_ms",
                     "shm_write_ms"):
            assert meta[name] > 0.0, name
        assert len(produced) == len(expected)
        for reference, actual in zip(expected, produced, strict=True):
            _assert_same_batch(reference, actual)
        # A second job on the same chunk reuses the child's derived dataset: the
        # parent never paid a first derive and the child pays no second one.
        again = producer.prepare(
            page_paths=dataset._page_paths, rank=0, world_size=1, seed=7,
            step=0, epoch=0, round_index=0, accumulation=2,
            problem_replay_weight=2.0, fresh_only=fresh_only,
            no_wrap=False, compiled=False, short_scenes=False,
            min_new_rows=1)
        repeated = producer.collect(again)
        assert again.meta["open_derive_ms"] == 0.0
        for reference, actual in zip(expected, repeated, strict=True):
            _assert_same_batch(reference, actual)
    finally:
        dataset.close()
        names = producer.shm_names
        producer.close()
        for name in names:
            assert name not in _cpu_producer_shm_names


def test_producer_lookahead_never_opens_pages_in_the_parent(tmp_path):
    """The trainer's producer prepare replaces ``source.prepare_ingest``."""
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "r19-lookahead"
    root.mkdir()
    for index in range(4):
        _write_episode_page(root, f"p{index}", [
            _episode_row(trajectory=f"p{index}t{row}", step=0,
                         terminal=True, reward=1.0)
            for row in range(4)
        ], vocabulary=vocabulary)
    source = Rl6LiveShardSource(root, vocabulary=vocabulary,
                                require_committed=True)
    source.max_batch_rows = 4
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=5, learner_cpu_producer=True,
        prefetch_workers=0, async_publish=False, grad_accum_steps=2)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    producer = trainer._ensure_cpu_producer(source)
    assert producer is not None

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the parent opened/derived a lookahead page")

    source.prepare_ingest = forbidden  # type: ignore[method-assign]
    try:
        paths = source.select_next_paths()
        assert len(paths) == 1
        prepared = trainer._prepare_producer_ingest(
            source, paths, step=1, epoch=0, seed=5, fresh_only=True,
            no_wrap=True, target_policy_version=1, min_policy_version=0,
            select_ms=0.5, selected_rows=4)
        assert prepared.error is None
        assert prepared.dataset is not None
        assert isinstance(prepared.dataset, runner_mod._Rl6ProducerChunk)
        assert prepared.dataset._materialized is None
        assert prepared.producer_open_derive_ms > 0.0
        assert prepared.producer_decode_ms > 0.0
        assert prepared.producer_shm_write_ms > 0.0
        assert prepared.producer_wait_ms >= (
            prepared.producer_open_derive_ms + prepared.producer_decode_ms
            + prepared.producer_shm_write_ms)
        assert prepared.plan is not None
        assert prepared.plan.rounds == 1

        # A KL-skipped step did not advance the version: the snapshot must be
        # rejected without consuming its page, and a fresh snapshot can then be
        # adopted under the real window.
        prepared.min_policy_version = 1
        dataset, indices = source.adopt_prepared(
            prepared, min_policy_version=0)
        assert indices == []
        assert source.pages_consumed == 0
        assert prepared.dataset._closed is True

        paths = source.select_next_paths()
        retried = trainer._prepare_producer_ingest(
            source, paths, step=1, epoch=0, seed=5, fresh_only=True,
            no_wrap=True, target_policy_version=1, min_policy_version=0,
            select_ms=0.5, selected_rows=4)
        assert retried.error is None
        dataset, indices = source.adopt_prepared(retried,
                                                  min_policy_version=0)
        assert len(indices) == 4
        assert dataset is retried.dataset
        assert source.pages_consumed == 1
        # Adoption only needs the child metadata: no parent derive happened.
        assert retried.dataset._materialized is None
        assert retried.dataset.advantage_stats["rows"] == 4
    finally:
        names = producer.shm_names
        trainer.close()
        source.close()
        for name in names:
            assert name not in _cpu_producer_shm_names


def test_run_live_producer_lookahead_reports_stage_timings(tmp_path):
    vocabulary = _frozen_vocabulary()
    root = tmp_path / "r19-live"
    root.mkdir()
    for index in range(4):
        _write_episode_page(root, f"q{index}", [
            _episode_row(trajectory=f"q{index}t{row}", step=0,
                         terminal=True, reward=1.0)
            for row in range(4)
        ], vocabulary=vocabulary)
    metrics_dir = tmp_path / "r19-metrics"
    metrics_dir.mkdir()
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                             learning_rate=1e-3, head_lr=1e-3),
        device="cpu", seed=5, learner_cpu_producer=True,
        prefetch_workers=0, async_publish=False, grad_accum_steps=2)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    try:
        summary = trainer.run_live(
            shard_root=root, vocabulary=vocabulary, steps=2,
            wall_seconds=120.0, poll_seconds=0.01, seed=5,
            fresh_only=True, no_wrap=True, step_metrics_dir=str(metrics_dir))
    finally:
        trainer.close()
    assert summary["steps"] == 2
    assert summary["learner_cpu_producer"] is True
    assert summary["live_shards"]["lookahead_ingests"] >= 1
    lines = [json.loads(line) for line in
             (metrics_dir / "rl6-steps-rank0.jsonl").read_text().splitlines()]
    adopted = [line for line in lines if line.get("lookahead_ingest")]
    assert adopted
    for line in adopted:
        assert line["producer_open_derive_ms"] > 0.0
        assert line["producer_decode_ms"] > 0.0
        assert line["producer_shm_write_ms"] > 0.0
        assert line["producer_wait_ms"] > 0.0
        assert "producer_copy_ms" in line


def test_three_tier_short_scene_grouping_preserves_rows_and_tail():
    # 4 rows per scene/action shape, deliberately shuffled, one full step.
    shapes = [(96, 32)] * 4 + [(31, 16)] * 4 + [(48, 16)] * 4 + [(40, 32)] * 4
    counts = np.asarray(shapes, dtype=np.int64)
    page = SimpleNamespace(row_count=16, row_shape_counts=lambda: counts)
    dataset = object.__new__(Rl6ShardDataset)
    dataset._pages = [page]
    dataset._arr_page_index = np.zeros(16, dtype=np.int64)
    dataset._arr_page_row = np.arange(16, dtype=np.int64)
    dataset._arr_problem = np.zeros(32, dtype=np.bool_)
    dataset._row_natural_problems = [None] * 32
    dataset.bucket_spec = BucketSpec.tight(short_scenes=True)
    local = [15, 3, 8, 11, 1, 14, 6, 9, 0, 12, 5, 10, 2, 13, 7, 4]
    grouped = dataset.group_short_scenes(local, 16)
    assert sorted(grouped) == sorted(local)
    # Scene tier is the primary key and action<=16 is first inside each tier.
    scenes = [int(counts[index, 0]) for index in grouped]
    assert scenes == [31] * 4 + [48] * 4 + [40] * 4 + [96] * 4
    groups = [grouped[index:index + 4] for index in range(0, 16, 4)]
    for group in groups:
        group_scenes = {int(counts[index, 0]) for index in group}
        assert len(group_scenes) == 1
    # The compiled plan keeps the same dropped tail and row membership.
    grouping = _live_step_grouping(
        dataset, local, rank=0, world_size=1, microbatch=4,
        accumulation=4, seed=1, step=0, epoch=0, fresh_only=True,
        no_wrap=True, problem_replay_weight=1.0, compiled=True,
        short_scenes=True, batch_rows_slice=None, loss_problem_weight=1.0,
        has_problem_rows=False)
    assert grouping.dropped_tail_rows == 0
    flat = [index for group in grouping.groups_at(0) for index in group]
    assert sorted(flat) == sorted(local)
    for group in grouping.groups_at(0):
        group_scenes = sorted({int(counts[index, 0]) for index in group})
        assert not (group_scenes[0] <= 48 and group_scenes[-1] == 96)
    # A short tail is still dropped by the same formula, not by the grouping.
    longer = list(range(20))
    dataset._pages = [SimpleNamespace(row_count=20,
                                      row_shape_counts=lambda: np.asarray(
                                          shapes + [(31, 16)] * 4,
                                          dtype=np.int64))]
    dataset._arr_page_index = np.zeros(20, dtype=np.int64)
    dataset._arr_page_row = np.arange(20, dtype=np.int64)
    dataset._arr_problem = np.zeros(20, dtype=np.bool_)
    dataset._row_natural_problems = [None] * 20
    tail_grouping = _live_step_grouping(
        dataset, longer, rank=0, world_size=1, microbatch=4,
        accumulation=4, seed=1, step=0, epoch=0, fresh_only=True,
        no_wrap=True, problem_replay_weight=1.0, compiled=True,
        short_scenes=True, batch_rows_slice=None, loss_problem_weight=1.0,
        has_problem_rows=False)
    assert tail_grouping.dropped_tail_rows == 4


def test_warmup_shapes_cover_every_short_scene_shape():
    shapes = rl6_warmup_shapes(short_scenes=True)
    assert rl6_missing_warmup_shapes(shapes) == []
    assert {(31, 16), (31, 32), (48, 16), (48, 32),
            (64, 16), (64, 32), (96, 16), (96, 32)} <= set(shapes)
    assert (96, 32) in {shape for shape in shapes}


class _FakeEvent:
    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True


def test_weight_publisher_reuses_pinned_buffers_byte_identically(
        tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_mod.torch.cuda, "Event", _FakeEvent)
    allocations: list[tuple[tuple[int, ...], torch.dtype]] = []

    def allocate(shape, dtype):
        allocations.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype)

    state = {
        "a": torch.arange(8, dtype=torch.float32).reshape(2, 4),
        "b": torch.linspace(0, 1, 12).reshape(3, 4),
        "c": torch.ones(8, dtype=torch.float32).reshape(2, 4),
        "d": torch.arange(6, dtype=torch.int64),
    }
    contract = Rl6Contract(model_arch="mfast_192", vocab_digest="a" * 64)
    publisher = Rl6WeightPublisher(
        tmp_path / "r19-publish", fsync=False, pinned_staging=True,
        pin_allocator=allocate)
    try:
        for version in range(1, 5):
            publisher.publish_weights_async(
                policy_version=version, optimizer_step=version,
                total_rows=version * 8, model_state=state, metrics={},
                contract=contract)
            publisher.flush_async(30.0)
        # Every buffer was allocated exactly once; later steps only refill it.
        assert len(allocations) == len(state)
        assert publisher.pinned_allocations == len(state)
        assert publisher.pinned_reuses == len(state) * 3
        latest = publisher.latest()
        assert latest is not None and latest["policy_version"] == 4
        payload = (publisher.root / latest["checkpoint"]).read_bytes()
        expected = encode_weights_checkpoint(
            model_state=state, model_arch="mfast_192",
            vocab_digest="a" * 64, policy_version=4, optimizer_step=4,
            total_rows=32, metrics={},
            created_unix=float(latest["created_unix"]))
        assert payload == expected
        loaded = publisher.load_latest(expected=contract)
        assert loaded is not None
        for name, tensor in state.items():
            assert torch.equal(loaded.model_state[name], tensor), name
    finally:
        publisher.close()
    assert publisher.pinned_allocations == len(state)


def test_launch_plan_accepts_twelve_workers_and_spread_job(tmp_path):
    import test_rl6_friday_launch as friday

    profile = friday.run_profile.load_profile(friday.PROFILE)
    values = profile["rl6"]["value"]
    values.update({
        "inference_workers": 12,
        "reuse_graph_shapes": False,
        "split_short_entities": 31,
        "c99_split_decode": True,
        "env_spread_job": True,
    })
    site = friday.site_dict(tmp_path)
    plan = friday.rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-r19", runtag="r19")
    assert plan["inference_workers"] == 12
    inference_role = next(role for role in plan["roles"]
                          if role["role"] == friday.rl6_launch.RL6_ROLE_INFERENCE)
    assert len(inference_role["commands"]) == 12
    assert len(plan["inference"]["artifacts"]) == 12
    assert plan["inference"]["r19"] == {
        "reuse_graph_shapes": False, "split_short_entities": 31,
        "c99_split_decode": True, "env_spread_job": True,
    }
    assert "--spread-job" in plan["commands"]["env"]
    env_text = friday.rl6_launch.job_env(plan)
    assert '"env_spread_job":true' in env_text
    assert all(check["ok"] for check in plan["checks"])
    assert friday.rl6_launch.inference_worker_count({"inference_workers": 8}) == 8
    with pytest.raises(friday.rl6_launch.Rl6PlanError):
        friday.rl6_launch.r19_inference_config({"env_spread_job": 1})
    with pytest.raises(friday.rl6_launch.Rl6PlanError):
        friday.rl6_launch.r19_inference_config({"split_short_entities": -1})
    gpu_script = friday.FASTCHAIN.joinpath("gpu.sh").read_text()
    assert '-le 16' in gpu_script


def _ddp_prepare_worker(rank: int, shard_root: str, init_file: str,
                        vocab_path: str, messages) -> None:
    import torch.distributed as dist

    from stpd.p1.v3.vocab import Vocabulary

    producer = None
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
        vocabulary = Vocabulary.loads(Path(vocab_path).read_bytes())
        dataset = Rl6ShardDataset.from_directory(shard_root,
                                                 vocabulary=vocabulary)
        indices = list(range(len(dataset)))
        grouping, weight, groups, direct_batches = _reference(
            dataset, rank=rank, world_size=2, microbatch=2, accumulation=2,
            seed=9, fresh_only=False, problem_replay_weight=2.0)
        producer = Rl6CpuProducer(
            vocabulary=vocabulary, advantage=dataset.advantage_config,
            model_config=dataset.model_config, bucket_spec=dataset.bucket_spec,
            microbatch=2, verify_pages=True, require_committed=False)
        job = producer.prepare(
            page_paths=dataset._page_paths, rank=rank, world_size=2, seed=9,
            step=0, epoch=0, round_index=0, accumulation=2,
            problem_replay_weight=2.0, fresh_only=False, no_wrap=False,
            compiled=False, short_scenes=False, min_new_rows=1)
        produced_batches = producer.collect(job)
        assert job.meta["groups"] == groups
        assert job.meta["new_indices"] == indices
        for reference, produced in zip(direct_batches, produced_batches,
                                       strict=True):
            _assert_same_batch(reference, produced)
        train = Rl6TrainConfig(microbatch_rows=2, target_kl=0.0,
                               learning_rate=1e-3, head_lr=1e-3)
        common = dict(
            model_arch="mfast_192", train=train, device="cpu", seed=9,
            world_size=2, rank=rank, backend="gloo", grad_accum_steps=2,
            async_publish=False)
        direct_trainer = Rl6LiveTrainer(
            Rl6LiveConfig(**common), vocabulary=vocabulary)
        produced_trainer = Rl6LiveTrainer(
            Rl6LiveConfig(**{**common, "learner_cpu_producer": True}),
            vocabulary=vocabulary)
        produced_trainer.module.load_state_dict(
            direct_trainer.module.state_dict())
        try:
            direct = direct_trainer.step_ppo(direct_batches)
            produced = produced_trainer.step_ppo(produced_batches)
            direct_flat = torch.cat([
                parameter.detach().reshape(-1)
                for parameter in direct_trainer.module.parameters()])
            produced_flat = torch.cat([
                parameter.detach().reshape(-1)
                for parameter in produced_trainer.module.parameters()])
            max_diff = torch.tensor(
                [float((direct_flat - produced_flat).abs().max())],
                dtype=torch.float64)
            dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
            messages.put({
                "rank": rank, "error": None,
                "loss_diff": abs(direct["loss"] - produced["loss"]),
                "kl_diff": abs(direct["approx_kl"] - produced["approx_kl"]),
                "grad_norm_diff": abs(direct["grad_norm"]
                                      - produced["grad_norm"]),
                "max_parameter_diff": float(max_diff[0]),
                "groups": groups,
                "shm_before_close": list(producer.shm_names),
            })
        finally:
            direct_trainer.close()
            produced_trainer.close()
        dataset.close()
    except Exception:  # pragma: no cover - reported to the parent process
        messages.put({"rank": rank, "error": traceback.format_exc()})
        raise
    finally:
        if producer is not None:
            producer.close()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_prepare_matches_direct_training(tmp_path):
    shard_root = tmp_path / "r19-ddp"
    write_fixture_run(shard_root, rows=8, page_size=8, trajectory_rows=4)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_bytes((
        Path(__file__).resolve().parents[2]
        / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
    ).read_bytes())
    init_file = tmp_path / "r19-ddp-init"
    init_file.unlink(missing_ok=True)
    context = torch.multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = torch.multiprocessing.start_processes(
        _ddp_prepare_worker,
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
        pytest.fail("two-rank prepare equivalence hung")
    for process in processes:
        process.join(10.0)
    results = []
    for _ in range(2):
        try:
            results.append(messages.get(timeout=60.0))
        except queue.Empty:  # pragma: no cover
            pytest.fail("a DDP rank exited without reporting preparation results")
    errors = [result for result in results if result.get("error")]
    assert errors == [], errors
    for result in results:
        assert result["loss_diff"] < 1.0e-6
        assert result["kl_diff"] < 1.0e-6
        assert result["grad_norm_diff"] < 1.0e-6
        assert result["max_parameter_diff"] < 1.0e-6
        assert result["groups"]
