"""R18+ microbatch equivalence, large-batch plans and compile-mode plumbing.

An accumulated PPO step must be independent of how the same rows are split into
microbatches: ``8 x 2`` and ``4 x 4`` over 16 rows have identical loss, KL and
parameter gradients.  The same math is what lets the learner use a 4,096-row
microbatch (``4096 x 8`` / ``2048 x 16``) without changing the recipe.
"""
from __future__ import annotations

from unittest import mock

import pytest
import torch
from test_rl6_live_trainer import _config, _consistent_batch, write_fixture_run
from test_rl6_trainer import _split

import stpd.rl.rl6_runner as runner_mod
from stpd.rl.rl6_runner import (
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6RunnerError,
    Rl6TrainConfig,
    _live_step_grouping,
    build_parser,
)
from stpd.rl.rl6_trainer import _pack_float_scalars


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-r18plus-equivalence")
    return write_fixture_run(root, rows=16, page_size=16, trajectory_rows=4)


def _pair(fixture_run, *, large_rows: int = 8, small_rows: int = 4):
    first = Rl6LiveTrainer(
        _config(fixture_run, microbatch_rows=large_rows, target_kl=0.0),
        vocabulary=fixture_run.vocabulary)
    second = Rl6LiveTrainer(
        _config(fixture_run, microbatch_rows=small_rows, target_kl=0.0),
        vocabulary=fixture_run.vocabulary)
    second.module.load_state_dict(first.module.state_dict())
    return first, second


def test_eight_by_two_matches_four_by_four_loss_kl_and_gradients(fixture_run):
    dataset = fixture_run.dataset()
    try:
        large, small = _pair(fixture_run)
        prepared = _consistent_batch(large, dataset, list(range(16)))
        # 16 rows split as 8 x 2 (large microbatch) vs 4 x 4 (classic recipe).
        eight_two = _split(prepared, 2)
        four_four = _split(prepared, 4)
        assert [batch.rows for batch in eight_two] == [8, 8]
        assert [batch.rows for batch in four_four] == [4, 4, 4, 4]

        first = large.step_ppo(eight_two)
        second = small.step_ppo(four_four)
        assert first["stepped"] is True and second["stepped"] is True
        assert first["rows"] == second["rows"] == 16
        assert first["grad_accum_steps"] == 2
        assert second["grad_accum_steps"] == 4
        for key in ("loss", "approx_kl", "grad_norm", "clip_frac",
                    "entropy_ratio", "outcome_loss"):
            assert first[key] == pytest.approx(second[key], rel=1e-5,
                                               abs=1e-7), key
        # Parameter *gradients* are the contract; AdamW legitimately amplifies
        # a ~1e-8 near-zero gradient difference through its epsilon denominator,
        # so comparing post-step parameters would be the wrong assertion.
        for (name, left), (_, right) in zip(
                large.module.named_parameters(),
                small.module.named_parameters(), strict=True):
            if left.grad is None or right.grad is None:
                assert left.grad is None and right.grad is None, name
                continue
            assert torch.allclose(left.grad, right.grad, rtol=1e-4,
                                  atol=1e-5), name
    finally:
        dataset.close()


def test_4096_by_8_plan_is_supported_without_decoding(fixture_run):
    dataset = fixture_run.dataset()
    try:
        cfg = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(dataset_rows=65536, microbatch_rows=4096),
            grad_accum_steps=8, tight_buckets=True, short_scenes=True)
        assert cfg.train.microbatch_rows == 4096
        assert cfg.grad_accum_steps == 8
        assert cfg.train.updates_per_epoch == 16
        indices = [index % len(dataset) for index in range(4096 * 8)]
        grouping = _live_step_grouping(
            dataset, indices, rank=0, world_size=1, microbatch=4096,
            accumulation=8, seed=3, step=0, epoch=0, fresh_only=False,
            no_wrap=False, problem_replay_weight=1.0, compiled=False,
            short_scenes=True)
        assert grouping.rounds == 1
        groups = grouping.groups_at(0)
        assert len(groups) == 8
        assert all(len(group) == 4096 for group in groups)
        # The real trainer accepts the recipe and its compiled static-round path
        # keeps 8 full 4096-row microbatches with no dropped tail.
        trainer = Rl6LiveTrainer(cfg, vocabulary=fixture_run.vocabulary)
        try:
            trainer.compiled = True  # static_full_rounds is compile-gated
            plan = trainer._live_step_plan(
                dataset, indices, step=0, epoch=0, seed=3, fresh_only=True,
                no_wrap=False, batch_rows_slice=None,
                loss_problem_weight=1.0)
            assert plan.use_balanced is True
            assert plan.rounds == 1
            assert plan.dropped_tail_rows == 0
            assert [len(group) for group in plan.groups_at(0)] == [4096] * 8
            # CUDA-only warm-up is a clean no-op on the CPU smoke path.
            assert trainer.warmup_compile() == 0.0
        finally:
            trainer.close()
    finally:
        dataset.close()


def test_compile_mode_is_validated_and_forwarded_to_enable_torch_compile(
        fixture_run):
    calls: list[dict] = []

    def fake_enable(_module, **kwargs):
        calls.append(kwargs)
        return False

    with mock.patch.object(runner_mod, "enable_torch_compile", fake_enable):
        trainer = Rl6LiveTrainer(
            Rl6LiveConfig(
                model_arch="mfast_192",
                train=Rl6TrainConfig(microbatch_rows=2, target_kl=0.0),
                device="cpu", compile_model=True,
                compile_mode="max-autotune-no-cudagraphs"),
            vocabulary=fixture_run.vocabulary)
    assert calls and calls[0]["mode"] == "max-autotune-no-cudagraphs"
    assert trainer.compiled is False
    for mode in ("default", "max-autotune-no-cudagraphs", "reduce-overhead"):
        assert Rl6LiveConfig(compile_mode=mode).compile_mode == mode
    with pytest.raises(Rl6RunnerError) as error:
        Rl6LiveConfig(compile_mode="fast-but-unverified")
    assert error.value.code == "rl6_invalid_compile_mode"


def test_step_telemetry_exposes_granular_overlap_fields(fixture_run):
    dataset = fixture_run.dataset()
    trainer, _ = _pair(fixture_run, large_rows=8, small_rows=4)
    try:
        prepared = _consistent_batch(trainer, dataset, list(range(8)))
        telemetry = trainer.step_ppo(_split(prepared, 2))
        for key in ("pin_ms", "h2d_issue_ms", "gc_pause_ms",
                    "producer_wait_ms", "lookahead_active_during_update",
                    "lookahead_adopted_next", "lookahead_adopted_this_step",
                    "lookahead_adopted_from_previous"):
            assert key in telemetry, key
        assert telemetry["pin_ms"] >= 0.0
        assert telemetry["h2d_issue_ms"] >= 0.0
        assert telemetry["gc_pause_ms"] >= 0.0
    finally:
        dataset.close()


def test_runner_cli_exposes_compile_mode_and_cpu_producer():
    args = build_parser().parse_args(
        ["--compile-mode", "max-autotune-no-cudagraphs",
         "--learner-cpu-producer"])
    assert args.compile_mode == "max-autotune-no-cudagraphs"
    assert args.learner_cpu_producer is True
    default = build_parser().parse_args([])
    assert default.compile_mode == "default"
    assert default.learner_cpu_producer is False


def test_packed_scalars_accepts_already_host_values_without_device_copies():
    packed = _pack_float_scalars({
        "loss": torch.tensor(1.5),
        "approx_kl": 2.5,  # already fetched by the synchronized KL gate
        "grad_norm": torch.tensor(3.0),
        "policy_rows": 4.0,
    })
    assert packed == {"loss": 1.5, "approx_kl": 2.5, "grad_norm": 3.0,
                      "policy_rows": 4.0}
    assert list(packed) == ["loss", "approx_kl", "grad_norm", "policy_rows"]
