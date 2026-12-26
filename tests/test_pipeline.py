"""Do not use a newer model to validate behavior, or average rank means."""
from dataclasses import replace

import pytest
import torch

from spire.learning.distributed import _combine
from spire.learning.multibatch import optimize_segments
from spire.learning.objective import _surrogate
from spire.learning.pipeline import admit, behavior, check_lineage, settings, sha, snapshot
from spire.learning.schedule import parameters
from tests.test_multibatch import trial


def test_asymmetric_surrogate_ignores_forced_rows_in_diagnostics():
    error = torch.tensor([2., 2., .4, .4, 5.]).log().requires_grad_()
    sums = dict(kl_sum=0., clipped_low=0, clipped_high=0)
    active = torch.tensor([True, True, True, True, False])
    result = _surrogate(error, torch.tensor([1., -1., 1., -1., 0.]), active, settings(), sums)
    torch.testing.assert_close(result, torch.tensor([1.26, -2., .4, -.8, 0.]))
    result.sum().backward()
    torch.testing.assert_close(error.grad, torch.tensor([0., -2., .4, 0., 0.]))
    assert sums["clipped_high"] == sums["clipped_low"] == 2
    assert sums["kl_sum"] == pytest.approx(float((error.exp()-1-error)[:4].sum().detach()))


def test_unequal_ranks_share_one_gate():
    from types import SimpleNamespace
    targets = SimpleNamespace(terminal=torch.zeros(10), policy_mask=torch.ones(10), hp_valid=torch.zeros(10))
    base = dict(terminal_rows=0, hp_valid_rows=0, policy=0., td=0., terminal=0., hp=0.,
                behavior_logp_max_error=0., behavior_value_max_error=0.,
                behavior_probabilities_max_error=0., clipped_low=0, clipped_high=0)
    metrics = _combine([dict(base, rows=1, policy_rows=1, kl_sum=.2),
                        dict(base, rows=9, policy_rows=9, kl_sum=0.)], targets)
    assert admit(metrics, settings(target_kl=.02))
    assert metrics["approx_kl"] == .02
    assert not admit(metrics, settings(target_kl=.019))


@pytest.mark.parametrize("kwargs", [dict(clip=0), dict(clip_high=True), dict(target_kl=float("nan"))])
def test_reject_bad_settings(kwargs):
    with pytest.raises(ValueError):
        settings(**kwargs)


def test_sampler_must_be_previous_input():
    req = dict(step=4, behavior_version=2, recipe=dict(pipeline=settings()),
               input_sha256="1"*64, behavior_sha256="2"*64)
    check_lineage(req, dict(step=3, input_sha256="2"*64))
    with pytest.raises(ValueError, match="corresponding"):
        check_lineage(req, dict(step=3, input_sha256="1"*64))
    for version in (0, 1, 4, True):
        with pytest.raises(ValueError):
            behavior(dict(req, behavior_version=version))


def test_lagged_gate_leaves_optimizer_and_parameters_untouched(trial, tmp_path):
    player, critic, opt, a, b, _ = trial
    weights = snapshot(player.actor, critic)
    (tmp_path / "sampler.safetensors").write_bytes(weights)
    optimize_segments(player, critic, opt, [a, b], retention=.995)
    player.version += 1
    current = snapshot(player.actor, critic)
    prior = {k: {name: v.clone() for name, v in state.items()} for k, state in opt.state.items()}
    request = dict(step=5, behavior_version=3, input_sha256=sha(current),
                   behavior_sha256=sha(weights), recipe=dict(pipeline=settings(target_kl=1e-10)))
    cohort = (tmp_path, request, {})
    metrics = optimize_segments(player, critic, opt, [a, b], retention=.995, cohort=cohort)
    assert metrics["kl_gate_triggered"] and metrics["behavior_version"] == 3
    assert current == snapshot(player.actor, critic)
    assert all(p.grad is None for _, p in parameters(player.actor, critic))
    for key, state in opt.state.items():
        for name, value in state.items():
            assert torch.equal(value, prior[key][name])
    b.rows[0] = replace(b.rows[0], logp=-.25)
    with pytest.raises(ValueError, match="sampled probabilities"):
        optimize_segments(player, critic, opt, [a, b], retention=.995, cohort=cohort)
    (tmp_path / "sampler.safetensors").write_bytes(current)
    with pytest.raises(ValueError, match="changed sampler"):
        optimize_segments(player, critic, opt, [a, b], retention=.995, cohort=cohort)


def test_interruption_and_inconsistent_rejection(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from spire.learning import gateway
    from spire.learning.status import _inspect

    sample = dict(step=3, behavior_version=1, seeds=["A", "B"], recipe=dict(pipeline=settings()))
    request = dict(sample, input_sha256="1"*64, parent_sha256="2"*64)
    game = tmp_path / "game"
    game.mkdir()
    (game / "sampling.json").write_text(json.dumps(sample))
    (tmp_path / "request.json").write_text(json.dumps(request))
    page = SimpleNamespace(rows=[1, 2], segment=SimpleNamespace(action_counts=[1, 3]))
    monkeypatch.setattr(gateway, "inspect_group", lambda *_: ([{"confirmed": 2}], [page], {}, {}))
    row, restore = _inspect(tmp_path, 3)
    assert (restore, row["updated"], row["rows"], row["policy_rows"]) == (None, None, 2, 1)
    assert row["parent_sha256"] == request["parent_sha256"]
    metrics = dict(rows=2, policy_rows=1, kl_sum=.1, approx_kl=.1, kl_gate_triggered=True)
    rejected = dict(plan=dict(request, native_files={}, rows=2), updated=False,
                    reason="target_kl", metrics=metrics)
    for change in ({}, dict(approx_kl=0.), dict(kl_gate_triggered=False), dict(policy_rows=2),
                   dict(kl_sum=.001, approx_kl=.001)):
        receipt = dict(rejected, metrics=dict(metrics, **change))
        (tmp_path / "rejected.json").write_text(json.dumps(receipt))
        row, restore = _inspect(tmp_path, 3)
        assert row["rows"] == 2 and restore is None
        if change:
            assert "recording" in row["issues"] and "rejected" not in row
        else:
            assert row["rejected"] == "target_kl" and row["updated"] is False


def test_tiny_kl_keeps_the_quadratic_term_and_preserves_old_replay():
    import math
    from spire.learning.pipeline import KL_MATH, objective_settings

    request = dict(recipe=dict(pipeline=settings(target_kl=1e-9)))
    error = torch.tensor([1e-6, -1e-6, 6.2e-6, 0.])
    active = torch.tensor([True, True, True, False])

    def measured(request):
        totals = dict(kl_sum=0., policy_rows=3, clipped_low=0, clipped_high=0)
        ppo = objective_settings(request)
        _surrogate(error, torch.ones_like(error), active, ppo, totals)
        return totals

    prior = measured(request)
    assert prior["kl_sum"] == float((error.exp() - 1 - error)[active].double().sum())
    current = measured(dict(request, kl_math=KL_MATH))
    expected = sum(math.expm1(x)-x for x in error[active].tolist())
    assert current["kl_sum"] == pytest.approx(expected, abs=1e-20)
    assert admit(current, request["recipe"]["pipeline"])
    assert not admit(current, settings(target_kl=1e-12))
    with pytest.raises(ValueError, match="KL computation"):
        measured(dict(request, kl_math="unknown"))
