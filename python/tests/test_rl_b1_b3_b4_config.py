"""Unit tests for B1 (normalized entropy), B3 (asymmetric clip_high + split), and
B4 (forward KL-to-EMA cooling, EMA warm-start, and anchored resume lr warm-up)."""

from __future__ import annotations

import copy
import functools
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FASTCHAIN_DIR = _REPO_ROOT / "tools" / "friday" / "fastchain"
if str(_FASTCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_FASTCHAIN_DIR))

import pytest
import torch
from rl_actor_test_runtime import isolated_actor_runtime as isolated_actor_runtime

from stpd.p1.execution import MStdExecution
from stpd.p1.model import MStd
from stpd.rl.checkpoint_state import LearningCounters, decode_state, encode_state
from stpd.rl.loss import (
    LossConfig,
    batched_segment_loss,
    prepared_update,
    warmup_learning_rates,
    with_noncombat,
)
from stpd.rl.performance import PerformanceConfig
from stpd.rl import recipe_changes


def _synthetic_loss_inputs(
    *,
    ratios: list[float],
    advantages: list[float],
    valid_widths: list[int],
    noncombat: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    rows = len(ratios)
    width = max(max(valid_widths), 2)
    scores = torch.full((rows, width), -torch.inf, dtype=torch.float32)
    valid = torch.zeros((rows, width), dtype=torch.bool)
    old_probs = torch.zeros((rows, width), dtype=torch.float32)
    actions = torch.zeros((rows,), dtype=torch.long)
    policy_mask = torch.zeros((rows,), dtype=torch.float32)
    for r, (ratio, k) in enumerate(zip(ratios, valid_widths, strict=True)):
        if k > 0:
            valid[r, :k] = True
            # Uniform scores -> p(a=0) = 1/k; choose old_prob = (1/k) / ratio so pi/old = ratio.
            scores[r, :k] = 0.0
            p0 = 1.0 / k
            old_p0 = min(max(p0 / ratio, 1e-6), 1.0 - 1e-6) if k > 1 else 1.0
            old_probs[r, 0] = old_p0
            if k > 1:
                old_probs[r, 1:k] = (1.0 - old_p0) / (k - 1)
                policy_mask[r] = 1.0
        else:
            # All-invalid row (aux/padding): scores all -inf, old_probs dummy 1.0 at index 0.
            old_probs[r, 0] = 1.0
    scores.requires_grad_(True)
    logits = torch.zeros((rows, 51), dtype=torch.float32, requires_grad=True)
    hp = torch.zeros((rows,), dtype=torch.float32, requires_grad=True)
    targets = torch.zeros((rows, 51), dtype=torch.float32)
    targets[:, 0] = 1.0
    tensors: dict[str, torch.Tensor] = {
        "catalog_valid": valid,
        "old_probabilities": old_probs,
        "actions": actions,
        "advantages": torch.tensor(advantages, dtype=torch.float32),
        "policy_mask": policy_mask,
        "outcome_valid": torch.ones((rows, 51), dtype=torch.bool),
        "targets": targets,
        "td_mask": torch.ones((rows,), dtype=torch.float32),
        "terminal_mask": torch.zeros((rows,), dtype=torch.float32),
        "hp_targets": torch.zeros((rows,), dtype=torch.float32),
        "hp_mask": torch.zeros((rows,), dtype=torch.float32),
    }
    if noncombat is not None:
        tensors["noncombat"] = torch.tensor(noncombat, dtype=torch.float32)
    return scores, logits, hp, tensors


def test_b1_normalized_entropy_math_and_nan_safety():
    # Include K=2, K=4, K=8, K=1 (non-policy), and K=0 (all-invalid) rows.
    scores, logits, hp, t = _synthetic_loss_inputs(
        ratios=[1.0, 1.0, 1.0, 1.0, 1.0],
        advantages=[0.0, 0.0, 0.0, 0.0, 0.0],
        valid_widths=[2, 4, 8, 1, 0],
    )
    extra: list[torch.Tensor] = []
    loss_ln, totals_ln, _, valid_ln = batched_segment_loss(
        scores, logits, hp, t,
        clip=0.2, entropy_coef=0.01, entropy_normalization="ln_k",
        value_coef=0.0, terminal_coef=0.0, hp_coef=0.0,
        multi=3, td_rows=5, terminal_rows=0, hp_rows=0,
        extra_totals=extra,
    )
    assert bool(valid_ln.item())
    assert torch.isfinite(loss_ln)
    # On uniform rows of width 2, 4, 8: H(p)/ln(K) == 1.0 for every row.
    assert totals_ln[2].item() == pytest.approx(1.0, abs=1e-6)
    expected_nats = (math.log(2) + math.log(4) + math.log(8)) / 3
    assert extra[0][0].item() == pytest.approx(expected_nats, abs=1e-6)
    assert extra[0][1].item() == pytest.approx(1.0, abs=1e-6)
    loss_ln.backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[3].abs().sum().item() == 0.0
    assert scores.grad[4].abs().sum().item() == 0.0

    # Gradient scaling check: non-uniform row K=8 has 1/ln(8) gradient of raw nats.
    def _grad_for(mode: str) -> torch.Tensor:
        s = torch.tensor([[1.2, 0.3, -0.5, 0.0, -0.2, 0.7, -0.9, 0.1]], requires_grad=True)
        _, lg, h, tt = _synthetic_loss_inputs(ratios=[1.0], advantages=[0.0], valid_widths=[8])
        l, _, _, _ = batched_segment_loss(
            s, lg, h, tt,
            clip=0.2, entropy_coef=0.01, entropy_normalization=mode,
            value_coef=0.0, terminal_coef=0.0, hp_coef=0.0,
            multi=1, td_rows=1, terminal_rows=0, hp_rows=0,
        )
        l.backward()
        return s.grad.detach().clone()

    g_nats = _grad_for("nats")
    g_lnk = _grad_for("ln_k")
    assert torch.allclose(g_lnk, g_nats / math.log(8), atol=1e-6)


def test_b3_asymmetric_clip_high_and_split_diagnostics():
    # Row 0: r=0.75 (below 0.8), A=-1 -> clipped low
    # Row 1: r=1.25 (in (1.2, 1.28]), A=+1 -> clipped under symmetric 0.2, NOT under clip_high=0.28
    # Row 2: r=1.35 (above 1.28), A=+1 -> clipped high under both
    # Row 3: r=1.0, A=+1 -> unclipped
    ratios = [0.75, 1.25, 1.35, 1.0]
    advs = [-1.0, 1.0, 1.0, 1.0]

    def _run(clip_high: float):
        s, lg, h, tt = _synthetic_loss_inputs(ratios=ratios, advantages=advs, valid_widths=[4] * 4)
        rows_diag: list[torch.Tensor] = []
        extra: list[torch.Tensor] = []
        loss, totals, _, _ = batched_segment_loss(
            s, lg, h, tt,
            clip=0.2, clip_high=clip_high, entropy_coef=0.0,
            value_coef=0.0, terminal_coef=0.0, hp_coef=0.0,
            multi=4, td_rows=4, terminal_rows=0, hp_rows=0,
            row_diagnostics=rows_diag, extra_totals=extra,
        )
        loss.backward()
        return totals, extra[0], rows_diag[0], s.grad.detach().clone()

    t_sym, ex_sym, diag_sym, grad_sym = _run(0.0)
    t_hi, ex_hi, diag_hi, grad_hi = _run(0.28)

    # Symmetric 0.2: 1 low (row 0), 2 high (rows 1, 2) -> total clip = 3/4
    assert t_sym[4].item() == pytest.approx(0.75)
    assert ex_sym[2].item() == pytest.approx(0.25)  # clip_low
    assert ex_sym[3].item() == pytest.approx(0.50)  # clip_high
    assert diag_sym[:, 2].tolist() == [1.0, 1.0, 1.0, 0.0]  # outside_clip
    assert diag_sym[:, 3].tolist() == [1.0, 1.0, 1.0, 0.0]  # objective_clipped
    assert grad_sym[1].abs().sum().item() == pytest.approx(0.0, abs=1e-7)

    # Asymmetric clip_high=0.28: 1 low (row 0), 1 high (row 2) -> total clip = 2/4
    assert t_hi[4].item() == pytest.approx(0.50)
    assert ex_hi[2].item() == pytest.approx(0.25)  # clip_low unchanged
    assert ex_hi[3].item() == pytest.approx(0.25)  # clip_high reduced
    assert diag_hi[:, 2].tolist() == [1.0, 0.0, 1.0, 0.0]  # row 1 unclipped
    assert diag_hi[:, 3].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert grad_hi[1].abs().sum().item() > 1e-3  # row 1 now receives positive gradient!


def test_b4_forward_ema_kl_math_and_gradient_direction():
    scores, logits, hp, t = _synthetic_loss_inputs(
        ratios=[1.0, 1.0], advantages=[0.0, 0.0], valid_widths=[3, 4],
    )
    # 1. When EMA matches theta exactly -> KL == 0 and gradient == 0.
    ema_same = scores.detach().log_softmax(-1)
    extra_same: list[torch.Tensor] = []
    loss_same, _, _, valid_same = batched_segment_loss(
        scores, logits, hp, t,
        clip=0.2, entropy_coef=0.0, value_coef=0.0, terminal_coef=0.0, hp_coef=0.0,
        multi=2, td_rows=2, terminal_rows=0, hp_rows=0,
        ema_kl_coef=0.05, ema_logp=ema_same, extra_totals=extra_same,
    )
    assert bool(valid_same.item())
    assert extra_same[0][4].item() == pytest.approx(0.0, abs=1e-7)
    loss_same.backward()
    assert scores.grad.abs().max().item() == pytest.approx(0.0, abs=1e-7)

    # 2. When EMA prefers action 0 over uniform theta -> exact forward KL & gradient (p - q)/multi.
    s2 = torch.tensor([[0.0, 0.0, 0.0, -torch.inf], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    ema_scores = torch.tensor([[2.0, 0.0, 0.0, -torch.inf], [0.0, 1.0, 0.0, 0.0]])
    ema_logp = ema_scores.log_softmax(-1)
    extra_diff: list[torch.Tensor] = []
    loss_diff, _, _, valid_diff = batched_segment_loss(
        s2, logits, hp, t,
        clip=0.2, entropy_coef=0.0, value_coef=0.0, terminal_coef=0.0, hp_coef=0.0,
        multi=2, td_rows=2, terminal_rows=0, hp_rows=0,
        ema_kl_coef=0.1, ema_logp=ema_logp, extra_totals=extra_diff,
    )
    assert bool(valid_diff.item())
    assert extra_diff[0][4].item() > 0.05
    loss_diff.backward()
    p = s2.detach().log_softmax(-1).exp().masked_fill(~t["catalog_valid"], 0)
    q = ema_logp.exp().masked_fill(~t["catalog_valid"], 0)
    expected_grad = 0.1 * (p - q) / 2.0
    assert torch.allclose(s2.grad, expected_grad, atol=1e-6)


def test_warmup_learning_rates_anchored_at_start_updates():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-4}])
    # Resumed at update 122_593 with warmup_start_updates=122_593 and steps=10:
    warmup_learning_rates(opt, (1e-4,), 122_593, 10, start_updates=122_593)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-5)
    warmup_learning_rates(opt, (1e-4,), 122_597, 10, start_updates=122_593)
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-5)
    warmup_learning_rates(opt, (1e-4,), 122_605, 10, start_updates=122_593)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_loss_config_validation_and_declarable_sync():
    import learner_config as fc_lc

    assert set(fc_lc.DECLARABLE) == set(recipe_changes.DECLARABLE)
    for key in ("loss.entropy_normalization", "loss.clip_high", "loss.ema_kl_coef"):
        assert key in recipe_changes.DECLARABLE
        assert key in recipe_changes.RECIPE_DEFAULTS
        assert key in fc_lc.CONFIG_DEFAULTS

    assert LossConfig(entropy_normalization="ln_k", clip_high=0.28, ema_kl_coef=0.02).effective_clip_high == 0.28
    assert LossConfig(clip=0.2, clip_high=0.0).effective_clip_high == 0.2
    with pytest.raises(Exception):
        LossConfig(entropy_normalization="bad")
    with pytest.raises(Exception):
        LossConfig(clip_high=-0.1)
    with pytest.raises(Exception):
        LossConfig(clip_high=1.5)
    with pytest.raises(Exception):
        LossConfig(ema_kl_coef=-0.01)


def test_resume_from_ema_and_ema_kl_end_to_end(tmp_path, monkeypatch):
    """End-to-end SegmentLearner test: resume_from_ema loads EMA into weights+EMA,
    resets Adam, anchors lr warmup at restored updates, computes forward KL-to-EMA,
    and does not re-trigger on a subsequent auto-resume."""
    from test_rl41_w1 import assert_tree, deliver
    from test_rl_declared_recipe_change import continuation, declaration, read_cp, trained_cp
    from stpd.rl.segment_learner import SegmentLearner

    config, io, cp_id, cp = trained_cp(tmp_path, monkeypatch, warmup=10)
    # After 1 real SGD step, weights and EMA differ.
    assert any(not torch.equal(cp.weights[k], cp.ema[k]) for k in cp.weights)

    decl = declaration(
        cp_id,
        lr=(config.lr, 1e-3),
        loss__entropy_coef=(config.loss.entropy_coef, 0.0),
        loss__ema_kl_coef=(0.0, 0.02),
    )
    cooling_cfg = continuation(
        config, cp_id, generation="g-cool-0", declared=decl,
        resume_from_ema=True,
        lr=1e-3,
        **{"loss.entropy_coef": 0.0, "loss.ema_kl_coef": 0.02},
    )
    import test_rl41_w1 as w1
    monkeypatch.setattr(w1, "segment", functools.partial(w1.segment, forced=False))

    owner = SegmentLearner(cooling_cfg, tmp_path / "cool0", io)
    try:
        # 1. Both model weights and EMA start bit-identical to cp.ema (NOT cp.weights).
        assert_tree(owner.model.state_dict(), cp.ema)
        assert_tree(owner.ema, cp.ema)
        assert owner.resumed_from_ema is True
        assert owner.warmup_start_updates == cp.counters.updates == 1
        # 2. Adam state was cleanly reset (empty before first step).
        assert owner.optimizer.state_dict()["state"] == {}
        assert owner.restored_checkpoint["resumed_from_ema"] is True
        assert owner.restored_checkpoint["optimizer_lr"]["applied"][0] == pytest.approx(1e-3 / 10)

        # 3. Run 2 steps with multi-choice rows:
        # step 1 has ema_kl == 0 (weights == ema) and lr == 1e-3 * 1/10;
        # step 2 has ema_kl > 0 (weights moved away from EMA) and lr == 1e-3 * 2/10.
        deliver(owner, actor="a", terminal=True)
        deliver(owner, actor="b", terminal=False)
        assert owner._prepare()
        r1 = owner._step()
        assert r1["stepped"] and r1["multi_rows"] > 0
        assert r1["ema_kl"] == pytest.approx(0.0, abs=1e-6)
        assert r1["lr"] == pytest.approx(1e-3 * 1 / 10)
        assert "policy_catalog_p50" in r1 and "clip_low_fraction" in r1 and "clip_high_fraction" in r1

        r2 = owner._step()
        assert r2["stepped"] and r2["multi_rows"] > 0
        assert r2["ema_kl"] > 0.0
        assert r2["lr"] == pytest.approx(1e-3 * 2 / 10)

        (owner.work / "STOP").touch()
        owner.run()
        rec2, cp2 = read_cp(owner)
    finally:
        owner.close()

    assert cp2.counters.updates == 3
    assert cp2.counters.warmup_start_updates == 1
    assert cp2.optimizer["state"]  # non-empty Adam state persisted

    # 4. Subsequent auto-resume from cp2 with the same config/declaration:
    # resume_from_ema MUST NOT re-trigger; weights, Adam, and warmup_start_updates continue!
    cp2_id = rec2["checkpoint_artifact_id"]
    auto_cfg = replace(
        cooling_cfg,
        resume_checkpoint=cp2_id,
        segments=replace(cooling_cfg.segments, training_generation="g-cool-1"),
    )
    owner2 = SegmentLearner(auto_cfg, tmp_path / "cool1", io)
    try:
        assert owner2.resumed_from_ema is False
        assert owner2.warmup_start_updates == 1
        assert_tree(owner2.model.state_dict(), cp2.weights)
        assert owner2.optimizer.state_dict()["state"]  # Adam preserved!
        # Next update is update index 3 -> elapsed = 3 - 1 = 2 -> scale = 3/10.
        assert owner2.restored_checkpoint["optimizer_lr"]["applied"][0] == pytest.approx(1e-3 * 3 / 10)
    finally:
        owner2.close()


def test_fastchain_profile_knobs_for_b1_b2_b3_b4():
    import run_profile as rp

    knobs = {k: v["value"] for k, v in rp.load_profile(
        _FASTCHAIN_DIR / "rl5-fastchain.toml").items()}
    assert knobs["resume_from_ema"] is False
    # resume_from_ema without declared_changes is refused.
    bad = {**knobs, "resume_from_ema": True, "declared_changes": {}}
    assert any("resume_from_ema" in p for p in rp.cross_problems(bad))
    # B2 optional save_starts keys validate cleanly.
    saves = {
        **knobs["save_starts"],
        "share": 0.5,
        "died_later_weight": 0.5,
        "uses_per_save": 8,
        "greedy_saves": True,
        "greedy_save_share": 0.25,
        "problem_act_mode": "natural",
        "greedy_problem_share": 0.35,
    }
    assert rp._save_starts(saves) is None


@pytest.mark.skipif(os.name != "posix", reason="real spawned SGD ranks")
def test_sgd_process_two_ranks_b1_b3_b4_matches_one_rank(tmp_path, monkeypatch):
    """Spawned SGD child (1-rank vs 2-rank gloo DDP) with B1+B3+B4 enabled:
    weights, EMA, ema_kl, entropy_normalized, and clip_low/high_fraction match across world sizes."""
    import test_rl_sgd_process as sp
    from test_rl_segment_learner import read_cp
    from test_rl_sgd_data_parallel import PARALLEL, close_tree

    orig_config = sp.configuration

    def b134_config(*args, **kwargs):
        cfg, io = orig_config(*args, **kwargs)
        cfg = replace(
            cfg,
            lr=5e-3,
            loss=replace(
                cfg.loss,
                entropy_normalization="ln_k",
                clip_high=0.28,
                ema_kl_coef=0.05,
            ),
        )
        return cfg, io

    monkeypatch.setattr(sp, "configuration", b134_config)
    results = {}
    for world in (1, 2):
        owner, _, _ = sp.terminal_owner(
            tmp_path / f"w{world}", monkeypatch,
            dataplane=PARALLEL if world == 2 else None,
        )
        try:
            events = sp.train(owner, 2)
            owner.checkpoint(final=True)
            _, cp = read_cp(owner)
            results[world] = (cp, events)
        finally:
            owner.close()

    (cp1, ev1), (cp2, ev2) = results[1], results[2]
    assert cp1.counters == cp2.counters
    assert len(ev1) == len(ev2) >= 2
    # Step 2+ has weights diverged from EMA, so ema_kl > 0 and matches across world=1 vs 2.
    assert any(e["ema_kl"] > 0.0 for e in ev1)
    for left, right in zip(ev1, ev2, strict=True):
        assert left["stepped"] == right["stepped"]
        for key in ("entropy", "entropy_nats", "entropy_normalized",
                    "clip_fraction", "clip_low_fraction", "clip_high_fraction", "ema_kl"):
            assert left[key] == pytest.approx(right[key], rel=1e-4, abs=1e-6), key
        assert left["clip_low_fraction"] + left["clip_high_fraction"] == pytest.approx(
            left["clip_fraction"], abs=1e-6)
        assert right["clip_low_fraction"] + right["clip_high_fraction"] == pytest.approx(
            right["clip_fraction"], abs=1e-6)
    close_tree(cp1.ema, cp2.ema)
