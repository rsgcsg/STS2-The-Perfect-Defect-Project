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


def test_prepared_precision_syncs_score_head_fp32_to_ema_model():
    """P0 regression: prepared_precision must set and restore score_head_fp32 on ema_model
    so BF16 + score_head_fp32 never creates artificial KL between identical weights."""
    from stpd.rl.performance import prepared_precision
    from test_rl41_w1 import public_vocabulary

    model = MStd(public_vocabulary(), MStdExecution()).eval()
    ema_model = MStd(public_vocabulary(), MStdExecution()).eval()
    ema_model.load_state_dict(model.state_dict(), strict=True)
    # Give the score head a large bias offset (~1000) where BF16 quantization shifts softmax.
    with torch.no_grad():
        model.head[-1].bias.fill_(1024.0)
        ema_model.head[-1].bias.fill_(1024.0)
    assert not model.score_head_fp32 and not ema_model.score_head_fp32
    perf = PerformanceConfig(score_head_fp32=True)
    x = torch.randn(2, 3, model.head[0].in_features)
    with prepared_precision(model, perf, extra_models=(ema_model,)):
        assert model.score_head_fp32 is True
        assert ema_model.score_head_fp32 is True
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16), torch.no_grad():
            s_theta = model.score_actions(x).float()
            s_ema = ema_model.score_actions(x).float()
        assert torch.equal(s_theta, s_ema)
    assert not model.score_head_fp32 and not ema_model.score_head_fp32


def test_ema_warmstart_allows_lr_warmup_declaration_and_default_cp_omits_new_loss_keys(
    tmp_path, monkeypatch
):
    """P1 #1 & P1 #4: EMA warm-start can declare segments.lr_warmup_steps from a 0-warmup CP;
    default-recipe CPs omit default B1/B3/B4 loss keys for backward compatibility."""
    from test_rl_declared_recipe_change import continuation, declaration, read_cp, trained_cp
    from stpd.rl.segment_learner import SegmentLearner

    config, io, cp_id, cp = trained_cp(tmp_path, monkeypatch, warmup=0)
    # Default-recipe CP omits the 3 new loss keys.
    for key in ("entropy_normalization", "clip_high", "ema_kl_coef"):
        assert key not in cp.config["loss"]

    decl = declaration(
        cp_id,
        lr=(config.lr, 1e-4),
        segments__lr_warmup_steps=(0, 200),
        loss__ema_kl_coef=(0.0, 0.02),
    )
    cooling_cfg = continuation(
        config, cp_id, generation="g-ema-wu-0", declared=decl,
        resume_from_ema=True, lr=1e-4,
        **{"segments.lr_warmup_steps": 200, "loss.ema_kl_coef": 0.02},
    )
    owner = SegmentLearner(cooling_cfg, tmp_path / "wu0", io)
    try:
        assert owner.resumed_from_ema is True
        assert owner.warmup_start_updates == 1
        assert "initialized" in owner.restored_checkpoint["optimizer_lr"]
        assert owner.restored_checkpoint["optimizer_lr"]["applied"][0] == pytest.approx(1e-4 / 200)
        (owner.work / "STOP").touch()
        owner.run()
        rec2, cp2 = read_cp(owner)
    finally:
        owner.close()

    # Auto-resume from cp2 validates the same declaration and keeps lr_warmup_steps=200 locked.
    auto_cfg = replace(
        cooling_cfg,
        resume_checkpoint=rec2["checkpoint_artifact_id"],
        segments=replace(cooling_cfg.segments, training_generation="g-ema-wu-1"),
    )
    owner2 = SegmentLearner(auto_cfg, tmp_path / "wu1", io)
    try:
        assert owner2.resumed_from_ema is False
        assert owner2.warmup_start_updates == 1
        assert "restored" in owner2.restored_checkpoint["optimizer_lr"]
    finally:
        owner2.close()


def test_legacy_toml_without_resume_from_ema_loads_cleanly_and_own_arm_all_invalid_row_is_finite(
    tmp_path
):
    """P1 #4 (legacy TOML) & P2 #1 (all-invalid row with arm_sampling)."""
    import run_profile as rp

    raw_toml = (_FASTCHAIN_DIR / "rl5-fastchain.toml").read_text()
    # Strip the resume_from_ema block to simulate a parent-commit TOML.
    stripped = "\n".join(
        line for line in raw_toml.splitlines()
        if not line.strip().startswith("resume_from_ema =")
    )
    legacy = tmp_path / "legacy.toml"
    legacy.write_text(stripped)
    loaded = rp.load_profile(legacy)
    assert loaded["resume_from_ema"]["value"] is False

    # All-invalid row with arm_sampling (arm_policy_update="own") must stay finite.
    scores = torch.tensor([[1.0, 2.0, 0.0], [0.5, -0.5, 0.0]], requires_grad=True)
    logits = torch.zeros(2, 4, requires_grad=True)
    hp = torch.zeros(2, requires_grad=True)
    tensors = {
        "catalog_valid": torch.tensor([[True, True, False], [False, False, False]]),
        "actions": torch.tensor([0, 0]),
        "old_probabilities": torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]),
        "advantages": torch.tensor([1.0, 0.0]),
        "policy_mask": torch.tensor([1.0, 0.0]),
        "arm_sampling": torch.tensor([[1.5, 0.05], [1.5, 0.05]]),
        "outcome_valid": torch.ones(2, 4, dtype=torch.bool),
        "targets": torch.full((2, 4), 0.25),
        "td_mask": torch.ones(2),
        "terminal_mask": torch.zeros(2),
        "hp_targets": torch.zeros(2),
        "hp_mask": torch.zeros(2),
    }
    loss, partial, _, valid = batched_segment_loss(
        scores, logits, hp, tensors,
        clip=0.2, entropy_coef=0.0, value_coef=0.2,
        terminal_coef=0.0, hp_coef=0.0,
        multi=1, td_rows=2, terminal_rows=0, hp_rows=0,
    )
    assert bool(valid) and torch.isfinite(loss) and torch.isfinite(partial).all()


def test_offline_step_replay_supports_ema_kl_coef(tmp_path):
    """P1 #3: offline_step.replay() reloads dumped EMA weights when ema_kl_coef > 0."""
    from stpd.p1.export import input_spec, runtime_projection
    from stpd.rl import offline_step
    from test_rl41_w1 import public_vocabulary, ready, segment

    exec_cfg = MStdExecution(implementation="experimental-packed-v1")
    model = MStd(public_vocabulary(), exec_cfg).eval()
    model.enable_rl4_heads(0)
    ema_model = MStd(public_vocabulary(), exec_cfg).eval()
    ema_model.enable_rl4_heads(0)
    ema_model.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        for p in model.head.parameters():
            p.add_(0.05)
    opt = torch.optim.AdamW(
        [{"params": [p for n, p in model.named_parameters() if not n.startswith("rl4_heads.")], "lr": 1e-4},
         {"params": list(model.rl4_heads.parameters()), "lr": 1e-4}]
    )
    mb = ready(model, [segment(model, rows=2, forced=False)]).minibatches[0]
    value = {
        "construction": {
            "vocabulary": model.vocabulary,
            "architecture": model.architecture,
            "input_spec": input_spec(model.vocabulary, runtime_projection(model.vocabulary)),
            "compiler_identity": {},
            "adapter": {},
            "numerical": {
                "model_size": model.model_size,
                "execution": {"implementation": "experimental-packed-v1",
                              "microbatch_size": 16,
                              "scene_attention_area": 67108864,
                              "text_attention_area": 67108864},
            },
            "text_digest": "",
        },
        "weights": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "ema": {k: v.detach().clone() for k, v in ema_model.state_dict().items()},
        "optimizer": copy.deepcopy(opt.state_dict()),
        "loss": {"mode": "ppo", "value_coef": 0.2, "entropy_coef": 0.0, "ema_kl_coef": 0.05},
        "performance": {"deduplicate_text": True},
        "target_kl": 1.0,
        "diagnostics": False,
    }
    _, _, res = offline_step.replay(value, mb, device="cpu")
    assert res["stepped"] and res["ema_kl"] > 0.0


def test_ema_forward_skips_value_only_groups_and_passes_compiled_ema_kernels(monkeypatch):
    """B4 speedup: ema_model skips value-only groups (group.policy == False), passes
    compile_rows=performance.prepared_compile, and strips backward-only 'embed' kernel."""
    from stpd.rl.batch_preparation import assemble, prepare_group
    from stpd.rl.prepared_batch import AuxiliaryFrame, AuxiliarySelection
    from test_rl41_w1 import public_vocabulary, request, segment, source

    exec_cfg = MStdExecution(implementation="experimental-packed-v1")
    model = MStd(public_vocabulary(), exec_cfg).eval()
    model.enable_rl4_heads(0)
    ema_model = MStd(public_vocabulary(), exec_cfg).eval()
    ema_model.enable_rl4_heads(0)
    ema_model.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        for p in model.head.parameters():
            p.add_(0.05)

    # Build a minibatch with 1 policy=True group (2 rows) and 1 policy=False value-only group (1 row).
    seg = segment(model, rows=2, forced=False)
    src = source(model, seg)
    aux_ref = {**src.row_refs[0], "segment_id": "other-seg"}
    req = replace(
        request([seg], auxiliary=(AuxiliarySelection(aux_ref, "hp", 0.5, 0, 1),)),
        auxiliary_minibatches=(0,),
    )
    aux = (AuxiliaryFrame(aux_ref, src.frames[0], 3),)
    batch = assemble(
        req,
        (src,),
        microbatch_size=2,
        deduplicate_text=True,
        auxiliary_frames=aux,
        prepared_layout="rows-v2",
    )
    mb0 = batch.minibatches[0]
    val_group = prepare_group(
        [src.frames[0]], (2,), False, torch.tensor([3]),
        deduplicate_text=True, layout="rows-v2",
    )
    mb = replace(mb0, groups=(mb0.groups[0], val_group))
    policy_groups = [g for g in mb.groups if g.policy]
    value_only_groups = [g for g in mb.groups if not g.policy]
    assert len(policy_groups) == 1 and len(value_only_groups) == 1

    ema_calls: list[tuple[bool, bool, str]] = []
    orig_ema_fwd = ema_model.forward_prepared_rl4

    def spy_ema_fwd(group, *, compile_rows=False, kernels="", **kwargs):
        ema_calls.append((bool(group.policy), bool(compile_rows), str(kernels)))
        # Run eager on CPU to verify values without slow CPU dynamo compile.
        return orig_ema_fwd(group, compile_rows=False, kernels="", **kwargs)

    orig_model_fwd = model.forward_prepared_rl4

    def spy_model_fwd(group, *, compile_rows=False, kernels="", **kwargs):
        return orig_model_fwd(group, compile_rows=False, kernels="", **kwargs)

    monkeypatch.setattr(ema_model, "forward_prepared_rl4", spy_ema_fwd)
    monkeypatch.setattr(model, "forward_prepared_rl4", spy_model_fwd)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    perf = PerformanceConfig(
        prepared_forward="rows-v2",
        prepared_compile=True,
        prepared_kernels="cross+embed+heads+nodes+residual",
        deduplicate_text=True,
    )
    res = prepared_update(
        model, opt, mb,
        config=LossConfig(mode="ppo", value_coef=0.2, entropy_coef=0.0, ema_kl_coef=0.02),
        performance=perf,
        target_kl=1.0,
        ema_model=ema_model,
    )
    assert res["stepped"] and res["ema_kl"] > 0.0
    assert len(ema_calls) == len(policy_groups)
    assert all(is_pol is True for is_pol, _, _ in ema_calls)
    assert all(compiled is True for _, compiled, _ in ema_calls)
    assert all(k == "cross+heads+nodes+residual" for _, _, k in ema_calls)


def test_cooling_v21_scheduled_learning_rates_time_and_steps():
    """Cooling v2.1: actor lr holds plateau through start_fraction then decays linearly to
    min_ratio, while critic head_lr stays decoupled by default (and both warm up together)."""
    from stpd.rl.loss import scheduled_learning_rates

    base = (5e-5, 1e-4)
    # Time-controlled across arbitrary duration (e.g., 3h = 10800s), plateau 60%, tail 40% -> 0.1x.
    # During warmup (step 0 of 10): both groups scale by 0.1.
    r0 = scheduled_learning_rates(
        base, updates=0, warmup_steps=10, decay_mode="time",
        decay_start_fraction=0.6, decay_min_ratio=0.1,
        decay_seconds=10800.0, elapsed_seconds=0.0,
    )
    assert r0 == pytest.approx((5e-6, 1e-5))

    # Mid-plateau (elapsed = 60% of 3h): full base rates on both actor and critic.
    r_plat = scheduled_learning_rates(
        base, updates=100, warmup_steps=10, decay_mode="time",
        decay_start_fraction=0.6, decay_min_ratio=0.1,
        decay_seconds=10800.0, elapsed_seconds=6480.0,
    )
    assert r_plat == pytest.approx((5e-5, 1e-4))

    # Halfway through tail (elapsed = 80% of 3h -> tail=0.5 -> scale=0.55): actor decays, head stays!
    r_mid = scheduled_learning_rates(
        base, updates=500, warmup_steps=10, decay_mode="time",
        decay_start_fraction=0.6, decay_min_ratio=0.1,
        decay_seconds=10800.0, elapsed_seconds=8640.0,
    )
    assert r_mid == pytest.approx((5e-5 * 0.55, 1e-4))

    # End of window (elapsed >= 100%): actor hits min_ratio (5e-6), critic remains 1e-4.
    r_end = scheduled_learning_rates(
        base, updates=900, warmup_steps=10, decay_mode="time",
        decay_start_fraction=0.6, decay_min_ratio=0.1,
        decay_seconds=10800.0, elapsed_seconds=12000.0,
    )
    assert r_end == pytest.approx((5e-6, 1e-4))

    # Explicit opt-in decay_head=True decays both groups together.
    r_both = scheduled_learning_rates(
        base, updates=900, warmup_steps=10, decay_mode="time",
        decay_start_fraction=0.6, decay_min_ratio=0.1,
        decay_seconds=10800.0, elapsed_seconds=10800.0, decay_head=True,
    )
    assert r_both == pytest.approx((5e-6, 1e-5))

    # Step-controlled mode anchored at start_updates (e.g. continuation from update 127804).
    r_step = scheduled_learning_rates(
        base, updates=127804 + 2080, warmup_steps=200, start_updates=127804,
        decay_mode="steps", decay_start_fraction=0.6, decay_min_ratio=0.1,
        decay_steps=2600,
    )
    # progress = 2080 / 2600 = 0.80 -> tail = 0.5 -> actor scale = 0.55, head = 1.0.
    assert r_step == pytest.approx((5e-5 * 0.55, 1e-4))


def test_cooling_v21_segment_config_validation_and_recipe_compat():
    from dataclasses import asdict
    import learner_config as lc
    from stpd.rl.recipe_changes import DECLARABLE, RECIPE_DEFAULTS
    from stpd.rl.segment_learner import _resume_config
    from stpd.rl.segments import SegmentConfig

    # Fastchain and learner DECLARABLE remain pinned in sync.
    assert set(lc.DECLARABLE) == set(DECLARABLE)
    for key in (
        "segments.lr_decay_mode", "segments.lr_decay_start_fraction",
        "segments.lr_decay_min_ratio", "segments.lr_decay_seconds",
        "segments.lr_decay_steps", "segments.lr_decay_head",
    ):
        assert key in DECLARABLE
        assert lc.CONFIG_DEFAULTS[key] == RECIPE_DEFAULTS[key]

    # Invalid configurations fail fast.
    with pytest.raises(ValueError, match="invalid_segment_configuration"):
        SegmentConfig(lr_decay_mode="cosine")
    with pytest.raises(ValueError, match="invalid_segment_configuration"):
        SegmentConfig(lr_decay_mode="steps", lr_decay_steps=0)
    with pytest.raises(ValueError, match="invalid_segment_configuration"):
        SegmentConfig(lr_decay_start_fraction=1.0)
    with pytest.raises(ValueError, match="invalid_segment_configuration"):
        SegmentConfig(lr_decay_min_ratio=-0.1)

    # Default (lr_decay_mode="none") omits all lr_decay_* keys from _resume_config.
    base_cfg = {"segments": asdict(SegmentConfig()), "loss": asdict(LossConfig())}
    cleaned = _resume_config(base_cfg)
    for k in ("lr_decay_mode", "lr_decay_start_fraction", "lr_decay_min_ratio",
              "lr_decay_seconds", "lr_decay_steps", "lr_decay_head"):
        assert k not in cleaned["segments"]


def test_cooling_v21_time_mode_inherits_budget_and_persists_across_resume(tmp_path, monkeypatch):
    """Time-based cooling inherits operating_budget.total_seconds automatically, fails fast
    without a horizon, and resumes smoothly from persisted consumed_seconds."""
    from stpd.rl.segment_learner import SegmentLearner
    from test_rl_declared_recipe_change import trained_cp

    base_cfg, io, _, _ = trained_cp(tmp_path, monkeypatch, warmup=0)

    # 1. Fail fast if mode="time" has neither lr_decay_seconds nor operating_budget.
    bad_cfg = replace(
        base_cfg,
        operating_budget=None,
        segments=replace(base_cfg.segments, lr_decay_mode="time", lr_decay_seconds=0.0),
    )
    with pytest.raises(ValueError, match="lr_decay_time_requires_seconds_or_operating_budget"):
        SegmentLearner(bad_cfg, tmp_path / "bad", io)

    # 2. Auto-inherit operating_budget.total_seconds (arbitrary 4h = 14400s) and resume at 80%.
    budget = {"id": "cool-4h", "total_seconds": 14400.0, "consumed_seconds": 11520.0}
    cool_cfg = replace(
        base_cfg,
        run="cool-time-run",
        lr=5e-5,
        operating_budget=budget,
        segments=replace(
            base_cfg.segments,
            head_lr=1e-4,
            lr_warmup_steps=0,
            lr_decay_mode="time",
            lr_decay_start_fraction=0.6,
            lr_decay_min_ratio=0.1,
            lr_decay_seconds=0.0,
        ),
    )
    owner = SegmentLearner(cool_cfg, tmp_path / "cool_time", io)
    try:
        assert owner.lr_decay_seconds == pytest.approx(14400.0)
        assert owner._training_elapsed_seconds() == pytest.approx(11520.0)
        # At 11520 / 14400 = 80% -> halfway through tail -> actor = 5e-5 * 0.55, head = 1e-4.
        rates = scheduled_learning_rates_from_owner(owner)
        assert rates == pytest.approx((5e-5 * 0.55, 1e-4))
    finally:
        owner.close()


def scheduled_learning_rates_from_owner(owner: SegmentLearner) -> tuple[float, ...]:
    from stpd.rl.loss import scheduled_learning_rates

    return scheduled_learning_rates(
        (owner.config.lr, owner.settings.head_lr),
        owner.updates,
        owner.settings.lr_warmup_steps,
        **owner._lr_schedule_kwargs(),
    )
