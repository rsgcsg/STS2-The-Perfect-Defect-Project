"""Torch-free configuration for the learner loss."""

from __future__ import annotations

import math
from dataclasses import dataclass

from spireagent.json_boundary import BoundaryError

ARM_POLICY_UPDATES = ("normal", "own")
ENTROPY_NORMALIZATIONS = ("nats", "ln_k")
HP_ADVANTAGE_SCOPES = ("combat_ticket", "all_combats")


@dataclass(frozen=True)
class LossConfig:
    clip: float = 0.2
    # Asymmetric upper clip bound (Clip-Higher): 0.0 = symmetric (uses `clip`).
    # When > 0, PPO clips ratio to [1 - clip, 1 + clip_high]. Declarable, omitted at 0.
    clip_high: float = 0.0
    kl_coef: float = 0.02
    anchor_coef: float = 0.5
    max_grad_norm: float = 1.0
    rho_max: float = 1.0
    mode: str = "legacy"
    value_coef: float = 0.0
    entropy_coef: float = 0.0
    # "nats" = unnormalized H(p) in nats (default); "ln_k" = per-row H(p) / ln(K)
    # where K = max(2, legal catalog entries). Declarable, omitted at "nats".
    entropy_normalization: str = "nats"
    gradient_diagnostics: bool = False
    policy_coef: float = 1.0
    terminal_coef: float = 0.1
    hp_coef: float = 0.1
    # c_hp: weight of the per-combat HP score A_hp (format-4 segments), added to the
    # outcome advantage before the one normalisation (fast_source.decode_fast_packet).
    # Units: A_hp (the segment's hp_adv) is in HP points (tens), A_outcome in 0..1
    # reward units, so c_hp is expected around 0.001-0.01. 0 = off; frozen for a run
    # (resume-locked) like every loss key.
    hp_advantage_coef: float = 0.0
    # Which rows get c_hp * A_hp: "combat_ticket" (default, owner: the HP score is for
    # single-combat practice) = only segments whose ticket.end == "combat";
    # "all_combats" (an experiment arm) = every scored combat row, full games included.
    # Frozen for a run like c_hp.
    hp_advantage_scope: str = "combat_ticket"
    # c: a policy row of an exploration arm whose ratio r = p_theta(a) / q(a) is below c
    # takes the gradient c * A * grad log p_theta(a) (both signs of A) instead of the
    # clipped surrogate's (r * A or 0); rows with r >= c are unchanged, and at r = c the two
    # agree for an unclipped row. A rarely sampled action (q >> p, r near 0) then still
    # learns from its advantage. Control-arm rows (and rows without an arm) keep plain
    # clipped PPO, so stale control rows are never floored; a batch with no arm identity
    # is refused. prepared_update only (rl_update refuses c > 0). 0 = off (today's loss
    # exactly); 0 <= c <= 0.5. KL and its stop unchanged.
    explore_ratio_floor: float = 0.0
    # Which policy a row updates (`ARM_POLICY_UPDATES`, owner 2026-11-19; see there):
    # "normal" = the T = 1 policy for every row (today's loss exactly); "own" = each row its
    # own cell's policy. "own" and explore_ratio_floor > 0 are alternatives (refused).
    # prepared_update only; resume-locked like every loss key.
    arm_policy_update: str = "normal"
    # c_mean (#632): adds c_mean * mean over multi-choice policy rows of (the row's mean raw
    # catalog score)^2, in FP32, before any temperature. The softmax ignores a row's common
    # offset, so nothing else holds it; this anchors it at 0 without changing any policy
    # (its gradient is the same for every catalog entry of a row). 0 = off (today's loss
    # exactly). prepared_update only; resume-locked like every loss key, declarable.
    logit_mean_penalty_coef: float = 0.0
    # beta (user 2026-11-24): the noncombat log barrier (`BARRIER_READOUT`): adds -beta * the
    # mean over a learning noncombat policy row's legal catalog of log pi(a|s), T = 1, with
    # the policy term's row weight and denominator. 0 = off (today's loss exactly).
    # prepared_update only; resume-locked like every loss key, declarable.
    noncombat_log_barrier_coef: float = 0.0
    # Forward KL-to-EMA viscous brake (WSD soft cooling): adds ema_kl_coef * mean over
    # learning policy rows of KL(pi_EMA || pi_theta), in FP32, with pi_EMA detached.
    # 0 = off (today's loss exactly); prepared_update only, declarable.
    ema_kl_coef: float = 0.0

    @property
    def effective_clip_high(self) -> float:
        return self.clip if self.clip_high == 0 else self.clip_high

    def __post_init__(self) -> None:
        if self.arm_policy_update not in ARM_POLICY_UPDATES:
            raise BoundaryError("rl_loss", "invalid_PPO_configuration")
        if self.entropy_normalization not in ENTROPY_NORMALIZATIONS:
            raise BoundaryError("rl_loss", "invalid_PPO_configuration")
        if self.arm_policy_update == "own" and self.explore_ratio_floor:
            raise BoundaryError("rl_loss", "arm_policy_update_own_refuses_explore_ratio_floor",
                                "loss.arm_policy_update own refuses loss.explore_ratio_floor > 0")
        if (type(self.gradient_diagnostics) is not bool or self.mode not in {"legacy", "ppo"}
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                       for v in (self.value_coef, self.entropy_coef, self.policy_coef,
                                 self.terminal_coef, self.hp_coef, self.kl_coef, self.anchor_coef,
                                 self.hp_advantage_coef, self.logit_mean_penalty_coef,
                                 self.noncombat_log_barrier_coef, self.ema_kl_coef))
                or type(self.clip) not in (int, float) or not 0 < self.clip <= 1
                or type(self.clip_high) not in (int, float)
                or not math.isfinite(self.clip_high) or not 0 <= self.clip_high <= 1
                or type(self.max_grad_norm) not in (int, float)
                or not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
                or type(self.rho_max) not in (int, float)
                or not math.isfinite(self.rho_max) or self.rho_max <= 0
                or self.hp_advantage_scope not in HP_ADVANTAGE_SCOPES
                or type(self.explore_ratio_floor) not in (int, float)
                or not 0 <= self.explore_ratio_floor <= 0.5):
            raise BoundaryError("rl_loss", "invalid_PPO_configuration")
