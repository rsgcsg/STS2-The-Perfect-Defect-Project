"""Local A0 experiment. One update over a batch of games or cuts.

Compute both traces and the value distribution before splitting for backprop.
Each term uses its denominator for the entire batch, including the short tail.
"""
from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import torch
from torch.nn import functional as F

from spire.players.batch import CPU_BATCH_SIZE, pack
from .targets import Segment, _payout, _returns, derive_targets


@dataclass(frozen=True)
class Loss:
    """Joint loss multipliers. They do not change observations or rewards."""
    value_coef: float = .2
    terminal_coef: float = .1
    hp_coef: float = .1
    entropy_coef: float = .01
    noncombat_log_barrier_coef: float = .005

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (float, int) or not 0 <= value <= float(np.finfo(np.float32).max):
                raise ValueError(f"expected finite nonnegative FP32 {name}")
            if value and np.float32(value) == 0:
                raise ValueError(f"{name} rounds to zero in FP32")
        if not (self.value_coef or self.terminal_coef or self.hp_coef):
            raise ValueError("joint training requires a critic term")

    @classmethod
    def from_recipe(cls, recipe):
        if "loss" not in recipe:  # fixed coefficients before configurable groups
            return cls()
        values = recipe["loss"]
        if not isinstance(values, dict) or values.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("incomplete or unknown loss coefficients")
        return cls(**values)


def returns(steps, probabilities, rewards, retention):
    """Distribution and HP for one settled game."""
    gamma = retention ** .001
    tail = _payout(steps[-1].outcome_class, steps[-1].reward, rewards, gamma)
    combat = np.array([[s.combat for s in steps]])
    health = np.array([[s.hp_target for s in steps]], dtype=np.float32)
    soft, hp, _ = _returns(probabilities.detach().numpy()[None], gamma, tail[None], combat,
                           health, np.array([True]))
    return torch.from_numpy(soft[0]), torch.from_numpy(hp[0])


def _batches(steps, rank=0, world_size=1, size=CPU_BATCH_SIZE):
    for i in range(rank * size, len(steps), world_size * size):
        block = slice(i, min(i + size, len(steps)))
        yield block, pack([s.inputs for s in steps[block]])


def _ratio(logp, steps):
    device = logp.device
    chosen = logp[torch.arange(len(steps), device=device), torch.tensor([s.action for s in steps], device=device)]
    return chosen - torch.tensor([s.logp for s in steps], device=device)


def _surrogate(error, advantage, active, ppo, totals):
    ratio = error.exp()
    if ppo is None:
        return ratio * advantage
    low, high = 1 - ppo["clip"], 1 + ppo["clip_high"]
    with torch.no_grad():
        if ppo.get("legacy_kl"):
            divergence = (ratio - 1 - error)[active].cpu().double()
        else:
            # Near zero, exp(x) rounds to 1 before the FP32 subtraction.
            x = error[active].cpu().double()
            divergence = torch.expm1(x) - x
        totals["kl_sum"] += float(divergence.sum())
        totals["clipped_low"] += int(((ratio < low) & active).sum())
        totals["clipped_high"] += int(((ratio > high) & active).sum())
    return torch.minimum(ratio * advantage, ratio.clamp(low, high) * advantage)


def _policy(scores, valid, steps, advantage, *, coefficients=Loss(), ppo=None, totals=None, sampled=None):
    device = scores.device
    valid = valid.to(device)
    logp = scores.masked_fill(~valid, -torch.inf).log_softmax(1)
    error = _ratio(logp, steps)
    # Replay the sampler even when the learner has advanced one version.
    reference = error.detach() if sampled is None else _ratio(
        sampled.masked_fill(~valid, -torch.inf).log_softmax(1), steps)
    difference = float(reference.abs().max())
    if not difference <= 1e-4:
        raise ValueError("fresh policy does not reproduce sampled probabilities")
    count = valid.sum(1)
    active = count > 1
    safe = logp.masked_fill(~valid, 0)
    entropy = -(safe * safe.exp()).sum(1) / count.clamp_min(2).log()
    # Preserve the log-softmax gradient at the reporting floor.
    clipped = safe + (safe.detach().clamp_min(-80) - safe.detach())
    barrier = -clipped.sum(1) / count
    combat = torch.tensor([s.combat for s in steps], device=device)
    term = (-_surrogate(error, advantage, active, ppo, totals)
            - coefficients.entropy_coef * entropy
            + coefficients.noncombat_log_barrier_coef * barrier.masked_fill(combat, 0))
    return term[active].sum(), difference


def _outcome(logits, target):
    legal = torch.isfinite(logits)
    if torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("nonfinite outcome predictions")
    weights = target.masked_fill(~legal, 0)
    total = weights.sum(1, keepdim=True)
    if not (total > 0).all():
        raise ValueError("no reachable return target")
    return -(weights / total * logits.log_softmax(1).masked_fill(~legal, 0)).sum(1)


def loss_terms(out, batch, rows, targets, block, *, policy_count, terminal_count, hp_count,
               ppo=None, totals=None, sampled=None, coefficients=Loss()):
    """Reduce one block using the denominators of its entire training batch."""
    # MPS advanced indexing in backward uses nondeterministic index_put.
    # Keep these short masked reductions and their gradients on the host.
    if out.scores.device.type == "mps":
        out = replace(out, scores=out.scores.cpu(), outcome_logits=out.outcome_logits.cpu(), hp=out.hp.cpu())
        if sampled is not None:
            sampled = sampled.cpu()
    device = out.scores.device
    policy, diff = _policy(out.scores, batch.action_valid, rows, targets.advantages[block].to(device),
                           ppo=ppo, totals=totals, sampled=sampled, coefficients=coefficients)
    ce = _outcome(out.outcome_logits, targets.outcome_soft[block].to(device))
    terminal = ce[targets.terminal[block].to(device)].sum() / max(terminal_count, 1)
    valid = targets.hp_valid[block].to(device)
    aux = F.huber_loss(out.hp[valid], targets.hp_targets[block].to(device)[valid], delta=.1, reduction="sum")
    terms = torch.stack([policy / policy_count, ce.sum() / len(targets.terminal),
                         terminal, aux / max(hp_count, 1)])
    loss = terms @ terms.new_tensor([1., coefficients.value_coef, coefficients.terminal_coef,
                                    coefficients.hp_coef])
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    return loss, terms.detach(), diff


def optimize(actor, critic, optimizer, steps, retention):
    return optimize_many(actor, critic, optimizer, [steps], retention)


def optimize_many(actor, critic, optimizer, games, retention):
    """Each game must be settled by the collector and sampled by this policy."""
    from .critic import predict

    if not games or not all(games):
        raise ValueError("expected nonempty games")
    steps = [s for game in games for s in game]
    with torch.no_grad():
        behavior = [predict(actor, critic, batch, retention=retention) for _, batch in _batches(steps)]
        values = torch.cat([x.value for x in behavior]).cpu()
        probabilities = torch.cat([x.probabilities for x in behavior]).cpu()
        segments = []
        start = 0
        for index, game in enumerate(games):
            block = slice(start, start + len(game))
            segments.append(Segment(index, 0, values[block], probabilities[block],
                                    [s.reward for s in game], [s.combat for s in game],
                                    [s.hp_target for s in game], [int(s.inputs.action_valid.sum()) for s in game],
                                    outcome_class=game[-1].outcome_class))
            start = block.stop
        targets = derive_targets(segments, retention)
    return _update(actor, critic, optimizer, steps, targets, retention)


def microbatch_size(device):
    return CPU_BATCH_SIZE if device.type == "cpu" else 64


def accumulate(actor, critic, steps, targets, retention, *, recorded=None, rank=0, world_size=1,
               ppo=None, sampler=None, coefficients=Loss()):
    """Add one rank's gradient contribution from an already validated full batch.

    SUM gradients, counts and loss terms across ranks. MAX the three behavior
    errors. Clear gradients before the first call and discard them on failure.
    """
    from .critic import predict

    if (type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size):
        raise ValueError("invalid rank or world_size")
    device = next(actor.parameters()).device
    size = microbatch_size(device)
    if (world_size - 1) * size >= len(steps):
        raise ValueError("not enough microbatches for every rank")
    if len(steps) != len(targets.terminal):
        raise ValueError("row count differs from targets")
    decisions = int(targets.policy_mask.sum())
    if not decisions:
        raise ValueError("no policy decisions in batch")
    terminals = int(targets.terminal.sum())
    valid_hp = int(targets.hp_valid.sum())
    totals = torch.zeros(4, device=next(actor.parameters()).device)
    rows = policy_rows = terminal_rows = hp_valid_rows = 0
    if sampler is not None and (ppo is None or recorded is None):
        raise ValueError("a separate sampler requires PPO and recorded predictions")
    drift = {} if ppo is None else dict(kl_sum=0., clipped_low=0, clipped_high=0)
    error = value_error = prob_error = 0.
    for block, batch in _batches(steps, rank, world_size, size):
        out = predict(actor, critic, batch, retention=retention)
        checked = out
        if sampler is not None:
            with torch.no_grad():
                checked = predict(*sampler, batch, retention=retention)
        if recorded is not None:
            values, probabilities = recorded
            # Native scalars use double precision on the host. Compare there
            # rather than narrowing the evidence or requiring device FP64.
            dv = float((checked.value.detach().cpu() - values[block]).abs().max())
            dp = float((checked.probabilities.detach().cpu() - probabilities[block]).abs().max())
            if not (dv <= 1e-4 and dp <= 1e-4):
                raise ValueError("fresh critic does not reproduce behavior values or probabilities")
            value_error, prob_error = max(value_error, dv), max(prob_error, dp)
        loss, terms, diff = loss_terms(out, batch, steps[block], targets, block,
                                       policy_count=decisions, terminal_count=terminals, hp_count=valid_hp,
                                       ppo=ppo, totals=drift, coefficients=coefficients,
                                       sampled=checked.scores if sampler else None)
        error = max(error, diff)
        totals += terms.to(totals.device)
        loss.backward()
        rows += block.stop - block.start
        policy_rows += int(targets.policy_mask[block].sum())
        terminal_rows += int(targets.terminal[block].sum())
        hp_valid_rows += int(targets.hp_valid[block].sum())
    return dict(rows=rows, policy_rows=policy_rows, terminal_rows=terminal_rows,
                hp_valid_rows=hp_valid_rows, behavior_logp_max_error=error, **drift,
                behavior_value_max_error=value_error, behavior_probabilities_max_error=prob_error,
                **dict(zip(("policy", "td", "terminal", "hp"), totals.tolist())))


def apply_gradients(actor, critic, optimizer, *, scheduled=None):
    """Clip and step once after all contributions have been summed."""
    if scheduled is not None:
        if scheduled.optimizer is not optimizer:
            raise ValueError("schedule differs from optimizer")
        return scheduled.apply(actor, critic)
    norms = [float(torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True))
             for module in (actor, critic)]
    if not min(norms) > 0:
        raise ValueError("missing actor or critic gradient")
    optimizer.step()
    return dict(actor_norm=norms[0], critic_norm=norms[1])


def _update(actor, critic, optimizer, steps, targets, retention, *, recorded=None, scheduled=None):
    """Accumulate one batch, applying the local clip and optimizer exactly once."""
    optimizer.zero_grad(set_to_none=True)
    metrics = accumulate(actor, critic, steps, targets, retention, recorded=recorded)
    metrics.update(apply_gradients(actor, critic, optimizer, scheduled=scheduled))
    if recorded is None:
        for key in ("terminal_rows", "hp_valid_rows", "behavior_value_max_error",
                    "behavior_probabilities_max_error"):
            del metrics[key]
    return metrics
