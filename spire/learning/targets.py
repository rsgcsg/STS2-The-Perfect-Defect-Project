"""A0 training targets across confirmed rows in one learning batch.

The reader verifies delivery, episode identity, consecutive snapshots and the
successor prediction at each cut. Here a segment is a contiguous run of these
rows. An episode can start mid-game. A later segment in this batch supersedes
an intermediate bootstrap. No traces cross episodes or leave this batch.
"""
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
import torch
from torch import Tensor

from .critic import REWARDS, REWARDS64


@dataclass(frozen=True)
class Segment:
    episode: Hashable  # unique game in the batch, not a seed
    start: int         # zero-based absolute decision index
    values: ArrayLike
    probabilities: ArrayLike  # [rows, 53] behavior predictions
    rewards: ArrayLike
    combat: ArrayLike
    hp_target: ArrayLike
    action_counts: ArrayLike
    # The last segment of a game in this batch must have exactly one.
    outcome_class: int | None = field(default=None, kw_only=True)
    successor: ArrayLike | None = field(default=None, kw_only=True)
    # R20 stores a float32 bootstrap prediction alongside its distribution.
    successor_value: float | None = field(default=None, kw_only=True)  # [53]


@dataclass(frozen=True)
class Targets:
    """All rows in input order. Use each mask with its own loss denominator."""
    advantages: Tensor
    outcome_soft: Tensor
    outcome_advantages: Tensor
    hp_targets: Tensor
    hp_valid: Tensor
    terminal: Tensor
    policy_mask: Tensor


def _traces(rewards, values, combat, gamma, successor):
    """One row per trajectory. Forced actions also advance both traces."""
    result = np.empty_like(values, dtype=np.float64)
    full = local = 0.
    for i in reversed(range(values.shape[1])):
        delta = rewards[:, i] + gamma * successor - values[:, i]
        full = delta + .99 * gamma * full
        local = np.where(combat[:, i], delta + .99 * gamma * local, 0.)
        result[:, i] = np.where(combat[:, i], (full + local) / 2, full)
        successor = values[:, i]
    return result


def normalize(values, active, combat):
    normalized = torch.zeros_like(values)
    for mask in (active & combat, active & ~combat):
        if mask.any():
            group = values[mask if mask.sum() >= 32 else active]
            normalized[mask] = (values[mask] - group.mean()) / group.std(unbiased=False).clamp_min(1e-8)
    return normalized.float()


def _payout(label, reward, table, gamma):
    """Keep the immediate reward, even if the progress class rounds it."""
    if (isinstance(label, bool) or not isinstance(label, (int, np.integer))
            or not 0 <= label <= 50 or not 0 <= reward <= 1):
        raise ValueError("invalid final outcome")
    mass = np.zeros(len(table), dtype=np.float32)
    mass[label] = 1.
    amount = float(table[label])
    if gamma < 1 and reward != amount:
        other = 49 if reward > amount else 0
        share = (reward - amount) / (float(table[other]) - amount)
        mass[label] = 1 - share
        mass[other] = share
    return mass


def _returns(probabilities, gamma, tail, combat, hp, ended):
    soft = np.empty_like(probabilities)
    soft[:, -1] = tail
    # A cut incurs one transition to its successor. A payout is immediate.
    soft[~ended, -1] *= gamma
    soft[~ended, -1, 0] += 1 - gamma
    for i in reversed(range(soft.shape[1] - 1)):
        soft[:, i] = gamma * (.01 * probabilities[:, i+1] + .99 * soft[:, i+1])
        soft[:, i, 0] += 1 - gamma

    # Each combat row shares the final observed HP of its fight. A fight
    # reaching a nonterminal cut has no confirmed final HP anywhere in it.
    last = combat.shape[1] - 1
    ends = np.broadcast_to(np.arange(last + 1), combat.shape).copy()
    ends[:, :-1][combat[:, :-1] & combat[:, 1:]] = last
    ends = np.minimum.accumulate(ends[:, ::-1], axis=1)[:, ::-1]
    valid = ~combat | (ends != last) | ended[:, None]
    return soft, np.take_along_axis(hp, ends, axis=1), valid


def _column(source, shape, kinds, name):
    array = np.asarray(source)
    if array.shape != shape or array.dtype.kind not in kinds or not np.isfinite(array).all():
        raise ValueError(f"invalid {name}")
    return array


def _distribution(source, shape):
    q = _column(source, shape, "fiu", "probabilities").astype(np.float32, copy=False)
    if q.min() < 0 or np.abs(q.sum(axis=-1) - 1.).max() > 1e-5:
        raise ValueError("invalid probability mass")
    return q


def derive_targets(segments: Sequence[Segment], retention: float, *, r20_trace=False) -> Targets:
    """Join pages by episode and decision, then normalize over the whole batch."""
    if not segments or type(retention) not in (float, int) or not 0 < retention <= 1:
        raise ValueError("expected segments and retention in (0, 1]")
    gamma = retention ** .001
    grouped = defaultdict(list)
    columns = []
    size = 0
    for segment in segments:
        if (segment.episode is None or not isinstance(segment.episode, Hashable)
                or isinstance(segment.start, bool) or not isinstance(segment.start, (int, np.integer))
                or segment.start < 0):
            raise ValueError("invalid episode or start")
        values = np.asarray(segment.values)
        if values.ndim != 1 or not values.size:
            raise ValueError("expected nonempty segment")
        n = len(values)
        shape = (n,)
        values = _column(values, shape, "fiu", "values")
        probabilities = _distribution(segment.probabilities, (n, len(REWARDS)))
        rewards = _column(segment.rewards, shape, "fiu", "rewards")
        combat = _column(segment.combat, shape, "b", "combat flags")
        hp = _column(segment.hp_target, shape, "fiu", "hp")
        counts = _column(segment.action_counts, shape, "iu", "action counts")
        if values.min() < 0 or values.max() > 1 or hp.min() < 0 or counts.min() < 1:
            raise ValueError("invalid behavior value, hp or action count")
        if rewards[:-1].any() or (segment.outcome_class is None and rewards[-1] != 0):
            raise ValueError("nonterminal reward")
        if segment.outcome_class is not None and segment.successor is not None:
            raise ValueError("terminal with successor")
        if segment.successor_value is not None and (segment.successor is None
                                                     or not 0 <= segment.successor_value <= 1):
            raise ValueError("invalid successor prediction")
        columns.append((values, probabilities, rewards, combat, hp, counts))
        grouped[segment.episode].append((segment, np.arange(size, size + n)))
        size += n

    values, probabilities, rewards, combat, hp, counts = map(np.concatenate, zip(*columns))
    terminal = np.zeros(size, bool)
    by_length = defaultdict(list)
    for parts in grouped.values():
        parts.sort(key=lambda part: part[0].start)
        for (previous, rows), (current, _) in zip(parts, parts[1:]):
            if previous.outcome_class is not None:
                raise ValueError("rows after terminal")
            if current.start != int(previous.start) + len(rows):
                raise ValueError("overlapping or noncontiguous segments")
        order = np.concatenate([rows for _, rows in parts])
        last = parts[-1][0]
        if last.outcome_class is not None:
            terminal[order[-1]] = True
            tail = _payout(last.outcome_class, float(rewards[order[-1]]), REWARDS, gamma)
        elif last.successor is not None:
            tail = _distribution(last.successor, (len(REWARDS),))
        else:
            raise ValueError("cut requires confirmed successor")
        bootstrap = last.successor_value
        if bootstrap is None:
            bootstrap = 0. if last.outcome_class is not None else float(tail @ REWARDS64.numpy())
        by_length[len(order)].append((order, tail, bootstrap))

    raw = np.empty(size, np.float64)
    soft = np.empty_like(probabilities)
    targets = np.empty(size, np.float32)
    valid = np.empty(size, bool)
    # Equal-length games advance together without padding. Scatter directly
    # back to the original order so callers can index their inputs unchanged.
    for group in by_length.values():
        indices, tail, successor = map(np.stack, zip(*group))
        ended = terminal[indices[:, -1]]
        raw[indices] = _traces(rewards[indices].astype(np.float64), values[indices].astype(np.float64),
                               combat[indices], gamma, successor)
        soft[indices], targets[indices], valid[indices] = _returns(
            probabilities[indices], gamma, tail, combat[indices], hp[indices], ended)
    policy_mask = torch.from_numpy(counts > 1)
    # The R20 producer contract rounds blended traces *before* computing
    # normalization statistics. Local complete-game checkpoints use double.
    if r20_trace:
        raw = raw.astype(np.float32).astype(np.float64)
    advantages = normalize(torch.from_numpy(raw), policy_mask, torch.from_numpy(combat))
    outcome_advantages = np.einsum("ij,j->i", soft - probabilities, REWARDS.numpy())
    return Targets(advantages, torch.from_numpy(soft), torch.from_numpy(outcome_advantages),
                   torch.from_numpy(targets), torch.from_numpy(valid), torch.from_numpy(terminal), policy_mask)
