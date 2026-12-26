"""One local update from confirmed A0 producer pages, including cuts.

The caller binds one raw checkpoint and vocabulary during collection, verifies
delivery and successor snapshots, and increments the version only on success.
The action probability must be the actual log probability at sampling time
(control, temperature one). Never fill it in from the learner.
"""
import math

import numpy as np
import torch

from .collect import BUDGET
from .critic import REWARDS
from .native import Row
from .targets import derive_targets


def _check_rows(page):
    s = page.segment
    if len(page.rows) != len(s.values):
        raise ValueError("page row count differs from segment")
    for i, row in enumerate(page.rows):
        valid = row.inputs.action_valid
        # Sealed rows carry behavior value, while live steps carry HP.
        # The corresponding other column is available only in the segment.
        extra = row.value == s.values[i] if isinstance(row, Row) else row.hp_target == s.hp_target[i]
        if (row.inputs.step_fraction is None or row.inputs.step_fraction.item() != (s.start + i) / BUDGET
                or int(valid.sum()) != s.action_counts[i] or row.combat != s.combat[i]
                or row.reward != s.rewards[i] or not extra):
            raise ValueError("row facts differ from segment")
        if (type(row.action) is not int or not 0 <= row.action < valid.shape[1] or not valid[0, row.action]
                or type(row.logp) is not float or not math.isfinite(row.logp) or row.logp > 0):
            raise ValueError("expected a legal sampled action and its original logp")
    if (s.outcome_class is not None and not isinstance(page.rows[-1], Row)
            and page.rows[-1].outcome_class != s.outcome_class):
        raise ValueError("terminal class differs from committed row")


def _check_boundary(segment, following):
    if segment.outcome_class is not None:
        return
    value = segment.successor_value
    if (value is None or isinstance(value, bool) or segment.successor is None
            or not math.isclose(value, float(np.asarray(segment.successor) @ REWARDS.numpy()), abs_tol=1e-5)):
        raise ValueError("missing or inconsistent successor prediction")
    # Adjacent pages contain two copies of the same recorded prediction,
    # unlike the fresh forward pass whose reduction order can change.
    if following is not None and (
            value != following.values[0]
            or not np.array_equal(segment.successor, following.probabilities[0])):
        raise ValueError("boundary differs from the next segment")


def prepare_segments(pages, version, retention):
    """Consume a list of pages in input order. Group and normalize targets once.

    A page carries version, behavior_retention, rows (Step or Row) and a Segment.
    Segment.episode must identify the actual game across all producers.
    A cut requires both the raw successor distribution and its recorded value.
    """
    if not pages:
        raise ValueError("expected producer pages")
    for page in pages:
        if (type(page.version) is not int or page.version < 0 or page.version != version
                or type(page.behavior_retention) not in (int, float) or page.behavior_retention != retention):
            raise ValueError("behavior version or retention differs from learner")
    segments = [page.segment for page in pages]
    targets = derive_targets(segments, retention, r20_trace=True)
    starts = {(s.episode, s.start): s for s in segments}
    for page in pages:
        _check_rows(page)
        s = page.segment
        _check_boundary(s, starts.get((s.episode, s.start + len(page.rows))))

    values = torch.from_numpy(np.concatenate([s.values for s in segments]))
    probabilities = torch.from_numpy(np.concatenate([s.probabilities for s in segments]))
    rows = [row for page in pages for row in page.rows]
    return rows, targets, (values, probabilities)


def device_for(recipe, *, require_available, rank=0):
    """Cold inspection needs the recipe, only execution needs the device."""
    import os
    name = recipe.get("learner_device", "cpu")
    count = recipe.get("learners", 1)
    if type(count) is not int or type(rank) is not int or not 0 <= rank < count:
        raise ValueError("invalid learner count or rank")
    if name == "cuda":
        if count < 2:
            raise ValueError("use cuda:0 for a single learner")
        if require_available and (not torch.cuda.is_available() or torch.cuda.device_count() < count):
            raise ValueError(f"expected at least {count} visible CUDA devices for {count} learners")
        return torch.device("cuda", rank)
    if name == "cpu":
        return torch.device(name)
    if name not in ("mps", "cuda:0") or count != 1:
        raise ValueError("expected single mps or cuda:0 learner, multiple cuda learners, or CPU workers")
    if require_available:
        if name == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise ValueError("disable PYTORCH_ENABLE_MPS_FALLBACK before starting Python")
        backend = torch.backends.mps if name == "mps" else torch.cuda
        if not backend.is_available():
            raise ValueError(f"learner device unavailable: {name}")
    return torch.device(name)


def _single(actor, critic, device, *args, sampler, **kwargs):
    """Only the coordinator owns Adam, EMA, clipping and the version clock."""
    from copy import deepcopy
    from .objective import accumulate

    if device.type == "cpu":
        return accumulate(actor, critic, *args, sampler=sampler, **kwargs)
    replica = deepcopy(actor).to(device), deepcopy(critic).to(device)
    if sampler:
        sampler = tuple(module.to(device) for module in sampler)
    metrics = accumulate(*replica, *args, sampler=sampler, **kwargs)
    for original, copy in zip((actor, critic), replica):
        for param, source in zip(original.parameters(), copy.parameters(), strict=True):
            param.grad = None if source.grad is None else source.grad.cpu()
    return metrics


def optimize_segments(player, critic, optimizer, pages, *, retention, scheduled=None, cohort=None):
    if scheduled and (scheduled.optimizer is not optimizer or scheduled.step != player.version):
        raise ValueError("schedule differs from learner")
    learner = {*player.actor.parameters(), *critic.parameters()}
    if {p for group in optimizer.param_groups for p in group["params"]} != learner:
        raise ValueError("optimizer bound to a different model")
    from .objective import Loss, apply_gradients
    from .pipeline import admit, behavior, load_sampler, objective_settings

    count, ppo, version = 1, None, player.version
    if cohort is not None:
        directory, request = cohort[:2]
        version = behavior(request)
        ppo = objective_settings(request)
        count = request["recipe"].get("learners", 1)
    rows, targets, recorded = prepare_segments(pages, version, retention)
    optimizer.zero_grad(set_to_none=True)
    if count == 1:
        sampler = load_sampler(directory, request, player.actor, critic) if ppo else None
        recipe = request["recipe"] if cohort else {}
        device = device_for(recipe, require_available=True)
        metrics = _single(player.actor, critic, device, rows, targets, retention, recorded=recorded,
                          ppo=ppo, sampler=sampler, coefficients=Loss.from_recipe(recipe))
    else:
        from .distributed import reduce_gradients
        metrics = reduce_gradients(player.actor, critic, targets, *cohort)
    if ppo is None or admit(metrics, ppo):
        metrics.update(apply_gradients(player.actor, critic, optimizer, scheduled=scheduled))
    else:
        optimizer.zero_grad(set_to_none=True)
    segments = [page.segment for page in pages]
    return dict(metrics, games=len({s.episode for s in segments}), segments=len(segments),
                behavior_version=version)
