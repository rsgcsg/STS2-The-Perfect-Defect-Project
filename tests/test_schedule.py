from dataclasses import replace
import os
from pathlib import Path

import pytest
import torch

from spire.learning.online import train, _start
from spire.learning.schedule import Schedule, ScheduledUpdate, parameters
from spire.library import Library

BASE = Schedule(.00015, .0008, 64, .997)


@pytest.mark.parametrize("change", [
    dict(actor_lr=True), dict(critic_lr=float("inf")), dict(warmup_steps=-1),
    dict(warmup_steps=1.5), dict(ema_decay=1.), dict(ema_decay=float("nan")), dict(fused=1)
])
def test_invalid_schedule(change):
    with pytest.raises(ValueError):
        replace(BASE, **change)


def test_schedule_one_joint_clip_and_clock():
    actor = torch.nn.Linear(1, 1, bias=False)
    critic = torch.nn.Linear(1, 1, bias=False)
    optimizer = BASE.optimizer(actor, critic)
    before = {k: p.detach().clone() for k, p in parameters(actor, critic)}
    update = ScheduledUpdate(optimizer, {k: v.clone() for k, v in before.items()}, 0, BASE)
    for i in (1, 2):
        actor.weight.grad = torch.full_like(actor.weight, 3.)
        critic.weight.grad = torch.full_like(critic.weight, 4.)
        actual = update.apply(actor, critic)
        assert actual["grad_norm"] == 5
        assert actor.weight.grad.item() == pytest.approx(.6)
        assert critic.weight.grad.item() == pytest.approx(.8)
        assert actual["lr_actor"] == .00015 * i / 64
        assert actual["lr_head"] == .0008
        assert update.step == i
        assert actual["ema_decay_effective"] == i / (9 + i)
        for k, p in parameters(actor, critic):
            before[k].mul_(i / (9+i)).add_(p.detach(), alpha=1-i / (9+i))
            assert torch.equal(update.ema[k], before[k])
    actor.weight.grad.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        update.apply(actor, critic)
    assert update.step == 2 and optimizer.state[critic.weight]["step"] == 2
    assert BASE.rate(64) == BASE.rate(65) == .00015


@pytest.mark.parametrize("override", [dict(retention=.995), dict(schedule=BASE)])
def test_carry_never_overrides_old_recipe(tmp_path, override):
    out = tmp_path / "never"
    with pytest.raises(ValueError, match="inherits"):
        train(Library(tmp_path / "models", create=True), out, host="unused", seeds=["SEED"],
              carry="once6-1202", rng_seed=1, **override)
    assert not out.exists()


@pytest.mark.parametrize("name,step,fused,retention", [
    ("once6-1202", 1202, True, 1.), ("native-8192-step2", 2, None, .995)])
def test_imports_optimizer_instead_of_resetting_it(tmp_path, name, step, fused, retention):
    if "SPIRE_FEED_LIBRARY" not in os.environ:
        pytest.skip("requires historical checkpoints")
    lib = Library(Path(os.environ["SPIRE_FEED_LIBRARY"]))
    model, critic, recipe, parent, update = _start(lib, tmp_path / "load", None, None, None,
                                                  None, None, None, 1, carry=name)
    assert recipe["origin"]["checkpoint_sha256"] == parent
    assert recipe["action_retention_1000"] == retention
    assert model.version == update.step == step
    assert update.schedule.fused is fused
    assert update.optimizer.param_groups[0]["lr"] == .0003 * min(1., (step + 1) / 64)
    assert len(update.optimizer.state) == 122
    assert all(s["step"].item() == step for s in update.optimizer.state.values())
    assert any(not torch.equal(p, update.ema[k]) for k, p in parameters(model.actor, critic))
