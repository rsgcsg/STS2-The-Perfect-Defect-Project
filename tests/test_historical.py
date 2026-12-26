"""Compare both CPU shadow updates independently of gradient reproduction."""
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from spire.learning import historical
from spire.learning.critic import Critic, load_critic
from spire.learning.state import parameters
from spire.library import Library
from spire.players import load_policy
from spire.players.actor import Actor


def test_reordered_same_shape_parameters_are_unsafe(tmp_path):
    actor = Actor()
    base = actor.global_base
    del actor.global_base
    actor.global_base = base
    with pytest.raises(ValueError, match="parameter order"):
        historical.restore_state(tmp_path / "unused", actor, Critic())


@pytest.mark.parametrize("step", [0, 1])
def test_restore_and_compare_recorded_ema(tmp_path, step, monkeypatch):
    if "SPIRE_FEED_LIBRARY" not in os.environ:
        pytest.skip("requires retained R20 CPU trials")
    library = Library(Path(os.environ["SPIRE_FEED_LIBRARY"]))
    name = f"native-8192-step{step + 1}"
    root = tmp_path / name
    library.restore(name, root, expected_sha256=library.read(name)["sha256"],
                    files=["start/checkpoint.safetensors", "start/vocab.json",
                           "checkpoint.safetensors"])
    path = root / "start/checkpoint.safetensors"
    actor = load_policy(path, path.with_name("vocab.json")).actor
    critic = load_critic(path)
    state = historical.restore_state(path, actor, critic)
    assert state.step == step
    assert [g["lr"] for g in state.optimizer.param_groups] == [.0003 * (step + 1) / 64, .0008]
    initial = load_file(path)
    moments = {f"optimizer/{i}/{slot}": value
               for i, (_, p) in enumerate(parameters(actor, critic))
               for slot, value in state.optimizer.state.get(p, {}).items()}
    assert moments.keys() == {k for k in initial if k.startswith("optimizer/")}
    assert all(value.equal(initial[key]) for key, value in moments.items())

    # Substitute the archived post-update weights to isolate the EMA formula.
    final = load_file(root / "checkpoint.safetensors")
    with torch.no_grad():
        for key, p in parameters(actor, critic):
            assert state.ema[key].equal(initial["ema/" + key])
            p.copy_(final["model/" + key])
    assert state.advance_ema(actor, critic) == (step + 1) / (step + 10)
    assert state.step == step + 1
    assert all(value.equal(final["ema/" + key]) for key, value in state.ema.items())
    with pytest.raises(ValueError, match="raw model differs"):
        historical.restore_state(path, actor, critic)

    if step:
        actor = load_policy(path, path.with_name("vocab.json")).actor
        critic = load_critic(path)
        monkeypatch.setattr(historical, "load_file", lambda *a, **kw: initial.copy())
        moment = initial.pop("optimizer/0/exp_avg")
        with pytest.raises(ValueError, match="optimizer/0/exp_avg"):
            historical.restore_state(path, actor, critic)
        initial["optimizer/0/exp_avg"] = moment
        meta = json.loads(initial["__meta__"].numpy().tobytes())
        meta["optimizer"]["param_groups"][0]["params"][:2] = [1, 0]
        initial["__meta__"] = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)
        with pytest.raises(ValueError, match="AdamW groups"):
            historical.restore_state(path, actor, critic)
