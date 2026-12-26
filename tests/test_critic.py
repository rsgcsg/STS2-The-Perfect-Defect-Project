"""Control-arm MFast predictions and optional training-only public progress."""
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from spire.learning.critic import Critic, REWARDS, load_critic, predict
from spire.p1 import Vocabulary
from spire.players.actor import Actor
from spire.players.batch import pack
from spire.players.features import prepare
from tests.test_actor_features import project
from tests.test_player import FRAME, VOCAB


@pytest.fixture
def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        actor, critic = Actor(), Critic()
    return actor, critic


def observation(actor, floor=17, bosses=0, *, step=5):
    row = prepare(FRAME, Vocabulary.loads(VOCAB), actor.config, step=step, budget=8192,
                  include_progress=True)
    row.global_nums[0, 4] = row.floor[0] = floor
    row.global_mask[0, 4:6] = 1
    row.bosses_cleared[0] = bosses
    return row


def test_progress_is_independent_of_floor_and_roster(models):
    actor, critic = models
    row = prepare(FRAME, Vocabulary.loads(VOCAB), actor.config, step=1, budget=8192)
    assert row.floor is row.ascension is row.bosses_cleared is None
    with pytest.raises(ValueError, match="progress"):
        predict(actor, critic, row, retention=.995)
    c = project("$.run.boss_clearance.count", run=dict(floor_state=[2], floor=[17]),
                extensions=dict(field_ref=[1], dtype=[1], value=[1]))
    assert (c.floor, c.ascension, c.bosses_cleared) == (17, 0, 1)
    row = observation(actor)
    for bad in (dict(floor=torch.tensor([18])), dict(bosses_cleared=torch.tensor([4])),
                dict(ascension=torch.tensor([1])), dict(floor=torch.tensor([17.]))):
        with pytest.raises(ValueError, match="progress"):
            predict(actor, critic, replace(row, **bad), retention=.995)
    for bad in (0, 1.1, True, float("nan")):
        with pytest.raises(ValueError, match="retention"):
            predict(actor, critic, row, retention=bad)


@torch.no_grad()
def test_mask_and_discounted_zero_return(models):
    actor, critic = models
    batch = pack([observation(actor, 17), observation(actor, 17, 1),
                   observation(actor, 35, 1), observation(actor, 35, 2),
                   observation(actor, 49, 3), observation(actor, 49, 3, step=0)])
    plain = predict(actor, critic, batch, retention=1)
    legal = plain.outcome_logits.isfinite()
    assert legal[0, 17] and not legal[1, 17] and legal[1, 18]
    assert legal[2, 50] and not legal[3, 50]
    assert legal[4, 48] and not legal[5, 48]
    assert legal[:, 49].all() and not legal[:, 51:].any()
    assert not legal[:, 0].any()
    assert plain.value[4].item() == pytest.approx((.7 + 1.) / 2)
    assert plain.value[5].item() == 1
    assert REWARDS[25].item() == pytest.approx(.23563367)
    assert REWARDS[50].item() == pytest.approx(.5 * (35 / 48) ** 2 + .1)
    discounted = predict(actor, critic, batch, retention=.995)
    zero = torch.sigmoid(torch.tensor(-8.))
    torch.testing.assert_close(discounted.probabilities[:, 0], zero.expand(6))
    torch.testing.assert_close(discounted.value, plain.value * (1 - zero))
    torch.testing.assert_close(discounted.scores, plain.scores)
    assert torch.isneginf(plain.scores[~batch.action_valid]).all()
    assert torch.equal(plain.scores[batch.action_valid], actor(batch)[batch.action_valid])


def test_single_scene_supports_joint_training_and_raw_roundtrip(models, tmp_path):
    actor, critic = models
    row = observation(actor)
    with torch.no_grad():
        critic.value_config_input.weight.fill_(7.)
        critic.hp.mlp[-1].bias.fill_(31.)
        critic.outcome.mlp[-1].weight[49].fill_(.01)
    path = tmp_path / "checkpoint.safetensors"
    state = {"model/outcome_hp." + k: v for k, v in critic.state_dict().items()}
    save_file(state, path)
    loaded = load_critic(path)
    assert torch.equal(loaded.value_config_input.weight, critic.value_config_input.weight)
    calls = []
    hook = actor.layers[0].register_forward_hook(lambda *_: calls.append(1))
    pred = predict(actor, loaded, row, retention=.995)
    hook.remove()
    assert calls == [1]
    assert pred.hp.item() == 31.
    loss = pred.scores[0, 0] - pred.outcome_logits.log_softmax(1)[0, 49] + pred.hp[0]
    loss.backward()
    for param in (actor.global_base, actor.score_head[-1].weight,
                  loaded.outcome.query, loaded.hp.mlp[-1].weight):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    assert loaded.value_config_input.weight.grad is None
    state["model/outcome_hp.hp.query"].fill_(float("nan"))
    save_file(state, path)
    with pytest.raises(ValueError, match="invalid critic tensor"):
        load_critic(path)
    del state["model/outcome_hp.hp.query"]
    save_file(state, path)
    with pytest.raises(ValueError, match="incomplete"):
        load_critic(path)
