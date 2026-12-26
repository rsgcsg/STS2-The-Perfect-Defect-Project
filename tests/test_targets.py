"""Behavior predictions, confirmed cuts, cross-page credit and mixed games."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from spire.learning.collect import Step
from spire.learning.critic import Critic, predict
from spire.learning.objective import optimize_many
from spire.learning.targets import Segment, derive_targets
from spire.p1 import Vocabulary
from spire.players.actor import Actor
from spire.players.features import prepare
from tests.test_player import FRAME, VOCAB


def atom(label):
    p = np.zeros(53, np.float32)
    p[label] = 1
    return p


def cut():
    return Segment("a", 70, [0., 0., 0.], np.stack([atom(0)] * 3),
                   [0., 0., 0.], [False, True, True], [36, 32, 27], [2, 1, 2],
                   successor=atom(49))


@pytest.mark.parametrize("k", [1., .995])
def test_mixed_cut_and_terminal_pay_once_and_normalize_together(k):
    gamma = k ** .001
    a = cut()
    b = replace(a, episode="b", outcome_class=0, successor=None)
    t = derive_targets([a, b], k)
    assert t.terminal.tolist() == [False] * 5 + [True]
    assert t.hp_targets.tolist() == [36, 27, 27] * 2
    assert t.hp_valid.tolist() == [True, False, False, True, True, True]
    assert t.policy_mask.tolist() == [True, False, True] * 2
    # Zero behavior estimates. Cut bootstraps a win; the second game earns zero.
    trace = .99 * gamma
    expected = torch.tensor([trace**2 * gamma, gamma, 0., 0.], dtype=torch.float64)
    centered = (expected - expected.mean()) / expected.std(unbiased=False)
    torch.testing.assert_close(t.advantages[t.policy_mask], centered.float())
    assert not t.advantages[~t.policy_mask].any()
    torch.testing.assert_close(t.outcome_soft[:, 49], torch.tensor(
        [trace**2 * gamma, trace * gamma, gamma, 0., 0., 0.]))
    torch.testing.assert_close(t.outcome_soft.sum(1), torch.ones(6))
    torch.testing.assert_close(t.outcome_advantages, t.outcome_soft[:, 49])


def test_join_first_then_scatter_back_to_storage_order():
    a = cut()
    # The previous page's prediction is superseded by the confirmed row.
    b = replace(a, start=73, combat=[True, False, True], hp_target=[19, 25, 0],
                outcome_class=0, successor=None)
    interleaved = replace(a, episode="second")
    t = derive_targets([b, interleaved, a], .995)
    assert t.hp_targets.tolist() == [19, 25, 0, 36, 27, 27, 36, 19, 19]
    assert t.hp_valid.tolist() == [True] * 4 + [False, False, True, True, True]
    assert t.outcome_soft[3:6, 49].min() > 0
    assert not t.outcome_soft[[0, 1, 2, 6, 7, 8], 49].any()
    assert t.terminal.nonzero().tolist() == [[2]]
    no_boundary = derive_targets([b, interleaved, replace(a, successor=None)], .995)
    torch.testing.assert_close(t.advantages, no_boundary.advantages)


@pytest.mark.parametrize("bad", [
    dict(successor=None), dict(successor=atom(49) * .99995), dict(successor=np.ones(52)),
    dict(successor=atom(49) * np.nan), dict(outcome_class=49),
    dict(outcome_class=True, successor=None), dict(outcome_class=51, successor=None),
    dict(start=False), dict(start=-1), dict(combat=[0, 1, 0]),
    dict(values=[0, 0, np.nan]), dict(hp_target=[0., 0., -1.]),
    dict(action_counts=[2, 0, 2]), dict(action_counts=[1., 2., 1.]),
    dict(probabilities=np.zeros((3, 53))), dict(rewards=[0, 1, 0]), dict(rewards=[0, 0, 1])
])
def test_bad_segment_cannot_train(bad):
    with pytest.raises(ValueError):
        derive_targets([replace(cut(), **bad)], .995)


def test_episode_overlap_gap_or_continuation_after_terminal():
    a = cut()
    for start in (70, 71, 74):
        with pytest.raises(ValueError, match="overlap"):
            derive_targets([a, replace(a, start=start)], .995)
    with pytest.raises(ValueError, match="after terminal"):
        derive_targets([replace(a, outcome_class=0, successor=None), replace(a, start=73)], .995)


def test_multiple_settled_games_one_update_and_mean_terminal_loss():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        actor, critic = Actor().eval(), Critic().eval()
    inputs = prepare(FRAME, Vocabulary.loads(VOCAB), actor.config,
                     step=0, budget=8192, include_progress=True)
    with torch.no_grad():
        pred = predict(actor, critic, inputs, retention=.995)
        scores = pred.scores[0].log_softmax(0)
        expected = -pred.outcome_logits[0].log_softmax(0)[[0, 49]].mean()
    loss = Step(inputs, 0, float(scores[0]), 0., True, FRAME, 0., 0)
    win = Step(inputs, 1, float(scores[1]), 1., True, FRAME, 4., 49)
    optimizer = torch.optim.AdamW([*actor.parameters(), *critic.parameters()], lr=.0001)
    metrics = optimize_many(actor, critic, optimizer, [[loss], [win]], .995)
    assert metrics["rows"] == metrics["policy_rows"] == 2
    assert metrics["terminal"] == pytest.approx(float(expected))
    assert metrics["td"] == pytest.approx(metrics["terminal"])
    assert optimizer.state[actor.score_head[-1].weight]["step"] == 1
    assert optimizer.state[critic.outcome.mlp[-1].weight]["step"] == 1


def test_supplied_bootstrap_and_r20_float_trace():
    a = cut()
    predicted = derive_targets([a], .995, r20_trace=True)
    explicit = derive_targets([replace(a, successor_value=.0)], .995, r20_trace=True)
    assert torch.equal(predicted.outcome_soft, explicit.outcome_soft)
    assert not torch.equal(predicted.advantages, explicit.advantages)
    with pytest.raises(ValueError, match="prediction"):
        derive_targets([replace(a, successor_value=float("nan"))], .995)
