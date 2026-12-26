from dataclasses import replace

import pytest
import torch

from spire.p1 import Vocabulary
from spire.players.actor import Actor, DenseBatch
from spire.players.batch import scores
from spire.players.features import prepare
from tests.test_player import FRAME, VOCAB


@pytest.fixture
def player():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        actor = Actor().eval()
    row = prepare(FRAME, Vocabulary.loads(VOCAB), actor.config, step=240, budget=8192)
    return actor, row


def compact(row, actions):
    fields = {}
    for name, tensor in vars(row).items():
        if name.startswith("action_"):
            tensor = tensor[:, :actions]
        elif name.startswith("entity_") or name in ("scene_valid", "pos_mask"):
            tensor = tensor[:, :1]
        fields[name] = tensor
    return DenseBatch(**fields)


@torch.no_grad()
def test_padded_and_native_widths_keep_input_order_and_precision(player):
    actor, padded = player
    short = replace(compact(padded, 1), text_ids=None, text_valid=None, text_owner=None)
    late = replace(compact(padded, 2), step_fraction=torch.tensor([.9]),
                   text_ids=torch.tensor([[34, 77], [28, 0]]),
                   text_valid=torch.tensor([[True, True], [True, False]]),
                   text_owner=torch.tensor([0, 0]))
    rows = [padded, short, late]
    for row in rows:
        row.validate(actor.config)
    # Internal sorting moves both shorter observations ahead of padded.
    for size in (2, 3):
        actual = scores(actor, rows, batch_size=size)
        for values, row in zip(actual, rows, strict=True):
            expected = actor(row)[row.action_valid]
            torch.testing.assert_close(values, expected, atol=2e-5, rtol=0)
            assert values.argmax() == expected.argmax()


@torch.no_grad()
def test_padding_would_win_without_masking(player):
    actor, row = player
    for parameter in actor.parameters():
        parameter.zero_()
    # Only invalid candidates have kind zero, and their logits dominate.
    actor.action_kind.weight[0, 0] = 1
    actor.score_head[0].weight[0, 0] = 1
    actor.score_head[2].weight[0, 0] = 1
    assert actor(row)[0].argmax() == 2
    forced, two = scores(actor, [compact(row, 1), row])
    assert forced.log_softmax(0).tolist() == [0.]
    assert two.softmax(0).tolist() == [.5, .5]
    assert two.argmax() == 0


def test_incompatible_observations_fail_before_inference(player):
    actor, row = player
    with pytest.raises(ValueError, match="clock"):
        scores(actor, [replace(row, step_fraction=None), row])
    with pytest.raises(ValueError, match="text"):
        scores(actor, [row, replace(row, text_owner=torch.tensor([128]))])
    with pytest.raises(ValueError, match="positive"):
        scores(actor, [row], batch_size=0)
    with pytest.raises(ValueError, match="action_valid_empty_row"):
        scores(actor, [row, replace(row, action_valid=torch.zeros_like(row.action_valid))])
    with torch.no_grad():
        actor.score_head[2].bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="scores at row 0"):
        scores(actor, [row])
