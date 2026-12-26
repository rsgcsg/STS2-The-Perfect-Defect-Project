"""Gateway CPU staging uses packed prefixes, including for nonzero slot IDs."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from spire.learning.critic import Critic, predict
from spire.p1 import Vocabulary
from spire.players import MFastPlayer
from spire.players.actor import Actor
from spire.players.batch import pack
from spire.players.features import prepare
from spire.players.gateway import serve_batch
from tests.test_player import FRAME, VOCAB


@pytest.fixture(scope="module")
def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        actor, critic = Actor().eval(), Critic().eval()
        # Distinct nonconstant heads make a swapped row or dropped clock visible.
        with torch.no_grad():
            critic.hp.mlp[-1].weight.normal_(std=.01)
            critic.outcome.mlp[-1].weight.normal_(std=.01)
    return MFastPlayer(5, actor, Vocabulary.loads(VOCAB), None), critic


@pytest.fixture
def polled(models):
    player, _ = models
    rows = []
    for step in (0, 4096, 0, 0):
        row = prepare(FRAME, player.vocab, player.actor.config, step=step, budget=8192,
                      include_progress=True)
        # Synthetic closed-vocabulary observations. The gateway has no text channel.
        row.text_ids = row.text_valid = row.text_owner = None
        rows.append(row)
    rows[1].action_valid[0, 1] = False
    rows[1].entity_nums[0, 0, 0] = 10
    rows[1].floor[0] = rows[1].global_nums[0, 4] = 35
    rows[1].bosses_cleared[0] = 2
    expected = pack(rows)
    arrays = {}
    # The allocation is twice as wide as this dispatch, with stale data
    # beyond the used prefix. The first two rows hold actual decisions.
    for name, value in vars(expected).items():
        if value is None:
            continue
        shape = list(value.shape)
        if value.ndim >= 2 and value.shape[1] in (128, 32):
            shape[1] *= 2
        out = np.zeros(shape, dtype=value.numpy().dtype)
        out.ravel()[:value.numel()] = value.numpy().ravel()
        arrays[name] = out
    gateway = SimpleNamespace(max_rows=4, max_scene=256, max_action=64,
                              slots=[None, SimpleNamespace(arrays=arrays)],
                              complete_batch=Mock(return_value=0))
    ready = SimpleNamespace(batch_id=27, slot_index=1, policy_version=player.version,
                            valid_rows=2, padded_rows=4, scene_len=128, action_len=32)
    return gateway, ready, expected


@pytest.mark.parametrize("retention", [.995, 1.])
def test_submits_masked_logits_and_raw_hp_for_only_the_live_rows(models, polled, retention):
    player, critic = models
    gateway, ready, inputs = polled
    with torch.inference_mode():
        expected = predict(player.actor, critic, inputs, retention=retention)
    assert serve_batch(gateway, ready, player, critic, retention=retention) == 2
    gateway.complete_batch.assert_called_once()
    args, kwargs = gateway.complete_batch.call_args
    assert args[0] == 27 and kwargs == {"action_stride": 32}
    for actual, full in zip(args[1:], (expected.scores, expected.outcome_logits, expected.hp), strict=True):
        np.testing.assert_array_equal(actual, full[:2].numpy(), strict=True)
    assert np.isneginf(args[1][1, 1:]).all()
    assert np.isneginf(args[2][1, 50])


def test_eager_dispatch_forwards_only_the_requested_rows(models, polled):
    player, critic = models
    gateway, ready, inputs = polled
    with torch.inference_mode():
        expected = predict(player.actor, critic, inputs, retention=.995)
    # Unused storage must not enter validation or the forward pass.
    gateway.slots[1].arrays["step_fraction"][2:] = np.nan
    assert serve_batch(gateway, ready, player, critic, compact=True) == 2
    args, _ = gateway.complete_batch.call_args
    for actual, reference in zip(args[1:], (expected.scores, expected.outcome_logits, expected.hp), strict=True):
        np.testing.assert_allclose(actual, reference[:2].numpy(), atol=1e-6, rtol=1e-5)


def test_bad_batch_never_submitted(models, polled):
    gateway, ready, _ = polled
    for name, value in (("policy_version", 4), ("slot_index", -1), ("valid_rows", 0),
                        ("valid_rows", 5), ("padded_rows", 5), ("scene_len", 257),
                        ("action_len", 65)):
        bad = SimpleNamespace(**{**vars(ready), name: value})
        with pytest.raises(ValueError):
            serve_batch(gateway, bad, *models)
    arrays = gateway.slots[1].arrays
    arrays["step_fraction"][0] = 1
    with pytest.raises(ValueError, match="step_fraction"):
        serve_batch(gateway, ready, *models)
    del arrays["step_fraction"]
    with pytest.raises(ValueError, match="clock"):
        serve_batch(gateway, ready, *models)
    arrays["step_fraction"] = np.zeros(4, dtype=np.float32)
    arrays["action_valid"][0] = False
    with pytest.raises(ValueError, match="action_valid"):
        serve_batch(gateway, ready, *models)
    gateway.complete_batch.assert_not_called()


def test_owner_handles_failed_completion_without_resubmission(models, polled):
    gateway, ready, _ = polled
    gateway.complete_batch.return_value = -3
    with pytest.raises(RuntimeError, match="batch 27: -3"):
        serve_batch(gateway, ready, *models)
    gateway.complete_batch.assert_called_once()
