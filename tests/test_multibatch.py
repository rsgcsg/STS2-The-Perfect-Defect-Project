"""Exercise fresh CPU updates from mixed live pages and sealed producer rows."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spire.learning.collect import Step
from spire.learning.critic import Critic, load_critic, predict
from spire.learning.feed import read_batch
from spire.learning.multibatch import optimize_segments
from spire.learning.targets import Segment
from spire.library import Library
from spire.p1 import Vocabulary
from spire.players import MFastPlayer, load_policy
from spire.players.actor import Actor
from spire.players.features import prepare
from tests.test_player import FRAME, VOCAB


def optimizer(player, critic):
    return torch.optim.AdamW([dict(params=player.actor.parameters(), lr=3e-5),
                              dict(params=critic.parameters(), lr=1e-4)], weight_decay=0., foreach=False)


@pytest.fixture
def trial():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        player = MFastPlayer(3, Actor().eval(), Vocabulary.loads(VOCAB), None)
        critic = Critic().eval()
    inputs = prepare(FRAME, player.vocab, player.actor.config, step=0, budget=8192, include_progress=True)
    with torch.no_grad():
        out = predict(player.actor, critic, inputs, retention=.995)
        chosen = out.scores[0].log_softmax(0)
    row = Step(inputs, 0, float(chosen[0]), 0., True, FRAME, 27., 0)
    # The cut is in combat. Its next prediction is a certain win.
    boundary = torch.zeros(53)
    boundary[49] = 1
    s = Segment("a", 0, out.value, out.probabilities, [0.], [True], [27.], [2],
                successor=boundary, successor_value=1.)
    a = SimpleNamespace(version=3, behavior_retention=.995, rows=[row], segment=s)
    b = SimpleNamespace(version=3, behavior_retention=.995,
                        rows=[replace(row, action=1, logp=float(chosen[1]), hp_target=0.)],
                        segment=replace(s, episode="b", hp_target=[0.], successor=None,
                                        successor_value=None, outcome_class=0))
    return player, critic, optimizer(player, critic), a, b, out


def test_cut_and_terminal_use_their_own_denominators(trial):
    player, critic, opt, a, b, out = trial
    metrics = optimize_segments(player, critic, opt, [a, b], retention=.995)
    assert (metrics["games"], metrics["segments"], metrics["rows"], metrics["policy_rows"]) == (2, 2, 2, 2)
    assert metrics["hp_valid_rows"] == metrics["terminal_rows"] == 1
    assert metrics["hp"] == 0  # predicted 0 and only the terminal row has observed final HP
    assert metrics["terminal"] == pytest.approx(-float(out.outcome_logits[0].log_softmax(0)[0]))
    assert metrics["behavior_version"] == player.version == 3
    assert opt.state[player.actor.score_head[-1].weight]["step"] == 1
    assert opt.state[critic.outcome.mlp[-1].weight]["step"] == 1


def test_reject_unusable_pages_before_update(trial):
    player, critic, opt, a, b, _ = trial
    for field, bad, error in [
        ("version", 2, "version"),
        ("behavior_retention", 1., "retention"),
        ("segment", replace(a.segment, successor_value=None), "successor"),
        ("segment", replace(a.segment, successor_value=.1), "successor"),
        ("segment", replace(a.segment, values=[.99]), "critic"),
        ("segment", replace(a.segment, probabilities=a.segment.successor[None]), "critic"),
        ("segment", replace(a.segment, action_counts=[1]), "facts"),
        ("rows", [replace(a.rows[0], action=-1)], "legal"),
        ("rows", [replace(a.rows[0], logp=None)], "original logp"),
        ("rows", [replace(a.rows[0], logp=-5.)], "sampled probabilities"),
    ]:
        damaged = SimpleNamespace(**{**vars(a), field: bad})
        with pytest.raises(ValueError, match=error):
            optimize_segments(player, critic, opt, [b, damaged], retention=.995)
        assert not opt.state
    with pytest.raises(ValueError, match="optimizer"):
        optimize_segments(player, critic, optimizer(player, Critic()), [a, b], retention=.995)


def test_adjacent_pages_require_identical_recorded_prediction(trial):
    player, critic, opt, a, b, out = trial
    b.rows[0] = replace(b.rows[0], inputs=replace(b.rows[0].inputs, step_fraction=torch.tensor([1 / 8192])))
    b.segment = replace(b.segment, episode="a", start=1)
    a.segment = replace(a.segment, successor=out.probabilities[0], successor_value=float(out.value[0]) + 1e-6)
    with pytest.raises(ValueError, match="next segment"):
        optimize_segments(player, critic, opt, [b, a], retention=.995)
    assert not opt.state


@pytest.mark.skipif("SPIRE_FEED_LIBRARY" not in os.environ, reason="requires sealed CPU trial")
def test_real_unsettled_prefix_updates_once(tmp_path):
    library = Library(Path(os.environ["SPIRE_FEED_LIBRARY"]))
    name = "native-8192-step1"
    pin = library.read(name)["sha256"]
    capture = read_batch(library, name, expected_sha256=pin, retention=.995, stop=2)
    source = tmp_path / "source"
    library.restore(name, source, expected_sha256=pin, files=("start/checkpoint.safetensors", "start/vocab.json"))
    checkpoint = source / "start/checkpoint.safetensors"
    player = load_policy(checkpoint, source / "start/vocab.json")
    critic = load_critic(checkpoint)
    opt = optimizer(player, critic)
    pages = [SimpleNamespace(segment=s, rows=capture.rows[s.start:s.start + len(s.values)],
                             version=capture.provenance["policy_version"],
                             behavior_retention=capture.provenance["behavior_retention"])
             for s in capture.segments]
    metrics = optimize_segments(player, critic, opt, pages, retention=.995)
    for key in ("rows", "policy_rows", "terminal_rows", "hp_valid_rows"):
        assert metrics[key] == capture.summary()[key]
    assert metrics["terminal"] == 0 and 0 < metrics["hp_valid_rows"] < metrics["rows"]
    assert metrics["actor_norm"] > 0 and metrics["critic_norm"] > 0
    assert opt.state and all(state["step"] == 1 for state in opt.state.values())
