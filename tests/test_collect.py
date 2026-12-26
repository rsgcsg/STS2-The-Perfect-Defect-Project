import base64
from contextlib import nullcontext
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from spire.direct import HostError, Sampling
from spire.learning.collect import collect, _settle
from spire.p1 import Vocabulary
from spire.players.actor import ActorConfig
from tests.test_player import FRAME, VOCAB


@pytest.fixture
def control(tmp_path, monkeypatch):
    vocab = Vocabulary.loads(VOCAB)
    # Two real actions. Give padding higher scores than either.
    logits = torch.nn.Parameter(torch.tensor([[-.5, .1] + [100.] * 30]))
    actor = Mock(config=ActorConfig(), return_value=logits)
    policy = SimpleNamespace(vocab=vocab, actor=actor, version=3)
    game = Mock(frame=FRAME, step=0, snapshot=1, origin="fresh", status="ready",
                start=dict(runtime=dict(sts2_mvid="host"), vocab_digest=vocab.digest),
                baseline=dict(progress_sha256="a" * 64), ack=None,
                result=dict(status="terminal", steps=1, terminal=True, victory=False,
                            reward=.125, hp_target=0, floor=24, bosses_cleared=0,
                            outcome_class=24))
    game.submit.return_value = dict(reward=.125, hp_target=0., combat=True,
                                    status="Delivered", outcome_class=24)
    game.advance.side_effect = lambda: setattr(game, "frame", None)

    def sample(dll, vocab, *, seed, budget, sampling, log):
        assert sampling == Sampling(episodes=1) and seed == "A" and budget == 8192
        return nullcontext(iter([game]))

    monkeypatch.setattr("spire.learning.collect.sample", sample)
    folder = tmp_path / "one"

    def run():
        return collect(tmp_path / "host", tmp_path / "vocab", host_mvid="host",
                       policy=policy, seed="A", rng=torch.Generator().manual_seed(1),
                       directory=folder)

    return game, logits, run, folder


def test_actual_distribution_and_trainable_inputs(control):
    game, logits, run, folder = control
    with torch.inference_mode():
        (step,), receipt = run()
    data = (folder / "events.jsonl").read_bytes()
    start, attempt, commit, end = map(json.loads, data.splitlines())
    assert receipt == json.loads((folder / "receipt.json").read_bytes())
    assert receipt["events_sha256"] == hashlib.sha256(data).hexdigest()
    assert receipt["result"] == end["result"] == game.result
    assert start["temperature"] == 1
    rng = torch.Generator().set_state(torch.tensor(list(base64.b64decode(start["rng_state"])),
                                                   dtype=torch.uint8))
    expected = torch.tensor([-.5, .1]).softmax(0)
    assert attempt["logits"] == pytest.approx([-.5, .1])
    assert int(torch.multinomial(expected, 1, generator=rng)) == step.action == attempt["index"] == 0
    assert step.logp == attempt["logp"] == float(expected[step.action].log())
    assert step.frame == base64.b64decode(attempt["public_input"]) == FRAME
    assert step.combat and step.reward == .125 and step.outcome_class == 24
    assert commit["ack"] == game.submit.return_value
    game.submit.assert_called_once_with(step.action)
    assert step.inputs.floor.item() == step.inputs.step_fraction.item() == 0
    logits[step.inputs.action_valid].log_softmax(0)[step.action].backward()
    assert logits.grad[0, 0] > 0
    with pytest.raises(FileExistsError):
        run()


@pytest.mark.parametrize("phase", ["host", "score", "unknown", "interrupt", "advance", "result"])
def test_no_learning_from_incomplete_or_invalid_game(control, phase):
    game, logits, run, folder = control
    if phase == "host":
        game.start["runtime"]["sts2_mvid"] = "other"
    elif phase == "score":
        with torch.no_grad():
            logits[0, 1] = float("nan")
    elif phase in ("unknown", "interrupt"):
        game.submit.side_effect = KeyboardInterrupt if phase == "interrupt" else HostError("unknown")
    elif phase == "advance":
        game.advance.side_effect = HostError("missing exit")
    else:
        game.result["floor"] = 25
    with pytest.raises((HostError, KeyboardInterrupt, ValueError)):
        run()
    events = [json.loads(line)["event"] for line in (folder / "events.jsonl").read_bytes().splitlines()]
    sent = phase not in ("host", "score")
    assert game.submit.call_count == events.count("attempt") == int(sent)
    assert events.count("commit") == int(phase in ("advance", "result"))
    assert events[-1] == "failure" and not (folder / "receipt.json").exists()


def test_expiration_at_boss_clear_and_natural_end_on_last_turn():
    end = dict(status="budget_loss", steps=8192, terminal=True, victory=False,
               reward=.5 * (17/48)**2 + .1, hp_target=0, floor=17,
               bosses_cleared=1, outcome_class=18)
    assert _settle(end, 8192) == end
    end.update(steps=8191)
    with pytest.raises(ValueError):
        _settle(end, 8191)
    end.update(steps=8192, victory=True, floor=48, bosses_cleared=2,
               reward=1., outcome_class=49, hp_target=12)
    with pytest.raises(ValueError):
        _settle(end, 8192)
    end.update(status="terminal")
    assert _settle(end, 8192)["victory"]
