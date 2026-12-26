from contextlib import contextmanager
import hashlib
import json
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from spire.direct import HostError
from spire.learning.parallel import collect_many
from spire.p1 import Vocabulary
from spire.players.actor import ActorConfig
from tests.test_player import FRAME, VOCAB


@pytest.fixture
def pair(tmp_path, monkeypatch):
    vocab = Vocabulary.loads(VOCAB)
    games = {}
    started, submitted = Barrier(2, timeout=5), Barrier(2, timeout=5)

    @contextmanager
    def sample(dll, path, *, seed, budget, sampling, log):
        assert budget == 8192 and sampling.episodes == 1
        steps = 1 if seed == "short" else 3
        game = SimpleNamespace(
            frame=FRAME, step=0, snapshot=1, status="ready", origin="fresh", ack=None,
            baseline=dict(progress_sha256="a"*64), closed=False, actions=[],
            start=dict(runtime=dict(sts2_mvid="host"), vocab_digest=vocab.digest),
            result=dict(status="terminal", steps=steps, terminal=True, victory=False,
                        reward=.125, hp_target=0, floor=24, bosses_cleared=0, outcome_class=24))
        games[seed] = game

        def submit(index):
            game.actions.append(index)
            if not game.step:
                submitted.wait()
            terminal = game.step+1 == steps
            game.ack = dict(status="Delivered", reward=.125 if terminal else 0., combat=True,
                            hp_target=0., outcome_class=24 if terminal else 0)
            return game.ack

        def advance():
            game.step += 1
            game.snapshot += 1
            if game.step == steps:
                game.frame = None

        game.submit = submit
        game.advance = advance
        try:
            started.wait()
            yield iter([game])
        finally:
            game.closed = True

    monkeypatch.setattr("spire.learning.collect.sample", sample)
    actor = Mock(config=ActorConfig())
    policy = SimpleNamespace(vocab=vocab, actor=actor, version=3)
    args = dict(dll=tmp_path/"host", vocab=tmp_path/"vocab", directory=tmp_path/"games",
                policy=policy, seeds=["short", "long"], host_mvid="host",
                rngs=[torch.Generator().manual_seed(i) for i in (1, 2)])
    return args, games


def test_parallel_workers_share_inference_then_shrink_without_reassigning_rng(pair):
    args, games = pair
    actor = args["policy"].actor
    padded = torch.tensor([[-.5, .1] + [100.] * 30, [1., -.1] + [100.] * 30])
    actor.side_effect = [padded, padded[:1], padded[:1]]
    with torch.inference_mode():
        results = collect_many(**args)
    assert [call.args[0].action_valid.shape[0] for call in actor.call_args_list] == [2, 1, 1]
    for i, (rows, receipt) in enumerate(results):
        folder = args["directory"]/str(i+1)
        game = games[args["seeds"][i]]
        assert game.closed and game.actions == [s.action for s in rows]
        assert len(rows) == (1, 3)[i]
        assert receipt == json.loads((folder/"receipt.json").read_text())
        data = (folder/"events.jsonl").read_bytes()
        assert receipt["events_sha256"] == hashlib.sha256(data).hexdigest()
        assert receipt["seed"] == args["seeds"][i]
        events = list(map(json.loads, data.splitlines()))
        rng = torch.Generator().manual_seed(i+1)
        for j, row in enumerate(rows):
            assert not row.inputs.action_valid.is_inference()
            attempt, commit = events[2*j+1:2*j+3]
            assert commit["ack"]["status"] == "Delivered"
            assert attempt["batch_size"] == (2 if not j else 1)
            assert attempt["batch_index"] == (i if not j else 0)
            scores = padded[i if not j else 0, :2]
            assert attempt["logits"] == scores.tolist()
            p = scores.softmax(0)
            assert int(torch.multinomial(p, 1, generator=rng)) == row.action == attempt["index"]
            assert row.logp == attempt["logp"] == float(p[row.action].log())
        assert torch.equal(rng.get_state(), args["rngs"][i].get_state())
    with pytest.raises(FileExistsError):
        collect_many(**args)


@pytest.mark.parametrize("fault", ["unknown", "interrupt", "late_score", "version"])
def test_abort_keeps_confirmation_boundaries(pair, fault):
    args, games = pair
    policy = args["policy"]

    def forward(batch):
        scores = torch.zeros_like(batch.action_valid, dtype=torch.float32)
        if len(scores) == 1:
            if fault == "version":
                policy.version += 1
            if fault == "late_score":
                scores[0, 0] = torch.nan
            if fault in ("unknown", "interrupt"):
                def fail(index):
                    games["long"].actions.append(index)
                    games["long"].status = "unknown"
                    games["long"].ack = None
                    raise KeyboardInterrupt if fault == "interrupt" else HostError("unknown")
                games["long"].submit = fail
        return scores

    policy.actor.side_effect = forward
    with pytest.raises((HostError, KeyboardInterrupt, ValueError)):
        collect_many(**args)
    assert games["short"].closed and games["long"].closed
    assert (args["directory"]/"1"/"receipt.json").exists()
    folder = args["directory"]/"2"
    assert not (folder/"receipt.json").exists()
    events = [json.loads(line)["event"] for line in (folder/"events.jsonl").read_bytes().splitlines()]
    assert events.count("commit") == 1 and events[-1] == "failure"
    sent = 2 if fault in ("unknown", "interrupt") else 1
    assert events.count("attempt") == len(games["long"].actions) == sent


def test_preflight_all_seeds_and_generators_before_worker_start(pair):
    args, games = pair
    for changes in (dict(seeds=["short", ""]), dict(rngs=args["rngs"][:1]),
                    dict(rngs=args["rngs"][:1]*2), dict(rngs=[None, None])):
        with pytest.raises((TypeError, ValueError)):
            collect_many(**(args | changes))
    assert not games and not args["directory"].exists()


def test_simultaneous_faults_record_each_host_error(pair):
    args, games = pair

    def forward(batch):
        for name, game in games.items():
            game.submit = Mock(side_effect=HostError(f"lost {name}"))
        return torch.zeros_like(batch.action_valid, dtype=torch.float32)

    args["policy"].actor.side_effect = forward
    with pytest.raises(HostError):
        collect_many(**args)
    for i, name in enumerate(args["seeds"], 1):
        data = (args["directory"]/str(i)/"events.jsonl").read_bytes()
        start, attempt, failure = map(json.loads, data.splitlines())
        assert start["seed"] == name and attempt["event"] == "attempt"
        assert failure["event"] == "failure" and failure["detail"] == f"lost {name}"
        games[name].submit.assert_called_once()
        assert games[name].closed
