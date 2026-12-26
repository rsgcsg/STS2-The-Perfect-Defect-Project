import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spire.direct import HostError
from spire.learning.live import collect_live
from spire.learning.targets import derive_targets
from tests.test_parallel import pair


@pytest.fixture
def live(pair, monkeypatch):
    args, games = pair
    # Exercise a one-step terminal, a live cut and a terminal successor
    # with the existing two-host fixture (one and three decisions).
    monkeypatch.setattr("spire.learning.live.PAGE_ROWS", 1)

    def predict(actor, critic, batch, *, retention):
        assert actor is args["policy"].actor and retention == .995
        fraction = batch.step_fraction
        p = torch.zeros(len(fraction), 53)
        p[:, 0], p[:, 49] = 1 - fraction, fraction
        return SimpleNamespace(value=fraction, probabilities=p,
                               scores=torch.zeros_like(batch.action_valid, dtype=torch.float32))

    monkeypatch.setattr("spire.learning.live.predict", predict)
    return args | dict(critic=object(), retention=.995), games


def test_live_successor_is_committed_and_owned(live):
    args, games = live
    received = []

    def consume(page):
        game = games[args["seeds"][page.index]]
        s = page.segment
        assert not page.rows[0].inputs.action_valid.is_inference()
        assert page.version == 3 and page.behavior_retention == .995
        if s.outcome_class is not None:
            assert game.closed and s.successor is None
        else:
            assert game.step == s.start + 2
            assert s.successor_value == (s.start + 1) / 8192
            assert game.closed == (s.start == 1)
        received.append(page)

    results = collect_live(**args, consume=consume)
    assert [r["steps"] for r in results] == [1, 3]
    assert [p.index for p in received] == [0, 1, 1, 1]
    assert [len(p.rows) for p in received] == [1] * 4
    segments = [p.segment for p in received]
    for a, b in zip(segments[1:-1], segments[2:], strict=True):
        assert np.array_equal(a.successor, b.probabilities[0])
        assert not np.shares_memory(a.successor, b.probabilities)
    assert derive_targets(segments, .995).terminal.tolist() == [True, False, False, True]


@pytest.mark.parametrize("fault", ["lost_ack", "consumer", "version"])
def test_no_retry_or_fabricated_tail(live, fault):
    args, games = live
    delivered = []

    def consume(page):
        delivered.append(page.index)
        if not page.index:
            if fault == "lost_ack":
                def lost(action):
                    raise HostError("unknown")
                games["long"].submit = lost
        elif fault == "consumer":
            raise KeyboardInterrupt()
        else:
            args["policy"].version += 1

    expected = dict(lost_ack=HostError, consumer=KeyboardInterrupt, version=ValueError)
    with pytest.raises(expected[fault]):
        collect_live(**args, consume=consume)
    assert all(g.closed for g in games.values())
    directory = args["directory"]
    assert not (directory / "2/receipt.json").exists()
    assert delivered == ([0] if fault == "lost_ack" else [0, 1])
    offers = [json.loads(line)["event"] for line in (directory / "pages.jsonl").read_bytes().splitlines()]
    assert offers.count("offer") == len(delivered)
    assert offers.count("accepted") == len(delivered) - (fault == "consumer")
    events = [json.loads(line)["event"] for line in (directory / "2/events.jsonl").read_bytes().splitlines()]
    assert events.count("attempt") == 2 and events[-1] == "failure"
    assert events.count("commit") == (1 if fault == "lost_ack" else 2)
