"""Handoffs over the actual DirectHost socket reader with a controlled peer."""
from io import StringIO
import json
import socket

import pytest

from spire.contracts import Choice
from spire.direct import HostError
from spire.exchange import Exchange, _review, _summary
from spire.p1 import Vocabulary
from tests.public_frame import FRAME, VOCAB
from tests.test_direct import commit, pair, request


class Policy:
    def choose(self, frame, *, step, budget):
        assert frame == FRAME and budget == 0
        return Choice(index=0, scores=(1.,))


@pytest.fixture
def paused(pair):
    game, peer = pair
    start = dict(snapshot=1, seed="seed", player={}, host="host", host_pin="a"*64, budget=0, limit=5)
    stream = StringIO()
    session = Exchange(game, Policy(), Vocabulary.loads(VOCAB), stream, start)
    return session, peer, stream, start


def test_handoff_and_stale_action(paused):
    session, peer, stream, start = paused
    first = session.view()
    assert first == session.view() and session.frame == FRAME
    for index in (True, 1, -1, 0.0):
        with pytest.raises(ValueError):
            session.choose(first["token"], index)
    for steps in (True, 0, -1, 1.0):
        with pytest.raises(ValueError):
            session.run(first["token"], steps)
    peer.sendall(commit() + request(4, 2, FRAME))
    second = session.choose(first["token"], first["suggestion"])
    assert second["step"] == 1 and second["token"] != first["token"]
    for action in (session.run, lambda token: session.choose(token, 0)):
        with pytest.raises(ValueError, match="stale"):
            action(first["token"])
    assert session.view() == second
    rows = list(map(json.loads, stream.getvalue().splitlines()))
    assert [r["event"] for r in rows] == ["decision", "attempt", "commit", "decision"]
    receipt = _summary(start, 1, 1, 0, None)
    receipt["events_sha256"] = "b"*64
    rows.extend([dict(event="exit", result=None), dict(event="receipt", result=receipt)])

    def review():
        return _review(iter(rows), start, Policy())

    result = review()
    assert result["status"] == "stopped" and not result["ok"]
    assert result["external_choices"] == [dict(step=0, suggestion=0, index=0)]
    for row, field, replacement in [
        (rows[0], "suggestion", 1), (rows[1], "controller", "human"),
        (rows[1], "controller", "player"), (rows[1], "index", True),
        (rows[2]["ack"], "successor", 3), (rows[2]["ack"], "status", "Unknown"),
        (rows[3], "step", 0), (receipt, "ok", True),
    ]:
        old = row[field]
        row[field] = replacement
        with pytest.raises(ValueError):
            review()
        row[field] = old


@pytest.mark.parametrize("payload,last", [(commit(3), "unconfirmed"), (b"", "unconfirmed"),
                                         (commit() + request(4, 3, FRAME), "commit")])
def test_no_reissue_after_failure(paused, payload, last):
    session, peer, stream, _ = paused
    token = session.view()["token"]
    peer.sendall(payload)
    peer.shutdown(socket.SHUT_WR)
    with pytest.raises(HostError):
        session.run(token)
    with pytest.raises(ValueError):
        session.choose(token, 0)
    with pytest.raises(RuntimeError):
        session.view()
    assert session.frame is None
    rows = list(map(json.loads, stream.getvalue().splitlines()))
    assert [r["event"] for r in rows] == ["decision", "attempt", last]


@pytest.mark.parametrize("payload,delivery", [
    (commit(2, flags=0), "not_started"),
    (commit(3, flags=0), "unknown"),
    (b"", "unknown"),
    (commit() + request(4, 7, FRAME), "delivered"),
])
def test_diagnostic_cases_count_only_confirmed_actions(paused, payload, delivery):
    session, peer, stream, start = paused
    peer.sendall(payload)
    peer.shutdown(socket.SHUT_WR)
    with pytest.raises(HostError):
        session.choose(session.view()["token"], 0)
    rows = list(map(json.loads, stream.getvalue().splitlines()))
    policy = Policy()
    policy.vocab = Vocabulary.loads(VOCAB)
    for count in range(1, 4):
        cases = []
        result = _review(iter(rows[:count]), start, policy, cases=cases, sealed=False)
        assert not result["ok"] and result["status"] == "incomplete"
        case, = cases
        assert case["suggestion"] == 0 and case["actions"][0]["index"] == 0
        assert case["delivery"] == ["no_attempt", "unknown", delivery][count-1]
        confirmed = count == 3 and delivery == "delivered"
        assert result["steps"] == result["external_steps"] == int(confirmed)
        assert case["actor"] == ("engineering_proxy" if confirmed else None)
        assert case["index"] == (0 if confirmed else None)
        assert case["successor"] == ("2" if confirmed else None)
        assert not case["successor_observed"]
        with pytest.raises(ValueError):
            _review(iter(rows[:count]), start, policy)
    with pytest.raises(ValueError):
        _review(iter(rows + rows), start, policy, cases=[], sealed=False)


def test_single_case_still_checks_the_following_decision(paused):
    session, peer, stream, start = paused
    peer.sendall(commit() + request(4, 2, FRAME))
    session.run(session.view()["token"])
    rows = list(map(json.loads, stream.getvalue().splitlines()))
    policy = Policy()
    policy.vocab = Vocabulary.loads(VOCAB)
    cases = []
    _review(iter(rows), start, policy, cases=cases, selected=0, sealed=False)
    case, = cases
    assert case["actor"] == "player" and case["successor_observed"]
    assert case["next_input_sha256"] == case["input_sha256"]
    rows[-1]["snapshot"] = 7
    with pytest.raises(ValueError, match="snapshot"):
        _review(iter(rows), start, policy, cases=[], selected=0, sealed=False)
