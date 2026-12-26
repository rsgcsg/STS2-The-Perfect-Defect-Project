"""First-combat policy evidence must remain separate from client confirmation."""
import base64
import json
from uuid import uuid4

import pytest

from client.route import answer
from spire import client_player
from spire.contracts import Choice
from spire.records.client import _controller
from spire.selection import Player


class Policy:
    def choose(self, frame, *, step, budget):
        assert frame == b"test frame" and (step, budget) == (1, 8192)
        return Choice(1, (-1., 2.))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    folder = tmp_path / "home/turns"
    folder.mkdir(parents=True)
    identity = dict(name="probe", weights="raw", set_sha256="f"*64, version=1)
    monkeypatch.setattr(client_player, "restore_player", lambda *args: (Policy(), identity))
    monkeypatch.setattr(client_player, "recorded_player", lambda *args: (Policy(), identity))
    callback = client_player.first_combat(None, Player("probe", "raw", identity["set_sha256"]), tmp_path)
    assert callback("travel", (dict(type="Monster"),)) == 0
    offer = dict(token=uuid4().hex, turn=2, kind="combat", options=[dict(action="play"), dict(action="end")],
                 position=dict(p1v3=base64.b64encode(b"test frame").decode()))
    (folder / "2.offer").write_text(json.dumps(offer))
    case = dict(turn=2, offer=offer, reply=None, submission=None, queued=None, effect=None)
    return callback, folder, case


def test_model_reply_requires_separate_confirmation(trial):
    callback, folder, case = trial
    reply = answer(folder, 2, callback)
    assert reply["index"] == 1
    _controller(case, folder, [None, reply])
    result = dict(cases=[case])
    proof = client_player.verify_player(None, result)
    assert proof["scores_match"] and not proof["effect"] and proof["delivery"] == "answered"
    case["prediction"]["scores"][1] = 0.
    with pytest.raises(ValueError, match="prediction"):
        client_player.verify_player(None, result)


def test_missing_frame_stops_before_publishing(trial):
    callback, folder, case = trial
    del case["offer"]["position"]["p1v3"]
    (folder / "2.offer").write_text(json.dumps(case["offer"]))
    with pytest.raises(KeyError, match="p1v3"):
        answer(folder, 2, callback)
    assert not (folder / "2.choice").exists()
    assert not (folder / "2.policy").exists()


def test_prediction_is_not_a_receipt(trial):
    callback, folder, case = trial
    reply = answer(folder, 2, callback)
    (folder / "2.choice").unlink()
    _controller(case, folder, [])
    assert case["status"] == "offered" and case["controller"] == "unknown"
    assert case["prediction"]["index"] == 1
    with pytest.raises(ValueError, match="prediction"):
        _controller(case, folder, [None, dict(reply, index=0)])
