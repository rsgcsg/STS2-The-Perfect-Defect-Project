"""The file reader must independently reject contradictory and incomplete runs."""
import base64
import hashlib
import json

import pytest

from spire.p1 import Vocabulary
from spire.records import read_session
from tests.public_frame import FRAME, VOCAB


def save(folder, rows, receipt):
    body = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    (folder / "events.jsonl").write_bytes(body)
    receipt["events_sha256"] = hashlib.sha256(body).hexdigest()
    (folder / "receipt.json").write_text(json.dumps(receipt))


@pytest.fixture
def case():
    identity = dict(seed="one", player=dict(version=1, checkpoint_sha256="1" * 64),
                    host="host", host_pin="2" * 64)
    outcome = dict(steps=1, status="terminal", floor=28, outcome_class=28)
    runtime = dict(direct_input="p1v3-direct-2", vocab_sha256=hashlib.sha256(VOCAB).hexdigest(),
                   sts2_dll_sha256="3" * 64, headless_dll_sha256="4" * 64)
    rows = [
        dict(event="start", schema="spire/direct-greedy-1", controller="policy", budget=0,
             limit=10, snapshot=1, runtime=runtime, **identity),
        dict(event="attempt", snapshot=1, step=0, index=0, public_input=base64.b64encode(FRAME).decode()),
        dict(event="commit", ack=dict(receipt_id=1, status="Delivered", terminal=True,
             outcome_class=28, ascension=0, reward=.25, hp_target=0, episode_id=1,
             step_index=0, next_flags=0, successor=2)),
        dict(event="exit", result=dict(type="direct_exit", episode=1, episode_id=1, arm="greedy",
             terminal=True, snapshot=2, victory=False, bosses_cleared=1, ascension=0,
             problem=False, save_start=False, reward=.25, hp_target=0, **outcome)),
    ]
    return rows, dict(ok=True, won=False, **identity, **outcome)


def test_recompute_receipt(tmp_path, case):
    save(tmp_path, *case)
    vocab = Vocabulary.loads(VOCAB)
    _, episode = read_session(tmp_path, vocab)
    assert episode.turns[0].frame == FRAME and not episode.won
    with (tmp_path / "events.jsonl").open("ab") as stream:
        stream.write(b'{"event":"exit"}\n')
    with pytest.raises(ValueError):
        read_session(tmp_path, vocab)


@pytest.mark.parametrize("error", [
    "wrong_floor", "gap", "unknown", "no_commit", "bad_receipt", "alien_turn",
    "wrong_score", "out_of_catalog", "controller", "truncated",
])
def test_even_resealed_inconsistent_history_fails(tmp_path, case, error):
    rows, receipt = case
    if error == "wrong_floor":
        rows[-1]["result"]["floor"] = receipt["floor"] = 33
    elif error == "gap":
        rows[1]["snapshot"] = 2
    elif error == "unknown":
        rows[2]["ack"]["status"] = "Unknown"
    elif error == "no_commit":
        del rows[2]
    elif error == "bad_receipt":
        receipt["won"] = True
    elif error == "alien_turn":
        rows[2]["ack"]["episode_id"] = 2
    elif error == "wrong_score":
        rows[2]["ack"]["reward"] = .5
    elif error == "out_of_catalog":
        rows[1]["index"] = 1
    elif error == "controller":
        rows[0]["controller"] = "human"
    else:
        rows[2]["ack"].update(terminal=False, next_flags=8, outcome_class=0, reward=0.)
    save(tmp_path, rows, receipt)
    with pytest.raises(ValueError):
        read_session(tmp_path, Vocabulary.loads(VOCAB))


def test_same_actions_do_not_imply_same_public_frames(monkeypatch):
    from types import SimpleNamespace
    from spire import research
    from spire.contracts import Turn

    def recorded(*frames):
        return SimpleNamespace(turns=[Turn(f, 0) for f in frames], won=False, floor=28, budget_loss=False)

    monkeypatch.setattr(research, "_changed_input", lambda a, b, _: (a, b))
    base = recorded(b"a", b"b")
    assert research._repeat(base, base, None)["ok"]
    changed = research._repeat(base, recorded(b"a", b"c"), None)
    assert not changed["ok"] and changed["same_end"]
    assert changed["differing_indices"] == [] and changed["differing_inputs"] == [2]
    assert changed["first_input_difference"] == (b"b", b"c")
    assert not research._repeat(base, recorded(b"a"), None)["ok"]
