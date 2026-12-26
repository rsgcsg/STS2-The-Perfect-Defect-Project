"""Controlled chest traces. Never dispatch an action or start the game."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from client import verify
from client.route import answer, example
from spire.records.client import _index
from tests.test_client_events import _run


def _trace(skip=False):
    prior = _run(upgrade=True)
    cut = max(i for i, event in enumerate(prior) if event["kind"] == "arrived") + 1
    records = prior[:cut]
    records[-1]["data"]["room"] = "TreasureRoom"
    state = deepcopy(next(e["data"]["position"] for e in reversed(records)
                          if e["kind"] == "offer" and e["data"]["kind"] == "event"))
    turn = sum(e["kind"] == "reply" for e in records)

    def emit(kind, /, **data):
        records.append(dict(kind=kind, data=deepcopy(data)))

    def screen(visible, treasure=None):
        emit("scene", run=1, visible=visible, treasure=treasure, local_single_player=True, controller="unknown")

    def choose(options, index=0, *, travel=False):
        nonlocal turn
        turn += 1
        token = uuid4().hex
        emit("offer", turn=turn, kind="travel" if travel else "chest",
             token=token, options=options, position=None if travel else state)
        emit("reply", turn=turn, token=token, index=index)
        if travel:
            emit("travel", options=options, selected=index, visited=4)
        else:
            emit("chest", **options[index])

    empty = dict(room="73", button=None, matched=False, holders=[])
    screen("NTreasureRoom", empty)
    choose([dict(action="open", room="73")])
    state["gold"] += 9
    seq = len(records) + 2  # Includes the loaded event.
    holder = dict(index=0, relic="R2", enabled=True)
    screen("NTreasureRoom", dict(empty, holders=[holder], matched=True))
    screen("NTreasureRoom", dict(empty, holders=[holder], button="skip"))
    emit("chest_opened", room="73", scene=seq, relic="R2", after=state)
    choose([dict(action=a, scene=seq, relic="R2") for a in ("take", "skip")], int(skip))
    emit("treasure", scene=seq, phase="skip" if skip else "take")
    emit("queued", id=45, index=None if skip else 0, round=0, scene=seq)
    if not skip:
        emit("treasure", scene=seq, phase="award")
        state["relics"].append("R2")
        emit("treasure", scene=seq, phase="added")
        screen("NTreasureRoom", dict(empty, button="proceed"))
        emit("chest_taken", scene=seq, id=45, after=state)
        choose([dict(action="proceed", scene=seq)])
    screen("NMapScreen")
    emit("chest_map", scene=seq, id=45, after=state)
    choose([dict(row=4, col=0, type="Monster")], travel=True)
    emit("treasure", scene=seq, phase="skip_exit" if skip else "exit")
    emit("chest_exit", scene=seq, outcome="skipped" if skip else "obtained")
    emit("arrived", room="CombatRoom", visited=5, row=4, col=0)
    for e in prior[cut:]:
        if e["kind"] == "offer":
            turn += 1
        if e["kind"] in ("offer", "reply"):
            e["data"]["turn"] = turn
        records.append(e)
    return records


def _read(monkeypatch, records, version="0.9.0"):
    session = uuid4()
    receipt = dict(version=version, game="g", observer="o", godot="d", executable_sha256="e", manifest_sha256="m")
    monkeypatch.setattr(verify, "read_package", lambda _: receipt)
    loaded = dict(receipt, control=True, input_capture=False, copied_saves=False)
    for k in ("game", "observer", "godot"):
        loaded[k] = dict(sha256=receipt[k], mvid=str(uuid4()))
    lines = [verify.PREFIX + json.dumps(dict(e, sequence=i+1, session=str(session), pid=5))
             for i, e in enumerate([dict(kind="loaded", data=loaded), *records])]
    return verify.verify(Path("fake"), lines, 5, session)


@pytest.mark.parametrize("skip", [True, False])
def test_chest_choice_is_confirmed_by_exit_not_travel_submission(skip, monkeypatch):
    records = _trace(skip)
    result = _read(monkeypatch, records)
    assert result["rooms"]["complete"]
    chest, = result["rooms"]["chests"]
    assert chest["outcome"] == result["treasure_turns"][0]["outcome"] == ("skipped" if skip else "obtained")
    cases, boundary = _index(result["actions"])
    assert not boundary and all(c["effect"] for c in cases)
    votes = [c for c in cases if c["offer"]["kind"] == "chest"]
    assert votes[0]["effect"]["kind"] == "chest_opened"
    assert votes[1]["queued"]["data"]["id"] == 45
    assert votes[1]["effect"]["kind"] == "chest_exit"
    if not skip:
        assert votes[1]["delivery"]["kind"] == "chest_taken"
        assert votes[2]["effect"]["kind"] == "chest_map"
    assert next(c for c in reversed(cases) if c["offer"]["kind"] == "travel")["effect"]["kind"] == "arrived"
    start = next(i for i, e in enumerate(records) if e["kind"] == "chest")
    end = next(i for i, e in enumerate(records) if e["kind"] == "chest_exit")
    for i in range(start, end+1):
        prefix = _read(monkeypatch, records[:i]+[dict(kind="boundary", data=dict(reason="interruption"))])
        assert not prefix["rooms"]["complete"]
        incomplete, _ = _index(prefix["actions"])
        for item in incomplete:
            if item["offer"]["kind"] == "chest" and len(item["offer"]["options"]) == 2:
                assert item["effect"] is None


@pytest.mark.parametrize("fault", [
    "room", "stale", "menu", "award", "added", "inventory", "index", "round", "id",
    "skip_vote", "skip_exit", "exit", "next",
])
def test_reject_unrelated_or_missing_treasure_evidence(monkeypatch, fault):
    records = _trace(fault.startswith("skip"))

    def data(kind):
        return [e["data"] for e in records if e["kind"] == kind]

    if fault == "room":
        data("chest_opened")[0]["room"] = "41"
    elif fault == "stale":
        data("chest_opened")[0]["scene"] -= 1
    elif fault == "menu":
        next(d for d in data("offer") if d["kind"] == "chest" and len(d["options"]) == 2)["options"].pop()
    elif fault in ("added", "award"):
        records.remove(next(e for e in records if e["kind"] == "treasure" and e["data"]["phase"] == fault))
    elif fault == "inventory":
        data("chest_taken")[0]["after"]["relics"].pop()
    elif fault in ("round", "index"):
        next(d for d in data("queued") if "scene" in d)[fault] = 1
    elif fault == "id":
        data("chest_map")[0]["id"] += 1
    elif fault == "skip_vote":
        data("treasure")[0]["phase"] = "take"
    elif fault == "skip_exit":
        data("treasure")[-1]["phase"] = "exit"
    elif fault == "exit":
        data("chest_exit")[0]["outcome"] = "skipped"
    else:
        data("arrived")[-1]["col"] = 2
    with pytest.raises(ValueError):
        _read(monkeypatch, records)


def test_choice_can_change_without_exposing_a_relic_before_open(tmp_path):
    choices = [e["data"] for e in _trace() if e["kind"] == "offer" and e["data"]["kind"] == "chest"]
    assert "relic" not in choices[0]["options"][0]
    offer = choices[1]
    turn = offer["turn"]
    (tmp_path / f"{turn}.offer").write_text(json.dumps(offer))

    def decline(kind, options):
        assert kind == "chest" and options[0]["position"]["gold"] == 99
        assert options[example(kind, options)]["action"] == "take"
        return next(i for i, option in enumerate(options) if option["action"] == "skip")

    assert answer(tmp_path, turn, decline)["index"] == 1
