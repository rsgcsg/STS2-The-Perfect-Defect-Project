"""Synthetic opening encounter receipt checks. No client launch."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from client import verify
from client.combat import read_combat
from client.route import answer, example, POMANDER


def _state(turn=1):
    return dict(turn=turn, round=turn, energy=3, hp=75, block=0,
                hand=[dict(slot=i, instance=i+6, card="STRIKE", level=0, cost=1,
                           requires_target=True) for i in range(2)],
                enemies=[dict(target=i, enemy="BLOB", targetable=True, hp=20, block=0)
                         for i in (1, 2)])


def _play(pos, slot, target):
    card = pos["hand"][slot]
    return dict(action="play", slot=slot, instance=card["instance"], card=card["card"],
                cost=card["cost"], level=card["level"], target=target, enemy="BLOB")


def _turn():
    events = []

    def emit(kind, /, **data):
        events.append(dict(sequence=10+len(events), kind=kind, data=deepcopy(data)))

    def submit(turn, pos, options, index, action):
        token = uuid4().hex
        emit("offer", turn=turn, token=token, kind="combat", options=options, position=pos)
        emit("reply", turn=turn, token=token, index=index)
        emit("submit", **options[index])
        emit("queued", id=action)

    pos = _state()
    moves = [_play(pos, i, j) for i in (0, 1) for j in (1, 2)] + [dict(action="end")]
    submit(4, pos, moves, 3, 11)
    pos["hand"].pop()
    pos["energy"] -= 1
    pos["enemies"][1]["hp"] -= 6
    emit("played", id=11, instance=7, target=2, position=pos)
    submit(5, pos, [_play(pos, 0, 1), _play(pos, 0, 2), dict(action="end")], 2, 12)
    emit("next_turn", id=12, position=_state(2))
    return events


def _read(events, screen="NCombatRoom"):
    opening = dict(complete=True, replies=[dict(token=uuid4().hex) for _ in range(3)])
    return read_combat(events, [(9, screen)], opening)


def test_same_name_instances_targets_and_early_end(tmp_path):
    events = _turn()
    for cut in range(len(events)):
        assert not _read(events[:cut])["complete"]
    result = _read(events)
    play, = result["plays"]
    assert play["move"]["instance"] == 7 and play["move"]["target"] == 2
    assert result["complete"] and result["end"]["after"]["turn"] == 2
    request = events[0]["data"]
    (tmp_path / "4.offer").write_text(json.dumps(request))

    def select(kind, options):
        assert kind == "combat" and options[0]["position"] == request["position"]
        return next(i for i, m in enumerate(options) if m.get("instance") == 7 and m["target"] == 2)

    assert answer(tmp_path, 4, select) == result["replies"][0]
    assert example("combat", request["options"]) == 0
    assert example("combat", [{"action": "end"}]) == 0
    with pytest.raises(FileExistsError):
        answer(tmp_path, 4, example)
    with pytest.raises(ValueError):
        _read(events, "NMapScreen")
    with pytest.raises(ValueError):
        _read(events + events)


@pytest.mark.parametrize("step,field,value", [
    (1, "index", True), (1, "token", uuid4().hex), (2, "target", 1), (2, "slot", 0), (2, "slot", True),
    (3, "id", None), (4, "instance", 6), (4, "target", 1), (4, "id", 12),
    (4, "position", _state()), (5, "position", _state()), (8, "id", 11),
    (9, "position", _state()), (9, "id", 11),
])
def test_reject_disconnected_or_contradictory_combat(step, field, value):
    events = _turn()
    events[step]["data"][field] = value
    with pytest.raises(ValueError):
        _read(events)


def test_untargeted_and_unavailable():
    events = _turn()
    offer = events[0]["data"]
    offer["position"]["enemies"][1]["targetable"] = False
    with pytest.raises(ValueError):
        _read(events)
    offer["position"]["hand"][1]["requires_target"] = False
    move = dict(offer["options"][3], target=None, enemy=None)
    offer["options"] = [move, dict(action="end")]
    events[1]["data"]["index"] = 0
    events[2]["data"] = move
    events[4]["data"]["target"] = None
    assert _read(events)["complete"]


def test_version_specific_full_receipt(monkeypatch):
    session = uuid4()
    receipt = dict(version="0.5.0", manifest_sha256="m", executable_sha256="e",
                   observer="o", game="g", godot="d")
    monkeypatch.setattr(verify, "read_package", lambda _: receipt)
    loaded = dict(receipt, control=True, input_capture=False, copied_saves=False)
    for name in ("observer", "game", "godot"):
        loaded[name] = dict(sha256=receipt[name], mvid=str(uuid4()))
    records = []

    def emit(kind, /, **data):
        records.append(dict(kind=kind, session=str(session), pid=1, sequence=len(records)+1, data=data))

    def choose(turn, name, options, screen):
        emit("scene", run=1, controller="unknown", local_single_player=True, visible=screen, treasure=None)
        token = uuid4().hex
        emit("offer", turn=turn, token=token, kind=name, options=options)
        emit("reply", turn=turn, token=token, index=0)

    def read():
        lines = [verify.PREFIX + json.dumps(r) for r in records]
        return verify.verify(Path("test"), lines, 1, session)

    emit("loaded", **loaded)
    emit("start", seed="SPIREOPEN7")
    emit("started", seed="SPIREOPEN7", character="CHARACTER.DEFECT", mode="Standard", ascension=0)
    choose(1, "choose", [POMANDER], "NEventRoom")
    emit("choose", options=[POMANDER], selected=0)
    choose(2, "upgrade", [dict(slot=0, card="STRIKE")], "NDeckUpgradeSelectScreen")
    emit("upgrade", deck=["STRIKE"], selected=0, options=[0], accepted=POMANDER)
    emit("confirm", slot=0)
    emit("upgraded", slot=0, levels=[1])
    emit("proceed", inventory=["RELIC.POMANDER"], accepted=POMANDER)
    points = [dict(row=1, col=1)]
    choose(3, "travel", points, "NMapScreen")
    emit("travel", options=points, selected=0, visited=1)
    emit("arrived", row=1, col=1, room="CombatRoom", visited=2)
    emit("scene", run=1, controller="unknown", local_single_player=True, visible="NCombatRoom", treasure=None)
    assert read()["opening"]["complete"] and not read()["combat"]["complete"]
    receipt["version"] = records[0]["data"]["version"] = "0.4.0"
    assert "combat" not in read()
    start = len(records)
    for event in _turn():
        emit(event["kind"], **event["data"])
    with pytest.raises(ValueError):
        read()
    receipt["version"] = records[0]["data"]["version"] = "0.5.0"
    assert read()["combat"]["complete"]
    receipt["version"] = records[0]["data"]["version"] = "0.6.0"
    with pytest.raises(ValueError):
        read()
    del records[start:]
    for event in _battle():
        emit(event["kind"], **event["data"])
    with pytest.raises(ValueError):
        read()
    emit("scene", run=1, controller="unknown", local_single_player=True, visible="NRewardsScreen", treasure=None)
    assert read()["combat"]["outcome"] == "won"


def _battle(play=True, won=True):
    events = [dict(sequence=8, kind="combat_start", data=dict(goal="battle", encounter="BLOB"))]
    events.extend(_turn())
    next_play = _turn()[:4]
    for i, event in enumerate(next_play):
        event["sequence"] = 20+i
    offer, reply, submit, queued = (event["data"] for event in next_play)
    offer.update(turn=6, position=_state(2))
    reply["turn"] = 6
    if not play:
        reply["index"] = len(offer["options"])-1
        submit.clear()
        submit.update(action="end")
    queued["id"] = 16
    events.extend(next_play)
    result = dict(id=16, turn=2, instance=submit.get("instance"), target=submit.get("target"),
                  outcome="won" if won else "lost", hp=68 if won else 0,
                  screen="NRewardsScreen" if won else "NGameOverScreen",
                  combat_won=won, room_finished=won, run_ended=not won)
    events.append(dict(sequence=24, kind="battle_end", data=result))
    return events


def _read_battle(events, scene="NRewardsScreen", at=25):
    opening = dict(complete=True, replies=[dict(token=uuid4().hex) for _ in range(3)])
    return read_combat(events, [(9, "NCombatRoom"), (at, scene)], opening, legacy=False)


@pytest.mark.parametrize("play,won", [(True, True), (False, True), (False, False)])
def test_terminal_and_unconfirmed_battle(play, won):
    events = _battle(play, won)
    for i in range(len(events)):
        partial = _read_battle(events[:i])
        assert not partial["complete"] and partial["outcome"] == "unknown"
    result = _read_battle(events, "NRewardsScreen" if won else "NGameOverScreen")
    assert result["complete"] and result["outcome"] == ("won" if won else "lost")
    assert len(result["plays"]) == 1+play and len(result["turns"]) == 1
    assert result["end"]["before"] == result["turns"][0]["after"]
    assert result["end"]["move"]["action"] == ("play" if play else "end")
    events[-1].update(kind="stopped", data=dict(reason="interrupted"))
    stopped = _read_battle(events)
    assert not stopped["complete"] and stopped["outcome"] == "unknown"


@pytest.mark.parametrize("field,wrong", [
    ("id", 12), ("instance", 6), ("target", 1), ("turn", 1), ("turn", True),
    ("combat_won", False), ("room_finished", False), ("run_ended", True),
    ("screen", "NGameOverScreen"), ("outcome", "lost"), ("hp", 0),
])
def test_terminal_must_match_action_and_result(field, wrong):
    events = _battle()
    events[-1]["data"][field] = wrong
    with pytest.raises(ValueError):
        _read_battle(events)


def test_matching_scene_and_explicit_goal():
    events = _battle()
    with pytest.raises(ValueError):
        _read_battle(events, "NCombatRoom")
    with pytest.raises(ValueError):
        _read_battle(events, at=26)
    with pytest.raises(ValueError):
        _read_battle(events[1:])
    with pytest.raises(ValueError):
        _read_battle(events + [events[-1]])
    events[0]["data"]["goal"] = "turn"
    assert _read_battle(events[:11])["complete"]
    with pytest.raises(ValueError):
        _read_battle(events)


def test_enemy_removed_after_play_cannot_be_retargeted():
    events = _turn()
    for index in (4, 5):
        events[index]["data"]["position"]["enemies"].pop()
    with pytest.raises(ValueError, match="unavailable enemy"):
        _read(events)
    events[5]["data"]["options"].pop(1)
    events[6]["data"]["index"] = 1
    events[9]["data"]["position"]["enemies"].pop()
    assert _read(events)["complete"]


def test_victory_before_second_turn_does_not_supply_that_turn():
    events = _battle()
    events = events[:5] + events[-1:]
    events[0]["data"]["goal"] = "turn"
    events[-1]["data"].update(turn=1, id=11)
    result = _read_battle(events)
    assert result["outcome"] == "won" and not result["complete"] and not result["turns"]
