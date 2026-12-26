"""Synthetic controller receipts for nested event choices. No client launch."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from client import verify
from client.rooms import read_rooms
from client.route import answer, example


def _run(*, upgrade=False, leave=False):
    records = []
    turn = 0

    def emit(kind, /, **data):
        records.append(dict(sequence=len(records)+1, kind=kind, data=deepcopy(data)))

    def screen(name):
        emit("scene", run=1, controller="unknown", local_single_player=True, visible=name, treasure=None)

    def choose(kind, options, pos=None, index=0):
        nonlocal turn
        turn += 1
        token = uuid4().hex
        emit("offer", kind=kind, turn=turn, token=token, options=options, position=pos)
        emit("reply", turn=turn, token=token, index=index)
        if kind not in ("combat", "upgrade", "travel"):
            emit(kind, **options[index])

    def event(key, ancient):
        emit("event_start", id=key, ancient=ancient)
        if ancient:
            choose("event", [dict(action="dialogue", event_id=key, lines=1)], state)
            emit("dialogue_advanced", lines=2)
        choose("event", [dict(action="choose", slot=0, event_id=key, page="start", key=key,
                              relic="R" if ancient else None, text="Take")], state)

    def resolve(key):
        emit("event_resolved", key=key, slot=0, page="end", finished=True, after=state)
        screen("NEventRoom")
        choose("event", [dict(action="proceed", event_id=key, slot=0, key="next", page="end",
                              relic=None, text="Proceed")], state)
        emit("event_left", id=key, key="next")
        screen("NMapScreen")

    def travel(i, room):
        points = [dict(row=i, col=0, type="Unknown")]
        choose("travel", points)
        emit("travel", options=points, visited=i, selected=0)
        emit("arrived", row=i, col=0, room=room, visited=i+1)

    def fight():
        emit("combat_start", goal="battle", encounter="A")
        screen("NCombatRoom")
        pos = dict(turn=1, round=1, hp=70, energy=0, block=0, enemies=[], hand=[])
        choose("combat", [dict(action="end")], pos)
        emit("submit", action="end")
        emit("queued", id=1)
        emit("battle_end", outcome="won", id=1, hp=70, turn=1, instance=None, target=None,
             screen="NRewardsScreen", room_finished=True, combat_won=True, run_ended=False)
        screen("NRewardsScreen")
        choose("reward", [dict(action="leave", remaining=1)], state)
        emit("map_open", **state)
        screen("NMapScreen")

    emit("rooms_start", seed="EVT1", limit=2)
    emit("start", seed="EVT1")
    emit("started", seed="EVT1", character="CHARACTER.DEFECT", mode="Standard", ascension=0)
    state = dict(gold=90, hp=70, potions=[None], relics=[], deck=[dict(card="A", level=0)])
    screen("NEventRoom")
    event("initial", True)
    state["relics"].append("R")
    if upgrade:
        screen("NDeckUpgradeSelectScreen")
        choose("upgrade", [dict(card="A", slot=0)])
        emit("upgrade", deck=["A"], options=[0], selected=0, accepted="initial")
        emit("confirm", slot=0)
        state["deck"][0]["level"] = 1
        emit("upgraded", slot=0, levels=[1])
    else:
        screen("NRewardsScreen")
        emit("event_rewards", key="initial")
        for i in (1, 0):
            choices = [dict(action="cards", slot=j) for j in range(i+1)]
            choices.append(dict(action="leave", remaining=i+1))
            if leave:
                choose("reward", choices, state, len(choices)-1)
                break
            choose("reward", choices, state, i)
            screen("NCardRewardSelectionScreen")
            choose("card_reward", [dict(action="take", slot=0, card="B", level=0)], state)
            state["deck"].append(dict(card="B", level=0))
            emit("rewarded", slot=i, claimed=True, after=state)
            screen("NRewardsScreen" if i else "NEventRoom")
        if leave:
            screen("NEventRoom")
        emit("event_rewards_closed", after=state)
    resolve("initial")
    travel(1, "CombatRoom")
    fight()
    travel(2, "EventRoom")
    screen("NEventRoom")
    event("branch", False)
    screen("NSimpleCardSelectScreen")
    choose("event_grid", [dict(slot=i, card="C", level=i) for i in range(2)], state, 1)
    state["deck"].append(dict(card="C", level=1))
    emit("grid_added", after=state)
    resolve("branch")
    travel(3, "CombatRoom")
    fight()
    emit("rooms_done", cleared=2)
    return records


def _read(records):
    actions = [e for e in records if e["kind"] != "scene"]
    scenes = [(e["sequence"], e["data"]["visible"]) for e in records if e["kind"] == "scene"]
    return read_rooms(actions, scenes, events=True)


@pytest.mark.parametrize("upgrade,leave", [(True, False), (False, False), (False, True)])
def test_explicit_event_decisions_and_second_battle(upgrade, leave, monkeypatch):
    records = _run(upgrade=upgrade, leave=leave)
    session = uuid4()
    receipt = dict(version="0.8.0", game="g", observer="o", godot="d", executable_sha256="e", manifest_sha256="m")
    monkeypatch.setattr(verify, "read_package", lambda _: receipt)
    loaded = dict(receipt, control=True, input_capture=False, copied_saves=False)
    for name in ("game", "observer", "godot"):
        loaded[name] = dict(mvid=str(uuid4()), sha256=receipt[name])
    lines = [verify.PREFIX + json.dumps(dict(e, sequence=i+1, session=str(session), pid=10))
             for i, e in enumerate([dict(kind="loaded", data=loaded), *records])]
    result = verify.verify(Path("fake"), lines, 10, session)["rooms"]
    assert result["complete"] and len(result["battles"]) == len(result["events"]) == 2
    assert len(result["arrivals"]) == 3 and len(result["rewards"]) == (0 if upgrade or leave else 2)
    assert all(e["left"] for e in result["events"])
    assert result["events"][1]["decisions"][0]["grid"]["level"] == 1
    assert result["replies"] == [e["data"] for e in records if e["kind"] == "reply"]


@pytest.mark.parametrize("failure", [
    "reply", "dialogue", "reward_slot", "close", "relic", "grid", "exit", "resolution", "map", "upgrade",
])
def test_no_success_for_missing_or_inconsistent_evidence(failure):
    records = _run(upgrade=failure == "upgrade")

    def data(kind):
        return [e["data"] for e in records if e["kind"] == kind]

    if failure == "reply":
        records.remove(next(e for e in records if e["kind"] == "reply"))
    if failure == "dialogue":
        data("dialogue_advanced")[0]["lines"] = 1
    if failure == "reward_slot":
        data("rewarded")[0]["slot"] = 0
    if failure == "close":
        records.remove(next(e for e in records if e["kind"] == "event_rewards_closed"))
    if failure == "relic":
        data("event_resolved")[0]["after"]["relics"] = []
    if failure == "grid":
        data("grid_added")[0]["after"]["deck"][-1]["level"] = 0
    if failure == "exit":
        data("event_left")[1]["id"] = "wrong"
    if failure == "resolution":
        data("event_resolved")[1]["finished"] = False
    if failure == "map":
        data("event_left")[0]["key"] = "wrong"
    if failure == "upgrade":
        data("confirm")[0]["slot"] = 1
    with pytest.raises(ValueError):
        _read(records)


def test_unconfirmed_choice_stops_at_boundary():
    records = _run()
    for i, event in enumerate(records):
        if event["kind"] in ("event", "event_grid", "reward", "card_reward"):
            boundary = dict(kind="boundary", data=dict(reason="TimeoutException"))
            _, result = _read(records[:i+1]+[boundary])
            assert not result["complete"] and result["stage"] == "boundary"


def test_decide_can_change_the_event_choice(tmp_path):
    offer = dict(kind="event", turn=1, token=uuid4().hex, position=dict(gold=6),
                 options=[dict(action="choose", slot=i, key=str(i)) for i in (0, 1)])
    (tmp_path/"1.offer").write_text(json.dumps(offer))

    def decide(kind, options):
        assert example(kind, options) == 0 and options[0]["position"]["gold"] == 6
        return 1

    assert answer(tmp_path, 1, decide)["index"] == 1
