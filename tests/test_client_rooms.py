"""Synthetic 0.7.0 receipts for room traversal. No application launch."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from client import verify
from client.rooms import read_rooms
from client.route import answer, example


def _series(*, skip=False, upgrade=False):
    actions, scenes = [], []
    sequence = turn = 0

    def emit(kind, /, **data):
        nonlocal sequence
        sequence += 1
        actions.append(dict(sequence=sequence, kind=kind, data=deepcopy(data)))

    def visible(name):
        nonlocal sequence
        sequence += 1
        scenes.append((sequence, name))

    def choose(kind, options, index=0, position=None):
        nonlocal turn
        turn += 1
        token = uuid4().hex
        emit("offer", kind=kind, turn=turn, token=token, options=options, position=position)
        emit("reply", turn=turn, token=token, index=index)
        return options[index]

    def travel(i):
        points = [dict(row=i, col=c, type="Monster") for c in (1, 3)]
        point = choose("travel", points, 1)
        emit("travel", options=points, selected=1, visited=i)
        emit("arrived", room="CombatRoom", visited=i+1, row=i, col=point["col"])

    def fight():
        emit("combat_start", goal="battle", encounter="FIGHT")
        visible("NCombatRoom")
        pos = dict(turn=1, round=1, hp=22, energy=0, block=0, enemies=[], hand=[])
        end = choose("combat", [dict(action="end")], position=pos)
        emit("submit", **end)
        emit("queued", id=2)
        emit("battle_end", outcome="won", turn=1, id=2, instance=None, target=None, hp=22,
             screen="NRewardsScreen", room_finished=True, combat_won=True, run_ended=False)
        visible("NRewardsScreen")

    emit("rooms_start", seed="TEST9", limit=2)
    emit("start", seed="TEST9")
    emit("started", seed="TEST9", character="CHARACTER.DEFECT", mode="Standard", ascension=0)
    visible("NEventRoom")
    options = [dict(key="KEY", relic="RELIC.TEST")]
    choose("ancient", options)
    emit("choose", options=options, selected=0)
    if upgrade:
        visible("NDeckUpgradeSelectScreen")
        choose("upgrade", [dict(card="A", slot=0)])
        emit("upgrade", deck=["A"], options=[0], selected=0, accepted="KEY")
        emit("confirm", slot=0)
        emit("upgraded", slot=0, levels=[1])
        visible("NEventRoom")
    emit("proceed", accepted="KEY", inventory=["RELIC.TEST"])
    visible("NMapScreen")
    state = dict(gold=11, potions=[None], deck=[dict(card="A", level=int(upgrade))])

    def select(move):
        emit("reward", **choose("reward", [move, dict(action="leave", remaining=1)], position=state))

    for i in (1, 2):
        travel(i)
        fight()
        select(dict(action="gold", amount=6))
        state["gold"] += 6
        emit("rewarded", claimed=True, after=state)
        if i == 1:
            select(dict(action="potion", potion="TONIC"))
            state["potions"][0] = "TONIC"
            emit("rewarded", claimed=True, after=state)
            select(dict(action="cards"))
            visible("NCardRewardSelectionScreen")
            options = [dict(action="take", slot=0, card="B", level=1), dict(action="alternative", label="Skip")]
            emit("card_reward", **choose("card_reward", options, int(skip), position=state))
            if not skip:
                state["deck"].append(dict(card="B", level=1))
            visible("NRewardsScreen")
            emit("rewarded", claimed=not skip, after=state)
        emit("reward", **choose("reward", [dict(action="leave", remaining=int(skip))], position=state))
        emit("map_open", **state)
        visible("NMapScreen")
    emit("rooms_done", cleared=2)
    return actions, scenes


@pytest.mark.parametrize("skip,upgrade", [(True, False), (False, True)])
def test_two_rooms_and_arbitrary_seed(skip, upgrade, monkeypatch):
    actions, scenes = _series(skip=skip, upgrade=upgrade)
    session = uuid4()
    receipt = dict(version="0.7.0", game="g", observer="o", godot="d", executable_sha256="e", manifest_sha256="m")
    monkeypatch.setattr(verify, "read_package", lambda _: receipt)
    loaded = dict(receipt, control=True, input_capture=False, copied_saves=False)
    for k in ("game", "observer", "godot"):
        loaded[k] = dict(mvid=str(uuid4()), sha256=receipt[k])
    records = [dict(kind="loaded", data=loaded, sequence=0), *actions]
    for seq, name in scenes:
        records.append(dict(kind="scene", sequence=seq, data=dict(
            run=1, local_single_player=True, controller="unknown", visible=name, treasure=None)))
    lines = [verify.PREFIX + json.dumps(dict(e, session=str(session), sequence=e["sequence"]+1, pid=1))
             for e in sorted(records, key=lambda r: r["sequence"])]
    result = verify.verify(Path("fake"), lines, 1, session)["rooms"]
    assert result["complete"] and result["seed"] == "TEST9" and result["outcome"] == "map"
    assert len(result["battles"]) == len(result["arrivals"]) == 2
    assert len(result["rewards"]) == 4 and result["rewards"][2]["claimed"] != skip
    assert result["replies"] == [e["data"] for e in actions if e["kind"] == "reply"]


def test_interruption_retains_partial_and_unknown_boundary():
    actions, scenes = _series()
    for i in range(1, len(actions)):
        result = read_rooms(actions[:i], scenes)[1]
        assert not result["complete"] and result["outcome"] == "unknown"
    i = max(i for i, e in enumerate(actions) if e["kind"] == "arrived")
    actions[i]["data"]["room"] = "EventRoom"
    stop = dict(kind="boundary", data=dict(reason="NotSupportedException"))
    result = read_rooms(actions[:i+1]+[stop], scenes)[1]
    assert not result["complete"] and result["stage"] == "boundary"
    assert len(result["battles"]) == 1 and result["arrivals"][-1]["room"] == "EventRoom"


@pytest.mark.parametrize("failure", ["token", "replay", "gold", "potion", "card", "arrival", "screen", "count", "seed"])
def test_reject_wrong_successor_or_reply(failure):
    actions, scenes = _series()
    def data(kind):
        return [e["data"] for e in actions if e["kind"] == kind]

    if failure == "token":
        data("reply")[-1]["token"] = uuid4().hex
    if failure == "replay":
        data("offer")[-1]["token"] = data("reply")[-1]["token"] = data("reply")[0]["token"]
    if failure == "gold":
        data("rewarded")[0]["after"]["gold"] += 1
    if failure == "potion":
        data("rewarded")[1]["after"]["potions"][0] = "OTHER"
    if failure == "card":
        data("rewarded")[2]["after"]["deck"][-1]["card"] = "C"
    if failure == "arrival":
        data("arrived")[-1]["col"] = 1
    if failure == "screen":
        scenes.pop()
    if failure == "count":
        data("rooms_done")[0]["cleared"] = 1
    if failure == "seed":
        data("rooms_start")[0]["seed"] = "SWAPPED"
    with pytest.raises(ValueError):
        read_rooms(actions, scenes)


def test_reward_controller_sees_state_and_cannot_resubmit(tmp_path):
    offer = dict(token=uuid4().hex, kind="reward", turn=1,
                 position=dict(gold=19), options=[dict(action="cards"), dict(action="leave")])
    (tmp_path / "1.offer").write_text(json.dumps(offer))

    def decide(kind, options):
        assert example(kind, options) == 0 and options[1]["position"]["gold"] == 19
        return 1

    assert answer(tmp_path, 1, decide)["index"] == 1
    with pytest.raises(FileExistsError):
        answer(tmp_path, 1, decide)


def test_loss_is_a_result_but_not_a_map_success():
    actions, scenes = _series()
    end = next(i for i, event in enumerate(actions) if event["kind"] == "battle_end")
    actions[end]["data"].update(outcome="lost", room_finished=False, combat_won=False,
                                run_ended=True, hp=0, screen="NGameOverScreen")
    scenes = [(seq, "NGameOverScreen" if name == "NRewardsScreen" else name) for seq, name in scenes]
    result = read_rooms(actions[:end+1], scenes)[1]
    assert not result["complete"] and result["outcome"] == "lost"
    with pytest.raises(ValueError):
        read_rooms(actions, scenes)


@pytest.mark.parametrize("version,goal,seed,rooms,accepted", [
    ("0.7.0", "rooms", "A1", 2, True),
    ("0.6.0", "rooms", "A1", 2, False),
    ("0.7.0", "rooms", None, 2, False),
    ("0.7.0", "rooms", "A1", True, False),
    ("0.7.0", "rooms", "A1", 0, False),
    ("0.7.0", "battle", "A1", 2, False),
    ("0.7.0", "battle", None, None, True),
    ("0.6.0", True, None, None, True),
])
def test_room_parameters_before_staging(tmp_path, monkeypatch, version, goal, seed, rooms, accepted):
    from types import SimpleNamespace
    from client import window
    monkeypatch.setattr(window.sys, "platform", "darwin")
    monkeypatch.setattr(window, "read_package", lambda _: dict(version=version))

    def halt(*args, **kwargs):
        raise ValueError("source verification reached")

    monkeypatch.setattr(window, "verify_client_copy", halt)
    library = SimpleNamespace(root=tmp_path/"private")
    report = window.preflight(library, Path("pkg"), uuid4(), tmp_path.resolve()/"scratch",
                              test_load=True, combat=goal, seed=seed, rooms=rooms)
    assert not report["launched"] and (report["error"] == "source verification reached") == accepted
