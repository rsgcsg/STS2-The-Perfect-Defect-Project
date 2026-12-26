import copy
import json
from uuid import uuid4

import pytest

from client.route import POMANDER, answer, example, read_opening


def test_no_reply_replacement_or_illegal_input(tmp_path):
    offer = dict(turn=1, options=[POMANDER, "other"], kind="choose", token=uuid4().hex)
    assert answer(tmp_path, 1, example) is None
    (tmp_path / "1.offer").write_text(json.dumps(offer))
    for bad in (-1, True, 1, 2, None):
        with pytest.raises(ValueError):
            answer(tmp_path, 1, lambda *_: bad)
    assert not (tmp_path / "1.choice").exists()
    assert answer(tmp_path, 1, example)["index"] == 0
    with pytest.raises(FileExistsError):
        answer(tmp_path, 1, example)
    assert json.loads((tmp_path / "1.choice").read_bytes()) == dict(token=offer["token"], index=0)


def test_card_identity_and_room_confirmation():
    actions, scenes = [], []
    def emit(kind, /, **data):
        actions.append(dict(kind=kind, data=data, sequence=len(actions)+1))

    def turn(n, kind, options, index):
        token = uuid4().hex
        emit("offer", turn=n, token=token, kind=kind, options=options)
        emit("reply", turn=n, token=token, index=index)

    emit("start", seed="X")
    emit("started", seed="X", character="CHARACTER.DEFECT", mode="Standard", ascension=0)
    scenes.append((2, "NEventRoom"))
    turn(1, "choose", [POMANDER], 0)
    emit("choose", options=[POMANDER], selected=0)
    scenes.append((5, "NDeckUpgradeSelectScreen"))
    cards = [dict(slot=i, card="STRIKE") for i in range(2)]
    turn(2, "upgrade", cards, 1)
    emit("upgrade", deck=["STRIKE"]*2, selected=1, options=[0, 1], accepted=POMANDER)
    emit("confirm", slot=1)
    emit("upgraded", slot=1, levels=[0, 1])
    emit("proceed", inventory=["RELIC.POMANDER"], accepted=POMANDER)
    scenes.append((11, "NMapScreen"))
    points = [dict(row=1, col=1), dict(row=1, col=4)]
    turn(3, "travel", points, 1)
    emit("travel", options=points, selected=1, visited=1)
    emit("arrived", row=1, col=4, room="CombatRoom", visited=2)
    assert not read_opening(actions, scenes)["complete"]
    scenes.append((16, "NCombatRoom"))
    assert read_opening(actions, scenes)["complete"]
    for stop in range(len(actions)):
        assert not read_opening(actions[:stop], scenes)["complete"]
    for step, change in ((3, dict(token=uuid4().hex)), (7, dict(selected=0)),
                         (9, dict(levels=[1, 0])), (13, dict(selected=0)), (14, dict(col=1))):
        bad = copy.deepcopy(actions)
        bad[step]["data"].update(change)
        with pytest.raises(ValueError):
            read_opening(bad, scenes)
