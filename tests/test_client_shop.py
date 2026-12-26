"""Synthetic UI receipts for standard shop navigation. No game launched."""
from copy import deepcopy
import json
from uuid import uuid4

import pytest

from client.route import answer, example
from spire.records.client import _index
from tests.test_client_events import _run
from tests.test_client_treasure import _read


def _shop(count=3):
    base = _run(upgrade=True)
    cut = max(i for i, event in enumerate(base) if event["kind"] == "arrived") + 1
    records = base[:cut]
    records[-1]["data"]["room"] = "MerchantRoom"
    state = deepcopy(next(e["data"]["position"] for e in reversed(records)
                          if e["kind"] == "offer" and e["data"]["kind"] == "event"))
    turn = sum(e["kind"] == "reply" for e in records)

    def emit(kind, /, **data):
        records.append(dict(kind=kind, data=deepcopy(data)))

    def screen(visible):
        emit("scene", run=1, controller="unknown", local_single_player=True, visible=visible, treasure=None)

    def choose(options, index, position):
        nonlocal turn
        turn += 1
        token = uuid4().hex
        emit("offer", kind="shop", turn=turn, token=token, options=options, position=position)
        emit("reply", turn=turn, token=token, index=index)
        emit("shop", **options[index])

    room = "73"
    front = [dict(room=room, action=a) for a in ("open", "proceed")]
    screen("NStandardMerchantRoom")
    if count is not None:
        choose(front, 0, state)
        screen("NMerchantInventory")
        emit("shop_opened", room=room, after=state)
        stock = [dict(slot=0, kind="card", id="A", level=0, cost=20),
                 dict(slot=1, kind="potion", id="P", level=None, cost=10),
                 dict(slot=2, kind="relic", id="R2", level=None, cost=25),
                 dict(slot=3, kind="potion", id="P2", level=None, cost=5),
                 dict(slot=4, kind="relic", id="R3", level=None, cost=100),
                 dict(slot=5, kind="removal", id=None, level=None, cost=30)]
        for i in range(count+1):
            menu = [dict(room=room, action="buy", offer=item) for item in stock
                    if item["slot"] < 3 or (item["slot"] == 3 and i < 2)]
            menu.append(dict(room=room, action="back"))
            choose(menu, len(menu)-1 if i == count else 0, dict(resources=state, stock=stock))
            if i == count:
                break
            item = stock.pop(0)
            state["gold"] -= item["cost"]
            if i == 0:
                state["deck"].append(dict(card="A", level=0))
            elif i == 1:
                state["potions"][0] = "P"
            else:
                state["relics"].append("R2")
            emit("shop_bought", room=room, slot=i, after=state)
        screen("NStandardMerchantRoom")
        emit("shop_closed", room=room, after=state)
    choose(front, 1, state)
    screen("NMapScreen")
    emit("shop_map", room=room, after=state)
    turn += 1
    token = uuid4().hex
    points = [dict(row=4, col=0, type="Monster")]
    emit("offer", kind="travel", turn=turn, token=token, options=points)
    emit("reply", turn=turn, token=token, index=0)
    emit("travel", options=points, selected=0, visited=4)
    emit("shop_exit", room=room)
    emit("arrived", row=4, col=0, visited=5, room="CombatRoom")
    for e in base[cut:]:
        if e["kind"] == "offer":
            turn += 1
        if e["kind"] in ("offer", "reply"):
            e["data"]["turn"] = turn
        records.append(e)
    return records


@pytest.mark.parametrize("count", [None, 0, 1, 3])
def test_shop_successors_and_exit(count, monkeypatch):
    records = _shop(count)
    result = _read(monkeypatch, records, "0.10.2")
    for version in ("0.10.0", "0.10.1"):
        assert result["rooms"] == _read(monkeypatch, records, version)["rooms"]
    assert result["rooms"]["complete"]
    shop, = result["rooms"]["shops"]
    assert shop["left"] and len(shop["purchases"]) == (count or 0)
    cases, _ = _index(result["actions"])
    assert all(c["effect"] for c in cases)
    leave = next(c for c in reversed(cases) if c["offer"]["kind"] == "shop")
    assert leave["effect"]["kind"] == "shop_exit" and leave["map"]["kind"] == "shop_map"
    assert cases[leave["turn"]]["effect"]["kind"] == "arrived"
    if count is None:
        with pytest.raises(ValueError):
            _read(monkeypatch, records, "0.9.0")


def test_shop_interrupted_before_delivery_or_exit(monkeypatch):
    records = _shop(1)
    for kind in ("shop_bought", "shop_exit"):
        end = next(i for i, e in enumerate(records) if e["kind"] == kind)
        prefix = records[:end] + [dict(kind="boundary", data=dict(reason="interruption"))]
        result = _read(monkeypatch, prefix, "0.10.0")
        assert not result["rooms"]["complete"] and not result["rooms"]["shops"][0]["left"]
        cases, _ = _index(result["actions"])
        last = next(c for c in reversed(cases) if c["offer"]["kind"] == "shop")
        assert last["effect"] is None


@pytest.mark.parametrize("error", ["slot", "submission", "gold", "card", "potion", "relic", "room", "menu", "screen", "exit"])
def test_shop_rejects_unsupported_receipts(error, monkeypatch):
    records = _shop()
    first, second, third = [e["data"] for e in records if e["kind"] == "shop_bought"]
    if error == "slot":
        first["slot"] = False
    elif error == "submission":
        next(e["data"]["offer"] for e in records
             if e["kind"] == "shop" and e["data"]["action"] == "buy")["slot"] = False
    elif error == "gold":
        first["after"]["gold"] += 1
    elif error == "card":
        first["after"]["deck"].pop()
    elif error == "potion":
        second["after"]["potions"][0] = "wrong"
    elif error == "relic":
        third["after"]["relics"].pop()
    elif error == "room":
        next(e for e in records if e["kind"] == "shop_exit")["data"]["room"] = "74"
    elif error == "menu":
        next(e for e in records if e["kind"] == "offer" and e["data"]["kind"] == "shop")["data"]["options"].pop()
    elif error == "screen":
        next(e for e in records if e["data"].get("visible") == "NMerchantInventory")["data"]["visible"] = "NMapScreen"
    else:
        records.remove(next(e for e in records if e["kind"] == "shop_exit"))
    with pytest.raises(ValueError):
        _read(monkeypatch, records, "0.10.0")


def test_external_program_receives_stock_and_chooses(tmp_path):
    offers = [e["data"] for e in _shop() if e["kind"] == "offer" and e["data"]["kind"] == "shop"]
    assert offers[0]["options"][example("shop", offers[0]["options"])]["action"] == "proceed"
    offer = offers[1]
    turn = offer["turn"]
    (tmp_path / f"{turn}.offer").write_text(json.dumps(offer))

    def buy(kind, moves):
        assert kind == "shop" and len(moves[0]["position"]["stock"]) == 6
        return next(i for i, m in enumerate(moves) if m.get("offer", {}).get("id") == "P")

    assert answer(tmp_path, turn, buy)["index"] == 1
