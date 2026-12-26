"""A short offline 0.115 opening. Decisions are indices into the current offer."""
import json
from pathlib import Path
from uuid import UUID

POMANDER = "NEOW.pages.INITIAL.options.POMANDER"


def example(kind, options):
    if kind in ("ancient", "reward", "event", "event_grid", "chest"):
        return 0
    if kind == "shop":
        return next(i for i, move in enumerate(options) if move["action"] in ("proceed", "back"))
    if kind == "card_reward":
        return next(i for i, move in enumerate(options) if move["action"] == "take")
    if kind == "choose":
        return options.index(POMANDER)
    if kind == "upgrade":
        return next((i for i, card in enumerate(options)
                     if i and card["card"] == options[0]["card"]), 0)
    if kind == "travel":
        return next((i for i, point in enumerate(options) if point.get("type") == "Monster"), 0)
    if kind == "combat":
        # Prefer a targeted card, then the first available play, then end.
        return next((i for i, move in enumerate(options) if move.get("target") is not None), 0)
    raise ValueError("unsupported choice")


def answer(folder: Path, turn: int, decide):
    offer = folder / f"{turn}.offer"
    if not offer.exists():
        return None
    request = json.loads(offer.read_bytes())
    token = request["token"]
    if request["turn"] != turn or UUID(token).hex != token:
        raise ValueError("wrong turn or token")
    options = request["options"]
    if not isinstance(options, list) or not options:
        raise ValueError("empty offer")
    if request["kind"] in ("combat", "reward", "card_reward", "event", "event_grid", "chest", "shop"):
        options = [dict(move, position=request["position"]) for move in options]
    index = decide(request["kind"], tuple(options))
    if type(index) is not int or not 0 <= index < len(options):
        raise ValueError("decision outside offer")
    if request["kind"] == "choose" and options[index] != POMANDER:
        raise ValueError("only the Pomander opening is supported")
    reply = dict(token=token, index=index)
    # Publish a complete reply once, never replace an earlier choice.
    tmp = folder / f"{turn}.tmp"
    with tmp.open("x") as stream:
        json.dump(reply, stream)
    (folder / f"{turn}.choice").hardlink_to(tmp)
    tmp.unlink()
    return dict(turn=turn, **reply)


def upgrade_slot(data, accepted, options, index):
    slots, deck, slot = data["options"], data["deck"], data["selected"]
    if (data["accepted"] != accepted or sorted(slots) != list(range(len(deck)))
            or [dict(slot=i, card=deck[i]) for i in slots] != options
            or slot != slots[index] or type(slot) is not int):
        raise ValueError("wrong card instance")
    return slot, deck


def read_opening(actions, scenes, *, rooms=False):
    """Validate the opening, preserving partial evidence on a clean stop."""
    expected = ("start", "started", "offer", "reply", "choose", "offer", "reply", "upgrade",
                "confirm", "upgraded", "proceed", "offer", "reply", "travel", "arrived")
    direct = rooms and len(actions) > 5 and actions[5]["kind"] == "proceed"
    if direct:
        expected = expected[:5] + expected[10:]
    if [e["kind"] for e in actions] != list(expected[:len(actions)]):
        raise ValueError("unexpected opening sequence")
    result = dict(complete=False, replies=[], stage="loaded")
    required = {"choose": "NEventRoom", "upgrade": "NDeckUpgradeSelectScreen", "travel": "NMapScreen"}
    if direct:
        del required["upgrade"]
    for event in actions:
        kind, data = event["kind"], event["data"]
        result["stage"] = kind
        if kind == "start":
            seed = data["seed"]
        elif kind == "started":
            if (data["seed"] != seed or not seed or data["character"] != "CHARACTER.DEFECT"
                    or data["ascension"] != 0 or data["mode"] != "Standard"):
                raise ValueError("wrong opening")
            result["run"] = data
        elif kind == "offer":
            request = data
            turn = len(result["replies"])+1
            action = tuple(required)[turn-1]
            options = request["options"]
            offer_kind = "ancient" if rooms and action == "choose" else action
            if (request["turn"] != turn or request["kind"] != offer_kind or not isinstance(options, list)
                    or not options or UUID(request["token"]).hex != request["token"]
                    or any(r["token"] == request["token"] for r in result["replies"])):
                raise ValueError("wrong offer")
        elif kind == "reply":
            index = data["index"]
            if (data["turn"] != turn or data["token"] != request["token"]
                    or type(index) is not int or not 0 <= index < len(options)):
                raise ValueError("unmatched reply")
            result["replies"].append(data)
        elif kind in required:
            visible = next((name for seq, name in reversed(scenes) if seq < event["sequence"]), None)
            if visible != required[kind]:
                raise ValueError("choice on wrong screen")
            if kind == "upgrade":
                slot, deck = upgrade_slot(data, chosen, options, index)
                result.update(slot=slot, card=deck[slot], same_name=deck.count(deck[slot]))
            else:
                if data["options"] != options or data["selected"] != index:
                    raise ValueError("action differs from reply")
                if kind == "choose":
                    if rooms:
                        chosen = options[index]["key"]
                        relic = options[index]["relic"]
                    else:
                        chosen = POMANDER
                        relic = "RELIC.POMANDER"
                    if not rooms and options[index] != POMANDER:
                        raise ValueError("unsupported opening choice")
                else:
                    goal = options[index]
                    visited = data["visited"]
        elif kind == "confirm":
            if data["slot"] != slot:
                raise ValueError("upgrade preview mismatch")
        elif kind == "upgraded":
            if data["slot"] != slot or data["levels"] != [int(i == slot) for i in range(len(deck))]:
                raise ValueError("upgrade applied to wrong card")
            result["levels"] = data["levels"]
        elif kind == "proceed":
            if data["accepted"] != chosen or not relic or relic not in data["inventory"]:
                raise ValueError("missing relic")
        elif kind == "arrived":
            if (data["visited"] != visited+1 or data["row"] != goal["row"] or data["col"] != goal["col"]
                    or (not rooms and data["room"] != "CombatRoom")):
                raise ValueError("wrong destination")
            result["arrival"] = data
            result["complete"] = any(seq > event["sequence"] and name == "NCombatRoom"
                                     for seq, name in scenes)
    return result
