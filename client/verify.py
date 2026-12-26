"""Check the captured stdout from one isolated process against its selected package."""
import argparse
import json
from pathlib import Path
from uuid import UUID

from client.build import (SHOP_VERSIONS, TREASURE_VERSIONS, EVENT_VERSIONS, ROOM_VERSIONS,
                          COMBAT_VERSIONS, CONTROL_VERSIONS, read_package)

PREFIX = "SpireObserver "


def check_loaded(data, receipt):
    for name in ("observer", "godot", "game"):
        module = data[name]
        if module["sha256"] != receipt[name] or not UUID(module["mvid"]).int:
            raise ValueError(f"unexpected module: {name}")
    for key in ("version", "manifest_sha256", "executable_sha256"):
        if data[key] != receipt[key]:
            raise ValueError(f"unexpected {key}")
    if data["control"] is not (receipt["version"] in CONTROL_VERSIONS) or data["input_capture"] is not False:
        raise ValueError("unexpected control mode")
    if type(data["copied_saves"]) is not bool:
        raise ValueError("missing client save-copy status")


def _observe(turn, event, seq):
    if (turn is None or type(event["scene"]) is not int or event["scene"] != turn["scene"]
            or set(event) != {"scene", "phase"}):
        raise ValueError("treasure event without matching scene")
    phase = event["phase"]
    facts = turn["events"]
    if phase in ("take", "skip") and not facts:
        turn["vote"] = phase
    elif phase == "award" and not turn["awarded"] and turn["vote"] != "skip":
        turn["awarded"] = True
    elif phase == "added" and turn["awarded"] and not turn["added"]:
        turn["added"] = True
    elif phase == "skip_exit" and turn["vote"] == "skip" and not turn["awarded"]:
        turn.update(exited=True, outcome="skipped")
    elif phase == "exit":
        turn["exited"] = True
        if turn["vote"] == "take" and turn["added"]:
            turn["outcome"] = "obtained"
    elif phase != "lost":
        raise ValueError(f"unexpected treasure phase {phase}")
    facts[phase] = seq
    return None if turn["exited"] or phase == "lost" else turn


def verify(package: Path, lines, pid: int, session: UUID) -> dict:
    receipt = read_package(package)
    if pid <= 0 or not session.int:
        raise ValueError("expected process ID and fresh session")
    loaded = None
    current = None
    turns = []
    chest_frames = []
    route = receipt["version"] in CONTROL_VERSIONS
    tracks = route or receipt["version"] == "0.2.0"
    actions, scenes = [], []
    seq = visible = 0
    previous = change = None
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        event = json.loads(line[len(PREFIX):])
        seq += 1
        if (event["session"] != str(session) or type(event["pid"]) is not int
                or event["pid"] != pid or type(event["sequence"]) is not int
                or event["sequence"] != seq):
            raise ValueError(f"wrong session, process or sequence at event {seq}")
        data = event["data"]
        if seq == 1 and event["kind"] == "loaded":
            check_loaded(data, receipt)
            loaded = data
            continue
        if loaded and route and event["kind"] not in ("scene", "treasure"):
            actions.append(event)
            continue
        if loaded and tracks and event["kind"] == "treasure":
            current = _observe(current, data, seq)
            previous = None
            continue
        if loaded is None or event["kind"] != "scene":
            raise ValueError(f"unexpected observer event {seq}: {event['kind']}")
        if (data["controller"] != "unknown" or data["local_single_player"] is not True
                or type(data["run"]) is not int or data["run"] < 1):
            raise ValueError("unknown seat or unsupported controller claim")
        if current and current["run"] != data["run"]:
            current = None
        screen = data["visible"]
        if screen is not None:
            if not isinstance(screen, str) or not screen:
                raise ValueError("missing visible screen name")
            visible += 1
        if route:
            if data["run"] != 1:
                raise ValueError("unexpected second run")
            scenes.append((seq, screen))
        chest = data["treasure"]
        if chest is None:
            previous = None
            continue
        if (screen != "NTreasureRoom" or not isinstance(chest["room"], str)
                or not chest["room"].isdigit() or chest["button"] not in (None, "skip", "proceed")
                or not isinstance(chest["holders"], list)):
            raise ValueError("inconsistent treasure screen")
        for holder in chest["holders"]:
            if (type(holder["index"]) is not int or holder["index"] < 0
                    or not isinstance(holder["relic"], str) or not holder["relic"]
                    or type(holder["enabled"]) is not bool):
                raise ValueError("invalid visible relic")
        room = (data["run"], chest["room"])
        chest_frames.append((seq, chest))
        if tracks:
            if type(chest["matched"]) is not bool:
                raise ValueError("missing synchronizer check")
            if current and current["room"] != room[1]:
                raise ValueError("treasure room changed without exit")
            if chest["matched"]:
                holders = chest["holders"]
                if (current or len(holders) != 1 or holders[0]["index"] != 0
                        or not holders[0]["enabled"]):
                    raise ValueError("inconsistent matched offer")
                current = dict(scene=seq, run=room[0], room=room[1], relic=holders[0]["relic"],
                               vote=None, awarded=False, added=False, exited=False,
                               outcome="unknown", events={})
                turns.append(current)
        if (change is None and previous is not None and previous[0] == room
                and not previous[1]["holders"] and chest["holders"]):
            change = dict(run=room[0], room=room[1], before=seq - 1, after=seq,
                          holders=chest["holders"])
        previous = (room, chest)
    if loaded is None:
        raise ValueError("no observed load for this session")
    opening = combat = rooms = None
    if route:
        from client.route import read_opening
        if receipt["version"] in ROOM_VERSIONS and actions and actions[0]["kind"] == "rooms_start":
            from client.rooms import read_rooms
            opening, rooms = read_rooms(
                actions, scenes, events=receipt["version"] in EVENT_VERSIONS,
                treasures=turns if receipt["version"] in TREASURE_VERSIONS else None,
                chest_frames=chest_frames, shops=receipt["version"] in SHOP_VERSIONS)
        elif receipt["version"] in COMBAT_VERSIONS:
            from client.combat import read_combat
            cut = next((i + 1 for i, e in enumerate(actions) if e["kind"] == "arrived"), len(actions))
            opening = read_opening(actions[:cut], scenes)
            combat = read_combat(actions[cut:], scenes, opening, legacy=receipt["version"] == "0.5.0")
        else:
            opening = read_opening(actions, scenes)
    return dict(package=package.name, session=str(session), pid=pid, loaded=loaded,
                visible_samples=visible, treasure_appeared=change, controller="unknown",
                treasure_turns=turns, actions=actions, opening=opening,
                **({"rooms": rooms} if rooms is not None else {}),
                **({"combat": combat} if combat is not None else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("stdout", type=Path)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--session", type=UUID, required=True)
    parser.add_argument("--require", choices=("load", "scene", "treasure", "turn", "opening", "combat", "battle", "rooms"), required=True)
    args = parser.parse_args()
    try:
        with args.stdout.open() as lines:
            result = verify(args.package, lines, args.pid, args.session)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
        print(json.dumps(dict(ok=False, detail=str(error))))
        return 2
    met = {"load": True, "scene": result["visible_samples"] > 0,
           "treasure": result["treasure_appeared"] is not None,
           "combat": result.get("combat", {}).get("complete", False),
           "rooms": result.get("rooms", {}).get("complete", False),
           "battle": result.get("combat", {}).get("outcome") in ("won", "lost"),
           "opening": bool(result["opening"] and result["opening"]["complete"]),
           "turn": any(t["outcome"] != "unknown" for t in result["treasure_turns"])}[args.require]
    print(json.dumps(dict(ok=met, required=args.require, **result)))
    return 0 if met else 1


if __name__ == "__main__":
    raise SystemExit(main())
