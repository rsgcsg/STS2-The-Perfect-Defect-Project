"""Offline index of isolated client decisions. No launch, dispatch or resumption."""
import hashlib
import json
from pathlib import Path
from uuid import UUID

from client.build import MOD, PIN
from client.verify import verify

from .evidence import _expect, _load, _number


def _same(left, right, label):
    # Nested equality in Python would silently accept True for index 1.
    if json.dumps(left, sort_keys=True, allow_nan=False) != json.dumps(right, sort_keys=True, allow_nan=False):
        raise ValueError(f"conflicting {label}")


def _index(actions):
    """Index observations already checked by the version-specific reader."""
    cases = []
    tokens = set()
    boundary = pending_event = pending_chest = pending_shop = None
    for event in actions:
        kind, data = event["kind"], event["data"]
        fact = dict(sequence=event["sequence"], kind=kind, data=data)
        if kind in ("boundary", "stopped"):
            boundary = fact
        elif kind == "offer":
            turn = len(cases) + 1
            _expect(data, turn=turn)
            # A clean stop can precede the verifier's matching submission.
            token = data["token"]
            if (not isinstance(token, str) or UUID(token).hex != token or token in tokens
                    or not isinstance(data["options"], list) or not data["options"]):
                raise ValueError("invalid or repeated client offer")
            tokens.add(token)
            case = dict(turn=turn, offer=data, sequence=event["sequence"], reply=None,
                        submission=None, queued=None, effect=None)
            cases.append(case)
            if data["kind"] == "card_reward":
                cases[-2]["follow_up_turn"] = turn
        elif kind == "reply":
            case["reply"] = fact
        elif kind in ("choose", "upgrade", "travel", "submit", "reward", "card_reward", "event", "event_grid", "chest", "shop"):
            case["submission"] = fact
            if kind == "event" and data["action"] == "choose":
                pending_event = case
            if kind == "chest" and data["action"] in ("take", "skip"):
                pending_chest = case
        elif kind in ("shop_opened", "shop_closed", "shop_bought"):
            case["effect"] = fact
        elif kind == "shop_map":
            case["map"] = fact
            pending_shop = case
        elif kind == "shop_exit":
            if pending_shop is None or pending_shop["submission"]["data"]["room"] != data["room"]:
                raise ValueError("shop exit without matching choice")
            pending_shop["effect"] = fact
            pending_shop = None
        elif kind == "chest_opened":
            case["effect"] = fact
        elif kind == "chest_taken":
            case["delivery"] = fact
        elif kind == "chest_map":
            if case["submission"]["data"]["action"] == "proceed":
                case["effect"] = fact
            else:
                case["map"] = fact
        elif kind == "chest_exit":
            # Exit follows a different request (travel). It confirms the earlier
            # take/skip, never the travel whose confirmation is the arrival.
            if pending_chest is None or pending_chest["submission"]["data"]["scene"] != data["scene"]:
                raise ValueError("treasure exit without matching choice")
            pending_chest["effect"] = fact
            pending_chest = None
        elif kind == "event_resolved":
            # A nested upgrade or reward has its own effect. Only resolution
            # confirms the outer choice, even if it triggered several menus.
            if pending_event is None:
                raise ValueError("event resolved without a choice")
            pending_event["effect"] = fact
            pending_event = None
        elif kind == "event_rewards_closed":
            if case["submission"]["data"]["action"] == "leave":
                case["effect"] = fact
        elif kind == "queued":
            case["queued"] = fact
        elif kind == "confirm":
            case["preview"] = fact
        elif kind == "proceed":
            # The opening inventory may only be observed after a nested upgrade.
            cases[0]["effect"] = fact
        elif kind in ("upgraded", "arrived", "played", "next_turn", "battle_end", "rewarded", "map_open",
                      "grid_added", "event_left", "dialogue_advanced"):
            case["effect"] = fact
            if kind == "rewarded" and case["offer"]["kind"] == "card_reward":
                cases[-2]["effect"] = fact
    return cases, boundary


def _controller(case, folder, replies):
    """Separate published decisions from client receipt, submission and observed effect."""
    turn, offer = case["turn"], case["offer"]
    missing = []
    menu = folder / f"{turn}.offer"
    if menu.exists():
        _same(_load(menu.read_bytes()), offer, menu.name)
    else:
        missing.append(menu.name)
    path = folder / f"{turn}.choice"
    choice = _load(path.read_bytes()) if path.exists() else None
    recorded = replies[turn - 1] if turn <= len(replies) else None
    received = case["reply"]["data"] if case["reply"] is not None else None
    for reply in (recorded, received):
        if reply is not None:
            _expect(reply, turn=turn, token=offer["token"])
    if choice is not None:
        _expect(choice, token=offer["token"])
    evidence = [item for item in (choice, recorded, received) if item is not None]
    index = None
    if evidence:
        index = _number(evidence[0], "index")
        if index >= len(offer["options"]) or any(_number(r, "index") != index for r in evidence):
            raise ValueError(f"conflicting or illegal choice at turn {turn}")
        if choice is None:
            missing.append(path.name)
        if recorded is None:
            missing.append("observer.replies")
    path = folder / f"{turn}.policy"
    if path.exists():
        import base64
        prediction = _load(path.read_bytes())
        _expect(offer, kind="combat")
        frame = base64.b64decode(offer["position"]["p1v3"], validate=True)
        _expect(prediction, token=offer["token"], turn=turn, step=turn-1, budget=8192,
                frame_sha256=hashlib.sha256(frame).hexdigest())
        selected = _number(prediction, "index")
        if (selected >= len(offer["options"]) or len(prediction["scores"]) != len(offer["options"])
                or (index is not None and index != selected)):
            raise ValueError("prediction differs from the client choice or offer")
        case["prediction"] = prediction
    status = "offered"
    if choice is not None or recorded is not None:
        status = "answered"
    if received is not None:
        status = "received"
    if case["submission"] is not None:
        status = "submitted"
    if case["queued"] is not None:
        status = "queued"
    if case["effect"] is not None:
        status = "confirmed"
    case.update(choice=choice, controller_reply=recorded, status=status, missing=missing,
                selected=offer["options"][index] if index is not None else None,
                controller="external_program" if evidence and not missing else "unknown")


def client_cases(window: Path, package: Path, *, turn: int | None = None,
                 result: Path | None = None) -> dict:
    """Return all requests or one 1-based turn. Always check the complete recording.

    The caller selects the package and window. Never follow paths in a report.
    Missing controller files leave the independent client evidence available.
    A contradictory file or invalid client trace is an error, never a retry.
    """
    if turn is not None and (type(turn) is not int or turn < 1):
        raise ValueError("expected a one-based client turn")
    report_path = window / "report.json"
    report = _load((result if result is not None else report_path).read_bytes())
    if result is not None and report_path.exists():
        _same(_load(report_path.read_bytes()), report, "window report")
    _expect(report, package=package.name, route=True)
    observer = report["observer"]
    session = UUID(report["session"])
    _expect(observer, session=str(session), requested=True)
    pid = _number(observer, "pid", 1)
    stdout = (window / "observer.stdout").read_bytes()
    observed = verify(package, stdout.decode().splitlines(), pid, session)
    loaded = observed["loaded"]
    if "staged" in report:
        _same(report["staged"], {MOD+".dll": loaded["observer"]["sha256"],
                                 MOD+".json": loaded["manifest_sha256"]}, "staged package")
    for key in ("source", "clone", "restored"):
        if key in report:
            _expect(report[key], sha256=PIN, game_sha256=loaded["game"]["sha256"],
                    godotsharp_sha256=loaded["godot"]["sha256"], executable_sha256=loaded["executable_sha256"])
    if not loaded["control"]:
        raise ValueError("expected a client control recording")
    if "observation" in report:
        _same(report["observation"], observed, "reported observation")
    cases, boundary = _index(observed["actions"])
    replies = observer.get("replies", [])
    if (not isinstance(replies, list) or len(replies) > len(cases)
            or any(not isinstance(reply, dict) for reply in replies)):
        raise ValueError("unexpected controller replies")
    folder = window / "home/turns"
    expected = {f"{case['turn']}.{suffix}" for case in cases for suffix in ("offer", "choice", "policy")}
    for path in folder.glob("*"):
        if path.suffix in (".offer", ".choice", ".policy") and path.name not in expected:
            raise ValueError(f"no client event for {path.name}")
    for case in cases:
        _controller(case, folder, replies)
    if turn is not None and turn > len(cases):
        raise ValueError("turn outside recorded client offers")

    goal = report.get("combat", False)
    if goal == "rooms":
        if not observed["actions"]:
            progress = observed["opening"]
        else:
            progress = observed["rooms"]
            _expect(progress, seed=report["seed"], limit=report["rooms"])
    elif goal is True or goal == "battle":
        progress = observed["combat"]
        goal = "battle" if goal == "battle" else "turn"
        if progress["goal"] is not None:
            _expect(progress, goal=goal)
    elif goal is False and "combat" not in observed and "rooms" not in observed:
        progress = observed["opening"]
        goal = "opening"
    else:
        raise ValueError("unexpected client control goal")
    missing = [c["turn"] for c in cases if c["missing"]]
    unconfirmed = [c["turn"] for c in cases if c["effect"] is None]
    complete = progress["complete"]
    ok = (report.get("ok") is True and complete and not missing and not unconfirmed
          and boundary is None and "observation" in report and "decision_error" not in observer)
    return dict(ok=ok, session=str(session), pid=pid, package=package.name,
                version=observed["loaded"]["version"], stdout_sha256=hashlib.sha256(stdout).hexdigest(),
                seed=observed["opening"].get("run", {}).get("seed"), goal=goal, goal_complete=complete,
                outcome=progress.get("outcome", "unknown"), boundary=boundary,
                report_ok=report.get("ok"), decision_error=observer.get("decision_error"),
                turns=len(cases), confirmed=len(cases) - len(unconfirmed), unconfirmed=unconfirmed,
                missing_turn_files=missing, client_controller=observed["controller"],
                cases=cases if turn is None else [cases[turn - 1]],
                usage=dict(debug=True, human_demonstration=False, training=False, evaluation=False))
