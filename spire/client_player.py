"""Run a retained policy on the first projected combat offer of an isolated client."""
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from client.route import example
from .library import Library
from .records.client import _same
from .records.evidence import _expect, _load
from .selection import Player, recorded_player, restore_player


def _decide(policy, identity, offer):
    # The test opening has no research-host clock. Count earlier client decisions,
    # including the scripted opening, as one step each. This is a transfer probe.
    frame = base64.b64decode(offer["position"]["p1v3"], validate=True)
    step = offer["turn"] - 1
    choice = policy.choose(frame, step=step, budget=8192)
    if len(choice.scores) != len(offer["options"]):
        raise ValueError("policy and combat offer have different action counts")
    return dict(player=identity, token=offer["token"], turn=offer["turn"], step=step, budget=8192,
                frame_sha256=hashlib.sha256(frame).hexdigest(), scores=list(choice.scores), index=choice.index)


def first_combat(library: Library, player: Player, window: Path):
    """Create the callback before launch. All other decisions use the documented example."""
    if not player.pin:
        raise ValueError("pin the retained player for the client trial")
    with TemporaryDirectory() as tmp:
        policy, identity = restore_player(library, Path(tmp) / "player", player)
    turn = 0
    attempted = False

    def decide(kind, options):
        nonlocal turn, attempted
        turn += 1
        if kind != "combat" or attempted:
            return example(kind, options)
        attempted = True
        folder = window / "home/turns"
        offer = _load((folder / f"{turn}.offer").read_bytes())
        _expect(offer, kind="combat", turn=turn)
        _same(list(options), [dict(move, position=offer["position"]) for move in offer["options"]],
              "client policy input")
        decision = _decide(policy, identity, offer)
        # Before publication: this proves a prediction, not a submission.
        with (folder / f"{turn}.policy").open("x") as stream:
            json.dump(decision, stream, allow_nan=False)
        return decision["index"]

    return decide


def verify_player(library: Library, result: dict) -> dict:
    """Run on the complete output of client_cases. No launch or action delivery."""
    case = next((case for case in result["cases"] if case["offer"]["kind"] == "combat"), None)
    if not case or "prediction" not in case:
        raise ValueError("no recorded player on the first combat offer")
    record = case["prediction"]
    with TemporaryDirectory() as tmp:
        policy, identity = recorded_player(library, Path(tmp) / "player", record["player"], None)
    actual = _decide(policy, identity, case["offer"])
    _same(record, actual, "client policy prediction")
    return dict(turn=case["turn"], player=identity, index=actual["index"],
                scores_match=True, delivery=case["status"], effect=case["effect"] is not None,
                controller_evidence_complete=not case["missing"])
