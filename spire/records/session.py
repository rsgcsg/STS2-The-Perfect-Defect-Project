"""Read a sealed single-policy DirectHost session without launching the host."""
import base64
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from ..contracts import Episode, Turn
from ..p1 import Vocabulary
from ..p1.wire import unpack_wire_row
from .evidence import _digest, _expect, _load, _number, _settled


def _events(folder: Path):
    receipt = _load((folder / "receipt.json").read_bytes())
    digest = hashlib.sha256()
    with (folder / "events.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield _load(line)
    _expect(receipt, events_sha256=digest.hexdigest())
    yield dict(event="receipt", result=receipt)


@dataclass(frozen=True)
class Journal:
    start: dict
    turns: tuple[Turn, ...]
    receipt: dict


def read_journal(folder: Path, vocabulary: Vocabulary) -> Journal:
    """Verify a sealed greedy journal, including an explicitly unscored cutoff."""
    events = _events(folder)

    def take(event):
        item = next(events, None)
        if item is None or item.get("event") != event:
            raise ValueError(f"incomplete recording: expected {event}")
        return item

    start = take("start")
    _expect(start, schema="spire/direct-greedy-1", controller="policy")
    snapshot = _number(start, "snapshot", 1)
    budget = _number(start, "budget")
    limit = _number(start, "limit", 1)
    if budget and budget != limit:
        raise ValueError("inconsistent visible clock")
    turns = []
    while True:
        step = len(turns)
        attempt = take("attempt")
        _expect(attempt, step=step, snapshot=snapshot)
        frame = base64.b64decode(attempt["public_input"], validate=True)
        action = _number(attempt, "index")
        if action >= unpack_wire_row(frame, vocabulary=vocabulary).actions.count:
            raise ValueError("attempt outside public catalog")
        ack = take("commit")["ack"]
        _expect(ack, episode_id=1, receipt_id=step + 1, step_index=step,
                status="Delivered", ascension=0)
        successor = _number(ack, "successor", 1)
        if snapshot == successor:
            raise ValueError("unchanged successor")
        turns.append(Turn(frame, action))
        snapshot = successor
        if ack["terminal"] is True:
            break
        cutoff = not budget and len(turns) == limit
        _expect(ack, terminal=False, next_flags=8 if cutoff else 1, outcome_class=0, reward=0.)
        if cutoff:
            break
        if len(turns) >= limit:
            raise ValueError("no terminal commit at the limit")

    end = take("exit")["result"]
    _expect(end, type="direct_exit", episode=1, episode_id=1, steps=len(turns))
    receipt = take("receipt")["result"]
    _expect(receipt, ok=ack["terminal"], seed=start["seed"], player=start["player"], host=start["host"],
            host_pin=start["host_pin"], steps=len(turns), status=end["status"])
    if next(events, None) is not None:
        raise ValueError("extra session data")
    runtime = start["runtime"]
    _expect(runtime, direct_input="p1v3-direct-2")
    for key in ("vocab_sha256", "headless_dll_sha256", "sts2_dll_sha256"):
        _digest(runtime, key)
    _digest(start["player"], "checkpoint_sha256")
    _number(start["player"], "version")
    if not ack["terminal"]:
        _expect(end, status="max_steps", arm="greedy", save_start=False, problem=False, seed=start["seed"])
        if any(key in record for record in (end, receipt)
               for key in ("terminal", "victory", "won", "reward", "floor", "outcome_class")):
            raise ValueError("unscored cutoff claims a result")
        return Journal(start, tuple(turns), receipt)

    _expect(end, terminal=True, snapshot=snapshot, outcome_class=_number(ack, "outcome_class"))
    if end["status"] not in ("terminal", "budget_loss"):
        raise ValueError("not a settled game")
    _expect(ack, next_flags=16 if end["status"] == "budget_loss" else 0)
    for key in ("reward", "hp_target"):
        if (type(ack[key]) not in (int, float) or type(end[key]) not in (int, float)
                or not math.isfinite(ack[key]) or not math.isclose(ack[key], end[key], rel_tol=1e-6)):
            raise ValueError(f"terminal commit disagrees on {key}")
    _settled(dict(end, termination_reason=end["status"], status="finished",
                  won=end["victory"], hp=end["hp_target"]),
             dict(ascension=0, max_steps_per_episode=limit), budget)
    _expect(receipt, won=end["victory"], floor=end["floor"], outcome_class=end["outcome_class"])
    if "reward" in receipt:  # Earlier single-game receipts left reward in the journal only.
        _expect(receipt, reward=end["reward"])
    return Journal(start, tuple(turns), receipt)


def read_session(folder: Path, vocabulary: Vocabulary) -> tuple[dict, Episode]:
    """Only a settled game is an episode."""
    journal = read_journal(folder, vocabulary)
    start, receipt = journal.start, journal.receipt
    if not receipt["ok"]:
        raise ValueError("unscored cutoff: no settled outcome")
    runtime = start["runtime"]
    return start, Episode(journal.turns, start["player"]["checkpoint_sha256"],
                          runtime["vocab_sha256"], start["player"]["version"], start["budget"],
                          runtime["headless_dll_sha256"], runtime["sts2_dll_sha256"],
                          receipt["won"], receipt["floor"], receipt["status"] == "budget_loss")
