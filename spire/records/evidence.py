"""DirectHost facts shared by historical reports and new on-disk sessions."""
import json
import math
import re
from typing import Any

Record = dict[str, Any]


def _unique(fields: list[tuple[str, Any]]) -> Record:
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def _load(raw: bytes) -> Record:
    value = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value


def _expect(record: Record, **fields: Any) -> None:
    for name, expected in fields.items():
        if type(record[name]) is not type(expected) or record[name] != expected:
            raise ValueError(f"recording mismatch: {name}")


def _number(record: Record, field: str, minimum: int = 0) -> int:
    value = record[field]
    if type(value) is not int or not minimum <= value < 2**64:
        raise ValueError(f"invalid {field}")
    return value


def _digest(record: Record, field: str) -> str:
    value = record[field]
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError(f"invalid {field}")
    return value


def _loss_class(level: int, floor: int, bosses: int, budget: bool) -> int:
    """Direct host TerminalOutcomeClass. A budget may expire just after a boss."""
    if budget:
        if (floor, bosses) in ((17, 1), (33, 2)):
            return floor + 1
        if level == 10 and floor == 48:
            return 52 if bosses >= 3 else 48
    if level == 10 and floor >= 49:
        return 52 if bosses >= 3 else 51
    if floor == 35 and bosses == 1:
        return 50
    return min(floor, 48)


def _settled(result: Record, inputs: Record, clock: int) -> bool:
    """Only the direct worker's explicit budget settlement can count as a budget loss."""
    level = inputs["ascension"]
    count = _number(result, "steps", 1)
    limit = inputs["max_steps_per_episode"]
    outcome = _number(result, "outcome_class")
    floor = _number(result, "floor")
    reason = result.get("termination_reason")
    if (
        (limit and count > limit)
        or outcome >= (53 if level == 10 else 51)
        or reason not in (None, "terminal", "budget_loss")
        or result.get("status", "finished") not in ("finished", "terminal")
        or any(
            result.get(flag, False) is not False
            for flag in ("unknown", "missing_receipt", "max_steps", "truncated")
        )
    ):
        raise ValueError("unsettled episode or invalid length")
    won = outcome == 49
    _expect(result, arm="greedy", save_start=False, problem=False, ascension=level, won=won)
    for field in ("winner", "victory"):
        if field in result and result[field] is not won:
            raise ValueError("conflicting terminal outcome")
    if "result" in result:
        labels = ("win", "won", "victory", "true") if won else ("loss", "lost", "defeat", "false")
        if str(result["result"]).strip().lower() not in labels:
            raise ValueError("conflicting terminal result")
    finish, total = (49, 4) if level == 10 else (48, 3)
    bosses = _number(result, "bosses_cleared")
    if floor >= 2**31 or bosses > total:
        raise ValueError("invalid floor or boss count")
    if not won and outcome != _loss_class(level, floor, bosses, reason == "budget_loss"):
        raise ValueError("recorded floor and bosses disagree with terminal class")
    if reason != "budget_loss":
        return False
    hp, reward = result["hp"], result["reward"]
    expected = 0.5 * min(floor / finish, 1.0) ** 2 + 0.1 * bosses
    if (
        won
        or count != clock
        or type(hp) not in (int, float)
        or hp != 0
        or type(reward) not in (int, float)
        or not 0 <= reward <= 1
        or not math.isclose(reward, expected, abs_tol=1e-6)
    ):
        raise ValueError("invalid budget loss")
    return True
