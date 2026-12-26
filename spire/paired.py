"""Small, sequential, seen-seed comparisons on the local research host."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory

from .contracts import Policy
from .direct import validate_limits
from .library import Library
from .p1 import Vocabulary
from .play import play
from .records.evidence import _digest, _expect, _load
from .records.session import read_journal
from .selection import Player, Selection, local_player, recorded_player, restore_player


@dataclass
class _Side:
    player: Selection | None
    policy: Policy
    identity: dict
    vocab_sha256: str
    vocab: Vocabulary


def _prepare(library, player, pin=None, *, recorded=None):
    with TemporaryDirectory() as temp:
        root = Path(temp) / "player"
        if recorded is not None:
            policy, identity = recorded_player(library, root, recorded, player)
            player = None
        elif isinstance(player, Player):
            if pin is not None:
                raise ValueError("checkpoint pin requires a local experiment")
            policy, identity = restore_player(library, root, player)
            player = Player(player.name, player.weights, identity["set_sha256"])
        else:
            policy, identity = local_player(player, root, checkpoint_pin=pin)
        raw = (root / "vocab.json").read_bytes()
    return _Side(player, policy, identity, hashlib.sha256(raw).hexdigest(), Vocabulary.loads(raw))


def _differences(expected, actual, path):
    """Locate mismatches without coercing true to 1, or trusting fields as paths."""
    if type(expected) is not type(actual):
        yield path
    elif isinstance(expected, dict):
        for key in sorted(expected.keys() | actual.keys()):
            field = f"{path}.{key}"
            if key not in expected or key not in actual:
                yield field
            else:
                yield from _differences(expected[key], actual[key], field)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            yield f"{path}.length"
        for i, (a, b) in enumerate(zip(expected, actual)):
            yield from _differences(a, b, f"{path}[{i}]")
    elif expected != actual:
        yield path


def _require_same(expected, actual, path):
    mismatch = next(_differences(expected, actual, path), None)
    if mismatch:
        raise ValueError(f"recording mismatch: {mismatch}")


def _score(folder, side, *, host, seed, budget, limit, issued=None):
    journal = read_journal(folder, side.vocab)
    start, receipt = journal.start, journal.receipt
    if issued is not None:
        _require_same(issued, receipt, "receipt")
    _expect(start, seed=seed, host=host["name"], host_pin=host["sha256"], budget=budget, limit=limit)
    for record in (start, receipt):
        _require_same(side.identity, record["player"], "player")
    meta = host["set"]["metadata"]
    _expect(start["runtime"], vocab_sha256=side.vocab_sha256, sts2_mvid=meta["sts2_mvid"],
            sts2_dll_sha256=meta["sts2_dll_sha256"], headless_dll_sha256=meta["headless_dll_sha256"])
    progress = _digest(start, "progress_sha256")
    for step, turn in enumerate(journal.turns):
        if side.policy.choose(turn.frame, step=step, budget=budget).index != turn.action:
            raise ValueError(f"recorded action differs at turn {step + 1}")
    row = {k: receipt[k] for k in ("status", "steps", "events_sha256")}
    if not receipt["ok"]:
        return row, None
    row.update(won=receipt["won"], floor=receipt["floor"], reward=receipt["reward"],
               progress_sha256=progress)
    return row, journal


def _match(row, left, right):
    """Attribute only the first changed choice on a shared trajectory."""
    a, b = row["source"], row["alternative"]
    if left is None or right is None:
        return dict(paired=False, reason="unsettled or unverified game")
    if a["progress_sha256"] != b["progress_sha256"]:
        return dict(paired=False, reason="different starting progress")
    for turn, (x, y) in enumerate(zip(left.turns, right.turns), 1):
        if x.frame != y.frame:
            return dict(paired=False, reason=f"different inputs before any changed choice at turn {turn}")
        if x.action != y.action:
            return dict(paired=True, first_change=dict(turn=turn, source=x.action, alternative=y.action))
    if any(a[k] != b[k] for k in ("steps", "status", "won", "floor", "reward")):
        return dict(paired=False, reason="different endings without a changed choice")
    return dict(paired=True, first_change=None)


def _summary(rows):
    pairs = [(r["source"], r["alternative"]) for r in rows if r["paired"]]
    both = [b["steps"] - a["steps"] for a, b in pairs if a["won"] and b["won"]]
    result = dict(requested=len(rows), paired=len(pairs), unpaired=len(rows) - len(pairs),
                  both_won=len(both), both_lost=sum(not a["won"] and not b["won"] for a, b in pairs),
                  source_only_won=sum(a["won"] and not b["won"] for a, b in pairs),
                  alternative_only_won=sum(b["won"] and not a["won"] for a, b in pairs))
    for side in ("source", "alternative"):
        settled = [r[side] for r in rows if "won" in r[side]]
        result[side] = dict(settled=len(settled), wins=sum(r["won"] for r in settled),
                            budget_losses=sum(r["status"] == "budget_loss" for r in settled),
                            cutoffs=sum(r[side]["status"] == "max_steps" for r in rows),
                            errors=sum(r[side]["status"] == "error" for r in rows),
                            mean_reward=fmean(r["reward"] for r in settled) if settled else None)
    result["paired_alternative_minus_source"] = dict(
        mean_reward=fmean(b["reward"] - a["reward"] for a, b in pairs) if pairs else None,
        win_percentage_points=100 * fmean(b["won"] - a["won"] for a, b in pairs) if pairs else None,
        mean_steps_when_both_won=fmean(both) if both else None)
    return result


def _save(path, record):
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def _limits(seeds, budget, limit):
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("expected a nonempty list of development seeds")
    for seed in seeds:
        limit = validate_limits(seed, budget, limit)
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate development seed")
    return limit


def _plan(seeds, budget, limit, selected, sides):
    if sides["source"].vocab_sha256 != sides["alternative"].vocab_sha256:
        raise ValueError("different player vocabularies")
    return dict(schema="spire/paired-development-1", seeds=list(seeds), host=selected["name"],
                host_pin=selected["sha256"], budget=budget, limit=limit,
                vocab_sha256=sides["source"].vocab_sha256,
                players={name: side.identity for name, side in sides.items()})


def _panel(destination, plan, selected, sides, *, run=None):
    """Derive all rows from the ordered plan. Only paired supplies a launcher."""
    rows = []
    for i, seed in enumerate(plan["seeds"], 1):
        row = dict(seed=seed, directory=str(i))
        episodes = []
        for name, side in sides.items():
            folder = destination / str(i) / name
            try:
                issued = run(folder, side, seed) if run is not None else None
                row[name], episode = _score(folder, side, host=selected, seed=seed,
                                            budget=plan["budget"], limit=plan["limit"], issued=issued)
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, OverflowError, TimeoutExpired) as exc:
                row[name] = dict(status="error", error=type(exc).__name__, detail=str(exc))
                episode = None
            episodes.append(episode)
        row.update(_match(row, *episodes))
        rows.append(row)
    summary = _summary(rows)
    return dict(ok=summary["unpaired"] == 0, plan=plan, summary=summary, rows=rows)


def paired(library: Library, destination: Path, *, source: Selection, alternative: Selection,
           host: str, seeds: list[str], budget: int = 0, limit: int | None = None,
           host_pin: str | None = None, source_checkpoint_pin: str | None = None,
           checkpoint_pin: str | None = None) -> dict:
    """Play both sides from scratch. Never replay a failed attempt or overwrite a panel."""
    if destination.resolve().is_relative_to(library.root):
        raise ValueError("run outside the retained library")
    if destination.exists():
        raise FileExistsError(destination)
    if budget and limit is not None:
        raise ValueError("choose a limit or a scored budget")
    limit = _limits(seeds, budget, 4096 if limit is None else limit)
    selected = library.read(host, expected_sha256=host_pin)
    _expect(selected["set"]["metadata"], kind="host")
    sides = dict(source=_prepare(library, source, source_checkpoint_pin),
                 alternative=_prepare(library, alternative, checkpoint_pin))
    plan = _plan(seeds, budget, limit, selected, sides)

    def run(folder, side, seed):
        pin = None if isinstance(side.player, Player) else side.identity["checkpoint_sha256"]
        return play(library, folder, player=side.player, checkpoint_pin=pin, seed=seed,
                    host=host, host_pin=selected["sha256"], budget=budget, limit=limit)

    destination.mkdir(mode=0o700, parents=True)
    _save(destination / "plan.json", plan)
    result = _panel(destination, plan, selected, sides, run=run)
    _save(destination / "result.json", result)
    return result


def review_paired(library: Library, folder: Path, *, from_trained: Path | None = None,
                  trained: Path | None = None) -> dict:
    """Read the ordered request and both sealed games per seed, then compare the published result."""
    plan = _load((folder / "plan.json").read_bytes())
    _expect(plan, schema="spire/paired-development-1")
    seeds, budget = plan["seeds"], plan["budget"]
    limit = _limits(seeds, budget, plan["limit"])
    if not isinstance(plan["host"], str):
        raise ValueError("expected a host name")
    selected = library.read(plan["host"], expected_sha256=_digest(plan, "host_pin"))
    _expect(selected["set"]["metadata"], kind="host")
    sides = {}
    for name, path in (("source", from_trained), ("alternative", trained)):
        recorded = plan["players"][name]
        if not isinstance(recorded, dict) or "name" in recorded and not isinstance(recorded["name"], str):
            raise ValueError(f"invalid {name} player")
        if "name" not in recorded and path is None:
            option = "--from-trained" if name == "source" else "--trained"
            raise ValueError(f"supply {option} with the recorded {name} training output")
        sides[name] = _prepare(library, path, recorded=recorded)
    _require_same(_plan(seeds, budget, limit, selected, sides), plan, "plan")
    result = _panel(folder, plan, selected, sides)
    try:
        original = _load((folder / "result.json").read_bytes())
        differences = list(_differences(result, original, "result"))
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        differences = [f"result.json: {type(exc).__name__}: {exc}"]
    result.update(result_matches=not differences, differences=differences,
                  ok=result["ok"] and not differences)
    return result
