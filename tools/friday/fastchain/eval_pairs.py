#!/usr/bin/env python3
"""Eval-only readout and same-seed pairing (rl5-eval-only.toml): `table RUN --out B.json`,
`from-paired PAIRED.csv --side a46 --checkpoint ID --suite S --out B.json`, `pair A B` (B - A;
"same" = per-seed outcome and floor equal). A baseline: one game per planned seed, keyed by
CP + action path + list. Readings as bing_eval_pairs.py / compare_final.py: official = seeds
scored on both sides; conservative = every planned seed, an unknown game a loss at its floor,
no floor 0.0; 95% interval from 10,000 paired-bootstrap resamples, random.Random(0)."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readout import BOSS_FLOORS, jsonl, public_boss_witnesses, reward_v21  # noqa: E402

UNPLAYED = {"result": None, "floor": None, "bosses_passed": 0, "last_boss_reached": False,
            "reward": None, "conservative": 0.0}
UNSTARTED = {"status": "not_started"}


def _last_boss_reached_from_witness(reached: list[Any], bosses: tuple[int, ...], asc: int) -> bool:
    """Determine whether the final Boss was reached from an explicit public `reached` list."""
    if not reached:
        return False
    final_floor = bosses[-1]
    if asc == 10:
        markers = {final_floor, 4, "4", "3b", "act3_boss2", "boss_4"}
        return any(x in markers for x in reached) or len(set(reached)) >= 4
    markers = {final_floor, 3, "3", "act3_boss", "boss_3"}
    return any(x in markers for x in reached) or len(set(reached)) >= 3


def game(r: dict[str, Any]) -> dict[str, Any]:  # a driver closed / open_refused line
    floor, asc, end = r.get("floor"), r.get("ascension", 0), r.get("terminal")
    if r.get("event") == "open_refused" or r.get("reason") == "not_started":
        return {"status": "not_started", **UNPLAYED}
    known = type(floor) is int
    done = known and r.get("reason") == "terminal" and end in ("victory", "defeat")
    done = done and not r.get("evidence_failed")
    bosses, win = (*BOSS_FLOORS, 49) if asc == 10 else BOSS_FLOORS, done and end == "victory"
    if done:
        try:
            witness = public_boss_witnesses(r)
            if witness is not None:
                cleared = witness["count"]
                reward = reward_v21(end, floor, asc, bosses_cleared=None if win else cleared)
                bosses_passed = len(bosses) if win else cleared
                reached = witness["reached"]
                if reached is not None:
                    last_boss_reached = win or _last_boss_reached_from_witness(reached, bosses, asc)
                else:
                    last_boss_reached = win or floor >= bosses[-1]
                return {"status": "finished", "result": "win" if win else "loss", "floor": floor,
                        "bosses_passed": bosses_passed, "boss_source": "witness",
                        "last_boss_reached": last_boss_reached, "reward": reward,
                        "conservative": reward if reward is not None else 0.0}
        except ValueError:
            return {"status": "unknown", "result": None, "floor": floor,
                    "bosses_passed": 0, "boss_source": "invalid_witness",
                    "last_boss_reached": False, "reward": None, "conservative": 0.0}
        reward = reward_v21(end, floor, asc)
        return {"status": "finished", "result": "win" if win else "loss", "floor": floor,
                "bosses_passed": sum(win or floor > b for b in bosses),
                "boss_source": "floor_fallback",
                "last_boss_reached": win or floor >= bosses[-1], "reward": reward,
                "conservative": reward if reward is not None else 0.0}
    # Unknown or evidence_failed: never trust unverified Boss witnesses; conservative uses
    # public floor only when evidence did not fail.
    cons = ((reward_v21("defeat", floor, asc) or 0.0)
            if (known and not r.get("evidence_failed")) else 0.0)
    return {"status": "unknown", "result": None, "floor": floor,
            "bosses_passed": sum(known and not r.get("evidence_failed") and floor > b for b in bosses),
            "boss_source": "floor_fallback",
            "last_boss_reached": known and not r.get("evidence_failed") and floor >= bosses[-1],
            "reward": None, "conservative": cons}


def baseline(checkpoint: str | None, path: str, suite: str, sha256: str | None,
             seeds: list[str], games: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"schema": "spireagent/friday-eval-baseline-1", "checkpoint": checkpoint, **extra,
            "action_path": path, "list": {"suite": suite, "sha256": sha256}, "seeds": seeds,
            "games": {s: games.get(s, {"status": "not_played", **UNPLAYED}) for s in seeds}}


def table(run: Path, action_path: str) -> dict[str, Any]:
    plan = json.loads((run / "plan.json").read_text())
    listed, games, tries = plan["eval_only"], {}, collections.Counter()
    for path in sorted(run.glob("env-*/p*/driver.jsonl")):
        for r in jsonl(path):
            if r.get("event") in ("closed", "open_refused") and r.get("seed") is not None:
                seed = r["seed"]  # only a never-started game is followed by another start
                if games.get(seed, UNSTARTED)["status"] != "not_started" \
                        or seed not in listed["seeds"]:
                    raise SystemExit(f"seed {seed} ({path}): closed twice or not listed")
                games[seed], tries[seed] = game(r), tries[seed] + 1
    games = {seed: {**g, "attempts": tries[seed]} for seed, g in games.items()}
    return baseline(listed["model"], action_path, listed["suite"], listed["sha256"],
                    listed["seeds"], games, starts_per_seed=dict(sorted(collections.Counter(
                        tries.values()).items())), note="eval_only run: its learner CPs (final one "
                    "included) hold the served weights unchanged, never a trained model")


def from_paired(path: Path, side: str, checkpoint: str, suite: str) -> dict[str, Any]:
    """`side` columns of a paired.csv (old CPU evaluator). Its unknown rows carry no floor,
    so its conservative reading is not comparable with a table's (pair leaves it out)."""
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    games = {}
    for row in rows:
        col = lambda name, row=row: row[f"{side}_{name}"]  # noqa: E731
        scored, win = col("scored") == "True", col("result") == "win"
        reward = float(col("reward")) if scored else None
        games[row["seed"]] = {
            "status": "finished" if scored else "not_started" if col("status") == "not_started"
            else "unknown", "result": col("result") or None,
            "floor": int(col("floor")) if col("floor") else None,
            "bosses_passed": max(len(json.loads(col("boss_cleared_acts") or "[]")), 3 * win),
            "last_boss_reached": win or 3 in json.loads(col("boss_reached_acts") or "[]"),
            "reward": reward, "conservative": reward if scored else 0.0}
    return baseline(checkpoint, "cpu-evaluator-old", suite, None, [r["seed"] for r in rows],
                    games, conservative_comparable=False)


def delta(a: dict[str, Any], b: dict[str, Any], seeds: list[str], key: str) -> dict[str, Any]:
    d = [float(b[s][key]) - float(a[s][key]) for s in seeds]
    if not d:
        return {"pairs": 0}
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(10000))
    return {"pairs": len(d), "mean": statistics.fmean(d), "ci95": [means[250], means[9749]],
            "higher_same_lower": [sum(v > 0 for v in d), d.count(0), sum(v < 0 for v in d)]}


def describe(x: dict[str, Any]) -> dict[str, Any]:
    games = list(x["games"].values())
    status = dict(collections.Counter(g["status"] for g in games))
    f = sorted(g["floor"] for g in games if g["status"] == "finished")
    wins = sum(g["result"] == "win" for g in games)
    out = {"checkpoint": x["checkpoint"], "action_path": x["action_path"], "note": x.get("note"),
           "planned": len(x["seeds"]), "status": status, "wins": wins,
           "last_boss_reached": sum(g["last_boss_reached"] for g in games
                                    if g["status"] == "finished")}
    if f:
        out.update({"mean_floor": statistics.fmean(f), "p10_25_75_90": [
            f[min(len(f) - 1, int(p * len(f)))] for p in (.1, .25, .75, .9)],
            "bins": {"1-16": sum(v <= 16 for v in f), "17-33": sum(17 <= v <= 33 for v in f),
                     "34-48 loss": sum(v >= 34 for v in f) - wins, "win": wins},
            "tail_floor_le10": sum(v <= 10 for v in f)})
    return out


def pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if a["list"]["suite"] != b["list"]["suite"] or sorted(a["seeds"]) != sorted(b["seeds"]):
        raise SystemExit("the two baselines are not the same eval list (suite and seeds)")
    ga, gb, seeds = a["games"], b["games"], a["seeds"]
    scored = [s for s in seeds if ga[s]["reward"] is not None and gb[s]["reward"] is not None]
    both = [s for s in seeds if ga[s]["status"] == gb[s]["status"] == "finished"]
    differ = [s for s in both if (ga[s]["result"], ga[s]["floor"], ga[s]["bosses_passed"])
              != (gb[s]["result"], gb[s]["floor"], gb[s]["bosses_passed"])]
    official = {"pairs": len(scored), "dropped": len(seeds) - len(scored),
                "reward": [statistics.fmean(g[s]["reward"] for s in scored) for g in (ga, gb)]
                if scored else None, "reward_delta": delta(ga, gb, scored, "reward"),
                "floor_delta": delta(ga, gb, scored, "floor"),
                "wins": [sum(g[s]["result"] == "win" for s in scored) for g in (ga, gb)],
                "last_boss_reached": [sum(g[s]["last_boss_reached"] for s in scored)
                                      for g in (ga, gb)]}
    return {"a": describe(a), "b": describe(b), "lists": [a["list"], b["list"]],
            "official": official, "conservative": {
                "pairs": len(seeds), "reward_delta": delta(ga, gb, seeds, "conservative")}
            if a.get("conservative_comparable", True) and b.get("conservative_comparable", True)
            else "not comparable: a side has no per-seed conservative value (paired.csv)",
            # same model on two action paths: outcome and floor per seed finished on both
            "same": {"compared": len(both), "identical": len(both) - len(differ),
                     "differ": len(differ), "differ_seeds": differ}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("table", "from-paired", "pair"))
    parser.add_argument("inputs", nargs="+", type=Path)
    for name, default in (("out", None), ("action-path", "gpu-service"), ("side", "a46"),
                          ("checkpoint", None), ("suite", None)):
        parser.add_argument(f"--{name}", default=default)
    args = parser.parse_args(argv)
    if args.command == "pair":
        print(json.dumps(pair(*(json.loads(p.read_text()) for p in args.inputs[:2])), indent=1))
        return 0
    if not args.out or (args.command == "from-paired" and not (args.checkpoint and args.suite)):
        parser.error("table needs --out; from-paired also --checkpoint and --suite")
    out = (table(args.inputs[0], args.action_path) if args.command == "table"
           else from_paired(args.inputs[0], args.side, args.checkpoint, args.suite))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(describe(out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
