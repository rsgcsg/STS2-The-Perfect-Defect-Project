#!/usr/bin/env python3
"""Pre-play the R15 W4/W6/W8 x per-core 6/10/12 short-window cells.

This is a CPU-only planner: it builds the real RL6 launch plan for each cell
(no GPU, no Slurm, no site paths printed) and reports the measured-budget
verdict from :mod:`r15`.  It does not submit anything.

Usage:
    python r15_short_window.py                 # table
    python r15_short_window.py --json          # machine-readable rows
    python r15_short_window.py --mixed         # also print the mixed-layout evidence

The candidate flag mirrors ``launch.py --r15-candidate``: a W6 or 10/12-per-core
cell is a projection from the R12 lower bound, not a measured fit.  W8 is
refused on one card even with the candidate flag.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r15
import rl6_launch
import run_profile

PROFILE = HERE / "rl6-r15-short.toml"
SITE = HERE / "site.example.toml"
ENV_CORES = 256


def _overrides(workers: int, per_core: int, *, allow_fallback: bool) -> list[str]:
    overrides = [
        "smoke_wall_seconds=240",
        f"rl6.inference_workers={workers}",
        f"rl6.workers_per_core={per_core}",
        f"rl6.layout_fallback={'true' if allow_fallback else 'false'}",
    ]
    preset = r15.graph_presets(workers)
    if workers > 4:
        overrides += [
            f"rl6.graph_max_graphs={preset['graph_max_graphs']}",
            "rl6.graph_batch_buckets="
            + json.dumps(preset["graph_batch_buckets"], separators=(",", ":")),
        ]
    return overrides


def sweep(*, profile_path: Path = PROFILE, site_path: Path = SITE,
          allow_candidate: bool = True, allow_fallback: bool = True
          ) -> list[dict[str, Any]]:
    """Build every cell's real plan and return the compact R15 row."""
    site = run_profile.load_site(site_path)
    rows: list[dict[str, Any]] = []
    for workers in r15.R15_INFERENCE_WORKERS:
        for per_core in r15.R15_WORKERS_PER_CORE:
            profile = run_profile.load_profile(
                profile_path, _overrides(workers, per_core,
                                         allow_fallback=allow_fallback))
            plan = rl6_launch.build_rl6_launch_plan(
                profile, site,
                Path(str(site.get("work_root") or "/tmp")) / f"run-r15-w{workers}c{per_core}",
                runtag=f"r15-w{workers}c{per_core}", card_type="A100-40",
                cards=rl6_launch.RL6_CARDS, env_cores=ENV_CORES, smoke=True,
                dry_run=True, allow_candidate=allow_candidate)
            checks = rl6_launch.checks(plan, dry_run=True)
            rows.append({
                "requested": plan["r15"]["requested"],
                "effective": plan["r15"]["effective"],
                "status": plan["r15"]["status"],
                "requested_status": plan["r15"].get("requested_status"),
                "fallback": plan["r15"]["fallback"],
                "memory": plan["r15"]["memory"],
                "graph": plan["r15"]["graph"],
                "inference_workers": plan["inference_workers"],
                "env_workers": plan["env_workers"],
                "env_workers_per_core": plan["env_workers_per_core"],
                "checks_ok": all(check["ok"] for check in checks),
                "check_failures": [check["name"] for check in checks
                                   if not check["ok"]],
            })
    return rows


def render_commands(rows: list[dict[str, Any]]) -> list[str]:
    """The exact per-cell dry-run commands; SITE.toml is a placeholder."""
    commands: list[str] = []
    for row in rows:
        requested = row["requested"]
        graph = row["graph"]
        parts = [
            "python", "tools/friday/fastchain/launch.py", "plan",
            f"r15-w{requested['inference_workers']}c{requested['workers_per_core']}",
            "--profile", "tools/friday/fastchain/rl6-r15-short.toml",
            "--site", "SITE.toml", "--cards", "3", "--card-type", "A100-40",
            "--env-cores", "256", "--smoke",
            "--set", "smoke_wall_seconds=240",
            "--set", f"rl6.inference_workers={requested['inference_workers']}",
            "--set", f"rl6.workers_per_core={requested['workers_per_core']}",
        ]
        if graph["active"]:
            parts += [
                "--set", f"rl6.graph_max_graphs={graph['max_graphs']}",
                "--set", "rl6.graph_batch_buckets=["
                + ",".join(map(str, graph["batch_buckets"])) + "]",
            ]
        if row["status"] == "candidate":
            parts.append("--r15-candidate")
        parts.append("--dry-run")
        commands.append(shlex.join(parts))
    return commands


def render(rows: list[dict[str, Any]]) -> str:
    """A short table with units and the measured-budget verdict."""
    lines = [
        ("requested   effective   status     inference MiB (low-high)   "
         "env MiB/48GiB   graph                         checks"),
    ]
    for row in rows:
        req = row["requested"]
        eff = row["effective"]
        memory = row["memory"]
        graph = row["graph"]
        graph_text = (f"cap={graph['max_graphs']},"
                      f"buckets={len(graph['batch_buckets'])}")
        lines.append(
            f"W{req['inference_workers']}/{req['workers_per_core']}pc"
            f"       W{eff['inference_workers']}/{eff['workers_per_core']}pc"
            f"       {row['status']:<9}"
            f"  {memory['inference_projected_low_mib']:>7.0f}-"
            f"{memory['inference_projected_high_mib']:<7.0f}"
            f"      {memory['env_projected_mib']:>6.0f}/49152"
            f"     {graph_text:<29}"
            f" {'ok' if row['checks_ok'] else 'blocked:' + ','.join(row['check_failures'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--json", action="store_true",
                        help="print the rows as JSON instead of a table")
    parser.add_argument("--commands", action="store_true",
                        help="print the exact per-cell dry-run commands "
                             "(SITE.toml is a placeholder)")
    parser.add_argument("--no-candidate", action="store_true",
                        help="do not admit a candidate cell (same as omitting "
                             "launch.py --r15-candidate)")
    parser.add_argument("--no-fallback", action="store_true",
                        help="refuse a refused request instead of falling back")
    parser.add_argument("--mixed", action="store_true",
                        help="also print the co-located inference evidence")
    args = parser.parse_args(argv)
    rows = sweep(profile_path=args.profile, site_path=args.site,
                 allow_candidate=not args.no_candidate,
                 allow_fallback=not args.no_fallback)
    if args.commands:
        print("\n".join(render_commands(rows)))
    elif args.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    else:
        print(render(rows))
        print("\nmemory: inference card 40,960 MiB, reserve 512 MiB; env group 48 GiB; "
              "candidate means only the lower measured bound fits or <5% env headroom.")
    if args.mixed and not args.commands:
        print(json.dumps(r15.mixed_layout_evidence(), indent=1,
                         ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
