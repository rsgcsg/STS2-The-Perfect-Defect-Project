#!/usr/bin/env python3
"""The one fast-chain launcher: resources + layout + run profile -> Slurm jobs.

    launch.py plan      RUNTAG --profile P --site S --cards N --card-type T [options]
    launch.py preflight RUNTAG ... (plan + every start check; submits nothing)
    launch.py submit    RUNTAG ... (preflight, then prep -> GPU with --dependency=after:
                        every prep host -> env with --dependency=after:GPU -> wait until
                        every prep host runs, then until gpu.sh confirms its start)

Options: --layout L (default: the profile's default layout for N cards; "shared",
"1i+1t", "1i+2t" or an explicit per-card list, see layout.py), --env-cores C (cap on
environment cores), --set knob=value (repeatable, recorded as an override), --smoke
(5 min, the smallest balanced env), --long-run (wall = long_wall_seconds, 20 h in
one GPU job), --probe-only (allow the placeholder producer
identity outside --smoke: CPs void, recorded in plan.json), --fallback (fewer cards
with their default layouts when the sinfo snapshot shows no node with N free), --probe-json
F (a recorded sinfo probe instead of sinfo). The snapshot never pins a node; without
--fallback it is, like `sbatch --test-only`, only printed (CLUSTER-QUEUE-DIAG 11-14: a node
free in the snapshot is no promise that the job starts).

What this replaces: the private fc-launch.py tiers (1/2/3/h100) and the hand-edited
fc_gpu.py / fc-gpu3.sh / fc-env2.sh / fc-prep3w.sh. A layout is data; every knob comes
from the run profile; the effective profile, the plan and a frozen copy of the harness
(with sha256) are written into a NEW run directory, and jobs run only that copy.
--resume-checkpoint CP starts from a CP. A long run with automatic resume, the hourly
readout and the 2 h evaluations goes through supervise.py, which calls this launcher once
per generation (--chain-json). Not here yet: the segment-deletion knob (product side).

RL6: a profile with an `[rl6]` table (rl6-100m.toml) plans the fixed 3-card
`1i+2t` topology instead of the RL5 role scripts: `python ... inference_service
rl6-dhr1` on card 0, `torchrun --nproc_per_node=2 -m stpd.rl.rl6_runner` on
cards 1-2, and pinned direct-host `Sts2Headless` workers on the env array. The
same `plan|preflight|submit` commands apply; `--dry-run` (with an optional
`--profile`/`--site`) prints the structured plan and runs only its static checks.
An RL5 profile keeps the exact path above (no `[rl6]` table -> no RL6 branch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[2] / "python"))  # this checkout's spireagent / stpd

import layout as layouts  # noqa: E402
import preflight  # noqa: E402
import rl6_launch  # noqa: E402
import run_profile  # noqa: E402

# `build_rl6_launch_plan` is the same function the RL6 planner exposes (one
# entry point for tests and operators, no duplicated signature).
build_rl6_launch_plan = rl6_launch.build_rl6_launch_plan
HARNESS = ("roles.py", "preflight.py", "run_profile.py", "layout.py", "readout.py",
           "learner_config.py",
           "gpu.sh", "env.sh", "prep.sh", "gpu_job.sh", "env_driver.mjs", "env_aggregator.py",
           "env_admission.py", "proc_cpu.py", "proc_sampler.py", "native_nice.sh",
           "elu_preload.mjs", "tickets.mjs")  # every relative import is shipped (a test pins it)
# Copied only for an RL6 plan: an RL5 run's frozen harness stays byte-for-byte
# the same set (zero RL5 regression).
RL6_HARNESS = ("rl6_launch.py", "r15.py", "rl6_benchmark.py", "rl6_stage1_probe.py")
CANDIDATE_DLL = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
TAG = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
HEARTBEAT_SECONDS = 10.0  # launcher-alive; gpu.sh refuses past launcher_stale_seconds
# RUNNING without gpu.sh's gpu-started this long = it hung before its launcher check
# (profile/module load, one 30 s heartbeat re-read): cancel the run (review #540 S2).
GPU_ACK_MAX_SECONDS = 300.0


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def probe(nodes: list[str], gres: str) -> list[dict[str, Any]]:
    """Free cards / idle cores / free memory per GPU node (sinfo), as fc-launch did."""
    out = sh("sinfo", "-N", "-h", "-n", ",".join(nodes), "-O",
             "nodelist:20,statelong:20,gres:40,gresused:60,cpusstate:30,memory:12,allocmem:12")
    return parse_probe(out, gres)


def parse_probe(text: str, gres: str) -> list[dict[str, Any]]:
    seen, rows = set(), []
    pattern = re.compile(rf"gpu:{re.escape(gres)}:(\d+)")
    for line in text.splitlines():
        f = line.split()
        if len(f) < 7 or f[0] in seen:
            continue
        seen.add(f[0])
        total_m, used_m = pattern.search(f[2]), pattern.search(f[3])
        total = int(total_m.group(1)) if total_m else 0
        used = int(used_m.group(1)) if used_m else 0
        idle = int(f[4].split("/")[1])
        usable = f[1] in ("idle", "mixed")
        rows.append({"node": f[0], "state": f[1], "gpus": total,
                     "gpus_free": total - used if usable else 0,
                     "cores_idle": idle if usable else 0,
                     "mem_free_g": (int(f[5]) - int(f[6])) // 1024 if usable else 0})
    return rows


def balanced_env_nodes(budget_nodes: int, aggregators: int, services: int) -> int:
    """Largest node count <= budget whose aggregators spread evenly over services."""
    step = services // math.gcd(aggregators, services)
    return (budget_nodes // step) * step


def split_slow(env_nodes: int, slow_opt_in: int) -> tuple[int, int]:
    """(fast nodes, c8220 nodes); each c8220 node counts 0.5 node toward the budget."""
    slow = min(slow_opt_in, 2 * env_nodes)
    return max(0, env_nodes - (slow + 1) // 2), slow


def drivers_per_node(knobs: dict[str, Any]) -> int:
    """Env drivers per node, as env.sh computes P from the node's requested cores."""
    return max(1, int(knobs["env_node_cores"] * knobs["env_procs_fraction"]))


def build_plan(runtag: str, knobs: dict[str, Any], site: dict[str, Any], *, cards: int,
               card_type: str, layout_spec: str | None, env_cores: int | None, smoke: bool,
               probe_rows: list[dict[str, Any]], fallback: bool = False,
               probe_only: bool = False, long_run: bool = False,
               resume_checkpoint: str | None = None,
               resume_source: dict[str, str] | None = None,
               chain: dict[str, Any] | None = None) -> dict[str, Any]:
    """`chain` (supervise.py): {"id", "deadline_at", "total_seconds", "generation"[,
    "train_target_seconds"]}; the wall is then what is left of the chain's window (its
    wall limit). With a training target (#603) the learner gets no absolute deadline, so
    the GPU and env job times add `train_target_end_reserve_seconds` for its drain and
    final CP (the deadline's 600 s reserve did that inside the window)."""
    if isinstance(knobs.get("rl6"), dict):
        # RL6 is a different topology (1 inference + 2 training cards, DHR1
        # direct-host env), not an RL5 layout variant.  Keep the RL5 path below
        # untouched: a profile without [rl6] never enters this branch.
        return rl6_launch.build_from_values(
            knobs, site, runtag, card_type=card_type, cards=cards,
            layout_spec=layout_spec, env_cores=env_cores, smoke=smoke,
            long_run=long_run, chain=chain,
            resume_checkpoint=resume_checkpoint)
    if card_type not in site["gpu_types"]:
        raise SystemExit(f"card type {card_type} not in the site profile")
    gpu = site["gpu_types"][card_type]
    tried, chosen = [], None
    for count in (range(cards, 0, -1) if fallback else (cards,)):
        spec = layout_spec if count == cards and layout_spec else \
            knobs["default_layouts"].get(str(count))
        if not spec:
            tried.append(f"{count} cards: no default layout")
            continue
        place = layouts.place(spec, count, card_type, service_cores=knobs["service_cores"],
                              rank_cores=knobs["rank_cores"])
        mem = knobs["job_mem_g"].get(str(count))
        if mem is None:
            raise SystemExit(f"job_mem_g has no entry for {count} cards")
        fits = [r["node"] for r in probe_rows if r["gpus_free"] >= count
                and r["cores_idle"] >= place.gpu_cores and r["mem_free_g"] >= mem]
        if fits:
            chosen = (count, spec, place, mem, fits)
            tried.append(f"{place.name}: sinfo now shows room on {', '.join(fits)} ({count} "
                         f"free {card_type}, {place.gpu_cores} cores, {mem}G)")
            break
        tried.append(f"{place.name}: sinfo now shows no node with {count} free {card_type}, "
                     f"{place.gpu_cores} idle cores, {mem}G")
    if chosen is None:  # the requested layout; the job pends until Slurm starts it
        spec = layout_spec or knobs["default_layouts"][str(cards)]
        place = layouts.place(spec, cards, card_type, service_cores=knobs["service_cores"],
                              rank_cores=knobs["rank_cores"])
        chosen = (cards, spec, place, knobs["job_mem_g"][str(cards)], [])
    count, spec, place, mem, free_now = chosen
    key = str(count)
    cap = knobs["core_cap"][key]
    budget = min(knobs["env_core_budget"][key], cap - place.gpu_cores,
                 env_cores if env_cores is not None else 10**9)
    step_nodes = balanced_env_nodes(max(budget, 0) // knobs["env_node_cores"],
                                    knobs["env_aggregators"], knobs["services"])
    if smoke:  # the smallest env that still spreads evenly over the services
        step_nodes = knobs["services"] // math.gcd(knobs["env_aggregators"], knobs["services"])
    fast, slow = split_slow(step_nodes, 0 if smoke else knobs["env_slow_type_nodes"])
    if smoke and long_run:
        raise SystemExit("--smoke and --long-run exclude each other")
    wall = (knobs["smoke_wall_seconds"] if smoke else
            knobs["long_wall_seconds"] if long_run else knobs["wall_seconds"])
    if chain is not None:
        if smoke:
            raise SystemExit("--smoke is never a chain generation")
        wall = max(0, min(wall, int(chain["deadline_at"] - time.time())))
    wall_left = wall  # the chain's wall left (with a target, the wall limit only)
    targeted = chain is not None and bool(chain.get("train_target_seconds"))
    if targeted:  # #604 M1: the job asks for the training left, not the whole wall left
        wall = min(wall, chain["train_left_seconds"])
    limit = mem * preflight.GIB
    target = layouts.target(count, knobs["targets_rows_h"], knobs["ready_rows_h"])
    cap_rows = knobs["card_capacity_rows_h"].get(card_type)
    # Perfect packing is the ideal for split cards only: on one shared card inference and
    # training overlap under MPS, so N / (1/inf + 1/train) is not an upper bound there.
    if cap_rows and not place.shared_inference_card:
        target["perfect_packing_rows_h"] = round(layouts.perfect_packing(
            count, cap_rows["inference"], cap_rows["training"]))
    prep_hosts = sum(g["nodes"] for g in knobs["prep_groups"]) if knobs["remote_prepare"] else 0
    # Start-up order (hwcheck 11-19: a GPU job that started first burnt its time waiting for
    # prep hosts still queued): prep hosts first, one array element per host; the GPU job
    # carries --dependency=after:<every prep element>, so it queues only once every prep
    # host runs; env jobs carry --dependency=after:<GPU job>. The launcher bounds the prep
    # queue (prep_pending_max_seconds) and then the GPU queue to what the first prep host
    # can still serve (prep_lead_seconds after its start); either bound cancels the run
    # with no GPU time spent. The learner still waits up to remote_prepare_wait_seconds
    # for every host's ready file (host start only, no queue): that wait is added to the
    # GPU job's time and to the env wait. A prep host may wait prep_lead_seconds for the
    # GPU start and must then outlive the GPU job: its time is the GPU job's plus that lead.
    prep_wait = int(math.ceil(knobs["remote_prepare_wait_seconds"])) if prep_hosts else 0
    prep_lead = knobs["prep_lead_seconds"] if prep_hosts else 0
    end_reserve = knobs["train_target_end_reserve_seconds"] if targeted else 0
    gpu_minutes = (wall + 240 + prep_wait + end_reserve) // 60 + 1
    return {
        "schema": "spireagent/friday-fastchain-plan-1", "runtag": runtag, "t": time.time(),
        "run": str(Path(site["work_root"]) / f"run-{runtag}"),
        "requested": {"cards": cards, "card_type": card_type, "layout": layout_spec,
                      "env_cores": env_cores, "fallback": fallback},
        "why": tried, "smoke": smoke, "long_run": long_run, "wall_seconds": wall,
        "chain_wall_left_seconds": wall_left if chain is not None else None,
        # #604 S1: with a target the drivers live at least the generation's wall (DRAIN
        # still ends them); otherwise the knob, and preflight refuses one shorter than it
        "driver_steady_seconds": (max(knobs["driver_steady_seconds"], wall) if targeted
                                  else knobs["driver_steady_seconds"]),
        "producer_identity": knobs["producer_identity"], "probe_only": probe_only,
        "resume_checkpoint": resume_checkpoint, "chain": chain,
        **({"resume_source": resume_source} if resume_source is not None else {}),
        "checkpoints_void": knobs["producer_identity"] == "placeholder",
        "placement": place.as_dict(), "layout_spec": spec, "name": place.name,
        "target": target, "gpu_nodes_free_now": free_now,
        "gpu_partition": gpu["partition"], "gpu_gres": gpu["gres"],
        "gpu_constraint": gpu["constraint"], "gpu_nodelist": gpu.get("nodelist"),
        "gpu_node_cores": gpu.get("node_cores"),  # #607: preflight gpu_node_cores
        "gpu_pending_max_seconds": knobs["smoke_gpu_pending_max_seconds"] if smoke
        else knobs["gpu_pending_max_seconds"],
        "job_mem_g": mem, "core_cap": cap,
        # Fractions of the job's cgroup limit (--mem), so they always sit below it.
        "mem_guard_bytes": int(knobs["mem_guard_fraction"] * limit),
        "mem_hard_bytes": int(knobs["mem_hard_fraction"] * limit),
        "env_nodes_max": fast + slow, "env_fast_nodes": fast, "env_slow_nodes": slow,
        "env_cores_max": fast * knobs["env_node_cores"]
        + (slow + 1) // 2 * knobs["env_node_cores"],
        "env_node_index_ranges": {"fast": [0, fast], "c8220": [fast, slow]},
        # #603 seed streams: driver d = node index x drivers per node + p - 1 takes seed
        # lines seed_start + d, + stride, + 2 x stride, ... (supervise sets seed_start for a
        # resumed generation past every line an earlier one could have reached)
        "seed_stride": (fast + slow) * drivers_per_node(knobs),
        "seed_start": (chain or {}).get("seed_start", 0),
        "prep_hosts": prep_hosts, "prep_wait_seconds": prep_wait,
        "prep_pending_max_seconds": knobs["prep_pending_max_seconds"] if prep_hosts else 0,
        "prep_lead_seconds": prep_lead,
        "env_wait_seconds": knobs["env_wait_seconds"] + prep_wait,
        "gpu_minutes": gpu_minutes,
        "env_minutes": (knobs["env_wait_seconds"] + prep_wait + wall + 600 + end_reserve)
        // 60, "end_reserve_seconds": end_reserve,
        "prep_minutes": gpu_minutes + math.ceil(prep_lead / 60),
        "partition_max_minutes": {
            role: site["partition_max_minutes"].get(part) for role, part in (
                ("gpu", gpu["partition"]), ("env", site["env_partition"]),
                ("prep", site["prep_partition"]))},
        "knobs": knobs, "site": site,
    }


def _time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def commands(plan: dict[str, Any]) -> dict[str, list[str]]:
    """sbatch commands without dependencies (`submit` adds them): "gpu"; one "prep-<i>" per
    prep group, an array of one-node elements, one per host (never a heterogeneous job:
    Slurm starts those only from backfill; never one multi-node job: it needs all its
    hosts free at once, hwcheck 11-19); "env", "env_c8220"."""
    if rl6_launch.is_rl6_plan(plan):
        return rl6_launch.commands(plan)
    run, k, site = plan["run"], plan["knobs"], plan["site"]
    harness = f"{run}/harness"
    export = f"--export=ALL,FC_RUN={run}"
    p = plan["placement"]
    gpu = ["sbatch", "--parsable", f"--job-name=fc-gpu-{plan['runtag']}",
           f"--partition={plan['gpu_partition']}",
           *([f"--constraint={plan['gpu_constraint']}"] if plan["gpu_constraint"] else []),
           *([f"--nodelist={plan['gpu_nodelist']}"] if plan["gpu_nodelist"] else []),
           f"--gres=gpu:{plan['gpu_gres']}:{p['cards']}", "--nodes=1",
           f"--cpus-per-task={p['gpu_cores']}", f"--mem={plan['job_mem_g']}G",
           f"--time={_time(plan['gpu_minutes'])}", "--no-requeue",
           f"--output={run}/slurm-gpu-%j.out", export, f"{harness}/gpu.sh"]

    def env_array(nodes: int, constraint: str, base: int, label: str) -> list[str]:
        return ["sbatch", "--parsable", f"--job-name=fc-env-{plan['runtag']}",
                f"--partition={site['env_partition']}", f"--array=0-{nodes - 1}",
                f"--constraint={constraint}", "--nodes=1",
                f"--cpus-per-task={k['env_node_cores']}", f"--mem={k['env_node_mem_g']}G",
                f"--time={_time(plan['env_minutes'])}", "--no-requeue",
                "--signal=B:USR1@120", f"--output={run}/slurm-env-{label}-%A_%a.out",
                f"{export},FC_NODEIDX_BASE={base}", f"{harness}/env.sh"]

    out: dict[str, list[str]] = {"gpu": gpu}
    if plan["prep_hosts"]:  # group i = FC_PREP_GROUPS_JSON[i] (job_env keeps the same order)
        for i, g in enumerate(g for g in k["prep_groups"] if g["nodes"]):
            out[f"prep-{i}"] = [
                "sbatch", "--parsable", f"--job-name=fc-prep-{plan['runtag']}-{i}",
                f"--partition={site['prep_partition']}", f"--time={_time(plan['prep_minutes'])}",
                f"--array=0-{g['nodes'] - 1}",
                f"--constraint={g['type']}", "--nodes=1", "--ntasks-per-node=1",
                f"--cpus-per-task={g['cpus']}", f"--mem={g['mem_g']}G",
                *(["--exclude=" + ",".join(site["excluded_prep_hosts"])]
                  if site["excluded_prep_hosts"] else []),
                "--no-requeue", f"--output={run}/slurm-prep-{i}-%A_%a.out",
                f"{export},FC_PREP_GROUP={i}", f"{harness}/prep.sh"]
    if plan["env_fast_nodes"]:
        out["env"] = env_array(plan["env_fast_nodes"], "|".join(k["env_machine_types"]), 0,
                               "fast")
    if plan["env_slow_nodes"]:
        out["env_c8220"] = env_array(plan["env_slow_nodes"], "c8220", plan["env_fast_nodes"],
                                     "c8220")
    return out


def eval_list(path: Path | None, knobs: dict[str, Any], checkpoint: str | None,
              start_package: bool) -> dict[str, Any]:
    """eval_only: the first eval_seeds seeds of the frozen eval_suite manifest, and the
    served model named explicitly (never the start package by default)."""
    if path is None or bool(checkpoint) == start_package:
        raise run_profile.ProfileError("eval_only needs --eval-manifest (the frozen eval list) "
                                       "and one of --resume-checkpoint / --eval-start-package")
    if knobs.get("eval_use_ema") and not checkpoint:
        raise run_profile.ProfileError("eval_use_ema needs --resume-checkpoint")
    from spireagent.workbench.reference_suite import load_manifest
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _, frozen = load_manifest(path, sha)
    if (frozen["suite_id"] != knobs["eval_suite"] or len(frozen["seeds"]) < knobs["eval_seeds"]
            or knobs["ascension_mix"] != {str(frozen["ascension"]): 1}):
        raise run_profile.ProfileError(
            f"--eval-manifest {frozen['suite_id']} A{frozen['ascension']} "
            f"({len(frozen['seeds'])} seeds): needs eval_suite, eval_seeds, ascension_mix")
    return {"manifest": str(path), "sha256": sha, "suite": frozen["suite_id"],
            "ascension": frozen["ascension"], "seeds": frozen["seeds"][:knobs["eval_seeds"]],
            "weight_source": "ema" if knobs.get("eval_use_ema") else "weights"}


def parse_resume_source(value: str) -> dict[str, str]:
    from spireagent.artifact_contracts import Producer

    try:
        return Producer.decode(json.loads(value)).to_dict()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected a producer JSON object with repository, source_revision and "
            "uv_lock_sha256") from error


def job_env(plan: dict[str, Any]) -> str:
    """Shell exports for the job scripts. Paths and knobs only; secrets stay in files."""
    if rl6_launch.is_rl6_plan(plan):
        return rl6_launch.job_env(plan)
    p, site, k = plan["placement"], plan["site"], plan["knobs"]
    lines = ["# written by launch.py; jobs source this file. No secret values here."]
    lines += run_profile.env_lines(k)
    for key, value in sorted(site.items()):
        if key in ("gpu_types",):
            continue
        text = json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) \
            else str(value)
        lines.append(f"export FC_SITE_{key.upper()}={shlex.quote(text)}")
    groups = [{**g, "scratch": site["prep_scratch"][g["type"]],
               "workers": g["workers"]} for g in k["prep_groups"] if g["nodes"]]
    derived = {
        "FC_HARNESS": f"{plan['run']}/harness", "FC_RUNTAG": plan["runtag"],
        "FC_CARDS": p["cards"], "FC_SERVICE_CARD": p["service_card"],
        "FC_LEARNER_VISIBLE": ",".join(map(str, p["learner_visible"])),
        "FC_LEARNER_DEVICE": p["learner_device"], "FC_RANKS": p["ranks"],
        "FC_LEARNER_CORES": p["learner_cores"], "FC_SHARED_CARD": int(p["shared_inference_card"]),
        "FC_WALL": plan["wall_seconds"], "FC_SMOKE": int(plan["smoke"]),
        "FC_MIN_JOIN_S": 60 if plan["smoke"] else k["env_min_join_seconds"],
        "FC_WAIT_N": plan["env_wait_seconds"] // 5, "FC_PREP_HOSTS": plan["prep_hosts"],
        "FC_PREP_GROUPS_JSON": json.dumps(groups, separators=(",", ":")),
        "FC_MEM_GUARD_BYTES": plan["mem_guard_bytes"], "FC_MEM_HARD_BYTES": plan["mem_hard_bytes"],
        "FC_GENERATION": f"g-fc-{plan['runtag']}", "FC_NAME": plan["name"],
        "FC_ENV_NODES": plan["env_nodes_max"],  # R7: each node takes 1/N of rate and cap
        "FC_RESUME_CHECKPOINT": plan.get("resume_checkpoint") or "",
        "FC_RESUME_SOURCE": json.dumps(plan["resume_source"], separators=(",", ":"))
        if plan.get("resume_source") else "",
        "FC_SEED_START": plan["seed_start"],
        "FC_EVAL_SEEDS_FILE": f"{plan['run']}/eval-seeds.txt" if plan.get("eval_only") else "",
        "FC_DRIVER_STEADY_SECONDS": plan["driver_steady_seconds"],
        **({"FC_CHAIN_ID": plan["chain"]["id"],
            # empty with a training target: the learner gets no absolute deadline (#603)
            "FC_CHAIN_DEADLINE": ("" if plan["chain"].get("train_target_seconds")
                                  else repr(float(plan["chain"]["deadline_at"]))),
            "FC_CHAIN_TOTAL_SECONDS": plan["chain"]["total_seconds"]}
           if plan.get("chain") else {}),
        # remote_prepare --scratch-min-free-bytes (#523 a437612d) = the in-flight budget.
        "FC_PREP_MIN_FREE_BYTES": int(k["prep_host_inflight_gb"] * 1e9)
        if k["prep_scratch_min_free"] else 0,
    }
    lines += [f"export {key}={shlex.quote(str(value))}" for key, value in derived.items()]
    return "\n".join(lines) + "\n"


CHECKPOINT_MAGIC = b"STPDCKP1"  # = stpd.rl.checkpoint_codec.MAGIC (pinned by a test)
WARMUP_SCHEMA = "stpd/rl4-head-warmup-1"  # = stpd.rl.warmup.HEAD_WARMUP_SCHEMA (pinned by a test)


def checkpoint_tree(peer_dir: Path, artifact_id: str) -> dict[str, Any]:
    """The tensor-tree header (`tree`) of an artifact's checkpoint payload in a local peer
    store: only the chunks up to the end of the JSON header are read (no torch, no tensor
    bytes; the learner still verifies the whole payload at start)."""
    manifest = json.loads((peer_dir / "manifests" / f"{artifact_id}.json").read_bytes())
    payload, = (p for p in manifest["payloads"] if p["role"] == "checkpoint")
    index = json.loads((peer_dir / "payload-indexes" / "v1" /
                        f"{payload['sha256']}.json").read_bytes())
    raw = b""
    for chunk in index["chunks"]:
        raw += (peer_dir / "objects" / "sha256" / chunk["sha256"]).read_bytes()
        if len(raw) >= 16 and len(raw) >= 16 + int.from_bytes(raw[8:16], "little"):
            break
    if raw[:8] != CHECKPOINT_MAGIC:
        raise ValueError("payload is not a tensor-tree checkpoint")
    tree = json.loads(raw[16:16 + int.from_bytes(raw[8:16], "little")])["tree"]
    if tree["kind"] != "mapping":
        raise ValueError("payload is not a mapping")
    return tree


def tree_value(node: dict[str, Any]) -> Any:
    """A tensor-tree node as plain JSON values (a tensor inside is refused)."""
    kind, value = node["kind"], node["value"]
    if kind == "scalar":
        return value
    if kind == "mapping":
        return {key: tree_value(item) for key, item in value}
    if kind in ("list", "tuple"):
        return [tree_value(item) for item in value]
    raise ValueError(f"unexpected {kind} node")


def checkpoint_config(peer_dir: Path, artifact_id: str) -> dict[str, Any]:
    """A self-contained learner CP's `config` (its recipe), for preflight's declared-change
    check (RL5-METHODS C)."""
    fields = dict(checkpoint_tree(peer_dir, artifact_id)["value"])
    if "config" not in fields:
        raise ValueError(f"checkpoint {artifact_id} has no config")
    return tree_value(fields["config"])


def resume_checkpoint_facts(plan: dict[str, Any], peer_dir: Path) -> dict[str, Any]:
    """Read the resumed CP's config for every training resume (preflight compares
    segments.warmup_artifact_id and any active declared_changes against it, plus
    producer/run binding for --resume-source). eval_only uses served_checkpoint_facts.
    A failed read, or a config that is not a mapping with a segments mapping, names the
    CP and the error, never the store path."""
    cp = plan.get("resume_checkpoint")
    if not cp or plan["knobs"].get("eval_only"):
        return {}
    try:
        fields = dict(checkpoint_tree(peer_dir, cp)["value"])
        config = tree_value(fields["config"])
        if not isinstance(config, dict) or not isinstance(config.get("segments"), dict):
            # A CP whose config is null/not a mapping (or whose segments is not one) is
            # refused by preflight with this fact, never by an AttributeError later.
            return {"resume_checkpoint_config_error": f"CP {cp} config is malformed "
                    "(expected a mapping with a segments mapping)"}
        facts = {"resume_checkpoint_config": config}
        if plan.get("resume_source"):
            manifest = json.loads((peer_dir / "manifests" / f"{cp}.json").read_bytes())
            facts["resume_checkpoint_binding"] = {
                "producer": tree_value(fields["producer"]),
                "manifest_producer": manifest["producer"],
                "run": tree_value(fields["identity"])["run"],
            }
        return facts
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"resume_checkpoint_config_error": f"{type(error).__name__} reading checkpoint "
                f"{cp} (missing or not a self-contained learner CP)"}


def served_checkpoint_facts(plan: dict[str, Any], peer_dir: Path) -> dict[str, Any]:
    """eval_only with --resume-checkpoint: the served CP's manifest kind and parents and its
    config, as the learner reads them (SegmentLearner._read_checkpoint, served_checkpoint_
    refusal). A failed read names the CP and the error type, never the store path."""
    cp = plan.get("resume_checkpoint")
    if not (plan["knobs"]["eval_only"] and cp):
        return {}
    facts: dict[str, Any] = {}
    try:
        manifest = json.loads((peer_dir / "manifests" / f"{cp}.json").read_bytes())
        facts.update(kind=manifest["kind"], parents=len(manifest.get("parents") or []),
                     schema=(manifest.get("parameters") or {}).get("schema"))
        fields = dict(checkpoint_tree(peer_dir, cp)["value"])
        ema = fields.get("ema", {})
        facts.update(has_ema=ema.get("kind") == "mapping" and bool(ema["value"]),
                     config=tree_value(fields["config"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        facts["error"] = (f"{type(error).__name__} reading checkpoint "
                          f"{cp} (missing or not a self-contained learner CP)")
    return {"served_checkpoint": facts}


def warmup_package(peer_dir: Path, artifact_id: str) -> str:
    """`model_package_sha256` of the fitted heads in a local peer store, read from the JSON
    header at the front of the warm-up artifact's checkpoint payload."""
    tree = checkpoint_tree(peer_dir, artifact_id)
    fields = {key: node["value"] for key, node in tree["value"] if node["kind"] == "scalar"}
    if fields.get("schema") != WARMUP_SCHEMA:
        raise ValueError(f"warm-up payload schema {fields.get('schema')!r} is not "
                         f"{WARMUP_SCHEMA}")
    return fields["model_package_sha256"]


def collect_facts(plan: dict[str, Any], cmds: dict[str, list[str]]) -> dict[str, Any]:
    site = plan["site"]
    facts: dict[str, Any] = {}
    src = Path(site["src_dir"])
    facts["src_checkout"] = checkout_facts(src)
    facts["src_rev"] = (facts["src_checkout"].get("head") if facts["src_checkout"]["git"]
                        else (src / "REV").read_text().strip() if (src / "REV").exists()
                        else None)
    facts["src_features"] = source_features(src)
    frozen = src / plan["knobs"]["frozen_learner_config"]
    facts["frozen_recipe"] = json.loads(frozen.read_text()) if frozen.exists() else None
    seeds = Path(site["seeds_file"])
    # the driver's split: env_driver.mjs reads the file as trim().split("\n")
    facts["seeds_file_count"] = (len(seeds.read_text().strip().split("\n")) if seeds.is_file()
                                 else None)
    gate = Path(site["gate_dir"]) / "learner-base.json"
    facts["gate_learner_base"] = json.loads(gate.read_text()) if gate.exists() else None
    # The learner's dataplane base (SGD offline dump, memory_budget overrides) and the
    # start model's weights file (model bytes): preflight check_memory = its own budget.
    plane = Path(site["gate_dir"]) / "dataplane.json"
    facts["gate_dataplane"] = json.loads(plane.read_text()) if plane.exists() else None
    weights = Path(site["start_package"]) / "model.tensor-tree"
    facts["model_bytes"] = weights.stat().st_size if weights.is_file() else None
    # A dump is a directory; sgd_process warm() loads offline_step.TREE inside it.
    facts["compile_warmup_dumps"] = {
        path: os.path.isfile(os.path.join(path, "offline-step.tensor-tree"))
        for path in site["compile_warmup_dumps"]}
    if site["warmup_file"]:
        warmup_file = Path(site["warmup_file"])
        warmup_id = warmup_file.read_text().strip() if warmup_file.is_file() else None
        facts["warmup_artifact"] = {"id": warmup_id, "present": bool(warmup_id) and (
            Path(site["peer_dir"]) / "manifests" / f"{warmup_id}.json").is_file()}
        if facts["warmup_artifact"]["present"]:
            try:
                facts["warmup_artifact"]["package_sha256"] = warmup_package(
                    Path(site["peer_dir"]), warmup_id)
            except (OSError, ValueError, KeyError, TypeError) as error:
                facts["warmup_artifact"]["package_error"] = repr(error)
    else:  # site warmup_file = "": no fitted heads (a random-init start)
        facts["warmup_artifact"] = {"id": None, "present": False, "none": True}
    # The start model a fresh start's learner loads (its model.json; None = missing, refused
    # by preflight check_resume unless resuming): e.g. a CP export's binding or a random
    # init's seed, shown in the run record.
    start = Path(site["start_package"]) / "model.json"
    descriptor = json.loads(start.read_text()) if start.is_file() else None
    facts["start_model"] = ({"package_sha256": descriptor["package_sha256"],
                             "training_identity": descriptor.get("training_identity")}
                            if descriptor else None)
    facts.update(resume_checkpoint_facts(plan, Path(site["peer_dir"])))
    facts.update(served_checkpoint_facts(plan, Path(site["peer_dir"])))
    rev = Path(site["env_pkg"]) / "SOURCE_REVISION"
    facts["env_pkg_rev"] = rev.read_text().strip() if rev.exists() else None
    dll = Path(site["env_candidate"]) / CANDIDATE_DLL
    facts["env_candidate_sha256"] = (hashlib.sha256(dll.read_bytes()).hexdigest()
                                     if dll.exists() else None)
    facts["secret_files"] = {
        site[key]: (os.stat(site[key]).st_mode & 0o777 if os.path.exists(site[key]) else None)
        for key in ("inference_auth_file", "prepare_auth_file")}
    facts["gpu_test_start_seconds"] = test_start(cmds["gpu"])
    facts["queue"] = queue_facts({"gpu": plan["gpu_partition"],
                                  **({"prep": site["prep_partition"]}
                                     if plan["prep_hosts"] else {})})
    return facts


# feature -> (source file, text that only a build with it contains).
FEATURES = {
    "shards": ("python/stpd/rl/segment_learner.py", '"shards"'),  # #523
    "budget_counts_remote": ("python/stpd/rl/remote_prepare.py",  # #523 a437612d
                             "--scratch-min-free-bytes"),
    "adopt_unsharded": ("python/stpd/rl/segment_learner.py",  # #523 a437612d
                        "shards_adopt_unsharded_checkpoint"),
    "stage_options": ("python/stpd/rl/sgd_process.py", "sgd_stage_stream_reuse"),  # #525
    "residual": ("python/stpd/p1/rows_forward.py", "def residual_stream"),  # #526
    "gc_freeze": ("python/stpd/rl/sgd_process.py", '"sgd_gc_freeze"'),  # #525 b40d31db
    "gc_refreeze": ("python/stpd/rl/sgd_process.py", '"sgd_gc_refreeze_objects"'),  # F
    "step_probe": ("python/stpd/rl/sgd_process.py", '"sgd_step_probe"'),  # #525
    "async_snapshot": ("python/stpd/rl/sgd_process.py", '"sgd_async_snapshot"'),
    "compile_warmup": ("python/stpd/rl/sgd_process.py", '"warmup"'),  # WP8 sgd_compile
    "retention": ("python/stpd/rl/fast_release.py", "release_trained_segments"),  # #529
    "local_retention": ("python/stpd/rl/segment_learner.py", '"local_keep_models"'),  # #558
    "mu_archive": ("python/stpd/rl/fast_mu_pack.py", "def local_mu_archive"),  # #529
    "r7_max_games": ("python/spireagent/workbench/fast_chain_episodes.py",  # #529
                     '"max_games"'),
    # R7 games' episode_open must ask the assembler to archive their mu (not yet in #529)
    "r7_audit_mu": ("components/policy-runtime/src/fast-env/kernel.ts", "audit_retain_mu"),
    "segment_format_3": ("python/stpd/rl/fast_segment.py", "stpd/rl-fast-segment-3"),  # #530
    "segment_format_4": ("python/stpd/rl/fast_segment.py", "stpd/rl-fast-segment-4"),  # W2
    "hp_combat_weights": ("python/stpd/rl/fast_assembly.py",  # RL5-METHODS A2
                          "hp_weights_need_segment_format_4"),
    "hp_potion_mode": ("python/stpd/rl/fast_assembly.py",  # ticket H
                       "hp_potion_mode_needs_segment_format_4"),
    "hp_potion_neutral": ("python/stpd/rl/fast_assembly.py",  # #608
                          '"value_head_neutral"'),
    "hp_potion_plain": ("python/stpd/rl/fast_assembly.py",  # recipe A
                        'potion_mode == "plain"'),
    "declared_changes": ("python/stpd/rl/segment_learner.py",  # RL5-METHODS C
                         "resume_recipe_changes"),
    "kl_stop_scope": ("python/stpd/rl/segments.py", "kl_stop_scope"),  # ticket K
    "lr_warmup_steps": ("python/stpd/rl/segments.py", "lr_warmup_steps"),  # ticket K
    "combat_end_kappa": ("python/stpd/rl/segments.py", "combat_end_kappa"),  # 11-26
    "advantage_norm": ("python/stpd/rl/binary_preparation.py", '"advantage_norm"'),
    "value_config_input": ("python/stpd/rl/segments.py", "value_config_input"),  # 11-19
    "arm_policy_update": ("python/stpd/rl/loss.py", "arm_policy_update"),  # 11-19
    "score_head_fp32": ("python/stpd/rl/performance.py", "score_head_fp32"),  # #632
    # user 2026-11-24: greedy classes (fast env and service), observation cells (learner),
    # arms that never open from a save (driver)
    "greedy_class": ("components/policy-runtime/src/fast-env/contracts.ts",
                     "GREEDY_TEMPERATURE"),
    "observe_arms": ("python/stpd/rl/segments.py", "observe_arms"),
    "noncombat_barrier": ("python/stpd/rl/loss.py", "noncombat_log_barrier_coef"),
    "save_act_floor": ("tools/friday/fastchain/tickets.mjs", "act_floor"),  # recipe A
    "greedy_cell_target": (
        "tools/friday/fastchain/tickets.mjs", "act_target_min_games"),  # recipe A
    "greedy_cell_saves": (
        "tools/friday/fastchain/env.sh", "--node-count $FC_ENV_NODES"),  # recipe A
    "new_runs_only": ("tools/friday/fastchain/env_driver.mjs", "new_runs_only"),
    "ascension": ("components/host-runtime/src/managed-player-environment.mjs",  # #530
                  "managed_ascension_mismatch"),
    "eval_suite": ("tools/friday/fast_eval.py", '"--suite"'),  # #528
}


def checkout_facts(src: Path) -> dict[str, Any]:
    """Is src_dir a clean git checkout (what source_identity needs), and at which commit."""
    if not (src / ".git").exists():
        return {"git": False}

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(src), *args], capture_output=True,
                              text=True).stdout.strip()

    return {"git": True, "head": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def source_features(src: Path) -> dict[str, bool]:
    out = {}
    for name, (rel, marker) in FEATURES.items():
        path = src / rel
        out[name] = path.exists() and marker in path.read_text(errors="replace")
    return out


def test_start(cmd: list[str]) -> float | None:
    """Seconds until `sbatch --test-only` expects the job to start. Printed only: it ignores
    higher-priority jobs and partition locks (CLUSTER-QUEUE-DIAG 11-14: "now" while the
    job could not start at all)."""
    # The run's harness copy does not exist before submit: test with the source script.
    trial = [cmd[0], "--test-only", *[c for c in cmd[1:-1] if c != "--parsable"],
             str(HERE / Path(cmd[-1]).name)]
    out = subprocess.run(trial, capture_output=True, text=True)
    return parse_test_only(out.stdout + out.stderr, time.time())


def parse_test_only(text: str, now: float) -> float | None:
    match = re.search(r"to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", text)
    if not match:
        return None
    start = time.mktime(time.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S"))
    return max(0.0, start - now)


def freeze(plan: dict[str, Any], profile: dict[str, Any], cmds: dict[str, list[str]]) -> Path:
    run = Path(plan["run"])
    if run.exists():
        raise SystemExit(f"{run} exists: every run (and every continuation) gets a new "
                         "directory (RL4.1 long-run lesson)")
    (run / "harness").mkdir(parents=True, mode=0o700)
    digests = {}
    names = (*HARNESS, *(RL6_HARNESS if plan.get("rl6") else ()))
    for name in names:
        shutil.copy2(HERE / name, run / "harness" / name)
        digests[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    effective = {"schema": run_profile.SCHEMA, "knobs": profile, "name": plan["name"],
                 "harness_sha256": digests}
    (run / "effective-profile.json").write_text(json.dumps(effective, indent=1, sort_keys=True))
    (run / "job-env.sh").write_text(job_env(plan))
    if plan.get("eval_only"):
        (run / "eval-seeds.txt").write_text("\n".join(plan["eval_only"]["seeds"]) + "\n")
    record = {k: v for k, v in plan.items() if k not in ("knobs", "site")}
    record["commands"] = cmds
    (run / "plan.json").write_text(json.dumps(record, indent=1, default=str))
    return run


def _stdout(cmd: list[str]) -> str | None:
    """stdout of a Slurm query; None when it failed."""
    out = subprocess.run(cmd, capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def parse_pending(text: str) -> list[tuple[str, int, str, str]]:
    """`squeue -h -r -t PD -o %i|%Q|%r|%P` -> (job id, priority, reason, partition)."""
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("|", 3)]
        if len(parts) == 4 and parts[1].isdigit():
            rows.append((parts[0], int(parts[1]), parts[2], parts[3]))
    return rows


def pending_jobs() -> list[tuple[str, int, str, str]] | None:
    """Every pending job of the cluster, array elements one by one; None if unreadable."""
    text = _stdout(["squeue", "-h", "-r", "-t", "PD", "-o", "%i|%Q|%r|%P"])
    return None if text is None else parse_pending(text)


def in_partition(row: tuple[str, int, str, str], partition: str) -> bool:
    return partition in row[3].split(",")


def queue_position(job: str, rows: list[tuple[str, int, str, str]] | None) -> str:
    """Where a pending job stands among the pending jobs of its own partition."""
    if rows is None:
        return f"job {job}: squeue unreadable"
    mine = next((row for row in rows if row[0] == job), None)
    if mine is None:
        return f"job {job} is not pending"
    peers = [row for row in rows if in_partition(row, mine[3].split(",")[0])]
    above = sum(1 for row in peers if row[1] > mine[1])
    return (f"job {job} PENDING, Reason={mine[2]}, priority {mine[1]}, {above} of "
            f"{len(peers)} pending jobs in {mine[3]} rank above it")


def parse_fairshare(text: str | None) -> float | None:
    """`sshare -n -P -U -o FairShare`: this user's fair-share factor (first association)."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    try:
        return float(lines[0]) if lines else None
    except ValueError:
        return None


def parse_sprio_weights(text: str | None) -> tuple[int, int] | None:
    """`sprio -w -h -o %i|%F|%P`: (fair-share weight, partition weight) of the Weights row."""
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) == 3 and parts[0] == "Weights" and parts[1].isdigit() \
                and parts[2].isdigit():
            return int(parts[1]), int(parts[2])
    return None


def queue_facts(partitions: dict[str, str]) -> dict[str, Any]:
    """For preflight to print (never to decide): this user's fair-share factor and, per role
    ({"gpu": partition, "prep": partition}), how many pending jobs of that partition rank
    above a job submitted now. Its priority is estimated as partition weight + fair-share
    weight x factor (age 0; job size and QOS left out)."""
    fair = parse_fairshare(_stdout(["sshare", "-n", "-P", "-U", "-o", "FairShare"]))
    weights = parse_sprio_weights(_stdout(["sprio", "-w", "-h", "-o", "%i|%F|%P"]))
    rows = pending_jobs()
    estimate = (round(weights[1] + weights[0] * fair)
                if weights is not None and fair is not None else None)
    out: dict[str, Any] = {"fairshare": fair, "priority_estimate": estimate, "partitions": {}}
    for role, partition in partitions.items():
        peers = None if rows is None else [r for r in rows if in_partition(r, partition)]
        out["partitions"][role] = {
            "name": partition, "pending": None if peers is None else len(peers),
            "above": (sum(1 for r in peers if r[1] > estimate)
                      if peers is not None and estimate is not None else None)}
    return out


def gpu_state(job: str) -> str | None:
    """The job's squeue state; "" once it is no longer listed; None if squeue failed."""
    out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True,
                         text=True)
    if out.returncode != 0 and "Invalid job id" not in out.stderr:
        return None
    return out.stdout.strip()


def wait_gpu_start(job: str, limit: float, run: Path, *, poll: float = 10.0,
                   ack_limit: float = GPU_ACK_MAX_SECONDS, check: Any = None) -> None:
    """Until gpu.sh confirms its start (`gpu-started`, written once its launcher check
    passed). PENDING after `limit` s (CLUSTER-QUEUE-DIAG 11-14), RUNNING for `ack_limit` s
    without that confirmation (gpu.sh hung before its check, or the shared file system
    hides the file), or ended without it (FAILED, TIMEOUT, NODE_FAIL, CANCELLED, purged
    ...): SystemExit with the reason; the caller cancels every job of the run. A failed
    squeue is read again at the next poll, never taken as an answer; CONFIGURING waits.
    `check` (prep hosts: a refusal or an ended element) runs every poll and raises."""
    deadline, shown, started = time.monotonic() + limit, False, run / "gpu-started"
    running_since: float | None = None  # first RUNNING since the last PENDING
    left_pending = False  # CONFIGURING/RUNNING seen: a failed squeue is no longer "PENDING"
    stop = run / "STOP"

    def why() -> str:
        return ((f"; STOP: {stop.read_text().strip()}" if stop.exists() else "")
                + f"); see {run}/slurm-gpu-{job}.out")
    while True:
        if started.exists():
            return
        if check:
            check()
        state = gpu_state(job)
        if state not in (None, "PENDING", "CONFIGURING", "RUNNING"):
            if started.exists():  # confirmed between the two reads
                return
            raise SystemExit(f"GPU job {job} ended before gpu.sh started the run "
                             f"({state or 'no longer listed'}" + why())
        if state == "PENDING":  # also after a requeue: both bounds as before the start
            running_since, left_pending = None, False
        elif state in ("CONFIGURING", "RUNNING"):
            left_pending = True
            if state == "RUNNING":
                running_since = running_since or time.monotonic()
        if running_since is not None and time.monotonic() - running_since >= ack_limit:
            if started.exists():
                return
            raise SystemExit(f"GPU job {job} RUNNING for {ack_limit:.0f} s but gpu.sh never "
                             f"confirmed its start ({started.name} missing: hung before its "
                             "launcher check, or the shared file system hides the file"
                             + why())
        if state == "PENDING" and not shown:
            print(f"GPU {queue_position(job, pending_jobs())}; waiting at most {limit:.0f} s",
                  flush=True)
            shown = True
        if (state == "PENDING" or (state is None and not left_pending)) \
                and time.monotonic() >= deadline:
            where = (queue_position(job, pending_jobs()) if state else
                     "squeue unreadable at the deadline (the job may be starting)")
            raise SystemExit(f"GPU job still PENDING after {limit:.0f} s: {where}; "
                             "not resubmitted")
        time.sleep(poll)


PREP_LIVE = ("PENDING", "CONFIGURING", "RUNNING")


def parse_start(text: str) -> float | None:
    """squeue %S ("2026-11-19T10:00:00", local time) as epoch seconds; None for N/A,
    Unknown or anything else."""
    try:
        return time.mktime(time.strptime(text.strip(), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def element_states(arrays: list[str]) -> dict[str, tuple[str, float | None]] | None:
    """`squeue -h -r -j A,B -o %i|%T|%S`: (state, scheduler start time as epoch or None) per
    array element ("123_4"); elements no longer listed are absent; None if squeue failed."""
    out = subprocess.run(["squeue", "-h", "-r", "-j", ",".join(arrays), "-o", "%i|%T|%S"],
                         capture_output=True, text=True)
    if out.returncode != 0 and "Invalid job id" not in out.stderr:
        return None
    rows = (line.strip().split("|") for line in out.stdout.splitlines() if "|" in line)
    return {r[0]: (r[1], parse_start(r[2]) if len(r) > 2 else None) for r in rows}


def prep_problem(elements: list[str], run: Path,
                 now: dict[str, tuple[str, float | None]] | None) -> str | None:
    """Why the run cannot go on before the GPU job confirmed its start: a host refused
    (prep-refused/), or an element ended or is no longer listed (prep.sh serves until the
    learner is done, so before that any end is a failure). None while all is well; a failed
    squeue (now None) decides nothing."""
    refused = sorted(f for f in (run / "prep-refused").glob("*") if not f.name.endswith(".tmp"))
    if refused:
        return ("prep host refused before the GPU job started: "
                + "; ".join(f.read_text().strip() for f in refused))
    for element in elements if now is not None else []:
        state = now.get(element, (None, None))[0]
        if state not in PREP_LIVE:
            return (f"prep element {element} ended before the GPU job started "
                    f"({state or 'no longer listed'}); see {run}/slurm-prep-*.out")
    return None


def prep_ready(run: Path) -> int:
    """How many prep hosts wrote prep-ready/ready-<n> (their service answers)."""
    return len([f for f in (run / "prep-ready").glob("ready-*") if not f.name.endswith(".tmp")])


def wait_prep_start(elements: list[str], limit: float, run: Path, *, ready_limit: float,
                    poll: float = 10.0, states: Any = None) -> float:
    """Until every prep element (one per host, "<array job>_<index>") runs, at most `limit` s
    (prep_pending_max_seconds), then until every host wrote prep-ready/ready-<n>, at most
    `ready_limit` s more (remote_prepare_wait_seconds, the learner's own wait). Returns the
    earliest start as epoch seconds: the scheduler's start time (squeue %S), or, when it
    cannot be read, the last read that still showed the element PENDING (earlier, so the GPU
    bound never runs past the prep jobs' time). Every poll: a host refused, an element ended
    (prep_problem), a bound passed: SystemExit with the reason; the caller cancels every job
    of the run. A failed squeue is read again at the next poll."""
    states = states or element_states
    arrays = sorted({element.rsplit("_", 1)[0] for element in elements})
    began = time.time()
    deadline, started, pending_at, shown = time.monotonic() + limit, {}, {}, False
    now: dict[str, tuple[str, float | None]] | None = None
    while len(started) < len(elements):
        read_at = time.time()
        now = states(arrays)
        problem = prep_problem(elements, run, now)
        if problem:
            raise SystemExit(problem)
        for element, (state, start) in (now or {}).items():
            if element not in elements:
                continue
            if state == "PENDING":
                pending_at[element] = read_at
            else:
                started.setdefault(element, start if start is not None
                                   else pending_at.get(element, began))
        if len(started) == len(elements):
            break
        pending = [e for e in elements if e not in started]
        if not shown and now is not None:
            print(f"prep: {len(started)} of {len(elements)} hosts running; "
                  f"{queue_position(pending[0], pending_jobs())}; waiting at most "
                  f"{limit:.0f} s", flush=True)
            shown = True
        if time.monotonic() >= deadline:
            if now is None:
                raise SystemExit(f"prep hosts not seen running after {limit:.0f} s "
                                 f"(prep_pending_max_seconds): squeue unreadable at the "
                                 f"deadline (hosts may be starting); {len(started)} of "
                                 f"{len(elements)} seen running; the GPU job never started; "
                                 "not resubmitted")
            raise SystemExit(f"prep hosts still PENDING after {limit:.0f} s "
                             f"(prep_pending_max_seconds): {len(started)} of {len(elements)} "
                             f"running; {queue_position(pending[0], pending_jobs())}; the "
                             "GPU job never started; not resubmitted")
        time.sleep(poll)
    ready_deadline = time.monotonic() + ready_limit
    while prep_ready(run) < len(elements):
        problem = prep_problem(elements, run, states(arrays))
        if problem:
            raise SystemExit(problem)
        if time.monotonic() >= ready_deadline:
            raise SystemExit(f"prep hosts not ready {ready_limit:.0f} s after all ran "
                             f"(remote_prepare_wait_seconds): {prep_ready(run)} of "
                             f"{len(elements)} wrote prep-ready/ready-*; see "
                             f"{run}/prep-host-*.log")
        time.sleep(poll)
    return min(started.values())


def prep_elements(plan: dict[str, Any], jobs: dict[str, Any]) -> list[str]:
    """Every prep host's array element, "<prep-i job>_<index>" (commands() order)."""
    groups = [g for g in plan["knobs"]["prep_groups"] if g["nodes"]]
    return [f"{jobs[f'prep-{i}']}_{index}" for i, g in enumerate(groups)
            for index in range(g["nodes"])]


def submit(run: Path, plan: dict[str, Any], cmds: dict[str, list[str]],
           *, run_cmd: Any = None, wait: Any = None, wait_prep: Any = None,
           run_scancel: Any = None) -> dict[str, Any]:
    """Prep jobs first, the GPU job with --dependency=after:<every prep element> (it queues only
    once every prep host runs, so no GPU time waits for prep hosts), env jobs with
    --dependency=after:<GPU job> (no env node is held or charged while the GPU job pends). Then
    wait until every prep host runs, at most plan["prep_pending_max_seconds"], and is ready
    (prep-ready/ready-*), at most plan["prep_wait_seconds"] more, and until gpu.sh confirms its
    start (every poll: a prep host refusing or ending cancels the run), at most
    plan["gpu_pending_max_seconds"] in PENDING and never past prep_lead_seconds after the first
    prep host's start (a later start would outlive the prep jobs' time). Without prep hosts the
    GPU job goes first. Any failure on the way (a later sbatch failing, a bound, Ctrl-C,
    SIGTERM, SIGHUP) cancels every job already submitted, then re-raises. Nothing is retried or
    resubmitted. For what no handler sees (SIGKILL, a crash, a lost login node) a thread touches
    launcher-alive every HEARTBEAT_SECONDS from before the first submit until gpu.sh confirmed:
    gpu.sh refuses to run on a stale one."""
    run_cmd = run_cmd or (lambda cmd: sh(*cmd))
    wait = wait or wait_gpu_start
    wait_prep = wait_prep or wait_prep_start
    jobs: dict[str, Any] = {}
    beat, done = run / "launcher-alive", threading.Event()

    def heartbeat() -> None:
        while not done.wait(HEARTBEAT_SECONDS):
            beat.touch()

    def interrupted(signum: int, frame: Any) -> None:
        raise SystemExit(f"launcher got {signal.Signals(signum).name}")

    def go(name: str, cmd: list[str]) -> str:
        job = run_cmd(cmd).strip().split(";")[0]
        jobs[name] = job
        (run / "jobs.json").write_text(json.dumps(jobs, indent=1))
        return job

    beat.touch()
    thread = threading.Thread(target=heartbeat, name="launcher-alive", daemon=True)
    thread.start()
    handlers = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        for name, cmd in cmds.items():
            if name.startswith("prep-"):
                go(name, cmd)
        elements = prep_elements(plan, jobs) if plan["prep_hosts"] else []
        gpu_cmd = cmds["gpu"]
        if elements:
            gpu_cmd = [*gpu_cmd[:-1], "--dependency=after:" + ":".join(elements), gpu_cmd[-1]]
        gpu = go("gpu", gpu_cmd)
        (run / "gpu-job.txt").write_text(gpu + "\n")  # prep.sh/env.sh: is it still alive
        for name, cmd in cmds.items():
            if name != "gpu" and not name.startswith("prep-"):
                go(name, [*cmd[:-1], f"--dependency=after:{gpu}", cmd[-1]])
        limit, check = float(plan["gpu_pending_max_seconds"]), None
        if elements:
            first = wait_prep(elements, plan["prep_pending_max_seconds"], run,
                              ready_limit=plan["prep_wait_seconds"])
            lead_left = plan["prep_lead_seconds"] - (time.time() - first)
            if lead_left < limit:
                print(f"GPU queue bound {max(lead_left, 0):.0f} s: the first prep host "
                      f"started {time.time() - first:.0f} s ago and its job lasts "
                      f"prep_lead_seconds {plan['prep_lead_seconds']} s past the GPU job's "
                      "time", flush=True)
                limit = max(lead_left, 0.0)
            arrays = sorted({element.rsplit("_", 1)[0] for element in elements})

            def check() -> None:
                problem = prep_problem(elements, run, element_states(arrays))
                if problem:
                    raise SystemExit(problem)
        wait(gpu, limit, run, check=check)
    except BaseException as error:
        result = cancel_all(jobs, run_scancel=run_scancel)
        (run / "submit-failed.txt").write_text(f"{error!r}\n{result}\n")
        print(f"submit failed ({error!r}); {result}", file=sys.stderr)
        raise
    finally:
        done.set()
        thread.join()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return jobs


def cancel_all(jobs: dict[str, Any], *, run_scancel: Any = None) -> str:
    """Dependents before what they depend on: env jobs, then the GPU job, then the prep jobs.
    `after:` holds once its job began OR was cancelled, so a job still queued behind a
    cancelled one would start. Every scancel's return code counts: a failed one says which
    jobs may still be alive."""
    run_scancel = run_scancel or (lambda ids: subprocess.run(["scancel", *ids],
                                                             capture_output=True, text=True))
    dependents = [str(job) for name, job in jobs.items()
                  if name != "gpu" and not name.startswith("prep-")]
    gpu = [str(jobs["gpu"])] if "gpu" in jobs else []
    prep = [str(job) for name, job in jobs.items() if name.startswith("prep-")]
    failed = []
    for ids in (dependents, gpu, prep):
        if ids:
            out = run_scancel(ids)
            if out.returncode != 0:
                failed.append(f"scancel {' '.join(ids)}: rc {out.returncode} "
                              f"{(out.stderr or '').strip()}")
    if failed:
        return (f"SCANCEL FAILED ({'; '.join(failed)}), jobs may still be alive: "
                f"{dependents + gpu + prep}")
    return f"cancelled {dependents + gpu + prep}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", nargs="?", choices=("plan", "preflight", "submit"))
    parser.add_argument("runtag", nargs="?")
    parser.add_argument("--profile", type=Path, default=HERE / "rl5-fastchain.toml")
    parser.add_argument("--site", type=Path)
    parser.add_argument("--cards", type=int)
    parser.add_argument("--card-type")
    parser.add_argument("--layout")
    parser.add_argument("--env-cores", type=int)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fallback", action="store_true")
    parser.add_argument("--long-run", action="store_true",
                        help="wall = long_wall_seconds (20 h, one GPU job)")
    parser.add_argument("--probe-only", action="store_true",
                        help="allow producer_identity=placeholder outside --smoke (CPs void)")
    parser.add_argument("--probe-json", type=Path)
    parser.add_argument("--resume-checkpoint", help="start from this CP (first start from a "
                        "no-shard CP: --set shards_adopt_unsharded_checkpoint=true)")
    parser.add_argument("--resume-source", type=parse_resume_source,
                        help="exact prior producer JSON for this training checkpoint")
    parser.add_argument("--chain-json", type=Path,
                        help="supervise.py only: this run is one generation of a chain")
    parser.add_argument("--eval-manifest", type=Path, help="eval_only: the frozen eval list")
    parser.add_argument("--eval-start-package", action="store_true",
                        help="eval_only: the served model is the site start package")
    parser.add_argument("--out", type=Path, help="plan: also write the full plan.json here "
                        "(e.g. for `readout.py --plan` on a run made before this launcher)")
    parser.add_argument("--shadow-parity", action="store_true",
                        help="RL6: Gate-0 shadow parity ON for the direct-host workers")
    parser.add_argument("--no-shadow-parity", action="store_true",
                        help="RL6: full-speed shadow parity OFF (the 80%% Roofline run)")
    parser.add_argument("--r15-candidate", action="store_true",
                        help="RL6: admit an R15 cell whose memory projection is a "
                             "candidate (W6, or 10/12 per-core), not a measured fit; "
                             "refused W8 cells still fail")
    parser.add_argument("--dry-run", action="store_true",
                        help="RL6: print the structured 1i+2t plan and run only the static "
                             "checks; no sinfo/sbatch/preflight submission. For an RL5 "
                             "profile it is `plan` with an empty sinfo snapshot.")
    args = parser.parse_args(argv)
    if args.command is None:
        if args.dry_run:
            args.command = "plan"
        else:
            parser.error("a command is required (plan, preflight or submit)")
    if args.runtag is None:
        if args.dry_run:
            args.runtag = args.profile.stem
        else:
            parser.error("a runtag is required")
    if not TAG.match(args.runtag):
        raise SystemExit("runtag: lowercase letters, digits and '-'")
    if args.shadow_parity and args.no_shadow_parity:
        parser.error("--shadow-parity and --no-shadow-parity exclude each other")
    if args.shadow_parity:
        args.overrides.append("rl6.shadow_parity=true")
    if args.no_shadow_parity:
        args.overrides.append("rl6.shadow_parity=false")
    try:
        profile = run_profile.load_profile(args.profile, args.overrides)
        rl6 = rl6_launch.section(profile)
        if args.site is None:
            if rl6 is not None and args.dry_run:
                args.site = HERE / "site.example.toml"
            else:
                parser.error("--site is required")
        site = run_profile.load_site(args.site)
        if rl6 is not None:
            if args.cards is None:
                if args.dry_run:
                    args.cards = rl6_launch.RL6_CARDS
                else:
                    parser.error("--cards is required")
            if not args.card_type:
                if args.dry_run:
                    args.card_type = next(iter(site["gpu_types"]))
                else:
                    parser.error("--card-type is required")
            plan = rl6_launch.build_rl6_launch_plan(
                profile, site, Path(site["work_root"]) / f"run-{args.runtag}",
                runtag=args.runtag, card_type=args.card_type, cards=args.cards,
                layout_spec=args.layout, env_cores=args.env_cores, smoke=args.smoke,
                long_run=args.long_run,
                chain=(json.loads(args.chain_json.read_text())
                       if args.chain_json else None),
                resume_checkpoint=args.resume_checkpoint, dry_run=args.dry_run,
                allow_candidate=args.r15_candidate)
            # The benchmark must read the exact profile this launcher froze, even
            # when the operator passed a profile outside the source checkout.
            plan["profile_path"] = str(args.profile.resolve())
            if args.command == "plan" or args.dry_run:
                plan["dry_run"] = bool(args.dry_run)
                plan["checks"] = rl6_launch.checks(plan, dry_run=True)
                if args.out:
                    args.out.write_text(json.dumps(plan, indent=1, ensure_ascii=False,
                                                   default=str))
                print(json.dumps(rl6_launch.plan_summary(plan), indent=1,
                                 ensure_ascii=False, default=str))
                return 0
            plan["dry_run"] = False
            plan["checks"] = rl6_launch.checks(plan, dry_run=False)
            print(rl6_launch.report(plan["checks"]))
            if not all(check["ok"] for check in plan["checks"]):
                return 3
            if args.command == "preflight":
                return 0
            run = freeze(plan, profile, plan["commands"])
            (run / "preflight.txt").write_text(
                rl6_launch.report(plan["checks"]) + "\n")
            (run / "facts.json").write_text(json.dumps({
                "rl6_contract": plan["contract"], "rl6_profile": plan["rl6"],
                "rl6_r15": plan.get("r15")},
                indent=1, default=str))
            jobs = submit(run, plan, plan["commands"])
            print(json.dumps({"run": str(run), "name": plan["name"], "jobs": jobs},
                             ensure_ascii=False), flush=True)
            return 0
        if args.cards is None:
            if args.dry_run:
                args.cards = 3
            else:
                parser.error("--cards is required")
        if not args.card_type:
            if args.dry_run:
                args.card_type = next(iter(site["gpu_types"]))
            else:
                parser.error("--card-type is required")
        if args.resume_source and (not args.resume_checkpoint
                                   or run_profile.values(profile)["eval_only"]
                                   or run_profile.values(profile)["producer_identity"]
                                   != "checkout"):
            raise run_profile.ProfileError("--resume-source needs a training --resume-checkpoint "
                                           "and producer_identity=checkout")
        gpu = site["gpu_types"].get(args.card_type)
        if gpu is None:
            raise SystemExit(f"card type {args.card_type} not in the site profile")
        rows = (json.loads(args.probe_json.read_text()) if args.probe_json
                else [] if args.dry_run
                else probe(gpu["nodes"], gpu["gres"]))
        plan = build_plan(args.runtag, run_profile.values(profile), site, cards=args.cards,
                          card_type=args.card_type, layout_spec=args.layout,
                          env_cores=args.env_cores, smoke=args.smoke, probe_rows=rows,
                          fallback=args.fallback, probe_only=args.probe_only,
                          long_run=args.long_run, resume_checkpoint=args.resume_checkpoint,
                          resume_source=args.resume_source,
                          chain=(json.loads(args.chain_json.read_text())
                                 if args.chain_json else None))
        knobs = run_profile.values(profile)
        if knobs["eval_only"]:
            plan["eval_only"] = eval_list(args.eval_manifest, knobs, args.resume_checkpoint,
                                          args.eval_start_package)
    except (run_profile.ProfileError, layouts.LayoutError,
            rl6_launch.Rl6PlanError) as error:
        print(error, file=sys.stderr)
        return 2
    cmds = commands(plan)
    summary = {k: plan[k] for k in ("name", "target", "gpu_nodes_free_now", "why",
                                     "env_nodes_max", "env_cores_max", "prep_hosts",
                                     "wall_seconds", "gpu_pending_max_seconds",
                                     "producer_identity", "checkpoints_void")}
    summary["placement"] = plan["placement"]
    if plan.get("eval_only"):
        summary["eval_weight_source"] = plan["eval_only"]["weight_source"]
    summary["commands"] = cmds
    if args.command == "plan" or args.dry_run:
        if args.out:
            args.out.write_text(json.dumps(plan, indent=1, ensure_ascii=False, default=str))
        print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
        return 0
    facts = collect_facts(plan, cmds)
    if plan.get("eval_only"):  # the served model, in plan.json and every baseline table
        sha = (facts.get("start_model") or {}).get("package_sha256")
        plan["eval_only"]["model"] = plan.get("resume_checkpoint") or (
            sha and f"start-package:{sha}")
    results = preflight.checks(plan, facts)
    print(preflight.report(results))
    if not all(r.ok for r in results):
        return 3
    if args.command == "preflight":
        return 0
    run = freeze(plan, profile, cmds)
    (run / "preflight.txt").write_text(preflight.report(results) + "\n")
    # The source this run was frozen from: the identity of its run record (readout.py).
    (run / "facts.json").write_text(json.dumps({key: facts.get(key) for key in (
        "src_checkout", "src_rev", "src_features", "env_pkg_rev", "env_candidate_sha256",
        "start_model")},
        indent=1))
    jobs = submit(run, plan, cmds)
    print(json.dumps({"run": str(run), "name": plan["name"], "jobs": jobs}, ensure_ascii=False),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
