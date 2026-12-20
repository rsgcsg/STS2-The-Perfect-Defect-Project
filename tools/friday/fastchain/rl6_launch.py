#!/usr/bin/env python3
"""RL6 Friday launch glue: the `1i+2t` DHR1 plan, its dry-run checks and health.

The RL6 profile (`rl6-100m.toml`, `[rl6]`) is one topology: one inference card
(`rl6-inference`, the `stpd.p1.inference_service rl6-dhr1` DHR1 server), two
training cards (`rl6-learner`, `torchrun --nproc_per_node=2 -m
stpd.rl.rl6_runner`) and the direct-host environment pool
(`rl6-direct-env`, pinned `Sts2Headless` processes, no Node.js on the hot path).

This module owns only the plan and its checks.  It imports nothing from
`launch.py`/`supervise.py` so both can use it, and it hardcodes no host name,
IP, user name, remote path or credential: every path comes from the run
directory and every cross-node address from the private site profile (the one
exception is the site-provided `tcp://` endpoint, which the portability check
allows by exact value).  The one
canonical model/vocabulary/shard/publish contract is repeated on every role and
compared by `checks()`, so a drifted role is refused before anything starts.

Command-line capability reconciliation: the DHR1 server's real parser uses
`--vocabulary`, `--no-cuda-graph` and no explicit CommitAck flag (the runtime
defaults to `require_commit_ack=True`); the learner's parser has no cooling
flag (Cooling v2.1 lives in `Rl6TrainConfig`/the frozen recipe).  The plan
therefore carries the canonical contract and maps it to the flags each parser
actually accepts, instead of emitting a flag the binary would refuse.
"""
from __future__ import annotations

import contextlib
import ipaddress
import json
import math
import os
import re
import shlex
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.append(str(REPO_ROOT / "python"))

import layout as layouts
import run_profile

RL6_PLAN_SCHEMA = "spireagent/friday-fastchain-rl6-plan-1"
RL6_HEALTH_SCHEMA = "spireagent/friday-fastchain-rl6-health-1"
RL6_EVIDENCE_SCHEMA = "spireagent/friday-fastchain-rl6-evidence-1"
RL6_ROLE_INFERENCE = "rl6-inference"
RL6_ROLE_LEARNER = "rl6-learner"
RL6_ROLE_ENV = "rl6-direct-env"
RL6_ROLES = (RL6_ROLE_INFERENCE, RL6_ROLE_LEARNER, RL6_ROLE_ENV)
RL6_LAYOUT = "1i+2t"
RL6_CARDS = 3
# = launch.CANDIDATE_DLL (duplicated: importing launch here would be a cycle).
CANDIDATE_DLL = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
DISTILL_ENTRIES = ("distill", "distill_5m", "distill_then_ppo")
# Continuous in-process direct-host episodes for a steady concurrent window.
RL6_DIRECT_MAX_EPISODES = 0
# A normal STS2 run is 300-900 native steps; 4096 is far beyond that and cuts a
# greedy no-progress loop without touching a legitimate long episode.
RL6_DIRECT_MAX_STEPS_PER_EPISODE = 4096
RL6_WORKER_RESTART_MAX = 12
RL6_WORKER_RESTART_BACKOFF_S = 1.0
RL6_MAX_INFERENCE_WORKERS = 16
# R19 inference knobs the learner/serving merge owns.  The launcher validates
# and forwards them as plain data (``FC_RL6_CONFIG``); it must never import a
# serving symbol that may not exist on this HEAD, so a plan stays buildable
# before and after the inference writer lands.
RL6_R19_CONFIG_KEYS: tuple[tuple[str, type], ...] = (
    ("reuse_graph_shapes", bool),
    ("split_short_entities", int),
    ("c99_split_decode", bool),
    ("env_spread_job", bool),
)
# R20 native single-owner / SHM data-plane keys, forwarded as plain data.
RL6_R20_CONFIG_KEYS: tuple[tuple[str, type], ...] = (
    ("r20_native", bool),
    ("action_bucket_8", bool),
    ("io_shards", int),
    ("decode_workers", int),
    ("hot_target_rows", int),
    ("hot_max_wait_ms", (int, float)),
    ("cold_max_wait_ms", (int, float)),
    ("shm_arena_gib", (int, float)),
    ("chunk_ring_capacity", int),
    ("audit_sample_modulus", int),
)
# Runtime expansion happens in gpu.sh/job-env.sh (Job ID is only known there).
RL6_R20_SHM_DEFAULT = "/dev/shm/rl6-r20-${SLURM_JOB_ID:-local}"
# Linux sockaddr_un.sun_path is 108 bytes including the trailing NUL.
UNIX_PATH_MAX = 107
# The service/learner parsers' accepted spellings for the one contract.  A test
# imports both parsers and pins this table, so a flag rename cannot drift.
INFERENCE_FLAGS = {"vocab_path": "--vocabulary", "shard_dir": "--shard-dir",
                   "publish_dir": "--publish-dir", "model": "--model",
                   "max_batch_rows": "--max-batch-rows",
                   "max_wait_ms": "--max-wait-ms",
                   "batch_aggregation": "--batch-aggregation",
                   "aggregation_target_rows": "--aggregation-target-rows",
                   "aggregation_max_wait_ms": "--aggregation-max-wait-ms",
                   "episode_chunk_steps": "--episode-chunk-steps",
                   "socket": "--socket",
                   "device": "--device", "poll_interval_s": "--poll-interval-s",
                   "use_cuda_graph": "--no-cuda-graph",
                   "compile_inference": "--compile-inference",
                   "sidecar_format": "--sidecar-format",
                   "tight_buckets": "--tight-buckets",
                   "greedy_worker_fraction": "--greedy-worker-fraction",
                   "episode_log": "--episode-log",
                   "ready_file": "--ready-file",
                   "report": "--report"}
LEARNER_FLAGS = {"vocab_path": "--vocab-path", "shard_dir": "--shard-root",
                 "publish_dir": "--publish-dir", "model": "--model",
                 "dataset_rows": "--dataset-rows",
                 "microbatch_rows": "--microbatch-rows",
                 "learning_rate": "--learning-rate",
                 "head_lr": "--head-lr",
                 "entropy_coef": "--entropy-coef",
                 "entropy_normalization": "--entropy-normalization",
                 "noncombat_log_barrier": "--noncombat-log-barrier",
                 "clip": "--clip",
                 "clip_high": "--clip-high",
                 "weight_decay": "--weight-decay",
                 "ema_kl": "--ema-kl",
                 "init_from_ema": "--init-from-ema",
                 "reset_optimizer": "--reset-optimizer",
                 "value_coef": "--value-coef",
                 "terminal_coef": "--terminal-coef",
                 "hp_coef": "--hp-coef",
                 "max_grad_norm": "--max-grad-norm",
                 "ema_decay": "--ema-decay",
                 "decay_mode": "--decay-mode",
                 "decay_start_fraction": "--decay-start-fraction",
                 "decay_min_ratio": "--decay-min-ratio",
                 "decay_steps": "--decay-steps",
                 "decay_seconds": "--decay-seconds",
                 "target_kl": "--target-kl", "mode": "--mode",
                 "teacher_json": "--teacher-json",
                 "distill_temperature": "--distill-temperature",
                 "distill_decay_steps": "--distill-decay-steps",
                 "rows": "--rows",
                 "advantage_norm": "--advantage-norm",
                 "gae_lambda": "--gae-lambda",
                 "combat_end_kappa": "--combat-end-kappa",
                 "publish_every": "--publish-every",
                 "milestone_every": "--milestone-every",
                 "keep_recent": "--keep-recent",
                 "milestone_dir": "--milestone-dir",
                 "ema_warmup": "--ema-warmup",
                 "warmup_head": "--warmup-head",
                 "checkpoint": "--checkpoint",
                 "problem_replay_weight": "--problem-replay-weight",
                 "output": "--output", "steps": "--steps",
                 "wall_seconds": "--wall-seconds", "seed": "--seed",
                 "live": "--live", "grad_accum_steps": "--grad-accum-steps",
                 "shm_name": "--shm-name", "action_bucket_8": "--action-bucket-8",
                 "ppo_epochs": "--ppo-epochs", "fresh_only": "--fresh-only",
                 "min_batch_rows": "--min-new-rows", "no_wrap": "--no-wrap",
                 "compile_model": "--compile",
                 "compile_mode": "--compile-mode",
                 "learner_cpu_producer": "--learner-cpu-producer",
                 "prefetch_workers": "--prefetch-workers",
                 "pin_memory": "--pin-memory",
                 "freeze_text_encoder": "--freeze-text-encoder",
                 "warmup_steps": "--warmup-steps",
                 "tight_buckets": "--tight-buckets",
                 "max_policy_lag": "--max-policy-lag",
                 "no_bf16_allreduce": "--no-bf16-allreduce",
                 "cleanup_consumed_shards": "--cleanup-consumed-shards"}

#: Inference/learner torch.compile modes the rollout accepts.  The learner CLI
#: is owned by the training component; these two flags are forward-declared here
#: so the R18+ profile can request them, and a planning check warns when the
#: installed learner parser does not accept a requested flag yet.
COMPILE_MODES = ("default", "max-autotune-no-cudagraphs")
# Serving batch-aggregation modes accepted by the DHR1 parser.
BATCH_AGGREGATION_MODES = ("inline", "overlap", "backlog")
LEARNER_FLAGS_PENDING_PARSER: dict[str, str] = {
    "--compile-mode": "training CLI adds torch.compile mode selection",
    "--learner-cpu-producer": "training CLI adds the lookahead CPU producer",
}

_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_USER_AT_HOST = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_SECRET = re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|token|private[_-]?key)"
                     r"\s*[=:]\s*\S+")


class Rl6PlanError(ValueError):
    """An RL6 profile/site/topology the launcher refuses to plan."""


def _knobs(profile: dict[str, Any]) -> dict[str, Any]:
    """Accept either `run_profile.load_profile` output or `run_profile.values`."""
    if not isinstance(profile, dict):
        raise Rl6PlanError("profile must be a mapping")
    section = profile.get("rl6")
    if isinstance(section, dict) and isinstance(section.get("value"), dict):
        return run_profile.values(profile)
    return profile


def section(profile: dict[str, Any]) -> dict[str, Any] | None:
    """The validated `[rl6]` section, or None for an RL5 profile."""
    knobs = _knobs(profile)
    rl6 = knobs.get("rl6")
    return rl6 if isinstance(rl6, dict) else None


def is_rl6(profile: dict[str, Any]) -> bool:
    return section(profile) is not None


def model_arch(rl6: dict[str, Any]) -> str:
    arch = str(rl6.get("model") or rl6.get("primary_model") or "mfast_256")
    if arch not in ("mfast_256", "mfast_192"):
        raise Rl6PlanError(f"rl6 model {arch!r}: expected mfast_256 or mfast_192")
    return arch


def service_model(arch: str) -> str:
    return {"mfast_256": "MFast-256", "mfast_192": "MFast-192"}[arch]


def learner_mode(entry: str) -> str:
    if entry == "ppo":
        return "ppo"
    if entry in DISTILL_ENTRIES:
        return "distill"
    raise Rl6PlanError(f"rl6.entry {entry!r}: expected one of ppo, "
                       f"{', '.join(DISTILL_ENTRIES)}")


def _resolve(value: str | os.PathLike[str] | None, base: Path) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path)


def _inside_run(value: str | os.PathLike[str] | None, run: Path, default: str) -> Path:
    path = _resolve(value, run)
    return path if path is not None else run / default


def _as_run_path(value: str | os.PathLike[str] | None, run: Path,
                 default: str) -> Path:
    """`run/<default>` unless an override is absolute; never `run/run/...`."""
    if value is not None and str(value).strip():
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else run / path
    return run / default


def _active_run_path(run: Path, marker: str, value: str | os.PathLike[str] | None,
                     default: str) -> Path:
    """The effective per-job directory recorded by gpu.sh, else the profile path.

    ``gpu.sh`` may relocate shards to ``/dev/shm`` or weights to a hot publish
    directory.  The stable profile path then names a directory that will stay
    empty; the one-line marker is the only truthful source.  An absent/empty
    marker preserves the previous profile/default behaviour exactly.
    """
    try:
        recorded = (run / marker).read_text(encoding="utf-8").strip()
    except OSError:
        recorded = ""
    if recorded:
        return Path(recorded).expanduser()
    return _as_run_path(value, run, default)


def _scrub_repo(value: Any) -> Any:
    """Replace this checkout's absolute root: a derived path is not a hardcoded one."""
    root = str(REPO_ROOT)
    if isinstance(value, str):
        return value.replace(root, "<repo>")
    if isinstance(value, dict):
        return {key: _scrub_repo(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_repo(item) for item in value]
    return value


def _portable_problems(value: Any, *, where: str,
                       allowed: frozenset[str] = frozenset()) -> list[str]:
    """Host/IP/user/secret patterns in a generated role/contract value.

    ``allowed`` holds exact site-provided values (a TCP endpoint the operator
    wrote in the private site/profile): they are job inputs, not a hardcoded
    address.  Any other address-shaped value is still a portability leak.
    """
    problems: list[str] = []
    if isinstance(value, str):
        if value in allowed:
            return problems
        # Site-provided absolute paths are legitimate job inputs; only a literal
        # address, a user@host or a secret is a portability/confidentiality leak.
        checks = (("address", _IPV4), ("user@host", _USER_AT_HOST),
                  ("secret", _SECRET))
        for name, pattern in checks:
            if pattern.search(value):
                problems.append(f"{where}: {name} in {value!r}")
    elif isinstance(value, dict):
        for key, item in value.items():
            problems.extend(_portable_problems(item, where=f"{where}.{key}",
                                               allowed=allowed))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            problems.extend(_portable_problems(item, where=f"{where}[{index}]",
                                               allowed=allowed))
    return problems


def _gpu_type(site: dict[str, Any], card_type: str) -> dict[str, Any]:
    gpu = site.get("gpu_types", {}).get(card_type)
    if gpu is None:
        raise Rl6PlanError(f"card type {card_type!r} not in the site profile")
    return gpu


def _tcp_uri(host: str, port: int) -> str:
    """One IPv4/hostname or bracketed IPv6 TCP URI (never a resolved address)."""
    text = host.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    rendered = f"[{text}]" if ":" in text else text
    return f"tcp://{rendered}:{int(port)}"


def inference_worker_count(rl6: dict[str, Any]) -> int:
    """Validated ``rl6.inference_workers`` in 1..16 (default 1)."""
    value = rl6.get("inference_workers", 1)
    if type(value) is not int or not 1 <= value <= RL6_MAX_INFERENCE_WORKERS:
        raise Rl6PlanError(
            "rl6.inference_workers must be an integer in 1.."
            f"{RL6_MAX_INFERENCE_WORKERS}, got {value!r}")
    return value


def r19_inference_config(rl6: dict[str, Any]) -> dict[str, Any]:
    """Validate and forward optional R19 serving knobs as plain config data.

    The keys are part of ``FC_RL6_CONFIG`` (the full ``[rl6]`` table), so this
    does not need the serving module.  Absent keys stay absent, keeping every
    pre-R19 profile byte-identical.
    """
    forwarded: dict[str, Any] = {}
    for key, kind in RL6_R19_CONFIG_KEYS:
        if key not in rl6:
            continue
        value = rl6[key]
        if kind is bool:
            if type(value) is not bool:
                raise Rl6PlanError(f"rl6.{key} must be a boolean, got {value!r}")
        else:
            if type(value) is not int or value < 0:
                raise Rl6PlanError(
                    f"rl6.{key} must be a non-negative integer, got {value!r}")
        forwarded[key] = value
    return forwarded


def r20_native_mode(rl6: dict[str, Any]) -> bool:
    """Validated ``rl6.r20_native`` opt-in (default false)."""
    value = rl6.get("r20_native", False)
    if type(value) is not bool:
        raise Rl6PlanError(f"rl6.r20_native must be a boolean, got {value!r}")
    return value


def r20_shm_name(rl6: dict[str, Any]) -> str:
    """The runtime SHM region path/name for R20 native mode (or '')."""
    explicit = str(rl6.get("shm_name") or "").strip()
    if explicit:
        return explicit
    return RL6_R20_SHM_DEFAULT if r20_native_mode(rl6) else ""


def r20_inference_config(rl6: dict[str, Any]) -> dict[str, Any]:
    """Validate and forward the R20 native data-plane knobs as plain data."""
    forwarded: dict[str, Any] = {}
    for key, kind in RL6_R20_CONFIG_KEYS:
        if key not in rl6:
            continue
        value = rl6[key]
        if kind is bool:
            if type(value) is not bool:
                raise Rl6PlanError(f"rl6.{key} must be a boolean, got {value!r}")
        elif kind is int:
            if type(value) is not int or value < 0:
                raise Rl6PlanError(
                    f"rl6.{key} must be a non-negative integer, got {value!r}")
        else:
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or float(value) < 0):
                raise Rl6PlanError(
                    f"rl6.{key} must be a non-negative finite number, got {value!r}")
        forwarded[key] = value
    return forwarded


def allocated_endpoint(base: str, run: Path, *, owner: bool) -> str:
    """Publish the allocated GPU host before readiness, read it after readiness."""
    import socket

    prefix = "tcp://allocated-gpu:"
    if not base.startswith(prefix):
        return base
    path = run / "rl6-gpu-ipv4"
    if owner:
        address = socket.gethostbyname(socket.gethostname())
    else:
        address = path.read_text().strip()
    ip = ipaddress.IPv4Address(address)
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise Rl6PlanError("allocated GPU needs a routable unicast IPv4 address")
    if owner:
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(str(ip))
        tmp.replace(path)
    return _tcp_uri(str(ip), int(base[len(prefix):]))


def inference_worker_endpoint(base: str, worker: int, *,
                              transport: str) -> str:
    """Deterministic per-worker DHR1 endpoint; worker 0 keeps ``base``."""
    if type(worker) is not int or worker < 0:
        raise Rl6PlanError(f"invalid inference worker index {worker!r}")
    if worker == 0:
        return base
    if transport == "unix":
        return f"{base}.{worker}"
    if transport == "tcp":
        host, separator, port_text = base.rpartition(":")
        if not separator or not host:
            raise Rl6PlanError(f"cannot derive a TCP worker endpoint from {base!r}")
        try:
            port = int(port_text) + worker
        except ValueError as error:
            raise Rl6PlanError(
                f"cannot derive a TCP worker endpoint from {base!r}") from error
        if not 0 < port < 1 << 16:
            raise Rl6PlanError(
                f"rl6.tcp_port + inference_workers-1 overflows: {base!r} + {worker}")
        return f"{host}:{port}"
    raise Rl6PlanError(f"unknown RL6 transport {transport!r}")


def inference_worker_artifacts(run: Path, workers: int, *,
                               episode_log: str | os.PathLike[str] | None,
                               ) -> list[dict[str, Any]]:
    """Per-worker listening/report/log/episode paths and page prefix.

    ``workers == 1`` returns exactly the historical single-worker names, so a
    profile without ``inference_workers`` is byte-for-byte unchanged.
    """
    if type(workers) is not int or not 1 <= workers <= RL6_MAX_INFERENCE_WORKERS:
        raise Rl6PlanError(f"invalid inference_workers {workers!r}")
    artifacts: list[dict[str, Any]] = []
    for worker in range(workers):
        if workers == 1:
            listening = run / "rl6-inference-listening"
            report = run / "rl6-inference-report.json"
            log = run / "rl6-inference.log"
            episode = None
            if episode_log:
                path = Path(episode_log)
                episode = path if path.is_absolute() else run / path
            prefix = "rl6"
        else:
            listening = run / f"rl6-inference-listening-{worker}"
            report = run / f"rl6-inference-stats-{worker}.json"
            log = run / f"rl6-inference-{worker}.log"
            episode = (run / f"rl6-episodes-w{worker}.jsonl"
                       if episode_log else None)
            prefix = f"inf{worker}"
        artifacts.append({
            "worker": worker, "listening_file": listening, "report": report,
            "log": log, "episode_log": episode, "page_prefix": prefix,
        })
    return artifacts



def worker_sampling_seed(seed: int, worker: int, workers: int) -> int | None:
    """Sampling-only RNG namespace for one inference worker.

    ``--seed`` must stay identical across workers so every service builds the
    same initial weights; this value only decorrelates the categorical uniforms.
    Returns ``None`` for the single-worker case so its command stays
    byte-identical to the historical one.
    """
    if workers <= 1:
        return None
    return int(seed) * 1000 + int(worker)


def format_rl6_worker_seed(seed_start: int, worker_slot: int, attempt: int = 1) -> str:
    """Collision-free uppercase alphanumeric base seed for NativeDirectMode.EpisodeSeed.

    NativeDirectMode appends ``episodeIndex`` (empty on episode 0, ``"1"``, ``"2"``, ...)
    directly onto the base seed, so bare integers collide across workers and restarts
    (e.g. ``"1" + "0" == "10"``).  Encoding ``R<start>W<slot>A<attempt>E`` makes
    ``(seed_start, worker_slot, attempt, episode_index)`` strictly injective.
    """
    return f"R{max(0, int(seed_start))}W{max(0, int(worker_slot))}A{max(1, int(attempt))}E"


def _worker_command(*, dotnet: Path, dll: Path, cpu: int, numapin: bool,
                    numa: int) -> list[str]:
    """One pinned direct-host worker.  The C# process speaks DHR1 itself."""
    command: list[str] = []
    if numapin:
        command += ["numactl", f"--cpunodebind={numa}", f"--physcpubind={cpu}"]
    command += ["taskset", "-c", str(cpu), str(dotnet), str(dll)]
    return command


def effective_ready_timeout_s(rl6: dict[str, Any]) -> float:
    """Ready timeout; compiled workers need >=420 s (>=480 s for W>=4).

    Up to four inference processes share the card and may all compile at
    startup; the historical 300 s default would kill a healthy cold start.  A
    larger explicit setting is kept; a smaller one is raised to the 420 s floor,
    or 480 s when four workers each compile a fused CUDA-graph path.
    """
    timeout = float(rl6.get("ready_timeout_s", 300.0))
    if bool(rl6.get("compile_inference", False)):
        workers = rl6.get("inference_workers", 1)
        floor = 480.0 if (type(workers) is int and workers >= 4) else 420.0
        timeout = max(timeout, floor)
    return timeout


def resolved_compile_modes(rl6: dict[str, Any]) -> tuple[str, str]:
    """``(inference_mode, learner_mode)``; the learner inherits by default."""
    inference_mode = str(rl6.get("compile_mode") or "default")
    learner_mode = rl6.get("learner_compile_mode")
    if learner_mode in (None, ""):
        learner_mode = inference_mode
    learner_mode = str(learner_mode)
    for mode in (inference_mode, learner_mode):
        if mode not in COMPILE_MODES:
            raise Rl6PlanError(
                f"torch.compile mode {mode!r}: expected one of {COMPILE_MODES} "
                "(reduce-overhead owns a hidden CUDA graph pool and is refused)")
    return inference_mode, learner_mode


def batch_aggregation_knobs(
        rl6: dict[str, Any]) -> tuple[str | None, int | None, float | None]:
    """Validated ``rl6.batch_aggregation*`` knobs; absent keys stay absent."""
    mode = rl6.get("batch_aggregation")
    if mode is not None and (
            not isinstance(mode, str) or mode not in BATCH_AGGREGATION_MODES):
        raise Rl6PlanError(
            f"rl6.batch_aggregation {mode!r}: expected one of "
            f"{', '.join(BATCH_AGGREGATION_MODES)}")
    target = rl6.get("aggregation_target_rows")
    if target is not None and (type(target) is not int or target <= 0):
        raise Rl6PlanError(
            f"rl6.aggregation_target_rows must be a positive integer, got {target!r}")
    wait_ms = rl6.get("aggregation_max_wait_ms")
    if wait_ms is not None and (
            isinstance(wait_ms, bool)
            or not isinstance(wait_ms, (int, float))
            or not math.isfinite(float(wait_ms))
            or wait_ms < 0):
        raise Rl6PlanError(
            "rl6.aggregation_max_wait_ms must be a non-negative finite "
            f"number, got {wait_ms!r}")
    return (
        None if mode is None else str(mode),
        None if target is None else int(target),
        None if wait_ms is None else float(wait_ms),
    )


def batch_aggregation_flags(rl6: dict[str, Any]) -> list[str]:
    """Emit aggregation flags only when a profile configures them."""
    mode, target, wait_ms = batch_aggregation_knobs(rl6)
    flags: list[str] = []
    if mode is not None:
        flags += [INFERENCE_FLAGS["batch_aggregation"], mode]
    if target is not None:
        flags += [INFERENCE_FLAGS["aggregation_target_rows"], str(target)]
    if wait_ms is not None:
        flags += [INFERENCE_FLAGS["aggregation_max_wait_ms"],
                  str(float(wait_ms))]
    return flags


def inference_probe_flags(rl6: dict[str, Any]) -> list[str]:
    """Optional serving controls shared by dry-run and the started role."""
    flags = ["--compact-graphs"] if rl6.get("compact_graphs") else []
    inference_mode, _learner_mode = resolved_compile_modes(rl6)
    if inference_mode != "default":
        flags += ["--compile-mode", inference_mode]
    flags.append("--share-graph-pool" if rl6.get("share_graph_pool", True)
                 else "--no-share-graph-pool")
    if "narrow_split_staging" in rl6:
        flags.append("--narrow-split-staging" if rl6["narrow_split_staging"]
                     else "--no-narrow-split-staging")
    if "c99_split_decode" in rl6:
        flags.append("--c99-split-decode" if rl6["c99_split_decode"]
                     else "--no-c99-split-decode")
    if "split_short_entities" in rl6:
        flags += ["--split-short-entities", str(int(rl6["split_short_entities"]))]
    preset = str(rl6.get("graph_preset") or "auto")
    if preset not in ("auto", "production", "r18plus_compact", "r19_compact",
                      "r20_native", "r20_native_a16"):
        raise Rl6PlanError(
            f"rl6.graph_preset {preset!r}: expected auto, production, "
            "r18plus_compact, r19_compact, r20_native or r20_native_a16")
    if preset != "auto":
        flags += ["--graph-preset", preset]
    if rl6.get("async_staging"):
        flags.append("--async-staging")
    if rl6.get("shape_counters"):
        flags.append("--shape-counters")
    if rl6.get("split_scenes"):
        flags.append("--split-scenes")
    if rl6.get("async_fetch"):
        flags.append("--async-fetch")
    if rl6.get("vectorized_copies"):
        flags.append("--vectorized-copies")
    if rl6.get("reuse_graph_shapes"):
        flags.append("--reuse-graph-shapes")
    if keys := rl6.get("compact_graph_extra_keys"):
        flags += ["--compact-graph-extra-keys", json.dumps(keys, separators=(",", ":"))]
    for key, flag in (("cuda_memory_fraction", "--cuda-memory-fraction"),
                      ("decoded_queue_capacity", "--decoded-queue-capacity"),
                      ("dhr1_timing_every", "--dhr1-timing-every"),
                      ("cuda_event_every", "--cuda-event-every"),
                      ("gil_probe_hz", "--gil-probe-hz")):
        if key in rl6:
            flags += [flag, str(rl6[key])]
    flags += batch_aggregation_flags(rl6)
    return flags


def _inference_command(*, python: str, rl6: dict[str, Any], arch: str,
                       paths: dict[str, Any], run: Path,
                       worker: int = 0, workers: int = 1) -> list[str]:
    artifacts = inference_worker_artifacts(
        run, workers, episode_log=rl6.get("episode_log"))
    artifact = artifacts[worker]
    endpoint = inference_worker_endpoint(
        str(paths["endpoint"]), worker, transport=str(paths["transport"]))
    if r20_native_mode(rl6):
        r20_cfg = r20_inference_config(rl6)
        shm_name = str(paths.get("shm_name") or r20_shm_name(rl6))
        action_b8 = bool(rl6.get("action_bucket_8", True))
        raw_preset = str(rl6.get("graph_preset") or "r20_native")
        effective_preset = (
            "r20_native_a16"
            if (raw_preset == "r20_native" and not action_b8)
            else raw_preset
        )
        command = [
            python, "-m", "stpd.rl6_native.inference_owner",
            "--r20-native",
            "--r20-shm-name", shm_name,
            INFERENCE_FLAGS["socket"], endpoint,
            INFERENCE_FLAGS["ready_file"], str(artifact["listening_file"]),
            INFERENCE_FLAGS["shard_dir"], str(paths["shard_dir"]),
            INFERENCE_FLAGS["publish_dir"], str(paths["publish_dir"]),
            INFERENCE_FLAGS["vocab_path"], str(paths["vocab_path"]),
            INFERENCE_FLAGS["model"], service_model(arch),
            INFERENCE_FLAGS["max_batch_rows"], str(int(paths["max_batch_rows"])),
            INFERENCE_FLAGS["max_wait_ms"], _number(paths["max_wait_ms"]),
            INFERENCE_FLAGS["episode_chunk_steps"],
            str(int(paths["episode_chunk_steps"])),
            "--max-connections", str(int(paths["max_connections"])),
            INFERENCE_FLAGS["poll_interval_s"], _number(paths["poll_interval_s"]),
            "--seed", str(int(rl6.get("seed", 1))),
            INFERENCE_FLAGS["device"], "cuda:0",
            INFERENCE_FLAGS["report"], str(artifact["report"]),
            "--graph-preset", effective_preset,
            "--action-bucket-8" if action_b8 else "--no-action-bucket-8",
        ]
        if rl6.get("compact_graphs"):
            command.append("--compact-graphs")
        if rl6.get("reuse_graph_shapes"):
            command.append("--reuse-graph-shapes")
        if rl6.get("tight_buckets"):
            command.append("--tight-buckets")
        if rl6.get("episode_log"):
            command += [INFERENCE_FLAGS["episode_log"], str(artifact["episode_log"])]
        for key, flag in (
                ("io_shards", "--io-shards"),
                ("decode_workers", "--decode-workers"),
                ("hot_target_rows", "--hot-target-rows"),
                ("hot_max_wait_ms", "--hot-max-wait-ms"),
                ("cold_max_wait_ms", "--cold-max-wait-ms"),
                ("shm_arena_gib", "--shm-arena-gib"),
                ("chunk_ring_capacity", "--chunk-ring-capacity"),
                ("audit_sample_modulus", "--audit-sample-modulus")):
            if key in r20_cfg:
                value = r20_cfg[key]
                command += [flag, str(value) if isinstance(value, int)
                            and not isinstance(value, bool) else _number(value)]
        if bool(rl6.get("compile_inference", False)):
            command.append(INFERENCE_FLAGS["compile_inference"])
        fraction = float(rl6.get("greedy_worker_fraction", 0.0) or 0.0)
        command += [INFERENCE_FLAGS["greedy_worker_fraction"], _number(fraction)]
        return command
    command = [python, "-m", "stpd.p1.inference_service", "rl6-dhr1",
               INFERENCE_FLAGS["socket"], endpoint,
               INFERENCE_FLAGS["ready_file"], str(artifact["listening_file"]),
               INFERENCE_FLAGS["shard_dir"], str(paths["shard_dir"]),
               INFERENCE_FLAGS["publish_dir"], str(paths["publish_dir"]),
               INFERENCE_FLAGS["vocab_path"], str(paths["vocab_path"]),
               INFERENCE_FLAGS["model"], service_model(arch),
               INFERENCE_FLAGS["max_batch_rows"], str(int(paths["max_batch_rows"])),
               INFERENCE_FLAGS["max_wait_ms"], _number(paths["max_wait_ms"]),
               INFERENCE_FLAGS["episode_chunk_steps"],
               str(int(paths["episode_chunk_steps"])),
               "--max-connections", str(int(paths["max_connections"])),
               INFERENCE_FLAGS["poll_interval_s"], _number(paths["poll_interval_s"]),
               "--seed", str(int(rl6.get("seed", 1))),
               INFERENCE_FLAGS["device"], "cuda:0",
               INFERENCE_FLAGS["report"], str(artifact["report"])]
    if workers > 1:
        command += ["--page-prefix", str(artifact["page_prefix"])]
        sampling_seed = worker_sampling_seed(
            int(rl6.get("seed", 1)), worker, workers)
        if sampling_seed is not None:
            command += ["--sampling-seed", str(sampling_seed)]
    if not rl6.get("use_cuda_graph", True):
        command.append(INFERENCE_FLAGS["use_cuda_graph"])
    if bool(rl6.get("compile_inference", False)):
        command.append(INFERENCE_FLAGS["compile_inference"])
    command += inference_probe_flags(rl6)
    sidecar_format = str(rl6.get("sidecar_format") or "").strip().lower()
    if sidecar_format in ("json", "bin"):
        command += [INFERENCE_FLAGS["sidecar_format"], sidecar_format]
    if bool(rl6.get("tight_buckets", False)):
        command.append(INFERENCE_FLAGS["tight_buckets"])
    fraction = float(rl6.get("greedy_worker_fraction", 0.0) or 0.0)
    command += [INFERENCE_FLAGS["greedy_worker_fraction"], _number(fraction)]
    if artifact["episode_log"] is not None:
        command += [INFERENCE_FLAGS["episode_log"], str(artifact["episode_log"])]
    return command


def learner_execution_flags(rl6: dict[str, Any], mode: str) -> list[str]:
    """Execution options shared by the launch plan and the Slurm role."""
    command: list[str] = []
    if mode == "ppo":
        command.append(LEARNER_FLAGS["live"])
        if bool(rl6.get("fresh_only", False)):
            command.append(LEARNER_FLAGS["fresh_only"])
        if bool(rl6.get("no_wrap", False)):
            command.append(LEARNER_FLAGS["no_wrap"])
        min_batch_rows = int(rl6.get("min_batch_rows", 0))
        if min_batch_rows > 0:
            command += [LEARNER_FLAGS["min_batch_rows"], str(min_batch_rows)]
    grad_accum = int(rl6.get("grad_accum_steps", 1))
    if grad_accum > 1:
        command += [LEARNER_FLAGS["grad_accum_steps"], str(grad_accum)]
    ppo_epochs = int(rl6.get("ppo_epochs", 1))
    if ppo_epochs > 1:
        command += [LEARNER_FLAGS["ppo_epochs"], str(ppo_epochs)]
    prefetch = int(rl6.get("prefetch_workers", 2))
    command += [LEARNER_FLAGS["prefetch_workers"], str(prefetch)]
    _inference_mode, learner_mode = resolved_compile_modes(rl6)
    if learner_mode != "default":
        command += [LEARNER_FLAGS["compile_mode"], learner_mode]
    if rl6.get("learner_cpu_producer"):
        command.append(LEARNER_FLAGS["learner_cpu_producer"])
    if bool(rl6.get("pin_memory", True)):
        command.append(LEARNER_FLAGS["pin_memory"])
    if rl6.get("short_scenes"):
        command.append("--short-scenes")
    if bool(rl6.get("action_bucket_8", r20_native_mode(rl6))):
        command.append(LEARNER_FLAGS["action_bucket_8"])
    shm_name = r20_shm_name(rl6)
    if shm_name:
        command += [LEARNER_FLAGS["shm_name"], shm_name]
    if rl6.get("prefetch_h2d"):
        command.append("--prefetch-h2d")
    if bool(rl6.get("freeze_text_encoder", True)):
        command.append(LEARNER_FLAGS["freeze_text_encoder"])
    if bool(rl6.get("compile_model", False)):
        command.append(LEARNER_FLAGS["compile_model"])
    warmup_steps = int(rl6.get("warmup_steps", 0))
    if warmup_steps > 0:
        command += [LEARNER_FLAGS["warmup_steps"], str(warmup_steps)]
    if bool(rl6.get("ema_warmup", False)):
        command.append(LEARNER_FLAGS["ema_warmup"])
    if bool(rl6.get("warmup_head", False)):
        command.append(LEARNER_FLAGS["warmup_head"])
    if bool(rl6.get("tight_buckets", False)):
        command.append(LEARNER_FLAGS["tight_buckets"])
    max_policy_lag = int(rl6.get("max_policy_lag", 0))
    if max_policy_lag > 0:
        command += [LEARNER_FLAGS["max_policy_lag"], str(max_policy_lag)]
    for key in ("learning_rate", "head_lr", "entropy_coef",
                "noncombat_log_barrier", "clip", "clip_high", "weight_decay",
                "ema_kl", "value_coef",
                "terminal_coef", "hp_coef", "max_grad_norm", "ema_decay"):
        if key in rl6 and rl6[key] is not None:
            command += [LEARNER_FLAGS[key], _number(rl6[key])]
    if rl6.get("entropy_normalization"):
        command += [LEARNER_FLAGS["entropy_normalization"],
                    str(rl6["entropy_normalization"])]
    if bool(rl6.get("init_from_ema", False)):
        command.append(LEARNER_FLAGS["init_from_ema"])
    if bool(rl6.get("reset_optimizer", False)):
        command.append(LEARNER_FLAGS["reset_optimizer"])
    problem_weight = rl6.get("problem_replay_weight",
                             rl6.get("replay_problem_weight"))
    if problem_weight is not None:
        command += [LEARNER_FLAGS["problem_replay_weight"],
                    _number(problem_weight)]
    decay_mode = str(rl6.get("decay_mode") or "none")
    if decay_mode != "none":
        command += [LEARNER_FLAGS["decay_mode"], decay_mode]
        if "decay_start_fraction" in rl6:
            command += [LEARNER_FLAGS["decay_start_fraction"],
                        _number(rl6["decay_start_fraction"])]
        if "decay_min_ratio" in rl6:
            command += [LEARNER_FLAGS["decay_min_ratio"],
                        _number(rl6["decay_min_ratio"])]
        if int(rl6.get("decay_steps", 0)) > 0:
            command += [LEARNER_FLAGS["decay_steps"], str(int(rl6["decay_steps"]))]
        if float(rl6.get("decay_seconds", 0.0)) > 0:
            command += [LEARNER_FLAGS["decay_seconds"], _number(rl6["decay_seconds"])]
    if rl6.get("bf16_allreduce") is False:
        command.append(LEARNER_FLAGS["no_bf16_allreduce"])
    if bool(rl6.get("cleanup_consumed_shards", False)):
        command.append(LEARNER_FLAGS["cleanup_consumed_shards"])
    if rl6.get("milestone_dir"):
        command += [LEARNER_FLAGS["milestone_dir"], str(rl6["milestone_dir"])]
    return command


def _learner_command(*, torchrun: str, rl6: dict[str, Any], arch: str, mode: str,
                     paths: dict[str, Any], teacher_json: Path | None,
                     run: Path) -> list[str]:
    command = [torchrun, "--nproc_per_node=2", "--standalone", "-m", "stpd.rl.rl6_runner",
               LEARNER_FLAGS["mode"], mode, LEARNER_FLAGS["model"], arch,
               "--device", "cuda",
               LEARNER_FLAGS["shard_dir"], str(paths["shard_dir"]),
               LEARNER_FLAGS["publish_dir"], str(paths["publish_dir"]),
               LEARNER_FLAGS["vocab_path"], str(paths["vocab_path"]),
               LEARNER_FLAGS["dataset_rows"], str(paths["dataset_rows"]),
               LEARNER_FLAGS["microbatch_rows"], str(paths["microbatch_rows"]),
               LEARNER_FLAGS["target_kl"], _number(paths["target_kl"]),
               LEARNER_FLAGS["advantage_norm"], str(rl6.get("advantage_norm", "by_combat")),
               LEARNER_FLAGS["gae_lambda"], _number(rl6.get("gae_lambda", 0.99)),
               LEARNER_FLAGS["combat_end_kappa"],
               _number(rl6.get("combat_end_kappa", 0.5)),
               LEARNER_FLAGS["publish_every"], str(int(rl6.get("publish_every", 1))),
               LEARNER_FLAGS["milestone_every"], str(int(rl6.get("milestone_every", 0))),
               LEARNER_FLAGS["keep_recent"], str(int(rl6.get("keep_recent", 5))),
               LEARNER_FLAGS["seed"], str(int(rl6.get("seed", 1))),
               LEARNER_FLAGS["output"], str(run / "learner-summary.json")]
    command += learner_execution_flags(rl6, mode)
    if paths.get("steps"):
        command += [LEARNER_FLAGS["steps"], str(paths["steps"])]
    if paths.get("wall_seconds"):
        command += [LEARNER_FLAGS["wall_seconds"], _number(paths["wall_seconds"])]
    if paths.get("checkpoint"):
        command += [LEARNER_FLAGS["checkpoint"], str(paths["checkpoint"])]
    if mode == "distill":
        if teacher_json is None:
            raise Rl6PlanError("rl6 distillation needs a teacher directory")
        command += [LEARNER_FLAGS["teacher_json"], str(teacher_json),
                    LEARNER_FLAGS["rows"],
                    str(int(rl6.get("distill_rows", 5_000_000))),
                    LEARNER_FLAGS["distill_temperature"],
                    _number(rl6.get("distill_temperature", 3.0)),
                    LEARNER_FLAGS["distill_decay_steps"],
                    str(int(rl6.get("distill_decay_steps", 1000)))]
    return command


def _number(value: Any) -> str:
    text = f"{float(value):.10g}"
    return text


def _steps(rl6: dict[str, Any], wall_seconds: int = 0) -> int:
    """The generation's step budget.

    An explicit `rl6.steps`/`ppo_steps` wins.  A wall-bound generation asks for
    a step cap large enough that `--wall-seconds` ends it (the runner otherwise
    stops after `ceil(dataset_rows / microbatch_rows)` steps, which would cut a
    long Roofline window after one dataset pass).  With no wall, the profile's
    last dataset stage is the honest finite budget.
    """
    value = rl6.get("steps") or rl6.get("ppo_steps")
    if value:
        return int(value)
    if wall_seconds and wall_seconds > 0:
        return 1_000_000_000
    stages = rl6.get("dataset_steps") or []
    return int(stages[-1]) if stages else 0


def _teacher_path(rl6: dict[str, Any], base: Path) -> Path | None:
    explicit = str(rl6.get("teacher_json") or "").strip()
    directory = str(rl6.get("teacher_dir") or "").strip()
    if explicit:
        return _resolve(explicit, base)
    if not directory:
        return None
    if directory.endswith(".json"):
        return _resolve(directory, base)
    resolved = _resolve(directory, base)
    return resolved / "teacher.json" if resolved is not None else None


def build_rl6_launch_plan(profile: dict[str, Any], site: dict[str, Any],
                          run_dir: str | os.PathLike[str], *, runtag: str | None = None,
                          card_type: str | None = None, cards: int = RL6_CARDS,
                          layout_spec: str | None = None, env_cores: int | None = None,
                          smoke: bool = False, long_run: bool = False,
                          chain: dict[str, Any] | None = None,
                          resume_checkpoint: str | None = None,
                          dry_run: bool = True) -> dict[str, Any]:
    """Build the portable `1i+2t` launch plan (nothing is submitted or run).

    Fails closed for a missing distillation teacher, a non-live transport or a
    contract the real parsers cannot honor.  Paths are resolved against
    `run_dir`/the repository; no site host or credential enters the plan.
    """
    knobs = _knobs(profile)
    rl6 = knobs.get("rl6")
    if not isinstance(rl6, dict):
        raise Rl6PlanError("profile has no [rl6] section: RL6 planning is opt-in")
    if any(rl6.get(key) for key in ("reuse_graph_shapes", "compact_graph_extra_keys",
                                   "shape_counters")) \
            and not rl6.get("compact_graphs"):
        raise Rl6PlanError("graph keys, shape reuse, and shape counters require compact_graphs")
    if rl6.get("async_fetch") and not rl6.get("async_staging"):
        raise Rl6PlanError("async_fetch requires async_staging on CUDA")
    if (rl6.get("short_scenes") or rl6.get("split_scenes")) and not rl6.get("tight_buckets"):
        raise Rl6PlanError("short and split scenes require tight_buckets")
    if rl6.get("split_scenes") and not rl6.get("compact_graphs"):
        raise Rl6PlanError("split scenes require compact_graphs")
    inference_compile_mode, learner_compile_mode = resolved_compile_modes(rl6)
    if rl6.get("narrow_split_staging") and not rl6.get("split_scenes"):
        raise Rl6PlanError("narrow split staging requires split_scenes")
    if rl6.get("split_scenes") and str(
            rl6.get("graph_preset") or "auto") == "production":
        raise Rl6PlanError(
            "split scenes need a graph preset with short graphs "
            "(auto, r18plus_compact or r19_compact), not production")
    if rl6.get("prefetch_h2d") and (
        not rl6.get("pin_memory", True)
        or (not rl6.get("prefetch_workers", 2)
            and not rl6.get("learner_cpu_producer"))
    ):
        raise Rl6PlanError(
            "prefetch_h2d requires pinned memory and prefetch workers "
            "or learner_cpu_producer")
    if cards != RL6_CARDS:
        raise Rl6PlanError(f"rl6 layout {RL6_LAYOUT} needs exactly {RL6_CARDS} cards, "
                           f"got {cards}")
    spec = layout_spec or RL6_LAYOUT
    if spec != RL6_LAYOUT:
        raise Rl6PlanError(f"rl6 layout must be {RL6_LAYOUT}, got {spec!r}")
    if isinstance(site, dict) and isinstance(site.get("site"), dict) \
            and "gpu_types" not in site:
        site = site["site"]  # a raw TOML document, not `load_site`'s table
    if not isinstance(site, dict) or "gpu_types" not in site:
        raise Rl6PlanError("an RL6 plan needs the site profile's [site] table")
    card_type = card_type or next(iter(site["gpu_types"]))
    gpu = _gpu_type(site, card_type)
    hardware = rl6.get("hardware")
    if hardware or gpu["gres"].lower() == "a30":
        from stpd.rl.rl6_hardware import DEVICES
        if hardware != gpu["gres"].lower():
            raise Rl6PlanError("device profile and site GRES disagree")
        if not rl6.get("benchmark_after_window"):
            raise Rl6PlanError("device qualification requires post-window benchmark")
        if gpu.get("memory_gib") != DEVICES[hardware].nominal_gib or not gpu.get("node_cores"):
            raise Rl6PlanError("declare matching memory_gib and node_cores for qualification")
        if hardware == "a30" and (gpu.get("node_cores") != 48 or gpu.get("nodelist")):
            raise Rl6PlanError("A30 requires an unpinned 48-core site entry")
        rl6 = {k: v for k, v in rl6.items() if not k.startswith("a100_")}
        if "problem_replay_weight" in rl6:
            rl6.pop("replay_problem_weight", None)
        knobs = dict(knobs, rl6=rl6)
    run = Path(run_dir)
    tag = runtag or run.name.removeprefix("run-") or "rl6"
    entry = str(rl6.get("entry", "ppo"))
    mode = learner_mode(entry)
    arch = model_arch(rl6)
    if not bool(rl6.get("require_commit_ack", True)):
        raise Rl6PlanError("rl6-dhr1 live serving requires rl6.require_commit_ack=true "
                           "(an un-acked row must never reach a training shard)")
    if not bool(rl6.get("use_bf16", True)):
        raise Rl6PlanError("rl6-dhr1 has no BF16-off switch; the Roofline contract is "
                           "BF16 trunk + strict-FP32 score head")
    # A private site profile may carry the cross-node transport (the only place
    # a real bind/dial address belongs); the portable profile supplies defaults
    # and `--set rl6.*` remains the per-run override.
    transport = str(site.get("rl6_transport") or rl6.get("transport", "unix"))
    if transport not in ("unix", "tcp"):
        raise Rl6PlanError(f"rl6.transport {transport!r}: expected unix or tcp")
    tcp_bind = str(site.get("rl6_tcp_bind") or rl6.get("tcp_bind") or "").strip()
    tcp_host = str(site.get("rl6_tcp_host") or rl6.get("tcp_host") or "").strip()
    tcp_port = int(site.get("rl6_tcp_port") or rl6.get("tcp_port") or 0)
    if transport == "tcp":
        if not 0 < tcp_port < 1 << 16:
            raise Rl6PlanError("rl6.transport=tcp requires rl6.tcp_port in 1..65535")
        if not tcp_bind:
            raise Rl6PlanError("rl6.transport=tcp requires rl6.tcp_bind (the GPU-side "
                               "listen address; a site value, never committed)")
        if tcp_host and (tcp_bind == "allocated-gpu") != (tcp_host == "allocated-gpu"):
            raise Rl6PlanError("allocated-gpu must be used for both TCP addresses")
        if not tcp_host:
            try:
                wildcard = ipaddress.ip_address(tcp_bind.strip("[]")).is_unspecified
            except ValueError:
                wildcard = False
            if wildcard:
                raise Rl6PlanError("rl6.transport=tcp with a wildcard tcp_bind needs "
                                   "rl6.tcp_host (the address env nodes dial)")
            tcp_host = tcp_bind
    inference_workers = inference_worker_count(rl6)
    r19_config = r19_inference_config(rl6)
    r20_native = r20_native_mode(rl6)
    r20_config = r20_inference_config(rl6)
    r20_shm = r20_shm_name(rl6)
    if r20_native and inference_workers != 1:
        raise Rl6PlanError(
            "rl6.r20_native requires inference_workers=1 "
            "(one native GPU owner process, no CUDA MPS)")
    if r20_native and not rl6.get("compact_graphs"):
        raise Rl6PlanError("rl6.r20_native requires compact_graphs")
    if r20_native and rl6.get("split_scenes"):
        raise Rl6PlanError("rl6.r20_native is the single-owner path; split_scenes is not used")
    if transport == "tcp" and tcp_port + inference_workers - 1 >= 1 << 16:
        raise Rl6PlanError(
            f"rl6.tcp_port={tcp_port} + inference_workers={inference_workers} "
            "overflows the uint16 port range")
    shadow = bool(rl6.get("shadow_parity", False))
    numa_pinning = bool(rl6.get("numa_pinning", True))
    cores_per_node = int(rl6.get("workers_per_node", 16))
    workers_per_core = max(1, int(rl6.get("workers_per_core", 1)))
    spawned_workers_per_node = cores_per_node * workers_per_core
    total_cores = int(env_cores if env_cores is not None
                      else rl6.get("env_cores", 304))
    env_nodes = max(1, math.ceil(total_cores / cores_per_node))
    numa_nodes = max(1, int(rl6.get("numa_nodes", 2)))
    # One CPU budget, not two: this planner used the generic
    # `knobs.service_cores` while gpu.sh honoured `rl6.service_cores`.  Before
    # this change a profile with `rl6.service_cores=32` requested 16 + 16 x 2
    # = 48 cores but gpu.sh handed out 32 service + 16 learner (8/rank), whereas
    # R15's dry plan and witness both show the intended 64.  Resolve the
    # effective service share here and carry it into both the Slurm request and
    # job-env.sh; gpu.sh then pins exactly rank_cores x ranks to the learner.
    rank_cores = int(knobs.get("rank_cores", 16))
    service_cores = int(rl6.get("service_cores", 0) or 0) or int(
        knobs.get("service_cores", 16))
    if service_cores <= 0 or rank_cores <= 0:
        raise Rl6PlanError("rl6 service_cores and rank_cores must be positive")
    placement = layouts.place(RL6_LAYOUT, RL6_CARDS, card_type,
                              service_cores=service_cores, rank_cores=rank_cores)
    service_card = placement.service_card
    train_cards = list(placement.train_cards)
    ranks = len(train_cards)
    # The learner role exports CUDA_VISIBLE_DEVICES=train_cards, so inside the
    # process the first training card is cuda:0.  The generic layout field names
    # the absolute job card (cuda:1 here), which is not what the command executes.
    placement = replace(placement, learner_visible=tuple(train_cards),
                        learner_device="cuda")
    assert placement.gpu_cores == service_cores + rank_cores * ranks
    cpu_plan = {
        "service_cores": service_cores,
        "rank_cores": rank_cores,
        "ranks": ranks,
        "learner_cores": rank_cores * ranks,
        "gpu_cores": service_cores + rank_cores * ranks,
        "learner_visible": list(train_cards),
        "learner_device": "cuda",
        "mps_scope": "disabled" if r20_native else "service_card_only",
    }
    extra = rl6.get("inference_per_learner_card", 0)
    if type(extra) is not int or not 0 <= extra <= 2:
        raise Rl6PlanError("inference_per_learner_card must be 0, 1, or 2")
    if extra and (inference_workers <= len(train_cards) * extra
                  or not rl6.get("compact_graphs")
                  or not 0 < rl6.get("cuda_memory_fraction", 0) <= 0.125):
        raise Rl6PlanError(
            "shared learner cards require a dedicated inference worker, compact "
            "graphs, and a CUDA inference allocator cap of at most 12.5%")
    worker_cards = [service_card] * (inference_workers - len(train_cards) * extra)
    worker_cards.extend(card for card in train_cards for _ in range(extra))
    # The job runs the source checkout named by the site: resolve a portable
    # relative vocabulary/teacher path there, never against the login checkout.
    path_base = Path(str(site.get("src_dir") or REPO_ROOT))
    vocab_path = _resolve(rl6.get("vocab_path") or run_profile.RL6_DEFAULT_VOCAB,
                          path_base)
    assert vocab_path is not None
    paths: dict[str, Any] = {
        "socket": _inside_run(rl6.get("socket_path"), run, "dhr1.sock"),
        "shard_dir": _inside_run(rl6.get("shard_dir"), run, "shards"),
        "publish_dir": _inside_run(rl6.get("publish_dir"), run, "published"),
        "checkpoint_dir": _inside_run(rl6.get("checkpoint_dir"), run, "checkpoints"),
        "vocab_path": vocab_path,
        "max_connections": max(256, 2 * env_nodes * spawned_workers_per_node),
        "max_batch_rows": int(rl6.get("max_batch_rows")
                              or rl6.get("microbatch_rows", 256)),
        "max_wait_ms": float(rl6.get("max_wait_ms", 2.0)),
        "episode_chunk_steps": int(rl6.get("episode_chunk_steps", 64)),
        "poll_interval_s": float(rl6.get("poll_seconds", 2.0)),
        "dataset_rows": int(rl6.get("batch_rows", 16384)),
        "microbatch_rows": int(rl6.get("microbatch_rows", 256)),
        "target_kl": float(rl6.get("target_kl", 0.03)),
        "steps": 0,
        "wall_seconds": 0,
        "checkpoint": None,
        "transport": transport,
        "inference_workers": inference_workers,
    }
    if transport == "tcp":
        inference_endpoint = _tcp_uri(tcp_bind, tcp_port)
        env_endpoint = _tcp_uri(tcp_host, tcp_port)
    else:
        inference_endpoint = str(paths["socket"])
        env_endpoint = str(paths["socket"])
    artifacts = inference_worker_artifacts(
        run, inference_workers, episode_log=rl6.get("episode_log"))
    for worker, artifact in enumerate(artifacts):
        artifact["endpoint"] = inference_worker_endpoint(
            inference_endpoint, worker, transport=transport)
        artifact["dial"] = inference_worker_endpoint(
            env_endpoint, worker, transport=transport)
    paths["endpoint"] = inference_endpoint
    paths["dial_endpoint"] = env_endpoint
    paths["shm_name"] = r20_shm
    paths["listening_file"] = artifacts[0]["listening_file"]
    paths["inference_workers"] = inference_workers
    paths["artifacts"] = artifacts
    if inference_workers > 1:
        names = [str(item["listening_file"]) for item in artifacts]
        if any(any(character.isspace() for character in name) for name in names):
            raise Rl6PlanError(
                "inference_workers>1 needs whitespace-free run paths for the "
                "job-env worker lists")
    if resume_checkpoint:
        paths["checkpoint"] = _resolve(resume_checkpoint, run)
    if smoke:
        wall = int(knobs.get("smoke_wall_seconds", 300))
    elif long_run:
        wall = int(knobs.get("long_wall_seconds", 20 * 3600))
    else:
        wall = int(knobs.get("wall_seconds", 3000))
    if chain is not None and chain.get("deadline_at") is not None:
        wall = max(0, min(wall, int(chain["deadline_at"] - time.time())))
    # A compiled start pays for Inductor warm-up, the post-window benchmark,
    # and the Slurm TERM grace period. An explicit cap can reduce this reserve
    # to fit a site allocation budget without changing the learner clock.
    gpu_minutes = (wall + (18 * 60 if rl6.get("compile_inference") else 240)) // 60 + 1
    gpu_minutes = min(gpu_minutes, rl6.get("gpu_allocation_cap_minutes", gpu_minutes))
    paths["wall_seconds"] = wall
    paths["steps"] = _steps(rl6, wall)
    teacher_json = _teacher_path(rl6, path_base)
    if mode == "distill" and teacher_json is None:
        raise Rl6PlanError(
            f"rl6.entry={entry} fails closed without rl6.teacher_dir "
            "(the 5M-row policy-distillation warm start has no implicit teacher)")
    python = str(site.get("python") or sys.executable)
    torchrun_path = Path(python).with_name("torchrun")
    torchrun = str(torchrun_path) if torchrun_path.exists() else "torchrun"
    dotnet = Path(str(site.get("node_release", ""))) / str(site.get("dotnet_dir", "")) \
        / "dotnet"
    if not str(site.get("node_release") or "").strip():
        dotnet = Path("dotnet")
    dll = Path(str(site.get("env_candidate", ""))) / CANDIDATE_DLL
    shared_contract = {
        "layout": RL6_LAYOUT, "entry": entry, "runner_mode": mode,
        "model_arch": arch, "service_model": service_model(arch),
        "vocab_path": str(vocab_path), "shard_dir": str(paths["shard_dir"]),
        "publish_dir": str(paths["publish_dir"]),
        "require_commit_ack": True, "use_bf16": True,
        "strict_fp32_score_head": bool(rl6.get("strict_fp32_score_head", True)),
        "use_cuda_graph": bool(rl6.get("use_cuda_graph", True)),
        "compile_inference": bool(rl6.get("compile_inference", False)),
        "compile_mode": inference_compile_mode,
        "learner_compile_mode": learner_compile_mode,
        "learner_cpu_producer": bool(rl6.get("learner_cpu_producer", False)),
        "compact_graphs": bool(rl6.get("compact_graphs", False)),
        "split_scenes": bool(rl6.get("split_scenes", False)),
        "narrow_split_staging": bool(rl6.get("narrow_split_staging", False)),
        "async_staging": bool(rl6.get("async_staging", False)),
        "async_fetch": bool(rl6.get("async_fetch", False)),
        "share_graph_pool": bool(rl6.get("share_graph_pool", True)),
        "graph_preset": str(rl6.get("graph_preset") or "auto"),
        "inference_workers": inference_workers,
        "r20_native": bool(r20_native),
        "action_bucket_8": bool(rl6.get("action_bucket_8", False)),
        "shm_name": r20_shm,
        "mps": not r20_native,
        "shadow_parity": shadow, "transport": transport,
    }
    inference_commands = [
        _inference_command(python=python, rl6=rl6, arch=arch, paths=paths,
                           run=run, worker=worker, workers=inference_workers)
        for worker in range(inference_workers)]
    inference_command = inference_commands[0]
    learner_command = _learner_command(
        torchrun=torchrun, rl6=rl6, arch=arch, mode=mode, paths=paths,
        teacher_json=teacher_json, run=run)
    worker_commands = []
    for worker in range(spawned_workers_per_node):
        cpu = worker % max(1, cores_per_node)
        numa = min(numa_nodes - 1, (cpu * numa_nodes) // max(1, cores_per_node))
        worker_commands.append(_worker_command(
            dotnet=dotnet, dll=dll, cpu=cpu, numapin=numa_pinning, numa=numa))
    env: dict[str, str] = {
        "STS2_HEADLESS_DIRECT": "1",
        "STS2_HEADLESS_SHADOW": "1" if shadow else "0",
        # A direct worker loop is continuous: 0 means no per-episode exit, so a
        # 10-minute concurrent window keeps every slot alive (env.sh restarts an
        # unexpected exit and updates the PID list read by rl6-env-sampler).
        "STS2_HEADLESS_DIRECT_SOCKET": env_endpoint,
        "STS2_HEADLESS_DIRECT_VOCAB": str(vocab_path),
        "STS2_HEADLESS_DIRECT_CHARACTER": str(rl6.get("character") or "Defect"),
        "STS2_HEADLESS_DIRECT_MAX_EPISODES": str(RL6_DIRECT_MAX_EPISODES),
        "STS2_HEADLESS_DIRECT_MAX_STEPS_PER_EPISODE": str(
            int(rl6.get("max_steps_per_episode",
                        RL6_DIRECT_MAX_STEPS_PER_EPISODE))),
        "STS2_HEADLESS_DIRECT_SAVE_STARTS_SHARE": _number(
            float(rl6.get("save_starts_share", 0.0) or 0.0)),
        "STS2_HEADLESS_DIRECT_DIED_LATER_WEIGHT": _number(
            float(rl6.get("died_later_weight", 0.5))),
        "STS2_HEADLESS_DIRECT_USES_PER_SAVE": str(
            int(rl6.get("uses_per_save", 8))),
        "STS2_HEADLESS_DIRECT_SAVE_POOL_MAX": str(
            int(rl6.get("save_pool_max", 16))),
        "STS2_HEADLESS_DIRECT_ACT_TARGET_MIN_GAMES": str(
            int(rl6.get("save_act_target_min_games", 30))),
        "FC_RL6_GREEDY_WORKER_FRACTION": _number(
            float(rl6.get("greedy_worker_fraction", 0.0) or 0.0)),
        "FC_RL6_EPISODE_LOG": (str(run / str(rl6.get("episode_log")))
                               if rl6.get("episode_log") else ""),
        "STS2_HEADLESS_DIRECT_TIMEOUT_MS": str(int(rl6.get("direct_timeout_ms", 60000))),
        "STS2_HEADLESS_FAST_CHAIN": "1",
        "STS2_HEADLESS_QUIET": "1",
        # The task's stable aliases: a launcher/probe may look for these names
        # without knowing the native implementation's historical spelling.
        "STS2_DIRECT_HOST": "1",
        "STS2_DIRECT_SOCKET": env_endpoint,
        "STS2_DIRECT_VOCAB": str(vocab_path),
        "STS2_DIRECT_MAX_EPISODES": str(RL6_DIRECT_MAX_EPISODES),
        "STS2_DIRECT_MAX_STEPS_PER_EPISODE": str(
            int(rl6.get("max_steps_per_episode",
                        RL6_DIRECT_MAX_STEPS_PER_EPISODE))),
        "RL6_WORKERS_PER_NODE": str(spawned_workers_per_node),
        "RL6_WORKERS_PER_CORE": str(workers_per_core),
        "RL6_WORKER_RESTART_MAX": str(RL6_WORKER_RESTART_MAX),
    }
    if rl6.get("direct_baseline"):
        env["STS2_HEADLESS_DIRECT_BASELINE"] = str(rl6["direct_baseline"])
    if transport == "tcp":
        env["STS2_HEADLESS_DIRECT_NO_CONTROL"] = "1"
        readiness = {"kind": "tcp", "endpoint": inference_endpoint,
                     "host": tcp_bind, "port": tcp_port,
                     "dial": env_endpoint,
                     "timeout_s": effective_ready_timeout_s(rl6),
                     "ready_file": str(run / "rl6-inference-ready"),
                     "listening_file": str(paths["listening_file"])}
    else:
        readiness = {"kind": "unix_socket", "path": str(paths["socket"]),
                     "endpoint": inference_endpoint,
                     "control": f"{paths['socket']}.control",
                     "timeout_s": effective_ready_timeout_s(rl6),
                     "ready_file": str(run / "rl6-inference-ready"),
                     "listening_file": str(paths["listening_file"])}
    if inference_workers > 1:
        readiness["workers"] = [
            {key: (str(value) if isinstance(value, Path) else value)
             for key, value in artifact.items()
             if key in ("worker", "endpoint", "dial", "listening_file",
                        "report", "log", "episode_log", "page_prefix")}
            for artifact in artifacts]
    roles: list[dict[str, Any]] = [
        {"role": RL6_ROLE_INFERENCE, "cards": sorted(set(worker_cards)),
         "worker_cards": worker_cards,
         "visible_cards": str(service_card), "command": inference_command,
         "commands": inference_commands,
         "artifacts": readiness.get("workers"),
         "env": {"CUDA_VISIBLE_DEVICES": str(service_card),
                 "RL6_REQUIRE_COMMIT_ACK": "1", "RL6_USE_BF16": "1",
                 "RL6_USE_CUDA_GRAPH": "1" if shared_contract["use_cuda_graph"] else "0",
                 "RL6_COMPILE_INFERENCE": "1" if shared_contract["compile_inference"] else "0",
                 **({"FC_RL6_R20_NATIVE": "1", "FC_RL6_SHM_NAME": r20_shm,
                     "FC_RL6_ACTION_BUCKET_8": (
                         "1" if bool(rl6.get("action_bucket_8", True)) else "0"),
                     "FC_RL6_MPS": "0"}
                    if r20_native else {})},
         "readiness": readiness,
         "cli": dict(INFERENCE_FLAGS),
         "capabilities": {
             "require_commit_ack": "runtime default True in Rl6InferenceRuntime; the "
                                   "canonical --require-commit-ack spelling is not in "
                                   "this parser, so the launcher asserts the default "
                                   "and exports RL6_REQUIRE_COMMIT_ACK=1",
             "use_bf16": "the canonical --use-bf16 mode is the runtime default; the "
                         "DHR1 parser has no BF16-off flag",
             "use_cuda_graph": "the canonical --use-cuda-graph mode is the default; "
                               "--no-cuda-graph disables it"},
         "contract": dict(shared_contract)},
        {"role": RL6_ROLE_LEARNER, "cards": train_cards,
         "visible_cards": ",".join(map(str, train_cards)),
         "command": learner_command,
         "env": {"CUDA_VISIBLE_DEVICES": ",".join(map(str, train_cards)),
                 "OMP_NUM_THREADS": "1", "LOCAL_RANK": "0",
                 **({"FC_RL6_R20_NATIVE": "1", "FC_RL6_SHM_NAME": r20_shm,
                     "FC_RL6_ACTION_BUCKET_8": (
                         "1" if bool(rl6.get("action_bucket_8", True)) else "0"),
                     "FC_RL6_MPS": "0"}
                    if r20_native else {})},
         "cli": dict(LEARNER_FLAGS),
         "capabilities": {
             "teacher_dir": "the canonical --teacher-dir is resolved to the runner's "
                            "--teacher-json records file"},
         "contract": dict(shared_contract)},
        {"role": RL6_ROLE_ENV, "nodes": env_nodes,
         "cores_per_node": cores_per_node,
         "workers_per_core": workers_per_core,
         "workers_per_node": spawned_workers_per_node,
         "pinning": {"numa_pinning": numa_pinning, "numa_nodes": numa_nodes,
                     "cpus_per_worker": 1},
         "command": list(worker_commands[0]),
         "worker_commands": worker_commands,
         "launcher_template": [python, "-u", str(run / "harness" / "roles.py"),
                               RL6_ROLE_ENV, str(run), "<node-index>", "<worker>"],
         "env": env,
         "contract": dict(shared_contract)},
    ]
    plan: dict[str, Any] = {
        "schema": RL6_PLAN_SCHEMA, "runtag": tag, "t": time.time(),
        "run": str(run), "dry_run": bool(dry_run), "layout": RL6_LAYOUT,
        "cards": RL6_CARDS, "card_type": card_type,
        "name": f"{RL6_CARDS}卡 · 1推理+2训练 · {card_type}",
        "placement": {"cards": RL6_CARDS, "service_card": service_card,
                      "train_cards": train_cards, "ranks": ranks,
                      "learner_visible": list(placement.learner_visible),
                      "learner_device": placement.learner_device},
        "contract": dict(shared_contract), "roles": roles,
        "transport": transport,
        "tcp": ({"bind": tcp_bind, "host": tcp_host, "port": tcp_port,
                 "endpoint": inference_endpoint, "dial": env_endpoint}
                if transport == "tcp" else None),
        "teacher": ({"dir": str(rl6.get("teacher_dir") or ""),
                     "json": str(teacher_json)} if teacher_json is not None else None),
        "inference_workers": inference_workers,
        "inference": {"workers": inference_workers,
                      "artifacts": [
                          {key: (str(value) if isinstance(value, Path) else value)
                           for key, value in artifact.items()}
                          for artifact in artifacts],
                      "compile_inference": bool(
                          rl6.get("compile_inference", False)),
                      # Optional R19/R20 knobs, forwarded as data only.
                      "r19": r19_config,
                      "r20": r20_config,
                      "mps": not r20_native},
        "r19": r19_config,
        "r20_native": bool(r20_native),
        "r20": {**r20_config, "native": bool(r20_native),
                "shm_name": r20_shm, "mps": not r20_native,
                "action_bucket_8": bool(rl6.get("action_bucket_8", True)),
                "graph_preset": str(rl6.get("graph_preset") or "auto"),
                "shapes": ([[31, 8], [48, 8], [96, 8]]
                           if bool(rl6.get("action_bucket_8", True))
                           else [[31, 16], [48, 16], [96, 16]])},
        "shm_name": r20_shm,
        "mps": not r20_native,
        "mps_enabled": not r20_native,
        "env_nodes": env_nodes, "env_cores_per_node": cores_per_node,
        "env_workers_per_core": workers_per_core,
        "env_workers_per_node": spawned_workers_per_node,
        "env_workers": env_nodes * spawned_workers_per_node,
        "env_cores": env_nodes * cores_per_node,
        "wall_seconds": wall,
        # The readout/run-record helpers read the same layout facts as an RL5
        # plan; RL6 has no RL5 target table, so it carries the card count only.
        "target": layouts.target(RL6_CARDS, knobs.get("targets_rows_h") or {},
                                 knobs.get("ready_rows_h") or {}),
        "producer_identity": knobs.get("producer_identity", "checkout"),
        "checkpoints_void": knobs.get("producer_identity") == "placeholder",
        "why": [("RL6 1i+2t plan: DHR1 inference card 0, torchrun cards 1-2, "
                 "pinned direct-host env workers")],
        "gpu_nodes_free_now": [],
        "requested": {"cards": RL6_CARDS, "card_type": card_type,
                      "layout": RL6_LAYOUT, "env_cores": env_cores,
                      "fallback": False},
        "smoke": bool(smoke), "long_run": bool(long_run),
        "env_nodes_max": env_nodes, "env_cores_max": env_nodes * cores_per_node,
        "gpu_partition": gpu["partition"], "gpu_gres": gpu["gres"],
        "gpu_constraint": gpu.get("constraint", ""),
        "gpu_nodelist": gpu.get("nodelist"),
        "gpu_cores": cpu_plan["gpu_cores"],
        "gpu_node_cores": gpu.get("node_cores"),
        "cpu": cpu_plan,
        "job_mem_g": knobs.get("job_mem_g", {}).get(str(RL6_CARDS), 240),
        "env_partition": site.get("env_partition", ""),
        "env_machine_types": list(knobs.get("env_machine_types") or []),
        "env_node_mem_g": knobs.get("env_node_mem_g", 96),
        "gpu_minutes": gpu_minutes,
        "env_minutes": (int(knobs.get("env_wait_seconds", 1800)) + wall + 600) // 60,
        "gpu_pending_max_seconds": knobs.get("gpu_pending_max_seconds", 14400),
        "env_wait_seconds": int(knobs.get("env_wait_seconds", 1800)),
        "prep_hosts": 0, "prep_wait_seconds": 0, "prep_pending_max_seconds": 0,
        "prep_lead_seconds": 0,
        "seed_start": (chain or {}).get("seed_start", 0),
        # One stream per direct-host worker; supervise advances the start at a resume.
        "seed_stride": env_nodes * spawned_workers_per_node,
        "chain": chain,
        "resume_checkpoint": (str(paths["checkpoint"])
                              if paths.get("checkpoint") else None),
        "knobs": knobs, "site": dict(site),
    }
    recipe_keys = ("cooling", "entropy_normalization", "entropy_coef",
                   "noncombat_log_barrier", "clip", "clip_high", "weight_decay",
                   "advantage_norm",
                   "combat_end_kappa", "gae_lambda", "ema_kl", "init_from_ema",
                   "reset_optimizer", "learning_rate",
                   "head_lr", "head_lr_decoupled", "target_kl", "outcome_classes",
                   "ascensions", "soft_td", "discrete_lambda_targets",
                   "replay_problem_weight", "problem_replay_weight",
                   "gradient_accumulation",
                   "packed_microbatches", "strict_fp32_score_head")
    plan["recipe"] = {key: rl6[key] for key in recipe_keys if key in rl6}
    plan["recipe"].setdefault("target_kl", 0.03)
    plan["profile_path"] = str(
        _resolve(rl6.get("profile_path"), path_base)
        or (path_base / "tools" / "friday" / "fastchain" / "rl6-100m.toml"))
    def _path_value(name: str, value: Any) -> Any:
        if name == "inference_workers":
            return int(value)
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        return str(value) if value is not None else None

    plan["paths"] = {name: _path_value(name, value) for name, value in {
        "socket": paths["socket"], "endpoint": paths["endpoint"],
        "dial_endpoint": paths["dial_endpoint"],
        "listening_file": paths["listening_file"],
        "shard_dir": paths["shard_dir"],
        "publish_dir": paths["publish_dir"], "checkpoint_dir": paths["checkpoint_dir"],
        "checkpoint": paths["checkpoint"], "vocab_path": paths["vocab_path"],
        "shm_name": r20_shm,
        "learner_summary": run / "learner-summary.json",
        "learner_report": run / "learner-report.json",
        "inference_report": run / "rl6-inference-report.json",
        "inference_reports": [str(item["report"]) for item in artifacts],
        "inference_workers": inference_workers,
        "ready_file": run / "rl6-inference-ready",
        "gpu_csv": run / "gpu.csv",
        "resource_samples": run / "rl6-resource-samples.jsonl",
        "cpu_witness": run / "rl6-cpu-witness.json",
        "benchmark_dir": run / "rl6-benchmark"}.items()}
    plan["rl6"] = {**rl6, "transport": transport, "tcp_bind": tcp_bind,
                   "tcp_host": tcp_host, "tcp_port": tcp_port}
    plan["roles_by_name"] = {item["role"]: item for item in roles}
    plan["commands"] = commands(plan)
    plan["checks"] = checks(plan, dry_run=dry_run)
    return plan


def build_from_values(knobs: dict[str, Any], site: dict[str, Any], runtag: str, *,
                      card_type: str | None, cards: int, layout_spec: str | None,
                      env_cores: int | None, smoke: bool, long_run: bool,
                      chain: dict[str, Any] | None = None,
                      resume_checkpoint: str | None = None,
                      dry_run: bool = True) -> dict[str, Any]:
    """`launch.build_plan` hook: the run directory is the standard `run-<tag>`."""
    run = Path(site["work_root"]) / f"run-{runtag}"
    return build_rl6_launch_plan(
        knobs, site, run, runtag=runtag, card_type=card_type, cards=cards,
        layout_spec=layout_spec, env_cores=env_cores, smoke=smoke,
        long_run=long_run, chain=chain, resume_checkpoint=resume_checkpoint,
        dry_run=dry_run)


def is_rl6_plan(plan: dict[str, Any]) -> bool:
    return plan.get("schema") == RL6_PLAN_SCHEMA


def _time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def commands(plan: dict[str, Any]) -> dict[str, list[str]]:
    """The two Slurm submissions: one 3-card GPU job and one env array."""
    run = plan["run"]
    export = f"--export=ALL,FC_RUN={run},FC_RL6=1"
    harness = f"{run}/harness"
    gpu = ["sbatch", "--parsable", f"--job-name=fc-gpu-{plan['runtag']}",
           f"--partition={plan['gpu_partition']}",
           *([f"--constraint={plan['gpu_constraint']}"] if plan["gpu_constraint"] else []),
           *([f"--nodelist={plan['gpu_nodelist']}"] if plan.get("gpu_nodelist") else []),
           f"--gres=gpu:{plan['gpu_gres']}:{RL6_CARDS}", "--nodes=1",
           f"--cpus-per-task={plan['gpu_cores']}", f"--mem={plan['job_mem_g']}G",
           f"--time={_time(plan['gpu_minutes'])}", "--no-requeue",
           # Slurm signals the batch shell 120 s before SIGKILL; gpu.sh turns
           # that TERM into a learner final-checkpoint grace window.
           "--signal=B:TERM@120",
           f"--output={run}/slurm-gpu-%j.out", export, f"{harness}/gpu.sh"]
    constraint = "|".join(plan["env_machine_types"]) or ""
    env_cpus = plan.get("env_cores_per_node", plan["env_workers_per_node"])
    env = ["sbatch", "--parsable", f"--job-name=fc-env-{plan['runtag']}",
           f"--partition={plan['env_partition']}",
           f"--array=0-{plan['env_nodes'] - 1}",
           *([f"--constraint={constraint}"] if constraint else []),
           "--nodes=1", f"--cpus-per-task={env_cpus}",
           f"--mem={plan['env_node_mem_g']}G",
           f"--time={_time(plan['env_minutes'])}", "--no-requeue",
           # R19: spread array tasks over hosts instead of packing them, so a
           # large pool does not open every DHR1 connection from one node.
           *(["--spread-job"]
             if bool((plan.get("r19") or {}).get("env_spread_job")) else []),
           "--signal=B:USR1@120", f"--output={run}/slurm-env-%A_%a.out",
           f"{export},FC_NODEIDX_BASE=0", f"{harness}/env.sh"]
    return {"gpu": gpu, "env": env}


def job_env(plan: dict[str, Any]) -> str:
    """`job-env.sh` for the RL6 jobs. Paths and knobs only; no secret values."""
    knobs, site, run = plan["knobs"], plan["site"], plan["run"]
    rl6 = plan["rl6"]
    lines = [("# written by launch.py (RL6); jobs source this file. "
              "No secret values here.")]
    lines += run_profile.env_lines({name: value for name, value in knobs.items()
                                    if name != "rl6"})
    for key, value in sorted(site.items()):
        if key == "gpu_types":
            continue
        text = json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) \
            else str(value)
        lines.append(f"export FC_SITE_{key.upper()}={shlex.quote(text)}")
    roles = {role["role"]: role for role in plan["roles"]}
    inference = roles[RL6_ROLE_INFERENCE]
    env_role = roles[RL6_ROLE_ENV]
    ready = inference["readiness"]["ready_file"]
    inference_workers = int(plan.get("inference_workers", 1))
    inference_artifacts = (plan.get("inference") or {}).get("artifacts") or [
        {"endpoint": inference["readiness"].get("endpoint", ""),
         "dial": inference["readiness"].get("dial", ""),
         "listening_file": inference["readiness"]["listening_file"],
         "report": str(run / "rl6-inference-report.json"),
         "log": str(run / "rl6-inference.log"),
         "episode_log": None, "page_prefix": "rl6"}]
    derived = {
        "FC_HARNESS": f"{run}/harness", "FC_RUNTAG": plan["runtag"],
        **({"FC_RL6_HARDWARE": rl6["hardware"]} if rl6.get("hardware") else {}),
        "FC_CARDS": RL6_CARDS, "FC_SERVICE_CARD": plan["placement"]["service_card"],
        "FC_LEARNER_VISIBLE": ",".join(map(str, plan["placement"]["train_cards"])),
        "FC_RL6_WORKER_CARDS": ",".join(map(str, inference["worker_cards"])),
        "FC_LEARNER_DEVICE": plan["placement"]["learner_device"],
        "FC_RANKS": plan["cpu"]["ranks"],
        "FC_LEARNER_CORES": int(plan["cpu"]["learner_cores"]),
        "FC_RL6_SERVICE_CORES": int(plan["cpu"]["service_cores"]),
        "FC_RL6_RANK_CORES": int(plan["cpu"]["rank_cores"]),
        "FC_RL6_LEARNER_CORES": int(plan["cpu"]["learner_cores"]),
        "FC_RL6_CPU_PLAN": json.dumps(plan["cpu"], sort_keys=True,
                                      separators=(",", ":")),
        "FC_RL6_RESOURCE_SAMPLING": int(bool(rl6.get("resource_sampling", True))),
        "FC_RL6_GPU_SAMPLE_SECONDS": float(
            rl6.get("gpu_sample_seconds", RL6_GPU_SAMPLE_DEFAULT_INTERVAL_S)),
        "FC_RL6_CPU_WITNESS_DELAY_SECONDS": float(
            rl6.get("cpu_witness_delay_seconds", 1.0)),
        "FC_RL6_CPU_WITNESS_SECONDS": float(
            rl6.get("cpu_witness_seconds", RL6_CPU_WITNESS_DEFAULT_SECONDS)),
        "FC_RL6_RESOURCE_SAMPLES": str(
            (plan.get("paths") or {}).get("resource_samples") or ""),
        "FC_RL6_CPU_WITNESS": str(
            (plan.get("paths") or {}).get("cpu_witness") or ""),
        "FC_RL6_LEARNER_ALLOC_CONF": str(rl6.get("learner_alloc_conf") or ""),
        "FC_SHARED_CARD": 0, "FC_WALL": plan["wall_seconds"],
        "FC_SMOKE": 0, "FC_MIN_JOIN_S": 60,
        "FC_WAIT_N": max(1, plan["env_wait_seconds"] // 5),
        "FC_PREP_HOSTS": 0, "FC_PREP_GROUPS_JSON": "[]",
        "FC_MEM_GUARD_BYTES": int(plan["job_mem_g"] * (1024 ** 3)),
        "FC_MEM_HARD_BYTES": int(plan["job_mem_g"] * (1024 ** 3)),
        "FC_GENERATION": f"g-fc-{plan['runtag']}", "FC_NAME": plan["name"],
        "FC_ENV_NODES": plan["env_nodes"],
        "FC_RESUME_CHECKPOINT": plan.get("resume_checkpoint") or "",
        "FC_RESUME_SOURCE": "", "FC_SEED_START": plan["seed_start"],
        "FC_EVAL_SEEDS_FILE": "",
        "FC_DRIVER_STEADY_SECONDS": knobs.get("driver_steady_seconds", 0),
        "FC_RL6": 1, "FC_RL6_CONFIG": json.dumps(rl6, sort_keys=True, separators=(",", ":")),
        "FC_RL6_RUN": run, "FC_RL6_ENTRY": plan["contract"]["entry"],
        "FC_RL6_MODE": plan["contract"]["runner_mode"],
        "FC_RL6_MODEL_ARCH": plan["contract"]["model_arch"],
        "FC_RL6_SERVICE_MODEL": plan["contract"]["service_model"],
        "FC_RL6_VOCAB_PATH": plan["contract"]["vocab_path"],
        "FC_RL6_CHARACTER": str(rl6.get("character") or "Defect"),
        "FC_RL6_ASCENSIONS": str(rl6.get("ascensions") or "A0-A10"),
        "FC_RL6_SHARD_DIR": plan["contract"]["shard_dir"],
        "FC_RL6_LOCAL_SHARDS": int(bool(rl6.get("local_shards", False))),
        "FC_RL6_CLEANUP_CONSUMED_SHARDS": int(bool(rl6.get("cleanup_consumed_shards", False))),
        "FC_RL6_LOCAL_PUBLISH": int(bool(rl6.get("local_publish", False))),
        "FC_RL6_EPISODE_CHUNK_STEPS": int(rl6.get("episode_chunk_steps", 64)),
        "FC_RL6_MILESTONE_DIR": str(rl6.get("milestone_dir") or ""),
        "FC_RL6_EMA_WARMUP": int(bool(rl6.get("ema_warmup", False))),
        "FC_RL6_WARMUP_HEAD": int(bool(rl6.get("warmup_head", False))),
        "FC_RL6_PUBLISH_DIR": plan["contract"]["publish_dir"],
        "FC_RL6_SOCKET": inference["readiness"].get(
            "endpoint", inference["readiness"].get("path", "")),
        "FC_RL6_DIAL_SOCKET": inference["readiness"].get(
            "dial", inference["readiness"].get("path", "")),
        "FC_RL6_SOCKET_CONTROL": inference["readiness"].get("control", ""),
        "FC_RL6_LISTENING_FILE": inference["readiness"]["listening_file"],
        "FC_RL6_READY_FILE": ready,
        "FC_RL6_INFERENCE_WORKERS": inference_workers,
        "FC_RL6_COMPILE_INFERENCE": int(bool(
            rl6.get("compile_inference", False))),
        "FC_RL6_INFERENCE_ENDPOINTS": " ".join(
            str(item["endpoint"]) for item in inference_artifacts),
        "FC_RL6_INFERENCE_DIAL_ENDPOINTS": " ".join(
            str(item["dial"]) for item in inference_artifacts),
        "FC_RL6_LISTENING_FILES": " ".join(
            str(item["listening_file"]) for item in inference_artifacts),
        "FC_RL6_INFERENCE_REPORT_FILES": " ".join(
            str(item["report"]) for item in inference_artifacts),
        "FC_RL6_INFERENCE_LOG_FILES": " ".join(
            str(item["log"]) for item in inference_artifacts),
        "FC_RL6_INFERENCE_EPISODE_FILES": " ".join(
            ("-" if item["episode_log"] is None else str(item["episode_log"]))
            for item in inference_artifacts),
        "FC_RL6_INFERENCE_PAGE_PREFIXES": " ".join(
            str(item["page_prefix"]) for item in inference_artifacts),
        "FC_RL6_TRANSPORT": plan["transport"],
        "FC_RL6_TCP_BIND": (plan["tcp"] or {}).get("bind", ""),
        "FC_RL6_TCP_HOST": (plan["tcp"] or {}).get("host", ""),
        "FC_RL6_TCP_PORT": (plan["tcp"] or {}).get("port", 0),
        "FC_RL6_TCP_ENDPOINT": (plan["tcp"] or {}).get("endpoint", ""),
        "FC_RL6_DIRECT_MAX_EPISODES": RL6_DIRECT_MAX_EPISODES,
        "FC_RL6_MAX_STEPS_PER_EPISODE": int(
            rl6.get("max_steps_per_episode", RL6_DIRECT_MAX_STEPS_PER_EPISODE)),
        "FC_RL6_SAVE_STARTS_SHARE": float(rl6.get("save_starts_share", 0.0)),
        "FC_RL6_GREEDY_WORKER_FRACTION": float(rl6.get("greedy_worker_fraction", 0.0)),
        "FC_RL6_WORKER_RESTART_MAX": RL6_WORKER_RESTART_MAX,
        "FC_RL6_WORKER_RESTART_BACKOFF_S": RL6_WORKER_RESTART_BACKOFF_S,
        "FC_RL6_ENV_WORKERS_PER_NODE": plan["env_workers_per_node"],
        "FC_RL6_ENV_CORES_PER_NODE": plan.get("env_cores_per_node", plan["env_workers_per_node"]),
        "FC_RL6_ENV_WORKERS_PER_CORE": plan.get("env_workers_per_core", 1),
        "FC_RL6_MAX_CONNECTIONS": max(256, 2 * plan.get("env_workers", plan["env_cores"])),
        "FC_RL6_ENV_NODES": plan["env_nodes"],
        # The measured NIC interface: an operator-configured site value wins,
        # otherwise the sampler auto-detects the default-route interface.
        "FC_RL6_NIC_INTERFACE": str(site.get("nic_interface")
                                    or rl6.get("nic_interface") or ""),
        # Exported Nsight Compute DRAM counters for the HBM gate; missing means
        # the benchmark reports HBM_COUNTERS_REQUIRED instead of admitting.
        "FC_RL6_NCU_DRAM_JSON": str(site.get("ncu_dram_json")
                                     or rl6.get("ncu_dram_json") or ""),
        "FC_RL6_REQUIRE_COMMIT_ACK": 1,
        "FC_RL6_USE_BF16": 1,
        "FC_RL6_STRICT_FP32_HEAD": int(plan["contract"]["strict_fp32_score_head"]),
        "FC_RL6_USE_CUDA_GRAPH": int(plan["contract"]["use_cuda_graph"]),
        "FC_RL6_SIDECAR_FORMAT": str(rl6.get("sidecar_format") or "json"),
        "FC_RL6_TIGHT_BUCKETS": int(bool(rl6.get("tight_buckets", False))),
        "FC_RL6_WARMUP_STEPS": int(rl6.get("warmup_steps", 0)),
        "FC_RL6_DIRECT_TIMEOUT_MS": int(rl6.get("direct_timeout_ms", 60000)),
        "FC_RL6_SHADOW_PARITY": int(plan["contract"]["shadow_parity"]),
        "FC_RL6_MAX_BATCH_ROWS": int(rl6.get("max_batch_rows")
                                     or rl6.get("microbatch_rows", 256)),
        "FC_RL6_MAX_WAIT_MS": float(rl6.get("max_wait_ms", 2.0)),
        "FC_RL6_POLL_INTERVAL_S": float(rl6.get("poll_seconds", 2.0)),
        "FC_RL6_READY_TIMEOUT_S": effective_ready_timeout_s(rl6),
        "FC_RL6_WALL": plan["wall_seconds"],
        "FC_RL6_DATASET_ROWS": int(rl6.get("batch_rows", 16384)),
        "FC_RL6_MICROBATCH_ROWS": int(rl6.get("microbatch_rows", 256)),
        "FC_RL6_TARGET_KL": float(rl6.get("target_kl", 0.03)),
        "FC_RL6_STEPS": _steps(rl6, plan["wall_seconds"]),
        "FC_RL6_SEED": int(rl6.get("seed", 1)),
        "FC_RL6_PUBLISH_EVERY": int(rl6.get("publish_every", 1)),
        "FC_RL6_MILESTONE_EVERY": int(rl6.get("milestone_every", 0)),
        "FC_RL6_KEEP_RECENT": int(rl6.get("keep_recent", 5)),
        "FC_RL6_TEACHER_JSON": (plan.get("teacher") or {}).get("json", ""),
        "FC_RL6_DISTILL_ROWS": int(rl6.get("distill_rows", 5_000_000)),
        "FC_RL6_DISTILL_TEMPERATURE": float(rl6.get("distill_temperature", 3.0)),
        "FC_RL6_DISTILL_DECAY_STEPS": int(rl6.get("distill_decay_steps", 1000)),
        "FC_RL6_NUMA_PINNING": int(env_role["pinning"]["numa_pinning"]),
        "FC_RL6_NUMA_NODES": int(env_role["pinning"]["numa_nodes"]),
        "FC_RL6_BENCHMARK": int(rl6.get("benchmark_after_window", True)),
        "FC_RL6_BENCHMARK_DEVICE": str(rl6.get("benchmark_device", "cuda")),
        "FC_RL6_BENCHMARK_ROWS": int(rl6.get("benchmark_rows", 32)),
        "FC_RL6_CHECKPOINT": (plan.get("paths") or {}).get("checkpoint") or "",
        "FC_RL6_PROFILE": plan.get("profile_path") or str(
            Path(str(site.get("src_dir") or REPO_ROOT)) / "tools" / "friday"
            / "fastchain" / "rl6-100m.toml"),
    }
    r20_keys_present = bool(rl6.get("r20_native", False)) or any(
        key in rl6 for key in (
            "action_bucket_8", "io_shards", "decode_workers",
            "hot_target_rows", "hot_max_wait_ms", "cold_max_wait_ms",
            "shm_arena_gib", "chunk_ring_capacity", "audit_sample_modulus"))
    if r20_keys_present:
        derived.update({
            "FC_RL6_R20_NATIVE": int(bool(rl6.get("r20_native", False))),
            "FC_RL6_ACTION_BUCKET_8": int(bool(rl6.get("action_bucket_8", False))),
            "FC_RL6_MPS": int(not rl6.get("r20_native", False)),
            "FC_RL6_GRAPH_PRESET": str(rl6.get("graph_preset") or "auto"),
            "FC_RL6_IO_SHARDS": int(rl6.get("io_shards", 8)),
            "FC_RL6_DECODE_WORKERS": int(rl6.get("decode_workers", 6)),
            "FC_RL6_HOT_TARGET_ROWS": int(rl6.get("hot_target_rows", 192)),
            "FC_RL6_HOT_MAX_WAIT_MS": float(rl6.get("hot_max_wait_ms", 2.5)),
            "FC_RL6_COLD_MAX_WAIT_MS": float(rl6.get("cold_max_wait_ms", 5.0)),
            "FC_RL6_SHM_ARENA_GIB": float(rl6.get("shm_arena_gib", 6)),
            "FC_RL6_CHUNK_RING_CAPACITY": int(rl6.get("chunk_ring_capacity", 65536)),
            "FC_RL6_AUDIT_SAMPLE_MODULUS": int(rl6.get("audit_sample_modulus", 256)),
        })
    aggregation_mode, aggregation_target, aggregation_wait = (
        batch_aggregation_knobs(rl6))
    if aggregation_mode is not None:
        derived["FC_RL6_BATCH_AGGREGATION"] = aggregation_mode
    if aggregation_target is not None:
        derived["FC_RL6_AGGREGATION_TARGET_ROWS"] = aggregation_target
    if aggregation_wait is not None:
        derived["FC_RL6_AGGREGATION_MAX_WAIT_MS"] = aggregation_wait
    shm_export = str(r20_shm_name(rl6) or "")
    expand_shm = bool(shm_export) and "$" in shm_export
    if shm_export and not expand_shm:
        derived["FC_RL6_SHM_NAME"] = shm_export
    lines += [f"export {key}={shlex.quote(str(value))}"
              for key, value in derived.items()]
    if expand_shm:
        lines.append(f'export FC_RL6_SHM_NAME="{shm_export}"')
    if "nccl_ib_disable" in rl6:
        # Absent means "inherit the site/operator value"; only an explicit
        # profile choice writes it, so the default network environment is
        # unchanged (R15 exported it from the submit shell, not the launcher).
        lines.append(f"export NCCL_IB_DISABLE={int(bool(rl6['nccl_ib_disable']))}")
    return "\n".join(lines) + "\n"


def learner_parser_options() -> set[str] | None:
    """The installed learner CLI's option strings, or None if it cannot load.

    Planning must stay usable on a login node without the training extras, so a
    missing import is "unknown" (a warn-level check), not a failed plan.
    """
    try:
        from stpd.rl.rl6_runner import build_parser
        return {option for action in build_parser()._actions
                for option in action.option_strings}
    except Exception:  # noqa: BLE001 - planning is host-only and best effort
        return None


def pending_learner_flags(command: list[str]) -> list[str]:
    """Forward-declared learner flags this command asks for."""
    return [flag for flag in command
            if flag in LEARNER_FLAGS_PENDING_PARSER]


def checks(plan: dict[str, Any], *, dry_run: bool = False) -> list[dict[str, Any]]:
    """Static topology/contract checks; `dry_run` downgrades missing paths to WARN.

    A non-dry run (preflight/submit) refuses every missing executable, model,
    vocabulary or teacher: a role may not start into that failure.
    """
    out: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, *, warn: bool = False) -> None:
        out.append({"name": name, "ok": bool(ok), "detail": detail, "warn": bool(warn)})

    def path_check(name: str, path: Path | None, *, kind: str = "file") -> None:
        if path is None:
            add(name, False, "path is not set")
            return
        exists = path.is_file() if kind == "file" else path.is_dir()
        if exists:
            add(name, True, str(path))
        elif dry_run:
            add(name, True, f"{path} (dry-run: not required to exist)", warn=True)
        else:
            add(name, False, str(path))

    add("schema", plan.get("schema") == RL6_PLAN_SCHEMA,
        str(plan.get("schema")))
    add("layout", plan.get("layout") == RL6_LAYOUT and plan.get("cards") == RL6_CARDS,
        f"{plan.get('layout')} on {plan.get('cards')} cards")
    roles = {role.get("role"): role for role in plan.get("roles", [])}
    add("roles", set(roles) == set(RL6_ROLES), ", ".join(sorted(roles)))
    if set(roles) != set(RL6_ROLES):
        return out
    contract = plan["contract"]
    for role_name in RL6_ROLES:
        role = roles[role_name]
        mismatch = [key for key in ("vocab_path", "shard_dir", "publish_dir",
                                    "model_arch", "require_commit_ack")
                    if role.get("contract", {}).get(key) != contract.get(key)]
        add(f"{role_name}.contract", not mismatch,
            "matches the shared contract" if not mismatch else f"differs: {mismatch}")
    inference, learner, env_role = (roles[RL6_ROLE_INFERENCE], roles[RL6_ROLE_LEARNER],
                                    roles[RL6_ROLE_ENV])
    add("inference.card",
        inference.get("cards") == sorted(set(inference.get("worker_cards") or ()))
        and len(inference.get("worker_cards") or ()) == plan["inference_workers"]
        and plan["placement"]["service_card"] in inference.get("cards", []),
        f"cards {inference.get('cards')}")
    add("learner.cards", learner.get("cards") == plan["placement"]["train_cards"],
        f"cards {learner.get('cards')}")
    # One resource budget, checked as data before any shell runs.  On this
    # HEAD a profile with rl6.service_cores=32 reached gpu.sh as 32 service +
    # 16 learner (8/rank) while the planner had requested 48 and advertised
    # rank_cores=16; the witness is the arbiter of the final OS affinity.
    cpu = plan.get("cpu") or {}
    service_cores = int(cpu.get("service_cores", 0) or 0)
    rank_cores = int(cpu.get("rank_cores", 0) or 0)
    ranks = int(cpu.get("ranks", 0) or 0)
    learner_cores = int(cpu.get("learner_cores", 0) or 0)
    gpu_cores = int(plan.get("gpu_cores", 0) or 0)
    add("gpu.cpu-budget",
        service_cores > 0 and rank_cores > 0 and ranks == plan["placement"]["ranks"]
        and learner_cores == rank_cores * ranks
        and gpu_cores == service_cores + learner_cores,
        f"service {service_cores} + rank {rank_cores} x {ranks} ranks "
        f"= {gpu_cores} cores")
    node_cores = plan.get("gpu_node_cores")
    cpu_fits = node_cores is None or gpu_cores <= int(node_cores)
    add("gpu.cpu-fit", cpu_fits,
        (f"{gpu_cores} {'<=' if cpu_fits else '>'} {int(node_cores)} cores of one "
         f"{plan['card_type']} node" if node_cores is not None else
         "site gpu_types has no node_cores: the request cannot be checked"),
        warn=node_cores is None)
    add("learner.rank-cores",
        learner_cores > 0
        and list(cpu.get("learner_visible") or []) == list(plan["placement"]["train_cards"])
        and cpu.get("learner_device") == "cuda",
        f"{rank_cores}/rank x {ranks} = {learner_cores}; device cuda; "
        f"visible {cpu.get('learner_visible')}; final OS affinity is recorded in "
        "rl6-cpu-witness.json (a site torchrun NUMA policy may differ)")
    worker_cards = list(inference.get("worker_cards") or ())
    service = plan["placement"]["service_card"]
    service_workers = sum(1 for card in worker_cards if card == service)
    shared_workers = len(worker_cards) - service_workers
    valid_cards = all(type(card) is int and 0 <= card < plan["cards"]
                      for card in worker_cards)
    add("inference.worker-cards",
        valid_cards and len(worker_cards) == plan["inference_workers"]
        and service_workers >= 1,
        f"{service_workers} worker(s) on service card {service}; "
        f"{shared_workers} on learner cards")
    rl6_plan = plan.get("rl6") or {}
    extra = int(rl6_plan.get("inference_per_learner_card", 0) or 0)
    allocator_cap = float(rl6_plan.get("cuda_memory_fraction", 0) or 0)
    r20_flag = bool(rl6_plan.get("r20_native", False))
    mps_ok = (service_workers >= 1 and shared_workers == 0
              if r20_flag else
              service_workers >= 1 and (shared_workers == 0 or (
                  extra > 0 and bool(rl6_plan.get("compact_graphs"))
                  and 0 < allocator_cap <= 0.125)))
    add("inference.mps-scope", mps_ok,
        ("r20 native: MPS disabled; single native GPU owner on service card "
         f"{service}; shared workers={shared_workers}"
         if r20_flag else
         f"MPS on service card {service} only; shared workers={shared_workers}; "
         f"per-process CUDA cap={allocator_cap or 'unset'}"))
    add("learner.allocator", True,
        "PYTORCH_CUDA_ALLOC_CONF=" + (
            str(rl6_plan.get("learner_alloc_conf") or "")
            or "<unset: PyTorch default>"))
    add("learner.nccl", True,
        "NCCL_IB_DISABLE=" + (
            str(int(bool(rl6_plan["nccl_ib_disable"])))
            if "nccl_ib_disable" in rl6_plan else "<unset: inherit site/operator>"))
    learner_command = learner.get("command") or []
    add("learner.torchrun",
        "--nproc_per_node=2" in learner_command
        and "-m" in learner_command and "stpd.rl.rl6_runner" in learner_command,
        " ".join(learner_command[:6]))
    add("learner.mode", learner_command[learner_command.index("--mode") + 1]
        == contract["runner_mode"], contract["runner_mode"])
    requested_pending = pending_learner_flags(learner_command)
    parser_options = learner_parser_options()
    if requested_pending:
        if parser_options is None:
            add("learner.parser-flags", dry_run,
                "could not inspect installed learner CLI for "
                + ", ".join(requested_pending)
                + "; verify training CLI before submit",
                warn=True)
        else:
            unsupported = [flag for flag in requested_pending
                           if flag not in parser_options]
            # A dry run may plan a recipe whose training-side flag lands with
            # the next learner merge (visible WARN, plan still valid); a submit
            # would run a command that parser rejects, so it fails closed.
            add("learner.parser-flags", not unsupported or dry_run,
                ("installed learner CLI accepts " + ", ".join(requested_pending)
                 if not unsupported else
                 "installed learner CLI does not accept "
                 + ", ".join(unsupported)
                 + "; land the training-side flag before submit"),
                warn=bool(unsupported))
    add("learner.compile-mode",
        contract["learner_compile_mode"] in COMPILE_MODES,
        f"learner mode={contract['learner_compile_mode']} "
        f"inference mode={contract['compile_mode']}")
    add("inference.graph-sharing", True,
        f"share_graph_pool={contract['share_graph_pool']} "
        f"compact_graphs={contract['compact_graphs']} "
        f"preset={contract['graph_preset']}")
    inference_command = inference.get("command") or []
    if r20_flag:
        shm_expected = str(plan.get("shm_name")
                           or r20_shm_name(rl6_plan) or "")
        add("inference.dhr1", "stpd.rl6_native.inference_owner" in inference_command
            and "--r20-native" in inference_command
            and "--r20-shm-name" in inference_command,
            " ".join(inference_command[:5]))
        add("r20.native",
            plan.get("inference_workers") == 1
            and bool(contract.get("r20_native"))
            and contract.get("graph_preset") in ("r20_native", "r20_native_a16"),
            f"single native GPU owner; preset={contract.get('graph_preset')}")
        add("r20.mps-disabled",
            not bool(plan.get("mps", False))
            and plan.get("inference_workers") == 1,
            "MPS disabled on card 0 (one native GPU owner process)")
        r20_b8 = bool((plan.get("r20") or {}).get(
            "action_bucket_8", rl6_plan.get("action_bucket_8", True)))
        add("r20.shm-path",
            bool(shm_expected)
            and shm_expected in inference_command
            and "--shm-name" in learner_command
            and shm_expected in learner_command
            and (("--action-bucket-8" in learner_command) == r20_b8),
            f"shm_name={shm_expected} action_bucket_8={r20_b8}")
    else:
        add("inference.dhr1", "rl6-dhr1" in inference_command
            and "stpd.p1.inference_service" in inference_command,
            " ".join(inference_command[:5]))
    add("inference.vocab", "--vocabulary" in inference_command
        and contract["vocab_path"] in inference_command, contract["vocab_path"])
    add("inference.shards", "--shard-dir" in inference_command
        and contract["shard_dir"] in inference_command, contract["shard_dir"])
    add("inference.publish", "--publish-dir" in inference_command
        and contract["publish_dir"] in inference_command, contract["publish_dir"])
    add("inference.model", "--model" in inference_command
        and contract["service_model"] in inference_command, contract["service_model"])
    worker_count = plan.get("inference_workers", 1)
    worker_commands = inference.get("commands") or [inference_command]
    artifacts = (plan.get("inference") or {}).get("artifacts") or []
    add("inference.workers",
        type(worker_count) is int and 1 <= worker_count <= RL6_MAX_INFERENCE_WORKERS
        and len(worker_commands) == worker_count and len(artifacts) == worker_count,
        f"{worker_count} worker(s), {len(worker_commands)} command(s), "
        f"{len(artifacts)} artifact set(s)")
    r19_config = dict((plan.get("inference") or {}).get("r19") or {})
    add("inference.r19-config", True,
        "forwarded=" + (json.dumps(r19_config, sort_keys=True)
                        if r19_config else "<none>")
        + "; env_sbatch_spread_job="
        + str(bool(r19_config.get("env_spread_job"))))
    add("inference.worker-artifacts",
        len({str(item.get("endpoint")) for item in artifacts}) == len(artifacts)
        and len({str(item.get("listening_file")) for item in artifacts}) == len(artifacts)
        and len({str(item.get("report")) for item in artifacts}) == len(artifacts)
        and len({str(item.get("page_prefix")) for item in artifacts}) == len(artifacts),
        "unique endpoint/listening/report/page_prefix per worker")
    if worker_count > 1:
        compile_worker = all(
            ("--compile-inference" in command) == contract["compile_inference"]
            for command in worker_commands)
        add("inference.compile-flags", compile_worker,
            f"compile_inference={contract['compile_inference']} on every worker")
    add("learner.vocab", "--vocab-path" in learner_command
        and contract["vocab_path"] in learner_command, contract["vocab_path"])
    add("learner.shards", "--shard-root" in learner_command
        and contract["shard_dir"] in learner_command, contract["shard_dir"])
    add("learner.publish", "--publish-dir" in learner_command
        and contract["publish_dir"] in learner_command, contract["publish_dir"])
    add("learner.model", "--model" in learner_command
        and contract["model_arch"] in learner_command, contract["model_arch"])
    env_commands = [env_role.get("command")] + list(env_role.get("worker_commands") or [])
    direct = all(any("Sts2Headless" in str(part) for part in command)
                 for command in env_commands if command)
    add("env.direct-host", direct and bool(env_role.get("worker_commands")),
        f"{len(env_role.get('worker_commands') or [])} pinned workers/node")
    zero_node = all(Path(str(command[0])).name not in ("node", "nodejs", "node.exe")
                    for command in env_commands if command)
    add("env.zero-node", zero_node, "no Node.js executable on the hot path")
    if contract["transport"] == "tcp":
        tcp = plan.get("tcp") or {}
        add("transport.tcp", bool(tcp.get("bind") and tcp.get("port")
                                  and tcp.get("host") and tcp.get("endpoint")
                                  and tcp.get("dial")),
            json.dumps(tcp, sort_keys=True))
        add("inference.tcp-endpoint",
            inference.get("readiness", {}).get("kind") == "tcp"
            and inference.get("readiness", {}).get("endpoint") == tcp.get("endpoint"),
            str(inference.get("readiness", {}).get("endpoint")))
    else:
        add("transport.unix", plan.get("tcp") is None, "shared run-directory socket")
        socket = str(inference.get("readiness", {}).get("path", ""))
        socket_ok = bool(socket) and len(socket.encode()) <= UNIX_PATH_MAX
        add("inference.socket-length", socket_ok or dry_run,
            f"{len(socket.encode())} bytes (max {UNIX_PATH_MAX})",
            warn=dry_run and not socket_ok)
    if contract["runner_mode"] == "distill":
        teacher = plan.get("teacher") or {}
        add("distill.teacher", bool(teacher.get("json")),
            str(teacher.get("json") or "missing rl6.teacher_dir"))
        path_check("distill.teacher-file", Path(teacher["json"])
                   if teacher.get("json") else None)
    else:
        add("distill.teacher", "--teacher-json" not in learner_command,
            "ppo entry: no teacher is passed")
    add("commit-ack", contract.get("require_commit_ack") is True,
        "require_commit_ack=true")
    add("bf16", contract.get("use_bf16") is True, "BF16 trunk / strict-FP32 head")
    portable = []
    tcp = plan.get("tcp") or {}
    allowed_values = {str(tcp.get(key)) for key in
                      ("endpoint", "dial", "bind", "host") if tcp.get(key)}
    for artifact in (plan.get("inference") or {}).get("artifacts") or []:
        allowed_values.update(str(artifact.get(key)) for key in
                              ("endpoint", "dial") if artifact.get(key))
    allowed = frozenset(allowed_values)
    for role in plan["roles"]:
        portable += _portable_problems(
            _scrub_repo({key: role.get(key) for key in (
                "role", "command", "commands", "artifacts", "worker_commands",
                "env", "contract", "readiness")}),
            where=role.get("role", "role"), allowed=allowed)
    unique = sorted({item for item in portable if item})
    add("portability", not unique,
        "no host/IP/user path/secret in the generated roles" if not unique
        else "; ".join(unique[:5]))
    site = plan.get("site") or {}
    python = str(site.get("python") or "")
    path_check("executable.python", Path(python) if python else None)
    if isinstance(site.get("node_release"), str) and site.get("node_release"):
        path_check("executable.dotnet",
                   Path(site["node_release"]) / str(site.get("dotnet_dir", "")) / "dotnet")
    if isinstance(site.get("env_candidate"), str) and site.get("env_candidate"):
        path_check("candidate.dll", Path(site["env_candidate"]) / CANDIDATE_DLL)
    path_check("vocab", Path(contract["vocab_path"]))
    return out


def report(results: list[dict[str, Any]]) -> str:
    lines = [f"{'FAIL' if not r['ok'] else 'WARN' if r.get('warn') else 'PASS'} "
             f"{r['name']}: {r['detail']}" for r in results]
    failed = [r["name"] for r in results if not r["ok"]]
    lines.append("rl6 preflight: " + (f"REFUSED ({', '.join(failed)})" if failed
                                      else "ok"))
    return "\n".join(lines)


def plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
    """The compact `launch.py plan` JSON: roles, commands and check verdicts."""
    return {
        "schema": plan["schema"], "run": plan["run"], "runtag": plan["runtag"],
        "dry_run": plan["dry_run"], "name": plan["name"], "layout": plan["layout"],
        "cards": plan["cards"], "card_type": plan["card_type"],
        "placement": plan["placement"], "contract": plan["contract"],
        "gpu_cores": plan.get("gpu_cores"), "gpu_node_cores": plan.get("gpu_node_cores"),
        "job_mem_g": plan.get("job_mem_g"), "cpu": plan.get("cpu"),
        "transport": plan["transport"], "tcp": plan.get("tcp"),
        "inference_workers": plan.get("inference_workers", 1),
        "r20_native": bool(plan.get("r20_native", False)),
        "r20": plan.get("r20"),
        "shm_name": plan.get("shm_name", ""),
        "mps": bool(plan.get("mps", False)),
        "mps_enabled": bool(plan.get("mps_enabled", False)),
        "inference": plan.get("inference"),
        "teacher": plan["teacher"],
        "recipe": plan.get("recipe"), "paths": plan.get("paths"),
        "env_nodes": plan["env_nodes"],
        "env_workers_per_node": plan["env_workers_per_node"],
        "env_cores": plan["env_cores"], "wall_seconds": plan["wall_seconds"],
        "roles": [{key: role[key] for key in role if key != "env"}
                  | {"env": role["env"]} for role in plan["roles"]],
        "commands": plan["commands"],
        "checks": plan["checks"],
        "ok": all(check["ok"] for check in plan["checks"]),
        "checks_ok": all(check["ok"] for check in plan["checks"]),
        "valid": all(check["ok"] for check in plan["checks"]),
    }


# ---------------------------------------------------------------------------
# Real Linux resource counters (measured concurrent evidence)
#
# `env_core_ms` is the worker process-group CPU time divided by the real DHR1
# CommitAck `Delivered` count of the same window; the NIC numbers are the real
# `/sys/class/net/<iface>/statistics/{rx,tx}_bytes` delta.  Neither number is
# ever inferred from inference-application bytes.  The readers take an explicit
# root and the sampler takes an injectable clock/reader so a unit test can use a
# fake ``tmp_path`` tree and macOS can still import this module.

RL6_ENV_RESOURCE_SCHEMA = "spireagent/friday-fastchain-rl6-env-resources-1"
RL6_NIC_SAMPLE_SCHEMA = "spireagent/friday-fastchain-rl6-nic-samples-1"
RL6_CPU_WITNESS_SCHEMA = "spireagent/friday-fastchain-rl6-cpu-witness-1"
RL6_WINDOW_START = "rl6-window-start"
RL6_WINDOW_END = "rl6-window-end"
RL6_ENV_RESOURCE_DEFAULT_INTERVAL_S = 0.5
RL6_NIC_DEFAULT_INTERVAL_S = 1.0
RL6_GPU_SAMPLE_DEFAULT_INTERVAL_S = 2.0
RL6_CPU_WITNESS_DEFAULT_SECONDS = 2.0
# Interfaces that are never the cluster data path.  Auto-detection still prefers
# the default-route interface and, failing that, the busiest remaining one.
VIRTUAL_NET_PREFIXES = ("lo", "docker", "veth", "virbr", "br-", "cni", "flannel",
                        "kube", "tun", "tap", "wg", "tailscale", "zt")


def parse_proc_stat_cpu(text: str) -> int | None:
    """``utime+stime`` clock ticks from one ``/proc/<pid>/stat`` payload.

    Fields 14/15 follow the parenthesised ``comm``; splitting after the last
    ``)`` keeps a comm that contains spaces or parentheses from shifting them.
    """
    close = text.rfind(")")
    if close < 0:
        return None
    fields = text[close + 2:].split()
    if len(fields) < 13:
        return None
    try:
        return int(fields[11]) + int(fields[12])
    except (TypeError, ValueError):
        return None


def read_proc_cpu_ticks(pid: int | str, *,
                        proc_root: str | os.PathLike[str] = "/proc") -> int | None:
    """One process's cumulative CPU ticks, or None if it is gone/unreadable."""
    try:
        text = (Path(proc_root) / str(int(pid)) / "stat").read_text()
    except (OSError, TypeError, ValueError):
        return None
    return parse_proc_stat_cpu(text)


def proc_cpu_snapshot(pids: list[int] | tuple[int, ...], *,
                      proc_root: str | os.PathLike[str] = "/proc") -> dict[int, int]:
    """Cumulative CPU ticks for every live pid in ``pids`` (missing pids omitted)."""
    snapshot: dict[int, int] = {}
    for pid in pids:
        value = read_proc_cpu_ticks(pid, proc_root=proc_root)
        if value is not None:
            snapshot[int(pid)] = value
    return snapshot


def clock_ticks_per_second() -> int:
    try:
        return int(os.sysconf("SC_CLK_TCK")) or 100
    except (AttributeError, OSError, ValueError):
        return 100


def read_pid_file(path: str | os.PathLike[str]) -> list[int]:
    """PIDs from a whitespace/newline separated file (missing file -> [])."""
    try:
        text = Path(path).read_text()
    except OSError:
        return []
    pids: list[int] = []
    for token in text.split():
        try:
            value = int(token)
        except ValueError:
            continue
        if value > 0:
            pids.append(value)
    return sorted(set(pids))


def read_worker_pids(source: str | os.PathLike[str]) -> list[int]:
    """Active worker pids from a file or a supervisor ``*.json`` slot directory.

    Each supervisor atomically replaces ``p<slot>.json`` with
    ``{"slot", "pid", "attempt", ...}`` whenever it restarts the worker, so a
    sampler re-reading this source always follows the live process.
    """
    path = Path(source)
    if not path.is_dir():
        return read_pid_file(path)
    pids: list[int] = []
    for record_path in sorted(path.glob("*.json")):
        try:
            record = json.loads(record_path.read_text())
            pid = int(record["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if pid > 0:
            pids.append(pid)
    return sorted(set(pids))


def summarize_worker_slots(source: str | os.PathLike[str]) -> dict[str, int]:
    """Aggregate supervisor ``p<slot>.json`` counters on one env node."""
    path = Path(source)
    summary = {
        "slots_seen": 0,
        "active_slots": 0,
        "failed_slots": 0,
        "failures": 0,
        "recycles": 0,
        "sigkills": 0,
    }
    if not path.is_dir():
        return summary
    for record_path in sorted(path.glob("*.json")):
        try:
            record = json.loads(record_path.read_text())
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(record, dict):
            continue
        summary["slots_seen"] += 1
        if bool(record.get("active")):
            summary["active_slots"] += 1
        if bool(record.get("failed")):
            summary["failed_slots"] += 1
        summary["failures"] += int(record.get("failures", 0) or 0)
        summary["recycles"] += int(record.get("recycles", 0) or 0)
        summary["sigkills"] += int(record.get("sigkills", 0) or 0)
    return summary


def write_json_atomic(path: str | os.PathLike[str], value: Any) -> None:
    """Write one JSON snapshot atomically (a reader never sees a half file)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, target)


def sample_proc_group_cpu(
        pids: list[int] | tuple[int, ...], *,
        interval_s: float = RL6_ENV_RESOURCE_DEFAULT_INTERVAL_S,
        duration_s: float | None = None,
        proc_root: str | os.PathLike[str] = "/proc",
        tick_hz: int | None = None,
        stop: Any = None,
        clock: Any = time.time,
        sleep: Any = time.sleep,
        on_sample: Any = None,
        sample_path: str | os.PathLike[str] | None = None,
        pid_provider: Any = None,
        expected_pids: int | None = None,
        end_on_empty: bool | None = None) -> dict[str, Any]:
    """Sample the summed CPU ticks of ``pids`` until they exit or ``stop`` is set.

    The return value is a self-describing snapshot (schema, pids, per-sample
    cumulative ``cpu_ms`` and per-worker totals) that an env node writes to its
    run directory.  ``on_sample`` receives the growing snapshot after every
    sample so a post-window benchmark can read a complete-enough file even
    before the sampler has exited.  CPU is only ever read from ``/proc``; a pid
    that vanishes keeps its last observed value (a lower bound, never a guess).

    With ``pid_provider`` the active worker list is re-read on every sample, so
    an env node whose worker supervisor restarts a slot keeps covering the new
    pid.  Per-pid cumulative maxima are summed across restarts; ``coverage``
    reports the fraction of expected slot-samples with a live pid.  The sampler
    does not end just because a restart briefly leaves no live pid.
    """
    tick = int(tick_hz or clock_ticks_per_second())
    pids = sorted({int(pid) for pid in pids if int(pid) > 0})
    started = float(clock())
    best: dict[int, int] = {}
    workers: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    seen_any = False
    last_live = len(pids)
    all_pids = set(pids)
    if end_on_empty is None:
        end_on_empty = pid_provider is None
    expected = (int(expected_pids) if expected_pids is not None and expected_pids > 0
                else len(pids))
    # A 20 h run produces 144k samples: append them to a JSONL file rather than
    # rewriting an ever-growing list into the atomic summary every 0.5 s.
    log_handle = None
    if sample_path is not None:
        sample_file = Path(sample_path)
        sample_file.parent.mkdir(parents=True, exist_ok=True)
        log_handle = sample_file.open("w")

    def snapshot(now: float) -> dict[str, Any]:
        sample_count = len(samples)
        covered = sum(min(int(item.get("live_pids", 0)), expected)
                      for item in samples)
        ratio = (covered / (sample_count * expected)
                 if sample_count and expected else 0.0)
        return {
            "schema": RL6_ENV_RESOURCE_SCHEMA,
            "kind": "env_cpu",
            "tick_hz": tick,
            "interval_s": float(interval_s),
            "pids": sorted(all_pids),
            "started_unix": started,
            "ended_unix": now,
            "samples": samples,
            "cpu_ms": sum(best.values()) * 1000.0 / tick,
            "workers": workers,
            "samples_path": str(sample_path) if sample_path is not None else None,
            "coverage": {"samples": sample_count, "live_pids": last_live,
                         "expected_pids": expected, "ratio": ratio,
                         "complete": bool(sample_count and expected
                                          and ratio >= 0.99)},
        }

    try:
        while True:
            now = float(clock())
            active = pids
            if pid_provider is not None:
                try:
                    active = sorted({int(pid) for pid in pid_provider()
                                     if int(pid) > 0})
                except (TypeError, ValueError):
                    active = list(pids)
            all_pids.update(active)
            current = proc_cpu_snapshot(active, proc_root=proc_root)
            if current:
                seen_any = True
            for pid, ticks in current.items():
                best[pid] = max(best.get(pid, 0), ticks)
                entry = workers.setdefault(str(pid), {"pid": pid, "cpu_ms": 0.0,
                                                      "first_unix": now, "last_unix": now})
                entry["cpu_ms"] = best[pid] * 1000.0 / tick
                entry["last_unix"] = now
            for pid in all_pids:
                if pid not in current and str(pid) in workers:
                    workers[str(pid)]["exited_unix"] = now
            last_live = len(current)
            samples.append({"t": now, "cpu_ms": sum(best.values()) * 1000.0 / tick,
                            "live_pids": last_live})
            if log_handle is not None:
                # ``live_pids`` is what lets the launcher distinguish startup
                # (workers still connecting) from steady-window coverage.
                log_handle.write(json.dumps({"t": now, "cpu_ms": samples[-1]["cpu_ms"],
                                             "live_pids": last_live}) + "\n")
                log_handle.flush()
            if on_sample is not None:
                on_sample(snapshot(now))
            if stop is not None and getattr(stop, "is_set", lambda: False)():
                break
            if duration_s is not None and now - started >= float(duration_s):
                break
            # A static-pid sampler ends when "all gone" (it may also end on the
            # first sample when the pid file was already stale).  A dynamic
            # supervisor-backed sampler keeps waiting for a restart.
            if end_on_empty and seen_any and last_live == 0:
                break
            sleep(max(0.0, float(interval_s)))
    finally:
        if log_handle is not None:
            log_handle.close()
    return snapshot(float(clock()))


def read_net_counters(interface: str, *,
                      sys_root: str | os.PathLike[str] = "/sys/class/net"
                      ) -> dict[str, Any] | None:
    """Real rx/tx byte counters for one interface, or None if it is absent."""
    base = Path(sys_root) / interface / "statistics"
    try:
        rx = int((base / "rx_bytes").read_text().strip())
        tx = int((base / "tx_bytes").read_text().strip())
    except (OSError, TypeError, ValueError):
        return None
    return {"interface": interface, "rx_bytes": rx, "tx_bytes": tx}


def _default_route_interface(proc_root: str | os.PathLike[str]) -> str | None:
    """The interface carrying the IPv4 default route, if one is readable."""
    try:
        lines = (Path(proc_root) / "net" / "route").read_text().splitlines()
    except OSError:
        return None
    for line in lines[1:]:
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            flags = int(fields[3], 16)
        except ValueError:
            continue
        if fields[1] == "00000000" and flags & 0x1:
            return fields[0]
    return None


def detect_network_interface(*, sys_root: str | os.PathLike[str] = "/sys/class/net",
                             proc_root: str | os.PathLike[str] = "/proc"
                             ) -> str | None:
    """The active non-loopback cluster interface (route first, then busiest)."""
    route = _default_route_interface(proc_root)
    if route and not route.startswith(VIRTUAL_NET_PREFIXES) \
            and read_net_counters(route, sys_root=sys_root) is not None:
        return route
    root = Path(sys_root)
    try:
        names = sorted(path.name for path in root.iterdir() if path.is_dir())
    except OSError:
        return None
    candidates: list[tuple[int, int, str]] = []
    for name in names:
        if name.startswith(VIRTUAL_NET_PREFIXES):
            continue
        counters = read_net_counters(name, sys_root=sys_root)
        if counters is None:
            continue
        try:
            speed = int((root / name / "speed").read_text().strip())
        except (OSError, TypeError, ValueError):
            speed = 0
        candidates.append((speed, counters["rx_bytes"] + counters["tx_bytes"], name))
    if not candidates:
        return None
    # A node's 10/25GbE data port normally reports the highest link speed; the
    # cumulative byte count is the tie-break for equal-speed ports.
    return max(candidates)[2]


def choose_network_interface(configured: str | None = None, *,
                             sys_root: str | os.PathLike[str] = "/sys/class/net",
                             proc_root: str | os.PathLike[str] = "/proc"
                             ) -> str | None:
    """A configured, present interface, else auto-detection."""
    if configured and read_net_counters(configured, sys_root=sys_root) is not None:
        return configured
    return detect_network_interface(sys_root=sys_root, proc_root=proc_root)


def sample_nic_counters(
        output: str | os.PathLike[str], interface: str | None = None, *,
        interval_s: float = RL6_NIC_DEFAULT_INTERVAL_S,
        duration_s: float | None = None,
        sys_root: str | os.PathLike[str] = "/sys/class/net",
        proc_root: str | os.PathLike[str] = "/proc",
        stop: Any = None,
        clock: Any = time.time,
        sleep: Any = time.sleep) -> dict[str, Any]:
    """Append real ``/sys/class/net`` counter samples as JSON lines.

    One header line names the interface and its detection source, then one
    ``{"t", "rx_bytes", "tx_bytes"}`` line per sample.  The post-window
    summarizer intersects those lines with the learner window.
    """
    chosen = choose_network_interface(interface, sys_root=sys_root,
                                      proc_root=proc_root)
    source = ("configured" if interface and chosen == interface
              else "auto" if chosen else "unavailable")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = float(clock())
    samples: list[dict[str, Any]] = []
    with target.open("w") as handle:
        handle.write(json.dumps({"schema": RL6_NIC_SAMPLE_SCHEMA, "kind": "header",
                                 "interface": chosen, "detection": source,
                                 "started_unix": started}) + "\n")
        handle.flush()
        while True:
            now = float(clock())
            counters = (read_net_counters(chosen, sys_root=sys_root)
                        if chosen else None)
            if counters is not None:
                record = {"t": now, "rx_bytes": counters["rx_bytes"],
                          "tx_bytes": counters["tx_bytes"]}
                samples.append({"schema": RL6_NIC_SAMPLE_SCHEMA, **record})
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            if stop is not None and getattr(stop, "is_set", lambda: False)():
                break
            if duration_s is not None and now - started >= float(duration_s):
                break
            sleep(max(0.0, float(interval_s)))
    return {"schema": RL6_NIC_SAMPLE_SCHEMA, "kind": "summary",
            "interface": chosen, "detection": source, "samples": samples,
            "started_unix": started, "ended_unix": float(clock())}


def load_nic_samples(path: str | os.PathLike[str]) -> tuple[str | None, list[dict[str, Any]]]:
    """Header interface + numeric samples from a NIC JSONL file."""
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return None, []
    interface = None
    samples: list[dict[str, Any]] = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        if value.get("kind") == "header":
            interface = value.get("interface")
            continue
        try:
            t = float(value["t"])
            rx = int(value["rx_bytes"])
            tx = int(value["tx_bytes"])
        except (KeyError, TypeError, ValueError):
            continue
        samples.append({"t": t, "rx_bytes": rx, "tx_bytes": tx})
    samples.sort(key=lambda item: item["t"])
    return interface, samples


def classify_rl6_process(argv: list[str], env: dict[str, str]) -> dict[str, Any] | None:
    """Classify one RL6 process from its argv/env for the CPU-affinity witness.

    The R15 witness found three learner processes (torchrun launcher + two
    ranks), not two.  Keep that distinction explicit: a launcher's idle CPU
    request is an accounting fact, not a training rank.  Pure function so the
    classifier is unit-tested without /proc or a GPU.
    """
    if not argv:
        return None
    modules = [argv[index + 1] for index, part in enumerate(argv)
               if part == "-m" and index + 1 < len(argv)]
    common = {"gpu": env.get("CUDA_VISIBLE_DEVICES", ""),
              "mps": bool(env.get("CUDA_MPS_PIPE_DIRECTORY"))}
    if "stpd.p1.inference_service" in modules and "rl6-dhr1" in argv:
        prefix = argv[argv.index("--page-prefix") + 1] \
            if "--page-prefix" in argv and argv.index("--page-prefix") + 1 < len(argv) \
            else "rl6"
        return {"kind": "inference", "role": f"inference-{prefix}", **common}
    if "stpd.rl.rl6_runner" in modules:
        launcher = (Path(argv[0]).name == "torchrun"
                    or "torch.distributed.run" in modules)
        if launcher:
            return {"kind": "learner-launcher", "role": "learner-launcher", **common}
        rank = env.get("LOCAL_RANK", "")
        return {"kind": "learner-rank",
                "role": f"learner-rank-{rank}" if rank else "learner-rank",
                "local_rank": rank, **common}
    if any(Path(part).name == "roles.py" for part in argv) and "rl6-learner" in argv:
        return {"kind": "learner-wrapper", "role": "learner-wrapper", **common}
    return None


def _proc_text(path: str | os.PathLike[str]) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def _proc_argv(proc: Path) -> list[str]:
    raw = _proc_text(proc / "cmdline")
    return [part for part in raw.split("\0") if part]


def _proc_env(proc: Path) -> dict[str, str]:
    raw = _proc_text(proc / "environ")
    values: dict[str, str] = {}
    for part in raw.split("\0"):
        if "=" not in part:
            continue
        key, _, value = part.partition("=")
        values[key] = value
    return values


def _proc_threads(proc: Path) -> dict[str, tuple[int, int, int | None]]:
    """Record CPU ticks, thread start tick, and runnable wait if readable."""
    threads = {}
    try:
        tasks = list((proc / "task").iterdir())
    except OSError:
        return threads
    for task in tasks:
        stat = _proc_text(task / "stat")
        ticks = parse_proc_stat_cpu(stat)
        if ticks is None:
            continue
        try:
            start_tick = int(stat.rsplit(")", 1)[1].split()[19])
        except (IndexError, ValueError):
            continue
        try:
            wait_ns = int(_proc_text(task / "schedstat").split()[1])
        except (IndexError, ValueError):
            wait_ns = None
        threads[task.name] = (ticks, start_tick, wait_ns)
    return threads


def _proc_rss_kb(proc: Path) -> int | None:
    for line in _proc_text(proc / "status").splitlines():
        if line.startswith("VmRSS:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _parse_cpu_list(text: str) -> list[int]:
    """Expand a Linux `Cpus_allowed_list` ("0-3,8,10-11") into sorted ints."""
    cpus: list[int] = []
    for piece in text.strip().split(","):
        if not piece:
            continue
        low, sep, high = piece.partition("-")
        try:
            first = int(low)
            last = int(high) if sep else first
        except ValueError:
            continue
        cpus.extend(range(first, last + 1))
    return sorted(set(cpus))


def _proc_allowed_cpus(proc: Path) -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(os.sched_getaffinity(int(proc.name)))
        except OSError:
            pass
    for line in _proc_text(proc / "status").splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return _parse_cpu_list(line.partition(":")[2])
    return []


def sample_rl6_cpu_witness(output: str | os.PathLike[str], *,
                            seconds: float = RL6_CPU_WITNESS_DEFAULT_SECONDS,
                            job: int = 0,
                            proc_root: str | os.PathLike[str] = "/proc",
                            uid: int | None = None,
                            clock: Any = time.time,
                            sleep: Any = time.sleep) -> dict[str, Any]:
    """One short /proc sample of the RL6 GPU-job processes, atomically written.

    It records the final OS affinity (the CPU list the scheduler granted), the
    per-thread running core-equivalents, the visible CUDA card(s) and whether
    MPS is in scope.  It never reads host names, file paths or credentials and
    never fails the job: an empty target set is a recorded fact.
    """
    if not 0.1 <= float(seconds) <= 60.0:
        raise ValueError("cpu witness interval must be in [0.1, 60] seconds")
    root = Path(proc_root)
    job = int(job or 0)
    wanted_uid = os.getuid() if uid is None else int(uid)
    job_cgroup = re.compile(rf"(?:^|/)job_{job}(?:/|$)", re.MULTILINE) if job else None
    schedstats = _proc_text(root / "sys/kernel/sched_schedstats").strip()
    targets: list[dict[str, Any]] = []
    for proc in sorted(root.iterdir(), key=lambda item: int(item.name)
                       if item.name.isdecimal() else 0):
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != wanted_uid:
                continue
            if job_cgroup is not None and not job_cgroup.search(
                    _proc_text(proc / "cgroup")):
                continue
        except OSError:
            continue
        info = classify_rl6_process(_proc_argv(proc), _proc_env(proc))
        if info is None:
            continue
        targets.append({"pid": int(proc.name), **info,
                        "threads": _proc_threads(proc),
                        "rss_kb": _proc_rss_kb(proc),
                        "allowed_cpus": _proc_allowed_cpus(proc)})
    started = float(clock())
    sleep(float(seconds))
    ended = float(clock())
    elapsed = max(1e-9, ended - started)
    try:
        tick_hz = float(os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError):
        tick_hz = 100.0
    observed = []
    for item in targets:
        role = item["role"]
        after = _proc_threads(root / str(item["pid"]))
        before = item["threads"]
        deltas, waits = [], []
        for tid in set(before) & set(after):
            ticks0, start0, wait0 = before[tid]
            ticks1, start1, wait1 = after[tid]
            if start0 != start1 or ticks1 < ticks0:
                continue
            deltas.append(ticks1 - ticks0)
            if wait0 is not None and wait1 is not None and wait1 >= wait0:
                waits.append(wait1 - wait0)
        # Kernels with waiting accounting disabled can expose zero counters.
        wait_valid = bool(waits) and (schedstats == "1" or any(waits))
        observed.append({
            "pid": item["pid"], "role": role, "kind": item["kind"],
            "gpu": item["gpu"], "mps": item["mps"],
            "local_rank": item.get("local_rank"),
            "allowed_cpus": item["allowed_cpus"],
            "allowed_count": len(item["allowed_cpus"]),
            "threads": len(after),
            "rss_kb": item["rss_kb"],
            "running_core_equivalents": round(
                sum(deltas) / tick_hz / elapsed, 3),
            "peak_threads": [round(value / tick_hz / elapsed, 3) for value in
                             sorted(deltas, reverse=True)[:3]],
            "runnable_wait_core_equivalents": (
                round(sum(waits) / 1e9 / elapsed, 3) if wait_valid else None),
            "runnable_wait_threads": len(waits) if wait_valid else 0,
            "matched_running_threads": len(deltas),
        })
    result = {
        "schema": RL6_CPU_WITNESS_SCHEMA,
        "kind": "cpu_affinity",
        "kernel_schedstats": {"1": True, "0": False}.get(schedstats),
        "interval_s": round(elapsed, 3),
        "job": job,
        "started_unix": started,
        "ended_unix": ended,
        "targets": observed,
        "complete": bool(observed) and all(item["allowed_count"] > 0
                                           for item in observed),
    }
    if not observed:
        result["error"] = "no matching RL6 processes in this job allocation"
    write_json_atomic(output, result)
    return result


def summarize_nic_window(samples: list[dict[str, Any]], start: float, end: float,
                         interface: str | None = None) -> dict[str, Any] | None:
    """Real byte deltas and rates between the samples bracketing a window."""
    if len(samples) < 2 or end <= start:
        return None
    before = [item for item in samples if item["t"] <= start]
    after = [item for item in samples if item["t"] >= end]
    first = before[-1] if before else samples[0]
    last = after[0] if after else samples[-1]
    if last["t"] <= first["t"]:
        return None
    rx = last["rx_bytes"] - first["rx_bytes"]
    tx = last["tx_bytes"] - first["tx_bytes"]
    if rx < 0 or tx < 0:  # a counter reset is not a measurement
        return None
    elapsed = last["t"] - first["t"]
    rx_rate = rx / elapsed
    tx_rate = tx / elapsed
    return {
        "interface": interface,
        "source": "sysfs_net_statistics",
        "window_start_unix": first["t"],
        "window_end_unix": last["t"],
        "window_seconds": elapsed,
        "rx_bytes": float(rx),
        "tx_bytes": float(tx),
        "rx_bytes_per_s": rx_rate,
        "tx_bytes_per_s": tx_rate,
        "peak_dir_bytes_per_s": max(rx_rate, tx_rate),
        "samples": len(samples),
    }


def measurement_window(run: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The learner steady window recorded by gpu.sh (epoch-second files)."""
    root = Path(run)
    try:
        start = float((root / RL6_WINDOW_START).read_text().strip())
        end = float((root / RL6_WINDOW_END).read_text().strip())
    except (OSError, TypeError, ValueError):
        return None
    if end <= start:
        return None
    return {"start_unix": start, "end_unix": end, "seconds": end - start,
            "source": "gpu.sh learner window"}


def _first_after(samples: list[dict[str, Any]], moment: float) -> dict[str, Any] | None:
    for sample in samples:
        if sample["t"] >= moment:
            return sample
    return None


def _last_before(samples: list[dict[str, Any]], moment: float) -> dict[str, Any] | None:
    found = None
    for sample in samples:
        if sample["t"] <= moment:
            found = sample
        else:
            break
    return found


def env_cpu_ms_in_window(summary: dict[str, Any], start: float, end: float
                         ) -> dict[str, Any] | None:
    """Cumulative CPU ms measured between the samples bracketing a window."""
    samples = [item for item in summary.get("samples") or []
               if isinstance(item, dict) and isinstance(item.get("t"), (int, float))
               and isinstance(item.get("cpu_ms"), (int, float))]
    samples.sort(key=lambda item: item["t"])
    if len(samples) < 2:
        return None
    first = _last_before(samples, start) or _first_after(samples, start)
    last = _first_after(samples, end) or _last_before(samples, end)
    if first is None or last is None or last["t"] <= first["t"]:
        return None
    cpu_ms = float(last["cpu_ms"]) - float(first["cpu_ms"])
    if cpu_ms < 0:
        return None
    return {"cpu_ms": cpu_ms, "window_start_unix": first["t"],
            "window_end_unix": last["t"],
            "window_seconds": last["t"] - first["t"],
            "samples": len(samples)}


def _resource_samples(value: dict[str, Any], resource_path: Path) -> list[dict[str, Any]]:
    """Samples from the streamed JSONL, or the inline tail when no file exists.

    ``live_pids`` is optional for backward compatibility with an older sampler
    stream; when present it lets the launcher recompute coverage inside the
    learner's steady window instead of trusting a run-wide cumulative ratio
    that startup (workers still connecting) depressed.
    """
    def sample(item: Any) -> dict[str, Any] | None:
        if not isinstance(item, dict):
            return None
        try:
            result: dict[str, Any] = {"t": float(item["t"]),
                                      "cpu_ms": float(item["cpu_ms"])}
        except (KeyError, TypeError, ValueError):
            return None
        live = item.get("live_pids")
        if type(live) is int and live >= 0:
            result["live_pids"] = live
        return result

    sample_path = value.get("samples_path")
    if sample_path:
        path = Path(str(sample_path))
        if not path.is_absolute():
            path = resource_path.parent / path
        try:
            lines = path.read_text().splitlines()
        except OSError:
            lines = []
        samples: list[dict[str, Any]] = []
        for line in lines:
            try:
                item = json.loads(line)
            except (TypeError, ValueError):
                continue
            parsed = sample(item)
            if parsed is not None:
                samples.append(parsed)
        if samples:
            samples.sort(key=lambda item: item["t"])
            return samples
    samples = [parsed for item in value.get("samples") or []
               if (parsed := sample(item)) is not None]
    samples.sort(key=lambda item: item["t"])
    return samples


def coverage_ratio_in_window(samples: list[dict[str, Any]], expected_pids: int, *,
                             start: float | None = None,
                             end: float | None = None) -> tuple[float | None, int]:
    """Live-slot coverage inside ``[start, end]`` (or the whole sampler).

    Returns ``(ratio, samples_used)``.  A caller that gets ``None`` must not
    invent coverage; it may fall back to the sampler's explicit final ratio.
    """
    if expected_pids <= 0:
        return None, 0
    used = [item for item in samples
            if isinstance(item.get("live_pids"), int)
            and (start is None or item["t"] >= start)
            and (end is None or item["t"] <= end)]
    if not used:
        return None, 0
    covered = sum(min(int(item["live_pids"]), expected_pids) for item in used)
    return covered / (len(used) * expected_pids), len(used)


def aggregate_env_resources(run: str | os.PathLike[str], start: float,
                            end: float) -> dict[str, Any]:
    """Sum per-node /proc worker CPU over the steady window (latest node wins)."""
    root = Path(run)
    newest: dict[int, tuple[float, Path, dict[str, Any]]] = {}
    read_errors: dict[str, str] = {}
    for path in sorted(root.glob("env-n*/rl6-env-resources.json")):
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            read_errors[path.parent.name] = type(exc).__name__
            continue
        if not isinstance(value, dict) or value.get("schema") != RL6_ENV_RESOURCE_SCHEMA:
            read_errors[path.parent.name] = "invalid_schema"
            continue
        node = value.get("node")
        if not isinstance(node, int):
            match = re.search(r"env-n(\d+)", path.parent.name)
            node = int(match.group(1)) if match else None
        if node is None:
            continue
        stamp = float(value.get("ended_unix") or 0.0)
        if node not in newest or stamp >= newest[node][0]:
            newest[node] = (stamp, path, value)
    total_ms = 0.0
    nodes: list[dict[str, Any]] = []
    workers = 0
    coverage_ratios: list[float] = []
    startup_ratios: list[float] = []
    overall_ratios: list[float] = []
    window_samples = 0
    any_live_samples = False
    for node, (_stamp, path, value) in sorted(newest.items()):
        samples = _resource_samples(value, path)
        has_live_samples = any(isinstance(item.get("live_pids"), int)
                               for item in samples)
        any_live_samples = any_live_samples or has_live_samples
        measured = env_cpu_ms_in_window({"samples": samples}, start, end)
        pids = value.get("pids") or []
        coverage = value.get("coverage") or {}
        slots = coverage.get("expected_pids") if isinstance(coverage, dict) else None
        slots = int(slots) if isinstance(slots, int) and slots > 0 else len(pids)
        workers += slots
        summary_ratio = coverage.get("ratio") if isinstance(coverage, dict) else None
        summary_ratio = (float(summary_ratio)
                         if isinstance(summary_ratio, (int, float)) else None)
        steady, steady_samples = coverage_ratio_in_window(
            samples, slots, start=start, end=end)
        startup, _startup_samples = coverage_ratio_in_window(
            samples, slots, end=start)
        overall, _overall_samples = coverage_ratio_in_window(samples, slots)
        if has_live_samples:
            # A live-pid stream is authoritative.  A missing startup sample or
            # a window with no samples is unmeasured, not the run-wide ratio.
            coverage_source = ("live_pids_window" if steady is not None
                               else "live_pids_unmeasured")
        else:
            # Older sampler streams carry no live_pids: keep the previous
            # explicit cumulative ratio rather than fabricating coverage.
            steady = summary_ratio
            startup = summary_ratio
            overall = summary_ratio
            coverage_source = "summary_ratio"
        window_samples += steady_samples
        if steady is not None:
            coverage_ratios.append(steady)
        if startup is not None:
            startup_ratios.append(startup)
        if overall is not None:
            overall_ratios.append(overall)
        entry = {"node": node, "path": str(path), "pids": len(pids), "slots": slots,
                 "cpu_ms": (measured or {}).get("cpu_ms"),
                 "start_unix": (measured or {}).get("window_start_unix"),
                 "end_unix": (measured or {}).get("window_end_unix"),
                 "coverage_ratio": steady,
                 "coverage_ratio_steady": steady,
                 "coverage_ratio_startup": startup,
                 "coverage_ratio_overall": overall,
                 "coverage_samples": steady_samples,
                 "coverage_source": coverage_source}
        nodes.append(entry)
        if measured is not None:
            total_ms += measured["cpu_ms"]
    coverage_ratio = min(coverage_ratios) if coverage_ratios else None
    startup_ratio = min(startup_ratios) if startup_ratios else None
    overall_ratio = min(overall_ratios) if overall_ratios else None
    if any_live_samples:
        complete = (bool(nodes)
                    and all(node["cpu_ms"] is not None
                            and node["coverage_ratio"] is not None
                            and node["coverage_ratio"] >= 0.99 for node in nodes))
    else:
        complete = (bool(nodes) and all(node["cpu_ms"] is not None for node in nodes)
                    and (coverage_ratio is None or coverage_ratio >= 0.99))
    return {"cpu_ms": total_ms, "nodes": nodes, "workers": workers,
            "read_errors": read_errors,
            "source": "proc_stat_worker_cpu" if total_ms > 0 else None,
            "coverage_ratio": coverage_ratio,
            "coverage_ratio_steady": coverage_ratio,
            "coverage_ratio_startup": startup_ratio,
            "coverage_ratio_overall": overall_ratio,
            "coverage_samples": window_samples,
            "complete": complete}


# ---------------------------------------------------------------------------
# Supervise-side telemetry


def _last_rl6_step_metrics(run: Path) -> dict[str, Any] | None:
    """The last rank-0 step telemetry line, read from a bounded tail."""
    path = run / "rl6-steps-rank0.jsonl"
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - 65536))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def health(run: str | os.PathLike[str], rl6: dict[str, Any], *,
           now: float | None = None) -> dict[str, Any]:
    """Cheap health facts from the run's own files (never from a guessed node).

    Returns `ok`/`fatal`: a nonzero worker/inference exit while the GPU job is
    still expected to run is fatal; a not-yet-advanced policy version or a
    quiet shard directory is only reported (the first PPO window can be long).
    """
    run = Path(run)
    stamp = time.time() if now is None else float(now)
    socket = _as_run_path(rl6.get("socket_path"), run, "dhr1.sock")
    transport = str(rl6.get("transport", "unix"))
    tcp_bind = str(rl6.get("tcp_bind") or "").strip()
    tcp_port = int(rl6.get("tcp_port") or 0)
    endpoint = (_tcp_uri(tcp_bind, tcp_port) if transport == "tcp"
                else str(socket))
    publish = _active_run_path(run, "rl6-active-publish-dir",
                               rl6.get("publish_dir"), "published")
    shard = _active_run_path(run, "rl6-active-shard-dir",
                             rl6.get("shard_dir"), "shards")
    ready_file = run / "rl6-inference-ready"
    health_workers = rl6.get("inference_workers", 1)
    if type(health_workers) is not int or not 1 <= health_workers <= RL6_MAX_INFERENCE_WORKERS:
        health_workers = 1
    listening_files = (
        [run / "rl6-inference-listening"] if health_workers == 1 else
        [run / f"rl6-inference-listening-{worker}"
         for worker in range(health_workers)])
    listening_file = listening_files[0]
    policy_version = None
    policy_mtime = None
    latest = publish / "latest.json"
    if latest.is_file():
        try:
            record = json.loads(latest.read_text())
            value = record.get("policy_version")
            policy_version = int(value) if isinstance(value, int) else None
            policy_mtime = latest.stat().st_mtime
        except (OSError, ValueError, TypeError):
            policy_version = None
    # `local_publish=true` moves the hot weights to the GPU node's /dev/shm.
    # The login-node supervisor cannot see that path, so fall back to the
    # persistent full milestone (written every `milestone_every` steps and at
    # every clean stop) and then to the rank-0 step telemetry.  Without this
    # the hourly readout showed policy_version=None for a healthy run.
    metrics = _last_rl6_step_metrics(run)
    if policy_version is None:
        persistent_publish = _as_run_path(
            rl6.get("publish_dir"), run, "published")
        full = persistent_publish / "latest-full.json"
        if full.is_file():
            try:
                record = json.loads(full.read_text())
                value = record.get("policy_version")
                policy_version = int(value) if isinstance(value, int) else None
                # Deliberately keep `policy_mtime` from the hot pointer: a
                # milestone is only written every `milestone_every` steps, so
                # its mtime would fake a stall warning while training is fine.
            except (OSError, ValueError, TypeError):
                policy_version = None
    if policy_version is None:
        value = (metrics or {}).get("policy_version")
        if type(value) is int:
            policy_version = value
    pages = sorted(shard.glob("*.p1v3page")) if shard.is_dir() else []
    shard_bytes = 0
    for page in pages:
        with contextlib.suppress(OSError):
            shard_bytes += page.stat().st_size
    worker_rc: dict[str, int] = {}
    for path in sorted(run.glob("env-n*/p*.rc")):
        try:
            worker_rc[str(path.relative_to(run))] = int(path.read_text().strip())
        except (OSError, ValueError):
            worker_rc[str(path.relative_to(run))] = -1
    inference_rc: int | None = None
    failed_inference: dict[str, int] = {}
    for worker in range(health_workers):
        path = (run / "rl6-inference-rc" if health_workers == 1
                else run / f"rl6-inference-rc-{worker}")
        if not path.is_file():
            continue
        try:
            code = int(path.read_text().strip())
        except (OSError, ValueError):
            code = -1
        if worker == 0:
            inference_rc = code
        if code != 0:
            failed_inference[path.name] = code
    failed_workers = {name: code for name, code in worker_rc.items() if code != 0}
    fatal: list[str] = []
    learner_report = (run / "learner-report.json").is_file()
    if learner_report:
        try:
            report = json.loads((run / "learner-report.json").read_text())
            if report.get("failure"):
                fatal.append(f"learner failure: {report['failure']}")
        except (OSError, ValueError):
            pass
    if failed_inference:
        fatal.append(
            f"{len(failed_inference)} rl6 inference worker(s) exited nonzero: "
            + ", ".join(f"{name}={code}" for name, code in sorted(
                failed_inference.items())))
    if failed_workers:
        fatal.append(f"{len(failed_workers)} direct-host worker(s) exited nonzero")
    # Lag/stall diagnostics.  These are warnings, never fatal: the first PPO
    # window is allowed to be long and a fresh shard directory is normal.
    stalled = False
    policy_age = None
    if policy_mtime is not None:
        policy_age = max(0.0, stamp - policy_mtime)
    if (policy_version is not None and policy_version > 0
            and policy_age is not None and not learner_report
            and (metrics is not None or pages)):
        stall_seconds = max(120.0, 20.0 * float(
            rl6.get("max_wait_ms", 5.0) or 5.0) / 1000.0)
        stalled = policy_age > stall_seconds
    warnings: list[str] = []
    stale_pages = (metrics or {}).get("stale_pages_skipped")
    dropped_tail = (metrics or {}).get("dropped_tail_rows")
    if (stalled and isinstance(stale_pages, int) and stale_pages > 0):
        warnings.append(
            f"stale_pages_skipped={stale_pages} while policy v{policy_version} "
            f"has not advanced for {policy_age:.0f}s")
    if isinstance(dropped_tail, int) and dropped_tail > 0:
        step = (metrics or {}).get("step")
        rows = (metrics or {}).get("rows")
        trained_rows = (int(step) * int(rows)
                        if type(step) is int and type(rows) is int else 0)
        if dropped_tail > max(1000, int(trained_rows * 0.01)):
            warnings.append(
                f"dropped_tail_rows={dropped_tail} exceeds 1% of "
                f"{trained_rows} trained rows")
    return {
        "schema": RL6_HEALTH_SCHEMA, "t": stamp, "ok": not fatal,
        "fatal": fatal, "warnings": warnings,
        "stall": {"stalled": stalled, "policy_age_seconds": policy_age,
                  "stale_pages_skipped": stale_pages,
                  "dropped_tail_rows": dropped_tail,
                  "last_step": (metrics or {}).get("step")},
        "inference": {"ready": ready_file.is_file(), "rc": inference_rc,
                      "workers": health_workers,
                      "failed_workers": failed_inference,
                      "transport": transport, "endpoint": endpoint,
                      "socket": (socket.exists() if transport == "unix" else None),
                      "control": (Path(f"{socket}.control").exists()
                                  if transport == "unix" else None),
                      "listening": listening_file.is_file(),
                      "listening_workers": [path.is_file()
                                            for path in listening_files]},
        "policy": {"version": policy_version, "latest_mtime": policy_mtime},
        "shards": {"pages": len(pages), "bytes": shard_bytes},
        "workers": {"reported": len(worker_rc), "failed": failed_workers},
        "benchmark": (run / "rl6-benchmark" / "rl6-benchmark.json").is_file(),
        "learner_report": learner_report,
    }


def _non_negative_int(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _rank_global_td_rows(container: dict[str, Any],
                         fallback_world: Any = None) -> int | None:
    """One rank's summary expanded to all-rank successful TD rows.

    ``learner-summary.json`` may already carry the aggregate as
    ``global_rows`` (never multiply that by ``world_size`` again).  Older
    summaries carry only this rank's ``rows`` plus ``world_size``; in that
    shape the all-rank numerator is ``rows * world_size``.  A missing
    ``world_size`` keeps the legacy per-summary value, so single-rank runs and
    existing fixtures stay unchanged.
    """
    global_rows = _non_negative_int(container.get("global_rows"))
    if global_rows is not None:
        return global_rows
    rows = _non_negative_int(container.get("rows"))
    if rows is None:
        return None
    world = container.get("world_size")
    if world is None:
        world = fallback_world
    if type(world) is int and world > 1:
        return rows * world
    return rows


def learner_successful_td_rows(learner: dict[str, Any] | None) -> int | None:
    """Successful optimizer-step TD rows from the live ``rl6_runner`` summary.

    ``Rl6LiveTrainer.total_rows`` advances only when ``step_ppo`` actually took
    the optimizer step, so a KL-gated skip and a failed step contribute no row.
    A distillation warm start is auxiliary: only its following PPO ``rows``
    count as TD rows.  If the summary reports ``global_rows`` it is used as-is;
    otherwise a multi-rank summary's local ``rows`` are multiplied by its
    ``world_size`` exactly once.  ``None`` means the summary did not carry the
    fact.
    """
    if not isinstance(learner, dict):
        return None
    learner_world = learner.get("world_size")
    ppo = learner.get("ppo")
    if isinstance(ppo, dict):
        return _rank_global_td_rows(ppo, learner_world)
    mode = str(learner.get("mode", "ppo"))
    if mode in ("distill", "distill_5m", "initialize_only"):
        return 0
    return _rank_global_td_rows(learner)


def inference_report_paths(run: str | os.PathLike[str]) -> list[Path]:
    """Single-worker report or the W ``rl6-inference-stats-*.json`` files."""
    root = Path(run)
    paths = sorted(root.glob("rl6-inference-stats*.json"))
    if paths:
        return paths
    legacy = root / "rl6-inference-report.json"
    return [legacy] if legacy.is_file() else []


def merge_inference_reports(paths: list[Path], *,
                            expected_workers: int | None = None) -> dict[str, Any]:
    """Merge per-worker runtime counters into one plan-level view.

    Additive counters (CommitAck/rows/bytes) are summed.  The point-in-time
    gauges are not additive: ``avg_batch_size`` is recomputed from
    ``rows_forwarded``/``batches`` weighted by each worker's batch count, while
    queue-style gauges are summed to the card total.  ``policy_version`` is the
    **minimum** across workers so a lagging worker cannot hide behind a newer
    peer; ``policy_version_min``/``policy_version_max`` make the spread explicit.
    When ``expected_workers`` is given and fewer reports parse, a
    ``missing_worker_reports`` warning is attached instead of silently merging.
    """
    runtimes: list[dict[str, Any]] = []
    for path in paths:
        try:
            runtime = json.loads(path.read_text()).get("runtime") or {}
        except (OSError, ValueError):
            continue
        if isinstance(runtime, dict):
            runtimes.append(runtime)
    merged: dict[str, Any] = {}
    policy_versions: list[int] = []
    for runtime in runtimes:
        for key, value in runtime.items():
            if key == "policy_version":
                try:
                    policy_versions.append(int(value))
                except (TypeError, ValueError):
                    pass
            elif key in ("policy_version_min", "policy_version_max"):
                continue
            elif key == "avg_batch_size":
                # Recomputed below from the additive counters; summing ratios
                # across workers is meaningless.
                continue
            elif key in ("compile_inference_error", "compile_fallback_reason",
                         "flush_error"):
                if merged.get(key) is None:
                    merged[key] = value
            elif key == "last_reload_parity":
                merged.setdefault(key, value)
            elif isinstance(value, bool):
                merged[key] = bool(merged.get(key, False)) or value
            elif isinstance(value, dict):
                target = merged.setdefault(key, {})
                for name, count in value.items():
                    if isinstance(count, bool) or not isinstance(count, (int, float)):
                        target.setdefault(name, count)
                    else:
                        target[name] = target.get(name, 0) + count
            elif isinstance(value, (int, float)):
                merged[key] = merged.get(key, 0) + value
            else:
                merged.setdefault(key, value)
    if policy_versions:
        merged["policy_version_min"] = min(policy_versions)
        merged["policy_version_max"] = max(policy_versions)
        merged["policy_version"] = merged["policy_version_min"]
    weighted: list[tuple[float, int]] = []
    for runtime in runtimes:
        value = runtime.get("avg_batch_size")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        batches = runtime.get("batches")
        weight = (int(batches) if isinstance(batches, int)
                  and not isinstance(batches, bool) and batches > 0 else 1)
        weighted.append((float(value), weight))
    if weighted:
        total_weight = sum(weight for _value, weight in weighted)
        merged["avg_batch_size"] = (
            sum(value * weight for value, weight in weighted) / total_weight
            if total_weight > 0 else 0.0)
    merged["workers_reported"] = len(runtimes)
    if expected_workers is not None:
        expected = max(0, int(expected_workers))
        merged["expected_workers"] = expected
        missing = max(0, expected - len(runtimes))
        merged["missing_worker_reports"] = missing
        if missing:
            merged["warnings"] = [f"missing_worker_reports={missing}"]
    return merged


def native_accounting(run: Path, learner: dict[str, Any],
                      inference: dict[str, Any], device: str) -> dict[str, Any]:
    """Reconcile end-of-run counters. Only rank zero owns the source cursor."""
    from stpd.rl.rl6_hardware import DEVICES

    def count(record, key):
        value = record[key]
        if type(value) is not int or value < 0:
            raise ValueError(key)
        return value

    spec = DEVICES[device]
    devices = json.loads((run / "devices.json").read_text())
    if len(devices) != 3 or [d["index"] for d in devices] != [0, 1, 2]:
        raise ValueError("three device witnesses required")
    for d in devices:
        spec.check(d["name"], count(d, "total_bytes"))
    shm = learner["shm"]
    rows = {k: count(shm, k) for k in (
        "expired_rows", "future_rows", "selected_rows", "pending_rows",
        "rejected_plan_rows", "unused_prefetch_rows")}
    rows["published"] = count(inference, "chunk_rows_published")
    rows["unanchored"] = count(inference, "unanchored_tail_rows_dropped")
    rows["ack"] = count(inference, "trained_commits_acked")
    rows["unpolled"] = rows["published"] - sum(rows[k] for k in (
        "expired_rows", "future_rows", "selected_rows", "pending_rows"))
    tail = [0, 0]
    peak = [0, 0]
    attempted = success = steps = 0
    with (run / "rl6-steps-rank0.jsonl").open() as left, (
            run / "rl6-steps-rank1.jsonl").open() as right:
        for steps, pair in enumerate(zip(left, right, strict=True), 1):
            a, b = map(json.loads, pair)
            if (count(a, "step") != steps or type(a["stepped"]) is not bool
                    or type(a["kl_gate_triggered"]) is not bool
                    or a["stepped"] == a["kl_gate_triggered"]
                    or any(a[k] != b[k] for k in (
                        "step", "policy_version", "stepped", "kl_gate_triggered"))):
                raise ValueError(f"rank mismatch at {steps}")
            for rank, rec in enumerate((a, b)):
                tail[rank] += count(rec, "step_tail_rows")
                if tail[rank] != count(rec, "dropped_tail_rows"):
                    raise ValueError("cumulative tail mismatch")
                peak[rank] = max(peak[rank], count(rec, "peak_reserved_bytes"))
                attempted += count(rec, "rows")
                if a["stepped"]:
                    success += rec["rows"]
    rows.update(attempted=attempted, success=success, kl_skipped=attempted-success,
                tail=sum(tail))
    if (not steps or steps != count(learner, "steps")
            or success != count(learner, "successful_optimizer_td_rows")
            or rows["ack"] != rows["published"] + rows["unanchored"]
            or rows["unpolled"] < 0 or rows["future_rows"]
            or rows["selected_rows"] != attempted + sum(tail)
            + rows["rejected_plan_rows"] + rows["unused_prefetch_rows"]):
        raise ValueError(f"inconsistent native row accounting: {rows}")
    service_peak = count(inference, "service_peak_reserved_bytes")
    service_spare = devices[0]["total_bytes"] - service_peak
    headroom = [d["total_bytes"] - used for d, used in zip(devices[1:], peak, strict=True)]
    return {"hardware": device, "rows": rows, "steps": steps,
            "peak_reserved_bytes": peak, "learner_headroom_bytes": headroom,
            "service_peak_reserved_bytes": service_peak,
            "service_headroom_bytes": service_spare,
            "memory_ok": min(*peak, service_peak) > 0
            and min(*headroom, service_spare) >= 2 * 2**30}


def measured_system_evidence(run: str | os.PathLike[str], rl6: dict[str, Any], *,
                             wall_seconds: float | None = None) -> dict[str, Any]:
    """Measured concurrent facts a completed run actually produced.

    The real sources are the live ``rl6_runner`` successful optimizer-step TD
    row count (the system numerator), the independent DHR1 ``CommitAck
    Delivered`` denominator, the ``/proc/<pid>/stat`` worker CPU written by each
    ``rl6-direct-env`` node and the ``/sys/class/net`` NIC byte delta.  A
    missing field stays null and ``kind`` is not ``measured_concurrent_1i2t``;
    the benchmark then reports PROJECTED_ONLY_NOT_ADMITTED instead of admitting
    a synthetic run.  Nothing here is estimated from inference-application byte
    counts.
    """
    run = Path(run)
    shard = _active_run_path(run, "rl6-active-shard-dir",
                             rl6.get("shard_dir"), "shards")
    rows = 0
    page_bytes = 0
    try:
        from stpd.p1.v3.batch import open_page
    except Exception:  # noqa: BLE001 - telemetry must never break a chain
        open_page = None  # type: ignore[assignment]
    for page_path in sorted(shard.glob("*.p1v3page")) if shard.is_dir() else []:
        try:
            page_bytes += page_path.stat().st_size
            if open_page is not None:
                with open_page(page_path) as page:
                    rows += int(page.row_count)
        except Exception:  # noqa: BLE001, S112 - a half-written page is skipped
            continue
    inference = merge_inference_reports(
        inference_report_paths(run),
        expected_workers=int(rl6.get("inference_workers", 1)))
    if not inference:
        inference = {}
    learner: dict[str, Any] = {}
    for name in ("learner-summary.json", "learner-report.json"):
        path = run / name
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        learner = raw.get("summary") or raw
        if learner:
            break
    window = measurement_window(run)
    fallback_wall = wall_seconds
    if fallback_wall is None and (run / "plan.json").is_file():
        try:
            fallback_wall = float(json.loads((run / "plan.json").read_text())["wall_seconds"])
        except (OSError, ValueError, KeyError, TypeError):
            fallback_wall = None
    elapsed = learner.get("elapsed_seconds") if isinstance(learner, dict) else None
    td_rows = learner_successful_td_rows(learner)
    training_rate = (float(td_rows) / float(elapsed)
                     if td_rows and isinstance(elapsed, (int, float)) and elapsed
                     else None)
    total_commits = inference.get("commits_acked")
    total_commits = (int(total_commits)
                     if isinstance(total_commits, int)
                     and not isinstance(total_commits, bool) and total_commits > 0
                     else None)
    trained_commits = inference.get("trained_commits_acked")
    trained_commits = (int(trained_commits)
                       if isinstance(trained_commits, int)
                       and not isinstance(trained_commits, bool)
                       and trained_commits >= 0 else None)
    greedy_commits = inference.get("greedy_commits_acked")
    greedy_commits = (int(greedy_commits)
                      if isinstance(greedy_commits, int)
                      and not isinstance(greedy_commits, bool)
                      and greedy_commits >= 0 else None)
    # The system denominator is the training arm's delivered CommitAcks: the 5%
    # greedy observation arm is scored but never trained, so including it would
    # dilute the conversion ratio by that share.  Older reports without the
    # split keep the total (and stay visibly one number).
    if trained_commits is not None:
        commits = trained_commits if trained_commits > 0 else None
    else:
        commits = total_commits
    window_seconds = window["seconds"] if window else None
    rate_seconds = window_seconds or (
        float(elapsed) if isinstance(elapsed, (int, float)) and elapsed else fallback_wall)
    committed_rate = (float(commits) / float(rate_seconds)
                      if commits and rate_seconds else None)
    # The system numerator is *successful optimizer-step TD rows in the same
    # gpu.sh window*, never the CommitAck count.  CommitAck keeps its own
    # denominator/rate and the TD conversion ratio is explicit.
    commit_ack_per_s = (float(commits) / float(window_seconds)
                        if commits and window_seconds else None)
    successful_td_per_s = (float(td_rows) / float(window_seconds)
                           if td_rows is not None and window_seconds else None)
    commit_ack_rows_per_hour = (commit_ack_per_s * 3600.0
                                if commit_ack_per_s is not None else None)
    td_conversion_ratio = (float(td_rows) / commits
                           if td_rows is not None and commits else None)
    plan_file = run / "plan.json"
    expected = (json.loads(plan_file.read_text()).get("env_nodes")
                if plan_file.is_file() else None)
    env_reads = []
    if window:
        # A fresh mtime on the GPU node does not guarantee every file can
        # already be opened. Retry missing IDs only, never low coverage.
        for attempt in range(3):
            env_resources = aggregate_env_resources(
                run, window["start_unix"], window["end_unix"])
            observed = {node["node"] for node in env_resources["nodes"]}
            missing = sorted(set(range(expected)) - observed) if expected is not None else []
            env_reads.append({"missing": missing, "observed": sorted(observed),
                              "errors": env_resources.get("read_errors", {})})
            if not missing or attempt == 2 or not rl6.get("r20_native"):
                break
            time.sleep(1)
    else:
        env_resources = {"cpu_ms": 0.0, "nodes": [], "workers": 0, "source": None,
                         "complete": False}
    # Env CPU is spent by both arms, so this one ratio keeps the total CommitAck
    # denominator rather than silently attributing the observation arm's work to
    # the training arm.
    env_core_ms = (env_resources["cpu_ms"] / total_commits
                   if total_commits and env_resources.get("source") else None)
    interface, nic_samples = load_nic_samples(run / "rl6-nic-samples.jsonl")
    nic = (summarize_nic_window(nic_samples, window["start_unix"], window["end_unix"],
                                interface=interface) if window else None)
    workers_per_core = max(1, int(rl6.get("workers_per_core", 1)))
    measured_workers = env_resources.get("workers") or None
    measured_env_cores = (max(1, int(measured_workers) // workers_per_core)
                          if measured_workers else None)
    if measured_env_cores is None and isinstance(rl6.get("env_cores"), (int, float)):
        measured_env_cores = int(rl6["env_cores"])
    sources = {
        "committed_rows": ("dhr1_commit_ack_training_arm" if commits else None),
        "successful_optimizer_td_rows": (
            "rl6_runner summary rows in gpu.sh window"
            if successful_td_per_s is not None else None),
        "env_core_ms": env_resources.get("source"),
        "env_coverage": ("proc_stat_live_pids_in_window"
                         if env_resources.get("coverage_samples") else None),
        "nic": nic["source"] if nic else None,
        "training_rows_per_second": ("learner summary" if training_rate else None),
        "window": (window["source"] if window else None),
    }
    evidence: dict[str, Any] = {
        "schema": RL6_EVIDENCE_SCHEMA,
        "kind": "projected_measured_partial",
        # The reference denominator (successful optimizer-step TD rows) and the
        # independent training-arm CommitAck denominator, in the exact same
        # window.  The 5% greedy observation arm is reported separately.
        "window_seconds": window_seconds,
        "ppo_epochs": _non_negative_int(learner.get("ppo_epochs")),
        "successful_optimizer_td_rows": td_rows,
        "successful_optimizer_td_rows_per_second": successful_td_per_s,
        "commit_ack_delivered": commits,
        "trained_commits_acked": trained_commits,
        "greedy_commits_acked": greedy_commits,
        "commit_ack_per_s": commit_ack_per_s,
        "commit_ack_rows_per_hour": commit_ack_rows_per_hour,
        "td_conversion_ratio": td_conversion_ratio,
        # Backwards-compatible alias of the CommitAck rate (never the TD rate).
        "committed_rows_per_second": committed_rate,
        "env_core_ms": env_core_ms,
        "env_cpu_source": env_resources.get("source"),
        "env_cores": measured_env_cores,
        "env_workers": env_resources.get("workers") or 0,
        "env_coverage_ratio": env_resources.get("coverage_ratio"),
        # Startup coverage includes the transient before every worker connected;
        # env_coverage_ratio / env_coverage_ratio_steady is the steady-window
        # value used for the gate.
        "env_coverage_ratio_steady": env_resources.get("coverage_ratio_steady"),
        "env_coverage_ratio_startup": env_resources.get("coverage_ratio_startup"),
        "env_coverage_ratio_overall": env_resources.get("coverage_ratio_overall"),
        "env_coverage_samples": env_resources.get("coverage_samples"),
        "env_coverage_complete": bool(env_resources.get("complete")),
        "env_nodes": len(env_resources.get("nodes") or []),
        "nic_interface": nic["interface"] if nic else interface,
        "nic_rx_bytes_per_s": nic["rx_bytes_per_s"] if nic else None,
        "nic_tx_bytes_per_s": nic["tx_bytes_per_s"] if nic else None,
        "nic_peak_dir_bytes_per_s": nic["peak_dir_bytes_per_s"] if nic else None,
        "nic_counter_source": "sysfs_delta" if nic else None,
        "nic_window_seconds": nic["window_seconds"] if nic else None,
        # Backwards-compatible alias of the real peak-direction NIC rate.  It is
        # never the inference application's wire_bytes / wall estimate.
        "ethernet_bytes_per_second": nic["peak_dir_bytes_per_s"] if nic else None,
        "training_rows_per_second": training_rate,
        "window": window,
        "sources": sources,
        "counts": {"shard_rows": rows, "shard_pages": len(
            sorted(shard.glob("*.p1v3page"))) if shard.is_dir() else 0,
            "shard_bytes": page_bytes,
            "wire_bytes": inference.get("wire_bytes"),
            "commits_acked": total_commits,
            "trained_commits_acked": trained_commits,
            "greedy_commits_acked": greedy_commits,
            "successful_optimizer_td_rows": td_rows,
            "td_conversion_ratio": td_conversion_ratio,
            "rows_forwarded": inference.get("rows_forwarded"),
            "inference_workers_reported": inference.get("workers_reported"),
            "missing_worker_reports": inference.get("missing_worker_reports")},
    }
    required = ("window_seconds", "successful_optimizer_td_rows",
                "commit_ack_delivered", "commit_ack_per_s", "env_core_ms",
                "nic_peak_dir_bytes_per_s", "training_rows_per_second")
    presence = True
    for name in required:
        value = evidence.get(name)
        if type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
            presence = False
            break
    # Missing node files cannot establish full coverage, even when every
    # surviving node reports all its workers.
    evidence["env_resource_reads"] = env_reads
    if expected is None:
        if rl6.get("r20_native"):
            evidence["env_coverage_complete"] = False
    else:
        evidence["expected_env_nodes"] = expected
        if not env_reads or env_reads[-1]["observed"] != list(range(expected)):
            evidence["env_coverage_complete"] = False
    real_sources = bool(
        window and successful_td_per_s is not None and commit_ack_per_s is not None
        and env_resources.get("source") and evidence["env_coverage_complete"]
        and nic and evidence["nic_counter_source"] == "sysfs_delta")
    if rl6.get("hardware"):
        evidence["native_accounting"] = native_accounting(
            run, learner, inference, rl6["hardware"])
        evidence["env_cpu_ms_per_td"] = (
            env_resources["cpu_ms"] / td_rows if td_rows and env_resources.get("source") else None)
    if presence and real_sources:
        evidence["kind"] = "measured_concurrent_1i2t"
    return evidence


def benchmark_command(profile: str | os.PathLike[str] | None,
                      output_dir: str | os.PathLike[str],
                      evidence_path: str | os.PathLike[str], *,
                      device: str = "cuda", rows: int = 32,
                      python: str | None = None, ddp: bool = False,
                      nproc_per_node: int = 2,
                      tight_buckets: bool = False,
                      model_arch: str | None = None,
                      microbatch_rows: int | None = None,
                      grad_accum_steps: int | None = None,
                      compile_model: bool = False,
                      compile_inference: bool = False,
                      freeze_text_encoder: bool = False,
                      scene_len: int | None = None,
                      action_len: int | None = None,
                      operator_floor: bool | None = None,
                      ncu_dram_json: str | os.PathLike[str] | None = None,
                      ncu_unavailable_reason: str | None = None,
                      prefetch_workers: int | None = None,
                      pin_memory: bool | None = None,
                      train_steps: int | None = None,
                      action_bucket_8: bool = False
                      ) -> list[str]:
    """The post-window `rl6_benchmark.py` invocation (measured system evidence).

    On CUDA the training gate must be a real multi-rank DDP measurement, so the
    command runs under ``torchrun --nproc_per_node=2`` (rank 0 still produces the
    single report).  The CPU fallback used by ``supervise.py`` stays plain: a
    gloo-only benchmark may never claim the hardware gate.
    """
    interpreter = python or sys.executable
    # A production 2048x16 step consumes 32,768 rows per micro-batch group; the
    # old default of 8 timed steps therefore decoded 294,912 rows in a single
    # synchronous thread and turned the post-window 2-card Compile benchmark
    # into a 5-minute wall-clock timeout (rc=124).  With a large accumulation
    # window three timed steps (plus one warm-up) already measure 196,608 rows,
    # which is more than enough for a stable median step time.  An explicit
    # caller value always wins.
    if train_steps is None:
        train_steps = 3 if (device == "cuda" and int(grad_accum_steps or 0) >= 8) \
            else (8 if device == "cuda" else 2)
    if type(train_steps) is not int or train_steps < 1:
        raise ValueError("benchmark_train_steps_must_be_positive")
    command = [interpreter, str(HERE / "rl6_benchmark.py"),
               "--mode", "all", "--device", device,
               "--output-dir", str(output_dir),
               "--system-evidence", str(evidence_path),
               "--rows", str(int(rows)), "--train-steps", str(int(train_steps))]
    if model_arch is None:
        model_arch = "mfast_256"
        if profile is not None:
            with contextlib.suppress(Exception):
                loaded = run_profile.load_profile(Path(profile))
                rl6 = loaded["rl6"]["value"]
                model_arch = str(rl6.get("model")
                                 or rl6.get("primary_model") or model_arch)
    # Pin the architecture explicitly: after the run, the benchmark would
    # otherwise re-read a profile whose base chain still names the other model.
    command += ["--model", str(model_arch)]
    if microbatch_rows is not None and int(microbatch_rows) > 0:
        command += ["--microbatch-rows", str(int(microbatch_rows))]
    if grad_accum_steps is not None and int(grad_accum_steps) > 0:
        command += ["--grad-accum-steps", str(int(grad_accum_steps))]
    if compile_model:
        command.append("--compile")
    if compile_inference:
        command.append("--compile-inference")
    if freeze_text_encoder:
        command.append("--freeze-text-encoder")
    if scene_len is not None and int(scene_len) > 0:
        command += ["--scene-len", str(int(scene_len))]
    if action_len is not None and int(action_len) > 0:
        command += ["--action-len", str(int(action_len))]
    if tight_buckets:
        command.append("--tight-buckets")
    if action_bucket_8:
        command.append("--action-bucket-8")
    if device == "cuda":
        # Overlap the column decode/pack with the GPU step (default 0 workers
        # decodes the whole 2048-row micro-batch in the timed step) and pin the
        # host batches for the async H2D copy.
        workers = 4 if prefetch_workers is None else int(prefetch_workers)
        if workers > 0:
            command += ["--prefetch-workers", str(workers)]
        if pin_memory is None or bool(pin_memory):
            command.append("--pin-memory")
    use_floor = (device == "cuda") if operator_floor is None else bool(operator_floor)
    if use_floor:
        command.append("--operator-floor")
    if profile:
        command += ["--profile", str(profile)]
    if ncu_dram_json:
        command += ["--ncu-dram-json", str(ncu_dram_json)]
    elif ncu_unavailable_reason:
        command += ["--ncu-unavailable-reason", str(ncu_unavailable_reason)]
    if ddp:
        command = [interpreter, "-m", "torch.distributed.run",
                   f"--nproc_per_node={int(nproc_per_node)}", "--standalone", *command[1:]]
    return command
