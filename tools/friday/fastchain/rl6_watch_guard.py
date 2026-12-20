#!/usr/bin/env python3
"""Behavioral stop-guards and health checks for RL6 long runs.

Complements the legacy KL-skip guard with the exact behavioral failure modes
observed in RL6 ``long1`` (2026-12-19):
  0. Missing / empty telemetry fail-closed guard (``data_missing_guard``).
  1. Sustained KL-gate skip rate (``kl_skip_guard``).
  2. Policy entropy collapse (``entropy_collapse_guard``).
  3. Control & Greedy ``max_steps`` truncation rate via ``termination_reason``
     (``max_steps_rate_guard``).
  4. Greedy & dual-arm stream stall / blackout against real wall-clock time
     (``greedy_stall_guard`` / ``dual_stream_stall_guard``).
  5. Worker OOM / ``session_error`` / refusal spike (``worker_crash_guard``),
     reading either explicit ``rl6-worker-stats.json`` or live production
     ``rl6-inference-report*.json`` / ``rl6-inference-stats*.json`` +
     ``env-n*/rl6-env-resources.json`` (``worker_slots``).
  6. B2 save-pool starvation when ``expect_save_starts=True``
     (``b2_save_freshness_guard``, WARN-only — greedy stall handles STOP).
  7. Unknown vocab / text fallback guard (``unknown_text_guard``: WARN on any
     ``unknown_text_fallbacks`` or ``refused_unknown_text``; STOP above 1% rate).

Pure-Python, zero third-party dependencies, safe to call on a live Friday NFS
run directory from ``ops/watch.py`` or ``supervise.py`` (including ``--run-dir``
multi-shard ``rl6-episodes*.jsonl`` merging and ``--enforce-stop`` atomic
``STOP`` sentinel writing).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class WatchGuardConfig:
    # 0. Data availability / warmup grace
    warmup_grace_seconds: float = 0.0
    run_elapsed_seconds: float | None = None

    # 1. KL skip guard
    kl_window_steps: int = 500
    kl_consecutive_windows: int = 2
    kl_max_skip_rate: float = 0.10

    # 2. Entropy collapse guard (normalized entropy_ratio in [0, 1])
    entropy_min_step: int = 500
    entropy_window_steps: int = 200
    entropy_warn_floor: float = 0.25
    entropy_stop_floor: float = 0.20
    entropy_consecutive_stop_windows: int = 2

    # 3. max_steps truncation rate guard (reads termination_reason == "max_steps")
    control_ep_window: int = 200
    control_ep_min_samples: int = 50
    control_max_steps_warn: float = 0.10
    control_max_steps_stop: float = 0.20
    greedy_ep_window: int = 60
    greedy_ep_min_samples: int = 20
    greedy_max_steps_warn: float = 0.15
    greedy_max_steps_stop: float = 0.30

    # 4. Greedy, dual-arm & learner step stall guards (evaluated against wall clock)
    expect_greedy: bool = True
    greedy_stall_min_step: int = 500
    greedy_stall_warn_seconds: float = 600.0
    greedy_stall_stop_seconds: float = 1200.0
    dual_stall_stop_seconds: float = 600.0
    step_stall_warn_seconds: float = 300.0
    step_stall_stop_seconds: float = 600.0

    # 5. Worker crash / refusal rate guard
    worker_min_commits: int = 1000
    worker_refusal_warn_rate: float = 0.01
    worker_refusal_stop_rate: float = 0.05
    worker_oom_stop_count: int = 100
    worker_failed_slots_warn_count: int = 1

    # 6. B2 save-start activity guard (WARN-only; greedy stall triggers STOP)
    expect_save_starts: bool = False
    save_start_min_step: int = 500
    save_start_min_control_eps: int = 100

    # 7. Unknown vocab / text fallback guard (DefKnown=0 / unknown_text_fallbacks)
    unknown_text_warn_count: int = 1
    unknown_text_stop_rate: float = 0.01


@dataclass(frozen=True)
class GuardTrigger:
    guard: str
    severity: str  # "WARN" | "STOP" | "DATA_MISSING"
    message: str
    value: float | int | None = None
    threshold: float | int | None = None


@dataclass(frozen=True)
class WatchHealthReport:
    verdict: str  # "OK" | "WARMING_UP" | "WARN" | "STOP" | "DATA_MISSING"
    triggers: list[GuardTrigger] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "triggers": [asdict(t) for t in self.triggers],
            "metrics": dict(self.metrics),
        }


def _extract_entropy(row: dict[str, Any]) -> float | None:
    for key in ("entropy_k2", "choice_entropy_ratio", "entropy_ratio", "ent", "entropy"):
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return None


def _is_kl_skipped(row: dict[str, Any]) -> bool:
    if "kl_gate_triggered" in row:
        return bool(row["kl_gate_triggered"])
    if "stepped" in row:
        return not bool(row["stepped"])
    return False


def _is_max_steps_episode(ep: dict[str, Any]) -> bool:
    if ep.get("max_steps") is True:
        return True
    reason = str(ep.get("termination_reason") or "").strip().lower()
    if reason:
        return reason in ("max_steps", "truncated")
    # Backwards-compatibility fallback for legacy logs lacking termination_reason
    steps = ep.get("steps")
    won = bool(ep.get("won"))
    return isinstance(steps, (int, float)) and not isinstance(steps, bool) and not won and steps >= 4096


def evaluate_training_health(
    step_rows: Sequence[dict[str, Any]],
    episode_rows: Sequence[dict[str, Any]],
    worker_stats: dict[str, Any] | None = None,
    config: WatchGuardConfig | None = None,
    *,
    now_epoch_seconds: float | None = None,
    missing_inputs: Sequence[str] = (),
) -> WatchHealthReport:
    cfg = config or WatchGuardConfig()
    triggers: list[GuardTrigger] = []
    ref_now = float(now_epoch_seconds) if now_epoch_seconds is not None else time.time()
    metrics: dict[str, Any] = {
        "steps_seen": len(step_rows),
        "episodes_seen": len(episode_rows),
        "worker_stats_available": bool(worker_stats) and bool(
            worker_stats.get("worker_stats_valid", True)
        ),
        "evaluated_at_unix": round(ref_now, 3),
    }
    if missing_inputs:
        metrics["missing_inputs"] = list(missing_inputs)

    # --- 0. Fail-closed missing/empty/corrupt data check (never report OK on /dev/null!) ---
    if missing_inputs or len(step_rows) == 0:
        warming_up = (
            not missing_inputs
            and len(step_rows) == 0
            and cfg.warmup_grace_seconds > 0.0
            and cfg.run_elapsed_seconds is not None
            and cfg.run_elapsed_seconds < cfg.warmup_grace_seconds
        )
        if warming_up:
            return WatchHealthReport(verdict="WARMING_UP", triggers=[], metrics=metrics)
        detail = (
            f"missing or corrupt inputs: {', '.join(missing_inputs)}"
            if missing_inputs
            else (
                "0 step rows and 0 episode rows observed"
                if len(episode_rows) == 0
                else "0 valid step rows observed despite episode activity"
            )
        )
        triggers.append(GuardTrigger(
            guard="data_missing_guard",
            severity="DATA_MISSING",
            message=f"cannot certify training health: {detail}",
            value=0,
            threshold=1,
        ))
        return WatchHealthReport(verdict="DATA_MISSING", triggers=triggers, metrics=metrics)

    # --- 0b. Learner step-progress stall guard (catches hung learner even if episodes keep arriving) ---
    step_times = [
        float(r["t"]) for r in step_rows
        if isinstance(r.get("t"), (int, float))
        and not isinstance(r.get("t"), bool)
        and math.isfinite(float(r["t"]))
    ]
    if step_times:
        step_age = max(0.0, ref_now - max(step_times))
        metrics["step_last_age_s"] = round(step_age, 1)
        if step_age > cfg.step_stall_stop_seconds:
            triggers.append(GuardTrigger(
                guard="step_stall_guard",
                severity="STOP",
                message=(f"no training step recorded for {step_age:.0f}s "
                         f"(> {cfg.step_stall_stop_seconds:.0f}s)"),
                value=step_age,
                threshold=cfg.step_stall_stop_seconds,
            ))
        elif step_age > cfg.step_stall_warn_seconds:
            triggers.append(GuardTrigger(
                guard="step_stall_guard",
                severity="WARN",
                message=(f"no training step recorded for {step_age:.0f}s "
                         f"(> {cfg.step_stall_warn_seconds:.0f}s)"),
                value=step_age,
                threshold=cfg.step_stall_warn_seconds,
            ))

    # --- 1. Sustained KL-gate skip rate ---
    w = cfg.kl_window_steps
    if len(step_rows) >= w * cfg.kl_consecutive_windows:
        tail = step_rows[-w * cfg.kl_consecutive_windows:]
        win_rates = []
        for idx in range(cfg.kl_consecutive_windows):
            chunk = tail[idx * w:(idx + 1) * w]
            skipped = sum(1 for r in chunk if _is_kl_skipped(r))
            win_rates.append(skipped / max(1, len(chunk)))
        metrics["kl_skip_recent_windows"] = [round(x, 4) for x in win_rates]
        if all(r > cfg.kl_max_skip_rate for r in win_rates):
            triggers.append(GuardTrigger(
                guard="kl_skip_guard",
                severity="STOP",
                message=(f"KL skip rate exceeded {cfg.kl_max_skip_rate:.0%} for "
                         f"{cfg.kl_consecutive_windows} consecutive {w}-step windows: "
                         f"{[round(r, 4) for r in win_rates]}"),
                value=min(win_rates),
                threshold=cfg.kl_max_skip_rate,
            ))

    # --- 2. Policy entropy collapse ---
    if len(step_rows) >= cfg.entropy_min_step:
        ew = cfg.entropy_window_steps
        n_win = cfg.entropy_consecutive_stop_windows
        ent_values = [_extract_entropy(r) for r in step_rows[-ew * n_win:]]
        valid_ent = [e for e in ent_values if e is not None]
        if valid_ent:
            last_chunk = [e for e in ent_values[-ew:] if e is not None]
            if last_chunk:
                last_mean = statistics.fmean(last_chunk)
                metrics["entropy_recent_mean"] = round(last_mean, 4)
                if len(step_rows) >= max(cfg.entropy_min_step, ew * n_win):
                    win_means: list[float] = []
                    for idx in range(n_win):
                        seg = [e for e in ent_values[idx * ew:(idx + 1) * ew] if e is not None]
                        if seg:
                            win_means.append(statistics.fmean(seg))
                    metrics["entropy_recent_windows"] = [round(x, 4) for x in win_means]
                    if len(win_means) == n_win and all(m < cfg.entropy_stop_floor for m in win_means):
                        triggers.append(GuardTrigger(
                            guard="entropy_collapse_guard",
                            severity="STOP",
                            message=(f"entropy ratio collapsed below {cfg.entropy_stop_floor:.2f} "
                                     f"for {n_win} consecutive {ew}-step windows: "
                                     f"{[round(m, 4) for m in win_means]}"),
                            value=max(win_means),
                            threshold=cfg.entropy_stop_floor,
                        ))
                    elif last_mean < cfg.entropy_warn_floor:
                        triggers.append(GuardTrigger(
                            guard="entropy_collapse_guard",
                            severity="WARN",
                            message=(f"entropy ratio {last_mean:.4f} dropped below "
                                     f"warn floor {cfg.entropy_warn_floor:.2f}"),
                            value=last_mean,
                            threshold=cfg.entropy_warn_floor,
                        ))
                elif last_mean < cfg.entropy_warn_floor:
                    triggers.append(GuardTrigger(
                        guard="entropy_collapse_guard",
                        severity="WARN",
                        message=(f"entropy ratio {last_mean:.4f} dropped below "
                                 f"warn floor {cfg.entropy_warn_floor:.2f}"),
                        value=last_mean,
                        threshold=cfg.entropy_warn_floor,
                    ))

    # --- 3. Control & Greedy max_steps truncation rate ---
    control_eps = [e for e in episode_rows if str(e.get("arm", "control")).lower() != "greedy"]
    greedy_eps = [e for e in episode_rows if str(e.get("arm", "")).lower() == "greedy"]
    metrics["control_episodes"] = len(control_eps)
    metrics["greedy_episodes"] = len(greedy_eps)

    if len(control_eps) >= cfg.control_ep_min_samples:
        sample = control_eps[-cfg.control_ep_window:]
        rate = sum(1 for e in sample if _is_max_steps_episode(e)) / len(sample)
        metrics["control_max_steps_rate"] = round(rate, 4)
        if rate > cfg.control_max_steps_stop:
            triggers.append(GuardTrigger(
                guard="max_steps_rate_guard",
                severity="STOP",
                message=(f"control max_steps rate {rate:.2%} over last "
                         f"{len(sample)} episodes > {cfg.control_max_steps_stop:.0%}"),
                value=rate,
                threshold=cfg.control_max_steps_stop,
            ))
        elif rate > cfg.control_max_steps_warn:
            triggers.append(GuardTrigger(
                guard="max_steps_rate_guard",
                severity="WARN",
                message=(f"control max_steps rate {rate:.2%} over last "
                         f"{len(sample)} episodes > {cfg.control_max_steps_warn:.0%}"),
                value=rate,
                threshold=cfg.control_max_steps_warn,
            ))

    if len(greedy_eps) >= cfg.greedy_ep_min_samples:
        sample = greedy_eps[-cfg.greedy_ep_window:]
        rate = sum(1 for e in sample if _is_max_steps_episode(e)) / len(sample)
        metrics["greedy_max_steps_rate"] = round(rate, 4)
        if rate > cfg.greedy_max_steps_stop:
            triggers.append(GuardTrigger(
                guard="max_steps_rate_guard",
                severity="STOP",
                message=(f"greedy max_steps rate {rate:.2%} over last "
                         f"{len(sample)} episodes > {cfg.greedy_max_steps_stop:.0%}"),
                value=rate,
                threshold=cfg.greedy_max_steps_stop,
            ))
        elif rate > cfg.greedy_max_steps_warn:
            triggers.append(GuardTrigger(
                guard="max_steps_rate_guard",
                severity="WARN",
                message=(f"greedy max_steps rate {rate:.2%} over last "
                         f"{len(sample)} episodes > {cfg.greedy_max_steps_warn:.0%}"),
                value=rate,
                threshold=cfg.greedy_max_steps_warn,
            ))

    # --- 4. Dual-arm & Greedy stream stall guards against wall-clock time ---
    ep_times = [float(e["t"]) for e in episode_rows
                if isinstance(e.get("t"), (int, float)) and not isinstance(e.get("t"), bool)]
    if ep_times and len(step_rows) >= cfg.greedy_stall_min_step:
        any_age = max(0.0, ref_now - max(ep_times))
        metrics["last_episode_age_s"] = round(any_age, 1)
        if any_age > cfg.dual_stall_stop_seconds:
            triggers.append(GuardTrigger(
                guard="dual_stream_stall_guard",
                severity="STOP",
                message=(f"no episode finished on ANY arm for {any_age:.0f}s "
                         f"(> {cfg.dual_stall_stop_seconds:.0f}s)"),
                value=any_age,
                threshold=cfg.dual_stall_stop_seconds,
            ))

    if cfg.expect_greedy and len(step_rows) >= cfg.greedy_stall_min_step:
        greedy_times = [float(e["t"]) for e in greedy_eps
                        if isinstance(e.get("t"), (int, float)) and not isinstance(e.get("t"), bool)]
        if not greedy_times:
            triggers.append(GuardTrigger(
                guard="greedy_stall_guard",
                severity="STOP",
                message=(f"0 greedy episodes recorded by step {len(step_rows)} "
                         "(greedy arm missing or stuck)"),
                value=0,
                threshold=1,
            ))
        else:
            age = max(0.0, ref_now - max(greedy_times))
            metrics["greedy_last_episode_age_s"] = round(age, 1)
            if age > cfg.greedy_stall_stop_seconds:
                triggers.append(GuardTrigger(
                    guard="greedy_stall_guard",
                    severity="STOP",
                    message=(f"no greedy episode finished for {age:.0f}s "
                             f"(> {cfg.greedy_stall_stop_seconds:.0f}s)"),
                    value=age,
                    threshold=cfg.greedy_stall_stop_seconds,
                ))
            elif age > cfg.greedy_stall_warn_seconds:
                triggers.append(GuardTrigger(
                    guard="greedy_stall_guard",
                    severity="WARN",
                    message=(f"no greedy episode finished for {age:.0f}s "
                             f"(> {cfg.greedy_stall_warn_seconds:.0f}s)"),
                    value=age,
                    threshold=cfg.greedy_stall_warn_seconds,
                ))

    # --- 5. Worker crash / OOM / refusal rate guard ---
    if worker_stats:
        commits = int(worker_stats.get("commit_acks_ok", 0) or 0)
        refused = int(worker_stats.get("decides_refused", 0) or 0)
        session_errors = int(worker_stats.get("session_errors", 0) or 0)
        oom_kills = int(worker_stats.get("oom_kills", 0) or 0)
        failed_slots = int(worker_stats.get("worker_failed_slots", 0) or 0)
        unknown_fallbacks = int(worker_stats.get("unknown_text_fallbacks", 0) or 0)
        refused_unknown = int(worker_stats.get("refused_unknown_text", 0) or 0)
        protocol_errors = int(worker_stats.get("protocol_errors", 0) or 0)
        metrics["worker_oom_kills"] = oom_kills
        metrics["worker_session_errors"] = session_errors
        metrics["worker_failed_slots"] = failed_slots
        metrics["unknown_text_fallbacks"] = unknown_fallbacks
        metrics["refused_unknown_text"] = refused_unknown
        metrics["protocol_errors"] = protocol_errors
        if oom_kills >= cfg.worker_oom_stop_count:
            triggers.append(GuardTrigger(
                guard="worker_crash_guard",
                severity="STOP",
                message=(f"worker SIGKILL/OOM kills ({oom_kills}) >= "
                         f"{cfg.worker_oom_stop_count}"),
                value=oom_kills,
                threshold=cfg.worker_oom_stop_count,
            ))
        if failed_slots >= cfg.worker_failed_slots_warn_count:
            triggers.append(GuardTrigger(
                guard="worker_crash_guard",
                severity="WARN",
                message=(f"worker slots permanently failed ({failed_slots}) >= "
                         f"{cfg.worker_failed_slots_warn_count}"),
                value=failed_slots,
                threshold=cfg.worker_failed_slots_warn_count,
            ))
        if commits >= cfg.worker_min_commits:
            bad_rate = (refused + session_errors) / max(1, commits)
            metrics["worker_error_rate"] = round(bad_rate, 5)
            if bad_rate > cfg.worker_refusal_stop_rate:
                triggers.append(GuardTrigger(
                    guard="worker_crash_guard",
                    severity="STOP",
                    message=(f"worker refusal+session_error rate {bad_rate:.2%} "
                             f"> {cfg.worker_refusal_stop_rate:.0%}"),
                    value=bad_rate,
                    threshold=cfg.worker_refusal_stop_rate,
                ))
            elif bad_rate > cfg.worker_refusal_warn_rate:
                triggers.append(GuardTrigger(
                    guard="worker_crash_guard",
                    severity="WARN",
                    message=(f"worker refusal+session_error rate {bad_rate:.2%} "
                             f"> {cfg.worker_refusal_warn_rate:.0%}"),
                    value=bad_rate,
                    threshold=cfg.worker_refusal_warn_rate,
                ))

        # --- 7. Unknown vocab / text fallback guard ---
        # In gateway.cpp a single refused unknown-text request increments both
        # unknown_text_fallbacks and refused_unknown_text; never double-count it.
        unknown_events = max(unknown_fallbacks, refused_unknown)
        metrics["unknown_text_events"] = unknown_events
        if unknown_events >= cfg.unknown_text_warn_count:
            unknown_rate = unknown_events / max(1, commits) if commits > 0 else 0.0
            metrics["unknown_text_rate"] = round(unknown_rate, 6)
            if commits >= cfg.worker_min_commits and unknown_rate > cfg.unknown_text_stop_rate:
                triggers.append(GuardTrigger(
                    guard="unknown_text_guard",
                    severity="STOP",
                    message=(f"unknown vocab/text fallback rate {unknown_rate:.2%} "
                             f"({unknown_events}/{commits}) > {cfg.unknown_text_stop_rate:.1%}"),
                    value=unknown_rate,
                    threshold=cfg.unknown_text_stop_rate,
                ))
            else:
                triggers.append(GuardTrigger(
                    guard="unknown_text_guard",
                    severity="WARN",
                    message=(f"observed {unknown_events} unknown vocab/text event(s) "
                             f"(fallbacks={unknown_fallbacks}, refused={refused_unknown})"),
                    value=unknown_events,
                    threshold=cfg.unknown_text_warn_count,
                ))
        corrupt_reports = (
            int(worker_stats.get("inference_reports_corrupt", 0) or 0)
            + int(worker_stats.get("env_reports_corrupt", 0) or 0)
        )
        if corrupt_reports > 0:
            metrics["corrupt_live_reports"] = corrupt_reports
            triggers.append(GuardTrigger(
                guard="report_corrupt_guard",
                severity="WARN",
                message=f"{corrupt_reports} live inference/env report JSON file(s) failed to parse",
                value=corrupt_reports,
                threshold=1,
            ))

    # --- 6. B2 save-start activity guard ---
    if (cfg.expect_save_starts
            and len(step_rows) >= cfg.save_start_min_step
            and len(control_eps) >= cfg.save_start_min_control_eps):
        sample = control_eps[-cfg.control_ep_window:]
        save_starts = sum(1 for e in sample if bool(e.get("save_start")))
        save_rate = save_starts / len(sample)
        metrics["control_save_start_rate"] = round(save_rate, 4)
        if save_starts == 0:
            triggers.append(GuardTrigger(
                guard="b2_save_freshness_guard",
                severity="WARN",
                message=(f"0 save_start episodes in last {len(sample)} control "
                         "episodes despite save pool being enabled"),
                value=0.0,
                threshold=0.01,
            ))

    verdict = "OK"
    if any(t.severity == "STOP" for t in triggers):
        verdict = "STOP"
    elif triggers:
        verdict = "WARN"
    return WatchHealthReport(verdict=verdict, triggers=triggers, metrics=metrics)


def _read_jsonl_detailed(
    path: Path,
    *,
    max_bytes: int = 8 * 1024 * 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read tail-bounded JSONL and report parse integrity (distinguishing a
    single trailing half-line during concurrent append from real corruption)."""
    info: dict[str, Any] = {
        "exists": False,
        "file_size": 0,
        "truncated_prefix": False,
        "raw_nonempty": 0,
        "parsed": 0,
        "corrupt_non_tail": 0,
        "corrupt_tail": 0,
        "corrupt": False,
    }
    if not path.exists():
        return [], info
    try:
        size = path.stat().st_size
        info["exists"] = True
        info["file_size"] = size
        if max_bytes > 0 and size > max_bytes:
            info["truncated_prefix"] = True
            with path.open("rb") as fh:
                fh.seek(size - max_bytes)
                raw = fh.read()
            nl = raw.find(b"\n")
            if nl >= 0:
                raw = raw[nl + 1:]
            text = raw.decode("utf-8", errors="replace")
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        info["exists"] = False
        return [], info

    nonempty = [ln.strip() for ln in text.splitlines() if ln.strip()]
    info["raw_nonempty"] = len(nonempty)
    out: list[dict[str, Any]] = []
    last_idx = len(nonempty) - 1
    for idx, line in enumerate(nonempty):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if idx == last_idx and not text.endswith("\n"):
                info["corrupt_tail"] += 1
            else:
                info["corrupt_non_tail"] += 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        else:
            info["corrupt_non_tail"] += 1
    info["parsed"] = len(out)
    info["corrupt"] = bool(
        (info["raw_nonempty"] > 0 and info["parsed"] == 0)
        or info["corrupt_non_tail"] > 0
    )
    return out, info


def _read_jsonl(path: Path, *, max_bytes: int = 8 * 1024 * 1024) -> tuple[list[dict[str, Any]], bool]:
    """Return ``(rows, exists_and_readable)`` with O(1) tail-bounded reads for huge logs."""
    rows, info = _read_jsonl_detailed(path, max_bytes=max_bytes)
    return rows, bool(info["exists"] and not info["corrupt"])


def _find_latest_greedy_before_tail(
    ep_paths: Sequence[Path],
    *,
    tail_bytes: int,
    min_timestamp_unix: float,
    block_bytes: int = 4 * 1024 * 1024,
) -> dict[str, Any] | None:
    """When high control-arm volume pushes greedy episodes out of the 8 MiB tail,
    scan backwards in bounded blocks until the latest greedy row or ``min_timestamp_unix``."""
    best: dict[str, Any] | None = None
    best_t = -math.inf
    for path in ep_paths:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size <= tail_bytes:
            continue
        end = size - tail_bytes
        try:
            with path.open("rb") as fh:
                while end > 0:
                    start = max(0, end - block_bytes)
                    fh.seek(start)
                    raw = fh.read(end - start)
                    if start > 0:
                        nl = raw.find(b"\n")
                        if nl >= 0:
                            raw = raw[nl + 1:]
                    lines = raw.decode("utf-8", errors="replace").splitlines()
                    earliest_block_t: float | None = None
                    found_in_block = False
                    for line in reversed(lines):
                        if '"greedy"' not in line and earliest_block_t is not None:
                            continue
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            obj = json.loads(s)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        t_val = obj.get("t")
                        if isinstance(t_val, (int, float)) and not isinstance(t_val, bool):
                            tf = float(t_val)
                            if earliest_block_t is None or tf < earliest_block_t:
                                earliest_block_t = tf
                        if str(obj.get("arm") or "").lower() == "greedy" and isinstance(t_val, (int, float)):
                            if float(t_val) > best_t:
                                best_t = float(t_val)
                                best = obj
                            found_in_block = True
                            break
                    if found_in_block:
                        break
                    if earliest_block_t is not None and earliest_block_t < min_timestamp_unix:
                        break
                    end = start
        except OSError:
            continue
    return best


def discover_episode_shards(run_dir: Path, primary_name: str = "rl6-episodes.jsonl") -> list[Path]:
    """Find ``rl6-episodes.jsonl`` and any multi-worker ``rl6-episodes-w*.jsonl`` shards."""
    stem = Path(primary_name).stem
    suffix = Path(primary_name).suffix or ".jsonl"
    found: list[Path] = []
    primary = run_dir / primary_name
    if primary.exists():
        found.append(primary)
    for shard in sorted(run_dir.glob(f"{stem}-w*{suffix}")):
        if shard not in found:
            found.append(shard)
    return found


def load_live_worker_stats(
    run_dir: Path,
    worker_stats_path: Path | None = None,
) -> dict[str, Any] | None:
    """Load worker/service counters from explicit JSON or live production reports.

    Reads ``rl6-worker-stats.json`` when explicitly supplied or present;
    otherwise aggregates the real live inference reports
    (``rl6-inference-stats*.json`` / ``rl6-inference-report*.json``) and
    per-env-node resource snapshots (``env-n*/rl6-env-resources.json``).
    """
    ws_path = worker_stats_path or (run_dir / "rl6-worker-stats.json")
    if ws_path.is_file():
        try:
            parsed = json.loads(ws_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return parsed
        except (OSError, json.JSONDecodeError):
            pass

    report_paths = sorted(run_dir.glob("rl6-inference-stats*.json"))
    if not report_paths:
        report_paths = sorted(run_dir.glob("rl6-inference-report*.json"))

    env_res_paths = sorted(run_dir.glob("env-n*/rl6-env-resources.json"))
    if not report_paths and not env_res_paths:
        return None

    agg: dict[str, Any] = {
        "source": "live_production_reports",
        "inference_reports_found": len(report_paths),
        "inference_reports_read": 0,
        "inference_reports_corrupt": 0,
        "env_resource_files_found": len(env_res_paths),
        "env_resource_files_read": 0,
        "env_reports_corrupt": 0,
        "commit_acks_ok": 0,
        "commit_acks_rejected": 0,
        "decides_received": 0,
        "decides_refused": 0,
        "protocol_errors": 0,
        "backpressure_events": 0,
        "unknown_text_fallbacks": 0,
        "refused_unknown_text": 0,
        "session_errors": 0,
        "oom_kills": 0,
        "worker_failures": 0,
        "worker_failed_slots": 0,
        "worker_recycles": 0,
    }

    for path in report_paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            agg["inference_reports_corrupt"] += 1
            continue
        if not isinstance(raw, dict):
            agg["inference_reports_corrupt"] += 1
            continue
        agg["inference_reports_read"] += 1
        backend = raw.get("backend") if isinstance(raw.get("backend"), dict) else {}
        runtime = raw.get("runtime") if isinstance(raw.get("runtime"), dict) else {}

        def _pick(*names: str) -> int:
            for src in (raw, backend, runtime):
                for key in names:
                    val = src.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        return int(val)
            return 0

        agg["commit_acks_ok"] += _pick("commit_acks_delivered", "commits_acked", "commit_acks_ok")
        rejected = _pick("commit_acks_rejected")
        agg["commit_acks_rejected"] += rejected
        agg["decides_received"] += _pick("decides_received")
        agg["decides_refused"] += _pick("decides_refused")
        proto_err = _pick("protocol_errors", "refused_protocol")
        agg["protocol_errors"] += proto_err
        agg["backpressure_events"] += _pick("backpressure_events", "refused_backpressure")
        agg["unknown_text_fallbacks"] += _pick("unknown_text_fallbacks")
        agg["refused_unknown_text"] += _pick("refused_unknown_text")
        sess_err = _pick("session_errors")
        agg["session_errors"] += sess_err if sess_err > 0 else (proto_err + rejected)

    for path in env_res_paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            agg["env_reports_corrupt"] += 1
            continue
        if not isinstance(raw, dict):
            agg["env_reports_corrupt"] += 1
            continue
        agg["env_resource_files_read"] += 1
        slots = raw.get("worker_slots")
        if isinstance(slots, dict):
            agg["oom_kills"] += int(slots.get("sigkills", 0) or 0)
            agg["worker_failures"] += int(slots.get("failures", 0) or 0)
            agg["worker_failed_slots"] += int(slots.get("failed_slots", 0) or 0)
            agg["worker_recycles"] += int(slots.get("recycles", 0) or 0)

    valid_any = (agg["inference_reports_read"] > 0 or agg["env_resource_files_read"] > 0)
    corrupt_any = (agg["inference_reports_corrupt"] > 0 or agg["env_reports_corrupt"] > 0)
    if not valid_any and not corrupt_any:
        return None
    agg["worker_stats_valid"] = valid_any
    return agg


def evaluate_run_directory(
    run_dir: Path,
    config: WatchGuardConfig | None = None,
    *,
    now_epoch_seconds: float | None = None,
    worker_stats_path: Path | None = None,
    enforce_stop: bool = False,
) -> WatchHealthReport:
    """Evaluate a live RL6 run directory (merging all episode shards) and optionally write ``STOP``."""
    cfg = config or WatchGuardConfig()
    ref_now = float(now_epoch_seconds) if now_epoch_seconds is not None else time.time()
    tail_bytes = 8 * 1024 * 1024
    missing: list[str] = []
    steps_path = run_dir / "rl6-steps-rank0.jsonl"
    steps, steps_info = _read_jsonl_detailed(steps_path, max_bytes=tail_bytes)
    if not steps_info["exists"]:
        missing.append(str(steps_path))
    elif steps_info["corrupt"]:
        missing.append(f"corrupt:{steps_path}")

    ep_paths = discover_episode_shards(run_dir)
    episodes: list[dict[str, Any]] = []
    any_ep_truncated = False
    if not ep_paths:
        missing.append(str(run_dir / "rl6-episodes*.jsonl"))
    else:
        for ep_path in ep_paths:
            rows, ep_info = _read_jsonl_detailed(ep_path, max_bytes=tail_bytes)
            if ep_info["corrupt"]:
                missing.append(f"corrupt:{ep_path}")
            elif ep_info["exists"]:
                episodes.extend(rows)
                if ep_info["truncated_prefix"]:
                    any_ep_truncated = True
        if any_ep_truncated and cfg.expect_greedy:
            has_greedy = any(str(e.get("arm") or "").lower() == "greedy" for e in episodes)
            if not has_greedy:
                min_t = ref_now - max(cfg.greedy_stall_stop_seconds, cfg.greedy_stall_warn_seconds) - 60.0
                older_greedy = _find_latest_greedy_before_tail(
                    ep_paths, tail_bytes=tail_bytes, min_timestamp_unix=min_t)
                if older_greedy is not None:
                    episodes.append(older_greedy)
        episodes.sort(key=lambda r: float(r.get("t", 0.0)) if isinstance(r.get("t"), (int, float)) else 0.0)

    worker_stats = load_live_worker_stats(run_dir, worker_stats_path=worker_stats_path)

    report = evaluate_training_health(
        steps, episodes, worker_stats, cfg,
        now_epoch_seconds=ref_now,
        missing_inputs=missing,
    )
    try:
        latest_tmp = run_dir / f".rl6-watch-guard.{os.getpid()}.tmp"
        latest_tmp.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(latest_tmp, run_dir / "rl6-watch-guard-latest.json")
    except OSError:
        pass
    if enforce_stop and report.verdict == "STOP":
        write_stop_sentinel(run_dir, report)
    return report


def write_stop_sentinel(run_dir: Path, report: WatchHealthReport) -> Path:
    """Atomically write ``run_dir/STOP`` (no-clobber) in ``supervise.py`` format."""
    target = run_dir / "STOP"
    if target.exists():
        return target
    stop_reasons = [t.message for t in report.triggers if t.severity == "STOP"]
    summary = "; ".join(stop_reasons) if stop_reasons else "behavioral_guard_stop"
    body = f"service stop: rl6_watch_guard: {summary}\n"
    tmp = run_dir / f".STOP.guard.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
        try:
            os.link(tmp, target)
        except FileExistsError:
            pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RL6 behavioral stop-guards.")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Live RL6 run directory (auto-merges rl6-episodes*.jsonl)")
    parser.add_argument("--steps-jsonl", type=Path, default=None)
    parser.add_argument("--episodes-jsonl", type=Path, action="append", default=None)
    parser.add_argument("--worker-stats-json", type=Path, default=None)
    parser.add_argument("--expect-save-starts", action="store_true")
    parser.add_argument("--no-expect-greedy", action="store_true")
    parser.add_argument("--greedy-stall-stop-s", type=float, default=1200.0)
    parser.add_argument("--dual-stall-stop-s", type=float, default=600.0)
    parser.add_argument("--now-unix", type=float, default=None)
    parser.add_argument("--enforce-stop", action="store_true",
                        help="Atomically write STOP into --run-dir when verdict == STOP")
    args = parser.parse_args(argv)

    cfg = WatchGuardConfig(
        expect_greedy=not args.no_expect_greedy,
        expect_save_starts=args.expect_save_starts,
        greedy_stall_stop_seconds=args.greedy_stall_stop_s,
        greedy_stall_warn_seconds=min(600.0, args.greedy_stall_stop_s * 0.5),
        dual_stall_stop_seconds=args.dual_stall_stop_s,
    )

    if args.run_dir is not None:
        report = evaluate_run_directory(
            args.run_dir,
            cfg,
            now_epoch_seconds=args.now_unix,
            worker_stats_path=args.worker_stats_json,
            enforce_stop=args.enforce_stop,
        )
    else:
        if args.steps_jsonl is None or not args.episodes_jsonl:
            parser.error("provide either --run-dir or both --steps-jsonl and --episodes-jsonl")
        missing: list[str] = []
        steps, steps_ok = _read_jsonl(args.steps_jsonl)
        if not steps_ok:
            missing.append(str(args.steps_jsonl))
        episodes: list[dict[str, Any]] = []
        for ep_path in args.episodes_jsonl:
            rows, ok = _read_jsonl(ep_path)
            if not ok:
                missing.append(str(ep_path))
            else:
                episodes.extend(rows)
        worker_stats: dict[str, Any] | None = None
        if args.worker_stats_json is not None:
            if args.worker_stats_json.is_file():
                worker_stats = json.loads(args.worker_stats_json.read_text(encoding="utf-8"))
            else:
                missing.append(str(args.worker_stats_json))
        report = evaluate_training_health(
            steps, episodes, worker_stats, cfg,
            now_epoch_seconds=args.now_unix,
            missing_inputs=missing,
        )

    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    if report.verdict == "STOP":
        return 2
    if report.verdict == "DATA_MISSING":
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
