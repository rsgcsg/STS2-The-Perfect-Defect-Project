#!/usr/bin/env python3
"""One run profile for the fast chain: every knob one line (value, default, why, measured).

The chain launcher (`launch.py`), the job scripts (through `job-env.sh` and
`effective-profile.json` in the run directory) and offline benches read this same
file. A bench reads it with `run_profile.py show --profile P --format env|json`.

Profile file (TOML):

    schema = "spireagent/friday-fastchain-profile-1"
    [knobs]
    source_gb = { value = 36, default = 10, why = "...", measured = "c3c31, c2d-c3s2" }

Every knob in `KNOBS` must be present, typed and documented; unknown knobs are refused.
An overlay profile adds `base = "other.toml"` (relative to its own directory) and lists
only the knobs it changes, each with all four fields; the base supplies the rest.
`rl5-long-run-1.toml` builds on `rl5-fastchain.toml` this way, its short hardware check
on it, so the three cannot drift apart.
A site profile (cluster paths, partitions, node names) is a separate file whose real
values stay out of the public repository (`site.example.toml` documents the keys).

    run_profile.py show --profile P [--set name=value ...] [--format json|env]
    run_profile.py check --profile P [--site S]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learner_config import DECLARABLE, declared_knob_problems

# evaluate.CLOSE_RESERVE_SECONDS (a test keeps them equal): wall kept after the last game start
EVAL_CLOSE_RESERVE_SECONDS = 900

SCHEMA = "spireagent/friday-fastchain-profile-1"
SITE_SCHEMA = "spireagent/friday-fastchain-site-1"
FIELDS = ("value", "default", "why", "measured")
RL6_SCHEMA = "spireagent/friday-fastchain-rl6-profile-1"
RL6_ENTRIES = ("ppo", "distill", "distill_5m", "distill_then_ppo")
RL6_DEFAULT_VOCAB = "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"


def _int(low: int = 0, high: int | None = None) -> Callable[[Any], str | None]:
    def check(value: Any) -> str | None:
        if type(value) is not int or value < low or (high is not None and value > high):
            return f"int in [{low}, {high if high is not None else 'inf'}]"
        return None
    return check


def _num(low: float = 0.0, high: float | None = None) -> Callable[[Any], str | None]:
    def check(value: Any) -> str | None:
        if (type(value) not in (int, float) or not math.isfinite(value) or value < low
                or (high is not None and value > high)):
            return f"finite number in [{low}, {high if high is not None else 'inf'}]"
        return None
    return check


def _bool(value: Any) -> str | None:
    return None if type(value) is bool else "bool"


def _str(value: Any) -> str | None:
    return None if isinstance(value, str) else "string"


def _choice(*options: str) -> Callable[[Any], str | None]:
    def check(value: Any) -> str | None:
        return None if value in options else f"one of {options}"
    return check


def _strs(value: Any) -> str | None:
    ok = isinstance(value, list) and all(isinstance(item, str) for item in value)
    return None if ok else "list of strings"


def _rolling_games(value: Any) -> str | None:
    """Readout rolling windows in complete games: 1-4 distinct ints in [10, 100000]; the
    first is the headline window, the rest are shown beside it (#556)."""
    ok = (isinstance(value, list) and 1 <= len(value) <= 4 and len(set(value)) == len(value)
          and all(type(n) is int and 10 <= n <= 100_000 for n in value))
    return None if ok else "list of 1-4 distinct ints in [10, 100000]"


def _table_of(check: Callable[[Any], str | None], keys: frozenset[str] | None = None,
              what: str = "values") -> Callable[[Any], str | None]:
    """A table whose every value passes `check` (and, with `keys`, only those keys)."""
    def inner(value: Any) -> str | None:
        if not isinstance(value, dict):
            return f"table of {what}"
        bad = sorted(set(value) - keys) if keys is not None else []
        if bad:
            return f"table with keys from {sorted(keys)} (unknown: {bad})"
        for key, item in value.items():
            if check(item) is not None:
                return f"table of {what} ({key}: {check(item)})"
        return None
    return inner


def _str_or_empty(value: Any) -> str | None:
    return None if isinstance(value, str) else "string (empty = the tool's default)"


def _ascension_mix(value: Any) -> str | None:
    """{"level": weight}: levels 0-10, weights >= 0 summing to 1 (#530 S-1)."""
    if not isinstance(value, dict) or not value:
        return "table ascension level (0-10) -> weight"
    for key, weight in value.items():
        if not (key.isdigit() and 0 <= int(key) <= 10 and str(int(key)) == key):
            return f"table ascension level (0-10) -> weight (bad level {key!r})"
        if type(weight) not in (int, float) or not 0 <= weight <= 1:
            return f"table ascension level -> weight in [0, 1] (bad weight {weight!r})"
    if abs(sum(value.values()) - 1) > 1e-9:
        return f"weights summing to 1 (sum {sum(value.values())})"
    return None


def ascension_plan(mix: dict[str, float], drivers: int) -> list[int]:
    """Per-driver ascension levels by largest remainder (ties: lower level first)."""
    quotas = {int(level): weight * drivers for level, weight in mix.items()}
    counts = {level: int(quota) for level, quota in quotas.items()}
    rest = sorted(quotas, key=lambda level: (-(quotas[level] - counts[level]), level))
    for level in rest[:drivers - sum(counts.values())]:
        counts[level] += 1
    return [level for level in sorted(counts) for _ in range(counts[level])]


ARM_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")  # rl-inference-4 sampling.arm_id
TEMPERATURE_FLOOR = 0.25  # rl-inference-4 envelope; the run's floor is sampling_temperature_min


GREEDY_TEMPERATURE = 0  # = stpd.p1.sampling.GREEDY_TEMPERATURE: the first highest score
# Optional per-arm keys (user 2026-11-24), never sent to the fast env: `learn_policy`
# (default true; false = an observation cell, learner `segments.observe_arms`) and
# `new_runs_only` (default false; true = the arm's drivers never open from a save, whatever
# `save_starts.share`).
ARM_OPTIONS = frozenset({"learn_policy", "new_runs_only"})


def _class_policy(value: Any) -> str | None:
    """rl-inference-4 class policy: temperature in [0.25, 3] or exactly 0 (greedy),
    uniform_mix in [0, 0.1] (the run's own minimum `sampling_temperature_min` is a cross
    check; it does not apply to greedy)."""
    if not isinstance(value, dict) or set(value) != {"temperature", "uniform_mix"}:
        return "exactly {temperature, uniform_mix}"
    t, mix = value["temperature"], value["uniform_mix"]
    if type(t) not in (int, float) or not (t == GREEDY_TEMPERATURE or TEMPERATURE_FLOOR <= t <= 3):
        return f"temperature in [{TEMPERATURE_FLOOR}, 3] or 0 = greedy (got {t!r})"
    if type(mix) not in (int, float) or not 0 <= mix <= 0.1:
        return f"uniform_mix in [0, 0.1] (got {mix!r})"
    return None


def _exploration_ladder(value: Any) -> str | None:
    """{arm: {share, combat: {temperature, uniform_mix}, noncombat: {...}}, optional
    learn_policy / new_runs_only booleans (`ARM_OPTIONS`)}, shares sum 1."""
    if not isinstance(value, dict) or not value:
        return "table arm -> {share, combat, noncombat}"
    for arm, spec in value.items():
        if not ARM_ID.match(arm):
            return f"arm names as rl-inference-4 arm_id (bad arm {arm!r})"
        if (not isinstance(spec, dict) or not {"share", "combat", "noncombat"} <= set(spec)
                or set(spec) - {"share", "combat", "noncombat"} - ARM_OPTIONS):
            return (f"arm {arm}: exactly {{share, combat, noncombat}} plus optional "
                    f"{sorted(ARM_OPTIONS)}")
        for key in ARM_OPTIONS & set(spec):
            if type(spec[key]) is not bool:
                return f"arm {arm}: {key} true or false (got {spec[key]!r})"
        if type(spec["share"]) not in (int, float) or not 0 <= spec["share"] <= 1:
            return f"arm {arm}: share in [0, 1] (got {spec['share']!r})"
        for name in ("combat", "noncombat"):
            error = _class_policy(spec[name])
            if error:
                return f"arm {arm}.{name}: {error}"
    total = sum(spec["share"] for spec in value.values())
    if abs(total - 1) > 1e-9:
        return f"arm shares summing to 1 (sum {total})"
    return None


def exploration_plan(ladder: dict[str, Any], first: int, count: int) -> list[str]:
    """Arms of the env drivers numbered first .. first+count-1 across the run.

    Smooth weighted round robin over the run-wide driver number (ties: arm name), so
    every prefix of drivers holds each arm's share to within one driver: a node that
    never joins does not skew the ladder. One arm per driver because the fast env takes
    one `inference.sampling` per process (Ape-X style per-actor arms).
    """
    arms = sorted(ladder)
    weight = {arm: round(ladder[arm]["share"] * 10**9) for arm in arms}  # exact integers
    total = sum(weight.values())
    current = dict.fromkeys(arms, 0)
    out = []
    for _ in range(first + count):
        for arm in arms:
            current[arm] += weight[arm]
        pick = max(arms, key=lambda arm: (current[arm], -arms.index(arm)))
        current[pick] -= total
        out.append(pick)
    return out[first:]


SAVE_STARTS_KEYS = frozenset({"share", "random_saves", "act_weights", "died_later_weight",
                              "uses_per_save", "pool_gb"})


# Optional (absent = as before), recipe A (tickets.mjs, its defaults): act_floor (0 = off),
# act_target ("fixed"), act_target_min_games (30), act_target_read_seconds (60), greedy_saves
# (false), greedy_save_share (0 = off), greedy_import_seconds (60).
SAVE_STARTS_OPTIONAL_CHECKS: dict[str, Callable[[Any], str | None]] = {
    "act_floor": _num(0, 1 / 3), "act_target": _choice("fixed", "greedy_cell"),
    "act_target_min_games": _int(1, 10**6), "act_target_read_seconds": _num(1, 3600),
    "greedy_saves": _bool, "greedy_save_share": _num(0, 1), "greedy_import_seconds": _num(1, 3600),
    "problem_act_mode": _choice("target", "natural"), "greedy_problem_share": _num(0, 1)}
SAVE_STARTS_OPTIONAL = frozenset(SAVE_STARTS_OPTIONAL_CHECKS)


def _save_starts(value: Any) -> str | None:
    """RL5-METHODS B: tickets.mjs parses the same table (share 0 = no save starts)."""
    if (not isinstance(value, dict) or not set(value) >= SAVE_STARTS_KEYS
            or set(value) - SAVE_STARTS_KEYS - SAVE_STARTS_OPTIONAL):
        return (f"table with exactly {sorted(SAVE_STARTS_KEYS)} plus optional "
                f"{sorted(SAVE_STARTS_OPTIONAL)}")
    for key, check in SAVE_STARTS_OPTIONAL_CHECKS.items():
        error = check(value[key]) if key in value else None
        if error:
            return f"{key}: {error}"
    for key, check in (("share", _num(0, 1)), ("random_saves", _int(0, 44)),
                       ("died_later_weight", _num(0, 1)), ("uses_per_save", _int(1, 1024)),
                       ("pool_gb", _num(0.001, 1000))):
        error = check(value[key])
        if error:
            return f"{key}: {error}"
    weights = value["act_weights"]
    if (not isinstance(weights, list) or len(weights) != 3
            or any(_num(0, 1e6)(w) for w in weights) or not sum(weights) > 0):
        return "act_weights: three numbers >= 0 (acts 1-3), not all 0"
    return None


# The assembler's segment format (#530 S-1: 3 carries the ascension level; W2: 4 adds
# group_id, ticket and the per-combat HP score column). Both carry the level.
SEGMENT_FORMAT_3 = "stpd/rl-fast-segment-3"
SEGMENT_FORMAT_4 = "stpd/rl-fast-segment-4"
# RL5-METHODS A2: the format-4 HP-change weight per combat type (fast_assembly.hp_weights).
HP_COMBAT_TYPES = ("normal", "elite", "boss")
# Ticket H: how the per-combat HP score treats potions (fast_assembly.HP_POTION_MODES).
HP_POTION_MODES = ("points", "value_head", "value_head_neutral", "plain")  # #608; plain: recipe A
# Ticket K: which policy rows the learner's KL stop measures (stpd.rl.loss.KL_STOP_SCOPES).
KL_STOP_SCOPES = ("all", "control")
# Owner 11-19: which policy a row updates (stpd.rl.loss.ARM_POLICY_UPDATES).
ARM_POLICY_UPDATES = ("normal", "own")


def _hp_combat_weights(value: Any) -> str | None:
    if not isinstance(value, dict) or set(value) != set(HP_COMBAT_TYPES):
        return f"table with exactly the keys {list(HP_COMBAT_TYPES)}"
    return _table_of(_num(0))(value)


def _declared_changes(value: Any) -> str | None:
    """RL5-METHODS C: {} (nothing declared) or {checkpoint = CP id, changes = {key = {old,
    new}}} with keys from learner_config.DECLARABLE, scalar values and old != new."""
    if value == {}:
        return None
    if (not isinstance(value, dict) or set(value) != {"checkpoint", "changes"}
            or not isinstance(value["checkpoint"], str) or not value["checkpoint"]
            or not isinstance(value["changes"], dict) or not value["changes"]):
        return ("{} or { checkpoint = CP id, changes = { key = { old = .., new = .. } } } "
                "with at least one change")
    for key, change in value["changes"].items():
        if key not in DECLARABLE and key != "segments.lr_warmup_steps":
            return f"changes key {key!r} not declarable (allowed: {', '.join(DECLARABLE)})"
        lists = key == "segments.observe_arms"  # the one list-valued declarable key
        if (not isinstance(change, dict) or set(change) != {"old", "new"}
                or any(not (type(change[k]) in (bool, int, float, str)
                            or (lists and isinstance(change[k], list)
                                and all(type(arm) is str for arm in change[k])))
                       for k in change)):
            return (f"changes.{key}: exactly old and new, each a number or string"
                    + (" (lists of arm ids for segments.observe_arms)" if lists else ""))
        if change["old"] == change["new"] and type(change["old"]) is type(change["new"]):
            return f"changes.{key}: old and new are both {change['old']!r} (nothing changes)"
    return None


def cross_problems(values: dict[str, Any]) -> list[str]:
    """Relations between knobs (a profile that breaks one is refused)."""
    out = declared_knob_problems(values)
    if values["disk_stop_free_pct"] >= values["disk_warn_free_pct"]:
        out.append(f"disk_stop_free_pct {values['disk_stop_free_pct']} must be below "
                   f"disk_warn_free_pct {values['disk_warn_free_pct']}")
    if values["checkpoint_keep_newest"] == 1:
        out.append("checkpoint_keep_newest is 0 (keep every CP) or >= 2: the newest is the "
                   "resume CP, the one before covers an evaluation's claim (cp_retention.py)")
    floor = values["eval_episode_seconds"] + EVAL_CLOSE_RESERVE_SECONDS
    if values["eval_wall_seconds"] and values["eval_wall_seconds"] <= floor:
        out.append(f"eval_wall_seconds {values['eval_wall_seconds']} is 0 (planned) or above "
                   f"eval_episode_seconds + {EVAL_CLOSE_RESERVE_SECONDS} ({floor}): no game "
                   "could start (start window = wall - cap - reserve)")
    if values["eval_a10_enabled"] and not values["eval_a10_suite"]:
        out.append("eval_a10_enabled needs eval_a10_suite (the A10 suite id, #530 S-2)")
    if (any(w != 1 for w in values["hp_combat_weights"].values())
            and values["segment_format"] != SEGMENT_FORMAT_4):
        out.append("hp_combat_weights other than 1 / 1 / 1 need segment_format "
                   f"{SEGMENT_FORMAT_4} (the per-combat HP score)")
    if values["hp_potion_mode"] != "points" and values["segment_format"] != SEGMENT_FORMAT_4:
        out.append(f"hp_potion_mode {values['hp_potion_mode']!r} needs segment_format "
                   f"{SEGMENT_FORMAT_4} (the per-combat HP score)")
    if values["replay_k"] > values["env_slots"]:
        out.append(f"replay_k {values['replay_k']} must not exceed env_slots "
                   f"{values['env_slots']} (the K games of one start share one driver, I6)")
    if values["sgd_gc_refreeze_objects"] != 200_000 and not values["sgd_gc_freeze"]:
        out.append("sgd_gc_refreeze_objects other than 200000 needs sgd_gc_freeze")
    saves = values["save_starts"]
    if saves.get("act_target", "fixed") != "fixed" or saves.get("greedy_saves") \
            or saves.get("greedy_save_share") or saves.get("greedy_problem_share"):
        if not saves["share"] or not any(spec.get("new_runs_only") is True
                                         for spec in values["exploration_ladder"].values()):
            out.append("save_starts act_target greedy_cell / greedy_saves / greedy_save_share "
                       "need save_starts.share > 0 and an exploration arm with new_runs_only "
                       "(the greedy cell, tickets.mjs)")
        if (saves.get("greedy_save_share") or saves.get("greedy_problem_share")) \
                and not saves.get("greedy_saves"):
            out.append("save_starts.greedy_save_share / greedy_problem_share > 0 needs "
                       "greedy_saves = true (no greedy save would exist to draw)")
    if values["kl_stop_scope"] == "control":
        control = values["exploration_ladder"].get("control")
        if not control or not control["share"]:
            out.append('kl_stop_scope "control" needs an exploration_ladder arm named '
                       "control with share > 0 (the KL stop measures that arm's rows only)")
        elif any(control[name] != {"temperature": 1, "uniform_mix": 0}
                 for name in ("combat", "noncombat")):
            out.append('kl_stop_scope "control" needs the control arm unaltered (combat and '
                       "noncombat temperature 1, uniform_mix 0): its rows are the stop basis")
    scope = (values["declared_changes"].get("changes") or {}).get("segments.kl_stop_scope")
    if scope and scope["new"] != values["kl_stop_scope"]:
        out.append(f"declared_changes segments.kl_stop_scope new {scope['new']!r} needs the "
                   f"kl_stop_scope knob at the same value (have {values['kl_stop_scope']!r})")
    value_config = (values["declared_changes"].get("changes") or {}).get(
        "segments.value_config_input")
    if value_config and value_config["new"] != values["value_config_input"]:
        out.append("declared_changes segments.value_config_input new "
                   f"{value_config['new']!r} needs the value_config_input knob at the same "
                   f"value (have {values['value_config_input']!r})")
    policy = (values["declared_changes"].get("changes") or {}).get("loss.arm_policy_update")
    if policy and policy["new"] != values["arm_policy_update"]:
        out.append("declared_changes loss.arm_policy_update new "
                   f"{policy['new']!r} needs the arm_policy_update knob at the same "
                   f"value (have {values['arm_policy_update']!r})")
    observe = sorted(arm for arm, spec in values["exploration_ladder"].items()
                     if spec.get("learn_policy") is False)
    declared = (values["declared_changes"].get("changes") or {}).get("segments.observe_arms")
    if declared and declared["new"] != observe:
        out.append(f"declared_changes segments.observe_arms new {declared['new']!r} needs the "
                   f"ladder's learn_policy = false arms to be the same (have {observe!r})")
    if values["kl_stop_scope"] == "control" and "control" in observe:
        out.append('kl_stop_scope "control" needs the control arm to learn its policy '
                   "(learn_policy = false leaves the KL stop no rows)")
    if values["eval_only"]:
        out += eval_only_problems(values)
    elif observe and len(observe) == len(values["exploration_ladder"]):
        out.append("exploration_ladder: every arm has learn_policy = false (no policy rows)")
    if values.get("eval_use_ema") and not values["eval_only"]:
        out.append("eval_use_ema needs eval_only = true")
    if values.get("resume_from_ema"):
        if values["eval_only"]:
            out.append("resume_from_ema cannot be combined with eval_only = true")
        elif not values["declared_changes"]:
            out.append("resume_from_ema needs declared_changes naming the starting CP")
    low = values["sampling_temperature_min"]
    for arm, spec in sorted(values["exploration_ladder"].items()):
        greedy = [name for name in ("combat", "noncombat")
                  if spec[name]["temperature"] == GREEDY_TEMPERATURE]
        if greedy and spec.get("learn_policy", True):
            out.append(f"exploration_ladder arm {arm}: a greedy class ({', '.join(greedy)}, "
                       "temperature 0) records a one-hot q: the arm needs learn_policy = false")
        for name in ("combat", "noncombat"):
            if name in greedy:
                continue
            if spec[name]["temperature"] < low:
                out.append(f"exploration_ladder arm {arm}.{name}: temperature "
                           f"{spec[name]['temperature']} below sampling_temperature_min {low}")
    return out


def eval_only_problems(values: dict[str, Any]) -> list[str]:
    """eval_only: every arm greedy on new runs, one game per seed, one generation."""
    out = [f"eval_only: arm {arm} needs temperature 0, learn_policy = false, new_runs_only"
           for arm, spec in sorted(values["exploration_ladder"].items()) if spec["share"] and not (
               spec.get("learn_policy") is False and spec.get("new_runs_only") is True
               and {spec["combat"]["temperature"], spec["noncombat"]["temperature"]}
               == {GREEDY_TEMPERATURE})]
    out += [f"eval_only needs {knob} = {want} (have {values[knob]})" for knob, want in (
        ("replay_k", 1), ("r7_games_per_hour", 0), ("resume_max_total", 0)) if values[knob] != want]
    if values["save_starts"]["share"] or not values["eval_suite"]:
        out.append("eval_only needs save_starts.share = 0 and eval_suite (the frozen list)")
    return out


def _any_of(*checks: Callable[[Any], str | None]) -> Callable[[Any], str | None]:
    def check(value: Any) -> str | None:
        errors = [c(value) for c in checks]
        return None if None in errors else " or ".join(e for e in errors if e)
    return check


def _zero(value: Any) -> str | None:
    return None if type(value) in (int, float) and value == 0 else "0 (unset)"


def _service_kwarg(value: Any) -> str | None:
    """FastInferenceService keyword values are scalars (bool/int/finite float/str)."""
    if type(value) in (bool, str, int):
        return None
    return None if type(value) is float and math.isfinite(value) else "bool/int/finite/str"


# FastInferenceService keywords a profile may pass (the rest are set by roles.py; the
# assembler's format is the `segment_format` knob).
SERVICE_KWARGS = frozenset((
    "in_flight", "job_parts", "join_workers", "arena_row_bytes", "device_threads", "bf16",
    "part_rows", "device_rows", "trace", "audit_fraction", "kernels", "exit_grace_seconds"))
# env_driver.mjs memo layers: int = check interval, bool = layer on.
ENV_MEMO_KEYS = frozenset(("projection", "receipt", "reduce", "deck", "hud"))


def _per_cards(check: Callable[[Any], str | None]) -> Callable[[Any], str | None]:
    """A table keyed by card count ("1", "2", ...)."""
    def inner(value: Any) -> str | None:
        if not isinstance(value, dict) or not value:
            return "table keyed by card count"
        for key, item in value.items():
            if not key.isdigit() or int(key) < 1 or check(item) is not None:
                return f"table keyed by card count of {check(item) or 'valid values'}"
        return None
    return inner


def _prep_groups(value: Any) -> str | None:
    need = {"type": str, "nodes": int, "cpus": int, "mem_g": int, "workers": int}
    if not isinstance(value, list):
        return "list of prep host groups"
    for group in value:
        if (not isinstance(group, dict) or set(group) != set(need)
                or any(type(group[key]) is not kind for key, kind in need.items())
                or group["nodes"] < 0 or group["cpus"] < 1 or group["workers"] < 1):
            return f"each group exactly {sorted(need)}"
    return None


def _capacity(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "table card type -> {inference, training} rows/h"
    for item in value.values():
        if (not isinstance(item, dict) or set(item) != {"inference", "training"}
                or any(type(v) is not int or v <= 0 for v in item.values())):
            return "table card type -> {inference, training} rows/h"
    return None


# name -> validator. Grouped by role; the profile file carries the why and the run.
KNOBS: dict[str, Callable[[Any], str | None]] = {
    # learner data plane
    "source_gb": _int(1, 512),
    "source_slots": _int(1),
    "prepared_batches": _int(1, 256),
    "prepared_gib": _num(1, 512),
    "prepared_batch_expected_max_gb": _num(0.01, 64),
    "preparation_workers": _int(1, 128),
    "assembly_workers": _int(1, 128),
    "dispatch_workers": _int(1, 64),
    "prepare_slots": _int(1),
    "capacity_rows": _int(1),
    "wal_max_gib": _int(1, 512),
    "learner_local_keep_models": _int(0, 100000),
    "learner_local_keep_checkpoints": _int(0, 10000),
    "lanes": _int(1, 64),
    "sgd_start_seconds": _num(1),
    "checkpoint_seconds": _num(0),
    "shards": _int(0, 64),
    "sgd_threads_single": _int(1, 64),
    "sgd_threads_per_rank": _int(1, 64),
    "sgd_cpus": _int(1, 256),
    "data_parallel_timeout_seconds": _int(10, 3600),
    "levers": _bool,
    "prepared_kernels": _str,
    "prepared_bucket_rows": _int(1),
    "learner_alloc_conf": _str,
    "prefetch_referenced_only": _bool,
    "fast_batched_apply": _bool,
    "fast_verify_workers": _int(0, 64),
    "lock_timing": _bool,
    "persistent_pools": _bool,
    "ahead_while_waiting": _bool,
    "sgd_stage_thread": _bool,
    "fast_verify_arena_slots": _int(1, 4096),
    "fast_verify_slot_bytes": _int(4096),
    "sgd_stage_stream_reuse": _bool,
    "sgd_stage_lean_tree": _bool,
    "sgd_verify_split": _bool,
    "sgd_verify_threads": _int(1, 32),
    "sgd_switch_interval_seconds": _any_of(_zero, _num(1e-5, 0.1)),
    "diagnostics_every": _int(1),
    "shards_adopt_unsharded_checkpoint": _bool,
    "producer_identity": _choice("checkout", "placeholder"),
    "max_versions": _int(1),
    "frozen_learner_config": _str,
    "compile_warmup": _bool,
    "compile_recompile_limit": _int(8, 64),
    "sgd_gc_freeze": _bool,
    "sgd_gc_refreeze_objects": _int(1),
    "sgd_step_probe": _bool,
    "sgd_async_snapshot": _bool,
    # remote prepare
    "remote_prepare": _bool,
    "remote_prepare_connections": _int(1, 1024),
    "remote_prepare_codec": _choice("lz4", "none"),
    "remote_prepare_client_processes": _int(0, 64),
    "remote_prepare_timeout_seconds": _num(1),
    "remote_prepare_wait_seconds": _num(1),
    # the launcher cancels the run when a prep host is still PENDING after this long ...
    "prep_pending_max_seconds": _int(60),
    # ... and when the GPU job has not started this long after the first prep host did
    # (added to the prep job time: a host must outlive the GPU job it waited for)
    "prep_lead_seconds": _int(60),
    "prep_groups": _prep_groups,
    "prep_host_inflight_gb": _num(0),
    "prep_scratch_min_free": _bool,
    # inference services
    "services": _int(1, 64),
    "service_kwargs": _table_of(_service_kwarg, SERVICE_KWARGS, "service keywords"),
    # c_hp > 0 (the gate's loss.hp_advantage_coef) needs 4: preflight check_hp_score
    "segment_format": _choice(SEGMENT_FORMAT_3, SEGMENT_FORMAT_4),
    "hp_combat_weights": _hp_combat_weights,
    "hp_potion_mode": _choice(*HP_POTION_MODES),
    # RL5-METHODS K: the learner's segments.kl_stop_scope / lr_warmup_steps (learner_config)
    "kl_stop_scope": _choice(*KL_STOP_SCOPES),
    "lr_warmup_steps": _int(0, 1_000_000),
    # the learner's segments.combat_end_kappa (combat-end settlement; learner_config)
    "combat_end_kappa": _num(0, 1),
    "advantage_norm": _choice("joint", "by_combat"),
    # the learner's segments.value_config_input (owner 11-19; learner_config)
    "value_config_input": _bool,
    # the learner's loss.arm_policy_update (owner 11-19; learner_config)
    "arm_policy_update": _choice(*ARM_POLICY_UPDATES),
    # #632: the action score head in FP32 under BF16, learner (performance) and services
    "score_head_fp32": _bool,
    # RL5-METHODS C: declared recipe changes at a continuation from a CP (learner_config)
    "declared_changes": _declared_changes,
    # WSD cooling warm-start from the declared CP's EMA weights (fresh Adam + anchored warmup)
    "resume_from_ema": _bool,
    "service_window_ms": _num(0),
    "service_compile": _bool,
    "service_prepare_workers": _int(1, 64),
    "service_max_rows": _int(1),
    "service_max_job_rows": _int(1),
    "mu_poll_seconds": _num(0.1),
    "handoff_write_workers": _int(1, 64),
    "drain_seconds": _num(0),
    "env_drain_seconds": _num(0),
    "stall_dump_seconds": _num(1),
    # GPU job resources and guards
    "service_cores": _int(1, 512),
    "rank_cores": _int(1, 512),
    "job_mem_g": _per_cards(_int(1)),
    "mem_guard_fraction": _num(0.5, 0.99),
    "mem_hard_fraction": _num(0.5, 0.99),
    "core_cap": _per_cards(_int(1)),
    "wall_seconds": _int(60),
    "smoke_wall_seconds": _int(60),
    # 691200 (8 days): up to a 1-week training target (604800 s) plus 24 h for
    # start-ups, resumes and queue. Without a target the product budget cap (604800) holds
    # (preflight training_clock); the site's partition limit is checked by time_limits.
    "long_wall_seconds": _int(60, 691200),
    # #603: learner training seconds per chain (0 = off: the window is long_wall_seconds,
    # as before); at most the product operating-budget cap (1 week)
    "train_target_seconds": _int(0, 604800),
    "train_target_end_reserve_seconds": _int(0, 7200),
    # #603: games one env driver starts per hour, at most (seed stream offsets, preflight)
    "seed_games_per_driver_hour": _num(1, 100000),
    # the launcher cancels the run when the GPU job is still PENDING after this long
    "gpu_pending_max_seconds": _int(60),
    "smoke_gpu_pending_max_seconds": _int(60),
    # gpu.sh refuses to start when the launcher's heartbeat is older than this
    "launcher_stale_seconds": _int(30, 3600),
    # resume chain (supervise.py) and its schedules
    "resume_max_total": _int(0, 20),
    "min_generation_seconds": _int(300),
    "supervise_poll_seconds": _int(10, 600),
    # supervise.py ends a generation whose env side is gone while the GPU job runs (0 = off)
    "env_lost_grace_seconds": _int(0, 3600),
    # supervise.py: after its STOP, how long the GPU job may take to end before scancel
    "stop_grace_seconds": _int(0, 3600),
    "readout_every_seconds": _int(600),
    "readout_rolling_games": _rolling_games,
    "eval_interval_seconds": _int(600, 86400),
    # games per A0 round, at most the manifest length (the A0 300 manifest: #591) ...
    "eval_seeds": _int(1, 300),
    # ... in parallel jobs of this many (0 = one job; one job admits <= 200)
    "eval_batch_seeds": _int(0, 200),
    # after the chain: how long a watcher waits for its final CP to show (0 = until stop)
    "eval_final_grace_seconds": _int(0, 86400),
    # #612: a round above this share of planned games not finished and scored is degraded
    # (fast_eval --degraded-share takes the same [0, 0.99])
    "eval_degraded_share": _num(0, 0.99),
    # #614: per-game wall cap (fast_eval --episode-seconds; evaluate.MAX_EPISODE_SECONDS) and
    # the evaluation job wall (fast_eval --wall-seconds; 0 = planned from games and steps)
    "eval_episode_seconds": _int(10, 7200),
    "eval_wall_seconds": _int(0, 21600),
    "disk_sample_seconds": _int(5, 3600),
    "disk_warn_free_pct": _int(1, 99),
    "disk_stop_free_pct": _int(1, 99),
    "eval_suite": _str_or_empty,
    "eval_only": _bool,  # play, never train: one greedy game per seed of the eval list
    "eval_use_ema": _bool,
    "eval_not_started_retries": _int(0, 10),  # eval_only: requeues of a never-started seed
    "eval_a10_enabled": _bool,
    "eval_a10_suite": _str_or_empty,
    "eval_a10_seeds": _int(1, 100),
    # retention and R7 audit games (#529)
    "release_trained_segments": _bool,
    "checkpoint_keep_newest": _int(0, 10000),
    "checkpoint_milestone_hours": _num(0, 1000),
    "model_keep_newest": _int(0, 1000000),
    "r7_games_per_hour": _num(0, 100),
    "r7_max_games": _int(0),
    "r7_expected_games_per_node_hour": _int(1),
    "mu_archive_gb": _num(1, 4096),
    # environment-side recipe (I4-I6, I8): changeable at a generation boundary
    "ascension_mix": _ascension_mix,  # #530 S-1: level -> weight, summing to 1
    "exploration_ladder": _exploration_ladder,
    "sampling_temperature_min": _num(TEMPERATURE_FLOOR, 1),
    "replay_k": _int(1, 16),
    "save_starts": _save_starts,
    # environment nodes
    "env_node_cores": _int(1, 512),
    "env_node_mem_g": _int(1),
    "env_machine_types": _strs,
    "env_slow_types": _strs,
    "env_slow_type_nodes": _int(0),
    "env_core_budget": _per_cards(_int(1)),
    "env_wait_seconds": _int(0),
    "env_min_join_seconds": _int(0),
    # env.sh leaves when the GPU job has been gone from squeue this long (no DRAIN/STOP)
    "env_gpu_gone_grace_seconds": _int(30, 3600),
    "env_procs_fraction": _num(0.05, 2),
    "env_slots": _int(1, 16),  # MAX_SLOTS = 16 in the fast env (V3-shen)
    "env_aggregators": _int(1, 64),
    "env_encoders": _int(1, 64),
    "aggregator_window_ms": _num(0),
    "env_pkg_build": _str,
    "env_candidate_artifact_sha256": _str,
    "env_memo": _table_of(_any_of(_bool, _int(1)), ENV_MEMO_KEYS, "memo layers"),
    "driver_inference_timeout_ms": _int(100),
    "driver_reopen_backoff_start_ms": _int(0),
    "driver_reopen_backoff_cap_ms": _int(0),
    "driver_reopen_backoff_jitter": _num(0, 1),
    "driver_cold_start": _int(0),
    "driver_warm_seconds": _int(0),
    "driver_steady_seconds": _int(1),
    "driver_status_seconds": _int(1),
    "driver_single_threaded_gc": _bool,
    "driver_reduce_light_interval": _int(0),
    "native_nice": _int(0, 19),
    # layout and readout
    "default_layouts": _per_cards(_str),
    "targets_rows_h": _per_cards(_int(1)),
    "ready_rows_h": _per_cards(_int(1)),
    "card_capacity_rows_h": _capacity,
    "allow_switch_off": _strs,
}

# The speed switches the lead set as defaults (PLAN-TABLE §9): a run with one of
# them off is refused unless the profile names it in `allow_switch_off`.
REQUIRED_ON = ("levers", "remote_prepare")
REQUIRED_VALUES = {"remote_prepare_codec": "lz4"}

SITE_KEYS: dict[str, Callable[[Any], str | None]] = {
    "work_root": _str, "src_dir": _str, "python": _str, "module_load": _str,
    "lib_path": _str, "lz4_path": _str, "node_release": _str, "node_bin": _str,
    "dotnet_dir": _str, "inference_auth_file": _str, "prepare_auth_file": _str,
    "gate_dir": _str, "warmup_file": _str, "start_package": _str, "peer_dir": _str,
    "inductor_cache": _str, "seeds_file": _str, "input_spec_file": _str,
    "initial_progress_file": _str, "env_pkg": _str, "env_candidate": _str,
    "gpu_local_tmp": _str, "env_tmp_root": _str, "shared_fs_prefixes": _strs,
    "env_partition": _str, "prep_partition": _str, "excluded_prep_hosts": _strs,
    "prep_scratch": _table_of(_str, what="paths"), "run_name": _str,
    "gpu_types": _table_of(_table_of(lambda v: None), what="gpu types"),
    "partition_max_minutes": _table_of(_int(0), what="minutes (int, 0 = no limit)"),
    "compile_warmup_dumps": _strs,
}
# A card type is partition + gres + constraint (a node feature; "" = partition and gres
# already decide it). `nodes` only feeds the printed sinfo snapshot (and --fallback); an
# explicit --nodelist pin exists only when the site sets `nodelist` (CLUSTER-QUEUE-DIAG
# 11-14: a pin taken from a snapshot was wrong).
GPU_TYPE_KEYS = {"gres": str, "partition": str, "nodes": list, "constraint": str}
GPU_TYPE_OPTIONAL = {"nodelist": str, "node_cores": int, "memory_gib": int}


def _baseline(value: Any) -> str | None:
    ok = (isinstance(value, dict) and set(value) == {"plan", "sha256"}
          and isinstance(value["plan"], str) and isinstance(value["sha256"], str)
          and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is not None)
    return None if ok else "{plan = path, sha256 = 64 hex}"


# Optional site keys. eval_baselines: the registered reference round per evaluation
# watcher (supervise: a0, a10), its plan.json pinned by sha256 (fast_eval --baseline-*).
# eval_actor_root (default node_release): the evaluation jobs' actor root (env/, node,
# game/, dotnet; #590), fast_eval --actor-root.
# eval_partition / eval_constraint (#612; absent or "" = today: partition general, no
# constraint): where the evaluation jobs run, fast_eval --partition / --constraint, e.g. a
# node feature of the fast node class so a round never lands on the slow one.
# trained_start_without_warmup (default false): a fresh start from a trained package with
# warmup_file = "" is meant (heads from their constructor init); preflight refuses it otherwise.
OPTIONAL_SITE_KEYS: dict[str, Callable[[Any], str | None]] = {
    "eval_baselines": _table_of(_baseline, frozenset({"a0", "a10"}), "baselines"),
    "eval_actor_root": _str,
    "eval_partition": _choice("", "smp", "general", "debug"),
    "eval_constraint": _str_or_empty,
    "trained_start_without_warmup": _bool,
    # The 10GbE cluster interface measured for the RL6 hardware Roofline gate.
    # Absent/empty = auto-detect the default-route non-loopback interface.
    "nic_interface": _str_or_empty,
    # Exported Nsight Compute DRAM counters (stpd/rl6-ncu-dram-1); the HBM gate
    # refuses admission when this is empty/missing.
    "ncu_dram_json": _str_or_empty,
    # RL6 cross-node transport, kept in the private site profile (never the
    # portable recipe): the GPU-side bind address, the env-side dial host and
    # the port.  Absent = the profile's `unix` default.
    "rl6_transport": _choice("unix", "tcp"),
    "rl6_tcp_bind": _str_or_empty,
    "rl6_tcp_host": _str_or_empty,
    "rl6_tcp_port": _int(0),
}


class ProfileError(ValueError):
    """A profile that is incomplete, mistyped or carries unknown knobs."""


def _parse_value(text: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text  # a bare word is a string


def _read_profile(path: Path) -> dict[str, Any]:
    """One profile file as TOML; a missing or unparsable one is a one-line ProfileError."""
    try:
        return tomllib.loads(Path(path).read_text())
    except OSError as error:
        raise ProfileError(f"profile {Path(path).name} not readable: "
                           f"{error.strerror or error}") from None
    except tomllib.TOMLDecodeError as error:
        raise ProfileError(f"profile {Path(path).name} is not valid TOML: {error}") from None


def profile_files(path: Path) -> list[Path]:
    """The profile and the base files it builds on, the profile first (`base = "file"`,
    relative to the profile's own directory)."""
    files = [Path(path)]
    while True:
        data = _read_profile(files[-1])
        if data.get("schema") != SCHEMA:
            raise ProfileError(f"profile schema must be {SCHEMA} ({files[-1].name})")
        if "base" not in data:
            return files
        if not isinstance(data["base"], str) or not data["base"]:
            raise ProfileError(f"{files[-1].name}: base must be a profile file name")
        base = (files[-1].parent / data["base"]).resolve()
        if base in [f.resolve() for f in files]:
            raise ProfileError(f"{files[-1].name}: base {data['base']} makes a cycle")
        files.append(base)


def profile_digest(path: Path) -> str:
    """sha256 of the profile file; with base files, of every file of the chain in order
    (a single-file profile keeps the plain file digest)."""
    digests = [hashlib.sha256(f.read_bytes()).hexdigest() for f in profile_files(path)]
    if len(digests) == 1:
        return digests[0]
    return hashlib.sha256(" ".join(digests).encode()).hexdigest()


def _raw_knobs(path: Path) -> dict[str, Any]:
    """The [knobs] table of a profile with its base files applied under it. An overlay
    names only the knobs it changes, each with all four fields and `default` = the base's
    value; one that repeats its base's value, or whose default is not the base's value, is
    refused, so an overlay is exactly its list of differences."""
    merged: dict[str, Any] = {}
    for file in reversed(profile_files(path)):
        knobs = _read_profile(file).get("knobs")
        if not isinstance(knobs, dict):
            raise ProfileError(f"profile needs a [knobs] table ({file.name})")
        if merged:  # an overlay
            same = sorted(name for name, knob in knobs.items() if name in merged
                          and isinstance(knob, dict) and isinstance(merged[name], dict)
                          and knob.get("value") == merged[name].get("value")
                          and type(knob.get("value")) is type(merged[name].get("value")))
            if same:
                raise ProfileError(f"{file.name}: overlay repeats its base value for "
                                   f"{', '.join(same)} (leave them out)")
            stale = sorted(name for name, knob in knobs.items() if name in merged
                           and isinstance(knob, dict) and isinstance(merged[name], dict)
                           and (knob.get("default") != merged[name].get("value")
                                or type(knob.get("default"))
                                is not type(merged[name].get("value"))))
            if stale:
                raise ProfileError(f"{file.name}: overlay default is not its base value for "
                                   f"{', '.join(stale)} (default = the base file's value)")
        merged.update(knobs)
    return merged


OPTIONAL_KNOB_DEFAULTS: dict[str, Any] = {
    "resume_from_ema": False,
}


def _graph_keys(value: Any) -> str | None:
    if not isinstance(value, list) or not all(
            isinstance(key, list) and len(key) == 3
            and all(type(dim) is int and 0 < dim <= 4096 for dim in key)
            for key in value):
        return "expected a list of positive [scene, action, rows] keys"
    return None


def _int_list(value: Any) -> str | None:
    ok = (isinstance(value, list) and bool(value)
          and all(type(item) is int and item > 0 for item in value))
    return None if ok else "non-empty list of positive ints"


def _flops_table(value: Any) -> str | None:
    if not isinstance(value, dict) or not value:
        return "table arch -> {fwd, fwd_bwd} GFLOP/row"
    for arch, row in value.items():
        if not isinstance(row, dict) or set(row) != {"fwd", "fwd_bwd"}:
            return f"{arch}: exactly {{fwd, fwd_bwd}}"
        if any(type(item) not in (int, float) or not math.isfinite(item) or item <= 0
               for item in row.values()):
            return f"{arch}: positive finite GFLOP/row"
        if row["fwd_bwd"] < row["fwd"]:
            return f"{arch}: fwd_bwd must be >= fwd"
    return None


def _non_empty_str(value: Any) -> str | None:
    return None if isinstance(value, str) and value.strip() else "non-empty string"


# The `[rl6]` section is one validated table, not free-form pass-through.  The
# recipe keys mirror rl6-100m.toml; the operational keys make `--set
# rl6.entry=...`, `rl6.model=...` and `rl6.vocab_path=...` first-class and typed.
RL6_KEYS: dict[str, Callable[[Any], str | None]] = {
    "schema": _choice(RL6_SCHEMA),
    "mode": _str,
    "model_family": _str,
    "layout": _choice("1i+2t"),
    "inference_cards": _int(1, 8),
    "training_cards": _int(1, 16),
    "hardware": _choice("a100", "a30"),
    "primary_model": _choice("mfast_256", "mfast_192"),
    "fallback_model": _choice("mfast_256", "mfast_192"),
    "batch_rows": _int(1),
    "microbatch_rows": _int(1),
    "dataset_steps": _int_list,
    "gradient_accumulation": _bool,
    "packed_microbatches": _bool,
    "strict_fp32_score_head": _bool,
    "entropy_normalization": _choice("ln_k", "nats"),
    "entropy_coef": _num(0),
    "noncombat_log_barrier": _num(0),
    "clip": _num(0, 1),
    "clip_high": _num(0, 1),
    "weight_decay": _num(0),
    "init_from_ema": _bool,
    "reset_optimizer": _bool,
    "value_coef": _num(0),
    "terminal_coef": _num(0),
    "hp_coef": _num(0),
    "max_grad_norm": _num(0),
    "ema_decay": _num(0, 1),
    "advantage_norm": _choice("joint", "by_combat"),
    "combat_end_kappa": _num(0, 1),
    "gae_lambda": _num(0, 1),
    "ema_kl": _num(0),
    "learning_rate": _num(0),
    "head_lr": _num(0),
    "head_lr_decoupled": _bool,
    "cooling": _str,
    "decay_mode": _choice("none", "steps", "time"),
    "decay_start_fraction": _num(0, 1),
    "decay_min_ratio": _num(0, 1),
    "decay_steps": _int(0),
    "decay_seconds": _num(0),
    "outcome_classes": _int(1),
    "ascensions": _str,
    "soft_td": _bool,
    "discrete_lambda_targets": _bool,
    "replay_problem_weight": _num(0),
    "problem_replay_weight": _num(0),
    "white_paper_from_scratch": _bool,
    "distillation_enabled": _bool,
    "distill_entry": _non_empty_str,
    "distill_rows": _int(0),
    "distill_temperature": _num(2, 4),
    "distill_decay_steps": _int(0),
    "distill_handoff": _choice("e2_ppo", "ppo", "none"),
    "target_roofline_pct": _num(0, 100),
    "reference_rows_per_hour": _num(0),
    "reference_is_baseline_only": _bool,
    "target_env_core_ms": _num(0),
    "env_cores": _num(0),
    "continue_past_80_if_high_roi": _bool,
    "a100_bf16_tflops": _num(0),
    "a100_hbm_bytes_per_second": _num(0),
    "a100_hbm_deliverable_bytes_per_second": _num(0),
    "ten_gigabit_bytes_per_second": _num(0),
    "flops_per_row": _flops_table,
    # Operational dispatch keys (a profile may set them or --set override them).
    "entry": _choice(*RL6_ENTRIES),
    "model": _choice("mfast_256", "mfast_192"),
    "vocab_path": _non_empty_str,
    "character": _non_empty_str,
    "min_batch_rows": _int(0),
    "no_wrap": _bool,
    "sidecar_format": _choice("json", "bin"),
    "tight_buckets": _bool,
    "warmup_steps": _int(0, 10000),
    "direct_timeout_ms": _int(1000, 600000),
    "device": _choice("cpu", "cuda"),
    "shard_root": _str,
    "publish_dir": _str,
    "world_size": _int(1, 64),
    "steps": _int(0),
    "ppo_steps": _int(0),
    "ppo_epochs": _int(1, 16),
    "fresh_only": _bool,
    "grad_accum_steps": _int(1),
    "compile_model": _bool,
    "compile_inference": _bool,
    # torch.compile mode for the inference forward and an optional independent
    # learner override (default: inherit compile_mode).  "reduce-overhead" is
    # refused by the rollout parsers because it owns a hidden CUDA graph pool.
    "compile_mode": _choice("default", "max-autotune-no-cudagraphs"),
    "learner_compile_mode": _choice("default", "max-autotune-no-cudagraphs"),
    "learner_cpu_producer": _bool,
    "compact_graphs": _bool,
    "graph_preset": _choice("auto", "production", "r18plus_compact", "r19_compact",
                            "r20_native", "r20_native_a16"),
    "r20_native": _bool,
    "action_bucket_8": _bool,
    "io_shards": _int(1, 64),
    "decode_workers": _int(0, 64),
    "hot_target_rows": _int(1, 4096),
    "hot_max_wait_ms": _num(0.01, 1000.0),
    "cold_max_wait_ms": _num(0.01, 1000.0),
    "shm_arena_gib": _num(0.001, 1024.0),
    "chunk_ring_capacity": _int(1, 16777216),
    "audit_sample_modulus": _int(0, 1000000),
    "shm_name": _str_or_empty,
    "share_graph_pool": _bool,
    "narrow_split_staging": _bool,
    "split_short_entities": _choice(31, 48),
    "c99_split_decode": _bool,
    "env_spread_job": _bool,
    "compact_graph_extra_keys": _graph_keys,
    "short_scenes": _bool,
    "split_scenes": _bool,
    "async_fetch": _bool,
    "vectorized_copies": _bool,
    "reuse_graph_shapes": _bool,
    "shape_counters": _bool,
    "async_staging": _bool,
    "decoded_queue_capacity": _int(1, 16),
    "inference_per_learner_card": _int(0, 2),
    "cuda_memory_fraction": _num(0.001, 1.0),
    "dhr1_timing_every": _int(0, 4096),
    "cuda_event_every": _int(0, 4096),
    "gil_probe_hz": _num(0.0, 1000.0),
    # Runtime resource evidence: per-card nvidia-smi samples and one short
    # /proc affinity sample of the learner ranks.  Both are read-only, fail-soft
    # and take no extra GPU memory; 0 seconds is not allowed so a witness cannot
    # silently sample an empty interval.
    "resource_sampling": _bool,
    "gpu_sample_seconds": _num(0.5, 60.0),
    "cpu_witness_seconds": _num(0.5, 60.0),
    "cpu_witness_delay_seconds": _num(1.0, 120.0),
    # Learner allocator/network overrides: empty/unset preserves the current
    # deployment (PyTorch default allocator; inherit the site's NCCL env).
    "learner_alloc_conf": _str_or_empty,
    "nccl_ib_disable": _bool,
    "gpu_allocation_cap_minutes": _int(1),
    "inference_workers": _int(1, 16),
    "prefetch_workers": _int(0),
    "pin_memory": _bool,
    "prefetch_h2d": _bool,
    "freeze_text_encoder": _bool,
    "poll_seconds": _num(0),
    "target_kl": _num(0),
    "ema_warmup": _bool,
    "warmup_head": _bool,
    "keep_recent": _int(1),
    "publish_every": _int(1),
    "milestone_every": _int(0),
    "milestone_dir": _str_or_empty,
    "local_publish": _bool,
    "episode_chunk_steps": _int(1, 4096),
    "direct_baseline": _choice("normal-sp-all-unlocked-v1", "fresh", ""),
    "max_steps_per_episode": _int(0, 1_000_000),
    "greedy_max_steps_per_episode": _int(0, 1_000_000),
    "greedy_worker_fraction": _num(0, 1),
    "episode_log": _str_or_empty,
    "save_starts_share": _num(0, 1),
    "died_later_weight": _num(0, 1),
    "uses_per_save": _int(1, 1024),
    "save_pool_max": _int(1, 4096),
    "save_act_target": _choice("fixed", "greedy_cell"),
    "save_act_target_min_games": _int(1),
    "save_act_floor": _num(0, 1 / 3),
    "save_greedy_share": _num(0, 1),
    "save_greedy_problem_share": _num(0, 1),
    "save_problem_act_mode": _choice("target", "natural"),
    "save_pool_dir": _str_or_empty,
    "save_greedy_export_dir": _str_or_empty,
    # RL6 launch plumbing: the one-command `1i+2t` plan.  These are paths and
    # booleans only (never a host, node or credential); site values stay in the
    # site profile.  `teacher_dir` is the distillation input directory the
    # planner resolves to the runner's `--teacher-json` file.
    "teacher_dir": _str_or_empty,
    "teacher_json": _str_or_empty,
    "profile_path": _str,
    "socket_path": _str,
    "shard_dir": _str,
    "checkpoint_dir": _str,
    "workers_per_node": _int(1, 1024),
    "workers_per_core": _int(1, 24),
    "max_wait_ms": _num(0.01, 1000.0),
    "batch_aggregation": _choice("inline", "overlap", "backlog"),
    "aggregation_target_rows": _int(1),
    "aggregation_max_wait_ms": _num(0.0),
    "max_policy_lag": _int(0, 10000),
    "bf16_allreduce": _bool,
    "local_shards": _bool,
    "cleanup_consumed_shards": _bool,
    "service_cores": _int(0, 128),
    "shadow_parity": _bool,
    "transport": _choice("unix", "tcp"),
    "tcp_bind": _str,
    "tcp_host": _str,
    "tcp_port": _int(0, 65535),
    "numa_pinning": _bool,
    "numa_nodes": _int(1, 64),
    "require_commit_ack": _bool,
    "use_bf16": _bool,
    "use_cuda_graph": _bool,
    "max_batch_rows": _int(1),
    "ready_timeout_s": _num(0),
    "health_grace_seconds": _num(0),
    "benchmark_after_window": _bool,
    "benchmark_device": _choice("cpu", "cuda"),
    "benchmark_rows": _int(1),
    # The 10GbE interface sampled from /sys/class/net; "" = auto-detect.  A
    # site-level `nic_interface` wins over this profile value.
    "nic_interface": _str_or_empty,
    # Exported Nsight Compute DRAM counters (stpd/rl6-ncu-dram-1); the HBM gate
    # refuses admission when this is empty/missing.
    "ncu_dram_json": _str_or_empty,
}


def _raw_rl6(path: Path) -> dict[str, Any]:
    """The merged `[rl6]` table of a profile chain (overlay keys win)."""
    merged: dict[str, Any] = {}
    for file in reversed(profile_files(path)):
        data = _read_profile(file)
        section = data.get("rl6")
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ProfileError(f"{file.name}: [rl6] must be a table")
        merged.update(section)
    return merged


def _load_rl6_section(path: Path, overrides: list[str],
                      problems: list[str]) -> dict[str, Any] | None:
    try:
        raw = _raw_rl6(path)
    except ProfileError as error:
        problems.append(str(error))
        return None
    if not raw and not overrides:
        return None
    if not raw:
        problems.append("--set rl6.* requires the profile to carry an [rl6] table")
        return None
    if "schema" not in raw:
        problems.append("rl6.schema: missing")
    for name in sorted(set(raw) - set(RL6_KEYS)):
        problems.append(f"rl6.{name}: unknown key")
    for name, value in raw.items():
        checker = RL6_KEYS.get(name)
        if checker is None:
            continue
        error = checker(value)
        if error:
            problems.append(f"rl6.{name}: expected {error}, got {value!r}")
    current = dict(raw)
    # Runtime defaults from the recipe itself: one entry point, one model, one
    # vocabulary.  They are explicit in the returned section so the Friday roles
    # never guess a different value.
    current.setdefault("entry", "ppo")
    current.setdefault("compile_mode", "default")
    # None means "inherit compile_mode"; the launcher resolves it once so the
    # inference and learner roles cannot disagree about the same torch.compile
    # mode by accident.
    current.setdefault("learner_compile_mode", None)
    current.setdefault("learner_cpu_producer", False)
    # ``share_graph_pool`` mirrors the runtime/runner default (one pool per
    # runner), so a legacy profile gains the explicit flag but not a behavior
    # change.  Narrow split staging only makes sense with split scenes, so it
    # stays off unless the profile turns split serving on.
    current.setdefault("share_graph_pool", True)
    if "narrow_split_staging" not in current:
        current["narrow_split_staging"] = bool(current.get("split_scenes", False))
    if "model" not in current:
        current["model"] = current.get("primary_model", "mfast_256")
    current.setdefault("vocab_path", RL6_DEFAULT_VOCAB)
    current.setdefault("character", "Defect")
    # Launch defaults are part of the validated section, so every role and every
    # `--set rl6.*` sees the same value.  They are portable (no site value).
    current.setdefault("workers_per_node", 16)
    current.setdefault("workers_per_core", 1)
    current.setdefault("max_wait_ms", 2.0)
    current.setdefault("max_policy_lag", 0)
    current.setdefault("shadow_parity", False)
    current.setdefault("transport", "unix")
    current.setdefault("numa_pinning", True)
    current.setdefault("numa_nodes", 2)
    current.setdefault("require_commit_ack", True)
    current.setdefault("use_bf16", True)
    current.setdefault("use_cuda_graph", True)
    current.setdefault("ready_timeout_s", 300.0)
    current.setdefault("health_grace_seconds", 180.0)
    current.setdefault("resource_sampling", True)
    current.setdefault("gpu_sample_seconds", 2.0)
    current.setdefault("cpu_witness_seconds", 2.0)
    current.setdefault("learner_alloc_conf", "")
    current.setdefault("benchmark_after_window", True)
    current.setdefault("benchmark_device", "cuda")
    current.setdefault("benchmark_rows", 32)
    default_section = dict(current)
    overridden_from: dict[str, Any] = {}
    for item in overrides:
        name, sep, text = item.partition("=")
        key = name.partition(".")[2]
        if not sep or not key or key not in RL6_KEYS:
            problems.append(f"--set {item}: unknown rl6 key or missing '='")
            continue
        value = _parse_value(text)
        error = RL6_KEYS[key](value)
        if error:
            problems.append(f"--set rl6.{key}: expected {error}, got {value!r}")
            continue
        if key not in overridden_from:
            overridden_from[key] = current.get(key)
        current[key] = value
    if current["entry"] in ("distill", "distill_5m", "distill_then_ppo") \
            and current.get("distillation_enabled") is False:
        problems.append("rl6.entry requests distillation but distillation_enabled is false")
    if current.get("layout") == "1i+2t" and (
            current.get("inference_cards") != 1 or current.get("training_cards") != 2):
        problems.append("rl6.layout 1i+2t needs inference_cards = 1 and "
                        "training_cards = 2")
    if current.get("target_roofline_pct", 0) > 0 \
            and not bool(current.get("reference_is_baseline_only", False)):
        problems.append("rl6.reference_is_baseline_only must stay true: the 100M "
                        "rows/h reference is never the gate")
    clip_val = float(current.get("clip", 0.20) or 0.20)
    clip_high_val = float(current.get("clip_high", 0.0) or 0.0)
    eff_clip_high = clip_high_val if clip_high_val > 0.0 else clip_val
    if float(current.get("ema_kl", 0.0) or 0.0) > 0.0 and eff_clip_high > clip_val:
        problems.append("rl6.clip_high > rl6.clip conflicts with rl6.ema_kl > 0 "
                        "(do not combine B3 Clip-Higher with B4 EMA-KL cooling)")
    knob = {
        "value": current,
        "default": default_section,
        "why": "validated [rl6] section from the Friday RL6 profile chain",
        "measured": "run_profile.load_profile + --set rl6.<key> validation",
    }
    if overridden_from:
        knob["overridden_from"] = overridden_from
    return knob


def load_profile(path: Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Validated profile: {name: {value, default, why, measured[, overridden_from]}}."""
    knobs = _raw_knobs(Path(path))
    problems = []
    for name in sorted(set(knobs) - set(KNOBS)):
        problems.append(f"{name}: unknown knob")
    for name in sorted(set(KNOBS) - set(knobs)):
        if name in OPTIONAL_KNOB_DEFAULTS:
            default = OPTIONAL_KNOB_DEFAULTS[name]
            knobs[name] = {"value": default, "default": default,
                           "why": "optional knob default (absent in legacy profile)",
                           "measured": "default"}
        else:
            problems.append(f"{name}: missing")
    result: dict[str, Any] = {}
    for name, knob in knobs.items():
        if name not in KNOBS:
            continue
        if not isinstance(knob, dict) or set(knob) != set(FIELDS):
            problems.append(f"{name}: needs exactly {FIELDS}")
            continue
        for field in ("why", "measured"):
            if not isinstance(knob[field], str) or not knob[field].strip():
                problems.append(f"{name}: {field} must be a non-empty string")
        for field in ("value", "default"):
            error = KNOBS[name](knob[field])
            if error:
                problems.append(f"{name}.{field}: expected {error}, got {knob[field]!r}")
        result[name] = dict(knob)
    for item in overrides or []:
        name, sep, text = item.partition("=")
        if name.startswith("rl6."):
            continue  # validated as the [rl6] section below
        if not sep or name not in KNOBS:
            problems.append(f"--set {item}: unknown knob or missing '='")
            continue
        value = _parse_value(text)
        error = KNOBS[name](value)
        if error:
            problems.append(f"--set {name}: expected {error}, got {value!r}")
            continue
        if name in result:  # a repeated --set keeps the profile value as the origin
            origin = result[name].get("overridden_from", result[name]["value"])
            result[name] = {**result[name], "overridden_from": origin, "value": value}
    rl6_overrides = [item for item in overrides or []
                     if item.partition("=")[0].startswith("rl6.")]
    rl6 = _load_rl6_section(Path(path), rl6_overrides, problems)
    if rl6 is not None:
        result["rl6"] = rl6
    if not problems:
        problems += cross_problems(values(result))
    if problems:
        raise ProfileError("profile refused:\n  " + "\n  ".join(problems))
    return result


def values(profile: dict[str, Any]) -> dict[str, Any]:
    return {name: knob["value"] for name, knob in profile.items()}


def load_site(path: Path) -> dict[str, Any]:
    data = tomllib.loads(Path(path).read_text())
    if data.get("schema") != SITE_SCHEMA:
        raise ProfileError(f"site schema must be {SITE_SCHEMA}")
    site = data.get("site")
    if not isinstance(site, dict):
        raise ProfileError("site profile needs a [site] table")
    problems = [f"{key}: missing" for key in sorted(set(SITE_KEYS) - set(site))]
    # Only `schema` and [site] are read: anything else at the top level would be ignored.
    problems += [f"{key}: top-level key outside [site] is not read" + (
        f"; write it as [site.{key}]" if key in SITE_KEYS or key in OPTIONAL_SITE_KEYS else "")
        for key in sorted(set(data) - {"schema", "site"})]
    problems += [f"{key}: unknown site key" for key in sorted(
        set(site) - set(SITE_KEYS) - set(OPTIONAL_SITE_KEYS))]
    for key, check in {**SITE_KEYS, **OPTIONAL_SITE_KEYS}.items():
        if key in site and check(site[key]):
            problems.append(f"{key}: expected {check(site[key])}")
    types = {**GPU_TYPE_KEYS, **GPU_TYPE_OPTIONAL}
    gpu_types = site.get("gpu_types") or {}
    for name, spec in gpu_types.items():
        if not isinstance(spec, dict):
            problems.append(f"gpu_types.{name}: expected a table")
            continue
        problems += [f"gpu_types.{name}: missing {key}"
                     for key in sorted(set(GPU_TYPE_KEYS) - set(spec))]
        problems += [f"gpu_types.{name}: unknown key {key}"
                     for key in sorted(set(spec) - set(types))]
        problems += [f"gpu_types.{name}.{key}: expected {types[key].__name__}"
                     for key in sorted(set(spec) & set(types))
                     if not isinstance(spec[key], types[key])]
    # An empty constraint is enough only when partition + gres already decide the card: with
    # a second type on the same partition and gres the job could land on either (40 vs 80 GB).
    for name, spec in gpu_types.items():
        if isinstance(spec, dict) and spec.get("constraint") == "":
            twins = sorted(other for other, o in gpu_types.items() if other != name
                           and isinstance(o, dict) and (o.get("partition"), o.get("gres"))
                           == (spec.get("partition"), spec.get("gres")))
            if twins:
                problems.append(f"gpu_types.{name}: empty constraint, but {', '.join(twins)} "
                                "has the same partition and gres")
    if problems:
        raise ProfileError("site profile refused:\n  " + "\n  ".join(problems))
    return site


def env_lines(knobs: dict[str, Any]) -> list[str]:
    """`FC_<NAME>=value` shell lines (tables and lists as JSON)."""
    out = []
    for name, value in sorted(knobs.items()):
        if isinstance(value, bool):
            text = "1" if value else "0"
        elif isinstance(value, (dict, list)):
            text = json.dumps(value, separators=(",", ":"), sort_keys=True)
        else:
            text = str(value)
        out.append(f"export FC_{name.upper()}={shlex.quote(text)}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("show", "check"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--format", choices=("json", "env"), default="json")
    args = parser.parse_args(argv)
    try:
        profile = load_profile(args.profile, args.overrides)
        if args.site:
            load_site(args.site)
    except ProfileError as error:
        print(error, file=sys.stderr)
        return 2
    if args.command == "check":
        print(f"profile ok: {len(profile)} knobs")
        return 0
    if args.format == "env":
        print("\n".join(env_lines(values(profile))))
    else:
        print(json.dumps(profile, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
