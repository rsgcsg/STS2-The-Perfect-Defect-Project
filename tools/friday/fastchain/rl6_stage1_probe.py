#!/usr/bin/env python3
"""RL6 Friday Stage-1 probe: real DHR1 episodes, CPU core·ms and sub-phases.

This is the portable promotion of the 2026-12-07 ``native-dhr1-probe.py``:

* ``--mode core`` runs natural-terminal episodes (combat/map/event/reward/rest);
* ``--mode extended`` runs the extended surface (``deck_card_select``, shop,
  ``relic_choice``, ``deck_upgrade_select``, a full potion belt and a real
  ``load_save`` round trip);
* ``--mode all`` runs both.

Every request is driven through the real ``Dhr1UnixServer`` and the frozen
vocabulary.  The CPU number is the native process's Linux process clock
(``clock_getcpuclockid``/``clock_gettime``), with ``resource.getrusage`` as the
post-run cross-check and a clearly labelled wall-clock fallback on hosts without
the process CPU clock.  Costs are reported per scene *and* per action
(``combat.play_card`` vs ``combat.end_turn`` vs ``map.move`` ...), and any
``[direct-profile]`` / ``[direct-frame]`` / ``[direct-commit]`` lines emitted
under ``RL6_DIRECT_PROFILE=1`` are folded into the same JSON and Markdown table.

Nothing here names a cluster path, host, user or secret: the three game inputs
(``--dotnet``, ``--artifact``, ``--vocab``) are arguments or environment
variables, and the run's own temporary directory is created under ``--work-dir``
or the system temp dir.

    python tools/friday/fastchain/rl6_stage1_probe.py \
        --dotnet /path/to/dotnet --artifact /path/to/Sts2Headless.dll \
        --vocab components/direct-host/fixtures/p1v3_vocab_v1.json \
        --mode all --episodes 3 --shadow-parity --profile-subphases \
        --output-json stage1.json
"""
# ruff: noqa: E402 -- the stpd imports are deliberately lazy (probe is portable).
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROBE_SCHEMA = "spireagent/friday-fastchain-rl6-stage1-probe-1"
PROBE_MODES = ("core", "extended", "all")
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_EPISODES = 3
DEFAULT_SEED_PREFIX = "RL6ENG"
DEFAULT_EXTENDED_PREFIX = "RL6EXT"
CORE_SCENES = ("combat", "map_select", "event", "reward_set", "rest_site",
               "deck_card_select", "relic_choice", "shop", "shop_room",
               "deck_upgrade_select")
EXTENDED_ROUTES = ("deck_card_select", "shop", "relic_choice",
                   "deck_upgrade_select", "potion_belt", "treasure_relic",
                   "load_save")
# The task-facing name for the route table (kept as an alias of the report's
# ordered extended routes).
RL6_ROUTES = EXTENDED_ROUTES
_IPV4 = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
_USER_HOST = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_SECRET = re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|token)"
                     r"\s*[=:]\s*\S+")


# ---------------------------------------------------------------------------
# Portable readers (unit-tested against fake proc/sys trees)


def parse_proc_stat_cpu(text: str) -> int | None:
    """``utime+stime`` ticks from ``/proc/<pid>/stat`` (fields 14 and 15)."""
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
    try:
        text = (Path(proc_root) / str(int(pid)) / "stat").read_text()
    except (OSError, TypeError, ValueError):
        return None
    return parse_proc_stat_cpu(text)


def proc_cpu_delta_ms(before: dict[int, int], after: dict[int, int], *,
                      tick_hz: int = 100) -> dict[str, Any]:
    """Per-pid tick deltas and their summed core·ms between two snapshots."""
    if tick_hz <= 0:
        raise ValueError("tick_hz must be positive")
    per_pid: dict[int, int] = {}
    for pid, value in after.items():
        if pid in before and value >= before[pid]:
            per_pid[pid] = value - before[pid]
    return {"tick_hz": tick_hz, "ticks": per_pid, "core_ms": sum(per_pid.values())
            * 1000.0 / tick_hz, "pids": len(per_pid)}


def read_net_bytes(interface: str, *,
                   sys_root: str | os.PathLike[str] = "/sys/class/net"
                   ) -> dict[str, Any] | None:
    base = Path(sys_root) / interface / "statistics"
    try:
        rx = int((base / "rx_bytes").read_text().strip())
        tx = int((base / "tx_bytes").read_text().strip())
    except (OSError, TypeError, ValueError):
        return None
    return {"interface": interface, "rx_bytes": rx, "tx_bytes": tx}


def net_bytes_delta(before: dict[str, Any], after: dict[str, Any], *,
                    elapsed_s: float) -> dict[str, Any]:
    """Byte and byte/s deltas of two ``/sys/class/net`` counter snapshots."""
    if elapsed_s <= 0:
        raise ValueError("elapsed_s must be positive")
    rx = int(after["rx_bytes"]) - int(before["rx_bytes"])
    tx = int(after["tx_bytes"]) - int(before["tx_bytes"])
    if rx < 0 or tx < 0:
        raise ValueError("network counters reset between samples")
    return {
        "interface": after.get("interface") or before.get("interface"),
        "elapsed_s": elapsed_s,
        "rx_bytes": rx,
        "tx_bytes": tx,
        "rx_bytes_per_s": rx / elapsed_s,
        "tx_bytes_per_s": tx / elapsed_s,
        "peak_dir_bytes_per_s": max(rx, tx) / elapsed_s,
    }


def _scrub(text: str, *, max_len: int = 230) -> str:
    """One-line, host/user/path/secret-free diagnostic text."""
    text = text or ""
    for token in {os.environ.get("USER", ""), platform.node(),
                  platform.node().split(".")[0]}:
        if token:
            text = re.sub(r"\b" + re.escape(token) + r"\b", "redacted", text,
                          flags=re.I)
    text = _USER_HOST.sub("redacted", text)
    text = _IPV4.sub("redacted", text)
    text = re.sub(r"/\S+", "redacted", text)
    text = _SECRET.sub("redacted", text)
    return re.sub(r"[^a-zA-Z0-9_.,:% -]", " ", text.splitlines()[0])[:max_len] \
        if text else "unspecified"


# ---------------------------------------------------------------------------
# Linux process CPU clocks


class _Timespec(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_long), ("nanoseconds", ctypes.c_long)]


class ProcessCpuClock:
    """Process CPU clock for a child pid, with a labelled wall-clock fallback."""

    def __init__(self, pid: int) -> None:
        self.pid = int(pid)
        self._clock = ctypes.c_int()
        self.source = "process_cpu_clock"
        self._libc = None
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.clock_getcpuclockid(self.pid, ctypes.byref(self._clock)) == 0:
                self._libc = libc
                return
        except (AttributeError, OSError):
            pass
        self._libc = None
        self.source = "wall_clock_fallback"

    def now_ns(self) -> int:
        if self._libc is not None:
            stamp = _Timespec()
            if self._libc.clock_gettime(self._clock, ctypes.byref(stamp)) == 0:
                return int(stamp.seconds) * 10**9 + int(stamp.nanoseconds)
            self._libc = None
            self.source = "wall_clock_fallback"
        return time.perf_counter_ns()

    def now_ms(self) -> float:
        return self.now_ns() / 1e6


def children_rusage_core_ms() -> float | None:
    """Cumulative CPU of reaped children (Linux/macOS ``RUSAGE_CHILDREN``)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX host
        return None
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (float(usage.ru_utime) + float(usage.ru_stime)) * 1000.0


# ---------------------------------------------------------------------------
# Percentile helpers


def cost_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "total": 0.0}
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "p50": statistics.median(ordered),
        "p95": float(ordered[int(0.95 * (len(ordered) - 1))]),
        "total": float(sum(ordered)),
    }


def _stats_dict(groups: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    return {key: cost_stats(values) for key, values in sorted(groups.items())}


# ---------------------------------------------------------------------------
# Sub-phase parsing


def parse_metric_pairs(text: str) -> dict[str, float]:
    """``key=value[us|ms|s]`` pairs; time values are normalized to ms."""
    out: dict[str, float] = {}
    for key, value, unit in re.findall(
            r"([A-Za-z_][\w./-]*)=(\d+(?:\.\d+)?)(us|ms|s)?", text):
        try:
            number = float(value)
        except ValueError:
            continue
        if unit == "us":
            number /= 1000.0
        elif unit == "s":
            number *= 1000.0
        out[f"{key}_ms" if unit else key] = number
    return out


def parse_subphase_lines(text: str) -> dict[str, Any]:
    """Fold every native ``[direct-*]`` profiling line into aggregate stats."""
    phases: dict[str, list[float]] = defaultdict(list)
    commit_wall: dict[str, list[float]] = defaultdict(list)
    frames: dict[str, list[float]] = defaultdict(list)
    lines = 0
    for line in (text or "").splitlines():
        match = re.search(r"\[direct-profile\]\s*(.*)", line)
        if match:
            lines += 1
            for key, value in parse_metric_pairs(match.group(1)).items():
                phases[key].append(value)
            continue
        match = re.search(r"\[direct-commit\]\s*(.*)", line)
        if match:
            pairs = parse_metric_pairs(match.group(1))
            action = re.search(r"action=([\w.]+)", match.group(1))
            value = pairs.get("elapsed_ms")
            if value is not None:
                commit_wall[action.group(1) if action else "unspecified"].append(value)
                lines += 1
            continue
        match = re.search(r"\[direct-frame\]\s*(.*)", line)
        if match:
            lines += 1
            for key, value in parse_metric_pairs(match.group(1)).items():
                frames[key].append(value)
    return {
        "lines": lines,
        "phases": _stats_dict(phases),
        "commit_wall": _stats_dict(commit_wall),
        "frames": _stats_dict(frames),
    }


# ---------------------------------------------------------------------------
# Episode action policy


def _labels(row: Any, vocabulary: Any) -> list[str]:
    del vocabulary
    labels: list[str] = []
    for ref in getattr(row.actions, "label_ref", ()):  # pragma: no cover - wire shape
        try:
            labels.append(str(row.texts.text(int(ref))).casefold())
        except Exception:  # noqa: BLE001 - a missing label is only a hint
            labels.append("")
    return labels


def choose_action(*, scene: str, kinds: list[str], labels: list[str], arm: int,
                  extended: bool, state: dict[str, Any]) -> int:
    """Deterministic engineering action (never a model): priorities per scene.

    Both the frozen vocabulary's generic selectors (``select.pick`` /
    ``select.confirm`` / ``select.skip``, ``shop.buy`` / ``shop.leave``,
    ``reward.take_card``) and the native spellings the first probe used
    (``native.shop_open``, ``upgrade.confirm``, ``relic.choose`` ...) are
    recognised, so one probe runs against either action table.
    """
    if not kinds:
        raise ValueError("decision has no actions")

    def index_of(*names: str) -> int | None:
        for name in names:
            if name in kinds:
                return kinds.index(name)
        return None

    def labelled(*words: str) -> int | None:
        for index, label in enumerate(labels):
            if index < len(kinds) and any(word in label for word in words):
                return index
        return None

    def pick_or_confirm() -> int | None:
        if state.get("selection_pick_done"):
            confirm = index_of("select.confirm", "upgrade.confirm", "deck.confirm",
                               "card.confirm", "relic.confirm", "deck.preview")
            if confirm is not None:
                state["selection_pick_done"] = False
                return confirm
        pick = index_of("select.pick", "upgrade.choose", "deck.select_card",
                        "card.select", "card.choose", "relic.choose",
                        "native.relic_choose", "native.treasure_relic",
                        "native.treasure_take")
        if pick is not None:
            state["selection_pick_done"] = True
            return pick
        return index_of("select.confirm", "upgrade.confirm", "deck.confirm",
                        "card.confirm", "relic.confirm", "deck.preview")

    lowered = scene.casefold()
    if "combat" in lowered:
        if extended and state.get("potion_belt_full") and index_of("combat.use_potion") is not None:
            limit = max(1, int(state.get("potions_bought", 0) or 0))
            if int(state.get("potions_used", 0) or 0) < limit:
                state["potions_used"] = int(state.get("potions_used", 0) or 0) + 1
                return index_of("combat.use_potion")  # type: ignore[return-value]
        preferred = index_of("combat.play_card", "combat.end_turn")
        if preferred is not None:
            return preferred
    if lowered in ("map_select", "map", "map_room"):
        state["shop_opened"] = False
        if extended and labels:
            ranks = ("shop", "treasure", "rest", "unknown", "event", "monster",
                     "elite", "boss")
            def rank(index: int) -> int:
                label = labels[index] if index < len(labels) else ""
                return next((position for position, word in enumerate(ranks)
                             if word in label), len(ranks))
            return min(range(len(kinds)), key=rank)
        return min(arm, len(kinds) - 1)
    if lowered in ("shop", "shop_room"):
        buy = index_of("native.shop_buy_potion")
        if buy is None and extended:
            buy = next((i for i, kind in enumerate(kinds)
                        if kind in ("shop.buy", "native.shop_buy")
                        and i < len(labels) and "potion" in labels[i]), None)
        open_shop = index_of("native.shop_open")
        if extended and open_shop is not None and not state.get("shop_opened"):
            state["shop_opened"] = True
            return open_shop
        leave = index_of("shop.leave", "native.shop_close", "native.leave_room")
        if extended and buy is not None \
                and int(state.get("shop_purchases", 0) or 0) < 3:
            state["shop_purchases"] = int(state.get("shop_purchases", 0) or 0) + 1
            if buy < len(labels) and "potion" in labels[buy]:
                state["potions_bought"] = int(state.get("potions_bought", 0) or 0) + 1
            return buy
        if leave is not None:
            return leave
        if buy is not None:
            return buy
    if lowered == "card_reward":
        card = index_of("select.pick", "reward.take_card")
        if card is not None:
            return card
    if lowered in ("reward_set", "reward", "card_reward", "rewards"):
        if extended:
            for index, label in enumerate(labels):
                if index < len(kinds) and kinds[index] in (
                        "reward.take_card", "native.reward_take") and "potion" in label:
                    state["potions_bought"] = int(
                        state.get("potions_bought", 0) or 0) + 1
                    return index
        take = index_of("reward.take_card", "native.reward_take")
        if take is not None:
            return take
        skip = index_of("reward.skip", "native.reward_skip")
        if skip is not None and not extended:
            return skip
    if extended and lowered in ("relic_choice", "relics", "relic_select",
                                "treasure_relic", "treasure_relic_select"):
        chosen = pick_or_confirm()
        if chosen is not None:
            return chosen
    if lowered in ("native_hand_select", "native_card_select", "simple_card_select"):
        chosen = index_of("select.confirm", "select.pick", "select.skip")
        if chosen is not None:
            return chosen
    if lowered in ("deck_card_select", "card_select", "card_reward_select"):
        chosen = pick_or_confirm()
        if chosen is not None:
            return chosen
    if extended and lowered in ("deck_upgrade_select", "upgrade_select",
                                "rest_site"):
        chosen = pick_or_confirm() if lowered != "rest_site" else None
        if chosen is not None:
            return chosen
        if lowered == "rest_site":
            smith = labelled("smith", "upgrade")
            if smith is not None:
                return smith
            chosen = pick_or_confirm()
            if chosen is not None:
                return chosen
    if lowered in ("event", "event_room") and extended:
        if state.get("event_chosen"):
            follow = index_of("event.continue", "select.confirm")
            if follow is not None:
                return follow
        choose = index_of("event.choose", "select.pick")
        if choose is not None:
            state["event_chosen"] = True
            return choose
    return min(arm, len(kinds) - 1)


# ---------------------------------------------------------------------------
# One episode


def _protocol() -> dict[str, Any]:
    from stpd.p1.v3.schema import TriState  # noqa: PLC0415
    from stpd.p1.v3.transport import (  # noqa: PLC0415 - lazy/portable
        Dhr1Receipt,
        Dhr1UnixServer,
        DirectReceiptStatus,
        read_commit_ack,
    )
    from stpd.p1.v3.vocab import Vocabulary  # noqa: PLC0415
    from stpd.p1.v3.wire import unpack_wire_row  # noqa: PLC0415
    return {"Dhr1Receipt": Dhr1Receipt, "Dhr1UnixServer": Dhr1UnixServer,
            "DirectReceiptStatus": DirectReceiptStatus,
            "read_commit_ack": read_commit_ack, "Vocabulary": Vocabulary,
            "unpack_wire_row": unpack_wire_row, "TriState": TriState}


def _pinned_command(dotnet: str, artifact: str, cpus: int | None) -> list[str]:
    """Pin to one CPU on Linux; run plainly on hosts without taskset."""
    command = [dotnet, artifact]
    if cpus and cpus > 0 and shutil.which("taskset"):
        try:
            available = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available = []
        if available:
            return ["taskset", "-c", str(available[0]), *command]
    return command


async def run_episode(*, socket_path: Path, seed: str, mode: str, arm: int,
                      dotnet: str, artifact: str, vocab_path: Path,
                      timeout_s: float, shadow: bool, profile: bool,
                      save: str | None, extended: bool,
                      character: str = "Defect", ascension: int = 0
                      ) -> dict[str, Any]:
    """One real episode; returns CPU costs and route coverage (no model)."""
    protocol = _protocol()
    vocabulary = protocol["Vocabulary"].loads(vocab_path.read_bytes())
    direct = protocol["DirectReceiptStatus"]
    value_state = protocol["TriState"].VALUE
    receipt_type = protocol["Dhr1Receipt"]
    scenes: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    acks: Counter[str] = Counter()
    scene_costs: dict[str, list[float]] = defaultdict(list)
    action_costs: dict[str, list[float]] = defaultdict(list)
    costs: list[float] = []
    state: dict[str, Any] = {}
    current_scene = "unspecified"
    previous_digest: tuple[Any, ...] | None = None
    repeat = 0
    pending_id: int | None = None
    commit_mark = 0
    terminal: Any = None
    failure: str | None = None
    control_reader: Any = None
    control_writer: Any = None
    control_start: float | None = None
    control_summary: dict[str, Any] | None = None
    invalid_save: dict[str, Any] | None = None
    control_identity: tuple[int, int] | None = None
    control_invalid = False
    host: Any = None
    clock: ProcessCpuClock | None = None
    last_cpu: float | None = None

    async def handler(request: Any) -> Any:
        nonlocal last_cpu, pending_id, commit_mark, terminal, clock, failure
        nonlocal current_scene, previous_digest, repeat, control_reader
        nonlocal control_writer, control_start, control_summary
        nonlocal invalid_save, control_invalid, control_identity
        if clock is None:
            clock = ProcessCpuClock(host.pid)
            last_cpu = clock.now_ms()
        if request.is_commit_ack:
            ack = protocol["read_commit_ack"](request)
            if pending_id is None or ack.receipt_id != pending_id:
                failure = "receipt_id_mismatch"
                return receipt_type(direct.EnvCrash, 0, 0, failure)
            now = clock.now_ms()
            cost = max(0.0, now - float(last_cpu or now))
            if ack.commit_status == direct.Delivered:
                costs.append(cost)
                scene_costs[current_scene].append(cost)
                action_costs[state.get("last_action", "unspecified")].append(cost)
            last_cpu = now
            acks[ack.commit_status.name] += 1
            if ack.terminal:
                terminal = ack
            if (save is not None and commit_mark in (1, 2)
                    and control_reader is None and not ack.terminal):
                control_invalid = commit_mark == 2
                control_identity = (request.snapshot_id, request.control_token)
                payload = "{}" if control_invalid else save
                control_reader, control_writer = await asyncio.open_unix_connection(
                    str(socket_path) + ".control")
                control_start = clock.now_ms()
                control_writer.write((json.dumps({"cmd": "load_save", "json": payload})
                                      + "\n").encode())
                await control_writer.drain()
                await asyncio.sleep(0.02)
            pending_id = None
            return receipt_type(direct.Delivered, 0, ack.receipt_id)
        try:
            if control_reader is not None:
                raw = await asyncio.wait_for(control_reader.readline(), 2.0)
                reply = json.loads(raw)
                if control_invalid:
                    invalid_save = {
                        "rejected": reply.get("ok") is False,
                        "identity_preserved": control_identity == (
                            request.snapshot_id, request.control_token),
                    }
                else:
                    control_summary = {
                        "accepted": reply.get("ok") is True,
                        "cpu_ms_until_next_request": max(
                            0.0, clock.now_ms() - float(control_start or clock.now_ms())),
                        "reply": _scrub(json.dumps(reply, sort_keys=True))}
                control_writer.close()
                await control_writer.wait_closed()
                control_reader = control_writer = None
            row = protocol["unpack_wire_row"](request.frame, vocabulary=vocabulary)
            scene = str(row.texts.text(int(row.scene.family_ref[0]))) or "unspecified"
            current_scene = scene
            scenes[scene] += 1
            if len(row.player.max_potions) and int(row.player.max_potions_state[0]) == value_state:
                capacity = int(row.player.max_potions[0])
                occupied = {
                    int(slot) for slot, valid in zip(
                        row.potions.slot, row.potions.slot_state, strict=True)
                    if int(valid) == value_state
                }
                if capacity > 0 and len(occupied) == capacity:
                    state["potion_belt_full"] = True
            digest = (row.header.observation_sha256, row.header.catalog_sha256)
            repeat = repeat + 1 if digest == previous_digest else 0
            previous_digest = digest
            if repeat >= 18:
                failure = "diagnostic_same_decision_loop"
                return receipt_type(direct.EnvCrash, 0, 0, failure)
            kinds: list[str] = []
            for kind_id, kind_ref in zip(row.actions.kind_id, row.actions.kind_ref,
                                         strict=True):
                definition = vocabulary.definition("action", int(kind_id))
                kinds.append(definition.id if definition
                             else str(row.texts.text(int(kind_ref))))
            if not kinds:
                failure = "decision_without_actions"
                return receipt_type(direct.EnvCrash, 0, 0, failure)
            labels = _labels(row, vocabulary)
            choice = choose_action(scene=scene, kinds=kinds, labels=labels, arm=arm,
                                   extended=extended, state=state)
            state["last_action"] = kinds[choice]
            actions[kinds[choice]] += 1
            commit_mark += 1
            pending_id = commit_mark
            return receipt_type(direct.Delivered, choice, commit_mark)
        except Exception as error:  # noqa: BLE001 - fail closed per request
            failure = getattr(error, "code", type(error).__name__)
            raise

    command = _pinned_command(dotnet, artifact, 1)
    env = dict(
        os.environ,
        STS2_HEADLESS_DIRECT="1",
        STS2_HEADLESS_SHADOW="1" if shadow else "0",
        STS2_HEADLESS_DIRECT_PROFILE="1" if profile else "0",
        STS2_HEADLESS_DIRECT_CHARACTER=character,
        STS2_HEADLESS_DIRECT_SEED=seed,
        STS2_HEADLESS_DIRECT_ASCENSION=str(int(ascension)),
        STS2_HEADLESS_DIRECT_SOCKET=str(socket_path),
        STS2_HEADLESS_DIRECT_VOCAB=str(vocab_path),
        STS2_HEADLESS_QUIET="1",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
    )
    if shadow:
        env["RL6_SHADOW"] = "1"
    if profile:
        env["RL6_PROFILE"] = "1"
    cpu_clock_source = "process_cpu_clock"
    rusage_before = children_rusage_core_ms()
    started = time.perf_counter()
    async with protocol["Dhr1UnixServer"](socket_path, handler,
                                          run_handler_in_thread=False) as server:
        host = await asyncio.create_subprocess_exec(
            *command, env=env, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        reader = asyncio.create_task(host.communicate())
        timed_out = False
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(reader), timeout_s)
        except TimeoutError:
            timed_out = True
            host.terminate()
            try:
                stdout, stderr = await asyncio.wait_for(asyncio.shield(reader), 2.0)
            except TimeoutError:
                host.kill()
                stdout, stderr = await reader
        if control_reader is not None:
            try:
                raw = await asyncio.wait_for(control_reader.readline(), 1.0)
                reply = json.loads(raw)
                if control_invalid:
                    invalid_save = {"rejected": reply.get("ok") is False,
                                    "identity_preserved": False}
                else:
                    control_summary = {"accepted": reply.get("ok") is True,
                                       "reply": _scrub(json.dumps(reply, sort_keys=True))}
            except (TimeoutError, ValueError):
                if not control_invalid:
                    control_summary = {"accepted": None, "reply": "unavailable"}
            control_writer.close()
            await control_writer.wait_closed()
            control_reader = control_writer = None
        server_stats = dict(server.stats)
    wall_seconds = time.perf_counter() - started
    rusage_after = children_rusage_core_ms()
    if clock is not None:
        cpu_clock_source = clock.source
    stdout_text = (stdout or b"").decode(errors="replace")
    stderr_text = (stderr or b"").decode(errors="replace")
    native_events: list[dict[str, Any]] = []
    parity: dict[str, Any] | None = None
    native_profile: dict[str, Any] | None = None
    for line in stdout_text.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict) or item.get("type") not in ("direct_exit", "error"):
            continue
        embedded = item.get("profile")
        if isinstance(embedded, dict) and embedded.get("schema") == "sts2.direct-profile-1":
            native_profile = embedded
        native_events.append({
            "type": item.get("type"),
            "status": _scrub(str(item.get("status") or "")),
            "detail": _scrub(str(item.get("detail") or item.get("message") or "")),
            "terminal": bool(item.get("terminal")),
            "outcome_class": item.get("outcome_class"),
            "reward": item.get("reward")})
        if item.get("terminal") and terminal is not None:
            parity = {
                "terminal": bool(item.get("terminal")),
                "reward_matches": abs(float(item.get("reward", 0.0))
                                      - float(terminal.reward)) < 1e-5,
                "outcome_matches": (item.get("outcome_class")
                                    == terminal.outcome_class)}
            if "shadow_compared" in item:
                parity.update({"shadow_samples": item.get("shadow_samples"),
                               "shadow_compared": item.get("shadow_compared"),
                               "shadow_parity": (item.get("shadow_samples")
                                                 == item.get("shadow_compared"))})
    # Profiling lines may be written to either stream by the native host.
    subphases = parse_subphase_lines(stderr_text + "\n" + stdout_text)
    child_cpu_ms = (rusage_after - rusage_before
                    if rusage_after is not None and rusage_before is not None else None)
    closed = terminal is not None and host.returncode == 0 and not failure
    return {
        "mode": mode,
        "seed": seed,
        "extended": extended,
        "closed": closed,
        "timed_out": timed_out,
        "returncode": host.returncode,
        "failure": failure,
        "native_events": native_events,
        "terminal": ({"outcome_class": terminal.outcome_class,
                      "reward": terminal.reward,
                      "step_index": terminal.step_index} if terminal else None),
        "parity": parity,
        "load_save": control_summary,
        "invalid_save": invalid_save,
        "native_profile": native_profile,
        "server_stats": server_stats,
        "acks": dict(acks),
        "scenes": dict(scenes),
        "actions": dict(actions),
        "states": {"shop_opened": bool(state.get("shop_opened")),
                   "potions_bought": int(state.get("potions_bought", 0) or 0),
                   "potion_belt_full": bool(state.get("potion_belt_full")),
                   "upgrade_chosen": bool(state.get("upgrade_chosen"))},
        "cpu": {
            "source": cpu_clock_source,
            "wall_seconds": wall_seconds,
            "delivered_requests": len(costs),
            "child_rusage_core_ms": child_cpu_ms,
            "core_ms": cost_stats(costs),
            "per_scene": _stats_dict(scene_costs),
            "per_action": _stats_dict(action_costs),
            "raw_core_ms": list(costs),
            "raw_scene_core_ms": dict(scene_costs),
            "raw_action_core_ms": dict(action_costs),
        },
        "subphases": subphases,
    }


# ---------------------------------------------------------------------------
# Save fixture for the load_save round trip


def generate_save(*, dotnet: str, artifact: str, directory: Path,
                  character: str = "Defect") -> str | None:
    path = directory / "initial.sav"
    messages = [
        {"cmd": "start_run", "character": character,
         "seed": "RL6ENGINEERLOAD", "ascension": 0},
        {"cmd": "write_continue_save", "path": str(path)},
    ]
    env = dict(os.environ, STS2_HEADLESS_DIRECT="0", STS2_HEADLESS_QUIET="1")
    try:
        run = subprocess.run([dotnet, artifact],
                             input="".join(json.dumps(item) + "\n"
                                           for item in messages),
                             capture_output=True, text=True, timeout=12, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if run.returncode or not path.is_file():
        return None
    return path.read_text()


# ---------------------------------------------------------------------------
# Report


def _merge_stats(episodes: list[dict[str, Any]], key: str) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = defaultdict(list)
    for episode in episodes:
        cpu = episode.get("cpu") or {}
        raw = cpu.get(key)
        if isinstance(raw, dict) and raw:
            for name, values in raw.items():
                merged[name].extend(float(value) for value in values)
            continue
        for name, stats in (cpu.get(key.replace("raw_", "")) or {}).items():
            if stats.get("count"):
                merged[name].extend([float(stats["mean"])] * int(stats["count"]))
    return merged


def build_report(*, mode: str, episodes: list[dict[str, Any]], options: dict[str, Any],
                 started_at: str, save_generated: bool | None = None) -> dict[str, Any]:
    completed = [episode for episode in episodes if episode.get("closed")]
    delivered = sum(int(episode.get("cpu", {}).get("delivered_requests", 0))
                    for episode in episodes)
    weighted: list[float] = []
    for episode in episodes:
        cpu = episode.get("cpu") or {}
        raw = cpu.get("raw_core_ms")
        if isinstance(raw, list) and raw:
            weighted.extend(float(value) for value in raw)
            continue
        stats = cpu.get("core_ms") or {}
        if stats.get("count"):
            weighted.extend([float(stats["mean"])] * int(stats["count"]))
    scenes = _stats_dict(_merge_stats(episodes, "raw_scene_core_ms"))
    actions = _stats_dict(_merge_stats(episodes, "raw_action_core_ms"))
    subphases: dict[str, list[float]] = defaultdict(list)
    for episode in episodes:
        for family in ("phases", "commit_wall", "frames"):
            for name, stats in (episode.get("subphases", {}).get(family) or {}).items():
                if stats.get("count"):
                    subphases[f"{family}.{name}"].extend(
                        [float(stats["mean"])] * int(stats["count"]))
    routes = {name: 0 for name in EXTENDED_ROUTES}
    for episode in episodes:
        scenes_seen = set(episode.get("scenes") or {})
        if "deck_card_select" in scenes_seen:
            routes["deck_card_select"] += 1
        if "shop" in scenes_seen or "shop_room" in scenes_seen:
            routes["shop"] += 1
        if "relic_choice" in scenes_seen:
            routes["relic_choice"] += 1
        # Chest relics emit `treasure_relic` (take/skip); it is the reachable
        # v0.111.0 route that stands in for a standalone relic choice screen.
        action_seen = set(episode.get("actions") or {})
        if any(name == "treasure_relic"
               or name.startswith("native.treasure_relic")
               or name.startswith("native.treasure_skip")
               for name in scenes_seen | action_seen):
            routes["treasure_relic"] += 1
        if "deck_upgrade_select" in scenes_seen:
            routes["deck_upgrade_select"] += 1
        if (episode.get("states") or {}).get("potion_belt_full"):
            routes["potion_belt"] += 1
        load_save = episode.get("load_save") or {}
        if load_save.get("accepted") is True:
            routes["load_save"] += 1
    profiles: dict[str, dict[str, int | float]] = {}
    profile_columns = ("count", "total_cpu_ms", "capture_ms", "preview_ms", "markov_ms",
                       "encode_ms", "commit_ms", "settle_ms", "alloc_kb")
    for episode in episodes:
        for bucket in (episode.get("native_profile") or {}).get("verbs", []):
            totals = profiles.setdefault(bucket["verb"], dict.fromkeys(profile_columns, 0))
            for metric in profile_columns:
                totals[metric] += bucket[metric]
    return {
        "schema": PROBE_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "started_at": started_at,
        "mode": mode,
        "options": options,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system().lower(),
            "machine": platform.machine(),
            "dotnet": options.get("dotnet"),
            "artifact": options.get("artifact"),
            "vocab": options.get("vocab"),
        },
        "episodes": episodes,
        "summary": {
            "episodes": len(episodes),
            "completed": len(completed),
            "delivered_requests": delivered,
            "cpu_core_ms": cost_stats(weighted),
            "scene_core_ms": scenes,
            "action_core_ms": actions,
            "subphase_core_ms": _stats_dict(subphases),
            "routes": routes,
            "native_profile_by_verb": dict(sorted(profiles.items())),
            "invalid_save_preserved": sum(
                (episode.get("invalid_save") or {}).get("rejected") is True
                and (episode.get("invalid_save") or {}).get("identity_preserved") is True
                for episode in episodes),
            "save_generated": save_generated,
        },
    }


def _cpu_source(report: dict[str, Any]) -> str:
    for episode in report.get("episodes") or []:
        source = (episode.get("cpu") or {}).get("source")
        if source:
            return str(source)
    return "unknown"


def render_markdown(report: dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    lines = [
        "# RL6 Friday Stage-1 Probe",
        "",
        f"- mode: `{report.get('mode')}`  episodes: {summary.get('episodes', 0)} "
        f"(completed {summary.get('completed', 0)})",
        f"- delivered CommitAcks: {summary.get('delivered_requests', 0)}",
        f"- CPU source: `{_cpu_source(report)}`",
        f"- shadow parity: {bool((report.get('options') or {}).get('shadow_parity'))}  "
        f"sub-phases: {bool((report.get('options') or {}).get('profile_subphases'))}",
        "",
        "## Aggregate core·ms per delivered request",
        "",
        "| metric | count | mean | p50 | p95 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    def row(name: str, stats: dict[str, Any] | None) -> str:
        stats = stats or {}
        if not stats.get("count"):
            return f"| {name} | 0 | - | - | - |"
        return (f"| {name} | {stats['count']} | {stats['mean']:.4f} | "
                f"{stats['p50']:.4f} | {stats['p95']:.4f} |")

    lines.append(row("all delivered", summary.get("cpu_core_ms")))
    lines += ["", "## Per scene (core·ms / delivered request)", "",
              "| scene | count | mean | p50 | p95 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    lines += [row(name, stats)
              for name, stats in (summary.get("scene_core_ms") or {}).items()]
    lines += ["", "## Per action (core·ms / delivered request)", "",
              "| action | count | mean | p50 | p95 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    lines += [row(name, stats)
              for name, stats in (summary.get("action_core_ms") or {}).items()]
    if summary.get("subphase_core_ms"):
        lines += ["", "## Sub-phases (ms)", "",
                  "| phase | count | mean | p50 | p95 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        lines += [row(name, stats)
                  for name, stats in summary["subphase_core_ms"].items()]
    profiles = summary.get("native_profile_by_verb") or {}
    if profiles:
        columns = ("count", "total_cpu_ms", "capture_ms", "preview_ms", "markov_ms",
                   "encode_ms", "commit_ms", "settle_ms", "alloc_kb")
        lines += ["", "## Native subphase totals by verb", "",
                  "| verb | " + " | ".join(columns) + " |",
                  "| --- |" + " ---: |" * len(columns)]
        lines += ["| " + name + " | " + " | ".join(
            str(values[key]) if key == "count" else f"{values[key]:.3f}"
            for key in columns) + " |" for name, values in profiles.items()]
    lines += ["", "## Extended routes", "",
              "| route | episodes covered |", "| --- | ---: |"]
    lines += [f"| {name} | {count} |"
              for name, count in (summary.get("routes") or {}).items()]
    lines += ["", "## Episodes", "",
              "| mode | seed | terminal | delivered | load_save | parity |",
              "| --- | --- | --- | ---: | --- | --- |"]
    for episode in report.get("episodes") or []:
        terminal = episode.get("terminal") or {}
        load_save = episode.get("load_save") or {}
        lines.append(
            f"| {episode.get('mode')} | {episode.get('seed')} | "
            f"{'yes' if episode.get('closed') else 'no'} | "
            f"{episode.get('cpu', {}).get('delivered_requests', 0)} | "
            f"{load_save.get('accepted')} | "
            f"{'yes' if (episode.get('parity') or {}).get('terminal') else 'n/a'} |")
        del terminal
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RL6 Friday Stage-1 real-environment probe")
    parser.add_argument("--dotnet", default=os.environ.get("RL6_PROBE_DOTNET"),
                        help="path to the .NET launcher (or RL6_PROBE_DOTNET)")
    parser.add_argument("--artifact", default=os.environ.get("RL6_PROBE_ARTIFACT"),
                        help="path to Sts2Headless.dll (or RL6_PROBE_ARTIFACT)")
    parser.add_argument("--vocab", default=os.environ.get("RL6_PROBE_VOCAB"),
                        help="path to the frozen p1v3 vocabulary (or RL6_PROBE_VOCAB)")
    parser.add_argument("--mode", choices=PROBE_MODES, default="core")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                        help="episodes per requested mode (default 3)")
    parser.add_argument("--shadow-parity", action="store_true",
                        help="run the native shadow comparison (STS2_HEADLESS_SHADOW=1)")
    parser.add_argument("--profile-subphases", action="store_true",
                        help="set RL6_DIRECT_PROFILE=1 / STS2_HEADLESS_DIRECT_PROFILE=1")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--seed-prefix", default=DEFAULT_SEED_PREFIX)
    parser.add_argument("--extended-seed-prefix", default=DEFAULT_EXTENDED_PREFIX)
    parser.add_argument("--character", default="Defect")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--skip-load-save", action="store_true",
                        help="do not generate/send the extended load_save round trip")
    parser.add_argument("--require-relic-choice", action="store_true",
                        help="also require the standalone relic_choice route; off by "
                             "default because RelicSelectCmd.FromChooseARelicScreen has "
                             "no reachable call site in v0.111.0 (chest relics emit "
                             "treasure_relic, which is required instead)")
    return parser


def _modes(mode: str) -> list[str]:
    return ["core", "extended"] if mode == "all" else [mode]


def _redacted_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "dotnet": Path(str(args.dotnet or "")).name,
        "artifact": Path(str(args.artifact or "")).name,
        "vocab": Path(str(args.vocab or "")).name,
        "shadow_parity": bool(args.shadow_parity),
        "profile_subphases": bool(args.profile_subphases),
        "episodes": int(args.episodes),
        "timeout_s": float(args.timeout),
        "character": args.character,
        "ascension": int(args.ascension),
        "skip_load_save": bool(args.skip_load_save),
        "require_relic_choice": bool(args.require_relic_choice),
    }


def probe_missing_routes(report: dict[str, Any], *, mode: str,
                         skip_load_save: bool = False,
                         require_relic_choice: bool = False) -> list[str]:
    """Required extended routes not covered by the measured episodes.

    ``relic_choice`` is opt-in: Codex verified no direct
    ``RelicSelectCmd.FromChooseARelicScreen`` call site in the scanned v0.111.0
    assembly, while chest relics already emit ``treasure_relic`` (take/skip).
    Every other extended route and the invalid-save preservation stay strict.
    """
    if "extended" not in _modes(mode):
        return []
    coverage = report["summary"]["routes"]
    required = [name for name in EXTENDED_ROUTES
                if (name != "load_save" or not skip_load_save)
                and (name != "relic_choice" or require_relic_choice)]
    missing = [name for name in required if coverage.get(name, 0) == 0]
    if not skip_load_save and report["summary"]["invalid_save_preserved"] == 0:
        missing.append("invalid_save_preserved")
    return sorted(set(missing))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    missing = [name for name in ("dotnet", "artifact", "vocab")
               if not getattr(args, name)]
    if missing:
        print(json.dumps({"schema": PROBE_SCHEMA,
                          "failed": "missing_inputs",
                          "missing": missing,
                          "detail": "--dotnet, --artifact and --vocab are required "
                                    "(or RL6_PROBE_DOTNET/ARTIFACT/VOCAB)"}, indent=1))
        return 2
    if args.episodes < 1:
        print(json.dumps({"schema": PROBE_SCHEMA, "failed": "episodes_must_be_positive"}))
        return 2
    dotnet, artifact = str(args.dotnet), str(args.artifact)
    vocab_path = Path(args.vocab)
    if not Path(dotnet).is_file() or not Path(artifact).is_file() \
            or not vocab_path.is_file():
        print(json.dumps({"schema": PROBE_SCHEMA, "failed": "input_not_a_file",
                          "detail": "dotnet/artifact/vocab must all be readable files"},
                         indent=1))
        return 2
    started_at = datetime.now(UTC).isoformat()
    work = (Path(args.work_dir) if args.work_dir else
            Path(tempfile.mkdtemp(prefix="rl6p-")))
    work.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []
    save: str | None = None
    save_generated: bool | None = None
    options = _redacted_options(args)
    try:
        for mode in _modes(args.mode):
            extended = mode == "extended"
            if extended and not args.skip_load_save:
                save = generate_save(dotnet=dotnet, artifact=artifact, directory=work,
                                     character=args.character)
                save_generated = save is not None
            prefix = args.extended_seed_prefix if extended else args.seed_prefix
            for index in range(args.episodes):
                seed = f"{prefix}{index + 1:02d}"
                try:
                    episode = asyncio.run(run_episode(
                        socket_path=work / f"dhr1-{mode}-{index}.sock", seed=seed,
                        mode=mode, arm=index, dotnet=dotnet, artifact=artifact,
                        vocab_path=vocab_path, timeout_s=args.timeout,
                        shadow=args.shadow_parity,
                        profile=args.profile_subphases,
                        save=save if (extended and index == 0) else None,
                        extended=extended, character=args.character,
                        ascension=args.ascension))
                except Exception as error:  # noqa: BLE001 - one episode never aborts the probe
                    episode = {
                        "mode": mode, "seed": seed, "extended": extended,
                        "closed": False, "timed_out": False, "returncode": None,
                        "failure": type(error).__name__, "native_events": [],
                        "terminal": None, "parity": None, "load_save": None,
                        "server_stats": {}, "acks": {}, "scenes": {}, "actions": {},
                        "states": {}, "subphases": parse_subphase_lines(""),
                        "cpu": {"source": "unavailable", "wall_seconds": 0.0,
                                "delivered_requests": 0,
                                "child_rusage_core_ms": None,
                                "core_ms": cost_stats([]), "per_scene": {},
                                "per_action": {}, "raw_core_ms": [],
                                "raw_scene_core_ms": {}, "raw_action_core_ms": {}}}
                episodes.append(episode)
                label = "closed" if episode["closed"] else "failed"
                print(f"RL6_PROBE mode={mode} seed={seed} {label} "
                      f"delivered={episode['cpu']['delivered_requests']}", flush=True)
    finally:
        if args.work_dir is None:
            shutil.rmtree(work, ignore_errors=True)
    report = build_report(mode=args.mode, episodes=episodes, options=options,
                          started_at=started_at, save_generated=save_generated)
    missing_routes = probe_missing_routes(
        report, mode=args.mode, skip_load_save=args.skip_load_save,
        require_relic_choice=args.require_relic_choice)
    terminal_verified = all(
        (episode.get("parity") or {}).get("reward_matches") is True
        and (episode.get("parity") or {}).get("outcome_matches") is True
        and (not args.shadow_parity or (
            (episode.get("parity") or {}).get("shadow_parity") is True
            and (episode.get("parity") or {}).get("shadow_compared", 0) > 0))
        for episode in episodes)
    report["missing_routes"] = missing_routes
    report["passed"] = (bool(episodes) and all(ep["closed"] for ep in episodes)
                        and terminal_verified and not missing_routes)
    json_path = md_path = None
    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        md_path = Path(args.output_md) if args.output_md else json_path.with_suffix(".md")
        md_path.write_text(render_markdown(report))
    if json_path is None:
        # No file requested: the full JSON is still the single stdout artifact.
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        print(json.dumps({
            "schema": PROBE_SCHEMA,
            "mode": args.mode,
            "episodes": len(episodes),
            "completed": report["summary"]["completed"],
            "passed": report["passed"],
            "cpu_core_ms": report["summary"]["cpu_core_ms"],
            "json": str(json_path),
            "markdown": str(md_path) if md_path else None,
        }, indent=1, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())
