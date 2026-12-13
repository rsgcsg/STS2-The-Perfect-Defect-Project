"""Closed-loop DHR1 TCP latency and R16 local full-chain bench.

The client is deliberately closed-loop: each connection sends one Decide,
waits for the complete 24-byte reply, sends one CommitAck, waits for its reply,
and only then starts the next Decide.  Nothing here is open-loop and nothing
substitutes internal stage timers for the client's observed round trip.

Legacy mode (no subcommand) keeps the R15 in-process ``Rl6InferenceRuntime``
behind ``Dhr1TcpServer`` and reports client RTTs plus the opt-in DHR1 timing
report.  ``--self-check-gil`` validates the scheduled-wake probe.

R16 subcommands:

* ``bench``: production ``inference_service rl6-dhr1`` subprocesses, real
  MFast CPU inference, a paced synthetic or native worker load, rollout sidecar
  row timeliness, and an optional real CPU PPO learner/reload loop.
* ``matrix``: repeat short paired cases and report per-connection deltas.
* ``simulate``: arithmetic projection from the R15 peer intervals.  It is
  explicitly not an A100 or hardware-roofline measurement.

The fixed frame is the synthetic P1v3 combat fixture under
``python/tests/fixtures/rl6_dhr1``.  It is not a game asset or a Human row.
No site address, local path, credential or model weight is written to the
output.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import math
import os
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.rl6_sidecar import (
    _FLAG_COMBAT,
    _FLAG_HAS_SNAPSHOT_PAIR,
    _FLAG_TERMINAL,
    decode_binary_sidecar,
    is_binary_sidecar_bytes,
)
from stpd.p1.v3.batch import open_page
from stpd.p1.v3.timing import GilProbe
from stpd.p1.v3.transport import (
    AsyncDhr1TcpClient,
    CommitAckPayload,
    Dhr1TcpServer,
    DirectReceiptStatus,
)
from stpd.rl.rl6_checkpoint import Rl6CheckpointError, Rl6WeightPublisher, load_checkpoint
from stpd.rl.rl6_runner import _sidecar_for

PY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_ROOT.parent
FRAME_PATH = PY_ROOT / "tests" / "fixtures" / "rl6_dhr1" / "fixed-combat-frame.b64"
VOCAB_PATH = REPO_ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"
FRAME_SHA256 = "52402ed4624db04ae2dcc505dd9000f8f0aa9f940a3444eaeb249dde311fc308"
NATIVE_VOCAB_PATH = (REPO_ROOT / "components" / "direct-host" / "fixtures"
                     / "p1v3_vocab_sts2_v01110.json")
BENCH_SCHEMA = "stpd/rl6-r16-loopback-bench-1"
MATRIX_SCHEMA = "stpd/rl6-r16-loopback-matrix-1"
SIMULATE_SCHEMA = "stpd/rl6-r16-loopback-simulate-1"


@dataclass(frozen=True)
class IntervalProfile:
    """One R15 closed-loop pacing scale, observed on 3,072 nominal slots."""

    name: str
    base_ms: float
    min_ms: float
    max_ms: float
    observed_td_mhz: float | None
    source: str
    slots: int = 3_072


# The two ranges are the R15 ``nominal_slot_cycle_ms`` values, i.e. the
# all-arm ACK interval on 3,072 nominal live slots.  The base is their midpoint;
# the bench uses these as pacing targets, never as a local service-time claim.
R15_PROFILES: dict[str, IntervalProfile] = {
    "r15-w4": IntervalProfile(
        "r15-w4", base_ms=124.735, min_ms=120.77, max_ms=128.70,
        observed_td_mhz=83.581,
        source="rl6-fifteenth-round/matched.txt:13"),
    "r15-w8": IntervalProfile(
        "r15-w8", base_ms=91.415, min_ms=88.63, max_ms=94.20,
        observed_td_mhz=118.407,
        source="rl6-fifteenth-round/matched.txt:59"),
}


@dataclass(frozen=True)
class BenchConfig:
    processes: int = 1
    connections: int = 8
    shard_mode: str = "interleaved"
    profile: str = "r15-w4"
    interval_ms: float | None = None
    jitter: str = "uniform"
    jitter_ms: float | None = None
    jitter_sigma: float = 0.15
    alignment: str = "staggered"
    seconds: float = 3.0
    warmup_seconds: float = 0.75
    drain_seconds: float = 3.0
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 30.0
    model: str = "MFast-192"
    device: str = "cpu"
    vocabulary: Path | None = None
    max_batch_rows: int = 512
    max_wait_ms: float = 8.0
    episode_chunk_steps: int = 8
    sidecar_format: str = "json"
    timing_every: int = 1
    async_staging: bool = False
    async_fetch: bool = False
    greedy_worker_fraction: float = 0.0
    seed: int = 1601
    scan_interval_ms: float = 10.0
    scan_settle_ms: float = 250.0
    learner: bool = False
    learner_steps: int = 1
    learner_wall_seconds: float = 30.0
    learner_microbatch_rows: int = 32
    learner_grad_accum_steps: int = 2
    learner_min_new_rows: int = 32
    learner_publish_every: int = 1
    client_kind: str = "synthetic"
    native_command: str | None = None
    native_cwd: Path | None = None
    native_workers: int = 0
    native_episodes: int = 2
    native_timeout_s: float = 120.0
    native_seed_prefix: str = "R16LOCAL"
    native_vocabulary: Path | None = None
    output: Path | None = None


@dataclass(frozen=True)
class MatrixConfig:
    preset: str = "quick"
    repeats: int = 3
    seconds: float = 2.0
    warmup_seconds: float = 0.5
    drain_seconds: float = 3.0
    processes: int = 1
    connections: int = 8
    model: str = "MFast-192"
    device: str = "cpu"
    max_batch_rows: int = 512
    max_wait_ms: float = 8.0
    episode_chunk_steps: int = 8
    timing_every: int = 1
    seed: int = 1601
    output: Path | None = None
    output_dir: Path | None = None
    fail_fast: bool = False


@dataclass(frozen=True)
class SimulateConfig:
    profile: str = "r15-w4"
    slots: int = 3_072
    interval_ms: float | None = None
    jitter: str = "uniform"
    jitter_ms: float | None = None
    jitter_sigma: float = 0.15
    rows_per_decision: float = 1.0
    ack_fraction: float = 1.0
    threshold_mhz: float = 160.0
    upper_bound_mhz: float | None = None
    draws: int = 20_000
    output: Path | None = None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--warmup-seconds", type=float, default=1.0)
    parser.add_argument("--max-batch-rows", type=int, default=16)
    parser.add_argument("--max-wait-ms", type=float, default=2.0)
    parser.add_argument("--timing-every", type=int, default=1,
                        help="sample every N-th Decide (0=off, 1=all)")
    parser.add_argument("--gil-probe-hz", type=float, default=0.0,
                        help="scheduled-wake lateness probe rate (0=off)")
    parser.add_argument("--model", choices=("MFast-192", "MFast-256"),
                        default="MFast-192")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--request-timeout-s", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--self-check-gil", action="store_true")
    parser.add_argument("--phase-seconds", type=float, default=2.0)
    return parser


def _load_frame() -> bytes:
    raw = base64.b64decode(FRAME_PATH.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FRAME_SHA256:
        raise SystemExit(f"fixed frame digest mismatch: {digest}")
    return raw


def _percentiles_ms(values_ns: list[int]) -> dict[str, Any]:
    if not values_ns:
        return {"count": 0}
    ordered = sorted(values_ns)
    count = len(ordered)
    return {
        "count": count,
        "p50_ms": ordered[count // 2] / 1_000_000.0,
        "p95_ms": ordered[min(count - 1, (count * 95) // 100)] / 1_000_000.0,
        "p99_ms": ordered[min(count - 1, (count * 99) // 100)] / 1_000_000.0,
        "max_ms": ordered[-1] / 1_000_000.0,
        "mean_ms": sum(ordered) / count / 1_000_000.0,
    }


def _validate(args: argparse.Namespace) -> None:
    if args.connections <= 0:
        raise SystemExit("--connections must be positive")
    if not all(math.isfinite(value) and value > 0 for value in
               (args.seconds, args.request_timeout_s, args.phase_seconds)):
        raise SystemExit("durations must be finite and positive")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds < 0:
        raise SystemExit("--warmup-seconds must be non-negative")
    if args.max_batch_rows <= 0:
        raise SystemExit("--max-batch-rows must be positive")
    if not math.isfinite(args.max_wait_ms) or args.max_wait_ms < 0:
        raise SystemExit("--max-wait-ms must be non-negative")
    if args.timing_every < 0:
        raise SystemExit("--timing-every must be non-negative")
    if not math.isfinite(args.gil_probe_hz) or args.gil_probe_hz < 0:
        raise SystemExit("--gil-probe-hz must be non-negative")
    if args.torch_threads <= 0:
        raise SystemExit("--torch-threads must be positive")


def _ack(receipt: Any, *, episode_id: int, step_index: int) -> CommitAckPayload:
    return CommitAckPayload(
        receipt_id=receipt.receipt_id,
        commit_status=DirectReceiptStatus.Delivered,
        terminal=False,
        outcome_class=0,
        ascension=10,
        combat=True,
        reward=0.0,
        hp_target=1.0,
        episode_id=episode_id,
        step_index=step_index,
    )


async def _client(
    index: int,
    *,
    port: int,
    frame: bytes,
    warmup_until_ns: int,
    ready_state: dict[str, int],
    ready_event: asyncio.Event,
    start_event: asyncio.Event,
    stop_event: asyncio.Event,
    timeout_s: float,
) -> dict[str, Any]:
    control_token = 0x1000 + index
    snapshot_id = 1_000_000 * (index + 1)
    step_index = 0
    decide_rtt: list[int] = []
    ack_rtt: list[int] = []
    errors: dict[str, int] = {}
    first_ns = 0
    last_ns = 0
    async with AsyncDhr1TcpClient("127.0.0.1", port) as client:
        try:
            while time.perf_counter_ns() < warmup_until_ns:
                receipt = await asyncio.wait_for(
                    client.exchange(frame, snapshot_id, control_token),
                    timeout=timeout_s)
                if receipt.status is not DirectReceiptStatus.Delivered:
                    errors[receipt.status.name] = errors.get(
                        receipt.status.name, 0) + 1
                    break
                ack = _ack(receipt, episode_id=index + 1,
                           step_index=step_index)
                await asyncio.wait_for(
                    client.send_commit_ack(
                        ack, next_snapshot_id=snapshot_id + 1,
                        control_token=control_token),
                    timeout=timeout_s)
                snapshot_id += 1
                step_index += 1
        finally:
            # Always release the warmup barrier, including on a failed round.
            ready_state["count"] += 1
            if ready_state["count"] >= ready_state["total"]:
                ready_event.set()
        await start_event.wait()
        while not stop_event.is_set():
            started_ns = time.perf_counter_ns()
            receipt = await asyncio.wait_for(
                client.exchange(frame, snapshot_id, control_token),
                timeout=timeout_s)
            decide_done_ns = time.perf_counter_ns()
            if receipt.status is not DirectReceiptStatus.Delivered:
                errors[receipt.status.name] = errors.get(
                    receipt.status.name, 0) + 1
                break
            ack = _ack(receipt, episode_id=index + 1,
                       step_index=step_index)
            ack_receipt = await asyncio.wait_for(
                client.send_commit_ack(
                    ack, next_snapshot_id=snapshot_id + 1,
                    control_token=control_token),
                timeout=timeout_s)
            ack_done_ns = time.perf_counter_ns()
            if ack_receipt.status is not DirectReceiptStatus.Delivered:
                errors[f"ack_{ack_receipt.status.name}"] = errors.get(
                    f"ack_{ack_receipt.status.name}", 0) + 1
                break
            decide_rtt.append(decide_done_ns - started_ns)
            ack_rtt.append(ack_done_ns - decide_done_ns)
            if first_ns == 0:
                first_ns = started_ns
            last_ns = ack_done_ns
            snapshot_id += 1
            step_index += 1
    return {
        "index": index,
        "decisions": len(decide_rtt),
        "commit_acks": len(ack_rtt),
        "errors": errors,
        "decide_rtt": decide_rtt,
        "commit_ack_rtt": ack_rtt,
        "first_ns": first_ns,
        "last_ns": last_ns,
    }


async def _run_loopback(args: argparse.Namespace,
                        frame: bytes) -> dict[str, Any]:
    probe = GilProbe(args.gil_probe_hz) if args.gil_probe_hz > 0 else None
    if probe is not None:
        probe.start()
    with tempfile.TemporaryDirectory(prefix="rl6-dhr1-loopback-") as temporary:
        runtime = Rl6InferenceRuntime(
            args.model,
            device="cpu",
            vocabulary_path=VOCAB_PATH,
            shard_dir=Path(temporary) / "shards",
            max_batch_rows=args.max_batch_rows,
            max_wait_ms=args.max_wait_ms,
            require_commit_ack=True,
            use_cuda_graph=False,
            compile_inference=False,
            episode_chunk_steps=8,
            page_prefix="bench",
        )
        server = Dhr1TcpServer(
            "127.0.0.1", 0, runtime.async_handle_request,
            max_connections=max(8, args.connections * 2),
            timing_sample_every=args.timing_every)
        try:
            await server.start()
            assert server.bound_port is not None
            ready_state = {"count": 0, "total": args.connections}
            ready_event = asyncio.Event()
            start_event = asyncio.Event()
            stop_event = asyncio.Event()
            warmup_until_ns = (time.perf_counter_ns()
                               + int(args.warmup_seconds * 1e9))
            tasks = [
                asyncio.create_task(_client(
                    index, port=int(server.bound_port), frame=frame,
                    warmup_until_ns=warmup_until_ns,
                    ready_state=ready_state, ready_event=ready_event,
                    start_event=start_event, stop_event=stop_event,
                    timeout_s=args.request_timeout_s))
                for index in range(args.connections)
            ]
            # The clients finish their warmup round and park on the gate; the
            # timing window opens only after every connection is ready and the
            # recorder has dropped its warmup samples.
            await asyncio.wait_for(
                ready_event.wait(), timeout=args.warmup_seconds + 60.0)
            server.reset_timing()
            if probe is not None:
                probe.reset()
            measure_start_ns = time.perf_counter_ns()
            start_event.set()
            await asyncio.sleep(args.seconds)
            stop_event.set()
            results = await asyncio.gather(*tasks)
            measure_end_ns = time.perf_counter_ns()
            timing = server.timing_snapshot()
            server_stats = await server.close()
        finally:
            if server._protocol_impl is not None:  # pragma: no cover - failure path
                await server.close()
            if probe is not None:
                probe.stop()
                probe_report = probe.snapshot()
                probe = None
            else:
                probe_report = {"enabled": False}
            runtime_stats = runtime.close()
    decide_rtt = [value for result in results
                  for value in result["decide_rtt"]]
    ack_rtt = [value for result in results
               for value in result["commit_ack_rtt"]]
    first_ns = min((result["first_ns"] for result in results
                    if result["first_ns"] > 0), default=0)
    last_ns = max((result["last_ns"] for result in results), default=0)
    active_seconds = ((last_ns - first_ns) / 1e9
                      if first_ns and last_ns > first_ns else 0.0)
    observed_seconds = max(0.0, (measure_end_ns - measure_start_ns) / 1e9)
    decisions = len(decide_rtt)
    errors: dict[str, int] = {}
    for result in results:
        for name, count in result["errors"].items():
            errors[name] = errors.get(name, 0) + count
    return {
        "schema": "stpd/rl6-dhr1-loopback-1",
        "transport": "tcp",
        "frame": {"bytes": len(frame), "sha256": FRAME_SHA256},
        "config": {
            "connections": args.connections,
            "seconds": args.seconds,
            "warmup_seconds": args.warmup_seconds,
            "max_batch_rows": args.max_batch_rows,
            "max_wait_ms": args.max_wait_ms,
            "timing_every": args.timing_every,
            "gil_probe_hz": args.gil_probe_hz,
            "model": args.model,
            "torch_threads": args.torch_threads,
        },
        "client": {
            "decisions": decisions,
            "commit_acks": len(ack_rtt),
            "errors": errors,
            "observed_seconds": observed_seconds,
            "active_seconds": active_seconds,
            "throughput_decisions_per_s": (
                decisions / observed_seconds if observed_seconds > 0 else 0.0),
            "throughput_decisions_per_h": (
                decisions / observed_seconds * 3600.0
                if observed_seconds > 0 else 0.0),
            "decide_rtt_ms": _percentiles_ms(decide_rtt),
            "commit_ack_rtt_ms": _percentiles_ms(ack_rtt),
        },
        "server": server_stats,
        "dhr1_timing": timing,
        "gil_probe": probe_report,
        "runtime": runtime_stats,
    }


def _spin_python(stop: threading.Event) -> None:
    value = 0
    while not stop.is_set():
        for index in range(1000):
            value += index


def _spin_torch(stop: threading.Event) -> None:
    matrix = torch.randn(512, 512)
    while not stop.is_set():
        matrix @ matrix


def _phase(probe: GilProbe, seconds: float) -> dict[str, Any]:
    probe.reset()
    time.sleep(seconds)
    return probe.snapshot()


def _run_gil_self_check(args: argparse.Namespace) -> dict[str, Any]:
    hz = args.gil_probe_hz or 100.0
    torch.set_num_threads(1)
    probe = GilProbe(hz)
    probe.start()
    phases: dict[str, Any] = {}
    try:
        phases["baseline"] = _phase(probe, args.phase_seconds)
        for name, target in (("python_spin", _spin_python),
                             ("torch_cpu_spin", _spin_torch)):
            stop = threading.Event()
            thread = threading.Thread(target=target, args=(stop,), daemon=True)
            thread.start()
            try:
                phases[name] = _phase(probe, args.phase_seconds)
            finally:
                stop.set()
                thread.join(timeout=10.0)
        old_interval = sys.getswitchinterval()
        sys.setswitchinterval(0.001)
        stop = threading.Event()
        thread = threading.Thread(target=_spin_python, args=(stop,), daemon=True)
        thread.start()
        try:
            phases["python_spin_switch_1ms"] = _phase(probe, args.phase_seconds)
        finally:
            stop.set()
            thread.join(timeout=10.0)
            sys.setswitchinterval(old_interval)
    finally:
        probe.stop()
    return {
        "schema": "stpd/rl6-gil-probe-self-check-1",
        "hz": hz,
        "phase_seconds": args.phase_seconds,
        "phases": phases,
        "interpretation": "wake lateness is a proxy (GIL reacquisition plus OS "
                          "timer/scheduler).  A pure-Python GIL holder should "
                          "raise p99 by about one switch interval; a torch CPU "
                          "kernel that releases the GIL should not; the 1 ms "
                          "switch-interval phase should track it.  This is "
                          "sensitivity evidence, not a per-thread GIL timer.",
    }


def _profile_values(profile: str, interval_ms: float | None,
                    jitter_ms: float | None) -> dict[str, Any]:
    """Resolve one pacing scale without treating it as a local measurement."""
    if profile == "custom":
        if interval_ms is None or interval_ms <= 0:
            raise SystemExit("--profile custom needs a positive --interval-ms")
        base = float(interval_ms)
        half = float(jitter_ms) if jitter_ms is not None else 0.0
        return {"name": "custom", "base_ms": base,
                "min_ms": max(0.001, base - half), "max_ms": base + half,
                "observed_td_mhz": None, "slots": 3_072,
                "source": "operator --interval-ms"}
    try:
        item = R15_PROFILES[profile]
    except KeyError:
        raise SystemExit(f"unknown interval profile: {profile}") from None
    return {"name": item.name, "base_ms": item.base_ms,
            "min_ms": item.min_ms, "max_ms": item.max_ms,
            "observed_td_mhz": item.observed_td_mhz, "slots": item.slots,
            "source": item.source}


def _interval_ns(rng: random.Random, *, base_ms: float, jitter: str,
                 jitter_ms: float, sigma: float) -> int:
    if jitter == "none":
        value_ms = base_ms
    elif jitter == "uniform":
        value_ms = base_ms + rng.uniform(-jitter_ms, jitter_ms)
    elif jitter == "lognormal":
        value_ms = base_ms * math.exp(rng.gauss(0.0, sigma))
        value_ms = min(2.0 * base_ms, max(0.5 * base_ms, value_ms))
    else:  # pragma: no cover - validated by the parser
        raise ValueError(f"unsupported jitter: {jitter}")
    return max(1, int(value_ms * 1_000_000))


def _phase_offset_ns(index: int, connections: int, *, base_ms: float,
                     alignment: str, rng: random.Random) -> int:
    if alignment == "aligned":
        return 0
    if alignment == "staggered":
        return int((index / max(1, connections)) * base_ms * 1_000_000)
    if alignment == "random":
        return int(rng.uniform(0.0, base_ms) * 1_000_000)
    raise ValueError(f"unsupported alignment: {alignment}")


def _summarize_ns(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    count = len(ordered)
    return {
        "count": count,
        "mean_ms": sum(ordered) / count / 1_000_000.0,
        "p50_ms": ordered[count // 2] / 1_000_000.0,
        "p95_ms": ordered[min(count - 1, (count * 95) // 100)] / 1_000_000.0,
        "p99_ms": ordered[min(count - 1, (count * 99) // 100)] / 1_000_000.0,
        "max_ms": ordered[-1] / 1_000_000.0,
    }


def _summarize_ms(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    count = len(ordered)
    return {
        "count": count,
        "median": ordered[count // 2],
        "mean": sum(ordered) / count,
        "p95": ordered[min(count - 1, (count * 95) // 100)],
        "max": ordered[-1],
    }


def _git_revision() -> str:
    env = dict(os.environ)
    for key in list(env):
        if key == "GIT_CONFIG_COUNT" or key.startswith("GIT_CONFIG_KEY_") \
                or key.startswith("GIT_CONFIG_VALUE_"):
            env.pop(key, None)
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, env=env,
            capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else "unknown"


def _service_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (str(PY_ROOT) if not existing
                         else str(PY_ROOT) + os.pathsep + existing)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _tail(path: Path, limit: int = 2_000) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _stop_process(process: subprocess.Popen[Any], *, timeout_s: float = 20.0) -> int:
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            process.wait(timeout=10.0)
    return int(process.returncode if process.returncode is not None else -1)


def _service_command(*, port: int, ready: Path, report: Path, shard_dir: Path,
                     prefix: str, config: BenchConfig, vocabulary: Path,
                     publish_dir: Path | None) -> list[str]:
    command = [
        sys.executable, "-m", "stpd.p1.inference_service", "rl6-dhr1",
        "--listen", f"tcp://127.0.0.1:{port}",
        "--ready-file", str(ready), "--report", str(report),
        "--shard-dir", str(shard_dir), "--page-prefix", prefix,
        "--device", config.device, "--model", config.model,
        "--vocabulary", str(vocabulary),
        "--max-batch-rows", str(config.max_batch_rows),
        "--max-wait-ms", str(config.max_wait_ms),
        "--episode-chunk-steps", str(config.episode_chunk_steps),
        "--sidecar-format", config.sidecar_format,
        "--max-connections", str(max(64, config.connections * 2)),
        "--dhr1-timing-every", str(config.timing_every),
    ]
    if config.timing_every > 0:
        command.append("--sample-metrics")
    if config.async_staging:
        command.append("--async-staging")
    if config.async_fetch:
        command.append("--async-fetch")
    if config.greedy_worker_fraction > 0:
        command += ["--greedy-worker-fraction",
                    str(config.greedy_worker_fraction)]
    if publish_dir is not None:
        command += ["--publish-dir", str(publish_dir),
                    "--poll-interval-s", "0.2"]
    return command


def _wait_ready(services: list[dict[str, Any]], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        failed = False
        for service in services:
            process = service["process"]
            if process.poll() is not None:
                raise RuntimeError(
                    f"service {service['index']} exited before ready "
                    f"(rc={process.returncode}): "
                    f"{_tail(service['log']).strip()[-600:]}")
            if service["port"] is None and service["ready"].exists():
                try:
                    value = json.loads(service["ready"].read_text())
                    service["port"] = int(value["bound_port"])
                except (OSError, KeyError, ValueError, json.JSONDecodeError):
                    failed = True
        if not failed and all(service["port"] is not None
                              for service in services):
            return
        time.sleep(0.05)
    raise RuntimeError(f"inference services were not ready in {timeout_s:.0f}s")


def _read_benchmark_sidecar(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if not is_binary_sidecar_bytes(raw):
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("rollout sidecar must be an object")
        return value
    header, cols = decode_binary_sidecar(raw)
    rows = []
    for index, flags in enumerate(cols["flags"]):
        row = {
            "step_index": int(cols["step"][index]),
            "terminal": bool(int(flags) & _FLAG_TERMINAL),
            "combat": bool(int(flags) & _FLAG_COMBAT),
            "outcome_class": int(cols["outcome_class"][index]),
            "ascension": int(cols["ascension"][index]),
            "reward": float(cols["reward"][index]),
            "hp": float(cols["hp_target"][index]),
            "episode_id": header["trajectories"][int(cols["traj_idx"][index])],
        }
        if int(flags) & _FLAG_HAS_SNAPSHOT_PAIR:
            row["snapshot_id"] = int(cols["snap_current"][index])
            row["next_snapshot_id"] = int(cols["snap_successor"][index])
            row["bootstrap_successor_snapshot_id"] = row["next_snapshot_id"]
        rows.append(row)
    return {**header, "rows": rows}


class _SidecarScanner:
    """Poll committed pages and timestamp when the native page marker appears."""

    def __init__(self, shard_dir: Path, prefixes: set[str], *,
                 interval_ms: float, settle_ms: float,
                 row_identity: str = "receipt_id") -> None:
        self.row_identity = row_identity
        self.shard_dir = shard_dir
        self.prefixes = prefixes
        self.interval_s = max(0.001, interval_ms / 1000.0)
        self.settle_s = max(0.0, settle_ms / 1000.0)
        self.rows: dict[tuple[str, int | tuple[int | str, int]], dict[str, Any]] = {}
        self.files: dict[str, dict[str, Any]] = {}
        self.parse_errors = 0
        self.duplicate_rows = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, name="rl6-r16-sidecar-scan", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.scan_once()
            self._stop.wait(self.interval_s)

    def scan_once(self) -> int:
        before = len(self.files)
        for page in sorted(self.shard_dir.glob("*.p1v3page")):
            path = _sidecar_for(page)
            if path.name in self.files:
                continue
            seen_ns = time.perf_counter_ns()
            try:
                value = _read_benchmark_sidecar(path)
                with open_page(page, check_rows=False) as wire_page:
                    if (value.get("page_id") != wire_page.page_id
                            or value.get("page_sha256") != wire_page.page_sha256.hex()
                            or len(value.get("rows") or ()) != wire_page.row_count):
                        raise ValueError("benchmark page and sidecar disagree")
            except (OSError, ValueError, KeyError, IndexError):
                self.parse_errors += 1
                continue
            page_id = str(value.get("page_id") or "")
            prefix = page_id.split("-", 1)[0]
            if prefix not in self.prefixes:
                continue
            self.files[path.name] = value
            for index, row in enumerate(value.get("rows") or ()):
                try:
                    if self.row_identity == "page_row":
                        row_id = (page_id, index)
                    elif self.row_identity == "episode_step":
                        match = re.search(r"(?:^|-)ep([0-9a-f]{16})(?![0-9a-f])", row["episode_id"])
                        if match is None:
                            raise ValueError("binary trajectory lacks the benchmark episode id")
                        row_id = (int(match[1], 16), int(row["step_index"]))
                    else:
                        row_id = int(row["receipt_id"])
                except (KeyError, TypeError, ValueError):
                    self.parse_errors += 1
                    continue
                key = (prefix, row_id)
                if key in self.rows:
                    self.duplicate_rows += 1
                    continue
                self.rows[key] = {
                    "seen_ns": seen_ns, "page_id": page_id,
                    "page_rows": int(value.get("row_count") or 0),
                    "row": row,
                }
        return len(self.files) - before

    def finish(self) -> dict[tuple[str, int | tuple[int | str, int]], dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self.scan_once()
        deadline = time.monotonic() + max(2.0, self.settle_s * 4)
        quiet_since = time.monotonic()
        while time.monotonic() < deadline:
            if self.scan_once():
                quiet_since = time.monotonic()
            elif time.monotonic() - quiet_since >= self.settle_s:
                break
            time.sleep(min(0.05, self.interval_s))
        return dict(self.rows)


@dataclass
class _ClientResult:
    index: int
    process: int
    attempts: int = 0
    delivered: int = 0
    ack_attempts: int = 0
    ack_delivered: int = 0
    warmup_attempts: int = 0
    warmup_decisions: int = 0
    warmup_acks: int = 0
    measure_attempts: int = 0
    measure_delivered: int = 0
    measure_ack_attempts: int = 0
    measure_ack_delivered: int = 0
    incomplete_rounds: int = 0
    decide_rtt_ns: list[int] = field(default_factory=list)
    ack_rtt_ns: list[int] = field(default_factory=list)
    measure_decide_rtt_ns: list[int] = field(default_factory=list)
    measure_ack_rtt_ns: list[int] = field(default_factory=list)
    peer_interval_ns: list[int] = field(default_factory=list)
    pacing_lag_ns: list[int] = field(default_factory=list)
    expected: dict[int, dict[str, Any]] = field(default_factory=dict)
    errors: dict[str, int] = field(default_factory=dict)
    failure: str | None = None
    first_measure_ns: int = 0
    last_ack_ns: int = 0


async def _sleep_until(target_ns: int, stop_event: asyncio.Event) -> bool:
    while True:
        delay_s = (target_ns - time.perf_counter_ns()) / 1e9
        if delay_s <= 0:
            return not stop_event.is_set()
        if stop_event.is_set():
            return False
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(),
                                   timeout=min(delay_s, 0.25))
        if stop_event.is_set():
            return False


async def _bench_client(
    index: int, *, process: int, port: int, frame: bytes,
    config: BenchConfig, profile: dict[str, Any], jitter_ms: float,
    start_event: asyncio.Event, ready_state: dict[str, int],
    ready_event: asyncio.Event, stop_event: asyncio.Event,
    window: dict[str, int],
) -> _ClientResult:
    result = _ClientResult(index=index, process=process)
    rng = random.Random(config.seed * 1_000_003 + index)
    control_token = 0x5000 + index
    snapshot_id = 1_000_000 * (index + 1)
    step_index = 0
    phase_ns = _phase_offset_ns(
        index, config.connections, base_ms=profile["base_ms"],
        alignment=config.alignment, rng=rng)
    ready_marked = False

    def mark_ready() -> None:
        nonlocal ready_marked
        if ready_marked:
            return
        ready_marked = True
        ready_state["count"] += 1
        if ready_state["count"] >= ready_state["total"]:
            ready_event.set()

    def note(*, receipt: Any, snapshot: int, step: int, ack_ns: int,
             phase: str) -> dict[str, Any]:
        item = {
            "connection": index, "process": process, "phase": phase,
            "ack_ns": ack_ns, "snapshot_id": snapshot, "step_index": step,
            "receipt_id": int(receipt.receipt_id),
            "next_snapshot_id": snapshot + 1,
            "next_decide_snapshot": None,
            "terminal": False, "reward": 0.0, "hp_target": 1.0,
            "outcome_class": 0, "ascension": 10, "combat": True,
            "episode_id": index + 1,
        }
        result.expected[int(receipt.receipt_id)] = item
        return item

    async def round_trip(phase: str) -> tuple[Any, Any, int, int]:
        nonlocal snapshot_id, step_index
        started_ns = time.perf_counter_ns()
        result.attempts += 1
        if phase == "warmup":
            result.warmup_attempts += 1
        else:
            result.measure_attempts += 1
        receipt = await asyncio.wait_for(
            client.exchange(frame, snapshot_id, control_token),
            timeout=config.request_timeout_s)
        reply_ns = time.perf_counter_ns()
        if receipt.status is not DirectReceiptStatus.Delivered:
            result.errors[receipt.status.name] = result.errors.get(
                receipt.status.name, 0) + 1
            raise RuntimeError(f"decide_{receipt.status.name}")
        result.delivered += 1
        if phase == "measure":
            result.measure_delivered += 1
        ack = _ack(receipt, episode_id=index + 1, step_index=step_index)
        result.ack_attempts += 1
        if phase == "measure":
            result.measure_ack_attempts += 1
        ack_receipt = await asyncio.wait_for(
            client.send_commit_ack(
                ack, next_snapshot_id=snapshot_id + 1,
                control_token=control_token),
            timeout=config.request_timeout_s)
        ack_ns = time.perf_counter_ns()
        if ack_receipt.status is not DirectReceiptStatus.Delivered:
            result.errors[f"ack_{ack_receipt.status.name}"] = \
                result.errors.get(f"ack_{ack_receipt.status.name}", 0) + 1
            result.incomplete_rounds += 1
            raise RuntimeError(f"ack_{ack_receipt.status.name}")
        if int(ack_receipt.receipt_id) != int(receipt.receipt_id):
            result.errors["ack_receipt_mismatch"] = result.errors.get(
                "ack_receipt_mismatch", 0) + 1
            result.incomplete_rounds += 1
            raise RuntimeError("ack_receipt_mismatch")
        result.ack_delivered += 1
        if phase == "measure":
            result.measure_ack_delivered += 1
        result.decide_rtt_ns.append(reply_ns - started_ns)
        result.ack_rtt_ns.append(ack_ns - reply_ns)
        if phase == "measure":
            result.measure_decide_rtt_ns.append(reply_ns - started_ns)
            result.measure_ack_rtt_ns.append(ack_ns - reply_ns)
        result.last_ack_ns = ack_ns
        return receipt, ack_ns, snapshot_id, step_index

    try:
        async with AsyncDhr1TcpClient("127.0.0.1", port) as client:
            warmup_until_ns = (time.perf_counter_ns()
                               + int(config.warmup_seconds * 1e9))
            while (time.perf_counter_ns() < warmup_until_ns
                   or result.warmup_decisions == 0):
                receipt, ack_ns, snapshot, step = await round_trip("warmup")
                result.warmup_decisions += 1
                result.warmup_acks += 1
                note(receipt=receipt, snapshot=snapshot, step=step,
                     ack_ns=ack_ns, phase="warmup")
                snapshot_id += 1
                step_index += 1
            mark_ready()
            await asyncio.wait_for(start_event.wait(), timeout=120.0)
            previous: dict[str, Any] | None = None
            start_ns = window["start_ns"]
            end_ns = window["end_ns"]
            next_start_ns = start_ns + phase_ns
            while not stop_event.is_set():
                now_ns = time.perf_counter_ns()
                if now_ns >= end_ns:
                    break
                if next_start_ns > now_ns:
                    if not await _sleep_until(next_start_ns, stop_event):
                        break
                    now_ns = time.perf_counter_ns()
                if now_ns >= end_ns or stop_event.is_set():
                    break
                result.pacing_lag_ns.append(max(0, now_ns - next_start_ns))
                receipt, ack_ns, snapshot, step = await round_trip("measure")
                item = note(receipt=receipt, snapshot=snapshot, step=step,
                            ack_ns=ack_ns, phase="measure")
                item["decide_ns"] = now_ns
                if result.first_measure_ns == 0:
                    result.first_measure_ns = ack_ns
                if previous is not None:
                    previous["next_decide_snapshot"] = snapshot
                    result.peer_interval_ns.append(
                        now_ns - int(previous["decide_ns"]))
                previous = item
                snapshot_id += 1
                step_index += 1
                interval_ns = _interval_ns(
                    rng, base_ms=profile["base_ms"], jitter=config.jitter,
                    jitter_ms=jitter_ms, sigma=config.jitter_sigma)
                next_start_ns = max(ack_ns, now_ns + interval_ns)
    except asyncio.CancelledError:
        result.failure = "cancelled"
        raise
    except Exception as error:  # noqa: BLE001 - preserve per-client failure
        result.failure = f"{type(error).__name__}: {str(error)[:300]}"
        result.errors[type(error).__name__] = result.errors.get(
            type(error).__name__, 0) + 1
    finally:
        mark_ready()
    return result


def _assign_process(index: int, connections: int, processes: int,
                    shard_mode: str) -> int:
    if shard_mode == "interleaved":
        return index % processes
    if shard_mode == "blocked":
        return min(processes - 1, (index * processes) // max(1, connections))
    raise ValueError(f"unsupported shard mode: {shard_mode}")


async def _run_synthetic(
    ports: list[int], config: BenchConfig, profile: dict[str, Any],
    jitter_ms: float, frame: bytes,
) -> tuple[list[_ClientResult], float]:
    ready_state = {"count": 0, "total": config.connections}
    ready_event = asyncio.Event()
    start_event = asyncio.Event()
    stop_event = asyncio.Event()
    window = {"start_ns": 0, "end_ns": 0}
    tasks = []
    for index in range(config.connections):
        process = _assign_process(index, config.connections, len(ports),
                                  config.shard_mode)
        tasks.append(asyncio.create_task(_bench_client(
            index, process=process, port=ports[process],
            frame=frame, config=config, profile=profile, jitter_ms=jitter_ms,
            start_event=start_event, ready_state=ready_state,
            ready_event=ready_event, stop_event=stop_event, window=window)))
    try:
        await asyncio.wait_for(
            ready_event.wait(),
            timeout=config.warmup_seconds + 120.0)
        measure_start_ns = time.perf_counter_ns()
        window["start_ns"] = measure_start_ns
        window["end_ns"] = measure_start_ns + int(config.seconds * 1e9)
        start_event.set()
        await asyncio.sleep(config.seconds)
        stop_event.set()
        results = await asyncio.wait_for(
            asyncio.gather(*tasks), timeout=60.0)
        actual_seconds = (time.perf_counter_ns() - measure_start_ns) / 1e9
    except Exception:
        stop_event.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return results, actual_seconds


def _build_expected(
    results: list[_ClientResult],
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, int]]:
    expected: dict[tuple[int, int], dict[str, Any]] = {}
    counts = {"warmup": 0, "measure": 0, "duplicate": 0}
    for result in results:
        for receipt_id, item in result.expected.items():
            key = (result.process, int(receipt_id))
            if key in expected:
                counts["duplicate"] += 1
                continue
            value = dict(item)
            value["process"] = result.process
            expected[key] = value
            counts[value["phase"]] = counts.get(value["phase"], 0) + 1
    return expected, counts


def _observed_key(process: int, receipt: int, expected: dict[str, Any], *,
                  episode_keys: bool) -> tuple[str, int | tuple[int, int]]:
    identity = ((int(expected["episode_id"]), int(expected["step_index"]))
                if episode_keys else receipt)
    return f"inf{process}", identity


def _verify_rows(
    expected: dict[tuple[int, int], dict[str, Any]],
    observed: dict[tuple[str, int | tuple[int | str, int]], dict[str, Any]], *,
    episode_keys: bool = False,
) -> dict[str, Any]:
    mismatch_fields: dict[str, int] = {}
    matched = mismatched = missing = 0
    verified = 0
    next_decide_checked = next_decide_mismatched = 0
    anchor_checked = anchor_mismatched = 0
    negative_latency = 0
    latencies: list[int] = []
    latencies_by_process: dict[int, list[int]] = {}

    def fail(name: str) -> None:
        mismatch_fields[name] = mismatch_fields.get(name, 0) + 1

    for key, item in expected.items():
        process, receipt_id = key
        found = observed.get(_observed_key(process, receipt_id, item,
                                           episode_keys=episode_keys))
        if found is None:
            missing += 1
            continue
        matched += 1
        row = found["row"]
        row_mismatch = False

        def check(name: str, actual: Any, wanted: Any) -> None:
            nonlocal row_mismatch
            if actual != wanted:
                fail(name)
                row_mismatch = True

        if not episode_keys or "snapshot_id" in row:
            check("snapshot_id", int(row.get("snapshot_id", -1)),
                  int(item["snapshot_id"]))
        check("step_index", int(row.get("step_index", -1)),
              int(item["step_index"]))
        check("terminal", bool(row.get("terminal", False)),
              bool(item["terminal"]))
        check("combat", bool(row.get("combat", False)), bool(item["combat"]))
        check("outcome_class", int(row.get("outcome_class", -1)),
              int(item["outcome_class"]))
        check("ascension", int(row.get("ascension", -1)),
              int(item["ascension"]))
        if not episode_keys or "next_snapshot_id" in row:
            check("next_snapshot_id", int(row.get("next_snapshot_id", -1)),
                  int(item["next_snapshot_id"]))
        if abs(float(row.get("reward", math.nan))
               - float(item["reward"])) > 1e-9:
            fail("reward")
            row_mismatch = True
        if abs(float(row.get("hp", math.nan))
               - float(item["hp_target"])) > 1e-9:
            fail("hp")
            row_mismatch = True
        episode_suffix = f"ep{int(item['episode_id']):016x}"
        if episode_suffix not in str(row.get("episode_id", "")):
            fail("episode_id")
            row_mismatch = True
        next_decide = item.get("next_decide_snapshot")
        if next_decide is not None and (not episode_keys or "next_snapshot_id" in row):
            next_decide_checked += 1
            if int(row.get("next_snapshot_id", -1)) != int(next_decide):
                fail("next_decide_snapshot")
                next_decide_mismatched += 1
                row_mismatch = True
        anchor = row.get("bootstrap_successor_snapshot_id")
        if anchor is not None and next_decide is not None:
            anchor_checked += 1
            if int(anchor) != int(next_decide):
                fail("bootstrap_successor_snapshot_id")
                anchor_mismatched += 1
                row_mismatch = True
        if row_mismatch:
            mismatched += 1
            continue
        verified += 1
        if item["phase"] == "measure":
            age_ns = int(found["seen_ns"]) - int(item["ack_ns"])
            if age_ns < 0:
                negative_latency += 1
            else:
                latencies.append(age_ns)
                latencies_by_process.setdefault(process, []).append(age_ns)

    expected_keys = {_observed_key(p, rid, item, episode_keys=episode_keys)
                     for (p, rid), item in expected.items()}
    unexpected = sum(1 for key in observed if key not in expected_keys)
    return {
        "expected": len(expected), "matched": matched,
        "verified": verified, "mismatched": mismatched, "missing": missing,
        "unexpected": unexpected, "mismatch_fields": mismatch_fields,
        "next_decide_checked": next_decide_checked,
        "next_decide_mismatched": next_decide_mismatched,
        "bootstrap_anchor_checked": anchor_checked,
        "bootstrap_anchor_mismatched": anchor_mismatched,
        "negative_latency": negative_latency,
        "commit_to_page_ns": latencies,
        "commit_to_page_by_process": latencies_by_process,
    }


def _service_summary(report: dict[str, Any], index: int,
                     exit_code: int) -> dict[str, Any]:
    runtime = report.get("runtime") or {}
    server = report.get("server") or {}
    timing = report.get("dhr1_timing") or {}
    publication = report.get("publication") or {}
    stages = {}
    for name, value in (timing.get("stages") or {}).items():
        count = int(value.get("count", 0))
        stages[name] = {
            "count": count,
            "mean_ms": (float(value.get("sum_ms", 0.0)) / count
                        if count else 0.0),
            "p95_upper_ms": value.get("p95_upper_ms"),
            "max_ms": value.get("max_ms"),
        }
    timeline = {}
    for name, value in (timing.get("timeline") or {}).items():
        count = int(value.get("count", 0))
        timeline[name] = {
            "count": count,
            "mean_ms": (float(value.get("sum_ms", 0.0)) / count
                        if count else 0.0),
            "p95_upper_ms": value.get("p95_upper_ms"),
            "max_ms": value.get("max_ms"),
        }
    return {
        "index": index,
        "exit_code": exit_code,
        "report_present": bool(report),
        "server": {key: int(server.get(key, 0)) for key in (
            "requests", "decisions", "commit_acks", "protocol_errors",
            "handler_errors", "connections")},
        "runtime": {
            key: runtime.get(key) for key in (
                "requests", "rows", "rows_forwarded", "commits_acked",
                "trained_commits_acked", "commits_dropped",
                "commits_dropped_shutdown", "commits_expired",
                "commits_failed", "rows_refused", "episode_gaps",
                "unanchored_tail_rows_dropped", "pages_flushed",
                "page_write_failures", "flush_error", "policy_version",
                "reloads", "avg_batch_size", "batches", "decide_queue_rows",
                "decide_queue_ms", "forward_ms", "finalize_ms", "score_ms",
                "async_staging_hits", "async_staging_misses", "async_staging_active",
                "async_fetch_active", "async_fetch_batches", "async_fetch_busy")
        },
        "commit_failures": dict(runtime.get("commit_failures") or {}),
        "refused": dict(runtime.get("refused") or {}),
        "publication": {
            "enabled": bool(publication.get("enabled", False)),
            "polls": int(publication.get("polls", 0)),
            "reloads": int(publication.get("reloads", 0)),
            "policy_version": publication.get("policy_version"),
            "consecutive_errors": int(publication.get("consecutive_errors", 0)),
            "last_error": bool(publication.get("last_error")),
        },
        "timing": {
            "enabled": bool(timing.get("enabled", False)),
            "window": "process_lifetime_including_warmup",
            "counters": dict(timing.get("counters") or {}),
            "stages": stages,
            "timeline": timeline,
            "by_arm": dict(timing.get("by_arm") or {}),
            "policy_versions": list(timing.get("policy_versions") or []),
        },
        "samples": len(report.get("samples") or ()),
    }


def _learner_command(config: BenchConfig, *, shards: Path, published: Path,
                     metrics: Path, output: Path, vocabulary: Path) -> list[str]:
    model = config.model.lower().replace("-", "_")
    device = "cuda" if config.device.startswith("cuda") else "cpu"
    return [
        sys.executable, "-m", "stpd.rl.rl6_runner", "--mode", "ppo",
        "--live", "--device", device, "--model", model,
        "--seed", str(config.seed), "--steps", str(config.learner_steps),
        "--wall-seconds", str(config.learner_wall_seconds),
        "--microbatch-rows", str(config.learner_microbatch_rows),
        "--grad-accum-steps", str(config.learner_grad_accum_steps),
        "--min-new-rows", str(config.learner_min_new_rows),
        "--tight-buckets", "--freeze-text-encoder", "--fresh-only",
        "--no-wrap", "--prefetch-workers", "2",
        "--shard-root", str(shards), "--vocab-path", str(vocabulary),
        "--publish-dir", str(published),
        "--publish-every", str(config.learner_publish_every),
        "--step-metrics-dir", str(metrics), "--output", str(output),
    ]


def _summarize_learner_metrics(path: Path) -> dict[str, Any]:
    values: dict[str, list[float]] = {
        "update_ms": [], "ingest_ms": [], "prefetch_wait_ms": []}
    steps = 0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            steps += 1
            for name in values:
                if name in value:
                    values[name].append(float(value[name]))
    except OSError:
        return {"step_count": 0}
    result: dict[str, Any] = {"step_count": steps}
    for name, items in values.items():
        result[name] = _summarize_ms(items)
    return result


def _finish_learner(learner: dict[str, Any], grace_s: float = 8.0) -> dict[str, Any]:
    process: subprocess.Popen[Any] = learner["process"]
    deadline = time.monotonic() + grace_s
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    exit_code = _stop_process(process)
    output: Path = learner["output"]
    summary: dict[str, Any] = {}
    if output.exists():
        try:
            value = json.loads(output.read_text(encoding="utf-8"))
            summary = {
                key: value.get(key) for key in (
                    "steps", "global_rows", "rows", "optimizer_step",
                    "policy_version", "published_version", "elapsed_seconds",
                    "failure", "successful_optimizer_td_rows", "rows_per_hour")
            }
        except (OSError, ValueError, json.JSONDecodeError):
            summary = {"error": "learner output was not a JSON object"}
    metrics = _summarize_learner_metrics(learner["metrics"])
    handle = learner.get("handle")
    if handle is not None:
        handle.close()
    loaded = None
    try:
        publisher = Rl6WeightPublisher(learner["published"])
        latest = publisher.latest()
        if latest is not None:
            checkpoint = load_checkpoint(publisher.root / latest["checkpoint"])
            loaded = {
                "policy_version": checkpoint.policy_version,
                "optimizer_step": checkpoint.optimizer_step,
                "total_rows": checkpoint.total_rows,
                "sha256": latest["sha256"],
            }
    except Rl6CheckpointError as error:
        # Keep path-bearing exception details out of the portable report.
        loaded = {"error": error.code}
    return {"exit_code": exit_code, "output_present": bool(summary),
            "summary": summary, "metrics": metrics, "cold_read": loaded}


def _run_native_clients(
    services: list[dict[str, Any]], config: BenchConfig, *,
    shards: Path, vocabulary: Path,
) -> tuple[list[dict[str, Any]], float]:
    if not config.native_command:
        raise ValueError("native client mode needs --native-command")
    if config.native_workers <= 0:
        raise ValueError("native client mode needs --native-workers")
    command = shlex.split(config.native_command)
    if not command:
        raise ValueError("--native-command is empty")
    base_env = _service_env()
    workers: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for index in range(config.native_workers):
            process_index = _assign_process(
                index, config.native_workers, len(services), config.shard_mode)
            port = int(services[process_index]["port"])
            env = dict(base_env)
            env.update({
                "DOTNET_PROCESSOR_COUNT": "1",
                "STS2_HEADLESS_DIRECT": "1",
                "STS2_HEADLESS_DIRECT_NO_CONTROL": "1",
                "STS2_HEADLESS_SHADOW": "0",
                "STS2_HEADLESS_QUIET": "1",
                "STS2_HEADLESS_DIRECT_SOCKET": f"tcp://127.0.0.1:{port}",
                "STS2_HEADLESS_FAST_CHAIN": "1",
                "STS2_HEADLESS_DIRECT_VOCAB": str(vocabulary),
                "STS2_HEADLESS_DIRECT_SEED": (
                    f"{config.native_seed_prefix}{index:03d}"),
                "STS2_HEADLESS_DIRECT_ASCENSION": "0",
                "STS2_HEADLESS_DIRECT_CHARACTER": "Defect",
                "STS2_HEADLESS_DIRECT_MAX_EPISODES": str(config.native_episodes),
                "STS2_HEADLESS_DIRECT_SAVE_STARTS_SHARE": "0.5",
                "STS2_HEADLESS_DIRECT_TIMEOUT_MS": "10000",
                "STS2_HEADLESS_DIRECT_MAX_STEPS_PER_EPISODE": "4096",
            })
            log = shards.parent / f"native-{index}.log"
            handle = log.open("w")
            process = subprocess.Popen(
                command, cwd=config.native_cwd or REPO_ROOT, env=env,
                stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True)
            workers.append({"index": index, "process": process,
                            "process_index": process_index, "log": log,
                            "handle": handle})
        deadline = time.monotonic() + config.native_timeout_s
        for worker in workers:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                worker["process"].wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                _stop_process(worker["process"])
                worker["timeout"] = True
            worker["exit_code"] = int(worker["process"].returncode or 0)
    finally:
        for worker in workers:
            _stop_process(worker["process"])
            worker["handle"].close()
    elapsed = time.perf_counter() - started
    summaries = []
    for worker in workers:
        counts: dict[str, int] = {}
        for line in worker["log"].read_text(errors="replace").splitlines():
            if '"direct_exit"' not in line:
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if value.get("type") == "direct_exit":
                status = str(value.get("status", "unknown"))
                counts[status] = counts.get(status, 0) + 1
        summary = {key: value for key, value in worker.items()
                   if key not in ("process", "handle", "log")}
        summary["episode_outcomes"] = counts
        summaries.append(summary)
    return summaries, elapsed


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_bench(config: BenchConfig) -> None:
    if not 1 <= config.processes <= 16:
        raise SystemExit("--processes must be 1..16")
    if config.connections < config.processes or config.connections > 4096:
        raise SystemExit("--connections must be >= processes and <= 4096")
    if config.shard_mode not in ("interleaved", "blocked"):
        raise SystemExit("--shard-mode must be interleaved or blocked")
    if config.profile not in (*R15_PROFILES, "custom"):
        raise SystemExit("--profile must be r15-w4, r15-w8 or custom")
    if config.jitter not in ("none", "uniform", "lognormal"):
        raise SystemExit("--jitter must be none, uniform or lognormal")
    if config.alignment not in ("staggered", "aligned", "random"):
        raise SystemExit("--alignment must be staggered, aligned or random")
    for name, value in (("seconds", config.seconds),
                        ("request-timeout-s", config.request_timeout_s),
                        ("startup-timeout-s", config.startup_timeout_s)):
        if not math.isfinite(value) or value <= 0:
            raise SystemExit(f"--{name} must be finite and positive")
    for name, value in (("warmup-seconds", config.warmup_seconds),
                        ("drain-seconds", config.drain_seconds)):
        if not math.isfinite(value) or value < 0:
            raise SystemExit(f"--{name} must be finite and non-negative")
    if config.model not in ("MFast-192", "MFast-256"):
        raise SystemExit("--model must be MFast-192 or MFast-256")
    if config.device not in ("cpu", "cuda:0", "cuda"):
        raise SystemExit("--device must be cpu, cuda or cuda:0")
    if config.sidecar_format not in ("json", "bin"):
        raise SystemExit("--sidecar-format must be json or bin")
    if not 1 <= config.episode_chunk_steps <= 4096:
        raise SystemExit("--episode-chunk-steps must be 1..4096")
    if config.timing_every < 0:
        raise SystemExit("--timing-every must be non-negative")
    if not math.isfinite(config.scan_interval_ms) or config.scan_interval_ms <= 0:
        raise SystemExit("--scan-interval-ms must be positive")
    if not math.isfinite(config.scan_settle_ms) or config.scan_settle_ms < 0:
        raise SystemExit("--scan-settle-ms must be non-negative")
    if not math.isfinite(config.jitter_sigma) or config.jitter_sigma < 0:
        raise SystemExit("--jitter-sigma must be non-negative")
    if config.jitter_ms is not None and (
            not math.isfinite(config.jitter_ms) or config.jitter_ms < 0):
        raise SystemExit("--jitter-ms must be non-negative")
    if config.learner:
        if config.learner_steps <= 0 or config.learner_wall_seconds <= 0:
            raise SystemExit("learner steps and wall seconds must be positive")
        if config.learner_microbatch_rows <= 0 or config.learner_min_new_rows <= 0:
            raise SystemExit("learner microbatch/min rows must be positive")
    if config.client_kind not in ("synthetic", "native"):
        raise SystemExit("--client-kind must be synthetic or native")
    if not 0.0 <= config.greedy_worker_fraction <= 1.0:
        raise SystemExit("--greedy-worker-fraction must be in [0, 1]")
    if config.client_kind == "synthetic" and config.greedy_worker_fraction > 0:
        raise SystemExit(
            "synthetic bench is control-only: greedy observation ACKs are not "
            "admitted to runtime.rows; use native mode for a mixed arm")
    if config.client_kind == "native":
        if not config.native_command:
            raise SystemExit("native mode needs --native-command")
        if config.native_workers <= 0:
            raise SystemExit("native mode needs --native-workers")
        if config.native_workers < config.processes:
            raise SystemExit("--native-workers must be >= --processes")
        if config.native_timeout_s <= 0:
            raise SystemExit("--native-timeout-s must be positive")
    if config.client_kind == "native":
        vocab = (config.vocabulary or config.native_vocabulary
                 or NATIVE_VOCAB_PATH)
    else:
        vocab = config.vocabulary or VOCAB_PATH
    if not Path(vocab).is_file():
        raise SystemExit(f"vocabulary file is missing: {vocab}")


def bench_report(config: BenchConfig) -> dict[str, Any]:
    """Run one real-TCP closed-loop window and return comparable JSON."""
    _validate_bench(config)
    profile = _profile_values(config.profile, config.interval_ms,
                              config.jitter_ms)
    default_jitter = (profile["max_ms"] - profile["min_ms"]) / 2.0
    jitter_ms = (default_jitter if config.jitter_ms is None
                 else float(config.jitter_ms))
    if config.jitter == "none":
        jitter_ms = 0.0
    frame = _load_frame()
    if config.client_kind == "native":
        vocabulary = Path(config.native_vocabulary or NATIVE_VOCAB_PATH)
    else:
        vocabulary = Path(config.vocabulary or VOCAB_PATH)
    if not vocabulary.is_file():
        raise SystemExit(f"vocabulary file is missing: {vocabulary}")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="rl6-r16-bench-") as temporary:
        run_dir = Path(temporary)
        shard_dir = run_dir / "shards"
        published = run_dir / "published"
        metrics = run_dir / "metrics"
        shard_dir.mkdir()
        metrics.mkdir()
        services: list[dict[str, Any]] = []
        learner: dict[str, Any] | None = None
        scanner: _SidecarScanner | None = None
        results: list[_ClientResult] = []
        native_workers: list[dict[str, Any]] = []
        actual_seconds = 0.0
        try:
            for index in range(config.processes):
                ready = run_dir / f"ready-{index}.json"
                report = run_dir / f"serving-{index}.json"
                log = run_dir / f"service-{index}.log"
                command = _service_command(
                    port=0, ready=ready, report=report, shard_dir=shard_dir,
                    prefix=f"inf{index}", config=config,
                    vocabulary=vocabulary,
                    publish_dir=(published if config.learner else None))
                handle = log.open("w", encoding="utf-8")
                process = subprocess.Popen(
                    command, cwd=REPO_ROOT, env=_service_env(),
                    stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True)
                services.append({
                    "index": index, "process": process, "ready": ready,
                    "report": report, "log": log, "handle": handle,
                    "port": None, "exit_code": None})
            _wait_ready(services, config.startup_timeout_s)
            if config.learner:
                learner_log = (run_dir / "learner.log").open(
                    "w", encoding="utf-8")
                learner = {
                    "process": subprocess.Popen(
                        _learner_command(
                            config, shards=shard_dir, published=published,
                            metrics=metrics, output=run_dir / "learner.json",
                            vocabulary=vocabulary),
                        cwd=REPO_ROOT, env=_service_env(), stdout=learner_log,
                        stderr=subprocess.STDOUT, start_new_session=True),
                    "output": run_dir / "learner.json",
                    "published": published,
                    "metrics": metrics / "rl6-steps-rank0.jsonl",
                    "handle": learner_log,
                }
            row_identity = ("page_row" if config.client_kind == "native" else
                            "episode_step" if config.sidecar_format == "bin" else "receipt_id")
            scanner = _SidecarScanner(
                shard_dir, {f"inf{index}" for index in range(config.processes)},
                interval_ms=config.scan_interval_ms, settle_ms=config.scan_settle_ms,
                row_identity=row_identity)
            scanner.start()
            ports = [int(service["port"]) for service in services]
            if config.client_kind == "synthetic":
                results, actual_seconds = asyncio.run(_run_synthetic(
                    ports, config, profile, jitter_ms, frame))
            else:
                native_workers, actual_seconds = _run_native_clients(
                    services, config, shards=shard_dir,
                    vocabulary=vocabulary)
                time.sleep(config.drain_seconds)
        finally:
            for service in services:
                service["exit_code"] = _stop_process(service["process"])
                service["handle"].close()
            observed = scanner.finish() if scanner is not None else {}
            learner_summary = (_finish_learner(learner)
                               if learner is not None else None)
            service_reports = []
            for service in services:
                value: dict[str, Any] = {}
                if service["report"].exists():
                    try:
                        value = json.loads(service["report"].read_text(
                            encoding="utf-8"))
                    except (OSError, ValueError, json.JSONDecodeError):
                        value = {}
                service_reports.append(_service_summary(
                    value, service["index"], int(service["exit_code"])))
        return _make_bench_report(
            config, profile=profile, jitter_ms=jitter_ms,
            frame=frame, vocabulary=vocabulary, actual_seconds=actual_seconds,
            results=results, native_workers=native_workers,
            observed=observed, services=service_reports,
            scanner=scanner, learner=learner_summary)


def _make_bench_report(
    config: BenchConfig, *, profile: dict[str, Any], jitter_ms: float,
    frame: bytes, vocabulary: Path, actual_seconds: float,
    results: list[_ClientResult], native_workers: list[dict[str, Any]],
    observed: dict[tuple[str, int], dict[str, Any]],
    services: list[dict[str, Any]], scanner: _SidecarScanner | None,
    learner: dict[str, Any] | None,
) -> dict[str, Any]:
    expected, expected_counts = _build_expected(results)
    binary = config.sidecar_format == "bin"
    verify = _verify_rows(expected, observed, episode_keys=binary)
    admitted = sum(int(item["runtime"].get("rows") or 0) for item in services)
    tail_dropped = sum(int(
        item["runtime"].get("unanchored_tail_rows_dropped") or 0)
        for item in services)
    expected_written = max(0, admitted - tail_dropped)
    written = len(observed)
    measure_written = sum(
        1 for (process, receipt_id), item in expected.items()
        if item["phase"] == "measure"
        and _observed_key(process, receipt_id, item, episode_keys=binary) in observed)
    expected_admitted = (len(expected) if config.client_kind == "synthetic" else
                         sum(int(x["runtime"].get("trained_commits_acked") or 0)
                             for x in services))
    append_mismatch = admitted - expected_admitted
    missing_unexplained = max(0, expected_written - written)
    unexpected_rows = max(0, written - expected_written)
    client_errors: dict[str, int] = {}
    for result in results:
        for name, count in result.errors.items():
            client_errors[name] = client_errors.get(name, 0) + int(count)
    service_commit_failures: dict[str, int] = {}
    service_refused: dict[str, int] = {}
    for item in services:
        for name, count in item["commit_failures"].items():
            service_commit_failures[name] = (
                service_commit_failures.get(name, 0) + int(count))
        for name, count in item["refused"].items():
            service_refused[name] = service_refused.get(name, 0) + int(count)

    measure_attempts = sum(result.measure_attempts for result in results)
    measure_delivered = sum(result.measure_delivered for result in results)
    measure_ack_attempts = sum(
        result.measure_ack_attempts for result in results)
    measure_ack_delivered = sum(
        result.measure_ack_delivered for result in results)
    warmup_attempts = sum(result.warmup_attempts for result in results)
    warmup_delivered = sum(result.warmup_decisions for result in results)
    client_failures = sum(1 for result in results if result.failure)
    service_exit_nonzero = sum(
        1 for item in services if int(item["exit_code"] or 0) != 0)
    service_reports_missing = sum(
        1 for item in services if not item["report_present"])
    page_write_failures = sum(int(
        item["runtime"].get("page_write_failures") or 0) for item in services)
    flush_errors = sum(1 for item in services
                       if item["runtime"].get("flush_error"))
    protocol_errors = sum(item["server"]["protocol_errors"] for item in services)
    handler_errors = sum(item["server"]["handler_errors"] for item in services)
    causal_violations = (
        verify["next_decide_mismatched"]
        + verify["bootstrap_anchor_mismatched"]
        + client_errors.get("ack_receipt_mismatch", 0))
    native_nonzero = sum(1 for worker in native_workers
                         if int(worker.get("exit_code") or 0) != 0)
    native_timeouts = sum(1 for worker in native_workers
                          if worker.get("timeout"))

    if config.client_kind == "native":
        decisions = sum(item["server"]["decisions"] for item in services)
        ack_count = sum(item["server"]["commit_acks"] for item in services)
        terminals = sum(w.get("episode_outcomes", {}).get("terminal", 0) for w in native_workers)
        counts = {
            "decide_attempts": decisions,
            "decide_delivered": decisions,
            "decide_failed": 0,
            "commit_ack_attempts": ack_count,
            "commit_ack_delivered": ack_count,
            "commit_ack_failed": 0,
            "incomplete_rounds": 0,
            "warmup_decisions": 0,
            "measure_decisions": decisions,
            "measure_commit_acks": ack_count,
            "native_workers": len(native_workers),
            "native_natural_terminals": terminals,
            "rows_admitted_runtime": admitted,
            "rows_written_pages": written,
            "rows_expected_admitted": admitted,
            "rows_expected_written": expected_written,
            "rows_verified": 0,
            "rows_label_mismatched": None,
            "rows_missing": missing_unexplained,
            "rows_unexpected": unexpected_rows,
            "rows_tail_dropped": tail_dropped,
        }
        ack_correctness = {
            "per_row_verification": "unmeasured",
            "reason": "native client ACK timestamps and labels are not exported "
                      "to this driver; service commit_failures/refused are the "
                      "available denominator",
            "service_commit_failures": service_commit_failures,
            "service_refused": service_refused,
            "denominator": "native service CommitAck counters",
        }
        seen_times = sorted(item["seen_ns"] for item in observed.values())
        page_intervals = [later - earlier for earlier, later in
                          zip(seen_times, seen_times[1:], strict=False)]
        row_timeliness = {
            "measured": False,
            "definition": "Committed page first-seen intervals only; the native "
                          "client ACK time is not available to this driver",
            "reason": "unmeasured_commit_to_page",
            "page_interval_ms": _summarize_ns(page_intervals),
            "rows_matched": 0,
        }
        native_ack_matches_decisions = all(
            item["server"]["decisions"] == item["server"]["commit_acks"]
            for item in services)
        fail_zero = (
            native_ack_matches_decisions and service_commit_failures == {} and service_refused == {}
            and native_nonzero == 0 and native_timeouts == 0)
        checks = {
            "services_all_exit_zero": service_exit_nonzero == 0,
            "service_reports_present": service_reports_missing == 0,
            "native_workers_all_exit_zero": native_nonzero == 0,
            "native_workers_no_timeout": native_timeouts == 0,
            "native_games_reached_terminal": (
                terminals == len(native_workers) * config.native_episodes),
            "native_decisions_positive": decisions > 0,
            "native_acks_match_decisions_per_service": native_ack_matches_decisions,
            "rows_admission_matches_service": append_mismatch == 0,
            "rows_written_matches_admitted_less_tails": missing_unexplained == unexpected_rows == 0,
            "rows_written_positive": written > 0,
            "service_commit_failures_zero": service_commit_failures == {},
            "service_refused_zero": service_refused == {},
            "page_write_failures_zero": page_write_failures == 0,
            "flush_errors_zero": flush_errors == 0,
            "protocol_errors_zero": protocol_errors == 0,
            "handler_errors_zero": handler_errors == 0,
            "scan_parse_errors_zero": (
                scanner is None or scanner.parse_errors == 0),
            "measurement_window_positive": actual_seconds > 0,
            "ack_or_row_failures_zero": fail_zero,
        }
        if scanner is None:
            checks["committed_pages_present"] = False
        if learner is not None:
            checks.update(_learner_checks(learner))
        passed = all(checks.values())
        report = {
            "status": "ok" if passed else "failed",
            "counts": counts,
            "ack_correctness": ack_correctness,
            "row_timeliness": row_timeliness,
            "per_connection": [],
            "success": {"definition": _success_definition(native=True),
                        "checks": checks, "passed": passed},
        }
    else:
        counts = {
            "decide_attempts": measure_attempts,
            "decide_delivered": measure_delivered,
            "decide_failed": measure_attempts - measure_delivered,
            "commit_ack_attempts": measure_ack_attempts,
            "commit_ack_delivered": measure_ack_delivered,
            "commit_ack_failed": measure_ack_attempts - measure_ack_delivered,
            "incomplete_rounds": sum(
                result.incomplete_rounds for result in results),
            "warmup_attempts": warmup_attempts,
            "warmup_decisions": warmup_delivered,
            "measure_decisions": measure_delivered,
            "measure_commit_acks": measure_ack_delivered,
            "rows_admitted_runtime": admitted,
            "rows_written_pages": written,
            "rows_written_measure": measure_written,
            "rows_expected_admitted": len(expected),
            "rows_expected_written": expected_written,
            "rows_verified": verify["verified"],
            "rows_label_mismatched": verify["mismatched"],
            "rows_missing": verify["missing"],
            "rows_missing_unexplained": missing_unexplained,
            "rows_unexpected": verify["unexpected"],
            "rows_tail_dropped": tail_dropped,
        }
        ack_correctness = {
            "per_row_verification": "measured",
            "page_row_identity": ("episode and step" if config.sidecar_format == "bin"
                                  else "receipt id"),
            "decide_replies_delivered": measure_delivered,
            "commit_ack_replies_delivered": measure_ack_delivered,
            "ack_receipt_mismatches": client_errors.get(
                "ack_receipt_mismatch", 0),
            "rows_label_verified": verify["verified"],
            "rows_label_mismatched": verify["mismatched"],
            "rows_next_snapshot_checked": verify["next_decide_checked"],
            "rows_next_snapshot_mismatched": verify["next_decide_mismatched"],
            "rows_bootstrap_anchor_checked": verify["bootstrap_anchor_checked"],
            "rows_bootstrap_anchor_mismatched": verify[
                "bootstrap_anchor_mismatched"],
            "mismatch_fields": verify["mismatch_fields"],
            "denominator": "one expected row per delivered Decide",
        }
        row_timeliness = {
            "measured": bool(verify["commit_to_page_ns"]),
            "definition": "CommitAck reply received by the client -> matching "
                          "row first visible in a committed page; includes "
                          "successor wait, episode chunking "
                          f"({config.episode_chunk_steps} steps) and production "
                          "page packing (4,096 rows / 500 ms default)",
            "scan_interval_ms": config.scan_interval_ms,
            "scanner_quantization": "first-seen poll resolution; not a learner "
                                    "ingest timestamp",
            "commit_to_page_ms": _summarize_ns(
                verify["commit_to_page_ns"]),
            "by_process_ms": {
                str(process): _summarize_ns(values)
                for process, values in verify["commit_to_page_by_process"].items()
            },
            "negative_latency": verify["negative_latency"],
            "rows_matched": verify["matched"],
        }
        per_connection = []
        for result in results:
            per_connection.append({
                "index": result.index, "process": result.process,
                "attempts": result.attempts,
                "delivered": result.delivered,
                "ack_attempts": result.ack_attempts,
                "ack_delivered": result.ack_delivered,
                "warmup_decisions": result.warmup_decisions,
                "measure_decisions": result.measure_delivered,
                "measure_commit_acks": result.measure_ack_delivered,
                "rows_expected": len(result.expected),
                "rows_expected_measure": sum(
                    1 for item in result.expected.values()
                    if item["phase"] == "measure"),
                "incomplete_rounds": result.incomplete_rounds,
                "failure": result.failure, "errors": dict(result.errors),
                "decide_rtt_ms": _summarize_ns(result.measure_decide_rtt_ns),
                "commit_ack_rtt_ms": _summarize_ns(result.measure_ack_rtt_ns),
                "peer_interval_ms": _summarize_ns(result.peer_interval_ns),
                "pacing_lag_ms": _summarize_ns(result.pacing_lag_ns),
            })
        checks = {
            "services_all_exit_zero": service_exit_nonzero == 0,
            "service_reports_present": service_reports_missing == 0,
            "client_failures_zero": client_failures == 0,
            "decide_attempts_positive": measure_attempts > 0,
            "decide_delivered_equals_attempts": (
                measure_attempts == measure_delivered),
            "commit_ack_delivered_equals_attempts": (
                measure_ack_attempts == measure_ack_delivered),
            "commit_ack_attempts_equal_decides": (
                measure_ack_attempts == measure_delivered),
            "ack_receipt_mismatches_zero": client_errors.get(
                "ack_receipt_mismatch", 0) == 0,
            "rows_admitted_equal_expected": append_mismatch == 0,
            "rows_written_equal_expected": unexpected_rows == 0,
            "rows_missing_unexplained_zero": missing_unexplained == 0,
            "rows_verified_equal_written": (
                verify["verified"] == verify["matched"]),
            "rows_label_mismatched_zero": verify["mismatched"] == 0,
            "rows_unexpected_zero": verify["unexpected"] == 0,
            "causal_violations_zero": causal_violations == 0,
            "page_write_failures_zero": page_write_failures == 0,
            "flush_errors_zero": flush_errors == 0,
            "protocol_errors_zero": protocol_errors == 0,
            "handler_errors_zero": handler_errors == 0,
            "scan_parse_errors_zero": (
                scanner is None or scanner.parse_errors == 0),
            "measurement_window_valid": (
                actual_seconds >= 0.9 * config.seconds),
        }
        if scanner is None:
            checks["committed_pages_present"] = False
        if learner is not None:
            checks.update(_learner_checks(learner))
        passed = all(checks.values())
        report = {
            "status": "ok" if passed else "failed",
            "counts": counts,
            "ack_correctness": ack_correctness,
            "row_timeliness": row_timeliness,
            "per_connection": per_connection,
            "success": {"definition": _success_definition(),
                        "checks": checks, "passed": passed},
        }

    by_process = []
    for item in services:
        process_clients = [result for result in results
                           if result.process == item["index"]]
        by_process.append({
            "index": item["index"],
            "exit_code": item["exit_code"],
            "clients": len(process_clients),
            "decisions": sum(result.measure_delivered
                             for result in process_clients),
            "commit_acks": sum(result.measure_ack_delivered
                               for result in process_clients),
            "errors": dict(item["commit_failures"]),
            "refused": dict(item["refused"]),
            "runtime": item["runtime"],
            "server": item["server"],
            "publication": item["publication"],
            "timing": item["timing"],
            "row_timeliness_ms": _summarize_ns(
                verify["commit_to_page_by_process"].get(item["index"], [])),
        })

    rate_seconds = actual_seconds if config.client_kind == "synthetic" else 0.0
    rates = {
        "decisions_per_s": (counts["measure_decisions"] / rate_seconds
                            if rate_seconds > 0 else None),
        "decisions_per_h": (counts["measure_decisions"] * 3600.0 / rate_seconds
                            if rate_seconds > 0 else None),
        "commit_acks_per_s": (counts["measure_commit_acks"] / rate_seconds
                              if rate_seconds > 0 else None),
        "rows_written_per_s": (measure_written / rate_seconds
                               if rate_seconds > 0 else None),
        "rows_written_per_h": (measure_written * 3600.0 / rate_seconds
                               if rate_seconds > 0 else None),
        "rows_written_denominator": ("measure-phase page rows only"
                                     if rate_seconds > 0 else None),
        "note": ("native has no steady measurement window; only lifetime counts"
                 if config.client_kind == "native" else
                 "rows_written is page supply, not learner-used TD rows"),
    }
    latency = {
        "decide_rtt_ms": _summarize_ns(
            [value for result in results
             for value in result.measure_decide_rtt_ns]),
        "commit_ack_rtt_ms": _summarize_ns(
            [value for result in results
             for value in result.measure_ack_rtt_ns]),
        "peer_interval_ms": _summarize_ns(
            [value for result in results for value in result.peer_interval_ns]),
        "pacing_lag_ms": _summarize_ns(
            [value for result in results for value in result.pacing_lag_ns]),
    }
    failures = {
        "client_errors": client_errors,
        "client_failures": client_failures,
        "service_exit_nonzero": service_exit_nonzero,
        "service_reports_missing": service_reports_missing,
        "service_commit_failures": service_commit_failures,
        "service_refused": service_refused,
        "page_write_failures": page_write_failures,
        "flush_errors": flush_errors,
        "protocol_errors": protocol_errors,
        "handler_errors": handler_errors,
        "rows_missing_unexplained": missing_unexplained,
        "rows_unexpected": unexpected_rows,
        "rows_label_mismatched": (None if config.client_kind == "native"
                                  else verify["mismatched"]),
        "rows_admission_mismatch": append_mismatch,
        "duplicate_expected_receipts": expected_counts["duplicate"],
        "causal_violations": causal_violations,
        "scan_parse_errors": scanner.parse_errors if scanner else 0,
        "duplicate_rows_seen": scanner.duplicate_rows if scanner else 0,
        "native_exit_nonzero": native_nonzero,
        "native_timeouts": native_timeouts,
    }
    denominators = {
        "decide_attempts": measure_attempts,
        "commit_ack_attempts": measure_ack_attempts,
        "rows_expected_admitted": expected_admitted,
        "rows_expected_written": expected_written,
        "native_workers": len(native_workers),
        "learner_steps": (learner["summary"].get("steps")
                          if learner is not None else None),
    }
    config_subset = {
        "processes": config.processes, "connections": config.connections,
        "shard_mode": config.shard_mode, "profile": profile,
        "jitter": config.jitter, "jitter_ms": jitter_ms,
        "jitter_sigma": config.jitter_sigma,
        "alignment": config.alignment, "seconds": config.seconds,
        "warmup_seconds": config.warmup_seconds, "model": config.model,
        "device": config.device, "max_batch_rows": config.max_batch_rows,
        "max_wait_ms": config.max_wait_ms,
        "episode_chunk_steps": config.episode_chunk_steps,
        "sidecar_format": config.sidecar_format, "seed": config.seed,
        "timing_every": config.timing_every, "async_staging": config.async_staging,
        "async_fetch": config.async_fetch,
        "native_workers": config.native_workers if config.client_kind == "native" else None,
        "native_episodes": config.native_episodes if config.client_kind == "native" else None,
        "native_seed_prefix": config.native_seed_prefix if config.client_kind == "native" else None,
        "learner": config.learner, "client_kind": config.client_kind,
        "learner_steps": config.learner_steps if config.learner else None,
        "learner_microbatch_rows": (
            config.learner_microbatch_rows if config.learner else None),
        "learner_grad_accum_steps": (
            config.learner_grad_accum_steps if config.learner else None),
        "learner_min_new_rows": (
            config.learner_min_new_rows if config.learner else None),
    }
    digest = hashlib.sha256(
        json.dumps(config_subset, sort_keys=True, separators=(",", ":"))
        .encode("utf-8")).hexdigest()
    return {
        "schema": BENCH_SCHEMA,
        "kind": "bench",
        "created_unix": time.time(),
        "status": report["status"],
        "source": {
            "git_sha": _git_revision(),
            "frame_sha256": FRAME_SHA256,
            "frame_bytes": len(frame),
            "vocabulary_sha256": _hash_file(vocabulary),
            "model": config.model,
            "device": config.device,
        },
        "workload": {
            "client_kind": config.client_kind,
            "profile": profile,
            "jitter": config.jitter,
            "jitter_ms": jitter_ms,
            "alignment": config.alignment,
            "processes": config.processes,
            "connections": config.connections,
            "shard_mode": config.shard_mode,
            "same_card": (None if config.device == "cpu" else True),
            "device_note": (
                "CPU processes share the local host; same_card is not "
                "applicable" if config.device == "cpu" else
                "all processes were pointed at the same CUDA device string; "
                "actual placement and contention are not verified"),
        },
        "config": config_subset,
        "config_digest": digest,
        "window": {
            "definition": ("native workers spawn to exit, including startup"
                           if config.client_kind == "native" else
                           "synthetic measurement after client warmup"),
            "includes_worker_startup": config.client_kind == "native",
            "requested_seconds": (config.seconds if config.client_kind == "synthetic"
                                  else None),
            "actual_seconds": actual_seconds,
            "warmup_seconds": (config.warmup_seconds if config.client_kind == "synthetic"
                               else None),
            "drain_seconds": config.drain_seconds,
        },
        "counts": counts,
        "rates": rates,
        "latency_ms": latency,
        "ack_correctness": report["ack_correctness"],
        "row_timeliness": report["row_timeliness"],
        "failure_denominators": denominators,
        "failures": failures,
        "per_process": by_process,
        "per_connection": report["per_connection"],
        "native_workers": native_workers,
        "learner": learner,
        "success": report["success"],
        "simulation": {
            "equivalent_to_a100": False,
            "note": ("This is a real local CPU loopback, not an A100, NCCL or "
                     "native-game measurement." if config.device == "cpu" else
                     "This is a CUDA-device loopback, not an A100, NCCL, MPS or "
                     "native-game qualification."),
        },
        "limits": _bench_limits(config.device),
    }


def _learner_checks(learner: dict[str, Any]) -> dict[str, bool]:
    summary = learner.get("summary") or {}
    steps = int(summary.get("steps") or 0)
    published = int(summary.get("published_version") or 0)
    readout = learner.get("cold_read") or {}
    return {
        "learner_exit_zero": int(learner.get("exit_code") or 0) == 0,
        "learner_output_present": bool(learner.get("output_present")),
        "learner_steps_positive": steps > 0,
        "learner_optimizer_steps_positive": int(summary.get("optimizer_step") or 0) > 0,
        "learner_successful_td_rows_positive": (
            int(summary.get("successful_optimizer_td_rows") or 0) > 0),
        "learner_published_positive": published > 0,
        "learner_cold_reads_latest": published > 0 and readout.get("policy_version") == published,
    }


def _success_definition(*, native: bool = False) -> list[str]:
    if native:
        return [
            "all requested games reached natural terminal with clean process exits",
            "service Decide and CommitAck totals match independently per service",
            "training admissions match committed page rows after reported tails",
            "no detected page, protocol, handler or sidecar errors",
            "with --learner: a successful PPO update and cold read of the published version",
        ]
    return [
        "every synthetic Decide has exactly one delivered CommitAck reply",
        "every CommitAck receipt matches its Decide receipt",
        "every admitted row is written and its labels match the sent ACK",
        "persisted next_snapshot_id matches the real next Decide when both are available",
        "no unexplained missing/unexpected rows; tail drops are reported",
        "no page write, protocol, handler or sidecar parse failures",
        "the measurement window covered at least 90% of the requested time",
        "with --learner: a successful PPO update and cold read of the published version",
    ]


def _bench_limits(device: str = "cpu") -> list[str]:
    first = (
        "CPU-only loopback: no A100, CUDA graph, NCCL, MPS or multi-card "
        "contention is exercised." if device == "cpu" else
        "CUDA device requested: this tool does not establish A100, NCCL, MPS, "
        "CUDA-graph or multi-card production claims.")
    return [
        first,
        "The fixed frame is a synthetic public P1v3 combat fixture (ascension "
        "10), not a game asset, an A0 native frame or a Human row.",
        "Rows counted here are committed page rows; learner-used TD rows, KL "
        "and conversion are separate and are not inferred from this window.",
        "CommitAck -> page latency includes the production page pack deadline "
        "(4,096 rows / 500 ms) and episode chunking; it is not a learner "
        "ingest timestamp.  The bench default is 8 chunk steps; production "
        "stage-3 uses 32 and would make pages later.",
        "The R15 peer intervals are pacing targets from 3,072 nominal slots, "
        "not local service times and not a hardware roofline.",
        "Native mode is a separate verification; synthetic results cannot "
        "stand in for native-game legality or natural terminal behavior.",
    ]


def _write(report: dict[str, Any], output: Path | None) -> None:
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if output is None:
        sys.stdout.write(payload)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    sys.stderr.write(f"wrote {output}\n")


def _bench_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rl6_dhr1_loopback.py bench",
        description="Closed-loop synthetic workload against production DHR1 TCP "
                    "and real MFast CPU inference.")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--shard-mode", choices=("interleaved", "blocked"),
                        default="interleaved")
    parser.add_argument("--profile", choices=(*R15_PROFILES, "custom"),
                        default="r15-w4")
    parser.add_argument("--interval-ms", type=float, default=None)
    parser.add_argument("--jitter", choices=("none", "uniform", "lognormal"),
                        default="uniform")
    parser.add_argument("--jitter-ms", type=float, default=None)
    parser.add_argument("--jitter-sigma", type=float, default=0.15)
    parser.add_argument("--alignment",
                        choices=("staggered", "aligned", "random"),
                        default="staggered")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--warmup-seconds", type=float, default=0.75)
    parser.add_argument("--drain-seconds", type=float, default=3.0)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--request-timeout-s", type=float, default=30.0)
    parser.add_argument("--model", choices=("MFast-192", "MFast-256"),
                        default="MFast-192")
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"),
                        default="cpu")
    parser.add_argument("--vocabulary", type=Path, default=None)
    parser.add_argument("--max-batch-rows", type=int, default=512)
    parser.add_argument("--max-wait-ms", type=float, default=8.0)
    parser.add_argument("--episode-chunk-steps", type=int, default=8)
    parser.add_argument("--sidecar-format", choices=("json", "bin"),
                        default="json")
    parser.add_argument("--timing-every", type=int, default=1)
    parser.add_argument("--async-staging", action="store_true")
    parser.add_argument("--async-fetch", action="store_true")
    parser.add_argument("--greedy-worker-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1601)
    parser.add_argument("--scan-interval-ms", type=float, default=10.0)
    parser.add_argument("--scan-settle-ms", type=float, default=250.0)
    parser.add_argument("--learner", action="store_true")
    parser.add_argument("--learner-steps", type=int, default=1)
    parser.add_argument("--learner-wall-seconds", type=float, default=30.0)
    parser.add_argument("--learner-microbatch-rows", type=int, default=32)
    parser.add_argument("--learner-grad-accum-steps", type=int, default=2)
    parser.add_argument("--learner-min-new-rows", type=int, default=32)
    parser.add_argument("--learner-publish-every", type=int, default=1)
    parser.add_argument("--client-kind", choices=("synthetic", "native"),
                        default="synthetic")
    parser.add_argument("--native-command", default=None)
    parser.add_argument("--native-cwd", type=Path, default=None)
    parser.add_argument("--native-workers", type=int, default=0)
    parser.add_argument("--native-episodes", type=int, default=2)
    parser.add_argument("--native-timeout-s", type=float, default=120.0)
    parser.add_argument("--native-seed-prefix", default="R16LOCAL")
    parser.add_argument("--native-vocabulary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def _matrix_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rl6_dhr1_loopback.py matrix",
        description="Repeat short closed-loop cases and report paired counts.")
    parser.add_argument("--preset", choices=("quick", "jitter", "shard"), default="quick")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--warmup-seconds", type=float, default=0.5)
    parser.add_argument("--drain-seconds", type=float, default=3.0)
    parser.add_argument("--processes", type=int, default=1,
                        help="default process count; shard preset overrides it")
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--model", choices=("MFast-192", "MFast-256"),
                        default="MFast-192")
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"),
                        default="cpu")
    parser.add_argument("--max-batch-rows", type=int, default=512)
    parser.add_argument("--max-wait-ms", type=float, default=8.0)
    parser.add_argument("--episode-chunk-steps", type=int, default=8)
    parser.add_argument("--timing-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1601)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def _simulate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rl6_dhr1_loopback.py simulate",
        description="Arithmetic projection from R15 peer intervals; never an "
                    "A100 or hardware-roofline claim.")
    parser.add_argument("--profile", choices=(*R15_PROFILES, "custom"),
                        default="r15-w4")
    parser.add_argument("--slots", type=int, default=3_072)
    parser.add_argument("--interval-ms", type=float, default=None)
    parser.add_argument("--jitter", choices=("none", "uniform", "lognormal"),
                        default="uniform")
    parser.add_argument("--jitter-ms", type=float, default=None)
    parser.add_argument("--jitter-sigma", type=float, default=0.15)
    parser.add_argument("--rows-per-decision", type=float, default=1.0)
    parser.add_argument("--ack-fraction", type=float, default=1.0)
    parser.add_argument("--threshold-mhz", type=float, default=160.0)
    parser.add_argument("--upper-bound-mhz", type=float, default=None)
    parser.add_argument("--draws", type=int, default=20_000)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def _bench_config_from_args(args: argparse.Namespace) -> BenchConfig:
    return BenchConfig(
        processes=args.processes, connections=args.connections,
        shard_mode=args.shard_mode, profile=args.profile,
        interval_ms=args.interval_ms, jitter=args.jitter,
        jitter_ms=args.jitter_ms, jitter_sigma=args.jitter_sigma,
        alignment=args.alignment, seconds=args.seconds,
        warmup_seconds=args.warmup_seconds, drain_seconds=args.drain_seconds,
        startup_timeout_s=args.startup_timeout_s,
        request_timeout_s=args.request_timeout_s, model=args.model,
        device=args.device, vocabulary=args.vocabulary,
        max_batch_rows=args.max_batch_rows, max_wait_ms=args.max_wait_ms,
        episode_chunk_steps=args.episode_chunk_steps,
        sidecar_format=args.sidecar_format, timing_every=args.timing_every,
        async_staging=args.async_staging, async_fetch=args.async_fetch,
        greedy_worker_fraction=args.greedy_worker_fraction, seed=args.seed,
        scan_interval_ms=args.scan_interval_ms,
        scan_settle_ms=args.scan_settle_ms, learner=args.learner,
        learner_steps=args.learner_steps,
        learner_wall_seconds=args.learner_wall_seconds,
        learner_microbatch_rows=args.learner_microbatch_rows,
        learner_grad_accum_steps=args.learner_grad_accum_steps,
        learner_min_new_rows=args.learner_min_new_rows,
        learner_publish_every=args.learner_publish_every,
        client_kind=args.client_kind, native_command=args.native_command,
        native_cwd=args.native_cwd, native_workers=args.native_workers,
        native_episodes=args.native_episodes,
        native_timeout_s=args.native_timeout_s,
        native_seed_prefix=args.native_seed_prefix,
        native_vocabulary=args.native_vocabulary, output=args.output)


def _matrix_cases(preset: str, processes: int,
                  connections: int) -> list[dict[str, Any]]:
    if preset == "quick":
        return [
            {"case_id": "w4-uniform-staggered", "profile": "r15-w4",
             "jitter": "uniform", "alignment": "staggered",
             "processes": processes, "connections": connections},
            {"case_id": "w4-uniform-aligned", "profile": "r15-w4",
             "jitter": "uniform", "alignment": "aligned",
             "processes": processes, "connections": connections,
             "paired_with": "w4-uniform-staggered"},
            {"case_id": "w8-uniform-staggered", "profile": "r15-w8",
             "jitter": "uniform", "alignment": "staggered",
             "processes": processes, "connections": connections,
             "paired_with": "w4-uniform-staggered"},
            {"case_id": "w8-uniform-aligned", "profile": "r15-w8",
             "jitter": "uniform", "alignment": "aligned",
             "processes": processes, "connections": connections,
             "paired_with": "w8-uniform-staggered"},
        ]
    if preset == "jitter":
        return [
            {"case_id": "w4-none-staggered", "profile": "r15-w4",
             "jitter": "none", "alignment": "staggered",
             "processes": processes, "connections": connections},
            {"case_id": "w4-uniform-staggered", "profile": "r15-w4",
             "jitter": "uniform", "alignment": "staggered",
             "processes": processes, "connections": connections,
             "paired_with": "w4-none-staggered"},
            {"case_id": "w8-none-staggered", "profile": "r15-w8",
             "jitter": "none", "alignment": "staggered",
             "processes": processes, "connections": connections,
             "paired_with": "w4-none-staggered"},
            {"case_id": "w8-uniform-staggered", "profile": "r15-w8",
             "jitter": "uniform", "alignment": "staggered",
             "processes": processes, "connections": connections,
             "paired_with": "w8-none-staggered"},
        ]
    if preset == "shard":
        return [
            {"case_id": "w4-uniform-staggered-1x8", "profile": "r15-w4",
             "jitter": "uniform", "alignment": "staggered",
             "processes": 1, "connections": connections},
            {"case_id": "w4-uniform-staggered-2x8", "profile": "r15-w4",
             "jitter": "uniform", "alignment": "staggered",
             "processes": 2, "connections": connections,
             "paired_with": "w4-uniform-staggered-1x8"},
            {"case_id": "w8-uniform-staggered-1x8", "profile": "r15-w8",
             "jitter": "uniform", "alignment": "staggered",
             "processes": 1, "connections": connections,
             "paired_with": "w4-uniform-staggered-1x8"},
            {"case_id": "w8-uniform-staggered-2x8", "profile": "r15-w8",
             "jitter": "uniform", "alignment": "staggered",
             "processes": 2, "connections": connections,
             "paired_with": "w8-uniform-staggered-1x8"},
        ]
    raise ValueError(f"unknown matrix preset: {preset}")


def _run_summary(report: dict[str, Any], case_id: str,
                 repeat: int) -> dict[str, Any]:
    return {
        "case_id": case_id, "repeat": repeat, "status": report["status"],
        "counts": report["counts"], "rates": report["rates"],
        "latency_ms": report["latency_ms"],
        "row_timeliness_ms": report["row_timeliness"].get(
            "commit_to_page_ms", {"count": 0}),
        "success": report["success"],
        "per_connection": report["per_connection"],
    }


def matrix_report(config: MatrixConfig) -> dict[str, Any]:
    if config.repeats <= 0:
        raise SystemExit("--repeats must be positive")
    if config.seconds <= 0 or config.warmup_seconds < 0:
        raise SystemExit("matrix durations must be positive")
    cases = _matrix_cases(config.preset, config.processes, config.connections)
    runs: list[dict[str, Any]] = []
    raw_reports: dict[tuple[str, int], dict[str, Any]] = {}
    for case in cases:
        for repeat in range(config.repeats):
            bench_config = BenchConfig(
                processes=int(case["processes"]),
                connections=int(case["connections"]),
                profile=str(case["profile"]), jitter=str(case["jitter"]),
                alignment=str(case["alignment"]), seconds=config.seconds,
                warmup_seconds=config.warmup_seconds,
                drain_seconds=config.drain_seconds, model=config.model,
                device=config.device, max_batch_rows=config.max_batch_rows,
                max_wait_ms=config.max_wait_ms,
                episode_chunk_steps=config.episode_chunk_steps,
                timing_every=config.timing_every,
                seed=config.seed + repeat)
            try:
                report = bench_report(bench_config)
            except BaseException as error:  # noqa: BLE001 - preserve the run
                if config.fail_fast:
                    raise
                runs.append({
                    "case_id": case["case_id"], "repeat": repeat,
                    "status": "error",
                    "error": f"{type(error).__name__}: {str(error)[:300]}",
                })
                continue
            runs.append(_run_summary(report, case["case_id"], repeat))
            raw_reports[(case["case_id"], repeat)] = report
            if config.output_dir is not None:
                config.output_dir.mkdir(parents=True, exist_ok=True)
                _write(report, config.output_dir / (
                    f"{case['case_id']}-r{repeat}.json"))
    baseline = cases[0]["case_id"]
    paired: list[dict[str, Any]] = []
    for case in cases:
        base_case = str(case.get("paired_with", baseline))
        if base_case == case["case_id"]:
            continue
        deltas = []
        for repeat in range(config.repeats):
            base_report = raw_reports.get((base_case, repeat))
            case_report = raw_reports.get((case["case_id"], repeat))
            if base_report is None or case_report is None:
                continue
            base_conns = {item["index"]: item
                          for item in base_report["per_connection"]}
            case_conns = {item["index"]: item
                          for item in case_report["per_connection"]}
            common = sorted(set(base_conns) & set(case_conns))
            deltas.append({
                "repeat": repeat, "connections": len(common),
                "decisions_delta": sum(
                    case_conns[index]["measure_decisions"]
                    - base_conns[index]["measure_decisions"]
                    for index in common),
                "commit_acks_delta": sum(
                    case_conns[index]["measure_commit_acks"]
                    - base_conns[index]["measure_commit_acks"]
                    for index in common),
                "rows_expected_delta": sum(
                    case_conns[index]["rows_expected_measure"]
                    - base_conns[index]["rows_expected_measure"]
                    for index in common),
                "decide_rtt_p50_delta_ms_sum": sum(
                    case_conns[index]["decide_rtt_ms"].get("p50_ms", 0.0)
                    - base_conns[index]["decide_rtt_ms"].get("p50_ms", 0.0)
                    for index in common),
                "decide_rtt_p50_delta_ms_mean": (
                    sum(case_conns[index]["decide_rtt_ms"].get("p50_ms", 0.0)
                        - base_conns[index]["decide_rtt_ms"].get("p50_ms", 0.0)
                        for index in common) / len(common)
                    if common else 0.0),
            })
        paired.append({"case_id": case["case_id"], "baseline": base_case,
                       "runs": deltas})
    by_case: list[dict[str, Any]] = []
    for case in cases:
        selected = [run for run in runs if run["case_id"] == case["case_id"]]
        ok = [run for run in selected if run["status"] == "ok"]
        by_case.append({
            "case_id": case["case_id"], "runs": len(selected),
            "ok": len(ok),
            "success_all": len(ok) == len(selected) and bool(selected),
            "paired_with": case.get("paired_with"),
            "decisions_median": statistics.median(
                [run["counts"]["measure_decisions"] for run in ok]
            ) if ok else None,
            "rate_median": statistics.median(
                [run["rates"]["decisions_per_s"] for run in ok]
            ) if ok else None,
        })
    checks = {
        "all_cases_ran": len(runs) == len(cases) * config.repeats,
        "all_runs_ok": all(run["status"] == "ok" for run in runs),
        "repeats_at_least_three": config.repeats >= 3,
        "paired_baseline_present": any(
            item["case_id"] == baseline for item in by_case),
        "paired_runs_present": all(
            item["runs"] for item in paired) if paired else False,
    }
    return {
        "schema": MATRIX_SCHEMA,
        "kind": "matrix",
        "created_unix": time.time(),
        "status": "ok" if all(checks.values()) else "failed",
        "source": {"git_sha": _git_revision(), "frame_sha256": FRAME_SHA256},
        "config": {
            "preset": config.preset, "repeats": config.repeats,
            "seconds": config.seconds, "warmup_seconds": config.warmup_seconds,
            "model": config.model, "device": config.device,
            "max_batch_rows": config.max_batch_rows,
            "max_wait_ms": config.max_wait_ms,
            "episode_chunk_steps": config.episode_chunk_steps,
            "timing_every": config.timing_every, "seed": config.seed,
        },
        "cases": by_case,
        "paired_counts": paired,
        "runs": runs,
        "success": {"checks": checks, "passed": all(checks.values())},
        "limits": _bench_limits(config.device) + [
            "Matrix runs are sequential and short; they compare local "
            "topology effects, not A100 throughput."],
    }


def _simulate_mean_ms(profile: dict[str, Any], jitter: str, jitter_ms: float,
                      sigma: float, draws: int) -> float:
    if jitter in ("none", "uniform"):
        return float(profile["base_ms"])
    rng = random.Random(0x16)
    values = []
    for _ in range(max(1, draws)):
        values.append(_interval_ns(
            rng, base_ms=profile["base_ms"], jitter=jitter,
            jitter_ms=jitter_ms, sigma=sigma) / 1_000_000.0)
    return sum(values) / len(values)


def simulate_report(config: SimulateConfig) -> dict[str, Any]:
    if config.slots <= 0:
        raise SystemExit("--slots must be positive")
    if not math.isfinite(config.rows_per_decision) or config.rows_per_decision < 0:
        raise SystemExit("--rows-per-decision must be non-negative")
    if not 0.0 <= config.ack_fraction <= 1.0:
        raise SystemExit("--ack-fraction must be in [0, 1]")
    if config.threshold_mhz <= 0:
        raise SystemExit("--threshold-mhz must be positive")
    profile = _profile_values(config.profile, config.interval_ms,
                              config.jitter_ms)
    jitter_ms = ((profile["max_ms"] - profile["min_ms"]) / 2.0
                 if config.jitter_ms is None else float(config.jitter_ms))
    mean_ms = _simulate_mean_ms(profile, config.jitter, jitter_ms,
                                config.jitter_sigma, config.draws)
    min_ms = float(profile["min_ms"])
    max_ms = float(profile["max_ms"])
    nominal_h = config.slots * 3600.0 / (mean_ms / 1000.0) / 1e6
    upper_h = config.slots * 3600.0 / (min_ms / 1000.0) / 1e6
    lower_h = config.slots * 3600.0 / (max_ms / 1000.0) / 1e6
    row_factor = config.rows_per_decision * config.ack_fraction
    nominal_rows_h = nominal_h * row_factor
    required_ms = (config.slots * 3600.0 * row_factor
                   / (config.threshold_mhz * 1e6) * 1000.0
                   if row_factor > 0 else None)
    result: dict[str, Any] = {
        "schema": SIMULATE_SCHEMA,
        "kind": "simulate",
        "created_unix": time.time(),
        "source": {"git_sha": _git_revision(), "profile": profile},
        "config": {
            "slots": config.slots, "jitter": config.jitter,
            "jitter_ms": jitter_ms, "rows_per_decision":
            config.rows_per_decision, "ack_fraction": config.ack_fraction,
            "threshold_mhz": config.threshold_mhz,
            "upper_bound_mhz": config.upper_bound_mhz,
        },
        "interval_ms": {"mean": mean_ms, "min": min_ms, "max": max_ms},
        "projection": {
            "nominal_decisions_per_h": nominal_h,
            "nominal_rows_per_h": nominal_rows_h,
            "best_case_rows_per_h": upper_h * row_factor,
            "worst_case_rows_per_h": lower_h * row_factor,
            "required_interval_ms_for_threshold": required_ms,
            "threshold_mhz": config.threshold_mhz,
            "threshold_source": "R15 stage-2 short-window opening line "
                                "(160M/h); the formal 720s gate is separate",
            "projected_over_threshold": nominal_rows_h > config.threshold_mhz,
        },
        "r15_consistency": {
            "observed_td_mhz": profile["observed_td_mhz"],
            "observed_over_nominal": (
                profile["observed_td_mhz"] / nominal_rows_h
                if profile["observed_td_mhz"] is not None
                and nominal_rows_h > 0 else None),
        },
        "simulation": {
            "equivalent_to_a100": False,
            "what_it_is": "closed-loop slot/interval arithmetic using the R15 "
                          "observed peer intervals",
            "what_it_is_not": "not an A100 measurement, not a hardware "
                             "roofline, and not evidence of learner or "
                             "service throughput",
        },
        "limits": [
            "The projection assumes every slot is live and independent and "
            "that service/learner time is zero.",
            "The R15 intervals were observed on a 3-card A100 run; they are "
            "used only as pacing scales for the local loopback.",
            "No GPU, native game or PPO update is exercised by simulate.",
            "The 160M/h short-window line is not applied to local CPU "
            "loopback results; they use a different connection count and "
            "hardware.",
        ],
    }
    if config.upper_bound_mhz is not None:
        target = 0.8 * config.upper_bound_mhz
        required_80 = (config.slots * 3600.0 * row_factor
                       / (target * 1e6) * 1000.0 if row_factor > 0 else None)
        result["eighty_percent_target"] = {
            "upper_bound_mhz": config.upper_bound_mhz,
            "target_mhz": target,
            "required_interval_ms": required_80,
        }
    return result


def _dispatch(arguments: list[str]) -> int:
    command = arguments[0]
    if command == "bench":
        args = _bench_parser().parse_args(arguments[1:])
        report = bench_report(_bench_config_from_args(args))
        _write(report, args.output)
        return 0 if report["success"]["passed"] else 1
    if command == "matrix":
        args = _matrix_parser().parse_args(arguments[1:])
        report = matrix_report(MatrixConfig(
            preset=args.preset, repeats=args.repeats, seconds=args.seconds,
            warmup_seconds=args.warmup_seconds,
            drain_seconds=args.drain_seconds, processes=args.processes,
            connections=args.connections, model=args.model,
            device=args.device, max_batch_rows=args.max_batch_rows,
            max_wait_ms=args.max_wait_ms,
            episode_chunk_steps=args.episode_chunk_steps,
            timing_every=args.timing_every, seed=args.seed,
            output=args.output, output_dir=args.output_dir,
            fail_fast=args.fail_fast))
        _write(report, args.output)
        return 0 if report["success"]["passed"] else 1
    if command == "simulate":
        args = _simulate_parser().parse_args(arguments[1:])
        report = simulate_report(SimulateConfig(
            profile=args.profile, slots=args.slots,
            interval_ms=args.interval_ms, jitter=args.jitter,
            jitter_ms=args.jitter_ms, jitter_sigma=args.jitter_sigma,
            rows_per_decision=args.rows_per_decision,
            ack_fraction=args.ack_fraction, threshold_mhz=args.threshold_mhz,
            upper_bound_mhz=args.upper_bound_mhz, draws=args.draws,
            output=args.output))
        _write(report, args.output)
        return 0
    raise SystemExit(f"unknown subcommand: {command}")


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in ("bench", "matrix", "simulate"):
        return _dispatch(raw)
    args = _parser().parse_args(raw)
    _validate(args)
    torch.set_num_threads(args.torch_threads)
    if args.self_check_gil:
        report = _run_gil_self_check(args)
    else:
        report = asyncio.run(_run_loopback(args, _load_frame()))
    _write(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
