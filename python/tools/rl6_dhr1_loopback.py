"""Closed-loop DHR1 TCP latency benchmark with a fixed P1v3 payload.

The client is deliberately closed-loop: each connection sends one Decide,
waits for the complete 24-byte reply, sends one CommitAck, waits for its reply,
and only then starts the next Decide.  The server is the production
``Rl6InferenceRuntime`` behind the production ``Dhr1TcpServer`` hot path on a
real loopback TCP socket.  Nothing here is open-loop and nothing substitutes
internal stage timers for the client's observed round trip.

Two modes:

* default: run ``--connections`` closed-loop clients for ``--seconds`` after a
  warmup and report client RTTs plus the server's opt-in DHR1 timing report.
* ``--self-check-gil``: validate that the scheduled-wake probe responds to a
  known pure-Python GIL holder and to ``sys.setswitchinterval``, and does not
  respond to a torch CPU kernel that releases the GIL.

The fixed frame is the synthetic P1v3 combat fixture under
``python/tests/fixtures/rl6_dhr1``.  It is not a game asset or a Human row.
No site address, local path, credential or model weight is written to the
output.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import torch

from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.v3.timing import GilProbe
from stpd.p1.v3.transport import (
    AsyncDhr1TcpClient,
    CommitAckPayload,
    Dhr1TcpServer,
    DirectReceiptStatus,
)

PY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_ROOT.parent
FRAME_PATH = PY_ROOT / "tests" / "fixtures" / "rl6_dhr1" / "fixed-combat-frame.b64"
VOCAB_PATH = REPO_ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"
FRAME_SHA256 = "52402ed4624db04ae2dcc505dd9000f8f0aa9f940a3444eaeb249dde311fc308"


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


def _write(report: dict[str, Any], output: Path | None) -> None:
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if output is None:
        sys.stdout.write(payload)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    sys.stderr.write(f"wrote {output}\n")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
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
