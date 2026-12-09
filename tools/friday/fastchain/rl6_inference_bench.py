#!/usr/bin/env python3
"""In-memory DHR1 throughput bench for ``Rl6InferenceRuntime``.

The macOS/CI host has no usable loopback for 1,600 concurrent connections, so
this harness drives the **real** ``_Dhr1ProtocolServer`` connection parser with
a fake ``asyncio`` transport and no socket at all.  Everything below the wire
is production code: the real ``Rl6InferenceRuntime``, real P1v3 frames decoded
by the C99 decoder, real Decide replies, real 48-byte CommitAck requests, real
``.p1v3page`` + ``.rollout.bin`` writer, and the same 5% Bresenham greedy arm.

One process of W shares the same shard directory; ``--processes 2`` launches
two independent interpreters with disjoint connection ranges, which is the
multi-worker shape from ``inference_workers = 2`` without needing two GPUs.

Example::

    python tools/friday/fastchain/rl6_inference_bench.py \
        --connections 1600 --steps 400 --simulated-forward-ms 2.5

The script prints one JSON object (and optionally writes ``--output``).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Import the tree named by PYTHONPATH (the baseline checkout for an A/B run),
# never the directory containing this script.
from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.v3._fast_bridge import fast_bridge_available, fast_bridge_error
from stpd.p1.v3.transport import (
    COMMIT_ACK_STRUCT,
    DHR1_MSG_COMMIT_ACK,
    MAGIC,
    RESPONSE_HEADER,
    VERSION,
    encode_request,
)

try:  # Python 3.10+
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX
    _resource = None


class _FakeSocket:
    def setsockopt(self, *_args: Any) -> None:
        return None


class _FakeTransport:
    """The minimum ``asyncio.Transport`` surface the DHR1 Protocol touches."""

    def __init__(self, connection: Any, bench: _BenchConnection) -> None:
        self.connection = connection
        self.bench = bench
        self.socket = _FakeSocket()
        self.closed = False

    def get_extra_info(self, name: str, default: Any = None) -> Any:
        if name == "socket":
            return self.socket
        return default

    def set_write_buffer_limits(self, high: int | None = None,
                                low: int | None = None) -> None:
        del high, low

    def is_closing(self) -> bool:
        return self.closed

    def write(self, data: bytes) -> None:
        self.bench.on_response(data)

    def close(self) -> None:
        self.closed = True


class _BenchConnection:
    """One DHR1 client state machine: Decide -> CommitAck -> next Decide."""

    def __init__(self, bench: _Bench, connection: Any, frame: bytes,
                 token: int, episode_id: int) -> None:
        self.bench = bench
        self.connection = connection
        self.frame = frame
        self.token = token
        self.episode_id = episode_id
        self.step = 0
        self.receipt = 0
        self.expecting = "decide"
        self.transport = _FakeTransport(connection, self)
        self.decide_message = encode_request(frame, snapshot_id=1,
                                             control_token=token)
        connection.connection_made(self.transport)

    def start(self) -> None:
        self.connection.data_received(self.decide_message)

    def _ack_message(self, *, terminal: bool) -> bytes:
        payload = COMMIT_ACK_STRUCT.pack(
            self.receipt, 1, 1 if terminal else 0, 0, 10, 0, 0,
            0.0, 70.0, self.episode_id, self.step, 0, 0)
        return encode_request(payload, snapshot_id=1, control_token=self.token,
                              flags=DHR1_MSG_COMMIT_ACK)

    def on_response(self, data: bytes) -> None:
        if len(data) < RESPONSE_HEADER.size:
            self.bench.fail("short_response", len(data))
            return
        (magic, version, status, _reserved, _action_index, _reserved2,
         receipt_id, detail_len) = RESPONSE_HEADER.unpack_from(data, 0)
        if magic != MAGIC or version != VERSION:
            self.bench.fail("bad_response_header", f"{magic!r}/{version}")
            return
        if detail_len:
            self.bench.fail("response_detail", data[RESPONSE_HEADER.size:][:200])
            return
        if status != 1:
            self.bench.fail("receipt_status", int(status))
            return
        if self.expecting == "decide":
            self.receipt = int(receipt_id)
            self.expecting = "commit"
            self.bench.decisions += 1
            # A real client writes over a socket; this in-memory transport must
            # not re-enter data_received while the server is still inside the
            # previous _parse() (that would replay the buffered frame).  One
            # call_soon hop is the transport boundary, not an extra coroutine.
            self.bench.loop.call_soon(
                self.connection.data_received,
                self._ack_message(terminal=self.step == self.bench.steps - 1))
        else:
            self.expecting = "decide"
            self.bench.commits += 1
            self.step += 1
            if self.step >= self.bench.steps:
                self.bench.finished(self)
            else:
                self.bench.loop.call_soon(
                    self.connection.data_received, self.decide_message)


class _Bench:
    def __init__(self, arguments: argparse.Namespace) -> None:
        self.arguments = arguments
        self.steps = int(arguments.steps)
        self.connections = int(arguments.connections)
        self.decisions = 0
        self.commits = 0
        self.errors: list[str] = []
        self.done = 0
        self.started_at: float | None = None
        self.started_unix: float | None = None
        self.ended_at: float | None = None
        self.ended_unix: float | None = None
        self._done_future: asyncio.Future[None] | None = None
        self.cpu_start = self._cpu_seconds()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.runtime: Rl6InferenceRuntime | None = None
        self.server: Any = None
        self.clients: list[_BenchConnection] = []

    @staticmethod
    def _cpu_seconds() -> float:
        usage = (_resource.getrusage(_resource.RUSAGE_SELF)
                 if _resource is not None else None)
        return (usage.ru_utime + usage.ru_stime) if usage is not None else 0.0

    def fail(self, code: str, detail: Any) -> None:
        self.errors.append(f"{code}:{detail}")

    def finished(self, client: _BenchConnection) -> None:
        self.done += 1
        if self.done >= len(self.clients) and self.ended_at is None:
            self.ended_at = time.perf_counter()
            self.ended_unix = time.time()
            if self._done_future is not None and not self._done_future.done():
                self._done_future.set_result(None)

    async def run(self) -> dict[str, Any]:
        from stpd.p1.v3.transport import _Dhr1ProtocolServer
        from stpd.rl.rl6_runner import build_fixture_page

        page, vocabulary = build_fixture_page(1, page_id="rl6-mem-bench")
        frame = page.row(0)
        arguments = self.arguments
        shard_dir = Path(arguments.shard_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)
        self.loop = asyncio.get_running_loop()
        stats = {name: 0 for name in (
            "requests", "decisions", "commit_acks", "protocol_errors",
            "handler_errors", "connections", "connection_id_max")}
        self.runtime = Rl6InferenceRuntime(
            arguments.model, device="cpu", vocabulary=vocabulary,
            max_batch_rows=arguments.batch_rows,
            max_wait_ms=arguments.max_wait_ms,
            queue_capacity=max(4096, arguments.connections * 2),
            use_cuda_graph=False,
            require_commit_ack=True,
            episode_chunk_steps=arguments.episode_chunk_steps,
            page_pack_rows=arguments.page_pack_rows,
            page_pack_wait_ms=arguments.page_pack_wait_ms,
            shard_fsync=False,
            sidecar_format="bin",
            shard_dir=shard_dir,
            page_prefix=arguments.page_prefix,
            greedy_worker_fraction=arguments.greedy_fraction,
            episode_log=arguments.episode_log,
            simulated_forward_ms=arguments.simulated_forward_ms,
            seed=arguments.seed)
        self.server = _Dhr1ProtocolServer(
            self.runtime, stats, max_frame_bytes=1 << 20,
            max_connections=max(16, arguments.connections))
        self.runtime.dhr1_fast_attach(self.loop, self.server._deliver)
        self.cpu_start = self._cpu_seconds()
        self.started_at = time.perf_counter()
        self.started_unix = time.time()
        self._done_future = self.loop.create_future()
        for index in range(arguments.connections):
            connection = self.server._factory()
            client = _BenchConnection(self, connection, frame,
                                      token=index + 1, episode_id=index + 1)
            self.clients.append(client)
            client.start()
        await asyncio.sleep(0)
        timeout = arguments.timeout_s
        try:
            await asyncio.wait_for(self._done_future, timeout=timeout)
        except TimeoutError:
            self.fail("timeout",
                      f"{self.commits}/{arguments.connections * self.steps}")
        return self.report()

    def report(self) -> dict[str, Any]:
        assert self.runtime is not None
        assert self.started_at is not None
        ended = self.ended_at or time.perf_counter()
        wall = max(0.0, ended - self.started_at)
        cpu = max(0.0, self._cpu_seconds() - self.cpu_start)
        close_started = time.perf_counter()
        runtime_stats = self.runtime.close()
        close_s = time.perf_counter() - close_started
        rows = self.commits
        rate = rows / wall if wall > 0 else 0.0
        failures = int(runtime_stats.get("commits_failed", 0))
        refused = int(runtime_stats.get("rows_refused", 0))
        page_failures = int(runtime_stats.get("page_write_failures", 0))
        return {
            "schema": "stpd/rl6-inference-memory-bench-1",
            "pid": os.getpid(),
            "connections": self.connections,
            "steps": self.steps,
            "rows": rows,
            "expected_rows": self.connections * self.steps,
            "decisions": self.decisions,
            "commits": self.commits,
            "wall_seconds": wall,
            "started_unix": self.started_unix,
            "ended_unix": self.ended_unix,
            "close_seconds": close_s,
            "rows_per_second": rate,
            "rows_per_hour": rate * 3600.0,
            "process_cpu_seconds": cpu,
            "process_cpu_cores": (cpu / wall) if wall > 0 else 0.0,
            "errors": len(self.errors),
            "error_samples": self.errors[:5],
            "commits_failed": failures,
            "rows_refused": refused,
            "page_write_failures": page_failures,
            "flush_error": runtime_stats.get("flush_error"),
            "episode_gaps": int(runtime_stats.get("episode_gaps", 0)),
            "unanchored_tail_rows_dropped": int(
                runtime_stats.get("unanchored_tail_rows_dropped", 0)),
            "batches": int(runtime_stats.get("batches", 0)),
            "avg_batch_size": float(runtime_stats.get("avg_batch_size", 0.0)),
            "pages_flushed": int(runtime_stats.get("pages_flushed", 0)),
            "wire_bytes": int(runtime_stats.get("wire_bytes", 0)),
            "greedy_commits_acked": int(
                runtime_stats.get("greedy_commits_acked", 0)),
            "fast_bridge": bool(fast_bridge_available()),
            "fast_bridge_error": fast_bridge_error(),
            "simulated_forward_ms": self.arguments.simulated_forward_ms,
            "sidecar_format": "bin",
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--connections", type=int, default=1600)
    parser.add_argument("--steps", type=int, default=400,
                        help="Decide/CommitAck steps per connection")
    parser.add_argument("--batch-rows", type=int, default=512)
    parser.add_argument("--max-wait-ms", type=float, default=4.0)
    parser.add_argument("--episode-chunk-steps", type=int, default=64)
    parser.add_argument("--page-pack-rows", type=int, default=4096)
    parser.add_argument("--page-pack-wait-ms", type=float, default=50.0)
    parser.add_argument("--greedy-fraction", type=float, default=0.05)
    parser.add_argument("--simulated-forward-ms", type=float, default=0.0)
    parser.add_argument("--model", default="MFast-256",
                        choices=("MFast-256", "MFast-192"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--page-prefix", default="bench")
    parser.add_argument("--shard-dir", default=None)
    parser.add_argument("--episode-log", default=None)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--processes", type=int, default=1,
                        help="launch N independent interpreters (connections split)")
    parser.add_argument("--worker-index", type=int, default=0,
                        help="internal: child index for --processes")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="internal: parent aggregation marker")
    return parser


def _run_single(arguments: argparse.Namespace) -> dict[str, Any]:
    bench = _Bench(arguments)
    return asyncio.run(bench.run())


def _run_parent(arguments: argparse.Namespace) -> dict[str, Any]:
    """Split connections across W subprocesses that share one shard dir."""
    processes = int(arguments.processes)
    connections = int(arguments.connections)
    base, extra = divmod(connections, processes)
    shard_dir = Path(arguments.shard_dir or tempfile.mkdtemp(
        prefix="rl6-bench-shards-"))
    shard_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    child_logs: list[Path] = []
    children: list[subprocess.Popen[bytes]] = []
    started = time.perf_counter()
    for worker in range(processes):
        count = base + (1 if worker < extra else 0)
        output = Path(shard_dir) / f"bench-{os.getpid()}-{worker}.json"
        outputs.append(output)
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--connections", str(count),
                   "--steps", str(arguments.steps),
                   "--batch-rows", str(arguments.batch_rows),
                   "--max-wait-ms", str(arguments.max_wait_ms),
                   "--episode-chunk-steps", str(arguments.episode_chunk_steps),
                   "--page-pack-rows", str(arguments.page_pack_rows),
                   "--page-pack-wait-ms", str(arguments.page_pack_wait_ms),
                   "--greedy-fraction", str(arguments.greedy_fraction),
                   "--simulated-forward-ms", str(arguments.simulated_forward_ms),
                   "--model", arguments.model,
                   "--seed", str(arguments.seed + worker),
                   "--page-prefix", f"{arguments.page_prefix}-w{worker}",
                   "--shard-dir", str(shard_dir),
                   "--timeout-s", str(arguments.timeout_s),
                   "--worker-index", str(worker),
                   "--output", str(output)]
        if arguments.episode_log:
            stem = Path(arguments.episode_log)
            child_log = stem.with_name(f"{stem.stem}-w{worker}{stem.suffix}")
            command += ["--episode-log", str(child_log)]
        child_log = Path(shard_dir) / f"bench-{os.getpid()}-{worker}.log"
        child_logs.append(child_log)
        with child_log.open("wb") as log_handle:
            children.append(subprocess.Popen(
                command, stdout=log_handle, stderr=subprocess.STDOUT))
    codes = [child.wait() for child in children]
    parent_wall = time.perf_counter() - started
    reports: list[dict[str, Any]] = []
    for output in outputs:
        try:
            reports.append(json.loads(output.read_text()))
        except (OSError, ValueError):
            continue
    rows = sum(int(report.get("rows", 0)) for report in reports)
    cpu = sum(float(report.get("process_cpu_seconds", 0.0)) for report in reports)
    errors = sum(int(report.get("errors", 0)) for report in reports)
    runtime_failures = sum(
        int(report.get("commits_failed", 0))
        + int(report.get("rows_refused", 0))
        + int(report.get("page_write_failures", 0))
        for report in reports)
    child_starts = [float(report["started_unix"]) for report in reports
                    if isinstance(report.get("started_unix"), (int, float))]
    child_ends = [float(report["ended_unix"]) for report in reports
                  if isinstance(report.get("ended_unix"), (int, float))]
    wall = (max(child_ends) - min(child_starts)
            if child_starts and child_ends else parent_wall)
    rate = rows / wall if wall > 0 else 0.0
    return {
        "schema": "stpd/rl6-inference-memory-bench-multi-1",
        "processes": processes,
        "connections": connections,
        "steps": arguments.steps,
        "rows": rows,
        "expected_rows": connections * arguments.steps,
        "wall_seconds": wall,
        "parent_wall_seconds": parent_wall,
        "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0,
        "process_cpu_seconds": cpu,
        "process_cpu_cores": (cpu / wall) if wall > 0 else 0.0,
        "errors": errors + runtime_failures,
        "child_exit_codes": codes,
        "children": reports,
        "child_logs": [str(path) for path in child_logs],
        "shard_dir": str(shard_dir),
        "simulated_forward_ms": arguments.simulated_forward_ms,
    }


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.connections <= 0 or arguments.steps <= 0:
        raise SystemExit("--connections and --steps must be positive")
    if arguments.processes < 1:
        raise SystemExit("--processes must be positive")
    report = (_run_parent(arguments) if arguments.processes > 1
              else _run_single(arguments))
    text = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output:
        Path(arguments.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("errors", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
