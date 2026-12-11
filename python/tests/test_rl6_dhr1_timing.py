"""DHR1 closed-loop timing regressions.

The real-TCP case uses the production ``Rl6InferenceRuntime``, the production
DHR1 ``asyncio.Protocol`` server, the fixed synthetic P1v3 frame and a client
that sends the next Decide only after it has read both the Decide reply and the
CommitAck reply.  The other cases pin the sampling/denominator rules on the
transport parser itself without a GPU or a wall-clock performance threshold.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.v3.timing import (
    TOTAL_BINS,
    GilProbe,
    LatencyHistogram,
    latency_bin_index,
    latency_bin_upper_ns,
)
from stpd.p1.v3.transport import (
    AsyncDhr1TcpClient,
    CommitAckPayload,
    Dhr1TcpServer,
    DirectReceiptStatus,
    _Dhr1ProtocolConnection,
    _Dhr1ProtocolServer,
    encode_commit_ack_request,
    encode_request,
    encode_response,
)

ROOT = Path(__file__).resolve().parents[2]
FRAME_FILE = Path(__file__).parent / "fixtures" / "rl6_dhr1" / "fixed-combat-frame.b64"
FRAME_SHA256 = "52402ed4624db04ae2dcc505dd9000f8f0aa9f940a3444eaeb249dde311fc308"
VOCAB_FILE = ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"


def _frame() -> bytes:
    frame = base64.b64decode(FRAME_FILE.read_bytes())
    assert hashlib.sha256(frame).hexdigest() == FRAME_SHA256
    return frame


class _Transport:
    def __init__(self, buffer_bytes: int = 0) -> None:
        self.writes: list[bytes] = []
        self.buffer_bytes = buffer_bytes
        self.closing = False

    def write(self, data: bytes) -> None:
        self.writes.append(bytes(data))

    def is_closing(self) -> bool:
        return self.closing

    def close(self) -> None:
        self.closing = True

    def get_write_buffer_size(self) -> int:
        return self.buffer_bytes


class _Handler:
    """Inline fake handler with optional per-stage stamps."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.fail_commit = False
        self.decisions: list[tuple[int, int]] = []
        self.commits: list[int] = []

    def dhr1_fast_attach(self, *_args: object, **_kwargs: object) -> None:
        return None

    def dhr1_fast_decide(self, frame: bytes, *, snapshot_id: int,
                         control_token: int, connection_id: int,
                         responder: Any, timing: Any = None) -> None:
        if self.fail:
            raise RuntimeError("intentional handler failure")
        self.decisions.append((snapshot_id, control_token))
        if timing is not None:
            timing.enqueue_ns = time.perf_counter_ns()
            time.sleep(0.0002)
            timing.decode_start_ns = time.perf_counter_ns()
            time.sleep(0.0002)
            timing.decode_end_ns = time.perf_counter_ns()
            timing.decoded_put_ns = timing.decode_end_ns + 1_000
            timing.gpu_take_ns = timing.decoded_put_ns + 1_000
            timing.lock_start_ns = timing.gpu_take_ns + 500
            timing.forward_start_ns = timing.lock_start_ns + 500
            timing.staging_end_ns = timing.forward_start_ns + 1_000
            timing.forward_exec_start_ns = timing.staging_end_ns + 500
            timing.forward_exec_end_ns = timing.forward_exec_start_ns + 2_000
            timing.forward_end_ns = timing.forward_exec_end_ns + 500
            timing.finalize_put_start_ns = time.perf_counter_ns()
            timing.finalize_put_ns = timing.finalize_put_start_ns + 500
            timing.finalize_take_ns = timing.finalize_put_ns + 250
            timing.finalize_start_ns = timing.finalize_take_ns + 250
            time.sleep(0.00005)
            timing.reply_ready_ns = time.perf_counter_ns()
            timing.arm = "control"
            timing.policy_version = 3
            timing.schedule_ns = time.perf_counter_ns()
        responder._send(DirectReceiptStatus.Delivered, 1, snapshot_id, "",
                        timing=timing)

    def dhr1_fast_commit(self, ack: Any, *, next_snapshot_id: int,
                         control_token: int, connection_id: int) -> None:
        if self.fail_commit:
            raise ValueError("intentional CommitAck refusal")
        self.commits.append(int(ack.receipt_id))


def _connection(handler: _Handler, *, timing_every: int = 1,
                buffer_bytes: int = 0
                ) -> tuple[_Dhr1ProtocolConnection, _Transport,
                           _Dhr1ProtocolServer]:
    stats = {"requests": 0, "decisions": 0, "commit_acks": 0,
             "protocol_errors": 0, "handler_errors": 0, "connections": 0,
             "connection_id_max": 0}
    server = _Dhr1ProtocolServer(
        handler, stats, max_frame_bytes=1 << 20, max_connections=8,
        timing_sample_every=timing_every)
    connection = _Dhr1ProtocolConnection(server, 1)
    transport = _Transport(buffer_bytes=buffer_bytes)
    connection.transport = transport  # type: ignore[assignment]
    return connection, transport, server


def test_timing_disabled_by_default_allocates_no_sample() -> None:
    connection, transport, server = _connection(_Handler(), timing_every=0)
    connection.data_received(encode_request(b"frame", 7, 9))
    assert len(transport.writes) == 1
    assert server.timing.enabled is False
    snapshot = server.timing_snapshot()
    assert snapshot["enabled"] is False
    assert snapshot["decides_seen"] == 0
    assert snapshot["counters"] == {}


def test_first_byte_span_covers_split_chunks_and_stage_spans() -> None:
    connection, transport, server = _connection(_Handler())
    request = encode_request(b"frame", 7, 9)
    connection.data_received(request[:-1])
    time.sleep(0.001)
    connection.data_received(request[-1:])
    assert len(transport.writes) == 1

    timing = server.timing_snapshot()
    assert timing["enabled"] is True
    assert timing["counters"]["sampled"] == 1
    assert timing["counters"]["completed"] == 1
    assert timing["stages"]["arrival_to_frame"]["count"] == 1
    assert timing["stages"]["arrival_to_frame"]["p50_upper_ms"] >= 0.4
    for stage in ("frame_to_enqueue", "enqueue_to_decode", "decode",
                  "decode_to_put", "put_to_gpu_take", "gpu_take_to_lock",
                  "lock_wait", "staging", "forward_exec", "forward",
                  "finalize_put_wait", "finalize_put_to_take", "finalize",
                  "decode_to_reply", "reply_ready_to_schedule",
                  "schedule_to_loop", "reply_to_write",
                  "first_byte_to_write"):
        assert timing["stages"][stage]["count"] == 1, stage
    assert timing["by_arm"] == {"control": 1}
    assert timing["policy_versions"] == [3]
    assert timing["write_buffer"]["kernel_accept_inferred_replies"] == 1
    assert timing["write_buffer"]["unknown_replies"] == 0
    json.dumps(timing)


def test_same_connection_reply_ack_and_next_decide_timeline() -> None:
    connection, _transport, server = _connection(_Handler())
    connection.data_received(encode_request(b"frame", 7, 9))
    ack = CommitAckPayload(
        receipt_id=7, commit_status=DirectReceiptStatus.Delivered,
        terminal=False, outcome_class=0, ascension=0, combat=False,
        reward=0.0, hp_target=1.0, episode_id=1, step_index=0)
    connection.data_received(encode_commit_ack_request(
        ack, next_snapshot_id=8, control_token=9))
    connection.data_received(encode_request(b"frame", 8, 9))

    timing = server.timing_snapshot()
    assert timing["counters"]["first_decide"] == 1
    assert timing["timeline"]["decide_reply_to_commit_ack"]["count"] == 1
    assert timing["timeline"]["commit_ack_to_reply"]["count"] == 1
    assert timing["timeline"]["commit_ack_reply_to_next_decide"]["count"] == 1
    assert timing["timeline"]["commit_ack_to_next_decide"]["count"] == 1
    assert timing["timeline"]["decide_reply_to_next_decide"]["count"] == 1


def test_timeline_excludes_episode_boundaries_and_stale_ack_replies() -> None:
    handler = _Handler()
    connection, _transport, server = _connection(handler)

    def commit(snapshot_id: int) -> None:
        ack = CommitAckPayload(
            receipt_id=snapshot_id, commit_status=DirectReceiptStatus.Delivered,
            terminal=False, outcome_class=0, ascension=0, combat=False,
            reward=0.0, hp_target=1.0, episode_id=1, step_index=0)
        connection.data_received(encode_commit_ack_request(
            ack, next_snapshot_id=snapshot_id + 1, control_token=9))

    connection.data_received(encode_request(b"frame", 7, 9))
    commit(7)
    connection.data_received(encode_request(b"frame", 8, 9))
    handler.fail_commit = True
    commit(8)
    connection.data_received(encode_request(b"frame", 9, 9))
    connection.data_received(encode_request(b"frame", 10, 10))

    timing = server.timing_snapshot()
    assert timing["timeline"]["commit_ack_reply_to_next_decide"]["count"] == 1
    assert timing["timeline"]["decide_reply_to_next_decide"]["count"] == 2
    assert timing["counters"]["decide_without_commit_ack_reply"] == 1
    assert timing["counters"]["episode_boundary"] == 1


def test_tcp_submit_rejection_replies_and_releases_the_connection(tmp_path) -> None:
    async def scenario():
        runtime = _runtime(tmp_path)
        server = Dhr1TcpServer(
            "127.0.0.1", 0, runtime.async_handle_request, timing_sample_every=1)
        await server.start()
        try:
            async with AsyncDhr1TcpClient("127.0.0.1", server.bound_port) as client:
                refusal = await asyncio.wait_for(client.exchange(b"bad", 7, 9), timeout=5)
                assert refusal.status is DirectReceiptStatus.NotStarted
                assert refusal.detail.startswith("wire_truncated:")
                decision = await asyncio.wait_for(client.exchange(_frame(), 8, 9), timeout=5)
                assert decision.status is DirectReceiptStatus.Delivered
            counters = server.timing_snapshot()["counters"]
            assert counters["error_replies"] == 1
            assert counters["delivered_replies"] == 1
        finally:
            await server.close()
            runtime.close()

    asyncio.run(scenario())


def test_handler_failure_drops_the_sample_without_entering_latency() -> None:
    connection, _transport, server = _connection(_Handler(fail=True))
    connection.data_received(encode_request(b"frame", 7, 9))
    timing = server.timing_snapshot()
    assert timing["counters"]["sampled"] == 1
    assert timing["counters"]["dropped"] == 1
    assert timing["counters"]["dropped_handler_exception"] == 1
    assert timing["counters"]["completed"] == 0
    assert all(stage["count"] == 0 for stage in timing["stages"].values())


def test_sampling_stride_keeps_the_selected_denominator() -> None:
    connection, _transport, server = _connection(_Handler(), timing_every=2)
    for snapshot_id in (1, 2, 3, 4):
        connection.data_received(encode_request(b"frame", snapshot_id, 9))
    timing = server.timing_snapshot()
    assert timing["decides_seen"] == 4
    assert timing["counters"]["sampled"] == 2
    assert timing["counters"]["completed"] == 2
    assert timing["stages"]["first_byte_to_write"]["count"] == 2


def test_asyncio_write_buffer_is_counted_separately() -> None:
    connection, _transport, server = _connection(_Handler(), buffer_bytes=7)
    connection.data_received(encode_request(b"frame", 7, 9))
    timing = server.timing_snapshot()
    assert timing["counters"]["write_asyncio_buffered"] == 1
    assert timing["counters"]["write_kernel_accept_inferred"] == 0
    assert timing["write_buffer"]["buffered_bytes_sum"] == 7
    assert timing["write_buffer"]["buffered_bytes_max"] == 7


def test_timing_buffer_probe_failure_preserves_delivery(monkeypatch) -> None:
    connection, transport, server = _connection(_Handler())

    def unavailable() -> int:
        raise RuntimeError("no transport buffer metric")

    monkeypatch.setattr(transport, "get_write_buffer_size", unavailable)
    connection.data_received(encode_request(b"frame", 7, 9))
    connection.data_received(encode_request(b"frame", 8, 9))
    assert len(transport.writes) == 2
    assert server.timing_snapshot()["write_buffer"]["unknown_replies"] == 2


def test_batched_delivery_shares_callback_timestamp() -> None:
    connection, _transport, server = _connection(_Handler())
    now = time.perf_counter_ns()
    first = server.timing.begin_decide(1, now, now)
    second = server.timing.begin_decide(1, now, now)
    assert first is not None and second is not None
    first.reply_ready_ns = second.reply_ready_ns = now
    server._deliver([
        (connection, int(DirectReceiptStatus.Delivered), 1, 1, "", first),
        (connection, int(DirectReceiptStatus.Delivered), 1, 2, "", second),
    ])
    assert first.loop_ns == second.loop_ns
    assert now <= first.loop_ns <= first.write_return_ns <= second.write_return_ns


def test_timing_does_not_change_the_response_bytes() -> None:
    plain, plain_transport, _plain_server = _connection(
        _Handler(), timing_every=0)
    timed, timed_transport, _timed_server = _connection(
        _Handler(), timing_every=1)
    request = encode_request(b"frame", 7, 9)
    plain.data_received(request)
    timed.data_received(request)
    assert plain_transport.writes == timed_transport.writes
    assert timed_transport.writes == [
        encode_response(DirectReceiptStatus.Delivered, 1, 7, "")]


def test_closed_loop_reports_put_wait_and_queue_residence_separately(
        tmp_path: Path) -> None:
    """A one-slot queue must show producer blocking and real queue residence.

    The headline ``decode_to_reply`` includes both; ``decode_to_put`` is the
    producer's blocked ``put`` and ``put_to_gpu_take`` is the batch's actual
    wait in the queue.  This is the distinction R15's ``decode_backlog_ms``
    could not make.
    """
    frame = _frame()

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        runtime = _runtime(
            tmp_path, shard_dir=None, max_batch_rows=4, max_wait_ms=4.0,
            decoded_queue_capacity=1,
            simulated_forward_ms=1e-6, simulated_forward_fixed_ms=15.0)
        server = Dhr1TcpServer(
            "127.0.0.1", 0, runtime.async_handle_request,
            max_connections=16, timing_sample_every=1)
        await server.start()
        try:
            port = int(server.bound_port)

            async def client(index: int) -> None:
                async with AsyncDhr1TcpClient("127.0.0.1", port) as client:
                    snapshot_id = 100 * (index + 1)
                    control_token = 0x2000 + index
                    for step in range(4):
                        reply = await client.exchange(
                            frame, snapshot_id, control_token)
                        ack = CommitAckPayload(
                            receipt_id=reply.receipt_id,
                            commit_status=DirectReceiptStatus.Delivered,
                            terminal=False, outcome_class=0, ascension=10,
                            combat=True, reward=0.0, hp_target=1.0,
                            episode_id=index + 1, step_index=step)
                        await client.send_commit_ack(
                            ack, next_snapshot_id=snapshot_id + 1,
                            control_token=control_token)
                        snapshot_id += 1

            await asyncio.gather(*(client(i) for i in range(8)))
            timing = server.timing_snapshot()
            stats = runtime.stats()
        finally:
            await server.close()
            runtime.close()
        return timing, stats

    timing, stats = asyncio.run(scenario())
    stages = timing["stages"]
    assert stages["decode_to_put"]["count"] == 32
    assert stages["put_to_gpu_take"]["count"] == 32
    assert stages["decode_to_put"]["sum_ms"] > 0
    assert stages["put_to_gpu_take"]["sum_ms"] > 0
    assert stages["frame_to_write"]["count"] == 32
    assert stats["decoded_queue_capacity"] == 1
    assert stats["decoded_queue_max_depth"] <= 1
    assert stats["decoded_queue_ms"] > 0
    assert stats["decode_backlog_ms"] > 0
    assert stats["finalize_queue_max_depth"] <= 4


def test_queue_capacity_moves_wait_but_not_end_to_end_latency(
        tmp_path: Path) -> None:
    """Pin the R16 negative result: do not sell queue shrinking as throughput.

    With the forward thread as the bottleneck, a deeper decoded queue holds
    more inventory and raises the headline ``decode_to_reply``; a one-slot
    queue blocks the producer's ``put`` instead.  ``frame_to_write`` and
    rows/s must stay flat, otherwise the comparison is invalid.
    """
    frame = _frame()

    async def scenario(capacity: int) -> dict[str, Any]:
        runtime = _runtime(
            tmp_path, shard_dir=None, max_batch_rows=8, max_wait_ms=8.0,
            decoded_queue_capacity=capacity,
            simulated_forward_ms=1e-6, simulated_forward_fixed_ms=20.0)
        server = Dhr1TcpServer(
            "127.0.0.1", 0, runtime.async_handle_request,
            max_connections=48, timing_sample_every=8)
        await server.start()
        started = time.monotonic()
        try:
            port = int(server.bound_port)

            async def client(index: int) -> None:
                async with AsyncDhr1TcpClient("127.0.0.1", port) as client:
                    snapshot_id = 100 * (index + 1)
                    control_token = 0x4000 + index
                    for step in range(12):
                        reply = await client.exchange(
                            frame, snapshot_id, control_token)
                        ack = CommitAckPayload(
                            receipt_id=reply.receipt_id,
                            commit_status=DirectReceiptStatus.Delivered,
                            terminal=False, outcome_class=0, ascension=10,
                            combat=True, reward=0.0, hp_target=1.0,
                            episode_id=index + 1, step_index=step)
                        await client.send_commit_ack(
                            ack, next_snapshot_id=snapshot_id + 1,
                            control_token=control_token)
                        snapshot_id += 1

            await asyncio.gather(*(client(i) for i in range(32)))
            elapsed = time.monotonic() - started
            await asyncio.sleep(0.05)
            timing = server.timing_snapshot()
            stats = runtime.stats()
        finally:
            await server.close()
            runtime.close()
        stages = timing["stages"]
        return {
            "rows_per_s": stats["rows_forwarded"] / elapsed,
            "batch": stats["avg_batch_size"],
            "max_depth": stats["decoded_queue_max_depth"],
            "decode_to_reply": (stages["decode_to_reply"]["sum_ms"]
                                / stages["decode_to_reply"]["count"]),
            "frame_to_write": (stages["frame_to_write"]["sum_ms"]
                               / stages["frame_to_write"]["count"]),
        }

    deep = asyncio.run(scenario(4))
    shallow = asyncio.run(scenario(1))
    assert deep["max_depth"] >= 2
    assert shallow["max_depth"] <= 1
    assert shallow["decode_to_reply"] < 0.9 * deep["decode_to_reply"]
    assert abs(shallow["frame_to_write"] - deep["frame_to_write"]) \
        <= 0.20 * deep["frame_to_write"]
    assert shallow["rows_per_s"] >= 0.80 * deep["rows_per_s"]
    assert abs(shallow["batch"] - deep["batch"]) <= 0.15 * deep["batch"]


def test_decoded_queue_capacity_is_bounded_and_validated(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, decoded_queue_capacity=2)
    try:
        assert runtime._decoded_queue.maxsize == 2
        stats = runtime.stats()
        assert stats["decoded_queue_capacity"] == 2
        assert stats["decoded_queue_depth"] == 0
        assert stats["finalize_queue_depth"] == 0
    finally:
        runtime.close()
    with pytest.raises(ValueError, match="decoded_queue_capacity"):
        _runtime(tmp_path, decoded_queue_capacity=0)


def test_gpu_event_fields_are_absent_and_not_fabricated_on_cpu() -> None:
    connection, _transport, server = _connection(_Handler())
    connection.data_received(encode_request(b"frame", 7, 9))
    timing = server.timing_snapshot()
    for stage in ("gpu_h2d", "gpu_exec", "gpu_d2h", "gpu_fetch"):
        assert timing["stages"][stage]["count"] == 0
        assert timing["counters"].get(f"missing_{stage}", 0) == 0


def test_latency_histogram_edges_and_open_overflow_bin() -> None:
    assert latency_bin_index(0) == 0
    assert latency_bin_upper_ns(0) == 2_000
    assert latency_bin_index(10_000_000) == 5_000
    assert latency_bin_upper_ns(5_000) == 10_050_000
    assert latency_bin_index(2_000_000_000) == TOTAL_BINS - 1
    assert latency_bin_upper_ns(TOTAL_BINS - 1) is None
    histogram = LatencyHistogram()
    for value in (1_000, 2_500, 50_000_000, 3_000_000_000):
        histogram.add(value)
    snapshot = histogram.snapshot()
    assert snapshot["count"] == 4
    assert snapshot["max_ms"] == 3000.0
    assert snapshot["p50_upper_ms"] == 0.004
    assert snapshot["p99_overflow"] is True


def test_gil_probe_reports_a_wake_lateness_distribution() -> None:
    probe = GilProbe(200)
    probe.start()
    try:
        time.sleep(0.05)
    finally:
        probe.stop()
    snapshot = probe.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["ticks"] > 0
    assert snapshot["wake_lateness"]["count"] > 0
    assert snapshot["wake_lateness"]["p99_upper_ms"] >= 0
    assert probe.compact()["ticks"] == snapshot["ticks"]


def test_timing_refuses_the_unix_stream_transport() -> None:
    from stpd.p1.inference_service import rl6_dhr1_parser, serve_rl6_dhr1

    arguments = rl6_dhr1_parser().parse_args([
        "--socket", "/tmp/dhr1-timing-refused.sock",
        "--shard-dir", "/tmp/dhr1-timing-refused",
        "--device", "cpu",
        "--dhr1-timing-every", "1",
    ])
    with pytest.raises(SystemExit, match="TCP protocol"):
        serve_rl6_dhr1(arguments)


def test_gil_probe_rejects_bad_rate() -> None:
    with pytest.raises(ValueError, match="gil_probe_hz"):
        GilProbe(0)
    with pytest.raises(ValueError, match="gil_probe_hz"):
        GilProbe(1001)


def _runtime(tmp_path: Path, **overrides: Any) -> Rl6InferenceRuntime:
    kwargs: dict[str, Any] = dict(
        model="MFast-192", device="cpu", vocabulary_path=VOCAB_FILE,
        shard_dir=tmp_path / "shards", max_batch_rows=4, max_wait_ms=1.0,
        require_commit_ack=True, use_cuda_graph=False,
        compile_inference=False, episode_chunk_steps=8, page_prefix="timing")
    kwargs.update(overrides)
    return Rl6InferenceRuntime(**kwargs)


def test_real_tcp_closed_loop_fixed_payload() -> None:
    frame = _frame()
    assert len(frame) == 4898

    async def scenario(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        runtime = _runtime(tmp_path)
        server = Dhr1TcpServer(
            "127.0.0.1", 0, runtime.async_handle_request,
            max_connections=8, timing_sample_every=1)
        await server.start()
        try:
            assert server.bound_port is not None
            port = int(server.bound_port)

            async def client(index: int) -> None:
                control_token = 0x2000 + index
                snapshot_id = 100 * (index + 1)
                async with AsyncDhr1TcpClient("127.0.0.1", port) as client:
                    for step in range(3):
                        receipt = await client.exchange(
                            frame, snapshot_id, control_token)
                        assert receipt.status is DirectReceiptStatus.Delivered
                        ack = CommitAckPayload(
                            receipt_id=receipt.receipt_id,
                            commit_status=DirectReceiptStatus.Delivered,
                            terminal=False, outcome_class=0, ascension=10,
                            combat=True, reward=0.0, hp_target=1.0,
                            episode_id=index + 1, step_index=step)
                        ack_receipt = await client.send_commit_ack(
                            ack, next_snapshot_id=snapshot_id + 1,
                            control_token=control_token)
                        assert ack_receipt.status is DirectReceiptStatus.Delivered
                        snapshot_id += 1

            await asyncio.gather(client(0), client(1))
            timing = server.timing_snapshot()
            runtime_stats = runtime.flush()
            await server.close()
        finally:
            runtime.close()
        return timing, runtime_stats

    import tempfile
    with tempfile.TemporaryDirectory(prefix="rl6-dhr1-timing-") as directory:
        timing, runtime_stats = asyncio.run(scenario(Path(directory)))

    assert timing["enabled"] is True
    assert timing["counters"]["sampled"] == 6
    assert timing["counters"]["completed"] == 6
    assert timing["counters"].get("write_buffer_unknown", 0) == 0
    assert (timing["counters"]["write_kernel_accept_inferred"]
            + timing["counters"]["write_asyncio_buffered"] == 6)
    assert timing["stages"]["first_byte_to_write"]["count"] == 6
    assert timing["timeline"]["decide_reply_to_commit_ack"]["count"] == 6
    assert timing["timeline"]["commit_ack_to_reply"]["count"] == 6
    assert timing["timeline"]["commit_ack_reply_to_next_decide"]["count"] == 4
    assert timing["timeline"]["decide_reply_to_next_decide"]["count"] == 4
    assert timing["by_arm"] == {"control": 6}
    assert timing["policy_versions"] == [0]
    # The new handoff spans must be measured on the production TCP path, and
    # the bounded queues must stay inside their configured capacities.
    assert timing["stages"]["put_to_gpu_take"]["count"] == 6
    assert timing["stages"]["staging"]["count"] == 6
    assert timing["stages"]["forward_exec"]["count"] == 6
    assert timing["stages"]["finalize_put_to_take"]["count"] == 6
    assert timing["stages"]["reply_ready_to_schedule"]["count"] == 6
    assert runtime_stats["decoded_queue_max_depth"] <= 4
    assert runtime_stats["finalize_queue_max_depth"] <= 4
    assert runtime_stats["gpu_event_errors"] == 0
    assert runtime_stats["writer_pages"] >= 1
    assert runtime_stats["writer_write_ms"] > 0
    json.dumps(timing)
    json.dumps(runtime_stats)
