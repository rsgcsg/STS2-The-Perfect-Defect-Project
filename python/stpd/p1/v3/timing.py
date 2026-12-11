"""Opt-in closed-loop timing for the DHR1 TCP transport.

The normal production path takes no clock reading and allocates no sample
object: ``sample_every=0`` is the default.  With a positive stride one
:class:`Dhr1TimingSample` is created per sampled Decide and the runtime fills
its stage stamps while the frame moves through the inference service.  The
event-loop thread records the finished sample after ``transport.write``
returns, so the only shared work is one pass over fixed-size histograms.

Stage names are transport observations, not model-time estimates:

``arrival_to_frame``
    first byte of the ``data_received`` chunk that starts the request -> the
    complete 32-byte header plus frame is available.
``frame_to_enqueue``
    complete frame -> ``queue.put`` returned in the runtime.
``enqueue_to_decode``
    queue -> decoder batch start; this includes the deliberate batching wait.
``decode`` / ``forward`` / ``finalize``
    the three pipeline stages.  ``decode`` is the C99/bridge batch build;
    ``forward`` starts after the model lock is acquired and includes staging,
    graph replay and the one packed D2H fetch; ``finalize`` is the finalize
    thread from entry to the per-batch reply-ready stamp.  All three are
    batch-wide and are not additive with the per-row queue/delivery spans.
``decode_to_put`` / ``put_to_gpu_take`` / ``gpu_take_to_lock``
    split the decoder-to-forward handoff.  ``decode_to_put`` ends when the
    bounded queue accepts the item (stamped inside ``put``, so it includes any
    producer blocking), ``put_to_gpu_take`` is the time the decoded batch
    actually waited in the queue before the forward thread received it, and
    ``gpu_take_to_lock`` ends when the model lock is acquired.  ``put``
    returning is not queueing: a batch can sit in the queue long after a
    non-blocking ``put``.
``staging`` / ``forward_exec``
    split the lock-held forward span.  ``staging`` is the pinned host copy and
    H2D enqueue; ``forward_exec`` is the device graph/eager call plus the one
    packed D2H fetch and its synchronisation.  ``forward`` remains their
    enclosing span plus receipt/greedy/stat work.
``gpu_h2d`` / ``gpu_exec`` / ``gpu_d2h`` / ``gpu_fetch``
    CUDA-event stream time for the three phases and the wall time of the fetch
    call.  Wall ``staging`` does not prove the H2D completed; ``forward_exec``
    can absorb H2D completion because the graph waits on the same stream.
    These four fields are populated only on a CUDA device with timing enabled;
    CPU/offline samples leave them zero and the missing counters show that the
    GPU transfer was **unmeasured**, not zero.
``finalize_put_wait`` / ``finalize_put_to_take``
    the forward-to-finalize handoff.  The first is the producer's blocked
    ``put`` time; the second is the batch's actual residence in the bounded
    finalize queue before the finalize thread took it.
``decode_to_reply``
    decoder end -> every row of the batch has a receipt and a delivery tuple.
``reply_ready_to_schedule`` / ``schedule_to_loop``
    reply ready -> the cross-thread delivery call (includes the delivery tuple
    build) -> the event-loop callback starts.
``reply_to_loop``
    reply ready (finalize thread) -> the ``call_soon_threadsafe`` delivery
    callback runs on the event-loop thread.
``loop_to_write``
    delivery callback -> ``transport.write`` returned, including earlier
    writes from the same batch.
``write``
    duration of the ``transport.write`` call itself.
``reply_to_write`` / ``frame_to_write`` / ``first_byte_to_write``
    the corresponding totals.

A zero asyncio write-buffer size after ``write`` means the socket ``send``
accepted every response byte (an inference from the transport API, not a TCP
acknowledgement).  A non-zero size means asyncio still owns the bytes.  Neither
proves the game read the reply; the same-connection timeline records the next
CommitAck/Decide, which is the peer's protocol-level progress evidence.

The timeline deliberately keeps the three same-connection edges separate:
last Decide reply -> CommitAck arrival, CommitAck arrival -> CommitAck reply,
and CommitAck reply -> next Decide.  Missing predecessors are counted as
unknown/missing, never imputed into a latency sample.
"""
from __future__ import annotations

import math
import threading
import time
from array import array
from collections import Counter
from typing import Any

# 2 us bins to 10 ms, 50 us bins to 100 ms, 1 ms bins to 2 s, one overflow bin.
_FINE_WIDTH_NS = 2_000
_FINE_LIMIT_NS = 10_000_000
_COARSE_WIDTH_NS = 50_000
_COARSE_LIMIT_NS = 100_000_000
_MS_WIDTH_NS = 1_000_000
_MS_LIMIT_NS = 2_000_000_000
_FINE_BINS = _FINE_LIMIT_NS // _FINE_WIDTH_NS
_COARSE_BINS = (_COARSE_LIMIT_NS - _FINE_LIMIT_NS) // _COARSE_WIDTH_NS
_MS_BINS = (_MS_LIMIT_NS - _COARSE_LIMIT_NS) // _MS_WIDTH_NS
TOTAL_BINS = _FINE_BINS + _COARSE_BINS + _MS_BINS + 1

DHR1_STAGES = (
    "arrival_to_frame",
    "frame_to_enqueue",
    "enqueue_to_decode",
    "decode",
    "decode_to_put",
    "put_to_gpu_take",
    "gpu_take_to_lock",
    "lock_wait",
    "staging",
    "forward_exec",
    "gpu_h2d",
    "gpu_exec",
    "gpu_d2h",
    "gpu_fetch",
    "forward",
    "finalize_put_wait",
    "finalize_put_to_take",
    "finalize",
    "decode_to_reply",
    "reply_ready_to_schedule",
    "schedule_to_loop",
    "reply_to_loop",
    "loop_to_write",
    "write",
    "reply_to_write",
    "frame_to_write",
    "first_byte_to_write",
)

# Always present in an enabled snapshot so an operator can tell "zero" from
# "field not collected".  Dynamic missing_*/dropped_* keys are added on demand.
DHR1_ZERO_COUNTERS = (
    "sampled", "completed", "delivered_replies", "dropped", "error_replies",
    "first_decide", "episode_boundary", "commit_without_matching_reply",
    "decide_without_previous_reply", "decide_without_commit_ack",
    "decide_without_commit_ack_reply", "commit_reply_without_ack",
    "write_buffer_unknown", "write_kernel_accept_inferred",
    "write_asyncio_buffered",
)

DHR1_TIMELINE = (
    "decide_reply_to_commit_ack",
    "commit_ack_to_reply",
    "commit_ack_reply_to_next_decide",
    "commit_ack_to_next_decide",
    "decide_reply_to_next_decide",
)


def latency_bin_index(ns: int) -> int:
    """The histogram bin of a non-negative latency in nanoseconds."""
    if ns < _FINE_LIMIT_NS:
        return ns // _FINE_WIDTH_NS
    if ns < _COARSE_LIMIT_NS:
        return _FINE_BINS + (ns - _FINE_LIMIT_NS) // _COARSE_WIDTH_NS
    if ns < _MS_LIMIT_NS:
        return (_FINE_BINS + _COARSE_BINS
                + (ns - _COARSE_LIMIT_NS) // _MS_WIDTH_NS)
    return TOTAL_BINS - 1


def latency_bin_upper_ns(index: int) -> int | None:
    """The inclusive upper edge of a bin, or ``None`` for the overflow bin."""
    if index < _FINE_BINS:
        return (index + 1) * _FINE_WIDTH_NS
    if index < _FINE_BINS + _COARSE_BINS:
        return (_FINE_LIMIT_NS
                + (index - _FINE_BINS + 1) * _COARSE_WIDTH_NS)
    if index < TOTAL_BINS - 1:
        return (_COARSE_LIMIT_NS
                + (index - _FINE_BINS - _COARSE_BINS + 1) * _MS_WIDTH_NS)
    return None


class LatencyHistogram:
    """Fixed-bin latency histogram with exact count/sum/max.

    Updates are single-threaded by construction (the DHR1 event loop for
    transport stages); ``snapshot`` is a best-effort read for reports.  It
    never allocates per sample beyond the fixed ``array``.
    """

    __slots__ = ("_bins", "count", "sum_ns", "max_ns")

    def __init__(self) -> None:
        self._bins = array("Q", bytes(8 * TOTAL_BINS))
        self.count = 0
        self.sum_ns = 0
        self.max_ns = 0

    def add(self, ns: int) -> None:
        if ns < 0:
            ns = 0
        self._bins[latency_bin_index(ns)] += 1
        self.count += 1
        self.sum_ns += ns
        if ns > self.max_ns:
            self.max_ns = ns

    def reset(self) -> None:
        self._bins = array("Q", bytes(8 * TOTAL_BINS))
        self.count = 0
        self.sum_ns = 0
        self.max_ns = 0

    def percentile_ns(self, fraction: float) -> tuple[int, bool]:
        """Return ``(upper_edge_ns, overflow)`` for one quantile."""
        total = self.count
        if total <= 0:
            return 0, False
        target = max(1, math.ceil(total * fraction))
        seen = 0
        for index, value in enumerate(self._bins):
            seen += value
            if seen >= target:
                upper = latency_bin_upper_ns(index)
                if upper is None:
                    return self.max_ns, True
                return upper, False
        return self.max_ns, False

    def snapshot(self) -> dict[str, Any]:
        count = self.count
        result: dict[str, Any] = {
            "count": count,
            "sum_ms": self.sum_ns / 1_000_000.0,
            "max_ms": self.max_ns / 1_000_000.0,
        }
        for name, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
            edge_ns, overflow = self.percentile_ns(fraction)
            result[f"{name}_upper_ms"] = edge_ns / 1_000_000.0
            if overflow:
                result[f"{name}_overflow"] = True
        return result


class Dhr1TimingSample:
    """Stage stamps of one sampled Decide, filled across service threads.

    The object is created on the event-loop thread, filled by the decoder,
    forward and finalize threads, and read back on the event-loop thread after
    the cross-thread delivery callback.  CPython's GIL supplies the object
    visibility; the object is never shared after ``record_reply``.
    """

    __slots__ = (
        "connection_id",
        "sample_seq",
        "first_byte_ns",
        "frame_ns",
        "enqueue_ns",
        "decode_start_ns",
        "decode_end_ns",
        "decoded_put_ns",
        "gpu_take_ns",
        "lock_start_ns",
        "forward_start_ns",
        "staging_end_ns",
        "forward_exec_start_ns",
        "forward_exec_end_ns",
        "gpu_h2d_ns",
        "gpu_exec_ns",
        "gpu_d2h_ns",
        "gpu_fetch_ns",
        "forward_end_ns",
        "finalize_put_start_ns",
        "finalize_put_ns",
        "finalize_take_ns",
        "finalize_start_ns",
        "reply_ready_ns",
        "schedule_ns",
        "loop_ns",
        "write_enter_ns",
        "write_return_ns",
        "write_buffer_bytes",
        "arm",
        "policy_version",
    )

    def __init__(self, connection_id: int, sample_seq: int,
                 first_byte_ns: int, frame_ns: int) -> None:
        self.connection_id = connection_id
        self.sample_seq = sample_seq
        self.first_byte_ns = first_byte_ns
        self.frame_ns = frame_ns
        self.enqueue_ns = 0
        self.decode_start_ns = 0
        self.decode_end_ns = 0
        self.decoded_put_ns = 0
        self.gpu_take_ns = 0
        self.lock_start_ns = 0
        self.forward_start_ns = 0
        self.staging_end_ns = 0
        self.forward_exec_start_ns = 0
        self.forward_exec_end_ns = 0
        self.gpu_h2d_ns = 0
        self.gpu_exec_ns = 0
        self.gpu_d2h_ns = 0
        self.gpu_fetch_ns = 0
        self.forward_end_ns = 0
        self.finalize_put_start_ns = 0
        self.finalize_put_ns = 0
        self.finalize_take_ns = 0
        self.finalize_start_ns = 0
        self.reply_ready_ns = 0
        self.schedule_ns = 0
        self.loop_ns = 0
        self.write_enter_ns = 0
        self.write_return_ns = 0
        self.write_buffer_bytes = -1
        self.arm = ""
        self.policy_version = -1


class Dhr1TimingRecorder:
    """Per-server timing state.

    ``sample_every=0`` disables everything.  ``sample_every=1`` samples every
    Decide; ``N>1`` samples every N-th Decide (starting with the first).  The
    timeline is recorded for every Decide/CommitAck pair when timing is on,
    because those edges are low-frequency and are the peer-progress evidence.
    """

    def __init__(self, sample_every: int = 0) -> None:
        if type(sample_every) is not int or sample_every < 0:
            raise ValueError("dhr1_timing_sample_every_must_be_non_negative")
        self.sample_every = sample_every
        self._sequence = 0
        self._stages = {name: LatencyHistogram() for name in DHR1_STAGES} if self.enabled else {}
        self._timeline = ({name: LatencyHistogram() for name in DHR1_TIMELINE}
                          if self.enabled else {})
        self._counters: Counter[str] = Counter()
        self._by_arm: Counter[str] = Counter()
        self._versions: set[int] = set()
        self._write_buffer_bytes_sum = 0
        self._write_buffer_bytes_max = 0

    @property
    def enabled(self) -> bool:
        return self.sample_every > 0

    def begin_decide(self, connection_id: int, first_byte_ns: int,
                     frame_ns: int) -> Dhr1TimingSample | None:
        """Return a new sample for this Decide, or ``None`` when not sampled."""
        if not self.enabled:
            return None
        sequence = self._sequence
        self._sequence += 1
        if self.sample_every > 1 and sequence % self.sample_every:
            return None
        self._counters["sampled"] += 1
        return Dhr1TimingSample(connection_id, sequence, first_byte_ns,
                                frame_ns)

    def observe_decide(self, connection: Any, frame_ns: int,
                       control_token: int) -> None:
        """Record the same-connection edges ending at this Decide frame."""
        if not self.enabled:
            return
        previous_token = connection._dhr1_timing_control_token
        connection._dhr1_timing_control_token = control_token
        if previous_token is None:
            self._counters["first_decide"] += 1
            return
        if previous_token != control_token or connection._dhr1_timing_terminal:
            self._counters["episode_boundary"] += 1
            return
        last_reply = connection._dhr1_timing_last_decide_write_ns
        if last_reply > 0:
            self._add_timeline("decide_reply_to_next_decide", last_reply, frame_ns)
        else:
            self._counters["decide_without_previous_reply"] += 1
        last_ack = connection._dhr1_timing_last_commit_ack_ns
        if last_ack > 0:
            self._add_timeline("commit_ack_to_next_decide", last_ack, frame_ns)
        else:
            self._counters["decide_without_commit_ack"] += 1
        last_ack_reply = connection._dhr1_timing_last_commit_ack_reply_ns
        if last_ack_reply > 0:
            self._add_timeline("commit_ack_reply_to_next_decide",
                           last_ack_reply, frame_ns)
        else:
            self._counters["decide_without_commit_ack_reply"] += 1

    def observe_commit(self, connection: Any, receipt_id: int,
                       frame_ns: int, *, terminal: bool) -> None:
        """Record the Decide-reply -> CommitAck edge for one connection."""
        if not self.enabled:
            return
        last_reply = connection._dhr1_timing_last_decide_write_ns
        last_receipt = connection._dhr1_timing_last_decide_receipt
        if last_reply > 0 and last_receipt == receipt_id:
            self._add_timeline("decide_reply_to_commit_ack", last_reply, frame_ns)
        else:
            self._counters["commit_without_matching_reply"] += 1
            return
        connection._dhr1_timing_last_commit_ack_reply_ns = 0
        connection._dhr1_timing_last_commit_ack_ns = frame_ns
        connection._dhr1_timing_last_commit_ack_receipt = receipt_id
        connection._dhr1_timing_terminal = terminal

    def note_decide_reply(self, connection: Any, receipt_id: int,
                          write_ns: int) -> None:
        if not self.enabled:
            return
        connection._dhr1_timing_last_decide_write_ns = write_ns
        connection._dhr1_timing_last_decide_receipt = receipt_id

    def note_commit_reply(self, connection: Any, receipt_id: int,
                          write_ns: int) -> None:
        if not self.enabled:
            return
        ack_ns = connection._dhr1_timing_last_commit_ack_ns
        ack_receipt = connection._dhr1_timing_last_commit_ack_receipt
        if ack_ns > 0 and ack_receipt == receipt_id:
            self._add_timeline("commit_ack_to_reply", ack_ns, write_ns)
            connection._dhr1_timing_last_commit_ack_reply_ns = write_ns
        else:
            self._counters["commit_reply_without_ack"] += 1

    def record_reply(self, sample: Dhr1TimingSample | None, *,
                     receipt_id: int, write_ns: int, buffer_bytes: int,
                     delivered: bool) -> None:
        """Finish one sampled Decide reply.

        Only a delivered reply enters the stage histograms; errors and
        dropped connections are counted separately so they never silently
        change the latency denominator.
        """
        if sample is None:
            return
        self._counters["completed"] += 1
        if not delivered:
            self._counters["error_replies"] += 1
            return
        self._counters["delivered_replies"] += 1
        self._add_span("arrival_to_frame", sample.first_byte_ns,
                       sample.frame_ns)
        self._add_span("frame_to_enqueue", sample.frame_ns, sample.enqueue_ns)
        self._add_span("enqueue_to_decode", sample.enqueue_ns,
                       sample.decode_start_ns)
        self._add_span("decode", sample.decode_start_ns, sample.decode_end_ns)
        self._add_span("decode_to_put", sample.decode_end_ns,
                       sample.decoded_put_ns)
        self._add_span("put_to_gpu_take", sample.decoded_put_ns,
                       sample.gpu_take_ns)
        self._add_span("gpu_take_to_lock", sample.gpu_take_ns,
                       sample.forward_start_ns)
        self._add_span("lock_wait", sample.lock_start_ns,
                       sample.forward_start_ns)
        self._add_span("staging", sample.forward_start_ns,
                       sample.staging_end_ns)
        self._add_span("forward_exec", sample.forward_exec_start_ns,
                       sample.forward_exec_end_ns)
        if (sample.gpu_h2d_ns or sample.gpu_exec_ns
                or sample.gpu_d2h_ns or sample.gpu_fetch_ns):
            self._add_duration("gpu_h2d", sample.gpu_h2d_ns)
            self._add_duration("gpu_exec", sample.gpu_exec_ns)
            self._add_duration("gpu_d2h", sample.gpu_d2h_ns)
            self._add_duration("gpu_fetch", sample.gpu_fetch_ns)
        self._add_span("forward", sample.forward_start_ns,
                       sample.forward_end_ns)
        self._add_span("finalize_put_wait", sample.finalize_put_start_ns,
                       sample.finalize_put_ns)
        self._add_span("finalize_put_to_take", sample.finalize_put_ns,
                       sample.finalize_take_ns)
        self._add_span("finalize", sample.finalize_start_ns,
                       sample.reply_ready_ns)
        self._add_span("decode_to_reply", sample.decode_end_ns,
                       sample.reply_ready_ns)
        self._add_span("reply_ready_to_schedule", sample.reply_ready_ns,
                       sample.schedule_ns)
        self._add_span("schedule_to_loop", sample.schedule_ns, sample.loop_ns)
        self._add_span("reply_to_loop", sample.reply_ready_ns, sample.loop_ns)
        self._add_span("loop_to_write", sample.loop_ns,
                       sample.write_return_ns)
        self._add_span("write", sample.write_enter_ns,
                       sample.write_return_ns)
        self._add_span("reply_to_write", sample.reply_ready_ns,
                       sample.write_return_ns)
        self._add_span("frame_to_write", sample.frame_ns,
                       sample.write_return_ns)
        self._add_span("first_byte_to_write", sample.first_byte_ns,
                       sample.write_return_ns)
        if sample.arm:
            self._by_arm[sample.arm] += 1
        if sample.policy_version >= 0:
            self._versions.add(int(sample.policy_version))
        if buffer_bytes < 0:
            self._counters["write_buffer_unknown"] += 1
        elif buffer_bytes == 0:
            self._counters["write_kernel_accept_inferred"] += 1
        else:
            self._counters["write_asyncio_buffered"] += 1
            self._write_buffer_bytes_sum += buffer_bytes
            if buffer_bytes > self._write_buffer_bytes_max:
                self._write_buffer_bytes_max = buffer_bytes
        # ``receipt_id``/``write_ns`` stay in the signature for symmetry with
        # the reply path; the sample already carries the write stamp.

    def drop(self, sample: Dhr1TimingSample | None, reason: str) -> None:
        if sample is None:
            return
        self._counters["dropped"] += 1
        self._counters[f"dropped_{reason}"] += 1

    def _add_duration(self, name: str, duration_ns: int) -> None:
        if duration_ns <= 0:
            self._counters[f"missing_{name}"] += 1
            return
        self._stages[name].add(duration_ns)

    def _add_span(self, name: str, start_ns: int, end_ns: int) -> None:
        if start_ns <= 0 or end_ns <= 0 or end_ns < start_ns:
            self._counters[f"missing_{name}"] += 1
            return
        self._stages[name].add(end_ns - start_ns)

    def _add_timeline(self, name: str, start_ns: int, end_ns: int) -> None:
        if start_ns <= 0 or end_ns <= 0 or end_ns < start_ns:
            self._counters[f"missing_{name}"] += 1
            return
        self._timeline[name].add(end_ns - start_ns)

    def reset(self) -> None:
        """Drop warmup measurements and start a fresh sampling window."""
        for histogram in self._stages.values():
            histogram.reset()
        for histogram in self._timeline.values():
            histogram.reset()
        self._counters.clear()
        self._by_arm.clear()
        self._versions.clear()
        self._write_buffer_bytes_sum = 0
        self._write_buffer_bytes_max = 0
        self._sequence = 0

    def _counter_snapshot(self) -> dict[str, int]:
        counters = {name: int(self._counters.get(name, 0))
                    for name in DHR1_ZERO_COUNTERS}
        counters.update(self._counters)
        return counters

    def snapshot(self) -> dict[str, Any]:
        """The final, compact report of all timing state."""
        return {
            "enabled": self.enabled,
            "sample_every": self.sample_every,
            "decides_seen": self._sequence,
            "counters": self._counter_snapshot() if self.enabled else {},
            "by_arm": dict(self._by_arm),
            "policy_versions": sorted(self._versions),
            "stages": {name: histogram.snapshot()
                       for name, histogram in self._stages.items()},
            "timeline": {name: histogram.snapshot()
                         for name, histogram in self._timeline.items()},
            "write_buffer": {
                "asyncio_buffered_replies": self._counters.get(
                    "write_asyncio_buffered", 0),
                "unknown_replies": self._counters.get(
                    "write_buffer_unknown", 0),
                "kernel_accept_inferred_replies": self._counters.get(
                    "write_kernel_accept_inferred", 0),
                "buffered_bytes_sum": self._write_buffer_bytes_sum,
                "buffered_bytes_max": self._write_buffer_bytes_max,
            },
        }

    def compact(self) -> dict[str, Any]:
        """Cumulative counters for the existing two-second sample series."""
        return {
            "enabled": self.enabled,
            "sample_every": self.sample_every,
            "decides_seen": self._sequence,
            "counters": self._counter_snapshot(),
            "by_arm": dict(self._by_arm),
            "stages": {name: [histogram.count, histogram.sum_ns]
                       for name, histogram in self._stages.items()},
            "timeline": {name: [histogram.count, histogram.sum_ns]
                         for name, histogram in self._timeline.items()},
        }


class GilProbe:
    """A low-disturbance scheduled-wake lateness probe.

    At ``hz`` ticks the thread waits on an ``Event`` until a known monotonic
    deadline, then timestamps the moment ``Event.wait`` returns.  In CPython
    that return happens only after the thread has reacquired the GIL, so the
    lateness distribution contains GIL reacquisition plus OS timer and
    scheduler delay.

    This is a proxy, not a direct per-thread GIL wait measurement.  The
    loopback self-check compares the same probe against a pure-Python GIL
    holder, a torch CPU kernel that releases the GIL, and a shorter
    CPython switch interval. Its results depend on the host scheduler.
    """

    def __init__(self, hz: float = 50.0) -> None:
        if isinstance(hz, bool) or not isinstance(hz, (int, float)) \
                or not math.isfinite(float(hz)) or not 0 < float(hz) <= 1000:
            raise ValueError("gil_probe_hz_must_be_in_0_1000")
        self.hz = float(hz)
        self._interval_ns = max(1, int(1_000_000_000 / self.hz))
        self._histogram = LatencyHistogram()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._histogram_lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="rl6-gil-probe")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def reset(self) -> None:
        with self._histogram_lock:
            self._histogram.reset()

    def _loop(self) -> None:
        interval = self._interval_ns
        deadline = time.perf_counter_ns() + interval
        while not self._stop.is_set():
            remaining_ns = deadline - time.perf_counter_ns()
            if remaining_ns > 0:
                self._stop.wait(remaining_ns / 1_000_000_000.0)
            if self._stop.is_set():
                break
            now = time.perf_counter_ns()
            with self._histogram_lock:
                self._histogram.add(max(0, now - deadline))
            deadline += interval
            if now - deadline > interval:
                # Never run a catch-up burst after a long stall.
                deadline = now + interval

    def compact(self) -> dict[str, int]:
        with self._histogram_lock:
            return {"ticks": self._histogram.count, "wake_lateness_sum_ns": self._histogram.sum_ns}

    def snapshot(self) -> dict[str, Any]:
        with self._histogram_lock:
            latency = self._histogram.snapshot()
        return {
            "enabled": True,
            "hz": self.hz,
            "ticks": latency["count"],
            "wake_lateness": latency,
            "implementation": "Event.wait(deadline) -> timestamp after GIL "
                              "reacquisition",
            "interpretation": "proxy: GIL reacquisition plus OS timer and "
                              "scheduler delay; not a direct per-thread GIL "
                              "wait measurement",
        }

    def __enter__(self) -> GilProbe:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
