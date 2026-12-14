"""RL5 S2-1: standalone batched mu scorer, separate from learner and actors.

The learner keeps owning grants, leases, commits and mu publication. Actors keep
their own control/dataplane channel to the learner and only send compiled public
frames here for scores (`segments.scoring_service`, explicit, default off). This
process pulls each published mu itself through the same node-cache transfer and
the same load checks as the actor-local scorer, places it on one device and
reuses CentralInferencePool batching, stream and text cache.

It decides no legality, holds no World, adds no hidden input and never resends
a score. A missing or retired mu is a typed error, never a substitute.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import os
import pickle
import queue
import re
import signal
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing import AuthenticationError
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast

import torch

from spireagent.json_boundary import BoundaryError
from stpd.rl.heads import value_config_vector

from .data import digest, json_bytes
from .local_inference import CentralInferencePool, tcp_nodelay
from .sampling import ARM_TEMPERATURE_FLOOR, ARM_TEMPERATURE_MAX, ARM_UNIFORM_MIX_MAX, is_greedy
from .text_cache import TextVectorCache
from .v3.timing import GilProbe

ROLE = "inference_service"


class MuSource(Protocol):
    """Where published mu snapshots come from; loads stay on CPU."""

    def latest(self) -> dict[str, Any]: ...

    def load(self, identity: dict[str, Any]) -> Any: ...


class NodeMuSource:
    """Learner `get_mu` through NodeMuCache, following learner generations.

    The learner attachment file is reread on a refresh only when its stat
    (inode, mtime, size) changed, so a learner restart (the file atomically
    replaced: new port, pool and generation) is followed without a restart here,
    while a steady run does not reopen it on every poll. s1g: with the attachment
    on NFS, that per-poll open sat > 120 s in the kernel (NFSv4 open state) and
    stalled the follower. `load()` uses the cache of the generation already
    followed and never rereads the file.
    """

    def __init__(self, learner_attachment: Path, root: Path, *, interval: float = 0,
                 keep: int = 18, transfer_timeout: float = 60.0,
                 handshake_timeout: float | None = 30.0) -> None:
        # keep >= the service's resident limit, so any mu it can still hold in
        # memory can also be reloaded from this node after an eviction.
        self.path, self.root, self.interval, self.keep = learner_attachment, root, interval, keep
        self.transfer_timeout = transfer_timeout  # per message of a get_mu transfer
        self.handshake_timeout = handshake_timeout  # TCP connect + authkey handshake
        # Set by FastMuFollower: names the read's sub-steps (read.lock, read.connect, ...).
        self.on_stage: Any = None
        self.cache: Any = None
        self.generation: str | None = None
        self.attachment_stat: tuple[int, int, int] | None = None
        self.attachment_reads = 0

    def _cache(self, *, refresh: bool = True) -> Any:
        from spireagent.rl_socket_transport import NodeMuCache

        if self.cache is not None and not refresh:
            self.cache.on_stage = self.on_stage
            return self.cache
        stat = self.path.stat()
        key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self.cache is not None and key == self.attachment_stat:
            self.cache.on_stage = self.on_stage
            return self.cache
        attachment = json.loads(self.path.read_bytes())
        self.attachment_reads += 1
        self.attachment_stat = key
        generation = attachment["training_generation"]
        if self.cache is None or generation != self.generation:
            self.cache = NodeMuCache(attachment, self.root / attachment["run"] / generation,
                                     interval=self.interval, keep=self.keep,
                                     max_bytes=self.keep * 64 * 1024**2,
                                     transfer_timeout=self.transfer_timeout,
                                     handshake_timeout=self.handshake_timeout)
            self.generation = generation
        self.cache.on_stage = self.on_stage
        return self.cache

    def latest(self) -> dict[str, Any]:
        with self._cache().latest() as identity:
            return dict(identity)

    def load(self, identity: dict[str, Any]) -> Any:
        from .local_mu import load_behavior_mu

        cache = self._cache(refresh=False)
        if not (cache.root / identity["snapshot_sha256"] / "COMPLETE").is_file():
            # get_mu serves only the learner's latest; an older grant that this
            # node never pulled (or already trimmed) is not fetched elsewhere.
            raise BoundaryError("rl_mu", "MU_NOT_ON_SERVICE_NODE")
        return load_behavior_mu(identity, node_cache=cache, exchange=None,
                                cache_root=self.root, text_cache=TextVectorCache())


def _to_device(model: Any, device: torch.device) -> Any:
    if device.type == "cuda":
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            model.to(device)
        stream.synchronize()
    else:
        model.to(device)
    return model.eval().requires_grad_(False)


class InferenceService(CentralInferencePool):
    unkeyed_operations = frozenset({"status", "adopt"})

    def __init__(self, source: MuSource, *, device: str = "cpu", max_batch: int = 64,
                 window_ms: float = 2, address: tuple[str, int] | None = None,
                 segment_steps: int = 64, max_resident: int = 16,
                 idle_seconds: float = 900, rendezvous: Path | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if max_resident < 2:
            raise ValueError("inference_service_requires_two_resident_mu")
        self.source, self.target = source, torch.device(device)
        self.max_resident, self.idle_seconds, self.clock = max_resident, idle_seconds, clock
        self.adopt_lock = threading.RLock()
        self.last_used: dict[str, float] = {}
        self.service_stats: dict[str, Any] = {"adopt": 0, "loads": 0, "load_seconds": 0.,
            "refresh_errors": 0, "last_refresh_error": None, "generation_changes": 0,
            "rebound": 0, "evicted": 0}
        self.rendezvous = rendezvous
        identity = source.latest()
        model = _to_device(source.load(identity), self.target)
        self.generation = identity["training_generation"]
        self.latest_identity = dict(identity)
        super().__init__(model, identity, control=self._control, max_batch=max_batch,
                         window_ms=window_ms, address=address, segment_steps=segment_steps,
                         compiler_identity=identity.get("compiler_identity"))
        self.last_used[identity["snapshot_sha256"]] = clock()
        self._write_rendezvous()

    def attachment(self) -> dict[str, Any]:
        return {**super().attachment(), "role": ROLE, "training_generation": self.generation}

    def _write_rendezvous(self) -> None:
        if self.rendezvous is not None:
            pending = self.rendezvous.with_suffix(".pending")
            pending.write_bytes(json_bytes(self.attachment()))
            pending.replace(self.rendezvous)

    def _actor(self, connection: Connection) -> None:
        tcp_nodelay(connection)
        super()._actor(connection)

    def _touch(self, key: str) -> None:
        self.last_used[key] = self.clock()  # a scored mu is in use, never "idle"

    def _load(self, identity: dict[str, Any]) -> None:
        key = identity["snapshot_sha256"]
        if identity.get("compiler_identity", self.compiler_identity) != self.compiler_identity:
            raise BoundaryError("rl_mu", "MU_COMPILER_IDENTITY_DIFFERS")
        started = time.perf_counter()
        try:
            model = _to_device(self.source.load(identity), self.target)
        except BoundaryError:
            raise
        except Exception as error:
            raise BoundaryError("rl_mu", "MU_LOAD_FAILED") from error
        self.publish(model, identity)
        newest = self.latest_identity["snapshot_sha256"]
        with self.model_lock:
            if newest in self.models:
                self.latest = newest  # an old grant's reload is not "latest"
        self.service_stats["loads"] += 1
        self.service_stats["load_seconds"] += time.perf_counter() - started
        self.last_used[key] = self.clock()

    def _trim(self) -> None:
        # Least recently scored/adopted first. Scores refresh last_used, so a mu
        # still serving segments or tails is not idle; the latest always stays.
        now = self.clock()
        with self.model_lock:
            ordered = sorted(self.last_used, key=self.last_used.__getitem__, reverse=True)
            keep = {k for k in ordered[:self.max_resident]
                    if now - self.last_used[k] <= self.idle_seconds}
            before = len(self.models)
            self.retire(keep)
            self.service_stats["evicted"] += before - len(self.models)
            self.last_used = {k: v for k, v in self.last_used.items() if k in self.models}

    def _rebind(self, identity: dict[str, Any]) -> None:
        # Same immutable weights/heads/numerics (snapshot_sha256), newer grant
        # identity (e.g. first mu after a CP resume). Old-generation tails are
        # refused by status, so no reply can carry the replaced identity.
        with self.model_lock:
            self.snapshots[identity["snapshot_sha256"]] = dict(identity)
        self.service_stats["rebound"] += 1

    def refresh(self) -> bool:
        """Pull the learner's latest mu; returns True when a new one was loaded."""
        with self.adopt_lock:
            identity = self.source.latest()
            key = identity["snapshot_sha256"]
            self.latest_identity = dict(identity)
            if identity["training_generation"] != self.generation:
                # Old-generation tails are refused by status, never rescored
                # here; drop every old-generation resident except this key.
                self.generation = identity["training_generation"]
                self.service_stats["generation_changes"] += 1
                with self.model_lock:
                    stale = [k for k, v in self.snapshots.items()
                             if v["training_generation"] != self.generation and k != key]
                    self.retire(set(self.models) - set(stale))
                    self.last_used = {k: v for k, v in self.last_used.items()
                                      if k in self.models}
                self._write_rendezvous()
            if key in self.models:
                if self.snapshots[key] != identity:
                    self._rebind(identity)
                return False
            self._load(identity)
            self._trim()
            return True

    def _control(self, value: dict[str, Any]) -> dict[str, Any]:
        operation = value["operation"]
        if operation == "status":
            with self.model_lock:
                resident = len(self.models)
            return {"training_generation": self.generation, "role": ROLE,
                    "latest": self.latest, "resident_mu": resident,
                    "device": str(self.device),
                    "stats": {**{k: self.stats[k] for k in ("requests", "batches", "errors")},
                              "score_seconds": self.stats["score_seconds"],
                              "batch_histogram": dict(self.stats.get("batch_histogram", {})),
                              **self.service_stats}}
        if operation != "adopt":
            raise BoundaryError("rl_mu", "INFERENCE_SERVICE_SCORES_ONLY")
        identity = value["identity"]
        key = identity["snapshot_sha256"]
        with self.adopt_lock:
            self.service_stats["adopt"] += 1
            if identity["training_generation"] != self.generation:
                self.refresh()  # one owned pull; never a different generation's mu
                if identity["training_generation"] != self.generation:
                    raise BoundaryError("rl_mu", "INFERENCE_SERVICE_GENERATION_DIFFERS")
            if key not in self.models:
                # The grant is normally the learner's latest: one pull loads it.
                self.refresh()
            if key not in self.models:
                # An older grant must already be in this node's cache; a
                # failed load is reported as is, never replaced by another mu.
                self._load(identity)
                self._trim()
            if self.snapshots[key] != identity:
                if identity != self.latest_identity:
                    raise BoundaryError("rl_mu", "MU_IDENTITY_CHANGED")
                self._rebind(identity)
            self.last_used[key] = self.clock()
        return {"snapshot_sha256": key}

    def close(self) -> dict[str, Any]:
        summary = super().close()
        return {**summary, "role": ROLE, "service": dict(self.service_stats),
                "batch_histogram": dict(self.stats.get("batch_histogram", {}))}


def serve(arguments: argparse.Namespace) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Same numerics choice as the actor-local scorer; part of adapter_identity().
    torch.backends.mha.set_fastpath_enabled(False)
    if "STPD_P1_LOCAL_INFERENCE_AUTH" not in os.environ:
        raise SystemExit("inference_service_requires_inherited_capability")
    source = NodeMuSource(Path(arguments.learner_attachment), Path(arguments.cache),
                          keep=arguments.max_resident + 2)
    service = InferenceService(source, device=arguments.device, max_batch=arguments.max_batch,
        window_ms=arguments.window_ms,
        address=(arguments.host, arguments.port) if arguments.host else None,
        rendezvous=Path(arguments.rendezvous), max_resident=arguments.max_resident)
    stopping = threading.Event()
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: stopping.set())
    try:
        while not stopping.wait(arguments.refresh_seconds):
            try:
                service.refresh()
            except Exception as error:
                # A failed pull leaves resident mu untouched; adopt reports its
                # own typed error. Counted, not retried beyond the next tick.
                service.service_stats["refresh_errors"] += 1
                service.service_stats["last_refresh_error"] = {
                    "type": type(error).__name__, "code": getattr(error, "code", None),
                    "at": time.time()}
                print(json.dumps({"inference_service_refresh_error":
                                  service.service_stats["last_refresh_error"]}),
                      file=sys.stderr, flush=True)
    finally:
        report = service.close()
    return copy.deepcopy(report)



def rl6_dhr1_parser() -> argparse.ArgumentParser:
    """CLI for the opt-in RL6 ``DHR1`` binary inference server (GPU 0 by default)."""
    parser = argparse.ArgumentParser(
        prog="inference_service rl6-dhr1",
        description="RL6 DHR1 binary inference server: P1v3 frames in, actions out.")
    endpoint = parser.add_mutually_exclusive_group(required=False)
    endpoint.add_argument("--socket", default=None,
                          help="DHR1 endpoint: a Unix socket path or tcp://host:port")
    endpoint.add_argument("--listen", default=None,
                          help="bind endpoint (alias of --socket), e.g. "
                               "tcp://0.0.0.0:7000")
    parser.add_argument("--ready-file", default=None,
                        help="optional JSON readiness file written once the endpoint is bound")
    parser.add_argument("--shard-dir", default=None,
                        help="directory for immutable *.p1v3page + *.rollout.json "
                             "shards (required unless --eval-only)")
    parser.add_argument("--model", choices=("MFast-256", "MFast-192"),
                        default="MFast-256")
    parser.add_argument("--vocabulary", default=None,
                        help="frozen P1v3 vocabulary JSON (defaults to the C# fixture)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights", default=None,
                        help="optional torch state_dict checkpoint for the chosen model")
    parser.add_argument("--policy-version", type=int, default=0,
                        help="serving version; 0 marks unshared initial weights so "
                             "the learner's first published v1 is applied")
    parser.add_argument("--max-batch-rows", type=int, default=256)
    parser.add_argument("--max-wait-ms", type=float, default=2.0)
    parser.add_argument(
        "--batch-aggregation", choices=("inline", "overlap", "backlog"),
        default="inline",
        help="inline=R11 proven collect+decode; overlap=R12 split collector; "
             "backlog=bounded GPU-ready/target-row aggregation")
    parser.add_argument("--aggregation-target-rows", type=int, default=128)
    parser.add_argument("--aggregation-max-wait-ms", type=float, default=24.0)
    parser.add_argument("--episode-chunk-steps", type=int, default=64,
                        help="rows per non-terminal episode page flush (default 64)")
    parser.add_argument("--queue-rows", type=int, default=None)
    parser.add_argument("--cuda-event-every", type=int, default=0,
                        help="sample CUDA events every N timed batches (0=off)")
    parser.add_argument(
        "--decoded-queue-capacity", type=int, default=4,
        help="decoded-batch slots between the decoder and forward thread "
             "(default 4; lowering it moves wait into the producer's put)")
    parser.add_argument("--max-frame-bytes", type=int, default=1 << 20)
    parser.add_argument("--max-connections", type=int, default=256)
    parser.add_argument("--greedy", action="store_true",
                        help="argmax instead of the seeded categorical draw")
    parser.add_argument("--greedy-worker-fraction", type=float, default=0.0,
                        help="deterministic Bresenham fraction of DHR1 connections "
                             "that use argmax (default 0 = all control)")
    parser.add_argument("--episode-log", default=None,
                        help="append terminal-episode JSONL here (background writer)")
    parser.add_argument("--page-prefix", default="rl6",
                        help="shard page and trajectory namespace (default rl6; "
                             "W>1 workers use inf0/inf1)")
    parser.add_argument("--sampling-seed", type=int, default=None,
                        help="sampling-only RNG namespace; --seed still builds "
                             "the identical initial model weights")
    parser.add_argument("--eval-only", action="store_true",
                        help="serve greedy weights only: no training shard writes")
    parser.add_argument("--checkpoint", default=None,
                        help="complete RL6 checkpoint to evaluate (no optimizer resume)")
    parser.add_argument("--use-ema", action="store_true",
                        help="evaluate checkpoint EMA weights instead of model weights")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--compile-inference", action="store_true",
                        help="torch.compile the eval forward (Triton operator fusion) "
                             "while CudaGraphBucketRunner keeps the explicit CUDA graphs")
    parser.add_argument("--compile-mode", default="default",
                        choices=("default", "max-autotune-no-cudagraphs"),
                        help="torch.compile mode for the inference forward; "
                             "reduce-overhead is refused because the runner owns "
                             "the explicit CUDA graphs")
    parser.add_argument("--share-graph-pool", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="capture every CUDA graph of one runner in one shared "
                             "graph pool (default: on; --no-share-graph-pool keeps "
                             "one private pool per graph)")
    parser.add_argument("--narrow-split-staging",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="stage only the 31 entity / 16 action columns of the "
                             "short SceneSplit rows (default: on with --split-scenes)")
    parser.add_argument("--c99-split-decode",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="decode short/long SceneSplit halves directly in C99 pass 2 "
                             "(default: on; --no-c99-split-decode uses fill_selected)")
    parser.add_argument("--split-short-entities", type=int, default=31,
                        choices=(31, 48),
                        help="entity cap for the short SceneSplit half (31 or 48; default: 31)")
    parser.add_argument("--graph-preset", default="auto",
                        choices=("auto", "production", "r18plus_compact", "r19_compact"),
                        help="compact graph key preset (auto: r19_compact with "
                             "--split-scenes --reuse-graph-shapes, r18plus_compact with "
                             "--split-scenes, production otherwise)")
    parser.add_argument("--compact-graphs", action="store_true",
                        help="pre-capture the RL6 hot graph family and route other shapes eagerly")
    parser.add_argument("--compact-graph-extra-keys", type=json.loads, default=None,
                        help="JSON array of additional static [scene, action, rows] keys")
    parser.add_argument("--async-staging", action="store_true",
                        help="stage the next decoded batch on a separate CUDA copy stream")
    parser.add_argument("--shape-counters", action="store_true",
                        help="record requested keys in compact graph service statistics")
    parser.add_argument("--split-scenes", action="store_true",
                        help="run short and long scenes on distinct compact graphs")
    parser.add_argument("--async-fetch", action="store_true",
                        help="wait for the packed D2H in the finalize worker")
    parser.add_argument("--vectorized-copies", action="store_true",
                        help="group RL6 staging and graph input copies by dtype")
    parser.add_argument("--reuse-graph-shapes", action="store_true",
                        help="allow masked reuse of a nearby pre-captured compact shape")
    parser.add_argument("--cuda-memory-fraction", type=float, default=None,
                        help="optional per-process CUDA allocator fraction for a layout trial")
    parser.add_argument("--sidecar-format", choices=("json", "bin"), default="json",
                        help="rollout sidecar format emitted alongside *.p1v3page")
    parser.add_argument("--tight-buckets", action="store_true",
                        help="use finer (48/64/96/128 x 16/32/64) buckets for CUDA graphs")
    parser.add_argument("--publish-dir", default=None,
                        help="optional Rl6WeightPublisher root; GPU 0 polls latest.json")
    parser.add_argument("--poll-interval-s", type=float, default=2.0,
                        help="seconds between published-weight polls (default: 2)")
    parser.add_argument("--report", default=None,
                        help="optional path for the JSON close-out report")
    parser.add_argument("--sample-metrics", action="store_true",
                        help="include two-second runtime counter samples in the report")
    parser.add_argument(
        "--dhr1-timing-every", type=int, default=0,
        help="closed-loop TCP timing: sample every N-th Decide (0=off; 1=all)")
    parser.add_argument(
        "--gil-probe-hz", type=float, default=0.0,
        help="scheduled-wake lateness probe rate (0=off) "
             "for GIL-contention evidence, not a direct GIL wait")
    return parser


# The three ready -> schedule -> callback -> write spans of a sampled Decide.
# ``timing_compact`` names the callback span ``schedule_to_loop`` and the write
# span ``loop_to_write``; the service sample exposes them under names that match
# the Friday readout ("6.28 ms in schedule_to_loop" is the callback dispatch,
# not GPU or scoring time).
SCHEDULE_BREAKDOWN_STAGES: tuple[tuple[str, str], ...] = (
    ("ready_to_schedule_ms", "reply_ready_to_schedule"),
    ("schedule_to_callback_ms", "schedule_to_loop"),
    ("callback_to_write_ms", "loop_to_write"),
)


def schedule_breakdown(timing: Any) -> dict[str, Any]:
    """Mean cumulative ms of the three transport delivery spans.

    Accepts both ``Dhr1TimingRecorder.compact()`` (stage value ``[count,
    sum_ns]``) and ``snapshot()`` (``{"count", "sum_ms"}``) so the live sample
    series and the close-out report share one decomposition.  Missing stages
    are explicit zeros with ``count=0``; they are never imputed.
    """
    result: dict[str, Any] = {"enabled": False}
    if not isinstance(timing, dict) or not timing.get("enabled"):
        for key, _stage in SCHEDULE_BREAKDOWN_STAGES:
            result[key] = 0.0
            result[f"{key}_count"] = 0
        return result
    stages = timing.get("stages")
    if not isinstance(stages, dict):
        stages = {}
    result["enabled"] = True
    for key, stage in SCHEDULE_BREAKDOWN_STAGES:
        entry = stages.get(stage)
        count = 0
        total_ms = 0.0
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            count = int(entry[0])
            total_ms = float(entry[1]) / 1_000_000.0
        elif isinstance(entry, dict):
            count = int(entry.get("count", 0) or 0)
            total_ms = float(entry.get("sum_ms", 0.0) or 0.0)
        result[key] = round(total_ms / count, 6) if count else 0.0
        result[f"{key}_count"] = count
    # The DHR1 stage is literally named ``schedule_to_loop``; keep that spelling
    # discoverable next to the Friday-friendly ``schedule_to_callback_ms``.
    result["schedule_to_loop_ms"] = result["schedule_to_callback_ms"]
    return result


def _rl6_dhr1_endpoint(arguments: argparse.Namespace) -> Any:
    """The one parsed endpoint for ``--socket`` / ``--listen`` (fail closed)."""
    from .v3.transport import Dhr1ProtocolError, parse_dhr1_endpoint

    socket_arg = getattr(arguments, "socket", None)
    listen_arg = getattr(arguments, "listen", None)
    if socket_arg and listen_arg:
        raise SystemExit("rl6-dhr1 takes exactly one of --socket or --listen")
    value = listen_arg or socket_arg
    if not value:
        raise SystemExit("rl6-dhr1 needs --socket PATH|tcp://host:port (or --listen)")
    try:
        return parse_dhr1_endpoint(value)
    except Dhr1ProtocolError as error:
        raise SystemExit(f"rl6-dhr1 endpoint refused: {error}") from None


def _write_rl6_ready(path: str | os.PathLike[str] | None,
                     endpoint: Any, *, bound_port: int | None = None) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    value = {"schema": "stpd/p1-rl6-dhr1-ready-1",
             "endpoint": endpoint.uri, "transport": endpoint.scheme,
             "pid": os.getpid(), "started_unix": time.time()}
    if bound_port is not None:
        value["bound_port"] = int(bound_port)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
    os.replace(temporary, target)


def _load_rl6_state(path: str | None) -> Any:
    if path is None:
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


def _poll_rl6_publications(runtime: Any, publish_dir: str, *,
                           interval_s: float, stop: threading.Event,
                           report: dict[str, Any]) -> None:
    """Poll one publisher and hot-reload newer checkpoints without stopping serving.

    A failed poll is recorded and retried on the next interval; the runtime's
    own reload path is atomic and has already left the old model serving.  Only
    a successful newer load advances ``policy_version``.
    """
    while not stop.is_set():
        report["polls"] = int(report.get("polls", 0)) + 1
        try:
            outcome = runtime.reload_from_published(publish_dir)
        except Exception as error:  # noqa: BLE001 - a bad publication must not kill serving
            report["last_error"] = f"{type(error).__name__}:{str(error)[:512]}"
            report["consecutive_errors"] = int(report.get("consecutive_errors", 0)) + 1
        else:
            report["last_error"] = None
            report["consecutive_errors"] = 0
            report["policy_version"] = int(outcome["policy_version"])
            if outcome.get("reloaded"):
                report["reloads"] = int(report.get("reloads", 0)) + 1
                report["last_reload"] = outcome
        if stop.wait(interval_s):
            break


def serve_rl6_dhr1(arguments: argparse.Namespace) -> dict[str, Any]:
    """Run an RL6 runtime on a ``DHR1`` Unix or TCP endpoint until SIGTERM/SIGINT."""
    from .rl6_inference import serving_gc_tuning

    with serving_gc_tuning():
        return _serve_rl6_dhr1(arguments)


def _serve_rl6_dhr1(arguments: argparse.Namespace) -> dict[str, Any]:
    """Serving body behind :func:`serve_rl6_dhr1` (GC thresholds active)."""
    from .rl6_forward import BucketSpec
    from .rl6_inference import Rl6InferenceRuntime
    from .v3.transport import Dhr1TcpServer, Dhr1UnixServer

    endpoint = _rl6_dhr1_endpoint(arguments)
    eval_only = bool(getattr(arguments, "eval_only", False))
    checkpoint_path = getattr(arguments, "checkpoint", None)
    use_ema = bool(getattr(arguments, "use_ema", False))
    episode_log = getattr(arguments, "episode_log", None)
    if use_ema and not checkpoint_path:
        raise SystemExit("rl6-dhr1 --use-ema needs --checkpoint")
    if checkpoint_path and getattr(arguments, "weights", None):
        raise SystemExit("rl6-dhr1 takes --weights or --checkpoint, not both")
    if eval_only:
        if not episode_log:
            raise SystemExit("rl6-dhr1 --eval-only needs --episode-log")
        shard_dir = None
    else:
        shard_dir = arguments.shard_dir
        if not shard_dir:
            raise SystemExit("rl6-dhr1 needs --shard-dir unless --eval-only")

    timing_every = int(getattr(arguments, "dhr1_timing_every", 0))
    if timing_every < 0:
        raise SystemExit("rl6-dhr1 --dhr1-timing-every must be non-negative")
    if timing_every and not endpoint.is_tcp:
        raise SystemExit("rl6-dhr1 timing needs the TCP protocol transport")
    gil_probe_hz = float(getattr(arguments, "gil_probe_hz", 0.0))
    if not math.isfinite(gil_probe_hz) or gil_probe_hz < 0:
        raise SystemExit("rl6-dhr1 --gil-probe-hz must be non-negative")
    probe = GilProbe(gil_probe_hz) if gil_probe_hz > 0 else None
    publish_dir = getattr(arguments, "publish_dir", None)
    interval_s = float(getattr(arguments, "poll_interval_s", 2.0))
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("rl6_poll_interval_must_be_positive")

    if bool(getattr(arguments, "narrow_split_staging", None)) \
            and not bool(getattr(arguments, "split_scenes", False)):
        raise SystemExit("rl6-dhr1 --narrow-split-staging needs --split-scenes")

    memory_fraction = getattr(arguments, "cuda_memory_fraction", None)
    if memory_fraction is not None:
        device = torch.device(arguments.device)
        if device.type != "cuda" or not 0 < memory_fraction <= 1:
            raise SystemExit("--cuda-memory-fraction requires a CUDA device and a value in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device)

    runtime = Rl6InferenceRuntime(
        arguments.model, device=arguments.device,
        vocabulary_path=arguments.vocabulary,
        state_dict=_load_rl6_state(arguments.weights),
        policy_version=arguments.policy_version,
        max_batch_rows=arguments.max_batch_rows,
        max_wait_ms=arguments.max_wait_ms,
        batch_aggregation=arguments.batch_aggregation,
        aggregation_target_rows=arguments.aggregation_target_rows,
        aggregation_max_wait_ms=arguments.aggregation_max_wait_ms,
        episode_chunk_steps=arguments.episode_chunk_steps,
        queue_capacity=arguments.queue_rows,
        decoded_queue_capacity=getattr(arguments, "decoded_queue_capacity", 4),
        cuda_event_every=getattr(arguments, "cuda_event_every", 0),
        use_cuda_graph=not arguments.no_cuda_graph,
        compile_inference=bool(getattr(arguments, "compile_inference", False)),
        compact_graphs=bool(getattr(arguments, "compact_graphs", False)),
        compact_graph_extra_keys=getattr(arguments, "compact_graph_extra_keys", None),
        split_scenes=bool(getattr(arguments, "split_scenes", False)),
        async_fetch=bool(getattr(arguments, "async_fetch", False)),
        vectorized_copies=bool(getattr(arguments, "vectorized_copies", False)),
        reuse_graph_shapes=bool(getattr(arguments, "reuse_graph_shapes", False)),
        shape_counters=bool(getattr(arguments, "shape_counters", False)),
        async_staging=bool(getattr(arguments, "async_staging", False)),
        compile_mode=str(getattr(arguments, "compile_mode", "default")),
        share_graph_pool=bool(getattr(arguments, "share_graph_pool", True)),
        narrow_split_staging=getattr(arguments, "narrow_split_staging", None),
        c99_split_decode=bool(getattr(arguments, "c99_split_decode", True)),
        split_short_entities=int(getattr(arguments, "split_short_entities", 31)),
        graph_preset=str(getattr(arguments, "graph_preset", "auto")),
        buckets=(BucketSpec.tight() if getattr(arguments, "tight_buckets", False)
                 else BucketSpec.common()),
        sidecar_format=getattr(arguments, "sidecar_format", "json"),
        shard_dir=shard_dir,
        action_selection=("greedy" if (arguments.greedy or eval_only)
                          else "sample"),
        greedy_worker_fraction=float(getattr(
            arguments, "greedy_worker_fraction", 0.0)),
        episode_log=episode_log,
        temperature=arguments.temperature, seed=arguments.seed,
        sampling_seed=getattr(arguments, "sampling_seed", None),
        page_prefix=str(getattr(arguments, "page_prefix", "rl6")),
        max_frame_bytes=arguments.max_frame_bytes)
    initial_checkpoint: dict[str, Any] | None = None
    if checkpoint_path:
        initial_checkpoint = runtime.load_initial_checkpoint(
            checkpoint_path, use_ema=use_ema)
    # Warm the configured CUDA-graph shapes before opening the listener.
    try:
        warmup_report = runtime.warmup_graphs()
    except Exception:
        runtime.close()
        raise
    poll_stop = threading.Event()
    poll_report: dict[str, Any] = {
        "enabled": publish_dir is not None,
        "publish_dir": (None if publish_dir is None
                        else os.fspath(publish_dir)),
        "interval_s": interval_s,
        "polls": 0,
        "reloads": 0,
        "consecutive_errors": 0,
        "policy_version": runtime.policy_version,
        "last_error": None,
    }
    poll_thread: threading.Thread | None = None
    if publish_dir is not None:
        poll_thread = threading.Thread(
            target=_poll_rl6_publications,
            args=(runtime, publish_dir),
            kwargs={"interval_s": interval_s, "stop": poll_stop,
                    "report": poll_report},
            daemon=True, name="rl6-publication-poll")
        poll_thread.start()
    stopping = threading.Event()
    for name in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):
            signal.signal(name, lambda *_: stopping.set())

    ready_file = getattr(arguments, "ready_file", None)
    sample_metrics = bool(getattr(arguments, "sample_metrics", False))
    samples: list[dict[str, Any]] = []
    sample_keys = ("commits_acked", "commits_dropped", "rows_forwarded", "batches",
                   "collect_batches", "collect_ms", "collect_backlog_ms",
                   "aggregation_extended_batches", "aggregation_extra_wait_ms",
                   "batch_aggregation",
                   "decode_ms", "decode_backlog_ms",
                   "decoded_queue_ms", "decoded_queue_rows",
                   "decoded_queue_max_depth",
                   "forward_ms", "decide_queue_rows", "decide_queue_ms",
                   "queue_wait_ms", "max_queue_depth",
                   "model_lock_wait_ms", "staging_ms", "finalize_ms",
                   "finalize_backlog_ms", "finalize_queue_ms",
                   "finalize_queue_rows", "finalize_queue_max_depth",
                   "score_ms", "writer_put_wait_ms", "writer_queue_ms",
                   "writer_queue_pages", "writer_write_ms", "writer_pages",
                   "writer_max_queue_ms", "writer_max_write_ms",
                   "gpu_event_errors", "gpu_event_sampled_batches",
                   "unanchored_tail_rows_dropped", "pages_flushed",
                   "policy_version", "cuda_graph_replays",
                   "cuda_graph_eager_fallbacks", "compile_inference_active",
                   # Independent training-arm series: delta these 2 s samples
                   # instead of bounding a short window with all-run greedy
                   # totals.
                   "trained_commits_acked", "greedy_commits_acked",
                   "greedy_rows_forwarded",
                   # R18+ split/scene and async-fetch backpressure series.
                   "scene_split_batches", "scene_split_short_rows",
                   "narrow_split_staging", "share_graph_pool",
                   "async_fetch_waits", "async_fetch_wait_ms",
                   "async_fetch_max_wait_ms", "async_fetch_by_width",
                   "staging_release_event_errors",
                   "staging_release_event_recoveries",
                   "staging_quarantined_slots",
                   # Worker GC pause telemetry (50000/20/20 serving schedule).
                   "gc_collections", "gc_pause_ms", "gc_max_pause_ms")

    async def run() -> tuple[dict[str, int], dict[str, Any]]:
        if endpoint.is_tcp:
            server: Any = Dhr1TcpServer(
                endpoint.host, endpoint.port, runtime.async_handle_request,
                max_frame_bytes=arguments.max_frame_bytes,
                max_connections=arguments.max_connections,
                timing_sample_every=timing_every)
        else:
            assert endpoint.path is not None
            server = Dhr1UnixServer(
                endpoint.path, runtime.async_handle_request,
                max_frame_bytes=arguments.max_frame_bytes,
                max_connections=arguments.max_connections)
        await server.start()
        if probe is not None:
            probe.start()
        _write_rl6_ready(ready_file, endpoint,
                         bound_port=getattr(server, "bound_port", None))
        sample_at = 0.0
        try:
            while not stopping.is_set():
                now = time.monotonic()
                if sample_metrics and now >= sample_at:
                    stats = runtime.stats()
                    sample = {"t": time.time(),
                              **{key: stats[key] for key in sample_keys}}
                    timing_compact = getattr(server, "timing_compact", None)
                    if callable(timing_compact):
                        compact = timing_compact()
                        sample["dhr1_timing"] = compact
                        # ready -> schedule -> callback -> write decomposition;
                        # answers "where did the 6.28 ms go" without a rerun.
                        sample["schedule_breakdown"] = schedule_breakdown(compact)
                    if probe is not None:
                        sample["gil_probe"] = probe.compact()
                    samples.append(sample)
                    sample_at = now + 2.0
                await asyncio.sleep(0.2)
        finally:
            if probe is not None:
                probe.stop()
            timing_report = (server.timing_snapshot()
                             if hasattr(server, "timing_snapshot")
                             else {"enabled": False})
            report = await server.close()
            if ready_file:
                with contextlib.suppress(OSError):
                    Path(ready_file).unlink()
        return report, timing_report

    server_report: dict[str, Any] = {}
    timing_report: dict[str, Any] = {"enabled": False}
    probe_report: dict[str, Any] = {"enabled": False}
    try:
        outcome = asyncio.run(run())
        if isinstance(outcome, tuple) and len(outcome) == 2:
            server_report, timing_report = outcome
        else:  # non-blocking tests replace asyncio.run with a plain stub
            server_report, timing_report = outcome, {"enabled": False}
    finally:
        poll_stop.set()
        if poll_thread is not None:
            poll_thread.join(timeout=60.0)
        if probe is not None:
            # Snapshot the serving window before close() joins the pipeline.
            probe.stop()
            probe_report = probe.snapshot()
        runtime_report = runtime.close()
    return {"schema": "stpd/p1-rl6-dhr1-service-1", "role": "rl6_dhr1_inference_service",
            "endpoint": endpoint.uri, "transport": endpoint.scheme,
            "server": server_report, "runtime": runtime_report,
            "publication": poll_report,
            "initial_checkpoint": initial_checkpoint,
            "warmup": warmup_report,
            "dhr1_timing": timing_report,
            "schedule_breakdown": schedule_breakdown(timing_report),
            "gil_probe": probe_report,
            **({"samples": samples} if sample_metrics else {})}


def main_rl6_dhr1(argv: list[str] | None = None) -> dict[str, Any]:
    arguments = rl6_dhr1_parser().parse_args(argv)
    _rl6_dhr1_endpoint(arguments)  # fail before loading a model or creating shards
    report = serve_rl6_dhr1(arguments)
    if arguments.report:
        Path(arguments.report).write_bytes(json_bytes(report))
    return report


def main(argv: list[str] | None = None) -> None:
    arguments_in = list(sys.argv[1:] if argv is None else argv)
    if arguments_in[:1] == ["rl6-dhr1"]:
        main_rl6_dhr1(arguments_in[1:])
        return
    if "--rl6-dhr1" in arguments_in:
        main_rl6_dhr1([item for item in arguments_in if item != "--rl6-dhr1"])
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--learner-attachment", required=True)
    parser.add_argument("--rendezvous", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--device", default="cuda")
    # Default: this node's resolvable address on an ephemeral port.
    parser.add_argument("--host", default="")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--window-ms", type=float, default=2)
    parser.add_argument("--max-resident", type=int, default=16)
    parser.add_argument("--refresh-seconds", type=float, default=2)
    parser.add_argument("--report")
    arguments = parser.parse_args(argv)
    report = serve(arguments)
    if arguments.report:
        Path(arguments.report).write_bytes(json_bytes(report))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# stpd/rl-inference-4 (P-REWRITE WP4, fast_chain only; the S2-1 service above is
# the old chain and is unchanged). One message = u32 envelope length, the
# envelope (json_bytes), then the binary section that score_request rows point
# into. Rows from every connection share one queue (no per-connection or 8-row
# cap). Spawned prepare processes decode and prepare; one spawned device process
# only forwards (no GIL shared with this process's per-row work); segments and
# the per-segment mu belong to the WP5 assembler, called around every row.
# ---------------------------------------------------------------------------
# -4 = -3 plus the required episode_open.ascension: an old -3 peer is refused at
# attach (envelope_schema) instead of labelling an A10 game with the A0 table.
V3_SCHEMA = "stpd/rl-inference-4"
V3_REFUSALS = frozenset({"MU_NOT_RESIDENT", "EPISODE_NOT_OPEN", "IDENTITY_MISMATCH",
                         "ROW_DECODE_FAILED", "NONFINITE_SCORES", "SERVICE_STOPPING"})
_ENVELOPE = struct.Struct("<I")
V3_MAX_MESSAGE = 256 * 1024 * 1024


def pack_message(envelope: dict[str, Any], binary: bytes | bytearray = b"") -> bytes:
    body = json_bytes(envelope)
    return _ENVELOPE.pack(len(body)) + body + bytes(binary)


def unpack_message(data: bytes) -> tuple[dict[str, Any], memoryview]:
    if len(data) < _ENVELOPE.size:
        raise BoundaryError("rl_inference_3", "message_truncated")
    (length,) = _ENVELOPE.unpack_from(data)
    if _ENVELOPE.size + length > len(data):
        raise BoundaryError("rl_inference_3", "message_truncated")
    try:
        envelope = json.loads(data[_ENVELOPE.size:_ENVELOPE.size + length])
    except ValueError as error:
        raise BoundaryError("rl_inference_3", "envelope_json") from error
    if not isinstance(envelope, dict) or envelope.get("schema") != V3_SCHEMA:
        raise BoundaryError("rl_inference_3", "envelope_schema")
    return envelope, memoryview(data)[_ENVELOPE.size + length:]


def python_env_sha256() -> str:
    """Interpreter plus every installed distribution and version (S2 r4)."""
    import importlib.metadata
    import platform

    packages = sorted({(d.metadata["Name"] or "").lower(): d.version
                       for d in importlib.metadata.distributions()}.items())
    return digest(json_bytes({"python": sys.version,
                              "implementation": platform.python_implementation(),
                              "machine": platform.machine(), "packages": packages}))


def _audited_decode(raw: bytes, audit_sha: str | None, compiler: Any
                    ) -> tuple[Any, str | None, dict[str, Any] | None]:
    """Hot path: decode with the row layout's own structure checks only.

    An audited row (design §2.7: fixed before the game opens, about 1%, plus every
    R7 game) also recomputes `row_sha256` and runs the full index/shape validator.
    Returns (frame or None, refusal code, mismatch detail); `audit_mismatch`
    means only the audit caught it, which stops this build's output. The detail
    (expected vs recomputed digest, validator error) is kept with the original.
    """
    from .rows_encoder_wire import decode_row, row_sha256

    try:
        return decode_row(raw, validator=compiler if audit_sha else None,
                          expected_sha256=audit_sha), None, None
    except ValueError as error:
        if audit_sha is None:
            return None, "ROW_DECODE_FAILED", None
        audit_error = str(error)[:500]
    try:
        decode_row(raw, validator=None, expected_sha256=None)
    except ValueError:
        return None, "ROW_DECODE_FAILED", None
    return None, "audit_mismatch", {"expected_row_sha256": audit_sha,
                                    "recomputed_row_sha256": row_sha256(raw),
                                    "error": audit_error}


_SAMPLING_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
# The lowest temperature a run may configure (rl-inference-4 envelope; why: sampling.py).
TEMPERATURE_FLOOR = ARM_TEMPERATURE_FLOOR


def check_sampling(sampling: Any, temperature_min: float = 1.0) -> str | None:
    """The episode_open `sampling` against the rl-inference-4 schema; None if valid.

    T in [temperature_min, 3] (the run's configured minimum, default 1) or exactly 0
    (greedy: `sampling.GREEDY_TEMPERATURE`, the first highest score, whatever the minimum),
    uniform_mix in [0, 0.1], both classes, seed and arm_id strings,
    no other keys (#431 review M1): the draw must never meet a value it cannot
    use, and out-of-range arms would silently change the training data.
    """
    if not isinstance(sampling, dict):
        return "sampling_not_an_object"
    if set(sampling) != {"mode", "seed", "arm_id", "classes"}:
        return "sampling_keys"
    if sampling["mode"] != "temperature_uniform":
        return "sampling_mode"
    seed = sampling["seed"]
    if type(seed) is not str or not 1 <= len(seed) <= 128:
        return "sampling_seed"
    if type(sampling["arm_id"]) is not str or not _SAMPLING_ID.match(sampling["arm_id"]):
        return "sampling_arm_id"
    classes = sampling["classes"]
    if not isinstance(classes, dict) or set(classes) != {"combat", "noncombat"}:
        return "sampling_classes"
    for policy in classes.values():
        if not isinstance(policy, dict) or set(policy) != {"temperature", "uniform_mix"}:
            return "sampling_class_keys"
        temperature, mix = policy["temperature"], policy["uniform_mix"]
        if (type(temperature) not in (int, float)
                or not (is_greedy(temperature)
                        or temperature_min <= temperature <= ARM_TEMPERATURE_MAX)):
            return "sampling_temperature"
        if type(mix) not in (int, float) or not 0.0 <= mix <= ARM_UNIFORM_MIX_MAX:
            return "sampling_uniform_mix"
    return None


def check_episode_ascension(ascension: Any) -> str | None:
    """The episode_open `ascension` (required, rl-inference-4); None if valid.

    An integer level the learner's reward table supports
    (`heads.SUPPORTED_ASCENSIONS`). Never defaulted: a game without its level
    would be labelled with another level's table.
    """
    from stpd.rl.heads import SUPPORTED_ASCENSIONS
    if type(ascension) is not int:
        return "ascension_missing_or_not_an_integer"
    if ascension not in SUPPORTED_ASCENSIONS:
        return "ascension_unsupported"
    return None


class _ArenaPart(NamedTuple):
    """A prepared part written in the shared arena: where it is, and its rows."""

    part: Any  # stpd.rl.batch_preparation.ForwardPart
    rows: int
    slot: tuple[int, int]  # the job's slot in the arena (parts, then the join plan)


class _JoinRef(NamedTuple):
    """A job joined ahead of the device: its C-SCALE JoinPlan, in arena[start:end]."""

    plan: Any  # stpd.rl.batch_preparation.JoinPlan
    start: int
    end: int


def _plan_join(arena: torch.Tensor, live: list[_ArenaPart]) -> tuple[_JoinRef, list[int]]:
    """Plan a job's join in its own slot, right after its parts (one H2D for both)."""
    from stpd.rl.batch_preparation import plan_forward_join

    start, end = live[0].slot
    parts = [dataclasses.replace(item.part, start=item.part.start - start,
                                 end=item.part.end - start) for item in live]
    counts = [item.rows for item in live]
    plan = plan_forward_join(arena[start:end], parts, max(part.end for part in parts),
                             rows=tuple(range(sum(counts))))
    return _JoinRef(plan, start, end), counts


def _prepare_worker(jobs: Connection, outputs: list[Connection], vocabulary: dict[str, Any],
                    cpu: int | None, keep: int, arena: torch.Tensor | None = None) -> None:
    """Spawned CPU preparation for one sub-group: decode rows, then rows-v2 groups.

    Jobs come from the service's dispatcher; the prepared part goes straight to
    the device process, so the service process never unpickles a group. Tensors
    cross as torch shared-memory handles (torch.multiprocessing, file_system
    strategy): the device process maps them instead of copying them. The last
    `keep` parts stay referenced here so a segment is never released before the
    device process has mapped it (at most in_flight parts are unconsumed).

    With an `arena` (the default service shape), the part's forward inputs are
    written in place into the job's slice of the shared arena (C-SCALE
    `write_forward_inputs`, int32 indices) and only the small `ForwardPart`
    crosses: no group pickling, no mapping, no `concatenate_groups`.
    """
    import collections
    from multiprocessing.reduction import ForkingPickler

    import torch.multiprocessing

    if cpu is not None:
        if not hasattr(os, "sched_setaffinity"):  # Linux only; never silently unpinned
            raise BoundaryError("rl_inference_3", "cpu_affinity_unsupported_on_this_platform")
        os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    # Pipe ends received at spawn are inheritable; the torch_shm_manager this
    # process starts would keep them open and hide this worker's death from the
    # device process (no EOF). Keep them private to this process.
    for end in (jobs, *outputs):
        os.set_inheritable(end.fileno(), False)
    torch.multiprocessing.set_sharing_strategy("file_system")
    sent: collections.deque[dict[str, Any]] = collections.deque(maxlen=keep)
    from .frame_compiler import FrameCompiler
    from .rows_scorer import prepare

    compiler = FrameCompiler(vocabulary)
    # The HP score's potion count (format 4): which choices of a row are `potion.use`.
    potion_use = vocabulary["actions"].index("potion.use")
    jobs.send_bytes(b"ready")
    while True:
        try:
            message = jobs.recv_bytes()
        except EOFError:
            return
        if not message:
            return
        # rows: [(raw, audit_sha256 | None, catalog_len, floor, (tail_mu, tail_floor) | None,
        #         value config of the row's game sampling)]
        job_id, part, parts, mu, rows, span, *stamp = pickle.loads(message)
        if stamp:  # trace (default off): [dispatched, received here]
            stamp = [stamp[0], time.monotonic()]
        frames, floors, kept, failed, audit = [], [], [], {}, []
        configs: list[tuple[float, ...]] = []  # per kept row, the heads' value-config input
        potions: dict[int, list[int]] = {}  # row index -> its `potion.use` choice positions
        tails: dict[str, list[tuple[int, Any, int, tuple[float, ...]]]] = {}
        for index, (raw, audit_sha, catalog_len, floor, tail, config) in enumerate(rows):
            frame, code, detail = _audited_decode(raw, audit_sha, compiler)
            if code == "audit_mismatch":
                audit.append((index, detail))
                code = "ROW_DECODE_FAILED"
            if frame is None:
                failed[index] = code
                continue
            if len(frame.choices) != catalog_len:  # #418 review S5 (every row)
                failed[index] = "IDENTITY_MISMATCH"
                continue
            frames.append(frame)
            floors.append(floor)
            configs.append(config)
            kept.append(index)
            positions = [position for position, action
                         in enumerate(frame.tensors["actions"].tolist()) if action == potion_use]
            if positions:
                potions[index] = positions
            if tail is not None:
                tails.setdefault(tail[0], []).append((index, frame, tail[1], config))
        group: Any = None
        overflow = None
        try:
            group = prepare(frames, floors) if frames else None
        except ValueError:
            failed.update(dict.fromkeys(kept, "ROW_DECODE_FAILED"))
            kept, tails, configs = [], {}, []
        if group is not None and arena is not None:
            from stpd.rl.batch_preparation import write_forward_inputs
            start, end, slot_start, slot_end = span
            try:
                written = write_forward_inputs(arena[start:end], 0, group)
            except ValueError as error:
                if str(error) != "forward_arena_overflow":
                    raise
                # The job's slice is too small: stop loudly, never truncate or
                # send the group another way (the service stops on this).
                from stpd.rl.batch_preparation import forward_arena_bytes
                overflow = {"need": forward_arena_bytes(group), "have": end - start,
                            "rows": len(kept)}
                failed.update(dict.fromkeys(kept, "SERVICE_STOPPING"))
                kept, tails, group, configs = [], {}, None, []
            else:
                group = _ArenaPart(dataclasses.replace(written, start=written.start + start,
                                                       end=written.end + start), len(kept),
                                   (slot_start, slot_end))
        tail_parts = []
        for tail_mu, members in tails.items():
            indices = [index for index, _, _, _ in members]
            tail_configs = [config for _, _, _, config in members]
            try:
                tail_group = prepare([frame for _, frame, _, _ in members],
                                     [floor for _, _, floor, _ in members])
            except ValueError:
                tail_parts.append((tail_mu, indices, None, tail_configs))
                continue
            tail_parts.append((tail_mu, indices, tail_group, tail_configs))
        prepared = {"job": job_id, "part": part, "parts": parts, "mu": mu, "group": group,
                    "configs": configs,
                    "kept": kept, "lengths": [len(frame.choices) for frame in frames],
                    "failed": failed, "audit": audit, "tails": tail_parts,
                    "overflow": overflow, "potions": potions}
        if stamp:
            prepared["trace"] = [*stamp, time.monotonic()]
        # every part of one job goes to the same joiner (or the device itself)
        outputs[job_id % len(outputs)].send_bytes(
            bytes(ForkingPickler.dumps(prepared, pickle.HIGHEST_PROTOCOL)))
        sent.append(prepared)


def audit_pick(game_instance_id: str, step_index: Any, threshold: int) -> bool:
    """Reproducible spot-check pick: seeded by the game id and step, no unseeded random."""
    pick = hashlib.sha256(f"rl-inference-3-audit\0{game_instance_id}\0{step_index}".encode())
    return int.from_bytes(pick.digest()[:8], "big") < threshold


def _join_parts(groups: list[Any]) -> tuple[Any, list[int]]:
    """One forward group from a job's prepared sub-groups.

    The sub-groups are joined by the C-SCALE `concatenate_groups` (lead 11-09 (a);
    one logic with `prepare_group`); each part's rows count from 0, so the joined
    rows are `range(total)` and output rows come back in part order.
    """
    counts = [len(group.rows) for group in groups]
    if len(groups) == 1:
        return groups[0], counts
    from stpd.rl.batch_preparation import concatenate_groups

    return concatenate_groups(groups, rows=tuple(range(sum(counts)))), counts


def _forward_parts(scorer: Any, groups: list[Any], configs: list[tuple[float, ...]] | None = None
                   ) -> list[tuple[torch.Tensor, ...]]:
    """Score one job's prepared sub-groups with one mu in one forward."""
    return _score_joined(scorer, *_join_parts(groups), configs)


def _score_joined(scorer: Any, joined: Any, counts: list[int],
                  configs: list[tuple[float, ...]] | None = None
                  ) -> list[tuple[torch.Tensor, ...]]:
    """`configs`: the joined rows' value configs in row order (heads that read them)."""
    tensors = scorer.forward_tensors(joined, configs)
    out, start = [], 0
    for count in counts:
        out.append(tuple(value[start:start + count] for value in tensors))
        start += count
    return out


class _Collector:
    """Waits for all parts of a job, then joins their groups into one batch."""

    def __init__(self, join: Callable[[list[Any]], tuple[Any, list[int]]] | None = None
                 ) -> None:
        self.waiting: dict[int, list[dict[str, Any]]] = {}
        self.join = join or _join_parts

    def add(self, part: dict[str, Any]) -> tuple[list[dict[str, Any]], Any] | None:
        parts = self.waiting.setdefault(part["job"], [])
        parts.append(part)
        if len(parts) < part["parts"]:
            return None
        del self.waiting[part["job"]]
        parts.sort(key=lambda item: item["part"])
        live = [p["group"] for p in parts if p["group"] is not None]
        joining = time.perf_counter()
        try:
            group: Any = self.join(live) if live else None
        except Exception as failure:  # refused loudly by the service
            group = RuntimeError(f"{type(failure).__name__}: {str(failure)[:200]}")
        parts[0]["join_seconds"] = time.perf_counter() - joining
        parts[0]["load_seconds"] = sum(p["load_seconds"] for p in parts)
        return parts, group


# The device process stages joined groups as inference tensors, like the groups the
# forward stages itself: the compiled rows block then sees one dispatch key set
# (a normal tensor in the same argument is a guard failure and a recompile).
def _stage_inference(stage: Callable[..., Any], *args: Any) -> Any:
    with torch.inference_mode():
        return stage(*args)


def _collect_inference(collector: _Collector, part: dict[str, Any]
                       ) -> tuple[list[dict[str, Any]], Any] | None:
    with torch.inference_mode():
        return collector.add(part)


def _receive(reader: Connection) -> dict[str, Any]:
    loading = time.perf_counter()
    message = cast(dict[str, Any], pickle.loads(reader.recv_bytes()))
    message["load_seconds"] = time.perf_counter() - loading
    return message


# Trace (FastInferenceService(trace=True), default off): monotonic stamps a part
# collects on its way (CLOCK_MONOTONIC is one clock for every process of a host),
# turned into per-row stage times by the service; nothing is stamped when off.
# Stage edges: "join" without a joiner is prepare end -> device received (transfer
# included); waiting for a job's other parts and arena staging count in
# "device_queue"; "reply" ends before the response is sent on the link.
TRACE_STAGES = ("link", "batch", "to_prepare", "prepare", "join", "to_device", "device_queue",
                "forward", "back", "finish", "reply", "total")
# Bins: 2000 fine 0.25 ms bins below 500 ms, then 950 coarse 10 ms bins up to
# 10 s; the last bin holds everything >= 9990 ms. Beyond 500 ms is never folded
# into one capped bin (#478 review F3); stats["trace_max_ms"] keeps each exact max.
TRACE_FINE_BINS = 2000
TRACE_BINS = TRACE_FINE_BINS + 950


def trace_bin(ms: float) -> int:
    """The trace histogram bin of a stage time in ms."""
    if ms < TRACE_FINE_BINS / 4:
        return max(0, int(ms * 4))
    return min(TRACE_BINS - 1, TRACE_FINE_BINS + int((ms - TRACE_FINE_BINS / 4) / 10))


def trace_bin_edges(index: int) -> tuple[float, float | None]:
    """[low, high) in ms of a trace bin; high is None for the open last bin."""
    if index < TRACE_FINE_BINS:
        return index / 4, (index + 1) / 4
    low = TRACE_FINE_BINS / 4 + 10 * (index - TRACE_FINE_BINS)
    return low, None if index == TRACE_BINS - 1 else low + 10


def _stamp(parts: list[dict[str, Any]]) -> None:
    now = time.monotonic()
    for part in parts:
        if "trace" in part:
            part["trace"].append(now)


def _join_worker(inputs: list[Connection], output: Connection, keep: int,
                 arena: torch.Tensor | None = None) -> None:
    """Spawned joiner: maps a job's prepared parts and joins them into one group.

    The joined group goes to the device process as shared memory too, so the
    device loader maps one group per job instead of mapping and joining every
    part (the loader thread was the limit). Any prepare worker gone ends this
    process, so the device process sees it and the service fails loudly.

    With the arena, a job's parts are already in its slot: the joiner only plans
    the join (C-SCALE `plan_forward_join`, all host index maps) and writes the
    plan after the parts, so the device process runs `stage_joined` alone.
    """
    import collections
    from multiprocessing.connection import wait
    from multiprocessing.reduction import ForkingPickler

    import torch.multiprocessing

    torch.set_num_threads(1)
    for end in (*inputs, output):
        os.set_inheritable(end.fileno(), False)
    torch.multiprocessing.set_sharing_strategy("file_system")
    collector = (_Collector() if arena is None
                 else _Collector(lambda live: _plan_join(arena, live)))
    sent: collections.deque[Any] = collections.deque(maxlen=keep)
    while True:
        for source in wait(inputs):
            try:
                part = _receive(cast(Connection, source))
            except EOFError:
                return
            done = collector.add(part)
            if done is None:
                continue
            parts, group = done
            _stamp(parts)
            message = {"joined": True, "parts": parts, "group": group}
            output.send_bytes(bytes(ForkingPickler.dumps(message, pickle.HIGHEST_PROTOCOL)))
            sent.append(message)


def _device_worker(control: Connection, inputs: list[Connection], output: Connection,
                   device: str, bf16: bool, compile: bool, threads: int,
                   arena: torch.Tensor | None = None, device_rows: bool = False,
                   kernels: str = "", score_head_fp32: bool = False) -> None:
    """Spawned device process: models and forwards only, no per-row Python work
    (with `device_rows` it also turns a forward's tensors into per-row scores).

    The loading thread reads joined jobs from the joiners (or, without joiners,
    prepared parts from every prepare worker, joining a job's parts once all are
    there); the forward thread scores the previous job
    meanwhile and sends CPU tensors back. The service process does the per-row
    checks, draws and replies (no GIL shared with the forward).
    """
    import io
    from multiprocessing.connection import wait

    import torch.multiprocessing

    from .rows_scorer import RowsScorer

    torch.set_num_threads(threads)
    torch.multiprocessing.set_sharing_strategy("file_system")
    scorers: dict[str, Any] = {}
    collector = _Collector()
    if arena is not None:
        from stpd.rl.batch_preparation import pin_host_arena, stage_forward_parts, stage_joined

        target = torch.device(device)
        if target.type == "cuda":
            pin_host_arena(arena)  # one async DMA per job; raises if CUDA refuses

        def stage(written: list[Any]) -> tuple[Any, list[int]]:
            counts = [item.rows for item in written]
            return stage_forward_parts(arena, [item.part for item in written], target,
                                       rows=tuple(range(sum(counts)))), counts

        collector = _Collector(stage)
    joined: queue.Queue[tuple[list[dict[str, Any]], Any] | None] = queue.Queue(maxsize=2)

    def forward() -> None:
        try:
            while (item := joined.get()) is not None:
                parts, group = item
                _stamp(parts)
                out = _device_job(scorers, parts, group, device_rows)
                _stamp(out)
                output.send_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
        except BaseException as failure:
            # The forward thread is gone (#431 review S1): end the whole device
            # process, so the service sees EOF and stops loudly, never waits.
            print(json.dumps({"rl_inference_3_forward_thread_failed":
                              f"{type(failure).__name__}: {str(failure)[:200]}"}),
                  file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=forward, daemon=True, name="rl-inference-4-forward").start()
    control.send_bytes(b"ready")
    for end in (control, *inputs, output):
        os.set_inheritable(end.fileno(), False)
    sources = list(inputs)  # every joiner or prepare worker, for the whole service life
    while True:
        ready = wait([control, *sources])
        if control in ready:  # models first: a published mu is resident before its rows
            message = control.recv_bytes()
            if not message:
                return
            kind, key, blob = pickle.loads(message)
            if kind == "model":
                model = torch.load(io.BytesIO(blob), map_location=device, weights_only=False)
                model.eval().requires_grad_(False)
                scorers[key] = RowsScorer(model, bf16=bf16, compile=compile, kernels=kernels,
                                          score_head_fp32=score_head_fp32)
            else:
                scorers.pop(key, None)
            control.send_bytes(b"ok")
            continue
        for source in ready:
            try:
                part = _receive(cast(Connection, source))
            except EOFError:
                # A joiner or prepare worker is gone: its parts never arrive. End
                # this process so the service fails every outstanding row loudly.
                return
            if part.get("joined"):
                parts, group = part["parts"], part["group"]
                _stamp(parts)
                parts[0]["load_seconds"] += part["load_seconds"]
                if arena is not None and isinstance(group, tuple):
                    ref, counts = group
                    staging = time.perf_counter()
                    try:
                        group = (_stage_inference(stage_joined, arena[ref.start:ref.end],
                                                  ref.plan, target), counts)
                    except Exception as failure:  # refused loudly by the service
                        group = RuntimeError(f"{type(failure).__name__}: {str(failure)[:200]}")
                    parts[0]["stage_seconds"] = time.perf_counter() - staging
                joined.put((parts, group))
                continue
            if "trace" in part:  # no joiner: received = joined (same slot in the trace)
                part["trace"] += [time.monotonic()] * 2
            done = _collect_inference(collector, part)
            if done is not None:
                joined.put(done)


def _device_job(scorers: dict[str, Any], parts: list[dict[str, Any]],
                joined: Any, device_rows: bool = False) -> list[dict[str, Any]]:
    from .rows_scorer import RowsScorer

    out = []
    mu = parts[0]["mu"]
    scorer = scorers.get(mu)
    live = [part for part in parts if part["group"] is not None]
    started = time.perf_counter()
    outputs: dict[int, Any] = {}
    error: tuple[str, str] | None = None
    overflow = None
    # A join, stage or forward that raises is the fast chain's own failure, not a
    # fact of the rows (#431 review S3, design §2.6): SERVICE_STOPPING and the
    # service stops. Only non-finite scores (RowsScorer.rows) are NONFINITE_SCORES.
    fatal: str | None = None
    if isinstance(joined, Exception) and "forward_arena_overflow" in str(joined):
        error = ("SERVICE_STOPPING", "")  # the join plan does not fit its slot
        overflow = {"plan": str(joined)[:200]}
    elif isinstance(joined, Exception):
        fatal = f"join {type(joined).__name__}: {str(joined)[:200]}"
    elif live and scorer is None:
        error = ("MU_NOT_RESIDENT", "")
    elif live:
        try:
            configs = [config for part in live for config in part["configs"]]
            data, counts = joined
            for part, tensors in zip(live, _score_joined(scorer, data, counts, configs),
                                     strict=True):
                outputs[part["part"]] = tensors
        except Exception as failure:
            fatal = f"forward {type(failure).__name__}: {str(failure)[:200]}"
    part_tails: list[list[tuple[Any, Any]]] = []
    for part in parts:
        tails: list[tuple[Any, Any]] = []
        part_tails.append(tails)
        for tail_mu, indices, group, tail_configs in part["tails"]:
            tail_scorer = scorers.get(tail_mu)
            if group is None:
                tails.append((indices, "ROW_DECODE_FAILED"))
            elif tail_scorer is None:
                tails.append((indices, "MU_NOT_RESIDENT"))
            else:
                try:
                    tails.append((indices, tail_scorer.forward_tensors(group, tail_configs)))
                except Exception as failure:
                    fatal = fatal or f"tail {type(failure).__name__}: {str(failure)[:200]}"
                    tails.append((indices, "SERVICE_STOPPING"))
    if fatal is not None:
        error = ("SERVICE_STOPPING", "")
        outputs = {}
    for part, tails in zip(parts, part_tails, strict=True):
        part_outputs = outputs.get(part["part"])
        result = {"job": part["job"], "part": part["part"], "kept": part["kept"],
                  "lengths": part["lengths"], "failed": part["failed"],
                  "audit": part["audit"], "tails": tails, "error": error,
                  "overflow": part.get("overflow") or overflow, "fatal": fatal,
                  "outputs": part_outputs, "potions": part["potions"]}
        if "trace" in part:
            result["trace"] = part["trace"]
        if device_rows and part_outputs is not None:
            # The same RowsScorer.rows, run here: the service unpickles plain
            # per-row lists instead of four tensors and skips the conversion.
            result["outputs"] = None
            result["rows"] = RowsScorer.rows(part_outputs, part["lengths"])
        out.append(result)
    if out:
        out[0]["device_seconds"] = time.perf_counter() - started
        out[0]["forwards"] = 1 if live and error is None else 0  # parts are joined
        out[0]["forward_rows"] = sum(len(part["kept"]) for part in live)
        out[0]["load_seconds"] = parts[0].get("load_seconds", 0.0)
        out[0]["join_seconds"] = parts[0].get("join_seconds", 0.0)
        out[0]["stage_seconds"] = parts[0].get("stage_seconds", 0.0)
        if scorer is not None and scorer.compile and scorer.kernels:
            # V3 yin-device (#480 review S3): this process's dynamo counters, so a
            # long run sees recompiles (frames_ok) and frames left eager past the
            # recompile limit (frames_total - frames_ok; performance only).
            from .rows_forward import compile_counters

            out[0]["dynamo"] = compile_counters()
    return out


def _begin_refusal(error: BaseException) -> str:
    """Refusal code for an assembler `begin_row` rejection."""
    if type(error).__name__ == "MuNotResident":
        return "MU_NOT_RESIDENT"
    code = error.args[0] if error.args else ""
    if code in {"episode_not_open", "episode_already_failed", "row_after_terminal"}:
        return "EPISODE_NOT_OPEN"
    return "IDENTITY_MISMATCH"


@dataclass
class _V3Row:
    link: _V3Link
    packet: _V3Packet
    index: int
    row: dict[str, Any]
    raw: bytes
    sampling: dict[str, Any]
    plan: Any = None
    value_config: tuple[float, ...] | None = None  # this game's, from episode_open
    audit: bool = False
    trace: list[float] | None = None  # trace=True only: [received, queued, part stamps...]


@dataclass
class _V3Packet:
    packet_id: int
    results: list[dict[str, Any] | None]
    remaining: int
    traced: list[list[float]] = dataclasses.field(default_factory=list)


class _V3Link:
    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.send_lock = threading.Lock()
        self.attached = False
        self.aggregator_id: str | None = None
        self.last_request_id = 0

    def send(self, envelope: dict[str, Any]) -> None:
        with self.send_lock:
            self.connection.send_bytes(pack_message(envelope))


# Runtime caches a process sets on a model object: torch.compile wrappers of
# rows_forward (`_rows_block*`) and of the nodes lever (`_rows_nodes_compiled`).
# They cannot be pickled and are never part of a published mu.
# torch.compile wrappers set by rows_forward (compiled rows blocks, the nodes
# lever's compiled builder) cannot be pickled: dropped from the shipped copy.
RUNTIME_CACHE_PREFIXES = ("_rows_block", "_rows_nodes")
# A learner mu from load_behavior_mu (or LocalInference) carries this process's
# TextVectorCache, which holds an RLock and cannot be pickled. P1Model.__init__
# declares both attributes as None, so the shipped copy keeps them as None.
PROCESS_LOCAL_ATTRIBUTES = frozenset({"text_cache", "text_cache_namespace"})


def model_blob(model: Any) -> bytes:
    """The model's parameters and construction as a mu is shipped (one logic for
    `FastInferenceService.publish` and `InferenceCard.publish`): torch.save of a
    shallow copy without this process's runtime caches."""
    import io

    shipped = copy.copy(model)
    shipped.__dict__ = {key: (None if key in PROCESS_LOCAL_ATTRIBUTES else value)
                        for key, value in model.__dict__.items()
                        if not key.startswith(RUNTIME_CACHE_PREFIXES)}
    blob = io.BytesIO()
    torch.save(shipped, blob)
    return blob.getvalue()


class FastInferenceService:
    """`stpd/rl-inference-4` scorer for many node aggregators on one device.

    `assembler` is the WP5 `FastSegmentAssembler` (or anything with its
    open_episode / begin_row / finish_row / abort_row / step_outcome /
    close_episode / offer_mu methods). Models are published per mu handoff;
    a mu the assembler evicts is dropped here.

    Processes: this one (links, assembler, per-row checks, draws, replies),
    `prepare_workers` spawned CPU preparers and one spawned device process that
    only forwards. Batching is adaptive: at most `in_flight` jobs are between
    dispatch and reply, so under load rows wait for a slot and the next job
    (up to `max_job_rows`) grows; with a free slot a job leaves after `window_ms`.

    A job is split into `min(job_parts, rows)` parts, one per prepare worker.
    `device_rows` (V3 option, default off): the device process turns each
    forward's output tensors into per-row scores (`RowsScorer.rows`, the same
    function and values), so this process unpickles plain lists instead of
    tensors and does not convert them; it holds the GIL less per row.
    `part_rows` > 0 (V3 option, default off) caps that at ceil(rows / part_rows),
    so each part holds at least about `part_rows` rows: a small job goes to fewer
    workers instead of one row each, a large one still uses `job_parts` workers.
    It has no effect with `job_parts` = 1.

    `kernels` (V3 yin-device option, default '' = the original forward) selects the
    rows-v2 forward levers of `rows_kernels.LEVERS` (the V3 T6 training levers, same
    parameters and function, BF16 tolerance) for the device forward, e.g.
    "cross+heads+nodes"; an invalid value is refused at construction.

    `temperature_min` (run recipe `sampling_temperature_min`, default 1 = the
    original [1, 3]) is the lowest arm temperature an episode may carry, in
    [TEMPERATURE_FLOOR, 1]; an episode below it is refused loudly.
    """

    def __init__(self, vocabulary: dict[str, Any], compiler_identity: dict[str, Any],
                 assembler: Any, *, training_generation: str,
                 address: tuple[str, int] | None = None, authkey: bytes | None = None,
                 max_rows: int = 1024, window_ms: float = 1.0, prepare_workers: int = 2,
                 prepare_cpus: list[int] | None = None, in_flight: int | None = None,
                 max_job_rows: int = 256, job_parts: int = 1, join_workers: int = 0,
                 arena_row_bytes: int | None = 256 * 1024, device: str | None = None,
                 device_threads: int = 2, bf16: bool = True, compile: bool = False,
                 part_rows: int = 0, device_rows: bool = False, trace: bool = False,
                 audit_fraction: float = 0.01, kernels: str = "",
                 score_head_fp32: bool = False,
                 failure_dir: str | Path | None = None, encoder_sha256: str | None = None,
                 env_sha256: str | None = None, exit_code_on_failure: int | None = None,
                 exit_grace_seconds: float = 60.0, temperature_min: float = 1.0) -> None:
        """`exit_code_on_failure`: a launcher that runs this service as its process sets
        it (non-zero). Once the service stops on a failure (`stop_reason` set by any
        background thread, a failed publish, a gone device process, an audit
        mismatch), a watcher closes it within `exit_grace_seconds` and ends the
        process with that code, so a broken service never sits alive with its
        connections open (its learner hand-off then sees EOF without an end). When
        `close()` does not finish within the grace period, the device, prepare and
        join processes are killed before the exit. Shared-memory blocks of this
        process's assembler hand-off that were still in flight are not unlinked by
        such an exit: the launcher (or node cleanup) owns `/dev/shm` leftovers.
        """
        # Refuse settings before any thread or process starts (nothing to leak).
        if exit_code_on_failure is not None and (
                type(exit_code_on_failure) is not int or exit_code_on_failure == 0):
            raise ValueError("exit_code_on_failure_must_be_non_zero")
        import multiprocessing
        from multiprocessing.connection import Listener

        from .rows_encoder import encoder_digest
        from .rows_encoder_wire import FORMAT

        if type(max_rows) is not int or not 1 <= max_rows <= 4096:
            raise ValueError("invalid_rl_inference_3_max_rows")
        if prepare_cpus is not None and len(prepare_cpus) != prepare_workers:
            raise ValueError("prepare_cpus_per_worker")
        if (not 1 <= job_parts <= prepare_workers or max_job_rows < 1 or join_workers < 0
                or type(part_rows) is not int or part_rows < 0):
            raise ValueError("invalid_rl_inference_3_job_shape")
        if arena_row_bytes is not None and arena_row_bytes < 1:
            raise ValueError("invalid_rl_inference_3_arena")
        if not 0.0 <= audit_fraction <= 1.0:
            raise ValueError("invalid_rl_inference_3_audit_fraction")
        if (type(temperature_min) not in (int, float)
                or not TEMPERATURE_FLOOR <= temperature_min <= 1.0):
            raise ValueError("invalid_rl_inference_3_temperature_min")
        self.temperature_min = temperature_min
        from .rows_scorer import inference_kernels

        inference_kernels(kernels)  # V3 yin-device option, '' = the original forward; loud
        self.vocabulary = copy.deepcopy(vocabulary)
        self.compiler_identity = copy.deepcopy(compiler_identity)
        self.assembler = assembler
        self.training_generation = training_generation
        self.max_rows, self.window = max_rows, window_ms / 1000
        self.max_job_rows, self.job_parts = max_job_rows, job_parts
        self.part_rows, self.device_rows = part_rows, bool(device_rows)
        self.trace = bool(trace)
        self.bf16, self.compile, self.kernels = bf16, compile, kernels
        # #632: the action score head in FP32 under BF16; must match the learner's
        # `performance.score_head_fp32` (the operator sets both; nothing checks it here).
        if type(score_head_fp32) is not bool:
            raise ValueError("invalid_score_head_fp32")
        self.score_head_fp32 = score_head_fp32
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.expected_encoder = {"implementation": "python",
                                 "sha256": encoder_sha256 or encoder_digest()}
        self.row_format = FORMAT
        self.env_sha256 = env_sha256 or python_env_sha256()
        self.service_instance = "svc-" + os.urandom(8).hex()
        # Spot checks (design §2.7): a row is audited when its game is marked
        # (R7) or a digest seeded by the game id and step picks it, so the pick
        # is fixed before the game opens and reproducible (#434 review).
        self.audit_fraction = audit_fraction
        self.audit_threshold = int(audit_fraction * 2 ** 64)
        self.full_audit: set[str] = set()
        self.audits: dict[str, int] = {}  # full checks per game
        self.failure_dir = Path(failure_dir) if failure_dir is not None else None
        self.audit_failed = threading.Event()
        self.stop_reason: str | None = None  # why the service stopped serving
        self.sampling: dict[str, dict[str, Any]] = {}
        # The value heads' config input of each open game (`heads.value_config_vector`),
        # computed once at episode_open; read only by a mu whose heads have the input.
        self.value_configs: dict[str, tuple[float, ...]] = {}
        self.queue: queue.Queue[_V3Row | None] = queue.Queue()
        self.stopping = threading.Event()
        self.stats: dict[str, Any] = {"rows": 0, "batches": 0, "jobs": 0, "refused": {},
                                      "attach_refused": 0, "batch_rows_max": 0,
                                      "job_rows_max": 0, "device_seconds": 0.0,
                                      "load_seconds": 0.0, "join_seconds": 0.0,
                                      "stage_seconds": 0.0,
                                      "finish_seconds": 0.0, "dispatch_seconds": 0.0,
                                      "audited": 0, "audit_failures": 0,
                                      "episodes_refused": 0, "parts": 0}
        if self.trace:
            self.stats["trace"] = {stage: [0] * TRACE_BINS for stage in TRACE_STAGES}
            self.stats["trace_max_ms"] = dict.fromkeys(TRACE_STAGES, 0.0)
        context: Any = multiprocessing.get_context("spawn")
        control, control_child = context.Pipe(duplex=True)
        results, results_child = context.Pipe(duplex=False)
        worker_pipes = [context.Pipe(duplex=True) for _ in range(prepare_workers)]
        self.slot_count = max(1, in_flight if in_flight is not None else prepare_workers)
        # One shared host arena (C-SCALE round 3): slot s holds one in-flight job,
        # part p of a job owns slice p of its slot; the device process pins it.
        self.arena: torch.Tensor | None = None
        self.slot_bytes = 0
        if arena_row_bytes is not None:
            from stpd.rl.batch_preparation import allocate_forward_arena

            self.slot_bytes = arena_row_bytes * max_job_rows
            self.arena = allocate_forward_arena(self.slot_bytes * self.slot_count, shared=True)
        self.free_slots = list(range(self.slot_count))
        # Prepared parts go to joiner j = job % join_workers (pipes[worker][j]),
        # each joiner sends joined jobs to the device; without joiners every
        # worker sends its parts to the device, which joins them itself.
        sinks = max(1, join_workers)
        part_pipes = [[context.Pipe(duplex=False) for _ in range(sinks)]
                      for _ in range(prepare_workers)]
        joined_pipes = [context.Pipe(duplex=False) for _ in range(join_workers)]
        device_inputs = ([reader for reader, _ in joined_pipes] if join_workers
                         else [pipes[0][0] for pipes in part_pipes])
        self.device_process = context.Process(
            target=_device_worker, daemon=True, name="rl-inference-4-device",
            args=(control_child, device_inputs, results_child,
                  self.device, bf16, compile, device_threads, self.arena,
                  self.device_rows, kernels, score_head_fp32))
        self.device_process.start()
        self.joiners: list[Any] = []
        for index, (_, writer) in enumerate(joined_pipes):
            process = context.Process(target=_join_worker, daemon=True,
                                      name=f"rl-inference-4-join-{index}",
                                      args=([pipes[index][0] for pipes in part_pipes], writer,
                                            self.slot_count + 2, self.arena))
            process.start()
            self.joiners.append(process)
        self.workers: list[tuple[Any, Connection, queue.SimpleQueue[bytes]]] = []
        for index, ((parent, child), pipes) in enumerate(
                zip(worker_pipes, part_pipes, strict=True)):
            process = context.Process(target=_prepare_worker, daemon=True,
                                      name=f"rl-inference-4-prepare-{index}",
                                      args=(child, [writer for _, writer in pipes],
                                            self.vocabulary,
                                            None if prepare_cpus is None else prepare_cpus[index],
                                            self.slot_count + 2, self.arena))
            process.start()
            child.close()
            self.workers.append((process, parent, queue.SimpleQueue()))
        for pipes in part_pipes:
            for reader, writer in pipes:
                reader.close()
                writer.close()
        control_child.close()
        results_child.close()
        self.control, self.results = control, results
        self.control_lock = threading.Lock()
        if control.recv_bytes() != b"ready":
            raise BoundaryError("rl_inference_3", "device_process_start_failed")
        for reader, writer in joined_pipes:  # the joiners and the device own them now
            reader.close()
            writer.close()
        for _, connection, _ in self.workers:
            if connection.recv_bytes() != b"ready":
                raise BoundaryError("rl_inference_3", "prepare_worker_start_failed")
        self.outstanding = [0] * prepare_workers
        self.jobs: dict[int, list[Any]] = {}  # job id -> [remaining parts, parts' rows, workers]
        self.jobs_lock = threading.Lock()
        self.results_done = False
        self.job_ids = 0
        self.slots = threading.BoundedSemaphore(self.slot_count)
        self.auth = authkey or os.urandom(32)
        ip = socket.gethostbyname(socket.gethostname())
        # Listener's default backlog is 1: aggregators connecting together would
        # sit in SYN retries for seconds; every node may (re)attach at once.
        self.listener = Listener(address or (ip, 0), authkey=self.auth, backlog=256)
        self.address = cast(tuple[str, int], self.listener.address)
        self.links: list[threading.Thread] = []
        self.threads = [threading.Thread(target=self._guarded(self._accept), daemon=True,
                                         name="rl-inference-4-accept"),
                        threading.Thread(target=self._guarded(self._batch), daemon=True,
                                         name="rl-inference-4-batch"),
                        threading.Thread(target=self._guarded(self._results), daemon=True,
                                         name="rl-inference-4-results")]
        self.threads += [threading.Thread(target=self._guarded(self._sender), args=(index,),
                                          daemon=True, name=f"rl-inference-4-send-{index}")
                         for index in range(prepare_workers)]
        for thread in self.threads:
            thread.start()
        self.exit_code_on_failure, self.exit_grace_seconds = (
            exit_code_on_failure, exit_grace_seconds)
        self.exit_process: Callable[[int], Any] = os._exit  # replaced only by tests
        self.closed = threading.Event()
        # close() runs once: the failure exit's closer and the launcher may both call it.
        self.close_lock = threading.Lock()
        self.close_outcome: tuple[dict[str, Any] | None, BaseException | None] | None = None
        if exit_code_on_failure is not None:
            threading.Thread(target=self._exit_on_failure, daemon=True,
                             name="rl-inference-4-exit-watch").start()

    def _guarded(self, target: Callable[..., None]) -> Callable[..., None]:
        """A background thread never dies silently: an unhandled error stops the service."""
        def run(*args: Any) -> None:
            try:
                target(*args)
            except BaseException as error:  # noqa: BLE001 - recorded, service stopped
                name = threading.current_thread().name
                self._stop("thread_failed", f"{name}: {type(error).__name__}: {str(error)[:200]}")
                raise
        return run

    def _exit_on_failure(self) -> None:
        self.stopping.wait()
        if self.stop_reason is None:
            return  # an orderly close(): the launcher owns the exit
        closer = threading.Thread(target=self._close_after_failure, daemon=True,
                                  name="rl-inference-4-failure-close")
        closer.start()
        closer.join(self.exit_grace_seconds)
        if not self.closed.is_set():
            # close() did not finish: never leave a device process (GPU) behind.
            for process in [self.device_process, *self.joiners,
                            *(worker[0] for worker in self.workers)]:
                with contextlib.suppress(Exception):
                    process.kill()
        print(json.dumps({"rl_inference_3_exit": self.exit_code_on_failure,
                          "stop_reason": self.stop_reason, "closed": self.closed.is_set()}),
              file=sys.stderr, flush=True)
        assert self.exit_code_on_failure is not None
        self.exit_process(self.exit_code_on_failure)

    def _close_after_failure(self) -> None:
        try:
            self.close()
        except BaseException as error:  # noqa: BLE001 - the process exits regardless
            print(json.dumps({"rl_inference_3_close_failed": repr(error)[:300]}),
                  file=sys.stderr, flush=True)

    # -- mu ------------------------------------------------------------------
    def _device_control(self, kind: str, key: str, blob: bytes | None) -> None:
        self.control.send_bytes(pickle.dumps((kind, key, blob), protocol=pickle.HIGHEST_PROTOCOL))
        if self.control.recv_bytes() != b"ok":
            raise BoundaryError("rl_inference_3", "device_control_failed")

    def publish(self, model: Any, handoff: Any) -> bool:
        """Offer a mu; any error on the way stops the service loudly (and is raised).

        A refused offer is an answer (False), not an error.
        """
        try:
            return self._publish(model, handoff)
        except BaseException as error:
            self._stop("publish_failed", f"{type(error).__name__}: {str(error)[:200]}")
            raise

    def _publish(self, model: Any, handoff: Any) -> bool:
        """Offer a mu to the assembler; the device holds it only when accepted.

        The model reaches the device process before the assembler can plan a
        row on it, so a planned row never finds its mu missing in transit.
        """
        from .rows_scorer import RowsScorer

        RowsScorer(model, bf16=self.bf16, compile=self.compile, kernels=self.kernels,
                   score_head_fp32=self.score_head_fp32)  # immutable eval snapshot
        blob = model_blob(model)
        key = handoff.snapshot_sha256
        with self.control_lock:
            self._device_control("model", key, blob)
            try:
                offer = self.assembler.offer_mu(handoff)
            except BaseException:
                # Never leave a model on the device for a mu no row can name; a key the
                # ledger still holds (an earlier accepted offer) stays loaded.
                ledger = getattr(self.assembler, "ledger", None)
                if ledger is not None and key not in ledger.resident:
                    with contextlib.suppress(Exception):
                        self._device_control("drop", key, None)
                raise
            if not offer.accepted:
                self._device_control("drop", key, None)
            for evicted in offer.evicted:
                self._device_control("drop", evicted, None)
            if getattr(offer, "generation_changed", False):
                self.training_generation = handoff.training_generation
        return bool(offer.accepted)

    def mark_full_audit(self, game_instance_id: str) -> None:
        """Audit every row of this game (an R7 game); call before its episode_open."""
        self.full_audit.add(game_instance_id)

    def _audited(self, row: dict[str, Any]) -> bool:
        game = str(row.get("game_instance_id"))
        if game in self.full_audit:
            return True
        return audit_pick(game, row.get("step_index"), self.audit_threshold)

    def audit_count(self, game_instance_id: str) -> int:
        """Rows of this game that got the full check (row hash + validator)."""
        return self.audits.get(game_instance_id, 0)

    # -- links ---------------------------------------------------------------
    def _accept(self) -> None:
        while not self.stopping.is_set():
            try:
                connection = self.listener.accept()
            except (AuthenticationError, EOFError, ConnectionError):
                continue
            except OSError:
                return
            if self.stopping.is_set():
                connection.close()
                return
            tcp_nodelay(connection)
            thread = threading.Thread(target=self._link, args=(_V3Link(connection),),
                                      daemon=True, name="rl-inference-4-link")
            self.links[:] = [item for item in self.links if item.is_alive()]
            self.links.append(thread)
            thread.start()

    def _link(self, link: _V3Link) -> None:
        try:
            while not self.stopping.is_set():
                data = link.connection.recv_bytes(V3_MAX_MESSAGE)
                received = time.monotonic() if self.trace else 0.0
                envelope, binary = unpack_message(data)
                request_id = envelope.get("request_id")
                kind = envelope.get("kind")
                if kind == "score_request":
                    self._score_request(link, envelope, binary, received)
                    continue
                if kind == "step_outcome":  # names its row; carries no request_id
                    if not link.attached:
                        raise BoundaryError("rl_inference_3", "attach_required")
                    self.assembler.step_outcome(envelope)
                    continue
                if type(request_id) is not int or request_id <= link.last_request_id:
                    raise BoundaryError("rl_inference_3", "request_id_order")
                link.last_request_id = request_id
                if kind == "attach":
                    self._attach(link, envelope)
                elif not link.attached:
                    raise BoundaryError("rl_inference_3", "attach_required")
                elif kind == "episode_open":
                    problem = (check_sampling(envelope.get("sampling"),
                                              self.temperature_min)
                               or check_episode_ascension(envelope.get("ascension")))
                    if problem is not None:
                        # Refused loudly: the game is never opened, so its rows
                        # come back EPISODE_NOT_OPEN; other games are untouched.
                        self.stats["episodes_refused"] += 1
                        print(json.dumps({"rl_inference_3_episode_refused": problem,
                                          "game_instance_id":
                                              envelope.get("game_instance_id")}),
                              file=sys.stderr, flush=True)
                        continue
                    self.assembler.open_episode(envelope)
                    self.sampling[envelope["game_instance_id"]] = envelope["sampling"]
                    self.value_configs[envelope["game_instance_id"]] = value_config_vector(
                        envelope["sampling"]["classes"])
                elif kind == "episode_close":
                    self.assembler.close_episode(envelope)
                    self.sampling.pop(str(envelope.get("game_instance_id")), None)
                    self.value_configs.pop(str(envelope.get("game_instance_id")), None)
                else:
                    raise BoundaryError("rl_inference_3", "unexpected_message")
        except EOFError:
            pass  # the aggregator closed the link
        except (OSError, ValueError, TypeError, KeyError) as error:
            # A failed link owns only its own rows (they time out on the
            # environment side as not_started); nothing is retried here.
            print(json.dumps({"rl_inference_3_link_closed": type(error).__name__,
                              "code": getattr(error, "code", None)}), file=sys.stderr,
                  flush=True)
        finally:
            link.connection.close()

    def _attach(self, link: _V3Link, envelope: dict[str, Any]) -> None:
        checks = (envelope.get("chain") == "fast_chain",
                  envelope.get("python_env_sha256") == self.env_sha256,
                  envelope.get("compiler_identity") == self.compiler_identity,
                  envelope.get("encoder") == self.expected_encoder,
                  envelope.get("row_format") == self.row_format,
                  not link.attached)
        if not all(checks):
            self.stats["attach_refused"] += 1
            names = ("chain", "python_env_sha256", "compiler_identity", "encoder",
                     "row_format", "attach_once")
            raise BoundaryError("rl_inference_3", "attach_identity_differs:" + ",".join(
                name for name, ok in zip(names, checks, strict=True) if not ok))
        link.attached, link.aggregator_id = True, envelope.get("aggregator_id")
        link.send({"schema": V3_SCHEMA, "kind": "attached", "request_id": envelope["request_id"],
                   "service_instance": self.service_instance,
                   "training_generation": self.training_generation,
                   "max_rows_per_packet": self.max_rows})

    def _score_request(self, link: _V3Link, envelope: dict[str, Any],
                       binary: memoryview, received: float = 0.0) -> None:
        if not link.attached:
            raise BoundaryError("rl_inference_3", "attach_required")
        rows = envelope.get("rows")
        if (type(envelope.get("packet_id")) is not int or not isinstance(rows, list)
                or not 1 <= len(rows) <= self.max_rows):
            raise BoundaryError("rl_inference_3", "invalid_score_request")
        packet = _V3Packet(envelope["packet_id"], [None] * len(rows), len(rows))
        for index, row in enumerate(rows):
            request_id = row.get("request_id") if isinstance(row, dict) else None
            if type(request_id) is not int or request_id <= link.last_request_id:
                raise BoundaryError("rl_inference_3", "request_id_order")
            link.last_request_id = request_id
            payload = row.get("payload") or {}
            offset, length = payload.get("offset"), payload.get("length")
            if (type(offset) is not int or type(length) is not int or offset < 0
                    or length < 1 or offset + length > len(binary)):
                raise BoundaryError("rl_inference_3", "row_payload_range")
            game = str(row.get("game_instance_id"))
            sampling = self.sampling.get(game)
            item = _V3Row(link, packet, index, row, bytes(binary[offset:offset + length]),
                          sampling or {}, audit=self._audited(row),
                          value_config=self.value_configs.get(game))
            if type(row.get("catalog_len")) is not int or not 1 <= row["catalog_len"] <= 4096:
                self._refuse(item, "IDENTITY_MISMATCH", abort=False)
                continue
            if self.stopping.is_set() or self.audit_failed.is_set():
                self._refuse(item, "SERVICE_STOPPING", abort=False)
                continue
            if sampling is None:
                self._refuse(item, "EPISODE_NOT_OPEN", abort=False)
                continue
            try:
                item.plan = self.assembler.begin_row(row, item.raw)
            except ValueError as error:  # AssemblyError: the plan was not created
                self._refuse(item, _begin_refusal(error), abort=False)
                continue
            if item.audit:
                self.stats["audited"] += 1
                game = str(row.get("game_instance_id"))
                self.audits[game] = self.audits.get(game, 0) + 1
            if self.trace:
                item.trace = [received, time.monotonic()]
            self.queue.put(item)

    # -- batching (adaptive: a job waits for a slot, so jobs grow under load) --
    def _batch(self) -> None:
        pending: list[_V3Row] = []
        closing = False
        while not (closing and not pending):
            if not pending:
                item = self.queue.get()
                if item is None:
                    break
                pending.append(item)
            slot_waited = not self.slots.acquire(blocking=False)
            if slot_waited:
                self.slots.acquire()
            closing = self._drain(pending, closing)
            if self.stopping.is_set() and self.stop_reason is not None:
                # Stopped by a failure (#431 review S2): rows that began in the
                # assembler are refused (and aborted) instead of dispatched.
                for item in pending:
                    if item.packet.results[item.index] is None:
                        self._refuse(item, "SERVICE_STOPPING")
                pending = []
                with contextlib.suppress(ValueError):
                    self.slots.release()
                continue
            if not slot_waited and not closing and len(pending) < self.max_job_rows:
                deadline = time.perf_counter() + self.window
                while len(pending) < self.max_job_rows:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        item = self.queue.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if item is None:
                        closing = True
                        break
                    pending.append(item)
            # One forward per mu: rows of another mu stay pending for the next job.
            mu = pending[0].plan.mu.snapshot_sha256
            job: list[_V3Row] = []
            rest: list[_V3Row] = []
            for item in pending:
                (job if len(job) < self.max_job_rows
                 and item.plan.mu.snapshot_sha256 == mu else rest).append(item)
            pending = rest
            self._dispatch(job)

    def _drain(self, pending: list[_V3Row], closing: bool) -> bool:
        while not closing:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                return True
            pending.append(item)
        return closing

    def _dispatch(self, rows: list[_V3Row]) -> None:
        dispatching = time.perf_counter()
        parts = min(self.job_parts, len(rows) if not self.part_rows
                    else -(-len(rows) // self.part_rows))
        size = -(-len(rows) // parts)
        chunks = [rows[start:start + size] for start in range(0, len(rows), size)]
        with self.jobs_lock:
            gone = self.results_done or not self.free_slots
            if not gone:
                self.job_ids += 1
                job_id = self.job_ids
                workers = sorted(range(len(self.workers)), key=self.outstanding.__getitem__)
                workers = workers[:len(chunks)]
                for worker in workers:
                    self.outstanding[worker] += 1
                slot = self.free_slots.pop()  # a slot semaphore is held: one is free
                self.jobs[job_id] = [len(chunks), chunks, workers, slot]
        if gone:  # the results thread has ended (#431 review S2): never dispatched
            for item in rows:
                self._refuse(item, "SERVICE_STOPPING")
            return
        # parts share the first 3/4 of the slot (64 B aligned); a joiner writes the
        # join plan after them (C-SCALE: plan ~30% of the parts' bytes)
        share = self.slot_bytes * 3 // 4 // len(chunks) // 64 * 64
        base = slot * self.slot_bytes
        self.stats["jobs"] += 1
        self.stats["parts"] += len(chunks)
        self.stats["job_rows_max"] = max(self.stats["job_rows_max"], len(rows))
        mu = rows[0].plan.mu.snapshot_sha256
        for part, (chunk, worker) in enumerate(zip(chunks, workers, strict=True)):
            payload = []
            for item in chunk:
                tail = item.plan.tail
                needs_tail = tail is not None and (
                    tail.mu != item.plan.mu.snapshot_sha256 or tail.floor != item.row["floor"])
                payload.append((item.raw,
                                item.row["payload"]["row_sha256"] if item.audit else None,
                                item.row["catalog_len"], item.row["floor"],
                                (tail.mu, tail.floor) if needs_tail else None,
                                item.value_config))  # this game's, from episode_open
            span = (base + part * share, base + (part + 1) * share, base,
                    base + self.slot_bytes)
            message: tuple[Any, ...] = (job_id, part, len(chunks), mu, payload, span)
            if self.trace:
                message += (time.monotonic(),)
            self.workers[worker][2].put(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        self.stats["dispatch_seconds"] += time.perf_counter() - dispatching

    def _sender(self, index: int) -> None:
        _, connection, outbox = self.workers[index]
        while True:
            message = outbox.get()
            try:
                connection.send_bytes(message)
            except (OSError, ValueError):
                return  # the device side sees the worker gone; close() fails loudly
            if not message:
                return

    def _results(self) -> None:
        try:
            while True:
                try:
                    message = self.results.recv_bytes()
                except (EOFError, OSError):
                    break
                finishing = time.perf_counter()
                arrived = time.monotonic() if self.trace else 0.0
                for part in pickle.loads(message):
                    if "trace" in part:
                        part["trace"].append(arrived)
                    self._finish_part(part)
                self.stats["finish_seconds"] += time.perf_counter() - finishing
        except Exception as error:  # never die silently (#431 review M1)
            self._stop("results_failed", f"{type(error).__name__}: {str(error)[:200]}")
            print(json.dumps({"rl_inference_3_results_failed": type(error).__name__}),
                  file=sys.stderr, flush=True)
        with self.jobs_lock:
            left = list(self.jobs.values())
            self.jobs.clear()
            self.results_done = True  # no job dispatched from now on is ever finished
        if not self.stopping.is_set():
            self._stop("device_process_gone", len(left))
        self.stopping.set()
        # Unblock the batcher (#431 review S2): it refuses what it holds.
        with contextlib.suppress(ValueError):
            while True:
                self.slots.release()
        for _, chunks, *_ in left:
            for chunk in chunks:
                for item in chunk:
                    if item.packet.results[item.index] is None:
                        self._refuse(item, "SERVICE_STOPPING")

    def _finish_part(self, part: dict[str, Any]) -> None:
        from .rows_scorer import RowsScorer

        with self.jobs_lock:
            job = self.jobs[part["job"]]
            rows = job[1][part["part"]]
        if "device_seconds" in part:
            self.stats["device_seconds"] += part["device_seconds"]
            self.stats["load_seconds"] += part["load_seconds"]
            self.stats["join_seconds"] += part["join_seconds"]
            self.stats["stage_seconds"] += part["stage_seconds"]
            self.stats["batches"] += part["forwards"]
            self.stats["batch_rows_max"] = max(self.stats["batch_rows_max"],
                                               part["forward_rows"] * part["forwards"])
        if "dynamo" in part:  # cumulative in the device process (kernels + compile only)
            self.stats["device_dynamo"] = dict(part["dynamo"])
        if part.get("overflow"):
            print(json.dumps({"rl_inference_3_arena_overflow": part["overflow"]}),
                  file=sys.stderr, flush=True)
            self._stop("arena_overflow", part["overflow"])
        for index, code in part["failed"].items():
            self._refuse(rows[index], code)
        if part["audit"]:
            self._audit_failure([(rows[index], detail) for index, detail in part["audit"]])
        kept = [rows[index] for index in part["kept"]]
        if "trace" in part:
            for item in kept:
                if item.trace is not None:
                    item.trace += part["trace"]
        if part.get("fatal"):
            self._stop("device_job_failed", part["fatal"])
        if self.audit_failed.is_set():
            for item in kept:  # scored or not, nothing more enters a segment
                self._refuse(item, "SERVICE_STOPPING")
        elif part["error"] is not None:
            code, message = part["error"]
            if message:
                print(json.dumps({"rl_inference_3_forward_failed": message}), file=sys.stderr,
                      flush=True)
            for item in kept:
                self._refuse(item, code)
        elif kept:
            tails: dict[int, list[float] | str] = {}
            for indices, values in part["tails"]:
                if isinstance(values, str):
                    tails.update(dict.fromkeys(indices, values))
                    continue
                lengths = [rows[index].row["catalog_len"] for index in indices]
                for index, value in zip(indices, RowsScorer.rows(values, lengths), strict=True):
                    tails[index] = ("NONFINITE_SCORES" if value is None
                                    else value.outcome_probabilities)
            outputs = (part["rows"] if self.device_rows
                       else RowsScorer.rows(part["outputs"], part["lengths"]))
            for index, item, output in zip(part["kept"], kept, outputs, strict=True):
                tail = tails.get(index)
                if output is None:
                    self._refuse(item, "NONFINITE_SCORES")
                elif isinstance(tail, str):
                    self._refuse(item, tail)
                else:
                    self._scored(item, output, tail, part["potions"].get(index, ()))
        with self.jobs_lock:
            job[0] -= 1
            self.outstanding[job[2][part["part"]]] -= 1
            done = job[0] == 0
            if done:
                del self.jobs[part["job"]]
                # its outputs are on the host: the device read its arena slice
                self.free_slots.append(job[3])
        if done:
            self.slots.release()

    def _stop(self, reason: str, detail: Any = None) -> None:
        """Stop serving loudly: later rows are refused SERVICE_STOPPING."""
        if self.stop_reason is None:
            self.stop_reason = reason
            print(json.dumps({"rl_inference_3_stopping": reason, "detail": detail}),
                  file=sys.stderr, flush=True)
        self.stopping.set()

    def build_output_stopped(self) -> str | None:
        """Why this build's output must stop (a spot-check mismatch), else None.

        For WP7 / the learner (#431 review S4): once set, no row of this service
        reaches a segment any more and the build's output is to be stopped.
        """
        return "audit_mismatch" if self.audit_failed.is_set() else None

    def _audit_failure(self, rows: list[tuple[_V3Row, dict[str, Any] | None]]) -> None:
        """A spot check differs: stop this build's output, keep the originals (§2.7)."""
        self.audit_failed.set()
        self._stop("audit_mismatch")
        self.stats["audit_failures"] += len(rows)
        for item, detail in rows:
            meta = {"rl_inference_3_audit_mismatch": {"detail": detail, **{
                key: item.row.get(key) for key in ("game_instance_id", "step_index",
                                                   "consumption_id", "catalog_sha256")}}}
            print(json.dumps(meta), file=sys.stderr, flush=True)
            if self.failure_dir is not None:
                self.failure_dir.mkdir(parents=True, exist_ok=True)
                name = f"audit-{self.service_instance}-{item.row.get('request_id')}"
                (self.failure_dir / f"{name}.row").write_bytes(item.raw)
                (self.failure_dir / f"{name}.json").write_bytes(json_bytes(
                    {"row": item.row, "aggregator_id": item.link.aggregator_id,
                     "mismatch": detail,
                     "game_full_checks": self.audits.get(str(item.row.get("game_instance_id")),
                                                         0)}))

    def _scored(self, item: _V3Row, output: Any, tail: list[float] | None,
                potions: Sequence[int] = ()) -> None:
        """Sample, then hand the row to the assembler.

        `output.hp` (the RL4 HP head's post-combat HP / 100) and whether the
        selected choice is `potion.use` go to the assembler for the format-4 HP
        score; the reply to the aggregator is unchanged (rl-inference-4).
        """
        from .sampling import distribution, draw

        row, plan, sampling = item.row, item.plan, item.sampling
        decision_class = "combat" if row["in_combat"] else "noncombat"
        policy = sampling["classes"][decision_class]
        try:
            _, behavior = distribution(output.scores, policy["temperature"],
                                       policy["uniform_mix"])
        except ValueError:
            self._refuse(item, "NONFINITE_SCORES")
            return
        selected = draw(behavior, sampling["seed"], row["consumption_id"])
        scored = {"request_id": row["request_id"], "game_instance_id": row["game_instance_id"],
                  "catalog_sha256": row["catalog_sha256"], "status": "scored",
                  "mu_snapshot_sha256": plan.mu.snapshot_sha256,
                  "segment_id": plan.segment_id, "row_in_segment": plan.row_in_segment,
                  "selected_index": selected, "behavior_q": behavior,
                  "selected_q": behavior[selected],
                  "applied": {"arm_id": sampling["arm_id"],
                              "decision_class": decision_class,
                              "temperature": policy["temperature"],
                              "uniform_mix": policy["uniform_mix"]}}
        try:
            self.assembler.finish_row(plan, scored, output.outcome_probabilities, tail,
                                      hp=output.hp, potion=selected in potions)
        except ValueError:
            self._refuse(item, "IDENTITY_MISMATCH")
            return
        self.stats["rows"] += 1
        self._complete(item, scored)

    def _refuse(self, item: _V3Row, code: str, *, abort: bool = True) -> None:
        if abort and item.plan is not None:
            # A plan that is already resolved raises; the refusal stands.
            with contextlib.suppress(ValueError):
                self.assembler.abort_row(item.plan, code)
        refused = self.stats["refused"]
        refused[code] = refused.get(code, 0) + 1
        self._complete(item, {"request_id": item.row.get("request_id"),
                              "game_instance_id": item.row.get("game_instance_id"),
                              "catalog_sha256": item.row.get("catalog_sha256"),
                              "status": "refused", "error_code": code})

    def _complete(self, item: _V3Row, result: dict[str, Any]) -> None:
        packet = item.packet
        if item.trace is not None and len(item.trace) == 10:
            item.trace.append(time.monotonic())  # finished; the reply time follows
            packet.traced.append(item.trace)
        with item.link.send_lock:
            packet.results[item.index] = result
            packet.remaining -= 1
            done = packet.remaining == 0
        if done and packet.traced:
            self._record_trace(packet.traced, time.monotonic())
        if done:
            # A gone link drops the response; its rows time out as not_started.
            with contextlib.suppress(OSError, ValueError):
                item.link.send({"schema": V3_SCHEMA, "kind": "score_response",
                                "packet_id": packet.packet_id, "results": packet.results})

    def _record_trace(self, traced: list[list[float]], replied: float) -> None:
        """Per-row stage times of a replied packet into the trace histograms (trace=True).

        Stamps: received, queued, dispatched, prepare start/end, joined, device
        received, forward start/end, results received, finished; then replied.
        Unlocked: two threads finishing packets at once may lose a count (diagnostic).
        """
        bins = self.stats["trace"]
        peak = self.stats["trace_max_ms"]
        for stamps in traced:
            stamps.append(replied)
            spans = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
            for stage, seconds in zip(TRACE_STAGES, [*spans, replied - stamps[0]], strict=True):
                ms = 1000 * seconds
                bins[stage][trace_bin(ms)] += 1
                if ms > peak[stage]:
                    peak[stage] = round(ms, 3)

    def close(self) -> dict[str, Any]:
        """Close once; a concurrent or later call waits for that close and gets its answer."""
        with self.close_lock:
            if self.close_outcome is None:
                try:
                    self.close_outcome = (self._close_once(), None)
                except BaseException as failure:  # noqa: BLE001 - given to every caller
                    self.close_outcome = (None, failure)
            result, raised = self.close_outcome
        if raised is not None:
            raise raised
        assert result is not None
        return result

    def _close_once(self) -> dict[str, Any]:
        self.stopping.set()
        try:
            with socket.create_connection(self.address, timeout=2):
                pass
        except OSError:
            pass
        self.listener.close()
        self.queue.put(None)
        self.threads[1].join(60)
        deadline = time.perf_counter() + 60
        while self.jobs and time.perf_counter() < deadline and self.device_process.is_alive():
            time.sleep(0.01)
        for _, _, outbox in self.workers:
            outbox.put(b"")
        for process, connection, _ in self.workers:
            process.join(5)
            if process.is_alive():
                process.kill()
            connection.close()
        for process in self.joiners:  # they end once every prepare worker is gone
            process.join(5)
            if process.is_alive():
                process.kill()
        with self.control_lock, contextlib.suppress(OSError):
            self.control.send_bytes(b"")
        self.device_process.join(10)
        if self.device_process.is_alive():
            self.device_process.kill()
        self.threads[2].join(10)
        self.control.close()
        self.closed.set()
        batches = self.stats["batches"]
        return {"schema": V3_SCHEMA, "service_instance": self.service_instance, **self.stats,
                "audited_games": len(self.audits),
                "batch_rows_mean": self.stats["rows"] / batches if batches else 0}
