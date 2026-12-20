"""Live RL6 batched inference runtime for the ``DHR1`` binary data plane.

One :class:`Rl6InferenceRuntime` owns a frozen ``MFast-256`` / ``MFast-192``
model, the exact P1v3 vocabulary contract and a bounded queue.  Incoming
``DHR1`` request frames are validated on the host **before** any device
transfer, decoded with the frozen vocabulary, packed into Track 2's dense
``Rl6GpuBatch`` and scored by :class:`~stpd.p1.rl6_forward.CudaGraphBucketRunner`
(static-shape CUDA graphs on CUDA, eager everywhere else).

The runtime is deliberately independent of the RL5 JSON aggregator: a C#
``DirectHost`` worker can send a P1v3 row over a Unix socket and receive a
``DHR1`` action receipt without a JSON parse or re-encode.

R18+ scene splitting serves a mixed 96-wide batch as a ``(31, 16)`` short graph
plus a ``(96, A)`` wide graph under one model lock and one policy version.
``narrow_split_staging`` (on by default with ``split_scenes``) stages only the
31 entity and 16 action columns the short graph reads, so the ~85% short rows
no longer pay a full-width CPU copy or PCIe transfer; one packed output buffer
holds both graph results in short-then-long order and the stored inverse
permutation restores the caller's row order before sampling and receipts.  The
runner's CUDA graphs share one memory pool, and the short output is copied out
before the wide graph replays so that sharing can never alias it.  R19 decodes
both halves directly in the native pass 2 (``split_short_entities`` 31 or 48),
so staging sees two already-dense narrow batches and never runs the per-field
``index_select`` gather; the next batch's host fill happens after the current
packed D2H is submitted and outside ``_model_lock``.

Live serving defaults to ``require_commit_ack=True``.  A Decide request is
scored and answered immediately; the pending ``(frame, draft)`` waits in a
bounded TTL map keyed by ``receipt_id``.  Only a native ``DHR1`` CommitAck
(``flags & 0x0003 == 1``) with ``commit_status=Delivered`` attaches the real
terminal/reward/outcome and admits the row to a per-episode contiguous buffer.
Completed multi-step chunks are written as immutable ``ColumnarWirePage``
shards plus atomically renamed rollout sidecars by one background writer
thread, so durable I/O never blocks the Decide reply.  ``flush()``/``close()``
drain that writer; no un-acked row is ever written.

Offline scoring (``require_commit_ack=False``) keeps the original one-shot
path and waits for the page, which is what standalone scoring tests use.

``DHR1`` carries only ``snapshot_id`` and ``control_token``; it has no game id.
The server adds a connection-local identity to every request, so the default
sidecar ``episode_id`` labels the connection and control lease
(``c<conn>-control-<token>``) and ``step_index`` is the per-lease request
ordinal.  A CommitAck may replace both with the native episode id / step index.
The connection prefix keeps distinct workers within one service apart; on a
multi-service run a non-default ``page_prefix`` (``inf0``/``inf1``) additionally
namespaces every final trajectory id, because each service numbers its own
connections and every C# worker numbers its native episodes from 1.

Fail-closed rules:

* bad magic/version/length/schema/encoder/vocabulary headers never reach the
  model; the request resolves ``NotStarted`` with a typed detail;
* the device forward always runs ``validate=False`` (the host-admission checks
  already ran in ``wire_rows_to_gpu_batch``), so a captured graph performs no
  GPU->host synchronisation;
* a page/sidecar write failure refuses the whole batch/ack rather than
  reporting a delivered action whose training row was silently lost;
* an unknown or stale ``receipt_id`` can never be admitted by a late ack.
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import json
import math
import os
import queue
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.nn import functional as F

from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import (
    GLOBAL_SCENE_FAMILY_INDEX,
    BridgeError,
    ColumnarWirePage,
    scan_wire_frames,
    wire_rows_to_gpu_batch,
    wire_rows_to_split_batches,
    write_page,
)
from stpd.p1.v3.transport import (
    DHR1_MSG_COMMIT_ACK,
    DHR1_MSG_DECIDE,
    DHR1_MSG_FLAGS_MASK,
    MAX_FRAME_BYTES,
    CommitAckPayload,
    CommitAckView,
    Dhr1Receipt,
    Dhr1Request,
    DirectReceiptStatus,
    read_commit_ack,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_heads import NUM_PRESENT, outcome_reward_table

from .rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    SceneSplit,
    precision_scope,
    validate_inference_compile_mode,
)
from .rl6_graph_policy import (
    CompactGraphPlan,
    CompactGraphPreset,
    resolve_graph_preset,
)
from .rl6_model import Rl6ForwardOutput, Rl6GpuBatch, Rl6MFast, Rl6ModelConfig
from .rl6_sidecar import (
    RL6_SIDECAR_COMMIT_STATUS_FIELD,
    RL6_SIDECAR_COMMITTED_FIELD,
    RL6_SIDECAR_NEXT_SNAPSHOT_FIELD,
    RL6_SIDECAR_SCHEMA,
    _LiveDraft,
    encode_binary_sidecar,
    write_binary_sidecar_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VOCABULARY_PATH = (
    REPO_ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_sts2_v01110.json")
# Backwards-compatible public name; the canonical value lives in one module.
ROLLOUT_SCHEMA = RL6_SIDECAR_SCHEMA
LOGPROB_TOLERANCE = 1e-4
# torch.compile fuses BF16 operators in a different order than eager BF16; the
# ninth Friday run measured max|dlogp| = 1.108e-3 on A100 (BF16 ULP ~7.8e-3).
# The ceiling is 5e-3; the action ordering is still exact
# (greedy_agreement == 1.0), and compiled-vs-graph replay keeps 1e-4.
COMPILED_BF16_LOGPROB_TOLERANCE = 5e-3
DEFAULT_MAX_BATCH_ROWS = 256
DEFAULT_MAX_WAIT_MS = 2.0
# R11's proven collect+decode pipeline is the safe default.  ``overlap`` is
# R12's split collector; ``backlog`` is the bounded GPU-ready/target-row
# aggregation candidate.  Only the latter two start a collector thread.
DEFAULT_BATCH_AGGREGATION = "inline"
BATCH_AGGREGATION_MODES = ("inline", "overlap", "backlog")
DEFAULT_AGGREGATION_TARGET_ROWS = 128
DEFAULT_AGGREGATION_MAX_WAIT_MS = 24.0
DEFAULT_REQUEST_TIMEOUT_S = 60.0
DEFAULT_COMMIT_TTL_S = 120.0
DEFAULT_MAX_PENDING_COMMITS = 65536
DEFAULT_MAX_PENDING_BYTES = 256 * 1024 * 1024
DEFAULT_EPISODE_CHUNK_STEPS = 64
DEFAULT_PAGE_PACK_ROWS = 4096
DEFAULT_PAGE_PACK_WAIT_MS = 500.0
DEFAULT_WRITER_QUEUE_PAGES = 512
DEFAULT_MAX_EPISODE_BUFFERS = 8192
# Serving-process GC thresholds: short-lived request/pending drafts are hot, so
# a 50k/20/20 threshold schedule keeps Gen-2 collections rare instead of
# freezing the GIL for 1.5 s while scanning millions of temporary objects.
DEFAULT_SERVING_GC_THRESHOLDS = (50000, 20, 20)

# Complete-checkpoint flags carried in ``CommitAck.next_flags``.  The values are
# the locked C# ``DirectCommitAck`` constants (bit 0/1/2).
HAS_SUCCESSOR_FLAG = 1
PROBLEM_SAVE_FLAG = 2
SAVE_START_FLAG = 4
NEXT_FLAGS_MASK = HAS_SUCCESSOR_FLAG | PROBLEM_SAVE_FLAG | SAVE_START_FLAG
WIN_OUTCOME_CLASS = 49


@contextlib.contextmanager
def serving_gc_tuning(
        thresholds: tuple[int, int, int] = DEFAULT_SERVING_GC_THRESHOLDS
) -> Iterator[tuple[int, int, int]]:
    """Temporarily apply the serving GC thresholds and restore them on exit."""
    previous = gc.get_threshold()
    gc.set_threshold(*thresholds)
    try:
        yield previous
    finally:
        gc.set_threshold(*previous)


def _parity_tolerance(*, compile_active: bool, use_bf16: bool) -> float:
    """Allowed eager-vs-graph logp delta for the current forward path."""
    if compile_active and use_bf16:
        return COMPILED_BF16_LOGPROB_TOLERANCE
    return LOGPROB_TOLERANCE


def greedy_connection(connection_id: int, fraction: float) -> bool:
    """Deterministic Bresenham arm assignment for one DHR1 connection.

    Exactly ``ceil(n * fraction)`` of connections ``1..n`` are greedy for any
    worker count, so 1, 21, 41, ... are greedy at 5%.  Connection ``0`` is the
    server-local "no connection" sentinel and is never greedy;
    ``fraction >= 1`` is all-greedy and ``<= 0`` all-control.
    """
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("rl6_greedy_worker_fraction_must_be_in_0_1")
    if type(connection_id) is not int or connection_id < 0:
        raise ValueError("rl6_connection_id_must_be_non_negative")
    if fraction <= 0.0 or connection_id == 0:
        return False
    if fraction >= 1.0:
        return True
    return (math.ceil(connection_id * fraction)
            > math.ceil((connection_id - 1) * fraction))


_PROBE_ROWS = 4
_ERROR_DETAIL_CHARS = 4096
# One packed host row: outcome logits | outcome probs | hp | value | action |
# selected logp.  Fixed width, so a batch is fetched with exactly one D2H copy.
_PACKED_HP_OFFSET = 0
_PACKED_VALUE_OFFSET = 1
_PACKED_ACTION_OFFSET = 2
_PACKED_LOGP_OFFSET = 3
_PACKED_SCALARS = 4
# Optional C++ multi-tensor copy used by the opt-in ``vectorized_copies`` path.
# It keeps the exact per-field bytes/order while replacing N Python dispatches
# per dtype with one; an older torch keeps the original loop.
_FOREACH_COPY = getattr(torch, "_foreach_copy_", None)
# SplitMix64 constants for the deterministic per-receipt sampling draw.  The
# arithmetic is explicitly uint64-wrapping (see ``_uniforms_np``).
_U64_MASK = (1 << 64) - 1
_SPLITMIX_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_RECEIPT = np.uint64(0xD1B54A32D192ED03)
_SPLITMIX_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_MIX2 = np.uint64(0x94D049BB133111EB)
_SPLITMIX_FINAL_SHIFT = np.uint64(11)
_SPLITMIX_UNIT = 1.0 / float(1 << 53)


def _packed_width(outcome_classes: int) -> int:
    return 2 * outcome_classes + _PACKED_SCALARS


class Rl6InferenceError(ValueError):
    """Typed live-inference refusal; ``fatal`` maps to ``EnvCrash`` receipts."""

    def __init__(self, code: str, detail: str = "", *, fatal: bool = False) -> None:
        self.code = code
        self.detail = detail
        self.fatal = bool(fatal)
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True, slots=True)
class Rl6Decision:
    """One scored row.

    Offline scoring fills ``page_*``/``sidecar_path`` with the page it waited
    for.  Live commit-ack serving resolves before any shard exists, so those
    fields stay ``None`` and the row's final page is reported through the
    runtime's writer stats.
    """

    action_index: int
    behavior_logp: float
    value_logits: tuple[float | None, ...]
    hp: float
    policy_version: int
    snapshot_id: int
    control_token: int
    episode_id: str
    step_index: int
    receipt_id: int
    row_index: int
    catalog_len: int
    page_id: str | None = None
    page_path: str | None = None
    sidecar_path: str | None = None


_Draft = dict[str, Any] | _LiveDraft


def _copy_draft(draft: _Draft) -> _Draft:
    """Shallow copy one mutable draft row without converting live slots to dict."""
    return replace(draft) if isinstance(draft, _LiveDraft) else dict(draft)


def _draft_policy_version(draft: _Draft) -> int:
    return int(draft.policy_version if isinstance(draft, _LiveDraft)
               else draft["policy_version"])


def _draft_trajectory_key(draft: _Draft) -> str:
    if isinstance(draft, _LiveDraft):
        return str(draft.trajectory_id)
    return str(draft.get("trajectory_id") or draft.get("episode_id") or "")


def _draft_committed(draft: _Draft) -> bool:
    if isinstance(draft, _LiveDraft):
        return bool(draft.committed)
    return bool(draft.get(RL6_SIDECAR_COMMITTED_FIELD))


def _draft_terminal(draft: _Draft) -> bool:
    if isinstance(draft, _LiveDraft):
        return bool(draft.terminal)
    return bool(draft.get("terminal"))


def _json_sidecar_row(draft: _Draft) -> dict[str, Any]:
    """Defensive JSON-sidecar expansion; live bin rows never take this path."""
    if not isinstance(draft, _LiveDraft):
        return dict(draft)
    return {
        "action": draft.action,
        "old_logp": draft.old_logp,
        "arm": draft.arm,
        "step": draft.step,
        "trajectory_id": draft.trajectory_id,
        "episode_id": draft.trajectory_id,
        "outcome_probs": draft.outcome_probs,
        "value": draft.value,
        "combat": draft.combat,
        "ascension": draft.ascension,
        "terminal": draft.terminal,
        "reward": draft.reward,
        "outcome_class": draft.outcome_class,
        "hp_target": draft.hp_target,
        "hp": draft.hp_target,
        "boundary_probs": draft.boundary_probs,
        "action_index": draft.action_index,
        "behavior_logp": draft.old_logp,
        "value_logits": (),
        "policy_version": draft.policy_version,
        "snapshot_id": draft.snapshot_id,
        "step_index": draft.step,
        "receipt_id": draft.receipt_id,
        "row_index": draft.row_index,
        "catalog_len": draft.catalog_len,
        "connection_id": draft.connection_id,
        "weight": draft.weight,
        "problem": draft.problem,
        "save_start": draft.save_start,
        "natural_problem": draft.natural_problem,
        "bootstrap_value": draft.bootstrap_value,
        "bootstrap_successor_snapshot_id": draft.bootstrap_successor_snapshot_id,
        "next_snapshot_id": draft.next_snapshot_id,
        "next_flags": draft.next_flags,
        RL6_SIDECAR_COMMITTED_FIELD: draft.committed,
        RL6_SIDECAR_COMMIT_STATUS_FIELD: draft.commit_status,
    }


@dataclass(slots=True)
class _PendingRow:
    frame: bytes
    snapshot_id: int
    control_token: int
    episode_id: str
    step_index: int
    terminal: bool
    reward: float
    outcome_class: int | None
    future: Future[Rl6Decision] | None
    draft: _Draft | None = None
    connection_id: int = 0
    lightweight: bool = False
    responder: Any = None
    timing: Any = None
    enqueued_at: float = 0.0
    scene_split: SceneSplit | None = None


@dataclass(slots=True)
class _PendingCommit:
    """One Decide result awaiting its native CommitAck, keyed by receipt id."""

    frame: bytes
    draft: _Draft
    episode_id: str
    step_index: int
    snapshot_id: int
    control_token: int
    created: float
    connection_id: int = 0


@dataclass(slots=True)
class _DecodedBatch:
    """One decoded batch plus the real queue handoff clocks."""

    retained: list[_PendingRow]
    batch: Rl6GpuBatch
    put_started_ns: int
    put_ns: int = 0


@dataclass(slots=True)
class _FinalizeBatch:
    prepared: tuple[Any, ...]
    put_started_ns: int
    put_ns: int = 0


class _StampedQueue(queue.Queue):
    """Queue that stamps the exact enqueue instant before the item is visible."""

    def _put(self, item: Any) -> None:
        if item is not None:
            item.put_ns = time.perf_counter_ns()
        super()._put(item)


@dataclass(slots=True)
class _EpisodeBuffer:
    """Contiguous committed rows of one episode, ready for multi-step chunks."""

    version: int | None = None
    next_step: int | None = None
    base_episode_id: str | None = None
    ordered: list[tuple[bytes, _Draft]] = field(default_factory=list)
    waiting: dict[int, tuple[bytes, _Draft]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PageEmission:
    page_id: str
    page_path: Path
    sidecar_path: Path


@dataclass(frozen=True, slots=True)
class _PageJob:
    frames: tuple[bytes, ...]
    drafts: tuple[_Draft, ...]
    policy_version: int
    done: Future[_PageEmission] | None = None
    enqueued_ns: int = 0


@dataclass(frozen=True, slots=True)
class _FieldShape:
    """Dtype plus full shape of one dense field; no storage behind it."""

    dtype: Any
    shape: tuple[int, ...]


class _ShapeBatch:
    """Shape-only stand-in for one narrowed staging selection.

    ``_PinnedBatchStaging._new_slot`` and ``_host_plan`` only read each field's
    dtype and trailing shape.  R18+ built ~20 ``device="meta"`` tensors per split
    half just to carry that metadata; this object stores one small record per
    field instead, so ``fill_selected`` performs no tensor allocation at all
    before the real gather.
    """

    __slots__ = ("__dict__",)

    def __init__(self, fields: Mapping[str, _FieldShape | None]) -> None:
        self.__dict__.update(fields)

    @property
    def batch_size(self) -> int:
        return int(self.__dict__["entity_kind"].shape[0])  # type: ignore[union-attr]

    @property
    def scene_len(self) -> int:
        return int(self.__dict__["entity_kind"].shape[1])  # type: ignore[union-attr]

    @property
    def action_len(self) -> int:
        return int(self.__dict__["action_kind"].shape[1])  # type: ignore[union-attr]


class _PinnedBatchStaging:
    """Reusable page-locked host buffers plus equally shaped device buffers.

    The first batch of each ``(scene_len, action_len)`` shape allocates one
    pinned host block and one device block *per dtype* for the dense fields;
    every later batch copies into those blocks.  Grouping by dtype coalesces the
    per-field H2D launches into one transfer per dtype while preserving every
    byte and field view. Growth is serialized by the caller's model lock and
    happens only when a batch is larger than every
    previous one, so the steady-state hot path performs zero
    ``cudaHostAlloc``/``cudaFreeHost`` and zero ``torch.Tensor.pin_memory``
    calls.

    ``vectorized_copies`` is an opt-in, byte-identical fast path: the packed
    host destination views are cached per live row count and each dtype's
    fields are copied by one ``torch._foreach_copy_`` dispatch instead of one
    Python ``Tensor.copy_`` per field.  The H2D transfers and their order are
    unchanged.
    """

    _TEXT_FIELDS = ("text_ids", "text_owner", "text_valid")

    def __init__(self, *, max_rows: int, device: torch.device,
                 vectorized_copies: bool = False) -> None:
        if max_rows <= 0:
            raise ValueError("rl6_pinned_staging_rows_must_be_positive")
        if type(vectorized_copies) is not bool:
            raise ValueError("rl6_vectorized_copies_must_be_boolean")
        self.max_rows = int(max_rows)
        self.device = torch.device(device)
        self.vectorized_copies = vectorized_copies
        self._slots: dict[tuple[int, int], dict[str, Any]] = {}
        self._pending: tuple[Rl6GpuBatch, Any, int, dict[str, Any],
                             list[tuple[Any, list[tuple[Any, str]], int]],
                             dict[str, tuple[int, int]],
                             dict[str, Any]] | None = None
        self.allocations = 0
        self.batches = 0
        self.transfers = 0
        self.host_bytes = 0
        # Python-level copy dispatches.  The opt-in path drops this from one
        # per field to one per dtype, which is the observable hot-path saving.
        self.copy_calls = 0

    @staticmethod
    def _text_shape(batch: Rl6GpuBatch) -> tuple[int, int] | None:
        if batch.text_ids is None:
            return None
        return int(batch.text_ids.shape[0]), int(batch.text_ids.shape[1])

    def _new_slot(self, batch: Rl6GpuBatch,
                  rows: int) -> dict[str, Any]:
        slot: dict[str, Any] = {"rows": rows, "groups": {}, "layout": {},
                                "text": None, "plans": {}}
        grouped: dict[torch.dtype, list[tuple[str, tuple[int, ...], int]]] = {}
        for name, value in batch.__dict__.items():
            if value is None or name in self._TEXT_FIELDS:
                continue
            shape = (rows, *value.shape[1:])
            count = 1
            for extent in shape:
                count *= int(extent)
            grouped.setdefault(value.dtype, []).append((name, shape, count))
        for dtype, fields in grouped.items():
            total = sum(count for _name, _shape, count in fields)
            # Page-locked host memory is only meaningful for a CUDA target;
            # on some hosts pin_memory=True with no CUDA device returns an MPS
            # tensor, which would silently move the "host" buffer off the CPU.
            host = torch.empty(total, dtype=dtype,
                               pin_memory=(self.device.type == "cuda"))
            device = torch.empty(total, dtype=dtype, device=self.device)
            group = {"host": host, "device": device,
                     "fields": tuple(name for name, _shape, _count in fields)}
            for name, _shape, count in fields:
                # Keep only the per-row width; offsets are packed per batch so
                # a smaller later batch transfers only its own bytes.
                slot["layout"][name] = count // rows
            slot["groups"][dtype] = group
            self.host_bytes += host.numel() * host.element_size()
        self.allocations += 1
        return slot

    def _text_slot(self, slot: dict[str, Any], batch: Rl6GpuBatch) -> dict[str, Any]:
        shape = self._text_shape(batch)
        if shape is None:
            return {}
        count, width = shape
        text = slot["text"]
        if text is None or text["capacity"] < count or text["width"] < width:
            capacity = max(count, 0 if text is None else text["capacity"])
            new_width = max(width, 0 if text is None else text["width"])
            text = {"capacity": capacity, "width": new_width,
                    "host": {}, "device": {}}
            for name, value, trailing in (
                    ("text_ids", batch.text_ids, (capacity, new_width)),
                    ("text_owner", batch.text_owner, (capacity,)),
                    ("text_valid", batch.text_valid, (capacity, new_width))):
                if value is None:
                    continue
                host = torch.empty(
                    trailing, dtype=value.dtype,
                    pin_memory=(self.device.type == "cuda"))
                device = torch.empty(trailing, dtype=value.dtype, device=self.device)
                text["host"][name] = host
                text["device"][name] = device
                self.host_bytes += host.numel() * host.element_size()
            slot["text"] = text
            self.allocations += 1
        return text

    def _ensure_slot(self, batch: Rl6GpuBatch) -> tuple[dict[str, Any], int]:
        """Return the shape slot, allocating it on first use or growth."""
        rows = batch.batch_size
        key = (batch.scene_len, batch.action_len)
        slot = self._slots.get(key)
        if slot is None or int(slot["rows"]) < rows:
            slot = self._new_slot(batch, max(self.max_rows, rows))
            self._slots[key] = slot
        for name, value in batch.__dict__.items():
            if value is not None and name not in self._TEXT_FIELDS \
                    and name not in slot["layout"]:
                raise ValueError(f"rl6_staging_field_missing:{name}")
        return slot, rows

    def _host_plan(self, slot: dict[str, Any], batch: Rl6GpuBatch,
                   rows: int) -> tuple[list[tuple[Any, list[tuple[Any, str]], int]],
                                       dict[str, tuple[int, int]]]:
        """Cached per-dtype host destination views for one live row count."""
        plan = slot["plans"].get(rows)
        if plan is not None:
            return plan
        groups: list[tuple[Any, list[tuple[Any, str]], int]] = []
        offsets: dict[str, tuple[int, int]] = {}
        for dtype, group in slot["groups"].items():
            offset = 0
            pairs: list[tuple[Any, str]] = []
            for name in group["fields"]:
                per_row = slot["layout"][name]
                value = getattr(batch, name)
                if value is None:
                    raise ValueError(f"rl6_staging_field_disappeared:{name}")
                count = per_row * rows
                destination = group["host"][offset:offset + count].view(
                    (rows, *value.shape[1:]))
                pairs.append((destination, name))
                offsets[name] = (offset, count)
                offset += count
            groups.append((dtype, pairs, offset))
        plan = (groups, offsets)
        slot["plans"][rows] = plan
        return plan

    def _stage_host(self, batch: Rl6GpuBatch) -> tuple[
            dict[str, Any], int,
            list[tuple[Any, list[tuple[Any, str]], int]],
            dict[str, tuple[int, int]], dict[str, Any]]:
        """Pack one CPU batch into the pinned host blocks (no H2D).

        Returns the slot, live rows, per-dtype destination plan, dense field
        offsets and the text-field host/device views for the following
        transfer.
        """
        slot, rows = self._ensure_slot(batch)
        groups, batch_offsets = self._host_plan(slot, batch, rows)
        use_foreach = self.vectorized_copies and _FOREACH_COPY is not None
        for _dtype, pairs, _used in groups:
            if use_foreach:
                sources: list[Any] = []
                for _destination, name in pairs:
                    value = getattr(batch, name)
                    if value is None:
                        raise ValueError(
                            f"rl6_staging_field_disappeared:{name}")
                    sources.append(value)
                _FOREACH_COPY([destination for destination, _name in pairs],
                              sources)
                self.copy_calls += 1
            else:
                for destination, name in pairs:
                    value = getattr(batch, name)
                    if value is None:
                        raise ValueError(
                            f"rl6_staging_field_disappeared:{name}")
                    destination.copy_(value)
                    self.copy_calls += 1
        text_fields: dict[str, Any] = {}
        for name in self._TEXT_FIELDS:
            value = getattr(batch, name)
            if value is None:
                text_fields[name] = None
                continue
            text = self._text_slot(slot, batch)
            rows_n = int(value.shape[0])
            if value.ndim == 2:
                width_n = int(value.shape[1])
                host_view = text["host"][name][:rows_n, :width_n]
                device_view = text["device"][name][:rows_n, :width_n]
            else:
                host_view = text["host"][name][:rows_n]
                device_view = text["device"][name][:rows_n]
            host_view.copy_(value)
            self.copy_calls += 1
            text_fields[name] = (host_view, device_view)
        return slot, rows, groups, batch_offsets, text_fields

    @staticmethod
    def _selected_shape_batch(batch: Rl6GpuBatch, *, rows: int,
                              widths: Mapping[str, int]) -> _ShapeBatch:
        """A shape-only template for one narrowed row/column selection.

        No tensor (meta or otherwise) is allocated: ``_ShapeBatch`` carries the
        dtype and trailing shape that slot sizing needs, which is the whole
        reason R18+ created ~20 ``device="meta"`` tensors per split half.
        """
        fields: dict[str, _FieldShape | None] = {}
        for name, value in vars(batch).items():
            if value is None:
                fields[name] = None
                continue
            width = int(widths.get(name, value.shape[1] if value.ndim > 1 else 1))
            tail = (width, *value.shape[2:]) if value.ndim > 1 else ()
            fields[name] = _FieldShape(value.dtype, (rows, *tail))
        return _ShapeBatch(fields)

    def fill_selected(self, batch: Rl6GpuBatch, *, index: torch.Tensor,
                      widths: Mapping[str, int]) -> None:
        """Gather selected rows/columns straight into the pinned host slot.

        One ``torch.index_select(..., out=pinned_view)`` per dense field writes
        the final staging bytes directly: there is no full-width reorder and no
        intermediate narrow batch to copy again.  ``transfer`` must follow.
        The pending entry keeps the real ``batch`` so ``transfer`` can build the
        device views from its actual field shapes, not from the shape template.
        """
        if batch.text_ids is not None:
            raise ValueError("rl6_selected_staging_text_fields_not_supported")
        rows = int(index.numel())
        if rows <= 0:
            raise ValueError("rl6_selected_staging_needs_rows")
        shape_batch = self._selected_shape_batch(batch, rows=rows, widths=widths)
        slot, rows = self._ensure_slot(shape_batch)
        groups, batch_offsets = self._host_plan(slot, shape_batch, rows)
        for _dtype, pairs, _used in groups:
            for destination, name in pairs:
                value = getattr(batch, name)
                width = int(widths.get(
                    name, value.shape[1] if value.ndim > 1 else 1))
                narrowed = (value if value.ndim == 1 or width == value.shape[1]
                            else value[:, :width])
                torch.index_select(narrowed, 0, index, out=destination)
                self.copy_calls += 1
        self._pending = (batch, shape_batch, rows, slot, groups, batch_offsets, {})

    def prepare_selected(self, batch: Rl6GpuBatch, *, index: torch.Tensor,
                         widths: Mapping[str, int]) -> Rl6GpuBatch:
        """Gather one narrowed view into staging and return the device batch."""
        self.fill_selected(batch, index=index, widths=widths)
        return self.transfer()

    def prepare(self, batch: Rl6GpuBatch) -> Rl6GpuBatch:
        """Copy one CPU batch into staging and return the device view."""
        slot, rows, groups, batch_offsets, text_fields = self._stage_host(batch)
        device_fields: dict[str, Any] = {}
        for dtype, _pairs, used in groups:
            group = slot["groups"][dtype]
            # One pinned H2D transfer covers every used field of this dtype.
            group["device"][:used].copy_(group["host"][:used], non_blocking=True)
            self.transfers += 1
        for name, (offset, count) in batch_offsets.items():
            value = getattr(batch, name)
            device_field = slot["groups"][value.dtype]["device"]
            device_fields[name] = device_field[offset:offset + count].view(
                (rows, *value.shape[1:]))
        for name, entry in text_fields.items():
            if entry is None:
                device_fields[name] = None
                continue
            _host_view, device_view = entry
            device_view.copy_(_host_view, non_blocking=True)
            self.transfers += 1
            device_fields[name] = device_view
        self.batches += 1
        return replace(batch, **device_fields)

    def fill(self, batch: Rl6GpuBatch) -> None:
        """Copy one CPU batch into the pinned host half of a staged transfer.

        ``transfer`` must follow.  Splitting the two halves lets the opt-in
        double-buffer stager run the host copy for batch N+1 while batch N is
        still on the GPU.  The synchronous ``prepare`` keeps the original
        host-copy/H2D interleaving for the default path.
        """
        slot, rows, groups, batch_offsets, text_fields = self._stage_host(batch)
        self._pending = (batch, batch, rows, slot, groups, batch_offsets,
                         text_fields)

    def transfer(self) -> Rl6GpuBatch:
        """Enqueue the H2D half prepared by :meth:`fill` on the current stream."""
        pending = self._pending
        if pending is None:
            raise RuntimeError("rl6_staging_transfer_without_fill")
        base, batch, rows, slot, groups, batch_offsets, text_fields = pending
        try:
            device_fields: dict[str, Any] = {}
            for dtype, _pairs, used in groups:
                group = slot["groups"][dtype]
                # One pinned H2D transfer covers every used field of this dtype.
                group["device"][:used].copy_(group["host"][:used], non_blocking=True)
                self.transfers += 1
            for name, (offset, count) in batch_offsets.items():
                # ``batch`` is the real batch for the plain fill path and the
                # shape-only template for ``fill_selected``; either way its
                # trailing shapes are the staging slot's narrow field shapes.
                value = getattr(batch, name)
                device_field = slot["groups"][value.dtype]["device"]
                device_fields[name] = device_field[offset:offset + count].view(
                    (rows, *value.shape[1:]))
            for name, entry in text_fields.items():
                if entry is None:
                    device_fields[name] = None
                    continue
                host_view, device_view = entry
                device_view.copy_(host_view, non_blocking=True)
                self.transfers += 1
                device_fields[name] = device_view
        finally:
            self._pending = None
        self.batches += 1
        return replace(base, **device_fields)


@dataclass(slots=True)
class _StagedBatch:
    """One batch whose H2D may still be in flight on the copy stream."""

    batch: Rl6GpuBatch
    device_batch: Rl6GpuBatch
    slot: int
    ready: Any = None
    prefetched: bool = False
    wait_ms: float = 0.0
    released: bool = False
    release_failed: bool = False


@dataclass(slots=True)
class _StagedSplit:
    """The two exclusive staging slots one narrow ``SceneSplit`` batch needs."""

    short: _StagedBatch
    long: _StagedBatch


def _copy_stream_context(stream: Any) -> Any:
    """Context manager for one copy stream; monkeypatched by the CPU tests."""
    return torch.cuda.stream(stream)


def _compute_waits_event(device: torch.device, event: Any) -> None:
    """Order the compute stream after one H2D event."""
    torch.cuda.current_stream(device).wait_event(event)


def _synchronize_compute(device: torch.device) -> None:
    """Best-effort barrier used only when an async staging handle is abandoned."""
    torch.cuda.current_stream(device).synchronize()


class _CurrentComputeStream:
    """Adapter exposing the compute stream's synchronize to the release path.

    ``torch.cuda.current_stream(device)`` is looked up lazily on every call so
    the release-error fallback uses the stream that actually consumed the
    staged inputs, and tests can replace ``_synchronize_compute`` wholesale.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)

    def synchronize(self) -> None:
        _synchronize_compute(self.device)


class _AsyncBatchStaging:
    """Two pinned/device buffer sets driven by a dedicated CUDA copy stream.

    Batch N's H2D is enqueued on ``stream`` while batch N-1 is still being
    replayed on the compute stream.  ``ready`` events order the compute stream
    after each H2D; ``release`` events record when the compute stream has
    consumed an input buffer, so the next transfer into that slot cannot
    overwrite live data.  Host fills never touch the slot being computed.

    With ``stream=None`` (the CPU stand-in) the same double-buffer/refcount
    path runs synchronously; it preserves results and lets shutdown/bad-batch
    tests exercise the lifecycle without a CUDA device.  No benefit is claimed
    on CPU.

    ``buffers`` defaults to two.  A narrow ``SceneSplit`` consumes *two* slots
    per batch (short + long), so the runtime constructs four buffers when
    ``split_scenes`` and ``narrow_split_staging`` are both on: two carry the
    current batch and two the prefetched next one.  A failed release-event
    ``record`` quarantines the slot (``_busy`` stays true) unless a stream
    synchronize proves the GPU no longer reads it; ``report`` exposes both
    counters so the failure can never be silent.
    """

    _BUFFERS = 2

    def __init__(self, *, max_rows: int, device: torch.device,
                 stream: Any | None = None,
                 event_factory: Any | None = None,
                 vectorized_copies: bool = False,
                 buffers: int = _BUFFERS) -> None:
        if max_rows <= 0:
            raise ValueError("rl6_async_staging_rows_must_be_positive")
        if type(vectorized_copies) is not bool:
            raise ValueError("rl6_vectorized_copies_must_be_boolean")
        if type(buffers) is not int or not 2 <= buffers <= 8:
            raise ValueError("rl6_async_staging_buffers_must_be_2_to_8")
        self.device = torch.device(device)
        self._stream = stream
        self.vectorized_copies = vectorized_copies
        self._buffers = [
            _PinnedBatchStaging(max_rows=max_rows, device=self.device,
                                vectorized_copies=vectorized_copies)
            for _ in range(buffers)
        ]
        self.buffers = buffers
        if stream is not None:
            make_event = event_factory or (lambda: torch.cuda.Event())
            self._ready = [make_event() for _ in range(self.buffers)]
            self._release = [make_event() for _ in range(self.buffers)]
        else:
            self._ready = [None] * self.buffers
            self._release = [None] * self.buffers
        self._busy = [False] * self.buffers
        self._current_slot: int | None = None
        self._next_slot = 0
        self.prefetches = 0
        self.prefetch_failures = 0
        self.misses = 0
        self.hits = 0
        self.slot_waits = 0
        self.slot_wait_ms = 0.0
        self.fill_ms = 0.0
        self.wait_ms = 0.0
        # A release event that cannot be recorded leaves the GPU's read horizon
        # unknown.  The slot is quarantined unless a stream synchronize proves
        # the compute is complete; both outcomes are counted and reported.
        self.release_event_errors = 0
        self.release_event_recoveries = 0
        self.release_sync_errors = 0
        self.quarantined_slots: list[int] = []
        self.last_release_error: str | None = None
        self.closed = False

    @property
    def allocations(self) -> int:
        return sum(buffer.allocations for buffer in self._buffers)

    @property
    def copy_calls(self) -> int:
        return sum(buffer.copy_calls for buffer in self._buffers)

    @property
    def batches(self) -> int:
        return sum(buffer.batches for buffer in self._buffers)

    @property
    def transfers(self) -> int:
        return sum(buffer.transfers for buffer in self._buffers)

    @property
    def host_bytes(self) -> int:
        return sum(buffer.host_bytes for buffer in self._buffers)

    def _acquire_slot(self) -> int:
        if self.closed:
            raise RuntimeError("rl6_async_staging_closed")
        for offset in range(self.buffers):
            slot = (self._next_slot + offset) % self.buffers
            if slot == self._current_slot or self._busy[slot]:
                continue
            event = self._release[slot]
            if event is not None:
                started = time.perf_counter()
                if not event.query():
                    self.slot_waits += 1
                    event.synchronize()
                    self.slot_wait_ms += (
                        time.perf_counter() - started) * 1000.0
            self._busy[slot] = True
            self._next_slot = (slot + 1) % self.buffers
            return slot
        raise RuntimeError("rl6_async_staging_no_free_slot")

    def _stage(self, batch: Rl6GpuBatch, *, prefetched: bool,
               count: bool = True,
               fill: Any | None = None) -> _StagedBatch:
        slot = self._acquire_slot()
        buffer = self._buffers[slot]
        started = time.perf_counter()
        try:
            # fill() grows the slot's device storage as well as packing host
            # fields. Allocate on the copy stream, so its first use is ordered
            # even if the caching allocator returns a previously used block.
            context = (contextlib.nullcontext() if self._stream is None
                       else _copy_stream_context(self._stream))
            with context:
                if fill is None:
                    buffer.fill(batch)
                else:
                    fill(buffer)
                self.fill_ms += (time.perf_counter() - started) * 1000.0
                device_batch = buffer.transfer()
                ready = self._ready[slot]
                if ready is not None:
                    ready.record()
        except BaseException:
            # A partially filled slot may also have partially enqueued H2D.
            # Mark copy-stream completion before releasing it for reuse.  If
            # that record fails the read horizon is unknown: quarantine the
            # slot (``_busy`` stays true) unless the copy stream synchronizes,
            # so a later transfer can never overwrite bytes a copy still reads.
            released = True
            if self._stream is not None:
                try:
                    self._release[slot].record(self._stream)
                except Exception as release_error:  # noqa: BLE001
                    self.release_event_errors += 1
                    self.last_release_error = (
                        f"{type(release_error).__name__}:"
                        f"{str(release_error)[:200]}")
                    released = self._sync_stream_after_release_error(
                        self._stream)
            if released:
                self._busy[slot] = False
            else:
                if slot not in self.quarantined_slots:
                    self.quarantined_slots.append(slot)
            # Always surface the original staging failure, not the release one.
            raise
        staged = _StagedBatch(batch=batch, device_batch=device_batch,
                              slot=slot, ready=self._ready[slot],
                              prefetched=prefetched)
        if count:
            if prefetched:
                self.prefetches += 1
            else:
                self.misses += 1
        return staged

    def stage(self, batch: Rl6GpuBatch) -> _StagedBatch:
        """Stage the batch that is about to be computed (a prefetch miss)."""
        return self._stage(batch, prefetched=False)

    def prefetch(self, batch: Rl6GpuBatch) -> _StagedBatch:
        """Stage the next batch while the current one is on the GPU."""
        try:
            return self._stage(batch, prefetched=True)
        except BaseException:
            self.prefetch_failures += 1
            raise

    def _sync_stream_after_release_error(self, stream: Any) -> bool:
        """Establish a known read horizon after a failed event record.

        Returns ``True`` when a synchronize completed (the slot is safe to
        reuse) and ``False`` when even that failed (the slot stays quarantined).
        """
        try:
            stream.synchronize()
        except Exception as sync_error:  # noqa: BLE001 - quarantine is the fallback
            self.release_sync_errors += 1
            self.last_release_error = (
                f"{self.last_release_error or 'record_failed'};"
                f"sync:{type(sync_error).__name__}:{str(sync_error)[:160]}")
            return False
        self.release_event_recoveries += 1
        return True

    def _stage_pair(self, short: Rl6GpuBatch, long: Rl6GpuBatch, *,
                    prefetched: bool) -> _StagedSplit:
        """Stage both halves or release the first half when the second fails."""
        first = self._stage(short, prefetched=prefetched, count=False)
        try:
            second = self._stage(long, prefetched=prefetched, count=False)
        except BaseException:
            # Never leak the already-acquired short slot when the long half
            # cannot be staged (allocation failure, closed stager, ...).
            self.abandon(first)
            raise
        return _StagedSplit(short=first, long=second)

    def _stage_selected(self, batch: Rl6GpuBatch, *,
                        index: torch.Tensor, widths: Mapping[str, int],
                        prefetched: bool, count: bool = True) -> _StagedBatch:
        return self._stage(
            batch, prefetched=prefetched, count=count,
            fill=lambda buffer: buffer.fill_selected(
                batch, index=index, widths=widths))

    def stage_split_selected(self, batch: Rl6GpuBatch, *,
                             short_index: torch.Tensor,
                             short_widths: Mapping[str, int],
                             long_index: torch.Tensor,
                             long_widths: Mapping[str, int],
                             prefetched: bool = False) -> _StagedSplit:
        """Gather both split halves straight into two exclusive slots."""
        first = self._stage_selected(
            batch, index=short_index, widths=short_widths,
            prefetched=prefetched, count=False)
        try:
            second = self._stage_selected(
                batch, index=long_index, widths=long_widths,
                prefetched=prefetched, count=False)
        except BaseException:
            self.abandon(first)
            raise
        pair = _StagedSplit(short=first, long=second)
        if prefetched:
            self.prefetches += 1
        else:
            self.misses += 1
        return pair

    def prefetch_split_selected(self, batch: Rl6GpuBatch, *,
                                short_index: torch.Tensor,
                                short_widths: Mapping[str, int],
                                long_index: torch.Tensor,
                                long_widths: Mapping[str, int]) -> _StagedSplit:
        """Prefetch both selected halves while the current batch is on the GPU."""
        try:
            return self.stage_split_selected(
                batch, short_index=short_index, short_widths=short_widths,
                long_index=long_index, long_widths=long_widths, prefetched=True)
        except BaseException:
            self.prefetch_failures += 1
            raise

    def stage_split(self, short: Rl6GpuBatch,
                    long: Rl6GpuBatch) -> _StagedSplit:
        """Stage a narrow ``SceneSplit`` batch into two exclusive slots."""
        pair = self._stage_pair(short, long, prefetched=False)
        # One logical batch owns two slots; report one miss/one batch.
        self.misses += 1
        return pair

    def prefetch_split(self, short: Rl6GpuBatch,
                       long: Rl6GpuBatch) -> _StagedSplit:
        """Stage the next split batch while the current one is on the GPU."""
        try:
            pair = self._stage_pair(short, long, prefetched=True)
        except BaseException:
            self.prefetch_failures += 1
            raise
        self.prefetches += 1
        return pair

    def _wait_one(self, staged: _StagedBatch, *, count: bool) -> Rl6GpuBatch:
        if staged.released:
            raise RuntimeError("rl6_async_staging_wait_after_release")
        self._current_slot = staged.slot
        started = time.perf_counter()
        if staged.ready is not None:
            _compute_waits_event(self.device, staged.ready)
        staged.wait_ms = (time.perf_counter() - started) * 1000.0
        self.wait_ms += staged.wait_ms
        if count and staged.prefetched:
            self.hits += 1
        return staged.device_batch

    def wait(self, staged: _StagedBatch | _StagedSplit) -> Any:
        """Enqueue compute's dependency and return the staged tensor view."""
        if isinstance(staged, _StagedSplit):
            return self.wait_split(staged)
        return self._wait_one(staged, count=True)

    def wait_split(self, staged: _StagedSplit
                   ) -> tuple[Rl6GpuBatch, Rl6GpuBatch]:
        """Wait both split slots; the tuple is ``(short, long)``."""
        short = self._wait_one(staged.short, count=False)
        long = self._wait_one(staged.long, count=False)
        if staged.short.prefetched:
            self.hits += 1
        return short, long

    def release(self, staged: _StagedBatch | _StagedSplit) -> bool:
        """Mark a consumed slot reusable once its compute work has been read.

        Returns ``False`` when a failed release-event record could not be
        recovered by a synchronize; the slot then stays busy (quarantined) and
        must never be handed to a new transfer again.
        """
        if isinstance(staged, _StagedSplit):
            # Release both even if the first one fails quarantine: the second
            # slot's reader may still be complete and its event recordable.
            short_ok = self.release(staged.short)
            long_ok = self.release(staged.long)
            return short_ok and long_ok
        if staged.released:
            return True
        if staged.release_failed:
            return False
        if self._stream is not None:
            try:
                self._release[staged.slot].record()
            except Exception as release_error:  # noqa: BLE001 - quarantine path
                self.release_event_errors += 1
                self.last_release_error = (
                    f"{type(release_error).__name__}:"
                    f"{str(release_error)[:200]}")
                # Keep ``_busy`` true while the GPU's read horizon is unknown;
                # only a completed synchronize proves the slot can be reused.
                if not self._sync_stream_after_release_error(
                        _CurrentComputeStream(self.device)):
                    staged.release_failed = True
                    if staged.slot not in self.quarantined_slots:
                        self.quarantined_slots.append(staged.slot)
                    return False
        staged.released = True
        self._busy[staged.slot] = False
        if self._current_slot == staged.slot:
            self._current_slot = None
        return True

    def abandon(self, staged: _StagedBatch | _StagedSplit) -> None:
        """Release a slot after an error without leaving a reader in flight."""
        if isinstance(staged, _StagedSplit):
            self.abandon(staged.short)
            self.abandon(staged.long)
            return
        if staged.released:
            return
        if self._stream is not None:
            # An error can arrive after the H2D was enqueued but before the
            # compute stream waited on it, so drain both sides before the slot
            # is offered for reuse.
            if staged.ready is not None:
                with contextlib.suppress(Exception):
                    staged.ready.synchronize()
            with contextlib.suppress(Exception):
                _synchronize_compute(self.device)
        # A quarantined release returns False and deliberately leaves the slot
        # busy; there is nothing safer to do after an error.
        self.release(staged)

    def close(self) -> None:
        self.closed = True
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.synchronize()

    def report(self) -> dict[str, Any]:
        return {
            "async_staging_buffers": self.buffers,
            "async_staging_prefetches": self.prefetches,
            "async_staging_prefetch_failures": self.prefetch_failures,
            "async_staging_hits": self.hits,
            "async_staging_misses": self.misses,
            "async_staging_slot_waits": self.slot_waits,
            "async_staging_slot_wait_ms": self.slot_wait_ms,
            "async_staging_fill_ms": self.fill_ms,
            "async_staging_wait_enqueue_ms": self.wait_ms,
            "async_staging_allocations": self.allocations,
            "async_staging_batches": self.batches,
            "async_staging_transfers": self.transfers,
            "async_staging_host_bytes": self.host_bytes,
            "async_staging_copy_calls": self.copy_calls,
            "staging_release_event_errors": self.release_event_errors,
            "staging_release_event_recoveries": self.release_event_recoveries,
            "staging_release_sync_errors": self.release_sync_errors,
            "staging_quarantined_slots": list(self.quarantined_slots),
            "staging_last_release_error": self.last_release_error,
        }

    def debug_slots(self) -> tuple[bool, ...]:
        """Read-only slot state used by the focused lifecycle tests."""
        return tuple(self._busy)


class _RawFetchReadyEvent:
    """Immediate event used by the CPU stand-in; no asynchronous claim."""

    def record(self, *_args: object, **_kwargs: object) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


def _create_raw_fetch_event(device: torch.device) -> Any:
    """Create the event paired with one async raw-fetch slot.

    Tests replace this function with a gated CPU event; production CUDA uses a
    real event recorded on the same stream as the packed D2H copy.
    """
    if torch.device(device).type == "cuda":
        return torch.cuda.Event()
    return _RawFetchReadyEvent()


@dataclass(slots=True)
class _RawFetchSlot:
    """One exclusively owned pinned/device pair and its completion event."""

    host: torch.Tensor
    device: torch.Tensor
    event: Any
    busy: bool = False
    quarantined: bool = False


@dataclass(slots=True)
class _PendingRawFetch:
    """A submitted D2H whose finalize-side consumer owns one pool slot.

    ``wait`` is the only place that synchronizes the event.  It clones the
    pinned rows before releasing the slot so the next forward can reuse it
    immediately, while CPU scoring always receives private host storage.
    If ``event.synchronize()`` fails, the D2H completion horizon is unknown so
    the slot is quarantined instead of being returned to the pool.
    """

    host: torch.Tensor
    pool: _AsyncRawFetchPool
    slot: _RawFetchSlot
    rows: int
    width: int
    consumed: bool = False
    timing: tuple[tuple[Any, ...], list[Any], int] | None = None

    def wait(self) -> torch.Tensor:
        if self.consumed:
            raise RuntimeError("rl6_async_fetch_already_consumed")
        self.consumed = True
        synced = False
        try:
            self.slot.event.synchronize()
            synced = True
            return self.host.clone()
        finally:
            if synced:
                self.pool.release(self.slot)
            else:
                self.pool.quarantine(self.slot)


class _AsyncRawFetchPool:
    """Bounded exclusive pinned slots for one raw-output width.

    The forward thread submits the single packed D2H and records ``event`` on
    the current (compute) stream; it never synchronizes.  The finalize thread
    waits that event and clones the rows before the slot is released.  Two
    slots let batch N+1 be submitted while batch N's event is still pending;
    a third submission blocks instead of allocating more memory, so pinned
    host and device staging stay bounded by ``2 * max_batch_rows * width``.
    """

    _BUFFERS = 2

    def __init__(self, *, max_rows: int, width: int, device: torch.device,
                 event_factory: Any | None = None) -> None:
        if max_rows <= 0:
            raise ValueError("rl6_async_fetch_rows_must_be_positive")
        if width <= 0:
            raise ValueError("rl6_async_fetch_width_must_be_positive")
        self.max_rows = int(max_rows)
        self.width = int(width)
        self.device = torch.device(device)
        self._condition = threading.Condition()
        self._closed = False
        pinned = self.device.type == "cuda"
        make_event = event_factory or (
            lambda: _create_raw_fetch_event(self.device))
        self._slots = [
            _RawFetchSlot(
                host=torch.empty((self.max_rows, self.width),
                                 dtype=torch.float32, pin_memory=pinned),
                device=torch.empty((self.max_rows, self.width),
                                   dtype=torch.float32, device=self.device),
                event=make_event())
            for _ in range(self._BUFFERS)
        ]
        self.host_bytes = sum(
            slot.host.numel() * slot.host.element_size()
            for slot in self._slots)
        self.batches = 0
        self.waits = 0
        self.wait_ms = 0.0
        self.sync_errors = 0

    def acquire(self) -> _RawFetchSlot:
        waited = False
        started = 0.0
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("rl6_async_fetch_closed")
                if all(slot.quarantined for slot in self._slots):
                    raise RuntimeError("rl6_async_fetch_all_slots_quarantined")
                for slot in self._slots:
                    if not slot.busy and not slot.quarantined:
                        slot.busy = True
                        self.batches += 1
                        if waited:
                            self.waits += 1
                            self.wait_ms += (
                                time.perf_counter() - started) * 1000.0
                        return slot
                if not waited:
                    waited = True
                    started = time.perf_counter()
                # Wake periodically so a concurrent close() is observable even
                # if no finalize handle releases this pool.
                self._condition.wait(timeout=0.1)

    def submit(self, slot: _RawFetchSlot) -> None:
        """Record the completion event after the packed D2H on this stream."""
        slot.event.record()

    def release(self, slot: _RawFetchSlot) -> None:
        with self._condition:
            if not slot.quarantined:
                slot.busy = False
            self._condition.notify()

    def quarantine(self, slot: _RawFetchSlot) -> None:
        """Keep a slot permanently unavailable when its D2H sync failed."""
        with self._condition:
            slot.busy = True
            slot.quarantined = True
            self.sync_errors += 1
            self._condition.notify_all()

    def abandon(self, slot: _RawFetchSlot) -> None:
        """Release a slot after a submission error only if sync succeeds."""
        synced = False
        try:
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            else:
                slot.event.synchronize()
            synced = True
        except Exception:  # noqa: BLE001 - quarantine on unknown D2H horizon
            synced = False
        if synced:
            self.release(slot)
        else:
            self.quarantine(slot)

    def handle(self, slot: _RawFetchSlot, rows: int) -> _PendingRawFetch:
        return _PendingRawFetch(host=slot.host[:rows], pool=self, slot=slot,
                                rows=rows, width=self.width)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for slot in self._slots:
            if slot.busy:
                # A handle may still be queued when close is called from the
                # finalize thread; waiting here makes buffer teardown safe and
                # the later wait() becomes a no-op on an already-complete event.
                with contextlib.suppress(Exception):
                    slot.event.synchronize()
                with self._condition:
                    slot.busy = False

    def debug_slots(self) -> tuple[bool, ...]:
        with self._condition:
            return tuple(slot.busy for slot in self._slots)

    def report(self) -> dict[str, Any]:
        with self._condition:
            return {
                "async_fetch_buffers": len(self._slots),
                "async_fetch_busy": sum(1 for slot in self._slots if slot.busy),
                "async_fetch_batches": self.batches,
                "async_fetch_waits": self.waits,
                "async_fetch_wait_ms": self.wait_ms,
                "async_fetch_host_bytes": self.host_bytes,
                "async_fetch_width": self.width,
                "async_fetch_sync_errors": self.sync_errors,
                "async_fetch_quarantined_slots": sum(
                    1 for slot in self._slots if slot.quarantined),
            }


def _pack_raw_views(output: Any, device: torch.Tensor, *,
                    action_len: int, classes: int,
                    vectorized: bool) -> int:
    """Pack scores | outcome logits | hp into one contiguous device view.

    Returns the number of Python copy dispatches (one per dtype on the
    vectorized path, one per field otherwise).  Both the synchronous and the
    asynchronous fetch paths use this exact helper so their bytes are equal.
    """
    score_view = device[:, :action_len]
    outcome_view = device[:, action_len:action_len + classes]
    hp_view = device[:, action_len + classes]
    if vectorized and _FOREACH_COPY is not None:
        _FOREACH_COPY(
            [score_view, outcome_view, hp_view],
            [output.scores, output.outcome_logits, output.hp])
        return 1
    score_view.copy_(output.scores)
    outcome_view.copy_(output.outcome_logits)
    hp_view.copy_(output.hp)
    return 3


def _model_config(model: Rl6ModelConfig | str | None) -> Rl6ModelConfig:
    if model is None:
        return Rl6ModelConfig.mfast_256()
    if isinstance(model, Rl6ModelConfig):
        return model
    if isinstance(model, str):
        lowered = model.lower()
        if lowered in {"mfast-256", "mfast256"}:
            return Rl6ModelConfig.mfast_256()
        if lowered in {"mfast-192", "mfast192"}:
            return Rl6ModelConfig.mfast_192()
    raise ValueError("rl6_model_must_be_MFast-256_or_MFast-192")


def _normalise_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        raise TypeError("rl6_state_dict_must_be_a_mapping")
    selected: Mapping[str, Any] = state
    for key in ("state_dict", "model_state_dict", "model"):
        nested = selected.get(key)
        if isinstance(nested, Mapping):
            selected = nested
            break
    normalised: dict[str, Any] = {}
    for key, value in selected.items():
        if not isinstance(key, str):
            raise TypeError("rl6_state_dict_keys_must_be_strings")
        name = key[len("module."):] if key.startswith("module.") else key
        normalised[name] = value
    return normalised


def _move_model(model: Rl6MFast, device: torch.device) -> Rl6MFast:
    if device.type == "cuda":
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            model.to(device)
        stream.synchronize()
    else:
        model.to(device)
    return model.eval().requires_grad_(False)


def _atomic_json(path: Path, value: Mapping[str, Any], *,
                 fsync: bool = True) -> None:
    """Write JSON through a same-directory temp file and ``os.replace``.

    ``fsync=False`` keeps the atomic visibility contract (a reader never sees a
    partial file) while dropping the per-page durability barrier on cluster
    shared storage; the caller opts in through ``Rl6InferenceRuntime(shard_fsync)``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8"))
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class Rl6InferenceRuntime:
    """Batched live scorer plus immutable ``ColumnarWirePage`` shard emitter.

    ``async_fetch=True`` is opt-in: the forward thread submits one packed D2H
    plus a completion event and returns without synchronizing, so the next
    batch can be submitted; the finalize thread waits that event before CPU
    scoring.  Two exclusive pinned slots per output width bound the memory.
    The default synchronous path and CPU numerics are unchanged.

    ``split_scenes=True`` (with a compact graph plan) enables the R18+ mixed
    short/wide split; ``narrow_split_staging`` defaults to ``True`` with it and
    gathers only the columns each graph reads straight into staging.  The
    runner shares one CUDA graph pool, and ``compile_mode`` is validated against
    the explicit-capture contract (``reduce-overhead`` is refused).
    """

    def __init__(self, model: Rl6ModelConfig | str | None = None, *,
                 device: str | None = None,
                 vocabulary: Vocabulary | None = None,
                 vocabulary_path: str | os.PathLike[str] | None = None,
                 state_dict: Mapping[str, Any] | None = None,
                 policy_version: int = 0,
                 encoder_sha_u64: int | None = None,
                 max_batch_rows: int = DEFAULT_MAX_BATCH_ROWS,
                 max_wait_ms: float = DEFAULT_MAX_WAIT_MS,
                 batch_aggregation: str = DEFAULT_BATCH_AGGREGATION,
                 aggregation_target_rows: int = DEFAULT_AGGREGATION_TARGET_ROWS,
                 aggregation_max_wait_ms: float = DEFAULT_AGGREGATION_MAX_WAIT_MS,
                 queue_capacity: int | None = None,
                 decoded_queue_capacity: int = 4,
                 cuda_event_every: int = 0,
                 buckets: BucketSpec | None = None,
                 use_cuda_graph: bool = True,
                 use_bf16: bool = True,
                 compile_inference: bool = False,
                 compact_graphs: bool = False,
                 compact_graph_extra_keys: list[list[int]] | None = None,
                 reuse_graph_shapes: bool = False,
                 shape_counters: bool = False,
                 async_staging: bool = False,
                 split_scenes: bool = False,
                 async_fetch: bool = False,
                 compile_mode: str = "default",
                 share_graph_pool: bool = True,
                 narrow_split_staging: bool | None = None,
                 c99_split_decode: bool = True,
                 split_short_entities: int = 31,
                 graph_preset: str = "auto",
                 require_commit_ack: bool = True,
                 commit_ttl_s: float = DEFAULT_COMMIT_TTL_S,
                 max_pending_commits: int = DEFAULT_MAX_PENDING_COMMITS,
                 max_pending_bytes: int = DEFAULT_MAX_PENDING_BYTES,
                 episode_chunk_steps: int = DEFAULT_EPISODE_CHUNK_STEPS,
                 page_pack_rows: int = DEFAULT_PAGE_PACK_ROWS,
                 page_pack_wait_ms: float = DEFAULT_PAGE_PACK_WAIT_MS,
                 shard_fsync: bool = False,
                 sidecar_format: str = "json",
                 writer_queue_pages: int = DEFAULT_WRITER_QUEUE_PAGES,
                 max_episode_buffers: int = DEFAULT_MAX_EPISODE_BUFFERS,
                 shard_dir: str | os.PathLike[str] | None = None,
                 page_prefix: str = "rl6",
                 action_selection: str = "sample",
                 greedy_worker_fraction: float = 0.0,
                 episode_log: str | os.PathLike[str] | None = None,
                 temperature: float = 1.0,
                 seed: int = 0,
                 sampling_seed: int | None = None,
                 request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 simulated_forward_ms: float | None = None,
                 simulated_forward_fixed_ms: float | None = None,
                 start: bool = True,
                 vectorized_copies: bool = False) -> None:
        self.config = _model_config(model)
        if not self.config.strict_fp32_scores:
            raise ValueError("rl6_strict_fp32_action_scores_required")
        if type(require_commit_ack) is not bool:
            raise ValueError("rl6_require_commit_ack_must_be_boolean")
        if type(use_bf16) is not bool:
            raise ValueError("rl6_use_bf16_must_be_boolean")
        if type(compile_inference) is not bool:
            raise ValueError("rl6_compile_inference_must_be_boolean")
        if type(async_staging) is not bool:
            raise ValueError("rl6_async_staging_must_be_boolean")
        if type(async_fetch) is not bool:
            raise ValueError("rl6_async_fetch_must_be_boolean")
        if type(vectorized_copies) is not bool:
            raise ValueError("rl6_vectorized_copies_must_be_boolean")
        if type(compact_graphs) is not bool:
            raise ValueError("rl6_compact_graphs_must_be_boolean")
        if compact_graphs and (not compile_inference or not use_cuda_graph):
            raise ValueError("rl6_compact_graphs_requires_compiled_cuda_graph")
        compile_mode = validate_inference_compile_mode(compile_mode)
        if type(share_graph_pool) is not bool:
            raise ValueError("rl6_share_graph_pool_must_be_boolean")
        if narrow_split_staging is not None \
                and type(narrow_split_staging) is not bool:
            raise ValueError("rl6_narrow_split_staging_must_be_boolean")
        if type(shard_fsync) is not bool:
            raise ValueError("rl6_shard_fsync_must_be_boolean")
        if sidecar_format not in ("json", "bin"):
            raise ValueError("rl6_sidecar_format_must_be_json_or_bin")
        for name, value in (("max_pending_commits", max_pending_commits),
                            ("max_pending_bytes", max_pending_bytes),
                            ("episode_chunk_steps", episode_chunk_steps),
                            ("page_pack_rows", page_pack_rows),
                            ("writer_queue_pages", writer_queue_pages),
                            ("max_episode_buffers", max_episode_buffers)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"rl6_{name}_must_be_positive")
        if isinstance(page_pack_wait_ms, bool) or not isinstance(
                page_pack_wait_ms, (int, float)) \
                or not math.isfinite(page_pack_wait_ms) or page_pack_wait_ms < 0:
            raise ValueError("rl6_page_pack_wait_ms_must_be_non_negative")
        if isinstance(commit_ttl_s, bool) or not isinstance(commit_ttl_s, (int, float)) \
                or not math.isfinite(commit_ttl_s) or commit_ttl_s <= 0:
            raise ValueError("rl6_commit_ttl_s_must_be_positive")
        if type(max_batch_rows) is not int or not 1 <= max_batch_rows <= 4096:
            raise ValueError("rl6_max_batch_rows_must_be_1_to_4096")
        if isinstance(max_wait_ms, bool) or not isinstance(max_wait_ms, (int, float)) \
                or not math.isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("rl6_max_wait_ms_must_be_non_negative")
        if batch_aggregation not in BATCH_AGGREGATION_MODES:
            raise ValueError("rl6_batch_aggregation_must_be_inline_overlap_backlog")
        if type(aggregation_target_rows) is not int or aggregation_target_rows <= 0:
            raise ValueError("rl6_aggregation_target_rows_must_be_positive")
        if isinstance(aggregation_max_wait_ms, bool) or not isinstance(
                aggregation_max_wait_ms, (int, float)) \
                or not math.isfinite(aggregation_max_wait_ms) \
                or aggregation_max_wait_ms < 0:
            raise ValueError("rl6_aggregation_max_wait_ms_must_be_non_negative")
        if queue_capacity is None:
            queue_capacity = max(4096, max_batch_rows * 8)
        if type(queue_capacity) is not int or queue_capacity <= 0:
            raise ValueError("rl6_queue_capacity_must_be_positive")
        if type(decoded_queue_capacity) is not int or decoded_queue_capacity <= 0:
            raise ValueError("rl6_decoded_queue_capacity_must_be_positive")
        if type(request_timeout_s) not in (int, float) or request_timeout_s <= 0:
            raise ValueError("rl6_request_timeout_must_be_positive")
        if simulated_forward_ms is not None:
            if (isinstance(simulated_forward_ms, bool)
                    or not isinstance(simulated_forward_ms, (int, float))
                    or not math.isfinite(simulated_forward_ms)
                    or simulated_forward_ms < 0):
                raise ValueError("rl6_simulated_forward_ms_must_be_non_negative")
            simulated_forward_ms = float(simulated_forward_ms)
        if simulated_forward_fixed_ms is not None:
            if (isinstance(simulated_forward_fixed_ms, bool)
                    or not isinstance(simulated_forward_fixed_ms, (int, float))
                    or not math.isfinite(simulated_forward_fixed_ms)
                    or simulated_forward_fixed_ms < 0):
                raise ValueError(
                    "rl6_simulated_forward_fixed_ms_must_be_non_negative")
            simulated_forward_fixed_ms = float(simulated_forward_fixed_ms)
        if type(max_frame_bytes) is not int or max_frame_bytes <= 0:
            raise ValueError("rl6_max_frame_bytes_must_be_positive")
        if action_selection not in {"sample", "greedy"}:
            raise ValueError("rl6_action_selection_must_be_sample_or_greedy")
        if isinstance(greedy_worker_fraction, bool):
            raise ValueError("rl6_greedy_worker_fraction_must_be_in_0_1")
        greedy_worker_fraction = float(greedy_worker_fraction)
        if not math.isfinite(greedy_worker_fraction) \
                or not 0.0 <= greedy_worker_fraction <= 1.0:
            raise ValueError("rl6_greedy_worker_fraction_must_be_in_0_1")
        if episode_log is not None and not isinstance(
                episode_log, (str, os.PathLike)):
            raise ValueError("rl6_episode_log_must_be_a_path")
        if not require_commit_ack and (
                greedy_worker_fraction > 0.0 or episode_log is not None):
            # Without CommitAck there is no row ownership or terminal event to
            # distinguish the observation arm / episode boundary, so the only
            # safe behaviour is to refuse the configuration.
            raise ValueError("rl6_observation_arm_requires_commit_ack")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) \
                or temperature <= 0:
            raise ValueError("rl6_temperature_must_be_positive")
        if type(policy_version) is not int or policy_version < 0:
            raise ValueError("rl6_policy_version_must_be_non_negative")
        if type(seed) is not int:
            raise ValueError("rl6_seed_must_be_an_integer")
        if sampling_seed is not None and type(sampling_seed) is not int:
            raise ValueError("rl6_sampling_seed_must_be_an_integer")
        if not isinstance(page_prefix, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,29}", page_prefix):
            raise ValueError("rl6_page_prefix_must_be_1_to_30_safe_characters")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if type(split_scenes) is not bool:
            raise ValueError("rl6_split_scenes_must_be_boolean")
        if type(c99_split_decode) is not bool:
            raise ValueError("rl6_c99_split_decode_must_be_boolean")
        if type(split_short_entities) is not int \
                or split_short_entities not in (31, 48):
            raise ValueError("rl6_split_short_entities_must_be_31_or_48")
        self.c99_split_decode = bool(c99_split_decode)
        if split_scenes and (not compact_graphs or buckets != BucketSpec.tight()):
            # R19 allows ``reuse_graph_shapes`` with split scenes: the long half
            # and an unsplit batch may land on a canonical key that is not
            # planned (e.g. (48,32)/(64,32)/(31,32)) and the runner's masked
            # reuse maps it up to a captured larger key with identical math.
            raise ValueError("rl6_split_scenes_requires_tight_compact_distinct_graphs")
        if narrow_split_staging is None:
            narrow_split_staging = bool(split_scenes)
        if narrow_split_staging and not split_scenes:
            raise ValueError("rl6_narrow_split_staging_requires_split_scenes")
        self.narrow_split_staging = bool(narrow_split_staging)
        self.split_scenes = split_scenes
        self.split_short_entities = int(split_short_entities)
        self.buckets = (BucketSpec.tight(short_scenes=True) if split_scenes
                        else buckets or BucketSpec.common())
        if not isinstance(self.buckets, BucketSpec):
            raise ValueError("rl6_buckets_must_be_a_BucketSpec")
        if ((compact_graph_extra_keys or reuse_graph_shapes
             or shape_counters) and not compact_graphs):
            raise ValueError("rl6_graph_options_require_compact_graphs")
        self._reuse_graph_shapes = reuse_graph_shapes
        self._shape_counters = shape_counters
        # ``auto`` selects the R19 preset when split serving also enables
        # masked reuse: that is the R19 production profile (the (48,16) bucket
        # plus reuse for the long-half keys).  Without reuse it stays on the
        # byte-identical R18+ preset; the pre-R18 production set is unchanged
        # when split serving is off.
        resolved_preset = ("r19_compact"
                           if graph_preset == "auto" and split_scenes
                           and reuse_graph_shapes else graph_preset)
        self._graph_preset: CompactGraphPreset = resolve_graph_preset(
            resolved_preset, split_scenes=split_scenes)
        self._compact_plan = None
        self._per_shape_batch_buckets: dict[tuple[int, int], tuple[int, ...]] | None = None
        self._global_batch_buckets: tuple[int, ...] = tuple(sorted(
            set(CudaGraphBucketRunner.DEFAULT_BATCH_BUCKETS)
            | {key[2] for key in (compact_graph_extra_keys or ())
               if len(key) == 3 and type(key[2]) is int and key[2] > 0}))
        if compact_graphs:
            keys = self._graph_preset.planned_keys(
                graphable=self.buckets.graphable,
                max_batch_rows=max_batch_rows,
                extra_keys=compact_graph_extra_keys or ())
            if not keys:
                raise ValueError("rl6_compact_graphs_needs_supported_tight_buckets")
            self._compact_plan = CompactGraphPlan.explicit(keys)
            if self._compact_plan.graph_count > self._graph_preset.max_graphs:
                raise ValueError("rl6_compact_graph_plan_exceeds_graph_budget")
            if any(rows > max_batch_rows for _, _, rows in self._compact_plan.keys):
                raise ValueError("rl6_compact_graph_rows_exceed_max_batch_rows")
            if split_scenes and not any(
                    key[:2] == (self.split_short_entities, 16)
                    for key in self._compact_plan.keys):
                # A split-scene profile without the configured short graph
                # would silently serve every 96-wide batch unsplit.  Fail at
                # construction, not in the logs.
                raise ValueError("rl6_split_scenes_needs_a_short_scene_graph")
            self._per_shape_batch_buckets = (
                self._graph_preset.per_shape_buckets(
                    graphable=self.buckets.graphable,
                    max_batch_rows=max_batch_rows) or None)
        self.max_batch_rows = max_batch_rows
        self.max_wait_s = float(max_wait_ms) / 1000.0
        self.batch_aggregation = batch_aggregation
        self.aggregation_target_rows = min(aggregation_target_rows,
                                           max_batch_rows)
        self.aggregation_max_wait_s = max(self.max_wait_s,
                                          float(aggregation_max_wait_ms) / 1000.0)
        self.queue_capacity = queue_capacity
        self.decoded_queue_capacity = decoded_queue_capacity
        if type(cuda_event_every) is not int or cuda_event_every < 0:
            raise ValueError("rl6_cuda_event_every_must_be_non_negative")
        self.cuda_event_every = cuda_event_every
        self._cuda_event_sequence = 0
        self.request_timeout_s = float(request_timeout_s)
        self.max_frame_bytes = max_frame_bytes
        self.simulated_forward_ms = simulated_forward_ms
        self.simulated_forward_fixed_ms = simulated_forward_fixed_ms
        self.action_selection = action_selection
        self.greedy_worker_fraction = greedy_worker_fraction
        self.episode_log_path = (None if episode_log is None
                                 else Path(episode_log))
        self.temperature = float(temperature)
        self.seed = seed
        # Model construction stays on ``seed`` (identical initial weights across
        # workers); only the categorical draw is namespaced per worker so two
        # services do not replay the exact same uniform sequence.
        self.sampling_seed = seed if sampling_seed is None else sampling_seed
        self.policy_version = int(policy_version)
        self._use_cuda_graph = bool(use_cuda_graph)
        self.use_bf16 = use_bf16
        self.compile_inference = compile_inference
        self.compile_mode = compile_mode
        self.share_graph_pool = share_graph_pool
        self.async_staging = async_staging
        if async_fetch and self.device.type == "cuda" and not async_staging:
            raise ValueError("rl6_async_fetch_requires_async_staging_on_cuda")
        self.async_fetch = async_fetch
        # A narrow split batch owns two exclusive staging slots (short + long);
        # four buffers keep one split batch and its prefetch in flight.  Fixed
        # at construction so the buffer count never depends on which batch
        # happens to be the first split one.
        self._async_staging_buffers = (
            4 if (split_scenes and self.narrow_split_staging) else 2)
        self.vectorized_copies = vectorized_copies
        self.require_commit_ack = require_commit_ack
        self.commit_ttl_s = float(commit_ttl_s)
        self.max_pending_commits = max_pending_commits
        self.max_pending_bytes = max_pending_bytes
        self.episode_chunk_steps = episode_chunk_steps
        self.page_pack_rows = page_pack_rows
        self.page_pack_wait_s = float(page_pack_wait_ms) / 1000.0
        self.shard_fsync = shard_fsync
        self.sidecar_format = sidecar_format
        self.writer_queue_pages = writer_queue_pages
        self.max_episode_buffers = max_episode_buffers

        if vocabulary is not None and vocabulary_path is not None:
            raise ValueError("rl6_vocabulary_or_vocabulary_path_not_both")
        if vocabulary is None:
            path = (Path(vocabulary_path) if vocabulary_path is not None
                    else DEFAULT_VOCABULARY_PATH)
            try:
                vocabulary = Vocabulary.loads(path.read_bytes())
            except (OSError, ValueError) as error:
                raise ValueError(f"rl6_vocabulary_load_failed:{type(error).__name__}") \
                    from error
        if not isinstance(vocabulary, Vocabulary):
            raise TypeError("rl6_vocabulary_must_be_a_Vocabulary")
        if vocabulary.version_token == 0:
            raise ValueError("rl6_vocabulary_version_token_is_zero")
        self.vocabulary = vocabulary
        self.encoder_sha_u64 = (schema.ENCODER_SHA_U64 if encoder_sha_u64 is None
                                else int(encoder_sha_u64))
        if self.encoder_sha_u64 == 0:
            raise ValueError("rl6_encoder_sha_must_be_non_zero")

        # A fresh learner and serving policy must start at the same weights.
        # The model is built on CPU; preserve the caller's random state.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.model = Rl6MFast(self.config)
        if state_dict is not None:
            self.model.load_state_dict(_normalise_state_dict(state_dict), strict=True)
        _move_model(self.model, self.device)
        self.runner = self._new_runner(self.model)

        self.shard_dir = None if shard_dir is None else Path(shard_dir)
        self.page_prefix = page_prefix
        self._run_id = os.urandom(4).hex()
        self._shard_sequence = 0
        self._model_lock = threading.RLock()
        self._pinned_staging: _PinnedBatchStaging | None = None
        self._async_staging: _AsyncBatchStaging | None = None
        # Width-keyed bounded D2H pools; only the forward thread creates them
        # and only finalize handles release their slots.
        self._async_fetch_pools: dict[int, _AsyncRawFetchPool] = {}
        self._async_fetch_pools_lock = threading.Lock()
        # ``(decoded entry, staged handle)`` prefetched by the forward thread.
        # A split batch stages two slots, hence ``_StagedSplit``.  A
        # ``(None, None)`` pair carries the decoded-queue stop sentinel.
        self._staged_next: tuple[_DecodedBatch | None,
                                 _StagedBatch | _StagedSplit | None] | None = None
        self._warmup_report: dict[str, Any] | None = None
        self._protocol_loop: asyncio.AbstractEventLoop | None = None
        self._protocol_deliver: Any = None
        self._protocol_timing_enabled = False
        self._stats_lock = threading.Lock()
        self._receipt_lock = threading.Lock()
        self._step_lock = threading.Lock()
        self._episode_steps: dict[int, int] = {}
        self._greedy_cache: dict[int, bool] = {}
        self._closed_lock = threading.Lock()
        self._receipt_sequence = 0
        self._probe: Rl6GpuBatch | None = None
        self._stopping = threading.Event()
        self._closed = False
        # GC pause telemetry is registered only while this runtime is open and
        # removed in close(), so pytest never accumulates stale callbacks.
        self._gc_lock = threading.Lock()
        self._gc_collections = 0
        self._gc_pause_ms = 0.0
        self._gc_max_pause_ms = 0.0
        self._gc_started_ns: int | None = None
        self._gc_callback = self._gc_pause_callback
        self._gc_callback_registered = False
        self._queue: queue.Queue[_PendingRow] = queue.Queue(maxsize=queue_capacity)
        # Keep R15's four slots by default.  A local closed loop showed that
        # shrinking this to one moves the same wait into the producer's put
        # (frame_to_write and rows/s stayed flat), so capacity is an
        # experiment/AB knob, not a throughput fix by itself.
        self._decoded_queue: queue.Queue[_DecodedBatch | None] = _StampedQueue(
            maxsize=decoded_queue_capacity)
        self._pending_lock = threading.RLock()
        self._episode_lock = threading.RLock()
        self._pending_commits: OrderedDict[int, _PendingCommit] = OrderedDict()
        self._pending_bytes = 0
        self._episode_buffers: OrderedDict[str, _EpisodeBuffer] = OrderedDict()
        # After a forced flush drops an unanchored tail, later rows of the same
        # native episode continue under a fresh trajectory segment.  Without
        # this, dropping step t makes the assembled steps t+1.. non-contiguous
        # for Rl6ShardDataset.
        self._episode_segments: dict[str, dict[str, Any]] = {}
        self._segment_sequence = 0
        self._writer_queue: queue.Queue[_PageJob | str | None] = queue.Queue(
            maxsize=writer_queue_pages)
        self._writer_error: BaseException | None = None
        self._raw_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Python-level output-pack dispatches: 1 on the vectorized CUDA path,
        # 3 on the default path.  Live runs compare this with batch counts.
        self._raw_pack_calls = 0
        # Host-side [11, 53] float64 copy for the per-CommitAck ascension
        # correction: the ack path must never construct a torch tensor.
        self._reward_table_np = np.asarray(
            outcome_reward_table(dtype=torch.float64), dtype=np.float64)
        self._stats: dict[str, Any] = {
            "requests": 0,
            "rows": 0,
            "rows_forwarded": 0,
            "rows_refused": 0,
            "batches": 0,
            "collect_batches": 0,
            "collect_ms": 0.0,
            "collect_backlog_ms": 0.0,
            "aggregation_extended_batches": 0,
            "aggregation_extra_wait_ms": 0.0,
            "batch_aggregation": self.batch_aggregation,
            "decode_ms": 0.0,
            "decide_queue_rows": 0,
            "decide_queue_ms": 0.0,
            "decode_backlog_ms": 0.0,
            "decoded_queue_ms": 0.0,
            "decoded_queue_rows": 0,
            "decoded_queue_max_depth": 0,
            "forward_ms": 0.0,
            "model_lock_wait_ms": 0.0,
            "staging_ms": 0.0,
            "staging_wait_enqueue_ms": 0.0,
            "prefetch_ms": 0.0,
            "async_staging": bool(async_staging),
            "async_staging_active": False,
            "async_fetch": bool(async_fetch),
            "async_fetch_active": False,
            # Always present so a stats snapshot can distinguish "zero" from
            # "field not collected" even before the first async D2H.
            "async_fetch_waits": 0,
            "async_fetch_wait_ms": 0.0,
            "async_fetch_max_wait_ms": 0.0,
            "async_fetch_widths": [],
            "async_fetch_by_width": {},
            "staging_release_event_errors": 0,
            "staging_release_event_recoveries": 0,
            "staging_release_sync_errors": 0,
            "staging_quarantined_slots": [],
            "staging_last_release_error": None,
            "split_scenes": split_scenes,
            "narrow_split_staging": bool(narrow_split_staging),
            "split_short_entities": self.split_short_entities,
            "scene_split_batches": 0,
            "scene_split_short_rows": 0,
            "native_split_batches": 0,
            "share_graph_pool": bool(share_graph_pool),
            "compile_mode": compile_mode,
            "graph_preset": self._graph_preset.name,
            "vectorized_copies": bool(vectorized_copies),
            "async_staging_bad_batches": 0,
            "finalize_ms": 0.0,
            "finalize_backlog_ms": 0.0,
            "finalize_queue_ms": 0.0,
            "finalize_queue_rows": 0,
            "finalize_queue_max_depth": 0,
            "score_ms": 0.0,
            "writer_put_wait_ms": 0.0,
            "writer_queue_ms": 0.0,
            "writer_queue_pages": 0,
            "writer_write_ms": 0.0,
            "writer_pages": 0,
            "writer_max_queue_ms": 0.0,
            "writer_max_write_ms": 0.0,
            "gpu_event_errors": 0,
            "gpu_event_sampled_batches": 0,
            "pages_flushed": 0,
            "wire_bytes": 0,
            "queue_wait_ms": 0.0,
            "max_queue_depth": 0,
            "reloads": 0,
            "last_reload_parity": None,
            "reload_graph_captures": 0,
            "reload_graph_replays": 0,
            "warmup_graph_captures": 0,
            "pinned_staging_allocations": 0,
            "pinned_staging_batches": 0,
            "pinned_staging_copy_calls": 0,
            "raw_pack_calls": 0,
            "commits_acked": 0,
            "greedy_commits_acked": 0,
            "trained_commits_acked": 0,
            "commits_failed": 0,
            "commits_expired": 0,
            "cuda_graph_captures": 0,
            "cuda_graph_replays": 0,
            "cuda_graph_eager_fallbacks": 0,
            "compile_inference": compile_inference,
            "compile_inference_active": False,
            "compile_inference_error": None,
            "compile_fallback_reason": None,
            "commits_dropped_shutdown": 0,
            "commits_dropped": 0,
            "commit_failures": {},
            "episode_gaps": 0,
            "unanchored_tail_rows_dropped": 0,
            "page_write_failures": 0,
            "flush_error": None,
            "refused": {},
            "greedy_rows_forwarded": 0,
            "greedy_commits": 0,
            "episode_log_rows": 0,
            "episode_log_errors": 0,
            "episode_log_dropped": 0,
        }
        self._stats["compile_inference_active"] = bool(self.runner.compiled)
        self._stats["compile_inference_error"] = self.runner.compile_error
        self._stats["compile_fallback_reason"] = self.runner.compile_fallback_reason
        self._episode_log_queue: queue.Queue[dict[str, Any] | None] | None = None
        self._episode_log_thread: threading.Thread | None = None
        self._episode_log_error: BaseException | None = None
        if self.episode_log_path is not None:
            self.episode_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._episode_log_queue = queue.Queue(maxsize=16384)
            self._episode_log_thread = threading.Thread(
                target=self._episode_log_loop, daemon=True,
                name="rl6-episode-log")
            self._episode_log_thread.start()
        self._thread: threading.Thread | None = None
        self._collect_thread: threading.Thread | None = None
        self._forward_thread: threading.Thread | None = None
        self._gpu_ready = threading.Event()
        self._gpu_ready.set()
        self._collect_queue: queue.Queue[list[_PendingRow] | None] = queue.Queue(
            maxsize=2)
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="rl6-shard-writer")
        self._writer_thread.start()
        self._finalize_queue: queue.Queue[_FinalizeBatch | None] = _StampedQueue(
            maxsize=4)
        self._finalize_thread = threading.Thread(
            target=self._finalize_loop, daemon=True, name="rl6-inference-finalize")
        self._finalize_thread.start()
        if start:
            self._forward_thread = threading.Thread(
                target=self._forward_loop, daemon=True, name="rl6-inference-gpu")
            self._forward_thread.start()
            if self.batch_aggregation == "inline":
                self._thread = threading.Thread(
                    target=self._batch_loop_inline, daemon=True,
                    name="rl6-inference-decode")
            else:
                self._collect_thread = threading.Thread(
                    target=self._collect_loop, daemon=True,
                    name="rl6-inference-collect")
                self._collect_thread.start()
                self._thread = threading.Thread(
                    target=self._batch_loop, daemon=True,
                    name="rl6-inference-decode")
            self._thread.start()
        gc.callbacks.append(self._gc_callback)
        self._gc_callback_registered = True

    def _gc_pause_callback(self, phase: str, _info: dict[str, Any]) -> None:
        if phase == "start":
            self._gc_started_ns = time.perf_counter_ns()
        elif phase == "stop":
            started = self._gc_started_ns
            if started is None:
                return
            self._gc_started_ns = None
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            with self._gc_lock:
                self._gc_collections += 1
                self._gc_pause_ms += elapsed_ms
                if elapsed_ms > self._gc_max_pause_ms:
                    self._gc_max_pause_ms = elapsed_ms

    def _unregister_gc_callback(self) -> None:
        if not self._gc_callback_registered:
            return
        self._gc_callback_registered = False
        with contextlib.suppress(ValueError):
            gc.callbacks.remove(self._gc_callback)

    # -- model lifecycle -------------------------------------------------
    def _new_runner(self, model: Rl6MFast) -> CudaGraphBucketRunner:
        return CudaGraphBucketRunner(
            model, self.buckets, device=self.device,
            enabled=self._use_cuda_graph and self.device.type == "cuda",
            max_graphs=len(self._compact_plan.keys) if self._compact_plan else 128,
            # The global list keeps the historical overflow tiers.  Fine R18+
            # row tiers live in ``per_shape_batch_buckets`` so a hot shape
            # cannot change a rarer shape's padded batch size/graph key.
            batch_buckets=self._global_batch_buckets,
            per_shape_batch_buckets=self._per_shape_batch_buckets,
            compact_plan=self._compact_plan,
            reuse_graph_shapes=self._reuse_graph_shapes,
            shape_counters=self._shape_counters,
            use_bf16=self.use_bf16,
            compile_inference=self.compile_inference,
            compile_mode=self.compile_mode,
            share_graph_pool=self.share_graph_pool,
            vectorized_copies=self.vectorized_copies)

    @property
    def strict_fp32_scores(self) -> bool:
        return bool(self.config.strict_fp32_scores)

    def _bucket_parity(self, model: Rl6MFast, runner: CudaGraphBucketRunner,
                       probe: Rl6GpuBatch) -> dict[str, Any]:
        batch = probe.to(self.device)
        replays_before = runner.replays
        compile_active_before = runner.compile_active
        compiled_output: Rl6ForwardOutput | None = None
        with torch.no_grad(), precision_scope(self.device, self.use_bf16):
            key = runner.graph_key(batch)
            eager = model(batch, validate=False)
            if compile_active_before and (runner.compact_plan is None or key is not None):
                # The captured graph holds the compiled callable's kernels.  Run
                # the same compiled forward eagerly so a graph-capture defect is
                # separated from a legitimate Inductor-vs-eager numeric delta.
                compiled_output = runner._forward(batch, validate=False)
            bucketed = runner.run(batch, validate=False, clone=True)
        compile_active = runner.compile_active
        valid = batch.action_valid
        logp_eager = F.log_softmax(eager.scores.float(), dim=-1)
        logp_bucketed = F.log_softmax(bucketed.scores.float(), dim=-1)
        if not bool(torch.isfinite(logp_eager[valid]).all()) or not bool(
                torch.isfinite(logp_bucketed[valid]).all()):
            raise Rl6InferenceError("reload_parity", "non-finite probe logp", fatal=True)
        delta = (logp_eager - logp_bucketed).abs().masked_fill(~valid, 0.0)
        maximum = float(delta.max()) if bool(valid.any()) else 0.0
        greedy_eager = eager.scores.masked_fill(~valid, -torch.inf).argmax(-1)
        greedy_bucketed = bucketed.scores.masked_fill(~valid, -torch.inf).argmax(-1)
        agreement = float((greedy_eager == greedy_bucketed).float().mean())
        compiled_delta: float | None = None
        if compiled_output is not None and compile_active:
            logp_compiled = F.log_softmax(compiled_output.scores.float(), dim=-1)
            if not bool(torch.isfinite(logp_compiled[valid]).all()):
                raise Rl6InferenceError(
                    "reload_parity", "non-finite compiled probe logp", fatal=True)
            # The graph must replay the compiled forward itself, so this stays
            # byte-tight even when the eager-vs-compiled tolerance is loosened.
            compiled_delta = float(
                (logp_compiled - logp_bucketed).abs().masked_fill(~valid, 0.0).max())
            if compiled_delta > LOGPROB_TOLERANCE:
                raise Rl6InferenceError(
                    "reload_parity",
                    f"compiled/graph max|dlogp|={compiled_delta:.3e}", fatal=True)
        # Inductor fuses BF16 operators in a different order than eager BF16.
        # The ninth Friday run measured 1.108e-3, inside the 5e-3 ceiling; that
        # difference must not pin the service to v0.  The action ordering is
        # still checked exactly (agreement == 1.0).
        tolerance = _parity_tolerance(
            compile_active=compile_active, use_bf16=self.use_bf16)
        if maximum > tolerance or agreement < 1.0:
            raise Rl6InferenceError(
                "reload_parity",
                f"eager/bucketed max|dlogp|={maximum:.3e} tolerance={tolerance:.0e} "
                f"agreement={agreement:.4f}",
                fatal=True)
        if key is not None and (key not in runner.graphs
                          or runner.replays <= replays_before):
            # A "passing" parity probe on an eager fallback would silently keep
            # the benchmark's graph path unverified in live serving.  Checking
            # this exact key and this call's replay delta refuses another
            # shape's earlier capture as false evidence.
            raise Rl6InferenceError(
                "cuda_graph_not_replayed",
                f"key={key} present={key in runner.graphs} "
                f"replay_delta={runner.replays - replays_before} "
                f"captures={runner.captures} replays={runner.replays} "
                f"capture_failures={runner.capture_failures}",
                fatal=True)
        return {"max_abs_logp_delta": maximum, "greedy_agreement": agreement,
                "tolerance": tolerance,
                "compiled_graph_max_abs_logp_delta": compiled_delta,
                "compile_active": compile_active,
                "compile_fallback_reason": runner.compile_fallback_reason,
                "graph_key": list(key) if key is not None else None,
                "graph_replay_delta": runner.replays - replays_before,
                "rows": int(valid.shape[0]), "valid_actions": int(valid.sum()),
                "graph_captures": runner.captures, "graph_replays": runner.replays,
                "capture_failures": runner.capture_failures}

    def _force_compile_fallback(self, reason: str) -> str:
        """Disable compilation, drop compiled graphs and expose the reason.

        The caller holds ``_model_lock`` and is about to retry the parity gate
        with the raw model, so a compile-only numeric difference can never keep
        a hot update stuck on the old policy version.
        """
        recorded = self.runner.fallback_to_eager_graphs(reason)
        with self._stats_lock:
            self._stats["compile_inference_active"] = False
            self._stats["compile_inference_error"] = self.runner.compile_error
            self._stats["compile_fallback_reason"] = recorded
        return recorded

    def _validate_state_dict(self, state_dict: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a candidate state dict against the live model, on the host.

        The check is intentionally complete *before* the model lock is taken
        and before a single destination tensor is touched: key set, shape,
        dtype/layout, and finite values must all pass.  A bad publication can
        therefore never leave the serving model half-updated.
        """
        normalised = _normalise_state_dict(state_dict)
        current = self.model.state_dict()
        missing = [name for name in current if name not in normalised]
        unexpected = [name for name in normalised if name not in current]
        if missing or unexpected:
            raise Rl6InferenceError(
                "reload_state_dict_keys",
                f"missing={missing[:8]} unexpected={unexpected[:8]}", fatal=True)
        checked: dict[str, Any] = {}
        for name, destination in current.items():
            source = normalised[name]
            if not isinstance(source, torch.Tensor):
                raise Rl6InferenceError(
                    "reload_state_dict_type",
                    f"{name} is {type(source).__name__}, not a tensor", fatal=True)
            if tuple(source.shape) != tuple(destination.shape):
                raise Rl6InferenceError(
                    "reload_state_dict_shape",
                    f"{name}: {tuple(source.shape)} != "
                    f"{tuple(destination.shape)}", fatal=True)
            if source.layout != torch.strided:
                raise Rl6InferenceError(
                    "reload_state_dict_layout",
                    f"{name} is not a dense strided tensor", fatal=True)
            if source.dtype.is_floating_point:
                try:
                    finite = bool(torch.isfinite(source).all())
                except (RuntimeError, TypeError) as error:
                    raise Rl6InferenceError(
                        "reload_state_dict_value",
                        f"{name}: {type(error).__name__}", fatal=True) from error
                if not finite:
                    raise Rl6InferenceError(
                        "reload_state_dict_non_finite",
                        f"{name} contains NaN or Inf", fatal=True)
            checked[name] = source
        return checked

    def _snapshot_state_cpu(self) -> dict[str, torch.Tensor]:
        """A CPU copy of the serving weights for an atomic rollback."""
        return {name: value.detach().to(device="cpu", copy=True)
                for name, value in self.model.state_dict().items()}

    def _copy_state_into_model(self, state: Mapping[str, Any], *,
                               device: torch.device | str | None = None) -> None:
        """Copy every parameter/buffer in place; object identity is preserved."""
        target_device = self.device if device is None else torch.device(device)
        with torch.no_grad():
            for name, destination in self.model.state_dict().items():
                destination.copy_(state[name].to(device=target_device,
                                                 dtype=destination.dtype))

    def _install_weights(self, state_dict: Mapping[str, Any],
                         policy_version: int) -> dict[str, Any]:
        """Install one validated state dict **in place**; never rebuild graphs.

        The live ``Rl6MFast`` and its ``CudaGraphBucketRunner`` are retained for
        the life of the runtime.  A host-side validation gates every byte before
        the model lock; a CPU snapshot is taken before the in-place copy so a
        parity failure can restore the previous weights atomically.  No
        replacement module, runner, CUDA context or captured graph is created.
        """
        checked = self._validate_state_dict(state_dict)
        parity: dict[str, Any] | None = None
        compile_fallback_reason: str | None = None
        # CUDA graph replay, in-place weight copies and capture all share the
        # same context and must be serialized.
        with self._model_lock:
            runner = self.runner
            captures_before = runner.captures
            replays_before = runner.replays
            backup = self._snapshot_state_cpu()
            try:
                self._copy_state_into_model(checked)
                probe = self._probe
                if probe is not None:
                    try:
                        parity = self._bucket_parity(self.model, runner, probe)
                    except Rl6InferenceError as error:
                        if not runner.compile_active:
                            raise
                        # A compiled forward can legitimately differ from eager
                        # BF16, or its capture can be the only broken path.  The
                        # hot update must not stay pinned on the old version:
                        # drop compilation + compiled graphs and retry once with
                        # the raw model and eager captures.
                        compile_fallback_reason = self._force_compile_fallback(
                            f"{error.code}:{error.detail}"[:320])
                        parity = self._bucket_parity(self.model, runner, probe)
                        parity["compile_fallback_reason"] = compile_fallback_reason
            except BaseException:
                # Restore the exact pre-reload CPU snapshot; graph bindings were
                # never replaced, so this is a complete rollback.
                self._copy_state_into_model(backup)
                raise
            self.policy_version = policy_version
            captures_delta = runner.captures - captures_before
            replays_delta = runner.replays - replays_before
        with self._stats_lock:
            self._stats["reloads"] += 1
            self._stats["last_reload_parity"] = parity
            self._stats["reload_graph_captures"] += captures_delta
            self._stats["reload_graph_replays"] += replays_delta
            self._stats["compile_inference_active"] = bool(runner.compiled)
            self._stats["compile_inference_error"] = runner.compile_error
            self._stats["compile_fallback_reason"] = runner.compile_fallback_reason
        return {"policy_version": policy_version,
                "parity": parity,
                "compile_fallback_reason": compile_fallback_reason,
                "graph_captures": runner.captures,
                "graph_replays": runner.replays,
                "graph_captures_delta": captures_delta,
                "graph_replays_delta": replays_delta,
                "in_place": True}

    def _synthetic_batch(self, rows: int, scene_len: int,
                         action_len: int) -> Rl6GpuBatch:
        """A minimal valid static batch used only to pre-capture graph shapes."""
        config = self.config
        device = self.device
        long = torch.long
        entity_kind = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_def = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_aux_def = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_zone = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_flags = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_nums = torch.zeros((rows, scene_len, config.num_numeric_features),
                                  dtype=torch.float32, device=device)
        entity_num_mask = torch.zeros((rows, scene_len, config.num_numeric_features),
                                      dtype=torch.int8, device=device)
        scene_valid = torch.ones((rows, scene_len), dtype=torch.bool, device=device)
        entity_pos = torch.zeros((rows, scene_len), dtype=long, device=device)
        pos_mask = torch.ones((rows, scene_len), dtype=torch.bool, device=device)
        global_nums = torch.zeros((rows, config.num_global_features),
                                  dtype=torch.float32, device=device)
        global_mask = torch.zeros((rows, config.num_global_features),
                                  dtype=torch.int8, device=device)
        action_kind = torch.zeros((rows, action_len), dtype=long, device=device)
        action_src = torch.full((rows, action_len), -1, dtype=long, device=device)
        action_dst = torch.full((rows, action_len), -1, dtype=long, device=device)
        action_nums = torch.zeros((rows, action_len,
                                   config.num_action_numeric_features),
                                  dtype=torch.float32, device=device)
        action_num_mask = torch.zeros((rows, action_len,
                                       config.num_action_numeric_features),
                                      dtype=torch.int8, device=device)
        action_valid = torch.zeros((rows, action_len), dtype=torch.bool, device=device)
        action_valid[:, 0] = True
        floor = torch.zeros(rows, dtype=long, device=device)
        bosses = torch.zeros(rows, dtype=long, device=device)
        ascension = torch.zeros(rows, dtype=long, device=device)
        return Rl6GpuBatch(
            entity_kind=entity_kind, entity_def=entity_def, entity_aux_def=entity_aux_def,
            entity_zone=entity_zone,
            entity_flags=entity_flags, entity_nums=entity_nums,
            entity_num_mask=entity_num_mask, scene_valid=scene_valid,
            entity_pos=entity_pos, pos_mask=pos_mask, global_nums=global_nums,
            global_mask=global_mask, action_kind=action_kind,
            action_src_idx=action_src, action_dst_idx=action_dst,
            action_nums=action_nums, action_num_mask=action_num_mask,
            action_valid=action_valid, floor=floor, bosses_cleared=bosses,
            ascension=ascension)

    def warmup_graphs(self, shapes: Any = None) -> dict[str, Any]:
        """Pre-capture every supported production tight-bucket graph shape.

        The default covers the five STS2 production shapes
        ``(48,16) (64,16) (96,16) (128,16) (128,32)``; only combinations that
        are graphable under ``self.buckets`` are attempted.  Called by the
        serving entry point before the listener opens so every later weight
        reload replays an existing graph (zero new captures).  On CPU this is a
        no-op returning ``enabled=False``; it never changes runner identity.

        A compile failure during the first capture disables ``compile_inference``
        once, records ``compile_fallback_reason`` and retries eagerly, so a
        broken Inductor kernel cannot wedge startup or later hot updates.

        With a compact plan the exact planned keys are captured (not the
        cross product of shapes and the global row tiers), which is what lets
        ``per_shape_batch_buckets`` add fine hot-shape tiers without warming
        them on every shape.  On CUDA the report carries per-graph
        ``allocated_mib``/``reserved_mib`` deltas, ``capture_ms`` and the
        ``share_graph_pool``/``graph_pool_active`` state so a W=8 VRAM
        regression is attributable to one shape instead of guessed.
        """
        if shapes is None and self._compact_plan is not None:
            shapes = sorted({key[:2] for key in self._compact_plan.keys})
        elif shapes is None:
            # Compiled startup pays cold Inductor compilation per static shape:
            # 5 shapes x 6 batch buckets = 30 cold compiles x 2 workers can
            # exceed ready_timeout_s and inflate VRAM on rare shapes like
            # (128,32).  Pre-warm the hot production core ((64,16), (96,16)) on
            # compiled workers; rare shapes still capture once lazily on first
            # encounter and never recapture across reloads.
            shapes = (((64, 16), (96, 16)) if self.compile_inference
                      else ((48, 16), (64, 16), (96, 16), (128, 16), (128, 32)))
        else:
            shapes = tuple(shapes)
        requested: list[tuple[int, ...]] = []
        for shape in shapes:
            try:
                candidate = tuple(shape)
            except TypeError:
                continue
            requested.append(candidate)
        supported = [shape for shape in requested
                     if len(shape) == 2
                     and all(type(value) is int and value > 0 for value in shape)
                     and self.buckets.graphable(shape[0], shape[1])]
        report: dict[str, Any] = {
            "enabled": bool(self._use_cuda_graph and self.device.type == "cuda"),
            "compile_inference": bool(self.compile_inference),
            "compile_mode": self.compile_mode,
            "compiled": bool(self.runner.compiled),
            "compile_error": self.runner.compile_error,
            "compile_fallback_reason": self.runner.compile_fallback_reason,
            "requested": requested,
            "skipped": [shape for shape in requested if shape not in supported],
            "captured": [], "replayed": [], "failed": [],
            "share_graph_pool": bool(self.runner.share_graph_pool),
            "graph_pool_active": self.runner._graph_pool is not None,
            "graph_pool_error": self.runner.graph_pool_error,
            "graph_preset": self._graph_preset.name,
            "per_shape_batch_buckets": (
                {f"{scene},{action}": list(tiers)
                 for (scene, action), tiers
                 in sorted((self._per_shape_batch_buckets or {}).items())}),
            # Per-graph VRAM telemetry (CUDA only): one record per attempt so a
            # W=8 VRAM regression can be attributed to a shape, not guessed.
            "graph_vram": [],
            "graph_vram_net_mib": None,
            "graph_vram_peak_mib": None,
            "cuda_graph_captures": 0, "cuda_graph_replays": 0,
        }
        targets: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for scene_len, action_len in supported:
            if self._compact_plan is not None:
                candidates = [key for key in self._compact_plan.keys
                              if key[0] == scene_len and key[1] == action_len
                              and key[2] <= self.max_batch_rows]
            else:
                candidates = [(scene_len, action_len, rows)
                              for rows in self.runner.row_tiers_for(
                                  (scene_len, action_len))
                              if rows <= self.max_batch_rows]
            for key in candidates:
                if key not in seen:
                    targets.append(key)
                    seen.add(key)
        if not report["enabled"]:
            self._warmup_report = report
            return report
        # Every inference capture must run without autograd: the runner's
        # graph_key() refuses a grad-enabled batch, and a production startup is
        # not otherwise inside no_grad.  Without this the first capture raised
        # rl6_batch_not_graphable, disabled torch.compile and left both workers
        # on the uncompiled path (ninth-round inference-stats-0.json).
        with self._model_lock, torch.no_grad():
            runner = self.runner
            captures_before = runner.captures
            replays_before = runner.replays
            self._reset_cuda_peak_memory()
            memory_start = self._cuda_memory_mib()
            peak_allocated = memory_start[0] if memory_start is not None else None
            peak_reserved = memory_start[1] if memory_start is not None else None
            for scene_len, action_len, rows in targets:
                key = (scene_len, action_len, rows)
                before = runner.captures
                memory_before = self._cuda_memory_mib()
                capture_started = time.perf_counter()
                failure: str | None = None
                try:
                    batch = self._synthetic_batch(rows, scene_len, action_len)
                    if self._pinned_staging is not None:
                        self._pinned_staging.prepare(batch)
                    runner.capture(batch)
                except BaseException as error:  # noqa: BLE001 - warmup is best effort
                    if self._compact_plan is not None:
                        raise
                    if runner.compile_active and not report.get(
                            "compile_fallback_reason"):
                        report["compile_fallback_reason"] = (
                            self._force_compile_fallback(
                                f"warmup_capture:{type(error).__name__}:"
                                f"{str(error)[:200]}"))
                        try:
                            batch = self._synthetic_batch(
                                rows, scene_len, action_len)
                            if self._pinned_staging is not None:
                                self._pinned_staging.prepare(batch)
                            runner.capture(batch)
                        except BaseException as retry_error:  # noqa: BLE001
                            failure = (f"{type(retry_error).__name__}:"
                                       f"{str(retry_error)[:160]}")
                    else:
                        failure = f"{type(error).__name__}:{str(error)[:160]}"
                    if failure is not None:
                        report["failed"].append([scene_len, action_len, rows,
                                                 failure])
                        memory_after = self._cuda_memory_mib()
                        report["graph_vram"].append(
                            self._graph_vram_record(
                                key, memory_before, memory_after,
                                time.perf_counter() - capture_started,
                                captured=False, error=failure))
                        continue
                memory_after = self._cuda_memory_mib()
                if memory_after is not None:
                    peak_allocated = max(peak_allocated or 0.0, memory_after[0])
                    peak_reserved = max(peak_reserved or 0.0, memory_after[1])
                report["graph_vram"].append(
                    self._graph_vram_record(
                        key, memory_before, memory_after,
                        time.perf_counter() - capture_started,
                        captured=runner.captures > before, error=None))
                captured_now = runner.captures > before
                if self._compact_plan is not None and captured_now \
                        and self._probe is None:
                    # Use a captured shape at reload. A real request may
                    # first arrive in the intentionally eager tail.
                    probe = batch.to("cpu")
                    probe.action_valid[:, :2] = True
                    probe.action_kind[:, 1] = 1
                    self._probe = probe
                if captured_now:
                    report["captured"].append(list(key))
                else:
                    report["replayed"].append(list(key))
            memory_end = self._cuda_memory_mib()
            true_peak = self._cuda_peak_memory_mib()
            if true_peak is not None:
                peak_allocated = max(peak_allocated or 0.0, true_peak[0])
                peak_reserved = max(peak_reserved or 0.0, true_peak[1])
            if memory_start is not None and memory_end is not None:
                report["graph_vram_net_mib"] = {
                    "allocated": round(memory_end[0] - memory_start[0], 3),
                    "reserved": round(memory_end[1] - memory_start[1], 3)}
                report["graph_vram_peak_mib"] = {
                    "allocated": round((peak_allocated or 0.0) - memory_start[0], 3),
                    "reserved": round((peak_reserved or 0.0) - memory_start[1], 3)}
                report["cuda_peak_allocated_mib"] = round(peak_allocated or 0.0, 3)
                report["cuda_peak_reserved_mib"] = round(peak_reserved or 0.0, 3)
            report["cuda_graph_captures"] = runner.captures - captures_before
            report["cuda_graph_replays"] = runner.replays - replays_before
            report["total_captures"] = runner.captures
            report["compiled"] = bool(runner.compiled)
            report["compile_error"] = runner.compile_error
            report["compile_fallback_reason"] = (
                report.get("compile_fallback_reason")
                or runner.compile_fallback_reason)
            report["share_graph_pool"] = bool(runner.share_graph_pool)
            report["graph_pool_active"] = runner._graph_pool is not None
            report["graph_pool_error"] = runner.graph_pool_error
            if self._compact_plan is not None:
                # Fail closed if a mid-warmup compile fallback cleared earlier
                # graphs or if the shared graph pool failed to initialise on
                # CUDA: never mark a crippled compact server ready.
                missing_keys = sorted(
                    set(self._compact_plan.keys) - set(runner.graphs.keys()))
                if missing_keys:
                    raise RuntimeError(
                        "rl6_compact_warmup_incomplete:"
                        f"missing={len(missing_keys)}/{self._compact_plan.graph_count} "
                        f"first={missing_keys[0]} "
                        f"compile_fallback={runner.compile_fallback_reason}")
                if self.compile_inference and not runner.compile_active:
                    raise RuntimeError(
                        "rl6_compact_warmup_compile_dropped:"
                        f"{runner.compile_fallback_reason}")
                if (runner.share_graph_pool and self.device.type == "cuda"
                        and torch.cuda.is_available()
                        and runner._graph_pool is None):
                    raise RuntimeError(
                        "rl6_compact_warmup_shared_pool_inactive:"
                        f"{runner.graph_pool_error}")
        self._warmup_report = report
        with self._stats_lock:
            self._stats["warmup_graph_captures"] += report["cuda_graph_captures"]
            self._stats["compile_inference_active"] = bool(runner.compiled)
            self._stats["compile_inference_error"] = runner.compile_error
            self._stats["compile_fallback_reason"] = runner.compile_fallback_reason
            self._stats["share_graph_pool"] = bool(runner.share_graph_pool)
        return report

    def _reset_cuda_peak_memory(self) -> None:
        if self.device.type != "cuda":
            return
        try:
            torch.cuda.reset_peak_memory_stats(self.device)
        except Exception:  # noqa: BLE001 - telemetry must never fail warmup
            return

    def _cuda_peak_memory_mib(self) -> tuple[float, float] | None:
        """True CUDA allocator peak ``(max_allocated_mib, max_reserved_mib)``."""
        if self.device.type != "cuda":
            return None
        try:
            return (
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0),
                torch.cuda.max_memory_reserved(self.device) / (1024.0 * 1024.0))
        except Exception:  # noqa: BLE001 - telemetry must never fail warmup
            return None

    def _cuda_memory_mib(self) -> tuple[float, float] | None:
        """``(allocated_mib, reserved_mib)`` for this process's device, or None."""
        if self.device.type != "cuda":
            return None
        try:
            return (torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0),
                    torch.cuda.memory_reserved(self.device) / (1024.0 * 1024.0))
        except Exception:  # noqa: BLE001 - telemetry must never fail warmup
            return None

    @staticmethod
    def _graph_vram_record(key: tuple[int, int, int],
                           before: tuple[float, float] | None,
                           after: tuple[float, float] | None,
                           seconds: float, *, captured: bool,
                           error: str | None) -> dict[str, Any]:
        """One JSON-safe per-graph capture + VRAM sample (CUDA only has the MiB)."""
        record: dict[str, Any] = {
            "key": list(key),
            "captured": bool(captured),
            "capture_ms": round(seconds * 1000.0, 3),
            "allocated_mib": None,
            "reserved_mib": None,
        }
        if before is not None and after is not None:
            record["allocated_mib"] = round(after[0] - before[0], 3)
            record["reserved_mib"] = round(after[1] - before[1], 3)
        if error is not None:
            record["error"] = error
        return record

    def reload_weights(self, state_dict: Mapping[str, Any],
                       policy_version: int) -> dict[str, Any]:
        """Atomically install new weights and refresh per-version graph bindings.

        The replacement module is built and moved on the side, then an
        eager/bucketed probe (same new weights) must agree within
        ``max|dlogp| <= 1e-4`` (``5e-3`` only for compiled BF16, with exact
        greedy agreement and ``1e-4`` compiled-vs-graph) before the swap.  A
        failure of the compiled path first falls back to eager graphs; only a
        failure there leaves the old model serving with nothing partially bound.
        """
        if type(policy_version) is not int or policy_version <= self.policy_version:
            raise Rl6InferenceError(
                "reload_policy_version",
                "policy_version must increase on a weight reload")
        return self._install_weights(state_dict, policy_version)

    def load_initial_checkpoint(self, checkpoint_path: str | os.PathLike[str], *,
                                use_ema: bool = False) -> dict[str, Any]:
        """Install an evaluation checkpoint before serving starts.

        Unlike a hot reload this also accepts a checkpoint whose version is the
        same as the freshly constructed runtime (for example version 0); the
        file is still contract-validated with ``Rl6Checkpoint.load`` first.
        """
        if type(use_ema) is not bool:
            raise ValueError("rl6_use_ema_must_be_boolean")
        from stpd.rl.rl6_checkpoint import load_checkpoint

        checkpoint = load_checkpoint(checkpoint_path,
                                     expected=self._checkpoint_contract())
        state = checkpoint.ema_state if use_ema else checkpoint.model_state
        report = self._install_weights(state, checkpoint.policy_version)
        report["checkpoint"] = os.fspath(checkpoint_path)
        report["use_ema"] = use_ema
        return report

    # -- published checkpoint hot reload --------------------------------
    def _checkpoint_contract(self) -> Any:
        """The exact contract a published RL6 checkpoint must satisfy."""
        from stpd.rl.rl6_checkpoint import Rl6Contract, arch_for_config

        return Rl6Contract(
            model_arch=arch_for_config(self.config),
            schema_hash_u64=schema.SCHEMA_HASH_U64,
            encoder_sha_u64=self.encoder_sha_u64,
            vocab_digest=self.vocabulary.digest)

    def _install_checkpoint(self, checkpoint: Any, *, use_ema: bool,
                            checkpoint_path: str | os.PathLike[str],
                            source: Mapping[str, Any] | None = None
                            ) -> dict[str, Any]:
        """Swap one already-validated checkpoint; never mutates on refusal."""
        if checkpoint.policy_version <= self.policy_version:
            return {"reloaded": False, "policy_version": self.policy_version}
        previous = self.policy_version
        state = checkpoint.ema_state if use_ema else checkpoint.model_state
        report = self.reload_weights(state, checkpoint.policy_version)
        parity = report.get("parity")
        installed = {"reloaded": True,
                     "policy_version": report["policy_version"],
                     "previous_policy_version": previous,
                     "checkpoint_policy_version": checkpoint.policy_version,
                     "max_abs_logp_delta": (None if parity is None
                                            else parity["max_abs_logp_delta"]),
                     "parity": parity,
                     "compile_fallback_reason": report.get(
                         "compile_fallback_reason"),
                     "graph_captures": report.get("graph_captures", 0),
                     "checkpoint": os.fspath(checkpoint_path),
                     "use_ema": use_ema}
        if source is not None:
            installed["pointer"] = dict(source)
        return installed

    def reload_from_checkpoint(self, checkpoint_path: str | os.PathLike[str], *,
                               use_ema: bool = False) -> dict[str, Any]:
        """Atomically hot-load one checkpoint, refusing any contract mismatch.

        The checkpoint's ``model_arch`` / ``schema_hash_u64`` / ``encoder_sha_u64``
        / ``vocab_digest`` are verified against this runtime *before* the version
        comparison, so a tampered file never reaches the model.  A version that
        does not advance the service is an idempotent no-op; a newer version goes
        through :meth:`reload_weights` and its eager/bucketed parity gate.
        """
        if type(use_ema) is not bool:
            raise ValueError("rl6_use_ema_must_be_boolean")
        from stpd.rl.rl6_checkpoint import load_checkpoint

        checkpoint = load_checkpoint(checkpoint_path,
                                     expected=self._checkpoint_contract())
        return self._install_checkpoint(checkpoint, use_ema=use_ema,
                                        checkpoint_path=checkpoint_path)

    @staticmethod
    def _validate_pointer(record: Mapping[str, Any], expected: Any) -> int:
        """Validate ``latest.json`` identity before any checkpoint is installed."""
        from stpd.rl.rl6_checkpoint import Rl6CheckpointError

        version = record.get("policy_version")
        if type(version) is not int or version < 0:
            raise Rl6CheckpointError("rl6_invalid_policy_version", repr(version))
        if record.get("model_arch") != expected.model_arch:
            raise Rl6CheckpointError(
                "rl6_checkpoint_model_arch_mismatch",
                f"{record.get('model_arch')!r} != {expected.model_arch!r}")
        if record.get("schema_hash_u64") != expected.schema_hash_u64:
            raise Rl6CheckpointError(
                "rl6_checkpoint_schema_hash_mismatch",
                f"{record.get('schema_hash_u64')!r} != {expected.schema_hash_u64}")
        if record.get("encoder_sha_u64") != expected.encoder_sha_u64:
            raise Rl6CheckpointError(
                "rl6_checkpoint_encoder_sha_mismatch",
                f"{record.get('encoder_sha_u64')!r} != {expected.encoder_sha_u64}")
        if record.get("vocab_digest") != expected.vocab_digest:
            raise Rl6CheckpointError(
                "rl6_checkpoint_vocab_digest_mismatch",
                f"{record.get('vocab_digest')!r} != {expected.vocab_digest}")
        digest = record.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise Rl6CheckpointError("rl6_invalid_latest_digest", repr(digest))
        return version

    def reload_from_published(self, publish_dir: str | os.PathLike[str], *,
                              use_ema: bool = False) -> dict[str, Any]:
        """Poll one :class:`Rl6WeightPublisher` root and hot-load a newer version.

        The cheap pointer read runs on every poll; the checkpoint payload is
        decoded only when ``latest.json`` advances.  A missing publication is a
        clean no-op so a service may start before the learner's first publish.
        Version, digest and contract identity are all validated against the
        decoded payload **before** ``self.model``/``self.runner`` are swapped;
        any failure propagates and leaves the serving model untouched.
        """
        if type(use_ema) is not bool:
            raise ValueError("rl6_use_ema_must_be_boolean")
        from stpd.rl.rl6_checkpoint import (
            Rl6CheckpointError,
            Rl6WeightPublisher,
            load_checkpoint,
        )

        publisher = Rl6WeightPublisher(publish_dir)
        latest = publisher.latest(verify=False)
        if latest is None:
            return {"reloaded": False, "policy_version": self.policy_version}
        version = latest.get("policy_version")
        if type(version) is not int or version < 0:
            raise Rl6CheckpointError("rl6_invalid_policy_version", repr(version))
        if version <= self.policy_version:
            return {"reloaded": False, "policy_version": self.policy_version}
        # The pointer is not trusted merely because its version advanced: the
        # verified read re-hashes the payload file and pins its byte size.
        latest = publisher.latest()
        if latest is None:
            return {"reloaded": False, "policy_version": self.policy_version}
        expected = self._checkpoint_contract()
        pointer_version = self._validate_pointer(latest, expected)
        checkpoint_path = publisher.root / str(latest["checkpoint"])
        checkpoint = load_checkpoint(checkpoint_path, expected=expected)
        if checkpoint.policy_version != pointer_version:
            raise Rl6CheckpointError(
                "rl6_latest_version_mismatch",
                f"latest.json says {pointer_version}, checkpoint says "
                f"{checkpoint.policy_version}")
        report = self._install_checkpoint(
            checkpoint, use_ema=use_ema, checkpoint_path=checkpoint_path,
            source=latest)
        report["publish_dir"] = os.fspath(publish_dir)
        return report


    # -- submission ------------------------------------------------------
    def _validate_frame_header(self, frame: bytes) -> tuple[Any, ...]:
        if not isinstance(frame, (bytes, bytearray, memoryview)):
            raise Rl6InferenceError("wire_type", "frame must be bytes-like")
        raw = bytes(frame)
        if not raw:
            raise Rl6InferenceError("wire_empty", "empty frame")
        if len(raw) > self.max_frame_bytes:
            raise Rl6InferenceError(
                "wire_oversized", f"frame is {len(raw)} bytes, limit is "
                f"{self.max_frame_bytes}")
        if len(raw) < wire.HEADER_BYTES:
            raise Rl6InferenceError(
                "wire_truncated", f"need {wire.HEADER_BYTES} header bytes, got {len(raw)}")
        header = wire.HEADER_STRUCT.unpack_from(raw, 0)
        magic, version, header_bytes, table_count, numeric_format, _flags, schema_hash, \
            encoder_sha, vocab_version, _observation, _catalog, payload_bytes, \
            total_bytes, _checksum = header
        if magic != schema.MAGIC:
            raise Rl6InferenceError("wire_magic", "not a P1v3 row")
        if version != schema.FORMAT_VERSION:
            raise Rl6InferenceError("wire_version", f"unsupported P1v3 version {version}")
        if header_bytes != wire.HEADER_BYTES:
            raise Rl6InferenceError(
                "wire_header_size", f"header {header_bytes} != {wire.HEADER_BYTES}")
        if table_count != len(schema.TABLES):
            raise Rl6InferenceError(
                "wire_table_count", f"{table_count} tables != {len(schema.TABLES)}")
        if numeric_format != schema.NUMERIC_FORMAT_ID:
            raise Rl6InferenceError(
                "wire_numeric_format", f"unsupported numeric format {numeric_format}")
        if schema_hash != schema.SCHEMA_HASH_U64:
            raise Rl6InferenceError("wire_schema_hash", "unknown P1v3 schema hash")
        if encoder_sha != self.encoder_sha_u64:
            raise Rl6InferenceError(
                "wire_encoder_sha",
                f"encoder {encoder_sha} != contract {self.encoder_sha_u64}")
        if vocab_version != self.vocabulary.version_token:
            raise Rl6InferenceError(
                "wire_vocabulary",
                f"vocabulary {vocab_version} != frozen {self.vocabulary.version_token}")
        if total_bytes != len(raw):
            raise Rl6InferenceError(
                "wire_length", f"total {total_bytes} != frame {len(raw)}")
        if payload_bytes != len(raw) - wire.HEADER_BYTES:
            raise Rl6InferenceError("wire_length", "payload length mismatch")
        return header

    def submit(self, frame: bytes | bytearray | memoryview, *, snapshot_id: int = 0,
               control_token: int = 0, episode_id: str | None = None,
               step_index: int | None = None, terminal: bool = False,
               reward: float = 0.0, outcome_class: int | None = None,
               connection_id: int = 0,
               timeout_s: float | None = None,
               lightweight: bool = False,
               responder: Any = None,
               timing: Any = None) -> Future[Rl6Decision] | None:
        """Queue one frame and return a future resolved by the batch worker.

        In the default :attr:`require_commit_ack` mode the future resolves with
        the scored action as soon as the forward finishes; the native outcome is
        accepted only through :meth:`acknowledge_commit`, so supplying
        ``terminal`` / ``reward`` / ``outcome_class`` here is refused.  In
        offline scoring mode (``require_commit_ack=False``) those arguments are
        the row's labels: a terminal row must name its explicit 53-class
        ``outcome_class``.
        """
        if self._stopping.is_set() or self._closed:
            raise Rl6InferenceError("runtime_stopped", "runtime is closed", fatal=True)
        if self.require_commit_ack and (terminal or reward != 0.0
                                        or outcome_class is not None):
            raise Rl6InferenceError(
                "commit_ack_required",
                "native terminal/reward/outcome_class must arrive in a CommitAck")
        try:
            self._validate_frame_header(frame)
        except Rl6InferenceError as error:
            self._count_refusal(error.code)
            raise
        if type(snapshot_id) is not int or not 0 <= snapshot_id < 1 << 64:
            raise Rl6InferenceError("snapshot_id", "snapshot id must be a uint64")
        if type(control_token) is not int or not 0 <= control_token < 1 << 64:
            raise Rl6InferenceError("control_token", "control token must be a uint64")
        if step_index is not None and (type(step_index) is not int or step_index < 0):
            raise Rl6InferenceError("step_index", "step index must be non-negative")
        if type(connection_id) is not int or connection_id < 0:
            raise Rl6InferenceError(
                "connection_id", "connection id must be a non-negative integer")
        if type(terminal) is not bool:
            raise Rl6InferenceError("terminal", "terminal must be a boolean")
        if type(reward) not in (int, float) or not math.isfinite(float(reward)):
            raise Rl6InferenceError("reward", "reward must be finite")
        if outcome_class is not None and (type(outcome_class) is not int
                                          or outcome_class < 0):
            raise Rl6InferenceError(
                "outcome_class", "outcome class must be a non-negative integer")
        if terminal and outcome_class is None:
            raise Rl6InferenceError(
                "terminal_outcome_class",
                "a terminal row must name its explicit outcome class")
        if episode_id is None:
            # DHR1 carries no game id.  The control token is the stable lease
            # label available on this wire; snapshot ids advance every step.
            episode = f"control-{control_token:016x}"
            step = self._next_step(control_token) if step_index is None else step_index
        elif not isinstance(episode_id, str) or not episode_id:
            raise Rl6InferenceError("episode_id", "episode id must be a non-empty string")
        else:
            episode = episode_id
            step = 0 if step_index is None else step_index
        raw = frame if isinstance(frame, bytes) else bytes(frame)
        future: Future[Rl6Decision] | None = (
            None if responder is not None else Future())
        item = _PendingRow(raw, snapshot_id, control_token, episode, step,
                           terminal, float(reward), outcome_class, future,
                           connection_id=connection_id, lightweight=lightweight,
                           responder=responder, timing=timing)
        wait_s = self.request_timeout_s if timeout_s is None else float(timeout_s)
        started = time.perf_counter()
        item.enqueued_at = started
        try:
            self._queue.put(item, timeout=max(0.0, wait_s))
        except queue.Full as error:
            raise Rl6InferenceError(
                "queue_full", f"bounded queue ({self.queue_capacity}) is full",
                fatal=True) from error
        if timing is not None:
            # The row is visibly in the queue only after ``put`` returns.
            timing.enqueue_ns = time.perf_counter_ns()
        with self._stats_lock:
            self._stats["requests"] += 1
            self._stats["wire_bytes"] += len(raw)
            self._stats["queue_wait_ms"] += (time.perf_counter() - started) * 1000.0
            self._stats["max_queue_depth"] = max(self._stats["max_queue_depth"],
                                                 self._queue.qsize())
        return future

    def process(self, frame: bytes | bytearray | memoryview, *,
                snapshot_id: int = 0, control_token: int = 0,
                episode_id: str | None = None, step_index: int | None = None,
                terminal: bool = False, reward: float = 0.0,
                outcome_class: int | None = None, connection_id: int = 0,
                timeout_s: float | None = None) -> Rl6Decision:
        """Blocking convenience wrapper around :meth:`submit`."""
        future = self.submit(frame, snapshot_id=snapshot_id, control_token=control_token,
                             episode_id=episode_id, step_index=step_index,
                             terminal=terminal, reward=reward,
                             outcome_class=outcome_class, connection_id=connection_id,
                             timeout_s=timeout_s)
        try:
            return future.result(timeout=self.request_timeout_s if timeout_s is None
                                 else timeout_s)
        except TimeoutError as error:
            raise Rl6InferenceError("inference_timeout", "no batch result in time") from error

    def handle_request(self, request: Dhr1Request) -> Dhr1Receipt:
        """Serve one ``DHR1`` request; the server calls this off the event loop.

        ``flags & 0x0003 == 1`` is a CommitAck and is finalized here; ``== 0`` is
        the Decide path.  A Decide reply is written as soon as the forward
        returns; no shard I/O runs on this path in commit-ack mode.
        """
        message = request.header.flags & DHR1_MSG_FLAGS_MASK
        if message == DHR1_MSG_COMMIT_ACK:
            return self._handle_commit_ack_request(request)
        if message != DHR1_MSG_DECIDE:
            return Dhr1Receipt(
                DirectReceiptStatus.NotStarted, 0, 0,
                f"dhr1_flags: unsupported message flags {request.header.flags:#06x}")
        try:
            decision = self.process(request.frame, snapshot_id=request.snapshot_id,
                                    control_token=request.control_token,
                                    connection_id=request.connection_id)
        except Rl6InferenceError as error:
            status = (DirectReceiptStatus.EnvCrash if error.fatal
                      else DirectReceiptStatus.NotStarted)
            return Dhr1Receipt(status, 0, 0, self._receipt_detail(error))
        except Exception as error:  # noqa: BLE001 - never leak an unframed failure
            return Dhr1Receipt(
                DirectReceiptStatus.EnvCrash, 0, 0,
                f"inference_failed:{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}")
        return Dhr1Receipt(DirectReceiptStatus.Delivered, decision.action_index,
                           decision.receipt_id, "")

    def _handle_commit_ack_request(self, request: Dhr1Request) -> Dhr1Receipt:
        """Decode one CommitAck request and finalize (or discard) its row."""
        try:
            ack = read_commit_ack(request)
        except Exception as error:  # noqa: BLE001 - malformed ack is a typed refusal
            return Dhr1Receipt(
                DirectReceiptStatus.EnvCrash, 0, 0,
                f"commit_ack_wire:{type(error).__name__}:"
                f"{str(error)[:_ERROR_DETAIL_CHARS]}")
        try:
            self.acknowledge_commit(
                ack, next_snapshot_id=request.snapshot_id,
                control_token=request.control_token,
                next_flags=ack.next_flags,
                connection_id=request.connection_id)
        except Rl6InferenceError as error:
            status = (DirectReceiptStatus.EnvCrash if error.fatal
                      else DirectReceiptStatus.NotStarted)
            return Dhr1Receipt(status, 0, ack.receipt_id, self._receipt_detail(error))
        except Exception as error:  # noqa: BLE001
            return Dhr1Receipt(
                DirectReceiptStatus.EnvCrash, 0, ack.receipt_id,
                f"commit_ack_failed:{type(error).__name__}:"
                f"{str(error)[:_ERROR_DETAIL_CHARS]}")
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, ack.receipt_id, "")

    async def async_handle_request(self, request: Dhr1Request) -> Dhr1Receipt:
        """Async variant for an in-loop ``Dhr1UnixServer`` / ``Dhr1TcpServer`` handler.

        ``CommitAck`` finalisation is an O(1) in-memory map lookup and queue
        push (disk I/O runs on the background shard writer), so running it
        inline avoids queuing 416+ concurrent workers behind Python's default
        32-thread executor.
        """
        message = request.header.flags & DHR1_MSG_FLAGS_MASK
        if message == DHR1_MSG_COMMIT_ACK:
            return self._handle_commit_ack_request(request)
        if message != DHR1_MSG_DECIDE:
            return Dhr1Receipt(
                DirectReceiptStatus.NotStarted, 0, 0,
                f"dhr1_flags: unsupported message flags {request.header.flags:#06x}")
        try:
            future = self.submit(request.frame, snapshot_id=request.snapshot_id,
                                 control_token=request.control_token,
                                 connection_id=request.connection_id, timeout_s=0.0,
                                 lightweight=True)
            decision = await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(future)), self.request_timeout_s)
        except TimeoutError:
            return Dhr1Receipt(DirectReceiptStatus.NotStarted, 0, 0,
                               "inference_timeout: no batch result in time")
        except Rl6InferenceError as error:
            status = (DirectReceiptStatus.EnvCrash if error.fatal
                      else DirectReceiptStatus.NotStarted)
            return Dhr1Receipt(status, 0, 0, self._receipt_detail(error))
        except Exception as error:  # noqa: BLE001
            return Dhr1Receipt(
                DirectReceiptStatus.EnvCrash, 0, 0,
                f"inference_failed:{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}")
        return Dhr1Receipt(DirectReceiptStatus.Delivered, decision.action_index,
                           decision.receipt_id, "")

    def dhr1_fast_attach(self, loop: asyncio.AbstractEventLoop,
                         deliver: Any) -> None:
        """Attach the ``asyncio.Protocol`` server's event loop and batch sink."""
        self._protocol_loop = loop
        self._protocol_deliver = deliver

    def dhr1_enable_timing(self) -> None:
        self._protocol_timing_enabled = True

    def dhr1_fast_decide(self, frame: bytes, *, snapshot_id: int,
                         control_token: int, connection_id: int,
                         responder: Any, timing: Any = None) -> None:
        """Queue one Decide from the zero-coroutine protocol connection."""
        try:
            self.submit(frame, snapshot_id=snapshot_id,
                        control_token=control_token,
                        connection_id=connection_id, timeout_s=0.0,
                        lightweight=True, responder=responder, timing=timing)
        except Rl6InferenceError as error:
            status = (DirectReceiptStatus.EnvCrash if error.fatal
                      else DirectReceiptStatus.NotStarted)
            self._protocol_loop.call_soon_threadsafe(
                self._protocol_deliver,
                [(responder, int(status), 0, 0,
                  self._receipt_detail(error), timing)])
        except Exception as error:  # noqa: BLE001 - fail closed per request
            self._protocol_loop.call_soon_threadsafe(
                self._protocol_deliver,
                [(responder, int(DirectReceiptStatus.EnvCrash), 0, 0,
                  f"inference_failed:{type(error).__name__}:"
                  f"{str(error)[:_ERROR_DETAIL_CHARS]}", timing)])

    def dhr1_fast_commit(self, ack: CommitAckPayload | CommitAckView, *,
                         next_snapshot_id: int, control_token: int,
                         connection_id: int) -> None:
        """Finalize one CommitAck inline on the event-loop thread."""
        self.acknowledge_commit(
            ack, next_snapshot_id=next_snapshot_id,
            control_token=control_token, next_flags=ack.next_flags,
            connection_id=connection_id, _fast=True)

    @staticmethod
    def _receipt_detail(error: Rl6InferenceError) -> str:
        detail = f"{error.code}: {error.detail}" if error.detail else error.code
        return detail[:_ERROR_DETAIL_CHARS]

    # -- native CommitAck finalization ----------------------------------
    def _remember_pending_batch(self, receipt_ids: list[int],
                                items: list[_PendingRow]) -> None:
        """Bind one whole forward batch to its receipts under **one** lock.

        The former per-row helper took ``_pending_lock``, read the clock twice
        and ran the TTL scan 512 times per batch.  The batch arrives from one
        finalize thread with a contiguous receipt range, so one ``monotonic()``
        and one expiry pass are both sufficient and preserve the exact TTL /
        capacity semantics.
        """
        if len(receipt_ids) != len(items):
            raise Rl6InferenceError("internal_receipts", "receipt/row mismatch",
                                    fatal=True)
        now = time.monotonic()
        entries: list[tuple[int, _PendingCommit]] = []
        batch_bytes = 0
        for receipt_id, item in zip(receipt_ids, items, strict=True):
            if item.draft is None:  # pragma: no cover - set by _run_batch first
                raise Rl6InferenceError("internal_draft", "pending row has no draft",
                                        fatal=True)
            entries.append((receipt_id, _PendingCommit(
                frame=item.frame, draft=item.draft, episode_id=item.episode_id,
                step_index=item.step_index, snapshot_id=item.snapshot_id,
                control_token=item.control_token, created=now,
                connection_id=item.connection_id)))
            batch_bytes += len(item.frame)
        with self._pending_lock:
            self._expire_pending_locked(now)
            if len(entries) > self.max_pending_commits:
                # A batch larger than the whole bounded map keeps its newest
                # receipts; the rest can only become unknown/stale acks.
                dropped = len(entries) - self.max_pending_commits
                entries = entries[dropped:]
                batch_bytes = sum(len(entry.frame) for _receipt, entry in entries)
                with self._stats_lock:
                    self._stats["commits_expired"] += dropped
            # Evict once for the whole batch instead of once per row.
            while self._pending_commits and (
                    len(self._pending_commits) + len(entries) > self.max_pending_commits
                    or self._pending_bytes + batch_bytes > self.max_pending_bytes):
                _old_receipt, old = self._pending_commits.popitem(last=False)
                self._pending_bytes -= len(old.frame)
                with self._stats_lock:
                    self._stats["commits_expired"] += 1
            for receipt_id, entry in entries:
                self._pending_commits[receipt_id] = entry
                self._pending_bytes += len(entry.frame)
            # An oversized single batch can still exceed the byte budget.  Keep
            # its newest row (the old per-row loop behaved the same way).
            while (self._pending_bytes > self.max_pending_bytes
                   and len(self._pending_commits) > 1):
                _old_receipt, old = self._pending_commits.popitem(last=False)
                self._pending_bytes -= len(old.frame)
                with self._stats_lock:
                    self._stats["commits_expired"] += 1

    def _remember_pending(self, receipt_id: int, item: _PendingRow) -> None:
        """Compatibility wrapper; the hot path uses the whole-batch method."""
        self._remember_pending_batch([receipt_id], [item])

    def _expire_pending_locked(self, now: float) -> None:
        cutoff = now - self.commit_ttl_s
        expired = 0
        while self._pending_commits:
            _receipt_id, entry = next(iter(self._pending_commits.items()))
            if entry.created > cutoff:
                break
            self._pending_commits.popitem(last=False)
            self._pending_bytes -= len(entry.frame)
            expired += 1
        if expired:
            with self._stats_lock:
                self._stats["commits_expired"] += expired

    def _take_pending(self, receipt_id: int, *,
                      connection_id: int = 0) -> _PendingCommit | None:
        with self._pending_lock:
            self._expire_pending_locked(time.monotonic())
            entry = self._pending_commits.get(receipt_id)
            if entry is None:
                return None
            # A receipt is owned by the connection that produced it.  Refuse a
            # cross-connection ack without consuming the legitimate pending
            # row, so a hijack attempt cannot deny service to its owner.
            if (connection_id and entry.connection_id
                    and entry.connection_id != connection_id):
                raise Rl6InferenceError(
                    "commit_ack_connection_mismatch",
                    f"receipt {receipt_id} belongs to connection "
                    f"{entry.connection_id}, ack arrived on connection "
                    f"{connection_id}")
            self._pending_commits.pop(receipt_id, None)
            self._pending_bytes -= len(entry.frame)
            return entry

    def _count_commit_failure(self, status: DirectReceiptStatus | int) -> None:
        with self._stats_lock:
            self._stats["commits_failed"] += 1
            failures = self._stats["commit_failures"]
            name = (status.name if isinstance(status, DirectReceiptStatus)
                    else DirectReceiptStatus(status).name)
            failures[name] = failures.get(name, 0) + 1

    def _scoped_episode_id(self, episode_id: str) -> str:
        """Namespace a final episode key by the non-default worker page prefix.

        The default ``rl6`` prefix keeps the exact historical id so single-worker
        tests, shards and episode logs stay byte-identical.  ``inf0``/``inf1``
        (W>1) make two services that both start at connection 1 / episode 1
        produce globally unique trajectory ids.  Idempotent so a retried
        finalization cannot double-prefix.
        """
        if self.page_prefix == "rl6":
            return episode_id
        prefix = f"{self.page_prefix}-"
        if episode_id.startswith(prefix):
            return episode_id
        return prefix + episode_id

    def acknowledge_commit(self, ack: CommitAckPayload | CommitAckView, *,
                           next_snapshot_id: int = 0,
                           control_token: int | None = None,
                           next_flags: int | None = None,
                           connection_id: int = 0,
                           _fast: bool = False) -> dict[str, Any] | None:
        """Finalize one ``receipt_id`` from its native CommitAck.

        ``Delivered`` attaches the native outcome, appends the row to its
        per-episode contiguous buffer and queues complete chunks on the
        background shard writer.  Every other status discards the pending row
        and never admits it.  An unknown/stale receipt is a typed refusal.
        """
        if not isinstance(ack, (CommitAckPayload, CommitAckView)):
            raise TypeError("ack must be a CommitAckPayload or CommitAckView")
        if self._stopping.is_set() or self._closed:
            raise Rl6InferenceError("runtime_stopped", "runtime is closed", fatal=True)
        if type(next_snapshot_id) is not int or not 0 <= next_snapshot_id < 1 << 64:
            raise Rl6InferenceError("next_snapshot_id", "must be a uint64")
        if next_flags is not None and (type(next_flags) is not int
                                       or not 0 <= next_flags < 1 << 32):
            raise Rl6InferenceError("next_flags", "must be a uint32")
        if type(connection_id) is not int or connection_id < 0:
            raise Rl6InferenceError(
                "connection_id", "connection id must be a non-negative integer")
        try:
            pending = self._take_pending(ack.receipt_id,
                                         connection_id=connection_id)
        except Rl6InferenceError:
            self._count_commit_failure(ack.commit_status)
            raise
        if pending is None:
            raise Rl6InferenceError(
                "commit_ack_unknown_receipt",
                f"receipt {ack.receipt_id} is not pending",
                fatal=False)
        if (control_token is not None and control_token != 0
                and pending.control_token != control_token):
            self._count_commit_failure(ack.commit_status)
            raise Rl6InferenceError(
                "commit_ack_control_token_mismatch",
                f"receipt {ack.receipt_id} belongs to control "
                f"{pending.control_token}, ack names {control_token}")
        if ack.commit_status != DirectReceiptStatus.Delivered:
            self._count_commit_failure(ack.commit_status)
            return {"accepted": True, "committed": False,
                    "receipt_id": ack.receipt_id,
                    "commit_status": int(ack.commit_status)}
        outcome_classes = self.config.outcome_classes
        if ack.outcome_class >= outcome_classes or ack.ascension > 10:
            self._count_commit_failure(ack.commit_status)
            raise Rl6InferenceError(
                "commit_ack_label",
                f"class {ack.outcome_class}/ascension {ack.ascension} is outside "
                "the RL6 outcome contract")
        # A native ``episode_id`` is worker-local (every C# worker starts at
        # 1).  Scope it by the server-local connection before it can key the
        # shared episode buffer; the direct-call fallback stays byte-for-byte
        # identical for existing unit tests.
        effective_connection = connection_id or pending.connection_id
        token = control_token if control_token not in (None, 0) \
            else pending.control_token
        if ack.episode_id:
            if effective_connection > 0:
                episode_id = (f"c{effective_connection:08x}-"
                              f"ep{ack.episode_id:016x}")
            elif token:
                episode_id = f"t{token:016x}-ep{ack.episode_id:016x}"
            else:
                episode_id = f"episode-{ack.episode_id:016x}"
        else:
            episode_id = pending.episode_id
            if effective_connection > 0:
                prefix = f"c{effective_connection:08x}-"
                if not episode_id.startswith(prefix):
                    episode_id = prefix + episode_id
        # Two inference services each number their connections from 1, and each
        # C# worker numbers its native episodes from 1, so the connection prefix
        # alone still collides across services.  A non-default page prefix
        # (inf0/inf1 on W>1) namespaces every trajectory/episode key, including
        # the terminal episode_log record and all pending/episode-buffer keys.
        episode_id = self._scoped_episode_id(episode_id)
        step_index = int(ack.step_index) if ack.episode_id else (
            ack.step_index if ack.step_index else pending.step_index)
        greedy = self._connection_is_greedy(effective_connection)
        arm = "greedy" if greedy else "control"
        observation_arm = (greedy
                           and (self.greedy_worker_fraction > 0.0
                                or self.shard_dir is None))
        draft = pending.draft
        live_draft = isinstance(draft, _LiveDraft)
        if live_draft:
            if (int(ack.ascension) != int(draft.ascension)
                    and draft.outcome_probs is not None):
                probabilities = np.asarray(draft.outcome_probs, dtype=np.float64)
                draft.value = float(np.dot(
                    probabilities, self._reward_table_np[int(ack.ascension)]))
            # The pending entry was just popped and nothing else references
            # this row, so update it in place with direct attribute stores.
            draft.terminal = bool(ack.terminal)
            draft.reward = float(ack.reward)
            draft.outcome_class = int(ack.outcome_class)
            draft.hp_target = float(ack.hp_target)
            draft.ascension = int(ack.ascension)
            draft.combat = bool(ack.combat)
            draft.problem = bool(int(ack.next_flags) & PROBLEM_SAVE_FLAG)
            draft.save_start = bool(int(ack.next_flags) & SAVE_START_FLAG)
            draft.trajectory_id = episode_id
            draft.step = step_index
            draft.receipt_id = ack.receipt_id
            draft.next_snapshot_id = int(next_snapshot_id)
            draft.next_flags = int(
                ack.next_flags if next_flags is None else next_flags)
            draft.committed = True
            draft.commit_status = int(DirectReceiptStatus.Delivered)
            # The row's own distribution is never a successor.  A real
            # boundary/bootstrap is attached only when a later committed row
            # anchors this one in _flush_episode_locked/_drain_episode_locked.
            draft.boundary_probs = None
            draft.bootstrap_value = None
            draft.connection_id = effective_connection
            draft.arm = arm
        else:
            if (int(ack.ascension) != int(draft.get("ascension", 0))
                    and draft.get("outcome_probs") is not None):
                probabilities = np.asarray(draft["outcome_probs"], dtype=np.float64)
                draft["value"] = float(np.dot(
                    probabilities, self._reward_table_np[int(ack.ascension)]))
            # The pending entry was just popped and nothing else references this
            # draft, so update it in place.  A per-ack ``dict(draft)`` copy plus a
            # 20-key temporary dict is ~5 us/row at 55k acks/s for no benefit.
            draft["terminal"] = ack.terminal
            draft["reward"] = float(ack.reward)
            draft["outcome_class"] = int(ack.outcome_class)
            draft["hp_target"] = float(ack.hp_target)
            draft["hp"] = float(ack.hp_target)
            draft["ascension"] = int(ack.ascension)
            draft["combat"] = bool(ack.combat)
            draft["problem"] = bool(int(ack.next_flags) & PROBLEM_SAVE_FLAG)
            draft["save_start"] = bool(int(ack.next_flags) & SAVE_START_FLAG)
            draft["episode_id"] = episode_id
            draft["trajectory_id"] = episode_id
            draft["step_index"] = step_index
            draft["step"] = step_index
            draft["receipt_id"] = ack.receipt_id
            draft["next_snapshot_id"] = int(next_snapshot_id)
            draft["next_flags"] = int(ack.next_flags if next_flags is None else next_flags)
            draft[RL6_SIDECAR_COMMITTED_FIELD] = True
            draft[RL6_SIDECAR_COMMIT_STATUS_FIELD] = int(DirectReceiptStatus.Delivered)
            draft["boundary_probs"] = None
            draft["bootstrap_value"] = None
            draft["connection_id"] = effective_connection
            draft["arm"] = arm
        terminal_record: dict[str, Any] | None = None
        if ack.terminal:
            flags = int(ack.next_flags)
            terminal_record = {
                "t": time.time(),
                "policy_version": _draft_policy_version(draft),
                "episode_id": episode_id,
                "arm": arm,
                "ascension": int(ack.ascension),
                "outcome_class": int(ack.outcome_class),
                "won": int(ack.outcome_class) == WIN_OUTCOME_CLASS,
                "reward": float(ack.reward),
                "hp": float(ack.hp_target),
                "steps": max(0, int(ack.step_index)) + 1,
                "save_start": bool(flags & SAVE_START_FLAG),
                "problem": bool(flags & PROBLEM_SAVE_FLAG),
            }
        if observation_arm:
            # The 5% observation arm is scoring-only: its rows never enter a
            # PPO shard, preserving one behaviour policy per training batch.
            with self._stats_lock:
                self._stats["commits_acked"] += 1
                self._stats["greedy_commits"] = int(
                    self._stats.get("greedy_commits", 0)) + 1
                self._stats["greedy_commits_acked"] += 1
            if terminal_record is not None:
                self._enqueue_episode(terminal_record)
            if _fast:
                return None
            return {"accepted": True, "committed": True,
                    "receipt_id": ack.receipt_id, "episode_id": episode_id,
                    "step_index": step_index, "terminal": ack.terminal,
                    "arm": arm, "trained": False}
        with self._episode_lock:
            effective_episode = self._resolve_episode_segment_locked(
                episode_id, step_index)
            current = self._episode_buffers.get(effective_episode)
            if (current is not None
                    and current.version != _draft_policy_version(draft)):
                # Close the old policy segment *before* choosing the buffer for
                # this row.  When this arriving row is the exact contiguous
                # step ``t+1`` successor of the old segment's non-terminal tail,
                # anchor and emit the entire old segment with zero tail loss,
                # then publish a fresh continuation segment id for the new
                # policy version so pages never mix versions or collide on
                # trajectory_id.
                if (current.ordered
                        and not _draft_terminal(current.ordered[-1][1])
                        and current.next_step == step_index
                        and (draft.outcome_probs is not None if live_draft
                             else draft.get("outcome_probs") is not None)
                        and (draft.value is not None if live_draft
                             else draft.get("value") is not None)):
                    self._annotate_successor_locked(
                        current.ordered, (pending.frame, draft))
                    self._emit_all_locked(current.ordered)
                    current.ordered = []
                    base = current.base_episode_id or effective_episode
                    self._new_segment_locked(base, step_index)
                self._flush_episode_locked(effective_episode, current, force=True)
                effective_episode = self._resolve_episode_segment_locked(
                    episode_id, step_index)
            if live_draft:
                draft.trajectory_id = effective_episode
            else:
                draft["base_episode_id"] = episode_id
                draft["episode_id"] = effective_episode
                draft["trajectory_id"] = effective_episode
            admitted = self._append_committed_locked(
                effective_episode, pending.frame, draft,
                base_episode_id=episode_id)
        with self._stats_lock:
            self._stats["commits_acked"] += 1
            self._stats["trained_commits_acked"] += 1
            if admitted:
                self._stats["rows"] += 1
        if terminal_record is not None:
            self._enqueue_episode(terminal_record)
        if _fast:
            return None
        return {"accepted": True, "committed": True,
                "receipt_id": ack.receipt_id, "episode_id": effective_episode,
                "step_index": step_index, "terminal": ack.terminal,
                "arm": arm, "trained": bool(admitted)}

    def _append_committed_locked(self, episode_id: str,
                                 frame: bytes, draft: _Draft, *,
                                 base_episode_id: str | None = None) -> bool:
        live_draft = isinstance(draft, _LiveDraft)
        version = _draft_policy_version(draft)
        buffer = self._episode_buffers.get(episode_id)
        if buffer is not None and buffer.version != version:
            # One page never mixes policy versions: close the old segment
            # completely (including any out-of-order rows) and start fresh.
            self._flush_episode_locked(episode_id, buffer, force=True)
            buffer = None
        if buffer is None:
            if base_episode_id is None:
                base_episode_id = (
                    str(draft.trajectory_id) if live_draft
                    else str(draft.get("base_episode_id", episode_id)))
            buffer = _EpisodeBuffer(
                version=version, base_episode_id=base_episode_id)
            self._episode_buffers[episode_id] = buffer
            while len(self._episode_buffers) > self.max_episode_buffers:
                oldest, evicted = next(iter(self._episode_buffers.items()))
                self._episode_buffers.pop(oldest, None)
                self._flush_episode_locked(oldest, evicted, force=True)
        step = int(draft.step if live_draft else draft["step_index"])
        if buffer.next_step is None:
            buffer.next_step = step
        if step < buffer.next_step or step in buffer.waiting:
            # A repeated/late ack cannot rewind or duplicate a segment.
            with self._stats_lock:
                self._stats["commits_dropped"] += 1
            return False
        buffer.waiting[step] = (frame, draft)
        self._drain_episode_locked(episode_id, buffer)
        return True

    def _drain_episode_locked(self, episode_id: str, buffer: _EpisodeBuffer) -> None:
        """Consume contiguous acked rows and emit only successor-anchored chunks.

        The buffer always keeps its newest row as the *real* successor anchor
        for the chunk before it.  A terminal row flushes everything, including
        itself, because a terminal row needs no successor.  No row is ever
        anchored by its own ``outcome_probs``.
        """
        while buffer.next_step is not None and buffer.next_step in buffer.waiting:
            frame, draft = buffer.waiting.pop(buffer.next_step)
            buffer.ordered.append((frame, draft))
            buffer.next_step += 1
            if _draft_terminal(draft):
                # Terminal: the whole contiguous run is a finished episode.
                self._emit_all_locked(buffer.ordered)
                buffer.ordered = []
                if buffer.waiting:
                    # Rows after the terminal step cannot belong to this
                    # episode; never write them into a training shard.
                    with self._stats_lock:
                        self._stats["episode_gaps"] += len(buffer.waiting)
                    buffer.waiting.clear()
                self._episode_buffers.pop(episode_id, None)
                if buffer.base_episode_id:
                    self._episode_segments.pop(buffer.base_episode_id, None)
                return
            self._emit_ready_chunks_locked(buffer)

    def _emit_ready_chunks_locked(self, buffer: _EpisodeBuffer) -> None:
        """Emit full chunks, each anchored by the row that follows it."""
        chunk_steps = self.episode_chunk_steps
        while len(buffer.ordered) >= chunk_steps + 1:
            # At the normal trigger length this is exactly ordered[:-1] with
            # ordered[-1] retained as the new [anchor].  The loop also handles
            # a multi-row drain (e.g. a gap filled late) without ever emitting
            # an over-long or self-anchored chunk.
            successor = buffer.ordered[chunk_steps]
            chunk = buffer.ordered[:chunk_steps]
            self._annotate_successor_locked(chunk, successor)
            self._enqueue_page_locked(
                [frame for frame, _ in chunk],
                [draft for _, draft in chunk])
            buffer.ordered = buffer.ordered[chunk_steps:]

    def _annotate_successor_locked(
            self, chunk: list[tuple[bytes, _Draft]],
            successor: tuple[bytes, _Draft]) -> None:
        """Anchor ``chunk[-1]`` to a real confirmed step ``t+1`` row."""
        if not chunk:  # pragma: no cover - _emit_ready_chunks_locked guards
            raise Rl6InferenceError("page_shape", "empty successor chunk",
                                    fatal=True)
        _successor_frame, anchor = successor
        live_anchor = isinstance(anchor, _LiveDraft)
        probabilities = (anchor.outcome_probs if live_anchor
                         else anchor.get("outcome_probs"))
        value = anchor.value if live_anchor else anchor.get("value")
        if probabilities is None or len(probabilities) == 0 or value is None:
            raise Rl6InferenceError(
                "chunk_anchor_missing",
                "successor row has no outcome_probs/value to anchor the chunk",
                fatal=True)
        frame, last = chunk[-1]
        live_last = isinstance(last, _LiveDraft)
        boundary_probs = (
            probabilities.copy() if isinstance(probabilities, np.ndarray)
            else [float(item) for item in probabilities]
        )
        bootstrap_value = float(value)
        anchor_snapshot = int(
            anchor.snapshot_id if live_anchor else anchor.get("snapshot_id", 0))
        last_next_snapshot = (
            last.next_snapshot_id if live_last
            else last.get("next_snapshot_id"))
        last_snapshot = (last.snapshot_id if live_last
                         else last.get("snapshot_id"))
        successor_witness: int | None = None
        if (anchor_snapshot > 0
                and anchor_snapshot == last_next_snapshot
                and anchor_snapshot != last_snapshot):
            anchor_step = int(anchor.step if live_anchor
                              else anchor["step_index"])
            last_step = int(last.step if live_last else last["step_index"])
            if anchor_step == last_step + 1:
                successor_witness = anchor_snapshot
        if live_last:
            annotations: dict[str, Any] = {
                "boundary_probs": boundary_probs,
                "bootstrap_value": bootstrap_value,
            }
            if successor_witness is not None:
                annotations["bootstrap_successor_snapshot_id"] = successor_witness
            annotated: _Draft = replace(last, **annotations)
        else:
            annotated = dict(last)
            annotated["boundary_probs"] = boundary_probs
            annotated["bootstrap_value"] = bootstrap_value
            if successor_witness is not None:
                annotated["bootstrap_successor_snapshot_id"] = successor_witness
        chunk[-1] = (frame, annotated)

    def _emit_all_locked(self, rows: list[tuple[bytes, _Draft]]) -> None:
        """Emit a terminal/incomplete run as-is (no successor annotation)."""
        if not rows:
            return
        self._enqueue_page_locked([frame for frame, _ in rows],
                                  [draft for _, draft in rows])

    def _count_unanchored_tail(self, count: int = 1) -> None:
        with self._stats_lock:
            self._stats["unanchored_tail_rows_dropped"] += int(count)

    def _flush_episode_locked(self, episode_id: str, buffer: _EpisodeBuffer, *,
                              force: bool = False) -> None:
        """Force out buffered rows; never emit an unanchored non-terminal tail.

        A non-terminal tail row has no confirmed step ``t+1`` inside this
        buffer, so it is dropped instead of being written as a corrupt
        one-row segment.  The preceding row is anchored by that real tail row
        before it is dropped.
        """
        terminal_tail = bool(buffer.ordered
                             and _draft_terminal(buffer.ordered[-1][1]))
        if buffer.ordered:
            if terminal_tail:
                self._emit_all_locked(buffer.ordered)
                if buffer.base_episode_id:
                    self._episode_segments.pop(buffer.base_episode_id, None)
            elif len(buffer.ordered) >= 2:
                successor = buffer.ordered[-1]
                chunk = buffer.ordered[:-1]
                self._annotate_successor_locked(chunk, successor)
                self._enqueue_page_locked(
                    [frame for frame, _ in chunk],
                    [draft for _, draft in chunk])
                self._count_unanchored_tail()
                self._mark_episode_segmented_locked(episode_id, buffer)
            else:
                self._count_unanchored_tail()
                self._mark_episode_segmented_locked(episode_id, buffer)
            buffer.ordered = []
        if not force:
            return
        if terminal_tail and buffer.waiting:
            # Rows after a terminal step cannot belong to this episode.
            with self._stats_lock:
                self._stats["episode_gaps"] += len(buffer.waiting)
            buffer.waiting.clear()
        else:
            self._flush_waiting_locked(episode_id, buffer)
        self._episode_buffers.pop(episode_id, None)

    def _new_segment_locked(self, base: str, start_step: int) -> str:
        """Publish and return a fresh collision-free continuation segment id."""
        self._segment_sequence += 1
        segment_id = (f"{base}#next{int(start_step):016x}-"
                      f"{self._segment_sequence:04d}")
        self._episode_segments[base] = {
            "segment_id": segment_id,
            "start_step": int(start_step),
        }
        while len(self._episode_segments) > self.max_episode_buffers:
            self._episode_segments.pop(next(iter(self._episode_segments)))
        return segment_id

    def _mark_episode_segmented_locked(self, episode_id: str,
                                       buffer: _EpisodeBuffer) -> None:
        """Point future rows at a fresh segment after dropping a tail row."""
        base = buffer.base_episode_id or episode_id
        start = 0 if buffer.next_step is None else int(buffer.next_step)
        self._new_segment_locked(base, start)

    def _resolve_episode_segment_locked(self, episode_id: str,
                                        step_index: int) -> str:
        """Map a continued native episode to its post-gap segment id."""
        record = self._episode_segments.get(episode_id)
        if record is None:
            return episode_id
        if int(step_index) < int(record["start_step"]):
            # The native episode id is being reused (or an older step was
            # retransmitted): keep the old pages under their own trajectory and
            # start a fresh segment, never a duplicate step inside one.
            return self._new_segment_locked(episode_id, int(step_index))
        return str(record["segment_id"])

    def _flush_waiting_locked(self, episode_id: str,
                              buffer: _EpisodeBuffer) -> None:
        """Flush out-of-order rows only as internally contiguous segments.

        A waiting run behind a gap starts a new trajectory segment: the old
        rows are already in earlier pages, so keeping the original episode id
        would make the assembled trajectory non-contiguous and unreadable.
        Single non-terminal rows cannot be anchored and are dropped as gaps.
        """
        if not buffer.waiting:
            return
        steps = sorted(buffer.waiting)
        runs: list[list[int]] = []
        current: list[int] = []
        for step in steps:
            if current and step != current[-1] + 1:
                runs.append(current)
                current = []
            current.append(step)
        if current:
            runs.append(current)
        for run_steps in runs:
            rows = [buffer.waiting[step] for step in run_steps]
            terminal_index = next(
                (index for index, (_frame, draft) in enumerate(rows)
                 if _draft_terminal(draft)), None)
            if terminal_index is not None:
                # Keep the terminal segment and anything before it; rows after
                # a terminal step are invalid for the episode.
                segment = rows[:terminal_index + 1]
                dropped = len(rows) - len(segment)
                if dropped:
                    with self._stats_lock:
                        self._stats["episode_gaps"] += dropped
                self._emit_segment_locked(episode_id, run_steps[0], segment)
                continue
            if len(rows) >= 2:
                successor = rows[-1]
                segment = rows[:-1]
                self._annotate_successor_locked(segment, successor)
                self._emit_segment_locked(episode_id, run_steps[0], segment)
                self._count_unanchored_tail()
            else:
                with self._stats_lock:
                    self._stats["episode_gaps"] += len(rows)
        buffer.waiting.clear()

    def _emit_segment_locked(
            self, episode_id: str, first_step: int,
            rows: list[tuple[bytes, _Draft]]) -> None:
        """Emit a gapped waiting run under a collision-free segment id."""
        if not rows:
            return
        segment_id = f"{episode_id}#seg{int(first_step):016x}"
        drafts: list[_Draft] = []
        for _frame, draft in rows:
            if isinstance(draft, _LiveDraft):
                drafts.append(replace(draft, trajectory_id=segment_id))
                continue
            copy = dict(draft)
            copy["episode_id"] = segment_id
            copy["trajectory_id"] = segment_id
            copy["parent_episode_id"] = episode_id
            copy["segment_start_step"] = int(first_step)
            drafts.append(copy)
        self._enqueue_page_locked([frame for frame, _ in rows], drafts)

    def _enqueue_page_locked(self, frames: list[bytes],
                             drafts: list[_Draft]) -> None:
        if self.shard_dir is None or not frames:
            return
        job = _PageJob(
            frames=tuple(frames),
            drafts=tuple(_copy_draft(draft) for draft in drafts),
            policy_version=_draft_policy_version(drafts[0]))
        self._put_page_job(job)

    def _put_page_job(self, job: _PageJob) -> None:
        if self._writer_error is not None:
            raise Rl6InferenceError(
                "page_flush_failed",
                f"background shard writer failed: {self._writer_error}", fatal=True)
        put_started_ns = time.perf_counter_ns()
        self._writer_queue.put(job)
        put_ns = time.perf_counter_ns()
        if job.enqueued_ns == 0:
            # Stamp the visible enqueue, not the pre-put waiting time: the
            # writer queue residence is separate from this producer's block.
            object.__setattr__(job, "enqueued_ns", put_ns)
        with self._stats_lock:
            self._stats["writer_put_wait_ms"] += (
                (put_ns - put_started_ns) / 1_000_000.0)

    # -- collection -> decode -> GPU forward workers ---------------------
    def _batch_loop_inline(self) -> None:
        """R11 path: collect, decode and hand off on one worker.

        This is deliberately the default.  R12's split collector raised batch
        frequency but collapsed batch density (101 -> 55 rows) and lost 16% of
        whole-chain throughput on Friday, so the proven serial collect/decode
        ordering remains the dependable choice until a candidate wins a
        closed-loop comparison.
        """
        pending: list[_PendingRow] = []
        try:
            while not self._stopping.is_set() or not self._queue.empty():
                if not pending:
                    try:
                        pending.append(self._queue.get(timeout=0.05))
                    except queue.Empty:
                        continue
                    deadline = time.perf_counter() + self.max_wait_s
                collect_started = time.perf_counter()
                while len(pending) < self.max_batch_rows:
                    # Drain already-queued rows in a tight loop: one lock
                    # acquire per row instead of a timeout/perf_counter cycle,
                    # then block only when the queue is actually empty.
                    while len(pending) < self.max_batch_rows:
                        try:
                            pending.append(self._queue.get_nowait())
                        except queue.Empty:
                            break
                    if len(pending) >= self.max_batch_rows:
                        break
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        pending.append(self._queue.get(timeout=remaining))
                    except queue.Empty:
                        break
                items, pending = pending, []
                collect_ms = (time.perf_counter() - collect_started) * 1000.0
                with self._stats_lock:
                    self._stats["collect_batches"] += 1
                    self._stats["collect_ms"] += collect_ms
                try:
                    decoded = self._decode_batch(items)
                except BaseException as error:  # noqa: BLE001 - refuse, never wedge a future
                    for item in items:
                        self._refuse(item, "batch_failed",
                                     f"{type(error).__name__}:{str(error)[:512]}",
                                     fatal=True)
                    continue
                if decoded is not None:
                    if self._forward_thread is not None \
                            and self._forward_thread.is_alive():
                        self._handoff_decoded(decoded)
                    else:
                        self._forward_batch(decoded[0], decoded[1])
        finally:
            if self._forward_thread is not None and self._forward_thread.is_alive():
                # Blocking, as in R11: the sentinel must queue behind every
                # decoded batch so the forward thread drains them all.
                self._decoded_queue.put(None)

    def _handoff_decoded(self, decoded: tuple[list[_PendingRow],
                                             Rl6GpuBatch]) -> None:
        """Publish one decoded batch and stamp its real ``put``/queue split.

        ``queue.Queue.put`` returning is not the same as the batch reaching the
        forward thread: with a multi-slot queue a batch can wait several
        forwards after a non-blocking put.  The sampled row keeps both clocks so
        the report can separate producer backpressure from queue residence.
        """
        retained, batch = decoded
        envelope = _DecodedBatch(retained, batch, time.perf_counter_ns())
        self._decoded_queue.put(envelope)
        # ``_StampedQueue`` writes ``put_ns`` under the queue mutex before the
        # item becomes visible, so even a blocked producer cannot race it.
        put_ns = envelope.put_ns
        backlog_ms = (put_ns - envelope.put_started_ns) / 1_000_000.0
        depth = self._decoded_queue.qsize()
        with self._stats_lock:
            if backlog_ms > 0.0:
                self._stats["decode_backlog_ms"] += backlog_ms
            self._stats["decoded_queue_max_depth"] = max(
                int(self._stats["decoded_queue_max_depth"]), depth)

    def _gpu_has_backlog(self) -> bool:
        """Best-effort downstream pressure signal for bounded aggregation.

        ``_gpu_ready`` is cleared while the forward thread owns a batch and
        only set when it is actually waiting for the next one, so a GPU blocked
        on finalize is still correctly reported as busy.  Queue occupancy
        covers the short interval before the forward thread picks up an entry.
        """
        return (not self._gpu_ready.is_set()
                or self._decoded_queue.qsize() > 0
                or self._finalize_queue.qsize() > 0)

    def _collect_loop(self) -> None:
        """Collect request batches without doing the CPU/C99 decode inline.

        ``overlap`` is R12's fixed-deadline collector.  ``backlog`` additionally
        keeps coalescing after the soft deadline while the downstream GPU stage
        has backpressure, bounded by ``aggregation_max_wait_s`` and released
        immediately once the GPU is ready.  A row target releases a large burst
        early.  Rows are never split: the whole pending list is handed to the
        decoder as one batch.
        """
        pending: list[_PendingRow] = []
        try:
            while not self._stopping.is_set() or not self._queue.empty():
                if not pending:
                    try:
                        pending.append(self._queue.get(timeout=0.05))
                    except queue.Empty:
                        continue
                    started = time.perf_counter()
                    deadline = started + self.max_wait_s
                    hard_deadline = max(deadline, started + self.aggregation_max_wait_s)
                    # R12's overlap collector is bounded only by max_batch_rows.
                    # The row target is a backlog-only early release.
                    target = (self.aggregation_target_rows
                              if self.batch_aggregation == "backlog"
                              else self.max_batch_rows)
                    extended = False
                collect_started = time.perf_counter()
                limit = min(target, self.max_batch_rows)
                while len(pending) < self.max_batch_rows:
                    if len(pending) >= target or self._stopping.is_set():
                        break
                    # Drain already-queued rows up to the target/limit before
                    # paying a clock read and a blocking queue.get cycle.
                    while len(pending) < limit:
                        if self._stopping.is_set():
                            break
                        try:
                            pending.append(self._queue.get_nowait())
                        except queue.Empty:
                            break
                    if (len(pending) >= target
                            or len(pending) >= self.max_batch_rows
                            or self._stopping.is_set()):
                        break
                    now = time.perf_counter()
                    if self.batch_aggregation == "backlog":
                        if now >= hard_deadline:
                            break
                        if now >= deadline:
                            # GPU-ready is the release edge; downstream backlog
                            # is the only reason to keep a batch open.
                            if not self._gpu_has_backlog():
                                break
                            if not extended:
                                extended = True
                                with self._stats_lock:
                                    self._stats["aggregation_extended_batches"] += 1
                            timeout = min(0.005, hard_deadline - now)
                        else:
                            timeout = min(deadline - now, 0.005)
                    else:
                        timeout = deadline - now
                        if timeout <= 0:
                            break
                    try:
                        pending.append(self._queue.get(timeout=timeout))
                    except queue.Empty:
                        if self.batch_aggregation != "backlog":
                            break
                if extended:
                    with self._stats_lock:
                        self._stats["aggregation_extra_wait_ms"] += (
                            time.perf_counter() - deadline) * 1000.0
                items, pending = pending, []
                collect_ms = (time.perf_counter() - collect_started) * 1000.0
                with self._stats_lock:
                    self._stats["collect_batches"] += 1
                    self._stats["collect_ms"] += collect_ms
                put_started = time.perf_counter()
                self._collect_queue.put(items)
                backlog_ms = (time.perf_counter() - put_started) * 1000.0
                if backlog_ms > 0.0:
                    with self._stats_lock:
                        self._stats["collect_backlog_ms"] += backlog_ms
        finally:
            # A bounded put keeps close() from hanging if the decoder already
            # died; the collector is a daemon either way.
            with contextlib.suppress(queue.Full):
                self._collect_queue.put(None, timeout=5.0)

    def _batch_loop(self) -> None:
        """Decode collected row lists on CPU/C99 and push to the GPU stage."""
        while True:
            items = self._collect_queue.get()
            if items is None:
                break
            try:
                decoded = self._decode_batch(items)
            except BaseException as error:  # noqa: BLE001 - refuse, never wedge a future
                for item in items:
                    self._refuse(item, "batch_failed",
                                 f"{type(error).__name__}:{str(error)[:512]}", fatal=True)
                continue
            if decoded is None:
                continue
            if self._forward_thread is not None and self._forward_thread.is_alive():
                self._handoff_decoded(decoded)
            else:
                self._forward_batch(decoded[0], decoded[1])
        if self._forward_thread is not None and self._forward_thread.is_alive():
            with contextlib.suppress(queue.Full):
                self._decoded_queue.put(None, timeout=5.0)

    def _note_decoded_take(self, entry: _DecodedBatch, take_ns: int) -> None:
        """Stamp one decoded-queue residence measurement at its real take."""
        retained = entry.retained
        queue_ms = (take_ns - entry.put_ns) / 1_000_000.0
        for item in retained:
            if item.timing is not None:
                item.timing.decoded_put_ns = entry.put_ns
                item.timing.gpu_take_ns = take_ns
        with self._stats_lock:
            self._stats["decoded_queue_ms"] += queue_ms
            self._stats["decoded_queue_rows"] += len(retained)

    def _prefetch_next(self) -> None:
        """Start the next decoded batch's H2D while this batch is on the GPU.

        R19 calls this *without* ``_model_lock`` and only after the current
        batch's packed D2H has been submitted, so the host fill and the copy
        stream wait can never delay ``gpu_d2h`` or the next lock acquisition.
        Only the forward thread calls stage/prefetch/wait/release; weight reload
        and capture never touch ``_async_staging``, so no other lock is needed.
        A missing next batch is a normal miss; a bad next batch is refused on its
        own so the current batch's already-launched compute can still be
        delivered.
        """
        stager = self._async_staging
        if stager is None or self._staged_next is not None:
            return
        try:
            entry = self._decoded_queue.get_nowait()
        except queue.Empty:
            return
        if entry is None:
            self._staged_next = (None, None)
            return
        self._note_decoded_take(entry, time.perf_counter_ns())
        started = time.perf_counter()
        split = entry.retained[0].scene_split
        try:
            if split is not None and split.has_cpu_halves():
                # R19: both halves are already dense narrow CPU batches; fill
                # them with one vectorized copy per dtype (4 per half) instead
                # of the per-field index_select gather.
                short, long = split.cpu_halves()
                staged: _StagedBatch | _StagedSplit = stager.prefetch_split(
                    short, long)
            elif split is not None and self.narrow_split_staging:
                (short_index, short_widths), (long_index, long_widths) = (
                    split.select_specs())
                staged = stager.prefetch_split_selected(
                    entry.batch, short_index=short_index,
                    short_widths=short_widths, long_index=long_index,
                    long_widths=long_widths)
            else:
                staged = stager.prefetch(entry.batch)
        except BaseException as error:  # noqa: BLE001 - one bad batch, not the runtime
            with self._stats_lock:
                self._stats["async_staging_bad_batches"] += 1
            detail = f"{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}"
            for item in entry.retained:
                self._refuse(item, "batch_failed", detail)
            return
        with self._stats_lock:
            self._stats["prefetch_ms"] += (
                time.perf_counter() - started) * 1000.0
        self._staged_next = (entry, staged)

    def _forward_loop(self) -> None:
        """Dedicated GPU forward thread; Python finalization runs separately."""
        while True:
            staged: _StagedBatch | _StagedSplit | None = None
            prefetched = self._staged_next
            if prefetched is not None:
                # A prefetched entry was already taken and stamped by
                # ``_prefetch_next``; keep the GPU-busy signal clear.
                self._staged_next = None
                entry, staged = prefetched
                self._gpu_ready.clear()
                if entry is None:
                    self._finalize_queue.put(None)
                    return
            else:
                self._gpu_ready.set()
                entry = self._decoded_queue.get()
                take_ns = time.perf_counter_ns()
                self._gpu_ready.clear()
                if entry is None:
                    self._finalize_queue.put(None)
                    return
                self._note_decoded_take(entry, take_ns)
            retained, batch = entry.retained, entry.batch
            try:
                prepared = self._forward_compute(
                    retained, batch, staged=staged, prefetch=True)
            except BaseException as error:  # noqa: BLE001 - refuse, never wedge a future
                if staged is not None and self._async_staging is not None:
                    self._async_staging.abandon(staged)
                for item in retained:
                    self._refuse(item, "batch_failed",
                                 f"{type(error).__name__}:{str(error)[:512]}", fatal=True)
                continue
            if prepared is not None:
                envelope = _FinalizeBatch(prepared, time.perf_counter_ns())
                self._finalize_queue.put(envelope)
                backlog_ms = (envelope.put_ns - envelope.put_started_ns) / 1_000_000.0
                depth = self._finalize_queue.qsize()
                with self._stats_lock:
                    if backlog_ms > 0.0:
                        self._stats["finalize_backlog_ms"] += backlog_ms
                    self._stats["finalize_queue_max_depth"] = max(
                        int(self._stats["finalize_queue_max_depth"]), depth)

    def _finalize_loop(self) -> None:
        """Draft construction, receipt binding and reply delivery off the GPU lock."""
        while True:
            entry = self._finalize_queue.get()
            take_ns = time.perf_counter_ns()
            if entry is None:
                return
            retained = entry.prepared[0]
            for item in retained:
                if item.timing is not None:
                    item.timing.finalize_put_start_ns = entry.put_started_ns
                    item.timing.finalize_put_ns = entry.put_ns
                    item.timing.finalize_take_ns = take_ns
            with self._stats_lock:
                self._stats["finalize_queue_ms"] += (
                    (take_ns - entry.put_ns) / 1_000_000.0)
                self._stats["finalize_queue_rows"] += len(retained)
            started = time.perf_counter()
            try:
                self._finalize_batch(*entry.prepared)
            except BaseException as error:  # noqa: BLE001 - refuse, never wedge a future
                for item in retained:
                    self._refuse(item, "batch_failed",
                                 f"{type(error).__name__}:{str(error)[:512]}", fatal=True)
            finally:
                with self._stats_lock:
                    self._stats["finalize_ms"] += (
                        time.perf_counter() - started) * 1000.0

    def _decode(self, item: _PendingRow) -> Any:
        try:
            row = wire.unpack_wire_row(item.frame, vocabulary=self.vocabulary,
                                       verify_digests=True)
        except (wire.WireError, BridgeError, ValueError) as error:
            code = getattr(error, "code", "wire_invalid")
            raise Rl6InferenceError(str(code), str(error)[:512]) from error
        if int(row.header.encoder_sha) != self.encoder_sha_u64:
            raise Rl6InferenceError(
                "wire_encoder_sha",
                f"encoder {row.header.encoder_sha} != contract {self.encoder_sha_u64}")
        if int(row.header.vocab_version) != self.vocabulary.version_token:
            raise Rl6InferenceError("wire_vocabulary", "vocabulary version token mismatch")
        return row

    def _build_batch(self, rows: list[Any]) -> Rl6GpuBatch:
        # ``wire_rows_to_gpu_batch`` accepts raw wire frames and decodes them
        # inside the dense bridge.  Passing ``item.frame`` directly therefore
        # avoids constructing a Python ``P1v3Row`` per request on the hot path
        # while retaining the bridge's host admission and digest checks.
        return wire_rows_to_gpu_batch(
            rows, self.buckets, device="cpu", config=self.config,
            vocabulary=self.vocabulary, verify_digests=True)

    def _remember_probe(self, frames: list[bytes]) -> None:
        if self._compact_plan is not None or self._probe is not None or not frames:
            return
        min_probe_rows = (16 if self.compile_inference else _PROBE_ROWS)
        probe_frames = list(frames[:min_probe_rows])
        if self.compile_inference and len(probe_frames) < min_probe_rows:
            probe_frames = [
                probe_frames[index % len(probe_frames)]
                for index in range(min_probe_rows)
            ]
        try:
            probe = self._build_batch(probe_frames)
        except (wire.WireError, BridgeError, ValueError):
            return
        # The graph key is static only without the data-dependent text fallback.
        # Parity checks graph mechanics on the same static probe; real rows keep
        # their text tokens on the eager/store path.
        self._probe = replace(probe, text_ids=None, text_valid=None, text_owner=None)
        if (self._use_cuda_graph and self.device.type == "cuda"
                and getattr(torch.version, "cuda", None) is not None
                and self.buckets.graphable(self._probe.scene_len,
                                           self._probe.action_len)):
            # Capture the probe shape once, before any weight reload can run its
            # parity check.  Keep this best effort: a failed capture is counted
            # and the normal eager fallback still serves correctly.
            with self._model_lock:
                before = self.runner.captures
                with contextlib.suppress(RuntimeError, ValueError, AssertionError), \
                        torch.no_grad():
                    self.runner.capture(self._probe.to(self.device))
                delta = self.runner.captures - before
            if delta:
                with self._stats_lock:
                    self._stats["cuda_graph_captures"] += delta

    def _split_score_batch(self, split: SceneSplit, short: Rl6GpuBatch,
                           long: Rl6GpuBatch) -> Rl6GpuBatch:
        """Assemble the full-width metadata batch finalize scores against.

        With a native split there is deliberately no 96-wide dense batch: the
        short rows were never written into one.  Finalize only reads the row
        count, the full-width ``action_valid`` (short rows are invalid past
        action 16), ``ascension`` and the per-row global family fields, so this
        restores exactly those small arrays from the two narrow halves.
        """
        rows = int(short.batch_size) + int(long.batch_size)
        action_len = int(split.long_action_len or long.action_len)
        short_index = split.short_index
        long_index = split.long_index
        if short_index is None or long_index is None:
            raise ValueError("rl6_scene_split_has_no_row_indices")
        action_kind = torch.zeros((rows, action_len), dtype=torch.long)
        action_valid = torch.zeros((rows, action_len), dtype=torch.bool)
        action_kind[short_index, :16] = short.action_kind
        action_kind[long_index] = long.action_kind
        action_valid[short_index, :16] = short.action_valid
        action_valid[long_index] = long.action_valid
        global_nums = torch.zeros((rows, long.global_nums.shape[1]),
                                  dtype=long.global_nums.dtype)
        global_mask = torch.zeros((rows, long.global_mask.shape[1]),
                                  dtype=long.global_mask.dtype)
        global_nums[short_index] = short.global_nums
        global_nums[long_index] = long.global_nums
        global_mask[short_index] = short.global_mask
        global_mask[long_index] = long.global_mask
        ascension = torch.zeros(rows, dtype=torch.long)
        if short.ascension is not None:
            ascension[short_index] = short.ascension
        if long.ascension is not None:
            ascension[long_index] = long.ascension
        # entity_kind only carries ``batch_size`` here; the real scene width
        # lives on the two halves.  A (rows, 1) sentinel keeps this metadata
        # batch allocation-free in the 96-wide dimension it never reads.
        absent = cast(torch.Tensor, None)
        return Rl6GpuBatch(
            entity_kind=torch.zeros((rows, 1), dtype=torch.long),
            entity_def=absent, entity_zone=absent, entity_flags=absent,
            entity_nums=absent, entity_num_mask=absent, scene_valid=absent,
            global_nums=global_nums, global_mask=global_mask,
            action_kind=action_kind, action_src_idx=absent,
            action_dst_idx=absent, action_nums=absent,
            action_num_mask=absent, action_valid=action_valid,
            floor=absent, bosses_cleared=absent, ascension=ascension)

    def _decode_native_split(self, frames: list[bytes]) -> SceneSplit | None:
        """Try the R19 one-pass split decode for one admitted batch.

        Returns ``None`` for every non-applicable or fallback condition: split
        serving off, native bridge unavailable, a frame the pass-1 scan rejects,
        unknown-definition text present, an unprofitable split, or a row that
        needs the Python reference projection.  The caller then uses the
        historical full decode plus :meth:`SceneSplit.plan`, so error mapping
        and semantics stay owned by exactly one path.
        """
        if not (self.c99_split_decode and self.split_scenes
                and self.narrow_split_staging
                and self._compact_plan is not None):
            return None
        scan = scan_wire_frames(frames)
        if scan is None:
            return None
        entity_counts, action_counts, capacity = scan
        rows = len(frames)
        if rows == 0 or int(action_counts.min()) <= 0:
            return None
        scene_len = self.buckets.scene_bucket(max(1, int(entity_counts.max())))
        action_len = self.buckets.action_bucket(max(1, int(action_counts.max())))
        short_entities = self.split_short_entities
        plan = SceneSplit.plan_counts(
            rows=rows, scene_len=scene_len, action_len=action_len,
            entity_counts=entity_counts, action_counts=action_counts,
            short_entities=short_entities,
            tiers=self.runner.row_tiers_for((short_entities, 16)),
            long_tiers=self.runner.row_tiers_for((96, action_len)),
            keys=self._compact_plan.keys)
        if plan is None:
            return None
        halves = wire_rows_to_split_batches(
            frames, short_index=plan.short_index, long_index=plan.long_index,
            short_scene_len=short_entities, long_scene_len=scene_len,
            long_action_len=action_len, config=self.config,
            vocabulary=self.vocabulary, verify_digests=True,
            text_capacity=int(capacity))
        if halves is None:
            return None
        short, long = halves
        plan.attach_cpu_halves(short, long,
                               self._split_score_batch(plan, short, long))
        return plan

    def _decode_batch(self, items: list[_PendingRow]
                      ) -> tuple[list[_PendingRow], Rl6GpuBatch] | None:
        started = time.perf_counter()
        native_split: SceneSplit | None = None
        if self.split_scenes and self.simulated_forward_ms is None:
            native_split = self._decode_native_split(
                [item.frame for item in items])
        if native_split is not None:
            accepted = list(items)
            assert native_split.original is not None
            batch = native_split.original
        else:
            # Fast path: raw frames straight into the dense bridge.  A mixed
            # batch is retried per row so one corrupt frame cannot refuse its
            # neighbours.
            try:
                batch = self._build_batch([item.frame for item in items])
                accepted = list(items)
            except (wire.WireError, BridgeError, ValueError):
                accepted = []
                for item in items:
                    try:
                        self._build_batch([item.frame])
                    except (wire.WireError, BridgeError, ValueError) as row_error:
                        code = (str(getattr(row_error, "code", "wire_invalid"))
                                if isinstance(row_error, wire.WireError)
                                else "bridge_failed")
                        self._refuse(item, code, str(row_error)[:512])
                    else:
                        accepted.append(item)
                if not accepted:
                    return None
                try:
                    batch = self._build_batch([item.frame for item in accepted])
                except (wire.WireError, BridgeError, ValueError) as batch_error:
                    for item in accepted:
                        self._refuse(item, "bridge_failed",
                                     str(batch_error)[:512], fatal=True)
                    return None
        if self._protocol_timing_enabled:
            decode_end_ns = time.perf_counter_ns()
            for item in accepted:
                if item.timing is not None:
                    item.timing.decode_start_ns = round(started * 1e9)
                    item.timing.decode_end_ns = decode_end_ns
        # Measure residence for rows accepted by the decoder. Hard rejects
        # are counted separately and never enter this denominator.
        queued_at = [item.enqueued_at for item in accepted if item.enqueued_at > 0]
        queue_residence_ms = sum(started - entered for entered in queued_at) * 1000.0
        with self._stats_lock:
            self._stats["decode_ms"] += (time.perf_counter() - started) * 1000.0
            self._stats["decide_queue_rows"] += len(queued_at)
            self._stats["decide_queue_ms"] += queue_residence_ms
        self._remember_probe([item.frame for item in accepted])
        if native_split is not None:
            accepted[0].scene_split = native_split
            with self._stats_lock:
                self._stats["scene_split_batches"] += 1
                self._stats["scene_split_short_rows"] += native_split.short
                self._stats["native_split_batches"] += 1
            return accepted, batch
        if self.split_scenes and self.simulated_forward_ms is None:
            assert self._compact_plan is not None
            # Per-shape padded tiers: the short graph and the wide graph may
            # carry different row buckets without either changing the other.
            plan, batch = SceneSplit.plan(
                batch,
                self.runner.row_tiers_for((self.split_short_entities, 16)),
                self._compact_plan.keys,
                long_tiers=self.runner.row_tiers_for((96, batch.action_len)),
                narrow_staging=self.narrow_split_staging,
                short_entities=self.split_short_entities)
            if plan is not None:
                accepted[0].scene_split = plan
                with self._stats_lock:
                    self._stats["scene_split_batches"] += 1
                    self._stats["scene_split_short_rows"] += plan.short
        return accepted, batch

    def _run_batch(self, items: list[_PendingRow]) -> None:
        """Synchronous decode + forward helper (used by single-step tests)."""
        decoded = self._decode_batch(items)
        if decoded is not None:
            self._forward_batch(*decoded)

    def _forward_batch(self, retained: list[_PendingRow], batch: Rl6GpuBatch) -> None:
        """Synchronous compute + finalize (used by the single-step test helpers)."""
        now_ns = time.perf_counter_ns()
        for item in retained:
            if item.timing is not None:
                item.timing.decoded_put_ns = now_ns
                item.timing.gpu_take_ns = now_ns
        prepared = self._forward_compute(retained, batch)
        if prepared is not None:
            now_ns = time.perf_counter_ns()
            for item in prepared[0]:
                if item.timing is not None:
                    item.timing.finalize_put_start_ns = now_ns
                    item.timing.finalize_put_ns = now_ns
                    item.timing.finalize_take_ns = now_ns
            self._finalize_batch(*prepared)

    def _record_gpu_stage_event(self, event: Any) -> bool:
        try:
            event.record()
        except Exception:  # noqa: BLE001 - a telemetry fault must not fail a valid batch
            with self._stats_lock:
                self._stats["gpu_event_errors"] += 1
            return False
        return True

    def _forward_compute(self, retained: list[_PendingRow],
                         batch: Rl6GpuBatch, *,
                         staged: _StagedBatch | _StagedSplit | None = None,
                         prefetch: bool = False) -> tuple[Any, ...] | None:
        """Forward + one raw fetch; release the model lock before CPU scoring.

        With ``async_staging`` enabled, ``staged`` is the handle prefetched by
        the previous forward (or ``None`` on a miss), and ``prefetch`` asks the
        forward to start the next decoded batch's host copy + H2D on the copy
        stream after this batch's compute is enqueued.
        """
        lock_started = time.perf_counter()
        lock_start_ns = (time.perf_counter_ns()
                         if self._protocol_timing_enabled else 0)
        with self._model_lock:
            lock_wait_ms = (time.perf_counter() - lock_started) * 1000.0
            if self._protocol_timing_enabled:
                forward_stage_start_ns = time.perf_counter_ns()
                for item in retained:
                    if item.timing is not None:
                        item.timing.lock_start_ns = lock_start_ns
                        item.timing.forward_start_ns = forward_stage_start_ns
            runner = self.runner
            version = self.policy_version
            timing_rows = ([item.timing for item in retained
                            if item.timing is not None]
                           if self._protocol_timing_enabled else [])
            # With async staging, event[0] is recorded after the prefetch's H2D
            # was already enqueued, so ``gpu_h2d_ns`` measures the on-path wait
            # for that transfer, not its full off-path duration.  The split is
            # reported by ``staging_ms``/``staging_wait_enqueue_ms``/``prefetch_ms``.
            gpu_events: tuple[Any, Any, Any, Any] | None = None
            if (self.cuda_event_every and timing_rows and self.device.type == "cuda"
                    and self.simulated_forward_ms is None):
                sample_events = self._cuda_event_sequence % self.cuda_event_every == 0
                self._cuda_event_sequence += 1
                if sample_events:
                    try:
                        gpu_events = (torch.cuda.Event(enable_timing=True),
                                      torch.cuda.Event(enable_timing=True),
                                      torch.cuda.Event(enable_timing=True),
                                      torch.cuda.Event(enable_timing=True))
                    except Exception:  # noqa: BLE001 - diagnostics must not fail serving
                        with self._stats_lock:
                            self._stats["gpu_event_errors"] += 1
                    if gpu_events is not None and not self._record_gpu_stage_event(gpu_events[0]):
                        gpu_events = None
            # The CPU decode thread overlaps this forward and graph capture.
            # Page-locked staging is allocated once per static shape, under the
            # same lock that owns forward/reload/capture.  The hot path never
            # calls ``Tensor.pin_memory`` and never calls cudaHostAlloc again.
            staging_started = time.perf_counter()
            split = retained[0].scene_split
            use_narrow_split = split is not None and self.narrow_split_staging
            # R19 native split: both halves are already dense narrow CPU
            # batches, so staging is the plain per-dtype fill + H2D path.
            cpu_split = bool(use_narrow_split and split is not None
                             and split.has_cpu_halves())
            short_cpu: Rl6GpuBatch | None = None
            long_cpu: Rl6GpuBatch | None = None
            if cpu_split:
                assert split is not None
                short_cpu, long_cpu = split.cpu_halves()
            device_split: tuple[Rl6GpuBatch, Rl6GpuBatch] | None = None
            if self.async_staging:
                stager = self._async_staging
                if stager is None:
                    # A narrow split stages two exclusive slots per batch, so
                    # four buffers keep one split batch + one prefetch in
                    # flight; two remain the byte-identical default.
                    stager = _AsyncBatchStaging(
                        max_rows=self.max_batch_rows, device=self.device,
                        stream=(torch.cuda.Stream(device=self.device)
                                if self.device.type == "cuda" else None),
                        vectorized_copies=self.vectorized_copies,
                        buffers=self._async_staging_buffers)
                    self._async_staging = stager
                    with self._stats_lock:
                        self._stats["async_staging_active"] = True
                try:
                    if staged is None:
                        if cpu_split:
                            assert short_cpu is not None and long_cpu is not None
                            staged = stager.stage_split(short_cpu, long_cpu)
                        elif use_narrow_split:
                            assert split is not None
                            (short_index, short_widths), (long_index,
                                                          long_widths) = (
                                split.select_specs())
                            staged = stager.stage_split_selected(
                                batch, short_index=short_index,
                                short_widths=short_widths,
                                long_index=long_index,
                                long_widths=long_widths)
                        else:
                            staged = stager.stage(batch)
                    if isinstance(staged, _StagedSplit):
                        device_split = stager.wait_split(staged)
                    else:
                        device_batch = stager.wait(staged)
                except BaseException:
                    if staged is not None:
                        stager.abandon(staged)
                    raise
            elif use_narrow_split:
                assert split is not None
                if cpu_split:
                    assert short_cpu is not None and long_cpu is not None
                    if self.device.type == "cuda":
                        if self._pinned_staging is None:
                            self._pinned_staging = _PinnedBatchStaging(
                                max_rows=self.max_batch_rows, device=self.device,
                                vectorized_copies=self.vectorized_copies)
                        device_split = (
                            self._pinned_staging.prepare(short_cpu),
                            self._pinned_staging.prepare(long_cpu))
                    else:
                        device_split = (short_cpu.to(self.device),
                                        long_cpu.to(self.device))
                else:
                    (short_index, short_widths), (long_index, long_widths) = (
                        split.select_specs())
                    if self.device.type == "cuda":
                        if self._pinned_staging is None:
                            self._pinned_staging = _PinnedBatchStaging(
                                max_rows=self.max_batch_rows, device=self.device,
                                vectorized_copies=self.vectorized_copies)
                        device_split = (
                            self._pinned_staging.prepare_selected(
                                batch, index=short_index, widths=short_widths),
                            self._pinned_staging.prepare_selected(
                                batch, index=long_index, widths=long_widths))
                    else:
                        short, long = split.narrow_batches(batch)
                        device_split = (short.to(self.device),
                                        long.to(self.device))
            elif self.device.type == "cuda":
                if self._pinned_staging is None:
                    self._pinned_staging = _PinnedBatchStaging(
                        max_rows=self.max_batch_rows, device=self.device,
                        vectorized_copies=self.vectorized_copies)
                device_batch = self._pinned_staging.prepare(batch)
            else:
                device_batch = batch.to(self.device)
            staging_ms = (time.perf_counter() - staging_started) * 1000.0
            if staged is not None:
                with self._stats_lock:
                    if isinstance(staged, _StagedSplit):
                        self._stats["staging_wait_enqueue_ms"] += (
                            staged.short.wait_ms + staged.long.wait_ms)
                    else:
                        self._stats["staging_wait_enqueue_ms"] += staged.wait_ms
            if self._protocol_timing_enabled:
                staging_end_ns = time.perf_counter_ns()
                for item in retained:
                    if item.timing is not None:
                        item.timing.staging_end_ns = staging_end_ns
            if gpu_events is not None and not self._record_gpu_stage_event(gpu_events[1]):
                gpu_events = None
            with self._stats_lock:
                self._stats["model_lock_wait_ms"] += lock_wait_ms
                self._stats["staging_ms"] += staging_ms
            # Receipt ids are stable per request and key the sampling draw, so
            # two singleton batches never share batch-slot-0's uniform.
            receipt_ids = self._next_receipts(len(retained))
            greedy_rows = [self._connection_is_greedy(item.connection_id)
                           for item in retained]
            graph_before = (runner.captures, runner.replays, runner.eager_fallbacks)
            if self._protocol_timing_enabled:
                forward_exec_start_ns = time.perf_counter_ns()
                for item in retained:
                    if item.timing is not None:
                        item.timing.forward_exec_start_ns = forward_exec_start_ns
            forward_started = time.perf_counter()
            forward_exec_end_ns = 0
            # If anything after the D2H submission fails, the slot must not
            # stay busy waiting for a finalize handle that will never exist.
            pending_fetch: _PendingRawFetch | None = None
            try:
                with torch.no_grad(), precision_scope(self.device, self.use_bf16):
                    # ``_model_lock`` serializes graph replay and the one packed
                    # raw fetch; sampling, log-softmax and outcome scoring run
                    # later in ``_finalize_batch`` on the CPU finalize thread.
                    if self.simulated_forward_ms is not None:
                        # Benchmark-only simulation of one GPU forward; the
                        # decode, batching, drafts, CommitAck and writer paths
                        # remain the real production code.
                        if self.simulated_forward_ms:
                            # The configured latency is for a full 512-row
                            # production forward; scale it with the actual
                            # batch so a tiny batch is not charged a full
                            # 512-row GPU cost.
                            scaled_ms = (self.simulated_forward_ms
                                         * min(batch.batch_size, 512) / 512.0)
                            scaled_ms += self.simulated_forward_fixed_ms or 0.0
                            time.sleep(scaled_ms / 1000.0)
                        output = self._simulated_output(device_batch)
                    elif device_split is not None:
                        # Short graph -> copy into the shared pack -> long graph.
                        output = split.run_staged(runner, *device_split)
                    elif split is not None:
                        output = split.run(runner, device_batch)
                    else:
                        output = runner.run(device_batch, validate=False, clone=False)
                    if gpu_events is not None and not self._record_gpu_stage_event(
                            gpu_events[2]):
                        gpu_events = None
                    fetch_started_ns = time.perf_counter_ns() if gpu_events else 0
                    raw_host = self._fetch_raw(
                        batch, output,
                        event=(None if gpu_events is None else gpu_events[3]))
                    if isinstance(raw_host, _PendingRawFetch):
                        pending_fetch = raw_host
                    fetch_ns = time.perf_counter_ns() - fetch_started_ns if gpu_events else 0
                if self._protocol_timing_enabled:
                    forward_exec_end_ns = time.perf_counter_ns()
                if gpu_events is not None:
                    if pending_fetch is None:
                        self._measure_gpu_events(gpu_events, timing_rows, fetch_ns)
                    else:
                        pending_fetch.timing = (gpu_events, timing_rows, fetch_ns)
            except Rl6InferenceError as error:
                if pending_fetch is not None:
                    pending_fetch.pool.abandon(pending_fetch.slot)
                if self._protocol_timing_enabled:
                    forward_exec_end_ns = time.perf_counter_ns()
                forward_ms = (time.perf_counter() - forward_started) * 1000.0
                with self._stats_lock:
                    self._stats["forward_ms"] += forward_ms
                if staged is not None and self._async_staging is not None:
                    self._async_staging.abandon(staged)
                for item in retained:
                    self._refuse(item, error.code, error.detail)
                return None
            except Exception as error:  # noqa: BLE001 - device failure is fatal
                if pending_fetch is not None:
                    pending_fetch.pool.abandon(pending_fetch.slot)
                if self._protocol_timing_enabled:
                    forward_exec_end_ns = time.perf_counter_ns()
                forward_ms = (time.perf_counter() - forward_started) * 1000.0
                with self._stats_lock:
                    self._stats["forward_ms"] += forward_ms
                if staged is not None and self._async_staging is not None:
                    self._async_staging.abandon(staged)
                for item in retained:
                    self._refuse(item, "forward_failed",
                                 f"{type(error).__name__}:{str(error)[:_ERROR_DETAIL_CHARS]}",
                                 fatal=True)
                return None
            forward_ms = (time.perf_counter() - forward_started) * 1000.0
            with self._stats_lock:
                self._stats["cuda_graph_captures"] += runner.captures - graph_before[0]
                self._stats["cuda_graph_replays"] += runner.replays - graph_before[1]
                self._stats["cuda_graph_eager_fallbacks"] += (
                    runner.eager_fallbacks - graph_before[2])
                self._stats["compile_inference_active"] = bool(runner.compiled)
                self._stats["compile_inference_error"] = runner.compile_error
                self._stats["compile_fallback_reason"] = (
                    runner.compile_fallback_reason)
        if staged is not None and self._async_staging is not None:
            # Reuse must wait for the stream event even when D2H is deferred.
            # ``release`` returns False when a failed release-event record could
            # not be recovered by a synchronize: the slot stays quarantined and
            # the batch is refused fatally rather than risking a stale read.
            # Release before prefetching the next batch so a quarantine failure
            # never orphans a freshly staged next slot.
            stager = self._async_staging
            if not stager.release(staged):
                if isinstance(raw_host, _PendingRawFetch):
                    # The D2H was already submitted; its finalize handle will
                    # never be consumed because this batch is refused, so do
                    # not leave the pinned slot busy until shutdown.
                    raw_host.pool.abandon(raw_host.slot)
                with self._stats_lock:
                    self._stats["staging_release_event_errors"] = (
                        stager.release_event_errors)
                    self._stats["staging_release_event_recoveries"] = (
                        stager.release_event_recoveries)
                    self._stats["staging_release_sync_errors"] = (
                        stager.release_sync_errors)
                    self._stats["staging_quarantined_slots"] = list(
                        stager.quarantined_slots)
                    self._stats["staging_last_release_error"] = (
                        stager.last_release_error)
                for item in retained:
                    self._refuse(
                        item, "staging_release_event",
                        "staging slot quarantined after a failed release "
                        f"event and synchronize: {stager.last_release_error}",
                        fatal=True)
                return None
        # R19: the current batch's packed D2H is already enqueued and its input
        # slots are released (event-ordered on compute stream), so filling the
        # next batch's pinned host buffers and enqueueing its copy-stream H2D
        # can never delay ``gpu_d2h``.  In compact mode all graphs are captured
        # before serving, so lock-free prefetch cannot race CUDA stream capture
        # (``cudaErrorStreamCaptureUnsupported``); in legacy lazy-capture mode,
        # keep ``_model_lock`` around prefetch so ``pin_memory=True`` never
        # overlaps a concurrent probe/reload graph capture.
        if prefetch and self.async_staging:
            if (self._compact_plan is not None
                    or self.device.type != "cuda"
                    or not self._use_cuda_graph):
                self._prefetch_next()
            else:
                with self._model_lock:
                    self._prefetch_next()
        if self._protocol_timing_enabled:
            forward_stage_end_ns = time.perf_counter_ns()
            for item in retained:
                if item.timing is not None:
                    item.timing.forward_exec_end_ns = forward_exec_end_ns
                    item.timing.forward_end_ns = forward_stage_end_ns
        return (retained, batch, raw_host, version, receipt_ids,
                greedy_rows, forward_ms)

    def _measure_gpu_events(self, gpu_events: tuple[Any, ...],
                            timing_rows: list[Any], fetch_ns: int) -> None:
        try:
            h2d_ns = max(1, round(
                gpu_events[0].elapsed_time(gpu_events[1]) * 1e6))
            exec_ns = max(1, round(
                gpu_events[1].elapsed_time(gpu_events[2]) * 1e6))
            d2h_ns = max(1, round(
                gpu_events[2].elapsed_time(gpu_events[3]) * 1e6))
        except Exception:  # noqa: BLE001 - diagnostics only
            h2d_ns = exec_ns = d2h_ns = 0
            with self._stats_lock:
                self._stats["gpu_event_errors"] += 1
        else:
            with self._stats_lock:
                self._stats["gpu_event_sampled_batches"] += 1
        for timing in timing_rows:
            timing.gpu_h2d_ns = h2d_ns
            timing.gpu_exec_ns = exec_ns
            timing.gpu_d2h_ns = d2h_ns
            timing.gpu_fetch_ns = fetch_ns

    def _await_raw_fetch(
            self, raw_host: torch.Tensor | _PendingRawFetch) -> torch.Tensor:
        """Wait one async D2H on the finalize thread and release its slot."""
        if isinstance(raw_host, _PendingRawFetch):
            started = time.perf_counter_ns() if raw_host.timing else 0
            result = raw_host.wait()
            if raw_host.timing is not None:
                events, timings, issue = raw_host.timing
                self._measure_gpu_events(
                    events, timings, issue + time.perf_counter_ns() - started)
            return result
        return raw_host

    def _finalize_batch(self, retained: list[_PendingRow], batch: Rl6GpuBatch,
                        raw_host: torch.Tensor | _PendingRawFetch, version: int,
                        receipt_ids: list[int], greedy_rows: list[bool],
                        forward_ms: float) -> None:
        """Build drafts, bind receipts and deliver replies off the GPU lock."""
        raw_host = self._await_raw_fetch(raw_host)
        if self._protocol_timing_enabled:
            finalize_start_ns = time.perf_counter_ns()
            for item in retained:
                if item.timing is not None:
                    item.timing.finalize_start_ns = finalize_start_ns
        classes = self.config.outcome_classes
        action_len = batch.action_len
        raw_np = raw_host.numpy()
        split = retained[0].scene_split
        if split is not None:
            raw_np = raw_np[split.restore]
            assert split.original is not None
            batch = split.original
            retained[0].scene_split = None
        score_started = time.perf_counter()
        packed_host = self._score_batch_cpu(
            raw_np[:, :action_len],
            raw_np[:, action_len:action_len + classes],
            raw_np[:, action_len + classes],
            batch, version, receipt_ids, greedy_rows)
        with self._stats_lock:
            self._stats["score_ms"] += (time.perf_counter() - score_started) * 1000.0
        # Vectorized host unpack: avoid per-row Python float list conversions
        # on the 416-worker Decide reply path.
        packed_np = packed_host.numpy()
        logits_np = packed_np[:, :classes]
        probs_np = packed_np[:, classes:2 * classes]
        hp_np = packed_np[:, 2 * classes + _PACKED_HP_OFFSET].tolist()
        val_np = packed_np[:, 2 * classes + _PACKED_VALUE_OFFSET].tolist()
        act_np = packed_np[:, 2 * classes + _PACKED_ACTION_OFFSET].astype(np.int64).tolist()
        logp_np = packed_np[:, 2 * classes + _PACKED_LOGP_OFFSET].tolist()
        legal_mask = np.isfinite(logits_np)
        has_any_legal = legal_mask.any(axis=1).tolist()
        first_legal = legal_mask.argmax(axis=1).tolist()

        ascensions = (batch.ascension.tolist() if batch.ascension is not None
                      else [0] * len(retained))
        scene_masks = batch.global_mask[:, GLOBAL_SCENE_FAMILY_INDEX].tolist()
        scene_families = batch.global_nums[:, GLOBAL_SCENE_FAMILY_INDEX].tolist()
        catalog_lens = batch.action_valid.sum(dim=1).tolist()
        combat_family = int(schema.SceneFamily.COMBAT)
        use_bin_sidecar = self.sidecar_format == "bin"
        drafts: list[_Draft] = []
        for index, item in enumerate(retained):
            hp_target = float(hp_np[index])
            value = float(val_np[index])
            action = int(act_np[index])
            logp = float(logp_np[index])
            ascension = int(ascensions[index])
            if item.outcome_class is None:
                if item.terminal:
                    raise Rl6InferenceError(
                        "terminal_outcome_class",
                        "a terminal row must name its explicit outcome class")
                if not has_any_legal[index]:
                    raise Rl6InferenceError(
                        "no_legal_outcome_class", "no outcome class is legal")
                outcome_class = int(first_legal[index])
            else:
                outcome_class = item.outcome_class
                if outcome_class >= classes or not bool(legal_mask[index, outcome_class]):
                    raise Rl6InferenceError(
                        "outcome_class_illegal",
                        f"class {outcome_class} is not legal at ascension {ascension}")
            combat = (int(scene_masks[index]) == NUM_PRESENT
                      and int(scene_families[index]) == combat_family)
            catalog_len = int(catalog_lens[index])
            if use_bin_sidecar and item.lightweight:
                # ``probs_np`` is a private array copied out of this batch's
                # pinned host slot and never written afterwards.  Both readers
                # (``acknowledge_commit`` / ``encode_binary_sidecar``) only read
                # the row, so the slice can be referenced instead of copied.
                probs_payload: Any = probs_np[index]
                vlogits_payload: Any = ()
            else:
                probs_payload = probs_np[index].tolist()
                row_logits = logits_np[index].tolist()
                vlogits_payload = [
                    None if not math.isfinite(v) else float(v) for v in row_logits
                ]
            if (use_bin_sidecar and item.lightweight
                    and item.responder is not None
                    and self.require_commit_ack):
                # Live TCP binary-sidecar hot path: a slotted record instead of
                # an 18-key dict per Decide row.  ``acknowledge_commit`` mutates
                # these attributes in place and ``encode_binary_sidecar`` reads
                # them directly; every other path keeps exact dict rows.
                drafts.append(_LiveDraft(
                    trajectory_id=item.episode_id,
                    step=item.step_index,
                    action=action,
                    old_logp=logp,
                    outcome_probs=probs_payload,
                    value=value,
                    combat=combat,
                    ascension=ascension,
                    policy_version=version,
                    snapshot_id=item.snapshot_id,
                    action_index=action,
                    row_index=index,
                    catalog_len=catalog_len,
                    arm="greedy" if greedy_rows[index] else "control",
                    committed=False,
                ))
                continue
            if (use_bin_sidecar and item.lightweight
                    and item.responder is not None):
                # Compact live-only draft: the binary sidecar writer reads the
                # canonical names below, and acknowledge_commit fills every
                # native field.  Avoids inserting ~14 keys per row that a bin
                # ack would immediately overwrite.
                drafts.append({
                    "action": action,
                    "old_logp": logp,
                    "arm": "greedy" if greedy_rows[index] else "control",
                    "step": item.step_index,
                    "trajectory_id": item.episode_id,
                    "outcome_probs": probs_payload,
                    "value": value,
                    "combat": combat,
                    "ascension": ascension,
                    "policy_version": version,
                    "snapshot_id": item.snapshot_id,
                    "action_index": action,
                    "row_index": index,
                    "catalog_len": catalog_len,
                    "boundary_probs": None,
                    RL6_SIDECAR_COMMITTED_FIELD: False,
                    RL6_SIDECAR_NEXT_SNAPSHOT_FIELD: None,
                    RL6_SIDECAR_COMMIT_STATUS_FIELD: None,
                })
                continue
            drafts.append({
                # Canonical 4C aliases.
                "action": action,
                "old_logp": logp,
                "arm": "greedy" if greedy_rows[index] else "control",
                "step": item.step_index,
                "trajectory_id": item.episode_id,
                "outcome_probs": probs_payload,
                "value": value,
                "combat": combat,
                "ascension": ascension,
                "terminal": item.terminal,
                "reward": item.reward,
                "outcome_class": outcome_class,
                "hp_target": hp_target,
                "boundary_probs": None,
                # Existing 4B fields stay present for operators and tests.
                "action_index": action,
                "behavior_logp": logp,
                "value_logits": vlogits_payload,
                "hp": hp_target,
                "policy_version": version,
                "snapshot_id": item.snapshot_id,
                "control_token": item.control_token,
                "connection_id": item.connection_id,
                "episode_id": item.episode_id,
                "step_index": item.step_index,
                "receipt_id": receipt_ids[index],
                "row_index": index,
                "catalog_len": catalog_len,
                RL6_SIDECAR_COMMITTED_FIELD: False,
                RL6_SIDECAR_NEXT_SNAPSHOT_FIELD: None,
                RL6_SIDECAR_COMMIT_STATUS_FIELD: None,
            })
        if self.require_commit_ack:
            # Decide answers immediately.  The row stays in flight until its
            # native CommitAck arrives; no shard write is on the reply path.
            for index, item in enumerate(retained):
                item.draft = drafts[index]
            self._remember_pending_batch(receipt_ids, retained)
            if self._protocol_timing_enabled:
                reply_ready_ns = time.perf_counter_ns()
                for index, item in enumerate(retained):
                    if item.timing is not None:
                        item.timing.arm = ("greedy" if greedy_rows[index]
                                           else "control")
                        item.timing.policy_version = version
                        item.timing.reply_ready_ns = reply_ready_ns
            # The protocol fast path returns one whole forward batch with a
            # single cross-thread wakeup instead of one Future per row.
            deliveries: list[tuple[Any, ...]] = []
            for index, item in enumerate(retained):
                if item.responder is not None:
                    draft = drafts[index]
                    action_index = (draft.action_index
                                    if isinstance(draft, _LiveDraft)
                                    else int(draft["action_index"]))
                    deliveries.append((item.responder,
                                       int(DirectReceiptStatus.Delivered),
                                       action_index,
                                       int(receipt_ids[index]), "",
                                       item.timing))
                elif item.future is not None and not item.future.done():
                    item.future.set_result(self._decision(item, drafts[index], None))
            if deliveries:
                self._deliver_batch(deliveries)
            # R19: reply first, bookkeeping second.  These counters are read by
            # an operator afterwards, never by the delivery itself.
            self._note_finalize_stats(retained, greedy_rows, forward_ms)
            return
        emission = self._emit_page([item.frame for item in retained], drafts, version)
        if self._protocol_timing_enabled:
            reply_ready_ns = time.perf_counter_ns()
            for index, item in enumerate(retained):
                if item.timing is not None:
                    item.timing.arm = ("greedy" if greedy_rows[index] else "control")
                    item.timing.policy_version = version
                    item.timing.reply_ready_ns = reply_ready_ns
        deliveries = []
        for index, item in enumerate(retained):
            if item.responder is not None:
                draft = drafts[index]
                action_index = (draft.action_index
                                if isinstance(draft, _LiveDraft)
                                else int(draft["action_index"]))
                deliveries.append((item.responder,
                                   int(DirectReceiptStatus.Delivered),
                                   action_index,
                                   int(receipt_ids[index]), "",
                                   item.timing))
            elif item.future is not None and not item.future.done():
                item.future.set_result(self._decision(item, drafts[index], emission))
        if deliveries:
            self._deliver_batch(deliveries)
        with self._stats_lock:
            self._stats["rows"] += len(retained)
        self._note_finalize_stats(retained, greedy_rows, forward_ms)

    def _note_finalize_stats(self, retained: list[_PendingRow],
                             greedy_rows: list[bool], forward_ms: float) -> None:
        """Bookkeeping moved after the Decide reply on the finalize thread."""
        with self._stats_lock:
            self._stats["batches"] += 1
            self._stats["rows_forwarded"] += len(retained)
            self._stats["greedy_rows_forwarded"] += sum(greedy_rows)
            self._stats["forward_ms"] += forward_ms
            if self._pinned_staging is not None:
                self._stats["pinned_staging_allocations"] = (
                    self._pinned_staging.allocations)
                self._stats["pinned_staging_batches"] = self._pinned_staging.batches
                self._stats["pinned_staging_copy_calls"] = (
                    self._pinned_staging.copy_calls)
            elif self._async_staging is not None:
                self._stats["pinned_staging_allocations"] = (
                    self._async_staging.allocations)
                self._stats["pinned_staging_batches"] = self._async_staging.batches
                self._stats["pinned_staging_copy_calls"] = (
                    self._async_staging.copy_calls)
            self._stats["raw_pack_calls"] = self._raw_pack_calls

    def _decision(self, item: _PendingRow, draft: _Draft,
                  emission: _PageEmission | None) -> Rl6Decision:
        if isinstance(draft, _LiveDraft):
            action_index = draft.action_index
            behavior_logp = draft.old_logp
            value_logits: tuple[float | None, ...] = ()
            hp = draft.hp_target
            policy_version = draft.policy_version
            receipt_id = draft.receipt_id
        else:
            action_index = draft["action_index"]
            behavior_logp = draft["behavior_logp"]
            value_logits = tuple(draft["value_logits"])
            hp = draft["hp"]
            policy_version = draft["policy_version"]
            receipt_id = draft["receipt_id"]
        return Rl6Decision(
            action_index=action_index,
            behavior_logp=behavior_logp,
            value_logits=value_logits,
            hp=hp,
            policy_version=policy_version,
            snapshot_id=item.snapshot_id,
            control_token=item.control_token,
            episode_id=item.episode_id,
            step_index=item.step_index,
            receipt_id=receipt_id,
            row_index=draft.row_index if isinstance(draft, _LiveDraft)
            else draft["row_index"],
            catalog_len=draft.catalog_len if isinstance(draft, _LiveDraft)
            else draft["catalog_len"],
            page_id=None if emission is None else emission.page_id,
            page_path=None if emission is None else str(emission.page_path),
            sidecar_path=None if emission is None else str(emission.sidecar_path))

    def _simulated_output(self, batch: Rl6GpuBatch) -> Rl6ForwardOutput:
        """A finite, legal synthetic forward for local throughput benchmarks."""
        rows = batch.batch_size
        device = batch.entity_kind.device
        return Rl6ForwardOutput(
            scores=torch.zeros((rows, batch.action_len), dtype=torch.float32,
                               device=device),
            outcome_logits=torch.zeros((rows, self.config.outcome_classes),
                                       dtype=torch.float32, device=device),
            hp=torch.ones((rows,), dtype=torch.float32, device=device),
            pooled=torch.zeros((rows, 1), dtype=torch.float32, device=device))

    def _fetch_raw(self, batch: Rl6GpuBatch, output: Any, *,
                   event: Any = None) -> torch.Tensor | _PendingRawFetch:
        """One packed D2H copy of ``scores | outcome logits | hp``.

        With ``async_fetch`` the return value is a :class:`_PendingRawFetch`
        handle: the single D2H and its completion event are submitted under the
        model lock, but the synchronous wait moves to the finalize thread.  The
        default path still returns a private CPU clone after synchronizing, so
        CPU/default behavior is unchanged.  On CPU the opt-in path runs the
        same slot/event protocol with an already-ready event; it is a
        lifecycle/numerics stand-in, not a CPU speed path.  The three device
        slices are packed into a pre-allocated device staging buffer first, so
        there is exactly one contiguous D2H copy on both paths.
        """
        rows = batch.batch_size
        classes = self.config.outcome_classes
        action_len = int(output.scores.shape[-1])
        width = action_len + classes + 1
        async_fetch = bool(getattr(self, "async_fetch", False))
        if not async_fetch and self.device.type != "cuda":
            packed = torch.empty((rows, width), dtype=torch.float32)
            packed[:, :action_len] = output.scores.float()
            packed[:, action_len:action_len + classes] = output.outcome_logits.float()
            packed[:, action_len + classes] = output.hp.float()
            self._raw_pack_calls += 3
            return packed
        if async_fetch:
            with self._async_fetch_pools_lock:
                pool = self._async_fetch_pools.get(width)
                if pool is None:
                    pool = _AsyncRawFetchPool(
                        max_rows=max(self.max_batch_rows, rows),
                        width=width, device=self.device)
                    self._async_fetch_pools[width] = pool
            if rows > pool.max_rows:
                raise ValueError("rl6_async_fetch_rows_exceed_capacity")
            slot = pool.acquire()
            try:
                device = slot.device[:rows]
                self._raw_pack_calls += _pack_raw_views(
                    output, device, action_len=action_len, classes=classes,
                    vectorized=self.vectorized_copies)
                slot.host[:rows].copy_(
                    device, non_blocking=self.device.type == "cuda")
                if event is not None:
                    self._record_gpu_stage_event(event)
                # Record on the same current stream that just received the
                # single packed D2H.  The finalize thread waits this event,
                # never the forwarding thread's lock.
                pool.submit(slot)
            except BaseException:
                pool.abandon(slot)
                raise
            return pool.handle(slot, rows)
        # Width-keyed pinned staging avoids repeated cudaHostAlloc/cudaFreeHost
        # whenever live batches alternate between action_len=16 and 32/64.
        cached = self._raw_buffers.get(width)
        if cached is None or cached[0].shape[0] < rows:
            capacity = max(self.max_batch_rows, rows)
            raw_host = torch.empty((capacity, width), dtype=torch.float32,
                                   pin_memory=True)
            raw_device = torch.empty((capacity, width), dtype=torch.float32,
                                     device=self.device)
            self._raw_buffers[width] = (raw_host, raw_device)
        else:
            raw_host, raw_device = cached
        device = raw_device[:rows]
        self._raw_pack_calls += _pack_raw_views(
            output, device, action_len=action_len, classes=classes,
            vectorized=self.vectorized_copies)
        host = raw_host[:rows]
        host.copy_(device, non_blocking=True)
        if event is not None:
            # Optional diagnostic event: it is recorded after the D2H enqueue
            # and before the sync, so elapsed_time measures the transfer only.
            self._record_gpu_stage_event(event)
        # One sync for the one packed D2H copy; nothing else is read from device.
        torch.cuda.current_stream(self.device).synchronize()
        return host.clone()

    def _score_batch_cpu(self, scores: Any, outcome_logits: Any, hp: Any,
                         batch: Rl6GpuBatch, policy_version: int,
                         receipt_ids: list[int],
                         greedy_rows: list[bool] | None = None) -> torch.Tensor:
        """Score, sample and pack one raw host batch with vectorised NumPy.

        This runs on the finalize thread, after ``_model_lock`` has been
        released.  The arithmetic reproduces the old device-side torch path:
        log-softmax normalises over **all** actions (the model already stores
        ``-inf`` for illegal ones), then the validity mask only selects the
        greedy argmax and repairs an impossible categorical draw to the last
        legal action.  Outcome probabilities are a numerically stable softmax
        with a uniform fallback for a row whose classes are all unreachable.

        Returns the canonical ``[rows, 2*classes+4]`` float32 CPU pack used by
        :meth:`_finalize_batch` (see ``_PACKED_*``).
        """
        classes = self.config.outcome_classes
        scores_np = np.asarray(scores, dtype=np.float32)
        rows, action_count = scores_np.shape
        if len(receipt_ids) != rows:
            raise ValueError("rl6_receipt_row_mismatch")
        logits = scores_np / np.float32(self.temperature)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            row_max = np.max(logits, axis=-1, keepdims=True)
            shifted = logits - row_max
            logp = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
            valid = np.asarray(batch.action_valid.numpy(), dtype=bool)
            greedy = [bool(value) for value in
                      ([] if greedy_rows is None else greedy_rows)]
            if len(greedy) != rows:
                greedy = [self.action_selection == "greedy"] * rows
            greedy_mask = np.asarray(greedy, dtype=bool)
            masked_logits = np.where(valid, logits, -np.inf)
            if bool(greedy_mask.all()):
                actions_np = masked_logits.argmax(-1)
            else:
                if self.action_selection == "greedy":
                    sampled = masked_logits.argmax(-1)
                else:
                    # The uniforms are the exact old float32 draws; SplitMix64
                    # replaces only their source (see ``_uniforms_np``).
                    uniforms = self._uniforms_np(receipt_ids, policy_version).astype(
                        np.float32)
                    cumulative = np.cumsum(np.exp(logp), axis=-1)
                    sampled = (cumulative < uniforms[:, None]).sum(-1).astype(
                        np.int64)
                    np.minimum(sampled, action_count - 1, out=sampled)
                    last_legal = (action_count - 1) - valid[:, ::-1].argmax(-1)
                    legal_choice = valid[np.arange(rows), sampled]
                    sampled = np.where(legal_choice, sampled, last_legal)
                if bool(greedy_mask.any()):
                    greedy_actions = masked_logits.argmax(-1)
                    actions_np = np.where(greedy_mask, greedy_actions, sampled)
                else:
                    actions_np = sampled
            selected_logp = logp[np.arange(rows), actions_np]
            outcome_np = np.asarray(outcome_logits, dtype=np.float32)
            outcome_max = np.max(outcome_np, axis=-1, keepdims=True)
            exp_class = np.exp(outcome_np - outcome_max)
            exp_class[~np.isfinite(exp_class)] = 0.0
            total = exp_class.sum(axis=-1, keepdims=True)
            zero_rows = total <= 0.0
            if bool(zero_rows.any()):
                # Every class was -inf: an explicit legal-first-class contract
                # does not exist for an impossible forward, so use the uniform
                # 1/classes fallback instead of torch's NaN.
                exp_class = np.where(zero_rows, np.float32(1.0), exp_class)
                total = np.where(zero_rows, np.float32(classes), total)
            probs = exp_class / total
            ascension = (np.asarray(batch.ascension.numpy(), dtype=np.int64)
                         if batch.ascension is not None
                         else np.zeros(rows, dtype=np.int64))
            values = np.einsum("bi,bi->b", probs.astype(np.float64),
                               self._reward_table_np[ascension])
        hp_np = np.asarray(hp, dtype=np.float32)
        if (not bool(np.isfinite(selected_logp).all())
                or not bool(np.isfinite(values).all())
                or not bool(np.isfinite(hp_np).all())
                or not bool(np.isfinite(probs).all())):
            raise Rl6InferenceError(
                "non_finite_output",
                "model produced non-finite logp/value/hp/probs on legal outputs")
        packed = np.empty((rows, _packed_width(classes)), dtype=np.float32)
        packed[:, :classes] = outcome_np
        packed[:, classes:2 * classes] = probs
        packed[:, 2 * classes + _PACKED_HP_OFFSET] = hp_np
        packed[:, 2 * classes + _PACKED_VALUE_OFFSET] = values.astype(np.float32)
        packed[:, 2 * classes + _PACKED_ACTION_OFFSET] = actions_np.astype(np.float32)
        packed[:, 2 * classes + _PACKED_LOGP_OFFSET] = selected_logp
        return torch.from_numpy(packed)

    def _score_and_fetch(self, batch: Rl6GpuBatch, output: Any,
                         policy_version: int,
                         receipt_ids: list[int],
                         greedy_rows: list[bool] | None = None) -> torch.Tensor:
        """Compatibility helper: fetch the raw host pack, then score it on CPU.

        Production calls :meth:`_fetch_raw` under ``_model_lock`` and
        :meth:`_score_batch_cpu`` later on the finalize thread; this one-shot
        form preserves the old callable for diagnostics and tests.
        """
        classes = self.config.outcome_classes
        action_len = int(output.scores.shape[-1])
        raw = self._fetch_raw(batch, output)
        if isinstance(raw, _PendingRawFetch):
            raw = raw.wait()
        return self._score_batch_cpu(
            raw[:, :action_len],
            raw[:, action_len:action_len + classes],
            raw[:, action_len + classes],
            batch, policy_version, receipt_ids, greedy_rows)

    def _uniforms_np(self, receipt_ids: list[int],
                     policy_version: int) -> np.ndarray:
        """The per-receipt sampling draw as uint64-wrapping SplitMix64.

        Formula, with every addition/multiplication modulo ``2**64``::

            state = uint64(sampling_seed)
                    + uint64(policy_version) * 0x9E3779B97F4A7C15
                    + uint64(receipt_id)     * 0xD1B54A32D192ED03
            z = state + 0x9E3779B97F4A7C15
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB
            z = z ^ (z >> 31)
            draw = (z >> 11) * (1 / 2**53)       # exactly [0, 1)

        The vectorised form is the single source of truth: :meth:`_uniform`
        simply materialises one element, so scalar and batch draws are
        bit-for-bit identical and neither uses hashlib.
        """
        try:
            receipts = np.asarray(receipt_ids, dtype=np.uint64)
        except OverflowError:
            receipts = np.asarray(
                [int(rid) & _U64_MASK for rid in receipt_ids], dtype=np.uint64)
        seed = int(self.sampling_seed) & _U64_MASK
        version = int(policy_version) & _U64_MASK
        # Scalar seed/version mixing uses Python integers with an explicit mask:
        # numpy scalar multiply warns on the intended uint64 wraparound.
        base = (seed + version * int(_SPLITMIX_GOLDEN)) & _U64_MASK
        state = np.uint64(base) + receipts * _SPLITMIX_RECEIPT
        z = state + _SPLITMIX_GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_MIX1
        z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_MIX2
        z = z ^ (z >> np.uint64(31))
        return (z >> _SPLITMIX_FINAL_SHIFT).astype(np.float64) * _SPLITMIX_UNIT

    def _uniform(self, receipt_id: int, policy_version: int) -> float:
        """The per-request sampling draw, stable only for its own receipt."""
        return float(self._uniforms_np([receipt_id], policy_version)[0])

    def _connection_is_greedy(self, connection_id: int) -> bool:
        """The per-connection action arm, including explicit all-greedy mode.

        The arm is fixed for a runtime's lifetime, so a small dict cache avoids
        repeating the Bresenham arithmetic twice per CommitAck (the arm and the
        observation-arm check) and once per forwarded row.
        """
        cached = self._greedy_cache.get(connection_id)
        if cached is None:
            cached = (self.action_selection == "greedy"
                      or greedy_connection(connection_id,
                                           self.greedy_worker_fraction))
            if len(self._greedy_cache) > 65536:  # bounded; ids are monotonic
                self._greedy_cache.clear()
            self._greedy_cache[connection_id] = cached
        return cached

    def _is_observation_arm(self, connection_id: int) -> bool:
        """True when this greedy row must never enter a training shard.

        The 5% arm is enabled by a positive ``greedy_worker_fraction``.  A
        legacy ``--greedy`` runtime that still writes shards is the sole policy
        (it is how the old eval/test path trains), so it is not an observation
        arm; eval-only has no shard directory and therefore never trains.
        """
        if not self._connection_is_greedy(connection_id):
            return False
        return self.greedy_worker_fraction > 0.0 or self.shard_dir is None

    def _episode_log_loop(self) -> None:
        """Append terminal episodes off the Decide/CommitAck hot path."""
        assert self._episode_log_queue is not None
        assert self.episode_log_path is not None
        while True:
            record = self._episode_log_queue.get()
            if record is None:
                return
            try:
                line = json.dumps(record, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False)
                with self.episode_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
                with self._stats_lock:
                    self._stats["episode_log_rows"] += 1
            except (OSError, TypeError, ValueError) as error:
                with self._stats_lock:
                    self._stats["episode_log_errors"] += 1
                self._episode_log_error = error

    def _enqueue_episode(self, record: dict[str, Any]) -> None:
        queue_ = self._episode_log_queue
        if queue_ is None:
            return
        try:
            queue_.put_nowait(record)
        except queue.Full:
            # The hot path never waits on disk.  A full queue is a bounded loss
            # (counted in the report), never backpressure on native workers.
            with self._stats_lock:
                self._stats["episode_log_dropped"] += 1

    def _next_step(self, control_token: int) -> int:
        with self._step_lock:
            step = self._episode_steps.get(control_token, 0)
            self._episode_steps[control_token] = step + 1
            if len(self._episode_steps) > 4096:
                self._episode_steps.pop(next(iter(self._episode_steps)))
            return step

    def _next_receipts(self, count: int) -> list[int]:
        with self._receipt_lock:
            start = self._receipt_sequence + 1
            self._receipt_sequence += count
        return list(range(start, start + count))

    def _count_refusal(self, code: str) -> None:
        with self._stats_lock:
            self._stats["rows_refused"] += 1
            refused = self._stats["refused"]
            refused[code] = refused.get(code, 0) + 1

    def _deliver_batch(self, deliveries: list[tuple[Any, ...]]) -> None:
        """Best-effort cross-thread reply delivery that is safe during shutdown.

        ``_finalize_batch`` runs on its own thread while the protocol loop can
        close concurrently.  A missing or closed loop is a deliberate no-op (any
        Futures were already resolved by the caller); a ``RuntimeError`` from a
        racing close is swallowed so ``_finalize_loop`` never converts a
        successful batch into spurious per-row ``batch_failed`` refusals.
        """
        if not deliveries:
            return
        schedule_ns = (time.perf_counter_ns()
                       if self._protocol_timing_enabled else 0)
        if schedule_ns:
            for delivery in deliveries:
                if len(delivery) == 6 and delivery[5] is not None:
                    delivery[5].schedule_ns = schedule_ns
        loop = self._protocol_loop
        deliver = self._protocol_deliver
        if loop is None or deliver is None:
            return
        try:
            if loop.is_closed():
                return
            loop.call_soon_threadsafe(deliver, deliveries)
        except RuntimeError:
            return

    def _refuse(self, item: _PendingRow, code: str, detail: str = "", *,
                fatal: bool = False) -> None:
        self._count_refusal(code)
        if item.responder is not None:
            loop = self._protocol_loop
            deliver = self._protocol_deliver
            if loop is not None and deliver is not None:
                status = (DirectReceiptStatus.EnvCrash if fatal
                          else DirectReceiptStatus.NotStarted)
                try:
                    if loop.is_closed():
                        return
                    loop.call_soon_threadsafe(
                        deliver,
                        [(item.responder, int(status), 0, 0, detail[:4096],
                          item.timing)])
                except RuntimeError:
                    # ``asyncio.run`` closed the loop before the forward/batch
                    # thread drained its queue; a late refusal must never make
                    # ``runtime.close()`` throw away the Gate 3 report.
                    return
            return
        if item.future is not None and not item.future.done():
            item.future.set_exception(Rl6InferenceError(code, detail, fatal=fatal))

    # -- immutable shard emission (background writer) --------------------
    def _emit_page(self, frames: list[bytes], drafts: list[_Draft],
                   policy_version: int) -> _PageEmission | None:
        """Queue one page for the writer; offline scoring waits for its result."""
        if self.shard_dir is None:
            return None
        if len(frames) != len(drafts) or not frames:
            raise Rl6InferenceError("page_shape", "frames and drafts disagree", fatal=True)
        done: Future[_PageEmission] = Future()
        self._put_page_job(_PageJob(
            frames=tuple(frames),
            drafts=tuple(_copy_draft(draft) for draft in drafts),
            policy_version=policy_version, done=done))
        try:
            return done.result(timeout=self.request_timeout_s + 60.0)
        except Rl6InferenceError:
            raise
        except BaseException as error:
            raise Rl6InferenceError(
                "page_flush_failed", f"{type(error).__name__}:{str(error)[:512]}",
                fatal=True) from error

    def _writer_loop(self) -> None:
        """Coalesce async chunk jobs into multi-trajectory pages (2k–4k rows).

        Packing 416 workers' 64-row chunks into larger pages reduces shared-FS
        file creation by ~50x while keeping each policy version and trajectory
        segment strictly isolated within a page.  A synchronous ``job.done``
        request, a ``"__flush__"`` barrier, a policy-version change, a repeated
        trajectory id, or ``page_pack_wait_s`` immediately flushes the buffer.
        """
        buf_frames: list[bytes] = []
        buf_drafts: list[_Draft] = []
        buf_version: int | None = None
        buf_trajectories: set[str] = set()
        buf_deadline: float | None = None

        def flush_buffered() -> None:
            nonlocal buf_frames, buf_drafts, buf_version, buf_trajectories, buf_deadline
            if not buf_frames:
                return
            assert buf_version is not None
            packed = _PageJob(
                frames=tuple(buf_frames),
                drafts=tuple(buf_drafts),
                policy_version=buf_version,
            )
            buf_frames = []
            buf_drafts = []
            buf_version = None
            buf_trajectories = set()
            buf_deadline = None
            try:
                self._timed_write_page(packed)
            except BaseException as error:  # noqa: BLE001 - never kill the writer
                self._record_writer_error(error)

        while True:
            if buf_frames and buf_deadline is not None:
                timeout = max(0.0, buf_deadline - time.monotonic())
                try:
                    job = self._writer_queue.get(timeout=timeout)
                    take_ns = time.perf_counter_ns()
                except queue.Empty:
                    flush_buffered()
                    continue
            else:
                job = self._writer_queue.get()
                take_ns = time.perf_counter_ns()
            try:
                if job is None:
                    flush_buffered()
                    return
                if job == "__flush__":
                    flush_buffered()
                    continue
                if not isinstance(job, _PageJob):  # pragma: no cover - defensive
                    continue
                if job.enqueued_ns:
                    residence_ms = (take_ns - job.enqueued_ns) / 1_000_000.0
                    with self._stats_lock:
                        self._stats["writer_queue_ms"] += residence_ms
                        self._stats["writer_queue_pages"] += 1
                        self._stats["writer_max_queue_ms"] = max(
                            float(self._stats["writer_max_queue_ms"]),
                            residence_ms)
                if job.done is not None:
                    flush_buffered()
                    try:
                        emission = self._timed_write_page(job)
                    except BaseException as error:  # noqa: BLE001
                        self._record_writer_error(error)
                        if not job.done.done():
                            job.done.set_exception(
                                error if isinstance(error, Rl6InferenceError)
                                else Rl6InferenceError(
                                    "page_flush_failed",
                                    f"{type(error).__name__}:{str(error)[:512]}",
                                    fatal=True))
                    else:
                        if not job.done.done():
                            job.done.set_result(emission)
                    continue
                if self.page_pack_rows <= 1:
                    flush_buffered()
                    try:
                        self._timed_write_page(job)
                    except BaseException as error:  # noqa: BLE001
                        self._record_writer_error(error)
                    continue
                job_trajs = {_draft_trajectory_key(draft) for draft in job.drafts}
                if buf_frames and (
                        buf_version != job.policy_version
                        or bool(buf_trajectories & job_trajs)
                        or len(buf_frames) + len(job.frames) > self.page_pack_rows):
                    flush_buffered()
                if not buf_frames:
                    buf_version = job.policy_version
                    buf_deadline = time.monotonic() + self.page_pack_wait_s
                buf_frames.extend(job.frames)
                buf_drafts.extend(job.drafts)
                buf_trajectories.update(job_trajs)
                if len(buf_frames) >= self.page_pack_rows:
                    flush_buffered()
            finally:
                self._writer_queue.task_done()

    def _timed_write_page(self, job: _PageJob) -> _PageEmission:
        started_ns = time.perf_counter_ns()
        try:
            return self._write_page_job(job)
        finally:
            write_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
            with self._stats_lock:
                self._stats["writer_write_ms"] += write_ms
                self._stats["writer_pages"] += 1
                self._stats["writer_max_write_ms"] = max(
                    float(self._stats["writer_max_write_ms"]), write_ms)

    def _write_page_job(self, job: _PageJob) -> _PageEmission:
        # Track A integration hook: both write_page calls at the end of this
        # method intentionally keep (page, temporary_page, fsync=...) until its
        # verify=False/atomic=False parameters land; wiring them is a one-line
        # edit per call, never an inspect.signature probe on this writer path.
        if self.shard_dir is None:
            raise Rl6InferenceError("page_flush", "shard dir is not configured", fatal=True)
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        sequence = self._shard_sequence
        self._shard_sequence += 1
        page_id = (f"{self.page_prefix}-{self._run_id}-v{job.policy_version}-"
                   f"{sequence:08d}")
        try:
            page = ColumnarWirePage.build(list(job.frames), page_id=page_id)
        except (BridgeError, ValueError) as error:
            raise Rl6InferenceError("page_build", str(error)[:512], fatal=True) from error
        page_path = self.shard_dir / f"{page_id}.p1v3page"
        temporary_page = self.shard_dir / f".{page_id}.p1v3page.tmp-{os.getpid()}"
        if self.sidecar_format == "bin":
            sidecar_path = self.shard_dir / f"{page_id}.p1v3page.rollout.bin"
            meta = {
                "schema": ROLLOUT_SCHEMA,
                "page_id": page_id,
                "page_file": page_path.name,
                "page_sha256": page.page_sha256.hex(),
                "vocab_digest": self.vocabulary.digest,
                "schema_hash_u64": schema.SCHEMA_HASH_U64,
                "encoder_sha_u64": self.encoder_sha_u64,
                "policy_version": job.policy_version,
                "committed": all(_draft_committed(draft) for draft in job.drafts),
            }
            payload = encode_binary_sidecar(
                meta, job.drafts, outcome_classes=self.config.outcome_classes)
            try:
                # ``page`` was just built above and ``temporary_page`` is this
                # worker's private staging file, published atomically via
                # ``os.replace(temporary_page, page_path)`` after the sidecar.
                write_page(page, temporary_page, fsync=self.shard_fsync,
                           verify=False, atomic=False)
                write_binary_sidecar_atomic(sidecar_path, payload, fsync=self.shard_fsync)
                os.replace(temporary_page, page_path)
            except BaseException as error:
                temporary_page.unlink(missing_ok=True)
                sidecar_path.unlink(missing_ok=True)
                raise Rl6InferenceError(
                    "page_flush_failed", f"{type(error).__name__}:{str(error)[:512]}",
                    fatal=True) from error
        else:
            sidecar_path = self.shard_dir / f"{page_id}.rollout.json"
            # Compute per-frame SHA-256 on the background writer thread instead of
            # on the Decide reply hot path; the sidecar schema stays identical.
            sidecar_rows = []
            for frame, draft in zip(job.frames, job.drafts, strict=True):
                row_copy = _json_sidecar_row(draft)
                if isinstance(row_copy.get("outcome_probs"), np.ndarray):
                    row_copy["outcome_probs"] = row_copy["outcome_probs"].tolist()
                if isinstance(row_copy.get("boundary_probs"), np.ndarray):
                    row_copy["boundary_probs"] = row_copy["boundary_probs"].tolist()
                if "frame_sha256" not in row_copy:
                    row_copy["frame_sha256"] = hashlib.sha256(frame).hexdigest()
                sidecar_rows.append(row_copy)
            sidecar = {
                "schema": ROLLOUT_SCHEMA,
                "page_id": page_id,
                "page_file": page_path.name,
                "page_sha256": page.page_sha256.hex(),
                "vocab_digest": self.vocabulary.digest,
                "schema_hash_u64": schema.SCHEMA_HASH_U64,
                "encoder_sha_u64": self.encoder_sha_u64,
                "row_count": len(job.frames),
                "policy_version": job.policy_version,
                "temperature": self.temperature,
                "action_selection": self.action_selection,
                "created_at": time.time(),
                "committed": all(bool(row.get(RL6_SIDECAR_COMMITTED_FIELD))
                                 for row in sidecar_rows),
                "rows": sidecar_rows,
            }
            try:
                write_page(page, temporary_page, fsync=self.shard_fsync,
                           verify=False, atomic=False)
                _atomic_json(sidecar_path, sidecar, fsync=self.shard_fsync)
                os.replace(temporary_page, page_path)
            except BaseException as error:
                temporary_page.unlink(missing_ok=True)
                sidecar_path.unlink(missing_ok=True)
                raise Rl6InferenceError(
                    "page_flush_failed", f"{type(error).__name__}:{str(error)[:512]}",
                    fatal=True) from error
        with self._stats_lock:
            self._stats["pages_flushed"] += 1
        return _PageEmission(page_id, page_path, sidecar_path)

    def _record_writer_error(self, error: BaseException) -> None:
        if self._writer_error is None:
            self._writer_error = error
        with self._stats_lock:
            self._stats["page_write_failures"] += 1
            if self._stats["flush_error"] is None:
                self._stats["flush_error"] = (
                    f"{type(error).__name__}:{str(error)[:512]}")

    # -- lifecycle / stats ----------------------------------------------
    def flush(self) -> dict[str, Any]:
        """Force out finalized episode buffers and drain the shard writer.

        Un-acked Decide rows are deliberately *not* admitted here: only a
        native ``Delivered`` CommitAck ever reaches a training shard.
        """
        with self._episode_lock:
            for episode_id, buffer in list(self._episode_buffers.items()):
                self._flush_episode_locked(episode_id, buffer, force=True)
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_queue.put("__flush__")
        self._writer_queue.join()
        if self._writer_error is not None:
            raise Rl6InferenceError(
                "page_flush_failed",
                f"background shard writer failed: {self._writer_error}", fatal=True)
        return self.stats()

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            snapshot = dict(self._stats)
            snapshot["refused"] = dict(self._stats["refused"])
            snapshot["commit_failures"] = dict(self._stats["commit_failures"])
            forwarded = int(snapshot["rows_forwarded"])
            batches = int(snapshot["batches"])
            snapshot["avg_batch_size"] = (forwarded / batches) if batches else 0.0
            snapshot["queue_depth"] = self._queue.qsize()
            snapshot["queue_capacity"] = self.queue_capacity
            snapshot["decoded_queue_depth"] = self._decoded_queue.qsize()
            snapshot["decoded_queue_capacity"] = self.decoded_queue_capacity
            snapshot["finalize_queue_depth"] = self._finalize_queue.qsize()
            snapshot["policy_version"] = self.policy_version
            snapshot["device"] = str(self.device)
            snapshot["model"] = self.config.name
            snapshot["cuda_graph_eager_fallback_reasons"] = dict(
                self.runner.eager_fallback_reasons)
            snapshot["pages_flushed"] = int(snapshot["pages_flushed"])
            snapshot["require_commit_ack"] = self.require_commit_ack
            snapshot["use_bf16"] = self.use_bf16
            snapshot["commits_pending"] = len(self._pending_commits)
            snapshot["commits_pending_bytes"] = self._pending_bytes
            snapshot["episodes_buffered"] = len(self._episode_buffers)
            snapshot["writer_queue_depth"] = self._writer_queue.qsize()
        stager = self._async_staging
        snapshot["async_staging_active"] = stager is not None
        if stager is not None:
            snapshot.update(stager.report())
        with self._gc_lock:
            snapshot["gc_collections"] = self._gc_collections
            snapshot["gc_pause_ms"] = self._gc_pause_ms
            snapshot["gc_max_pause_ms"] = self._gc_max_pause_ms
        with self._async_fetch_pools_lock:
            fetch_pools = tuple(self._async_fetch_pools.values())
        if fetch_pools:
            reports = [pool.report() for pool in fetch_pools]
            snapshot["async_fetch_active"] = True
            for key in ("async_fetch_buffers", "async_fetch_busy",
                        "async_fetch_batches", "async_fetch_waits",
                        "async_fetch_host_bytes"):
                snapshot[key] = sum(int(report[key]) for report in reports)
            snapshot["async_fetch_wait_ms"] = sum(
                float(report["async_fetch_wait_ms"]) for report in reports)
            snapshot["async_fetch_widths"] = sorted(
                int(report["async_fetch_width"]) for report in reports)
            # Per-width backpressure attribution: a 32-action pool is four times
            # the pinned bytes of a 16-action one, so a single total cannot tell
            # which width blocked the finalize thread.
            by_width: dict[str, dict[str, Any]] = {}
            max_wait = 0.0
            for pool_report in reports:
                width = str(int(pool_report["async_fetch_width"]))
                by_width[width] = {
                    "buffers": int(pool_report["async_fetch_buffers"]),
                    "busy": int(pool_report["async_fetch_busy"]),
                    "batches": int(pool_report["async_fetch_batches"]),
                    "waits": int(pool_report["async_fetch_waits"]),
                    "wait_ms": round(float(pool_report["async_fetch_wait_ms"]), 6),
                    "host_bytes": int(pool_report["async_fetch_host_bytes"]),
                }
                waits = int(pool_report["async_fetch_waits"])
                if waits:
                    max_wait = max(max_wait,
                                   float(pool_report["async_fetch_wait_ms"]) / waits)
            snapshot["async_fetch_by_width"] = by_width
            snapshot["async_fetch_max_wait_ms"] = round(max_wait, 6)
        if self._compact_plan is not None:
            with self._model_lock:
                snapshot["graph_policy"] = self.runner.graph_policy_report()
        return snapshot

    def close(self) -> dict[str, Any]:
        with self._closed_lock:
            if self._closed:
                return self.stats()
            self._closed = True
            self._stopping.set()
            self._unregister_gc_callback()
        collector = self._collect_thread
        if collector is not None and collector is not threading.current_thread():
            # The collector drains the request queue and then hands the decoder
            # its sentinel, so joining it first also stops new work arriving.
            collector.join(timeout=60.0)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=60.0)
        fwd_thread = self._forward_thread
        if fwd_thread is not None and fwd_thread is not threading.current_thread():
            fwd_thread.join(timeout=60.0)
        stager = self._async_staging
        if stager is not None and (fwd_thread is None or not fwd_thread.is_alive()):
            prefetched = self._staged_next
            self._staged_next = None
            if prefetched is not None:
                entry, staged = prefetched
                if entry is not None:
                    for item in entry.retained:
                        self._refuse(item, "runtime_stopped",
                                     "runtime closed with a prefetched batch")
                if staged is not None:
                    stager.abandon(staged)
            stager.close()
        finalize_thread = self._finalize_thread
        if finalize_thread is not None and finalize_thread.is_alive() \
                and finalize_thread is not threading.current_thread():
            self._finalize_queue.put(None)
            finalize_thread.join(timeout=60.0)
        # Every queued finalize batch has now waited/released its slot.  Close
        # any straggler event (e.g. close from the finalize thread itself) so
        # pinned buffers are quiescent before the process tears them down.
        with self._async_fetch_pools_lock:
            fetch_pools = tuple(self._async_fetch_pools.values())
        for pool in fetch_pools:
            pool.close()
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            self._refuse(item, "runtime_stopped", "runtime closed before batching")
        with self._pending_lock:
            dropped = len(self._pending_commits)
            self._pending_commits.clear()
            self._pending_bytes = 0
        with self._episode_lock:
            self._episode_segments.clear()
            if dropped:
                with self._stats_lock:
                    self._stats["commits_dropped"] += dropped
                    self._stats["commits_dropped_shutdown"] += dropped
        try:
            self.flush()
        except Rl6InferenceError as error:
            with self._stats_lock:
                if self._stats["flush_error"] is None:
                    self._stats["flush_error"] = self._receipt_detail(error)
        self._writer_queue.put(None)
        writer = self._writer_thread
        if writer is not None and writer is not threading.current_thread():
            writer.join(timeout=60.0)
        log_queue = self._episode_log_queue
        log_thread = self._episode_log_thread
        if log_queue is not None and log_thread is not None \
                and log_thread is not threading.current_thread():
            # Drain every terminal episode already queued, then stop the writer.
            log_queue.put(None)
            log_thread.join(timeout=30.0)
        return self.stats()

    def __enter__(self) -> Rl6InferenceRuntime:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_COMMIT_TTL_S",
    "DEFAULT_EPISODE_CHUNK_STEPS",
    "DEFAULT_MAX_BATCH_ROWS",
    "DEFAULT_MAX_EPISODE_BUFFERS",
    "DEFAULT_MAX_PENDING_BYTES",
    "DEFAULT_MAX_PENDING_COMMITS",
    "DEFAULT_MAX_WAIT_MS",
    "DEFAULT_SERVING_GC_THRESHOLDS",
    "DEFAULT_VOCABULARY_PATH",
    "DEFAULT_WRITER_QUEUE_PAGES",
    "LOGPROB_TOLERANCE",
    "REPO_ROOT",
    "ROLLOUT_SCHEMA",
    "Rl6Decision",
    "Rl6InferenceError",
    "Rl6InferenceRuntime",
    "serving_gc_tuning",
]
