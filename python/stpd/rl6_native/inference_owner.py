"""RL6 R20 single GPU owner: native gateway -> PyTorch/CUDA Graph runtime.

The R20 native data plane (``rl6_native/core/abi.h``) decodes live frames into
one of a small number of pre-allocated pinned staging slots and hands a ready
batch (``Rl6ReadyBatch``) to this single GPU owner thread.  The owner:

* owns the ``Rl6MFast`` model and its ``CudaGraphBucketRunner`` with the
  compact ``r20_native`` plan (34 static graphs, action bucket 8 primary);
* slices the staged dense fields as zero-allocation O(1) tensor views, does a
  non-blocking H2D copy, replays the captured graph and packs the valid rows'
  ``(scores, outcome_logits, hp)`` into a pre-allocated width-keyed pinned D2H
  slot before calling ``backend.complete_batch`` with raw float32 pointers;
* supports up to ``max_inflight_gpu_batches = 3`` batches overlapped in flight;
* hot-reloads published weights at batch boundaries in place (``param.copy_``),
  never recapturing a CUDA graph (``reload_graph_captures == 0``);
* exposes JSON-safe telemetry merged with the backend's own counters.

The ``GatewayBackend`` protocol decouples this module from Track A's native
``_bridge.py`` so it is fully testable with an in-memory fake backend and binds
directly to ``NativeGatewayBridge`` after integration.
"""
from __future__ import annotations

import contextlib
import json
import math
import operator
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from torch.nn import functional as F

from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    precision_scope,
)
from stpd.p1.rl6_graph_policy import (
    CompactGraphPlan,
    CompactGraphPreset,
    resolve_graph_preset,
)
from stpd.p1.rl6_model import (
    Rl6ForwardOutput,
    Rl6GpuBatch,
    Rl6MFast,
    Rl6ModelConfig,
)

# Fixed ABI widths (must match python/stpd/rl6_native/core/abi.h).
RL6_ENTITY_NUM_DIM = 36
RL6_GLOBAL_NUM_DIM = 22
RL6_ACTION_NUM_DIM = 15
RL6_OUTCOME_CLASSES = 53
RL6_MAX_STAGING_SLOTS = 8

# Order MUST match ``Rl6DenseBatchPtrs`` in abi.h exactly.
STAGING_PTR_FIELDS: tuple[str, ...] = (
    "entity_kind",
    "entity_def",
    "entity_aux_def",
    "entity_zone",
    "entity_flags",
    "entity_nums",
    "entity_num_mask",
    "scene_valid",
    "entity_pos",
    "pos_mask",
    "global_nums",
    "global_mask",
    "action_kind",
    "action_src_idx",
    "action_dst_idx",
    "action_nums",
    "action_num_mask",
    "action_valid",
    "floor",
    "bosses_cleared",
    "ascension",
)

# name -> (dtype, layout kind, feature width)
_STAGING_SPECS: dict[str, tuple[torch.dtype, str, int]] = {
    "entity_kind": (torch.int64, "scene_2d", 1),
    "entity_def": (torch.int64, "scene_2d", 1),
    "entity_aux_def": (torch.int64, "scene_2d", 1),
    "entity_zone": (torch.int64, "scene_2d", 1),
    "entity_flags": (torch.int64, "scene_2d", 1),
    "entity_nums": (torch.float32, "scene_feat", RL6_ENTITY_NUM_DIM),
    "entity_num_mask": (torch.int8, "scene_feat", RL6_ENTITY_NUM_DIM),
    "scene_valid": (torch.uint8, "scene_2d", 1),
    "entity_pos": (torch.int64, "scene_2d", 1),
    "pos_mask": (torch.uint8, "scene_2d", 1),
    "global_nums": (torch.float32, "global", RL6_GLOBAL_NUM_DIM),
    "global_mask": (torch.int8, "global", RL6_GLOBAL_NUM_DIM),
    "action_kind": (torch.int64, "action_2d", 1),
    "action_src_idx": (torch.int64, "action_2d", 1),
    "action_dst_idx": (torch.int64, "action_2d", 1),
    "action_nums": (torch.float32, "action_feat", RL6_ACTION_NUM_DIM),
    "action_num_mask": (torch.int8, "action_feat", RL6_ACTION_NUM_DIM),
    "action_valid": (torch.uint8, "action_2d", 1),
    "floor": (torch.int64, "row", 1),
    "bosses_cleared": (torch.int64, "row", 1),
    "ascension": (torch.int64, "row", 1),
}

_BOOL_STAGING_FIELDS = frozenset({"scene_valid", "pos_mask", "action_valid"})

_READY_BATCH_FIELDS = (
    "batch_id",
    "slot_index",
    "scene_len",
    "action_len",
    "padded_rows",
    "valid_rows",
    "policy_version",
)

_LOGPROB_TOLERANCE = 1e-4
_COMPILED_BF16_LOGPROB_TOLERANCE = 5e-3

_FOREACH_COPY = getattr(torch, "_foreach_copy_", None)


class Rl6NativeOwnerError(ValueError):
    """Fail-closed owner refusal with one stable code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True, slots=True)
class Rl6ReadyBatch:
    """Returned by the C++ batch scheduler to the single Python GPU owner."""

    batch_id: int
    slot_index: int
    scene_len: int
    action_len: int
    padded_rows: int
    valid_rows: int
    policy_version: int = 0


@dataclass(frozen=True)
class PublishedWeights:
    """One newer ``latest.json`` pointer observed by ``PublicationPoller``."""

    policy_version: int
    pointer: Mapping[str, Any]
    publish_dir: Path

    @property
    def checkpoint_relative(self) -> str | None:
        value = self.pointer.get("checkpoint")
        return value if isinstance(value, str) else None

    @property
    def checkpoint_path(self) -> Path | None:
        relative = self.checkpoint_relative
        if relative is None:
            return None
        return self.publish_dir / relative


@runtime_checkable
class GatewayBackend(Protocol):
    """Decoupled bridge to Track A's C++17 native gateway.

    ``complete_batch`` receives raw memory addresses (``int``) of contiguous
    float32 buffers for the batch's ``valid_rows`` rows: ``scores`` shaped
    ``[valid_rows, action_len]``, ``outcome_logits`` shaped
    ``[valid_rows, 53]`` and ``hp`` shaped ``[valid_rows]``.  The owner keeps
    those buffers alive until ``complete_batch`` has returned.
    """

    def poll_batch(self, timeout_ms: int) -> Rl6ReadyBatch | None:
        ...

    def complete_batch(self, batch_id: int, scores: int,
                       outcome_logits: int, hp: int) -> None:
        ...

    def fail_batch(self, batch_id: int, reason: str) -> None:
        ...

    def set_policy_version(self, policy_version: int) -> None:
        ...

    def get_stats(self) -> dict[str, Any]:
        ...

    def start(self) -> None:
        ...

    def drain_and_stop(self, timeout_ms: int) -> None:
        ...

    def destroy(self) -> None:
        ...


class PublicationPoller:
    """Lightweight throttled ``latest.json`` mtime poller.

    ``poll`` performs no filesystem syscall until ``poll_interval_s`` has
    elapsed since the previous poll (monotonic clock), then stats
    ``latest.json`` and only re-reads/parses the pointer when its
    ``(mtime_ns, size, inode)`` signature changes.  A cached pointer whose
    ``policy_version`` is newer than ``current_version`` is returned again on
    the next interval so a failed reload can be retried without re-reading.
    """

    def __init__(self, publish_dir: str | os.PathLike[str],
                 poll_interval_s: float = 0.5, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if type(poll_interval_s) not in (int, float) or isinstance(
                poll_interval_s, bool) or not math.isfinite(
                float(poll_interval_s)) or poll_interval_s < 0:
            raise ValueError("rl6_publication_poll_interval_must_be_non_negative")
        if not callable(clock):
            raise ValueError("rl6_publication_poll_clock_must_be_callable")
        self.publish_dir = Path(publish_dir)
        self.poll_interval_s = float(poll_interval_s)
        self._clock = clock
        self._last_check_s: float | None = None
        self._last_signature: tuple[int, int, int] | None = None
        self._cached_pointer: dict[str, Any] | None = None
        self.polls = 0
        self.reads = 0
        self.candidates = 0
        self.last_error: str | None = None
        self.consecutive_errors = 0

    @property
    def latest_path(self) -> Path:
        return self.publish_dir / "latest.json"

    def _record_error(self, message: str) -> None:
        self.last_error = message[:512]
        self.consecutive_errors += 1

    def poll(self, current_version: int = 0) -> PublishedWeights | None:
        if type(current_version) is not int or current_version < 0:
            raise ValueError("rl6_publication_current_version_must_be_non_negative")
        now = self._clock()
        if self._last_check_s is not None and \
                (now - self._last_check_s) < self.poll_interval_s:
            return None
        self._last_check_s = now
        self.polls += 1
        path = self.latest_path
        try:
            stat = path.stat()
        except FileNotFoundError:
            self._last_signature = None
            self._cached_pointer = None
            self.last_error = None
            self.consecutive_errors = 0
            return None
        except OSError as error:
            self._record_error(f"{type(error).__name__}:{str(error)[:240]}")
            return None
        signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        if signature != self._last_signature or self._cached_pointer is None:
            try:
                record = json.loads(path.read_bytes())
            except (OSError, ValueError) as error:
                self._last_signature = None
                self._cached_pointer = None
                self._record_error(f"{type(error).__name__}:{str(error)[:240]}")
                return None
            if not isinstance(record, dict):
                self._last_signature = None
                self._cached_pointer = None
                self._record_error("rl6_latest_pointer_not_object")
                return None
            self._last_signature = signature
            self._cached_pointer = record
            self.reads += 1
        record = self._cached_pointer
        version = record.get("policy_version")
        if type(version) is not int or version < 0:
            self._cached_pointer = None
            self._last_signature = None
            self._record_error("rl6_invalid_policy_version")
            return None
        if version <= current_version:
            self.last_error = None
            self.consecutive_errors = 0
            return None
        self.last_error = None
        self.consecutive_errors = 0
        self.candidates += 1
        return PublishedWeights(
            policy_version=version, pointer=dict(record),
            publish_dir=self.publish_dir)

    def report(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "publish_dir": os.fspath(self.publish_dir),
            "poll_interval_s": self.poll_interval_s,
            "polls": int(self.polls),
            "reads": int(self.reads),
            "candidates": int(self.candidates),
            "last_error": self.last_error,
            "consecutive_errors": int(self.consecutive_errors),
        }


def _capacity_for(spec: tuple[torch.dtype, str, int], *, max_batch_rows: int,
                  max_scene: int, max_action: int) -> int:
    _dtype, kind, dim = spec
    if kind == "scene_2d":
        return max_batch_rows * max_scene
    if kind == "scene_feat":
        return max_batch_rows * max_scene * dim
    if kind == "global":
        return max_batch_rows * dim
    if kind == "action_2d":
        return max_batch_rows * max_action
    if kind == "action_feat":
        return max_batch_rows * max_action * dim
    if kind == "row":
        return max_batch_rows
    raise AssertionError(kind)


def _field_view(tensor: torch.Tensor, name: str, *, rows: int,
                scene_len: int, action_len: int) -> torch.Tensor:
    _dtype, kind, dim = _STAGING_SPECS[name]
    if kind == "scene_2d":
        count, shape = rows * scene_len, (rows, scene_len)
    elif kind == "scene_feat":
        count, shape = rows * scene_len * dim, (rows, scene_len, dim)
    elif kind == "global":
        count, shape = rows * dim, (rows, dim)
    elif kind == "action_2d":
        count, shape = rows * action_len, (rows, action_len)
    elif kind == "action_feat":
        count, shape = rows * action_len * dim, (rows, action_len, dim)
    elif kind == "row":
        count, shape = rows, (rows,)
    else:  # pragma: no cover - guarded by _STAGING_SPECS
        raise AssertionError(kind)
    view = tensor[:count].view(*shape)
    if name in _BOOL_STAGING_FIELDS:
        view = view.view(torch.bool)
    return view


def _flat_view(tensor: torch.Tensor, name: str, *, rows: int,
               scene_len: int, action_len: int) -> torch.Tensor:
    _dtype, kind, dim = _STAGING_SPECS[name]
    if kind == "scene_2d":
        count = rows * scene_len
    elif kind == "scene_feat":
        count = rows * scene_len * dim
    elif kind == "global":
        count = rows * dim
    elif kind == "action_2d":
        count = rows * action_len
    elif kind == "action_feat":
        count = rows * action_len * dim
    elif kind == "row":
        count = rows
    else:  # pragma: no cover
        raise AssertionError(kind)
    return tensor[:count]


class Rl6StagingSlot:
    """One pre-allocated host (and CUDA) staging slot in ``Rl6DenseBatchPtrs`` layout."""

    def __init__(self, index: int, *, max_batch_rows: int, max_scene: int,
                 max_action: int, device: torch.device) -> None:
        self.index = int(index)
        self.max_batch_rows = int(max_batch_rows)
        self.max_scene = int(max_scene)
        self.max_action = int(max_action)
        self.device = device
        self.released = False
        pin = device.type == "cuda"
        self.host: dict[str, torch.Tensor] = {}
        for name in STAGING_PTR_FIELDS:
            spec = _STAGING_SPECS[name]
            capacity = _capacity_for(
                spec, max_batch_rows=self.max_batch_rows,
                max_scene=min(self.max_scene, 256), max_action=min(self.max_action, 256))
            # Same flat budget as BatchScheduler, with space for one full row.
            capacity = max(capacity, _capacity_for(
                spec, max_batch_rows=1, max_scene=self.max_scene,
                max_action=self.max_action))
            # Pinned page-locked host memory on CUDA; contiguous CPU tensors on
            # the portable/local path.  Flat prefix views are O(1) afterwards.
            self.host[name] = torch.zeros(
                capacity, dtype=spec[0], device="cpu", pin_memory=pin)
        self.gpu: dict[str, torch.Tensor] | None = None
        if device.type == "cuda":
            self.gpu = {
                name: torch.zeros(
                    tensor.numel(), dtype=tensor.dtype, device=device)
                for name, tensor in self.host.items()}
        self._host_cache: dict[tuple[int, int, int], Rl6GpuBatch] = {}
        self._gpu_cache: dict[tuple[int, int, int], Rl6GpuBatch] = {}
        self._transfer_cache: dict[
            tuple[int, int, int],
            tuple[tuple[list[torch.Tensor], list[torch.Tensor]], ...]] = {}

    def _check_capacity(self, padded_rows: int, scene_len: int,
                        action_len: int) -> None:
        if not 1 <= padded_rows <= self.max_batch_rows:
            raise ValueError("rl6_staging_padded_rows_out_of_range")
        if not 1 <= scene_len <= self.max_scene:
            raise ValueError("rl6_staging_scene_len_out_of_range")
        if not 1 <= action_len <= self.max_action:
            raise ValueError("rl6_staging_action_len_out_of_range")

    def ptr_tuple(self) -> tuple[int, ...]:
        if self.released:
            raise RuntimeError("rl6_staging_pool_released")
        return tuple(self.host[name].data_ptr() for name in STAGING_PTR_FIELDS)

    def _build_batch(self, tensors: Mapping[str, torch.Tensor], *,
                     padded_rows: int, scene_len: int,
                     action_len: int) -> Rl6GpuBatch:
        values: dict[str, Any] = {}
        for name in STAGING_PTR_FIELDS:
            values[name] = _field_view(
                tensors[name], name, rows=padded_rows, scene_len=scene_len,
                action_len=action_len)
        return Rl6GpuBatch(**values)

    def batch_view(self, padded_rows: int, scene_len: int, action_len: int, *,
                   device: bool = False) -> Rl6GpuBatch:
        if self.released:
            raise RuntimeError("rl6_staging_pool_released")
        self._check_capacity(padded_rows, scene_len, action_len)
        key = (padded_rows, scene_len, action_len)
        use_gpu = device and self.gpu is not None
        cache = self._gpu_cache if use_gpu else self._host_cache
        cached = cache.get(key)
        if cached is not None:
            return cached
        tensors = self.gpu if use_gpu and self.gpu is not None else self.host
        batch = self._build_batch(
            tensors, padded_rows=padded_rows, scene_len=scene_len,
            action_len=action_len)
        if scene_len <= 256 and action_len <= 64:
            cache[key] = batch
        return batch

    def transfer_plan(
        self, padded_rows: int, scene_len: int, action_len: int
    ) -> tuple[tuple[list[torch.Tensor], list[torch.Tensor]], ...]:
        if self.released or self.gpu is None:
            raise RuntimeError("rl6_staging_transfer_unavailable")
        self._check_capacity(padded_rows, scene_len, action_len)
        key = (padded_rows, scene_len, action_len)
        cached = self._transfer_cache.get(key)
        if cached is not None:
            return cached
        grouped: dict[torch.dtype, tuple[list[torch.Tensor],
                                         list[torch.Tensor]]] = {}
        for name in STAGING_PTR_FIELDS:
            dtype = _STAGING_SPECS[name][0]
            host_views, gpu_views = grouped.setdefault(dtype, ([], []))
            host_views.append(_flat_view(
                self.host[name], name, rows=padded_rows, scene_len=scene_len,
                action_len=action_len))
            gpu_views.append(_flat_view(
                self.gpu[name], name, rows=padded_rows, scene_len=scene_len,
                action_len=action_len))
        plan = tuple(grouped.values())
        if scene_len <= 256 and action_len <= 64:
            self._transfer_cache[key] = plan
        return plan

    def write_batch(self, batch: Rl6GpuBatch) -> None:
        """Copy one dense CPU batch into the flat host staging buffers."""
        if self.released:
            raise RuntimeError("rl6_staging_pool_released")
        if (batch.text_ids is not None or batch.text_valid is not None
                or batch.text_owner is not None):
            raise ValueError("rl6_staging_text_fields_not_supported")
        rows, scene_len, action_len = (
            batch.batch_size, batch.scene_len, batch.action_len)
        view = self.batch_view(
            rows, scene_len, action_len, device=False)
        for name in STAGING_PTR_FIELDS:
            destination = getattr(view, name)
            source = getattr(batch, name, None)
            if source is None:
                destination.zero_()
                continue
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(f"rl6_staging_batch_shape_mismatch:{name}")
            destination.copy_(source)

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.host.clear()
        if self.gpu is not None:
            self.gpu.clear()
        self._host_cache.clear()
        self._gpu_cache.clear()
        self._transfer_cache.clear()


class Rl6StagingPool:
    """``num_slots`` pre-allocated pinned staging slots for ``rl6_gateway_create``."""

    def __init__(self, *, num_slots: int = 4, max_batch_rows: int = 256,
                 max_scene: int = 256, max_action: int = 64,
                 device: torch.device | str = "cpu") -> None:
        if type(num_slots) is not int or not 1 <= num_slots <= RL6_MAX_STAGING_SLOTS:
            raise ValueError("rl6_staging_num_slots_out_of_range")
        for value, name in ((max_batch_rows, "max_batch_rows"),
                            (max_scene, "max_scene"),
                            (max_action, "max_action")):
            if type(value) is not int or value <= 0:
                raise ValueError(f"rl6_staging_{name}_must_be_positive_int")
        self.num_slots = int(num_slots)
        self.max_batch_rows = int(max_batch_rows)
        self.max_scene = int(max_scene)
        self.max_action = int(max_action)
        self.device = torch.device(device)
        self.released = False
        self.slots: tuple[Rl6StagingSlot, ...] = tuple(
            Rl6StagingSlot(
                index, max_batch_rows=self.max_batch_rows,
                max_scene=self.max_scene, max_action=self.max_action,
                device=self.device)
            for index in range(self.num_slots))

    def _slot(self, slot_index: int) -> Rl6StagingSlot:
        if self.released:
            raise RuntimeError("rl6_staging_pool_released")
        if type(slot_index) is not int or not 0 <= slot_index < self.num_slots:
            raise ValueError("rl6_staging_slot_index_out_of_range")
        return self.slots[slot_index]

    def slot(self, slot_index: int) -> Rl6StagingSlot:
        return self._slot(slot_index)

    def ptrs(self) -> tuple[tuple[int, ...], ...]:
        if self.released:
            raise RuntimeError("rl6_staging_pool_released")
        return tuple(slot.ptr_tuple() for slot in self.slots)

    def batch_view(self, slot_index: int, padded_rows: int, scene_len: int,
                   action_len: int, *, device: bool = False) -> Rl6GpuBatch:
        slot = self._slot(slot_index)
        return slot.batch_view(
            padded_rows, scene_len, action_len, device=device)

    def write_batch(self, slot_index: int, batch: Rl6GpuBatch) -> None:
        self._slot(slot_index).write_batch(batch)

    def h2d_copy(self, slot_index: int, padded_rows: int, scene_len: int,
                 action_len: int, *, non_blocking: bool = True) -> None:
        slot = self._slot(slot_index)
        plan = slot.transfer_plan(padded_rows, scene_len, action_len)
        for host_views, gpu_views in plan:
            if _FOREACH_COPY is not None:
                try:
                    _FOREACH_COPY(
                        gpu_views, host_views, non_blocking=non_blocking)
                    continue
                except TypeError:
                    pass
            for source, destination in zip(
                    host_views, gpu_views, strict=True):
                destination.copy_(source, non_blocking=non_blocking)

    def release(self) -> None:
        if self.released:
            return
        for slot in self.slots:
            slot.release()
        self.released = True


class _OutputSlot:
    """Pre-allocated width-keyed pinned D2H (scores, outcome_logits, hp) slot."""

    def __init__(self, index: int, *, max_batch_rows: int,
                 outcome_classes: int, widths: tuple[int, ...],
                 device: torch.device) -> None:
        self.index = int(index)
        self.max_batch_rows = int(max_batch_rows)
        self.outcome_classes = int(outcome_classes)
        self.device = device
        self.pin = device.type == "cuda"
        self.released = False
        self.in_use = False
        self.scores_by_width: dict[int, torch.Tensor] = {}
        self.outcome_logits: torch.Tensor | None = None
        self.hp: torch.Tensor | None = None
        self._views: dict[tuple[int, int], tuple[
            torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._allocate_core()
        for width in sorted(set(int(value) for value in widths)):
            if width > 0:
                self.ensure_width(width)
        if device.type == "cuda":
            self.start_event: Any | None = torch.cuda.Event(enable_timing=True)
            self.done_event: Any | None = torch.cuda.Event(enable_timing=True)
        else:
            self.start_event = None
            self.done_event = None

    def _allocate_core(self) -> None:
        assert not self.released
        self.outcome_logits = torch.empty(
            self.max_batch_rows * self.outcome_classes, dtype=torch.float32,
            device="cpu", pin_memory=self.pin)
        self.hp = torch.empty(
            self.max_batch_rows, dtype=torch.float32, device="cpu",
            pin_memory=self.pin)

    def ensure_width(self, width: int) -> None:
        if self.released:
            raise RuntimeError("rl6_output_slot_released")
        if type(width) is not int or width <= 0:
            raise ValueError("rl6_output_slot_width_out_of_range")
        if width not in self.scores_by_width:
            # One in-flight batch per slot. Keep only the latest eager width.
            if width > 64:
                for previous in tuple(self.scores_by_width):
                    if previous > 64:
                        del self.scores_by_width[previous]
            self.scores_by_width[width] = torch.empty(
                self.max_batch_rows * width, dtype=torch.float32,
                device="cpu", pin_memory=self.pin)

    def views(self, width: int, valid_rows: int) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor]:
        self.ensure_width(width)
        if type(valid_rows) is not int or not 1 <= valid_rows <= self.max_batch_rows:
            raise ValueError("rl6_output_slot_valid_rows_out_of_range")
        key = (width, valid_rows)
        cached = self._views.get(key)
        if cached is not None:
            return cached
        scores = self.scores_by_width[width][:valid_rows * width].view(
            valid_rows, width)
        assert self.outcome_logits is not None and self.hp is not None
        logits = self.outcome_logits[
            :valid_rows * self.outcome_classes].view(
                valid_rows, self.outcome_classes)
        hp = self.hp[:valid_rows]
        views = (scores, logits, hp)
        if width <= 64:
            self._views[key] = views
        return views

    def pointers(self, width: int) -> tuple[int, int, int]:
        self.ensure_width(width)
        assert self.outcome_logits is not None and self.hp is not None
        return (self.scores_by_width[width].data_ptr(),
                self.outcome_logits.data_ptr(), self.hp.data_ptr())

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.scores_by_width.clear()
        self._views.clear()
        self.outcome_logits = None
        self.hp = None
        self.start_event = None
        self.done_event = None


@dataclass(slots=True)
class _InflightBatch:
    batch: Rl6ReadyBatch
    output_slot: _OutputSlot
    done_at: float | None
    done_event: Any | None
    start_event: Any | None
    gpu_exec_ms: float
    submit_us: float


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return str(value)


def _model_config_for_arch(model_arch: str) -> Rl6ModelConfig:
    if model_arch in ("MFast-192", "mfast_192"):
        return Rl6ModelConfig.mfast_192()
    if model_arch in ("MFast-256", "mfast_256"):
        return Rl6ModelConfig.mfast_256()
    raise ValueError("rl6_model_arch_must_be_MFast_192_or_MFast_256")


def _validate_abi_model_config(config: Rl6ModelConfig) -> None:
    if (config.num_numeric_features != RL6_ENTITY_NUM_DIM
            or config.num_global_features != RL6_GLOBAL_NUM_DIM
            or config.num_action_numeric_features != RL6_ACTION_NUM_DIM
            or config.outcome_classes != RL6_OUTCOME_CLASSES):
        raise ValueError(
            "rl6_owner_model_config_incompatible_with_rl6_dense_batch_ptrs")


class Rl6NativeGpuOwner:
    """Single GPU owner loop for the R20 native gateway.

    Construction captures/preparity-checks the compact graph plan before any
    traffic is admitted (unless ``simulated_forward_ms`` is set); ``start()``
    launches the background owner thread after opening the backend, and
    ``stop()``/``close()`` drains every in-flight CUDA event before releasing
    staging buffers or destroying the backend.
    """

    def __init__(
        self,
        backend: GatewayBackend,
        model: Rl6MFast | None = None,
        device: torch.device | str | None = None,
        *,
        model_arch: str = "MFast-192",
        model_config: Rl6ModelConfig | None = None,
        graph_preset: str = "r20_native",
        buckets: BucketSpec | None = None,
        plan: CompactGraphPlan | None = None,
        max_batch_rows: int = 256,
        max_scene: int = 256,
        max_action: int = 64,
        num_slots: int = 4,
        max_inflight_gpu_batches: int = 3,
        use_bf16: bool = True,
        compile_inference: bool = False,
        compile_mode: str = "default",
        share_graph_pool: bool = True,
        reuse_graph_shapes: bool = True,
        vectorized_copies: bool = True,
        shape_counters: bool = False,
        poll_timeout_ms: int = 5,
        poll_interval_s: float = 0.5,
        publish_dir: str | os.PathLike[str] | None = None,
        policy_version: int = 0,
        simulated_forward_ms: float | None = None,
        warmup: bool = True,
        audit_hook: Callable[[dict[str, Any]], None] | None = None,
        expected_contract: Any | None = None,
        vocab_digest: str = "",
        weight_loader: Callable[
            [PublishedWeights], Any] | None = None,
        staging_pool: Rl6StagingPool | None = None,
    ) -> None:
        if backend is None:
            raise ValueError("rl6_owner_backend_required")
        if type(max_batch_rows) is not int or max_batch_rows <= 0:
            raise ValueError("rl6_owner_max_batch_rows_must_be_positive")
        if type(max_scene) is not int or max_scene <= 0:
            raise ValueError("rl6_owner_max_scene_must_be_positive")
        if type(max_action) is not int or max_action <= 0:
            raise ValueError("rl6_owner_max_action_must_be_positive")
        if type(num_slots) is not int or not 1 <= num_slots <= RL6_MAX_STAGING_SLOTS:
            raise ValueError("rl6_owner_num_slots_out_of_range")
        if type(max_inflight_gpu_batches) is not int \
                or not 1 <= max_inflight_gpu_batches <= num_slots:
            raise ValueError("rl6_owner_max_inflight_gpu_batches_out_of_range")
        if type(poll_timeout_ms) is not int or poll_timeout_ms < 0:
            raise ValueError("rl6_owner_poll_timeout_ms_must_be_non_negative")
        if type(poll_interval_s) not in (int, float) or isinstance(
                poll_interval_s, bool) or not math.isfinite(
                float(poll_interval_s)) or poll_interval_s < 0:
            raise ValueError("rl6_owner_poll_interval_must_be_non_negative")
        if type(policy_version) is not int or policy_version < 0:
            raise ValueError("rl6_owner_policy_version_must_be_non_negative")
        for name, value in (
                ("use_bf16", use_bf16),
                ("compile_inference", compile_inference),
                ("share_graph_pool", share_graph_pool),
                ("reuse_graph_shapes", reuse_graph_shapes),
                ("vectorized_copies", vectorized_copies),
                ("shape_counters", shape_counters),
                ("warmup", warmup)):
            if type(value) is not bool:
                raise ValueError(f"rl6_owner_{name}_must_be_boolean")
        if simulated_forward_ms is not None and (
                type(simulated_forward_ms) not in (int, float)
                or isinstance(simulated_forward_ms, bool)
                or not math.isfinite(float(simulated_forward_ms))
                or simulated_forward_ms < 0):
            raise ValueError("rl6_owner_simulated_forward_ms_must_be_finite_non_negative")
        if audit_hook is not None and not callable(audit_hook):
            raise ValueError("rl6_owner_audit_hook_must_be_callable")
        if vocab_digest and not re.fullmatch(r"\S{1,128}", vocab_digest):
            raise ValueError("rl6_owner_vocab_digest_invalid")
        self.backend = backend
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_batch_rows = int(max_batch_rows)
        self.max_scene = int(max_scene)
        self.max_action = int(max_action)
        self.num_slots = int(num_slots)
        self.max_inflight_gpu_batches = int(max_inflight_gpu_batches)
        self.use_bf16 = bool(use_bf16)
        self.compile_inference = bool(compile_inference)
        self.compile_mode = compile_mode
        self.share_graph_pool = bool(share_graph_pool)
        self.reuse_graph_shapes = bool(reuse_graph_shapes)
        self.vectorized_copies = bool(vectorized_copies)
        self.shape_counters = bool(shape_counters)
        self.poll_timeout_ms = int(poll_timeout_ms)
        self.poll_interval_s = float(poll_interval_s)
        self.publish_dir = Path(publish_dir) if publish_dir is not None else None
        self._expected_contract = expected_contract
        self.vocab_digest = vocab_digest
        self.weight_loader = weight_loader
        self.simulated_forward_ms = (
            None if simulated_forward_ms is None else float(simulated_forward_ms))
        self.audit_hook = audit_hook
        self.model_arch_name = model_arch
        self.policy_version = int(policy_version)

        # Model / config.
        self.model: Rl6MFast | None = None
        if model is not None:
            if not isinstance(model, Rl6MFast):
                raise TypeError("rl6_owner_model_must_be_Rl6MFast")
            self.model = model
            self.model.eval()
            self.config: Rl6ModelConfig | None = self.model.config
        elif self.simulated_forward_ms is None:
            config = (model_config if model_config is not None
                      else _model_config_for_arch(model_arch))
            if not isinstance(config, Rl6ModelConfig):
                raise TypeError("rl6_owner_model_config_must_be_Rl6ModelConfig")
            self.model = Rl6MFast(config).eval()
            self.config = config
        else:
            self.config = model_config
        if self.simulated_forward_ms is None:
            if self.model is not None:
                _validate_abi_model_config(self.model.config)
            elif self.config is not None:
                _validate_abi_model_config(self.config)

        # Both injected and freshly initialized weights must be on the
        # owner device before the runner binds them and captures graphs.
        if self.model is not None:
            self.model.to(self.device)

        # Compact graph preset / plan / runner.
        self.graph_preset: CompactGraphPreset = resolve_graph_preset(
            graph_preset, split_scenes=True)
        if buckets is not None:
            if not isinstance(buckets, BucketSpec):
                raise TypeError("rl6_owner_buckets_must_be_BucketSpec")
            self.buckets = buckets
        else:
            action_bucket_8 = any(
                action == 8 for _scene, action in self.graph_preset.scene_action)
            self.buckets = BucketSpec.tight(
                short_scenes=True, action_bucket_8=action_bucket_8)
        if plan is not None:
            if not isinstance(plan, CompactGraphPlan):
                raise TypeError("rl6_owner_plan_must_be_CompactGraphPlan")
            self.plan: CompactGraphPlan | None = plan
        else:
            self.plan = self.graph_preset.plan(
                graphable=self.buckets.graphable,
                max_batch_rows=self.max_batch_rows)
        if self.plan is not None:
            for scene, action, rows in self.plan.keys:
                if (scene > self.max_scene or action > self.max_action
                        or rows > self.max_batch_rows):
                    raise ValueError("rl6_owner_plan_exceeds_staging_capacity")
            by_shape: dict[tuple[int, int], list[int]] = {}
            for scene, action, rows in self.plan.keys:
                by_shape.setdefault((scene, action), []).append(rows)
            self.per_shape_batch_buckets: dict[
                tuple[int, int], tuple[int, ...]] = {
                    shape: tuple(sorted(set(tiers)))
                    for shape, tiers in by_shape.items()}
            self.global_batch_buckets: tuple[int, ...] = tuple(sorted({
                rows for tiers in self.per_shape_batch_buckets.values()
                for rows in tiers}))
        else:
            self.per_shape_batch_buckets = {}
            self.global_batch_buckets = ()
        self.runner: CudaGraphBucketRunner | None = None
        if self.model is not None and self.plan is not None:
            self.runner = CudaGraphBucketRunner(
                self.model, self.buckets, device=self.device,
                enabled=self.device.type == "cuda",
                max_graphs=max(self.plan.graph_count, 1),
                use_bf16=self.use_bf16,
                batch_buckets=self.global_batch_buckets,
                per_shape_batch_buckets=self.per_shape_batch_buckets or None,
                compact_plan=self.plan,
                reuse_graph_shapes=self.reuse_graph_shapes,
                shape_counters=self.shape_counters,
                compile_inference=self.compile_inference,
                compile_mode=self.compile_mode,
                share_graph_pool=self.share_graph_pool,
                vectorized_copies=self.vectorized_copies)

        # Staging pool + width-keyed pinned D2H slots.
        if staging_pool is not None:
            if (staging_pool.num_slots != self.num_slots
                    or staging_pool.max_batch_rows != self.max_batch_rows
                    or staging_pool.max_scene != self.max_scene
                    or staging_pool.max_action != self.max_action):
                raise ValueError("rl6_owner_staging_pool_shape_mismatch")
            self.staging_pool = staging_pool
        else:
            self.staging_pool = Rl6StagingPool(
                num_slots=self.num_slots,
                max_batch_rows=self.max_batch_rows,
                max_scene=self.max_scene,
                max_action=self.max_action,
                device=self.device)
        outcome_classes = (
            RL6_OUTCOME_CLASSES if self.simulated_forward_ms is not None
            else (self.config.outcome_classes
                  if self.config is not None else RL6_OUTCOME_CLASSES))
        widths = set(self.buckets.action)
        if self.plan is not None:
            widths.update(action for _scene, action in self.plan.scene_action)
        self.preallocated_widths: tuple[int, ...] = tuple(sorted(
            width for width in widths if 1 <= width <= self.max_action))
        self.d2h_slots: tuple[_OutputSlot, ...] = tuple(
            _OutputSlot(
                index, max_batch_rows=self.max_batch_rows,
                outcome_classes=outcome_classes,
                widths=self.preallocated_widths, device=self.device)
            for index in range(self.max_inflight_gpu_batches))

        # Runtime state / telemetry.
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._backend_started = False
        self._backend_destroyed = False
        self._inflight: deque[_InflightBatch] = deque()
        self._active_staging_slots: set[int] = set()
        self._warmup_done = False
        self._probe: Rl6GpuBatch | None = None
        self.warmup_report: dict[str, Any] | None = None
        self.poller = (
            PublicationPoller(
                self.publish_dir, poll_interval_s=self.poll_interval_s)
            if self.publish_dir is not None else None)
        self.owner_batches = 0
        self.owner_valid_rows = 0
        self.owner_padded_rows = 0
        self.owner_submit_us_sum = 0.0
        self.owner_gpu_exec_ms_sum = 0.0
        self.owner_idle_polls = 0
        self.owner_failed_batches = 0
        self.owner_completed_batches = 0
        self.owner_inflight_peak = 0
        self.owner_simulated_batches = 0
        self.owner_poll_errors = 0
        self.owner_complete_errors = 0
        self.owner_fail_batch_errors = 0
        self.owner_audit_errors = 0
        self.reload_count = 0
        self.reload_graph_captures = 0
        self.reload_graph_replays = 0
        self.last_reload_parity: dict[str, Any] | None = None
        self.last_reload_error: str | None = None
        self.last_batch_error: str | None = None
        self.last_poll_error: str | None = None
        self.last_complete_error: str | None = None
        self.last_shutdown_error: str | None = None
        self._loop_error: str | None = None
        self._final_backend_stats: dict[str, Any] | None = None
        self.publication_report: dict[str, Any] = (
            {
                **self.poller.report(),
                "reloads": 0,
                "last_reload": None,
                "candidate_version": None,
                "reload_error": None,
                "policy_version": int(policy_version),
            }
            if self.poller is not None
            else {"enabled": False, "publish_dir": None})

        if warmup:
            try:
                self.warmup_graphs()
            except BaseException:
                self.staging_pool.release()
                for slot in self.d2h_slots:
                    slot.release()
                raise

    # -- properties ------------------------------------------------------
    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def started(self) -> bool:
        return self._started

    @property
    def inflight_depth(self) -> int:
        with self._lock:
            return len(self._inflight)

    @property
    def staging_slots(self) -> tuple[Rl6StagingSlot, ...]:
        return self.staging_pool.slots

    def staging_slot_ptrs(self) -> tuple[tuple[int, ...], ...]:
        """Exact pointer tuples for ``rl6_gateway_create(...)`` (ABI field order)."""
        return self.staging_pool.ptrs()

    def staging_slot_ptr_dicts(self) -> tuple[dict[str, int], ...]:
        """Ergonomic ``name -> address`` view of :meth:`staging_slot_ptrs`."""
        return tuple(
            dict(zip(STAGING_PTR_FIELDS, ptrs, strict=True))
            for ptrs in self.staging_slot_ptrs())

    def staging_batch(self, slot_index: int, padded_rows: int,
                      scene_len: int, action_len: int) -> Rl6GpuBatch:
        """Cached host ``Rl6GpuBatch`` view over one staging slot."""
        return self.staging_pool.batch_view(
            slot_index, padded_rows, scene_len, action_len, device=False)

    def write_staging_batch(self, slot_index: int, batch: Rl6GpuBatch) -> None:
        """Test/fake-backend helper: copy a dense CPU batch into one slot."""
        self.staging_pool.write_batch(slot_index, batch)

    # -- synthetic probe + parity ---------------------------------------
    def _synthetic_batch(self, rows: int, scene_len: int,
                         action_len: int) -> Rl6GpuBatch:
        config = self.config
        assert config is not None and self.model is not None
        device = self.device
        long = torch.long
        entity_kind = torch.zeros(
            (rows, scene_len), dtype=long, device=device)
        entity_def = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_aux_def = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_zone = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_flags = torch.zeros((rows, scene_len), dtype=long, device=device)
        entity_nums = torch.zeros(
            (rows, scene_len, config.num_numeric_features),
            dtype=torch.float32, device=device)
        entity_num_mask = torch.zeros(
            (rows, scene_len, config.num_numeric_features),
            dtype=torch.int8, device=device)
        scene_valid = torch.ones(
            (rows, scene_len), dtype=torch.bool, device=device)
        entity_pos = torch.zeros((rows, scene_len), dtype=long, device=device)
        pos_mask = torch.ones(
            (rows, scene_len), dtype=torch.bool, device=device)
        global_nums = torch.zeros(
            (rows, config.num_global_features), dtype=torch.float32,
            device=device)
        global_mask = torch.zeros(
            (rows, config.num_global_features), dtype=torch.int8,
            device=device)
        action_kind = torch.zeros(
            (rows, action_len), dtype=long, device=device)
        action_src = torch.full(
            (rows, action_len), -1, dtype=long, device=device)
        action_dst = torch.full(
            (rows, action_len), -1, dtype=long, device=device)
        action_nums = torch.zeros(
            (rows, action_len, config.num_action_numeric_features),
            dtype=torch.float32, device=device)
        action_num_mask = torch.zeros(
            (rows, action_len, config.num_action_numeric_features),
            dtype=torch.int8, device=device)
        action_valid = torch.zeros(
            (rows, action_len), dtype=torch.bool, device=device)
        action_valid[:, 0] = True
        if action_len > 1:
            action_valid[:, 1] = True
            if config.num_action_kinds > 1:
                action_kind[:, 1] = 1
        floor = torch.zeros(rows, dtype=long, device=device)
        bosses = torch.zeros(rows, dtype=long, device=device)
        ascension = torch.zeros(rows, dtype=long, device=device)
        return Rl6GpuBatch(
            entity_kind=entity_kind, entity_def=entity_def,
            entity_aux_def=entity_aux_def,
            entity_zone=entity_zone, entity_flags=entity_flags,
            entity_nums=entity_nums, entity_num_mask=entity_num_mask,
            scene_valid=scene_valid, entity_pos=entity_pos,
            pos_mask=pos_mask, global_nums=global_nums,
            global_mask=global_mask, action_kind=action_kind,
            action_src_idx=action_src, action_dst_idx=action_dst,
            action_nums=action_nums, action_num_mask=action_num_mask,
            action_valid=action_valid, floor=floor, bosses_cleared=bosses,
            ascension=ascension)

    def _make_probe(self, targets: tuple[tuple[int, int, int], ...]) -> Rl6GpuBatch:
        key = min(targets, key=lambda item: (item[2], item[0], item[1]))
        probe = self._synthetic_batch(key[2], key[0], key[1])
        if self.device.type != "cpu":
            probe = probe.to("cpu")
        return probe

    def _bucket_parity(self, probe: Rl6GpuBatch) -> dict[str, Any]:
        """Compare eager and bucketed output on ``probe`` (same weights)."""
        if self.model is None or self.runner is None:
            return {"skipped": "simulated_forward"}
        batch = probe.to(self.device)
        runner = self.runner
        replays_before = runner.replays
        captures_before = runner.captures
        compile_active_before = runner.compile_active
        compiled_output: Rl6ForwardOutput | None = None
        with torch.no_grad(), precision_scope(self.device, self.use_bf16):
            key = runner.graph_key(batch)
            eager = self.model(batch, validate=False)
            if compile_active_before and (
                    runner.compact_plan is None or key is not None):
                compiled_output = runner._forward(batch, validate=False)
            bucketed = runner.run(batch, validate=False, clone=True)
        compile_active = runner.compile_active
        captures_delta = runner.captures - captures_before
        if captures_delta:
            raise Rl6NativeOwnerError(
                "parity_captured_graph", f"captures_delta={captures_delta}")
        valid = batch.action_valid
        if not bool(valid.any(1).all()):
            raise Rl6NativeOwnerError(
                "reload_parity", "probe row without legal actions")
        logp_eager = F.log_softmax(eager.scores.float(), dim=-1)
        logp_bucketed = F.log_softmax(bucketed.scores.float(), dim=-1)
        if not bool(torch.isfinite(logp_eager[valid]).all()) or not bool(
                torch.isfinite(logp_bucketed[valid]).all()):
            raise Rl6NativeOwnerError(
                "reload_parity", "non-finite probe logp")
        delta = (logp_eager - logp_bucketed).abs().masked_fill(~valid, 0.0)
        maximum = float(delta.max()) if bool(valid.any()) else 0.0
        greedy_eager = eager.scores.masked_fill(~valid, -torch.inf).argmax(-1)
        greedy_bucketed = bucketed.scores.masked_fill(
            ~valid, -torch.inf).argmax(-1)
        agreement = float(
            (greedy_eager == greedy_bucketed).float().mean())
        compiled_delta: float | None = None
        if compiled_output is not None and compile_active:
            logp_compiled = F.log_softmax(
                compiled_output.scores.float(), dim=-1)
            if not bool(torch.isfinite(logp_compiled[valid]).all()):
                raise Rl6NativeOwnerError(
                    "reload_parity", "non-finite compiled probe logp")
            compiled_delta = float(
                (logp_compiled - logp_bucketed).abs().masked_fill(
                    ~valid, 0.0).max())
            if compiled_delta > _LOGPROB_TOLERANCE:
                raise Rl6NativeOwnerError(
                    "reload_parity",
                    f"compiled/graph max|dlogp|={compiled_delta:.3e}")
        tolerance = (_COMPILED_BF16_LOGPROB_TOLERANCE
                     if compile_active and self.use_bf16
                     else _LOGPROB_TOLERANCE)
        if maximum > tolerance or agreement < 1.0:
            raise Rl6NativeOwnerError(
                "reload_parity",
                f"eager/bucketed max|dlogp|={maximum:.3e} "
                f"tolerance={tolerance:.0e} agreement={agreement:.4f}")
        if key is not None and (
                key not in runner.graphs or runner.replays <= replays_before):
            raise Rl6NativeOwnerError(
                "cuda_graph_not_replayed",
                f"key={key} present={key in runner.graphs} "
                f"replay_delta={runner.replays - replays_before} "
                f"captures={runner.captures} replays={runner.replays}")
        return {
            "max_abs_logp_delta": maximum,
            "greedy_agreement": agreement,
            "tolerance": tolerance,
            "compiled_graph_max_abs_logp_delta": compiled_delta,
            "compile_active": compile_active,
            "compile_fallback_reason": runner.compile_fallback_reason,
            "graph_key": list(key) if key is not None else None,
            "graph_replay_delta": runner.replays - replays_before,
            "graph_capture_delta": captures_delta,
            "rows": int(valid.shape[0]),
            "valid_actions": int(valid.sum()),
            "graph_captures": runner.captures,
            "graph_replays": runner.replays,
            "capture_failures": runner.capture_failures,
        }

    # -- startup warmup --------------------------------------------------
    def warmup_graphs(self, *, force: bool = False) -> dict[str, Any]:
        """Capture every planned graph and parity-check before traffic opens."""
        if self._warmup_done and not force and self.warmup_report is not None:
            return self.warmup_report
        targets = tuple(
            sorted(
                (self.plan.keys if self.plan is not None else ()),
                key=lambda key: (key[2], key[0], key[1])))
        report: dict[str, Any] = {
            "enabled": bool(
                self.runner is not None and self.device.type == "cuda"
                and self.runner.enabled),
            "simulated_forward": self.simulated_forward_ms is not None,
            "graph_preset": self.graph_preset.name,
            "buckets": {
                "scene": list(self.buckets.scene),
                "action": list(self.buckets.action),
            },
            "planned_graphs": self.plan.graph_count if self.plan is not None else 0,
            "planned_keys": (
                [list(key) for key in self.plan.keys]
                if self.plan is not None else []),
            "captured": [],
            "failed": [],
            "cuda_graph_captures": 0,
            "cuda_graph_replays": 0,
            "parity": None,
            "per_shape_batch_buckets": {
                f"{scene},{action}": list(tiers)
                for (scene, action), tiers
                in sorted(self.per_shape_batch_buckets.items())},
        }
        if self.model is None or self.runner is None or self.plan is None:
            report["enabled"] = False
            report["skipped_reason"] = (
                "simulated_forward" if self.simulated_forward_ms is not None
                else "no_model")
            self.warmup_report = report
            self._warmup_done = True
            return report
        runner = self.runner
        if self.device.type == "cuda" and runner.enabled:
            with torch.no_grad(), precision_scope(self.device, self.use_bf16):
                for key in targets:
                    started = time.perf_counter()
                    try:
                        batch = self._synthetic_batch(
                            key[2], key[0], key[1]).to(self.device)
                        runner.capture(batch)
                    except BaseException as error:
                        failure = (
                            f"{type(error).__name__}:{str(error)[:200]}")
                        report["failed"].append([key[0], key[1], key[2], failure])
                        report["captures"] = runner.captures
                        self.warmup_report = report
                        raise Rl6NativeOwnerError(
                            "rl6_r20_warmup_capture_failed",
                            f"key={key} {failure}") from error
                    report["captured"].append(list(key))
                    report.setdefault("capture_ms", []).append(
                        round((time.perf_counter() - started) * 1000.0, 3))
                missing = sorted(set(self.plan.keys) - set(runner.graphs))
                if missing:
                    self.warmup_report = report
                    raise Rl6NativeOwnerError(
                        "rl6_r20_warmup_incomplete",
                        f"missing={len(missing)}/{self.plan.graph_count} "
                        f"first={missing[0]} "
                        f"compile_fallback={runner.compile_fallback_reason}")
                self._probe = self._make_probe(targets)
                report["parity"] = self._bucket_parity(self._probe)
        else:
            with torch.no_grad(), precision_scope(self.device, self.use_bf16):
                self._probe = self._make_probe(targets)
                report["parity"] = self._bucket_parity(self._probe)
        report["captures"] = runner.captures
        report["replays"] = runner.replays
        report["cuda_graph_captures"] = runner.captures
        report["cuda_graph_replays"] = runner.replays
        report["compile_active"] = runner.compile_active
        report["compile_fallback_reason"] = runner.compile_fallback_reason
        report["graph_policy"] = runner.graph_policy_report()
        self.warmup_report = report
        self._warmup_done = True
        return report

    # -- weight validation / in-place hot reload -------------------------
    def _validate_state_dict(
            self, state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if self.model is None:
            raise Rl6NativeOwnerError("rl6_owner_reload_requires_model")
        if not isinstance(state_dict, Mapping):
            raise Rl6NativeOwnerError(
                "reload_state_dict_type", "state_dict must be a mapping")
        normalized: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if not isinstance(key, str):
                raise Rl6NativeOwnerError(
                    "reload_state_dict_keys", "non-string state key")
            normalized[key] = value
        current = self.model.state_dict()
        missing = [name for name in current if name not in normalized]
        unexpected = [name for name in normalized if name not in current]
        if missing or unexpected:
            raise Rl6NativeOwnerError(
                "reload_state_dict_keys",
                f"missing={missing[:8]} unexpected={unexpected[:8]}")
        checked: dict[str, torch.Tensor] = {}
        for name, destination in current.items():
            source = normalized[name]
            if not isinstance(source, torch.Tensor):
                raise Rl6NativeOwnerError(
                    "reload_state_dict_type",
                    f"{name} is {type(source).__name__}, not a tensor")
            if tuple(source.shape) != tuple(destination.shape):
                raise Rl6NativeOwnerError(
                    "reload_state_dict_shape",
                    f"{name}: {tuple(source.shape)} != "
                    f"{tuple(destination.shape)}")
            if source.layout != torch.strided:
                raise Rl6NativeOwnerError(
                    "reload_state_dict_layout",
                    f"{name} is not a dense strided tensor")
            if source.dtype.is_floating_point:
                try:
                    finite = bool(torch.isfinite(source).all())
                except (RuntimeError, TypeError) as error:
                    raise Rl6NativeOwnerError(
                        "reload_state_dict_value",
                        f"{name}: {type(error).__name__}") from error
                if not finite:
                    raise Rl6NativeOwnerError(
                        "reload_state_dict_non_finite",
                        f"{name} contains NaN or Inf")
            checked[name] = source
        return checked

    def _snapshot_state_cpu(self) -> dict[str, torch.Tensor]:
        assert self.model is not None
        return {
            name: value.detach().to(device="cpu", copy=True)
            for name, value in self.model.state_dict().items()}

    def _copy_state_into_model(self, state: Mapping[str, torch.Tensor]) -> None:
        assert self.model is not None
        with torch.no_grad():
            for name, destination in self.model.state_dict().items():
                source = state[name]
                destination.copy_(source.to(
                    device=self.device, dtype=destination.dtype))

    def _assert_model_weights_finite(self) -> None:
        assert self.model is not None
        with torch.no_grad():
            for name, value in self.model.state_dict().items():
                if value.dtype.is_floating_point and not bool(
                        torch.isfinite(value).all()):
                    raise Rl6NativeOwnerError(
                        "reload_non_finite_weights", name)

    def _checkpoint_contract(self) -> Any:
        if self._expected_contract is not None:
            return self._expected_contract
        if self.config is None:
            raise Rl6NativeOwnerError("rl6_owner_reload_requires_model")
        from stpd.rl.rl6_checkpoint import Rl6Contract, arch_for_config

        return Rl6Contract(
            model_arch=arch_for_config(self.config),
            vocab_digest=self.vocab_digest)

    def _validate_pointer(self, record: Mapping[str, Any],
                          expected: Any) -> int:
        from stpd.rl.rl6_checkpoint import Rl6CheckpointError, Rl6Contract

        version = record.get("policy_version")
        if type(version) is not int or version < 0:
            raise Rl6NativeOwnerError(
                "rl6_invalid_policy_version", repr(version))
        try:
            pointer_contract = Rl6Contract(
                model_arch=record.get("model_arch"),
                schema_hash_u64=record.get("schema_hash_u64"),
                encoder_sha_u64=record.get("encoder_sha_u64"),
                vocab_digest=record.get("vocab_digest") or "")
        except Rl6CheckpointError as error:
            raise Rl6NativeOwnerError(error.code, str(error)) from error
        problems = expected.problems_with(pointer_contract)
        if problems:
            raise Rl6NativeOwnerError(
                problems[0], "latest.json contract mismatch")
        digest = record.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(
                r"[0-9a-f]{64}", digest):
            raise Rl6NativeOwnerError(
                "rl6_invalid_latest_digest", repr(digest))
        return version

    def reload_weights_in_place(
            self, state_dict: Mapping[str, Any],
            policy_version: int) -> dict[str, Any]:
        """Install new weights into the live model storage without recapture."""
        if type(policy_version) is not int or policy_version <= self.policy_version:
            raise Rl6NativeOwnerError(
                "reload_policy_version",
                "policy_version must increase on a weight reload")
        if self.model is None:
            raise Rl6NativeOwnerError("rl6_owner_reload_requires_model")
        if self._closed:
            raise Rl6NativeOwnerError("owner_closed")
        checked = self._validate_state_dict(state_dict)
        previous = self.policy_version
        with self._lock:
            # Finish every in-flight batch with the old weights first.
            self._drain_completed(block=True)
            runner = self.runner
            captures_before = runner.captures if runner is not None else 0
            replays_before = runner.replays if runner is not None else 0
            backup = self._snapshot_state_cpu()
            parity: dict[str, Any] | None = None
            captures_delta = 0
            replays_delta = 0
            try:
                self._copy_state_into_model(checked)
                self._assert_model_weights_finite()
                if self._probe is not None:
                    parity = self._bucket_parity(self._probe)
                if runner is not None:
                    captures_delta = runner.captures - captures_before
                    replays_delta = runner.replays - replays_before
                    if captures_delta != 0:
                        raise Rl6NativeOwnerError(
                            "reload_graph_captures_nonzero",
                            f"delta={captures_delta}")
                try:
                    self.backend.set_policy_version(policy_version)
                except BaseException as error:
                    raise Rl6NativeOwnerError(
                        "reload_set_policy_version_failed",
                        f"{type(error).__name__}:{str(error)[:200]}"
                    ) from error
            except BaseException as error:
                self.last_reload_error = (
                    f"{type(error).__name__}:{str(error)[:400]}")
                with contextlib.suppress(Exception):
                    self._copy_state_into_model(backup)
                raise
            self.policy_version = policy_version
            self.reload_count += 1
            self.reload_graph_captures += captures_delta
            self.reload_graph_replays += replays_delta
            self.last_reload_parity = parity
            self.last_reload_error = None
            report = {
                "reloaded": True,
                "in_place": True,
                "policy_version": policy_version,
                "previous_policy_version": previous,
                "parity": parity,
                "verified_finite": True,
                "graph_captures": (
                    runner.captures if runner is not None else 0),
                "graph_replays": (
                    runner.replays if runner is not None else 0),
                "graph_captures_delta": captures_delta,
                "graph_replays_delta": replays_delta,
                "reload_count": self.reload_count,
                "reload_graph_captures": self.reload_graph_captures,
                "reload_graph_replays": self.reload_graph_replays,
            }
        self._emit_audit("weights_reloaded", {
            "previous_policy_version": previous,
            "policy_version": policy_version,
            "graph_captures_delta": captures_delta,
        })
        return report

    def load_published_weights(
            self, publish_dir: str | os.PathLike[str] | None = None
    ) -> dict[str, Any]:
        """Hot-load a newer verified ``Rl6WeightPublisher`` publication."""
        target = publish_dir if publish_dir is not None else self.publish_dir
        if target is None:
            raise Rl6NativeOwnerError(
                "rl6_owner_publish_dir_required",
                "no publish_dir configured")
        from stpd.rl.rl6_checkpoint import Rl6WeightPublisher, load_checkpoint

        publisher = Rl6WeightPublisher(target)
        latest = publisher.latest(verify=False)
        if latest is None:
            return {
                "reloaded": False, "policy_version": self.policy_version}
        version = latest.get("policy_version")
        if type(version) is not int or version < 0:
            raise Rl6NativeOwnerError(
                "rl6_invalid_policy_version", repr(version))
        if version <= self.policy_version:
            return {
                "reloaded": False, "policy_version": self.policy_version}
        # Re-read the pointer with verification (hash + byte size) before use.
        latest = publisher.latest()
        if latest is None:
            return {
                "reloaded": False, "policy_version": self.policy_version}
        expected = self._checkpoint_contract()
        pointer_version = self._validate_pointer(latest, expected)
        checkpoint_path = publisher.root / str(latest["checkpoint"])
        if self.weight_loader is not None:
            loaded = self.weight_loader(PublishedWeights(
                version=pointer_version, pointer=dict(latest),
                publish_dir=publisher.root))
            if isinstance(loaded, tuple) and len(loaded) == 2 \
                    and type(loaded[1]) is int:
                state, loaded_version = loaded
            else:
                state, loaded_version = loaded, pointer_version
            if loaded_version != pointer_version:
                raise Rl6NativeOwnerError(
                    "rl6_latest_version_mismatch",
                    f"latest.json says {pointer_version}, loader says "
                    f"{loaded_version}")
            report = self.reload_weights_in_place(state, pointer_version)
        else:
            checkpoint = load_checkpoint(checkpoint_path, expected=expected)
            if checkpoint.policy_version != pointer_version:
                raise Rl6NativeOwnerError(
                    "rl6_latest_version_mismatch",
                    f"latest.json says {pointer_version}, checkpoint says "
                    f"{checkpoint.policy_version}")
            report = self.reload_weights_in_place(
                checkpoint.model_state, checkpoint.policy_version)
        report["publish_dir"] = os.fspath(target)
        report["pointer"] = dict(latest)
        return report

    # -- backend batch rejection / completion helpers --------------------
    def _raw_batch_id(self, raw: Any) -> int | None:
        try:
            value = raw.batch_id
        except AttributeError:
            return None
        if isinstance(value, bool):
            return None
        try:
            return int(operator.index(value))
        except TypeError:
            return None

    def _coerce_ready_batch(self, raw: Any) -> Rl6ReadyBatch:
        if isinstance(raw, Rl6ReadyBatch):
            batch = raw
        else:
            values: dict[str, int] = {}
            for name in _READY_BATCH_FIELDS:
                if name == "policy_version":
                    raw_value = getattr(raw, name, 0)
                else:
                    try:
                        raw_value = getattr(raw, name)
                    except AttributeError as error:
                        raise ValueError(
                            f"rl6_ready_batch_missing_field:{name}") from error
                if isinstance(raw_value, bool):
                    raise ValueError(f"rl6_ready_batch_invalid_field:{name}")
                try:
                    values[name] = int(operator.index(raw_value))
                except TypeError as error:
                    raise ValueError(
                        f"rl6_ready_batch_invalid_field:{name}") from error
            batch = Rl6ReadyBatch(**values)
        self._validate_ready_batch(batch)
        return batch

    def _validate_ready_batch(self, batch: Rl6ReadyBatch) -> None:
        if batch.batch_id < 0:
            raise ValueError("rl6_ready_batch_invalid_batch_id")
        if not 0 <= batch.slot_index < self.num_slots:
            raise ValueError("rl6_ready_batch_slot_index_out_of_range")
        if not 1 <= batch.scene_len <= self.max_scene:
            raise ValueError("rl6_ready_batch_scene_len_out_of_range")
        if not 1 <= batch.action_len <= self.max_action:
            raise ValueError("rl6_ready_batch_action_len_out_of_range")
        if not 1 <= batch.padded_rows <= self.max_batch_rows:
            raise ValueError("rl6_ready_batch_padded_rows_out_of_range")
        if not 1 <= batch.valid_rows <= batch.padded_rows:
            raise ValueError("rl6_ready_batch_valid_rows_out_of_range")
        if batch.policy_version < 0:
            raise ValueError("rl6_ready_batch_policy_version_negative")

    def _emit_audit(self, event: str, payload: Mapping[str, Any]) -> None:
        hook = self.audit_hook
        if hook is None:
            return
        record = {
            "event": event,
            "policy_version": self.policy_version,
            "monotonic_s": time.monotonic(),
            **payload,
        }
        try:
            hook(_json_safe(record))
        except Exception:  # noqa: BLE001 - telemetry hook must never break serving
            self.owner_audit_errors += 1

    def _fail_batch(self, batch_id: int, reason: str) -> None:
        self.owner_failed_batches += 1
        self.last_batch_error = reason[:512]
        try:
            self.backend.fail_batch(int(batch_id), reason[:320])
        except Exception as error:  # noqa: BLE001 - backend must stay alive
            self.owner_fail_batch_errors += 1
            self.last_batch_error = (
                f"{self.last_batch_error};fail_batch_error="
                f"{type(error).__name__}:{str(error)[:160]}")
        self._emit_audit("batch_failed", {
            "batch_id": int(batch_id), "reason": reason[:320]})

    def _refuse_raw_batch(self, raw: Any, error: BaseException) -> None:
        batch_id = self._raw_batch_id(raw)
        if batch_id is None:
            batch_id = 0
        self._fail_batch(batch_id, f"{type(error).__name__}:{str(error)[:240]}")

    def _acquire_output_slot(self) -> _OutputSlot:
        for slot in self.d2h_slots:
            if not slot.in_use:
                slot.in_use = True
                return slot
        raise RuntimeError("rl6_owner_no_free_output_slot")

    def _item_ready(self, item: _InflightBatch) -> bool:
        if item.done_event is not None:
            return bool(item.done_event.query())
        if item.done_at is not None:
            return time.monotonic() >= item.done_at
        return True

    def _wait_item(self, item: _InflightBatch) -> None:
        if item.done_event is not None:
            item.done_event.synchronize()
            return
        if item.done_at is not None:
            remaining = item.done_at - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)

    def _finish_item(self, item: _InflightBatch) -> None:
        batch = item.batch
        output_slot = item.output_slot
        gpu_exec_ms = item.gpu_exec_ms
        try:
            if item.done_event is not None:
                item.done_event.synchronize()
                if item.start_event is not None:
                    with contextlib.suppress(Exception):
                        gpu_exec_ms = float(
                            item.start_event.elapsed_time(item.done_event))
                else:
                    gpu_exec_ms = 0.0
            scores_ptr, logits_ptr, hp_ptr = output_slot.pointers(
                batch.action_len)
            try:
                self.backend.complete_batch(
                    batch.batch_id, scores_ptr, logits_ptr, hp_ptr)
            except Exception as error:  # noqa: BLE001
                self.owner_complete_errors += 1
                self.last_complete_error = (
                    f"{type(error).__name__}:{str(error)[:320]}")
                with contextlib.suppress(Exception):
                    self.backend.fail_batch(
                        batch.batch_id,
                        f"complete_batch_error:{type(error).__name__}"
                        f":{str(error)[:160]}")
            self.owner_completed_batches += 1
            self.owner_gpu_exec_ms_sum += max(0.0, float(gpu_exec_ms))
        finally:
            output_slot.in_use = False
            self._active_staging_slots.discard(batch.slot_index)
        self._emit_audit("batch_completed", {
            "batch_id": batch.batch_id,
            "slot_index": batch.slot_index,
            "scene_len": batch.scene_len,
            "action_len": batch.action_len,
            "padded_rows": batch.padded_rows,
            "valid_rows": batch.valid_rows,
            "batch_policy_version": batch.policy_version,
            "gpu_exec_ms": round(max(0.0, float(gpu_exec_ms)), 4),
        })

    def _drain_completed(self, *, block: bool = False) -> None:
        while self._inflight:
            item = self._inflight[0]
            if not block and not self._item_ready(item):
                break
            if block:
                self._wait_item(item)
            self._inflight.popleft()
            self._finish_item(item)

    def _submit_batch(self, batch: Rl6ReadyBatch) -> None:
        slot_index = batch.slot_index
        if slot_index in self._active_staging_slots:
            raise ValueError("rl6_ready_batch_slot_in_use")
        if len(self._inflight) >= self.max_inflight_gpu_batches:
            self._drain_completed(block=True)
        if len(self._inflight) >= self.max_inflight_gpu_batches:
            raise RuntimeError("rl6_owner_inflight_limit")
        output_slot = self._acquire_output_slot()
        started = time.perf_counter()
        added = False
        try:
            output_slot.ensure_width(batch.action_len)
            host_batch = self.staging_pool.batch_view(
                slot_index, batch.padded_rows, batch.scene_len,
                batch.action_len, device=False)
            scores_view, logits_view, hp_view = output_slot.views(
                batch.action_len, batch.valid_rows)
            done_at: float | None = None
            done_event: Any | None = None
            start_event: Any | None = None
            if self.simulated_forward_ms is not None:
                scores_view.zero_()
                logits_view.zero_()
                hp_view.zero_()
                done_at = time.monotonic() + self.simulated_forward_ms / 1000.0
                gpu_exec_ms = float(self.simulated_forward_ms)
            else:
                if self.runner is None or self.model is None:
                    raise Rl6NativeOwnerError(
                        "rl6_owner_forward_requires_model")
                non_blocking = self.device.type == "cuda"
                device_batch = host_batch
                if self.device.type == "cuda":
                    self.staging_pool.h2d_copy(
                        slot_index, batch.padded_rows, batch.scene_len,
                        batch.action_len, non_blocking=True)
                    device_batch = self.staging_pool.batch_view(
                        slot_index, batch.padded_rows, batch.scene_len,
                        batch.action_len, device=True)
                    start_event = output_slot.start_event
                    if start_event is not None:
                        start_event.record()
                started_forward = time.perf_counter()
                with torch.no_grad(), precision_scope(
                        self.device, self.use_bf16):
                    output = self.runner.run(
                        device_batch, validate=False, clone=False)
                scores_view.copy_(
                    output.scores[:batch.valid_rows, :batch.action_len],
                    non_blocking=non_blocking)
                logits_view.copy_(
                    output.outcome_logits[:batch.valid_rows],
                    non_blocking=non_blocking)
                hp_view.copy_(
                    output.hp[:batch.valid_rows],
                    non_blocking=non_blocking)
                if self.device.type == "cuda":
                    done_event = output_slot.done_event
                    if done_event is not None:
                        done_event.record()
                    gpu_exec_ms = 0.0
                else:
                    gpu_exec_ms = max(
                        0.0, (time.perf_counter() - started_forward) * 1000.0)
            submit_us = (time.perf_counter() - started) * 1e6
            self._inflight.append(_InflightBatch(
                batch=batch,
                output_slot=output_slot,
                done_at=done_at,
                done_event=done_event,
                start_event=start_event,
                gpu_exec_ms=gpu_exec_ms,
                submit_us=submit_us))
            added = True
            self._active_staging_slots.add(slot_index)
            self.owner_batches += 1
            self.owner_valid_rows += int(batch.valid_rows)
            self.owner_padded_rows += int(batch.padded_rows)
            self.owner_submit_us_sum += float(submit_us)
            if self.simulated_forward_ms is not None:
                self.owner_simulated_batches += 1
            if len(self._inflight) > self.owner_inflight_peak:
                self.owner_inflight_peak = len(self._inflight)
        finally:
            if not added:
                output_slot.in_use = False

    # -- publication polling + owner loop --------------------------------
    def _maybe_poll_publication(self) -> bool:
        if self.poller is None:
            return False
        update = self.poller.poll(self.policy_version)
        if update is None:
            self.publication_report.update(self.poller.report())
            return False
        # Drain every in-flight CUDA event with the old weights first.
        self._drain_completed(block=True)
        self.publication_report.update(self.poller.report())
        self.publication_report["candidate_version"] = update.policy_version
        try:
            report = self.load_published_weights(self.publish_dir)
        except Exception as error:  # noqa: BLE001 - keep old weights serving
            self.last_reload_error = (
                f"{type(error).__name__}:{str(error)[:400]}")
            self.publication_report["last_error"] = self.last_reload_error
            self.publication_report["reload_error"] = self.last_reload_error
            return False
        self.publication_report["last_error"] = None
        self.publication_report["reload_error"] = None
        if report.get("reloaded"):
            self.publication_report["reloads"] = (
                int(self.publication_report.get("reloads", 0)) + 1)
            self.publication_report["policy_version"] = int(
                report["policy_version"])
            self.publication_report["last_reload"] = report
            return True
        return False

    def _loop(self, *, max_batches: int | None = None,
              timeout_s: float | None = None) -> dict[str, Any]:
        deadline = (None if timeout_s is None
                    else time.monotonic() + float(timeout_s))
        submitted = 0
        while not self._stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break
            if max_batches is not None and submitted >= max_batches:
                break
            with self._lock:
                self._maybe_poll_publication()
                self._drain_completed(block=False)
                if max_batches is not None and submitted >= max_batches:
                    break
            poll_started = time.perf_counter()
            try:
                raw = self.backend.poll_batch(self.poll_timeout_ms)
            except Exception as error:  # noqa: BLE001 - keep owner alive
                with self._lock:
                    self.owner_poll_errors += 1
                    self.last_poll_error = (
                        f"{type(error).__name__}:{str(error)[:320]}")
                if self._stop_event.is_set():
                    break
                time.sleep(min(
                    max(self.poll_timeout_ms, 1) / 1000.0, 0.005))
                continue
            with self._lock:
                if raw is None:
                    self.owner_idle_polls += 1
                    self._drain_completed(block=False)
                    elapsed_ms = (
                        time.perf_counter() - poll_started) * 1000.0
                    sleep_s = 0.0
                    simulated_deadlines = [
                        item.done_at for item in self._inflight
                        if item.done_at is not None]
                    if simulated_deadlines:
                        next_done = min(simulated_deadlines)
                        sleep_s = max(0.0, min(
                            next_done - time.monotonic(), 0.002))
                    elif elapsed_ms < self.poll_timeout_ms * 0.5:
                        sleep_s = max(0.0, min(
                            0.001,
                            (self.poll_timeout_ms - elapsed_ms) / 1000.0))
                    if sleep_s > 0 and not self._stop_event.is_set():
                        time.sleep(sleep_s)
                    continue
                try:
                    batch = self._coerce_ready_batch(raw)
                except Exception as error:  # noqa: BLE001 - refuse bad batch
                    self._refuse_raw_batch(raw, error)
                    continue
                try:
                    self._submit_batch(batch)
                except Exception as error:  # noqa: BLE001 - refuse bad batch
                    self._fail_batch(
                        batch.batch_id,
                        f"{type(error).__name__}:{str(error)[:240]}")
                    continue
                submitted += 1
                self._drain_completed(block=False)
        with self._lock:
            self._drain_completed(block=True)
        return self.report()

    def _thread_main(self) -> None:
        try:
            self._loop()
        except BaseException as error:  # noqa: BLE001 - surfaced in stats
            self._loop_error = f"{type(error).__name__}:{str(error)[:400]}"

    # -- lifecycle -------------------------------------------------------
    def _ensure_backend_started(self) -> None:
        if self._backend_started:
            return
        self._backend_started = True
        try:
            self.backend.start()
        except BaseException:
            self._backend_started = False
            raise

    def start(self, *, background: bool = True) -> Rl6NativeGpuOwner:
        """Warm up (if needed), open the backend and run the owner loop."""
        if self._closed:
            raise Rl6NativeOwnerError("owner_closed")
        if self._started:
            raise Rl6NativeOwnerError("owner_already_started")
        if not self._warmup_done:
            self.warmup_graphs()
        self._stop_event.clear()
        self._started = True
        try:
            self._ensure_backend_started()
        except BaseException:
            self._started = False
            raise
        if background:
            self._thread = threading.Thread(
                target=self._thread_main, name="rl6-r20-gpu-owner",
                daemon=True)
            self._thread.start()
        else:
            self._loop()
        return self

    def run(self, *, timeout_s: float | None = None,
            max_batches: int | None = None) -> dict[str, Any]:
        """Run the owner loop synchronously until timeout/max_batches/stop."""
        if self._closed:
            raise Rl6NativeOwnerError("owner_closed")
        if self._thread is not None and self._thread.is_alive():
            raise Rl6NativeOwnerError("owner_already_running")
        if max_batches is not None and (
                type(max_batches) is not int or max_batches < 0):
            raise ValueError("rl6_owner_max_batches_must_be_non_negative")
        if timeout_s is not None and (
                type(timeout_s) not in (int, float)
                or isinstance(timeout_s, bool)
                or not math.isfinite(float(timeout_s))
                or timeout_s < 0):
            raise ValueError("rl6_owner_timeout_s_must_be_finite_non_negative")
        if not self._warmup_done:
            self.warmup_graphs()
        self._stop_event.clear()
        self._started = True
        try:
            self._ensure_backend_started()
        except BaseException:
            self._started = False
            raise
        current_thread = threading.current_thread()
        self._thread = current_thread
        try:
            return self._loop(max_batches=max_batches, timeout_s=timeout_s)
        finally:
            if self._thread is current_thread:
                self._thread = None
            self._started = False

    def serve_forever(self) -> dict[str, Any]:
        """Blocking alias for ``run()`` (owner loop until ``stop()``)."""
        return self.run()

    def _backend_stats_snapshot(self) -> dict[str, Any]:
        if self._final_backend_stats is not None:
            return self._final_backend_stats
        try:
            stats = self.backend.get_stats()
        except Exception as error:  # noqa: BLE001 - telemetry must not fail
            return {"error": f"{type(error).__name__}:{str(error)[:240]}"}
        if isinstance(stats, dict):
            return stats
        return {"value": stats}

    def _owner_stats_locked(self) -> dict[str, Any]:
        runner = self.runner
        batches = int(self.owner_batches)
        runtime_stats: dict[str, Any] = {
            "owner_batches": batches,
            "owner_valid_rows": int(self.owner_valid_rows),
            "owner_padded_rows": int(self.owner_padded_rows),
            "owner_submit_us_sum": float(self.owner_submit_us_sum),
            "owner_submit_us_avg": (
                float(self.owner_submit_us_sum) / batches if batches else 0.0),
            "owner_gpu_exec_ms_sum": float(self.owner_gpu_exec_ms_sum),
            "owner_gpu_exec_ms_avg": (
                float(self.owner_gpu_exec_ms_sum) / batches if batches else 0.0),
            "owner_idle_polls": int(self.owner_idle_polls),
            "owner_failed_batches": int(self.owner_failed_batches),
            "owner_completed_batches": int(self.owner_completed_batches),
            "owner_inflight": len(self._inflight),
            "owner_inflight_peak": int(self.owner_inflight_peak),
            "owner_simulated_batches": int(self.owner_simulated_batches),
            "owner_poll_errors": int(self.owner_poll_errors),
            "owner_complete_errors": int(self.owner_complete_errors),
            "owner_fail_batch_errors": int(self.owner_fail_batch_errors),
            "owner_audit_errors": int(self.owner_audit_errors),
            "reload_count": int(self.reload_count),
            "reloads": int(self.reload_count),
            "reload_graph_captures": int(self.reload_graph_captures),
            "reload_graph_replays": int(self.reload_graph_replays),
            "policy_version": int(self.policy_version),
            "cuda_graph_replays": int(runner.replays) if runner else 0,
            "cuda_graph_captures": int(runner.captures) if runner else 0,
            "cuda_graph_eager_fallbacks": (
                int(runner.eager_fallbacks) if runner else 0),
            "cuda_graph_eager_fallback_reasons": (
                dict(runner.eager_fallback_reasons) if runner else {}),
            "avg_batch_size": (
                float(self.owner_valid_rows) / batches if batches else 0.0),
            "batches": batches,
            "rows_forwarded": int(self.owner_valid_rows),
            "padded_rows_forwarded": int(self.owner_padded_rows),
            "device": str(self.device),
            "model": (self.config.name if self.config is not None
                      else self.model_arch_name),
            "use_bf16": bool(self.use_bf16),
            "simulated_forward_ms": self.simulated_forward_ms,
            "graph_preset": self.graph_preset.name,
            "planned_graphs": (
                self.plan.graph_count if self.plan is not None else 0),
            "last_reload_parity": self.last_reload_parity,
            "last_reload_error": self.last_reload_error,
            "last_batch_error": self.last_batch_error,
            "last_poll_error": self.last_poll_error,
            "last_complete_error": self.last_complete_error,
            "last_shutdown_error": self.last_shutdown_error,
            "loop_error": self._loop_error,
            "closed": bool(self._closed),
        }
        return runtime_stats

    def stats(self) -> dict[str, Any]:
        """JSON-safe owner + backend telemetry report (alias: :meth:`report`)."""
        return self.report()

    def report(self) -> dict[str, Any]:
        """Full JSON-safe report merged with ``backend.get_stats()``.

        The report keeps owner telemetry at the top level and under ``runtime``,
        the backend snapshot under ``backend`` (and non-conflicting backend keys
        merged at the top level), and a one-entry ``inference_workers`` list in
        the per-worker collector schema (``inference_workers[0]``).
        """
        with self._lock:
            runtime_stats = self._owner_stats_locked()
            backend_stats = self._backend_stats_snapshot()
            poller_report = (
                dict(self.publication_report)
                if self.publication_report else {"enabled": False})
            if self.poller is not None:
                poller_report = {
                    **self.poller.report(),
                    **{key: value for key, value in poller_report.items()
                       if key not in ("polls", "reads", "candidates",
                                      "last_error", "consecutive_errors")},
                }
            graph_policy = (
                self.runner.graph_policy_report()
                if self.runner is not None else None)
            warmup = (
                _json_safe(self.warmup_report)
                if self.warmup_report is not None else None)
            warmed = self._warmup_done
        owner_keys = {
            "owner_batches", "owner_valid_rows", "owner_padded_rows",
            "owner_submit_us_sum", "owner_gpu_exec_ms_sum",
            "owner_idle_polls", "reload_count", "reload_graph_captures",
            "policy_version", "cuda_graph_replays",
            "cuda_graph_eager_fallbacks", "cuda_graph_eager_fallback_reasons",
        }
        owner_stats = {
            key: value for key, value in runtime_stats.items()
            if key.startswith("owner_") or key in owner_keys}
        merged: dict[str, Any] = dict(runtime_stats)
        if isinstance(backend_stats, Mapping):
            for key, value in backend_stats.items():
                if key not in merged:
                    merged[key] = value
            if "commits_acked" not in merged and "commit_acks_delivered" in backend_stats:
                merged["commits_acked"] = backend_stats["commit_acks_delivered"]
        # merge_inference_reports() / measured_system_evidence() read report["runtime"].
        # Keep owner-only telemetry under report["owner"] and raw backend stats under
        # report["backend"], while exposing the unified worker counters in report["runtime"].
        if self.device.type == "cuda":
            merged["service_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        worker_stats = {**merged, "worker": 0}
        report: dict[str, Any] = {
            **merged,
            "schema": "stpd/rl6-r20-gpu-owner-1",
            "role": "rl6_native_gpu_owner",
            "worker": 0,
            "warmup_done": bool(warmed),
            "runtime": dict(merged),
            "owner": owner_stats,
            "backend": dict(backend_stats)
            if isinstance(backend_stats, Mapping) else backend_stats,
            "inference_workers": [worker_stats],
            "graph_policy": graph_policy,
            "warmup": warmup,
            "publication": poller_report,
        }
        return _json_safe(report)

    def stop(self, timeout_s: float = 30.0) -> dict[str, Any]:
        """Stop the loop, drain in-flight CUDA events, release, destroy."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() \
                and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                raise Rl6NativeOwnerError(
                    "owner_stop_timeout",
                    f"owner thread did not stop within {timeout_s}s")
        self._thread = None
        self._shutdown(timeout_s=timeout_s)
        return self.report()

    def close(self, timeout_s: float = 30.0) -> dict[str, Any]:
        """Alias for :meth:`stop` that returns the final report."""
        return self.stop(timeout_s=timeout_s)

    def _shutdown(self, *, timeout_s: float = 30.0) -> None:
        with self._lock:
            if self._closed:
                return
            # 1. Drain every in-flight CUDA event and complete its batch while
            #    the pinned buffers are still alive.
            try:
                self._drain_completed(block=True)
            except Exception as error:  # noqa: BLE001 - keep tearing down
                self.last_shutdown_error = (
                    f"drain:{type(error).__name__}:{str(error)[:200]}")
            # 2. Stop the backend gateway and snapshot its final counters.
            #    The owner thread has already stopped, so bound the drain wait
            #    to avoid hanging the full shutdown timeout when live clients
            #    keep sending frames after SIGTERM.
            drain_ms = min(int(timeout_s * 1000.0), 1000)
            try:
                self.backend.drain_and_stop(drain_ms)
            except Exception as error:  # noqa: BLE001
                self.last_shutdown_error = (
                    f"drain_and_stop:{type(error).__name__}:"
                    f"{str(error)[:200]}")
            snapshot = self._backend_stats_snapshot()
            self._final_backend_stats = _json_safe(snapshot)
            # 3. Release the staging pools only after all GPU readers drained.
            self.staging_pool.release()
            for slot in self.d2h_slots:
                slot.release()
            # 4. Destroy the backend last.
            if not self._backend_destroyed:
                try:
                    self.backend.destroy()
                except Exception as error:  # noqa: BLE001
                    self.last_shutdown_error = (
                        f"destroy:{type(error).__name__}:"
                        f"{str(error)[:200]}")
                self._backend_destroyed = True
            self._closed = True
            self._started = False

    def __enter__(self) -> Rl6NativeGpuOwner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "GatewayBackend",
    "PublicationPoller",
    "PublishedWeights",
    "RL6_ACTION_NUM_DIM",
    "RL6_ENTITY_NUM_DIM",
    "RL6_GLOBAL_NUM_DIM",
    "RL6_OUTCOME_CLASSES",
    "Rl6NativeGpuOwner",
    "Rl6NativeOwnerError",
    "Rl6ReadyBatch",
    "Rl6StagingPool",
    "Rl6StagingSlot",
    "STAGING_PTR_FIELDS",
]


if __name__ == "__main__":
    from .service import main as _r20_service_main

    raise SystemExit(_r20_service_main())
