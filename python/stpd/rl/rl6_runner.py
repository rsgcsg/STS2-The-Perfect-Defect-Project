"""Live RL6 training: shard ingestion, GAE/soft-TD targets, PPO/distillation, DDP.

Three layers, each independently testable:

* :class:`Rl6ShardDataset` ingests immutable :class:`ColumnarWirePage` shards and
  their ``.rollout.json`` sidecars directly.  No raw JSON round trip: the page's
  own CRC and SHA-256 are checked against the sidecar, the decoded row goes
  through :func:`stpd.p1.v3.batch.wire_rows_to_gpu_batch`, and the rollout
  metadata only contributes the fields a wire row cannot know (the sampled
  action, the sampling log-probability, reward/value, terminal facts and the
  sampling outcome distribution).
* :class:`Rl6ReplayBuffer` owns B2 natural-problem replay weighting: rows from a
  marked natural problem get the configured sampling weight, and the buffer
  reports the realised problem-slice mass instead of guessing it.
* :class:`Rl6LiveTrainer` owns the loop the two A0 -> A10 entry points share:
  fresh white-paper MFast (``step_ppo``) and 5M-row short policy distillation
  warm-start (``step_distill``).  It wraps :func:`stpd.rl.rl6_trainer.rl6_ppo_step`
  and :func:`stpd.rl.rl6_trainer.rl6_distill_step` -- the frozen loss owners --
  with EMA, strict-FP32 score-head publication, Cooling v2.1 (decoupled
  ``head_lr``, verified unscaled at step 0), optional ``torch.nn.parallel.
  DistributedDataParallel`` and atomic versioned checkpoints.

Why DDP is attached the way it is: the two frozen step functions are the single
owner of the RL6 loss shape and type-check their model as ``Rl6MFast``.  The
trainer therefore keeps the real ``DistributedDataParallel`` wrapper (its reducer
averages gradients during ``backward`` exactly as on any DDP run) and exposes it
as an ``Rl6MFast`` *view* of the same module for those two calls.  If a torch
release refuses that view, the trainer falls back to an explicit pre-optimizer
all-reduce of every parameter gradient; both paths leave every rank with the
same ``theta``.

The CLI is the operator entry point::

    python -m stpd.rl.rl6_runner --mode ppo --model mfast_256 --device cuda ...
    python -m stpd.rl.rl6_runner --mode distill --rows 5000000 ...
    python -m stpd.rl.rl6_runner --mode bench --device cuda --model mfast_256

R18+ learner controls: ``--compile-mode`` selects the torch.compile mode and
``--learner-cpu-producer`` moves page open/derive/plan/decode/pack into one
spawned CUDA-free process (shared-memory ring, zero pickled tensors).  Its
lookahead chunk is derived exactly once in the child; the parent only copies
ring slots into pinned staging and queues H2D.  The pinned staging pool and
the granular ``pin_ms``/``h2d_issue_ms``/``gc_pause_ms``/``producer_wait_ms``/
``producer_open_derive_ms``/``producer_decode_ms``/``producer_shm_write_ms``
telemetry are always on.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import gc
import hashlib
import json
import math
import multiprocessing
import operator
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from stpd.p1.rl6_forward import BucketSpec, enable_torch_compile
from stpd.p1.rl6_model import (
    Rl6GpuBatch,
    Rl6MFast,
    Rl6ModelConfig,
    analytical_parameter_count,
    estimate_flops_per_row,
)
from stpd.p1.rl6_sidecar import (
    _FLAG_COMBAT,
    _FLAG_HAS_BOOTSTRAP_VALUE,
    _FLAG_HAS_BOUNDARY_PROBS,
    _FLAG_HAS_NATURAL_PROBLEM,
    _FLAG_HAS_OUTCOME_PROBS,
    _FLAG_HAS_SNAPSHOT_PAIR,
    _FLAG_PROBLEM,
    _FLAG_TERMINAL,
    RL6_LEGACY_SIDECAR_SCHEMAS,
    RL6_SIDECAR_SCHEMA,
    RL6_SIDECAR_SCHEMAS,
    decode_binary_sidecar,
    is_binary_sidecar_bytes,
    read_binary_sidecar_header,
)
from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import (
    ColumnarWirePage,
    open_page,
    wire_rows_to_gpu_batch,
)
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import (
    RL6_MODEL_ARCHES,
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6Contract,
    Rl6WeightPublisher,
    arch_for_config,
    model_config_for_arch,
)
from stpd.rl.rl6_hardware import current as current_hardware
from stpd.rl.rl6_heads import (
    OUTCOME_CLASSES,
    class_reward_values,
    legal_outcome_mask_batch,
)
from stpd.rl.rl6_trainer import (
    Rl6PpoTargets,
    Rl6TrainConfig,
    rl6_distill_step,
    rl6_ppo_step,
    rl6_ppo_step_accumulated,
)

RL6_RUN_SCHEMA = "stpd/rl6-live-run-1"
RL6_FIXTURE_SCHEMA = "stpd/rl6-fixture-run-1"
_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")

# `MFast-256`: 1.437 GFLOP/row forward and 4.311 fwd+bwd, `MFast-192`: 0.832 /
# 2.496, both at the canonical 128-scene / 64-action bucket.  The benchmark
# re-derives them from `estimate_flops_per_row` and reports any drift.
RL6_CANONICAL_SCENE_LEN = 128
RL6_CANONICAL_ACTION_LEN = 64
A100_BF16_TFLOPS = 312.0
# Friday cards are A100 PCIe 40GB: 1,555.2 GB/s datasheet HBM2 peak,
# ~1,377 GB/s measured continuous copy deliverable.
A100_HBM_BYTES_PER_S = 1.5552e12
A100_HBM_DELIVERABLE_BYTES_PER_S = 1.377e12
TEN_GIGABIT_BYTES_PER_S = 1.25e9
RL6_ARCHITECTURE_FLOPS: dict[str, tuple[float, float]] = {
    "mfast_256": (1.437e9, 4.311e9),
    "mfast_192": (0.832e9, 2.496e9),
}
MAX_SIDECAR_BYTES = 256 * 1024 * 1024
MAX_PAGES = 100_000
MODEL_FAMILY_RL6 = "rl6_mfast"
_TERMINAL_BOOTSTRAP = 0.0
# The frozen vocabulary every RL6 role shares.  A `[rl6].vocab_path` overrides it;
# the default is the same fixture the direct host encodes against.
RL6_DEFAULT_VOCAB_PATH = "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
# `stpd.rl.rl6_teacher_export` writes one `teacher.json` beside the pages: the
# self-describing teacher-supervision payload this learner consumes directly.
RL6_TEACHER_FILENAME = "teacher.json"
RL6_DISTILL_ENTRIES = frozenset({"distill", "distill_5m", "distill_then_ppo"})
RL6_MAX_EPISODE_TARGET_ROWS = 64  # frozen primitive per-call window; _derive uses the whole episode

# -- R18+ learner CPU offload / pinned staging -----------------------------
# One reusable page-load pool for every dataset in this process.  The old code
# built and destroyed a fresh ThreadPoolExecutor on every ingest (one per live
# step), which is pure thread churn on the lookahead critical path.
_PAGE_LOADER_MAX_WORKERS = 8
_page_loader_lock = threading.Lock()
_page_loader_pool: ThreadPoolExecutor | None = None

# A bounded pinned-host staging pool.  ``cudaHostAlloc``/``cudaFreeHost`` is
# expensive on the concurrent-lookahead path (roughly 25 tensors x 16
# microbatches = ~400 allocate/free pairs per optimizer step), so slots are
# allocated once and refilled with ``copy_``.
_LEARNER_PINNED_POOL_SLOTS = 48
_LEARNER_PINNED_POOL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB host ceiling
_LEARNER_PINNED_POOL_ALIGN = 512

# Cross-process CPU producer protocol.  Large dense arrays travel through a
# pre-allocated POSIX shared-memory ring; the queues carry only compact
# descriptors (a few KiB), never pickled tensors.
_RL6_COMPILE_MODES = ("default", "max-autotune-no-cudagraphs", "reduce-overhead")
_CPU_PRODUCER_SCHEMA = "stpd/rl6-cpu-producer-2"
_CPU_PRODUCER_SLOTS = 3
# Persistent decode threads inside the spawned producer.  Page loading already
# uses the process-wide page-loader pool; this pool is only for
# ``Rl6ShardDataset.batch`` so 16 microbatches no longer serialise on one core.
_CPU_PRODUCER_DECODE_WORKERS = 4
_CPU_PRODUCER_ALIGN = 64
_CPU_PRODUCER_TIMEOUT_SECONDS = 600.0
_CPU_PRODUCER_JOIN_SECONDS = 5.0
_cpu_producer_shm_names: set[str] = set()
_cpu_producer_shm_lock = threading.Lock()


def _page_loader_executor() -> ThreadPoolExecutor:
    """The process-wide lazy page loader (threads survive across steps)."""
    global _page_loader_pool
    with _page_loader_lock:
        if _page_loader_pool is None:
            _page_loader_pool = ThreadPoolExecutor(
                max_workers=_PAGE_LOADER_MAX_WORKERS,
                thread_name_prefix="rl6-page-loader")
        return _page_loader_pool


def close_page_loader_pool() -> None:
    """Shut the reusable page-load pool down (next use recreates it)."""
    global _page_loader_pool
    with _page_loader_lock:
        pool, _page_loader_pool = _page_loader_pool, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=False)


class Rl6RunnerError(ValueError):
    """A live-runner refusal with one stable code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


# ---------------------------------------------------------------------------
# roofline arithmetic shared with the Friday benchmark


def rl6_flops_per_row(arch: str, *, forward_and_backward: bool) -> float:
    """The published per-row FLOP constant of one MFast candidate."""
    if arch not in RL6_ARCHITECTURE_FLOPS:
        raise Rl6RunnerError("rl6_unknown_model_arch", repr(arch))
    forward, backward = RL6_ARCHITECTURE_FLOPS[arch]
    return backward if forward_and_backward else forward


def mfu_percent(arch: str, rows_per_second: float, cards: int) -> float:
    """Model-FLOPs utilisation: measured fwd+bwd FLOPs over dense BF16 peak."""
    if type(cards) is not int or cards < 1:
        raise Rl6RunnerError("rl6_invalid_card_count", repr(cards))
    if not math.isfinite(rows_per_second) or rows_per_second < 0:
        raise Rl6RunnerError("rl6_invalid_throughput", repr(rows_per_second))
    peak = current_hardware().bf16_tflops * 1e12 * cards
    return 100.0 * rows_per_second * rl6_flops_per_row(
        arch, forward_and_backward=True) / peak


def shape_flops_per_row(arch: str, scene_len: int, action_len: int, *,
                        forward_and_backward: bool) -> float:
    """The exact analytical FLOPs of one row at the measured bucket shape.

    The published 128x64 constants are a family summary, not the shape a
    particular benchmark batch was padded to (the RL6 fixture uses 128x32).  The
    MFU numerator must use the actual ``(L_scene, L_act)`` the model computed on,
    following the frozen sparse-safe analytical accounting in
    :func:`stpd.p1.rl6_model.estimate_flops_per_row`; the train/backward ratio
    stays the published 3x (forward + 2x backward, matching both arch constants).
    """
    if scene_len < 1 or action_len < 1:
        raise Rl6RunnerError("rl6_invalid_flop_shape",
                             f"{scene_len}x{action_len}")
    config = model_config_for_arch(arch)
    forward = float(estimate_flops_per_row(config, scene_len, action_len))
    return 3.0 * forward if forward_and_backward else forward


def mfu_percent_at_shape(arch: str, rows_per_second: float, cards: int,
                         scene_len: int, action_len: int, *,
                         forward_and_backward: bool = True) -> float:
    """MFU at the actual measured bucket shape (never the 128x64 constant)."""
    if type(cards) is not int or cards < 1:
        raise Rl6RunnerError("rl6_invalid_card_count", repr(cards))
    if not math.isfinite(rows_per_second) or rows_per_second < 0:
        raise Rl6RunnerError("rl6_invalid_throughput", repr(rows_per_second))
    flops = shape_flops_per_row(
        arch, scene_len, action_len, forward_and_backward=forward_and_backward)
    return 100.0 * rows_per_second * flops / (current_hardware().bf16_tflops * 1e12 * cards)


def release_roofline_estimate(arch: str, scene_len: int = RL6_CANONICAL_SCENE_LEN,
                              action_len: int = RL6_CANONICAL_ACTION_LEN
                              ) -> dict[str, float]:
    """Analytic FLOPs against the published constants (the drift check)."""
    from stpd.p1.rl6_model import estimate_flops_per_row

    config = model_config_for_arch(arch)
    analytic = float(estimate_flops_per_row(config, scene_len, action_len))
    published = rl6_flops_per_row(arch, forward_and_backward=False)
    return {
        "analytic_fwd_flops_per_row": analytic,
        "published_fwd_flops_per_row": published,
        "drift_pct": 100.0 * (analytic - published) / published,
        "parameter_count": float(analytical_parameter_count(config)),
    }


# ---------------------------------------------------------------------------
# rollout sidecars


def _finite(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise Rl6RunnerError("rl6_invalid_rollout_field", name)
    return float(value)


def _integer(value: Any, name: str, *, low: int, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        raise Rl6RunnerError("rl6_invalid_rollout_field", name)
    return value


def _probability_row(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != OUTCOME_CLASSES:
        raise Rl6RunnerError("rl6_invalid_outcome_probabilities", name)
    row = tuple(_finite(item, f"{name}[]") for item in value)
    if any(item < 0.0 or item > 1.0 for item in row):
        raise Rl6RunnerError("rl6_invalid_outcome_probabilities", name)
    if not math.isclose(sum(row), 1.0, abs_tol=1e-5):
        raise Rl6RunnerError("rl6_invalid_outcome_probabilities", f"{name} mass")
    return row


@dataclass(frozen=True)
class Rl6RolloutRow:
    """One row's rollout facts (the part the immutable wire page cannot carry)."""

    trajectory_id: str
    step: int
    action: int
    old_logp: float
    reward: float
    value: float
    terminal: bool
    combat: bool
    outcome_class: int
    hp_target: float
    outcome_probs: tuple[float, ...] | None
    boundary_probs: tuple[float, ...] | None
    natural_problem: str | None
    problem: bool
    weight: float
    policy_version: int
    ascension: int
    # Optional explicit successor value for a truncated segment tail.  When it is
    # absent the tail value is the expected reward of ``boundary_probs``.
    bootstrap_value: float | None = None
    bootstrap_snapshot_pair: tuple[int, int] | None = None

    def validate(self) -> None:
        if not isinstance(self.trajectory_id, str) or not self.trajectory_id:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "trajectory_id")
        if type(self.step) is not int or self.step < 0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "step")
        if type(self.action) is not int or self.action < 0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "action")
        if not math.isfinite(self.old_logp) or self.old_logp > 0.0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "old_logp")
        for name in ("reward", "value", "hp_target"):
            if not math.isfinite(float(getattr(self, name))):
                raise Rl6RunnerError("rl6_invalid_rollout_field", name)
        if self.bootstrap_value is not None and not math.isfinite(
                float(self.bootstrap_value)):
            raise Rl6RunnerError("rl6_invalid_rollout_field", "bootstrap_value")
        if self.bootstrap_snapshot_pair is not None:
            current, successor = self.bootstrap_snapshot_pair
            if (self.terminal or self.boundary_probs is None or self.bootstrap_value is None
                    or current <= 0 or successor <= 0 or successor == current):
                raise Rl6RunnerError("rl6_invalid_bootstrap_snapshot_witness")
        if self.hp_target < 0:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "hp_target")
        if type(self.terminal) is not bool or type(self.combat) is not bool \
                or type(self.problem) is not bool:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "boolean flags")
        if type(self.outcome_class) is not int or not 0 <= self.outcome_class < OUTCOME_CLASSES:
            raise Rl6RunnerError("rl6_invalid_outcome_class", repr(self.outcome_class))
        for name in ("outcome_probs", "boundary_probs"):
            row = getattr(self, name)
            if row is not None and (
                    not isinstance(row, tuple) or len(row) != OUTCOME_CLASSES
                    or not math.isclose(sum(row), 1.0, abs_tol=1e-5)):
                raise Rl6RunnerError("rl6_invalid_outcome_probabilities", name)
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise Rl6RunnerError("rl6_invalid_replay_weight", repr(self.weight))
        if type(self.ascension) is not int or not 0 <= self.ascension <= 10:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "ascension")

    @classmethod
    def from_json(cls, value: Any, *, default_policy_version: int = 0,
                  default_ascension: int = 0) -> Rl6RolloutRow:
        if not isinstance(value, dict):
            raise Rl6RunnerError("rl6_invalid_rollout_row")

        def pick(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in value:
                    return value[name]
            return default

        terminal = pick("terminal", "done", default=False)
        combat = pick("combat", "in_combat", default=True)
        problem = pick("problem", "is_problem", default=False)
        if type(terminal) is not bool or type(combat) is not bool or type(problem) is not bool:
            raise Rl6RunnerError("rl6_invalid_rollout_field", "boolean flags")
        outcome_probs = pick("outcome_probs", "probabilities")
        boundary_probs = pick("boundary_probs", "boundary")
        natural_problem = pick("natural_problem", "problem_slice")
        bootstrap_value = pick("bootstrap_value", "successor_value")
        witness = pick("bootstrap_successor_snapshot_id")
        snapshots = None
        if witness is not None:
            successor = _integer(witness, "bootstrap_successor_snapshot_id", low=1)
            ack_snapshot = _integer(pick("next_snapshot_id"), "next_snapshot_id", low=1)
            current = _integer(pick("snapshot_id"), "snapshot_id", low=1)
            if ack_snapshot != successor:
                raise Rl6RunnerError("rl6_invalid_bootstrap_snapshot_witness")
            snapshots = (current, successor)
        row = cls(
            trajectory_id=cast(str, pick("trajectory_id", "episode_id", "trajectory")),
            step=_integer(pick("step", "step_index", "index"), "step", low=0),
            action=_integer(pick("action", "action_index"), "action", low=0),
            old_logp=_finite(pick("old_logp", "behavior_logp", "policy_log_prob"),
                             "old_logp"),
            reward=_finite(pick("reward", "rewards", default=0.0), "reward"),
            value=_finite(pick("value", "values", default=0.0), "value"),
            terminal=terminal,
            combat=combat,
            outcome_class=_integer(pick("outcome_class", "label", default=0),
                                   "outcome_class", low=0, high=OUTCOME_CLASSES - 1),
            hp_target=_finite(pick("hp_target", "hp", default=0.0), "hp_target"),
            outcome_probs=(None if outcome_probs is None
                           else _probability_row(outcome_probs, "outcome_probs")),
            boundary_probs=(None if boundary_probs is None
                            else _probability_row(boundary_probs, "boundary_probs")),
            natural_problem=(None if natural_problem is None else str(natural_problem)),
            problem=problem,
            weight=_finite(pick("weight", "replay_weight", default=1.0), "weight"),
            policy_version=_integer(pick("policy_version", default=default_policy_version),
                                    "policy_version", low=0),
            ascension=_integer(pick("ascension", default=default_ascension), "ascension",
                               low=0, high=10),
            bootstrap_value=(None if bootstrap_value is None
                             else _finite(bootstrap_value, "bootstrap_value")),
            bootstrap_snapshot_pair=snapshots,
        )
        row.validate()
        return row


class _RolloutRowsView(Sequence[Rl6RolloutRow]):
    """Lazy ``Sequence`` over a binary sidecar's columnar row storage.

    The binary codec already holds every field as a contiguous NumPy column.  A
    65k-row page therefore never constructs 65k :class:`Rl6RolloutRow` objects
    (nor their 53-float probability tuples) unless a caller actually indexes
    ``sidecar.rows``.  ``len()``, iteration, slicing and ``isinstance(...,
    Sequence)`` keep the historical list contract.
    """

    __slots__ = ("_sidecar",)

    def __init__(self, sidecar: Rl6RolloutSidecar) -> None:
        self._sidecar = sidecar

    def __len__(self) -> int:
        return self._sidecar.row_count

    def __getitem__(self, index: int | slice
                    ) -> Rl6RolloutRow | list[Rl6RolloutRow]:
        if isinstance(index, slice):
            return [self._sidecar.materialize_row(position)
                    for position in range(*index.indices(len(self)))]
        try:
            pos = operator.index(index)
        except TypeError as error:
            raise TypeError("rollout row index must be an int or slice") from error
        if pos < 0:
            pos += len(self)
        if not 0 <= pos < len(self):
            raise IndexError(f"rollout row {pos} outside 0..{len(self) - 1}")
        return self._sidecar.materialize_row(pos)

    def __iter__(self) -> Iterator[Rl6RolloutRow]:
        for index in range(len(self)):
            yield self._sidecar.materialize_row(index)


@dataclass
class Rl6RolloutSidecar:
    """The parsed ``<page>.rollout.json`` record for one immutable page.

    ``.rollout.bin`` sidecars additionally keep their decoded columns in
    ``columns`` and expose ``rows`` as a lazy :class:`_RolloutRowsView`; JSON
    sidecars keep the historical eager ``list[Rl6RolloutRow]``.
    """

    page_id: str
    page_sha256: str
    vocab_digest: str
    policy_version: int
    rows: Sequence[Rl6RolloutRow]
    schema_hash_u64: int = schema.SCHEMA_HASH_U64
    encoder_sha_u64: int = schema.ENCODER_SHA_U64
    # Binary-only fast path (``None`` for JSON sidecars).
    columns: dict[str, np.ndarray] | None = None
    trajectories: list[str] | None = None
    natural_problems: list[str] | None = None
    boundary_slots: np.ndarray | None = None

    @property
    def row_count(self) -> int:
        if self.columns is not None:
            return int(self.columns["flags"].shape[0])
        return len(self.rows)

    def materialize_row(self, index: int) -> Rl6RolloutRow:
        """Build one :class:`Rl6RolloutRow` from the stored representation."""
        columns = self.columns
        if columns is None:
            return self.rows[index]  # type: ignore[index]
        flags = int(columns["flags"][index])
        slot = int(self.boundary_slots[index]) if self.boundary_slots is not None else -1
        boundary = (None if slot < 0
                    else tuple(float(value)
                               for value in columns["boundary_probs"][slot]))
        natural_index = int(columns["natural_problem_idx"][index])
        natural_problem = (
            self.natural_problems[natural_index]
            if ((flags & _FLAG_HAS_NATURAL_PROBLEM)
                and self.natural_problems is not None
                and 0 <= natural_index < len(self.natural_problems))
            else None)
        snapshot_pair = (
            (int(columns["snap_current"][index]),
             int(columns["snap_successor"][index]))
            if (flags & _FLAG_HAS_SNAPSHOT_PAIR) else None)
        return Rl6RolloutRow(
            trajectory_id=self.trajectories[int(columns["traj_idx"][index])],
            step=int(columns["step"][index]),
            action=int(columns["action"][index]),
            old_logp=float(columns["old_logp"][index]),
            reward=float(columns["reward"][index]),
            value=float(columns["value"][index]),
            terminal=bool(flags & _FLAG_TERMINAL),
            combat=bool(flags & _FLAG_COMBAT),
            outcome_class=int(columns["outcome_class"][index]),
            hp_target=float(columns["hp_target"][index]),
            outcome_probs=(tuple(float(value)
                                 for value in columns["outcome_probs"][index])
                           if (flags & _FLAG_HAS_OUTCOME_PROBS) else None),
            boundary_probs=boundary,
            natural_problem=natural_problem,
            problem=bool(flags & _FLAG_PROBLEM),
            weight=float(columns["weight"][index]),
            policy_version=int(columns["policy_version"][index]),
            ascension=int(columns["ascension"][index]),
            bootstrap_value=(float(columns["bootstrap_value"][index])
                             if (flags & _FLAG_HAS_BOOTSTRAP_VALUE) else None),
            bootstrap_snapshot_pair=snapshot_pair,
        )

    @classmethod
    def from_json(cls, value: Any) -> Rl6RolloutSidecar:
        if not isinstance(value, dict) or value.get("schema") not in RL6_SIDECAR_SCHEMAS:
            raise Rl6RunnerError("rl6_unsupported_sidecar_schema")
        page_id = value.get("page_id")
        digest = value.get("page_sha256")
        vocab = value.get("vocab_digest")
        if not isinstance(page_id, str) or not page_id:
            raise Rl6RunnerError("rl6_invalid_sidecar_page_id")
        if not isinstance(digest, str) or not _HEX_DIGEST.fullmatch(digest):
            raise Rl6RunnerError("rl6_invalid_sidecar_page_digest")
        if not isinstance(vocab, str) or not _HEX_DIGEST.fullmatch(vocab):
            raise Rl6RunnerError("rl6_invalid_sidecar_vocab_digest")
        schema_hash = value.get("schema_hash_u64", schema.SCHEMA_HASH_U64)
        encoder_sha = value.get("encoder_sha_u64", schema.ENCODER_SHA_U64)
        if type(schema_hash) is not int or not 0 < schema_hash < 1 << 64:
            raise Rl6RunnerError("rl6_invalid_sidecar_schema_hash")
        if type(encoder_sha) is not int or not 0 < encoder_sha < 1 << 64:
            raise Rl6RunnerError("rl6_invalid_sidecar_encoder_sha")
        policy_version = _integer(value.get("policy_version", 0), "policy_version", low=0)
        raw_rows = value.get("rows")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise Rl6RunnerError("rl6_invalid_sidecar_rows")
        row_count = value.get("row_count")
        if row_count is not None and (
                type(row_count) is not int or row_count != len(raw_rows)):
            raise Rl6RunnerError("rl6_sidecar_row_count_mismatch", repr(row_count))
        rows = [Rl6RolloutRow.from_json(row, default_policy_version=policy_version)
                for row in raw_rows]
        sidecar = cls(page_id=page_id, page_sha256=digest.lower(),
                      vocab_digest=vocab.lower(), policy_version=policy_version,
                      rows=rows, schema_hash_u64=schema_hash,
                      encoder_sha_u64=encoder_sha)
        sidecar.validate()
        return sidecar

    def validate(self) -> None:
        grouped: dict[str, list[Rl6RolloutRow]] = {}
        for row in self.rows:
            rows = grouped.setdefault(row.trajectory_id, [])
            # A live page may be a contiguous *segment* of a lease: its first
            # row can start at any step, but the segment itself cannot skip.
            if rows and row.step != rows[0].step + len(rows):
                raise Rl6RunnerError(
                    "rl6_non_contiguous_trajectory",
                    f"{row.trajectory_id}:{row.step}!={len(rows)}")
            rows.append(row)
        for trajectory, rows in grouped.items():
            terminals = [index for index, row in enumerate(rows) if row.terminal]
            if len(terminals) > 1:
                raise Rl6RunnerError("rl6_duplicate_terminal_row", trajectory)
            if terminals and terminals[0] != len(rows) - 1:
                raise Rl6RunnerError("rl6_terminal_row_must_be_last", trajectory)
            last = rows[-1]
            if last.terminal and last.boundary_probs is not None:
                raise Rl6RunnerError("rl6_terminal_row_has_a_boundary", trajectory)
            # A page is only a segment: its non-terminal tail may continue in a
            # later page, so the confirmed successor distribution is checked
            # after every page is assembled by trajectory id (see _derive).
            for row in rows[:-1]:
                if row.outcome_probs is None:
                    raise Rl6RunnerError("rl6_td_row_requires_outcome_probs",
                                         f"{trajectory}:{row.step}")
            if not last.terminal and last.outcome_probs is None:
                raise Rl6RunnerError("rl6_td_row_requires_outcome_probs",
                                     f"{trajectory}:{last.step}")

    @classmethod
    def from_binary_bytes(cls, raw: bytes | memoryview) -> Rl6RolloutSidecar:
        try:
            header, cols = decode_binary_sidecar(raw)
        except ValueError as error:
            raise Rl6RunnerError("rl6_corrupt_sidecar", str(error)) from None
        if header.get("schema") not in RL6_SIDECAR_SCHEMAS:
            raise Rl6RunnerError("rl6_unsupported_sidecar_schema")
        page_id = header.get("page_id")
        digest = header.get("page_sha256")
        vocab = header.get("vocab_digest")
        if not isinstance(page_id, str) or not page_id:
            raise Rl6RunnerError("rl6_invalid_sidecar_page_id")
        if not isinstance(digest, str) or not _HEX_DIGEST.fullmatch(digest):
            raise Rl6RunnerError("rl6_invalid_sidecar_page_digest")
        if not isinstance(vocab, str) or not _HEX_DIGEST.fullmatch(vocab):
            raise Rl6RunnerError("rl6_invalid_sidecar_vocab_digest")
        schema_hash = header.get("schema_hash_u64", schema.SCHEMA_HASH_U64)
        encoder_sha = header.get("encoder_sha_u64", schema.ENCODER_SHA_U64)
        if type(schema_hash) is not int or not 0 < schema_hash < 1 << 64:
            raise Rl6RunnerError("rl6_invalid_sidecar_schema_hash")
        if type(encoder_sha) is not int or not 0 < encoder_sha < 1 << 64:
            raise Rl6RunnerError("rl6_invalid_sidecar_encoder_sha")
        policy_version = _integer(header.get("policy_version", 0), "policy_version", low=0)
        trajectories = header.get("trajectories")
        natural_problems = header.get("natural_problems") or []
        if not isinstance(trajectories, list) or not trajectories:
            raise Rl6RunnerError("rl6_invalid_sidecar_rows")
        outcome_classes = int(header.get("outcome_classes", OUTCOME_CLASSES))
        if outcome_classes != OUTCOME_CLASSES:
            raise Rl6RunnerError("rl6_invalid_outcome_probabilities", "outcome_classes")

        traj_idx = cols["traj_idx"]
        step = cols["step"]
        action = cols["action"]
        outcome_class = cols["outcome_class"]
        ascension = cols["ascension"]
        flags = cols["flags"]
        old_logp = cols["old_logp"]
        reward = cols["reward"]
        value = cols["value"]
        hp_target = cols["hp_target"]
        weight = cols["weight"]
        outcome_probs = cols["outcome_probs"]
        boundary_probs = cols["boundary_probs"]

        count = int(traj_idx.shape[0])
        if (int(traj_idx.max()) >= len(trajectories)
                or int(step.min()) < 0
                or int(action.min()) < 0
                or int(outcome_class.min()) < 0
                or int(outcome_class.max()) >= OUTCOME_CLASSES
                or int(ascension.max()) > 10):
            raise Rl6RunnerError("rl6_invalid_rollout_field", "binary_bounds")
        if (not bool(np.isfinite(old_logp).all()) or float(old_logp.max()) > 0.0
                or not bool(np.isfinite(reward).all())
                or not bool(np.isfinite(value).all())
                or not bool(np.isfinite(hp_target).all()) or float(hp_target.min()) < 0.0
                or not bool(np.isfinite(weight).all()) or float(weight.min()) <= 0.0):
            raise Rl6RunnerError("rl6_invalid_rollout_field", "binary_floats")
        has_op_mask = (flags & _FLAG_HAS_OUTCOME_PROBS) != 0
        if bool(has_op_mask.any()):
            op_valid = outcome_probs[has_op_mask]
            if (not bool(np.isfinite(op_valid).all()) or float(op_valid.min()) < 0.0
                    or not bool(np.allclose(op_valid.sum(axis=1), 1.0, atol=1e-4, rtol=0.0))):
                raise Rl6RunnerError("rl6_invalid_outcome_probabilities", "outcome_probs")
        if (boundary_probs.shape[0] > 0
                and (not bool(np.isfinite(boundary_probs).all())
                     or float(boundary_probs.min()) < 0.0
                     or not bool(np.allclose(
                         boundary_probs.sum(axis=1), 1.0, atol=1e-4, rtol=0.0)))):
            raise Rl6RunnerError("rl6_invalid_outcome_probabilities", "boundary_probs")

        # Validate the binary columns with the exact contract of the old
        # per-row ``sidecar.validate()`` but without materialising 65k
        # ``Rl6RolloutRow`` objects (or 3.4M Python probability floats).
        trajectory_count = len(trajectories)
        if int(traj_idx.max()) >= trajectory_count:
            raise Rl6RunnerError("rl6_invalid_sidecar_rows")
        term_mask = (flags & _FLAG_TERMINAL) != 0
        has_op = (flags & _FLAG_HAS_OUTCOME_PROBS) != 0
        has_bp = (flags & _FLAG_HAS_BOUNDARY_PROBS) != 0
        counts = np.bincount(traj_idx.astype(np.int64), minlength=trajectory_count)
        order = np.argsort(traj_idx, kind="stable")
        sorted_traj = traj_idx[order]
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        positions = np.arange(count, dtype=np.int64) - np.repeat(starts, counts)
        first_steps = np.zeros(trajectory_count, dtype=np.int64)
        first_steps[sorted_traj[starts]] = step[order[starts]]
        expected_steps = first_steps[sorted_traj] + positions
        mismatch = np.flatnonzero(step[order] != expected_steps)
        if mismatch.size:
            bad = int(mismatch[0])
            trajectory = int(sorted_traj[bad])
            raise Rl6RunnerError(
                "rl6_non_contiguous_trajectory",
                f"{trajectories[trajectory]}:{int(step[order[bad]])}")
        last_positions = starts + counts - 1
        last_rows = order[last_positions]
        terminal_per_trajectory = np.bincount(
            traj_idx[term_mask].astype(np.int64), minlength=trajectory_count)
        duplicates = np.flatnonzero(terminal_per_trajectory > 1)
        if duplicates.size:
            raise Rl6RunnerError(
                "rl6_duplicate_terminal_row", trajectories[int(duplicates[0])])
        for index in np.flatnonzero(term_mask):
            trajectory = int(traj_idx[index])
            if int(index) != int(last_rows[trajectory]):
                raise Rl6RunnerError(
                    "rl6_terminal_row_must_be_last", trajectories[trajectory])
            if has_bp[index]:
                raise Rl6RunnerError(
                    "rl6_terminal_row_has_a_boundary", trajectories[trajectory])
        nonlast = np.ones(count, dtype=bool)
        nonlast[last_rows] = False
        missing_outcome = np.flatnonzero(nonlast & ~has_op)
        missing_tail = np.flatnonzero(
            ~term_mask[last_rows] & ~has_op[last_rows])
        if missing_outcome.size or missing_tail.size:
            index = (int(missing_outcome[0]) if missing_outcome.size
                     else int(last_rows[int(missing_tail[0])]))
            raise Rl6RunnerError(
                "rl6_td_row_requires_outcome_probs",
                f"{trajectories[int(traj_idx[index])]}:{int(step[index])}")
        boundary_count = int(boundary_probs.shape[0])
        if int(has_bp.sum()) > boundary_count:
            raise Rl6RunnerError("rl6_corrupt_sidecar", "boundary_cursor")
        boundary_slots = np.full(count, -1, dtype=np.int64)
        boundary_slots[has_bp] = np.arange(int(has_bp.sum()), dtype=np.int64)
        sidecar = cls(
            page_id=page_id, page_sha256=digest.lower(),
            vocab_digest=vocab.lower(), policy_version=policy_version,
            rows=[], schema_hash_u64=schema_hash, encoder_sha_u64=encoder_sha,
            columns=cols, trajectories=list(trajectories),
            natural_problems=list(natural_problems),
            boundary_slots=boundary_slots)
        sidecar.rows = _RolloutRowsView(sidecar)
        return sidecar

    @classmethod
    def read_header_meta(cls, path: str | os.PathLike[str]
                         ) -> tuple[str, int, int, Rl6RolloutSidecar | None]:
        """Return ``(page_id, row_count, policy_version, optional_full_sidecar)`` quickly."""
        source = Path(path)
        try:
            header = read_binary_sidecar_header(source)
        except OSError as error:
            raise Rl6RunnerError("rl6_sidecar_unreadable", str(error)) from None
        except ValueError as error:
            raise Rl6RunnerError("rl6_corrupt_sidecar", str(error)) from None
        if header is not None:
            if header.get("schema") not in RL6_SIDECAR_SCHEMAS:
                raise Rl6RunnerError("rl6_unsupported_sidecar_schema")
            page_id = header.get("page_id")
            row_count = header.get("row_count")
            if not isinstance(page_id, str) or not page_id:
                raise Rl6RunnerError("rl6_invalid_sidecar_page_id")
            if type(row_count) is not int or row_count <= 0:
                raise Rl6RunnerError("rl6_sidecar_row_count_mismatch", repr(row_count))
            policy_version = int(header.get("policy_version", 0))
            return page_id, row_count, policy_version, None
        parsed = cls.from_path(source)
        return parsed.page_id, len(parsed.rows), int(parsed.policy_version), parsed

    @classmethod
    def read_header(cls, path: str | os.PathLike[str]
                    ) -> tuple[str, int, Rl6RolloutSidecar | None]:
        """Return ``(page_id, row_count, optional_full_sidecar)`` quickly.

        For ``.rollout.bin`` files this reads only the <1 KiB binary header and
        returns ``sidecar=None`` (deferring full column decode until ingest).
        For ``.rollout.json`` files it parses once and returns the parsed object
        so the caller never double-parses JSON.
        """
        page_id, row_count, _policy_version, parsed = cls.read_header_meta(path)
        return page_id, row_count, parsed

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> Rl6RolloutSidecar:
        source = Path(path)
        try:
            size = source.stat().st_size
        except OSError as error:
            raise Rl6RunnerError("rl6_sidecar_unreadable", str(error)) from None
        if size > MAX_SIDECAR_BYTES:
            raise Rl6RunnerError("rl6_sidecar_too_large", str(size))
        try:
            raw = source.read_bytes()
        except OSError as error:
            raise Rl6RunnerError("rl6_sidecar_unreadable", str(error)) from None
        if is_binary_sidecar_bytes(raw):
            return cls.from_binary_bytes(raw)
        try:
            return cls.from_json(json.loads(raw))
        except (ValueError, UnicodeDecodeError) as error:
            if isinstance(error, Rl6RunnerError):
                raise
            raise Rl6RunnerError("rl6_corrupt_sidecar", str(error)) from None

    def to_json(self) -> dict[str, Any]:
        def encode_row(row: Rl6RolloutRow) -> dict[str, Any]:
            record = {
                "trajectory_id": row.trajectory_id,
                "step": row.step,
                "action": row.action,
                "old_logp": row.old_logp,
                "reward": row.reward,
                "value": row.value,
                "terminal": row.terminal,
                "combat": row.combat,
                "outcome_class": row.outcome_class,
                "hp_target": row.hp_target,
                "outcome_probs": (None if row.outcome_probs is None
                                  else list(row.outcome_probs)),
                "boundary_probs": (None if row.boundary_probs is None
                                   else list(row.boundary_probs)),
                "natural_problem": row.natural_problem,
                "problem": row.problem,
                "weight": row.weight,
                "policy_version": row.policy_version,
                "ascension": row.ascension,
                "bootstrap_value": row.bootstrap_value,
            }
            if row.bootstrap_snapshot_pair is not None:
                current, successor = row.bootstrap_snapshot_pair
                record.update(snapshot_id=current, next_snapshot_id=successor,
                              bootstrap_successor_snapshot_id=successor)
            return record

        return {
            "schema": RL6_SIDECAR_SCHEMA,
            "page_id": self.page_id,
            "page_sha256": self.page_sha256,
            "vocab_digest": self.vocab_digest,
            "schema_hash_u64": self.schema_hash_u64,
            "encoder_sha_u64": self.encoder_sha_u64,
            "policy_version": self.policy_version,
            "row_count": len(self.rows),
            "rows": [encode_row(row) for row in self.rows],
        }


@dataclass(frozen=True)
class Rl6AdvantageConfig:
    """The frozen rollout advantage recipe.

    ``norm`` is ``joint`` or ``by_combat`` (class statistics for a class with at
    least ``class_min_rows`` rows, joint statistics for a smaller class).
    ``combat_end_kappa`` blends, on combat rows, the in-battle lambda trace
    ended at the value head with the full game GAE:
    ``A = (1 - kappa) * A_battle + kappa * A_game``; noncombat rows use A_game.
    """

    norm: str = "by_combat"
    gae_lambda: float = 0.99
    combat_end_kappa: float = 0.5
    class_min_rows: int = 32

    def __post_init__(self) -> None:
        if self.norm not in ("joint", "by_combat"):
            raise Rl6RunnerError("rl6_invalid_advantage_norm", repr(self.norm))
        if not 0.0 <= float(self.gae_lambda) <= 1.0:
            raise Rl6RunnerError("rl6_invalid_gae_lambda")
        if not 0.0 <= float(self.combat_end_kappa) <= 1.0:
            raise Rl6RunnerError("rl6_invalid_combat_end_kappa")
        if type(self.class_min_rows) is not int or self.class_min_rows < 1:
            raise Rl6RunnerError("rl6_invalid_class_min_rows")


def compute_gae_advantages(rewards: Tensor, values: Tensor, terminals: Tensor,
                           combat: Tensor, *, config: Rl6AdvantageConfig,
                           bootstrap_value: float = 0.0) -> tuple[Tensor, Tensor]:
    """Return ``(game_gae, blended)`` for one ordered trajectory.

    ``gamma = 1`` (the RL6 frozen target recursion).  The in-battle trace ends
    at the value head, so it never borrows a post-battle reward for a combat row;
    the game trace bootstraps the trajectory's confirmed boundary value.
    """
    if rewards.ndim != 1 or values.shape != rewards.shape or terminals.shape != rewards.shape \
            or combat.shape != rewards.shape or rewards.numel() == 0:
        raise Rl6RunnerError("rl6_invalid_trajectory_tensors")
    count = rewards.numel()
    gae = torch.zeros_like(rewards, dtype=torch.float32)
    trace = torch.zeros_like(rewards, dtype=torch.float32)
    next_gae = 0.0
    next_trace = 0.0
    for index in range(count - 1, -1, -1):
        terminal = bool(terminals[index])
        if terminal:
            next_value = _TERMINAL_BOOTSTRAP
        elif index == count - 1:
            next_value = float(bootstrap_value)
        else:
            next_value = float(values[index + 1])
        delta = float(rewards[index]) + next_value - float(values[index])
        next_gae = delta + float(config.gae_lambda) * (0.0 if terminal else next_gae)
        gae[index] = next_gae
        next_trace = (delta + float(config.gae_lambda) * next_trace
                      if bool(combat[index]) else 0.0)
        trace[index] = next_trace
    blended = torch.where(
        combat,
        (1.0 - float(config.combat_end_kappa)) * trace
        + float(config.combat_end_kappa) * gae,
        gae,
    )
    return gae, blended


def normalize_advantages(advantages: Tensor, combat: Tensor,
                         config: Rl6AdvantageConfig, *,
                         policy_mask: Tensor | None = None
                         ) -> tuple[Tensor, dict[str, Any]]:
    """``joint`` or ``by_combat`` normalisation over the learning rows.

    When ``policy_mask`` is supplied (e.g. ``K >= 2`` real decision rows),
    statistics are computed strictly over masked rows and unmasked rows are
    zeroed so single-action forced rows never dilute advantage variance or mean.
    """
    if advantages.ndim != 1 or combat.shape != advantages.shape:
        raise Rl6RunnerError("rl6_invalid_advantage_tensors")
    if advantages.numel() == 0:
        raise Rl6RunnerError("rl6_empty_advantage_batch")
    values = advantages.double()
    if policy_mask is None:
        active = torch.ones_like(values, dtype=torch.bool)
    else:
        if policy_mask.shape != advantages.shape:
            raise Rl6RunnerError("rl6_invalid_advantage_tensors")
        active = policy_mask.bool()
    active_values = values[active]
    if active_values.numel() == 0:
        normalized = torch.zeros_like(values)
        mean = 0.0
        scale = 1.0
    else:
        mean = float(active_values.mean())
        scale = max(float(active_values.std(unbiased=False)), 1e-8)
        normalized = torch.where(active, (values - mean) / scale,
                                 torch.zeros_like(values))
    stats: dict[str, Any] = {"rows": int(active_values.numel()),
                             "total_rows": int(values.numel()),
                             "mean": mean, "std": scale,
                             "normalization": config.norm}
    if config.norm == "by_combat":
        selected = combat.bool()
        for label, mask in (("combat", selected & active),
                            ("noncombat", (~selected) & active)):
            group = values[mask]
            entry: dict[str, Any] = {"rows": int(group.numel())}
            if group.numel():
                entry["mean"] = float(group.mean())
                entry["std"] = float(group.std(unbiased=False))
            if group.numel() >= config.class_min_rows:
                entry["used_class_statistics"] = True
                normalized[mask] = (group - group.mean()) / max(
                    float(group.std(unbiased=False)), 1e-8)
            else:
                entry["used_class_statistics"] = False
            stats[label] = entry
    return normalized.float(), stats


# ---------------------------------------------------------------------------
# shard dataset


@dataclass(frozen=True)
class Rl6DatasetRow:
    """One fully derived training row (page coordinates + rollout + targets)."""

    page_index: int
    page_row: int
    trajectory_id: str
    step: int
    action: int
    old_logp: float
    advantage: float
    outcome_advantage: float
    outcome_class: int
    hp_target: float
    # True only when ``hp_target`` is a completed post-fight target.  A combat
    # segment cut off by a chunk/segment boundary at a non-terminal tail has no
    # honest post-fight HP yet, so its rows carry ``hp_valid=False`` and the
    # HP head is masked out for them.
    hp_valid: bool
    terminal: bool
    combat: bool
    outcome_soft: tuple[float, ...]
    natural_problem: str | None
    problem: bool
    weight: float
    policy_version: int


@dataclass
class Rl6TrainingBatch:
    """One packed microbatch plus its PPO supervision (CPU or device tensors)."""

    batch: Rl6GpuBatch
    targets: Rl6PpoTargets
    rows: int
    decode_ms: float = 0.0
    page_ids: tuple[str, ...] = ()
    pin_memory: bool = False
    # Time this microbatch spent staging into pinned host memory (pool refill or
    # the fallback ``pin_memory()`` calls).  Telemetry sums it per step so the
    # ``pin_ms`` cost is visible instead of being hidden inside ``decode_ms``.
    pin_ms: float = 0.0
    # Optional ``_LearnerPinnedPool`` slot that owns this batch's pinned storage.
    # It is released only after the consumer's H2D copy has completed; a batch
    # created by any non-pool path leaves this ``None``.
    pool_slot: Any | None = None

    @property
    def pinned(self) -> bool:
        """True when every CPU tensor was allocated in pinned host memory."""
        return self.pin_memory

    def to(self, device: torch.device | str) -> Rl6TrainingBatch:
        target = torch.device(device)
        # Pinned (or already-device) tensors copy asynchronously on CUDA; a CPU
        # target stays a plain synchronous copy.  The dense batch fields follow
        # the same rule as the targets: the old ``Rl6GpuBatch.to`` used the
        # blocking default and made 16 x ~16 per-field copies wait one by one.
        non_blocking = target.type == "cuda"
        targets = replace(
            self.targets,
            **{name: _move_tensor(getattr(self.targets, name), target,
                                  non_blocking=non_blocking)
               for name in _RL6_TARGET_FIELDS},
        )
        return replace(
            self, batch=_move_gpu_batch(self.batch, target,
                                        non_blocking=non_blocking),
            targets=targets)


_RL6_TARGET_FIELDS = tuple(
    field_.name for field_ in fields(Rl6PpoTargets))


def _move_tensor(value: Tensor | None, target: torch.device, *,
                 non_blocking: bool) -> Tensor | None:
    """Move one optional tensor with an explicit copy-synchronisation rule."""
    return None if value is None else value.to(target, non_blocking=non_blocking)


def _move_gpu_batch(batch: Rl6GpuBatch, target: torch.device, *,
                    non_blocking: bool) -> Rl6GpuBatch:
    """Move every present dense batch field, preserving ``None`` and values.

    ``Rl6GpuBatch.to`` (the frozen model layout owner) keeps PyTorch's blocking
    default, so a live step issues one host-blocking copy per field.  The live
    runner needs the same tensors on the device but wants to queue every copy
    asynchronously and synchronise once; this helper is that runner-local mover.
    """
    moved = {
        name: _move_tensor(value, target, non_blocking=non_blocking)
        for name, value in batch.__dict__.items()
    }
    return replace(batch, **moved)


def _training_batch_on_device(batch: Rl6TrainingBatch,
                              device: torch.device) -> bool:
    """True when every dense field and target already lives on ``device``."""
    for field_ in fields(batch.batch):
        value = getattr(batch.batch, field_.name)
        if value is not None and value.device != device:
            return False
    for field_ in fields(batch.targets):
        value = getattr(batch.targets, field_.name)
        if value is not None and value.device != device:
            return False
    return True


class _HostToDevicePrefetch:
    """Queue one decoded step's host-to-device copies on a side CUDA stream.

    R15 W8 measured ``h2d_ms`` 34.2-42.0 ms per rank (median over 47 updates)
    after the previous update had already synchronised.  The lookahead thread
    owns the next step's pinned CPU batches before adoption, so it can queue the
    copies there while the current update still runs.  The consumer stream waits
    on the returned event before the forward; the tensors, targets, plan, row
    order and optimizer step are unchanged.

    Every failure is fail-closed: the caller keeps the CPU batches and the
    normal ``step_ppo`` copy path runs, so a stream/OOM problem can cost speed
    but cannot train on a partially moved batch.
    """

    def __init__(self, device: torch.device, *, enabled: bool | None = None,
                 move: Callable[[Rl6TrainingBatch, torch.device],
                                Rl6TrainingBatch] | None = None,
                 stream_factory: Callable[[], Any] | None = None,
                 event_factory: Callable[[], Any] | None = None,
                 stream_context: Callable[[Any], Any] | None = None,
                 current_stream: Callable[[torch.device], Any] | None = None,
                 device_context: Callable[[], Any] | None = None
                 ) -> None:
        self.device = torch.device(device)
        self.enabled = (
            self.device.type == "cuda" and torch.cuda.is_available()
            if enabled is None else bool(enabled))
        self._move = move or (lambda batch, target: batch.to(target))
        self._stream_factory = stream_factory or (
            lambda: torch.cuda.Stream(device=self.device))
        self._event_factory = event_factory or torch.cuda.Event
        self._stream_context = stream_context or torch.cuda.stream
        self._current_stream = current_stream or torch.cuda.current_stream
        # The producer thread starts with CUDA's process-wide default device,
        # which need not be this rank's local device.  Every CUDA call is made
        # under an explicit device guard so rank 1 can never allocate or copy
        # against card 0.
        self._device_context = device_context or (
            lambda: torch.cuda.device(self.device))
        self._stream: Any | None = None
        self.last_error: str | None = None
        self.last_issue_ms = 0.0
        self.last_rows = 0

    def begin(self) -> Any | None:
        """Reset per-step evidence and return the side stream, or ``None``."""
        self.last_error = None
        self.last_issue_ms = 0.0
        self.last_rows = 0
        if not self.enabled:
            return None
        try:
            if self._stream is None:
                with self._device_context():
                    self._stream = self._stream_factory()
            return self._stream
        except BaseException as error:  # noqa: BLE001 - fail closed to CPU
            self.last_error = repr(error)
            self.enabled = False
            self._stream = None
            return None

    def move_one(self, batch: Rl6TrainingBatch, stream: Any) -> Rl6TrainingBatch | None:
        """Queue one microbatch on ``stream``; ``None`` means use the CPU copy."""
        if stream is None or not self.enabled:
            return None
        started = time.perf_counter()
        try:
            with self._device_context(), self._stream_context(stream):
                moved = self._move(batch, self.device)
        except BaseException as error:  # noqa: BLE001 - fail closed to CPU
            self.last_error = repr(error)
            self.enabled = False
            return None
        self.last_issue_ms += (time.perf_counter() - started) * 1000.0
        self.last_rows += batch.rows
        return moved

    def finish(self, stream: Any) -> Any | None:
        """Record the event the consumer stream must wait on."""
        if stream is None:
            return None
        try:
            with self._device_context():
                event = self._event_factory()
                event.record(stream)
            return event
        except BaseException as error:  # noqa: BLE001 - fail closed to CPU
            self.last_error = repr(error)
            self.enabled = False
            return None

    def wait(self, event: Any, batches: Sequence[Rl6TrainingBatch] = ()) -> None:
        """Order the consumer and record its use for the CUDA allocator."""
        stream = self._current_stream(self.device)
        stream.wait_event(event)
        # The side stream owns these allocations. Timing synchronization is
        # configurable, so the consumer's reference can disappear before its
        # GPU work completes. Register borrowed storage on the consumer stream.
        for batch in batches:
            for group in (batch.batch, batch.targets):
                for field_ in fields(group):
                    tensor = getattr(group, field_.name)
                    if tensor is not None and tensor.device.type == "cuda":
                        tensor.record_stream(stream)

    def drain(self, stream: Any) -> bool:
        """Synchronize ``stream`` after a partial failure; False if sync fails."""
        if stream is None:
            return True
        try:
            stream.synchronize()
            return True
        except BaseException as error:  # noqa: BLE001 - caller quarantines slots
            self.last_error = (
                f"{self.last_error or 'partial_h2d_failed'};drain:{error!r}")
            self.enabled = False
            return False

    def close(self) -> None:
        """Quiesce copies after the producer has stopped."""
        if self._stream is not None:
            self._stream.synchronize()
            self._stream = None


@dataclass
class Rl6LiveStepPlan:
    """Deterministic microbatch plan for one live optimizer step.

    ``groups_at(round)`` is the exact list of row-index groups the synchronous
    loop would decode for that round.  The lookahead worker computes this plan
    from the *prepared* dataset and decodes round 0 before the main thread
    adopts the snapshot, so the GPU update of step ``n`` overlaps the CPU
    decode of step ``n+1``.  The plan is pure data: it never mutates the source,
    consumes a page or advances a counter.
    """

    step: int
    epoch: int
    rounds: int
    groups_at: Callable[[int], list[Sequence[int]]]
    batch_rows_slice: list[Any] | None
    has_problem_rows: bool
    loss_problem_weight: float
    use_balanced: bool
    local_len: int
    dropped_tail_rows: int


@dataclass
class Rl6PrefetchJob:
    """One submitted batch and its one-slot result channel (ordered results)."""

    indices: tuple[int, ...]
    _slot: queue.Queue[tuple[bool, Any]] = field(
        default_factory=lambda: queue.Queue(maxsize=1))

    def result(self, timeout: float | None = None) -> Rl6TrainingBatch:
        try:
            ok, payload = self._slot.get(timeout=timeout)
        except queue.Empty as error:  # pragma: no cover - only on a hung decode
            raise Rl6RunnerError("rl6_prefetch_timeout", str(len(self.indices))) from error
        if not ok:
            raise payload
        return cast(Rl6TrainingBatch, payload)


class Rl6BatchPrefetcher:
    """Bounded background decode/pack so ``decode_ms`` overlaps GPU compute.

    ``maxsize`` jobs may be in flight (the work queue is the bound); workers call
    ``dataset.batch(..., pin_memory=...)`` and put each result in the job's own
    one-slot channel, so the consumer still receives batches in submission order
    and a decode failure surfaces at ``job.result()`` instead of hanging.
    """

    def __init__(self, dataset: Rl6ShardDataset, *, workers: int = 2,
                 maxsize: int = 4, pin_memory: bool = False,
                 problem_replay_weight: float = 1.0,
                 pinned_pool: _LearnerPinnedPool | None = None,
                 name: str = "rl6-prefetch") -> None:
        if not isinstance(dataset, Rl6ShardDataset):
            raise TypeError("Rl6BatchPrefetcher requires an Rl6ShardDataset")
        if type(workers) is not int or not 1 <= workers <= 16:
            raise Rl6RunnerError("rl6_invalid_prefetch_workers", repr(workers))
        if type(maxsize) is not int or maxsize <= 0:
            raise Rl6RunnerError("rl6_invalid_prefetch_queue", repr(maxsize))
        self.dataset = dataset
        self.workers = workers
        self.pin_memory = bool(pin_memory)
        self.pinned_pool = pinned_pool
        self.problem_replay_weight = float(problem_replay_weight)
        if not math.isfinite(self.problem_replay_weight) \
                or self.problem_replay_weight <= 0:
            raise Rl6RunnerError("rl6_invalid_problem_replay_weight")
        self.maxsize = maxsize
        self._work: queue.Queue[Rl6PrefetchJob | None] = queue.Queue(maxsize=maxsize)
        self._threads = [threading.Thread(target=self._worker, daemon=True,
                                          name=f"{name}-{index}")
                         for index in range(workers)]
        self._closed = False
        self._jobs = 0
        for thread in self._threads:
            thread.start()

    @property
    def submitted(self) -> int:
        return self._jobs

    def submit(self, indices: Sequence[int]) -> Rl6PrefetchJob:
        if self._closed:
            raise Rl6RunnerError("rl6_prefetcher_closed")
        job = Rl6PrefetchJob(tuple(int(index) for index in indices))
        self._jobs += 1
        self._work.put(job)
        return job

    def map(self, groups: Sequence[Sequence[int]],
            *, timeout: float | None = None
            ) -> list[Rl6TrainingBatch]:
        """Submit every group, then collect in submission order."""
        return self.collect(self.submit_many(groups), timeout=timeout)

    def submit_many(self, groups: Sequence[Sequence[int]]
                    ) -> list[Rl6PrefetchJob]:
        return [self.submit(group) for group in groups]

    @staticmethod
    def collect(jobs: Sequence[Rl6PrefetchJob], *,
                timeout: float | None = None) -> list[Rl6TrainingBatch]:
        return [job.result(timeout=timeout) for job in jobs]

    def _worker(self) -> None:
        while True:
            job = self._work.get()
            if job is None:
                return
            try:
                prepared = self.dataset.batch(
                    list(job.indices), pin_memory=self.pin_memory,
                    problem_replay_weight=self.problem_replay_weight,
                    pinned_pool=self.pinned_pool)
            except BaseException as error:  # noqa: BLE001 - re-raised on the consumer
                job._slot.put((False, error))
                continue
            job._slot.put((True, prepared))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        deadline = time.monotonic() + 5.0
        for _ in self._threads:
            while True:
                try:
                    self._work.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if time.monotonic() >= deadline:
                        break
        for thread in self._threads:
            thread.join(timeout=5.0)

    def __enter__(self) -> Rl6BatchPrefetcher:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _live_microbatch_groups(local: Sequence[int], offset: int, *,
                            accumulation: int, microbatch: int) -> list[list[int]]:
    """Deterministic microbatch index groups for one live optimizer step.

    Every rank owns a disjoint strided slice (``local``); the modulo wrapper only
    repeats this rank's own rows when the slice is shorter than one step, which
    keeps every rank's collective count identical without borrowing a peer's
    rows.
    """
    return [
        [local[((offset * accumulation + micro) * microbatch + item) % len(local)]
         for item in range(microbatch)]
        for micro in range(accumulation)
    ]


def _rl6_bucket_hook(state: frozenset[int], bucket):
    """DDP reducer hook: FP32 wire precision only for the score-head bucket.

    Module level on purpose: ``DistributedDataParallel.register_comm_hook``
    inspects the signature and rejects any non-empty return annotation other
    than ``torch.futures.Future[torch.Tensor]`` (a ``-> Any`` annotation made
    the whole BF16 registration fail closed to FP32 in RL6 round 7).  The
    annotation-free two-argument form is the exact shape PyTorch accepts; the
    CPU/gloo regression test registers this function on a real 2-rank group.

    A bucket that contains any score-head parameter is all-reduced in its
    native FP32; every other bucket keeps DDP's BF16 compression.  No host
    sync and no graph break is added.
    """
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    if any(id(parameter) in state for parameter in bucket.parameters()):
        return default_hooks.allreduce_hook(None, bucket)
    return default_hooks.bf16_compress_hook(None, bucket)


def _fresh_microbatch_groups(local: Sequence[int], offset: int, *,
                             accumulation: int, common_microbatches: int) -> list[Sequence[int]]:
    """Consume each rank's rows once while matching the other ranks' chunk counts."""
    start = offset * accumulation
    end = min(start + accumulation, common_microbatches)
    return [local[i * len(local) // common_microbatches:
                  (i + 1) * len(local) // common_microbatches] for i in range(start, end)]


@dataclass(frozen=True)
class _LiveGrouping:
    """Pure one-step microbatch partition shared by the trainer and producer."""

    rounds: int
    groups_at: Callable[[int], list[Sequence[int]]]
    batch_rows_slice: list[Any] | None
    has_problem_rows: bool
    loss_problem_weight: float
    use_balanced: bool
    local_len: int
    dropped_tail_rows: int


def _live_problem_context(dataset: Rl6ShardDataset, new_indices: Sequence[int], *,
                          problem_replay_weight: float, fresh_only: bool
                          ) -> tuple[list[Any] | None, bool, float]:
    """B2 replay weight and row view for one freshly ingested chunk."""
    problem_rows = (
        not math.isclose(problem_replay_weight, 1.0)
        and dataset.any_problem_rows(new_indices)
    )
    has_problem_rows = problem_rows and not fresh_only
    loss_problem_weight = (problem_replay_weight
                           if problem_rows and fresh_only else 1.0)
    batch_rows_slice = ([dataset.rows[idx] for idx in new_indices]
                        if has_problem_rows else None)
    return batch_rows_slice, has_problem_rows, loss_problem_weight


def _live_step_grouping(
        dataset: Rl6ShardDataset, new_indices: Sequence[int], *,
        rank: int, world_size: int, microbatch: int, accumulation: int,
        seed: int, step: int, epoch: int, fresh_only: bool, no_wrap: bool,
        problem_replay_weight: float, compiled: bool, short_scenes: bool,
        action_bucket_8: bool = False,
        batch_rows_slice: Sequence[Any] | None = None,
        loss_problem_weight: float | None = None,
        has_problem_rows: bool | None = None) -> _LiveGrouping:
    """The single owner of live shuffle/bucket/rank-slice/round logic.

    The in-process planner and the spawned CPU producer call this exact
    function with identical inputs, so microbatch membership cannot drift
    between the two decode paths.
    """
    if batch_rows_slice is None and loss_problem_weight is None \
            and has_problem_rows is None:
        computed_rows, computed_has, computed_weight = _live_problem_context(
            dataset, new_indices, problem_replay_weight=problem_replay_weight,
            fresh_only=fresh_only)
        batch_rows_slice = computed_rows
        loss_problem_weight = computed_weight
        has_problem_rows = computed_has
    weights = (1.0 if loss_problem_weight is None
               else float(loss_problem_weight))
    has_problem = bool(has_problem_rows)
    rows_per_step = microbatch * accumulation
    if not new_indices:
        return _LiveGrouping(
            rounds=0, groups_at=lambda _round: [],
            batch_rows_slice=list(batch_rows_slice) if batch_rows_slice else None,
            has_problem_rows=has_problem, loss_problem_weight=weights,
            use_balanced=False, local_len=0, dropped_tail_rows=0)
    if batch_rows_slice is not None:
        replay = Rl6ReplayBuffer(
            list(batch_rows_slice),
            problem_replay_weight=problem_replay_weight,
            seed=seed + step + epoch)
        shuffled = [new_indices[index]
                    for index in replay.sample(len(new_indices))]
    else:
        generator = torch.Generator().manual_seed(seed + step + epoch)
        shuffled = [new_indices[index] for index in torch.randperm(
            len(new_indices), generator=generator).tolist()]
    # When tight buckets are enabled, stably group rows by
    # (scene_bucket, action_bucket) before striding across ranks so short
    # frames pack into 48/64/96 buckets instead of getting padded to 128 by a
    # single long row.  The accumulated step gradient is mathematically
    # identical.
    if dataset.bucket_spec.scene[0] < 128 and len(shuffled) > microbatch:
        shuffled = dataset.sort_indices_by_bucket(shuffled)
    local = shuffled[rank::world_size] or shuffled
    use_balanced = (
        (fresh_only or no_wrap)
        and len(new_indices) >= world_size
        and (world_size == 1 or microbatch >= 2)
    )
    static_full_rounds = (
        len(new_indices) // (world_size * rows_per_step)
        if (use_balanced and compiled) else 0
    )
    dropped_tail_rows = 0
    if static_full_rounds >= 1:
        # Under torch.compile(dynamic=False), keep every microbatch at the exact
        # static batch size ``microbatch`` so Dynamo never recompiles on varying
        # 982/1009/977 chunk sizes.
        local_static = local[:static_full_rounds * rows_per_step]
        dropped_tail_rows = len(local) - len(local_static)
        if short_scenes and dataset.bucket_spec.scene[0] == 31:
            local_static = dataset.group_short_scenes(
                local_static, rows_per_step,
                action_bucket_8=action_bucket_8)
        rounds = static_full_rounds
        groups_at = functools.partial(
            _live_microbatch_groups, local_static,
            accumulation=accumulation, microbatch=microbatch)
    elif use_balanced:
        common_microbatches = math.ceil(
            len(new_indices) / (world_size * microbatch))
        rounds = math.ceil(common_microbatches / accumulation)
        groups_at = functools.partial(
            _fresh_microbatch_groups, local, accumulation=accumulation,
            common_microbatches=common_microbatches)
    else:
        rounds = math.ceil(len(new_indices) / (world_size * rows_per_step))
        groups_at = functools.partial(_live_microbatch_groups, local,
                                      accumulation=accumulation,
                                      microbatch=microbatch)
    return _LiveGrouping(
        rounds=rounds, groups_at=groups_at,
        batch_rows_slice=list(batch_rows_slice) if batch_rows_slice else None,
        has_problem_rows=has_problem, loss_problem_weight=weights,
        use_balanced=use_balanced, local_len=len(local),
        dropped_tail_rows=dropped_tail_rows)


class _PinnedSlot:
    """One bounded pinned-host staging slot for a fixed tensor signature."""

    __slots__ = ("slot_id", "signature", "batch_tensors", "target_tensors",
                 "nbytes", "in_use", "event", "quarantined")

    def __init__(self, slot_id: int, signature: tuple[Any, ...],
                 batch_tensors: dict[str, Tensor], target_tensors: dict[str, Tensor],
                 nbytes: int) -> None:
        self.slot_id = slot_id
        self.signature = signature
        self.batch_tensors = batch_tensors
        self.target_tensors = target_tensors
        self.nbytes = int(nbytes)
        self.in_use = False
        self.event: Any | None = None
        self.quarantined = False


class _LearnerPinnedPool:
    """Bounded, reusable pinned-host staging for dense training microbatches.

    ``pin_memory()`` on ~25 tensors per microbatch (16 microbatches = ~400
    ``cudaHostAlloc``/``cudaFreeHost`` pairs per step) was a measurable part of
    the learner's concurrent-lookahead penalty.  A slot is keyed by the exact
    ``(group, name, dtype, shape)`` signature, allocated once, and refilled with
    ``copy_``; a slot is only reusable after the consumer's H2D copy has
    completed (the caller releases it after its stream/device sync).

    The pool is deliberately fail-open: a full/closed pool or any allocation
    failure returns ``None`` from :meth:`fill` and the caller falls back to the
    legacy per-tensor ``pin_memory()`` path.  It never aliases live slots.
    """

    def __init__(self, *, max_slots: int = _LEARNER_PINNED_POOL_SLOTS,
                 max_bytes: int = _LEARNER_PINNED_POOL_BYTES,
                 enabled: bool = True,
                 pin_fn: Callable[[Tensor], Tensor] | None = None) -> None:
        self.max_slots = int(max_slots)
        self.max_bytes = int(max_bytes)
        self.enabled = bool(enabled)
        self._pin_fn = pin_fn or (lambda tensor: tensor.pin_memory())
        self._lock = threading.Lock()
        self._free: list[_PinnedSlot] = []
        self._pending: list[_PinnedSlot] = []
        self._slots: list[_PinnedSlot] = []
        self._bytes = 0
        self._closed = False
        self._next_id = 0
        self.fills = 0
        self.fallbacks = 0
        self.last_fill_ms = 0.0
        self.total_fill_ms = 0.0
        self.release_event_errors = 0
        self.quarantined_slots = 0

    # -- introspection ---------------------------------------------------
    @property
    def bytes(self) -> int:
        return self._bytes

    @property
    def slots(self) -> int:
        return len(self._slots)

    def available(self) -> int:
        with self._lock:
            return sum(1 for slot in self._free if not slot.in_use)

    # -- staging ---------------------------------------------------------
    @staticmethod
    def _signature(prepared: Rl6TrainingBatch) -> tuple[Any, ...]:
        parts: list[Any] = []
        for group_name, group in (("batch", prepared.batch),
                                  ("targets", prepared.targets)):
            for field_ in fields(group):
                value = getattr(group, field_.name)
                if value is not None:
                    parts.append((group_name, field_.name, value.dtype,
                                  tuple(value.shape)))
        return tuple(parts)

    @staticmethod
    def _nbytes(prepared: Rl6TrainingBatch) -> int:
        total = 0
        for group in (prepared.batch, prepared.targets):
            for field_ in fields(group):
                value = getattr(group, field_.name)
                if value is not None:
                    total += value.numel() * value.element_size()
        return total

    def fill(self, prepared: Rl6TrainingBatch) -> Rl6TrainingBatch | None:
        """Copy ``prepared`` into a free pinned slot; ``None`` means fall back."""
        if not self.enabled or self._closed:
            return None
        self.purge_completed()
        signature = self._signature(prepared)
        nbytes = self._nbytes(prepared)
        started = time.perf_counter()
        slot = self._acquire_signature(signature, nbytes, prepared)
        if slot is None:
            self.fallbacks += 1
            return None
        try:
            with torch.no_grad():
                for name, destination in slot.batch_tensors.items():
                    source = getattr(prepared.batch, name)
                    if source.shape != destination.shape \
                            or source.dtype != destination.dtype:
                        raise Rl6RunnerError("rl6_pinned_pool_signature_mismatch",
                                             name)
                    destination.copy_(source.detach())
                for name, destination in slot.target_tensors.items():
                    source = getattr(prepared.targets, name)
                    if source.shape != destination.shape \
                            or source.dtype != destination.dtype:
                        raise Rl6RunnerError("rl6_pinned_pool_signature_mismatch",
                                             name)
                    destination.copy_(source.detach())
        except BaseException:
            with contextlib.suppress(BaseException):
                self.release(slot)
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.fills += 1
        self.last_fill_ms = elapsed_ms
        self.total_fill_ms += elapsed_ms
        return replace(
            prepared,
            batch=replace(prepared.batch, **slot.batch_tensors),
            targets=replace(prepared.targets, **slot.target_tensors),
            pin_memory=True,
            pin_ms=float(prepared.pin_ms) + elapsed_ms,
            pool_slot=slot)

    def _acquire_signature(self, signature: tuple[Any, ...], nbytes: int,
                           prepared: Rl6TrainingBatch) -> _PinnedSlot | None:
        with self._lock:
            for index, slot in enumerate(self._free):
                if not slot.in_use and slot.signature == signature:
                    self._free.pop(index)
                    slot.in_use = True
                    slot.event = None
                    return slot
            if self._closed or len(self._slots) >= self.max_slots \
                    or self._bytes + nbytes > self.max_bytes:
                return None
            try:
                batch_tensors = {
                    name: self._pin_fn(torch.empty(tuple(value.shape),
                                                   dtype=value.dtype))
                    for name, value in prepared.batch.__dict__.items()
                    if value is not None
                }
                target_tensors = {
                    name: self._pin_fn(torch.empty(tuple(value.shape),
                                                   dtype=value.dtype))
                    for name, value in (
                        (field_.name, getattr(prepared.targets, field_.name))
                        for field_ in fields(prepared.targets))
                    if value is not None
                }
            except BaseException:
                return None
            slot = _PinnedSlot(self._next_id, signature, batch_tensors,
                               target_tensors, nbytes)
            self._next_id += 1
            self._bytes += nbytes
            self._slots.append(slot)
            slot.in_use = True
            return slot

    def quarantine(self, slot_or_batch: Any) -> None:
        """Permanently withhold a slot whose CUDA read horizon is unknown."""
        slot = (slot_or_batch if isinstance(slot_or_batch, _PinnedSlot)
                else getattr(slot_or_batch, "pool_slot", None))
        if not isinstance(slot, _PinnedSlot):
            return
        with self._lock:
            slot.in_use = False
            slot.event = None
            if not slot.quarantined:
                slot.quarantined = True
                self.quarantined_slots += 1
            if slot in self._free:
                self._free.remove(slot)
            if slot in self._pending:
                self._pending.remove(slot)

    def release(self, slot_or_batch: Any, *,
                device: torch.device | None = None) -> None:
        """Return a slot to the pool once its H2D copy is known to be done.

        When ``device`` is CUDA, an event is recorded on the current stream and
        a slot whose copy has not completed is held as pending rather than
        reused.  If event recording fails, a stream synchronize is attempted;
        if that also fails, the slot is quarantined and never recycled.
        """
        slot = (slot_or_batch if isinstance(slot_or_batch, _PinnedSlot)
                else getattr(slot_or_batch, "pool_slot", None))
        if not isinstance(slot, _PinnedSlot) or not slot.in_use or slot.quarantined:
            return
        if device is not None and device.type == "cuda" \
                and torch.cuda.is_available():
            slot.event = None
            try:
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(device))
                slot.event = event
            except BaseException:  # noqa: BLE001 - fall back to sync or quarantine
                self.release_event_errors += 1
                try:
                    torch.cuda.current_stream(device).synchronize()
                except BaseException:  # noqa: BLE001 - unknown read horizon
                    self.quarantine(slot)
                    return
                slot.event = None
        with self._lock:
            if slot.quarantined:
                return
            slot.in_use = False
            if slot.event is not None and not slot.event.query():
                # Keep it out of the free list until the copy has landed.
                if slot not in self._pending:
                    self._pending.append(slot)
                return
            if slot not in self._free:
                self._free.append(slot)

    def purge_completed(self) -> int:
        """Move completed pending slots back to the free list; return the count."""
        released = 0
        with self._lock:
            remaining: list[_PinnedSlot] = []
            for slot in self._pending:
                if slot.event is None or slot.event.query():
                    slot.event = None
                    if slot not in self._free:
                        self._free.append(slot)
                    released += 1
                else:
                    remaining.append(slot)
            self._pending = remaining
        return released

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._free.clear()
            self._pending.clear()
            self._slots.clear()
            self._bytes = 0
        self.enabled = False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(self.enabled),
                "slots": len(self._slots),
                "live_slots": sum(1 for slot in self._slots if slot.in_use),
                "bytes": int(self._bytes),
                "max_slots": int(self.max_slots),
                "max_bytes": int(self.max_bytes),
                "fills": int(self.fills),
                "fallbacks": int(self.fallbacks),
                "last_fill_ms": float(self.last_fill_ms),
                "total_fill_ms": float(self.total_fill_ms),
            }


def _pin_training_batch(prepared: Rl6TrainingBatch, *,
                        pool: _LearnerPinnedPool | None = None
                        ) -> Rl6TrainingBatch:
    """Pin every CPU tensor of a training microbatch (CUDA builds only).

    With a ``pool`` the ~25 tensors are copied into a bounded reusable slot; a
    full pool or an allocation failure falls back to the exact legacy
    per-tensor ``pin_memory()`` path, so this can cost speed but never
    correctness.
    """
    if not torch.cuda.is_available():
        return prepared
    if pool is not None:
        pooled = pool.fill(prepared)
        if pooled is not None:
            return pooled

    started = time.perf_counter()

    def pin(value: Tensor | None) -> Tensor | None:
        if value is None or value.device.type != "cpu":
            return value
        return value.pin_memory()

    targets = replace(
        prepared.targets,
        actions=pin(prepared.targets.actions),
        old_logp=pin(prepared.targets.old_logp),
        advantages=pin(prepared.targets.advantages),
        outcome_classes=pin(prepared.targets.outcome_classes),
        hp_targets=pin(prepared.targets.hp_targets),
        policy_mask=pin(prepared.targets.policy_mask),
        terminal_mask=pin(prepared.targets.terminal_mask),
        td_mask=pin(prepared.targets.td_mask),
        hp_mask=pin(prepared.targets.hp_mask),
        noncombat=pin(prepared.targets.noncombat),
        outcome_soft=pin(prepared.targets.outcome_soft),
        sample_weights=pin(prepared.targets.sample_weights),
    )
    fields = {name: pin(value) for name, value in prepared.batch.__dict__.items()}
    return replace(prepared, batch=replace(prepared.batch, **fields), targets=targets,
                   pin_memory=True,
                   pin_ms=float(prepared.pin_ms)
                   + (time.perf_counter() - started) * 1000.0)


class _GcPauseProbe:
    """Measure the wall time this thread spends inside ``gc`` collections.

    ``gc.callbacks`` is process-global, so the probe is only installed around the
    learner's update window and removed immediately afterwards.  A collection
    triggered by another thread during that window is charged too; that is the
    same pause the update actually paid, so it is the honest number.
    """

    __slots__ = ("pause_ms", "_started")

    def __init__(self) -> None:
        self.pause_ms = 0.0
        self._started: float | None = None

    def _callback(self, phase: str, _info: dict[str, Any]) -> None:
        if phase == "start":
            self._started = time.perf_counter()
        elif phase == "stop" and self._started is not None:
            self.pause_ms += (time.perf_counter() - self._started) * 1000.0
            self._started = None

    def __enter__(self) -> _GcPauseProbe:
        gc.callbacks.append(self._callback)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        with contextlib.suppress(ValueError):
            gc.callbacks.remove(self._callback)


@dataclass
class Rl6DistillBatch:
    """One packed microbatch plus the fixed teacher distribution and true labels."""

    batch: Rl6GpuBatch
    teacher_probs: Tensor
    outcome_targets: Tensor
    hp_targets: Tensor
    outcome_mask: Tensor | None = None
    hp_mask: Tensor | None = None
    decode_ms: float = 0.0
    rows: int = 0

    def to(self, device: torch.device | str) -> Rl6DistillBatch:
        target = torch.device(device)

        def move(value: Tensor | None) -> Tensor | None:
            return None if value is None else value.to(target)

        return replace(
            self,
            batch=self.batch.to(target),
            teacher_probs=self.teacher_probs.to(target),
            outcome_targets=self.outcome_targets.to(target),
            hp_targets=self.hp_targets.to(target),
            outcome_mask=move(self.outcome_mask),
            hp_mask=move(self.hp_mask),
        )


@dataclass(frozen=True)
class Rl6TeacherSample:
    """One row's fixed teacher distribution, bound to that row's exact catalog.

    ``catalog_len`` is the row's own wire action count (not the padded bucket
    width); ``catalog_digest`` is optional and, when present, must match the
    SHA-256 of the row's action table.  Supply probabilities or a teacher action
    on that catalog, never a catalog position inferred by the learner.
    """

    catalog_len: int
    probabilities: tuple[float, ...] | None = None
    action: int | None = None
    catalog_digest: str | None = None

    def __post_init__(self) -> None:
        if type(self.catalog_len) is not int or self.catalog_len < 0:
            raise Rl6RunnerError("rl6_invalid_teacher_catalog_len")
        if (self.probabilities is None) == (self.action is None):
            raise Rl6RunnerError(
                "rl6_teacher_requires_exactly_one_of_probabilities_or_action")
        if self.probabilities is not None:
            if len(self.probabilities) != self.catalog_len:
                raise Rl6RunnerError(
                    "rl6_teacher_catalog_mismatch",
                    f"{len(self.probabilities)} probabilities for "
                    f"{self.catalog_len} actions")
            if any(not math.isfinite(float(value)) or float(value) < 0
                   for value in self.probabilities):
                raise Rl6RunnerError("rl6_invalid_teacher_probabilities")
            if not math.isclose(sum(float(value) for value in self.probabilities),
                                1.0, abs_tol=1e-5):
                raise Rl6RunnerError("rl6_teacher_probabilities_must_sum_to_one")
        else:
            if type(self.action) is not int or not 0 <= self.action < self.catalog_len:
                raise Rl6RunnerError("rl6_teacher_action_outside_catalog")
        if self.catalog_digest is not None and not _HEX_DIGEST.fullmatch(
                self.catalog_digest):
            raise Rl6RunnerError("rl6_invalid_teacher_catalog_digest")


def _sidecar_for(page_path: Path) -> Path:
    """The rollout sidecar of one page: ``<page>.rollout.bin`` (fast binary) or
    ``<page>.rollout.json`` (canonical JSON) or legacy shorter JSON names.
    The first existing candidate wins."""
    candidates = (
        page_path.with_name(page_path.name + ".rollout.bin"),
        page_path.with_suffix(".rollout.bin"),
        page_path.with_name(page_path.name + ".rollout.json"),
        page_path.with_suffix(".rollout.json"),
        page_path.with_name(page_path.name + ".json"),
        page_path.with_suffix(".json"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[2]


class _SidecarRowStore:
    """Column-oriented access to one sidecar's rollout rows.

    Keep binary numeric columns in NumPy through concatenation. Only keys
    used for Python grouping, sorting and optional metadata need Python values.
    JSON sidecars are wrapped in the same read-only interface.
    """

    __slots__ = (
        "sidecar", "binary", "count", "trajectory_ids", "steps", "actions",
        "old_logp", "rewards", "values", "terminal", "combat",
        "outcome_class", "hp_target", "natural_problem", "problem", "weight",
        "policy_version", "ascension", "bootstrap_value", "has_snapshot",
        "has_outcome", "outcome_probs", "boundary_probs", "boundary_slots",
    )

    def __init__(self, sidecar: Rl6RolloutSidecar) -> None:
        self.sidecar = sidecar
        self.binary = sidecar.columns is not None
        if self.binary:
            columns = sidecar.columns
            assert columns is not None
            self.count = sidecar.row_count
            trajectory_index = columns["traj_idx"].tolist()
            trajectories = sidecar.trajectories or []
            self.trajectory_ids = [trajectories[int(value)]
                                   for value in trajectory_index]
            self.steps = columns["step"].tolist()
            self.actions = columns["action"]
            self.old_logp = columns["old_logp"]
            self.rewards = columns["reward"]
            self.values = columns["value"]
            flags = columns["flags"]
            self.terminal = ((flags & _FLAG_TERMINAL) != 0)
            self.combat = ((flags & _FLAG_COMBAT) != 0)
            self.problem = ((flags & _FLAG_PROBLEM) != 0)
            self.has_outcome = ((flags & _FLAG_HAS_OUTCOME_PROBS) != 0)
            natural_index = columns["natural_problem_idx"].tolist()
            has_natural = ((flags & _FLAG_HAS_NATURAL_PROBLEM) != 0).tolist()
            natural_problems = sidecar.natural_problems or []
            self.natural_problem = [
                (natural_problems[int(natural_index[index])]
                 if (has_natural[index]
                     and 0 <= int(natural_index[index]) < len(natural_problems))
                 else None)
                for index in range(self.count)]
            self.outcome_class = columns["outcome_class"]
            self.hp_target = columns["hp_target"]
            self.weight = columns["weight"]
            self.policy_version = columns["policy_version"]
            self.ascension = columns["ascension"]
            has_bootstrap = ((flags & _FLAG_HAS_BOOTSTRAP_VALUE) != 0).tolist()
            bootstrap_values = columns["bootstrap_value"].tolist()
            self.bootstrap_value = [
                (bootstrap_values[index] if has_bootstrap[index] else None)
                for index in range(self.count)]
            self.has_snapshot = (flags & _FLAG_HAS_SNAPSHOT_PAIR) != 0
            self.outcome_probs = columns["outcome_probs"]
            self.boundary_probs = columns["boundary_probs"]
            self.boundary_slots = (sidecar.boundary_slots.tolist()
                                   if sidecar.boundary_slots is not None else [])
            return
        rows = sidecar.rows
        self.count = len(rows)
        self.trajectory_ids = [row.trajectory_id for row in rows]
        self.steps = [row.step for row in rows]
        self.actions = [row.action for row in rows]
        self.old_logp = [row.old_logp for row in rows]
        self.rewards = [row.reward for row in rows]
        self.values = [row.value for row in rows]
        self.terminal = [row.terminal for row in rows]
        self.combat = [row.combat for row in rows]
        self.outcome_class = [row.outcome_class for row in rows]
        self.hp_target = [row.hp_target for row in rows]
        self.natural_problem = [row.natural_problem for row in rows]
        self.problem = [row.problem for row in rows]
        self.weight = [row.weight for row in rows]
        self.policy_version = [row.policy_version for row in rows]
        self.ascension = [row.ascension for row in rows]
        self.bootstrap_value = [row.bootstrap_value for row in rows]
        self.has_snapshot = [row.bootstrap_snapshot_pair is not None for row in rows]
        self.has_outcome = [row.outcome_probs is not None for row in rows]
        self.outcome_probs = [row.outcome_probs for row in rows]
        self.boundary_probs = [row.boundary_probs for row in rows]
        self.boundary_slots = None

    def outcome_at(self, index: int) -> Any:
        return self.outcome_probs[index] if self.has_outcome[index] else None

    def boundary_at(self, index: int) -> Any:
        if self.binary:
            slot = self.boundary_slots[index]
            return self.boundary_probs[slot] if slot >= 0 else None
        return self.boundary_probs[index]


class _Rl6DatasetRowView(Sequence[Rl6DatasetRow]):
    """Read-only ``Sequence[Rl6DatasetRow]`` over the dataset's parallel arrays.

    Materialising one ``Rl6DatasetRow`` (including its 53-float ``outcome_soft``
    tuple) happens only when a caller indexes or iterates ``dataset.rows``.  The
    hot ``batch()``/``row_bucket()``/``catalog()`` paths read the arrays
    directly, so constructing a 65k-row dataset never builds 65k dataclasses.
    """

    __slots__ = ("_dataset",)

    def __init__(self, dataset: Rl6ShardDataset) -> None:
        self._dataset = dataset

    def __len__(self) -> int:
        return int(self._dataset._arr_actions.shape[0])

    def __getitem__(self, index: int | slice
                    ) -> Rl6DatasetRow | list[Rl6DatasetRow]:
        if isinstance(index, slice):
            return [self[position]
                    for position in range(*index.indices(len(self)))]
        try:
            pos = operator.index(index)
        except TypeError as error:
            raise TypeError("dataset row index must be an int or slice") from error
        if pos < 0:
            pos += len(self)
        if not 0 <= pos < len(self):
            raise IndexError(f"dataset row {pos} outside 0..{len(self) - 1}")
        index = pos
        dataset = self._dataset
        return Rl6DatasetRow(
            page_index=int(dataset._arr_page_index[index]),
            page_row=int(dataset._arr_page_row[index]),
            trajectory_id=dataset._row_trajectories[index],
            step=int(dataset._arr_steps[index]),
            action=int(dataset._arr_actions[index]),
            old_logp=float(dataset._arr_old_logp[index]),
            advantage=float(dataset._arr_advantages[index]),
            outcome_advantage=float(dataset._arr_outcome_adv[index]),
            outcome_class=int(dataset._arr_outcome_classes[index]),
            hp_target=float(dataset._arr_hp_targets[index]),
            hp_valid=bool(dataset._arr_hp_valid[index]),
            terminal=bool(dataset._arr_terminal[index]),
            combat=bool(dataset._arr_combat[index]),
            outcome_soft=tuple(float(value)
                               for value in dataset._arr_outcome_soft[index]),
            natural_problem=dataset._row_natural_problems[index],
            problem=bool(dataset._arr_problem[index]),
            weight=float(dataset._arr_weights[index]),
            policy_version=int(dataset._arr_policy_version[index]),
        )

    def __iter__(self) -> Iterator[Rl6DatasetRow]:
        for index in range(len(self)):
            yield self[index]


def _derive_binary_trajectories_arrays(
        advantage_config: Rl6AdvantageConfig, require_committed: bool,
        grouped: dict[str, list[int]], total_rows: int, *,
        all_steps: list[int], all_rewards: np.ndarray,
        all_values: np.ndarray, all_terminal: np.ndarray,
        all_combat: np.ndarray, all_outcome_class: np.ndarray,
        all_hp_target: np.ndarray, all_ascension: np.ndarray,
        all_bootstrap_value: list[float | None],
        all_has_snapshot: np.ndarray,
        all_has_outcome: np.ndarray,
        outcome_matrix: np.ndarray, boundary_matrix: np.ndarray,
        all_boundary_slots: np.ndarray, gather: np.ndarray,
        arr_blended: np.ndarray, arr_outcome_adv: np.ndarray,
        arr_hp_targets: np.ndarray, arr_hp_valid: np.ndarray,
        arr_soft: np.ndarray) -> None:
    """Fully vectorised target derivation for an all-binary dataset.

    Every trajectory still receives the exact sequential gamma=1 GAE /
    discrete-lambda recursion, but trajectories of the same length are
    stacked and advanced one step at a time across the whole length group.
    That turns 65k per-row Python iterations into a few NumPy ops while
    preserving the frozen by-combat + kappa target contract.
    """
    segment_names = list(grouped.keys())
    segment_entries = list(grouped.values())
    segment_lengths = np.asarray(
        [len(entries) for entries in segment_entries], dtype=np.int64)
    segment_count = int(segment_lengths.shape[0])
    segment_offsets = np.concatenate(
        ([0], np.cumsum(segment_lengths)[:-1])).astype(np.int64)
    last_positions = segment_offsets + segment_lengths - 1
    last_ids = gather[last_positions]
    steps = np.asarray(all_steps, dtype=np.int64)[gather]
    expected_steps = (np.repeat(steps[segment_offsets], segment_lengths)
                      + np.arange(total_rows, dtype=np.int64)
                      - np.repeat(segment_offsets, segment_lengths))
    if not np.array_equal(steps, expected_steps):
        # Preserve the exact historical error code/detail on the rare
        # malformed trajectory; the hot path above is vectorised.
        for trajectory, entries in grouped.items():
            trajectory_steps = [all_steps[index] for index in entries]
            if len(set(trajectory_steps)) != len(trajectory_steps):
                raise Rl6RunnerError(
                    "rl6_duplicate_trajectory_step", trajectory)
            if trajectory_steps != list(range(
                    trajectory_steps[0],
                    trajectory_steps[0] + len(trajectory_steps))):
                raise Rl6RunnerError(
                    "rl6_non_contiguous_trajectory",
                    f"{trajectory}:{trajectory_steps[0]}.."
                    f"{trajectory_steps[-1]}")
        raise Rl6RunnerError("rl6_non_contiguous_trajectory")
    terminal = np.asarray(all_terminal, dtype=bool)[gather]
    combat = np.asarray(all_combat, dtype=bool)[gather]
    outcome_class = np.asarray(all_outcome_class, dtype=np.int64)[gather]
    has_outcome = np.asarray(all_has_outcome, dtype=bool)[gather]
    segment_of_row = np.repeat(
        np.arange(segment_count, dtype=np.int64), segment_lengths)
    last_mask = np.zeros(total_rows, dtype=bool)
    last_mask[last_positions] = True
    terminal_counts = np.add.reduceat(
        terminal.astype(np.int64), segment_offsets)
    if bool((terminal_counts > 1).any()):
        for index in np.flatnonzero(terminal_counts > 1):
            raise Rl6RunnerError(
                "rl6_duplicate_terminal_row", segment_names[int(index)])
    misplaced = np.flatnonzero(terminal & ~last_mask)
    if misplaced.size:
        raise Rl6RunnerError(
            "rl6_terminal_row_must_be_last",
            segment_names[int(segment_of_row[int(misplaced[0])])])
    boundary_slots = all_boundary_slots[gather]
    has_boundary = boundary_slots >= 0
    terminal_with_boundary = np.flatnonzero(terminal & has_boundary)
    if terminal_with_boundary.size:
        raise Rl6RunnerError(
            "rl6_terminal_row_has_a_boundary",
            segment_names[int(segment_of_row[
                int(terminal_with_boundary[0])])])
    terminal_tail = terminal[last_positions]
    last_boundary_slots = boundary_slots[last_positions]
    missing_boundary = np.flatnonzero(
        ~terminal_tail & (last_boundary_slots < 0))
    if missing_boundary.size:
        raise Rl6RunnerError(
            "rl6_nonterminal_trajectory_requires_boundary",
            segment_names[int(missing_boundary[0])])
    if require_committed:
        snapshot_missing = ~all_has_snapshot[last_ids]
        candidates = np.flatnonzero(~terminal_tail & snapshot_missing)
        if candidates.size:
            boundary = boundary_matrix[last_boundary_slots[candidates]]
            outcome = outcome_matrix[last_ids[candidates]]
            same = (np.abs(boundary.astype(np.float64)
                           - outcome.astype(np.float64)).max(axis=1)
                    <= 1e-9)
            for index in np.flatnonzero(same):
                segment = int(candidates[int(index)])
                entries = segment_entries[segment]
                if (segment_lengths[segment] == 1
                        and float(all_rewards[entries[0]]) == 0.0):
                    raise Rl6RunnerError(
                        "rl6_uncommitted_synthetic_row",
                        f"{segment_names[segment]}:"
                        f"{all_steps[entries[0]]} has only a self boundary")
                raise Rl6RunnerError(
                    "rl6_bootstrap_requires_successor",
                    f"{segment_names[segment]}:"
                    f"{all_steps[entries[-1]]} boundary equals its own "
                    "outcome distribution")
    # Bootstrap successor value of each trajectory tail.
    segment_ascension = all_ascension[last_ids].astype(np.int64, copy=False)
    reward_lookup_32 = np.stack([
        class_reward_values(ascension).numpy()
        for ascension in range(11)])
    reward_lookup_64 = np.stack([
        class_reward_values(ascension, dtype=torch.float64).numpy()
        for ascension in range(11)])
    explicit_bootstrap = np.asarray(
        [np.nan if all_bootstrap_value[index] is None
         else float(all_bootstrap_value[index]) for index in last_ids],
        dtype=np.float64)
    boundary_values = np.zeros(segment_count, dtype=np.float64)
    needs_boundary_value = ~terminal_tail & np.isnan(explicit_bootstrap)
    if bool(needs_boundary_value.any()):
        boundary_rows = boundary_matrix[last_boundary_slots[needs_boundary_value]]
        rewards = reward_lookup_64[segment_ascension[needs_boundary_value]]
        boundary_values[needs_boundary_value] = np.einsum(
            "ij,ij->i", boundary_rows.astype(np.float64), rewards)
    bootstrap = np.where(
        terminal_tail, 0.0,
        np.where(np.isnan(explicit_bootstrap),
                 boundary_values, explicit_bootstrap))

    # Raw [N, 53] outcome distributions: one vectorised copy for the
    # common "row carries outcome_probs" case, one-hot only for a TD row's
    # terminal fallback.
    raw_matrix = outcome_matrix[gather]
    no_outcome = ~has_outcome
    if bool((no_outcome & ~terminal).any()):
        bad = int(np.flatnonzero(no_outcome & ~terminal)[0])
        raise Rl6RunnerError(
            "rl6_td_row_requires_outcome_probs",
            f"{segment_names[int(segment_of_row[bad])]}:{int(steps[bad])}")
    terminal_fallback = np.flatnonzero(no_outcome & terminal)
    if terminal_fallback.size:
        raw_matrix[terminal_fallback] = 0.0
        raw_matrix[terminal_fallback,
                   outcome_class[terminal_fallback]] = 1.0
    masses = raw_matrix.sum(axis=1)
    if (not bool(np.isfinite(raw_matrix).all())
            or float(raw_matrix.min()) < 0.0
            or float(np.abs(masses - 1.0).max()) > 1e-5):
        raise ValueError("rl6_invalid_segment_probability_mass")

    gae_lambda = float(advantage_config.gae_lambda)
    one_minus_lambda = 1.0 - gae_lambda
    kappa = float(advantage_config.combat_end_kappa)
    one_minus_kappa = 1.0 - kappa
    rewards_np = np.asarray(all_rewards, dtype=np.float64)[gather]
    values_np = np.asarray(all_values, dtype=np.float64)[gather]
    hp_np = np.asarray(all_hp_target, dtype=np.float64)[gather]
    by_length: dict[int, list[int]] = {}
    for segment, length in enumerate(segment_lengths.tolist()):
        by_length.setdefault(int(length), []).append(segment)
    for length, segments in by_length.items():
        segment_array = np.asarray(segments, dtype=np.int64)
        # Output rows are already grouped by trajectory in trajectory order;
        # ``positions`` addresses those local arrays, while ``last_ids``
        # above addresses the original per-page global arrays.
        positions = (segment_offsets[segment_array, None]
                     + np.arange(length, dtype=np.int64))
        group_rewards = rewards_np[positions]
        group_values = values_np[positions]
        group_terminal = terminal[positions]
        group_combat = combat[positions]
        group_bootstrap = bootstrap[segment_array]
        blended = np.empty((len(segments), length), dtype=np.float64)
        next_gae = np.zeros(len(segments), dtype=np.float64)
        next_trace = np.zeros(len(segments), dtype=np.float64)
        for position in range(length - 1, -1, -1):
            if position == length - 1:
                next_value = group_bootstrap
            else:
                next_value = group_values[:, position + 1]
            delta = (group_rewards[:, position] + next_value
                     - group_values[:, position])
            terminal_here = group_terminal[:, position]
            next_gae = delta + gae_lambda * np.where(
                terminal_here, 0.0, next_gae)
            candidate_trace = delta + gae_lambda * next_trace
            combat_here = group_combat[:, position]
            blended[:, position] = np.where(
                combat_here,
                one_minus_kappa * candidate_trace + kappa * next_gae,
                next_gae)
            next_trace = np.where(combat_here, candidate_trace, 0.0)
        arr_blended[positions] = blended.astype(np.float32)

        group_raw = raw_matrix[positions]
        group_soft = np.empty((len(segments), length, OUTCOME_CLASSES),
                              dtype=np.float32)
        safe_slots = np.maximum(last_boundary_slots[segment_array], 0)
        boundary_tail = (
            boundary_matrix[safe_slots]
            if boundary_matrix.shape[0]
            else np.zeros((len(segments), OUTCOME_CLASSES),
                          dtype=np.float32))
        tail = np.where(
            group_terminal[:, length - 1, None],
            np.eye(OUTCOME_CLASSES, dtype=np.float32)[
                outcome_class[positions[:, length - 1]]],
            boundary_tail)
        group_soft[:, length - 1] = tail
        for position in range(length - 2, -1, -1):
            group_soft[:, position] = (
                one_minus_lambda * group_raw[:, position + 1]
                + gae_lambda * group_soft[:, position + 1])
        arr_soft[positions] = group_soft

        group_hp = hp_np[positions]
        targets = np.empty((len(segments), length), dtype=np.float64)
        valid = np.empty((len(segments), length), dtype=bool)
        next_combat_hp = np.full(len(segments), np.nan, dtype=np.float64)
        combat_complete = np.ones(len(segments), dtype=bool)
        for position in range(length - 1, -1, -1):
            combat_here = group_combat[:, position]
            starting = combat_here & np.isnan(next_combat_hp)
            next_combat_hp[starting] = group_hp[:, position][starting]
            combat_complete[starting] = (
                group_terminal[:, position][starting] | (position < length - 1))
            targets[:, position] = np.where(
                combat_here, next_combat_hp, group_hp[:, position])
            valid[:, position] = np.where(
                combat_here, combat_complete, True)
            next_combat_hp[~combat_here] = np.nan
            combat_complete[~combat_here] = True
        arr_hp_targets[positions] = targets.astype(np.float32)
        arr_hp_valid[positions] = valid

    row_ascension = np.repeat(segment_ascension, segment_lengths)
    reward_rows = reward_lookup_32[row_ascension]
    arr_outcome_adv[:] = np.einsum(
        "ij,ij->i", arr_soft - raw_matrix, reward_rows)


class Rl6ShardDataset:
    """Immutable ``ColumnarWirePage`` shards + rollout sidecars, decoded on demand.

    Pages are opened with their CRC/header/index validation and never mutated.
    The sidecar's ``page_sha256``/``page_id``/``vocab_digest`` are checked against
    the page and the vocabulary, so a stale sidecar can never be applied to
    another page's bytes.  Rows are grouped by ``trajectory_id`` and receive the
    GAE (by-combat + combat-end kappa) advantage and the 53-class soft lambda
    target before any GPU work.
    """

    def __init__(self, page_paths: Sequence[str | os.PathLike[str]], *,
                 vocabulary: Vocabulary | None = None,
                 metadata_paths: Sequence[str | os.PathLike[str]] | None = None,
                 preloaded_sidecars: Mapping[Path, Rl6RolloutSidecar] | None = None,
                 preloaded_pages: Mapping[Path, ColumnarWirePage] | None = None,
                 model_config: Rl6ModelConfig | None = None,
                 bucket_spec: BucketSpec | None = None,
                 advantage: Rl6AdvantageConfig | None = None,
                 verify_pages: bool = True,
                 require_committed: bool = False) -> None:
        if isinstance(page_paths, (str, os.PathLike)):
            single = Path(page_paths)
            found = (sorted({*single.glob("*.p1v3"), *single.glob("*.p1v3page")})
                     if single.is_dir() else [single])
            paths = [Path(path) for path in found]
        else:
            paths = [Path(path) for path in page_paths]
        if not paths:
            raise Rl6RunnerError("rl6_no_shards")
        if len(paths) > MAX_PAGES:
            raise Rl6RunnerError("rl6_too_many_shards", str(len(paths)))
        sidecars = ([Path(path) for path in metadata_paths]
                    if metadata_paths is not None
                    else [_sidecar_for(path) for path in paths])
        if len(sidecars) != len(paths):
            raise Rl6RunnerError("rl6_sidecar_count_mismatch")
        self.advantage_config = advantage or Rl6AdvantageConfig()
        self.model_config = model_config or Rl6ModelConfig.mfast_256()
        self.bucket_spec = bucket_spec or BucketSpec.common()
        self.require_committed = bool(require_committed)
        self._pages: list[ColumnarWirePage] = []
        self._page_paths = paths
        self._decoded: dict[tuple[int, int], schema.P1v3Row] = {}
        self._catalog: dict[int, tuple[int, str]] = {}
        self._vocabulary = vocabulary
        self.page_ids: list[str] = []
        self.page_bytes_per_row: list[float] = []
        self.sidecars: list[Rl6RolloutSidecar] = []

        def load_page(page_path: Path, sidecar_path: Path
                      ) -> tuple[ColumnarWirePage, Rl6RolloutSidecar]:
            # The per-row frame scan runs once in ``_admit_page``'s verify call;
            # ``open_page`` already did the same scan before this change.  A
            # page from ``Rl6LiveShardSource``'s idle cache was already
            # opened/CRC-checked/frame-scanned, so only the identity checks and
            # derivation remain on the ingest path.
            cached_page = (preloaded_pages.get(page_path)
                           if preloaded_pages is not None else None)
            page = (cached_page if cached_page is not None
                    else open_page(page_path, check_rows=False))
            try:
                cached = (preloaded_sidecars.get(page_path)
                          if preloaded_sidecars is not None else None)
                sidecar = (cached if cached is not None
                           else Rl6RolloutSidecar.from_path(sidecar_path))
                self._admit_page(
                    page, sidecar,
                    verify=(verify_pages and cached_page is None))
            except BaseException:
                page.close()
                raise
            return page, sidecar

        loaded: list[tuple[ColumnarWirePage, Rl6RolloutSidecar]] = []
        futures: list[Any] = []
        try:
            if len(paths) >= 4:
                # ``zlib.crc32``, ``hashlib.sha256``, mmap and file I/O release
                # the GIL, so opening/validating pages in parallel removes the
                # serial ~700 ms/50-page startup stall without changing any
                # public result or opening order.  The pool is process-wide and
                # reused across every live step; creating and tearing one down
                # per dataset was itself a measurable lookahead cost.
                pool = _page_loader_executor()
                futures = [pool.submit(load_page, page_path, sidecar_path)
                           for page_path, sidecar_path
                           in zip(paths, sidecars, strict=True)]
                for future in futures:
                    loaded.append(future.result())
            else:
                loaded = [load_page(page_path, sidecar_path)
                          for page_path, sidecar_path
                          in zip(paths, sidecars, strict=True)]
            for page, sidecar in loaded:
                self._pages.append(page)
                self.page_ids.append(page.page_id)
                self.sidecars.append(sidecar)
                self.page_bytes_per_row.append(page.bytes_total / page.row_count)
            self._derive()
        except BaseException:
            closed_pages: set[int] = set()
            for future in futures:
                future.cancel()
            for future in futures:
                if not future.cancelled():
                    with contextlib.suppress(BaseException):
                        page, _sidecar = future.result()
                        if id(page) not in closed_pages:
                            closed_pages.add(id(page))
                            page.close()
            for page, _sidecar in loaded:
                if id(page) not in closed_pages:
                    closed_pages.add(id(page))
                    with contextlib.suppress(BaseException):
                        page.close()
            self.close()
            raise

    # -- construction ---------------------------------------------------
    @classmethod
    def from_directory(cls, root: str | os.PathLike[str], **kwargs: Any
                       ) -> Rl6ShardDataset:
        directory = Path(root)
        pages = sorted({*directory.glob("*.p1v3"), *directory.glob("*.p1v3page")})
        pages = [path for path in pages if path.is_file()]
        if not pages:
            raise Rl6RunnerError("rl6_no_shards", str(directory))
        return cls(pages, **kwargs)

    def _admit_page(self, page: ColumnarWirePage, sidecar: Rl6RolloutSidecar, *,
                    verify: bool) -> None:
        if sidecar.schema_hash_u64 != schema.SCHEMA_HASH_U64:
            raise Rl6RunnerError("rl6_sidecar_schema_hash_mismatch", page.page_id)
        if sidecar.encoder_sha_u64 != schema.ENCODER_SHA_U64:
            raise Rl6RunnerError("rl6_sidecar_encoder_sha_mismatch", page.page_id)
        if page.page_id != sidecar.page_id:
            raise Rl6RunnerError("rl6_sidecar_page_id_mismatch", page.page_id)
        if page.page_sha256.hex() != sidecar.page_sha256:
            raise Rl6RunnerError("rl6_sidecar_page_digest_mismatch", page.page_id)
        if page.row_count != len(sidecar.rows):
            raise Rl6RunnerError("rl6_sidecar_row_count_mismatch", page.page_id)
        if self._vocabulary is not None and sidecar.vocab_digest != self._vocabulary.digest:
            raise Rl6RunnerError("rl6_sidecar_vocab_digest_mismatch", page.page_id)
        if verify:
            # ``open_page`` verified the data CRC, index CRC and page digest
            # microseconds earlier; re-running the data CRC over the whole mmap
            # here was pure duplicate work on the ingest hot path.
            page.verify(vocabulary=self._vocabulary, full=False, check_crc=False)

    @staticmethod
    def _same_distribution(left: Sequence[float] | None,
                           right: Sequence[float] | None) -> bool:
        if left is None or right is None or len(left) != len(right):
            return False
        return bool(torch.allclose(torch.tensor(left, dtype=torch.float64),
                                   torch.tensor(right, dtype=torch.float64),
                                   atol=1e-9, rtol=0.0))

    @staticmethod
    def _bootstrap_from_boundary(bootstrap_value: float | None, boundary: Any,
                                 ascension: int,
                                 reward_vec: np.ndarray | None = None) -> float:
        """The confirmed successor value of a truncated (non-terminal) tail."""
        if bootstrap_value is not None:
            return float(bootstrap_value)
        if boundary is None:
            raise Rl6RunnerError("rl6_nonterminal_trajectory_requires_boundary")
        if reward_vec is None:
            reward_vec = class_reward_values(
                ascension, dtype=torch.float64).numpy()
        return float(np.asarray(boundary, dtype=np.float64) @ reward_vec)

    def _tail_bootstrap_value(self, row: Rl6RolloutRow, ascension: int) -> float:
        """Compatibility wrapper over :meth:`_bootstrap_from_boundary`."""
        return self._bootstrap_from_boundary(
            row.bootstrap_value, row.boundary_probs, ascension)

    def _derive(self) -> None:
        # Pages are segments, not episodes.  Group every row of every page by
        # trajectory id first, sort by step, and derive GAE/lambda targets on the
        # assembled episode.  Binary sidecars stay columnar here: no per-row
        # Rl6RolloutRow, no [N, 53] Python float materialization, and the output
        # row metadata is one vectorized gather over the concatenated columns.
        stores = [_SidecarRowStore(sidecar) for sidecar in self.sidecars]
        total_rows = sum(store.count for store in stores)
        if total_rows == 0:
            raise Rl6RunnerError("rl6_empty_dataset")

        all_trajectories = [value for store in stores
                            for value in store.trajectory_ids]
        all_steps = [value for store in stores
                     for value in store.steps]
        all_actions = np.concatenate(
            [store.actions for store in stores])
        all_old_logp = np.concatenate(
            [store.old_logp for store in stores])
        all_rewards = np.concatenate(
            [store.rewards for store in stores])
        all_values = np.concatenate(
            [store.values for store in stores])
        all_terminal = np.concatenate(
            [store.terminal for store in stores])
        all_combat = np.concatenate(
            [store.combat for store in stores])
        all_outcome_class = np.concatenate(
            [store.outcome_class for store in stores])
        all_hp_target = np.concatenate(
            [store.hp_target for store in stores])
        all_natural = [value for store in stores
                       for value in store.natural_problem]
        all_problem = np.concatenate(
            [store.problem for store in stores])
        all_weight = np.concatenate(
            [store.weight for store in stores])
        all_policy_version = np.concatenate(
            [store.policy_version for store in stores])
        all_ascension = np.concatenate(
            [store.ascension for store in stores])
        all_bootstrap_value = [value for store in stores
                               for value in store.bootstrap_value]
        all_has_snapshot = np.concatenate(
            [store.has_snapshot for store in stores])
        all_has_outcome = np.concatenate(
            [store.has_outcome for store in stores])
        all_page_index = np.concatenate(
            [np.full(store.count, index, dtype=np.int64)
             for index, store in enumerate(stores)])
        all_page_row = np.concatenate(
            [np.arange(store.count, dtype=np.int64) for store in stores])
        # A pure-binary dataset keeps the [N, 53] supervision matrices
        # contiguous; mixed/JSON datasets fall back to per-sidecar rows.
        binary_columns = all(store.binary for store in stores)
        if binary_columns:
            outcome_matrix = np.concatenate(
                [store.outcome_probs for store in stores], axis=0)
            boundary_parts = []
            boundary_slot_parts = []
            boundary_offset = 0
            for store in stores:
                boundary_parts.append(store.boundary_probs)
                slots = np.asarray(store.boundary_slots, dtype=np.int64)
                boundary_slot_parts.append(
                    np.where(slots >= 0, slots + boundary_offset, -1))
                boundary_offset += int(store.boundary_probs.shape[0])
            boundary_matrix = (np.concatenate(boundary_parts, axis=0)
                               if boundary_parts else
                               np.zeros((0, OUTCOME_CLASSES), dtype=np.float32))
            all_boundary_slots = np.concatenate(boundary_slot_parts)
        else:
            outcome_matrix = None
            boundary_matrix = None
            all_boundary_slots = None

        grouped: dict[str, list[int]] = {}
        for global_index, trajectory in enumerate(all_trajectories):
            grouped.setdefault(trajectory, []).append(global_index)
        for entries in grouped.values():
            entries.sort(key=all_steps.__getitem__)
        output_ids: list[int] = []
        for entries in grouped.values():
            output_ids.extend(entries)
        gather = np.asarray(output_ids, dtype=np.int64)
        arr_page_index = all_page_index[gather]
        arr_page_row = all_page_row[gather]
        row_trajectories = [all_trajectories[index] for index in output_ids]
        row_natural_problems = [all_natural[index] for index in output_ids]
        arr_steps = np.asarray(all_steps, dtype=np.int64)[gather]
        arr_actions = np.asarray(all_actions, dtype=np.int64)[gather]
        arr_old_logp = np.asarray(all_old_logp, dtype=np.float32)[gather]
        arr_weights = np.asarray(all_weight, dtype=np.float64)[gather]
        arr_policy_version = np.asarray(
            all_policy_version, dtype=np.int64)[gather]
        arr_problem = np.asarray(all_problem, dtype=np.bool_)[gather]

        # Pre-allocate contiguous NumPy supervision buffers once so deriving a
        # 32k-row chunk runs in tens of milliseconds instead of creating 1.7M
        # per-row Python floats and 32k temporary PyTorch tensors.
        arr_blended = np.empty(total_rows, dtype=np.float32)
        arr_outcome_adv = np.empty(total_rows, dtype=np.float32)
        arr_hp_targets = np.empty(total_rows, dtype=np.float32)
        arr_hp_valid = np.empty(total_rows, dtype=np.bool_)
        arr_terminal = np.asarray(all_terminal, dtype=np.bool_)[gather]
        arr_combat = np.asarray(all_combat, dtype=np.bool_)[gather]
        all_action_counts = np.concatenate(
            [page.row_shape_counts()[:, 1] for page in self._pages])
        arr_policy_mask = all_action_counts[gather] >= 2
        arr_outcome_classes = np.asarray(
            all_outcome_class, dtype=np.int64)[gather]
        arr_soft = np.empty((total_rows, OUTCOME_CLASSES), dtype=np.float32)

        if binary_columns:
            self._derive_binary_trajectories(
                stores, grouped, total_rows,
                all_steps=all_steps, all_rewards=all_rewards,
                all_values=all_values, all_terminal=all_terminal,
                all_combat=all_combat, all_outcome_class=all_outcome_class,
                all_hp_target=all_hp_target, all_ascension=all_ascension,
                all_bootstrap_value=all_bootstrap_value,
                all_has_snapshot=all_has_snapshot,
                all_has_outcome=all_has_outcome,
                outcome_matrix=outcome_matrix, boundary_matrix=boundary_matrix,
                all_boundary_slots=all_boundary_slots, gather=gather,
                arr_blended=arr_blended, arr_outcome_adv=arr_outcome_adv,
                arr_hp_targets=arr_hp_targets, arr_hp_valid=arr_hp_valid,
                arr_soft=arr_soft)
            normalized, self.advantage_stats = normalize_advantages(
                torch.from_numpy(arr_blended), torch.from_numpy(arr_combat),
                self.advantage_config,
                policy_mask=torch.from_numpy(arr_policy_mask))
            norm_np = normalized.numpy().astype(np.float32, copy=True)
            self.outcome_advantage = arr_outcome_adv.tolist()
            self._arr_page_index = arr_page_index
            self._arr_page_row = arr_page_row
            self._arr_steps = arr_steps
            self._arr_weights = arr_weights
            self._arr_policy_version = arr_policy_version
            self._arr_problem = arr_problem
            self._row_trajectories = row_trajectories
            self._row_natural_problems = row_natural_problems
            self._arr_actions = arr_actions
            self._arr_old_logp = arr_old_logp
            self._arr_advantages = norm_np
            self._arr_outcome_adv = arr_outcome_adv
            self._arr_outcome_classes = arr_outcome_classes
            self._arr_hp_targets = arr_hp_targets
            self._arr_hp_valid = arr_hp_valid
            self._arr_terminal = arr_terminal
            self._arr_combat = arr_combat
            self._arr_outcome_soft = arr_soft
            return

        gae_lambda = float(self.advantage_config.gae_lambda)
        one_minus_lambda = 1.0 - gae_lambda
        kappa = float(self.advantage_config.combat_end_kappa)
        one_minus_kappa = 1.0 - kappa
        reward_tables: dict[int, np.ndarray] = {}
        reward_tables_f64: dict[int, np.ndarray] = {}
        cursor = 0

        for trajectory, entries in grouped.items():
            count = len(entries)
            steps = [all_steps[index] for index in entries]
            if len(set(steps)) != count:
                raise Rl6RunnerError("rl6_duplicate_trajectory_step", trajectory)
            if steps != list(range(steps[0], steps[0] + count)):
                raise Rl6RunnerError(
                    "rl6_non_contiguous_trajectory",
                    f"{trajectory}:{steps[0]}..{steps[-1]}")
            terminals = [position for position, index in enumerate(entries)
                         if all_terminal[index]]
            if len(terminals) > 1:
                raise Rl6RunnerError("rl6_duplicate_terminal_row", trajectory)
            if terminals and terminals[0] != count - 1:
                raise Rl6RunnerError("rl6_terminal_row_must_be_last", trajectory)
            last_index = entries[-1]
            last_terminal = bool(all_terminal[last_index])
            last_page = int(all_page_index[last_index])
            last_row = int(all_page_row[last_index])
            last_boundary = stores[last_page].boundary_at(last_row)
            last_outcome = stores[last_page].outcome_at(last_row)
            if last_terminal and last_boundary is not None:
                raise Rl6RunnerError("rl6_terminal_row_has_a_boundary", trajectory)
            if not last_terminal:
                if last_boundary is None:
                    raise Rl6RunnerError(
                        "rl6_nonterminal_trajectory_requires_boundary", trajectory)
                if (self.require_committed
                        and not all_has_snapshot[last_index]
                        and self._same_distribution(last_boundary, last_outcome)):
                    if count == 1 and float(all_rewards[last_index]) == 0.0:
                        raise Rl6RunnerError(
                            "rl6_uncommitted_synthetic_row",
                            f"{trajectory}:{all_steps[last_index]} has only "
                            "a self boundary")
                    raise Rl6RunnerError(
                        "rl6_bootstrap_requires_successor",
                        f"{trajectory}:{all_steps[last_index]} boundary "
                        "equals its own outcome distribution")
            ascension = int(all_ascension[last_index])
            bootstrap_rewards = reward_tables_f64.get(ascension)
            if bootstrap_rewards is None:
                bootstrap_rewards = class_reward_values(
                    ascension, dtype=torch.float64).numpy()
                reward_tables_f64[ascension] = bootstrap_rewards
            bootstrap_value = (
                0.0 if last_terminal
                else self._bootstrap_from_boundary(
                    all_bootstrap_value[last_index], last_boundary,
                    ascension, bootstrap_rewards))

            # Pure-Python scalar GAE recursion (identical to
            # compute_gae_advantages with gamma=1) avoids per-trajectory PyTorch
            # tensor allocations.
            next_gae = 0.0
            next_trace = 0.0
            for position in range(count - 1, -1, -1):
                index = entries[position]
                is_term = bool(all_terminal[index])
                if is_term:
                    next_value = _TERMINAL_BOOTSTRAP
                elif position == count - 1:
                    next_value = bootstrap_value
                else:
                    next_value = float(all_values[entries[position + 1]])
                delta = (float(all_rewards[index]) + next_value
                         - float(all_values[index]))
                next_gae = delta + gae_lambda * (0.0 if is_term else next_gae)
                if all_combat[index]:
                    next_trace = delta + gae_lambda * next_trace
                    arr_blended[cursor + position] = (
                        one_minus_kappa * next_trace + kappa * next_gae)
                else:
                    next_trace = 0.0
                    arr_blended[cursor + position] = next_gae

            raw_probs = np.zeros((count, OUTCOME_CLASSES), dtype=np.float32)
            for position, index in enumerate(entries):
                if all_has_outcome[index]:
                    page = int(all_page_index[index])
                    row = int(all_page_row[index])
                    raw_probs[position] = stores[page].outcome_at(row)
                elif all_terminal[index]:
                    raw_probs[position, int(all_outcome_class[index])] = 1.0
                else:
                    raise Rl6RunnerError(
                        "rl6_td_row_requires_outcome_probs",
                        f"{trajectory}:{all_steps[index]}")
            if (not bool(np.isfinite(raw_probs).all())
                    or float(raw_probs.min()) < 0.0
                    or float(np.abs(raw_probs.sum(axis=1) - 1.0).max()) > 1e-5):
                raise ValueError("rl6_invalid_segment_probability_mass")

            reward_vec = reward_tables.get(ascension)
            if reward_vec is None:
                reward_vec = class_reward_values(ascension).numpy()
                reward_tables[ascension] = reward_vec

            soft_slice = arr_soft[cursor:cursor + count]
            adv_slice = arr_outcome_adv[cursor:cursor + count]
            # The frozen gamma=1 discrete-lambda target recursion over the WHOLE
            # episode.  The old <=64-row chunking restarted the recursion from
            # the next chunk's raw distribution, truncating the value head's
            # horizon exactly where an episode crossed 64 steps.
            if last_terminal:
                tail = np.zeros(OUTCOME_CLASSES, dtype=np.float32)
                tail[int(all_outcome_class[last_index])] = 1.0
            else:
                tail = np.asarray(last_boundary, dtype=np.float32)
                if (tail.shape != (OUTCOME_CLASSES,)
                        or not bool(np.isfinite(tail).all())
                        or float(tail.min()) < 0.0
                        or not math.isclose(float(tail.sum()), 1.0, abs_tol=1e-5)):
                    raise ValueError("rl6_invalid_segment_probability_mass")
            soft_slice[count - 1] = tail
            for index in range(count - 2, -1, -1):
                soft_slice[index] = (
                    one_minus_lambda * raw_probs[index + 1]
                    + gae_lambda * soft_slice[index + 1]
                )
            adv_slice[:] = (soft_slice - raw_probs) @ reward_vec

            # The HP head predicts the surviving HP AFTER each fight.  Every row
            # of one contiguous combat segment therefore shares that segment's
            # last row (the combat end/death row) target; non-combat rows keep
            # their own row target.  This is the RL5-E2 label contract and adds
            # no new feature.  A segment cut off mid-fight (the trajectory ends
            # on a non-terminal combat row) has no post-fight HP: label it
            # invalid instead of teaching the head a mid-fight HP reading.
            next_combat_hp: float | None = None
            combat_complete = True
            for position in range(count - 1, -1, -1):
                index = entries[position]
                if all_combat[index]:
                    if next_combat_hp is None:
                        next_combat_hp = float(all_hp_target[index])
                        # Segment end: complete when a non-combat row follows
                        # or the trajectory terminates on this row.
                        combat_complete = bool(
                            all_terminal[index] or position < count - 1)
                    arr_hp_targets[cursor + position] = next_combat_hp
                    arr_hp_valid[cursor + position] = combat_complete
                else:
                    next_combat_hp = None
                    combat_complete = True
                    arr_hp_targets[cursor + position] = all_hp_target[index]
                    arr_hp_valid[cursor + position] = True
            cursor += count

        normalized, self.advantage_stats = normalize_advantages(
            torch.from_numpy(arr_blended), torch.from_numpy(arr_combat),
            self.advantage_config,
            policy_mask=torch.from_numpy(arr_policy_mask))
        norm_np = normalized.numpy().astype(np.float32, copy=True)
        self.outcome_advantage = arr_outcome_adv.tolist()
        self._arr_page_index = arr_page_index
        self._arr_page_row = arr_page_row
        self._arr_steps = arr_steps
        self._arr_weights = arr_weights
        self._arr_policy_version = arr_policy_version
        self._arr_problem = arr_problem
        self._row_trajectories = row_trajectories
        self._row_natural_problems = row_natural_problems
        self._arr_actions = arr_actions
        self._arr_old_logp = arr_old_logp
        self._arr_advantages = norm_np
        self._arr_outcome_adv = arr_outcome_adv
        self._arr_outcome_classes = arr_outcome_classes
        self._arr_hp_targets = arr_hp_targets
        self._arr_hp_valid = arr_hp_valid
        self._arr_terminal = arr_terminal
        self._arr_combat = arr_combat
        self._arr_outcome_soft = arr_soft
    def _derive_binary_trajectories(
            self, stores: Sequence[_SidecarRowStore],
            grouped: dict[str, list[int]], total_rows: int, *,
            all_steps: list[int], all_rewards: np.ndarray,
            all_values: np.ndarray, all_terminal: np.ndarray,
            all_combat: np.ndarray, all_outcome_class: np.ndarray,
            all_hp_target: np.ndarray, all_ascension: np.ndarray,
            all_bootstrap_value: list[float | None],
            all_has_snapshot: np.ndarray,
            all_has_outcome: np.ndarray,
            outcome_matrix: np.ndarray, boundary_matrix: np.ndarray,
            all_boundary_slots: np.ndarray, gather: np.ndarray,
            arr_blended: np.ndarray, arr_outcome_adv: np.ndarray,
            arr_hp_targets: np.ndarray, arr_hp_valid: np.ndarray,
            arr_soft: np.ndarray) -> None:
        """Compatibility wrapper over the shared module-level derivation."""
        del stores
        _derive_binary_trajectories_arrays(
            self.advantage_config, self.require_committed,
            grouped, total_rows, all_steps=all_steps,
            all_rewards=all_rewards, all_values=all_values,
            all_terminal=all_terminal, all_combat=all_combat,
            all_outcome_class=all_outcome_class,
            all_hp_target=all_hp_target, all_ascension=all_ascension,
            all_bootstrap_value=all_bootstrap_value,
            all_has_snapshot=all_has_snapshot,
            all_has_outcome=all_has_outcome,
            outcome_matrix=outcome_matrix, boundary_matrix=boundary_matrix,
            all_boundary_slots=all_boundary_slots, gather=gather,
            arr_blended=arr_blended, arr_outcome_adv=arr_outcome_adv,
            arr_hp_targets=arr_hp_targets, arr_hp_valid=arr_hp_valid,
            arr_soft=arr_soft)

    # -- read side ------------------------------------------------------
    @property
    def rows(self) -> Sequence[Rl6DatasetRow]:
        # A cached view points back at this dataset, keeping all pages and
        # supervision arrays alive until a cyclic GC pass between updates.
        return _Rl6DatasetRowView(self)

    def __len__(self) -> int:
        return int(self._arr_actions.shape[0])

    @property
    def page_count(self) -> int:
        return len(self._pages)

    @property
    def vocabulary(self) -> Vocabulary | None:
        return self._vocabulary

    @property
    def wire_bytes_per_row(self) -> float:
        return sum(self.page_bytes_per_row) / max(1, len(self.page_bytes_per_row))

    def rank_indices(self, rank: int, world: int) -> list[int]:
        if type(world) is not int or world < 1 or not 0 <= rank < world:
            raise Rl6RunnerError("rl6_invalid_rank")
        return list(range(rank, len(self.rows), world))

    def indices_for_page_ids(self, page_ids: set[str]) -> list[int]:
        """Row indices belonging to ``page_ids`` (zero row materialization)."""
        page_indices = np.asarray(
            [index for index, page_id in enumerate(self.page_ids)
             if page_id in page_ids], dtype=np.int64)
        if page_indices.size == 0:
            return []
        return np.flatnonzero(
            np.isin(self._arr_page_index, page_indices)).tolist()

    def any_natural_problem(self) -> bool:
        """True when at least one row carries a B2 natural-problem slice."""
        return any(self._row_natural_problems)

    def any_problem_rows(self, indices: Sequence[int] | None = None) -> bool:
        """True when any selected row is a marked natural-problem/B2 row."""
        if indices is None:
            return bool(self._arr_problem.any()) or self.any_natural_problem()
        selected = np.asarray(indices, dtype=np.int64)
        if selected.size == 0:
            return False
        if bool(self._arr_problem[selected].any()):
            return True
        return any(self._row_natural_problems[int(index)] for index in selected)

    def row_bucket(self, index: int) -> tuple[int, int]:
        """O(1) bucket lookup from the row's 176-byte wire header (no full decode)."""
        if index < 0:
            index += len(self)
        page_index = int(self._arr_page_index[index])
        page_row = int(self._arr_page_row[index])
        raw = self._pages[page_index].row(page_row)
        entities = (
            wire.COUNT_STRUCT.unpack_from(raw, wire.COUNT_OFFSET)[0]
            + wire.COUNT_STRUCT.unpack_from(raw, wire.COUNT_OFFSET + 12)[0]
            + wire.COUNT_STRUCT.unpack_from(raw, wire.COUNT_OFFSET + 26)[0]
            + wire.COUNT_STRUCT.unpack_from(raw, wire.COUNT_OFFSET + 32)[0]
        )
        actions = wire.COUNT_STRUCT.unpack_from(raw, wire.COUNT_OFFSET + 48)[0]
        return self.bucket_spec.bucket_for(max(1, int(entities)), max(1, int(actions)))

    def sort_indices_by_bucket(self, indices: Sequence[int]) -> list[int]:
        """Stably group a shuffled step by shape before splitting it across ranks."""
        selected = np.asarray(indices, dtype=np.int64)
        offsets = np.cumsum([0, *(page.row_count for page in self._pages[:-1])])
        counts = np.concatenate([page.row_shape_counts() for page in self._pages])
        page_rows = offsets[self._arr_page_index[selected]] + self._arr_page_row[selected]
        counts = np.maximum(counts[page_rows], 1)
        keys = []
        # Preserve the original global ordering and dropped tail. The extra
        # scene tier only takes effect inside an already assigned local step.
        spec = self.bucket_spec
        if spec.scene and spec.scene[0] == 31:
            # The extra short-scene tier only takes effect inside an already
            # assigned local step; global ordering keeps the historical
            # (48,64,96,128,192,256) scene buckets.
            spec = BucketSpec(scene=spec.scene[1:], action=spec.action)
        for width, buckets in zip(counts.T, (spec.scene, spec.action), strict=True):
            bounds = np.asarray(buckets)
            slots = np.searchsorted(bounds, width).clip(max=len(bounds) - 1)
            # When a count exceeds the last bucket, BucketSpec uses its exact size.
            keys.append(np.maximum(width, bounds[slots]))
        return selected[np.lexsort((keys[1], keys[0]))].tolist()

    def group_short_scenes(self, local: list[int], rows_per_step: int,
                           action_bucket_8: bool = False) -> list[int]:
        """Stable scene/action-tier partition inside each full step, never across.

        Rows are ordered ``<=31`` -> ``32..48`` -> ``>48`` scene entities.  With
        ``action_bucket_8=False`` the historical three-tier key adds
        ``action <= 16`` first inside each scene tier.  With
        ``action_bucket_8=True`` the six-tier key further splits every scene
        tier into action tiers ``<=8`` / ``9..16`` / ``>16`` so a 2,048-row
        microbatch genuinely packs into ``(31, 8)`` / ``(48, 8)`` instead of
        being polluted by one wide action row.  The partition is a permutation:
        membership and the dropped tail computed by the caller are untouched,
        and rows with equal keys keep their relative order.
        """
        indices = np.asarray(local, dtype=np.int64).reshape(-1, rows_per_step)
        offsets = np.cumsum([0, *(page.row_count for page in self._pages[:-1])])
        counts = np.concatenate([page.row_shape_counts() for page in self._pages])
        rows = offsets[self._arr_page_index[indices]] + self._arr_page_row[indices]
        scenes = counts[rows, 0]
        scenes = np.maximum(scenes, 1)
        actions = np.maximum(counts[rows, 1], 1)
        tier = np.where(scenes <= 31, 0, np.where(scenes <= 48, 1, 2))
        if action_bucket_8:
            action_tier = np.where(
                actions <= 8, 0, np.where(actions <= 16, 1, 2)).astype(np.int64)
        else:
            action_tier = (actions > 16).astype(np.int64)
        # lexsort's last key is primary; both keys are stable, so equal
        # (tier, action_tier) rows keep the input order exactly.
        order = np.lexsort((action_tier, tier), axis=1)
        return np.take_along_axis(indices, order, axis=1).ravel().tolist()

    def decoded_row(self, page_index: int, page_row: int) -> schema.P1v3Row:
        key = (page_index, page_row)
        cached = self._decoded.get(key)
        if cached is None:
            cached = self._pages[page_index].decode(page_row, vocabulary=self._vocabulary)
            self._decoded[key] = cached
        return cached

    def catalog(self, index: int) -> tuple[int, str]:
        """``(action_count, digest)`` of the exact wire catalog of one row.

        A teacher distribution is admissible only if it names this catalog: the
        width must match the row's own action count and its optional digest must
        match the SHA-256 of the action table (kind, mapped/known flags, label and
        kind refs, operand/preview counts, extras).  This is the learner-side
        binding the old catalog-position fallback never had.
        """
        cached = self._catalog.get(index)
        if cached is not None:
            return cached
        if index < 0:
            index += len(self)
        page_index = int(self._arr_page_index[index])
        page_row = int(self._arr_page_row[index])
        actions = self.decoded_row(page_index, page_row).actions
        digest = hashlib.sha256()
        digest.update(b"stpd/rl6-action-catalog-1")
        for name in ("kind_id", "kind_known", "mapped", "label_ref", "kind_ref",
                     "operand_count", "preview_count", "extra_ref"):
            column = getattr(actions, name)
            digest.update(column.dtype.str.encode("ascii"))
            digest.update(column.tobytes())
        value = (int(actions.kind_id.size), digest.hexdigest())
        self._catalog[index] = value
        return value

    def batch(self, indices: Sequence[int], *, device: str | torch.device = "cpu",
              pin_memory: bool = False,
              problem_replay_weight: float = 1.0,
              pinned_pool: _LearnerPinnedPool | None = None
              ) -> Rl6TrainingBatch:
        """Decode/pack the selected rows into one microbatch (all CPU first).

        The fast path hands the page's raw ``memoryview`` frames straight to
        ``wire_rows_to_gpu_batch(verify_digests=False)`` instead of caching a
        decoded ``P1v3Row`` per row: ``ColumnarWirePage`` already verified the
        page SHA-256/CRC-32 when it was opened, so the per-row digest re-check is
        redundant work on the decode hot path (and the merged fast decoder keys
        off the raw frames).
        """
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size == 0:
            raise Rl6RunnerError("rl6_empty_batch")
        page_indices = self._arr_page_index[idx]
        page_rows = self._arr_page_row[idx]
        started = time.perf_counter()
        frames = [self._pages[int(page_index)].row(int(page_row))
                  for page_index, page_row in zip(page_indices, page_rows,
                                                  strict=True)]
        batch = wire_rows_to_gpu_batch(
            frames, self.bucket_spec, config=self.model_config,
            vocabulary=self._vocabulary, verify_digests=False, validate=False)
        decode_ms = (time.perf_counter() - started) * 1000.0
        if batch.batch_size != idx.size:
            raise Rl6RunnerError("rl6_batch_row_count_mismatch")
        batch_device = torch.device(device)
        if batch_device.type != "cpu":
            batch = batch.to(batch_device)
        valid = batch.action_valid
        actions = torch.from_numpy(self._arr_actions[idx].copy()).to(batch_device)
        if bool((actions >= valid.shape[1]).any()):
            raise Rl6RunnerError("rl6_rollout_action_outside_catalog")
        action_ok = valid.gather(1, actions[:, None])[:, 0]
        if not bool(action_ok.all()):
            raise Rl6RunnerError("rl6_rollout_action_outside_catalog")
        terminal = torch.from_numpy(self._arr_terminal[idx].copy()).to(batch_device)
        soft = torch.from_numpy(self._arr_outcome_soft[idx].copy()).to(batch_device)
        rows_count = int(idx.size)
        ascension = (batch.ascension if batch.ascension is not None
                     else torch.zeros(rows_count, dtype=torch.long, device=batch_device))
        floor = (batch.floor if batch.floor is not None
                 else torch.zeros(rows_count, dtype=torch.long, device=batch_device))
        bosses = (batch.bosses_cleared if batch.bosses_cleared is not None
                  else torch.zeros(rows_count, dtype=torch.long, device=batch_device))
        legal = legal_outcome_mask_batch(
            ascension, floor, bosses, device=batch_device, validate=True)
        classes = torch.from_numpy(self._arr_outcome_classes[idx].copy()).to(batch_device)
        # A pure TD row's hard class is never consumed when ``outcome_soft`` is
        # set, but it still has to be a class legal at the row's public progress
        # (the distillation entry point checks every hard label).  Fill the
        # placeholder with the first legal class, never with class 0 by accident.
        placeholder = legal.to(torch.int8).argmax(-1)
        classes = torch.where(terminal, classes, placeholder)
        unsafe = terminal & ~legal.gather(1, classes[:, None])[:, 0]
        if bool(unsafe.any()):
            raise Rl6RunnerError("rl6_terminal_class_illegal_at_progress")
        # Terminal rows consume the hard class label; keep a legal one-hot in the
        # soft slot so the ``[B, 53]`` contract stays row-wise well formed.
        if bool(terminal.any()):
            one_hot = torch.nn.functional.one_hot(classes, OUTCOME_CLASSES).float()
            soft = torch.where(terminal[:, None], one_hot, soft)
        targets = Rl6PpoTargets(
            actions=actions,
            old_logp=torch.from_numpy(self._arr_old_logp[idx].copy()).to(batch_device),
            advantages=torch.from_numpy(self._arr_advantages[idx].copy()).to(batch_device),
            outcome_classes=classes,
            hp_targets=torch.from_numpy(self._arr_hp_targets[idx].copy()).to(batch_device),
            policy_mask=valid.sum(-1) >= 2,
            terminal_mask=terminal,
            td_mask=~terminal,
            hp_mask=torch.from_numpy(self._arr_hp_valid[idx].copy()).to(batch_device),
            noncombat=~torch.from_numpy(self._arr_combat[idx].copy()).to(batch_device),
            outcome_soft=soft,
            sample_weights=(
                torch.tensor(
                    [problem_replay_weight
                     if (bool(self._arr_problem[index])
                         or self._row_natural_problems[int(index)])
                     else 1.0 for index in idx],
                    dtype=torch.float32, device=batch_device)
                if (not math.isclose(problem_replay_weight, 1.0)
                    and self.any_problem_rows(idx))
                else None),
        )
        page_ids = tuple(self.page_ids[int(index)] for index in page_indices)
        prepared = Rl6TrainingBatch(batch=batch, targets=targets, rows=rows_count,
                                    decode_ms=decode_ms, page_ids=page_ids)
        if pin_memory:
            prepared = _pin_training_batch(prepared, pool=pinned_pool)
        return prepared

    def close(self) -> None:
        for page in self._pages:
            with contextlib.suppress(BufferError):
                page.close()
        self._pages = []
        self._decoded = {}
        self._catalog = {}


# ---------------------------------------------------------------------------
# B2 natural-problem replay weighting


class Rl6ReplayBuffer:
    """Weighted replay over dataset rows with B2 natural-problem slice weighting.

    A row from a marked natural problem (``problem`` true, or a non-empty
    ``natural_problem`` slice) draws with ``problem_replay_weight`` times the
    weight of an ordinary row.  ``slice_weights`` reports the realised sampling
    mass per natural problem so the readout can show the B2 dose instead of
    inferring it.
    """

    def __init__(self, rows: Sequence[Rl6DatasetRow], *,
                 problem_replay_weight: float = 2.0, seed: int = 1) -> None:
        if not rows:
            raise Rl6RunnerError("rl6_empty_replay_buffer")
        if not math.isfinite(problem_replay_weight) or problem_replay_weight <= 0:
            raise Rl6RunnerError("rl6_invalid_problem_replay_weight")
        self.rows = list(rows)
        self.problem_replay_weight = float(problem_replay_weight)
        weights = []
        for row in self.rows:
            base = row.weight
            natural = float(problem_replay_weight) if (row.problem or row.natural_problem) else 1.0
            weights.append(base * natural)
        self.weights = torch.tensor(weights, dtype=torch.float64)
        if not torch.isfinite(self.weights).all() or float(self.weights.sum()) <= 0:
            raise Rl6RunnerError("rl6_invalid_replay_weights")
        self.generator = torch.Generator().manual_seed(int(seed))

    def __len__(self) -> int:
        return len(self.rows)

    def slice_weights(self) -> dict[str, float]:
        total = float(self.weights.sum())
        masses: dict[str, float] = {}
        for row, weight in zip(self.rows, self.weights.tolist(), strict=True):
            key = row.natural_problem or ("unmarked" if not row.problem else "problem")
            masses[key] = masses.get(key, 0.0) + weight / total
        return dict(sorted(masses.items()))

    def sample(self, count: int) -> list[int]:
        if type(count) is not int or count <= 0:
            raise Rl6RunnerError("rl6_invalid_replay_count", repr(count))
        drawn = torch.multinomial(self.weights, count, replacement=True,
                                  generator=self.generator)
        return [int(index) for index in drawn]

    def epoch(self, *, shuffle: bool = True) -> list[int]:
        order = list(range(len(self.rows)))
        if shuffle:
            permutation = torch.randperm(len(order), generator=self.generator).tolist()
            order = [order[index] for index in permutation]
        return order


# ---------------------------------------------------------------------------
# live growing shard directory
# ---------------------------------------------------------------------------


@dataclass
class Rl6PreparedIngest:
    """A next-chunk snapshot built off the critical path but not yet adopted."""

    dataset: Rl6ShardDataset | None = None
    new_indices: list[int] = field(default_factory=list)
    page_paths: tuple[Path, ...] = ()
    new_page_ids: tuple[str, ...] = ()
    error: BaseException | None = None
    elapsed_ms: float = 0.0
    # Optional producer stage: the exact next-step plan plus its round-0 CPU
    # batches, decoded while the current GPU update runs.  Both are discarded
    # unless adoption publishes this exact dataset.
    plan: Rl6LiveStepPlan | None = None
    batches: list[Rl6TrainingBatch] | None = None
    batch_decode_ms: float = 0.0
    # Optional third producer stage: the same batches already queued on a side
    # CUDA stream, plus the event the consumer stream waits on.  ``batches``
    # stays the host copy so any prefetch failure falls back without losing the
    # step or changing its rows.
    device_batches: list[Rl6TrainingBatch] | None = None
    device_event: Any | None = None
    h2d_issue_ms: float = 0.0
    h2d_prefetch_rows: int = 0
    h2d_prefetch_error: str | None = None
    h2d_drain_failed: bool = False
    # Wall time this snapshot's CPU producer spent from submit to last batch
    # (spawned-process path only; 0 for the in-process prefetch path).
    producer_wait_ms: float = 0.0
    # Spawned-producer stage split.  A producer-owned lookahead does page
    # open/derive, planning, decode and shm copy once inside the child; these
    # fields make that one job auditable instead of a single opaque wait.
    producer_open_derive_ms: float = 0.0
    producer_plan_ms: float = 0.0
    producer_decode_ms: float = 0.0
    producer_shm_write_ms: float = 0.0
    producer_copy_ms: float = 0.0
    # Selection provenance.  The lookahead is selected for the *next successful*
    # policy version, before this step's KL gate is known: ``target`` is that
    # version and ``min_policy_version`` is the lag floor it implies.  These
    # floor is checked at adoption against the observed version.
    target_policy_version: int = 0
    min_policy_version: int = 0
    select_ms: float = 0.0
    selected_paths: tuple[str, ...] = ()
    selected_rows: int = 0
    oldest_page_version: int = 0
    newest_page_version: int = 0


class _Rl6ProducerChunk:
    """Parent handle for a chunk whose pages one CPU producer already derived.

    The producer-owned lookahead must not open page bytes in the trainer
    process: doing so was the R18+ double ``open_page``/``_derive`` that put a
    second full derive on the same thread that was supposed to overlap the GPU
    update.  This object carries the metadata the live loop needs (page paths,
    ids, row count, advantage stats, the B2 flag) and materializes a real
    :class:`Rl6ShardDataset` only on the first attribute that genuinely needs
    the immutable pages.  The production single-epoch fresh path never asks for
    them, so the only derive is the child's.  A multi-epoch or non-fresh
    fallback pays one normal derive in the main thread, exactly the old
    synchronous cost, and keeps every value identical.
    """

    __slots__ = ("_paths", "page_ids", "advantage_stats", "_row_count",
                 "_new_indices", "_any_problem_rows", "_materialize",
                 "_materialized", "_closed")

    def __init__(self, *, page_paths: Sequence[str | os.PathLike[str]],
                 page_ids: Sequence[str], new_indices: Sequence[int],
                 advantage_stats: Mapping[str, Any], any_problem_rows: bool,
                 materialize: Callable[[], Rl6ShardDataset]) -> None:
        self._paths = tuple(Path(path) for path in page_paths)
        self.page_ids = list(page_ids)
        self.advantage_stats = dict(advantage_stats)
        self._row_count = len(new_indices)
        # The exact list the live loop passes to ``_live_problem_context``;
        # identity lets the common "all rows of this chunk" query stay O(1).
        self._new_indices = new_indices
        self._any_problem_rows = bool(any_problem_rows)
        self._materialize = materialize
        self._materialized: Rl6ShardDataset | None = None
        self._closed = False

    @property
    def _page_paths(self) -> tuple[Path, ...]:
        return self._paths

    @property
    def rows(self) -> Sequence[Rl6DatasetRow]:
        return self._dataset().rows

    @property
    def page_count(self) -> int:
        return len(self.page_ids)

    @property
    def advantage_config(self) -> Rl6AdvantageConfig:
        return self._dataset().advantage_config

    @property
    def model_config(self) -> Rl6ModelConfig:
        return self._dataset().model_config

    @property
    def bucket_spec(self) -> BucketSpec:
        return self._dataset().bucket_spec

    def any_problem_rows(self, indices: Sequence[int] | None = None) -> bool:
        """Answer the adoption-time B2 check without re-deriving the chunk."""
        if indices is None or indices is self._new_indices:
            return self._any_problem_rows
        return self._dataset().any_problem_rows(indices)

    def _dataset(self) -> Rl6ShardDataset:
        if self._closed:
            raise Rl6RunnerError("rl6_producer_chunk_closed",
                                 str(self._paths[:1]))
        if self._materialized is None:
            self._materialized = self._materialize()
        return self._materialized

    def __len__(self) -> int:
        return self._row_count

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._dataset(), name)

    def close(self) -> None:
        materialized, self._materialized = self._materialized, None
        self._closed = True
        if materialized is not None:
            materialized.close()


@dataclass
class Rl6LookaheadTicket:
    """One lookahead attempt: a running future, or why none was started.

    A skipped ticket is kept until the next loop iteration so the step that
    would have consumed it can report ``not_started`` and the time already
    spent selecting it.  A ticket with a future is the only thing the loop
    awaits; cancellation closes the produced snapshot in the run's ``finally``.
    """

    future: Future[Rl6PreparedIngest] | None = None
    reason: str | None = None
    select_ms: float = 0.0
    target_policy_version: int = 0
    min_policy_version: int = 0
    selected_pages: int = 0
    selected_rows: int = 0
    oldest_page_version: int = 0
    newest_page_version: int = 0

    @property
    def started(self) -> bool:
        return self.future is not None


def _prepare_ingest_task(source: Rl6LiveShardSource,
                         page_paths: Sequence[str], *,
                         decode: Callable[[Rl6PreparedIngest], None] | None = None,
                         on_decode_error: Callable[[Rl6PreparedIngest], None]
                         | None = None,
                         target_policy_version: int = 0,
                         min_policy_version: int = 0,
                         select_ms: float = 0.0,
                         selected_rows: int = 0
                         ) -> Rl6PreparedIngest:
    """Thread body: turn a prepare failure into data for the rank agreement.

    ``decode`` is the optional second producer stage.  It receives the prepared
    snapshot before it is published, so a page is still consumed only by the
    main thread's later ``adopt_prepared`` call.  A decode failure is carried on
    the same object and fails the rank-agreement barrier instead of hanging.
    """
    started = time.perf_counter()
    provenance = {
        "target_policy_version": int(target_policy_version),
        "min_policy_version": int(min_policy_version),
        "select_ms": float(select_ms),
        "selected_paths": tuple(str(path) for path in page_paths),
        "selected_rows": int(selected_rows),
    }
    try:
        prepared = source.prepare_ingest(page_paths, preselected=True)
    except BaseException as error:  # noqa: BLE001 - re-raised after agreement
        return Rl6PreparedIngest(error=error,
                                 elapsed_ms=(time.perf_counter() - started) * 1000.0,
                                 **provenance)
    prepared.elapsed_ms = (time.perf_counter() - started) * 1000.0
    for name, value in provenance.items():
        setattr(prepared, name, value)
    if decode is not None and prepared.error is None and prepared.dataset is not None:
        decode_started = time.perf_counter()
        try:
            decode(prepared)
        except BaseException as error:  # noqa: BLE001 - re-raised after agreement
            if on_decode_error is not None:
                with contextlib.suppress(BaseException):
                    on_decode_error(prepared)
            prepared.plan = None
            prepared.batches = None
            prepared.device_batches = None
            prepared.device_event = None
            prepared.error = error
        prepared.batch_decode_ms = (time.perf_counter() - decode_started) * 1000.0
    return prepared


class Rl6LiveShardSource:
    """Rescan a live shard directory and ingest only newly finalized pages.

    A page is finalized when its ``*.p1v3page``/``*.p1v3`` file and a parsable
    ``.rollout.json`` sidecar both exist.  Every ingest rebuilds the dataset over
    all known pages (so an episode that continues in the new page is assembled
    with its real successor) but returns only the rows of ``page_id``s that were
    never consumed before; the caller trains those new rows.  Page identity, not
    file name, is the dedupe key.
    """

    def __init__(self, root: str | os.PathLike[str], *,
                 vocabulary: Vocabulary,
                 advantage: Rl6AdvantageConfig | None = None,
                 model_config: Rl6ModelConfig | None = None,
                 bucket_spec: BucketSpec | None = None,
                 verify_pages: bool = True,
                 require_committed: bool = True,
                 min_new_rows: int = 1,
                 cleanup_consumed: bool = False) -> None:
        self.root = Path(root)
        self.vocabulary = vocabulary
        self.advantage = advantage or Rl6AdvantageConfig()
        self.model_config = model_config or Rl6ModelConfig.mfast_256()
        self.bucket_spec = bucket_spec or BucketSpec.common()
        self.verify_pages = bool(verify_pages)
        self.require_committed = bool(require_committed)
        self.min_new_rows = min_new_rows
        self.cleanup_consumed = bool(cleanup_consumed)
        self.dataset: Rl6ShardDataset | None = None
        self.consumed_page_ids: set[str] = set()
        self.poll_cycles = 0
        self._finalized: dict[str, Path] = {}
        # Keep the identity history for duplicate detection, but do not walk it
        # on every live poll. The pending index contains only unread pages.
        self._pending_paths: dict[Path, str] = {}
        self._page_row_counts: dict[Path, int] = {}
        self._page_policy_versions: dict[Path, int] = {}
        self._page_mtime_ns: dict[Path, int] = {}
        self._page_ids: dict[Path, str] = {}
        self._sidecar_cache: dict[Path, Rl6RolloutSidecar] = {}
        # Idle-time page cache: a page here has already been opened, CRC-checked,
        # frame-scanned and sidecar-verified, but is not consumed until a later
        # ingest adopts it.  It is bounded by cache_rows.
        self._cached_pages: dict[Path, ColumnarWirePage] = {}
        self._cached_sidecars: dict[Path, Rl6RolloutSidecar] = {}
        self._cached_rows = 0
        self._known_paths: set[Path] = set()
        self._consumed_paths: set[Path] = set()
        self._active_batch_paths: list[Path] = []
        self._retire_queue: list[Path] = []
        self._last_batch_paths: list[str] = []
        self.max_batch_rows: int = 0
        self.stale_pages_skipped: int = 0
        self.stale_rows_skipped: int = 0
        self.pages_cleaned: int = 0
        self.pages_cached = 0
        self.rows_cached = 0
        self.cache_hit_pages = 0
        self.cache_hit_rows = 0

    @property
    def pages_consumed(self) -> int:
        return len(self.consumed_page_ids)

    @property
    def page_paths(self) -> list[str]:
        """The finalized page list in deterministic ingest order (rank 0 view)."""
        return [str(path) for path in self._finalized.values()]

    @property
    def last_batch_paths(self) -> list[str]:
        """Only the incremental page paths ingested on the most recent refresh."""
        return list(self._last_batch_paths)

    def _scan(self) -> None:
        """Discover newly finalized pages with one ``os.scandir`` pass."""
        if not self.root.is_dir():
            return
        candidates: list[tuple[Path, int]] = []
        with os.scandir(self.root) as entries:
            for entry in entries:
                name = entry.name
                if not (name.endswith(".p1v3page") or name.endswith(".p1v3")):
                    continue
                path = Path(entry.path)
                if path in self._known_paths:
                    continue
                try:
                    is_file = entry.is_file()
                    mtime_ns = int(entry.stat().st_mtime_ns)
                except OSError:
                    continue
                if is_file:
                    candidates.append((path, mtime_ns))
        for path, mtime_ns in sorted(candidates, key=lambda item: item[0]):
            self._page_mtime_ns[path] = mtime_ns
            sidecar_path = _sidecar_for(path)
            if not sidecar_path.is_file():
                continue  # the emitter is still writing this page pair
            try:
                page_id, row_count, policy_version, parsed = (
                    Rl6RolloutSidecar.read_header_meta(sidecar_path))
            except Rl6RunnerError as error:
                if error.code in ("rl6_sidecar_unreadable", "rl6_corrupt_sidecar"):
                    continue  # a half-written sidecar is retried next poll
                raise
            if page_id in self._finalized:
                if self._finalized[page_id] != path:
                    raise Rl6RunnerError(
                        "rl6_duplicate_page_id",
                        f"{page_id}: {self._finalized[page_id]} "
                        f"and {path}")
                self._known_paths.add(path)
                continue
            self._finalized[page_id] = path
            if path not in self._consumed_paths:
                self._pending_paths[path] = page_id
            self._page_ids[path] = page_id
            self._page_row_counts[path] = row_count
            self._page_policy_versions[path] = policy_version
            if parsed is not None:
                self._sidecar_cache[path] = parsed
            self._known_paths.add(path)

    def _ensure_page_meta(self, paths: Sequence[Path]) -> None:
        """Fill policy version/mtime/page id for paths that arrived by broadcast.

        Rank 0 scanned and sorted these paths; a non-zero rank must re-derive the
        same ``(policy_version, mtime_ns, page_id)`` key to rebuild the identical
        page order.  Reading a <1 KiB binary header per new page is negligible.
        """
        for path in paths:
            if path not in self._page_mtime_ns:
                try:
                    self._page_mtime_ns[path] = int(path.stat().st_mtime_ns)
                except OSError:
                    self._page_mtime_ns[path] = 0
            if path in self._page_policy_versions and path in self._page_ids:
                continue
            try:
                page_id, row_count, policy_version, _parsed = (
                    Rl6RolloutSidecar.read_header_meta(_sidecar_for(path)))
            except Rl6RunnerError as error:
                if error.code in ("rl6_sidecar_unreadable", "rl6_corrupt_sidecar"):
                    continue
                raise
            self._page_ids[path] = page_id
            self._page_row_counts.setdefault(path, row_count)
            self._page_policy_versions[path] = policy_version

    def _page_sort_key(self, path: Path) -> tuple[int, int, str]:
        """Chronological order: policy version, then file mtime, then page id."""
        return (self._page_policy_versions.get(path, 0),
                self._page_mtime_ns.get(path, 0),
                self._page_ids.get(path, path.name))

    def _select_unconsumed_paths(
            self, page_paths: Sequence[str | os.PathLike[str]], *,
            min_policy_version: int = 0) -> list[Path]:
        """Filter, chronologically sort and cap the next ingest chunk.

        A single ``sorted(candidates)`` insert order put every ``inf0-*`` page
        before every ``inf1-*`` page, starving later workers until their pages
        aged past ``max_policy_lag``.  Ordering by the page's real policy
        version and mtime (with page id as the deterministic tie-break) keeps
        all workers progressing.  The function is pure with respect to dataset
        construction, so rank 0 can broadcast exactly this list before either
        rank opens a page.

        ``min_policy_version`` is a *selection* floor, never a consumption
        rule: pages below it are omitted from this chunk but stay pending, so a
        KL-skipped step (which does not advance the version) can still select
        them under its unchanged, real window.  The lookahead passes the floor
        implied by the next successful version; the synchronous fallback passes
        the observed floor and separately retires genuinely stale pages.
        """
        unconsumed: list[Path] = []
        seen: set[Path] = set()
        for raw in page_paths:
            path = Path(raw)
            if path in self._consumed_paths or path in seen:
                continue
            seen.add(path)
            unconsumed.append(path)
        if not unconsumed:
            return []
        self._ensure_page_meta(unconsumed)
        if min_policy_version > 0:
            # Keep below-floor pages pending: speculative selection must not
            # consume or evict a page the observed version may still admit.
            unconsumed = [
                path for path in unconsumed
                if self._page_policy_versions.get(path, 0) >= min_policy_version]
            if not unconsumed:
                return []
        unconsumed.sort(key=self._page_sort_key)
        if (self.min_new_rows > 1
                and all(path in self._page_row_counts for path in unconsumed)
                and sum(self._page_row_counts[path]
                        for path in unconsumed) < self.min_new_rows):
            return []
        # When a backlog accumulates (e.g. during startup), cap each ingest
        # chunk so rank 0 does not stall for dozens of seconds parsing 100+
        # pages in one go.  Always keep all pages together if max_batch_rows<=0.
        if (self.max_batch_rows > 0
                and all(path in self._page_row_counts for path in unconsumed)):
            selected: list[Path] = []
            total = 0
            limit = max(self.max_batch_rows, self.min_new_rows)
            for path in unconsumed:
                rows_in_page = self._page_row_counts[path]
                if selected:
                    if total >= limit:
                        break
                    # Once min_new_rows is met, stop BEFORE a page that would
                    # push this refresh past the step cap (avoids unnecessary
                    # dropped tail rows or a second stale step on one snapshot).
                    if total >= self.min_new_rows and total + rows_in_page > limit:
                        break
                selected.append(path)
                total += rows_in_page
            unconsumed = selected
        return unconsumed

    def select_next_paths(self, *, min_policy_version: int = 0) -> list[str]:
        """Scan and return the exact ordered page chunk the learner will ingest.

        The optional floor excludes already-too-old pages from this chunk only;
        it does not mark them consumed.  See ``_select_unconsumed_paths``.
        """
        self._scan()
        return [str(path) for path in self._select_unconsumed_paths(
            list(self._pending_paths), min_policy_version=min_policy_version)]

    def drop_stale_pages(self, min_policy_version: int, *,
                         scan: bool = True) -> tuple[int, int]:
        """Skip unconsumed pages whose policy_version is strictly older than threshold.

        ``scan=False`` retires already-known pages after an adoption, when the
        observed policy version makes the window final and a fresh directory
        scan would duplicate the lookahead's selection scan.
        """
        if min_policy_version <= 0:
            return 0, 0
        if scan:
            self._scan()
        skipped_pages = 0
        skipped_rows = 0
        for path, page_id in list(self._pending_paths.items()):
            version = self._page_policy_versions.get(path, 0)
            if version < min_policy_version:
                self._pending_paths.pop(path)
                self._consumed_paths.add(path)
                self.consumed_page_ids.add(page_id)
                self._sidecar_cache.pop(path, None)
                self._evict_cached_page(path)
                if self.cleanup_consumed:
                    self._retire_queue.append(path)
                skipped_pages += 1
                skipped_rows += self._page_row_counts.get(path, 0)
        self.stale_pages_skipped += skipped_pages
        self.stale_rows_skipped += skipped_rows
        return skipped_pages, skipped_rows

    def fast_forward_backlog(self, keep_rows: int) -> tuple[int, int]:
        """Drop oldest pre-window backlog pages so only the freshest ``keep_rows`` remain."""
        if keep_rows <= 0:
            return 0, 0
        self._scan()
        unconsumed = list(self._pending_paths.items())
        self._ensure_page_meta([path for path, _ in unconsumed])
        # Oldest-first chronological order, never the alphabetical worker-name
        # insert order that starved inf1/inf2/inf3 pages.
        unconsumed.sort(key=lambda item: self._page_sort_key(item[0]))
        total = sum(self._page_row_counts.get(path, 0) for path, _ in unconsumed)
        if total <= keep_rows:
            return 0, 0
        kept_rows = 0
        keep_from = len(unconsumed)
        for index in range(len(unconsumed) - 1, -1, -1):
            kept_rows += self._page_row_counts.get(unconsumed[index][0], 0)
            keep_from = index
            if kept_rows >= keep_rows:
                break
        skipped_pages = 0
        skipped_rows = 0
        for path, page_id in unconsumed[:keep_from]:
            self._pending_paths.pop(path)
            self._consumed_paths.add(path)
            self.consumed_page_ids.add(page_id)
            self._sidecar_cache.pop(path, None)
            self._evict_cached_page(path)
            if self.cleanup_consumed:
                self._retire_queue.append(path)
            skipped_pages += 1
            skipped_rows += self._page_row_counts.get(path, 0)
        self.stale_pages_skipped += skipped_pages
        self.stale_rows_skipped += skipped_rows
        return skipped_pages, skipped_rows

    def unlink_retired(self) -> int:
        """Unlink already-closed pages and sidecars queued for cleanup (rank 0 only)."""
        if not self.cleanup_consumed or not self._retire_queue:
            return 0
        removed = 0
        pending = self._retire_queue
        self._retire_queue = []
        for path in pending:
            self._evict_cached_page(path)
            sidecars = {
                _sidecar_for(path),
                Path(f"{path}.rollout.bin"),
                Path(f"{path}.rollout.json"),
            }
            for candidate in (path, *sidecars):
                with contextlib.suppress(OSError):
                    candidate.unlink(missing_ok=True)
            self._page_row_counts.pop(path, None)
            self._page_policy_versions.pop(path, None)
            self._page_mtime_ns.pop(path, None)
            self._page_ids.pop(path, None)
            removed += 1
        self.pages_cleaned += removed
        return removed

    def _evict_cached_page(self, path: Path) -> None:
        page = self._cached_pages.pop(path, None)
        self._cached_sidecars.pop(path, None)
        if page is not None:
            self._cached_rows = max(0, self._cached_rows - page.row_count)
            with contextlib.suppress(BufferError):
                page.close()

    def clear_page_cache(self) -> None:
        """Close every idle-cached page (never touches the adopted dataset)."""
        for path in list(self._cached_pages):
            self._evict_cached_page(path)
        self._cached_sidecars.clear()
        self._cached_rows = 0

    def warm_page_cache(self, page_paths: Sequence[str | os.PathLike[str]] | None = None,
                        *, max_rows: int, min_policy_version: int = 0
                        ) -> tuple[int, int]:
        """Open/verify pages during idle time so ingest is derivation-only.

        This is not path selection: it only takes pages that are not consumed,
        in chronological order, and stops before ``max_rows``.  A DDP non-zero
        rank warms the exact rank-0 hint list; rank 0 remains the sole authority
        for which cached pages are actually ingested. Peers also release
        mappings below the agreed freshness window even when those pages are
        no longer in rank 0's hints.
        """
        if min_policy_version > 0:
            for path in list(self._cached_pages):
                if self._page_policy_versions.get(path, 0) < min_policy_version:
                    self._evict_cached_page(path)
        if max_rows <= 0 or self._cached_rows >= max_rows:
            return 0, self._cached_rows
        if page_paths is None:
            self._scan()
            candidates = [path for path in self._pending_paths
                          if path not in self._cached_pages]
        else:
            candidates = []
            seen: set[Path] = set()
            for raw in page_paths:
                path = Path(raw)
                if (path in self._consumed_paths or path in seen
                        or path in self._cached_pages):
                    continue
                seen.add(path)
                candidates.append(path)
        if not candidates:
            return 0, self._cached_rows
        self._ensure_page_meta(candidates)
        candidates.sort(key=self._page_sort_key)
        warmed = 0
        for path in candidates:
            if self._cached_rows >= max_rows:
                break
            rows = self._page_row_counts.get(path, 0)
            if rows <= 0 or self._page_policy_versions.get(path, 0) < min_policy_version:
                continue
            if self._cached_rows + rows > max_rows and warmed > 0:
                break
            page: ColumnarWirePage | None = None
            try:
                page = open_page(path, check_rows=False)
                sidecar = (self._sidecar_cache.get(path)
                           or Rl6RolloutSidecar.from_path(_sidecar_for(path)))
                page.verify(vocabulary=self.vocabulary, full=False,
                            check_crc=False)
            except Rl6RunnerError as error:
                if page is not None:
                    page.close()
                if error.code in ("rl6_sidecar_unreadable",
                                  "rl6_corrupt_sidecar"):
                    continue
                raise
            except BaseException:
                if page is not None:
                    page.close()
                raise
            self._cached_pages[path] = page
            self._cached_sidecars[path] = sidecar
            self._cached_rows += page.row_count
            self.pages_cached += 1
            self.rows_cached += page.row_count
            warmed += 1
        return warmed, self._cached_rows

    def cache_candidates(self, max_rows: int) -> list[str]:
        """Rank-0 hint: chronological unconsumed page paths up to ``max_rows``.

        Already-cached paths stay in the hint so a non-zero rank that missed an
        earlier poll can catch up; its own ``warm_page_cache`` skips them.
        """
        if max_rows <= 0:
            return []
        self._scan()
        candidates = list(self._pending_paths)
        self._ensure_page_meta(candidates)
        candidates.sort(key=self._page_sort_key)
        selected: list[str] = []
        total = 0
        for path in candidates:
            rows = self._page_row_counts.get(path, 0)
            if rows <= 0:
                continue
            if total + rows > max_rows and selected:
                break
            selected.append(str(path))
            total += rows
        return selected

    def _materialize_ingest(
            self, unconsumed: Sequence[Path]
            ) -> tuple[Rl6ShardDataset, list[int], list[str]] | None:
        """Open/verify/derive one new-page chunk without publishing it."""
        if not unconsumed:
            return None
        preloaded = {path: self._sidecar_cache[path] for path in unconsumed
                     if path in self._sidecar_cache}
        preloaded_pages: dict[Path, ColumnarWirePage] = {}
        for path in unconsumed:
            page = self._cached_pages.pop(path, None)
            if page is None:
                continue
            preloaded_pages[path] = page
            self._cached_rows = max(0, self._cached_rows - page.row_count)
            self.cache_hit_pages += 1
            self.cache_hit_rows += page.row_count
            sidecar = self._cached_sidecars.pop(path, None)
            if sidecar is not None:
                preloaded[path] = sidecar
        try:
            dataset = Rl6ShardDataset(
                unconsumed, vocabulary=self.vocabulary,
                preloaded_sidecars=preloaded or None,
                preloaded_pages=preloaded_pages or None,
                model_config=self.model_config, bucket_spec=self.bucket_spec,
                advantage=self.advantage, verify_pages=self.verify_pages,
                require_committed=self.require_committed)
        except Rl6RunnerError as error:
            for page in preloaded_pages.values():
                with contextlib.suppress(BufferError):
                    page.close()
            # A segment whose successor page has not landed yet is not a bogus
            # trajectory: leave it unconsumed and retry after the next poll.
            if error.code in ("rl6_uncommitted_synthetic_row",
                              "rl6_bootstrap_requires_successor",
                              "rl6_nonterminal_trajectory_requires_boundary",
                              "rl6_empty_dataset"):
                return None
            raise
        except BaseException:
            for page in preloaded_pages.values():
                with contextlib.suppress(BufferError):
                    page.close()
            raise
        new_ids = [page_id for page_id in dataset.page_ids
                   if page_id not in self.consumed_page_ids]
        new_indices = dataset.indices_for_page_ids(set(new_ids))
        if len(new_indices) < self.min_new_rows:
            dataset.close()
            return None
        return dataset, new_indices, new_ids

    def _commit_ingest(self, dataset: Rl6ShardDataset,
                       unconsumed: Sequence[Path], new_ids: Sequence[str],
                       new_indices: list[int]
                       ) -> tuple[Rl6ShardDataset, list[int]]:
        """Publish a materialized chunk and close the previous snapshot.

        Only the main loop calls this, after the current update and batch
        collection are finished; a lookahead snapshot may therefore hold its
        pages open while the previous dataset is still the live one.
        """
        previous = self.dataset
        self.dataset = dataset
        self._consumed_paths.update(unconsumed)
        for path in unconsumed:
            self._pending_paths.pop(path, None)
            self._sidecar_cache.pop(path, None)
        if self.cleanup_consumed and self._active_batch_paths:
            self._retire_queue.extend(self._active_batch_paths)
        self._active_batch_paths = list(unconsumed)
        self._last_batch_paths = [str(path) for path in unconsumed]
        self.consumed_page_ids.update(new_ids)
        if previous is not None:
            previous.close()
        return dataset, new_indices

    def _ingest_paths(self, page_paths: Sequence[str | os.PathLike[str]], *,
                      preselected: bool = False
                      ) -> tuple[Rl6ShardDataset | None, list[int]]:
        """Incrementally ingest only unconsumed pages in ``O(new_pages)`` time.

        Every live page emitted by ``Rl6InferenceRuntime`` is self-contained
        (terminal or anchored to its real step ``t+1`` successor), so opening
        only unconsumed pages keeps scan/SHA-256/FD overhead ``O(batch)`` over
        multi-hour runs.  If an older unanchored segment page lands before its
        successor page, it stays unconsumed until the successor arrives and
        both are assembled together.
        """
        if preselected:
            unconsumed = []
            seen: set[Path] = set()
            for raw in page_paths:
                path = Path(raw)
                if path in self._consumed_paths or path in seen:
                    continue
                seen.add(path)
                unconsumed.append(path)
        else:
            unconsumed = self._select_unconsumed_paths(page_paths)
        if not unconsumed:
            self._last_batch_paths = []
            return self.dataset, []
        built = self._materialize_ingest(unconsumed)
        if built is None:
            self._last_batch_paths = []
            return self.dataset, []
        dataset, new_indices, new_ids = built
        return self._commit_ingest(dataset, unconsumed, new_ids, new_indices)

    def prepare_ingest(self, page_paths: Sequence[str | os.PathLike[str]], *,
                       preselected: bool = True
                       ) -> Rl6PreparedIngest:
        """Build the next page chunk without consuming it or closing the current
        dataset.  Safe to run in one bounded background thread while the main
        thread is inside ``step_ppo``; it only reads source metadata.

        Rank-0 selection is still the sole authority: non-zero ranks receive
        its exact path list and call this with ``preselected=True``.  Header
        metadata is re-read on every rank so the later freshness/membership
        check is local and deterministic.
        """
        self.poll_cycles += 1
        if preselected:
            unconsumed: list[Path] = []
            seen: set[Path] = set()
            for raw in page_paths:
                path = Path(raw)
                if path in self._consumed_paths or path in seen:
                    continue
                seen.add(path)
                unconsumed.append(path)
        else:
            unconsumed = self._select_unconsumed_paths(page_paths)
        if not unconsumed:
            return Rl6PreparedIngest()
        self._ensure_page_meta(unconsumed)
        built = self._materialize_ingest(unconsumed)
        if built is None:
            return Rl6PreparedIngest()
        dataset, new_indices, new_ids = built
        return Rl6PreparedIngest(
            dataset=dataset,
            new_indices=new_indices,
            page_paths=tuple(unconsumed),
            new_page_ids=tuple(new_ids))

    def producer_chunk(self, *, page_paths: Sequence[str | os.PathLike[str]],
                       page_ids: Sequence[str], new_indices: Sequence[int],
                       advantage_stats: Mapping[str, Any],
                       any_problem_rows: bool) -> _Rl6ProducerChunk:
        """Wrap child-derived chunk metadata without opening any page here.

        The returned handle is adopted exactly like ``prepare_ingest``'s
        dataset; ``_commit_ingest`` owns its close.  Materialization, if ever
        needed, uses this source's frozen constructor arguments so the rows are
        the same bytes the child derived.
        """
        paths = tuple(Path(path) for path in page_paths)

        def materialize() -> Rl6ShardDataset:
            return Rl6ShardDataset(
                paths, vocabulary=self.vocabulary, advantage=self.advantage,
                model_config=self.model_config, bucket_spec=self.bucket_spec,
                verify_pages=self.verify_pages,
                require_committed=self.require_committed)

        return _Rl6ProducerChunk(
            page_paths=paths, page_ids=page_ids, new_indices=new_indices,
            advantage_stats=advantage_stats,
            any_problem_rows=any_problem_rows, materialize=materialize)

    def adopt_prepared(self, prepared: Rl6PreparedIngest, *,
                       min_policy_version: int = 0,
                       diagnostics: dict[str, Any] | None = None
                       ) -> tuple[Rl6ShardDataset | None, list[int]]:
        """Publish a lookahead chunk after rechecking membership and freshness.

        The check is deterministic on every rank: all ranks received the same
        rank-0 path list and read the same <1 KiB sidecar headers.  If any page
        was consumed elsewhere or is older than the current lag window, the
        whole prepared snapshot is dropped and the next poll re-selects; no
        partially-consumed snapshot can reach DDP.

        ``diagnostics`` receives the observed outcome (``adopted``,
        ``stale_window``, ``already_consumed``, ``empty_prepare`` or ``error``)
        plus the oldest prepared version.  It never changes the decision.
        """
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update({
                "status": "rejected", "reason": None,
                "min_policy_version": int(min_policy_version),
                "selected_pages": len(prepared.page_paths),
                "oldest_page_version": (
                    min((self._page_policy_versions.get(path, 0)
                         for path in prepared.page_paths), default=0)),
                "new_rows": 0,
            })
        if prepared.error is not None:
            if diagnostics is not None:
                diagnostics.update(reason="prepare_error",
                                   error=repr(prepared.error))
            raise prepared.error
        if prepared.dataset is None:
            if diagnostics is not None:
                diagnostics["reason"] = "empty_prepare"
            self._last_batch_paths = []
            return self.dataset, []
        if prepared.min_policy_version > min_policy_version:
            # A skipped optimizer step can leave an older page eligible. Both
            # ranks must reselect from the observed window before consuming a
            # single page, even when the speculative chunk is itself fresh.
            prepared.dataset.close()
            self._last_batch_paths = []
            if diagnostics is not None:
                diagnostics["reason"] = "window_not_advanced"
            return self.dataset, []
        if min_policy_version > 0:
            stale = [path for path in prepared.page_paths
                     if self._page_policy_versions.get(path, 0)
                     < min_policy_version]
            if stale:
                prepared.dataset.close()
                skipped_pages, skipped_rows = self.drop_stale_pages(
                    min_policy_version)
                if diagnostics is not None:
                    diagnostics.update(
                        reason="stale_window",
                        stale_pages=len(stale),
                        dropped_pages=skipped_pages,
                        dropped_rows=skipped_rows)
                self._last_batch_paths = []
                return self.dataset, []
        if any(path in self._consumed_paths for path in prepared.page_paths):
            prepared.dataset.close()
            if diagnostics is not None:
                diagnostics["reason"] = "already_consumed"
            self._last_batch_paths = []
            return self.dataset, []
        if (isinstance(prepared.dataset, _Rl6ProducerChunk)
                and self.consumed_page_ids.intersection(prepared.new_page_ids)):
            # The child only ever opens the exact unconsumed path list rank 0
            # selected, so its ``new_indices`` is the whole chunk.  A page id
            # already consumed under another path would make that assumption
            # false; fail the snapshot closed instead of training it twice.
            prepared.dataset.close()
            if diagnostics is not None:
                diagnostics["reason"] = "already_consumed"
            self._last_batch_paths = []
            return self.dataset, []
        dataset, new_indices = self._commit_ingest(
            prepared.dataset, prepared.page_paths, prepared.new_page_ids,
            prepared.new_indices)
        if diagnostics is not None:
            diagnostics.update(status="adopted", reason="adopted",
                               new_rows=len(new_indices))
        return dataset, new_indices

    def refresh(self) -> tuple[Rl6ShardDataset | None, list[int]]:
        """One scan; returns ``(dataset, new_row_indices)`` (``[]`` = nothing new)."""
        self.poll_cycles += 1
        # Single rank uses the exact rank-0 selector and the same ingest call a
        # non-zero DDP rank runs, so the two paths can never pick different
        # pages or a different cap.
        return self._ingest_paths(self.select_next_paths(), preselected=True)

    def ingest(self, page_paths: Sequence[str | os.PathLike[str]], *,
               preselected: bool = False
               ) -> tuple[Rl6ShardDataset | None, list[int]]:
        """Ingest rank 0's broadcast page list on a non-zero rank (no local scan)."""
        self.poll_cycles += 1
        return self._ingest_paths(page_paths, preselected=preselected)

    def close(self) -> None:
        """Release the idle page cache and the reusable page-load pool.

        The published ``dataset`` snapshot stays alive: a caller may still read
        its ``_pages``/``advantage_stats`` after the run, and the pre-R18+
        shutdown contract never closed it from here either.
        """
        self.clear_page_cache()
        close_page_loader_pool()


# ---------------------------------------------------------------------------
# live trainer


def rl6_warmup_shapes(*, short_scenes: bool = False,
                      action_bucket_8: bool = False) -> list[tuple[int, int]]:
    """The bounded hot-shape set compiled before the live timer starts.

    Ten shapes, not the 18-shape Cartesian product: the six R11 shapes, the
    two R11 live misses (48x32, 64x64), and R12's two observed misses
    (64x32, 96x64).  Anything else is not compiled on demand: the live trainer
    routes an unprepared (scene, action) shape to the raw eager forward, so a
    new production combination can never trigger a ~23 s Dynamo recompile in
    the timed window.  Adding a shape here is therefore a deliberate startup
    cost, and this list is the one place to do it.
    """
    shapes = [
        (48, 16), (64, 16), (96, 16), (128, 16),
        (96, 32), (128, 32),
        (48, 32), (64, 64),
        (64, 32), (96, 64),
    ]
    if short_scenes:
        shapes += [(31, 16), (31, 32)]
    if action_bucket_8:
        shapes += [(31, 8), (48, 8), (96, 8)] if short_scenes else [(48, 8), (96, 8)]
    return shapes


# Under ``short_scenes`` every 31/48/64/96 scene bucket crossed with the 16/32
# action buckets is reachable by the live router.  This set is the completeness
# contract ``warmup_compile`` checks before paying the capture cost.
RL6_SHORT_SCENE_WARMUP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    (scene, action)
    for scene in (31, 48, 64, 96)
    for action in (16, 32)
)


RL6_ACTION8_WARMUP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    ((31, 8), (48, 8), (96, 8))
)


def rl6_missing_warmup_shapes(shapes: Sequence[tuple[int, int]],
                              *, action_bucket_8: bool = False
                              ) -> list[tuple[int, int]]:
    """The reachable short-scene shapes absent from ``shapes`` (stable order)."""
    present = {(int(scene), int(action)) for scene, action in shapes}
    required = set(RL6_SHORT_SCENE_WARMUP_SHAPES)
    if action_bucket_8:
        required |= set(RL6_ACTION8_WARMUP_SHAPES)
    return sorted(required - present)


class _CompiledShapeRouter:
    """Route warmed static shapes to ``torch.compile``; send every other valid
    shape to the raw eager forward.

    ``torch.compile(dynamic=False)`` treats a new ``(scene, action)`` tensor
    shape as a recompile.  The production bucket set is bounded but its
    realised combinations are not: R11 saw 48x32/64x64 and R12 saw 64x32/96x64
    only after launch.  Warming every Cartesian combination would pay 18
    compile allocations; a router keeps the ten warmed graphs and makes an
    unseen combination a one-step eager fallback instead of a timing hazard.

    The router only replaces the module's ``_compiled_call_impl``.  The eager
    callable is the same ``_call_impl`` the compiled wrapper wraps, so both
    routes keep module hooks, DDP's reducer/no_sync path, the optimizer and
    the strict-FP32 score head untouched.  Counters are cumulative; the live
    loop reports per-step deltas plus a run total.
    """

    def __init__(self, compiled_call: Callable[..., Any],
                 eager_call: Callable[..., Any],
                 shapes: Sequence[tuple[int, int]], *,
                 rows: int | None = None) -> None:
        self._compiled = compiled_call
        self._eager = eager_call
        self.shapes: frozenset[tuple[int, int]] = frozenset(shapes)
        self.rows = (int(rows) if rows is not None else None)
        self.compiled_batches = 0
        self.rare_batches = 0
        self.rare_rows = 0
        self.rare_shapes: dict[str, int] = {}

    def set_shapes(self, shapes: Sequence[tuple[int, int]], *,
                   rows: int | None = None) -> None:
        self.shapes = frozenset((int(scene), int(action))
                                for scene, action in shapes)
        self.rows = int(rows) if rows is not None else self.rows

    @staticmethod
    def _shape(batch: Any) -> tuple[int, int, int] | None:
        try:
            return (int(batch.entity_kind.shape[0]),
                    int(batch.entity_kind.shape[1]),
                    int(batch.action_kind.shape[1]))
        except (AttributeError, IndexError, TypeError):
            return None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        batch = args[0] if args else kwargs.get("batch")
        shape = self._shape(batch)
        warm = (shape is not None and shape[1:] in self.shapes
                and (self.rows is None or shape[0] == self.rows))
        if warm:
            self.compiled_batches += 1
            return self._compiled(*args, **kwargs)
        self.rare_batches += 1
        self.rare_rows += shape[0] if shape is not None else 0
        key = (f"{shape[0]}x{shape[1]}x{shape[2]}"
               if shape is not None else "unknown")
        self.rare_shapes[key] = self.rare_shapes.get(key, 0) + 1
        return self._eager(*args, **kwargs)


@dataclass(frozen=True)
class Rl6LiveConfig:
    """One live RL6 run: architecture, recipe, device and publication policy."""

    model_arch: str = "mfast_256"
    train: Rl6TrainConfig = field(default_factory=Rl6TrainConfig)
    device: str = "cpu"
    seed: int = 1
    world_size: int = 1
    rank: int = 0
    backend: str | None = None
    publish_dir: str | None = None
    # Optional persistent full-checkpoint root.  Hot-weights publish_dir may be
    # /dev/shm; every scheduled milestone is also written here for NFS recovery.
    milestone_dir: str | None = None
    keep_recent: int = 5
    milestone_every: int = 0
    publish_every: int = 1
    advantage: Rl6AdvantageConfig = field(default_factory=Rl6AdvantageConfig)
    problem_replay_weight: float = 2.0
    sync_timing: bool = True
    threads: int = 0
    # Production throughput knobs.  Every default preserves the previous
    # correctness-first path so existing unit tests stay bit-for-bit identical.
    compile_model: bool = False
    grad_accum_steps: int = 1
    ppo_epochs: int = 1
    freeze_text_encoder: bool = False
    async_publish: bool = True
    prefetch_workers: int = 0
    pin_memory: bool = False
    tight_buckets: bool = False
    max_policy_lag: int = 0
    bf16_allreduce: bool = True
    cleanup_consumed_shards: bool = False
    # Queue the lookahead step's pinned H2D copies on a side CUDA stream while
    # the current update runs.  CUDA-only; a CPU run, a missing pin, or a
    # stream/OOM failure falls back to the normal ``step_ppo`` copy path.
    prefetch_h2d: bool = False
    short_scenes: bool = False
    # ``torch.compile`` mode forwarded to ``enable_torch_compile``.  The default
    # keeps every frozen R18 graph; max-autotune is an explicit Friday
    # calibration choice (slow first call, best steady kernels).
    compile_mode: str = "default"
    # Offload page open/derive/pack to one long-lived spawned CPU process whose
    # only job is producing dense microbatches through a shared-memory ring.
    # Off by default: every existing path keeps its exact in-process behaviour.
    learner_cpu_producer: bool = False
    # RL6 R20 zero-re-decode SHM ingestion.  When set the live loop reads
    # immutable chunk descriptors straight from the native gateway's SHM region
    # (no page files, no second wire decode).  ``action_bucket_8`` adds the
    # (31,8)/(48,8)/(96,8) shapes and the six-tier learner grouping.
    shm_name: str | None = None
    action_bucket_8: bool = False
    # B4 soft-cooling fork controls: warm-start both online weights and EMA
    # from the restored checkpoint's EMA, and optionally reset AdamW moments
    # while anchoring LR warmup at the fork step.
    init_from_ema: bool = False
    reset_optimizer: bool = False

    def __post_init__(self) -> None:
        if self.model_arch not in RL6_MODEL_ARCHES:
            raise Rl6RunnerError("rl6_unknown_model_arch", repr(self.model_arch))
        if not isinstance(self.train, Rl6TrainConfig):
            raise Rl6RunnerError("rl6_live_config_requires_a_train_config")
        if self.device not in ("cpu", "cuda", "mps"):
            raise Rl6RunnerError("rl6_invalid_device", repr(self.device))
        if type(self.seed) is not int:
            raise Rl6RunnerError("rl6_invalid_seed")
        if type(self.world_size) is not int or self.world_size < 1:
            raise Rl6RunnerError("rl6_invalid_world_size")
        if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
            raise Rl6RunnerError("rl6_invalid_rank")
        if type(self.publish_every) is not int or self.publish_every < 1:
            raise Rl6RunnerError("rl6_invalid_publish_every")
        if self.milestone_dir is not None and not isinstance(self.milestone_dir, str):
            raise Rl6RunnerError("rl6_invalid_milestone_dir", repr(self.milestone_dir))
        if type(self.threads) is not int or not 0 <= self.threads <= 1024:
            raise Rl6RunnerError("rl6_invalid_threads")
        if self.problem_replay_weight <= 0:
            raise Rl6RunnerError("rl6_invalid_problem_replay_weight")
        if type(self.grad_accum_steps) is not int or self.grad_accum_steps < 1:
            raise Rl6RunnerError("rl6_invalid_grad_accum_steps",
                                 repr(self.grad_accum_steps))
        if type(self.ppo_epochs) is not int or not 1 <= self.ppo_epochs <= 16:
            raise Rl6RunnerError("rl6_invalid_ppo_epochs", repr(self.ppo_epochs))
        if type(self.prefetch_workers) is not int or not 0 <= self.prefetch_workers <= 16:
            raise Rl6RunnerError("rl6_invalid_prefetch_workers",
                                 repr(self.prefetch_workers))
        if type(self.max_policy_lag) is not int or self.max_policy_lag < 0:
            raise Rl6RunnerError("rl6_invalid_max_policy_lag",
                                 repr(self.max_policy_lag))
        for name in ("compile_model", "freeze_text_encoder", "async_publish",
                     "pin_memory", "prefetch_h2d", "tight_buckets", "short_scenes",
                     "bf16_allreduce", "cleanup_consumed_shards",
                     "learner_cpu_producer", "action_bucket_8",
                     "init_from_ema", "reset_optimizer"):
            if not isinstance(getattr(self, name), bool):
                raise Rl6RunnerError(f"rl6_invalid_{name}", repr(getattr(self, name)))
        if self.shm_name is not None and (
                not isinstance(self.shm_name, str) or not self.shm_name.strip()):
            raise Rl6RunnerError("rl6_invalid_shm_name", repr(self.shm_name))
        if self.compile_mode not in _RL6_COMPILE_MODES:
            raise Rl6RunnerError("rl6_invalid_compile_mode", repr(self.compile_mode))
        if self.short_scenes and not self.tight_buckets:
            raise Rl6RunnerError("rl6_short_scenes_requires_tight_buckets")


def rl6_bucket_spec_for_config(config: Rl6LiveConfig) -> BucketSpec:
    """The exact BucketSpec a live config asks for (action-8 aware)."""
    if not config.tight_buckets:
        return BucketSpec.common()
    scene = ((31, 48, 64, 96, 128, 192, 256) if config.short_scenes
             else (48, 64, 96, 128, 192, 256))
    action = ((8, 16, 32, 64) if config.action_bucket_8
              else (16, 32, 64))
    return BucketSpec(scene=scene, action=action)


def _ddp_view_class(model_class: type[torch.nn.Module]) -> type[torch.nn.Module]:
    """A DDP wrapper that also satisfies ``isinstance(model, Rl6MFast)``.

    ``rl6_ppo_step``/``rl6_distill_step`` type-check their model so a caller
    cannot pass a scalar-value model by mistake.  The wrapper is still the real
    ``DistributedDataParallel`` object (same instances, same reducer, same
    ``forward``); only its class chain gains the frozen model class so the two
    loss owners accept it.  DDP's own ``__getattr__`` only serves its registered
    parameters/buffers/modules, so the view adds the missing fallback to
    ``self.module``: every Rl6MFast attribute then resolves against the same
    weights the reducer owns.
    """

    def __getattr__(self: torch.nn.Module, name: str) -> Any:
        try:
            return cast(Any, DistributedDataParallel.__getattr__)(self, name)
        except AttributeError:
            module = self.__dict__.get("_modules", {}).get("module")
            if module is not None:
                return getattr(module, name)
            raise

    return type(f"Rl6Ddp{model_class.__name__}", (DistributedDataParallel, model_class),
                {"__getattr__": __getattr__})


# ---------------------------------------------------------------------------
# Spawned CPU producer: page open/derive/pack in a CUDA-free process
# ---------------------------------------------------------------------------

_CPU_PRODUCER_BATCH_FIELDS = tuple(field_.name for field_ in fields(Rl6GpuBatch))
_CPU_PRODUCER_TARGET_FIELDS = tuple(field_.name for field_ in fields(Rl6PpoTargets))
_CPU_PRODUCER_TEXT_SLACK_BYTES = 4 * 1024 * 1024


def _cpu_producer_slot_bytes(microbatch: int, max_scene: int, max_action: int) -> int:
    """Conservative per-slot capacity for the dense microbatch + targets.

    The layout is derived from the model's real field widths; the 4 MiB text
    slack covers ordinary unknown-definition rows, and a genuinely larger batch
    fails with one explicit code instead of silently truncating.
    """
    per_row = (max_scene * 200 + max_action * 128 + 1024)
    raw = max(1, int(microbatch)) * per_row + _CPU_PRODUCER_TEXT_SLACK_BYTES
    return int(math.ceil(raw / (1024 * 1024)) * 1024 * 1024)


def _cpu_producer_numpy(tensor: Tensor) -> np.ndarray:
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    return tensor.detach().contiguous().numpy()


def _cpu_producer_align(offset: int) -> int:
    return int(math.ceil(offset / _CPU_PRODUCER_ALIGN) * _CPU_PRODUCER_ALIGN)


def _cpu_producer_write_tensor(segment: shared_memory.SharedMemory, offset: int,
                               tensor: Tensor) -> tuple[dict[str, Any], int]:
    array = _cpu_producer_numpy(tensor)
    offset = _cpu_producer_align(offset)
    nbytes = int(array.nbytes)
    if offset + nbytes > len(segment.buf):
        raise Rl6RunnerError(
            "rl6_cpu_producer_slot_overflow",
            f"{offset + nbytes} > {len(segment.buf)}")
    if nbytes:
        destination = np.frombuffer(
            segment.buf, dtype=array.dtype, count=array.size, offset=offset
        ).reshape(array.shape)
        np.copyto(destination, array)
    return ({
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "offset": offset,
        "nbytes": nbytes,
    }, offset + nbytes)


def _cpu_producer_read_tensor(segment: shared_memory.SharedMemory,
                              meta: Mapping[str, Any]) -> Tensor:
    dtype = np.dtype(str(meta["dtype"]))
    shape = tuple(int(value) for value in meta["shape"])
    count = int(np.prod(shape)) if shape else 1
    view = np.frombuffer(segment.buf, dtype=dtype, count=count,
                         offset=int(meta["offset"])).reshape(shape)
    return torch.from_numpy(view)


def _cpu_producer_encode_batch(segment: shared_memory.SharedMemory, *,
                               job_id: int, slot_id: int,
                               prepared: Rl6TrainingBatch) -> dict[str, Any]:
    offset = 0
    batch_meta: dict[str, Any] = {}
    for name in _CPU_PRODUCER_BATCH_FIELDS:
        value = getattr(prepared.batch, name)
        if value is not None:
            batch_meta[name], offset = _cpu_producer_write_tensor(
                segment, offset, value)
    target_meta: dict[str, Any] = {}
    for name in _CPU_PRODUCER_TARGET_FIELDS:
        value = getattr(prepared.targets, name)
        if value is not None:
            target_meta[name], offset = _cpu_producer_write_tensor(
                segment, offset, value)
    return {
        "schema": _CPU_PRODUCER_SCHEMA,
        "job_id": int(job_id),
        "slot_id": int(slot_id),
        "rows": int(prepared.rows),
        "scene_len": int(prepared.batch.scene_len),
        "action_len": int(prepared.batch.action_len),
        "decode_ms": float(prepared.decode_ms),
        "page_ids": list(prepared.page_ids),
        "batch": batch_meta,
        "targets": target_meta,
        "nbytes": offset,
    }


def _cpu_producer_decode_batch(segment: shared_memory.SharedMemory,
                               meta: Mapping[str, Any],
                               pool: _LearnerPinnedPool | None) -> Rl6TrainingBatch:
    """Reconstruct one shm-backed batch and copy it into pinned/owned storage."""
    batch_tensors = {name: _cpu_producer_read_tensor(segment, field_meta)
                     for name, field_meta in meta["batch"].items()}
    target_tensors = {name: _cpu_producer_read_tensor(segment, field_meta)
                      for name, field_meta in meta["targets"].items()}
    prepared = Rl6TrainingBatch(
        batch=Rl6GpuBatch(**{
            name: batch_tensors.get(name)
            for name in _CPU_PRODUCER_BATCH_FIELDS}),
        targets=Rl6PpoTargets(**{
            name: target_tensors.get(name)
            for name in _CPU_PRODUCER_TARGET_FIELDS}),
        rows=int(meta["rows"]),
        decode_ms=float(meta["decode_ms"]),
        page_ids=tuple(meta["page_ids"]))
    if torch.cuda.is_available():
        # Fills a reusable pinned slot, or falls back to per-tensor pinning.
        return _pin_training_batch(prepared, pool=pool)
    # No CUDA: the shared-memory ring is reused immediately, so detach with an
    # ordinary clone (exact values, independent storage).
    batch = replace(prepared.batch, **{
        name: (None if value is None else value.clone())
        for name, value in prepared.batch.__dict__.items()})
    targets = replace(prepared.targets, **{
        name: (None if value is None else value.clone())
        for name, value in ((field_.name, getattr(prepared.targets, field_.name))
                            for field_ in fields(prepared.targets))})
    return replace(prepared, batch=batch, targets=targets)


class _ProducerStopped(Exception):
    """Internal sentinel: the parent asked the CPU producer to exit."""


def _rl6_cpu_producer_main(requests: Any, replies: Any,
                           init: Mapping[str, Any]) -> None:  # pragma: no cover - child
    """Long-lived spawned CPU producer; never initializes CUDA.

    The child owns the complete CPU pipeline for a producer-backed lookahead:
    it opens and derives the chunk once, computes the exact live plan (the same
    :func:`_live_step_grouping` the trainer uses), decodes all microbatches on a
    persistent thread pool, and writes dense arrays into the parent-created
    shared-memory ring.  The queues carry compact descriptors only.
    """
    import traceback

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    segments: list[shared_memory.SharedMemory] = []
    dataset: Rl6ShardDataset | None = None
    dataset_paths: tuple[str, ...] | None = None
    decode_pool = ThreadPoolExecutor(
        max_workers=int(init.get("decode_workers", _CPU_PRODUCER_DECODE_WORKERS)),
        thread_name_prefix="rl6-cpu-decode")
    try:
        import torch as _torch

        _torch.set_num_threads(1)
        from stpd.p1.v3.vocab import Vocabulary as _Vocabulary

        vocabulary = (_Vocabulary.loads(init["vocabulary_bytes"])
                      if init.get("vocabulary_bytes") else None)
        advantage = init["advantage"]
        model_config = init["model_config"]
        bucket_spec = init["bucket_spec"]
        segments = [shared_memory.SharedMemory(name=name)
                    for name in init["shm_names"]]
        free_slots: list[int] = list(range(len(segments)))
        decode_workers = max(1, int(init.get("decode_workers",
                                             _CPU_PRODUCER_DECODE_WORKERS)))
        # PyTorch/C99 lazy initialisation is not safely parallel on its first
        # touch: four cold threads decoding a 1024-row batch took seconds while
        # the same work after one serial row took ~50 ms.  The first group of
        # the first job is decoded on the main thread, then the pool takes over.
        warmed = False
        replies.put(("ready",))

        def next_slot(job_id: int) -> int:
            while not free_slots:
                try:
                    message = requests.get(timeout=_CPU_PRODUCER_TIMEOUT_SECONDS)
                except queue.Empty as error:
                    raise Rl6RunnerError(
                        "rl6_cpu_producer_release_timeout", str(job_id)) from error
                if message is None:
                    raise _ProducerStopped
                kind = message.get("kind")
                if kind == "release":
                    slot = int(message["slot_id"])
                    if slot not in free_slots:
                        free_slots.append(slot)
                elif kind == "cancel":
                    raise _ProducerStopped
                else:
                    raise Rl6RunnerError("rl6_cpu_producer_protocol_error",
                                         f"unexpected {kind!r} while waiting")
            return free_slots.pop(0)

        def open_dataset(paths: tuple[str, ...], *, swallow: bool
                         ) -> tuple[Rl6ShardDataset | None, float]:
            """Open+derive once per distinct chunk; return (dataset, wall ms)."""
            nonlocal dataset, dataset_paths
            if dataset is not None and dataset_paths == paths:
                return dataset, 0.0
            if dataset is not None:
                dataset.close()
                dataset = None
                dataset_paths = None
            started = time.perf_counter()
            try:
                built = Rl6ShardDataset(
                    paths, vocabulary=vocabulary,
                    model_config=model_config, bucket_spec=bucket_spec,
                    advantage=advantage,
                    verify_pages=bool(init["verify_pages"]),
                    require_committed=bool(init["require_committed"]))
            except Rl6RunnerError as error:
                if swallow and error.code in (
                        "rl6_uncommitted_synthetic_row",
                        "rl6_bootstrap_requires_successor",
                        "rl6_nonterminal_trajectory_requires_boundary",
                        "rl6_empty_dataset"):
                    return None, (time.perf_counter() - started) * 1000.0
                raise
            dataset = built
            dataset_paths = paths
            return built, (time.perf_counter() - started) * 1000.0

        def grouping_for(current: Rl6ShardDataset, new_indices: Sequence[int],
                         message: Mapping[str, Any]
                         ) -> tuple[Any, Any, bool, float]:
            batch_rows_slice, has_problem_rows, loss_weight = (
                _live_problem_context(
                    current, new_indices,
                    problem_replay_weight=float(
                        message["problem_replay_weight"]),
                    fresh_only=bool(message["fresh_only"])))
            grouping = _live_step_grouping(
                current, new_indices,
                rank=int(message["rank"]), world_size=int(message["world_size"]),
                microbatch=int(message["microbatch"]),
                accumulation=int(message["accumulation"]),
                seed=int(message["seed"]), step=int(message["step"]),
                epoch=int(message["epoch"]),
                fresh_only=bool(message["fresh_only"]),
                no_wrap=bool(message["no_wrap"]),
                problem_replay_weight=float(
                    message["problem_replay_weight"]),
                compiled=bool(message["compiled"]),
                short_scenes=bool(message["short_scenes"]),
                action_bucket_8=bool(message.get("action_bucket_8", False)),
                batch_rows_slice=batch_rows_slice,
                loss_problem_weight=loss_weight,
                has_problem_rows=has_problem_rows)
            return grouping, batch_rows_slice, has_problem_rows, loss_weight

        def decode_groups(job_id: int, current: Rl6ShardDataset,
                          groups: Sequence[Sequence[int]],
                          loss_weight: float) -> tuple[float, float]:
            """Decode with bounded parallelism, write slots in submission order.

            At most ``decode_workers`` batches are decoded ahead; the main
            thread waits on them in order, so the parent sees the exact group
            order regardless of which decode finished first.  A slot is only
            requested after a batch is decoded, which keeps decoded tensors
            bounded and lets the parent's releases recycle the ring.

            The first group of the first job is decoded synchronously: a cold
            concurrent first touch of the Python/C99 decoders serialises badly
            (seconds vs. milliseconds), and only that one call needs warming.
            """
            nonlocal warmed
            groups = list(groups)
            pending: list[Any] = []
            decode_ms = 0.0
            write_ms = 0.0

            def publish(prepared: Any) -> None:
                nonlocal write_ms
                slot_id = next_slot(job_id)
                sent = False
                try:
                    write_started = time.perf_counter()
                    descriptor = _cpu_producer_encode_batch(
                        segments[slot_id], job_id=job_id, slot_id=slot_id,
                        prepared=prepared)
                    write_ms += (time.perf_counter() - write_started) * 1000.0
                    replies.put(("batch", descriptor))
                    sent = True
                finally:
                    if not sent and slot_id not in free_slots:
                        free_slots.append(slot_id)

            def write_one() -> None:
                nonlocal decode_ms
                future = pending.pop(0)
                decode_started = time.perf_counter()
                prepared = future.result()
                decode_ms += (time.perf_counter() - decode_started) * 1000.0
                publish(prepared)

            try:
                if groups and not warmed:
                    decode_started = time.perf_counter()
                    warm_prepared = current.batch(
                        groups[0], pin_memory=False,
                        problem_replay_weight=loss_weight)
                    decode_ms += (time.perf_counter() - decode_started) * 1000.0
                    warmed = True
                    publish(warm_prepared)
                    groups = groups[1:]
                for group in groups:
                    while len(pending) >= decode_workers:
                        write_one()
                    pending.append(decode_pool.submit(
                        current.batch, group, pin_memory=False,
                        problem_replay_weight=loss_weight))
                while pending:
                    write_one()
            except BaseException:
                for future in pending:
                    future.cancel()
                for future in pending:
                    with contextlib.suppress(BaseException):
                        future.result()
                raise
            return decode_ms, write_ms

        while True:
            message = requests.get()
            if message is None:
                break
            kind = message.get("kind")
            if kind == "release":
                slot = int(message["slot_id"])
                if slot not in free_slots:
                    free_slots.append(slot)
                continue
            if kind == "cancel":
                continue
            if kind not in ("job", "prepare"):
                replies.put(("error", 0,
                             "rl6_cpu_producer_protocol_error",
                             f"unexpected message kind {kind!r}"))
                continue
            job_id = int(message["job_id"])
            try:
                paths = tuple(str(path) for path in message["page_paths"])
                current, open_derive_ms = open_dataset(
                    paths, swallow=(kind == "prepare"))
                if current is None:
                    # A chunk whose successor has not landed yet is not an
                    # error: stay pending and let the next poll re-select it.
                    replies.put(("prepared", job_id, {
                        "new_rows": 0,
                        "page_paths": list(paths),
                        "open_derive_ms": open_derive_ms,
                        "plan_ms": 0.0, "decode_ms": 0.0,
                        "shm_write_ms": 0.0, "rounds": 0,
                        "groups": [], "dropped_tail_rows": 0,
                        "use_balanced": False, "any_problem_rows": False,
                    }))
                    continue
                new_rows = len(current)
                if kind == "prepare":
                    # Rank 0 selected only paths no rank has consumed, and the
                    # dataset is built exclusively from that list, so every
                    # derived row is new.  This is exactly
                    # ``indices_for_page_ids(all page ids)`` = ``range(rows)``.
                    new_indices = list(range(new_rows))
                    min_new_rows = int(message.get("min_new_rows", 1))
                    if new_rows < min_new_rows:
                        current.close()
                        dataset = None
                        dataset_paths = None
                        replies.put(("prepared", job_id, {
                            "new_rows": 0,
                            "page_paths": list(paths),
                            "open_derive_ms": open_derive_ms,
                            "plan_ms": 0.0, "decode_ms": 0.0,
                            "shm_write_ms": 0.0, "rounds": 0,
                            "groups": [], "dropped_tail_rows": 0,
                            "use_balanced": False, "any_problem_rows": False,
                        }))
                        continue
                    plan_started = time.perf_counter()
                    grouping, _rows_slice, has_problem_rows, loss_weight = (
                        grouping_for(current, new_indices, message))
                    round_index = int(message["round_index"])
                    groups = [[int(index) for index in group]
                              for group in grouping.groups_at(round_index)]
                    plan_ms = (time.perf_counter() - plan_started) * 1000.0
                    meta: dict[str, Any] = {
                        "new_rows": new_rows,
                        "new_indices": new_indices,
                        "page_ids": list(current.page_ids),
                        "page_paths": [str(path) for path in current._page_paths],
                        "advantage_stats": dict(current.advantage_stats),
                        "any_problem_rows": bool(current.any_problem_rows(
                            new_indices)),
                        "has_problem_rows": bool(has_problem_rows),
                        "loss_problem_weight": float(loss_weight),
                        "rounds": int(grouping.rounds),
                        "local_len": int(grouping.local_len),
                        "dropped_tail_rows": int(grouping.dropped_tail_rows),
                        "use_balanced": bool(grouping.use_balanced),
                        "groups": groups,
                        "open_derive_ms": open_derive_ms,
                        "plan_ms": plan_ms,
                    }
                    done_kind = "prepared"
                else:
                    new_indices = [int(index) for index in message["new_indices"]]
                    round_index = int(message["round_index"])
                    grouping, _rows_slice, _has, loss_weight = grouping_for(
                        current, new_indices, message)
                    expected_groups = [[int(index) for index in group]
                                       for group in message["groups"]]
                    actual_groups = [[int(index) for index in group]
                                     for group in grouping.groups_at(round_index)]
                    if actual_groups != expected_groups:
                        detail = (f"round {round_index}: {len(actual_groups)} vs "
                                  f"{len(expected_groups)} microbatches")
                        for index in range(min(len(actual_groups),
                                               len(expected_groups))):
                            actual = actual_groups[index]
                            expected = expected_groups[index]
                            if actual != expected:
                                detail += (f"; microbatch {index} "
                                           f"actual={actual[:8]} "
                                           f"expected={expected[:8]}")
                                break
                        raise Rl6RunnerError(
                            "rl6_cpu_producer_plan_mismatch", detail)
                    groups = expected_groups
                    # The synchronous caller already owns the chunk and its B2
                    # context; keep decoding with the exact weight it sent so
                    # the pre-R19 path is unchanged.  ``grouping_for`` above is
                    # the deterministic cross-check, not the weight authority.
                    loss_weight = float(message["loss_problem_weight"])
                    meta = {
                        "rounds": int(grouping.rounds),
                        "local_len": int(grouping.local_len),
                        "dropped_tail_rows": int(grouping.dropped_tail_rows),
                        "use_balanced": bool(grouping.use_balanced),
                        "has_problem_rows": bool(_has),
                        "loss_problem_weight": float(loss_weight),
                        "groups": groups,
                        "open_derive_ms": open_derive_ms,
                        "plan_ms": 0.0,
                    }
                    done_kind = "done"
                decode_ms, write_ms = decode_groups(
                    job_id, current, groups, float(loss_weight))
                meta["decode_ms"] = decode_ms
                meta["shm_write_ms"] = write_ms
                replies.put((done_kind, job_id, meta))
            except _ProducerStopped:
                raise
            except BaseException as error:  # noqa: BLE001 - reported to parent
                replies.put(("error", job_id,
                             getattr(error, "code", type(error).__name__),
                             traceback.format_exc()))
    except _ProducerStopped:
        pass
    except BaseException as error:  # noqa: BLE001 - startup failure
        import traceback
        with contextlib.suppress(BaseException):
            replies.put(("error", 0, getattr(error, "code",
                                             type(error).__name__),
                        traceback.format_exc()))
    finally:
        decode_pool.shutdown(wait=True, cancel_futures=True)
        if dataset is not None:
            with contextlib.suppress(BaseException):
                dataset.close()
        for segment in segments:
            with contextlib.suppress(BaseException):
                segment.close()


class Rl6CpuProducerJob:
    """One submitted producer job; batches arrive in deterministic order."""

    __slots__ = ("job_id", "rows", "groups", "started", "empty", "meta")

    def __init__(self, job_id: int, *, rows: int,
                 groups: Sequence[Sequence[int]], empty: bool = False) -> None:
        self.job_id = int(job_id)
        self.rows = int(rows)
        self.groups = [list(group) for group in groups]
        self.started = time.perf_counter()
        self.empty = bool(empty)
        # Child-side metadata: plan, page ids, stage timings, or the exact
        # reasons an empty prepare found no rows.
        self.meta: dict[str, Any] = {}


class Rl6CpuProducer:
    """Parent-side client for the spawned CUDA-free CPU decode producer."""

    def __init__(self, *, vocabulary: Vocabulary | None,
                 advantage: Rl6AdvantageConfig, model_config: Rl6ModelConfig,
                 bucket_spec: BucketSpec, microbatch: int,
                 pinned_pool: _LearnerPinnedPool | None = None,
                 slots: int = _CPU_PRODUCER_SLOTS,
                 decode_workers: int = _CPU_PRODUCER_DECODE_WORKERS,
                 verify_pages: bool = True,
                 require_committed: bool = True) -> None:
        if type(microbatch) is not int or microbatch <= 0:
            raise Rl6RunnerError("rl6_cpu_producer_invalid_microbatch",
                                 repr(microbatch))
        if type(slots) is not int or not 2 <= slots <= 8:
            raise Rl6RunnerError("rl6_cpu_producer_invalid_slots", repr(slots))
        if type(decode_workers) is not int or not 1 <= decode_workers <= 16:
            raise Rl6RunnerError("rl6_cpu_producer_invalid_decode_workers",
                                 repr(decode_workers))
        self.microbatch = microbatch
        self.decode_workers = int(decode_workers)
        self.pinned_pool = pinned_pool
        self.bucket_spec = bucket_spec
        max_scene = max(int(bucket_spec.scene[-1]), 256)
        max_action = max(int(bucket_spec.action[-1]), 64)
        self.slot_bytes = _cpu_producer_slot_bytes(microbatch, max_scene,
                                                   max_action)
        context = multiprocessing.get_context("spawn")
        self._requests = context.Queue()
        self._replies = context.Queue()
        self._segments: list[shared_memory.SharedMemory] = []
        names: list[str] = []
        try:
            for index in range(slots):
                name = f"rl6cpu-{os.getpid()}-{uuid.uuid4().hex[:12]}-{index}"
                segment = shared_memory.SharedMemory(
                    create=True, size=self.slot_bytes, name=name)
                self._segments.append(segment)
                names.append(name)
                with _cpu_producer_shm_lock:
                    _cpu_producer_shm_names.add(name)
        except BaseException:
            self._close_segments()
            raise
        init = {
            "shm_names": names,
            "vocabulary_bytes": vocabulary.dumps() if vocabulary is not None else None,
            "advantage": advantage,
            "model_config": model_config,
            "bucket_spec": bucket_spec,
            "decode_workers": int(decode_workers),
            "verify_pages": bool(verify_pages),
            "require_committed": bool(require_committed),
        }
        self._closed = False
        self._next_job = 0
        self._call_lock = threading.Lock()
        try:
            self._process = context.Process(
                target=_rl6_cpu_producer_main,
                args=(self._requests, self._replies, init),
                name=f"rl6-cpu-producer-r{os.getpid()}", daemon=True)
            self._process.start()
        except BaseException:
            self._closed = True
            self._close_segments()
            raise
        self._await_ready()

    @property
    def shm_names(self) -> list[str]:
        return [segment.name for segment in self._segments]

    def _await_ready(self, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            if not self._process.is_alive() and self._replies.empty():
                exitcode = self._process.exitcode
                self.close()
                raise Rl6RunnerError("rl6_cpu_producer_start_failed",
                                     f"exitcode={exitcode}")
            remaining = max(0.0, deadline - time.monotonic())
            try:
                reply = self._replies.get(timeout=min(0.2, remaining))
            except queue.Empty:
                if time.monotonic() >= deadline:
                    self.close()
                    raise Rl6RunnerError(
                        "rl6_cpu_producer_start_timeout") from None
                continue
            if reply[0] == "ready":
                return
            if reply[0] == "error":
                self.close()
                raise Rl6RunnerError("rl6_cpu_producer_start_failed",
                                     f"{reply[2]}\n{reply[3]}")

    def _submit_message(self, message: dict[str, Any], *, rows: int,
                        groups: Sequence[Sequence[int]],
                        empty: bool | None = None) -> Rl6CpuProducerJob:
        if self._closed:
            raise Rl6RunnerError("rl6_cpu_producer_closed")
        self._next_job += 1
        job = Rl6CpuProducerJob(self._next_job, rows=rows, groups=groups,
                                empty=(not groups if empty is None else empty))
        if not groups and job.empty:
            return job
        message["job_id"] = job.job_id
        self._requests.put(message)
        return job

    def prepare(self, *, page_paths: Sequence[str | os.PathLike[str]],
                rank: int, world_size: int, seed: int, step: int, epoch: int,
                round_index: int, accumulation: int,
                problem_replay_weight: float, fresh_only: bool, no_wrap: bool,
                compiled: bool, short_scenes: bool,
                action_bucket_8: bool = False,
                min_new_rows: int = 1) -> Rl6CpuProducerJob:
        """Submit one producer-owned prepare+derive+plan+decode job.

        The child receives only page paths and the deterministic step inputs;
        it opens/derives the chunk once, computes ``new_indices`` and the live
        plan exactly as the trainer would, then decodes every microbatch on its
        persistent thread pool.  The parent never opens a page for this job.
        """
        if type(min_new_rows) is not int or min_new_rows < 0:
            raise Rl6RunnerError("rl6_cpu_producer_invalid_min_new_rows",
                                 repr(min_new_rows))
        return self._submit_message({
            "kind": "prepare",
            "page_paths": [str(path) for path in page_paths],
            "rank": int(rank),
            "world_size": int(world_size),
            "microbatch": int(self.microbatch),
            "accumulation": int(accumulation),
            "seed": int(seed),
            "step": int(step),
            "epoch": int(epoch),
            "round_index": int(round_index),
            "problem_replay_weight": float(problem_replay_weight),
            "fresh_only": bool(fresh_only),
            "no_wrap": bool(no_wrap),
            "compiled": bool(compiled),
            "short_scenes": bool(short_scenes),
            "action_bucket_8": bool(action_bucket_8),
            "min_new_rows": int(min_new_rows),
        }, rows=0, groups=(), empty=False)

    def submit(self, *, page_paths: Sequence[str | os.PathLike[str]],
               new_indices: Sequence[int], rank: int, world_size: int,
               seed: int, step: int, epoch: int, round_index: int,
               accumulation: int, problem_replay_weight: float,
               loss_problem_weight: float,
               fresh_only: bool, no_wrap: bool, compiled: bool,
               short_scenes: bool,
               groups: Sequence[Sequence[int]],
               action_bucket_8: bool = False) -> Rl6CpuProducerJob:
        if self._closed:
            raise Rl6RunnerError("rl6_cpu_producer_closed")
        rows = sum(len(group) for group in groups)
        return self._submit_message({
            "kind": "job",
            "page_paths": [str(path) for path in page_paths],
            "new_indices": [int(index) for index in new_indices],
            "rank": int(rank),
            "world_size": int(world_size),
            "microbatch": int(self.microbatch),
            "accumulation": int(accumulation),
            "seed": int(seed),
            "step": int(step),
            "epoch": int(epoch),
            "round_index": int(round_index),
            "problem_replay_weight": float(problem_replay_weight),
            "loss_problem_weight": float(loss_problem_weight),
            "fresh_only": bool(fresh_only),
            "no_wrap": bool(no_wrap),
            "compiled": bool(compiled),
            "short_scenes": bool(short_scenes),
            "action_bucket_8": bool(action_bucket_8),
            "groups": [[int(index) for index in group] for group in groups],
        }, rows=rows, groups=groups)

    def _release(self, job_id: int, slot_id: int) -> None:
        if not self._closed:
            with contextlib.suppress(BaseException):
                self._requests.put({"kind": "release", "job_id": int(job_id),
                                    "slot_id": int(slot_id)})

    def _cancel(self, job_id: int) -> None:
        if not self._closed:
            with contextlib.suppress(BaseException):
                self._requests.put({"kind": "cancel", "job_id": int(job_id)})

    def run_prepare(
                self, *, page_paths: Sequence[str | os.PathLike[str]],
                rank: int, world_size: int, seed: int, step: int, epoch: int,
                round_index: int, accumulation: int,
                problem_replay_weight: float, fresh_only: bool, no_wrap: bool,
                compiled: bool, short_scenes: bool, min_new_rows: int = 1,
                action_bucket_8: bool = False,
                timeout: float | None = None
                ) -> tuple[list[Rl6TrainingBatch], dict[str, Any]]:
        """Submit+collect one producer-owned prepare job under ``_call_lock``.

        The lookahead thread and the main thread both use this one producer;
        without the lock their ``batch``/``prepared`` replies can be consumed
        by the wrong collector and one side waits for a reply the other already
        took.
        """
        with self._call_lock:
            job = self.prepare(
                page_paths=page_paths, rank=rank, world_size=world_size,
                seed=seed, step=step, epoch=epoch, round_index=round_index,
                accumulation=accumulation,
                problem_replay_weight=problem_replay_weight,
                fresh_only=fresh_only, no_wrap=no_wrap, compiled=compiled,
                short_scenes=short_scenes, action_bucket_8=action_bucket_8,
                min_new_rows=min_new_rows)
            batches = self.collect(job, timeout=timeout)
            return batches, dict(job.meta)

    def run_job_with_meta(
                self, *, page_paths: Sequence[str | os.PathLike[str]],
                new_indices: Sequence[int], rank: int, world_size: int,
                seed: int, step: int, epoch: int, round_index: int,
                accumulation: int, problem_replay_weight: float,
                loss_problem_weight: float,
                fresh_only: bool, no_wrap: bool, compiled: bool,
                short_scenes: bool,
                groups: Sequence[Sequence[int]],
                action_bucket_8: bool = False,
                timeout: float | None = None
                ) -> tuple[list[Rl6TrainingBatch], dict[str, Any]]:
        """Submit+collect one synchronous job and return its child metadata."""
        with self._call_lock:
            job = self.submit(
                page_paths=page_paths, new_indices=new_indices, rank=rank,
                world_size=world_size, seed=seed, step=step, epoch=epoch,
                round_index=round_index, accumulation=accumulation,
                problem_replay_weight=problem_replay_weight,
                loss_problem_weight=loss_problem_weight,
                fresh_only=fresh_only, no_wrap=no_wrap, compiled=compiled,
                short_scenes=short_scenes, groups=groups,
                action_bucket_8=action_bucket_8)
            batches = self.collect(job, timeout=timeout)
            return batches, dict(job.meta)

    def run_job(self, *, page_paths: Sequence[str | os.PathLike[str]],
                new_indices: Sequence[int], rank: int, world_size: int,
                seed: int, step: int, epoch: int, round_index: int,
                accumulation: int, problem_replay_weight: float,
                loss_problem_weight: float,
                fresh_only: bool, no_wrap: bool, compiled: bool,
                short_scenes: bool,
                groups: Sequence[Sequence[int]],
                action_bucket_8: bool = False,
                timeout: float | None = None
                ) -> list[Rl6TrainingBatch]:
        """Atomically submit and collect one job under ``_call_lock``.

        The lookahead thread and the main thread may both touch the rank's
        single producer (for example on step 0, when step 1's lookahead starts
        before step 0 finishes synchronous decode).  Holding ``_call_lock``
        prevents two threads from interleaving queue messages or stealing each
        other's ``batch``/``done`` replies.
        """
        batches, _meta = self.run_job_with_meta(
            page_paths=page_paths, new_indices=new_indices, rank=rank,
            world_size=world_size, seed=seed, step=step, epoch=epoch,
            round_index=round_index, accumulation=accumulation,
            problem_replay_weight=problem_replay_weight,
            loss_problem_weight=loss_problem_weight,
            fresh_only=fresh_only, no_wrap=no_wrap, compiled=compiled,
            short_scenes=short_scenes, groups=groups,
            action_bucket_8=action_bucket_8, timeout=timeout)
        return batches

    def collect(self, job: Rl6CpuProducerJob, *,
                timeout: float | None = None
                ) -> list[Rl6TrainingBatch]:
        if job.empty:
            return []
        deadline = time.monotonic() + (
            _CPU_PRODUCER_TIMEOUT_SECONDS if timeout is None else float(timeout))
        batches: list[Rl6TrainingBatch] = []
        copy_ms = 0.0
        try:
            while True:
                if self._closed:
                    raise Rl6RunnerError("rl6_cpu_producer_closed",
                                         f"job={job.job_id}")
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    reply = self._replies.get(timeout=min(0.5, remaining))
                except queue.Empty:
                    if not self._process.is_alive():
                        raise Rl6RunnerError(
                            "rl6_cpu_producer_died",
                            f"exitcode={self._process.exitcode} "
                            f"job={job.job_id}") from None
                    if time.monotonic() >= deadline:
                        raise Rl6RunnerError(
                            "rl6_cpu_producer_timeout",
                            f"job={job.job_id} rows={job.rows}") from None
                    continue
                kind = reply[0]
                if kind == "batch":
                    descriptor = reply[1]
                    reply_job_id = int(descriptor["job_id"])
                    slot_id = int(descriptor["slot_id"])
                    if reply_job_id != job.job_id:
                        self._release(reply_job_id, slot_id)
                        continue
                    copy_started = time.perf_counter()
                    batch = _cpu_producer_decode_batch(
                        self._segments[slot_id], descriptor, self.pinned_pool)
                    copy_ms += (time.perf_counter() - copy_started) * 1000.0
                    # The values now live in pinned (or cloned) storage; the ring
                    # slot is free for the producer immediately.
                    self._release(reply_job_id, slot_id)
                    batches.append(batch)
                    continue
                if kind in ("done", "prepared"):
                    if int(reply[1]) != job.job_id:
                        continue
                    if len(reply) > 2 and isinstance(reply[2], dict):
                        job.meta = dict(reply[2])
                    break
                if kind == "error":
                    if int(reply[1]) not in (0, job.job_id):
                        continue
                    raise Rl6RunnerError(
                        "rl6_cpu_producer_failed",
                        f"{reply[2]}: {reply[3]}")
                if kind == "ready":  # pragma: no cover - handshake already done
                    continue
                raise Rl6RunnerError("rl6_cpu_producer_protocol_error",
                                     repr(kind))
        except BaseException:
            # No H2D copy was queued for these host batches, so their pooled
            # slots can return to the free list immediately.
            if self.pinned_pool is not None:
                for batch in batches:
                    with contextlib.suppress(BaseException):
                        self.pinned_pool.release(batch)
            self._cancel(job.job_id)
            raise
        job.meta["copy_ms"] = copy_ms
        return batches

    def _close_segments(self) -> None:
        for segment in self._segments:
            with contextlib.suppress(BaseException):
                segment.close()
            with contextlib.suppress(BaseException):
                segment.unlink()
            with _cpu_producer_shm_lock:
                _cpu_producer_shm_names.discard(segment.name)
        self._segments = []

    def stop_process(self) -> None:
        """Stop the child process without unmapping shared memory yet.

        Lets a caller wake any lookahead thread blocked in ``collect()`` and
        join that thread *before* ``close()`` munmaps the ring segments, so
        shutdown can neither hang for 600 s nor segfault on a live copy.
        """
        self._closed = True
        process = getattr(self, "_process", None)
        if process is not None and process.is_alive():
            with contextlib.suppress(BaseException):
                self._requests.put(None)
            process.join(_CPU_PRODUCER_JOIN_SECONDS)
            if process.is_alive():
                process.terminate()
                process.join(_CPU_PRODUCER_JOIN_SECONDS)

    def close(self) -> None:
        self.stop_process()
        with self._call_lock:
            self._close_segments()
        for channel in (self._requests, self._replies):
            with contextlib.suppress(BaseException):
                channel.close()
            with contextlib.suppress(BaseException):
                channel.cancel_join_thread()

    def __enter__(self) -> Rl6CpuProducer:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


_LONG_SCENE_ROWS = 1024


def _bounded_ppo_items(
        moved: Sequence[Rl6TrainingBatch], limit: int
) -> list[tuple[Rl6GpuBatch, Rl6PpoTargets]]:
    """Split dense long scenes and wide catalogs after transfer. Keep a single PPO reduction."""
    items = []
    for item in moved:
        batch = item.batch
        wide = batch.action_len > 64
        # Bound the number of action tokens by a 1024 x 64 slice.
        slice_rows = min(limit, 256) if wide else limit
        if ((batch.scene_len <= 128 and not wide) or item.rows <= slice_rows
                or any(x is not None for x in (
                    batch.text_ids, batch.text_valid, batch.text_owner))):
            items.append((batch, item.targets))
            continue
        for start in range(0, item.rows, slice_rows):
            def cut(obj, start=start, stop=start + slice_rows):
                return replace(obj, **{
                    name: tensor[start:stop]
                    for name, tensor in vars(obj).items() if tensor is not None})
            items.append((cut(batch), cut(item.targets)))
    return items


class Rl6LiveTrainer:
    """One live RL6 training process: MFast + EMA + AdamW + DDP + publication."""

    def __init__(self, config: Rl6LiveConfig, *, checkpoint: Rl6Checkpoint | None = None,
                 vocabulary: Vocabulary | None = None,
                 expected_contract: Rl6Contract | None = None) -> None:
        if not isinstance(config, Rl6LiveConfig):
            raise TypeError("Rl6LiveTrainer requires an Rl6LiveConfig")
        self.config = config
        self.train_config = config.train
        torch.manual_seed(config.seed)
        if config.threads:
            torch.set_num_threads(config.threads)
        self.world_size = config.world_size
        self.rank = config.rank
        self.local_rank = (int(os.environ.get("LOCAL_RANK", config.rank))
                           if config.device == "cuda" else config.rank)
        self.device = self._resolve_device(config)
        self.module = Rl6MFast(model_config_for_arch(config.model_arch))
        self.model_config = self.module.config
        self.model_arch = arch_for_config(self.model_config)
        if config.freeze_text_encoder:
            self.module.freeze_text_encoder_for_closed_vocab()
        self.module.to(self.device)
        # Build optimizer AFTER moving parameters to CUDA so AdamW(fused=True)
        # actually activates on CUDA instead of falling back on CPU tensors.
        self.optimizer = self._build_optimizer(
            self.module, self.train_config, self.device)
        self._check_head_lr_uncoupled()
        self.head_lr_at_step_zero = float(self.optimizer.param_groups[1]["lr"])
        self.optimizer_step = 0
        self._warmup_anchor_step = 0
        self._cooling_fork_initialized = False
        self.total_rows = 0
        self.policy_version = 0
        self.published_version = -1
        self.distill_rows = 0
        self._last_opt_ms = 0.0
        self._last_allreduce_ms = 0.0
        self._last_telemetry: dict[str, Any] = {}
        self.publisher: Rl6WeightPublisher | None = None
        self.milestone_publisher: Rl6WeightPublisher | None = None
        self.bf16_allreduce_active = False
        self._distributed = False
        self.compiled = False
        self.shape_router: _CompiledShapeRouter | None = None
        self._h2d_prefetch: _HostToDevicePrefetch | None = (
            _HostToDevicePrefetch(self.device)
            if (config.prefetch_h2d and config.pin_memory
                and self.device.type == "cuda"
                and torch.cuda.is_available()) else None)
        self.pinned_pool: _LearnerPinnedPool | None = (
            _LearnerPinnedPool()
            if self.device.type == "cuda" and torch.cuda.is_available() else None)
        self._cpu_producer: Rl6CpuProducer | None = None
        self._cpu_producer_vocabulary = vocabulary
        self._warmup_compiled_batches = 0
        self.static_graph_primes = 0
        self._frozen_parameters: tuple[str, ...] = ()
        if config.freeze_text_encoder:
            self._frozen_parameters = tuple(
                name for name, parameter in self.module.named_parameters()
                if not parameter.requires_grad)
        # EMA is a plain deepcopy of the eager module; compile is applied in
        # place afterwards so the shadow model keeps ordinary tensor storage.
        self.ema = copy.deepcopy(self.module).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.ddp: DistributedDataParallel | None = None
        self.model: torch.nn.Module = self.module
        if config.world_size > 1:
            self._init_distributed()
        elif _distributed_initialized():
            # A torchrun launcher with world_size=1 still needs a clean rank.
            self.world_size = 1
            self.rank = 0
        if config.compile_model:
            self.compiled = self._install_compiled_dispatch()
        self.optimizer.register_step_pre_hook(self._step_pre_hook)
        self.optimizer.register_step_post_hook(self._step_post_hook)
        self.cooling_state: dict[str, Any] = {
            "config": asdict(self.train_config),
            "step_zero": {"actor_lr": float(self.optimizer.param_groups[0]["lr"]),
                          "head_lr": float(self.optimizer.param_groups[1]["lr"])},
            "head_lr_decoupled": True,
        }
        self.contract = Rl6Contract(
            model_arch=self.model_arch,
            vocab_digest=(vocabulary.digest if vocabulary is not None
                          else (expected_contract.vocab_digest if expected_contract else "")),
        )
        if expected_contract is not None:
            problems = expected_contract.problems_with(self.contract)
            if problems:
                raise Rl6CheckpointError(problems[0], "; ".join(problems))
        if checkpoint is not None:
            self.restore(checkpoint)
        if config.publish_dir is not None:
            self.publisher = Rl6WeightPublisher(
                config.publish_dir, keep_recent=config.keep_recent,
                milestone_every=config.milestone_every,
                expected_contract=self.contract)
        if config.milestone_dir is not None:
            hot = (Path(config.publish_dir).resolve()
                   if config.publish_dir is not None else None)
            if hot == Path(config.milestone_dir).resolve():
                raise Rl6RunnerError("rl6_milestone_dir_must_differ_from_publish_dir")
            self.milestone_publisher = Rl6WeightPublisher(
                config.milestone_dir, keep_recent=config.keep_recent,
                milestone_every=0, expected_contract=self.contract)

    # -- construction helpers -------------------------------------------
    @staticmethod
    def _build_optimizer(module: Rl6MFast, train: Rl6TrainConfig,
                         device: torch.device) -> torch.optim.Optimizer:
        """AdamW with the CUDA fused kernel, falling back to the portable path.

        ``fused=True`` merges the parameter update into one CUDA kernel per
        group (the A100 optimizer slice of the step).  A CPU device or a torch
        build without the fused kernel keeps the exact previous AdamW.
        """
        groups = module.parameter_groups(train.learning_rate, train.head_lr)
        weight_decay = float(train.weight_decay)
        if device.type == "cuda":
            try:
                return torch.optim.AdamW(
                    groups, weight_decay=weight_decay, fused=True)
            except (RuntimeError, TypeError, ValueError):
                pass
        return torch.optim.AdamW(groups, weight_decay=weight_decay)

    def _install_compiled_dispatch(self) -> bool:
        """Compile the module in place, then route only warmed shapes to it.

        ``enable_torch_compile`` installs its compiled callable as
        ``module._compiled_call_impl``.  Capture the original eager
        ``_call_impl`` first, then replace the wrapper with a router so an
        unprepared shape uses eager rather than entering Dynamo's static-shape
        cache and recompiling inside the live timer.
        """
        eager_call = self.module._call_impl
        if not enable_torch_compile(
                self.module, enabled=True, device=self.device,
                mode=self.config.compile_mode, rank=self.rank):
            return False
        compiled_call = self.module._compiled_call_impl
        if compiled_call is None:
            return False
        shapes = (rl6_warmup_shapes(
            short_scenes=self.config.short_scenes,
            action_bucket_8=self.config.action_bucket_8)
            if self.config.tight_buckets else [(128, 32)])
        self.shape_router = _CompiledShapeRouter(
            compiled_call, eager_call, shapes,
            rows=max(2, self.train_config.microbatch_rows))
        self.module._compiled_call_impl = self.shape_router
        return True

    @staticmethod
    def _resolve_device(config: Rl6LiveConfig) -> torch.device:
        if config.device == "cuda":
            if not torch.cuda.is_available():
                raise Rl6RunnerError("rl6_cuda_unavailable")
            index = int(os.environ.get("LOCAL_RANK", config.rank))
            torch.cuda.set_device(index)
            return torch.device("cuda", index)
        if config.device == "mps":
            if not torch.backends.mps.is_available():
                raise Rl6RunnerError("rl6_mps_unavailable")
            return torch.device("mps")
        return torch.device("cpu")

    def _check_head_lr_uncoupled(self) -> None:
        groups = self.optimizer.param_groups
        if len(groups) != 2:
            raise Rl6RunnerError("rl6_optimizer_needs_actor_and_head_groups")
        actor = float(groups[0]["lr"])
        head = float(groups[1]["lr"])
        if not math.isclose(actor, float(self.train_config.learning_rate), rel_tol=0.0,
                            abs_tol=0.0):
            raise Rl6RunnerError("rl6_actor_lr_not_unscaled_at_step_zero")
        if not math.isclose(head, float(self.train_config.head_lr), rel_tol=0.0, abs_tol=0.0):
            raise Rl6RunnerError("rl6_head_lr_not_unscaled_at_step_zero")
        if self.train_config.decay_head or self.train_config.warmup_head:
            raise Rl6RunnerError("rl6_cooling_v21_head_group_must_stay_decoupled")

    def _init_distributed(self) -> None:
        if not torch.distributed.is_available():
            raise Rl6RunnerError("rl6_torch_distributed_unavailable")
        if not torch.distributed.is_initialized():
            backend = self.config.backend or ("nccl" if self.device.type == "cuda"
                                              else "gloo")
            torch.distributed.init_process_group(
                backend=backend, world_size=self.world_size, rank=self.rank)
        actual_world = torch.distributed.get_world_size()
        actual_rank = torch.distributed.get_rank()
        if actual_world != self.world_size or actual_rank != self.rank:
            raise Rl6RunnerError("rl6_process_group_rank_mismatch",
                                 f"{actual_rank}/{actual_world}")
        device_ids = [self.local_rank] if self.device.type == "cuda" else None
        frozen = bool(self.config.freeze_text_encoder)
        compiled_cuda = self.config.compile_model and self.device.type == "cuda"
        if frozen and compiled_cuda and self.module.outcome_hp.has_value_config:
            # Live runner calls never supply value_config. Exclude that unused
            # parameter from the dynamic reducer while retaining checkpoint and
            # optimizer layout. The standalone conditioned model stays trainable.
            self.module.outcome_hp.value_config_input.weight.requires_grad_(False)
            self._frozen_parameters += ("outcome_hp.value_config_input.weight",)
        # Frozen text and the unused conditioning input stay outside the
        # reducer; open-vocabulary paths still detect unused text parameters.
        # Keep static_graph=True on eager closed-vocab runs, but disable it
        # under torch.compile where static_graph + no_sync() + Inductor causes
        # reducer/graph conflicts on gradient accumulation.
        use_static_graph = bool(frozen and not compiled_cuda)
        self.ddp = DistributedDataParallel(
            self.module, device_ids=device_ids,
            output_device=(self.local_rank if device_ids is not None else None),
            broadcast_buffers=False,
            find_unused_parameters=not frozen, static_graph=use_static_graph)
        hook_registered = False
        if self.device.type == "cuda" and self.config.bf16_allreduce:
            try:
                score_head_ids = frozenset(
                    id(parameter) for name, parameter
                    in self.module.named_parameters()
                    if name.split(".", 1)[0] == "score_head")

                self.ddp.register_comm_hook(state=score_head_ids,
                                            hook=_rl6_bucket_hook)
                hook_registered = True
            except Exception:  # noqa: BLE001 - a missing hook falls back to FP32
                hook_registered = False
        try:
            self.ddp.__class__ = _ddp_view_class(Rl6MFast)
            self.model = self.ddp
        except TypeError:
            # A torch build that refuses the view still trains correctly: the
            # pre-step hook all-reduces every gradient explicitly.
            self.model = self.module
        # Only the real DDP reducer uses the registered BF16/FP32 hook; the
        # explicit fallback path above all-reduces FP32 and must report that.
        self.bf16_allreduce_active = bool(
            hook_registered and self.model is self.ddp)
        self._distributed = True

    # -- restoration / publication --------------------------------------
    # The fields that actually define the Cooling v2.1 schedule.  A changed
    # reward/coefficient/distillation knob is not a schedule change: restoring
    # the weights and continuing with a new recipe is the documented handoff,
    # while a changed warm-up/decay shape would reinterpret the stored step.
    _COOLING_FIELDS = ("warmup_steps", "warmup_head", "decay_mode",
                       "decay_start_fraction", "decay_min_ratio", "decay_steps",
                       "decay_seconds", "decay_head")

    def restore(self, checkpoint: Rl6Checkpoint) -> None:
        # Cooling fork (`init_from_ema` / `reset_optimizer`) applies ONLY on
        # the initial transition from a non-forked checkpoint.  Subsequent
        # automatic resumes of a cooling chain carry `cooling_fork_initialized`
        # in `cooling_state` and must take the normal resume path (preserving
        # online weights, AdamW moments, and the original warmup anchor).
        already_forked = bool(
            checkpoint.cooling_state.get("cooling_fork_initialized", False))
        do_init_from_ema = bool(self.config.init_from_ema and not already_forked)
        do_reset_optimizer = bool(
            self.config.reset_optimizer and not already_forked)
        if not do_reset_optimizer and (
                not checkpoint.optimizer_state
                or not checkpoint.optimizer_state.get("param_groups")):
            raise Rl6RunnerError(
                "rl6_resume_requires_full_checkpoint",
                f"checkpoint {checkpoint.policy_version} carries no optimizer "
                "param_groups")
        problems = self.contract.problems_with(checkpoint.contract)
        if problems:
            raise Rl6CheckpointError(problems[0], "; ".join(problems))
        cooling = checkpoint.cooling_state.get("config")
        if cooling is not None and not do_reset_optimizer:
            if not isinstance(cooling, dict):
                raise Rl6CheckpointError("rl6_checkpoint_cooling_config_mismatch")
            current = asdict(self.train_config)
            for name in self._COOLING_FIELDS:
                if cooling.get(name) != current.get(name):
                    raise Rl6CheckpointError(
                        "rl6_checkpoint_cooling_config_mismatch", name)
        if not self.contract.vocab_digest and checkpoint.vocab_digest:
            self.contract = replace(self.contract, vocab_digest=checkpoint.vocab_digest)
        if do_init_from_ema:
            self.module.load_state_dict(checkpoint.ema_state, strict=True)
            self.ema.load_state_dict(checkpoint.ema_state, strict=True)
        else:
            self.module.load_state_dict(checkpoint.model_state, strict=True)
            self.ema.load_state_dict(checkpoint.ema_state, strict=True)
        if do_reset_optimizer:
            self.optimizer = self._build_optimizer(
                self.module, self.train_config, self.device)
            self.optimizer.register_step_pre_hook(self._step_pre_hook)
            self.optimizer.register_step_post_hook(self._step_post_hook)
            self._warmup_anchor_step = int(checkpoint.optimizer_step)
        else:
            self.optimizer.load_state_dict(cast(Any, checkpoint.optimizer_state))
            self._warmup_anchor_step = int(
                checkpoint.cooling_state.get("warmup_anchor_step", 0) or 0)
        self._cooling_fork_initialized = bool(
            already_forked or do_init_from_ema or do_reset_optimizer)
        # The checkpoint carries the rates it was trained with; this run's
        # recipe (and its Cooling schedule) owns the next step's rates.
        self.optimizer.param_groups[0]["lr"] = float(self.train_config.learning_rate)
        self.optimizer.param_groups[1]["lr"] = float(self.train_config.head_lr)
        for group in self.optimizer.param_groups:
            group["weight_decay"] = float(self.train_config.weight_decay)
        self.optimizer_step = checkpoint.optimizer_step
        self.policy_version = checkpoint.policy_version
        self.total_rows = checkpoint.total_rows
        self._check_head_lr_uncoupled()

    def snapshot(self) -> Rl6Checkpoint:
        model_state = {name: parameter.detach().to("cpu").clone()
                       for name, parameter in self.module.state_dict().items()}
        ema_state = {name: parameter.detach().to("cpu").clone()
                     for name, parameter in self.ema.state_dict().items()}
        metrics = {key: value for key, value in self._last_telemetry.items()
                   if isinstance(value, (bool, int, float, str)) and not (
                       isinstance(value, float) and not math.isfinite(value))}
        if not self.contract.vocab_digest:
            raise Rl6CheckpointError("rl6_vocabulary_contract_required")
        return Rl6Checkpoint(
            model_arch=self.model_arch,
            schema_hash_u64=self.contract.schema_hash_u64,
            encoder_sha_u64=self.contract.encoder_sha_u64,
            vocab_digest=self.contract.vocab_digest,
            policy_version=self.policy_version,
            optimizer_step=self.optimizer_step,
            total_rows=self.total_rows,
            model_state=model_state,
            ema_state=ema_state,
            optimizer_state=self.optimizer.state_dict(),
            cooling_state={
                **self.cooling_state,
                "policy_version": self.policy_version,
                "optimizer_step": self.optimizer_step,
                "warmup_anchor_step": self._warmup_anchor_step,
                "cooling_fork_initialized": self._cooling_fork_initialized,
            },
            metrics=metrics,
        )

    def publish(self, *, milestone: bool | None = None,
                async_weights: bool = False) -> dict[str, Any]:
        if self.publisher is None:
            raise Rl6RunnerError("rl6_publish_requires_a_publish_dir")
        if self.rank != 0:
            raise Rl6RunnerError("rl6_only_rank_zero_publishes")
        if self.policy_version == self.published_version:
            raise Rl6CheckpointError("rl6_version_already_published",
                                     str(self.policy_version))
        if not self.contract.vocab_digest:
            raise Rl6CheckpointError("rl6_vocabulary_contract_required")
        is_milestone = bool(milestone) or (
            milestone is None
            and bool(getattr(self.publisher, "milestone_every", 0))
            and self.policy_version > 0
            and self.policy_version % int(self.publisher.milestone_every) == 0
        )
        # Weight hot-reload publication must never stall training: a non-milestone
        # hot-loop version skips full EMA/AdamW snapshot and hands policy tensors
        # directly to the publisher's non-blocking background writer.
        if (async_weights and self.config.async_publish and not is_milestone
                and hasattr(self.publisher, "publish_weights_async")):
            metrics = {key: value for key, value in self._last_telemetry.items()
                       if isinstance(value, (bool, int, float, str)) and not (
                           isinstance(value, float) and not math.isfinite(value))}
            self.publisher.publish_weights_async(
                policy_version=self.policy_version,
                optimizer_step=self.optimizer_step,
                total_rows=self.total_rows,
                model_state=self.module.state_dict(),
                metrics=metrics,
                contract=self.contract,
            )
            self.published_version = self.policy_version
            return {
                "policy_version": self.policy_version,
                "optimizer_step": self.optimizer_step,
                "total_rows": self.total_rows,
                "async": True,
            }
        if hasattr(self.publisher, "flush_async"):
            self.publisher.flush_async()
        checkpoint = self.snapshot()
        if is_milestone and self.milestone_publisher is not None:
            # The hot root may be /dev/shm: a milestone flag there would pin
            # every full checkpoint against keep_recent forever and grow the
            # tmpfs for the whole 20h generation.  Keep the hot copy prunable;
            # only the persistent NFS publisher marks (and retains) milestones.
            record = self.publisher.publish(checkpoint, milestone=False)
            # Same full checkpoint, second atomic write into the persistent
            # root.  A crash between the two leaves the hot copy usable and the
            # milestone copy either complete or absent, never torn.
            self.milestone_publisher.publish(checkpoint, milestone=True)
        else:
            record = self.publisher.publish(checkpoint, milestone=milestone)
        self.published_version = checkpoint.policy_version
        return record

    def _publish_resumed_version_if_empty(self) -> dict[str, Any] | None:
        """Publish the restored vN weights when the hot root has no pointer.

        A resume can land on a new node / new ``/dev/shm`` directory while the
        inference role loaded the same full checkpoint.  Leaving the hot root
        empty until the next optimizer step is unnecessary; publish one
        weights-only vN immediately, without ever marking it a milestone.
        """
        if self.rank != 0 or self.publisher is None or self.optimizer_step <= 0:
            return None
        if self.publisher.latest(verify=False) is not None:
            return None
        return self.publish(milestone=False, async_weights=True)

    def _ensure_final_full_checkpoint(self) -> dict[str, Any] | None:
        """Leave the newest complete checkpoint (and pointer) at a normal exit.

        Live publication is asynchronous and weights-only between milestones, so
        the hottest version may never have been written as resumable state.  On a
        normal generation end (STOP/wall/steps) rank 0 writes one final milestone
        checkpoint: to the persistent root when ``local_publish`` configured one
        (the hot root is /dev/shm and must stay small/prunable), else to the hot
        root.  Re-running it when the target root already names this policy
        version is a no-op, so an idle or immediately-restored generation does
        not duplicate.
        """
        if self.rank != 0 or self.optimizer_step <= 0:
            return None
        publisher = (self.milestone_publisher if self.milestone_publisher is not None
                     else self.publisher)
        if publisher is None:
            return None
        if hasattr(publisher, "flush_async"):
            publisher.flush_async()
        existing = publisher.latest_full(verify=False)
        if (existing is not None
                and existing.get("policy_version") == self.policy_version):
            return {"published": False, "policy_version": self.policy_version}
        checkpoint = self.snapshot()
        publisher.publish(checkpoint, milestone=True)
        if self.published_version < self.policy_version:
            self.published_version = self.policy_version
        return {"published": True, "policy_version": self.policy_version,
                "publishers": 1}

    # -- optimizer instrumentation --------------------------------------
    def _step_pre_hook(self, optimizer: torch.optim.Optimizer,
                       _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        if self._distributed and self.model is self.module:
            started = time.perf_counter()
            for parameter in self.module.parameters():
                if parameter.grad is not None:
                    torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                    parameter.grad.div_(self.world_size)
            self._last_allreduce_ms = (time.perf_counter() - started) * 1000.0
        self._opt_started = time.perf_counter()

    def _step_post_hook(self, optimizer: torch.optim.Optimizer,
                        _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        self._last_opt_ms = (time.perf_counter() - getattr(
            self, "_opt_started", time.perf_counter())) * 1000.0

    def _sync(self) -> None:
        if self.config.sync_timing and self.device.type == "cuda":
            if self._h2d_prefetch is None:
                torch.cuda.synchronize(self.device)
            else:
                # The consumer orders only its own input event. A device-wide
                # fence also charges unrelated next-step copies to this update.
                torch.cuda.current_stream(self.device).synchronize()

    def _update_ema(self) -> None:
        decay = float(self.train_config.ema_decay)
        if self.train_config.ema_warmup:
            # A zero-initialized shadow at step 1 would otherwise stay biased
            # toward zero for ~1/(1-decay) updates.  Calibrate the first steps
            # (1, 2, ... -> 0.1, ...) until the configured long-horizon decay
            # takes over.  Gated because the frozen default recipe asserts the
            # exact historical first-step value.
            step = float(self.optimizer_step)
            decay = min(decay, (1.0 + step) / (10.0 + step))
        self._last_ema_decay = float(decay)
        targets = dict(self.ema.named_parameters())
        shadow: list[Tensor] = []
        live: list[Tensor] = []
        with torch.no_grad():
            for name, parameter in self.module.named_parameters():
                target = targets.get(name)
                if target is None or target.shape != parameter.shape:
                    raise Rl6RunnerError("rl6_ema_parameter_mismatch", name)
                shadow.append(target.detach())
                live.append(parameter.detach())
            # Vectorised EMA: two fused kernels for the whole model instead of
            # one mul_ + one add_ launch per parameter (~150 Python-loop launches).
            if shadow:
                torch._foreach_mul_(shadow, decay)
                torch._foreach_add_(shadow, live, alpha=1.0 - decay)
            buffers = dict(self.ema.named_buffers())
            for name, buffer in self.module.named_buffers():
                destination = buffers.get(name)
                if destination is not None and destination.shape == buffer.shape:
                    destination.copy_(buffer.detach())

    # -- one step --------------------------------------------------------
    @staticmethod
    def _unpack(value: Rl6TrainingBatch | tuple[Rl6GpuBatch, Rl6PpoTargets]
                ) -> Rl6TrainingBatch:
        if isinstance(value, Rl6TrainingBatch):
            return value
        if isinstance(value, tuple) and len(value) == 2:
            batch, targets = value
            if isinstance(batch, Rl6GpuBatch) and isinstance(targets, Rl6PpoTargets):
                return Rl6TrainingBatch(batch=batch, targets=targets,
                                        rows=batch.batch_size)
        raise TypeError("step_ppo requires Rl6TrainingBatch or (Rl6GpuBatch, Rl6PpoTargets)")

    @classmethod
    def _unpack_many(
            cls, shard_batch: Rl6TrainingBatch | tuple[Rl6GpuBatch, Rl6PpoTargets]
            | Rl6GpuBatch | Sequence[Rl6TrainingBatch
                                     | tuple[Rl6GpuBatch, Rl6PpoTargets]],
            targets: Rl6PpoTargets | None = None) -> list[Rl6TrainingBatch]:
        """Accept one microbatch, the two-tuple contract, or a list for accumulation."""
        if isinstance(shard_batch, tuple) and len(shard_batch) == 2 \
                and isinstance(shard_batch[0], Rl6GpuBatch) \
                and isinstance(shard_batch[1], Rl6PpoTargets):
            return [cls._unpack(shard_batch)]
        if isinstance(shard_batch, Sequence) and not isinstance(
                shard_batch, (str, bytes, Rl6TrainingBatch, Rl6GpuBatch)):
            return [cls._unpack(item) for item in shard_batch]
        if isinstance(shard_batch, Rl6GpuBatch) and targets is not None:
            shard_batch = (shard_batch, targets)
        return [cls._unpack(shard_batch)]

    def _prime_static_graph(self, batch: Rl6GpuBatch) -> bool:
        """Consume DDP's one-shot static-graph first-iteration all-reduce.

        ``static_graph=True`` routes the very first backward through DDP's
        delayed-all-reduce sink.  That sink is attached on the first *forward*
        even inside ``no_sync()``, so a first accumulated step would reduce the
        first microbatch before the later ones accumulate.  One zero-loss
        forward/backward with gradient synchronization primes the sink; the
        gradients are zeroed immediately and no optimizer step runs.
        """
        ddp = self.ddp
        if ddp is None or not getattr(ddp, "static_graph", False):
            return False
        if getattr(ddp, "_static_graph_delay_allreduce_enqueued", True):
            return False
        context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if self.device.type == "cuda" else contextlib.nullcontext())
        with context:
            self.optimizer.zero_grad(set_to_none=True)
            output = self.model(batch)
            scores = output.scores.float().masked_fill(~batch.action_valid, 0.0)
            logits = output.outcome_logits.float()
            logits = torch.where(torch.isfinite(logits), logits,
                                 torch.zeros_like(logits))
            probe = scores.sum() + logits.sum() + output.hp.float().sum()
            (probe * 0.0).backward()
        self.static_graph_primes += 1
        self.optimizer.zero_grad(set_to_none=True)
        return True

    def step_ppo(self, shard_batch: Rl6TrainingBatch | tuple[Rl6GpuBatch, Rl6PpoTargets]
                 | Rl6GpuBatch
                 | Sequence[Rl6TrainingBatch | tuple[Rl6GpuBatch, Rl6PpoTargets]],
                 targets: Rl6PpoTargets | None = None, *, publish: bool = False,
                 milestone: bool | None = None, elapsed_seconds: float = 0.0
                 ) -> dict[str, Any]:
        """One E2 PPO update over one microbatch or an accumulated sequence.

        A sequence of ``K`` microbatches is one optimizer step: DDP all-reduces
        only on the final microbatch's backward and the KL gate runs once over
        the summed numerator/count.
        """
        prepared = self._unpack_many(shard_batch, targets)
        if not prepared:
            raise Rl6RunnerError("rl6_empty_microbatch_sequence")
        for item in prepared:
            if item.rows != item.batch.batch_size:
                raise Rl6RunnerError("rl6_batch_row_count_mismatch",
                                     f"{item.rows}!={item.batch.batch_size}")
            if item.rows > self.train_config.microbatch_rows:
                raise Rl6RunnerError("rl6_batch_exceeds_microbatch_rows")
        self._last_opt_ms = 0.0
        self._last_allreduce_ms = 0.0
        router = self.shape_router
        rare_batches_before = router.rare_batches if router is not None else 0
        rare_rows_before = router.rare_rows if router is not None else 0
        compiled_batches_before = (router.compiled_batches
                                   if router is not None else 0)
        # Include the existing synchronization in the transfer phase. With
        # timing sync enabled this is wall time, not isolated CUDA memcpy time.
        # A producer-prefetched step is already on the device; its side-stream
        # event was ordered before the consumer stream in ``run_live``, so this
        # phase measures only the exposed copy tail (normally ~0) and never
        # recopies the same tensors.
        h2d_began = time.perf_counter()
        h2d_synced = False
        try:
            on_device = [_training_batch_on_device(item, self.device)
                         for item in prepared]
            moved = [item if ready else item.to(self.device)
                     for item, ready in zip(prepared, on_device, strict=True)]
            h2d_issue_ms = (time.perf_counter() - h2d_began) * 1000.0
            self._sync()
            h2d_synced = True
            h2d_ms = (time.perf_counter() - h2d_began) * 1000.0
            h2d_prefetched = all(on_device)
            rows = sum(item.rows for item in moved)
            decode_ms = sum(item.decode_ms for item in moved)
            pin_ms = sum(float(item.pin_ms) for item in prepared)
            update_began = time.perf_counter()
            # A100 BF16 trunk stream (the model's strict-FP32 score head and
            # outcome readout disable autocast internally).  CPU stays FP32:
            # autocast there is slower and is not the roofline this projects.
            context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                       if self.device.type == "cuda" else contextlib.nullcontext())
            with _GcPauseProbe() as gc_probe:
                if len(moved) > 1:
                    items = _bounded_ppo_items(moved, _LONG_SCENE_ROWS)
                    self._prime_static_graph(items[0][0])
                else:
                    items = [(moved[0].batch, moved[0].targets)]
                schedule_update = max(
                    0, self.optimizer_step - self._warmup_anchor_step)
                ema_anchor = (
                    self.ema if float(self.train_config.ema_kl_coef) > 0.0
                    else None)
                with context:
                    if len(items) == 1:
                        diagnostics = rl6_ppo_step(
                            self.model, self.optimizer, None, moved[0].batch,
                            moved[0].targets, self.train_config,
                            update=schedule_update,
                            elapsed_seconds=elapsed_seconds,
                            ema_anchor=ema_anchor,
                            validate_batch=False, validate_targets=False)
                    else:
                        diagnostics = rl6_ppo_step_accumulated(
                            self.model, self.optimizer, None,
                            items,
                            self.train_config, update=schedule_update,
                            elapsed_seconds=elapsed_seconds,
                            ema_anchor=ema_anchor,
                            validate_batch=False,
                            validate_targets=False)
                self._sync()
            update_ms = (time.perf_counter() - update_began) * 1000.0
            stepped = bool(diagnostics.get("stepped"))
            if stepped:
                self._update_ema()
                self.optimizer_step += 1
                self.total_rows += rows
                self.policy_version = self.optimizer_step
            snapshot_ms = 0.0
            if publish and stepped and self.policy_version > self.published_version:
                began = time.perf_counter()
                self.publish(milestone=milestone, async_weights=True)
                snapshot_ms = (time.perf_counter() - began) * 1000.0
            rows_per_second = (rows / (update_ms / 1000.0)
                               if update_ms > 0 else 0.0)
            telemetry = self._telemetry(
                diagnostics, rows=rows, decode_ms=decode_ms, update_ms=update_ms,
                h2d_ms=h2d_ms, snapshot_ms=snapshot_ms,
                rows_per_second=rows_per_second, grad_accum_steps=len(items),
                h2d_prefetched=h2d_prefetched,
                pin_ms=pin_ms, h2d_issue_ms=h2d_issue_ms,
                gc_pause_ms=gc_probe.pause_ms,
                compiled_route_batches=(
                    (router.compiled_batches - compiled_batches_before)
                    if router is not None else 0),
                rare_route_batches=(
                    (router.rare_batches - rare_batches_before)
                    if router is not None else 0),
                rare_route_rows=(
                    (router.rare_rows - rare_rows_before)
                    if router is not None else 0))
            self._last_telemetry = telemetry
            return telemetry
        finally:
            if not h2d_synced:
                try:
                    self._sync()
                    h2d_synced = True
                except BaseException:  # noqa: BLE001 - quarantine unknown horizon
                    h2d_synced = False
            if h2d_synced:
                self._release_pinned(prepared)
            else:
                self._quarantine_pinned(prepared)

    def step_distill(self, teacher_batch: Rl6DistillBatch, *, publish: bool = False,
                     milestone: bool | None = None, elapsed_seconds: float = 0.0
                     ) -> dict[str, Any]:
        """One short-policy distillation update (same optimizer/EMA/publication)."""
        self._last_opt_ms = 0.0
        self._last_allreduce_ms = 0.0
        h2d_began = time.perf_counter()
        moved = teacher_batch.to(self.device)
        self._sync()
        h2d_ms = (time.perf_counter() - h2d_began) * 1000.0
        update_began = time.perf_counter()
        context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if self.device.type == "cuda" else contextlib.nullcontext())
        with context:
            diagnostics = rl6_distill_step(
                self.model, self.optimizer, moved.batch, moved.teacher_probs,
                moved.outcome_targets, moved.hp_targets, config=self.train_config,
                ema=None, outcome_mask=moved.outcome_mask, hp_mask=moved.hp_mask,
                update=self.optimizer_step, elapsed_seconds=elapsed_seconds,
                validate_batch=False, validate_targets=False)
        self._sync()
        update_ms = (time.perf_counter() - update_began) * 1000.0
        if bool(diagnostics.get("stepped")):
            self._update_ema()
            self.optimizer_step += 1
            self.total_rows += moved.rows
            self.distill_rows += moved.rows
            self.policy_version = self.optimizer_step
        snapshot_ms = 0.0
        if publish and bool(diagnostics.get("stepped")) \
                and self.policy_version > self.published_version:
            began = time.perf_counter()
            self.publish(milestone=milestone, async_weights=True)
            snapshot_ms = (time.perf_counter() - began) * 1000.0
        rows_per_second = moved.rows / (update_ms / 1000.0) if update_ms > 0 else 0.0
        telemetry = {
            "mode": "distill",
            "rows": moved.rows,
            "rows_per_second": rows_per_second,
            "rows_per_hour": rows_per_second * 3600.0,
            "update_ms": update_ms,
            "decode_ms": moved.decode_ms,
            "h2d_ms": h2d_ms,
            "fwd_bwd_ms": max(0.0, update_ms - self._last_opt_ms),
            "opt_ms": self._last_opt_ms,
            "allreduce_ms": self._last_allreduce_ms,
            "snapshot_ms": snapshot_ms,
            "mfu_pct": mfu_percent(self.model_arch, rows_per_second, self.world_size),
            "policy_version": self.policy_version,
            "clip_frac": 0.0,
            "entropy_ratio": float(diagnostics.get("teacher_entropy", 0.0))
            / max(1.0, math.log(max(2, moved.batch.action_len))),
            "outcome_loss": float(diagnostics.get("outcome_loss", float("nan"))),
            "value_loss": float(diagnostics.get("outcome_loss", float("nan"))),
            "ema_decay": float(self.train_config.ema_decay),
            "student_kl": float(diagnostics.get("student_kl", float("nan"))),
            "distill_weight": float(diagnostics.get("distill_weight", float("nan"))),
            "grad_norm": float(diagnostics.get("grad_norm", 0.0)),
            "stepped": bool(diagnostics.get("stepped")),
            "lr_actor": float(diagnostics.get("lr_actor", 0.0)),
            "lr_head": float(diagnostics.get("lr_head", 0.0)),
            "head_lr_decoupled": bool(diagnostics.get("head_lr_decoupled", False)),
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
        }
        self._last_telemetry = telemetry
        return telemetry

    def _compiled_route_summary(self) -> dict[str, Any]:
        """Run-level compile routing evidence: warmed vs explicit rare route."""
        router = self.shape_router
        if router is None:
            return {
                "compiled_shapes": [],
                "compiled_rows": None,
                "compiled_route_batches": 0,
                "rare_route_batches": 0,
                "rare_route_rows": 0,
                "rare_route_shapes": {},
            }
        return {
            "compiled_shapes": [f"{scene}x{action}"
                                for scene, action in sorted(router.shapes)],
            "compiled_rows": router.rows,
            "compiled_route_batches": max(
                0, router.compiled_batches - self._warmup_compiled_batches),
            "rare_route_batches": int(router.rare_batches),
            "rare_route_rows": int(router.rare_rows),
            "rare_route_shapes": dict(sorted(router.rare_shapes.items())),
        }

    def _telemetry(self, diagnostics: dict[str, Any], *, rows: int, decode_ms: float,
                   update_ms: float, h2d_ms: float, snapshot_ms: float,
                   rows_per_second: float, grad_accum_steps: int = 1,
                   h2d_prefetched: bool = False,
                   compiled_route_batches: int = 0,
                   rare_route_batches: int = 0,
                   rare_route_rows: int = 0,
                   pin_ms: float = 0.0,
                   h2d_issue_ms: float = 0.0,
                   gc_pause_ms: float = 0.0,
                   producer_wait_ms: float = 0.0,
                   lookahead_active_during_update: bool = False,
                   lookahead_adopted_next: bool = False,
                   lookahead_adopted_this_step: bool = False,
                   ) -> dict[str, Any]:
        opt_ms = self._last_opt_ms
        allreduce_ms = self._last_allreduce_ms
        clip_frac = (float(diagnostics.get("clip_low_fraction", 0.0))
                     + float(diagnostics.get("clip_high_fraction", 0.0)))
        return {
            "mode": "ppo",
            "rows": rows,
            "rows_per_second": rows_per_second,
            "rows_per_hour": rows_per_second * 3600.0,
            "update_ms": update_ms,
            "decode_ms": decode_ms,
            "h2d_ms": h2d_ms,
            "h2d_issue_ms": float(h2d_issue_ms),
            "pin_ms": float(pin_ms),
            "gc_pause_ms": float(gc_pause_ms),
            "producer_wait_ms": float(producer_wait_ms),
            # One-step lookahead alignment, explicit: the update measured here
            # may overlap a lookahead started for the *next* step; adoption of
            # that lookahead is a fact of the following step.
            "lookahead_active_during_update": bool(lookahead_active_during_update),
            "lookahead_adopted_next": bool(lookahead_adopted_next),
            "lookahead_adopted_this_step": bool(lookahead_adopted_this_step),
            "lookahead_adopted_from_previous": bool(
                lookahead_adopted_this_step),
            "h2d_prefetched": bool(h2d_prefetched),
            "fwd_bwd_ms": max(0.0, update_ms - opt_ms - allreduce_ms),
            "opt_ms": opt_ms,
            "allreduce_ms": allreduce_ms,
            "allreduce_mode": ("ddp_reducer_fused" if self.ddp is not None
                               else ("explicit" if self._distributed else "single_process")),
            "snapshot_ms": snapshot_ms,
            "mfu_pct": mfu_percent(self.model_arch, rows_per_second, self.world_size),
            "policy_version": self.policy_version,
            "clip_frac": clip_frac,
            "clip_low_fraction": float(diagnostics.get("clip_low_fraction", 0.0)),
            "clip_high_fraction": float(diagnostics.get("clip_high_fraction", 0.0)),
            "rare_clip_high_fraction": float(
                diagnostics.get("rare_clip_high_fraction", 0.0)),
            "rare_policy_rows": int(diagnostics.get("rare_policy_rows", 0)),
            "ema_kl": float(diagnostics.get("ema_kl", 0.0)),
            "weight_decay": float(self.train_config.weight_decay),
            "clip_high": float(self.train_config.effective_clip_high),
            "entropy_ratio": float(diagnostics.get("entropy_normalized", 0.0)),
            "entropy_k2": float(diagnostics.get("entropy_k2", diagnostics.get("entropy_normalized", 0.0))),
            "entropy_all": float(diagnostics.get("entropy_all", diagnostics.get("entropy_normalized", 0.0))),
            "entropy_nats": float(diagnostics.get("entropy_nats", 0.0)),
            "outcome_loss": float(diagnostics.get("value_loss", 0.0))
            + float(diagnostics.get("terminal_loss", 0.0)),
            "value_loss": float(diagnostics.get("value_loss", 0.0)),
            "terminal_loss": float(diagnostics.get("terminal_loss", 0.0)),
            "loss": float(diagnostics.get("loss", 0.0)),
            "ema_decay": float(self.train_config.ema_decay),
            "ema_decay_effective": float(getattr(self, "_last_ema_decay", self.train_config.ema_decay)),
            "approx_kl": float(diagnostics.get("approx_kl", 0.0)),
            "approx_kl_k2": float(diagnostics.get("approx_kl_k2", diagnostics.get("approx_kl", 0.0))),
            "approx_kl_all": float(diagnostics.get("approx_kl_all", diagnostics.get("approx_kl", 0.0))),
            "grad_norm": float(diagnostics.get("grad_norm", 0.0)),
            "stepped": bool(diagnostics.get("stepped")),
            "kl_gate_triggered": bool(diagnostics.get("kl_gate_triggered", False)),
            "kl_synchronized": bool(diagnostics.get("kl_synchronized", False)),
            "policy_rows": int(diagnostics.get("policy_rows", 0)),
            "lr_actor": float(diagnostics.get("lr_actor", 0.0)),
            "lr_head": float(diagnostics.get("lr_head", 0.0)),
            "head_lr_decoupled": bool(diagnostics.get("head_lr_decoupled", False)),
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
            "microbatch_rows": rows // max(1, grad_accum_steps),
            "grad_accum_steps": grad_accum_steps,
            "rows_per_optimizer_step": rows,
            "no_sync_microbatches": int(diagnostics.get("no_sync_microbatches", 0)),
            "allreduce_per_optimizer_step": int(
                diagnostics.get("allreduce_per_optimizer_step", 0)),
            "compiled": bool(self.compiled),
            "compiled_route_batches": int(compiled_route_batches),
            "rare_route_batches": int(rare_route_batches),
            "rare_route_rows": int(rare_route_rows),
            "world_size": self.world_size,
        }

    def _release_pinned(self, batches: Sequence[Rl6TrainingBatch]) -> None:
        """Return every pooled host slot after its H2D copy has completed."""
        pool = self.pinned_pool
        if pool is None:
            return
        for batch in batches:
            pool.release(batch, device=self.device)

    def _drop_host_batches(
            self, host: Sequence[Rl6TrainingBatch] | None,
            device: Sequence[Rl6TrainingBatch] | None = None) -> None:
        """Synchronize then release pooled slots for batches we will not use."""
        if device:
            self._sync()
        self._release_pinned(list(host or ()) + list(device or ()))

    def _quarantine_pinned(self, batches: Sequence[Rl6TrainingBatch]) -> None:
        """Quarantine pooled slots whose H2D completion could not be verified."""
        pool = self.pinned_pool
        if pool is None:
            return
        for batch in batches:
            pool.quarantine(batch)

    def _release_dropped_prepared(self, prepared: Rl6PreparedIngest) -> None:
        """Release every pooled slot owned by a lookahead snapshot we discard.

        If a side-stream H2D copy failed to drain or waiting on its completion
        event raises, every affected slot is quarantined instead of recycled.
        """
        host = list(prepared.batches or ())
        device = list(prepared.device_batches or ())
        safe_to_release = not prepared.h2d_drain_failed
        if safe_to_release and device and prepared.device_event is not None \
                and self._h2d_prefetch is not None:
            try:
                self._h2d_prefetch.wait(prepared.device_event, device)
                self._sync()
            except BaseException:  # noqa: BLE001 - quarantine on unknown horizon
                safe_to_release = False
        if safe_to_release:
            self._release_pinned(host + device)
        else:
            self._quarantine_pinned(host + device)
        prepared.plan = None
        prepared.batches = None
        prepared.device_batches = None
        prepared.device_event = None

    # -- loops -----------------------------------------------------------
    def warmup_compile(self, *, scene_buckets: Sequence[int] | None = None,
                       action_buckets: Sequence[int] | None = None) -> float:
        """Compile the CUDA Inductor graph BEFORE the live timer starts.

        Runs one synthetic forward+backward pass per common bucket shape without
        modifying model weights, EMA, optimizer moments, or step counters, so
        step 1 inside ``run_live`` never stalls 60 s waiting for Triton builds.
        """
        if not self.compiled or self.device.type != "cuda":
            return 0.0
        started = time.perf_counter()
        cfg = self.model_config
        if scene_buckets or action_buckets:
            s_buckets = tuple(scene_buckets) if scene_buckets else (96, 128)
            a_buckets = tuple(action_buckets) if action_buckets else (16, 32)
            shapes = [(s_len, a_len) for s_len in s_buckets for a_len in a_buckets]
        elif self.config.tight_buckets:
            # R11's three ~23 s live stalls were new 48x32 and 64x64 guards (plus
            # the action-32/64 mask axis) that the old 6-shape warmup omitted.
            # Bound the warmup to those two observed misses; see the helper.
            shapes = rl6_warmup_shapes(
                short_scenes=self.config.short_scenes,
                action_bucket_8=self.config.action_bucket_8)
            if self.config.short_scenes:
                missing = rl6_missing_warmup_shapes(
                    shapes, action_bucket_8=self.config.action_bucket_8)
                if missing:
                    raise Rl6RunnerError(
                        "rl6_warmup_shapes_incomplete", repr(missing))
        else:
            shapes = [(128, 32)]
        if self.shape_router is not None:
            self.shape_router.set_shapes(
                shapes, rows=max(2, self.train_config.microbatch_rows))
        # The real microbatch can exceed 1024 rows (the 65,536-row recipe uses
        # 2,048); a capped warm-up shape would compile a second graph mid-run.
        rows = max(2, self.train_config.microbatch_rows)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        for s_len, a_len in shapes:
            batch = Rl6GpuBatch(
                entity_kind=torch.zeros((rows, s_len), dtype=torch.long, device=self.device),
                entity_def=torch.ones((rows, s_len), dtype=torch.long, device=self.device),
                entity_aux_def=torch.zeros((rows, s_len), dtype=torch.long, device=self.device),
                entity_zone=torch.zeros((rows, s_len), dtype=torch.long, device=self.device),
                entity_flags=torch.zeros((rows, s_len), dtype=torch.long, device=self.device),
                entity_nums=torch.zeros((rows, s_len, cfg.num_numeric_features),
                                        dtype=torch.float32, device=self.device),
                entity_num_mask=torch.ones((rows, s_len, cfg.num_numeric_features),
                                           dtype=torch.int8, device=self.device),
                scene_valid=torch.ones((rows, s_len), dtype=torch.bool, device=self.device),
                global_nums=torch.zeros((rows, cfg.num_global_features),
                                        dtype=torch.float32, device=self.device),
                global_mask=torch.ones((rows, cfg.num_global_features),
                                       dtype=torch.int8, device=self.device),
                action_kind=torch.zeros((rows, a_len), dtype=torch.long, device=self.device),
                action_src_idx=torch.zeros((rows, a_len), dtype=torch.long, device=self.device),
                action_dst_idx=torch.zeros((rows, a_len), dtype=torch.long, device=self.device),
                action_nums=torch.zeros((rows, a_len, cfg.num_action_numeric_features),
                                        dtype=torch.float32, device=self.device),
                action_num_mask=torch.ones((rows, a_len, cfg.num_action_numeric_features),
                                           dtype=torch.int8, device=self.device),
                action_valid=torch.ones((rows, a_len), dtype=torch.bool, device=self.device),
                entity_pos=torch.arange(s_len, dtype=torch.long, device=self.device)
                .unsqueeze(0).expand(rows, s_len).contiguous(),
                pos_mask=torch.ones((rows, s_len), dtype=torch.bool, device=self.device),
                floor=torch.zeros(rows, dtype=torch.long, device=self.device),
                bosses_cleared=torch.zeros(rows, dtype=torch.long, device=self.device),
                ascension=torch.zeros(rows, dtype=torch.long, device=self.device),
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.model(batch, validate=False)
            loss = (out.scores.float().sum() * 0.0
                    + out.outcome_logits.float().sum() * 0.0
                    + out.hp.float().sum() * 0.0)
            loss.backward()
            self.optimizer.zero_grad(set_to_none=True)
            # Drop the 2048-row static batch before allocating the next shape;
            # otherwise two full batches stay live at each loop boundary and the
            # 40 GiB warmup ceiling depends on allocator luck.
            del batch, out, loss
        self._sync()
        if self._distributed and _distributed_initialized() and self.world_size > 1:
            torch.distributed.barrier()
        if self.shape_router is not None:
            self._warmup_compiled_batches = self.shape_router.compiled_batches
        return (time.perf_counter() - started) * 1000.0

    def _agree_new_rows(self, ingest_error: str | None, local_count: int) -> None:
        """Prove every DDP rank ingested the same rank-0 path list.

        One MAX over ``[error, count, -count]`` catches both an ingest failure
        on any rank and a row-count divergence; no rank can advance to a step
        whose peer did not consume the same snapshot.
        """
        view = torch.tensor(
            [1 if ingest_error is not None else 0,
             local_count, -local_count],
            dtype=torch.int64, device=self.device)
        torch.distributed.all_reduce(view, op=torch.distributed.ReduceOp.MAX)
        any_error = int(view[0].item())
        max_count = int(view[1].item())
        min_count = -int(view[2].item())
        if any_error or max_count != min_count:
            raise Rl6RunnerError(
                "rl6_live_shard_view_mismatch",
                ingest_error or (
                    f"rank new_rows range [{min_count}, {max_count}] "
                    f"across {self.world_size} ranks; local={local_count}"))

    def _agree_decode_ok(self, decode_error: str | None) -> None:
        """Fail all DDP ranks together before entering step_ppo collectives."""
        flag = torch.tensor(
            [1 if decode_error is not None else 0],
            dtype=torch.int64, device=self.device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        if int(flag[0].item()):
            raise Rl6RunnerError(
                "rl6_live_decode_failed",
                decode_error or "peer rank failed during batch decode")

    def _agree_stop(self, local_stop: bool) -> bool:
        """Aggregate stop/SIGTERM across every DDP rank (never rank-0 only)."""
        flag = torch.tensor(
            [1 if local_stop else 0],
            dtype=torch.int64, device=self.device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(int(flag[0].item()))

    def _live_problem_context(
            self, dataset: Rl6ShardDataset, new_indices: Sequence[int], *,
            fresh_only: bool) -> tuple[list[Any] | None, bool, float]:
        """B2 replay weight and row view for one freshly ingested chunk."""
        return _live_problem_context(
            dataset, new_indices,
            problem_replay_weight=self.config.problem_replay_weight,
            fresh_only=fresh_only)

    def _live_step_plan(
            self, dataset: Rl6ShardDataset, new_indices: Sequence[int], *,
            step: int, epoch: int, seed: int, fresh_only: bool, no_wrap: bool,
            batch_rows_slice: Sequence[Any] | None,
            loss_problem_weight: float) -> Rl6LiveStepPlan:
        """Build the exact microbatches the sync loop would use for one step.

        The pure grouping logic lives in :func:`_live_step_grouping`, which the
        spawned CPU producer also calls; neither path touches ``dataset`` state
        or the trainer counters.
        """
        grouping = _live_step_grouping(
            dataset, new_indices, rank=self.rank, world_size=self.world_size,
            microbatch=self.train_config.microbatch_rows,
            accumulation=max(1, self.config.grad_accum_steps), seed=seed,
            step=step, epoch=epoch, fresh_only=fresh_only, no_wrap=no_wrap,
            problem_replay_weight=self.config.problem_replay_weight,
            compiled=self.compiled, short_scenes=self.config.short_scenes,
            action_bucket_8=self.config.action_bucket_8,
            batch_rows_slice=batch_rows_slice,
            loss_problem_weight=loss_problem_weight,
            has_problem_rows=batch_rows_slice is not None)
        return Rl6LiveStepPlan(
            step=step, epoch=epoch, rounds=grouping.rounds,
            groups_at=grouping.groups_at,
            batch_rows_slice=grouping.batch_rows_slice,
            has_problem_rows=grouping.has_problem_rows,
            loss_problem_weight=grouping.loss_problem_weight,
            use_balanced=grouping.use_balanced, local_len=grouping.local_len,
            dropped_tail_rows=grouping.dropped_tail_rows)

    def _producer_step_plan(
            self, chunk: _Rl6ProducerChunk, new_indices: Sequence[int], *,
            meta: Mapping[str, Any], groups: Sequence[Sequence[int]],
            step: int, epoch: int, seed: int, fresh_only: bool,
            no_wrap: bool) -> Rl6LiveStepPlan:
        """Reuse the child's round-0 plan; recompute later rounds identically.

        The production fresh path only ever consumes round 0, whose exact
        groups and metadata came back from the producer.  A later epoch (only
        possible in the non-fresh configuration) rebuilds the same pure
        grouping over the materialized chunk, so the shuffle/B2 seed cannot
        silently change.
        """
        frozen_groups = [list(group) for group in groups]

        def groups_at(round_index: int) -> list[Sequence[int]]:
            if int(round_index) == 0:
                return [list(group) for group in frozen_groups]
            rows_slice = ([chunk.rows[index] for index in new_indices]
                          if meta.get("has_problem_rows") else None)
            grouping = _live_step_grouping(
                chunk, new_indices, rank=self.rank,
                world_size=self.world_size,
                microbatch=self.train_config.microbatch_rows,
                accumulation=max(1, self.config.grad_accum_steps), seed=seed,
                step=step, epoch=epoch, fresh_only=fresh_only,
                no_wrap=no_wrap,
                problem_replay_weight=self.config.problem_replay_weight,
                compiled=self.compiled,
                short_scenes=self.config.short_scenes,
                action_bucket_8=self.config.action_bucket_8,
                batch_rows_slice=rows_slice,
                loss_problem_weight=float(meta["loss_problem_weight"]),
                has_problem_rows=bool(meta["has_problem_rows"]))
            return grouping.groups_at(int(round_index))

        return Rl6LiveStepPlan(
            step=step, epoch=epoch, rounds=int(meta["rounds"]),
            groups_at=groups_at, batch_rows_slice=None,
            has_problem_rows=bool(meta["has_problem_rows"]),
            loss_problem_weight=float(meta["loss_problem_weight"]),
            use_balanced=bool(meta["use_balanced"]),
            local_len=int(meta["local_len"]),
            dropped_tail_rows=int(meta["dropped_tail_rows"]))

    def _prepare_producer_ingest(
            self, source: Rl6LiveShardSource, page_paths: Sequence[str], *,
            step: int, epoch: int, seed: int, fresh_only: bool, no_wrap: bool,
            target_policy_version: int, min_policy_version: int,
            select_ms: float, selected_rows: int) -> Rl6PreparedIngest:
        """Thread body: one producer-owned derive+plan+decode+shm job.

        Unlike :func:`_prepare_ingest_task` this never calls
        ``source.prepare_ingest``: the spawned child opens and derives the page
        chunk exactly once, and the parent only rechecks cheap sidecar headers
        for the later adoption window.  Any failure is returned on the prepared
        object so the main loop can still fall back to its synchronous ingest.
        """
        started = time.perf_counter()
        provenance = {
            "target_policy_version": int(target_policy_version),
            "min_policy_version": int(min_policy_version),
            "select_ms": float(select_ms),
            "selected_paths": tuple(str(path) for path in page_paths),
            "selected_rows": int(selected_rows),
        }
        producer = self._cpu_producer
        if producer is None:
            return Rl6PreparedIngest(
                error=Rl6RunnerError("rl6_cpu_producer_closed"),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                **provenance)
        try:
            # Rank 0 already has these headers from selection; a non-zero rank
            # gets them here.  This is <1 KiB per page, never a page open, and
            # it is what makes ``adopt_prepared``'s freshness check local.
            source._ensure_page_meta([Path(path) for path in page_paths])
            source.poll_cycles += 1
            batches, meta = producer.run_prepare(
                page_paths=page_paths, rank=self.rank,
                world_size=self.world_size, seed=seed, step=step, epoch=epoch,
                round_index=0,
                accumulation=max(1, self.config.grad_accum_steps),
                problem_replay_weight=self.config.problem_replay_weight,
                fresh_only=fresh_only, no_wrap=no_wrap,
                compiled=self.compiled,
                short_scenes=self.config.short_scenes,
                action_bucket_8=self.config.action_bucket_8,
                min_new_rows=source.min_new_rows)
        except BaseException as error:  # noqa: BLE001 - re-raised after agreement
            return Rl6PreparedIngest(
                error=error,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                **provenance)
        wait_ms = (time.perf_counter() - started) * 1000.0
        prepared = Rl6PreparedIngest(
            elapsed_ms=float(meta.get("open_derive_ms", 0.0))
            + float(meta.get("plan_ms", 0.0)),
            batch_decode_ms=float(meta.get("decode_ms", 0.0))
            + float(meta.get("shm_write_ms", 0.0))
            + float(meta.get("copy_ms", 0.0)),
            producer_wait_ms=wait_ms,
            producer_open_derive_ms=float(meta.get("open_derive_ms", 0.0)),
            producer_plan_ms=float(meta.get("plan_ms", 0.0)),
            producer_decode_ms=float(meta.get("decode_ms", 0.0)),
            producer_shm_write_ms=float(meta.get("shm_write_ms", 0.0)),
            producer_copy_ms=float(meta.get("copy_ms", 0.0)),
            **provenance)
        if not int(meta.get("new_rows", 0)):
            if batches:
                self._drop_host_batches(batches)
            return prepared
        new_indices = [int(index) for index in meta["new_indices"]]
        chunk = source.producer_chunk(
            page_paths=meta["page_paths"], page_ids=meta["page_ids"],
            new_indices=new_indices, advantage_stats=meta["advantage_stats"],
            any_problem_rows=bool(meta["any_problem_rows"]))
        prepared.dataset = chunk
        prepared.page_paths = tuple(Path(path) for path in meta["page_paths"])
        prepared.new_page_ids = tuple(str(page_id)
                                      for page_id in meta["page_ids"])
        prepared.new_indices = new_indices
        prepared.plan = self._producer_step_plan(
            chunk, new_indices, meta=meta, groups=meta["groups"],
            step=step, epoch=epoch, seed=seed, fresh_only=fresh_only,
            no_wrap=no_wrap)
        prepared.batches = self._queue_device_batches(batches, prepared)
        return prepared

    def _decode_live_step(self, prepared: Rl6PreparedIngest, *,
                          step: int, epoch: int, seed: int,
                          fresh_only: bool, no_wrap: bool) -> None:
        """Producer stage: plan and decode round 0 of the next step.

        Runs in the single lookahead thread.  ``prepared.dataset`` is not yet
        the live snapshot, so this only reads immutable pages; the main thread
        still decides whether to adopt it.
        """
        if prepared.dataset is None or not prepared.new_indices:
            return
        batch_rows_slice, _has_problem_rows, loss_problem_weight = (
            self._live_problem_context(
                prepared.dataset, prepared.new_indices, fresh_only=fresh_only))
        plan = self._live_step_plan(
            prepared.dataset, prepared.new_indices, step=step, epoch=epoch,
            seed=seed, fresh_only=fresh_only, no_wrap=no_wrap,
            batch_rows_slice=batch_rows_slice,
            loss_problem_weight=loss_problem_weight)
        if plan.rounds < 1:
            return
        prepared.plan = plan
        if self._cpu_producer is not None:
            # The spawned process owns page open/derive/pack; this thread only
            # receives compact descriptors, copies each slot into pinned host
            # storage and returns the slot to the producer.
            submit_started = time.perf_counter()
            prepared.batches = self._cpu_producer.run_job(
                page_paths=prepared.dataset._page_paths,
                new_indices=prepared.new_indices, rank=self.rank,
                world_size=self.world_size, seed=seed, step=step, epoch=epoch,
                round_index=0,
                accumulation=max(1, self.config.grad_accum_steps),
                problem_replay_weight=self.config.problem_replay_weight,
                loss_problem_weight=loss_problem_weight,
                fresh_only=fresh_only, no_wrap=no_wrap,
                compiled=self.compiled,
                short_scenes=self.config.short_scenes,
                action_bucket_8=self.config.action_bucket_8,
                groups=plan.groups_at(0))
            prepared.producer_wait_ms = (
                time.perf_counter() - submit_started) * 1000.0
            prepared.batches = self._queue_device_batches(
                prepared.batches, prepared)
            return
        # Decode with the same worker width as the live prefetcher: a single
        # lookahead thread would serialise 16 microbatches and lose the wall
        # time the old bounded prefetcher already achieved.
        prefetcher = self._prefetcher(
            prepared.dataset, problem_replay_weight=loss_problem_weight)
        if prefetcher is None:
            return
        try:
            jobs = prefetcher.submit_many(plan.groups_at(0))
            prepared.batches = self._collect_live_batches(jobs, prepared)
        finally:
            prefetcher.close()

    def _collect_live_batches(
            self, jobs: Sequence[Rl6PrefetchJob],
            prepared: Rl6PreparedIngest) -> list[Rl6TrainingBatch]:
        """Collect decoded microbatches and queue their device copies.

        Each microbatch is queued as soon as it arrives, so the side stream
        overlaps the remaining decode as well as the current update.  The host
        batches are always returned; ``device_batches``/``device_event`` are
        set only when every batch was queued and the event was recorded.  A
        partial move is dropped and leaves the normal ``step_ppo`` copy path.
        """
        host: list[Rl6TrainingBatch] = [job.result() for job in jobs]
        return self._queue_device_batches(host, prepared)

    def _queue_device_batches(
            self, host: Sequence[Rl6TrainingBatch],
            prepared: Rl6PreparedIngest) -> list[Rl6TrainingBatch]:
        """Queue every host batch on the side H2D stream, if one is enabled."""
        mover = self._h2d_prefetch
        stream = mover.begin() if mover is not None else None
        device: list[Rl6TrainingBatch] = []
        failed = stream is None
        queued_any = False
        for batch in host:
            if failed:
                continue
            moved = mover.move_one(batch, stream)
            if moved is None:
                failed = True
                device = []
            else:
                queued_any = True
                device.append(moved)
        if mover is not None:
            prepared.h2d_issue_ms = mover.last_issue_ms
            prepared.h2d_prefetch_error = mover.last_error
        if (not failed and mover is not None and device
                and len(device) == len(host)):
            event = mover.finish(stream)
            if event is not None:
                prepared.device_batches = device
                prepared.device_event = event
                prepared.h2d_prefetch_rows = sum(batch.rows for batch in device)
                return list(host)
            prepared.h2d_prefetch_error = mover.last_error
            failed = True
        if (failed and queued_any and mover is not None
                and stream is not None and not mover.drain(stream)):
            # Earlier microbatches already queued non-blocking copies from the
            # host pinned slots on ``stream``.  Drain the copy stream before
            # falling back to host copies; if draining fails, quarantine the
            # host slots so they cannot be overwritten while in flight.
            prepared.h2d_drain_failed = True
            prepared.h2d_prefetch_error = mover.last_error
            self._quarantine_pinned(host)
        return list(host)

    def _start_ingest_lookahead(
            self, source: Rl6LiveShardSource, *,
            executor: ThreadPoolExecutor, distributed: bool,
            enabled: bool, step: int, epoch: int, seed: int,
            fresh_only: bool, no_wrap: bool,
            next_policy_version: int
            ) -> Rl6LookaheadTicket:
        """Select the next page chunk for the next *successful* version.

        The rank-0 broadcast is unconditional under DDP so an empty selection
        can never leave a peer waiting.  Only rank 0 scans/sorts/caps paths;
        every rank then opens exactly that list in ``prepare_ingest``.  When
        batch prefetch is enabled the same thread also decodes the next step's
        round 0, so its CPU work overlaps the current GPU update.

        The selection floor is ``next_policy_version - max_policy_lag``, not
        the current version's floor: the current update is about to advance the
        window by one, and a chunk whose oldest page is already at the old edge
        would be dropped whole on adoption.  Selection only omits those pages;
        it does not consume or evict them.  If this step is KL-skipped and the
        version does not move, the pages remain pending for the unchanged real
        window (and for the synchronous fallback when the lookahead is empty).
        """
        target_version = max(0, int(next_policy_version))
        max_lag = int(self.config.max_policy_lag)
        min_version = (max(0, target_version - max_lag)
                       if max_lag > 0 else 0)
        decode = None
        if self._cpu_producer is None and self.config.prefetch_workers:
            decode = functools.partial(
                self._decode_live_step, step=step, epoch=epoch, seed=seed,
                fresh_only=fresh_only, no_wrap=no_wrap)
        if distributed:
            payload: dict[str, Any] = {
                "enabled": False, "page_paths": [], "error": None,
                "reason": "disabled",
                "target_policy_version": target_version,
                "min_policy_version": min_version,
                "select_ms": 0.0, "selected_rows": 0,
                "oldest_page_version": 0, "newest_page_version": 0,
            }
            if self.rank == 0 and enabled:
                select_started = time.perf_counter()
                try:
                    paths = source.select_next_paths(
                        min_policy_version=min_version)
                    select_ms = (time.perf_counter() - select_started) * 1000.0
                    versions = [
                        source._page_policy_versions.get(Path(path), 0)
                        for path in paths]
                    payload = {
                        "enabled": bool(paths), "page_paths": paths,
                        "error": None,
                        "reason": None if paths else "empty_window",
                        "target_policy_version": target_version,
                        "min_policy_version": min_version,
                        "select_ms": select_ms,
                        "selected_rows": sum(
                            source._page_row_counts.get(Path(path), 0)
                            for path in paths),
                        "oldest_page_version": min(versions, default=0),
                        "newest_page_version": max(versions, default=0),
                    }
                except BaseException as error:  # noqa: BLE001
                    payload = {"enabled": False, "page_paths": [],
                               "error": repr(error),
                               "reason": "rank_zero_error",
                               "target_policy_version": target_version,
                               "min_policy_version": min_version,
                               "select_ms": (
                                   time.perf_counter() - select_started) * 1000.0,
                               "selected_rows": 0,
                               "oldest_page_version": 0,
                               "newest_page_version": 0}
            box: list[dict[str, Any]] = [payload]
            torch.distributed.broadcast_object_list(box, src=0)
            payload = box[0]
            if payload["error"] is not None:
                raise Rl6RunnerError("rl6_live_lookahead_rank_zero_failed",
                                     str(payload["error"]))
            if not payload["enabled"]:
                return Rl6LookaheadTicket(
                    reason=payload.get("reason") or "empty_window",
                    select_ms=float(payload.get("select_ms") or 0.0),
                    target_policy_version=target_version,
                    min_policy_version=min_version)
            paths = payload["page_paths"]
            select_ms = float(payload.get("select_ms") or 0.0)
            selected_rows = int(payload.get("selected_rows") or 0)
            oldest_version = int(payload.get("oldest_page_version") or 0)
            newest_version = int(payload.get("newest_page_version") or 0)
        else:
            if not enabled:
                return Rl6LookaheadTicket(
                    reason="disabled", target_policy_version=target_version,
                    min_policy_version=min_version)
            select_started = time.perf_counter()
            paths = source.select_next_paths(min_policy_version=min_version)
            select_ms = (time.perf_counter() - select_started) * 1000.0
            if not paths:
                return Rl6LookaheadTicket(
                    reason="empty_window", select_ms=select_ms,
                    target_policy_version=target_version,
                    min_policy_version=min_version)
            versions = [
                source._page_policy_versions.get(Path(path), 0)
                for path in paths]
            selected_rows = sum(
                source._page_row_counts.get(Path(path), 0) for path in paths)
            oldest_version = min(versions, default=0)
            newest_version = max(versions, default=0)
        if self._cpu_producer is not None:
            # The producer owns open/derive/plan/decode end to end; this thread
            # only submits the job, collects compact descriptors and queues the
            # H2D copies.  No page bytes are opened in the trainer process.
            future = executor.submit(
                self._prepare_producer_ingest, source, paths,
                step=step, epoch=epoch, seed=seed, fresh_only=fresh_only,
                no_wrap=no_wrap, target_policy_version=target_version,
                min_policy_version=min_version, select_ms=select_ms,
                selected_rows=selected_rows)
        else:
            future = executor.submit(
                _prepare_ingest_task, source, paths, decode=decode,
                on_decode_error=self._release_dropped_prepared,
                target_policy_version=target_version,
                min_policy_version=min_version, select_ms=select_ms,
                selected_rows=selected_rows)
        return Rl6LookaheadTicket(
            future=future, select_ms=select_ms,
            target_policy_version=target_version,
            min_policy_version=min_version,
            selected_pages=len(paths), selected_rows=selected_rows,
            oldest_page_version=oldest_version,
            newest_page_version=newest_version)

    def _prefetcher(self, dataset: Rl6ShardDataset, *,
                    problem_replay_weight: float = 1.0
                    ) -> Rl6BatchPrefetcher | None:
        if self.config.learner_cpu_producer or self._cpu_producer is not None:
            # Keep one unified decode path when the spawned CPU producer is on.
            return None
        if not self.config.prefetch_workers:
            return None
        workers = self.config.prefetch_workers
        return Rl6BatchPrefetcher(
            dataset, workers=workers, maxsize=max(4, workers * 2),
            pin_memory=self.config.pin_memory or self.device.type == "cuda",
            problem_replay_weight=problem_replay_weight,
            pinned_pool=self.pinned_pool)

    def _ensure_cpu_producer(self, source: Rl6LiveShardSource | None = None
                             ) -> Rl6CpuProducer | None:
        """Spawn the rank's long-lived CPU producer on first use (idempotent)."""
        if not self.config.learner_cpu_producer:
            return None
        if self._cpu_producer is not None:
            return self._cpu_producer
        if source is not None:
            bucket_spec = source.bucket_spec
            model_config = source.model_config
            advantage = source.advantage
            verify_pages = source.verify_pages
            require_committed = source.require_committed
        else:
            bucket_spec = rl6_bucket_spec_for_config(self.config)
            model_config = self.model_config
            advantage = self.config.advantage
            verify_pages = True
            require_committed = True
        self._cpu_producer = Rl6CpuProducer(
            vocabulary=self._cpu_producer_vocabulary,
            advantage=advantage, model_config=model_config,
            bucket_spec=bucket_spec,
            microbatch=self.train_config.microbatch_rows,
            pinned_pool=self.pinned_pool,
            verify_pages=verify_pages,
            require_committed=require_committed)
        return self._cpu_producer

    def _close_cpu_producer(self) -> None:
        producer, self._cpu_producer = self._cpu_producer, None
        if producer is not None:
            producer.close()

    def close(self) -> None:
        """Release the CPU producer, H2D side stream, then pinned staging."""
        self._close_cpu_producer()
        if self._h2d_prefetch is not None:
            self._h2d_prefetch.close()
            self._h2d_prefetch = None
        if self.pinned_pool is not None:
            self.pinned_pool.close()
            self.pinned_pool = None

    def __enter__(self) -> Rl6LiveTrainer:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _distributed_row_counts(self, local_rows: int,
                                local_successful: int) -> tuple[int, int]:
        """Sum processed / successful optimizer-step rows across all DDP ranks."""
        if not (self._distributed and _distributed_initialized()
                and self.world_size > 1):
            return local_rows, local_successful
        packed = torch.tensor([local_rows, local_successful], dtype=torch.int64,
                              device=self.device)
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        return int(packed[0].item()), int(packed[1].item())

    def run(self, *, dataset: Rl6ShardDataset, rows: int | None = None,
            steps: int | None = None, wall_seconds: float | None = None,
            publish_every: int | None = None, seed: int = 1,
            progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """The white-paper PPO loop over a shard dataset (B2 replay sampling)."""
        if not isinstance(dataset, Rl6ShardDataset):
            raise TypeError("run requires an Rl6ShardDataset")
        indices = dataset.rank_indices(self.rank, self.world_size)
        buffer = Rl6ReplayBuffer([dataset.rows[index] for index in indices],
                                 problem_replay_weight=self.config.problem_replay_weight,
                                 seed=seed + self.rank)
        # Dataset indices stay global; rebuild the mapping for sampled positions.
        global_indices = [indices[index] for index in buffer.epoch(shuffle=False)]
        target_rows = rows if rows is not None else self.train_config.dataset_rows
        accumulation = max(1, self.config.grad_accum_steps)
        rows_per_step = self.train_config.microbatch_rows * accumulation
        max_steps = (steps if steps is not None else
                     max(1, math.ceil(target_rows / rows_per_step)))
        every = publish_every or self.config.publish_every
        began = time.monotonic()
        start_rows = self.total_rows
        history: list[dict[str, Any]] = []
        step = 0
        prefetcher = self._prefetcher(dataset)

        def next_groups() -> list[list[int]]:
            return [
                [global_indices[index] for index in
                 buffer.sample(self.train_config.microbatch_rows)]
                for _ in range(accumulation)
            ]

        pending: list[Rl6PrefetchJob] | None = (
            prefetcher.submit_many(next_groups()) if prefetcher is not None else None)
        try:
            while step < max_steps:
                if wall_seconds is not None and time.monotonic() - began >= wall_seconds:
                    break
                if pending is not None:
                    batches = prefetcher.collect(pending) if prefetcher is not None \
                        else []
                    pending = None
                else:
                    batches = [dataset.batch(group, pin_memory=self.config.pin_memory)
                               for group in next_groups()]
                # Submit the next step before this one trains, so the worker
                # threads decode it while the GPU runs the current step.
                if (prefetcher is not None and step + 1 < max_steps
                        and (wall_seconds is None
                             or time.monotonic() - began < wall_seconds)):
                    pending = prefetcher.submit_many(next_groups())
                telemetry = self.step_ppo(
                    batches, publish=(self.rank == 0 and self.publisher is not None
                                      and (self.policy_version + 1) % every == 0),
                    elapsed_seconds=time.monotonic() - began)
                history.append(telemetry)
                if progress is not None and self.rank == 0:
                    progress(telemetry)
                step += 1
        finally:
            if prefetcher is not None:
                prefetcher.close()
        elapsed = time.monotonic() - began
        produced = self.total_rows - start_rows
        global_rows, global_successful = self._distributed_row_counts(
            produced, produced)
        summary = {
            "schema": RL6_RUN_SCHEMA,
            "mode": "ppo",
            "model_arch": self.model_arch,
            "device": str(self.device),
            "world_size": self.world_size,
            "rank": self.rank,
            "steps": step,
            "rows": produced,
            "rows_per_rank": produced,
            "global_rows": global_rows,
            "successful_optimizer_td_rows": global_successful,
            "elapsed_seconds": elapsed,
            "rows_per_hour": (produced / elapsed * 3600.0) if elapsed > 0 else 0.0,
            "global_rows_per_hour": ((global_rows / elapsed * 3600.0)
                                     if elapsed > 0 else 0.0),
            "mfu_pct": (mfu_percent(self.model_arch, global_rows / elapsed, self.world_size)
                        if elapsed > 0 else 0.0),
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "total_rows": self.total_rows,
            "grad_accum_steps": accumulation,
            "grad_accumulated": accumulation > 1,
            "ppo_epochs": int(self.config.ppo_epochs),
            "compiled": bool(self.compiled),
            **self._compiled_route_summary(),
            "prefetch_workers": int(self.config.prefetch_workers),
            "bf16_allreduce_active": bool(self.bf16_allreduce_active),
            "milestone_dir": self.config.milestone_dir,
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
            "head_lr_decoupled": True,
            "advantage": asdict(self.config.advantage),
            "advantage_stats": dataset.advantage_stats,
            "replay_slice_weights": buffer.slice_weights(),
            "replay_problem_weight": self.config.problem_replay_weight,
            "published_version": self.published_version,
            "last": history[-1] if history else None,
        }
        if self.publisher is not None and self.rank == 0:
            if hasattr(self.publisher, "flush_async"):
                self.publisher.flush_async()
            summary["latest_publication"] = self.publisher.latest()
        return summary

    def _run_live_shm(
            self, *, shard_root: str | os.PathLike[str] | None,
            vocabulary: Vocabulary | None,
            target_rows: int | None = None,
            steps: int | None = None,
            wall_seconds: float | None = None,
            poll_seconds: float = 0.05,
            publish_every: int | None = None, seed: int = 1,
            source: Any | None = None,
            progress: Callable[[dict[str, Any]], None] | None = None,
            step_metrics_dir: str | None = None,
            fresh_only: bool = True, min_new_rows: int = 0,
            no_wrap: bool = True,
            stop_event: threading.Event | None = None) -> dict[str, Any]:
        """Zero-re-decode SHM live PPO loop (RL6 R20 native path)."""
        from stpd.rl6_native.learner_source import (
            Rl6ShmChunkSource,
            Rl6ShmStepPlan,
        )
        if type(self.config.shm_name) is not str or not self.config.shm_name:
            raise Rl6RunnerError("rl6_shm_name_required")
        accumulation = max(1, self.config.grad_accum_steps)
        microbatch = self.train_config.microbatch_rows
        rows_per_step = microbatch * accumulation
        target = (target_rows if target_rows is not None
                  else self.train_config.dataset_rows)
        max_steps = (steps if steps is not None
                     else max(1, math.ceil(target / rows_per_step)))
        every = publish_every or self.config.publish_every
        distributed = bool(self._distributed and _distributed_initialized()
                           and self.world_size > 1)
        owns_source = False
        if source is None:
            shm_source = Rl6ShmChunkSource(
                self.config.shm_name,
                rank=self.rank, world_size=self.world_size,
                advantage=self.config.advantage,
                model_config=self.model_config,
                bucket_spec=rl6_bucket_spec_for_config(self.config),
                microbatch_rows=microbatch,
                grad_accum_steps=accumulation,
                step_rows=microbatch * accumulation * self.world_size,
                action_bucket_8=self.config.action_bucket_8,
                short_scenes=self.config.short_scenes,
                compiled=self.compiled,
                problem_replay_weight=self.config.problem_replay_weight,
                max_policy_lag=self.config.max_policy_lag,
                pin_memory=(self.config.pin_memory
                            or self.device.type == "cuda"))
            owns_source = True
        elif isinstance(source, Rl6ShmChunkSource):
            shm_source = source
        else:
            raise Rl6RunnerError("rl6_shm_source_type_invalid",
                                 type(source).__name__)

        def agree_error(local_error: str | None, code: str) -> None:
            if distributed:
                self._agree_decode_ok(local_error)
            if local_error is not None:
                raise Rl6RunnerError(code, local_error)

        use_fast_poll_wire = hasattr(shm_source, "poll_step_wire")

        def broadcast_select(step_index: int, policy_version: int
                             ) -> tuple[Any, dict[str, Any] | None]:
            if not distributed:
                try:
                    if use_fast_poll_wire:
                        wire = shm_source.poll_step_wire(
                            step=step_index, epoch=0, seed=seed,
                            current_policy_version=int(policy_version))
                        return None, ({"plan": wire, "error": None}
                                      if wire is not None else None)
                    plan = shm_source.select_step(
                        step=step_index, epoch=0, seed=seed,
                        current_policy_version=int(policy_version))
                except BaseException as error:  # noqa: BLE001
                    raise Rl6RunnerError("rl6_shm_select_failed",
                                         repr(error)) from error
                return plan, None
            payload: dict[str, Any] = {"plan": None, "error": None}
            local_plan = None
            if self.rank == 0:
                try:
                    if use_fast_poll_wire:
                        payload["plan"] = shm_source.poll_step_wire(
                            step=step_index, epoch=0, seed=seed,
                            current_policy_version=int(policy_version))
                    else:
                        local_plan = shm_source.select_step(
                            step=step_index, epoch=0, seed=seed,
                            current_policy_version=int(policy_version))
                        if local_plan is not None:
                            payload["plan"] = shm_source.serialize_plan(
                                local_plan)
                except BaseException as error:  # noqa: BLE001
                    payload["error"] = repr(error)
            outgoing = payload
            if self.rank == 0 and use_fast_poll_wire and payload["plan"] is not None:
                try:
                    outgoing = dict(payload, plan=shm_source.peer_wire(payload["plan"]))
                except Exception as error:
                    payload["error"] = repr(error)
            box = [outgoing]
            torch.distributed.broadcast_object_list(box, src=0)
            if self.rank != 0:
                payload = box[0]
            if payload["error"] is not None:
                raise Rl6RunnerError("rl6_shm_select_failed",
                                     str(payload["error"]))
            return (local_plan if self.rank == 0 else None), payload

        def start_plan(step_index: int, policy_version: int) -> Any | None:
            local_plan, payload = broadcast_select(step_index, policy_version)
            has_plan = (local_plan is not None if payload is None
                        else payload.get("plan") is not None)
            if not has_plan:
                return None
            local_error: str | None = None
            handle = None
            try:
                if local_plan is not None:
                    handle = shm_source.prefetch(local_plan)
                else:
                    assert payload is not None
                    handle = shm_source.prefetch(
                        None, wire_payload=payload["plan"])
            except BaseException as error:  # noqa: BLE001
                local_error = repr(error)
            agree_error(local_error, "rl6_shm_prefetch_failed")
            return handle

        rejected_plan_rows = 0

        def finish_plan(handle: Any | None) -> Any | None:
            nonlocal rejected_plan_rows
            if handle is None:
                return None
            local_error: str | None = None
            batches = None
            plan = None
            gather_ms = 0.0
            slot_id = int(handle.slot_id)
            try:
                batches = shm_source.complete_prefetch(handle)
                plan = handle.plan
                gather_ms = float(handle.gather_ms)
            except BaseException as error:  # noqa: BLE001
                local_error = repr(error)
                shm_source.abort_prefetch(handle)
            agree_error(local_error, "rl6_shm_prefetch_failed")
            if batches is None or plan is None:
                raise Rl6RunnerError("rl6_shm_prefetch_no_batches")
            fresh, stale = shm_source.validate_plan_freshness(
                plan, self.policy_version)
            stale_flag = 0 if fresh else 1
            if distributed:
                flag = torch.tensor([stale_flag], dtype=torch.int64,
                                    device=self.device)
                torch.distributed.all_reduce(
                    flag, op=torch.distributed.ReduceOp.MAX)
                stale_flag = int(flag[0].item())
            if stale_flag:
                shm_source.release_slot(slot_id)
                rejected_plan_rows += sum(c.row_count for c in plan.chunks)
                shm_source.note_stale_dropped(int(stale))
                advance_err: str | None = None
                if self.rank == 0:
                    try:
                        shm_source.advance_consumed(plan=plan)
                    except BaseException as error:  # noqa: BLE001
                        advance_err = repr(error)
                agree_error(advance_err, "rl6_shm_advance_failed")
                return "stale"
            return (plan, batches, slot_id, gather_ms)

        def advance_current(plan: Rl6ShmStepPlan
                            ) -> tuple[int, int]:
            local_error: str | None = None
            seq = 0
            tail = 0
            if self.rank == 0:
                try:
                    shm_source.advance_consumed(plan=plan)
                    seq = int(shm_source._last_consumed_seq)
                    tail = int(shm_source._last_safe_tail)
                except BaseException as error:  # noqa: BLE001
                    local_error = repr(error)
            agree_error(local_error, "rl6_shm_advance_failed")
            return seq, tail

        def agree_stale_flag(flag_value: int) -> int:
            if not distributed:
                return int(flag_value)
            flag = torch.tensor([int(flag_value)], dtype=torch.int64,
                                device=self.device)
            torch.distributed.all_reduce(flag,
                                         op=torch.distributed.ReduceOp.MAX)
            return int(flag[0].item())

        metrics = ((Path(step_metrics_dir) /
                    f"rl6-steps-rank{self.rank}.jsonl").open(
                        "w", encoding="utf-8") if step_metrics_dir else None)
        began = time.monotonic()
        start_rows = self.total_rows
        history: list[dict[str, Any]] = []
        step = 0
        idle_polls = 0
        dropped_tail_rows = 0
        final_checkpoint_seconds = 0.0
        final_full: dict[str, Any] | None = None
        last_advantage_stats: dict[str, Any] | None = None
        current: tuple[Any, list[Rl6TrainingBatch], int, float] | None = None
        previous_gc = gc.get_threshold()
        step_probe = _GcPauseProbe()
        try:
            if self.compiled and self.device.type == "cuda":
                self.warmup_compile()
            self._publish_resumed_version_if_empty()
            admission = os.environ.get("FC_RL6_SHM_ADMISSION_FILE")
            if admission:
                if distributed:
                    torch.distributed.barrier()
                if self.rank == 0:
                    # Do not charge learner compilation to the concurrent window.
                    if window_start := os.environ.get("FC_RL6_WINDOW_START_FILE"):
                        Path(window_start).write_text(f"{time.time()}\n", encoding="utf-8")
                    Path(admission).write_text("ready\n", encoding="utf-8")
            # The trainer and prefetch thread share one interpreter. Keep
            # cyclic collection enabled and restore caller policy on exit.
            if os.environ.get("FC_RL6_SHM_GC_BATCH") == "1" and previous_gc[0]:
                # Avoid simultaneous full-heap walks during background
                # derivation and PPO. Still collect all generations.
                gc.set_threshold(max(7000, previous_gc[0]), previous_gc[1],
                                 max(60, previous_gc[2]))
            if metrics is not None:
                step_probe.__enter__()
            began = time.monotonic()
            while step < max_steps:
                step_probe.pause_ms = 0.0
                gc_before = gc.get_stats() if metrics is not None else None
                elapsed = time.monotonic() - began
                timed_out = bool(stop_event is not None and stop_event.is_set())
                timed_out = timed_out or (wall_seconds is not None
                                          and elapsed >= wall_seconds)
                if distributed:
                    timed_out = self._agree_stop(timed_out)
                if timed_out:
                    break
                acquire_start = time.monotonic()
                if current is None:
                    idle_polls = 0
                    while True:
                        elapsed = time.monotonic() - began
                        timed_out = bool(stop_event is not None
                                         and stop_event.is_set())
                        timed_out = timed_out or (
                            wall_seconds is not None
                            and elapsed >= wall_seconds)
                        if distributed:
                            timed_out = self._agree_stop(timed_out)
                        if timed_out:
                            break
                        handle = start_plan(step, self.policy_version)
                        if handle is None:
                            idle_polls += 1
                            if wall_seconds is None and idle_polls >= 1:
                                break
                            delay = float(poll_seconds)
                            if wall_seconds is not None:
                                delay = min(
                                    delay,
                                    max(0.0, wall_seconds - elapsed))
                            if delay > 0:
                                time.sleep(delay)
                            continue
                        result = finish_plan(handle)
                        if result == "stale":
                            idle_polls += 1
                            continue
                        if result is None:
                            continue
                        plan, batches, slot_id, gather_ms = result
                        current = (plan, batches, slot_id, gather_ms)
                        break
                    if current is None:
                        break
                acquire_ms = (time.monotonic() - acquire_start) * 1000
                plan, batches, slot_id, gather_ms = current
                current = None
                step_started = time.monotonic()
                timed_out = bool(stop_event is not None
                                 and stop_event.is_set())
                timed_out = timed_out or (
                    wall_seconds is not None
                    and time.monotonic() - began >= wall_seconds)
                if distributed:
                    timed_out = self._agree_stop(timed_out)
                submit_start = time.monotonic()
                next_handle = None
                if step + 1 < max_steps and not timed_out:
                    next_handle = start_plan(step + 1, self.policy_version + 1)
                submit_ms = (time.monotonic() - submit_start) * 1000
                try:
                    telemetry = self.step_ppo(
                        batches,
                        publish=(self.rank == 0 and self.publisher is not None
                                 and (self.policy_version + 1) % every == 0),
                        elapsed_seconds=time.monotonic() - began)
                except BaseException:
                    if next_handle is not None:
                        shm_source.abort_prefetch(next_handle)
                    shm_source.release_slot(slot_id)
                    raise
                sync_start = time.monotonic()
                if distributed:
                    torch.distributed.barrier()
                barrier_ms = (time.monotonic() - sync_start) * 1000
                rank_skew = 0.0
                if distributed:
                    local_ms = float(plan.derive_ms + gather_ms)
                    packed = torch.tensor(
                        [local_ms, -local_ms], dtype=torch.float64,
                        device=self.device)
                    torch.distributed.all_reduce(
                        packed, op=torch.distributed.ReduceOp.MAX)
                    max_ms = float(packed[0].item())
                    min_ms = -float(packed[1].item())
                    rank_skew = max(0.0, max_ms - min_ms)
                    shm_source.set_rank_skew_ms(rank_skew)
                shm_source.release_slot(slot_id)
                advanced_seq, advanced_tail = advance_current(plan)
                wait_start = time.monotonic()
                next_result = finish_plan(next_handle) if next_handle is not None else None
                wait_ms = (time.monotonic() - wait_start) * 1000
                dropped_tail_rows += int(plan.dropped_tail_rows)
                last_advantage_stats = dict(plan.advantage_stats)
                labels = plan.microbatch_shape_labels()
                shape_counts: dict[str, int] = {}
                for label in labels:
                    shape_counts[label] = shape_counts.get(label, 0) + 1
                telemetry.update({
                    "ingest_ms": float(plan.poll_ms + plan.derive_ms
                                       + gather_ms),
                    "batch_build_ms": float(gather_ms),
                    "prefetch_wait_ms": wait_ms,
                    "prefetch_submit_ms": submit_ms,
                    "shm_poll_ms": float(plan.poll_ms),
                    "shm_derive_ms": float(plan.derive_ms),
                    "shm_gather_ms": float(gather_ms),
                    "shm_chunks_consumed": len(plan.chunks),
                    "shm_stale_chunks_dropped": int(plan.stale_dropped),
                    "shm_microbatch_shapes": labels,
                    "shm_microbatch_shape_counts": dict(sorted(
                        shape_counts.items())),
                    "shm_rank_skew_ms": float(rank_skew),
                    "shm_advanced_consumed_seq": int(advanced_seq),
                    "shm_advanced_safe_tail": int(advanced_tail),
                    "shm_prefetched_next": bool(
                        next_result is not None and next_result != "stale"),
                    "shm_chunks_total": len(plan.chunks),
                    "plan_step": plan.step, "plan_epoch": plan.epoch,
                    "step_wall_ms": (time.monotonic() - step_started) * 1000.0,
                    "dropped_tail_rows": dropped_tail_rows,
                    "b2_loss_weighted": (
                        plan.loss_problem_weight != 1.0),
                    "advantage_stats": dict(plan.advantage_stats),
                })
                history.append(telemetry)
                if metrics is not None:
                    assert gc_before is not None
                    adv_stats = plan.advantage_stats or {}
                    shm_diag = shm_source.diagnostics()
                    metrics.write(json.dumps({
                        **{key: telemetry[key] for key in (
                            "loss", "value_loss", "terminal_loss", "entropy_ratio",
                            "entropy_k2", "entropy_all",
                            "approx_kl_k2", "approx_kl_all",
                            "grad_norm", "lr_actor", "lr_head", "ema_decay",
                            "clip_frac", "policy_rows")},
                        "gc_threshold": gc.get_threshold(),
                        "opt_ms": telemetry["opt_ms"],
                        "allreduce_ms": telemetry["allreduce_ms"],
                        "fwd_bwd_ms": telemetry["fwd_bwd_ms"],
                        "gc_collections": [after["collections"] - before["collections"]
                                           for before, after in zip(
                                               gc_before, gc.get_stats(), strict=True)],
                        "gc_step_ms": step_probe.pause_ms,
                        "gc_update_ms": telemetry["gc_pause_ms"],
                        "h2d_ms": telemetry["h2d_ms"],
                        "h2d_issue_ms": telemetry["h2d_issue_ms"],
                        "t": time.time(), "step": step + 1,
                        "rows": telemetry["rows"],
                        "stepped": telemetry["stepped"],
                        "policy_version": telemetry["policy_version"],
                        "update_ms": telemetry["update_ms"],
                        "step_wall_ms": telemetry["step_wall_ms"],
                        "ingest_ms": telemetry["ingest_ms"],
                        "kl_gate_triggered": telemetry["kl_gate_triggered"],
                        "approx_kl": telemetry["approx_kl"],
                        "snapshot_ms": telemetry.get("snapshot_ms"),
                        "acquire_ms": acquire_ms,
                        "post_update_barrier_ms": barrier_ms,
                        "retire_ms": (wait_start - sync_start) * 1000 - barrier_ms,
                        "prefetch_wait_ms": wait_ms,
                        "prefetch_submit_ms": submit_ms,
                        "step_tail_rows": int(plan.dropped_tail_rows),
                        "peak_reserved_bytes": (
                            torch.cuda.max_memory_reserved(self.device)
                            if self.device.type == "cuda" else 0),
                        "shm_poll_ms": telemetry["shm_poll_ms"],
                        "shm_derive_ms": telemetry["shm_derive_ms"],
                        "shm_gather_ms": telemetry["shm_gather_ms"],
                        "shm_chunks_consumed": telemetry["shm_chunks_consumed"],
                        "shm_stale_chunks_dropped": telemetry[
                            "shm_stale_chunks_dropped"],
                        "shm_expired_rows": int(shm_diag.get("expired_rows", 0)),
                        "shm_future_rows": int(shm_diag.get("future_rows", 0)),
                        "shm_selected_rows": int(shm_diag.get("selected_rows", 0)),
                        "shm_pending_rows": int(shm_diag.get("pending_rows", 0)),
                        "shm_microbatch_shapes": telemetry[
                            "shm_microbatch_shapes"],
                        "shm_microbatch_rows": [len(group) for group in plan.groups],
                        "shm_rank_skew_ms": telemetry["shm_rank_skew_ms"],
                        "weight_decay": telemetry["weight_decay"],
                        "clip_high": telemetry["clip_high"],
                        "rare_clip_high_fraction": telemetry["rare_clip_high_fraction"],
                        "rare_policy_rows": telemetry["rare_policy_rows"],
                        "shm_prefetched_next": telemetry[
                            "shm_prefetched_next"],
                        "plan_step": telemetry["plan_step"],
                        "plan_epoch": telemetry["plan_epoch"],
                        "dropped_tail_rows": dropped_tail_rows,
                        "chunk_len_mean": adv_stats.get("chunk_len_mean"),
                        "effective_trajectory_len_mean": adv_stats.get(
                            "effective_trajectory_len_mean"),
                        "chunk_version_span_mean": adv_stats.get(
                            "chunk_version_span_mean"),
                        "chunk_version_span_max": adv_stats.get(
                            "chunk_version_span_max"),
                        "combat_hp_valid_rate": adv_stats.get(
                            "combat_hp_valid_rate"),
                        "k2_policy_row_rate": adv_stats.get(
                            "k2_policy_row_rate"),
                        "combat_rows": (
                            adv_stats["combat"].get("rows")
                            if isinstance(adv_stats.get("combat"), dict)
                            else adv_stats.get("combat_rows")),
                        "noncombat_rows": (
                            adv_stats["noncombat"].get("rows")
                            if isinstance(adv_stats.get("noncombat"), dict)
                            else adv_stats.get("noncombat_rows")),
                    }) + "\n")
                    metrics.flush()
                if progress is not None and self.rank == 0:
                    progress(telemetry)
                step += 1
                if next_result is not None and next_result != "stale":
                    next_plan, next_batches, next_slot, next_gather = (
                        next_result)
                    current = (next_plan, next_batches, next_slot,
                               next_gather)
            # No further SHM rows can be consumed. Let the workers drain
            # during the final checkpoint and distributed teardown. The job
            # wrapper still owns STOP, exit codes and the full wall window.
            if self.rank == 0 and (drain := os.environ.get("FC_RL6_SHM_DRAIN_FILE")):
                with (contextlib.suppress(FileExistsError),
                      Path(drain).open("x", encoding="utf-8") as stream):
                    stream.write(f"{time.time()}\n")
                if admission:
                    # Negative directory caches may hide new DRAIN files.
                    # Update the existing admission file for close-to-open reads.
                    Path(admission).write_text("drain\n", encoding="utf-8")
            checkpoint_started = time.monotonic()
            final_full = self._ensure_final_full_checkpoint()
            final_checkpoint_seconds = time.monotonic() - checkpoint_started
        finally:
            if gc.get_threshold() != previous_gc:
                gc.set_threshold(*previous_gc)
            if metrics is not None:
                step_probe.__exit__()
                metrics.close()
            if owns_source:
                shm_source.close()
        elapsed = time.monotonic() - began - final_checkpoint_seconds
        produced = self.total_rows - start_rows
        global_rows, global_successful = self._distributed_row_counts(
            produced, produced)
        shm_diag = shm_source.diagnostics()
        if self.rank == 0:
            shm_diag["rejected_plan_rows"] = rejected_plan_rows
            shm_diag["unused_prefetch_rows"] = (
                sum(c.row_count for c in current[0].chunks) if current is not None else 0)
        summary = {
            "schema": RL6_RUN_SCHEMA,
            "mode": "ppo",
            "model_arch": self.model_arch,
            "device": str(self.device),
            "world_size": self.world_size,
            "rank": self.rank,
            "steps": step,
            "rows": produced,
            "rows_per_rank": produced,
            "global_rows": global_rows,
            "successful_optimizer_td_rows": global_successful,
            "elapsed_seconds": elapsed,
            "rows_per_hour": (produced / elapsed * 3600.0) if elapsed > 0 else 0.0,
            "global_rows_per_hour": ((global_rows / elapsed * 3600.0)
                                     if elapsed > 0 else 0.0),
            "mfu_pct": (mfu_percent(self.model_arch, global_rows / elapsed,
                                    self.world_size)
                        if elapsed > 0 else 0.0),
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "total_rows": self.total_rows,
            "grad_accum_steps": accumulation,
            "grad_accumulated": accumulation > 1,
            "ppo_epochs": int(self.config.ppo_epochs),
            "compiled": bool(self.compiled),
            "compile_mode": self.config.compile_mode,
            **self._compiled_route_summary(),
            "prefetch_workers": int(self.config.prefetch_workers),
            "learner_cpu_producer": bool(self.config.learner_cpu_producer),
            "r20_native": True,
            "shm_name": self.config.shm_name,
            "action_bucket_8": bool(self.config.action_bucket_8),
            "pinned_pool": (self.pinned_pool.stats()
                            if self.pinned_pool is not None else None),
            "prefetch_h2d": bool(self._h2d_prefetch is not None
                                 and self._h2d_prefetch.enabled),
            "bf16_allreduce_active": bool(self.bf16_allreduce_active),
            "milestone_dir": self.config.milestone_dir,
            "dropped_tail_rows": dropped_tail_rows,
            "stale_pages_skipped": 0,
            "stale_rows_skipped": 0,
            "pages_cleaned": 0,
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
            "head_lr_decoupled": True,
            "advantage": asdict(self.config.advantage),
            "advantage_stats": last_advantage_stats,
            "replay_problem_weight": self.config.problem_replay_weight,
            "shm_poll_ms": float(shm_diag.get("shm_poll_ms", 0.0)),
            "shm_derive_ms": float(shm_diag.get("shm_derive_ms", 0.0)),
            "shm_gather_ms": float(shm_diag.get("shm_gather_ms", 0.0)),
            "shm_chunks_consumed": int(shm_diag.get(
                "shm_chunks_consumed", 0)),
            "shm_stale_chunks_dropped": int(shm_diag.get(
                "shm_stale_chunks_dropped", 0)),
            "shm_microbatch_shapes": list(shm_diag.get(
                "shm_microbatch_shapes", [])),
            "shm_rank_skew_ms": float(shm_diag.get("shm_rank_skew_ms", 0.0)),
            "shm": shm_diag,
            "live_shards": {
                "root": (str(shard_root) if shard_root is not None
                         else self.config.shm_name),
                "shm_name": self.config.shm_name,
                "pages_consumed": 0,
                "poll_cycles": 0,
                "stale_pages_skipped": 0,
                "stale_rows_skipped": 0,
                "pages_cleaned": 0,
                "dropped_tail_rows": dropped_tail_rows,
                "dedupe_key": "chunk_seq",
                "ddp_rank_zero_broadcast": distributed,
                "lookahead_ingests": 0,
                "lookahead_rows": 0,
                "lookahead_wait_ms": 0.0,
                "lookahead_prepare_ms": 0.0,
                "lookahead_batch_ms": 0.0,
                "lookahead_attempts": 0,
                "lookahead_selections": 0,
                "lookahead_rejections": 0,
                "lookahead_not_started": 0,
                "lookahead_empty_windows": 0,
                "lookahead_reject_reasons": {},
                "lookahead_wasted_ms": 0.0,
                "lookahead_retry_ingests": 0,
                "lookahead_retry_ingest_ms": 0.0,
                "lookahead_plans_used": 0,
                "lookahead_unused_plans": 0,
                "lookahead_pending_waste_ms": 0.0,
                "lookahead_pending_rejections": 0,
                "lookahead_pending_reasons": {},
                "pages_cached": 0,
                "rows_cached": 0,
                "cache_hit_pages": 0,
                "cache_hit_rows": 0,
            },
            "final_full_checkpoint": final_full,
            "published_version": self.published_version,
            "last": history[-1] if history else None,
        }
        if self.publisher is not None and self.rank == 0:
            if hasattr(self.publisher, "flush_async"):
                self.publisher.flush_async()
            summary["latest_publication"] = self.publisher.latest()
        return summary

    def run_live(self, *, shard_root: str | os.PathLike[str] | None = None,
                 vocabulary: Vocabulary | None = None,
                 target_rows: int | None = None,
                 steps: int | None = None,
                 wall_seconds: float | None = None,
                 poll_seconds: float = 0.05,
                 publish_every: int | None = None, seed: int = 1,
                 source: Rl6LiveShardSource | None = None,
                 progress: Callable[[dict[str, Any]], None] | None = None,
                 step_metrics_dir: str | None = None, fresh_only: bool = False,
                 min_new_rows: int = 0, no_wrap: bool = False,
                 stop_event: threading.Event | None = None
                 ) -> dict[str, Any]:
        """PPO over a live shard directory, rescanning it on every iteration.

        Newly finalized pages are ingested once (deduplicated by ``page_id``);
        already consumed pages still participate in episode assembly, so a page
        that adds a later step or the terminal row repairs the assembled target.

        Under DDP only rank 0 scans the directory.  It broadcasts
        ``{"stop", "page_paths", "cache_paths", "error"}`` every poll; every rank
        rebuilds the identical dataset from the broadcast path list, verifies the
        same new-row count, and only then takes its ``rank % world_size`` strided
        slice.  Each round therefore executes the exact same number of collectives
        on every rank (a short final slice is wrapped, never dropped), which is
        what keeps a live, uneven shard stream from deadlocking.

        Two bounded input-path optimizations sit around that contract.  While
        no full step is ready, both ranks open/verify the rank-0 ``cache_paths``
        hint list into an idle page cache; selection still belongs to rank 0 and
        ingest still verifies any page the cache missed.  When a whole next step
        is already available, one lookahead thread prepares it while the current
        update runs; the main loop rechecks membership and the policy-version
        window before adopting it, and a rank-0 stop handshake prevents a peer
        from adopting a chunk another rank abandoned at shutdown.
        """
        if self.config.shm_name is not None:
            return self._run_live_shm(
                shard_root=shard_root, vocabulary=vocabulary,
                target_rows=target_rows, steps=steps,
                wall_seconds=wall_seconds, poll_seconds=poll_seconds,
                publish_every=publish_every, seed=seed, source=source,
                progress=progress, step_metrics_dir=step_metrics_dir,
                fresh_only=fresh_only, min_new_rows=min_new_rows,
                no_wrap=no_wrap, stop_event=stop_event)
        if fresh_only and (self.config.ppo_epochs != 1 or
                           (self.world_size > 1 and self.train_config.microbatch_rows < 2)):
            raise Rl6RunnerError("rl6_fresh_only_requires_single_epoch_and_balanced_microbatches")
        if source is None:
            bucket_spec = rl6_bucket_spec_for_config(self.config)
            source = Rl6LiveShardSource(
                shard_root, vocabulary=vocabulary,
                advantage=self.config.advantage,
                model_config=self.model_config,
                bucket_spec=bucket_spec,
                require_committed=True,
                cleanup_consumed=(self.config.cleanup_consumed_shards
                                  and self.rank == 0))
        if fresh_only or no_wrap:
            source.min_new_rows = max(source.min_new_rows, self.world_size)
        if min_new_rows > 0:
            source.min_new_rows = max(source.min_new_rows, int(min_new_rows))
        target = (target_rows if target_rows is not None
                  else self.train_config.dataset_rows)
        accumulation = max(1, self.config.grad_accum_steps)
        microbatch = self.train_config.microbatch_rows
        rows_per_step = microbatch * accumulation
        max_steps = (steps if steps is not None
                     else max(1, math.ceil(target / rows_per_step)))
        every = publish_every or self.config.publish_every
        distributed = bool(self._distributed and _distributed_initialized()
                           and self.world_size > 1)
        if source.max_batch_rows <= 0:
            per_refresh = rows_per_step * self.world_size
            if fresh_only:
                # One refresh == exactly one optimizer step.  The old 2x cap
                # forced two back-to-back steps on the same snapshot, so the
                # second step always trained on +1-stale policy rows.
                source.max_batch_rows = max(per_refresh,
                                            int(source.min_new_rows))
            else:
                source.max_batch_rows = max(per_refresh * 2,
                                            int(source.min_new_rows) * 2)
        prefetcher: Rl6BatchPrefetcher | None = None
        prefetcher_dataset: Rl6ShardDataset | None = None
        lookahead: Rl6LookaheadTicket | None = None
        lookahead_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"rl6-ingest-r{self.rank}")
        lookahead_ingests = 0
        lookahead_rows = 0
        lookahead_wait_ms = 0.0
        lookahead_prepare_ms = 0.0
        lookahead_batch_ms = 0.0
        lookahead_attempts = 0
        lookahead_selections = 0
        lookahead_rejections = 0
        lookahead_not_started = 0
        lookahead_empty_windows = 0
        lookahead_wasted_ms = 0.0
        lookahead_reject_reasons: dict[str, int] = {}
        lookahead_retry_ingests = 0
        lookahead_retry_ingest_ms = 0.0
        lookahead_plans_used = 0
        lookahead_unused_plans = 0
        # A rejected attempt is normally followed by the synchronous ingest in
        # the same loop iteration, so its cost lands on that step.  If even the
        # fallback finds no rows, keep both the rejection cost and that retry's
        # ingest cost until the next emitted step instead of dropping them at
        # the idle `continue`.
        pending_lookahead_waste_ms = 0.0
        pending_lookahead_retry_ingest_ms = 0.0
        pending_lookahead_reject_count = 0
        pending_lookahead_reasons: dict[str, int] = {}
        retry_after_lookahead_reject = False
        metrics = ((Path(step_metrics_dir) / f"rl6-steps-rank{self.rank}.jsonl").open(
            "w", encoding="utf-8") if step_metrics_dir else None)
        began = time.monotonic()
        start_rows = self.total_rows
        history: list[dict[str, Any]] = []
        step = 0
        idle_polls = 0
        # Rows a fixed-shape (torch.compile static) round could not fit into a
        # full rows_per_step slice.  They are consumed pages, so they cannot be
        # trained later; account for them instead of silently losing the tail.
        dropped_tail_rows = 0
        dataset = source.dataset
        final_checkpoint_seconds = 0.0
        final_full: dict[str, Any] | None = None
        try:
            # Spawn the CUDA-free CPU producer inside try/finally so a warmup
            # OOM or startup error always tears down and unlinks shared memory.
            self._ensure_cpu_producer(source)
            if self.compiled and self.device.type == "cuda":
                self.warmup_compile()
            max_lag = int(self.config.max_policy_lag)
            # A resumed generation can land in a fresh hot root (new node, new
            # /dev/shm job dir) while the inference role restored the same vN
            # checkpoint.  Publish that exact warm version immediately so the
            # hot pointer exists before the first learner step, independently
            # of the inference-side checkpoint flag.
            self._publish_resumed_version_if_empty()
            if max_lag > 0 and (not distributed or self.rank == 0):
                # Trim any backlog accumulated during compile warmup so step 1
                # starts on the freshest rows instead of draining stale pages.
                source.fast_forward_backlog(max(rows_per_step * self.world_size,
                                                int(source.min_new_rows)))
                if self.rank == 0:
                    source.unlink_retired()
            began = time.monotonic()
            while step < max_steps:
                phase_started = time.monotonic()
                elapsed = time.monotonic() - began
                timed_out = bool(stop_event is not None and stop_event.is_set())
                timed_out = timed_out or (wall_seconds is not None
                                          and elapsed >= wall_seconds)
                if distributed:
                    timed_out = self._agree_stop(timed_out)
                new_indices: list[int] = []
                cache_paths: list[str] = []
                adopted_lookahead = False
                retry_after_lookahead_reject = False
                lookahead_wait_step_ms = 0.0
                lookahead_prepare_step_ms = 0.0
                lookahead_batch_step_ms = 0.0
                prefetched_plan: Rl6LiveStepPlan | None = None
                prefetched_batches: list[Rl6TrainingBatch] | None = None
                prefetched_device_batches: list[Rl6TrainingBatch] | None = None
                prefetched_h2d_issue_ms = 0.0
                prefetched_h2d_rows = 0
                prefetched_h2d_error: str | None = None
                lookahead_status = "not_started"
                lookahead_reason: str | None = None
                lookahead_target = 0
                lookahead_floor = 0
                lookahead_observed_floor = 0
                lookahead_select_step_ms = 0.0
                lookahead_selected_pages = 0
                lookahead_selected_rows = 0
                lookahead_oldest_version = 0
                lookahead_newest_version = 0
                # Cost paid by an attempt that ended on an idle `continue` is
                # carried here, not dropped, and shown separately so a large
                # step total is still attributable.
                lookahead_wasted_step_ms = pending_lookahead_waste_ms
                lookahead_carried_waste_ms = pending_lookahead_waste_ms
                pending_lookahead_waste_ms = 0.0
                lookahead_retry_ingest_step_ms = (
                    pending_lookahead_retry_ingest_ms)
                lookahead_carried_retry_ingest_ms = (
                    pending_lookahead_retry_ingest_ms)
                pending_lookahead_retry_ingest_ms = 0.0
                lookahead_carried_rejections = pending_lookahead_reject_count
                pending_lookahead_reject_count = 0
                lookahead_carried_reasons = dict(pending_lookahead_reasons)
                pending_lookahead_reasons.clear()
                lookahead_adopted = False
                lookahead_plan_used = False
                lookahead_h2d_step_ms = 0.0
                lookahead_producer_step_ms = 0.0
                lookahead_producer_open_derive_ms = 0.0
                lookahead_producer_plan_ms = 0.0
                lookahead_producer_decode_ms = 0.0
                lookahead_producer_shm_write_ms = 0.0
                lookahead_producer_copy_ms = 0.0
                ticket = lookahead
                if ticket is not None:
                    lookahead_target = ticket.target_policy_version
                    lookahead_floor = ticket.min_policy_version
                    lookahead_select_step_ms = ticket.select_ms
                    lookahead_selected_pages = ticket.selected_pages
                    lookahead_selected_rows = ticket.selected_rows
                    lookahead_oldest_version = ticket.oldest_page_version
                    lookahead_newest_version = ticket.newest_page_version
                    if not ticket.started:
                        lookahead = None
                        # No producer work was scheduled.  Report the concrete
                        # reason and any selection scan already paid for.
                        lookahead_reason = ticket.reason or "not_scheduled"
                        lookahead_wasted_step_ms += ticket.select_ms
                        lookahead_wasted_ms += ticket.select_ms
                        lookahead_not_started += 1
                        if ticket.reason in ("empty_window", "rank_zero_error"):
                            lookahead_selections += 1
                            lookahead_empty_windows += 1
                    else:
                        lookahead_attempts += 1
                        lookahead_selections += 1
                        # A prepared chunk may outlive the wall clock.  Decide
                        # whether to consume it with one rank-0 stop handshake
                        # first, so every peer either adopts it or none does.
                        if distributed:
                            stop_box: list[dict[str, Any]] = [{
                                "stop": bool(self.rank == 0 and timed_out)}]
                            torch.distributed.broadcast_object_list(
                                stop_box, src=0)
                            if stop_box[0]["stop"]:
                                break
                        elif timed_out:
                            break
                        wait_started = time.monotonic()
                        try:
                            prepared = ticket.future.result()
                        except BaseException as error:  # noqa: BLE001
                            prepared = Rl6PreparedIngest(error=error)
                        else:
                            # An interrupted wait leaves cleanup responsible for
                            # the eventual result, even after the stop handshake.
                            lookahead = None
                        lookahead_wait_step_ms = (
                            time.monotonic() - wait_started) * 1000.0
                        lookahead_prepare_step_ms = prepared.elapsed_ms
                        lookahead_batch_step_ms = prepared.batch_decode_ms
                        lookahead_h2d_step_ms = prepared.h2d_issue_ms
                        lookahead_producer_step_ms = prepared.producer_wait_ms
                        lookahead_producer_open_derive_ms = (
                            prepared.producer_open_derive_ms)
                        lookahead_producer_plan_ms = prepared.producer_plan_ms
                        lookahead_producer_decode_ms = prepared.producer_decode_ms
                        lookahead_producer_shm_write_ms = (
                            prepared.producer_shm_write_ms)
                        lookahead_producer_copy_ms = prepared.producer_copy_ms
                        diagnostics: dict[str, Any] = {}
                        ingest_error: str | None = None
                        observed_floor = (
                            max(0, self.policy_version - max_lag)
                            if max_lag > 0 else 0)
                        lookahead_observed_floor = observed_floor
                        try:
                            dataset, new_indices = source.adopt_prepared(
                                prepared, min_policy_version=observed_floor,
                                diagnostics=diagnostics)
                        except BaseException as error:  # noqa: BLE001
                            ingest_error = repr(error)
                            new_indices = []
                            self._release_dropped_prepared(prepared)
                            if (prepared.dataset is not None
                                    and prepared.dataset is not source.dataset):
                                prepared.dataset.close()
                        if distributed:
                            # Same agreement as the synchronous path: every
                            # rank must have adopted the identical page list
                            # and count.
                            self._agree_new_rows(
                                ingest_error, len(new_indices))
                        elif ingest_error is not None:
                            raise Rl6RunnerError(
                                "rl6_live_ingest_lookahead_failed", ingest_error)
                        if ingest_error is not None:
                            lookahead_status = "rejected"
                            lookahead_reason = "prepare_error"
                        elif diagnostics.get("status") == "adopted":
                            if new_indices:
                                lookahead_status = "adopted"
                                lookahead_adopted = True
                                lookahead_ingests += 1
                                lookahead_rows += len(new_indices)
                            else:
                                lookahead_status = "rejected"
                                lookahead_reason = "empty_adopt"
                        else:
                            lookahead_status = "rejected"
                            lookahead_reason = (
                                diagnostics.get("reason") or "rejected")
                        if (lookahead_status == "adopted" and max_lag > 0
                                and (not distributed or self.rank == 0)):
                            # The observed version is now final: retire pages
                            # below the real window without another scan.  A
                            # KL-skipped step did not move the version, so the
                            # old edge page is retained.
                            source.drop_stale_pages(observed_floor, scan=False)
                            source.unlink_retired()
                        if lookahead_status == "rejected":
                            lookahead_rejections += 1
                            retry_after_lookahead_reject = True
                            # ``batch_decode_ms`` already contains the H2D
                            # issue time, so it is not added twice here.
                            rejected_ms = (
                                ticket.select_ms + prepared.elapsed_ms
                                + prepared.batch_decode_ms)
                            lookahead_wasted_step_ms += rejected_ms
                            lookahead_wasted_ms += rejected_ms
                            lookahead_reject_reasons[lookahead_reason] = (
                                lookahead_reject_reasons.get(lookahead_reason, 0)
                                + 1)
                        if ingest_error is None and not new_indices:
                            # Empty/stale adoption must not retain tensors
                            # decoded from a snapshot that adopt_prepared just
                            # closed.
                            self._release_dropped_prepared(prepared)
                        if (ingest_error is None and new_indices
                                and prepared.plan is not None
                                and prepared.batches is not None
                                and dataset is prepared.dataset
                                and (prepared.plan.step, prepared.plan.epoch)
                                == (step, 0)):
                            # The producer decoded round 0 of this exact
                            # snapshot.  Ownership moves to the main thread; a
                            # stale/empty adoption above never reaches this
                            # branch.
                            prefetched_plan = prepared.plan
                            prefetched_batches = prepared.batches
                            prefetched_h2d_issue_ms = prepared.h2d_issue_ms
                            prefetched_h2d_rows = prepared.h2d_prefetch_rows
                            prefetched_h2d_error = prepared.h2d_prefetch_error
                            if (prepared.device_batches is not None
                                    and prepared.device_event is not None
                                    and self._h2d_prefetch is not None):
                                try:
                                    # Only orders the consumer stream; the
                                    # copies were issued on the producer's side
                                    # stream.
                                    self._h2d_prefetch.wait(
                                        prepared.device_event,
                                        prepared.device_batches)
                                    prefetched_device_batches = (
                                        prepared.device_batches)
                                except BaseException as error:  # noqa: BLE001
                                    # Fail closed to the host batches kept below.
                                    prefetched_h2d_error = repr(error)
                                    prefetched_device_batches = None
                            prepared.plan = None
                            prepared.batches = None
                            prepared.device_batches = None
                            prepared.device_event = None
                        elif ingest_error is None and new_indices:
                            # A multi-epoch chunk can advance the optimizer step
                            # between the producer's selection and this
                            # adoption.  Keep the prepared pages, but never
                            # apply a plan built for a different shuffle seed.
                            self._release_dropped_prepared(prepared)
                        lookahead_wait_ms += lookahead_wait_step_ms
                        lookahead_prepare_ms += lookahead_prepare_step_ms
                        lookahead_batch_ms += lookahead_batch_step_ms
                        adopted_lookahead = lookahead_adopted
                fallback_started = time.monotonic()
                if adopted_lookahead:
                    pass
                elif distributed:
                    payload: dict[str, Any] = {
                        "stop": bool(timed_out), "page_paths": [],
                        "cache_paths": [], "error": None}
                    if self.rank == 0:
                        try:
                            page_paths: list[str] = []
                            cache_paths = []
                            if not timed_out:
                                if max_lag > 0 and self.policy_version > max_lag:
                                    source.drop_stale_pages(self.policy_version - max_lag)
                                # Scan + chronological sort + cap run BEFORE any
                                # dataset construction, so the page list (not a
                                # partially built dataset) is what the ranks
                                # share.  Both ranks then ingest in parallel.
                                page_paths = source.select_next_paths()
                                if not page_paths and self._cpu_producer is None:
                                    # No full chunk yet: use the wait to warm the
                                    # idle page cache both ranks will ingest from.
                                    # With the spawned producer the child opens
                                    # its own pages, so a parent warm would be a
                                    # second open this rank never consumes.
                                    cache_paths = source.cache_candidates(
                                        source.max_batch_rows)
                            payload = {"stop": bool(timed_out),
                                       "page_paths": page_paths,
                                       "cache_paths": cache_paths, "error": None}
                        except BaseException as error:  # noqa: BLE001
                            # Never leave the peers waiting on a broadcast that
                            # this rank will not reach: report, then fail all.
                            payload = {"stop": True, "page_paths": [],
                                       "cache_paths": [], "error": repr(error)}
                    box: list[dict[str, Any]] = [payload]
                    torch.distributed.broadcast_object_list(box, src=0)
                    payload = box[0]
                    cache_paths = payload.get("cache_paths") or []
                    if payload["error"] is not None:
                        raise Rl6RunnerError("rl6_live_rank_zero_failed",
                                             str(payload["error"]))
                    if payload["stop"]:
                        break
                    ingest_error: str | None = None
                    try:
                        dataset, new_indices = source.ingest(
                            payload["page_paths"] or [], preselected=True)
                    except BaseException as error:  # noqa: BLE001
                        ingest_error = repr(error)
                        new_indices = []
                    # ONE MAX all_reduce over [error, count, -count] proves every
                    # rank (for any world_size >= 2) succeeded and produced the
                    # exact same new-row count on the broadcast path order.
                    self._agree_new_rows(ingest_error, len(new_indices))
                    if self.rank == 0:
                        # Every rank has already swapped to the new dataset and
                        # closed the previous round's mmaps before this all_reduce.
                        source.unlink_retired()
                else:
                    if timed_out:
                        break
                    if max_lag > 0 and self.policy_version > max_lag:
                        source.drop_stale_pages(self.policy_version - max_lag)
                    dataset, new_indices = source.refresh()
                    source.unlink_retired()
                if retry_after_lookahead_reject and not adopted_lookahead:
                    # The synchronous path paid this after a speculative
                    # snapshot was rejected.  Expose it as retry cost instead
                    # of only folding it into the generic ``ingest_ms``.
                    lookahead_retry_ingest_step_ms = (
                        time.monotonic() - fallback_started) * 1000.0
                    lookahead_retry_ingests += 1
                    lookahead_retry_ingest_ms += lookahead_retry_ingest_step_ms
                if not new_indices or dataset is None:
                    idle_polls += 1
                    # No step will emit this iteration's counters; carry both
                    # the rejected lookahead and its retry ingest to the next
                    # emitted step so neither disappears at the idle continue.
                    pending_lookahead_waste_ms += lookahead_wasted_step_ms
                    pending_lookahead_retry_ingest_ms += (
                        lookahead_retry_ingest_step_ms)
                    if lookahead_status == "rejected":
                        pending_lookahead_reject_count += 1
                        pending_lookahead_reasons[lookahead_reason or "rejected"] = (
                            pending_lookahead_reasons.get(
                                lookahead_reason or "rejected", 0) + 1)
                    if wall_seconds is None and idle_polls >= 1:
                        break
                    if wall_seconds is not None and self._cpu_producer is None:
                        # Warm pages while no full step is ready.  The cache is
                        # auxiliary: ingest still opens and verifies any page it
                        # did not cache, and rank 0 still selects the chunk.
                        # A spawned producer opens its chunk itself; warming in
                        # this process would only duplicate that work.
                        source.warm_page_cache(
                            cache_paths if distributed else None,
                            max_rows=source.max_batch_rows,
                            min_policy_version=(max(0, self.policy_version - max_lag)
                                                if max_lag > 0 else 0))
                    # Polling and idle cache work both consume the interval.
                    # A slow idle iteration should recheck immediately, and
                    # the wall limit must include the time just spent warming.
                    poll_deadline = phase_started + poll_seconds
                    if wall_seconds is not None:
                        poll_deadline = min(poll_deadline, began + wall_seconds)
                    delay = poll_deadline - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    continue
                idle_polls = 0
                # Scan + broadcast + page open/verify + GAE derive, before any
                # batch decode.  Attributed to the first optimizer step of the
                # refresh because the later steps reuse this snapshot.
                ingest_ms = (time.monotonic() - phase_started) * 1000.0
                # Rank-independent order + optional B2 natural-problem replay
                # weighting (when any ingested row is marked as a problem slice).
                # ``fresh_only`` is one on-policy pass: replaying a row would
                # break that contract, so the same weight becomes a per-row loss
                # weight instead (zero duplicate rows, zero extra device work).
                batch_rows_slice, has_problem_rows, loss_problem_weight = (
                    self._live_problem_context(
                        dataset, new_indices, fresh_only=fresh_only))
                if (prefetched_plan is not None
                        and not math.isclose(prefetched_plan.loss_problem_weight,
                                             loss_problem_weight)):
                    # The producer and the consumer disagreed on the B2 weight;
                    # the decoded batches are not interchangeable.
                    self._drop_host_batches(prefetched_batches,
                                            prefetched_device_batches)
                    prefetched_plan = None
                    prefetched_batches = None
                    prefetched_device_batches = None
                    prefetched_h2d_issue_ms = 0.0
                    prefetched_h2d_rows = 0
                if prefetcher is not None and (
                        prefetcher_dataset is not dataset
                        or not math.isclose(prefetcher.problem_replay_weight,
                                            loss_problem_weight)):
                    prefetcher.close()
                    prefetcher = None
                if prefetcher is None:
                    prefetcher = self._prefetcher(
                        dataset, problem_replay_weight=loss_problem_weight)
                    prefetcher_dataset = dataset
                ppo_epochs = max(1, int(self.config.ppo_epochs))
                for epoch in range(ppo_epochs):
                    if step >= max_steps:
                        break
                    use_prefetched = (
                        epoch == 0 and prefetched_plan is not None
                        and (prefetched_plan.step, prefetched_plan.epoch)
                        == (step, epoch))
                    if use_prefetched:
                        plan = prefetched_plan
                        prefetched_plan = None
                        if lookahead_adopted:
                            lookahead_plan_used = True
                            lookahead_plans_used += 1
                    else:
                        # A plan built for another optimizer step is not
                        # interchangeable: its shuffle/B2 seed would change.
                        self._drop_host_batches(prefetched_batches,
                                                prefetched_device_batches)
                        prefetched_plan = None
                        prefetched_batches = None
                        prefetched_device_batches = None
                        prefetched_h2d_issue_ms = 0.0
                        prefetched_h2d_rows = 0
                        plan = self._live_step_plan(
                            dataset, new_indices, step=step, epoch=epoch,
                            seed=seed, fresh_only=fresh_only, no_wrap=no_wrap,
                            batch_rows_slice=batch_rows_slice,
                            loss_problem_weight=loss_problem_weight)
                    dropped_tail_rows += plan.dropped_tail_rows
                    round_steps = min(max_steps - step, plan.rounds)
                    h2d_prefetched_step = False
                    host_batches_for_step0: list[Rl6TrainingBatch] | None = None
                    if use_prefetched and prefetched_batches is not None:
                        # Prefer the batches already queued on the side stream.
                        # Keep the host list referenced until step_ppo has
                        # synchronised, so a pinned source cannot be recycled
                        # while its copy is still in flight.
                        if prefetched_device_batches is not None:
                            batches_for_step0 = prefetched_device_batches
                            host_batches_for_step0 = prefetched_batches
                            h2d_prefetched_step = True
                        else:
                            batches_for_step0 = prefetched_batches
                        prefetched_batches = None
                        prefetched_device_batches = None
                        pending_jobs: list[Rl6PrefetchJob] = []
                    else:
                        batches_for_step0 = None
                        pending_jobs = (prefetcher.submit_many(plan.groups_at(0))
                                        if prefetcher else [])
                    if (lookahead is None and round_steps == 1
                            and epoch + 1 == ppo_epochs
                            and step + 1 < max_steps):
                        # One bounded lookahead, only when the next update is
                        # guaranteed a whole single-step slice.  Under DDP the
                        # rank-0 broadcast is still the sole path selection.
                        # The same thread decodes the next step's round 0 so the
                        # CPU decode wall overlaps this update's GPU compute.
                        lookahead = self._start_ingest_lookahead(
                            source, executor=lookahead_executor,
                            distributed=distributed, enabled=not timed_out,
                            step=step + 1, epoch=0, seed=seed,
                            fresh_only=fresh_only, no_wrap=no_wrap,
                            next_policy_version=self.policy_version + 1)
                    elif lookahead is None and epoch + 1 == ppo_epochs:
                        # Explain the absence on the step that would have
                        # consumed it; no selection or decode was paid for.
                        # Earlier epochs deliberately leave the slot empty so
                        # the last epoch can still start the real lookahead.
                        if round_steps != 1:
                            reason = "multi_round"
                        elif step + 1 >= max_steps:
                            reason = "last_step"
                        else:
                            reason = "not_scheduled"
                        lookahead = Rl6LookaheadTicket(
                            reason=reason,
                            target_policy_version=self.policy_version + 1,
                            min_policy_version=(
                                max(0, self.policy_version + 1 - max_lag)
                                if max_lag > 0 else 0))
                    kl_stopped = False
                    lookahead_active_step = bool(
                        lookahead is not None and lookahead.started)
                    for local_step in range(round_steps):
                        step_started = time.monotonic()
                        prefetch_wait_ms = 0.0
                        batch_build_ms = 0.0
                        prefetch_submit_ms = 0.0
                        producer_wait_step_ms = 0.0
                        producer_meta_step: dict[str, Any] = {}
                        prefetched_step = False
                        decode_error: str | None = None
                        batches: list[Rl6TrainingBatch] = []
                        try:
                            if local_step == 0 and batches_for_step0 is not None:
                                batches = batches_for_step0
                                batches_for_step0 = None
                                prefetched_step = True
                            elif pending_jobs:
                                collect_started = time.monotonic()
                                batches = (prefetcher.collect(pending_jobs)
                                           if prefetcher is not None else [])
                                prefetch_wait_ms = (
                                    time.monotonic() - collect_started) * 1000.0
                                pending_jobs = []
                            elif self._cpu_producer is not None:
                                producer_started = time.monotonic()
                                batches, producer_meta_step = (
                                    self._cpu_producer.run_job_with_meta(
                                        page_paths=dataset._page_paths,
                                        new_indices=new_indices, rank=self.rank,
                                        world_size=self.world_size, seed=seed,
                                        step=plan.step, epoch=plan.epoch,
                                        round_index=local_step,
                                        accumulation=accumulation,
                                        problem_replay_weight=(
                                            self.config.problem_replay_weight),
                                        loss_problem_weight=loss_problem_weight,
                                        fresh_only=fresh_only, no_wrap=no_wrap,
                                        compiled=self.compiled,
                                        short_scenes=self.config.short_scenes,
                                        action_bucket_8=self.config.action_bucket_8,
                                        groups=plan.groups_at(local_step)))
                                producer_wait_step_ms = (
                                    time.monotonic() - producer_started) * 1000.0
                                batch_build_ms = producer_wait_step_ms
                            else:
                                build_started = time.monotonic()
                                batches = [dataset.batch(
                                    group, pin_memory=self.config.pin_memory,
                                    problem_replay_weight=loss_problem_weight,
                                    pinned_pool=self.pinned_pool)
                                    for group in plan.groups_at(local_step)]
                                batch_build_ms = (
                                    time.monotonic() - build_started) * 1000.0
                        except BaseException as error:  # noqa: BLE001
                            if not distributed:
                                raise
                            decode_error = f"{type(error).__name__}:{error}"
                        if distributed:
                            self._agree_decode_ok(decode_error)
                        # Decode the next step while this one trains.
                        if (prefetcher is not None and self._cpu_producer is None
                                and local_step + 1 < round_steps):
                            submit_started = time.monotonic()
                            pending_jobs = prefetcher.submit_many(
                                plan.groups_at(local_step + 1))
                            prefetch_submit_ms = (
                                time.monotonic() - submit_started) * 1000.0
                        telemetry = self.step_ppo(
                            batches,
                            publish=(self.rank == 0 and self.publisher is not None
                                     and (self.policy_version + 1) % every == 0),
                            elapsed_seconds=time.monotonic() - began)
                        # Nonblocking CUDA copies register the pinned source
                        # with PyTorch's host allocator. Drop our owning list
                        # when the first round is done.
                        if local_step == 0:
                            del host_batches_for_step0
                        if (local_step == 0 and lookahead_adopted
                                and not lookahead_plan_used
                                and lookahead_batch_step_ms > 0.0):
                            # The snapshot was adopted but its prefetched plan
                            # could not be applied (step/epoch or B2 mismatch).
                            # The page is still live; only the decode is waste.
                            lookahead_wasted_step_ms += lookahead_batch_step_ms
                            lookahead_wasted_ms += lookahead_batch_step_ms
                            lookahead_unused_plans += 1
                        # Persist the existing step_ppo timings plus the phases
                        # that run before them, so the ~1.4 s/step outside
                        # update_ms is split by evidence instead of guesswork.
                        telemetry.update({
                            "ingest_ms": ingest_ms if local_step == 0 else 0.0,
                            "lookahead_ingest": bool(
                                adopted_lookahead and local_step == 0),
                            "lookahead_wait_ms": (lookahead_wait_step_ms
                                                  if local_step == 0 else 0.0),
                            "lookahead_prepare_ms": (lookahead_prepare_step_ms
                                                     if local_step == 0 else 0.0),
                            "lookahead_batch_ms": (lookahead_batch_step_ms
                                                   if local_step == 0 else 0.0),
                            "lookahead_h2d_issue_ms": (
                                lookahead_h2d_step_ms
                                if local_step == 0 else 0.0),
                            "lookahead_status": (lookahead_status
                                                 if local_step == 0 else "none"),
                            "lookahead_reason": (lookahead_reason
                                                 if local_step == 0 else None),
                            "lookahead_target_policy_version": (
                                lookahead_target if local_step == 0 else 0),
                            "lookahead_min_policy_version": (
                                lookahead_floor if local_step == 0 else 0),
                            "lookahead_observed_min_policy_version": (
                                lookahead_observed_floor
                                if local_step == 0 else 0),
                            "lookahead_select_ms": (
                                lookahead_select_step_ms
                                if local_step == 0 else 0.0),
                            "lookahead_selected_pages": (
                                lookahead_selected_pages
                                if local_step == 0 else 0),
                            "lookahead_selected_rows": (
                                lookahead_selected_rows
                                if local_step == 0 else 0),
                            "lookahead_oldest_page_version": (
                                lookahead_oldest_version
                                if local_step == 0 else 0),
                            "lookahead_newest_page_version": (
                                lookahead_newest_version
                                if local_step == 0 else 0),
                            "lookahead_wasted_ms": (
                                lookahead_wasted_step_ms
                                if local_step == 0 else 0.0),
                            "lookahead_carried_waste_ms": (
                                lookahead_carried_waste_ms
                                if local_step == 0 else 0.0),
                            "lookahead_carried_rejections": (
                                lookahead_carried_rejections
                                if local_step == 0 else 0),
                            "lookahead_carried_reasons": (
                                lookahead_carried_reasons
                                if local_step == 0 else {}),
                            "lookahead_retry_ingest_ms": (
                                lookahead_retry_ingest_step_ms
                                if local_step == 0 else 0.0),
                            "lookahead_carried_retry_ingest_ms": (
                                lookahead_carried_retry_ingest_ms
                                if local_step == 0 else 0.0),
                            "lookahead_plan_used": bool(
                                lookahead_plan_used and local_step == 0),
                            "lookahead_adopted_rows": (
                                len(new_indices) if local_step == 0
                                and lookahead_adopted else 0),
                            "prefetch_wait_ms": prefetch_wait_ms,
                            "prefetch_submit_ms": prefetch_submit_ms,
                            "batch_build_ms": batch_build_ms,
                            "prefetched_step": prefetched_step,
                            # Granular per-step facts for the next audit.  The
                            # R17 confusion paired step t's ``update_ms`` with
                            # step t+1's adoption; these three fields make the
                            # overlap explicit instead of inferred.
                            "h2d_issue_ms": (
                                prefetched_h2d_issue_ms
                                if local_step == 0 and h2d_prefetched_step
                                else telemetry["h2d_issue_ms"]),
                            "producer_wait_ms": (
                                (lookahead_producer_step_ms
                                 if local_step == 0 and lookahead_adopted
                                 else 0.0) + producer_wait_step_ms),
                            "producer_open_derive_ms": (
                                lookahead_producer_open_derive_ms
                                if local_step == 0 and lookahead_adopted
                                else float(producer_meta_step.get(
                                    "open_derive_ms", 0.0))),
                            "producer_plan_ms": (
                                lookahead_producer_plan_ms
                                if local_step == 0 and lookahead_adopted
                                else float(producer_meta_step.get(
                                    "plan_ms", 0.0))),
                            "producer_decode_ms": (
                                lookahead_producer_decode_ms
                                if local_step == 0 and lookahead_adopted
                                else float(producer_meta_step.get(
                                    "decode_ms", 0.0))),
                            "producer_shm_write_ms": (
                                lookahead_producer_shm_write_ms
                                if local_step == 0 and lookahead_adopted
                                else float(producer_meta_step.get(
                                    "shm_write_ms", 0.0))),
                            "producer_copy_ms": (
                                lookahead_producer_copy_ms
                                if local_step == 0 and lookahead_adopted
                                else float(producer_meta_step.get(
                                    "copy_ms", 0.0))),
                            "lookahead_active_during_update": bool(
                                lookahead_active_step and local_step == 0),
                            "lookahead_adopted_next": bool(
                                lookahead_active_step and local_step == 0),
                            "lookahead_adopted_this_step": bool(
                                lookahead_adopted and local_step == 0),
                            "lookahead_adopted_from_previous": bool(
                                lookahead_adopted and local_step == 0),
                            "h2d_prefetched": bool(
                                h2d_prefetched_step and local_step == 0),
                            "h2d_prefetch_issue_ms": (prefetched_h2d_issue_ms
                                                if local_step == 0 else 0.0),
                            "h2d_prefetch_rows": (prefetched_h2d_rows
                                                  if local_step == 0 else 0),
                            "h2d_prefetch_error": (prefetched_h2d_error
                                                   if local_step == 0 else None),
                            "plan_step": plan.step,
                            "plan_epoch": plan.epoch,
                            "step_wall_ms": (time.monotonic() - step_started) * 1000.0,
                        })
                        history.append(telemetry)
                        if metrics is not None:
                            flops = sum(
                                3.0 * float(estimate_flops_per_row(
                                    self.model_config, item.batch.scene_len, item.batch.action_len))
                                * item.rows for item in batches)
                            wrapped = 0 if plan.use_balanced else max(
                                0, (local_step + 1) * rows_per_step
                                - max(plan.local_len, local_step * rows_per_step))
                            metrics.write(json.dumps({
                                "t": time.time(), "step": step + 1, "epoch": epoch + 1,
                                "rows": telemetry["rows"], "wrapped_rows": wrapped,
                                "stepped": telemetry["stepped"],
                                "kl_gate_triggered": telemetry["kl_gate_triggered"],
                                "kl_synchronized": telemetry["kl_synchronized"],
                                "approx_kl": telemetry["approx_kl"],
                                "approx_kl_k2": telemetry.get("approx_kl_k2"),
                                "approx_kl_all": telemetry.get("approx_kl_all"),
                                "loss": telemetry.get("loss"),
                                "value_loss": telemetry.get("value_loss"),
                                "terminal_loss": telemetry.get("terminal_loss"),
                                "entropy_ratio": telemetry.get("entropy_ratio"),
                                "entropy_k2": telemetry.get("entropy_k2"),
                                "entropy_all": telemetry.get("entropy_all"),
                                "grad_norm": telemetry.get("grad_norm"),
                                "clip_frac": telemetry.get("clip_frac"),
                                "policy_rows": telemetry.get("policy_rows"),
                                "policy_version": telemetry["policy_version"],
                                "update_ms": telemetry["update_ms"],
                                "step_wall_ms": telemetry["step_wall_ms"],
                                "ingest_ms": telemetry["ingest_ms"],
                                "page_cache_hit_rows_total": source.cache_hit_rows,
                                "lookahead_ingest": telemetry.get(
                                    "lookahead_ingest", False),
                                "lookahead_wait_ms": telemetry.get(
                                    "lookahead_wait_ms", 0.0),
                                "lookahead_prepare_ms": telemetry.get(
                                    "lookahead_prepare_ms", 0.0),
                                "lookahead_batch_ms": telemetry.get(
                                    "lookahead_batch_ms", 0.0),
                                "lookahead_h2d_issue_ms": telemetry.get(
                                    "lookahead_h2d_issue_ms", 0.0),
                                "lookahead_status": telemetry.get(
                                    "lookahead_status", "none"),
                                "lookahead_reason": telemetry.get(
                                    "lookahead_reason"),
                                "lookahead_target_policy_version": telemetry.get(
                                    "lookahead_target_policy_version", 0),
                                "lookahead_min_policy_version": telemetry.get(
                                    "lookahead_min_policy_version", 0),
                                "lookahead_observed_min_policy_version": telemetry.get(
                                    "lookahead_observed_min_policy_version", 0),
                                "lookahead_select_ms": telemetry.get(
                                    "lookahead_select_ms", 0.0),
                                "lookahead_selected_pages": telemetry.get(
                                    "lookahead_selected_pages", 0),
                                "lookahead_selected_rows": telemetry.get(
                                    "lookahead_selected_rows", 0),
                                "lookahead_oldest_page_version": telemetry.get(
                                    "lookahead_oldest_page_version", 0),
                                "lookahead_newest_page_version": telemetry.get(
                                    "lookahead_newest_page_version", 0),
                                "lookahead_wasted_ms": telemetry.get(
                                    "lookahead_wasted_ms", 0.0),
                                "lookahead_carried_waste_ms": telemetry.get(
                                    "lookahead_carried_waste_ms", 0.0),
                                "lookahead_carried_rejections": telemetry.get(
                                    "lookahead_carried_rejections", 0),
                                "lookahead_carried_reasons": telemetry.get(
                                    "lookahead_carried_reasons", {}),
                                "lookahead_retry_ingest_ms": telemetry.get(
                                    "lookahead_retry_ingest_ms", 0.0),
                                "lookahead_carried_retry_ingest_ms": telemetry.get(
                                    "lookahead_carried_retry_ingest_ms", 0.0),
                                "lookahead_plan_used": telemetry.get(
                                    "lookahead_plan_used", False),
                                "lookahead_adopted_rows": telemetry.get(
                                    "lookahead_adopted_rows", 0),
                                "prefetch_wait_ms": telemetry["prefetch_wait_ms"],
                                "prefetch_submit_ms": telemetry["prefetch_submit_ms"],
                                "batch_build_ms": telemetry["batch_build_ms"],
                                "prefetched_step": telemetry["prefetched_step"],
                                "h2d_prefetched": telemetry["h2d_prefetched"],
                                "h2d_prefetch_issue_ms": telemetry["h2d_prefetch_issue_ms"],
                                "h2d_prefetch_rows": telemetry["h2d_prefetch_rows"],
                                "h2d_prefetch_error": telemetry["h2d_prefetch_error"],
                                "plan_step": telemetry["plan_step"],
                                "plan_epoch": telemetry["plan_epoch"],
                                "h2d_ms": telemetry["h2d_ms"],
                                "h2d_issue_ms": telemetry.get("h2d_issue_ms", 0.0),
                                "pin_ms": telemetry.get("pin_ms", 0.0),
                                "gc_pause_ms": telemetry.get("gc_pause_ms", 0.0),
                                "producer_wait_ms": telemetry.get(
                                    "producer_wait_ms", 0.0),
                                "producer_open_derive_ms": telemetry.get(
                                    "producer_open_derive_ms", 0.0),
                                "producer_plan_ms": telemetry.get(
                                    "producer_plan_ms", 0.0),
                                "producer_decode_ms": telemetry.get(
                                    "producer_decode_ms", 0.0),
                                "producer_shm_write_ms": telemetry.get(
                                    "producer_shm_write_ms", 0.0),
                                "producer_copy_ms": telemetry.get(
                                    "producer_copy_ms", 0.0),
                                "lookahead_active_during_update": telemetry.get(
                                    "lookahead_active_during_update", False),
                                "lookahead_adopted_next": telemetry.get(
                                    "lookahead_adopted_next", False),
                                "lookahead_adopted_this_step": telemetry.get(
                                    "lookahead_adopted_this_step", False),
                                "lookahead_adopted_from_previous": telemetry.get(
                                    "lookahead_adopted_from_previous", False),
                                "decode_ms": telemetry["decode_ms"],
                                "fwd_bwd_ms": telemetry["fwd_bwd_ms"],
                                "opt_ms": telemetry["opt_ms"],
                                "allreduce_ms": telemetry["allreduce_ms"],
                                "snapshot_ms": telemetry["snapshot_ms"],
                                "scheduled_model_flops": flops,
                                "b2_resampled": has_problem_rows,
                                "b2_loss_weighted": loss_problem_weight != 1.0,
                                "dropped_tail_rows": dropped_tail_rows,
                                "stale_pages_skipped": source.stale_pages_skipped,
                                "stale_rows_skipped": source.stale_rows_skipped,
                                "pages_cleaned": source.pages_cleaned,
                            }) + "\n")
                            metrics.flush()
                        if progress is not None and self.rank == 0:
                            progress(telemetry)
                        step += 1
                        if telemetry.get("kl_gate_triggered") and (
                                ppo_epochs > 1
                                or (fresh_only and local_step + 1 < round_steps)):
                            # In multi-epoch PPO stop further epochs; in fresh
                            # live runs, stop burning compute on remaining stale
                            # chunks from the same drifted policy version so we
                            # immediately poll newer pages.
                            kl_stopped = True
                            break
                        if step >= max_steps:
                            break
                    if kl_stopped:
                        break
            # A speculative decode can still be waiting on storage at exit.
            # Protect the last committed model before joining that read-only work.
            checkpoint_started = time.monotonic()
            final_full = self._ensure_final_full_checkpoint()
            final_checkpoint_seconds = time.monotonic() - checkpoint_started
        finally:
            if prefetcher is not None:
                prefetcher.close()
            if metrics is not None:
                metrics.close()
            # Stop the child process BEFORE joining the lookahead thread so any
            # blocked collect() wakes immediately, then join the lookahead
            # thread BEFORE close() unmaps shared memory (no use-after-munmap).
            if self._cpu_producer is not None:
                self._cpu_producer.stop_process()
            # A lookahead snapshot is never adopted after the loop exits; close
            # its pages after the worker has stopped, and never close the live
            # dataset twice.
            lookahead_executor.shutdown(wait=True, cancel_futures=True)
            self._close_cpu_producer()
            if self._h2d_prefetch is not None:
                self._h2d_prefetch.close()
            if lookahead is not None and lookahead.future is not None:
                future = lookahead.future
                pending = (future.result() if not future.cancelled()
                           and future.exception() is None else None)
                if (pending is not None and pending.dataset is not None
                        and pending.dataset is not source.dataset):
                    self._release_dropped_prepared(pending)
                    pending.dataset.close()
            source.close()
        elapsed = time.monotonic() - began - final_checkpoint_seconds
        produced = self.total_rows - start_rows
        global_rows, global_successful = self._distributed_row_counts(
            produced, produced)
        summary = {
            "schema": RL6_RUN_SCHEMA,
            "mode": "ppo",
            "model_arch": self.model_arch,
            "device": str(self.device),
            "world_size": self.world_size,
            "rank": self.rank,
            "steps": step,
            "rows": produced,
            "rows_per_rank": produced,
            "global_rows": global_rows,
            "successful_optimizer_td_rows": global_successful,
            "elapsed_seconds": elapsed,
            "rows_per_hour": (produced / elapsed * 3600.0) if elapsed > 0 else 0.0,
            "global_rows_per_hour": ((global_rows / elapsed * 3600.0)
                                     if elapsed > 0 else 0.0),
            "mfu_pct": (mfu_percent(self.model_arch, global_rows / elapsed, self.world_size)
                        if elapsed > 0 else 0.0),
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "total_rows": self.total_rows,
            "grad_accum_steps": accumulation,
            "grad_accumulated": accumulation > 1,
            "ppo_epochs": int(self.config.ppo_epochs),
            "compiled": bool(self.compiled),
            "compile_mode": self.config.compile_mode,
            **self._compiled_route_summary(),
            "prefetch_workers": int(self.config.prefetch_workers),
            "learner_cpu_producer": bool(self.config.learner_cpu_producer),
            "pinned_pool": (self.pinned_pool.stats()
                            if self.pinned_pool is not None else None),
            "prefetch_h2d": bool(self._h2d_prefetch is not None
                                 and self._h2d_prefetch.enabled),
            "bf16_allreduce_active": bool(self.bf16_allreduce_active),
            "milestone_dir": self.config.milestone_dir,
            "dropped_tail_rows": dropped_tail_rows,
            "stale_pages_skipped": source.stale_pages_skipped,
            "stale_rows_skipped": source.stale_rows_skipped,
            "pages_cleaned": source.pages_cleaned,
            "head_lr_at_step_zero": self.head_lr_at_step_zero,
            "head_lr_decoupled": True,
            "advantage": asdict(self.config.advantage),
            "advantage_stats": (dataset.advantage_stats
                                if dataset is not None else None),
            "live_shards": {
                "root": str(shard_root),
                "pages_consumed": source.pages_consumed,
                "poll_cycles": source.poll_cycles,
                "stale_pages_skipped": source.stale_pages_skipped,
                "stale_rows_skipped": source.stale_rows_skipped,
                "pages_cleaned": source.pages_cleaned,
                "dropped_tail_rows": dropped_tail_rows,
                "dedupe_key": "page_id",
                "ddp_rank_zero_broadcast": distributed,
                "lookahead_ingests": lookahead_ingests,
                "lookahead_rows": lookahead_rows,
                "lookahead_wait_ms": lookahead_wait_ms,
                "lookahead_prepare_ms": lookahead_prepare_ms,
                "lookahead_batch_ms": lookahead_batch_ms,
                "lookahead_attempts": lookahead_attempts,
                "lookahead_selections": lookahead_selections,
                "lookahead_rejections": lookahead_rejections,
                "lookahead_not_started": lookahead_not_started,
                "lookahead_empty_windows": lookahead_empty_windows,
                "lookahead_reject_reasons": dict(
                    sorted(lookahead_reject_reasons.items())),
                "lookahead_wasted_ms": lookahead_wasted_ms,
                "lookahead_retry_ingests": lookahead_retry_ingests,
                "lookahead_retry_ingest_ms": lookahead_retry_ingest_ms,
                "lookahead_plans_used": lookahead_plans_used,
                "lookahead_unused_plans": lookahead_unused_plans,
                "lookahead_pending_waste_ms": pending_lookahead_waste_ms,
                "lookahead_pending_rejections": (
                    pending_lookahead_reject_count),
                "lookahead_pending_reasons": dict(
                    sorted(pending_lookahead_reasons.items())),
                "pages_cached": source.pages_cached,
                "rows_cached": source.rows_cached,
                "cache_hit_pages": source.cache_hit_pages,
                "cache_hit_rows": source.cache_hit_rows,
            },
            "replay_problem_weight": self.config.problem_replay_weight,
            "final_full_checkpoint": final_full,
            "published_version": self.published_version,
            "last": history[-1] if history else None,
        }
        if self.publisher is not None and self.rank == 0:
            if hasattr(self.publisher, "flush_async"):
                self.publisher.flush_async()
            summary["latest_publication"] = self.publisher.latest()
        return summary

    def run_distillation(self, *, dataset: Rl6ShardDataset, rows: int,
                         wall_seconds: float | None = None,
                         publish_every: int | None = None, seed: int = 1,
                         teacher: Callable[[Sequence[Rl6DatasetRow], Rl6GpuBatch],
                                           Sequence[Rl6TeacherSample] | Tensor] | None = None,
                         progress: Callable[[dict[str, Any]], None] | None = None
                         ) -> dict[str, Any]:
        """The 5M-row warm-start loop, handing the same state to a later PPO run.

        ``teacher`` is mandatory: it receives the chunk's dataset rows (each with
        its exact catalog length/digest available through ``dataset.catalog``)
        and the packed batch, and returns one :class:`Rl6TeacherSample` per row
        (or a ``[rows, action_len]`` probability tensor padded on the row's own
        catalog).  There is deliberately no catalog-position fallback.
        """
        if not isinstance(dataset, Rl6ShardDataset):
            raise TypeError("run_distillation requires an Rl6ShardDataset")
        if type(rows) is not int or rows < 0:
            raise Rl6RunnerError("rl6_invalid_distillation_rows")
        if teacher is None:
            raise Rl6RunnerError(
                "rl6_teacher_required",
                "distillation needs real teacher probabilities or actions bound "
                "to each row's exact catalog")
        indices = dataset.rank_indices(self.rank, self.world_size)
        order = list(range(len(indices)))
        every = publish_every or self.config.publish_every
        began = time.monotonic()
        produced = 0
        step = 0
        history: list[dict[str, Any]] = []
        while produced < rows:
            if wall_seconds is not None and time.monotonic() - began >= wall_seconds:
                break
            wanted = min(self.train_config.microbatch_rows, rows - produced)
            chunk = [indices[order[(step * self.train_config.microbatch_rows + offset)
                                   % len(order)]] for offset in range(wanted)]
            prepared = dataset.batch(chunk)
            teacher_probs = self._teacher_tensor(
                teacher, dataset, chunk, prepared.batch)
            # ``prepared.targets.outcome_classes`` already carries a class legal
            # at the row's progress for a TD placeholder, so the distill entry
            # point accepts the whole microbatch (it checks every hard label).
            labels = prepared.targets.outcome_classes.detach().to("cpu").clone()
            hp_targets = torch.tensor([dataset.rows[index].hp_target for index in chunk],
                                      dtype=torch.float32)
            terminal = torch.tensor([dataset.rows[index].terminal for index in chunk],
                                    dtype=torch.bool)
            distill = Rl6DistillBatch(
                batch=prepared.batch, teacher_probs=teacher_probs,
                outcome_targets=labels, hp_targets=hp_targets,
                outcome_mask=terminal, hp_mask=torch.ones(len(chunk), dtype=torch.bool),
                decode_ms=prepared.decode_ms, rows=len(chunk))
            telemetry = self.step_distill(
                distill, publish=(self.rank == 0 and self.publisher is not None
                                  and (self.policy_version + 1) % every == 0),
                elapsed_seconds=time.monotonic() - began)
            history.append(telemetry)
            produced += len(chunk)
            step += 1
            if progress is not None and self.rank == 0:
                progress(telemetry)
        elapsed = time.monotonic() - began
        if self.publisher is not None and self.rank == 0 and hasattr(
                self.publisher, "flush_async"):
            self.publisher.flush_async()
        return {
            "schema": RL6_RUN_SCHEMA,
            "mode": "distill",
            "model_arch": self.model_arch,
            "device": str(self.device),
            "world_size": self.world_size,
            "rank": self.rank,
            "steps": step,
            "rows": produced,
            "elapsed_seconds": elapsed,
            "rows_per_hour": (produced / elapsed * 3600.0) if elapsed > 0 else 0.0,
            "policy_version": self.policy_version,
            "optimizer_step": self.optimizer_step,
            "distill_rows": self.distill_rows,
            "total_rows": self.total_rows,
            "bf16_allreduce_active": bool(self.bf16_allreduce_active),
            "milestone_dir": self.config.milestone_dir,
            "first_kl": history[0].get("student_kl") if history else None,
            "last_kl": history[-1].get("student_kl") if history else None,
            "published_version": self.published_version,
            "latest_publication": (self.publisher.latest()
                                   if self.publisher is not None and self.rank == 0 else None),
        }

    @staticmethod
    def _teacher_tensor(
            teacher: Callable[[Sequence[Rl6DatasetRow], Rl6GpuBatch],
                              Sequence[Rl6TeacherSample] | Tensor],
            dataset: Rl6ShardDataset, chunk: Sequence[int],
            batch: Rl6GpuBatch) -> Tensor:
        """Validate teacher supervision against each row's own catalog."""
        rows = [dataset.rows[index] for index in chunk]
        catalogs = [dataset.catalog(index) for index in chunk]
        try:
            supplied = teacher(rows, batch)
        except TypeError as two_argument_error:
            # Compatibility with an older one-argument teacher callable; the
            # catalog/length validation below still binds its tensor to rows.
            try:
                supplied = teacher(batch)  # type: ignore[call-arg]
            except TypeError:
                raise two_argument_error from None
        action_len = batch.action_len
        if isinstance(supplied, Tensor):
            probabilities = supplied.detach().float().to("cpu")
            if probabilities.shape != (len(chunk), action_len):
                raise Rl6RunnerError(
                    "rl6_teacher_shape_mismatch",
                    f"{tuple(probabilities.shape)} != {(len(chunk), action_len)}")
            for position, (catalog_len, _digest) in enumerate(catalogs):
                padded = probabilities[position, catalog_len:]
                if bool(padded.abs().sum() > 1e-9):
                    raise Rl6RunnerError(
                        "rl6_teacher_catalog_mismatch",
                        f"row {position} places teacher mass outside its "
                        f"{catalog_len}-action catalog")
            return probabilities
        samples = list(supplied)
        if len(samples) != len(chunk):
            raise Rl6RunnerError("rl6_teacher_row_count_mismatch",
                                 f"{len(samples)}!={len(chunk)}")
        probabilities = torch.zeros(len(chunk), action_len)
        for position, (sample, (catalog_len, catalog_digest)) in enumerate(
                zip(samples, catalogs, strict=True)):
            if not isinstance(sample, Rl6TeacherSample):
                raise Rl6RunnerError("rl6_teacher_requires_probabilities_or_action")
            if sample.catalog_len != catalog_len:
                raise Rl6RunnerError(
                    "rl6_teacher_catalog_mismatch",
                    f"row {position}: {sample.catalog_len}!={catalog_len}")
            if sample.catalog_digest is not None \
                    and sample.catalog_digest.lower() != catalog_digest:
                raise Rl6RunnerError("rl6_teacher_catalog_digest_mismatch",
                                     f"row {position}")
            if sample.probabilities is not None:
                probabilities[position, :catalog_len] = torch.tensor(
                    sample.probabilities, dtype=torch.float32)
            else:
                probabilities[position, int(sample.action)] = 1.0
        valid = batch.action_valid
        if not bool(torch.isfinite(probabilities).all()) \
                or bool((probabilities < 0).any()):
            raise Rl6RunnerError("rl6_invalid_teacher_probabilities")
        if bool((probabilities.masked_select(~valid) > 0).any()):
            raise Rl6RunnerError("rl6_teacher_mass_on_an_illegal_action")
        mass = probabilities.masked_fill(~valid, 0.0).sum(-1)
        if not bool(torch.allclose(mass, torch.ones_like(mass), atol=1e-5)):
            raise Rl6RunnerError("rl6_teacher_probabilities_must_sum_to_one")
        return probabilities


def _distributed_initialized() -> bool:
    return bool(torch.distributed.is_available() and torch.distributed.is_initialized())


# ---------------------------------------------------------------------------
# fixtures (benchmark, CLI and tests share the exact wire path)


def synthetic_decision_observation(*, ascension: int = 10, floor: int = 5,
                                  seed: int = 0) -> dict[str, Any]:
    """A minimal but real public combat decision (encoded through the wire codec)."""
    if not 0 <= ascension <= 10 or floor < 0:
        raise Rl6RunnerError("rl6_invalid_fixture_progress")
    enemy_hp = 40 + (seed % 7)

    def card(entity_id: str, definition_id: str, name: str, *, cost: int,
             damage: float | None = None, block: float | None = None) -> dict[str, Any]:
        value: dict[str, Any] = {
            "entity_id": entity_id, "definition_id": definition_id, "name": name,
            "type": "Attack" if damage is not None else "Skill",
            "cost": cost, "description": "A public card.",
        }
        if damage is not None:
            value["damage"] = damage
        if block is not None:
            value["block"] = block
        return value

    return {
        "schema": "sts2.p1/observation-1",
        "profile": "p1-global-r1",
        "revision": "r1.9",
        "status": "decision",
        "run": {"content": {"act": 1, "floor": floor, "ascension": ascension}},
        "player": {"content": {
            "entity_id": "p1", "character_definition_id": "IRONCLAD",
            "character_name": "Ironclad", "hp": 70, "max_hp": 80, "gold": 99,
            "max_potion_slots": 2}},
        "scene": {"family": "combat", "native_kind": "combat_turn", "content": {
            "round_number": 1, "turn_number": 1, "energy": 3, "stars": 0,
            "player": {"entity_id": "p1", "hp": 70, "max_hp": 80, "block": 0},
            "enemies": [{"entity_id": "e1", "definition_id": "CULTIST",
                         "name": "Cultist", "hp": enemy_hp, "max_hp": enemy_hp,
                         "block": 0,
                         "intent": {"kind": "attack", "damage": 6, "hits": 1}}],
            "hand": [
                card("c1", "STRIKE_IRONCLAD", "Strike", cost=1, damage=6),
                card("c2", "BASH", "Bash", cost=2, damage=8),
                card("c3", "DEFEND_IRONCLAD", "Defend", cost=1, block=5),
            ],
            "surface": {"playable_cards": [
                {"entity_id": "c1", "target_entity_ids": ["e1"]},
                {"entity_id": "c2", "target_entity_ids": ["e1"]},
                {"entity_id": "c3", "can_play": True},
            ]},
        }},
        "piles": {"content": {"zones": [
            {"zone": "draw", "ordering": "unordered_multiset", "cards": [
                card("d1", "STRIKE_IRONCLAD", "Strike", cost=1, damage=6)]},
            {"zone": "discard", "ordering": "native_visible_order", "cards": []},
            {"zone": "exhaust", "ordering": "native_visible_order", "cards": []},
        ]}},
        "deck": {"content": {"cards": [
            card("c1", "STRIKE_IRONCLAD", "Strike", cost=1, damage=6),
            card("c2", "BASH", "Bash", cost=2, damage=8),
            card("c3", "DEFEND_IRONCLAD", "Defend", cost=1, block=5),
        ]}},
        "catalog": [
            {"choice_id": "a0", "kind": "combat.play_card", "subject": "c1",
             "target": "e1", "label": "Strike -> Cultist", "mapped": True,
             "previews": [{"target_entity_id": "e1", "damage": 6}]},
            {"choice_id": "a1", "kind": "combat.play_card", "subject": "c2",
             "target": "e1", "label": "Bash -> Cultist", "mapped": True,
             "previews": [{"target_entity_id": "e1", "damage": 8}]},
            {"choice_id": "a2", "kind": "combat.end_turn", "label": "End Turn",
             "mapped": True},
            {"choice_id": "a3", "kind": "combat.play_card", "subject": "c3",
             "label": "Defend", "mapped": True},
        ],
    }


def fixture_vocabulary(*, ascension: int = 10, floor: int = 5) -> Vocabulary:
    """The deterministic vocabulary of the synthetic decision observation.

    It is explicit (not inferred) so the fixture carries no unknown definition
    and therefore no text-encoder call: the Friday eager/graph parity gate needs
    a static-shape forward, and an unknown definition would force the data
    dependent fallback in ``CudaGraphBucketRunner``.
    """
    del ascension, floor  # the definitions do not depend on public progress
    return Vocabulary({
        "card": ["STRIKE_IRONCLAD", "BASH", "DEFEND_IRONCLAD"],
        "enemy": ["CULTIST"],
        "character": ["IRONCLAD"],
        "action": ["combat.play_card", "combat.end_turn"],
    })


def build_fixture_page(rows: int, *, ascension: int = 10, floor: int = 5,
                       page_id: str = "rl6-fixture",
                       vocabulary: Vocabulary | None = None
                       ) -> tuple[ColumnarWirePage, Vocabulary]:
    """Pack ``rows`` real encoded wire rows into one immutable page."""
    if type(rows) is not int or rows <= 0:
        raise Rl6RunnerError("rl6_invalid_fixture_rows", repr(rows))
    # Default to the frozen production vocabulary; an explicit vocabulary (for a
    # stripped test fixture) is still honoured.
    vocab = vocabulary or _load_vocabulary(None)
    encoded = encode_observation(
        synthetic_decision_observation(ascension=ascension, floor=floor), vocabulary=vocab)
    page = ColumnarWirePage.build([encoded.wire] * rows, page_id=page_id)
    return page, vocab


def fixture_outcome_distribution(*, ascension: int = 10, floor: int = 5,
                                 bias: int = 0) -> tuple[float, ...]:
    """A legal-only 53-class distribution (all mass on reachable classes)."""
    from stpd.rl.rl6_heads import legal_outcome_mask

    legal = legal_outcome_mask(ascension, floor, 0)
    indices = [int(index) for index in legal.nonzero()[:, 0]]
    weights = torch.linspace(1.0, 2.0, len(indices))
    if bias:
        weights[(bias + floor) % len(indices)] += 2.0
    weights = weights / weights.sum()
    row = [0.0] * OUTCOME_CLASSES
    for index, weight in zip(indices, weights.tolist(), strict=True):
        row[index] = weight
    return tuple(row)


def build_fixture_sidecar(page: ColumnarWirePage, *, vocabulary: Vocabulary,
                          trajectories: int = 4, trajectory_rows: int = 4,
                          policy_version: int = 0,
                          problem_share: float = 0.5,
                          trajectory_prefix: str = "") -> Rl6RolloutSidecar:
    """A valid sidecar: TD rows + one hard terminal row per terminal trajectory.

    ``trajectory_prefix`` makes the ids unique when a single fixture run writes
    several pages: the learner now assembles episodes across pages, so reusing
    ``t0..t3`` on every page would (correctly) be refused as a duplicate step.
    """
    if type(trajectories) is not int or trajectories <= 0:
        raise Rl6RunnerError("rl6_invalid_fixture_trajectories")
    if page.row_count != trajectories * trajectory_rows:
        raise Rl6RunnerError("rl6_fixture_row_count_mismatch",
                             f"{page.row_count}!={trajectories * trajectory_rows}")
    probs = fixture_outcome_distribution()
    boundary = fixture_outcome_distribution(bias=1)
    rows: list[Rl6RolloutRow] = []
    row_index = 0
    for trajectory in range(trajectories):
        terminal = trajectory % 2 == 0
        problem = (trajectory / trajectories) < problem_share
        for step in range(trajectory_rows):
            last = step == trajectory_rows - 1
            outcome_class = (49 if terminal and last
                             else 0)
            rows.append(Rl6RolloutRow(
                trajectory_id=f"{trajectory_prefix}t{trajectory}",
                step=step,
                action=step % 3 + (trajectory % 2),
                old_logp=-math.log(4.0) - 0.01 * step,
                reward=(0.25 if last else 0.0),
                value=0.1 * step,
                terminal=terminal and last,
                combat=trajectory % 3 != 2,
                outcome_class=outcome_class,
                hp_target=10.0 + 0.5 * step,
                outcome_probs=probs,
                boundary_probs=(None if terminal else (boundary if last else None)),
                natural_problem=(f"act{1 + trajectory % 3}" if problem else None),
                problem=problem,
                weight=1.0,
                policy_version=policy_version,
                ascension=10,
            ))
            row_index += 1
    sidecar = Rl6RolloutSidecar(
        page_id=page.page_id, page_sha256=page.page_sha256.hex(),
        vocab_digest=vocabulary.digest, policy_version=policy_version, rows=rows)
    sidecar.validate()
    return sidecar


@dataclass(frozen=True)
class Rl6FixtureRun:
    """Paths of a self-contained on-disk fixture run."""

    root: Path
    pages: tuple[Path, ...]
    sidecars: tuple[Path, ...]
    vocabulary: Vocabulary

    def dataset(self, **kwargs: Any) -> Rl6ShardDataset:
        return Rl6ShardDataset(self.pages, vocabulary=self.vocabulary, **kwargs)


def write_fixture_run(root: str | os.PathLike[str], *, rows: int = 64,
                      page_size: int = 64, trajectory_rows: int = 4,
                      policy_version: int = 0) -> Rl6FixtureRun:
    """Write real ``ColumnarWirePage`` + sidecar fixtures under ``root``."""
    from stpd.p1.v3.batch import write_page

    if type(page_size) is not int or page_size <= 0:
        raise Rl6RunnerError("rl6_invalid_fixture_page_size")
    pages: list[Path] = []
    sidecars: list[Path] = []
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    # Use the frozen direct-host vocabulary so the fixture shards are admissible
    # by the same ``run_learner`` dispatch Friday uses (no parallel test vocab).
    vocabulary: Vocabulary | None = _load_vocabulary(None)
    remaining = rows
    index = 0
    while remaining > 0:
        count = min(page_size, remaining)
        count -= count % trajectory_rows
        if count <= 0:
            count = trajectory_rows
        page, vocabulary = build_fixture_page(
            count, page_id=f"rl6-fixture-{index:03d}", vocabulary=vocabulary)
        page_path = write_page(page, directory / f"page-{index:03d}.p1v3")
        sidecar = build_fixture_sidecar(
            page, vocabulary=vocabulary, trajectories=count // trajectory_rows,
            trajectory_rows=trajectory_rows, policy_version=policy_version,
            trajectory_prefix=f"p{index:03d}-")
        sidecar_path = directory / f"page-{index:03d}.p1v3.rollout.json"
        sidecar_path.write_bytes(json.dumps(sidecar.to_json(), sort_keys=True).encode())
        pages.append(page_path)
        sidecars.append(sidecar_path)
        remaining -= count
        index += 1
    assert vocabulary is not None
    return Rl6FixtureRun(root=directory, pages=tuple(pages), sidecars=tuple(sidecars),
                         vocabulary=vocabulary)


def _load_vocabulary(path: str | os.PathLike[str] | None) -> Vocabulary:
    """Load the frozen vocabulary every RL6 role must share.

    A relative configured path is resolved against the repository root, matching
    the portable ``[rl6].vocab_path`` in the Friday profile; the default is the
    same fixture the direct host encodes against.
    """
    root = Path(__file__).resolve().parents[3]
    source = Path(path) if path else root / RL6_DEFAULT_VOCAB_PATH
    if not source.is_absolute():
        source = root / source
    if not source.is_file():
        raise Rl6RunnerError("rl6_vocabulary_missing", str(source))
    try:
        return Vocabulary.loads(source.read_bytes())
    except (OSError, ValueError) as error:
        raise Rl6RunnerError("rl6_vocabulary_invalid",
                             f"{source}: {error}") from None


def _teacher_from_records(records: Any) -> Callable[
        [Sequence[Rl6DatasetRow], Rl6GpuBatch], Sequence[Rl6TeacherSample]]:
    """Build a teacher callable from exported per-(trajectory, step) records."""
    raw_rows = records.get("rows") if isinstance(records, dict) else records
    if not isinstance(raw_rows, list) or not raw_rows:
        raise Rl6RunnerError("rl6_teacher_records_invalid")
    table: dict[tuple[str, int], Rl6TeacherSample] = {}
    for raw in raw_rows:
        if not isinstance(raw, dict):
            raise Rl6RunnerError("rl6_teacher_records_invalid")
        trajectory = raw.get("trajectory_id")
        step = raw.get("step")
        catalog_len = raw.get("catalog_len")
        if not isinstance(trajectory, str) or not trajectory or type(step) is not int \
                or type(catalog_len) is not int:
            raise Rl6RunnerError("rl6_teacher_records_invalid")
        probabilities = raw.get("probabilities")
        action = raw.get("action")
        table[(trajectory, step)] = Rl6TeacherSample(
            catalog_len=catalog_len,
            probabilities=(None if probabilities is None
                           else tuple(float(value) for value in probabilities)),
            action=action,
            catalog_digest=raw.get("catalog_digest"))

    def teacher(rows: Sequence[Rl6DatasetRow], _batch: Rl6GpuBatch
                ) -> Sequence[Rl6TeacherSample]:
        out: list[Rl6TeacherSample] = []
        for row in rows:
            sample = table.get((row.trajectory_id, row.step))
            if sample is None:
                raise Rl6RunnerError(
                    "rl6_teacher_required",
                    f"no teacher record for {row.trajectory_id}:{row.step}")
            out.append(sample)
        return out

    return teacher


def _resolve_teacher(rl6: dict[str, Any],
                     shard_root: str | os.PathLike[str] | None = None
                     ) -> Callable[..., Any] | None:
    """A real teacher callable from the dispatch (callable, mapping or JSON path).

    When a distillation run names only its shard directory, a
    :data:`RL6_TEACHER_FILENAME` payload written beside the pages is admitted
    directly: that is the exporter's exact output and needs no conversion.
    """
    teacher = rl6.get("teacher")
    if callable(teacher):
        return cast(Callable[..., Any], teacher)
    if isinstance(teacher, Mapping):
        table = dict(teacher)

        def from_mapping(rows: Sequence[Rl6DatasetRow], _batch: Rl6GpuBatch
                         ) -> Sequence[Rl6TeacherSample]:
            out: list[Rl6TeacherSample] = []
            for row in rows:
                sample = table.get((row.trajectory_id, row.step))
                if sample is None:
                    raise Rl6RunnerError(
                        "rl6_teacher_required",
                        f"no teacher record for {row.trajectory_id}:{row.step}")
                if isinstance(sample, Mapping):
                    sample = Rl6TeacherSample(
                        catalog_len=sample["catalog_len"],
                        probabilities=(None if sample.get("probabilities") is None
                                       else tuple(sample["probabilities"])),
                        action=sample.get("action"),
                        catalog_digest=sample.get("catalog_digest"))
                if not isinstance(sample, Rl6TeacherSample):
                    raise Rl6RunnerError("rl6_teacher_records_invalid")
                out.append(sample)
            return out

        return from_mapping
    path = rl6.get("teacher_path")
    if (not isinstance(path, str) or not path) and shard_root is not None:
        candidate = Path(shard_root) / RL6_TEACHER_FILENAME
        if candidate.is_file():
            path = str(candidate)
    if isinstance(path, str) and path:
        source = Path(path)
        if not source.is_file():
            raise Rl6RunnerError("rl6_teacher_required", str(source))
        try:
            records = json.loads(source.read_bytes())
        except (OSError, ValueError) as error:
            raise Rl6RunnerError("rl6_teacher_records_invalid", str(error)) from None
        return _teacher_from_records(records)
    return None


# ---------------------------------------------------------------------------
# learner-config dispatch bridge (segment_learner.py hook)


def live_config_from_learner(config: Any, work: Path, dataplane: dict[str, Any] | None
                             ) -> Rl6LiveConfig:
    """Map a ``LearnerConfig`` + its free-form dataplane dict to an RL6 run."""
    rl6 = dict((dataplane or {}).get("rl6") or {})
    if not rl6:
        raise Rl6RunnerError("rl6_dispatch_requires_dataplane_rl6")
    train = Rl6TrainConfig(
        dataset_rows=rl6.get("dataset_rows", 16384),
        microbatch_rows=rl6.get("microbatch_rows", 256),
        entropy_coef=rl6.get("entropy_coef", 0.01),
        entropy_normalization=rl6.get("entropy_normalization", "ln_k"),
        noncombat_log_barrier_coef=rl6.get("noncombat_log_barrier_coef", 0.005),
        clip=rl6.get("clip", 0.20),
        clip_high=rl6.get("clip_high", 0.0),
        weight_decay=rl6.get("weight_decay", 0.0),
        ema_kl_coef=rl6.get("ema_kl_coef", rl6.get("ema_kl", 0.0)),
        value_coef=rl6.get("value_coef", 0.2),
        terminal_coef=rl6.get("terminal_coef", 0.1),
        hp_coef=rl6.get("hp_coef", 0.1),
        target_kl=rl6.get("target_kl", 0.03),
        ema_decay=rl6.get("ema_decay", 0.999),
        ema_warmup=bool(rl6.get("ema_warmup", False)),
        learning_rate=rl6.get("learning_rate", getattr(config, "lr", 3.0e-4)),
        head_lr=rl6.get("head_lr", 1.0e-3),
        max_grad_norm=rl6.get("max_grad_norm", 1.0),
        warmup_steps=rl6.get("warmup_steps", 0),
        warmup_head=bool(rl6.get("warmup_head", False)),
        decay_mode=rl6.get("decay_mode", "none"),
        decay_start_fraction=rl6.get("decay_start_fraction", 0.6),
        decay_min_ratio=rl6.get("decay_min_ratio", 0.1),
        decay_steps=rl6.get("decay_steps", 0),
        decay_seconds=rl6.get("decay_seconds", 0.0),
        distill_temperature=rl6.get("distill_temperature", 3.0),
        distill_decay_steps=rl6.get("distill_decay_steps", 1000),
    )
    world_size = int(rl6.get("world_size", os.environ.get("WORLD_SIZE", "1")))
    rank = (int((dataplane or {}).get("rank", os.environ.get("RANK", "0")))
            if world_size > 1 else 0)
    publish = rl6.get("publish_dir")
    if publish is None:
        publish = str(work / "rl6-publish")
    shm_name = (str(rl6["shm_name"]) if rl6.get("shm_name")
                else os.environ.get("FC_RL6_SHM_NAME") or None)
    if not shm_name and rl6.get("r20_native"):
        shm_name = f"/dev/shm/rl6-r20-{os.environ.get('SLURM_JOB_ID', 'local')}"
    return Rl6LiveConfig(
        model_arch=str(rl6.get("model_arch", "mfast_256")),
        train=train,
        device=str(rl6.get("device", getattr(config, "device", "cpu"))),
        seed=int(getattr(config, "seed", 1)),
        world_size=world_size,
        rank=rank,
        backend=rl6.get("backend"),
        publish_dir=str(publish),
        milestone_dir=(str(rl6["milestone_dir"])
                       if rl6.get("milestone_dir") else None),
        keep_recent=int(rl6.get("keep_recent", 5)),
        milestone_every=int(rl6.get("milestone_every", 0)),
        publish_every=int(rl6.get("publish_every", 1)),
        advantage=Rl6AdvantageConfig(
            norm=str(rl6.get("advantage_norm", "by_combat")),
            gae_lambda=float(rl6.get("gae_lambda", 0.99)),
            combat_end_kappa=float(rl6.get("combat_end_kappa", 0.5)),
        ),
        problem_replay_weight=float(rl6.get("problem_replay_weight", 2.0)),
        sync_timing=bool(rl6.get("sync_timing", True)),
        threads=int(getattr(config, "threads", 1)),
        compile_model=bool(rl6.get("compile_model", rl6.get("compile", False))),
        compile_mode=str(rl6.get("compile_mode", "default")),
        learner_cpu_producer=bool(rl6.get("learner_cpu_producer", False)),
        grad_accum_steps=int(rl6.get("grad_accum_steps", 1)),
        freeze_text_encoder=bool(rl6.get("freeze_text_encoder", False)),
        async_publish=bool(rl6.get("async_publish", True)),
        prefetch_workers=int(rl6.get("prefetch_workers", 0)),
        pin_memory=bool(rl6.get("pin_memory", False)),
        prefetch_h2d=bool(rl6.get("prefetch_h2d", False)),
        short_scenes=bool(rl6.get("short_scenes", False)),
        action_bucket_8=bool(rl6.get("action_bucket_8", False)),
        shm_name=shm_name,
        init_from_ema=bool(rl6.get("init_from_ema", False)),
        reset_optimizer=bool(rl6.get("reset_optimizer", False)),
        tight_buckets=bool(rl6.get("tight_buckets", False)),
        bf16_allreduce=bool(rl6.get("bf16_allreduce", True)),
        cleanup_consumed_shards=bool(rl6.get("cleanup_consumed_shards", False)),
    )


def run_learner(config: Any, work: Path, io: Any, *, initialize_only: bool = False
                ) -> dict[str, Any]:
    """Run RL6 from a ``SegmentLearner`` dispatch (see ``segment_learner.py``)."""
    dataplane = getattr(io, "dataplane", None) or {}
    live = live_config_from_learner(config, work, dataplane)
    rl6 = dict(dataplane.get("rl6") or {})
    mode = str(rl6.get("entry", "ppo"))
    shard_root = rl6.get("shard_root")
    if not isinstance(shard_root, str) or not shard_root:
        if live.shm_name is not None and not initialize_only \
                and mode not in RL6_DISTILL_ENTRIES:
            shard_root = ""
        else:
            raise Rl6RunnerError("rl6_dispatch_requires_shard_root")
    # One frozen vocabulary crosses every role: the shard reader, the trainer,
    # the snapshot/publisher and therefore the first scheduled publication.
    vocabulary = _load_vocabulary(rl6.get("vocab_path"))
    # The live PPO path must not eagerly reject an uncommitted page that a later
    # poll completes into a terminal trajectory; the source defers it instead.
    dataset = None
    if initialize_only or mode in RL6_DISTILL_ENTRIES:
        dataset = Rl6ShardDataset.from_directory(
            shard_root, vocabulary=vocabulary, advantage=live.advantage,
            require_committed=True)
    trainer = Rl6LiveTrainer(live, vocabulary=vocabulary)
    wall_seconds = float(getattr(config, "wall_seconds", 0.0)) or None
    poll_seconds = float(rl6.get("poll_seconds", 0.05))
    try:
        if initialize_only:
            assert dataset is not None
            summary = {
                "schema": RL6_RUN_SCHEMA, "mode": "initialize_only",
                "model_arch": trainer.model_arch, "rows": 0,
                "policy_version": trainer.policy_version,
                "vocabulary_digest": vocabulary.digest,
                "pages": dataset.page_count,
            }
        elif mode in RL6_DISTILL_ENTRIES:
            assert dataset is not None
            teacher = _resolve_teacher(rl6, shard_root=shard_root)
            if teacher is None:
                raise Rl6RunnerError(
                    "rl6_teacher_required",
                    "entry requests distillation but supplies no teacher "
                    "probabilities/actions")
            distill_rows = int(rl6.get("distill_rows", 5_000_000))
            distillation = trainer.run_distillation(
                dataset=dataset, rows=distill_rows, wall_seconds=wall_seconds,
                teacher=teacher)
            handoff = trainer.snapshot()
            if handoff.vocab_digest != vocabulary.digest:
                raise Rl6CheckpointError("rl6_vocabulary_contract_required")
            if trainer.publisher is not None \
                    and trainer.policy_version > trainer.published_version:
                trainer.publish(milestone=True)
            dataset.close()
            ppo_steps = rl6.get("ppo_steps") or rl6.get("steps") or 1
            ppo = trainer.run_live(
                shard_root=shard_root, vocabulary=vocabulary,
                steps=int(ppo_steps), wall_seconds=wall_seconds,
                poll_seconds=poll_seconds,
                seed=int(getattr(config, "seed", 1)))
            summary = {
                "schema": RL6_RUN_SCHEMA,
                "mode": "distill_then_ppo",
                "model_arch": trainer.model_arch,
                "device": str(trainer.device),
                "vocabulary_digest": vocabulary.digest,
                "distillation": distillation,
                "handoff": {
                    "policy_version": handoff.policy_version,
                    "optimizer_step": handoff.optimizer_step,
                    "vocab_digest": handoff.vocab_digest,
                    "verified": True,
                },
                "ppo": ppo,
                "steps": int(distillation["steps"]) + int(ppo["steps"]),
                "rows": int(distillation["rows"]) + int(ppo["rows"]),
                "policy_version": trainer.policy_version,
                "optimizer_step": trainer.optimizer_step,
                "total_rows": trainer.total_rows,
                "published_version": trainer.published_version,
                "latest_publication": (trainer.publisher.latest()
                                       if trainer.publisher is not None else None),
            }
        else:
            if dataset is not None:
                dataset.close()
            summary = trainer.run_live(
                shard_root=shard_root, vocabulary=vocabulary,
                target_rows=rl6.get("dataset_rows"),
                steps=rl6.get("steps"), wall_seconds=wall_seconds,
                poll_seconds=poll_seconds,
                seed=int(getattr(config, "seed", 1)),
                stop_event=_install_stop_signals())
            summary["vocabulary_digest"] = vocabulary.digest
    finally:
        if dataset is not None:
            with contextlib.suppress(Exception):
                dataset.close()
    (work / "learner-summary.json").write_bytes(
        json.dumps(summary, sort_keys=True).encode("utf-8"))
    return summary


# ---------------------------------------------------------------------------
# CLI


def _install_stop_signals() -> threading.Event:
    """A SIGTERM/SIGINT flag the live loop turns into a clean final checkpoint."""
    stop = threading.Event()

    def request_stop(_signum: int, _frame: Any) -> None:
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):
            signal.signal(signum, request_stop)
    return stop


def _default_run_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def ppo_live_config(args: argparse.Namespace) -> Rl6LiveConfig:
    """Resolve one PPO recipe shared by production and shape calibration."""
    decay_seconds = float(args.decay_seconds)
    if args.decay_mode == "time" and decay_seconds <= 0.0 and float(args.wall_seconds) > 0.0:
        decay_seconds = float(args.wall_seconds)
    train = Rl6TrainConfig(
        dataset_rows=args.dataset_rows, microbatch_rows=args.microbatch_rows,
        entropy_coef=args.entropy_coef,
        entropy_normalization=args.entropy_normalization,
        noncombat_log_barrier_coef=args.noncombat_log_barrier,
        clip=args.clip,
        clip_high=args.clip_high,
        weight_decay=args.weight_decay,
        ema_kl_coef=args.ema_kl,
        value_coef=args.value_coef,
        terminal_coef=args.terminal_coef,
        hp_coef=args.hp_coef,
        target_kl=args.target_kl, ema_decay=args.ema_decay,
        ema_warmup=bool(args.ema_warmup),
        learning_rate=args.learning_rate,
        head_lr=args.head_lr,
        max_grad_norm=args.max_grad_norm,
        warmup_steps=args.warmup_steps,
        warmup_head=bool(getattr(args, "warmup_head", False)),
        decay_mode=args.decay_mode,
        decay_start_fraction=args.decay_start_fraction,
        decay_min_ratio=args.decay_min_ratio,
        decay_steps=args.decay_steps,
        decay_seconds=decay_seconds)
    return Rl6LiveConfig(
        model_arch=args.model, train=train, device=args.device, seed=args.seed,
        world_size=max(1, int(os.environ.get("WORLD_SIZE", "1"))),
        rank=int(os.environ.get("RANK", "0")),
        publish_dir=args.publish_dir, milestone_dir=args.milestone_dir,
        publish_every=args.publish_every,
        milestone_every=args.milestone_every, keep_recent=args.keep_recent,
        compile_model=args.compile_model,
        compile_mode=str(args.compile_mode),
        learner_cpu_producer=bool(args.learner_cpu_producer),
        grad_accum_steps=args.grad_accum_steps,
        ppo_epochs=args.ppo_epochs,
        freeze_text_encoder=args.freeze_text_encoder,
        prefetch_workers=args.prefetch_workers,
        pin_memory=bool(args.pin_memory and args.device == "cuda"),
        prefetch_h2d=args.prefetch_h2d,
        tight_buckets=bool(args.tight_buckets),
        short_scenes=getattr(args, "short_scenes", False),
        action_bucket_8=bool(getattr(args, "action_bucket_8", False)),
        shm_name=(getattr(args, "shm_name", None) or None),
        init_from_ema=bool(getattr(args, "init_from_ema", False)),
        reset_optimizer=bool(getattr(args, "reset_optimizer", False)),
        max_policy_lag=int(args.max_policy_lag),
        bf16_allreduce=not bool(args.no_bf16_allreduce),
        cleanup_consumed_shards=bool(args.cleanup_consumed_shards),
        problem_replay_weight=float(args.problem_replay_weight),
        advantage=Rl6AdvantageConfig(
            norm=args.advantage_norm, gae_lambda=args.gae_lambda,
            combat_end_kappa=args.combat_end_kappa))


def _ppo_cli(args: argparse.Namespace) -> dict[str, Any]:
    # A live directory is scanned continuously when the operator asks for it or
    # gives a wall-clock budget; `--shard-root` alone keeps the one-shot static
    # dataset the offline CLI has always used.
    live = bool(args.shard_root) and bool(args.live or args.wall_seconds > 0)
    dataset = None
    if args.shard_root:
        vocabulary = _load_vocabulary(args.vocab_path)
        if not live:
            dataset = Rl6ShardDataset.from_directory(
                args.shard_root, vocabulary=vocabulary, require_committed=True)
    else:
        fixture = write_fixture_run(_default_run_dir("rl6-ppo-"), rows=args.fixture_rows,
                                    page_size=args.microbatch_rows)
        dataset = fixture.dataset()
        vocabulary = fixture.vocabulary
    config = ppo_live_config(args)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    if args.checkpoint:
        trainer.restore(_load_checkpoint_for_cli(args.checkpoint, trainer))
    if live:
        return trainer.run_live(
            shard_root=args.shard_root, vocabulary=vocabulary,
            target_rows=args.rows, steps=args.steps or None,
            wall_seconds=args.wall_seconds or None, seed=args.seed,
            step_metrics_dir=args.step_metrics_dir, fresh_only=args.fresh_only,
            min_new_rows=args.min_new_rows, no_wrap=args.no_wrap,
            stop_event=_install_stop_signals())
    assert dataset is not None
    return trainer.run(dataset=dataset, rows=args.rows, steps=args.steps or None,
                       wall_seconds=args.wall_seconds or None, seed=args.seed)


def _distill_cli(args: argparse.Namespace) -> dict[str, Any]:
    teacher = (_resolve_teacher({"teacher_path": args.teacher_json},
                                shard_root=args.shard_root)
               if args.teacher_json or args.shard_root else None)
    if args.shard_root:
        vocabulary = _load_vocabulary(args.vocab_path)
        dataset = Rl6ShardDataset.from_directory(
            args.shard_root, vocabulary=vocabulary, require_committed=True)
    else:
        fixture = write_fixture_run(_default_run_dir("rl6-distill-"),
                                    rows=min(args.rows, args.fixture_rows),
                                    page_size=args.microbatch_rows)
        dataset = fixture.dataset()
        vocabulary = fixture.vocabulary
    train = Rl6TrainConfig(
        dataset_rows=args.dataset_rows, microbatch_rows=args.microbatch_rows,
        target_kl=args.target_kl, ema_decay=args.ema_decay,
        distill_temperature=args.distill_temperature,
        distill_decay_steps=args.distill_decay_steps)
    config = Rl6LiveConfig(
        model_arch=args.model, train=train, device=args.device, seed=args.seed,
        publish_dir=args.publish_dir, milestone_dir=args.milestone_dir,
        publish_every=args.publish_every,
        milestone_every=args.milestone_every, keep_recent=args.keep_recent)
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    if args.checkpoint:
        trainer.restore(_load_checkpoint_for_cli(args.checkpoint, trainer))
    return trainer.run_distillation(dataset=dataset, rows=args.rows,
                                    wall_seconds=args.wall_seconds or None,
                                    seed=args.seed, teacher=teacher)


def _load_checkpoint_for_cli(path: str, trainer: Rl6LiveTrainer) -> Rl6Checkpoint:
    from stpd.rl.rl6_checkpoint import load_checkpoint

    return load_checkpoint(path, expected=trainer.contract)


def _bench_cli(args: argparse.Namespace, argv: Sequence[str]) -> int:
    root = Path(__file__).resolve().parents[3]
    benchmark = root / "tools" / "friday" / "fastchain" / "rl6_benchmark.py"
    if not benchmark.is_file():
        raise Rl6RunnerError("rl6_benchmark_script_missing", str(benchmark))
    forwarded = [sys.executable, str(benchmark), "--mode", "all", "--model", args.model,
                 "--device", args.device, "--rows", str(args.benchmark_rows)]
    if args.output:
        forwarded += ["--output-dir", args.output]
    return subprocess.run(forwarded, check=False).returncode  # noqa: S603 -- fixed argv


def build_parser() -> argparse.ArgumentParser:
    """The operator CLI (``python -m stpd.rl.rl6_runner``)."""
    parser = argparse.ArgumentParser(description="Live RL6 training / distillation / bench")
    parser.add_argument("--mode", choices=("ppo", "distill", "bench"), default="ppo")
    parser.add_argument("--model", choices=RL6_MODEL_ARCHES, default="mfast_256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=0,
                        help="rows to consume (0 = dataset_rows for ppo / 5M for distill)")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--dataset-rows", type=int, default=16384)
    parser.add_argument("--microbatch-rows", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--head-lr", type=float, default=1.0e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--entropy-normalization", choices=("ln_k", "nats"),
                        default="ln_k")
    parser.add_argument("--noncombat-log-barrier", type=float, default=0.005)
    parser.add_argument("--clip", type=float, default=0.20)
    parser.add_argument("--clip-high", type=float, default=0.0,
                        help="B3 upper PPO clip bound (0 = symmetric --clip)")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="explicit AdamW weight decay (0.0 matches RL5-E2)")
    parser.add_argument("--ema-kl", type=float, default=0.0,
                        help="B4 forward KL(pi_EMA || pi_theta) anchor coefficient")
    parser.add_argument("--init-from-ema", action="store_true",
                        help="B4 cooling fork: initialize both model and EMA from "
                             "checkpoint EMA")
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="B4 cooling fork: reset AdamW moments and anchor "
                             "LR warmup at the restored step")
    parser.add_argument("--value-coef", type=float, default=0.2)
    parser.add_argument("--terminal-coef", type=float, default=0.1)
    parser.add_argument("--hp-coef", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-head", action="store_true",
                        help="also warm up the decoupled head_lr group")
    parser.add_argument("--decay-mode", choices=("none", "steps", "time"), default="none")
    parser.add_argument("--decay-start-fraction", type=float, default=0.6)
    parser.add_argument("--decay-min-ratio", type=float, default=0.1)
    parser.add_argument("--decay-steps", type=int, default=0)
    parser.add_argument("--decay-seconds", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-warmup", action="store_true",
                        help="calibrate early EMA steps with "
                             "min(decay, (1+step)/(10+step))")
    parser.add_argument("--distill-temperature", type=float, default=3.0)
    parser.add_argument("--distill-decay-steps", type=int, default=1000)
    parser.add_argument("--advantage-norm", choices=("joint", "by_combat"),
                        default="by_combat")
    parser.add_argument("--gae-lambda", type=float, default=0.99)
    parser.add_argument("--combat-end-kappa", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--wall-seconds", type=float, default=0.0)
    parser.add_argument("--shard-root", type=str, default=None)
    parser.add_argument("--live", action="store_true",
                        help="rescan the shard directory and train newly finalized "
                             "pages (rank 0 owns the scan under DDP)")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="microbatches per optimizer step (8-32k global rows)")
    parser.add_argument("--ppo-epochs", type=int, default=1,
                        help="PPO update epochs per freshly ingested rollout batch "
                             "(early-stops on synchronized target_kl)")
    parser.add_argument("--compile", dest="compile_model", action="store_true",
                        help="torch.compile the trunk on CUDA (graceful no-op on CPU)")
    parser.add_argument("--compile-mode", choices=_RL6_COMPILE_MODES,
                        default="default",
                        help="torch.compile mode (default | max-autotune-no-cudagraphs "
                             "| reduce-overhead)")
    parser.add_argument("--learner-cpu-producer", action="store_true",
                        help="decode pages/targets in one spawned CUDA-free CPU "
                             "process and stream microbatches through shared memory")
    parser.add_argument("--prefetch-workers", type=int, default=2,
                        help="background decode/pack worker threads (0 = synchronous)")
    parser.add_argument("--prefetch-h2d", action="store_true",
                        help="issue the next pinned live microbatches on a CUDA copy stream")
    parser.add_argument("--pin-memory", action="store_true",
                        help="pin CPU microbatches for async H2D on CUDA")
    parser.add_argument("--freeze-text-encoder", action="store_true",
                        help="closed vocabulary: freeze the text encoder and run DDP "
                             "with find_unused_parameters=False, static_graph=True")
    parser.add_argument("--short-scenes", action="store_true",
                        help="pack short scenes within each fixed rank step")
    parser.add_argument("--action-bucket-8", action="store_true",
                        help="R20 native action bucket 8 + six-tier grouping")
    parser.add_argument("--shm-name", type=str, default=None,
                        help="R20 native SHM region consumed instead of pages")
    parser.add_argument("--tight-buckets", action="store_true",
                        help="use finer (48/64/96/128 x 16/32/64) scene/action buckets "
                             "and length-grouped microbatches")
    parser.add_argument("--max-policy-lag", type=int, default=0,
                        help="skip unconsumed live shard pages older than "
                             "policy_version - max_policy_lag (0 = disabled)")
    parser.add_argument("--no-bf16-allreduce", action="store_true",
                        help="disable DDP BF16 gradient compression hook (use FP32 all-reduce)")
    parser.add_argument("--cleanup-consumed-shards", action="store_true",
                        help="rank 0 unlinks already-closed shard pages & sidecars "
                             "from the prior round (keeps /dev/shm bounded)")
    parser.add_argument("--vocab-path", type=str,
                        default=str(Path(__file__).resolve().parents[3]
                                    / RL6_DEFAULT_VOCAB_PATH))
    parser.add_argument("--teacher-json", type=str, default=None)
    parser.add_argument("--fixture-rows", type=int, default=64)
    parser.add_argument("--publish-dir", type=str, default=None)
    parser.add_argument("--milestone-dir", type=str, default=None,
                        help="optional persistent root for full milestone checkpoints")
    parser.add_argument("--publish-every", type=int, default=1)
    parser.add_argument("--milestone-every", type=int, default=0)
    parser.add_argument("--keep-recent", type=int, default=5)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--step-metrics-dir", type=str, default=None)
    parser.add_argument("--fresh-only", action="store_true",
                        help="consume each new row once: no B2 resampling or batch "
                             "padding; problem rows use a per-row loss weight")
    parser.add_argument("--problem-replay-weight", type=float, default=2.0,
                        help="B2 weight for rows marked problem: sampling weight when "
                             "replaying, else a normalized per-row loss weight")
    parser.add_argument("--min-new-rows", type=int, default=0,
                        help="minimum fresh rows per live PPO round (0 = any)")
    parser.add_argument("--no-wrap", action="store_true",
                        help="use balanced non-wrapping microbatches across ranks")
    parser.add_argument("--benchmark-rows", type=int, default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; prints one JSON summary and returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "bench":
        return _bench_cli(args, sys.argv[1:] if argv is None else list(argv))
    if args.rows == 0:
        args.rows = (args.dataset_rows if args.mode == "ppo" else 5_000_000)
    try:
        summary = _ppo_cli(args) if args.mode == "ppo" else _distill_cli(args)
    except (Rl6RunnerError, Rl6CheckpointError) as error:
        print(json.dumps({"schema": RL6_RUN_SCHEMA, "failed": getattr(error, "code",
                                                                    type(error).__name__),
                          "detail": str(error)}))
        return 2
    if args.output:
        Path(args.output).write_bytes(json.dumps(summary, indent=2, sort_keys=True).encode())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - operator entry point
    # torchrun -m executes this file as __main__. Use the same module
    # identity as learner_source for training batches and runner errors.
    from stpd.rl.rl6_runner import main as run_cli

    raise SystemExit(run_cli())


__all__ = [
    "A100_BF16_TFLOPS",
    "A100_HBM_BYTES_PER_S",
    "MODEL_FAMILY_RL6",
    "RL6_ARCHITECTURE_FLOPS",
    "RL6_CANONICAL_ACTION_LEN",
    "RL6_CANONICAL_SCENE_LEN",
    "RL6_DEFAULT_VOCAB_PATH",
    "RL6_DISTILL_ENTRIES",
    "RL6_MODEL_ARCHES",
    "RL6_RUN_SCHEMA",
    "RL6_TEACHER_FILENAME",
    "RL6_LEGACY_SIDECAR_SCHEMAS",
    "RL6_SIDECAR_SCHEMA",
    "RL6_SIDECAR_SCHEMAS",
    "TEN_GIGABIT_BYTES_PER_S",
    "Rl6AdvantageConfig",
    "Rl6BatchPrefetcher",
    "Rl6DatasetRow",
    "Rl6DistillBatch",
    "Rl6FixtureRun",
    "Rl6LiveConfig",
    "Rl6LiveShardSource",
    "Rl6LiveTrainer",
    "Rl6PpoTargets",
    "Rl6PrefetchJob",
    "Rl6ReplayBuffer",
    "Rl6RolloutRow",
    "Rl6RolloutSidecar",
    "Rl6RunnerError",
    "Rl6ShardDataset",
    "Rl6TeacherSample",
    "Rl6TrainConfig",
    "Rl6TrainingBatch",
    "build_fixture_page",
    "build_fixture_sidecar",
    "compute_gae_advantages",
    "fixture_outcome_distribution",
    "fixture_vocabulary",
    "live_config_from_learner",
    "main",
    "mfu_percent",
    "mfu_percent_at_shape",
    "normalize_advantages",
    "release_roofline_estimate",
    "rl6_flops_per_row",
    "run_learner",
    "shape_flops_per_row",
    "synthetic_decision_observation",
    "write_fixture_run",
]
