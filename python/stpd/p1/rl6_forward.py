"""RL6 microbatch packing and bucketed CUDA-graph replay.

`pack_token_budget_microbatches` replaces the old 32-row, padded-attention-area
microbatcher with clean shape buckets: up to 256 rows per microbatch, a scene
token budget of 32k by default, and an exact-length fallback for long-tail rows
so a row is never truncated. `CudaGraphBucketRunner` captures and replays
static-shape graphs on CUDA for common buckets with pre-allocated buffers and
falls back transparently to eager on CPU, while gradients are enabled, for
dynamic long-tail shapes or when unknown-definition text makes shapes data
dependent. `enable_torch_compile` optionally compiles the same model in place on
CUDA (fusing RMSNorm/RoPE/SwiGLU/tables and the flag projection) and is a no-op
on CPU or when Dynamo rejects the module. `check_zero_lag_logp_parity` is the
same-weight gate over the full valid action set.

`CudaGraphBucketRunner` also accepts an optional
:class:`~stpd.p1.rl6_graph_policy.CompactGraphPlan`.  A compact runner captures
only the explicitly planned static keys; every unplanned or not-yet-captured key
takes the raw eager path with an attributed reason.  It never captures from
``run`` (so parity probes and hot weight updates cannot grow the graph set).
Captured graphs and their static outputs stay one entry per key, but all graphs
of one runner may share **one** CUDA graph memory pool
(``share_graph_pool=True``): every replay is serialized under the runtime's
model lock, so a single pool is safe and R18+'s extra row tiers no longer each
allocate a private pool.  The consequence is explicit -- a replay of key B may
reuse key A's in-pool intermediate/output allocations, so a caller reading a
``clone=False`` output must copy it before the next replay.  ``run(clone=True)``
is the default and :class:`SceneSplit` copies the short graph out first.  The
default construction (``compact_plan=None``) preserves the historical
lazy-capture behaviour exactly.

Compact opt-ins add observation and reuse without changing that default:
``shape_counters`` counts one requested key per batch for plan selection, and
``reuse_graph_shapes`` lets a planned larger key serve a smaller batch by padding
rows, scene tokens and actions with already-masked slots.  The plan itself is
finite and explicit; neither option captures from ``run``.
``per_shape_batch_buckets`` keeps finer row tiers on hot shapes from changing
the padded batch size (and therefore the graph key) of a rarer shape.
"""
from __future__ import annotations

import contextlib
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .rl6_graph_policy import CompactGraphPlan, GraphShapeTally
from .rl6_model import Rl6ForwardOutput, Rl6GpuBatch, Rl6MFast


def precision_scope(device: torch.device | str, use_bf16: bool
                    ) -> contextlib.AbstractContextManager[Any]:
    """The one BF16 autocast scope shared by eager, capture and live serving.

    ``Rl6MFast.score_actions`` disables autocast around the score head itself,
    so ``strict_fp32_scores`` stays authoritative while the trunk runs BF16.
    Non-CUDA devices and ``use_bf16=False`` are an exact no-op.
    """
    if use_bf16 and torch.device(device).type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def isolate_compile_cache(rank: int | None = None) -> tuple[Path, Path]:
    """Give each DDP rank/process its own Inductor & Triton cache directories.

    Under ``torchrun --nproc_per_node=2``, sharing a single default Inductor or
    Triton cache directory across ranks causes ``FileExistsError`` races and
    corrupted ``cuda_utils`` helper builds.  Pinning per-rank local directories
    under ``TMPDIR`` / ``tempfile.gettempdir()`` keeps compilation isolated.
    """
    effective_rank = (int(rank) if rank is not None
                      else int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))))
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) / (
        f"rl6-compile-cache-u{uid}-r{effective_rank}-p{os.getpid()}")
    inductor_dir = base / "inductor"
    triton_dir = base / "triton"
    inductor_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
    return inductor_dir, triton_dir


def enable_torch_compile(model: nn.Module, *, enabled: bool = False,
                         device: torch.device | str | None = None,
                         mode: str = "default",
                         dynamic: bool | None = False,
                         rank: int | None = None) -> bool:
    """Compile ``model`` in place on CUDA; a harmless no-op everywhere else.

    The A100 step is dominated by hundreds of tiny kernels (RMSNorm, RoPE,
    SwiGLU, ``_NumericTables``, ``_flag_vectors``).  ``torch.compile`` fuses
    them without changing parameter shapes, ``state_dict`` keys or the strict
    FP32 score head.  ``dynamic=False`` keeps static bucket graphs and avoids
    Inductor symbolic-shape ``CantSplit`` crashes; ``cache_size_limit`` is
    raised to 256 so all tight 6x3 = 18 shape x row-bucket combinations can
    compile without a Dynamo recompile-limit fallback.  Compilation is attempted
    only on CUDA and failure falls back to eager (returns ``False``).
    """
    if not enabled:
        return False
    target = torch.device(device) if device is not None else None
    if target is not None and target.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    if not hasattr(torch, "compile") or not hasattr(model, "compile"):
        return False
    isolate_compile_cache(rank=rank)
    dynamo = getattr(torch, "_dynamo", None)
    dynamo_cfg = getattr(dynamo, "config", None)
    if dynamo_cfg is not None and hasattr(dynamo_cfg, "cache_size_limit"):
        with contextlib.suppress(Exception):
            dynamo_cfg.cache_size_limit = max(int(dynamo_cfg.cache_size_limit), 256)
    try:
        try:
            model.compile(mode=mode, dynamic=dynamic)
        except TypeError:
            model.compile(mode=mode)
    except (RuntimeError, TypeError, ValueError):
        return False
    return True


#: Compile modes an inference runner may request.  ``reduce-overhead`` is
#: deliberately absent: it installs torch's own CUDA graph pool and replays
#: hidden graphs, which conflicts with the explicit ``CudaGraphBucketRunner``
#: capture (and with the shared graph pool it owns).  ``max-autotune-no-cudagraphs``
#: is the only aggressive mode that keeps the explicit capture authoritative.
INFERENCE_COMPILE_MODES: tuple[str, ...] = (
    "default", "max-autotune-no-cudagraphs")


def validate_inference_compile_mode(mode: object) -> str:
    """Return ``mode`` when it is safe under explicit CUDA-graph capture."""
    if isinstance(mode, str) and mode == "reduce-overhead":
        raise ValueError(
            "rl6_compile_mode_reduce_overhead_conflicts_with_explicit_cuda_graphs")
    if not isinstance(mode, str) or mode not in INFERENCE_COMPILE_MODES:
        raise ValueError(
            "rl6_compile_mode_must_be_default_or_max_autotune_no_cudagraphs")
    return mode


def compile_inference_callable(model: nn.Module, *, enabled: bool = False,
                               device: torch.device | str | None = None,
                               mode: str = "default",
                               dynamic: bool = False,
                               compiler: Callable[..., Any] | None = None,
                               rank: int | None = None
                               ) -> tuple[Callable[..., Any] | None, str | None]:
    """Compile one eval-only forward callable, never mutating ``model``.

    Returns ``(callable, None)`` on success and ``(None, reason)`` when
    compilation is disabled or the environment cannot compile.  The returned
    wrapper (``torch.compile``) is lazy: a backend failure can still surface on
    the first call, so :class:`CudaGraphBucketRunner` catches it, records the
    warning in ``compile_error`` and permanently falls back to the raw model.

    ``mode="default"`` is deliberate: ``reduce-overhead`` installs its own CUDA
    graph pool and conflicts with the explicit :class:`CudaGraphBucketRunner`
    capture.  ``dynamic=False`` keeps every bucket a static shape.
    """
    mode = validate_inference_compile_mode(mode)
    if not enabled:
        return None, "not_requested"
    target = torch.device(device) if device is not None else None
    if compiler is None:
        if target is not None and target.type != "cuda":
            return None, "compile_inference_requires_cuda"
        if not torch.cuda.is_available():
            return None, "cuda_unavailable"
        if not hasattr(torch, "compile"):
            return None, "torch_compile_unavailable"
        compiler = torch.compile
    isolate_compile_cache(rank=rank)
    dynamo = getattr(torch, "_dynamo", None)
    dynamo_cfg = getattr(dynamo, "config", None)
    if dynamo_cfg is not None and hasattr(dynamo_cfg, "cache_size_limit"):
        with contextlib.suppress(Exception):
            dynamo_cfg.cache_size_limit = max(int(dynamo_cfg.cache_size_limit), 256)
    try:
        return compiler(model, mode=mode, dynamic=dynamic), None
    except (RuntimeError, TypeError, ValueError) as error:
        return None, f"{type(error).__name__}:{str(error)[:320]}"


@dataclass(frozen=True)
class BucketSpec:
    """Common scene/action buckets plus the dynamic exact-length fallback."""

    scene: tuple[int, ...] = (128, 192, 256)
    action: tuple[int, ...] = (32, 64)

    def __post_init__(self) -> None:
        if not self.scene or not self.action:
            raise ValueError("rl6_empty_bucket_spec")
        for values in (self.scene, self.action):
            if any(type(value) is not int or value <= 0 for value in values):
                raise ValueError("rl6_invalid_bucket")
            if tuple(sorted(set(values))) != values:
                raise ValueError("rl6_bucket_spec_must_be_sorted_and_unique")

    @classmethod
    def common(cls) -> BucketSpec:
        return cls()

    @classmethod
    def tight(cls, *, short_scenes: bool = False,
              action_bucket_8: bool = False) -> BucketSpec:
        """Finer scene/action buckets eliminating ~40-60% padding waste on real STS2 frames.

        ``action_bucket_8`` adds the R20 native action bucket ``8`` so live
        frames with 1..8 legal actions stop padding to 16 columns.  The default
        ``False`` keeps the historical ``(16, 32, 64)`` action buckets exactly
        for every existing caller.
        """
        if type(action_bucket_8) is not bool:
            raise ValueError("rl6_action_bucket_8_must_be_boolean")
        scene = (48, 64, 96, 128, 192, 256)
        action = (8, 16, 32, 64) if action_bucket_8 else (16, 32, 64)
        # 31 entities plus the global token make a 32-token attention block.
        return cls(scene=((31,) + scene if short_scenes else scene), action=action)

    def scene_bucket(self, length: int) -> int:
        """Smallest common bucket >= length; exact length beyond the last bucket."""
        if type(length) is not int or length <= 0:
            raise ValueError("rl6_invalid_scene_length")
        for bucket in self.scene:
            if length <= bucket:
                return bucket
        return length

    def action_bucket(self, length: int) -> int:
        """Smallest common bucket >= length; exact length beyond the last bucket."""
        if type(length) is not int or length <= 0:
            raise ValueError("rl6_invalid_action_length")
        for bucket in self.action:
            if length <= bucket:
                return bucket
        return length

    def bucket_for(self, scene_len: int, action_len: int) -> tuple[int, int]:
        return self.scene_bucket(scene_len), self.action_bucket(action_len)

    def graphable(self, scene_len: int, action_len: int) -> bool:
        """True exactly for the static common buckets a graph may be captured for."""
        return scene_len in self.scene and action_len in self.action


def graph_plan_candidates(buckets: BucketSpec,
                          row_tiers: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """Every static key a compact runner can capture under this bucket spec.

    This is the host-side ``allowed`` set for
    :meth:`CompactGraphPlan.from_counts`: graphable scene/action buckets crossed
    with the row tiers the caller is willing to warm (normally
    ``runner.batch_buckets`` filtered to ``max_batch_rows``).  It does not
    capture, compile or touch CUDA.
    """
    if not isinstance(buckets, BucketSpec):
        raise TypeError("rl6_graph_plan_candidates_requires_BucketSpec")
    rows = tuple(sorted(set(row_tiers)))
    if not rows:
        raise ValueError("rl6_graph_plan_candidates_need_row_tiers")
    for rows_value in rows:
        if type(rows_value) is not int or rows_value <= 0:
            raise ValueError("rl6_graph_plan_candidates_row_tiers_must_be_positive")
    return tuple((scene, action, rows_value)
                 for scene in buckets.scene
                 for action in buckets.action
                 for rows_value in rows
                 if buckets.graphable(scene, action))


# ``Rl6GpuBatch`` fields grouped by how a static graph batch is padded.  Keeping
# this explicit avoids guessing from shapes when ``scene_len == action_len``;
# tests pin that the three sets cover every dataclass field exactly once.
_SCENE_FIELDS = frozenset({
    "entity_kind", "entity_def", "entity_aux_def", "entity_zone", "entity_flags", "entity_nums",
    "entity_num_mask", "scene_valid", "entity_pos", "pos_mask",
})
_ACTION_FIELDS = frozenset({
    "action_kind", "action_src_idx", "action_dst_idx", "action_nums",
    "action_num_mask", "action_valid",
})
_ACTION_INDEX_FIELDS = frozenset({"action_src_idx", "action_dst_idx"})
_ROW_FIELDS = frozenset({
    "global_nums", "global_mask", "floor", "bosses_cleared", "ascension",
})
_TEXT_FIELDS = frozenset({"text_ids", "text_valid", "text_owner"})

# Optional multi-tensor primitives.  ``vectorized_copies`` turns the per-field
# Python copy/fill loops into one C++ dispatch per dtype; the bytes, field
# order and destination views are unchanged.  Keeping the lookups optional lets
# an older torch fall back to the original loop instead of failing at import.
_FOREACH_COPY = getattr(torch, "_foreach_copy_", None)
_FOREACH_ZERO = getattr(torch, "_foreach_zero_", None)


@dataclass(frozen=True)
class Rl6RowShape:
    """The two lengths the packer needs; the dense batch owns everything else."""

    scene_len: int
    action_len: int

    def __post_init__(self) -> None:
        if type(self.scene_len) is not int or self.scene_len <= 0:
            raise ValueError("rl6_invalid_scene_length")
        if type(self.action_len) is not int or self.action_len <= 0:
            raise ValueError("rl6_invalid_action_length")


def row_shape(row: Any) -> Rl6RowShape:
    """Accept `Rl6RowShape`, a mapping, or an object with `scene_len`/`action_len`."""
    if isinstance(row, Rl6RowShape):
        return row
    if isinstance(row, Mapping):
        return Rl6RowShape(int(row["scene_len"]), int(row["action_len"]))
    if hasattr(row, "scene_len") and hasattr(row, "action_len"):
        return Rl6RowShape(int(row.scene_len), int(row.action_len))
    raise TypeError("rl6_row_has_no_scene_len_and_action_len")


@dataclass(frozen=True)
class Rl6Microbatch:
    """One static-shape forward group: row indices and its padded bucket shape."""

    row_indices: tuple[int, ...]
    scene_bucket: int
    action_bucket: int

    @property
    def rows(self) -> int:
        return len(self.row_indices)

    @property
    def scene_tokens(self) -> int:
        """Padded scene tokens (the budget unit: scene attention dominates)."""
        return self.rows * self.scene_bucket

    @property
    def action_tokens(self) -> int:
        return self.rows * self.action_bucket

    @property
    def padded_tokens(self) -> int:
        return self.scene_tokens + self.action_tokens


def pack_token_budget_microbatches(
        rows: Sequence[Any], token_budget: int = 32768, max_rows: int = 256,
        buckets: BucketSpec | None = None) -> list[Rl6Microbatch]:
    """Group rows by bucket, then greedily cap by scene-token budget and row count.

    Rows of different buckets never share a microbatch (a graph needs one static
    shape). A row whose padded scene length exceeds `token_budget` still gets its
    own microbatch with its exact length: the budget is a packing target, not a
    truncation rule. The action bucket travels with the group and does not count
    against the scene-token budget.
    """
    if type(token_budget) is not int or token_budget <= 0:
        raise ValueError("rl6_invalid_token_budget")
    if type(max_rows) is not int or max_rows <= 0:
        raise ValueError("rl6_invalid_max_rows")
    spec = buckets or BucketSpec.common()
    if not isinstance(spec, BucketSpec):
        raise TypeError("rl6_invalid_bucket_spec")
    groups: dict[tuple[int, int], list[int]] = {}
    for index, row in enumerate(rows):
        shape = row_shape(row)
        scene, action = spec.bucket_for(shape.scene_len, shape.action_len)
        groups.setdefault((scene, action), []).append(index)
    microbatches: list[Rl6Microbatch] = []
    for (scene, action), indices in sorted(groups.items()):
        current: list[int] = []
        for index in indices:
            if current and (len(current) >= max_rows
                            or len(current) * scene + scene > token_budget):
                microbatches.append(Rl6Microbatch(tuple(current), scene, action))
                current = []
            current.append(index)
        if current:
            microbatches.append(Rl6Microbatch(tuple(current), scene, action))
    covered = [index for batch in microbatches for index in batch.row_indices]
    if sorted(covered) != list(range(len(rows))):
        raise RuntimeError("rl6_packer_row_coverage")
    for batch in microbatches:
        if batch.rows > max_rows or (batch.scene_tokens > token_budget and batch.rows > 1):
            raise RuntimeError("rl6_packer_budget_violation")
    return microbatches


class CudaGraphBucketRunner:
    """Static-shape CUDA graphs for common buckets, eager everywhere else.

    Capture is only attempted on CUDA, in eval mode, without gradients and
    without the data-dependent text fallback. The static batch buffers are
    written in place before every replay; outputs are cloned by default so a
    caller cannot observe them mutate under a later replay.
    """

    DEFAULT_BATCH_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)

    def __init__(self, model: Rl6MFast, buckets: BucketSpec | None = None, *,
                 device: torch.device | str | None = None, enabled: bool = True,
                 max_graphs: int = 64, use_bf16: bool = True,
                 batch_buckets: tuple[int, ...] | None = DEFAULT_BATCH_BUCKETS,
                 compile_inference: bool = False,
                 compile_mode: str = "default",
                 share_graph_pool: bool = True,
                 per_shape_batch_buckets: Mapping[
                     tuple[int, int], Sequence[int]] | None = None,
                 compact_plan: CompactGraphPlan | None = None,
                 compiler: Callable[..., Any] | None = None,
                 shape_counters: bool = False,
                 reuse_graph_shapes: bool = False,
                 max_reuse_ratio: float = 2.0,
                 shape_tally_max_keys: int = 4096,
                 vectorized_copies: bool = False) -> None:
        if not isinstance(model, Rl6MFast):
            raise TypeError("rl6_graph_runner_requires_mfast_model")
        if type(max_graphs) is not int or max_graphs <= 0:
            raise ValueError("rl6_invalid_max_graphs")
        if type(use_bf16) is not bool:
            raise ValueError("rl6_use_bf16_must_be_boolean")
        if type(compile_inference) is not bool:
            raise ValueError("rl6_compile_inference_must_be_boolean")
        # ``reduce-overhead`` is rejected for every runner, even one that does
        # not compile today: the flag may be toggled by a later fallback retry.
        self.compile_mode = validate_inference_compile_mode(compile_mode)
        if type(share_graph_pool) is not bool:
            raise ValueError("rl6_share_graph_pool_must_be_boolean")
        if type(reuse_graph_shapes) is not bool:
            raise ValueError("rl6_reuse_graph_shapes_must_be_boolean")
        if (type(max_reuse_ratio) not in (int, float)
                or isinstance(max_reuse_ratio, bool)
                or not math.isfinite(float(max_reuse_ratio))
                or max_reuse_ratio <= 0):
            raise ValueError("rl6_max_reuse_ratio_must_be_finite_positive")
        if type(shape_tally_max_keys) is not int or shape_tally_max_keys <= 0:
            raise ValueError("rl6_shape_tally_max_keys_must_be_positive")
        if type(shape_counters) is not bool:
            raise ValueError("rl6_shape_counters_must_be_boolean")
        if type(vectorized_copies) is not bool:
            raise ValueError("rl6_vectorized_copies_must_be_boolean")
        # ``model`` is the single raw Rl6MFast: state_dict()/named_parameters()
        # and every in-place weight copy target it.  ``_forward_model`` may be
        # the torch.compile wrapper; graph replay and eager fallback both call
        # it, and the captured graph holds the raw parameter storage directly.
        self.model = model
        self._raw_model = model
        self.buckets = buckets or BucketSpec.common()
        if not isinstance(self.buckets, BucketSpec):
            raise TypeError("rl6_invalid_bucket_spec")
        if device is None:
            device = next(model.parameters()).device
        self.device = torch.device(device)
        self.enabled = bool(enabled)
        self.max_graphs = max_graphs
        self.use_bf16 = use_bf16
        self.batch_buckets = (tuple(sorted(set(batch_buckets)))
                              if batch_buckets else None)
        # Per-``(scene, action)`` padded row tiers.  A finer tier list on a hot
        # shape must never change the padded batch size of a rarer shape: that
        # turns a graph hit into an eager fallback.  ``None`` keeps the single
        # global list, exactly as before.
        self.per_shape_batch_buckets = self._normalize_per_shape_buckets(
            per_shape_batch_buckets)
        # Shared CUDA graph pool.  Every replay in one runner is serialized by
        # the owning runtime's model lock, so one pool is safe and keeps the
        # extra R18+ row tiers from each allocating a private pool.
        self.share_graph_pool = share_graph_pool
        self.graph_pool_error: str | None = None
        self._graph_pool: Any | None = None
        if self.share_graph_pool:
            self._graph_pool = self._create_graph_pool()
        self.compile_requested = bool(compile_inference)
        # Optional bounded graph set.  ``None`` keeps the legacy lazy capture
        # policy; a plan caps the graph count and makes every other key eager.
        if compact_plan is not None and not isinstance(compact_plan, CompactGraphPlan):
            raise TypeError("rl6_compact_plan_must_be_a_CompactGraphPlan")
        if reuse_graph_shapes and compact_plan is None:
            raise ValueError("rl6_reuse_graph_shapes_requires_compact_plan")
        self.compact_plan = compact_plan
        # Observation is explicit: a pilot serving run must pass
        # shape_counters=True.  The default keeps existing serving behavior,
        # stats schema and per-batch overhead unchanged.
        self.shape_tally = (GraphShapeTally(max_keys=shape_tally_max_keys)
                            if shape_counters else None)
        self.reuse_graph_shapes = reuse_graph_shapes
        self.max_reuse_ratio = float(max_reuse_ratio)
        # Opt-in: batch same-dtype field copies/fills into one C++ call.  The
        # destination views are cached per (graph key, live shape); tensor
        # bytes, shapes and replay pointers are unchanged.
        self.vectorized_copies = vectorized_copies
        self.copy_calls = 0
        self.clear_calls = 0
        self._copy_plans: dict[tuple[Any, ...], tuple[Rl6GpuBatch, dict[Any, list[Any]]]] = {}
        # Distinct-shape cache for the reuse search.  The key set is small in
        # serving; the cap only protects against an adversarial shape stream.
        self._reuse_cache: dict[tuple[int, int, int], tuple[int, int, int] | None] = {}
        # Counts deterministic (scene, action, rows) reuse hits, i.e. replays
        # whose graph was larger than the live batch.  Pure reporting.
        self.reuse_replays = 0
        # Explicit ``capture`` calls for keys outside a compact plan are refused
        # and counted, so a stray probe/warmup path cannot silently grow VRAM.
        self.capture_refusals = 0
        if compact_plan is not None:
            self._validate_compact_plan(compact_plan)
        self.compiled = False
        self.compile_error: str | None = None
        # The first reason compilation was abandoned for the life of this
        # runner.  The service copies it into its report so a fallback is never
        # silent.
        self.compile_fallback_reason: str | None = None
        self._forward_model: Callable[..., Rl6ForwardOutput] = model
        if compile_inference:
            callable_, self.compile_error = compile_inference_callable(
                model, enabled=True, device=self.device,
                mode=self.compile_mode, compiler=compiler)
            if callable_ is not None:
                self._forward_model = callable_
                self.compiled = True
        self.graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._static_batches: dict[tuple[int, int, int], Rl6GpuBatch] = {}
        self._static_outputs: dict[tuple[int, int, int], Rl6ForwardOutput] = {}
        # Identity index for the hot copy path: id(static) -> (static, key).
        # The tuple keeps the target alive, so a recycled id cannot alias.
        self._static_keys: dict[int, tuple[Rl6GpuBatch, tuple[int, int, int]]] = {}
        self.captures = 0
        self.replays = 0
        self.eager_fallbacks = 0
        self.capture_failures = 0
        # Exactly one reason is counted for every eager fallback in ``run`` so
        # an 18%-style tiny-batch fallback rate can never be silent again.
        self.eager_fallback_reasons: dict[str, int] = {
            "value_config": 0,
            "disabled_or_cpu": 0,
            "grad_or_training": 0,
            "text_ids": 0,
            "ungraphable_shape": 0,
            "capture_failed": 0,
        }
        if compact_plan is not None:
            # Compact-only reasons.  Keeping them out of the default mapping
            # preserves the historical six-key report schema for every caller
            # that does not opt in.
            self.eager_fallback_reasons["not_in_graph_plan"] = 0
            self.eager_fallback_reasons["graph_not_captured"] = 0

    @staticmethod
    def _normalize_per_shape_buckets(
            buckets: Mapping[tuple[int, int], Sequence[int]] | None
    ) -> dict[tuple[int, int], tuple[int, ...]] | None:
        """Validate and freeze per-shape row tiers; ``None``/empty stays global."""
        if buckets is None:
            return None
        if not isinstance(buckets, Mapping):
            raise TypeError("rl6_per_shape_batch_buckets_must_be_a_mapping")
        normalized: dict[tuple[int, int], tuple[int, ...]] = {}
        for shape, tiers in buckets.items():
            if (not isinstance(shape, tuple) or len(shape) != 2
                    or any(type(value) is not int or value <= 0 for value in shape)):
                raise ValueError(
                    "rl6_per_shape_batch_buckets_keys_must_be_positive_pairs")
            if isinstance(tiers, (str, bytes)):
                raise ValueError("rl6_per_shape_batch_buckets_values_must_be_sequences")
            values = tuple(tiers)
            if not values or any(type(value) is not int or value <= 0
                                 for value in values):
                raise ValueError(
                    "rl6_per_shape_batch_buckets_values_must_be_positive")
            if tuple(sorted(set(values))) != values:
                raise ValueError(
                    "rl6_per_shape_batch_buckets_must_be_sorted_and_unique")
            normalized[shape] = values
        return normalized or None

    def _create_graph_pool(self) -> Any | None:
        """One shared CUDA graph pool token, or ``None`` off CUDA/older torch.

        ``graph_pool_handle()`` is a CUDA-only API: calling it on a CPU-only
        build raises even when the runner's logical device says ``cuda`` (the
        CPU tests use exactly that combination), so availability is checked
        first.  A failure is recorded and the runner falls back to per-graph
        private pools instead of failing construction; the fallback is visible
        in ``graph_policy_report``/the warmup report, never silent.
        """
        if self.device.type != "cuda":
            return None
        graphs = getattr(torch.cuda, "graphs", None)
        handle = getattr(graphs, "graph_pool_handle", None)
        if handle is None or not torch.cuda.is_available():
            return None
        try:
            return handle()
        except Exception as error:  # noqa: BLE001 - visible fallback, not silence
            self.graph_pool_error = f"{type(error).__name__}:{str(error)[:200]}"
            return None

    def _ensure_graph_pool(self) -> Any | None:
        """The pool for the *next* capture; recreated after a compile fallback."""
        if not self.share_graph_pool or self._graph_pool is not None:
            return self._graph_pool
        self._graph_pool = self._create_graph_pool()
        return self._graph_pool

    def row_tiers_for(self, shape: tuple[int, int]) -> tuple[int, ...]:
        """The padded row tiers that apply to one ``(scene, action)`` shape."""
        if self.per_shape_batch_buckets is not None:
            override = self.per_shape_batch_buckets.get(shape)
            if override is not None:
                return override
        return tuple(self.batch_buckets or ())

    def _validate_compact_plan(self, plan: CompactGraphPlan) -> None:
        """Reject a plan the runner could never capture or hit.

        Every planned scene/action pair must be one of the configured buckets,
        every row tier must be reachable under the padding rule for *that
        shape* (a configured batch bucket or an exact-length overflow above the
        last bucket), and the graph budget must cover the whole plan.  Failing
        at construction is cheaper than silently serving every batch eagerly
        after a typo.
        """
        if plan.graph_count > self.max_graphs:
            raise ValueError("rl6_compact_plan_exceeds_max_graphs")
        for scene, action in plan.scene_action:
            if not self.buckets.graphable(scene, action):
                raise ValueError("rl6_compact_plan_shape_not_graphable")
        for scene, action, rows in plan.keys:
            tiers = self.row_tiers_for((scene, action))
            if not tiers or rows in tiers or rows > tiers[-1]:
                continue
            raise ValueError("rl6_compact_plan_row_not_reachable")

    @property
    def compile_active(self) -> bool:
        """True while the forward still runs through the compiled callable."""
        return bool(self.compiled)

    def _disable_compile(self, error: BaseException) -> None:
        """Permanently serve the raw model and drop every compiled graph.

        A graph captured through the compiled callable embeds Inductor kernels;
        keeping it after the fallback would silently keep the numerics the
        fallback is trying to leave.  Callers hold the runtime's model lock, so
        clearing the capture cache here cannot race a replay.
        """
        if self.compile_fallback_reason is None:
            self.compile_fallback_reason = f"{type(error).__name__}:{str(error)[:320]}"
        self.compiled = False
        self.compile_error = self.compile_fallback_reason
        self._forward_model = self._raw_model
        self.graphs.clear()
        # The shared pool token belonged to the graphs just dropped.  It is
        # re-created lazily by ``_ensure_graph_pool`` only on an explicit
        # re-capture, so a fallback never keeps a stale pool alive.
        self._graph_pool = None
        self._static_batches.clear()
        self._static_keys.clear()
        # Cached destination views keep their static batch alive; drop them so
        # a fallback or reset actually frees the old graph memory.
        self._copy_plans.clear()
        self._static_outputs.clear()

    def fallback_to_eager_graphs(self, reason: str | None = None) -> str:
        """Disable compilation and drop every captured graph.

        Used when a compiled graph cannot reproduce the compiled forward or a
        startup capture fails.  Returns the recorded reason.  Must be called
        with the owning runtime's model lock held.  A legacy runner recaptures
        lazily on the next graphable batch; a compact runner deliberately does
        not, because that call site is normally a hot weight update.  Restore a
        compact runner's graphs with an explicit :meth:`capture` from startup or
        another maintenance point.
        """
        if reason is None:
            reason = "compile_fallback_requested"
        if self.compile_fallback_reason is None:
            self.compile_fallback_reason = str(reason)[:320]
        self._disable_compile(RuntimeError(reason))
        return self.compile_fallback_reason

    def _forward(self, batch: Rl6GpuBatch, *, value_config: Tensor | None = None,
                 validate: bool = False) -> Rl6ForwardOutput:
        """Forward through the compiled callable or the raw model.

        A lazy backend failure disables compilation for the rest of the
        process; the raw model serves the same weights, so no request fails.
        """
        if value_config is not None:
            if not self.compiled:
                return self._raw_model(batch, value_config=value_config,
                                       validate=validate)
            try:
                return self._forward_model(batch, value_config=value_config,
                                           validate=validate)
            except Exception as error:  # noqa: BLE001 - compile fallback
                self._disable_compile(error)
                return self._raw_model(batch, value_config=value_config,
                                       validate=validate)
        if not self.compiled:
            return self._raw_model(batch, validate=validate)
        try:
            return self._forward_model(batch, validate=validate)
        except Exception as error:  # noqa: BLE001 - compile fallback is the contract
            self._disable_compile(error)
            return self._raw_model(batch, validate=validate)

    def _batch_fallback_reason(self, batch: Rl6GpuBatch, *,
                               value_config: bool = False) -> str | None:
        """The stateless reason this batch cannot use a graph, or None.

        This is the historical predicate.  It deliberately excludes the compact
        plan so :meth:`capture` can distinguish "shape is not graphable at all"
        from "shape is graphable but outside the explicit plan".
        """
        if value_config:
            return "value_config"
        if not self.enabled or self.device.type != "cuda":
            return "disabled_or_cpu"
        if batch.entity_kind.device.type != "cuda":
            return "disabled_or_cpu"
        if self.model.training or torch.is_grad_enabled():
            return "grad_or_training"
        if batch.text_ids is not None:
            return "text_ids"
        if not self.buckets.graphable(batch.scene_len, batch.action_len):
            return "ungraphable_shape"
        return None

    def _shape_key(self, batch: Rl6GpuBatch) -> tuple[int, int, int]:
        """The canonical static key this batch maps to after row padding."""
        return (batch.scene_len, batch.action_len,
                self._padded_batch_size(
                    batch.batch_size, (batch.scene_len, batch.action_len)))

    def _reuse_key(self, batch: Rl6GpuBatch, canonical: tuple[int, int, int]
                   ) -> tuple[int, int, int] | None:
        """A planned key that can serve this batch by masked padding, or None.

        Only a *larger* scene/action/row shape can cover the live batch.  The
        candidate must stay within ``max_reuse_ratio`` of the live padded-token
        volume so a tiny batch is never padded into a hugely more expensive
        graph; the smallest such key wins deterministically.  This ratio is a
        linear token bound, not a latency model: scene attention is quadratic,
        so a GPU experiment must compare forward time rather than trust it.
        This is a pure host lookup and never captures a graph.
        """
        if not self.reuse_graph_shapes or self.compact_plan is None:
            return None
        if canonical in self.compact_plan:
            return None
        cache_key = (batch.scene_len, batch.action_len, batch.batch_size)
        if cache_key in self._reuse_cache:
            return self._reuse_cache[cache_key]
        actual_tokens = batch.batch_size * (batch.scene_len + batch.action_len)
        best_rank: tuple[int, int, tuple[int, int, int]] | None = None
        best_key: tuple[int, int, int] | None = None
        for candidate in self.compact_plan.keys:
            if (candidate[0] < batch.scene_len
                    or candidate[1] < batch.action_len
                    or candidate[2] < batch.batch_size):
                continue
            padded_tokens = candidate[2] * (candidate[0] + candidate[1])
            if padded_tokens > actual_tokens * self.max_reuse_ratio:
                continue
            rank = (padded_tokens,
                    candidate[0] * candidate[1] * candidate[2], candidate)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_key = candidate
        if len(self._reuse_cache) >= 4096:
            self._reuse_cache.clear()
        self._reuse_cache[cache_key] = best_key
        return best_key

    def _planned_key(self, batch: Rl6GpuBatch) -> tuple[int, int, int] | None:
        """The planned key to try, exact/canonical first, then masked reuse."""
        canonical = self._shape_key(batch)
        if self.compact_plan is None:
            return canonical
        if canonical in self.compact_plan:
            return canonical
        return self._reuse_key(batch, canonical)

    def _note_shape(self, batch: Rl6GpuBatch, outcome: str,
                    target_key: tuple[int, int, int] | None) -> None:
        """Record one routing outcome without touching CUDA or tensors."""
        if self.shape_tally is not None:
            self.shape_tally.observe(
                (batch.scene_len, batch.action_len, batch.batch_size),
                outcome, target_key)

    def _eager_fallback_reason(self, batch: Rl6GpuBatch, *,
                               value_config: bool = False) -> str | None:
        """The canonical-shape reason this batch cannot use a graph, or None.

        ``value_config`` is a per-call argument (the same batch is graphable
        without it) and is checked first.  In compact mode a canonical key
        outside the explicit plan is an attributable eager fallback rather than
        an invitation to capture a new graph.  :meth:`run`/``graph_key`` use
        :meth:`_planned_key` on top of this so masked shape reuse can still
        serve a size the canonical key does not name.
        """
        reason = self._batch_fallback_reason(batch, value_config=value_config)
        if reason is not None:
            return reason
        if (self.compact_plan is not None
                and self._shape_key(batch) not in self.compact_plan):
            return "not_in_graph_plan"
        return None

    def _note_eager_fallback(self, reason: str) -> None:
        # One call keeps the legacy total and the reason breakdown in lockstep.
        self.eager_fallbacks += 1
        self.eager_fallback_reasons[reason] += 1

    def _padded_batch_size(self, rows: int,
                           shape: tuple[int, int] | None = None) -> int:
        buckets = (self.row_tiers_for(shape) if shape is not None
                   else tuple(self.batch_buckets or ()))
        if not buckets:
            return rows
        if rows < buckets[0]:
            # A compiled runner pads a 1..15-row straggler up to the already
            # warmed first bucket and replays its graph.  Without compile_active
            # the exact row count is retained: BF16 kernels below the smallest
            # bucket can choose a different accumulation path after padding,
            # which would break score parity with the eager probe.
            return buckets[0] if self.compile_active else rows
        for bucket in buckets:
            if rows <= bucket:
                return bucket
        return rows

    def graph_key(self, batch: Rl6GpuBatch) -> tuple[int, int, int] | None:
        """The key this batch can replay now, or None for the eager path.

        Legacy runners return the key before the first capture: the next
        :meth:`run` captures it.  A compact runner returns a key only after that
        planned graph exists, because it never captures from :meth:`run`; a
        parity probe on an uncaptured key therefore compares eager with eager
        instead of forcing a hidden capture.  With ``reuse_graph_shapes`` this
        can be a larger padded key; the serving warmup probe stays an exact
        planned key, so its parity comparison remains same-shape.
        """
        if self._batch_fallback_reason(batch) is not None:
            return None
        key = self._planned_key(batch)
        if key is None:
            return None
        if self.compact_plan is not None and key not in self.graphs:
            return None
        return key

    @staticmethod
    def _clone_batch(source: Rl6GpuBatch) -> Rl6GpuBatch:
        return replace(source, **{
            name: (None if value is None else value.detach().clone())
            for name, value in source.__dict__.items()})

    @staticmethod
    def _allocate_static_batch(source: Rl6GpuBatch,
                               target_key: tuple[int, int, int]) -> Rl6GpuBatch:
        """Allocate one static batch, padding rows, scene and action slots.

        Padded rows duplicate row 0 so every batch slot has a legal action and
        progress contract.  Padded scene positions are ``scene_valid=False``
        with zero/N/A features; padded actions are ``action_valid=False`` with
        source/target index -1.  Those slots are masked out by the model's
        existing attention/score masks, so valid rows are unchanged.
        """
        rows, scene, action = source.batch_size, source.scene_len, source.action_len
        # ``target_key`` is the graph key order (scene, action, padded_rows),
        # matching ``_shape_key``/``CompactGraphPlan``; unpack it exactly once.
        tscene, taction, trows = target_key
        if trows < rows or tscene < scene or taction < action:
            raise ValueError("rl6_static_batch_target_smaller_than_source")
        if (trows, tscene, taction) == (rows, scene, action):
            return CudaGraphBucketRunner._clone_batch(source)
        allocated: dict[str, Any] = {}
        for name, value in source.__dict__.items():
            if value is None:
                allocated[name] = None
                continue
            if name in _SCENE_FIELDS:
                target_shape = (trows, tscene, *value.shape[2:])
                buf = torch.zeros(target_shape, dtype=value.dtype,
                                  device=value.device)
                buf[:rows, :scene].copy_(value)
            elif name in _ACTION_FIELDS:
                target_shape = (trows, taction, *value.shape[2:])
                if name in _ACTION_INDEX_FIELDS:
                    buf = torch.full(target_shape, -1, dtype=value.dtype,
                                     device=value.device)
                else:
                    buf = torch.zeros(target_shape, dtype=value.dtype,
                                      device=value.device)
                buf[:rows, :action].copy_(value)
            elif name in _ROW_FIELDS:
                target_shape = (trows, *value.shape[1:])
                buf = torch.zeros(target_shape, dtype=value.dtype,
                                  device=value.device)
                buf[:rows].copy_(value)
            elif name in _TEXT_FIELDS:
                raise ValueError("rl6_static_batch_text_fields_not_graphable")
            else:
                raise ValueError(f"rl6_static_batch_unknown_field:{name}")
            allocated[name] = buf
        if trows > rows:
            for buf in allocated.values():
                if buf is None:
                    continue
                buf[rows:].copy_(
                    buf[0:1].expand(trows - rows, *buf.shape[1:]))
        return replace(source, **allocated)

    def _clear_padded_slots(self, target: Rl6GpuBatch, scene: int,
                            action: int) -> None:
        """Reset slots outside the live shape so a prior larger batch cannot leak.

        The static buffer is reused across batches.  A previous batch with a
        larger scene/action would otherwise leave ``scene_valid``/``action_valid``
        true in the padding region and change attention for this batch.

        ``vectorized_copies`` batches the same-dtype zero views into one
        ``_foreach_zero_`` call; the two action index fields keep their exact
        ``-1`` fill.  The default path is the historical per-field assignment.
        """
        if scene >= target.scene_len and action >= target.action_len:
            return
        if self.vectorized_copies and _FOREACH_ZERO is not None:
            zero_views: dict[torch.dtype, list[Tensor]] = {}
            index_views: list[Tensor] = []
            if scene < target.scene_len:
                for name in _SCENE_FIELDS:
                    value = getattr(target, name)
                    if value is not None:
                        zero_views.setdefault(value.dtype, []).append(value[:, scene:])
            if action < target.action_len:
                for name in _ACTION_FIELDS:
                    value = getattr(target, name)
                    if value is None:
                        continue
                    if name in _ACTION_INDEX_FIELDS:
                        index_views.append(value[:, action:])
                    else:
                        zero_views.setdefault(value.dtype, []).append(value[:, action:])
            for group in zero_views.values():
                _FOREACH_ZERO(group)
                self.clear_calls += 1
            for value in index_views:
                value.fill_(-1)
                self.clear_calls += 1
            return
        if scene < target.scene_len:
            for name in _SCENE_FIELDS:
                value = getattr(target, name)
                if value is None:
                    continue
                value[:, scene:] = (False if value.dtype is torch.bool else 0)
                self.clear_calls += 1
        if action < target.action_len:
            for name in _ACTION_FIELDS:
                value = getattr(target, name)
                if value is None:
                    continue
                if name in _ACTION_INDEX_FIELDS:
                    value[:, action:] = -1
                else:
                    value[:, action:] = (
                        False if value.dtype is torch.bool else 0)
                self.clear_calls += 1

    def _graph_copy_plan(self, source: Rl6GpuBatch, target: Rl6GpuBatch,
                         target_key: tuple[int, int, int]
                         ) -> dict[Any, list[tuple[Tensor, str]]] | None:
        """Cached same-dtype destination views for one live static shape.

        Returns ``None`` when this target is not the registered static batch for
        ``target_key`` (a direct/test call), so the caller keeps the original
        per-field loop.  Cached views make a replay copy only the used prefix;
        padding rows and slots are deliberately left untouched exactly like the
        loop path.
        """
        plan_key = (target_key, source.batch_size, source.scene_len,
                    source.action_len)
        cached = self._copy_plans.get(plan_key)
        if cached is not None and cached[0] is target:
            return cached[1]
        groups: dict[Any, list[tuple[Tensor, str]]] = {}
        for name, value in source.__dict__.items():
            destination = getattr(target, name)
            if value is None or destination is None:
                if value is not destination:
                    raise ValueError(f"rl6_static_batch_field_mismatch:{name}")
                continue
            if (destination.ndim != value.ndim
                    or any(d < s for d, s in zip(
                        destination.shape, value.shape, strict=True))):
                raise ValueError(f"rl6_static_batch_shape_mismatch:{name}")
            view = destination[tuple(slice(0, size) for size in value.shape)]
            groups.setdefault(value.dtype, []).append((view, name))
        if len(self._copy_plans) >= 1024:
            self._copy_plans.clear()
        self._copy_plans[plan_key] = (target, groups)
        return groups

    def _copy_batch(self, source: Rl6GpuBatch, target: Rl6GpuBatch) -> None:
        scene, action = source.scene_len, source.action_len
        self._clear_padded_slots(target, scene, action)
        registered = self._static_keys.get(id(target))
        target_key = (registered[1]
                      if registered is not None and registered[0] is target
                      else None)
        if (self.vectorized_copies and _FOREACH_COPY is not None
                and target_key is not None):
            plan = self._graph_copy_plan(source, target, target_key)
            if plan is not None:
                for pairs in plan.values():
                    sources: list[Tensor] = []
                    for _view, name in pairs:
                        value = getattr(source, name)
                        if value is None:
                            raise ValueError(
                                f"rl6_static_batch_field_mismatch:{name}")
                        sources.append(value)
                    _FOREACH_COPY([view for view, _name in pairs], sources)
                    self.copy_calls += 1
                return
        for name, value in source.__dict__.items():
            destination = getattr(target, name)
            if value is None or destination is None:
                if value is not destination:
                    raise ValueError(f"rl6_static_batch_field_mismatch:{name}")
                continue
            if (destination.ndim != value.ndim
                    or any(d < s for d, s in zip(
                        destination.shape, value.shape, strict=True))):
                raise ValueError(f"rl6_static_batch_shape_mismatch:{name}")
            destination[tuple(slice(0, size) for size in value.shape)].copy_(value)
            self.copy_calls += 1

    def capture(self, batch: Rl6GpuBatch) -> tuple[int, int, int]:
        """Capture one static shape; raises when the batch is not graphable.

        This is the only method that allocates a graph.  A compact runner
        refuses keys outside its explicit plan and counts the refusal, so a
        startup warmup or parity probe that happens to see a rare shape cannot
        silently add VRAM.  Call it from startup/maintenance code only.
        """
        if self._batch_fallback_reason(batch) is not None:
            raise ValueError("rl6_batch_not_graphable")
        key = self._shape_key(batch)
        if self.compact_plan is not None and key not in self.compact_plan:
            self.capture_refusals += 1
            raise ValueError("rl6_batch_not_in_compact_plan")
        if key in self.graphs:
            return key
        if len(self.graphs) >= self.max_graphs:
            raise RuntimeError("rl6_graph_budget_exhausted")
        static = self._allocate_static_batch(batch, key)
        graph = torch.cuda.CUDAGraph()
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        # Warmup, capture and live replay all share the same BF16 scope, so the
        # captured graph is the exact precision path the service runs.  The
        # compiled callable is traced here, outside the capture scope; a lazy
        # backend failure falls back to the raw model before capture starts.
        with precision_scope(self.device, self.use_bf16):
            with torch.no_grad(), torch.cuda.stream(warmup_stream):
                self._forward(static, validate=False)
            torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
            # One pool per runner (not per graph): every replay is serialized
            # under the owning runtime's model lock.  The static inputs/outputs
            # are allocated *outside* this pool; only in-capture intermediates
            # share it, so a replay of key B may reuse key A's intermediate
            # blocks.  Callers that read a graph output must therefore copy or
            # clone it before the next replay (``SceneSplit`` does exactly that,
            # and ``run(clone=True)`` is the default).
            pool = self._ensure_graph_pool()
            try:
                graph_scope = (torch.cuda.graph(graph, pool=pool)
                               if pool is not None else torch.cuda.graph(graph))
                with torch.no_grad(), graph_scope:
                    output = self._forward_model(static, validate=False)
            except Exception as error:  # noqa: BLE001 - compile fallback is the contract
                if not self.compiled:
                    raise
                self._disable_compile(error)
                raise
        self.graphs[key] = graph
        self._static_batches[key] = static
        self._static_keys[id(static)] = (static, key)
        self._static_outputs[key] = output
        self.captures += 1
        return key

    def _run_eager(self, batch: Rl6GpuBatch, *, value_config: Tensor | None = None,
                   validate: bool = False, raw: bool) -> Rl6ForwardOutput:
        """The one eager path: raw model for attributed fallbacks when possible."""
        with precision_scope(self.device, self.use_bf16):
            # Compact mode keeps the raw model on CUDA even when graph capture
            # is disabled: an unplanned shape must not reach the compiled
            # callable and start a fresh Inductor compile from the hot path.
            raw_on_cuda = (raw and self.device.type == "cuda"
                           and (self.enabled or self.compact_plan is not None))
            if raw_on_cuda:
                if value_config is not None:
                    return cast(Rl6ForwardOutput, self._raw_model(
                        batch, value_config=value_config, validate=validate))
                return cast(Rl6ForwardOutput, self._raw_model(
                    batch, validate=validate))
            if value_config is not None:
                return self._forward(batch, value_config=value_config,
                                     validate=validate)
            return self._forward(batch, validate=validate)

    def run(self, batch: Rl6GpuBatch, *, value_config: Tensor | None = None,
            validate: bool = False, clone: bool = True) -> Rl6ForwardOutput:
        """Replay a captured graph, or run the model eagerly when not graphable.

        A compact runner never captures here.  Every planned graph must already
        exist from an explicit warmup; a missing one is served eagerly and
        counted as ``graph_not_captured``.  Static inputs/outputs stay per-key,
        but a shared graph pool means a replay of key B can reuse key A's
        *in-capture* intermediates and output storage.  ``clone=True`` (the
        default) copies the sliced output immediately; the live hot path passes
        ``clone=False`` and copies the packed tensors to pinned host memory
        under the same model lock before the next replay.
        """
        if value_config is not None:
            value_reason = self._eager_fallback_reason(batch, value_config=True)
            assert value_reason is not None
            self._note_shape(batch, "other", None)
            self._note_eager_fallback(value_reason)
            return self._run_eager(batch, value_config=value_config,
                                   validate=validate, raw=True)
        reason = (self._eager_fallback_reason(batch)
                  if self.compact_plan is None
                  else self._batch_fallback_reason(batch))
        if reason is not None:
            # Only a graphable-but-unbucketed shape is a useful plan miss;
            # text/grad/CPU/value batches are not candidates for a CUDA graph.
            self._note_shape(
                batch, "miss" if reason == "ungraphable_shape" else "other",
                None)
            self._note_eager_fallback(reason)
            # A non-graphable batch stays on the raw/eager path so it never
            # triggers an unbounded Inductor compile storm.
            return self._run_eager(batch, validate=validate, raw=True)
        canonical = self._shape_key(batch)
        key = self._planned_key(batch)
        if key is None:
            self._note_shape(batch, "miss", canonical)
            self._note_eager_fallback("not_in_graph_plan")
            return self._run_eager(batch, validate=validate, raw=True)
        if key not in self.graphs:
            if self.compact_plan is not None:
                # The plan was not fully captured (startup failure, or a compile
                # fallback dropped the graphs).  Capture is deliberately not
                # retried from the hot path/parity probe: serve eager and let an
                # explicit startup/maintenance precapture restore the graphs.
                self._note_shape(batch, "miss", key)
                self._note_eager_fallback("graph_not_captured")
                return self._run_eager(batch, validate=validate, raw=True)
            try:
                self.capture(batch)
            except (RuntimeError, ValueError):
                self.capture_failures += 1
                self._note_shape(batch, "miss", key)
                self._note_eager_fallback("capture_failed")
                return self._run_eager(batch, validate=validate, raw=False)
        rows = batch.batch_size
        action_len = batch.action_len
        self._copy_batch(batch, self._static_batches[key])
        self.graphs[key].replay()
        self.replays += 1
        if key != canonical:
            self.reuse_replays += 1
        self._note_shape(batch, "hit", key)
        output = self._static_outputs[key]
        if rows == key[2] and action_len == key[1] and not clone:
            return output
        if clone:
            return Rl6ForwardOutput(
                scores=output.scores[:rows, :action_len].clone(),
                outcome_logits=output.outcome_logits[:rows].clone(),
                hp=output.hp[:rows].clone(),
                pooled=output.pooled[:rows].clone())
        return Rl6ForwardOutput(
            scores=output.scores[:rows, :action_len],
            outcome_logits=output.outcome_logits[:rows],
            hp=output.hp[:rows],
            pooled=output.pooled[:rows])

    def graph_policy_report(self) -> dict[str, Any]:
        """Host-side graph policy state for a startup/readout report.

        Purely descriptive: it does not capture, replay or mutate any graph.
        ``captured_keys`` exposes what actually exists, which is the honest
        input for a VRAM discussion; ``planned_graphs`` is unchanged when a
        capture fails.  ``reuse_graph_shapes``/``reused_replays`` and
        ``shape_tally`` appear only for an explicit opt-in, so the default
        compact report schema stays unchanged.  A caller that invokes this
        while another thread may capture or replay must hold the runtime's
        model lock for a consistent snapshot.
        """
        plan = self.compact_plan
        report: dict[str, Any] = {
            "mode": "legacy" if plan is None else "compact",
            "planned_graphs": 0 if plan is None else plan.graph_count,
            "planned_keys": [] if plan is None else [list(key) for key in plan.keys],
            "captured_graphs": len(self.graphs),
            "captured_keys": [list(key) for key in sorted(self.graphs)],
            "max_graphs": self.max_graphs,
            "captures": self.captures,
            "replays": self.replays,
            "capture_refusals": self.capture_refusals,
            "capture_failures": self.capture_failures,
            "compile_mode": self.compile_mode,
            "share_graph_pool": self.share_graph_pool,
            "graph_pool_active": self._graph_pool is not None,
            "per_shape_batch_buckets": (
                {f"{scene},{action}": list(tiers)
                 for (scene, action), tiers
                 in sorted(self.per_shape_batch_buckets.items())}
                if self.per_shape_batch_buckets else {}),
        }
        if self.graph_pool_error is not None:
            report["graph_pool_error"] = self.graph_pool_error
        if self.reuse_graph_shapes:
            report["reuse_graph_shapes"] = True
            report["max_reuse_ratio"] = self.max_reuse_ratio
            report["reused_replays"] = self.reuse_replays
        if self.shape_tally is not None:
            report["shape_tally"] = self.shape_tally.report()
            report["requested_counts"] = self.shape_tally.traffic_rows(
                by="requested")
            report["target_counts"] = self.shape_tally.traffic_rows()
            report["target_miss_counts"] = self.shape_tally.traffic_rows(
                outcomes=("miss",))
        if self.vectorized_copies:
            report["vectorized_copies"] = True
        report["copy_calls"] = self.copy_calls
        report["clear_calls"] = self.clear_calls
        return report

    def run_many(self, batches: Sequence[Rl6GpuBatch], *,
                 value_config: Tensor | None = None, validate: bool = False,
                 clone: bool = True) -> list[Rl6ForwardOutput]:
        """Replay a multi-batch stream through the same runner.

        The steady-throughput Gate 1 loop submits every ``256/512/1024``-row
        bucket here: a legacy runner captures on the first occurrence of a shape
        and replays later ones; a compact runner replays only its pre-captured
        plan and serves every other key eagerly.
        """
        return [self.run(batch, value_config=value_config, validate=validate,
                         clone=clone)
                for batch in batches]


def check_zero_lag_logp_parity(model_a: nn.Module, model_b: nn.Module,
                               batch: Rl6GpuBatch, *, tol: float = 1e-4) -> dict[str, Any]:
    """Same-weight gate: full valid-action logp delta and greedy agreement.

    Both models run in eval mode without gradients. Every valid (row, action)
    entry participates in `max |logp_a - logp_b|`; the greedy choice must agree
    on every row that has at least one legal action. Raises when the gate fails.
    """
    if not 0 < tol < 1:
        raise ValueError("rl6_invalid_logp_tolerance")
    if batch.action_valid.ndim != 2:
        raise ValueError("rl6_parity_action_shape")
    training = (model_a.training, model_b.training)
    model_a.eval()
    model_b.eval()
    try:
        with torch.no_grad():
            first = model_a(batch, validate=False)
            second = model_b(batch, validate=False)
    finally:
        model_a.train(training[0])
        model_b.train(training[1])
    valid = batch.action_valid
    if first.scores.shape != valid.shape or second.scores.shape != valid.shape:
        raise ValueError("rl6_parity_action_shape")
    if not bool(valid.any(1).all()):
        raise ValueError("rl6_parity_row_without_legal_actions")
    logp_a = F.log_softmax(first.scores, dim=-1)
    logp_b = F.log_softmax(second.scores, dim=-1)
    if not bool(torch.isfinite(logp_a[valid]).all()) or not bool(
            torch.isfinite(logp_b[valid]).all()):
        raise ValueError("rl6_zero_lag_logp_not_finite")
    delta = (logp_a - logp_b).abs().masked_fill(~valid, 0.0)
    maximum = float(delta.max()) if bool(valid.any()) else 0.0
    greedy_a = first.scores.masked_fill(~valid, -torch.inf).argmax(-1)
    greedy_b = second.scores.masked_fill(~valid, -torch.inf).argmax(-1)
    agreement = float((greedy_a == greedy_b).float().mean())
    if maximum > tol or agreement < 1.0:
        raise ValueError(
            f"rl6_zero_lag_logp_parity:{maximum:.3e}:{agreement:.4f}")
    return {"max_abs_logp_delta": maximum, "greedy_agreement": agreement,
            "rows": int(valid.shape[0]), "valid_actions": int(valid.sum())}


@dataclass(slots=True)
class SceneSplit:
    """Partition an admitted batch into a narrow short graph and a wide long one.

    One lock, one policy version and one packed output transfer cover both
    graph keys.  Two staging strategies exist:

    ``narrow_staging=False`` (the historical path)
        the caller reorders the whole CPU batch with one full-width
        ``index_select`` and stages every 96-wide column over PCIe; ``run``
        then slices the short rows/columns on the device.
    ``narrow_staging=True`` (R18+)
        ``plan`` returns the *original* batch untouched; the caller asks
        :meth:`narrow_batches` for a ``(31, 16)`` short view and a
        ``(96, A)`` long view and stages them into two dedicated pinned
        buffers.  Only 31 entity columns and 16 action columns cross H2D for
        the ~85% short rows.

    Both paths return one packed output in short-then-long order; the stored
    inverse permutation restores the caller's row order before sampling,
    receipts or drafts.  The short output is copied into the packed buffer
    **before** the long graph replays, so a shared CUDA graph pool can never
    overwrite it (see ``CudaGraphBucketRunner(share_graph_pool=True)``).
    """

    original: Rl6GpuBatch | None
    restore: np.ndarray
    short: int
    short_index: torch.Tensor | None = None
    long_index: torch.Tensor | None = None
    narrow: bool = False
    # Per-field used widths, computed once at plan time (narrow path only).
    short_widths: dict[str, int] | None = None
    long_widths: dict[str, int] | None = None
    # R19 split_short_entities: 31 (the historical short head) or 48.  It sets
    # both the row classifier and the short graph's scene width.
    short_entities: int = 31
    # R19 native split decode: the two already-narrow CPU halves.  When present
    # the caller stages them directly (4 vectorized copies per half) and never
    # runs ``fill_selected``'s per-field ``index_select`` gather.
    short_batch: Rl6GpuBatch | None = None
    long_batch: Rl6GpuBatch | None = None
    short_scene_len: int | None = None
    long_scene_len: int | None = None
    long_action_len: int | None = None

    @staticmethod
    def plan(
        batch: Rl6GpuBatch, tiers: Sequence[int], keys: Sequence[tuple[int, int, int]],
        *,
        long_tiers: Sequence[int] | None = None,
        narrow_staging: bool = False,
        short_entities: int = 31,
    ) -> tuple[SceneSplit | None, Rl6GpuBatch]:
        """Plan a split, or return ``(None, batch)`` when it is not profitable.

        ``tiers`` are the short-shape padded row tiers and ``long_tiers`` the
        wide shape's (defaults to ``tiers``).  With ``narrow_staging=True`` the
        returned batch is the unchanged input: the split is applied while
        staging, so no full-width CPU reorder/H2D ever happens.
        """
        if type(short_entities) is not int or short_entities <= 0 \
                or short_entities >= 96:
            raise ValueError("rl6_scene_split_short_entities_out_of_range")
        if (
            batch.scene_len != 96
            or batch.action_len not in (16, 32)
            or batch.text_ids is not None
            or batch.batch_size < 48
        ):
            return None, batch
        valid = batch.scene_valid.numpy()
        small = ~valid[:, short_entities:].any(1)
        if batch.action_len > 16:
            small &= ~batch.action_valid.numpy()[:, 16:].any(1)
        for field in (batch.action_src_idx, batch.action_dst_idx):
            small &= (field.numpy()[:, :16] < short_entities).all(1)
        count = int(small.sum())
        if not 0 < count < len(small):
            return None, batch

        def bucket(n: int, choices: Sequence[int]) -> int:
            return next((tier for tier in choices if tier >= n), n)

        wide_tiers = tiers if long_tiers is None else long_tiers
        left = bucket(count, tiers)
        right = bucket(len(small) - count, wide_tiers)
        if (
            (short_entities, 16, left) not in keys
            or (96, batch.action_len, right) not in keys
            or (short_entities + 1) * left + 97 * right
            > 0.8 * 97 * bucket(len(small), wide_tiers)
        ):
            return None, batch
        order = np.concatenate((np.flatnonzero(small), np.flatnonzero(~small)))
        restore = np.argsort(order)
        if narrow_staging:
            # No full-width ``index_select`` and no reordered copy: the split
            # is materialised while staging, straight into the pinned slot.
            return SceneSplit(
                batch, restore, count,
                short_index=torch.from_numpy(np.flatnonzero(small)),
                long_index=torch.from_numpy(np.flatnonzero(~small)),
                narrow=True,
                short_widths=SceneSplit.widths_for(
                    batch, scene_width=short_entities, action_width=16),
                long_widths=SceneSplit.widths_for(batch),
                short_entities=short_entities,
                short_scene_len=short_entities,
                long_scene_len=int(batch.scene_len),
                long_action_len=int(batch.action_len)), batch
        index = torch.from_numpy(order)
        sorted_batch = Rl6GpuBatch(
            **{
                name: x.index_select(0, index) if x is not None else None
                for name, x in vars(batch).items()
            }
        )
        return SceneSplit(
            batch, restore, count, short_entities=short_entities,
            short_scene_len=short_entities,
            long_scene_len=int(batch.scene_len),
            long_action_len=int(batch.action_len)), sorted_batch

    @staticmethod
    def plan_counts(
        *, rows: int, scene_len: int, action_len: int,
        entity_counts: Any, action_counts: Any,
        short_entities: int, tiers: Sequence[int],
        long_tiers: Sequence[int] | None,
        keys: Sequence[tuple[int, int, int]],
    ) -> SceneSplit | None:
        """R19 count-based planner for a native one-pass split decode.

        This is the same profitability contract as :meth:`plan` (96-wide input,
        16/32 actions, >=48 rows, both target graph keys planned, >=20% scene
        token reduction) but it runs on the pass-1 entity/action counts instead
        of a decoded full-width batch, so the caller can skip that decode
        entirely.  Short rows are exactly those with ``entity <=
        short_entities`` and ``action <= 16``; on a validated frame that is
        equivalent to :meth:`plan`'s scene/action/operand mask scan.

        Returns a split carrying the row partition and bucket widths but no
        batches; :meth:`attach_cpu_halves` publishes the decoded narrow halves.
        Unknown-definition text is not a planner input here: the native split
        decoder verifies the actual text count on pass 2 and refuses the batch
        when any text row appears, so a text frame can never reach a graph.
        """
        if type(short_entities) is not int or short_entities <= 0 \
                or short_entities >= 96:
            raise ValueError("rl6_scene_split_short_entities_out_of_range")
        if scene_len != 96 or action_len not in (16, 32) or rows < 48:
            return None
        entities = np.asarray(entity_counts, dtype=np.int64).reshape(-1)
        actions = np.asarray(action_counts, dtype=np.int64).reshape(-1)
        if entities.size != rows or actions.size != rows:
            return None
        small = (entities <= short_entities) & (actions <= 16)
        count = int(small.sum())
        if not 0 < count < rows:
            return None

        def bucket(n: int, choices: Sequence[int]) -> int:
            return next((tier for tier in choices if tier >= n), n)

        wide_tiers = tiers if long_tiers is None else long_tiers
        left = bucket(count, tiers)
        right = bucket(rows - count, wide_tiers)
        if (
            (short_entities, 16, left) not in keys
            or (scene_len, action_len, right) not in keys
            or (short_entities + 1) * left + (scene_len + 1) * right
            > 0.8 * (scene_len + 1) * bucket(rows, wide_tiers)
        ):
            return None
        short_rows = np.flatnonzero(small)
        long_rows = np.flatnonzero(~small)
        order = np.concatenate((short_rows, long_rows))
        return SceneSplit(
            None, np.argsort(order), count,
            short_index=torch.from_numpy(short_rows),
            long_index=torch.from_numpy(long_rows),
            narrow=True, short_entities=short_entities,
            short_scene_len=short_entities,
            long_scene_len=scene_len, long_action_len=action_len)

    def has_cpu_halves(self) -> bool:
        """True when a native split decode already produced both CPU halves."""
        return self.short_batch is not None and self.long_batch is not None

    def cpu_halves(self) -> tuple[Rl6GpuBatch, Rl6GpuBatch]:
        """The predecoded ``(short, long)`` CPU batches for direct staging."""
        if not self.has_cpu_halves():
            raise RuntimeError("rl6_scene_split_has_no_cpu_halves")
        return self.short_batch, self.long_batch  # type: ignore[return-value]

    def attach_cpu_halves(self, short: Rl6GpuBatch, long: Rl6GpuBatch,
                          original: Rl6GpuBatch) -> None:
        """Publish the native halves and the logical batch used for scoring.

        The logical batch may be a lightweight metadata view (see
        ``Rl6InferenceRuntime._split_score_batch``): after a native split no
        full-width dense batch exists, and finalize only reads the row count,
        full-width ``action_valid``, ``ascension`` and the global family fields.
        """
        if int(short.batch_size) != int(self.short) \
                or int(long.batch_size) != int(original.batch_size - self.short):
            raise ValueError("rl6_scene_split_halves_row_mismatch")
        self.short_batch = short
        self.long_batch = long
        self.original = original

    @staticmethod
    def widths_for(batch: Rl6GpuBatch, *, scene_width: int | None = None,
                   action_width: int | None = None) -> dict[str, int]:
        """The used per-field width of one split half.

        ``scene_width``/``action_width`` cut the entity and action columns; a
        ``None`` width keeps that column family at its live width.  The mapping
        is what lets ``_PinnedBatchStaging.fill_selected`` gather rows straight
        into the pinned buffer without a materialised intermediate batch.
        """
        widths: dict[str, int] = {}
        for name, value in vars(batch).items():
            if value is None:
                continue
            if value.ndim == 1:
                widths[name] = 1
            elif scene_width is not None and name in _SCENE_FIELDS:
                widths[name] = int(scene_width)
            elif action_width is not None and name in _ACTION_FIELDS:
                widths[name] = int(action_width)
            else:
                widths[name] = int(value.shape[1])
        return widths

    def select_specs(self) -> tuple[
            tuple[torch.Tensor, dict[str, int]],
            tuple[torch.Tensor, dict[str, int]]]:
        """``((short_index, short_widths), (long_index, long_widths))``."""
        if (not self.narrow or self.short_index is None or self.long_index is None
                or self.short_widths is None or self.long_widths is None):
            raise RuntimeError("rl6_scene_split_plan_has_no_selection_specs")
        return ((self.short_index, self.short_widths),
                (self.long_index, self.long_widths))

    @staticmethod
    def _narrow_fields(source: Rl6GpuBatch, index: torch.Tensor, *,
                       scene_width: int | None,
                       action_width: int | None) -> Rl6GpuBatch:
        """Select rows and slice the used entity/action columns only.

        Slice-before-select keeps the CPU read to the columns the short graph
        consumes.  The long view passes ``scene_width=None``/``action_width=None``
        and is a pure row selection.
        """
        selected: dict[str, Any] = {}
        for name, value in vars(source).items():
            if value is None:
                selected[name] = None
                continue
            if name in _TEXT_FIELDS:
                raise ValueError("rl6_scene_split_text_fields_not_graphable")
            narrowed = value
            if scene_width is not None and name in _SCENE_FIELDS:
                narrowed = value[:, :scene_width]
            elif action_width is not None and name in _ACTION_FIELDS:
                narrowed = value[:, :action_width]
            selected[name] = narrowed.index_select(0, index)
        return Rl6GpuBatch(**selected)

    def narrow_batches(self, batch: Rl6GpuBatch) -> tuple[Rl6GpuBatch, Rl6GpuBatch]:
        """Return the ``(31, 16)`` short and ``(96, A)`` long CPU views.

        Only valid for a plan built with ``narrow_staging=True``; the views are
        row-selected copies of just the columns each graph consumes, never a
        full-width reorder.
        """
        if not self.narrow or self.short_index is None or self.long_index is None:
            raise RuntimeError("rl6_scene_split_plan_has_no_narrow_views")
        return (
            self._narrow_fields(batch, self.short_index,
                                scene_width=self.short_entities,
                                action_width=16),
            self._narrow_fields(batch, self.long_index,
                                scene_width=None, action_width=None),
        )

    def _sorted_views(self, batch: Rl6GpuBatch
                      ) -> tuple[Rl6GpuBatch, Rl6GpuBatch]:
        """Split an already-reordered (short rows first) batch into graph views."""
        short_fields: dict[str, Any] = {}
        long_fields: dict[str, Any] = {}
        for name, value in vars(batch).items():
            if value is None:
                short_fields[name] = long_fields[name] = None
                continue
            if name in _TEXT_FIELDS:
                raise ValueError("rl6_scene_split_text_fields_not_graphable")
            long_fields[name] = value[self.short:]
            head = value[: self.short]
            if name in _SCENE_FIELDS:
                head = head[:, :self.short_entities]
            elif name in _ACTION_FIELDS:
                head = head[:, :16]
            short_fields[name] = head
        return Rl6GpuBatch(**short_fields), Rl6GpuBatch(**long_fields)

    @staticmethod
    def _allocate_pack(short: Rl6ForwardOutput, *, rows: int, short_rows: int,
                       action_len: int) -> Rl6ForwardOutput:
        """Allocate the packed output and fill the short rows immediately.

        Called before the long graph replays: with a shared CUDA graph pool the
        long graph may reuse the short graph's allocations, so every short byte
        must already live in this pack.
        """
        device = short.scores.device
        scores = torch.full((rows, action_len), -torch.inf,
                            dtype=short.scores.dtype, device=device)
        outcome = torch.empty((rows, int(short.outcome_logits.shape[1])),
                              dtype=short.outcome_logits.dtype, device=device)
        hp = torch.empty(rows, dtype=short.hp.dtype, device=device)
        pooled = torch.empty((rows, *short.pooled.shape[1:]),
                             dtype=short.pooled.dtype, device=device)
        scores[:short_rows, : short.scores.shape[1]].copy_(short.scores)
        outcome[:short_rows].copy_(short.outcome_logits)
        hp[:short_rows].copy_(short.hp)
        pooled[:short_rows].copy_(short.pooled)
        return Rl6ForwardOutput(scores, outcome, hp, pooled)

    @staticmethod
    def _fill_long(pack: Rl6ForwardOutput, long: Rl6ForwardOutput,
                   *, short_rows: int) -> Rl6ForwardOutput:
        """Copy the long graph's rows into the already allocated pack."""
        pack.scores[short_rows:].copy_(long.scores)
        pack.outcome_logits[short_rows:].copy_(long.outcome_logits)
        pack.hp[short_rows:].copy_(long.hp)
        pack.pooled[short_rows:].copy_(long.pooled)
        return pack

    def run_staged(self, runner: CudaGraphBucketRunner,
                   short_batch: Rl6GpuBatch,
                   long_batch: Rl6GpuBatch) -> Rl6ForwardOutput:
        """Replay the short graph, copy it out, then replay the long graph."""
        short_out = runner.run(short_batch, validate=False, clone=False)
        rows = int(short_batch.batch_size + long_batch.batch_size)
        # Copy before the long replay: with a shared graph pool the long graph
        # may reuse the short graph's intermediate/output allocations.
        pack = self._allocate_pack(short_out, rows=rows,
                                   short_rows=int(short_batch.batch_size),
                                   action_len=int(long_batch.action_len))
        long_out = runner.run(long_batch, validate=False, clone=False)
        return self._fill_long(pack, long_out,
                               short_rows=int(short_batch.batch_size))

    def run(self, runner: CudaGraphBucketRunner, batch: Rl6GpuBatch) -> Rl6ForwardOutput:
        """Legacy entry point: ``batch`` is already reordered short-rows-first."""
        short_batch, long_batch = self._sorted_views(batch)
        return self.run_staged(runner, short_batch, long_batch)
