#!/usr/bin/env python3
"""Friday RL6 Roofline benchmark and gate harness (1 inference + 2 training cards).

Three gates, each measured on a real immutable ``ColumnarWirePage`` fixture
encoded through the production ``stpd/p1-v3-wire-1`` codec (no private test
schema, no JSON round trip):

1. ``inference`` -- single-card steady throughput (bucketed CUDA-graph replay
   with capture strictly before the timed loop and one sync per loop boundary;
   eager is reported beside it), queue-bounded latency, eager/graph parity
   (``max|dlogp| <= 1e-4``; ``5e-3`` only for compiled BF16, with
   ``greedy_agreement == 1.0`` and compiled-vs-graph replay ``<= 1e-4``) and
   GPU compute + HBM Roofline utilisation.
   ``--use-compile`` adds a ``torch.compile`` comparison.
2. ``train`` / ``ddp`` -- MFast fwd+bwd throughput, exact MFU, HBM Roofline and
   the step breakdown (``decode_ms``, ``h2d_ms``, ``fwd_bwd_ms``,
   ``allreduce_ms``, ``snapshot_ms``, ``opt_ms``).  ``ddp`` is launched under
   ``torchrun --nproc_per_node=2`` and reports the real per-rank process group;
   counted rows are all-reduced, so ``per_rank_rows_per_second`` and
   ``global_rows_per_second`` are both reported and MFU is never halved.
   ``--grad-accum-steps``, ``--compile``, ``--freeze-text-encoder`` and
   ``--prefetch-workers`` measure the production 8-32k global-batch step.
3. ``all`` -- the ``1i+2t`` system audit: the sustained rows/h of the split
   layout is the measured successful optimizer-step TD row count divided by
   the same steady window (CommitAck ``Delivered`` is kept as an independent
   denominator, never the numerator); the hardware
   Roofline is ``max(GPU Compute MFU, ncu HBM, real 10GbE NIC)`` against the
   ``target_roofline_pct = 80`` hard target.  Env CPU is reported explicitly as
   a *supply* diagnostic: it can never satisfy the hardware gate, and when it
   is at/above 80% while the hardware Roofline is below it the verdict is
   ``CPU_STARVING_GPU`` with the exact additional fast cores (or target
   ``env_core_ms``) needed.  The 100M successful TD rows/h reference is a
   required admission floor, so a starved or broken setup cannot pass on one
   saturated bound.

Runs on CPU (projected hardware numbers, useful for the harness smoke) and on
CUDA (real A100 measurements).  A projected CPU/isolated single-rank report is
**never admitted**: ``run_system_gate`` requires measured concurrent 1i+2t
committed rows/s, ``/proc`` worker ``env_core_ms``, real ``/sys/class/net`` NIC
bytes, multi-rank training rows/s and Nsight Compute DRAM counters, otherwise
it returns ``passed=False`` with ``verdict="PROJECTED_ONLY_NOT_ADMITTED"`` and
an explicit ``ERR_NVGPUCTRPERM`` cluster-permission reason honestly waives the
HBM counter requirement (``gpu_hbm_ncu_util_pct`` stays ``None``; Compute MFU or
the real NIC must still carry the Roofline).  Without that reason a missing ncu
block still refuses with ``HBM_COUNTERS_REQUIRED``.  The CLI exits non-zero
(except for an explicit ``--allow-projected-exit-zero`` local smoke).  Emits
``rl6-benchmark.json`` and
``rl6-benchmark.md`` under ``--output-dir``.

    python tools/friday/fastchain/rl6_benchmark.py --mode all --device cpu --rows 8
    python tools/friday/fastchain/rl6_benchmark.py --mode inference --device cuda
    torchrun --nproc_per_node=2 tools/friday/fastchain/rl6_benchmark.py --mode ddp

R18+ calibration additions: ``--mode sdpa-probe`` reports the real dispatched
SDPA backend per MFast shape (forward and forward+backward); ``--mode train
--single-card-full-step`` measures one GPU running a complete 65,536-row
optimizer step for both ``32 x 2048`` and ``16 x 4096`` at 96x16 and 31x16.
Gate 2 always reports ``compiled_route_batches``/``rare_route_batches`` and
fails ``compiled_route_verified`` loudly when a requested compile silently ran
eager.  ``exact_matmul_flops_per_row`` is the independent TorchDispatchMode
matrix-FLOP count (mm/addmm/bmm + SDPA QK/AV) beside the frozen analytical
``computing_flops_per_row``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import torch
from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    check_zero_lag_logp_parity,
    precision_scope,
)
from stpd.p1.rl6_model import (
    Rl6GpuBatch,
    Rl6MFast,
    Rl6ModelConfig,
    analytical_parameter_count,
    estimate_flops_per_row,
)
from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.rl.rl6_checkpoint import (
    Rl6CheckpointError,
    Rl6WeightPublisher,
    model_config_for_arch,
)
from stpd.rl.rl6_hardware import current as current_hardware
from stpd.rl.rl6_runner import (
    RL6_ARCHITECTURE_FLOPS,
    RL6_CANONICAL_ACTION_LEN,
    RL6_CANONICAL_SCENE_LEN,
    TEN_GIGABIT_BYTES_PER_S,
    Rl6AdvantageConfig,
    Rl6BatchPrefetcher,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6RunnerError,
    Rl6TrainConfig,
    build_fixture_page,
    mfu_percent_at_shape,
    release_roofline_estimate,
    rl6_flops_per_row,
    shape_flops_per_row,
    write_fixture_run,
)
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

BENCHMARK_SCHEMA = "stpd/rl6-benchmark-1"
PROFILE_SCHEMA = "spireagent/friday-fastchain-rl6-profile-1"
DEFAULT_TARGET_ROOFLINE_PCT = 80.0
DEFAULT_REFERENCE_ROWS_PER_HOUR = 100_000_000.0
DEFAULT_TARGET_ENV_CORE_MS = 5.0
DEFAULT_ENV_CORES = 304.0
DEFAULT_MICROBATCH_ROWS = 256
# Matches rl6_launch.aggregate_env_resources: a steady-window /proc worker
# sampling ratio below 0.99 is partial coverage and cannot be admitted.
MIN_ENV_COVERAGE_RATIO = 0.99
# The canonical compiled-BF16 ceiling lives in stpd.p1.rl6_inference; keep this
# copy equal (test_rl6_benchmark pins the pair) so a hot-reload and Gate 1 can
# never disagree about the same policy version.
LOGPROB_TOLERANCE = 1e-4
COMPILED_BF16_LOGPROB_TOLERANCE = 5e-3


# R20 native action-bucket-8 calibration shapes: (31,8) 66%, (48,8) 21% and
# (96,8) 6.5% of live traffic (93.8% combined).  The legacy 16/32-action shape
# contracts (C3/C4 calibration) stay untouched; these are additive helpers.
R20_CALIBRATION_SHAPES: tuple[tuple[int, int], ...] = (
    (31, 8), (48, 8), (96, 8))
R20_C3_CALIBRATION_SHAPES: tuple[tuple[int, int], ...] = R20_CALIBRATION_SHAPES
R20_C4_CALIBRATION_SHAPES: tuple[tuple[int, int], ...] = R20_CALIBRATION_SHAPES


def r20_action8_shapes() -> tuple[tuple[int, int], ...]:
    """The three R20 native (scene, action=8) calibration shapes."""
    return R20_CALIBRATION_SHAPES


def _bucket_spec_for(tight_buckets: bool, short_scenes: bool,
                     action_bucket_8: bool) -> BucketSpec:
    """Exact BucketSpec shared by the R20-aware gates (legacy flag default)."""
    if not tight_buckets:
        return BucketSpec.common()
    if not action_bucket_8:
        return BucketSpec.tight(short_scenes=short_scenes)
    scene = ((31, 48, 64, 96, 128, 192, 256) if short_scenes
             else (48, 64, 96, 128, 192, 256))
    return BucketSpec(scene=scene, action=(8, 16, 32, 64))


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return float(ordered[index])


def _mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _MatmulFlopCounter(TorchDispatchMode):
    """Count the exact matrix FLOPs of one forward (mm/addmm/bmm + SDPA).

    ``estimate_flops_per_row`` is the frozen analytical roofline (norm/softmax
    excluded, bucketed shape).  This counter is the independent diagnostic the
    brief asks for: every dispatched ``mm``/``addmm``/``bmm`` plus the two
    ``Lq x Lk x d`` products of each fused SDPA call, i.e. exactly the matrix
    work PyTorch actually launched for the real ``(scene+1, action)`` lengths.
    """

    def __init__(self) -> None:
        self.flops = 0
        self.ops: dict[str, int] = {}
        self.sdpa_ops: dict[str, int] = {}

    def _add(self, name: str, flops: int) -> None:
        if flops > 0:
            self.flops += int(flops)
            self.ops[name] = self.ops.get(name, 0) + int(flops)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        try:
            if name == "aten.mm.default":
                left, right = args[0], args[1]
                self._add(name, 2 * left.shape[0] * left.shape[1] * right.shape[1])
            elif name == "aten.addmm.default":
                left, right = args[1], args[2]
                self._add(name, 2 * left.shape[0] * left.shape[1] * right.shape[1])
            elif name in ("aten.bmm.default", "aten.baddbmm.default"):
                left = args[0] if name == "aten.bmm.default" else args[1]
                right = args[1] if name == "aten.bmm.default" else args[2]
                batch = left.shape[0]
                self._add(name, 2 * batch * left.shape[1] * left.shape[2]
                          * right.shape[2])
            elif name.startswith("aten._scaled_dot_product"):
                query, key = args[0], args[1]
                # q/k are [B, H, L, D] for every fused backend (math included).
                self._add(name, 4 * query.shape[0] * query.shape[1]
                          * query.shape[2] * key.shape[2] * query.shape[3])
                self.sdpa_ops[name] = self.sdpa_ops.get(name, 0) + 1
        except (AttributeError, IndexError, TypeError):
            pass
        return func(*args, **(kwargs or {}))


def _exact_matmul_batch(config: Rl6ModelConfig, scene_len: int,
                        action_len: int) -> Rl6GpuBatch:
    """One synthetic dense row at the exact ``(scene, action)`` bucket."""
    rows = 1
    return Rl6GpuBatch(
        entity_kind=torch.zeros((rows, scene_len), dtype=torch.long),
        entity_def=torch.ones((rows, scene_len), dtype=torch.long),
        entity_zone=torch.zeros((rows, scene_len), dtype=torch.long),
        entity_flags=torch.zeros((rows, scene_len), dtype=torch.long),
        entity_nums=torch.zeros((rows, scene_len, config.num_numeric_features),
                                dtype=torch.float32),
        entity_num_mask=torch.ones((rows, scene_len, config.num_numeric_features),
                                   dtype=torch.int8),
        scene_valid=torch.ones((rows, scene_len), dtype=torch.bool),
        global_nums=torch.zeros((rows, config.num_global_features),
                                dtype=torch.float32),
        global_mask=torch.ones((rows, config.num_global_features),
                               dtype=torch.int8),
        action_kind=torch.zeros((rows, action_len), dtype=torch.long),
        action_src_idx=torch.zeros((rows, action_len), dtype=torch.long),
        action_dst_idx=torch.zeros((rows, action_len), dtype=torch.long),
        action_nums=torch.zeros((rows, action_len,
                                 config.num_action_numeric_features),
                                dtype=torch.float32),
        action_num_mask=torch.ones((rows, action_len,
                                    config.num_action_numeric_features),
                                   dtype=torch.int8),
        action_valid=torch.ones((rows, action_len), dtype=torch.bool),
        entity_pos=torch.arange(scene_len, dtype=torch.long).unsqueeze(0),
        pos_mask=torch.ones((rows, scene_len), dtype=torch.bool),
        floor=torch.zeros(rows, dtype=torch.long),
        bosses_cleared=torch.zeros(rows, dtype=torch.long),
        ascension=torch.zeros(rows, dtype=torch.long),
    )


_EXACT_MATMUL_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def measure_exact_matmul_flops_per_row(model_arch: str, scene_len: int,
                                        action_len: int) -> dict[str, Any]:
    """Exact dispatched matrix FLOPs of a real MFast forward at one shape.

    The count is computed once per ``(arch, scene, action)`` on a CPU model: it
    is a structural fact (dtypes and shapes), not a hardware measurement, so it
    is identical on every card and never perturbs the timed CUDA stream.
    """
    key = (str(model_arch), int(scene_len), int(action_len))
    cached = _EXACT_MATMUL_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    config = model_config_for_arch(model_arch)
    model = Rl6MFast(config).eval()
    batch = _exact_matmul_batch(config, int(scene_len), int(action_len))
    counter = _MatmulFlopCounter()
    with torch.no_grad(), counter:
        model(batch, validate=False)
    result = {
        "exact_matmul_flops_per_row": int(counter.flops),
        "exact_matmul_ops_per_row": dict(sorted(counter.ops.items())),
        "exact_sdpa_ops_per_row": dict(sorted(counter.sdpa_ops.items())),
        "exact_matmul_model_len": int(scene_len) + 1,
        "exact_matmul_method": "torch_dispatch mm/addmm/bmm + SDPA QK&AV",
    }
    _EXACT_MATMUL_CACHE[key] = result
    return dict(result)


def _activation_bytes_per_row(config: Any, scene_len: int, action_len: int,
                              *, fused_attention: bool = True) -> float:
    """Analytical minimum-fused HBM activation traffic for one forward row.

    ``fused_attention=True`` models the production Flash/SDPA path: LN + QKV +
    OutProj + residual + FFN(4d) + input/head streams move through HBM at
    ``O(L * d_model)`` (~40 * L * d per Transformer layer); the ``L x L``
    score/probability matrices never materialize.  The legacy
    ``materialized_attention_bytes_per_row`` is reported separately for audit and
    is never mixed into the roofline numerator.
    """
    element = 2  # BF16 activation stream
    scene_stream = 16 * scene_len * config.d_model * element
    attention_stream = 4 * scene_len * config.d_model * element + (
        0 if fused_attention else 2 * config.n_heads * scene_len * scene_len * element)
    cross = 16 * action_len * config.d_model * element
    cross_attention = 4 * action_len * config.d_model * element + (
        0 if fused_attention else 2 * config.n_heads * action_len * scene_len * element)
    embed_and_heads = 6 * (scene_len + action_len) * config.d_model * element
    return float(config.n_layers * (scene_stream + attention_stream)
                 + config.action_cross_layers * (cross + cross_attention)
                 + embed_and_heads)


def _materialized_attention_bytes_per_row(config: Any, scene_len: int,
                                          action_len: int) -> float:
    """The old L x L materialization estimate, kept only as a labelled audit."""
    return _activation_bytes_per_row(config, scene_len, action_len,
                                     fused_attention=False)


def _inference_bytes_per_row(config: Any, model_bytes: int, microbatch: int,
                             scene_len: int, action_len: int) -> float:
    return (_activation_bytes_per_row(config, scene_len, action_len)
            + model_bytes / max(1, microbatch))


def _training_bytes_per_row(config: Any, model_bytes: int, microbatch: int,
                            scene_len: int, action_len: int, *,
                            rows_per_optimizer_step: int | None = None) -> float:
    # Forward (1x) + backward (2x: saved activation read + grad read/write)
    # activation traffic per row.  Optimizer state traffic (parameter, gradient
    # and two AdamW moments read/write = 6x model bytes) is charged ONCE per
    # optimizer step and amortised over the accumulated rows, never per
    # microbatch.  Fused attention keeps L x L out of HBM.
    rows_per_step = max(1, int(rows_per_optimizer_step or microbatch))
    return (3.0 * _activation_bytes_per_row(config, scene_len, action_len)
            + 6.0 * model_bytes / rows_per_step)


def _hbm_evidence(value: dict[str, Any] | None, *,
                  analytical_bytes_per_row: float) -> dict[str, Any]:
    """Normalize one gate's HBM evidence; only ncu counters are admissible."""
    if value is None:
        return {
            "kind": "analytical_estimate",
            "admitted": False,
            "analytical_bytes_per_row": analytical_bytes_per_row,
            "materialized_attention_bytes_per_row": None,
            "note": ("analytical estimate only: the HBM gate needs measured Nsight "
                     "Compute DRAM counters (dram__bytes_read/write.sum)"),
        }
    if not isinstance(value, dict):
        raise Rl6RunnerError("rl6_benchmark_invalid_ncu_evidence")
    source = str(value.get("source", "ncu"))
    bytes_per_row = value.get("dram_bytes_per_row")
    if type(bytes_per_row) not in (int, float) or not math.isfinite(bytes_per_row) \
            or bytes_per_row <= 0:
        raise Rl6RunnerError("rl6_benchmark_invalid_ncu_dram_bytes")
    return {
        "kind": "measured_ncu_dram",
        "admitted": True,
        "source": source,
        "dram_bytes_per_row": float(bytes_per_row),
        "dram_bytes": float(value.get("dram_bytes", 0.0)),
        "rows": int(value.get("rows", 0)),
        "metrics": list(value.get("metrics", [])) or [
            "dram__bytes_read.sum", "dram__bytes_write.sum"],
        "analytical_bytes_per_row": analytical_bytes_per_row,
    }


def load_ncu_evidence(path: str | os.PathLike[str] | None) -> dict[str, Any] | None:
    """Load explicit Nsight Compute DRAM counters exported as JSON.

    Shape::

        {"schema": "stpd/rl6-ncu-dram-1",
         "inference": {"dram_bytes_per_row": ..., "dram_bytes": ..., "rows": ...},
         "training":  {"dram_bytes_per_row": ..., "dram_bytes": ..., "rows": ...}}

    The file is evidence, not configuration: without it every HBM number stays an
    analytical estimate and the system gate is projected-only.
    """
    if path is None:
        return None
    source = Path(path)
    if not source.is_file():
        raise Rl6RunnerError("rl6_benchmark_ncu_evidence_missing", str(source))
    try:
        data = json.loads(source.read_bytes())
    except (OSError, ValueError) as error:
        raise Rl6RunnerError("rl6_benchmark_ncu_evidence_invalid", str(error)) from None
    if not isinstance(data, dict) or data.get("schema") != "stpd/rl6-ncu-dram-1":
        raise Rl6RunnerError("rl6_benchmark_ncu_evidence_invalid", "schema")
    return data


def _required_number(value: Any) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
        return None
    return float(value)


def _finite_ratio(value: Any) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        return None
    number = float(value)
    if number < 0.0 or number > 1.0:
        return None
    return number


def _sampling_coverage(supplied: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate the /proc worker sampling coverage carried by system evidence.

    R23b was refused because its steady-window worker coverage was below the
    launch threshold, yet the report still printed an isolated small-bucket rate
    as the system throughput.  Older hand-built evidence dictionaries without
    coverage fields stay backward compatible; whenever coverage fields are
    present, partial/invalid coverage explicitly refuses admission.
    """
    ratio_raw = supplied.get("env_coverage_ratio_steady")
    if ratio_raw is None:
        ratio_raw = supplied.get("env_coverage_ratio")
    complete_raw = supplied.get("env_coverage_complete")
    samples_raw = supplied.get("env_coverage_samples")
    keys = ("env_coverage_ratio", "env_coverage_ratio_steady",
            "env_coverage_complete", "env_coverage_samples")
    present = any(supplied.get(key) is not None for key in keys)
    if not present:
        return {
            "present": False,
            "ok": None,
            "ratio": None,
            "complete": None,
            "samples": None,
            "min_ratio": MIN_ENV_COVERAGE_RATIO,
            "reasons": [],
        }
    ratio = _finite_ratio(ratio_raw)
    complete = complete_raw if isinstance(complete_raw, bool) else None
    samples = None
    if type(samples_raw) in (int, float) and not isinstance(samples_raw, bool) \
            and math.isfinite(float(samples_raw)) and float(samples_raw) >= 0:
        samples = int(samples_raw)
    reasons: list[str] = []
    if ratio_raw is not None and ratio is None:
        reasons.append("env CPU sampling coverage ratio is invalid")
    if ratio is not None and ratio < MIN_ENV_COVERAGE_RATIO:
        reasons.append(
            f"env CPU sampling coverage is insufficient ({ratio:g} < "
            f"{MIN_ENV_COVERAGE_RATIO:g})")
    if complete_raw is not None and complete is None:
        reasons.append("env CPU sampling coverage completeness is invalid")
    if complete is False and not any("insufficient" in item for item in reasons):
        reasons.append("env CPU sampling coverage is incomplete")
    if ratio is None and complete is not True:
        reasons.append("env CPU sampling coverage was not measured")
    if samples == 0 and not reasons:
        reasons.append("env CPU sampling coverage has no samples")
    return {
        "present": True,
        "ok": not reasons,
        "ratio": ratio,
        "complete": complete,
        "samples": samples,
        "min_ratio": MIN_ENV_COVERAGE_RATIO,
        "reasons": reasons,
    }


def load_profile(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    """Read the ``[rl6]`` table of a Friday profile (absent file -> defaults)."""
    defaults: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "primary_model": "mfast_256",
        "fallback_model": "mfast_192",
        "batch_rows": 16384,
        "microbatch_rows": DEFAULT_MICROBATCH_ROWS,
        "target_roofline_pct": DEFAULT_TARGET_ROOFLINE_PCT,
        "reference_rows_per_hour": DEFAULT_REFERENCE_ROWS_PER_HOUR,
        "target_env_core_ms": DEFAULT_TARGET_ENV_CORE_MS,
        "env_cores": DEFAULT_ENV_CORES,
        "continue_past_80_if_high_roi": True,
    }
    if path is None:
        return defaults
    source = Path(path)
    if not source.is_file():
        raise Rl6RunnerError("rl6_benchmark_profile_missing", str(source))
    try:
        data = tomllib.loads(source.read_text())
    except tomllib.TOMLDecodeError as error:
        raise Rl6RunnerError("rl6_benchmark_profile_invalid", str(error)) from None
    rl6 = data.get("rl6")
    if not isinstance(rl6, dict):
        raise Rl6RunnerError("rl6_benchmark_profile_requires_rl6_table", str(source))
    if "base" in data:
        import run_profile
        rl6 = run_profile.values(run_profile.load_profile(source))["rl6"]
    if os.environ.get("FC_RL6_CONFIG"):
        rl6 = json.loads(os.environ["FC_RL6_CONFIG"])
    if rl6.get("hardware", current_hardware().name) != current_hardware().name:
        raise Rl6RunnerError("rl6_benchmark_device_mismatch")
    merged = {**defaults, **rl6}
    merged["schema"] = rl6.get("schema", PROFILE_SCHEMA)
    return merged


class _BucketRunnerModule(nn.Module):
    """Adapt ``CudaGraphBucketRunner`` to the parity helper's module contract."""

    def __init__(self, runner: CudaGraphBucketRunner) -> None:
        super().__init__()
        self.runner = runner

    def forward(self, batch: Rl6GpuBatch, **kwargs: Any) -> Any:
        return self.runner.run(batch, validate=bool(kwargs.get("validate", False)))


class _CompiledForwardModule(nn.Module):
    """Run the runner's compiled forward eagerly, without replaying a graph."""

    def __init__(self, runner: CudaGraphBucketRunner) -> None:
        super().__init__()
        self.runner = runner

    def forward(self, batch: Rl6GpuBatch, **kwargs: Any) -> Any:
        return self.runner._forward(batch,
                                    validate=bool(kwargs.get("validate", False)))


def _inference_parity_tolerance(*, compile_active: bool,
                                use_bf16: bool) -> float:
    """Eager-vs-graph tolerance; only the fused BF16 path is loosened."""
    if compile_active and use_bf16:
        return COMPILED_BF16_LOGPROB_TOLERANCE
    return LOGPROB_TOLERANCE


def _eager_graph_parity(*, model: nn.Module, runner: CudaGraphBucketRunner,
                        batch: Rl6GpuBatch, device: torch.device,
                        use_bf16: bool) -> dict[str, Any]:
    """Gate 1 parity, including compiled-eager vs compiled-graph replay.

    The graph must reproduce the compiled forward itself at 1e-4; only the
    eager-BF16 vs graph comparison is allowed the 5e-3 fusion difference.
    """
    compile_active = bool(device.type == "cuda" and runner.compile_active)
    tolerance = _inference_parity_tolerance(
        compile_active=compile_active, use_bf16=use_bf16)
    replays_before = runner.replays
    with precision_scope(device, use_bf16):
        report = check_zero_lag_logp_parity(
            model, _BucketRunnerModule(runner), batch, tol=tolerance)
        compiled_report = None
        if compile_active:
            try:
                compiled_report = check_zero_lag_logp_parity(
                    _CompiledForwardModule(runner), _BucketRunnerModule(runner),
                    batch, tol=LOGPROB_TOLERANCE)
            except ValueError as error:
                raise ValueError(f"compiled_graph_parity:{error}") from error
    with torch.no_grad():
        key = runner.graph_key(batch)
    replayed_this_batch = (
        key is not None and key in runner.graphs
        and runner.replays > replays_before)
    return {
        "passed": device.type != "cuda" or replayed_this_batch,
        "max_abs_logp_delta": float(report["max_abs_logp_delta"]),
        "greedy_agreement": float(report["greedy_agreement"]),
        "mode": ("cuda_graph" if replayed_this_batch else "eager_fallback"),
        "graph_captures": runner.captures,
        "graph_replays": runner.replays,
        "graph_key": list(key) if key is not None else None,
        "tolerance": tolerance,
        "compiled_graph_max_abs_logp_delta": (
            None if compiled_report is None
            else float(compiled_report["max_abs_logp_delta"])),
        "compiled_graph_tolerance": (
            LOGPROB_TOLERANCE if compile_active else None),
    }


def _model_bytes(model: Rl6MFast) -> int:
    return int(sum(parameter.numel() * parameter.element_size()
                   for parameter in model.parameters()))


def _time_batches(call: Any, batches: list[Rl6GpuBatch],
                  device: torch.device) -> tuple[float, list[float]]:
    """Steady multi-batch timing with one sync per boundary.

    CUDA-event timestamps bracket each batch, so per-batch latency is exact even
    though the loop only synchronizes once before and once after the full
    multi-batch stream (the old harness synchronized twice *per batch*, which
    serialized the queue and reported launch latency as model throughput).
    """
    if not batches:
        return 0.0, []
    _sync(device)
    if device.type == "cuda":
        starts = [torch.cuda.Event(enable_timing=True) for _ in batches]
        ends = [torch.cuda.Event(enable_timing=True) for _ in batches]
        began = time.perf_counter()
        for start, end, batch in zip(starts, ends, batches, strict=True):
            start.record()
            call(batch)
            end.record()
        _sync(device)
        elapsed = time.perf_counter() - began
        return elapsed, [float(start.elapsed_time(end))
                         for start, end in zip(starts, ends, strict=True)]
    began = time.perf_counter()
    latencies: list[float] = []
    for batch in batches:
        started = time.perf_counter()
        call(batch)
        latencies.append((time.perf_counter() - started) * 1000.0)
    return time.perf_counter() - began, latencies


def run_inference_gate(*, model_arch: str, device_name: str, rows: int,
                       microbatch: int, queue_depth: int, target_pct: float,
                       hbm_evidence: dict[str, Any] | None = None,
                       use_compile: bool = False,
                       compile_inference: bool = False,
                       tight_buckets: bool = False,
                       short_scenes: bool = False,
                       action_bucket_8: bool = False,
                       scene_len_override: int = 0,
                       action_len_override: int = 0,
                       hbm_bytes_per_second: float = current_hardware().hbm_peak,
                       hbm_deliverable_bytes_per_second: float = (
                           (current_hardware().hbm_copy or current_hardware().hbm_peak)),
                       ) -> dict[str, Any]:
    """Gate 1: single-card inference throughput, latency, parity, roofline.

    The headline throughput is the production steady path: bucketed CUDA-graph
    replay on CUDA (warm-up + capture strictly before the timed multi-batch
    loop, one sync before and after the whole loop) and eager on CPU.  An eager
    number is always reported beside it, and ``--use-compile`` adds a
    ``torch.compile`` comparison without disturbing either measurement.
    """
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Rl6RunnerError("rl6_benchmark_cuda_unavailable")
    config = model_config_for_arch(model_arch)
    base_spec = _bucket_spec_for(tight_buckets, short_scenes, action_bucket_8)
    if scene_len_override > 0 or action_len_override > 0:
        bucket_spec = BucketSpec(
            scene=(scene_len_override,) if scene_len_override > 0 else base_spec.scene,
            action=(action_len_override,) if action_len_override > 0 else base_spec.action,
        )
    else:
        bucket_spec = base_spec
    rows = max(1, rows)
    microbatch = max(1, min(microbatch, rows))
    page, vocabulary = build_fixture_page(rows, page_id="rl6-bench-inference")
    decode_started = time.perf_counter()
    raw_chunks = [[page.row(index) for index in range(start, min(rows, start + microbatch))]
                  for start in range(0, rows, microbatch)]
    batches = [wire_rows_to_gpu_batch(chunk, bucket_spec, vocabulary=vocabulary,
                                      device="cpu", verify_digests=False)
               for chunk in raw_chunks]
    decode_ms = (time.perf_counter() - decode_started) * 1000.0
    batches = [batch.to(device) for batch in batches]
    total_rows = sum(batch.batch_size for batch in batches)
    torch.manual_seed(7)
    model = Rl6MFast(config).to(device).eval()
    # A100 inference is a BF16 stream (the strict-FP32 score head disables
    # autocast internally); CPU keeps FP32 because autocast there is slower and
    # is not the roofline this report projects.
    precision = precision_scope(device, True)

    def measure(call: Any, *, label: str) -> dict[str, Any]:
        with torch.no_grad(), precision:
            for batch in batches:  # warm-up every shape before timing
                call(batch)
        _sync(device)
        with torch.no_grad(), precision:
            elapsed, latencies = _time_batches(call, batches, device)
        rate = total_rows / elapsed if elapsed > 0 else 0.0
        return {
            "label": label,
            "elapsed_seconds": elapsed,
            "rows_per_second": rate,
            "rows_per_hour": rate * 3600.0,
            "latency_ms_p50": _percentile(latencies, 0.50),
            "latency_ms_p95": _percentile(latencies, 0.95),
        }

    eager = measure(lambda batch: model(batch), label="eager")
    graph: dict[str, Any] | None = None
    runner: CudaGraphBucketRunner | None = None
    if device.type == "cuda":
        runner = CudaGraphBucketRunner(model, buckets=bucket_spec,
                                      compile_inference=compile_inference)
        try:
            with torch.no_grad(), precision:
                for batch in batches:
                    runner.run(batch, clone=True)  # capture before timing
            _sync(device)
            graph = measure(lambda batch: runner.run(batch, clone=True),
                            label="cuda_graph")
            graph["graph_captures"] = runner.captures
            graph["graph_replays"] = runner.replays
            graph["compile_inference"] = bool(runner.compiled)
            graph["compile_inference_error"] = runner.compile_error
        except (RuntimeError, ValueError) as error:  # pragma: no cover - CUDA only
            graph = {"label": "cuda_graph", "error": str(error),
                     "compile_inference": bool(runner.compiled),
                     "compile_inference_error": runner.compile_error}
    compile_result: dict[str, Any] = {
        "enabled": False, "label": "torch_compile",
        "reason": "not_requested" if not use_compile else "cpu"}
    if use_compile and device.type == "cuda":  # pragma: no cover - CUDA only
        try:
            from stpd.p1.rl6_forward import isolate_compile_cache
            isolate_compile_cache()
            compiled = torch.compile(model, mode="default")
            compile_result = {**measure(lambda batch: compiled(batch),
                                        label="torch_compile"),
                              "enabled": True, "reason": None}
        except Exception as error:  # noqa: BLE001 - fallback is the contract
            compile_result = {"enabled": False, "label": "torch_compile",
                              "reason": f"{type(error).__name__}: {error}"}
    chosen_name = "cuda_graph" if graph is not None and "rows_per_second" in graph \
        else "eager"
    chosen = graph if chosen_name == "cuda_graph" else eager
    assert chosen is not None
    rows_per_second = float(chosen["rows_per_second"])
    latencies_p50 = float(chosen["latency_ms_p50"])
    latencies_p95 = float(chosen["latency_ms_p95"])
    p95_seconds = latencies_p95 / 1000.0
    batch_rows = batches[0].batch_size if batches else microbatch
    queue_bound = (queue_depth * batch_rows / p95_seconds) if p95_seconds > 0 else 0.0
    # The A100 projection streams BF16 weights regardless of the host dtype.
    model_bytes = int(analytical_parameter_count(config)) * 2
    scene_len, action_len = batches[0].scene_len, batches[0].action_len
    inference_bytes = _inference_bytes_per_row(
        config, model_bytes, batch_rows, scene_len, action_len)
    materialized_bytes = _materialized_attention_bytes_per_row(
        config, scene_len, action_len)
    computing_flops = float(estimate_flops_per_row(config, scene_len, action_len))
    exact_flops = measure_exact_matmul_flops_per_row(
        model_arch, scene_len, action_len)
    compute_util = 100.0 * rows_per_second * computing_flops / (current_hardware().bf16_tflops * 1e12)
    evidence = _hbm_evidence(hbm_evidence, analytical_bytes_per_row=inference_bytes)
    admitted_bytes = (float(evidence["dram_bytes_per_row"]) if evidence["admitted"]
                      else inference_bytes)
    hbm_util = 100.0 * rows_per_second * admitted_bytes / hbm_bytes_per_second
    analytical_hbm_util = 100.0 * rows_per_second * inference_bytes / hbm_bytes_per_second
    analytical_hbm_deliverable_util = (
        100.0 * rows_per_second * inference_bytes / hbm_deliverable_bytes_per_second)
    parity: dict[str, Any]
    try:
        parity_runner = runner or CudaGraphBucketRunner(model, buckets=bucket_spec)
        parity = _eager_graph_parity(
            model=model, runner=parity_runner, batch=batches[0], device=device,
            use_bf16=True)
    except ValueError as error:
        parity = {
            "passed": False,
            "error": str(error),
            "tolerance": _inference_parity_tolerance(
                compile_active=bool(
                    runner is not None and runner.compile_active),
                use_bf16=True),
            "compiled_graph_max_abs_logp_delta": None,
        }
    tightest_util = max(compute_util, hbm_util)
    return {
        "gate": "inference",
        "device": device_name,
        "projected_hardware": current_hardware().name,
        "inference_precision": "bf16" if device.type == "cuda" else "fp32",
        "model_arch": model_arch,
        "tight_buckets": bool(tight_buckets),
        "short_scenes": bool(short_scenes),
        "action_bucket_8": bool(action_bucket_8),
        "rows": total_rows,
        "microbatch_rows": batch_rows,
        "batches": len(batches),
        "elapsed_seconds": chosen["elapsed_seconds"],
        "rows_per_second": rows_per_second,
        "rows_per_hour": rows_per_second * 3600.0,
        "throughput_backend": chosen_name,
        "eager_rows_per_second": float(eager["rows_per_second"]),
        "eager_rows_per_hour": float(eager["rows_per_hour"]),
        "cuda_graph_rows_per_second": (None if graph is None
                                       else graph.get("rows_per_second")),
        "compile_inference_requested": bool(compile_inference),
        "compile_inference_active": bool(
            graph is not None and graph.get("compile_inference")),
        "compile_inference_error": (
            graph.get("compile_inference_error") if graph is not None
            else ("compile_inference_requires_cuda" if compile_inference
                  else None)),
        "compile_rows_per_second": (compile_result.get("rows_per_second")
                                    if compile_result.get("enabled") else None),
        "eager": eager,
        "cuda_graph": graph,
        "torch_compile": compile_result,
        "decode_ms": decode_ms,
        "latency_ms_p50": latencies_p50,
        "latency_ms_p95": latencies_p95,
        "queue_depth": queue_depth,
        "queue_bounded_rows_per_second": queue_bound,
        "queue_bounded_rows_per_hour": queue_bound * 3600.0,
        "compute_util_pct": compute_util,
        "hbm_util_pct": hbm_util,
        "analytical_hbm_util_pct": analytical_hbm_util,
        "analytical_hbm_deliverable_util_pct": analytical_hbm_deliverable_util,
        "tightest_util_pct": tightest_util,
        "evidence_kind": ("measured_cuda" if device.type == "cuda"
                          else "synthetic_cpu_projection"),
        "hbm_evidence": evidence,
        "admitted_bytes_per_row": admitted_bytes,
        "computing_flops_per_row": computing_flops,
        **exact_flops,
        "published_flops_per_row": rl6_flops_per_row(model_arch, forward_and_backward=False),
        "inference_bytes_per_row": inference_bytes,
        "materialized_attention_bytes_per_row": materialized_bytes,
        "wire_bytes_per_row": page.bytes_total / page.row_count,
        "model_bytes": model_bytes,
        "scene_len": scene_len,
        "action_len": action_len,
        "eager_graph_parity": parity,
        "target_roofline_pct": target_pct,
        "gap_to_target_pct": target_pct - tightest_util,
        "passed": bool(device.type == "cuda" and parity["passed"]
                       and tightest_util >= target_pct),
    }


def _slice_indices(indices: list[int], start: int, count: int) -> list[int]:
    if not indices:
        raise Rl6RunnerError("rl6_benchmark_empty_dataset")
    return [indices[(start + offset) % len(indices)] for offset in range(count)]


def _all_rank_rows(local_rows: int, device: torch.device) -> int:
    """Sum a per-rank row count over the process group (the DDP MFU numerator).

    Rank 0's local count is only one rank's share of the optimizer step; using it
    as the whole DDP rate threw away ``world_size - 1`` ranks and halved the
    reported MFU on the 2-card Friday layout.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1):
        return local_rows
    packed = torch.tensor([local_rows], dtype=torch.int64, device=device)
    torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
    return int(packed[0].item())


def _all_rank_max_float(local_value: float, device: torch.device) -> float:
    """Slowest-rank elapsed seconds across DDP ranks (no optimistic rank-0 bias)."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1):
        return float(local_value)
    packed = torch.tensor([float(local_value)], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.MAX)
    return float(packed[0].item())


def run_training_gate(*, model_arch: str, device_name: str, rows: int, microbatch: int,
                      steps: int, world_size: int, rank: int, target_pct: float,
                      ddp_requested: bool, optimizer_rows: int | None = None,
                      hbm_evidence: dict[str, Any] | None = None,
                      grad_accum_steps: int = 1, compile_model: bool = False,
                      freeze_text_encoder: bool = False,
                      prefetch_workers: int = 0,
                      pin_memory: bool = False,
                      tight_buckets: bool = False,
                      short_scenes: bool = False,
                      action_bucket_8: bool = False,
                      compile_mode: str = "default",
                      scene_len_override: int = 0,
                      action_len_override: int = 0,
                      hbm_bytes_per_second: float = current_hardware().hbm_peak,
                      hbm_deliverable_bytes_per_second: float = (
                          (current_hardware().hbm_copy or current_hardware().hbm_peak)),
                      ) -> dict[str, Any]:
    """Gate 2 (single card or DDP): throughput, exact MFU, HBM and breakdown.

    ``grad_accum_steps`` runs the production accumulated-step path (``K``
    microbatches, one DDP AllReduce, one optimizer step), ``compile_model`` and
    ``freeze_text_encoder`` enable the CUDA fast path, and ``prefetch_workers``
    overlaps the shard decode/pack with the GPU step.  DDP accounting is global:
    counted rows are summed across ranks before rows/s, MFU and HBM utilisation,
    and both the per-rank and global rates are reported.
    """
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Rl6RunnerError("rl6_benchmark_cuda_unavailable")
    rows = max(1, rows)
    microbatch = max(1, min(microbatch, rows))
    if world_size > 1 and device.type != "cuda":
        raise Rl6RunnerError("rl6_benchmark_ddp_requires_cuda")
    if ddp_requested and world_size == 1 and device.type == "cuda":
        raise Rl6RunnerError("rl6_benchmark_ddp_requires_torchrun_nproc_per_node_2")
    if type(grad_accum_steps) is not int or grad_accum_steps < 1:
        raise Rl6RunnerError("rl6_benchmark_invalid_grad_accum_steps",
                             repr(grad_accum_steps))
    fixture_root = Path(tempfile.mkdtemp(prefix="rl6-bench-train-"))
    # The fixture is re-read across timed steps by design (it is a throughput
    # probe, not an epoch).  Make it at least one full micro-batch, though: a
    # fixture smaller than ``microbatch`` would repeat rows *inside* a single
    # timed batch and measure the same decode twice, which is not the
    # production shape.  The reuse factor is reported for audit.
    fixture_rows = max(rows, microbatch, 64)
    fixture = write_fixture_run(fixture_root, rows=fixture_rows, page_size=64)
    base_spec = _bucket_spec_for(tight_buckets, short_scenes, action_bucket_8)
    if scene_len_override > 0 or action_len_override > 0:
        bucket_spec = BucketSpec(
            scene=(scene_len_override,) if scene_len_override > 0 else base_spec.scene,
            action=(action_len_override,) if action_len_override > 0 else base_spec.action,
        )
    else:
        bucket_spec = base_spec
    dataset = fixture.dataset(bucket_spec=bucket_spec)
    config = Rl6LiveConfig(
        model_arch=model_arch,
        train=Rl6TrainConfig(dataset_rows=16384, microbatch_rows=microbatch,
                             target_kl=0.0),
        device=device_name, seed=11, world_size=world_size, rank=rank,
        publish_dir=None, publish_every=1, sync_timing=True, threads=0,
        grad_accum_steps=grad_accum_steps, compile_model=compile_model,
        freeze_text_encoder=freeze_text_encoder,
        prefetch_workers=prefetch_workers,
        pin_memory=bool(pin_memory or device.type == "cuda"),
        tight_buckets=tight_buckets,
        short_scenes=short_scenes,
        action_bucket_8=action_bucket_8,
        compile_mode=compile_mode,
        advantage=Rl6AdvantageConfig(norm="by_combat", combat_end_kappa=0.5))
    trainer = Rl6LiveTrainer(config, vocabulary=fixture.vocabulary)
    indices = dataset.rank_indices(rank, world_size)
    measured_steps = max(1, steps)
    consumed_rows = microbatch * grad_accum_steps * (measured_steps + 1)
    row_reuse_factor = consumed_rows / max(1, fixture_rows)
    history: list[dict[str, Any]] = []
    wall_ms: list[float] = []

    def groups_at(offset: int) -> list[list[int]]:
        return [_slice_indices(indices, (offset * grad_accum_steps + micro) * microbatch,
                               microbatch)
                for micro in range(grad_accum_steps)]

    # Warm the ACTUAL timed shape before the first measured step.  This is the
    # R18 safeguard against a compiled router silently sending the real bucket
    # to eager because the generic warm-up list never contained it.
    warm_batch = dataset.batch(
        groups_at(0)[0], pin_memory=config.pin_memory,
        pinned_pool=trainer.pinned_pool)
    warm_scene_len = warm_batch.batch.scene_len
    warm_action_len = warm_batch.batch.action_len
    if compile_model and device.type == "cuda":
        trainer.warmup_compile(scene_buckets=(warm_scene_len,),
                               action_buckets=(warm_action_len,))
    if trainer.pinned_pool is not None:
        trainer.pinned_pool.release(warm_batch, device=device)
    prefetcher = (Rl6BatchPrefetcher(dataset, workers=prefetch_workers, maxsize=4,
                                     pin_memory=config.pin_memory,
                                     pinned_pool=trainer.pinned_pool)
                  if prefetch_workers else None)
    pending: list[Any] = (prefetcher.submit_many(groups_at(0))
                          if prefetcher is not None else [])
    last_prepared = None
    try:
        for step in range(measured_steps + 1):  # first step is a warm-up
            started = time.perf_counter()
            if pending:
                batches = prefetcher.collect(pending) if prefetcher is not None else []
                pending = []
            else:
                batches = [dataset.batch(
                    group, pin_memory=config.pin_memory,
                    pinned_pool=trainer.pinned_pool)
                    for group in groups_at(step)]
            last_prepared = batches[-1]
            if prefetcher is not None and step + 1 <= measured_steps:
                pending = prefetcher.submit_many(groups_at(step + 1))
            telemetry = trainer.step_ppo(batches)
            wall_ms.append((time.perf_counter() - started) * 1000.0)
            if step > 0:
                history.append(telemetry)
    finally:
        if prefetcher is not None:
            prefetcher.close()
    if last_prepared is None:  # pragma: no cover - microbatch >= 1 always
        raise Rl6RunnerError("rl6_benchmark_no_training_batch")
    if not history:
        history.append(telemetry)
    counted_rows = sum(int(entry["rows"]) for entry in history)
    global_counted_rows = _all_rank_rows(counted_rows, device)
    update_seconds = sum(float(entry["update_ms"]) for entry in history) / 1000.0
    step_with_h2d_seconds = sum(
        float(entry["update_ms"]) + float(entry.get("h2d_ms", 0.0))
        for entry in history) / 1000.0
    wall_seconds = sum(wall_ms[1:]) / 1000.0
    global_update_seconds = _all_rank_max_float(update_seconds, device)
    global_step_with_h2d_seconds = _all_rank_max_float(step_with_h2d_seconds, device)
    global_wall_seconds = _all_rank_max_float(wall_seconds, device)
    rows_per_second = counted_rows / update_seconds if update_seconds > 0 else 0.0
    global_rows_per_second = (global_counted_rows / global_update_seconds
                              if global_update_seconds > 0 else 0.0)
    step_with_h2d_global_rows_per_second = (
        global_counted_rows / global_step_with_h2d_seconds
        if global_step_with_h2d_seconds > 0 else 0.0)
    e2e_rows_per_second = counted_rows / wall_seconds if wall_seconds > 0 else 0.0
    e2e_global_rows_per_second = (global_counted_rows / global_wall_seconds
                                  if global_wall_seconds > 0 else 0.0)
    snapshot_started = time.perf_counter()
    checkpoint = trainer.snapshot()
    snapshot_ms = (time.perf_counter() - snapshot_started) * 1000.0
    publish_root = Path(tempfile.mkdtemp(prefix="rl6-bench-publish-"))
    publisher = Rl6WeightPublisher(publish_root, keep_recent=2)
    async_publish_ms = 0.0
    publish_started = time.perf_counter()
    try:
        publisher.publish(checkpoint)
        publish_ms = (time.perf_counter() - publish_started) * 1000.0
        if hasattr(publisher, "publish_weights_async"):
            async_started = time.perf_counter()
            publisher.publish_weights_async(
                policy_version=checkpoint.policy_version + 1,
                optimizer_step=checkpoint.optimizer_step + 1,
                total_rows=checkpoint.total_rows,
                model_state=trainer.module.state_dict(),
                metrics={},
                contract=trainer.contract,
            )
            async_publish_ms = (time.perf_counter() - async_started) * 1000.0
            publisher.flush_async()
            publisher.close()
    finally:
        # A checkpoint is ~100MB; the publish probe is measured and then freed so
        # repeated benchmark/test runs cannot fill the host temp volume.
        shutil.rmtree(publish_root, ignore_errors=True)
    model_bytes = int(analytical_parameter_count(trainer.model_config)) * 2
    scene_len = last_prepared.batch.scene_len
    action_len = last_prepared.batch.action_len
    rows_per_optimizer_step = max(1, int(optimizer_rows or microbatch * grad_accum_steps))
    training_bytes = _training_bytes_per_row(
        trainer.model_config, model_bytes, microbatch, scene_len, action_len,
        rows_per_optimizer_step=rows_per_optimizer_step)
    materialized_bytes = _materialized_attention_bytes_per_row(
        trainer.model_config, scene_len, action_len)
    computing_flops = shape_flops_per_row(
        model_arch, scene_len, action_len, forward_and_backward=True)
    exact_flops = measure_exact_matmul_flops_per_row(
        model_arch, scene_len, action_len)
    compiled_route_batches = sum(
        int(entry.get("compiled_route_batches", 0)) for entry in history)
    rare_route_batches = sum(
        int(entry.get("rare_route_batches", 0)) for entry in history)
    rare_route_rows = sum(
        int(entry.get("rare_route_rows", 0)) for entry in history)
    compile_requested = bool(compile_model)
    if not compile_requested:
        compiled_route_verified = True
        compiled_route_warning = None
    elif not trainer.compiled:
        compiled_route_verified = False
        compiled_route_warning = (
            "torch.compile was requested but is inactive on this device; the "
            "timed step ran eager")
    elif compiled_route_batches == 0:
        compiled_route_verified = False
        compiled_route_warning = (
            "SILENT EAGER FALLBACK: torch.compile is active but every timed "
            "microbatch took the rare/eager route (compiled_route_batches=0); "
            "the reported throughput is NOT compiled throughput")
    elif rare_route_batches > 0:
        compiled_route_verified = False
        compiled_route_warning = (
            f"PARTIAL EAGER FALLBACK: {rare_route_batches} timed microbatch(es) "
            f"took the rare/eager route alongside {compiled_route_batches} compiled "
            "microbatch(es)")
    else:
        compiled_route_verified = True
        compiled_route_warning = None
    compute_util = mfu_percent_at_shape(
        model_arch, global_rows_per_second, world_size, scene_len, action_len)
    evidence = _hbm_evidence(hbm_evidence, analytical_bytes_per_row=training_bytes)
    admitted_bytes = (float(evidence["dram_bytes_per_row"]) if evidence["admitted"]
                      else training_bytes)
    hbm_util = (100.0 * global_rows_per_second * admitted_bytes
                / (hbm_bytes_per_second * world_size))
    analytical_hbm_util = (100.0 * global_rows_per_second * training_bytes
                           / (hbm_bytes_per_second * world_size))
    analytical_hbm_deliverable_util = (
        100.0 * global_rows_per_second * training_bytes
        / (hbm_deliverable_bytes_per_second * world_size))
    breakdown = {
        "decode_ms": _mean([float(entry["decode_ms"]) for entry in history]),
        "h2d_ms": _mean([float(entry["h2d_ms"]) for entry in history]),
        "fwd_bwd_ms": _mean([float(entry["fwd_bwd_ms"]) for entry in history]),
        "allreduce_ms": _mean([float(entry["allreduce_ms"]) for entry in history]),
        "snapshot_ms": snapshot_ms,
        "publish_ms": publish_ms,
        "async_publish_ms": async_publish_ms,
        "opt_ms": _mean([float(entry["opt_ms"]) for entry in history]),
        "update_ms": _mean([float(entry["update_ms"]) for entry in history]),
        "pin_ms": _mean([float(entry.get("pin_ms", 0.0)) for entry in history]),
        "h2d_issue_ms": _mean([
            float(entry.get("h2d_issue_ms", 0.0)) for entry in history]),
        "gc_pause_ms": _mean([
            float(entry.get("gc_pause_ms", 0.0)) for entry in history]),
        "producer_wait_ms": _mean([
            float(entry.get("producer_wait_ms", 0.0)) for entry in history]),
        "wall_ms": _mean(wall_ms[1:]),
    }
    dataset.close()
    trainer.close()
    return {
        "gate": "ddp" if world_size > 1 else "train",
        "device": device_name,
        "projected_hardware": current_hardware().name,
        "model_arch": model_arch,
        "tight_buckets": bool(tight_buckets),
        "short_scenes": bool(short_scenes),
        "action_bucket_8": bool(action_bucket_8),
        "compile_mode": str(compile_mode),
        "world_size": world_size,
        "rank": rank,
        "ddp_active": bool(trainer.ddp is not None),
        "bf16_allreduce_active": bool(trainer.bf16_allreduce_active),
        "ddp_requested": bool(ddp_requested),
        "rows": global_counted_rows,
        "fixture_rows": fixture_rows,
        "row_reuse_factor": round(row_reuse_factor, 4),
        "rows_per_rank": counted_rows,
        "counted_rows": counted_rows,
        "global_counted_rows": global_counted_rows,
        "measured_steps": len(history),
        "microbatch_rows": microbatch,
        "grad_accum_steps": grad_accum_steps,
        "rows_per_optimizer_step": microbatch * grad_accum_steps,
        "compiled": bool(trainer.compiled),
        "compiled_route_batches": int(compiled_route_batches),
        "rare_route_batches": int(rare_route_batches),
        "rare_route_rows": int(rare_route_rows),
        "compiled_route_verified": bool(compiled_route_verified),
        "compiled_route_warning": compiled_route_warning,
        "compile_requested": bool(compile_requested),
        "freeze_text_encoder": bool(freeze_text_encoder),
        "prefetch_workers": int(prefetch_workers),
        "per_rank_rows_per_second": rows_per_second,
        "global_rows_per_second": global_rows_per_second,
        "rows_per_second": global_rows_per_second,
        "rows_per_hour": global_rows_per_second * 3600.0,
        "update_only_rows_per_hour": global_rows_per_second * 3600.0,
        "step_with_h2d_rows_per_hour": step_with_h2d_global_rows_per_second * 3600.0,
        "per_rank_rows_per_hour": rows_per_second * 3600.0,
        "e2e_rows_per_second": e2e_global_rows_per_second,
        "e2e_rows_per_hour": e2e_global_rows_per_second * 3600.0,
        "e2e_per_rank_rows_per_second": e2e_rows_per_second,
        "mfu_pct": compute_util,
        "e2e_mfu_pct": mfu_percent_at_shape(
            model_arch, e2e_global_rows_per_second, world_size, scene_len, action_len),
        "hbm_util_pct": hbm_util,
        "analytical_hbm_util_pct": analytical_hbm_util,
        "analytical_hbm_deliverable_util_pct": analytical_hbm_deliverable_util,
        "tightest_util_pct": max(compute_util, hbm_util),
        "evidence_kind": ("measured_cuda" if device.type == "cuda"
                          else "synthetic_cpu_projection"),
        "hbm_evidence": evidence,
        "admitted_bytes_per_row": admitted_bytes,
        "computing_flops_per_row": computing_flops,
        "computing_flops_scope": "analytic_3x_forward_not_measured_cuda_backward",
        **exact_flops,
        "exact_matmul_flops_scope": "cpu_forward_structural_only",
        "optimizer_rows_per_step": rows_per_optimizer_step,
        "step_ms_median": statistics.median(float(entry["update_ms"]) for entry in history),
        "step_with_h2d_ms_median": statistics.median(
            float(entry["update_ms"]) + float(entry.get("h2d_ms", 0.0))
            for entry in history),
        "e2e_wall_ms_median": (statistics.median(wall_ms[1:])
                               if len(wall_ms) > 1 else wall_ms[0]),
        "step_breakdown_ms": breakdown,
        "training_bytes_per_row": training_bytes,
        "materialized_attention_bytes_per_row": materialized_bytes,
        "model_bytes": model_bytes,
        "scene_len": scene_len,
        "action_len": action_len,
        "last_telemetry": history[-1],
        "target_roofline_pct": target_pct,
        "gap_to_target_pct": target_pct - max(compute_util, hbm_util),
        "passed": bool(device.type == "cuda"
                       and max(compute_util, hbm_util) >= target_pct
                       and compiled_route_verified),
        "fixture_root": str(fixture_root),
    }


def _bound_capacity_rows_per_second(name: str, *, inference: dict[str, Any],
                                    training: dict[str, Any], profile: dict[str, Any],
                                    env_core_ms: float | None = None,
                                    env_cores: float | None = None
                                    ) -> float:
    """Rows/s at 100% of one hardware bound for the whole ``1i+2t`` system."""
    train_cards = 2.0  # the audit layout is 1 inference + 2 training cards
    if name == "compute":
        inference_flops = float(inference.get("computing_flops_per_row")
                                or rl6_flops_per_row(
                                    inference["model_arch"], forward_and_backward=False))
        training_flops = float(training.get("computing_flops_per_row")
                               or rl6_flops_per_row(
                                   training["model_arch"], forward_and_backward=True))
        inference_capacity = current_hardware().bf16_tflops * 1e12 / inference_flops
        training_capacity = train_cards * current_hardware().bf16_tflops * 1e12 / training_flops
        return min(inference_capacity, training_capacity)
    if name == "hbm":
        hbm_bw = float(current_hardware().hbm_peak)
        inference_capacity = (hbm_bw
                              / max(1.0, float(inference["admitted_bytes_per_row"])))
        training_capacity = (train_cards * hbm_bw
                             / max(1.0, float(training["admitted_bytes_per_row"])))
        return min(inference_capacity, training_capacity)
    if name == "ethernet":
        wire_bytes = float(profile.get("wire_bytes_per_row", 0.0))
        if wire_bytes <= 0:
            wire_bytes = float(inference.get("wire_bytes_per_row", 0.0))
        if wire_bytes <= 0:
            wire_bytes = 4096.0  # conservative page row with padding
        return TEN_GIGABIT_BYTES_PER_S / wire_bytes
    if name == "env_cpu":
        core_ms = (float(env_core_ms) if env_core_ms is not None
                   else float(profile.get("target_env_core_ms",
                                          DEFAULT_TARGET_ENV_CORE_MS)))
        cores = (float(env_cores) if env_cores is not None
                 else float(profile.get("env_cores", DEFAULT_ENV_CORES)))
        return cores / max(1e-9, core_ms / 1000.0)
    raise Rl6RunnerError("rl6_benchmark_unknown_bound", name)


def _recommendations(tightest: str, gap: float, passed: bool,
                     admitted: bool = True, *, starvation: dict[str, Any] | None = None,
                     reference_cleared: bool = True,
                     reference_rows_per_hour: float = DEFAULT_REFERENCE_ROWS_PER_HOUR
                     ) -> list[str]:
    actions = {
        "compute": [
            ("raise MFU: 256-row packed microbatches, bucketed CUDA graphs, BF16 "
            "trunk and FlashAttention-2 heads"),
            ("if compute stays the bound, run the MFast-192 fallback: same head, "
            "42% fewer fwd+bwd FLOPs per row"),
        ],
        "hbm": [
            ("cut activation traffic: keep the 128/192/256 scene buckets, reuse "
            "static graph buffers and avoid re-materialising attention scores"),
            ("raise the microbatch only while HBM headroom remains; a larger batch "
            "amortises parameter traffic"),
        ],
        "ethernet": [
            ("keep page-local ingestion (no remote-prep JSON round trip), compress "
            "page batches and publish weights once per version"),
            ("co-locate the prepare/verify path with the learner so a row crosses "
            "10GbE once, not twice"),
        ],
        "env_cpu": [
            ("drive core-ms/request below the 5.0 ms budget (native memo on, "
            "projection work amortised, fewer encoder processes per decision)"),
            ("raise the env core budget only when the measured core-ms is already "
            "at the budget: capacity is cores / core-ms, never a free multiplier"),
        ],
    }
    alias = {"gpu_compute_mfu_pct": "compute", "gpu_hbm_ncu_util_pct": "hbm",
             "nic_10gbe_util_pct": "ethernet"}
    key = alias.get(tightest, tightest if tightest in actions else "compute")
    out = list(actions[key])
    if not admitted:
        out.insert(0, "projected-only report: collect measured concurrent 1i+2t "
                      "committed rows/s, /proc env core-ms, /sys/class/net NIC "
                      "bytes, multi-rank training rows/s and Nsight Compute DRAM "
                      "counters before claiming the Roofline gate")
    elif starvation is not None and starvation.get("additional_fast_cores_ceil") is not None:
        extra = starvation.get("additional_fast_cores_ceil")
        target_ms = starvation.get("target_env_core_ms_at_current_cores")
        measured = starvation.get("measured_env_cores")
        out.insert(0, (
            "CPU_STARVING_GPU: env_cpu is at "
            f"{starvation.get('env_cpu_util_pct', 0.0):.1f}% while the hardware "
            f"Roofline is at {starvation.get('hardware_roofline_util_pct', 0.0):.1f}%; "
            f"add {extra} fast cores (current {measured}) or drive env_core_ms to "
            f"{target_ms:.3f} ms at the current cores to feed the GPUs to >= 80%"))
        out.append("env_cpu saturation is never a hardware Roofline pass: the gate "
                   "only accepts GPU Compute MFU, ncu HBM or the real 10GbE NIC")
    elif passed:
        out.insert(0, ">= 80% Roofline reached; continue while high ROI and keep "
                      "re-auditing, because the next bound moves once this one clears")
    elif not reference_cleared:
        out.insert(0, f"the measured system rate is below the {reference_rows_per_hour:,.0f} "
                      "rows/h admission floor; a bounded benchmark of one card cannot "
                      "stand in for a concurrent 1i+2t run")
    else:
        out.insert(0, f"close the {gap:.1f}-point gap on the {key} bound first; "
                      "the other bounds have more headroom and raising them will not move "
                      "the system rate")
    return out


def _hardware_sources(inference: dict[str, Any], training: dict[str, Any],
                      hbm_counters: bool, nic_measured: bool) -> dict[str, bool]:
    return {
        "compute": (inference.get("evidence_kind") == "measured_cuda"
                    or training.get("evidence_kind") == "measured_cuda"),
        "hbm": hbm_counters,
        "nic": nic_measured,
    }


def _starvation_diagnostics(*, env_cpu_util_pct: float | None,
                           hardware_roofline_util_pct: float | None,
                           target: float, env_core_ms: float | None,
                           env_cores: float | None,
                           hardware_capacity_rows_per_second: float | None,
                           eligible: bool = True
                           ) -> dict[str, Any]:
    """Exact CPU supply needed to feed the GPUs to the hard target.

    With ``env_core_ms`` fixed, capacity is ``cores / (core_ms / 1000)``.  The
    rate that puts the tightest hardware bound at ``target`` is
    ``target/100 * hardware_capacity``; the cores that rate needs are therefore
    ``target_rate * core_ms / 1000``.  The reported target core-ms is the value
    that would let the *current* core supply feed that rate.

    ``eligible`` is false for every report that is not an admitted measured
    concurrent system run: a projected/isolated gate number (or partial
    coverage sample) must never turn into a core-addition recommendation.
    """
    detected = bool(
        eligible
        and env_cpu_util_pct is not None
        and hardware_roofline_util_pct is not None
        and env_cpu_util_pct >= target
        and hardware_roofline_util_pct < target)
    out: dict[str, Any] = {
        "detected": detected,
        "eligible": bool(eligible),
        "env_cpu_util_pct": env_cpu_util_pct,
        "hardware_roofline_util_pct": hardware_roofline_util_pct,
        "measured_env_cores": env_cores,
        "measured_env_core_ms": env_core_ms,
        "target_hardware_roofline_pct": target,
        "target_system_rows_per_hour": None,
        "required_fast_cores": None,
        "additional_fast_cores": None,
        "additional_fast_cores_ceil": None,
        "target_env_core_ms_at_current_cores": None,
        "note": (
            ("env_cpu is a supply diagnostic; only GPU Compute MFU, ncu HBM "
             "and the real 10GbE NIC count as hardware Roofline")
            if eligible else
            ("suppressed: core-addition advice requires an admitted measured "
             "concurrent 1i+2t run; projected/partial rates are not used for "
             "supply sizing")),
    }
    if not detected or env_core_ms is None or not env_cores \
            or not hardware_capacity_rows_per_second:
        return out
    target_rate = (target / 100.0) * hardware_capacity_rows_per_second
    required = target_rate * env_core_ms / 1000.0
    out["target_system_rows_per_hour"] = target_rate * 3600.0
    out["required_fast_cores"] = required
    out["additional_fast_cores"] = max(0.0, required - env_cores)
    out["additional_fast_cores_ceil"] = max(
        0, math.ceil(required - env_cores - 1e-9))
    out["target_env_core_ms_at_current_cores"] = (
        1000.0 * env_cores / target_rate if target_rate > 0 else None)
    return out


def run_system_gate(*, inference: dict[str, Any], training: dict[str, Any],
                    profile: dict[str, Any],
                    evidence: dict[str, Any] | None = None,
                    ncu_unavailable_reason: str | None = None,
                    operator_floor: dict[str, Any] | None = None
                    ) -> dict[str, Any]:
    """Gate 3: the ``1i+2t`` hardware Roofline audit and CPU supply diagnostics.

    ``passed=True`` needs all of:

    1. ``evidence_kind == "measured_concurrent_1i2t"`` with a real
       successful-optimizer-TD row count in the exact window (plus the
       independent CommitAck delivered count), ``/proc`` worker ``env_core_ms``
       and measured worker cores, steady ``/proc`` sampling coverage >= 0.99
       when coverage fields are present, real ``/sys/class/net`` NIC counters,
       a real multi-rank DDP training measurement and measured Nsight Compute
       DRAM counters from both gates;
    2. ``hardware_roofline_util_pct = max(gpu_compute_mfu_pct,
       gpu_hbm_ncu_util_pct, nic_10gbe_util_pct) >= 80`` -- Env CPU can never
       satisfy the hardware gate, it is reported only as a supply diagnostic;
    3. ``system_rows_per_hour = successful_optimizer_td_rows / window_seconds
       * 3600 >= reference_rows_per_hour`` (100M), so a starved/broken setup
       that happens to reach 80% of one bound, or a high CommitAck rate with
       KL-skipped/failed optimizer steps, is refused.

    ``system_rows_per_hour`` is derived from successful optimizer TD rows in
    the evidence window whenever those fields exist; without them it is
    ``None`` (never the isolated Gate 1/Gate 2 small-bucket rate).  The isolated
    gate estimate is always reported separately as
    ``projected_system_rows_per_hour``.  Measured ``env_core_ms`` / measured
    worker cores are the CPU denominator whenever present; profile targets are
    only a labelled projection.  Core-addition advice is emitted only for an
    admitted run (``eligible`` starvation diagnostics).

    Honest ``ERR_NVGPUCTRPERM``: Friday's cluster policy denies non-admin Nsight
    Compute hardware counters.  An explicit ``unavailable_reason`` of
    ``ERR_NVGPUCTRPERM`` (argument or system-evidence field) records
    ``hbm_evidence = {"kind": "ncu_unavailable_cluster_perm", "admitted": False}``,
    keeps ``gpu_hbm_ncu_util_pct = None`` (no fabricated HBM percentage) and
    waives the counter requirement, so the gate can still be admitted on the
    remaining *measured* hard requirements (real concurrent 1i+2t, no CPU
    starvation, Compute MFU / NIC >= 80%, >= 100M successful TD rows/h).  An
    omitted ``ncu`` block without a reason still refuses with
    ``HBM_COUNTERS_REQUIRED``.

    When Env CPU is at/above the target while the hardware Roofline is below it
    on an admitted run, the verdict is ``CPU_STARVING_GPU`` and the exact
    additional fast cores (or the target ``env_core_ms`` at the current cores)
    are reported; projected/partial-coverage reports never trigger that advice.

    With ``ERR_NVGPUCTRPERM`` and an on-device ``--operator-floor`` measurement,
    ``operator_floor_util_pct = 100 * system_rows_per_hour /
    two_card_floor_rows_per_hour`` joins the measured hardware Roofline
    (source ``measured_operator_floor_cuda``).  That is the honest 80% ruler
    when ncu counters are denied; without the flag the previous behaviour is
    byte-for-byte unchanged.
    """
    target = float(profile.get("target_roofline_pct", DEFAULT_TARGET_ROOFLINE_PCT))
    reference = float(profile.get("reference_rows_per_hour",
                                  DEFAULT_REFERENCE_ROWS_PER_HOUR))
    world = max(1, int(training["world_size"]))
    inference_per_second = float(inference["rows_per_second"])
    training_per_second = float(training["rows_per_hour"]) / 3600.0 * (2.0 / world)
    supplied = evidence or {}
    evidence_kind = str(supplied.get("kind", "projected"))
    reason = (str(ncu_unavailable_reason).strip() if ncu_unavailable_reason
              else "")
    if not reason:
        for key in ("ncu_unavailable_reason", "unavailable_reason"):
            value = supplied.get(key)
            if isinstance(value, str) and value.strip():
                reason = value.strip()
                break
    permission_blocked = reason.upper() == "ERR_NVGPUCTRPERM"
    nic_peak = _required_number(supplied.get("nic_peak_dir_bytes_per_s"))
    if nic_peak is None:
        nic_peak = _required_number(supplied.get("ethernet_bytes_per_second"))
    nic_source = str(supplied.get("nic_counter_source") or "").lower()
    nic_counters = bool(nic_peak is not None
                        and nic_source in ("sysfs", "sysfs_delta", "sys/class/net"))
    env_cpu_source = str(supplied.get("env_cpu_source") or "").lower()
    env_cpu_counters = bool(
        _required_number(supplied.get("env_core_ms")) is not None
        and env_cpu_source in ("proc_stat", "proc_stat_worker_cpu", "/proc", "proc"))
    coverage = _sampling_coverage(supplied)
    # The reference denominator is the successful optimizer-step TD row count;
    # CommitAck is an independent denominator and never the system numerator.
    required = ("successful_optimizer_td_rows", "window_seconds",
                "commit_ack_delivered", "env_core_ms",
                "nic_peak_dir_bytes_per_s", "training_rows_per_second")
    measured = {name: _required_number(supplied.get(name)) for name in required}
    if measured["nic_peak_dir_bytes_per_s"] is None and nic_counters:
        measured["nic_peak_dir_bytes_per_s"] = nic_peak
    missing = [name for name, value in measured.items() if value is None]
    if not nic_counters and "nic_peak_dir_bytes_per_s" not in missing:
        missing.append("nic_peak_dir_bytes_per_s (real /sys/class/net counters)")
    if not env_cpu_counters and "env_core_ms" not in missing:
        missing.append("env_core_ms (real /proc worker CPU)")
    multi_rank_training = bool(world > 1 and training.get("ddp_active"))
    gpu_measured = bool(
        inference.get("evidence_kind") == "measured_cuda"
        and training.get("evidence_kind") == "measured_cuda")
    hbm_counters = bool(
        inference.get("hbm_evidence", {}).get("admitted")
        and training.get("hbm_evidence", {}).get("admitted"))
    hbm_waived = bool(permission_blocked and not hbm_counters)
    # An honest on-device operator floor is the second-best physical ruler when
    # ncu hardware counters are denied.  Only a CUDA-measured floor counts, and
    # only in the same ERR_NVGPUCTRPERM path: without the waiver the analytical
    # Compute/NIC bounds already own the verdict.
    floor = operator_floor if isinstance(operator_floor, dict) else None
    floor_device = str((floor or {}).get("device") or "").lower()
    floor_two_card_rows = _required_number(
        (floor or {}).get("two_card_floor_rows_per_hour"))
    floor_measured_step = _required_number((floor or {}).get("measured_step_ms"))
    operator_floor_measured = bool(
        permission_blocked and not hbm_counters and hbm_waived
        and floor_device.startswith("cuda")
        and floor_two_card_rows is not None
        and floor_measured_step is not None)
    operator_floor_rate = (floor_two_card_rows / 3600.0
                           if operator_floor_measured and floor_two_card_rows
                           else None)
    if hbm_counters:
        hbm_evidence: dict[str, Any] = {
            "kind": "measured_ncu_dram",
            "admitted": True,
            "source": "inference_and_training_gate",
        }
    elif permission_blocked:
        hbm_evidence = {
            "kind": "ncu_unavailable_cluster_perm",
            "admitted": False,
            "unavailable_reason": "ERR_NVGPUCTRPERM",
            "metrics": ["dram__bytes_read.sum", "dram__bytes_write.sum"],
            "note": ("the cluster denies non-admin Nsight Compute hardware counters; "
                     "no HBM percentage is fabricated and the Compute/NIC bounds "
                     "must carry the measured Roofline"),
        }
    else:
        hbm_evidence = {
            "kind": "analytical_estimate",
            "admitted": False,
            "unavailable_reason": reason or None,
            "analytical_bytes_per_row": _required_number(
                training.get("admitted_bytes_per_row")),
        }
    admitted = (evidence_kind == "measured_concurrent_1i2t"
                and not missing and multi_rank_training and gpu_measured
                and coverage["ok"] is not False)
    reasons: list[str] = []
    if evidence_kind != "measured_concurrent_1i2t":
        reasons.append("evidence_kind is not measured_concurrent_1i2t")
    if coverage["ok"] is False:
        reasons.extend(coverage["reasons"])
    reasons += [f"missing measured {name}" for name in missing]
    if not multi_rank_training:
        reasons.append("training gate did not measure a real multi-rank run")
    if not gpu_measured:
        reasons.append("GPU gates were not measured on CUDA")
    if not hbm_counters and not hbm_waived:
        reasons.append("Nsight Compute DRAM counters are missing")
    if not env_cpu_counters:
        reasons.append("env_core_ms was not measured from /proc worker CPU")
    if not nic_counters:
        reasons.append("NIC bytes were not measured from /sys/class/net counters")
    commit_ack_delivered = None
    commit_ack_per_second = None
    commit_ack_rows_per_hour = None
    successful_td_rows = None
    successful_td_per_second = None
    td_conversion_ratio = None
    # Both rates are derived, never accepted as hand-entered evidence:
    #   successful TD rows/h = successful_optimizer_td_rows / window_seconds * 3600
    #   CommitAck/s          = commit_ack_delivered / window_seconds
    # The two denominators are independent, and the conversion ratio is explicit.
    successful_td_rows = (round(float(measured["successful_optimizer_td_rows"]))
                          if measured["successful_optimizer_td_rows"] is not None
                          else None)
    commit_ack_delivered = (round(float(measured["commit_ack_delivered"]))
                            if measured["commit_ack_delivered"] is not None
                            else None)
    window_seconds = measured["window_seconds"]
    if successful_td_rows is not None and window_seconds:
        successful_td_per_second = float(successful_td_rows) / window_seconds
    else:
        successful_td_per_second = None
    if commit_ack_delivered is not None and window_seconds:
        commit_ack_per_second = float(commit_ack_delivered) / window_seconds
        commit_ack_rows_per_hour = commit_ack_per_second * 3600.0
    else:
        commit_ack_per_second = None
        commit_ack_rows_per_hour = None
    td_conversion_ratio = (float(successful_td_rows) / commit_ack_delivered
                           if successful_td_rows is not None
                           and commit_ack_delivered else None)
    ppo_epochs = max(1, int(supplied.get("ppo_epochs")
                            or profile.get("ppo_epochs") or 1))
    projected_system_per_second = min(inference_per_second, training_per_second)
    projected_system_per_hour = projected_system_per_second * 3600.0
    legacy_cpu_projection = bool(
        evidence is None
        and inference.get("evidence_kind") == "synthetic_cpu_projection"
        and training.get("evidence_kind") == "synthetic_cpu_projection")
    if profile.get("hardware"):
        audit = supplied.get("native_accounting") or {}
        if (audit.get("hardware") != profile["hardware"]
                or audit.get("memory_ok") is not True
                or (audit.get("rows") or {}).get("success") != successful_td_rows):
            admitted = False
            reasons.append("missing device, memory margin or reconciled training rows")
    if admitted:
        assert successful_td_per_second is not None
        if successful_td_rows > ppo_epochs * commit_ack_delivered:
            admitted = False
            reasons.append("successful optimizer TD rows exceed CommitAck delivered")
        ethernet_measured = float(measured["nic_peak_dir_bytes_per_s"] or 0.0)
        wire_bytes = float(profile.get("wire_bytes_per_row")
                           or inference.get("wire_bytes_per_row", 0.0) or 4096.0)
        if ethernet_measured + 1e-9 < commit_ack_per_second * wire_bytes:
            admitted = False
            reasons.append("measured NIC bytes/s is below the claimed CommitAck rate")
    else:
        ethernet_measured = None
    # Only a real system evidence count (successful optimizer TD rows in the
    # exact window) may populate system throughput.  The isolated Gate 1/Gate 2
    # small-bucket rates are a projection, never a system measurement; legacy
    # all-CPU dry-run projections keep the old numeric field for compatibility
    # and are explicitly labelled projected.
    if successful_td_per_second is not None:
        system_per_second = successful_td_per_second
        system_rate_source = (
            "measured_successful_optimizer_td_rows" if admitted
            else "measured_successful_optimizer_td_rows_not_admitted")
        system_rate_measured = True
    elif legacy_cpu_projection:
        system_per_second = projected_system_per_second
        system_rate_source = "projected_isolated_gate_rates"
        system_rate_measured = False
    else:
        system_per_second = None
        system_rate_source = "unmeasured"
        system_rate_measured = False
    system_per_hour = (system_per_second * 3600.0
                       if system_per_second is not None else None)
    operator_floor_util_pct = (
        100.0 * system_per_hour / floor_two_card_rows
        if (admitted and operator_floor_measured and floor_two_card_rows
            and system_per_hour is not None)
        else None)
    env_core_ms = measured["env_core_ms"]
    evidence_env_cores = _required_number(supplied.get("env_cores"))
    measured_env_cores = evidence_env_cores
    if measured_env_cores is None:
        measured_env_cores = _required_number(profile.get("env_cores"))
    # Never substitute a profile target for a measured /proc denominator: use
    # the measured /proc core-ms and measured worker cores whenever present;
    # only a pure projection (no measured /proc fields) falls back to the
    # profile target and labels its source as profile_target.
    capacity_env_core_ms = env_core_ms if env_cpu_counters else None
    capacity_env_cores = (evidence_env_cores
                          if (env_cpu_counters and evidence_env_cores is not None)
                          else None)
    capacities = {
        name: _bound_capacity_rows_per_second(
            name, inference=inference, training=training, profile=profile,
            env_core_ms=capacity_env_core_ms, env_cores=capacity_env_cores)
        for name in ("compute", "hbm", "ethernet", "env_cpu")
    }
    sources = {
        "compute": ("measured_bucket_flops"
                    if inference.get("evidence_kind") == "measured_cuda"
                    or training.get("evidence_kind") == "measured_cuda"
                    else "synthetic_cpu_projection"),
        "hbm": "measured_ncu_dram" if hbm_counters else "analytical_estimate",
        "ethernet": ("measured_10gbe_sysfs" if nic_counters and admitted
                     else "nominal_10gbe"),
        "env_cpu": ("measured_env_core_ms" if env_cpu_counters and admitted
                    else ("measured_env_core_ms_unadmitted"
                          if env_cpu_counters and env_core_ms is not None
                          else "profile_target")),
    }
    analysis_per_second = (system_per_second if system_per_second is not None
                           else projected_system_per_second)
    bounds = {
        name: {
            "capacity_rows_per_second": capacity,
            "capacity_rows_per_hour": capacity * 3600.0,
            "util_pct": (100.0 * analysis_per_second / capacity
                         if capacity > 0 else 0.0),
            "target_80_rows_per_hour": 0.8 * capacity * 3600.0,
            "evidence": sources[name],
            "hardware": name in ("compute", "hbm", "ethernet"),
            "rate_basis": (system_rate_source if system_rate_measured
                           else "projected_isolated_gate_rates"),
            "measured": bool(admitted),
        }
        for name, capacity in capacities.items()
    }
    measured_nic_util = (100.0 * float(nic_peak) / TEN_GIGABIT_BYTES_PER_S
                         if nic_peak is not None else None)
    if ethernet_measured is not None:
        bounds["ethernet"]["measured_bytes_per_second"] = ethernet_measured
        bounds["ethernet"]["measured_util_pct"] = measured_nic_util
        # The real NIC counter is the hardware bound: system rate / nominal
        # wire capacity is only the projected fallback.
        if measured_nic_util is not None:
            bounds["ethernet"]["util_pct"] = measured_nic_util
    raw_env_cpu_util = float(bounds["env_cpu"]["util_pct"])
    env_cpu_denominator_measured = bool(
        env_cpu_counters and evidence_env_cores is not None)
    env_cpu_util_measured = bool(
        admitted or (system_rate_measured and env_cpu_denominator_measured))
    keep_env_cpu_bound_util = bool(
        admitted or legacy_cpu_projection
        or (system_rate_measured and env_cpu_denominator_measured))
    if not keep_env_cpu_bound_util:
        # Neither an admitted run nor measured /proc + measured system rate:
        # keep the profile-target number in the projected field only, so it is
        # never read as a measured supply denominator or used for core sizing.
        bounds["env_cpu"]["projected_util_pct"] = raw_env_cpu_util
        bounds["env_cpu"]["util_pct"] = None
    util_candidates = {
        name: bounds[name]["util_pct"] for name in bounds
        if bounds[name]["util_pct"] is not None}
    tightest = (max(util_candidates, key=lambda name: util_candidates[name])
                if util_candidates else "none")
    tightest_util = float(util_candidates.get(tightest, 0.0))
    env_cpu_util = raw_env_cpu_util
    gpu_compute_mfu = float(bounds["compute"]["util_pct"])
    gpu_hbm_ncu = float(bounds["hbm"]["util_pct"]) if hbm_counters else None
    hbm_peak_bw = float(current_hardware().hbm_peak)
    hbm_deliverable_bw = float(current_hardware().hbm_copy or current_hardware().hbm_peak)
    physical_hbm_analytical = float(bounds["hbm"]["util_pct"])
    physical_hbm_deliverable = (
        physical_hbm_analytical * (hbm_peak_bw / hbm_deliverable_bw)
        if hbm_deliverable_bw > 0 else physical_hbm_analytical)
    nic_util = measured_nic_util if nic_counters else None
    physical_roofline_peak = max(
        gpu_compute_mfu, physical_hbm_analytical, nic_util or 0.0)
    physical_roofline_deliverable = max(
        gpu_compute_mfu, physical_hbm_deliverable, nic_util or 0.0)
    physical_capacity_peak = min(
        capacities["compute"], capacities["hbm"], capacities["ethernet"])
    physical_capacity_deliverable = min(
        capacities["compute"],
        capacities["hbm"] * (hbm_deliverable_bw / hbm_peak_bw)
        if hbm_peak_bw > 0 else capacities["hbm"],
        capacities["ethernet"])
    hardware_values = {
        "gpu_compute_mfu_pct": gpu_compute_mfu,
        "gpu_hbm_ncu_util_pct": gpu_hbm_ncu,
        "nic_10gbe_util_pct": nic_util,
    }
    if operator_floor_util_pct is not None:
        hardware_values["operator_floor_pct"] = operator_floor_util_pct
    available_hardware = {name: value for name, value in hardware_values.items()
                          if value is not None}
    measured_hardware = _hardware_sources(
        inference, training, hbm_counters,
        bool(nic_counters and admitted))
    measured_hardware["operator_floor"] = bool(operator_floor_util_pct is not None)
    # Only a measured hardware bound may satisfy the pass, but the audit still
    # reports the projected compute utilization so a starved run is diagnosable.
    hardware_roofline = max(available_hardware.values()) if available_hardware else 0.0
    hardware_tightest = max(available_hardware,
                            key=lambda name: available_hardware[name])
    hardware_roofline_measured = bool(
        admitted and measured_hardware.get(hardware_tightest, False))
    hardware_roofline_source = (
        "measured_concurrent_1i2t" if admitted else
        ("measured_evidence_not_admitted" if system_rate_measured
         else "projected_isolated_gate_rates"))
    hardware_capacity = min(
        capacities["compute"],
        capacities["hbm"] if hbm_counters else capacities["compute"],
        capacities["ethernet"],
        operator_floor_rate if operator_floor_rate is not None else float("inf"),
    )
    env_core_ms_for_diag = env_core_ms
    starvation = _starvation_diagnostics(
        env_cpu_util_pct=env_cpu_util if admitted else None,
        hardware_roofline_util_pct=hardware_roofline if admitted else None,
        target=target, env_core_ms=env_core_ms_for_diag if admitted else None,
        env_cores=measured_env_cores if admitted else None,
        hardware_capacity_rows_per_second=hardware_capacity if admitted else None,
        eligible=admitted)
    reference_cleared = bool(
        admitted and system_per_hour is not None and system_per_hour >= reference)
    if not admitted:
        verdict = "PROJECTED_ONLY_NOT_ADMITTED"
    elif starvation["detected"]:
        verdict = "CPU_STARVING_GPU"
    elif not hbm_counters and not hbm_waived:
        verdict = "HBM_COUNTERS_REQUIRED"
    elif hardware_roofline < target:
        verdict = "MEASURED_BELOW_TARGET"
    elif not reference_cleared:
        verdict = "REFERENCE_BASELINE_NOT_CLEARED"
    else:
        verdict = "ADMITTED"
    passed = bool(verdict == "ADMITTED")
    gap = target - hardware_roofline
    ordered = sorted(
        bounds,
        key=lambda name: (bounds[name]["util_pct"]
                          if bounds[name]["util_pct"] is not None else -1.0),
        reverse=True)
    headroom = [
        {
            "bound": name,
            "util_pct": bounds[name]["util_pct"],
            "hardware": bounds[name]["hardware"],
            "headroom_rows_per_hour_at_80pct": bounds[name]["target_80_rows_per_hour"],
            "headroom_factor_over_current": (
                bounds[name]["target_80_rows_per_hour"] / system_per_hour
                if system_per_hour is not None and system_per_hour > 0 else 0.0),
        }
        for name in ordered
    ]
    continue_past = bool(profile.get("continue_past_80_if_high_roi", True))
    return {
        "gate": "roofline_1i2t",
        "layout": "1i+2t",
        "inference_cards": 1,
        "training_cards": 2,
        "model_arch": inference["model_arch"],
        "fallback_model_arch": profile.get("fallback_model", "mfast_192"),
        "system_rows_per_second": system_per_second,
        "system_rows_per_hour": system_per_hour,
        "system_rows_per_hour_measured": bool(system_rate_measured),
        "system_rows_per_hour_admitted": bool(admitted),
        "system_rows_per_hour_source": system_rate_source,
        "projected_system_rows_per_second": projected_system_per_second,
        "projected_system_rows_per_hour": projected_system_per_hour,
        "projected_source": (
            "min(inference gate rows/s, training gate two-card rows/s) "
            "isolated projection; never an admitted system measurement"),
        "window_seconds": window_seconds,
        "successful_optimizer_td_rows": successful_td_rows,
        "successful_optimizer_td_rows_per_second": successful_td_per_second,
        "successful_optimizer_td_rows_per_hour": (
            successful_td_per_second * 3600.0
            if successful_td_per_second is not None else None),
        "commit_ack_delivered": commit_ack_delivered,
        "commit_ack_per_s": commit_ack_per_second,
        "commit_ack_rows_per_hour": commit_ack_rows_per_hour,
        "td_conversion_ratio": td_conversion_ratio,
        "inference_rows_per_hour": inference["rows_per_hour"],
        "training_rows_per_hour_two_cards": (
            float(measured["training_rows_per_second"]) * 3600.0
            if admitted and measured["training_rows_per_second"] is not None
            else training["rows_per_hour"] * (2.0 / world)),
        "training_rows_per_hour_two_cards_source": (
            "measured_training_rows_per_second" if admitted
            else "projected_two_card_from_training_gate"),
        "evidence_kind": evidence_kind,
        "verdict": verdict,
        "hbm_evidence": hbm_evidence,
        "ncu_unavailable_reason": reason or None,
        "ncu_counters_waived": hbm_waived,
        "admission": {
            "evidence_kind": evidence_kind,
            "admitted": admitted,
            "required": list(required),
            "missing": missing,
            "multi_rank_training": multi_rank_training,
            "gpu_measured": gpu_measured,
            "hbm_counters": hbm_counters,
            "hbm_counters_waived": hbm_waived,
            "ncu_unavailable_reason": reason or None,
            "env_cpu_counters": env_cpu_counters,
            "nic_counters": nic_counters,
            "env_coverage_ratio": coverage["ratio"],
            "env_coverage_complete": coverage["complete"],
            "env_coverage_ok": coverage["ok"],
            "env_coverage_min_ratio": coverage["min_ratio"],
            "env_coverage_reasons": list(coverage["reasons"]),
            "system_rate_measured": bool(system_rate_measured),
            "system_rate_admitted": bool(admitted),
            "system_rate_source": system_rate_source,
            "hardware_sources": {name: bool(value) for name, value in measured_hardware.items()},
            "reasons": reasons,
            "note": ("a projected or isolated single-rank run, partial /proc worker "
                     "sampling coverage, a missing ncu DRAM counter without an "
                     "ERR_NVGPUCTRPERM cluster-permission reason, an estimated NIC "
                     "rate or an env_cpu-only saturation can never admit the 1i+2t "
                     "hardware Roofline gate; isolated gate rates are reported only "
                     "as projections and never as the system successful rate"),
        },
        "target_roofline_pct": target,
        "reference_rows_per_hour": reference,
        "reference_is_baseline_only": True,
        "reference_is_required_floor": True,
        "reference_cleared": reference_cleared,
        "reference_note": ("100M successful optimizer-step TD rows/h (not CommitAck/h, "
                           "which is reported separately) is the required admission "
                           "floor; the hard target is the 80% hardware Roofline. Both "
                           "must hold."),
        "reference_attainment_pct": (
            100.0 * system_per_hour / reference
            if (admitted and system_per_hour is not None and reference > 0)
            else 0.0),
        "hardware_roofline_util_pct": hardware_roofline,
        "hardware_roofline_measured": hardware_roofline_measured,
        "hardware_roofline_source": hardware_roofline_source,
        "hardware_roofline_is_projection": not admitted,
        "hardware_tightest_bound": hardware_tightest,
        "operator_floor": floor,
        "operator_floor_util_pct": operator_floor_util_pct,
        "operator_floor_source": ("measured_operator_floor_cuda"
                                  if operator_floor_measured else None),
        "operator_floor_two_card_rows_per_hour": floor_two_card_rows,
        "gpu_compute_mfu_pct": gpu_compute_mfu,
        "gpu_hbm_ncu_util_pct": gpu_hbm_ncu,
        "physical_hbm_analytical_util_pct": physical_hbm_analytical,
        "physical_hbm_deliverable_util_pct": physical_hbm_deliverable,
        "physical_roofline_util_pct": physical_roofline_peak,
        "physical_roofline_deliverable_util_pct": physical_roofline_deliverable,
        "physical_roofline_capacity_rows_per_hour": physical_capacity_peak * 3600.0,
        "physical_roofline_deliverable_capacity_rows_per_hour": (
            physical_capacity_deliverable * 3600.0),
        "hbm_peak_bytes_per_s": hbm_peak_bw,
        "hbm_deliverable_bytes_per_s": hbm_deliverable_bw,
        "nic_10gbe_util_pct": nic_util,
        "nic_rx_bytes_per_s": _required_number(supplied.get("nic_rx_bytes_per_s")),
        "nic_tx_bytes_per_s": _required_number(supplied.get("nic_tx_bytes_per_s")),
        "nic_peak_dir_bytes_per_s": nic_peak,
        "nic_interface": supplied.get("nic_interface"),
        "env_cpu_util_pct": (
            env_cpu_util if (env_cpu_util_measured or legacy_cpu_projection)
            else None),
        "env_cpu_util_measured": env_cpu_util_measured,
        "env_cpu_util_admitted": bool(admitted),
        "env_cpu_util_source": sources["env_cpu"],
        "projected_env_cpu_util_pct": (
            None if env_cpu_util_measured else raw_env_cpu_util),
        "env_core_ms": env_core_ms_for_diag,
        # A conversion loss must never lower the capacity used for admission.
        "env_cpu_ms_per_td": _required_number(supplied.get("env_cpu_ms_per_td")),
        "env_cores": measured_env_cores,
        "cpu_starving_gpu": bool(starvation["detected"]),
        "cpu_starvation": starvation,
        "tightest_bound": tightest,
        "tightest_util_pct": tightest_util,
        "gap_to_target_pct": gap,
        "passed": passed,
        "continue_past_80_if_high_roi": continue_past,
        "bounds": bounds,
        "next_bottleneck_headroom": headroom,
        "recommendations": _recommendations(
            hardware_tightest, gap, passed, admitted,
            starvation=starvation if starvation["detected"] else None,
            reference_cleared=reference_cleared,
            reference_rows_per_hour=reference),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# RL6 Friday Roofline Benchmark",
        "",
        f"- generated: `{report['generated_at']}`",
        (f"- mode: `{report['mode']}`  device: `{report['device']}`  "
        f"model: `{report['model_arch']}`"),
        (f"- hard target: **{report['targets']['target_roofline_pct']:.1f}% Roofline**; "
        f"reference milestone (required admission floor): "
        f"{report['targets']['reference_rows_per_hour']:,.0f} rows/h"),
        "",
    ]
    gate1 = report["gates"].get("gate1_inference")
    if gate1 is not None:
        lines += [
            "## Gate 1 - single-card inference",
            "",
            "| metric | value |",
            "| --- | --- |",
            (f"| rows/s | {gate1['rows_per_second']:,.1f} "
             f"(`{gate1.get('throughput_backend', 'eager')}`) |"),
            f"| rows/h | {gate1['rows_per_hour']:,.0f} |",
            (f"| compile in graph path | "
             f"{bool(gate1.get('compile_inference_active'))} |"),
            (f"| eager / cuda-graph / compile rows/s | "
             f"{gate1.get('eager_rows_per_second', 0.0):,.1f} / "
             f"{(gate1.get('cuda_graph_rows_per_second') or 0.0):,.1f} / "
             f"{(gate1.get('compile_rows_per_second') or 0.0):,.1f} |"),
            (f"| latency p50 / p95 (ms) | {gate1['latency_ms_p50']:.2f} / "
            f"{gate1['latency_ms_p95']:.2f} |"),
            f"| queue-bounded rows/h | {gate1['queue_bounded_rows_per_hour']:,.0f} |",
            f"| compute util | {gate1['compute_util_pct']:.1f}% |",
            f"| HBM util | {gate1['hbm_util_pct']:.1f}% |",
            (f"| HBM evidence | {gate1['hbm_evidence']['kind']} "
             f"(admitted: {gate1['hbm_evidence']['admitted']}) |"),
            (f"| FLOPs/row (measured shape {gate1['scene_len']}x"
             f"{gate1['action_len']}) | {gate1['computing_flops_per_row']:,.0f} |"),
            (f"| eager/graph parity | "
            f"{'PASS' if gate1['eager_graph_parity']['passed'] else 'FAIL'} "
            f"({gate1['eager_graph_parity'].get('max_abs_logp_delta', 'n/a')}) |"),
            "",
        ]
    gate2 = report["gates"].get("gate2_training")
    if gate2 is not None:
        breakdown = gate2["step_breakdown_ms"]
        lines += [
            "## Gate 2 - training" + (" (DDP)" if gate2["world_size"] > 1 else ""),
            "",
            "| metric | value |",
            "| --- | --- |",
            f"| world size | {gate2['world_size']} |",
            (f"| global rows/s (all ranks) | "
             f"{gate2['rows_per_second']:,.1f} |"),
            (f"| per-rank rows/s | {gate2['per_rank_rows_per_second']:,.1f} |"),
            f"| rows/h (global) | {gate2['rows_per_hour']:,.0f} |",
            (f"| grad-accum microbatches / rows-per-step | "
             f"{gate2.get('grad_accum_steps', 1)} / {gate2['rows_per_optimizer_step']} |"),
            (f"| compiled / frozen text encoder / prefetch workers | "
             f"{gate2.get('compiled', False)} / "
             f"{gate2.get('freeze_text_encoder', False)} / "
             f"{gate2.get('prefetch_workers', 0)} |"),
            (f"| compiled routes / rare routes | "
             f"{gate2.get('compiled_route_batches', 0)} / "
             f"{gate2.get('rare_route_batches', 0)} "
             f"(verified: {gate2.get('compiled_route_verified', True)}) |"),
            f"| MFU | {gate2['mfu_pct']:.1f}% |",
            f"| HBM util | {gate2['hbm_util_pct']:.1f}% |",
            (f"| HBM evidence | {gate2['hbm_evidence']['kind']} "
             f"(admitted: {gate2['hbm_evidence']['admitted']}) |"),
            (f"| FLOPs/row (measured shape {gate2['scene_len']}x"
             f"{gate2['action_len']}) | {gate2['computing_flops_per_row']:,.0f} |"),
            (f"| optimizer rows/step | {gate2['optimizer_rows_per_step']} |"),
            (f"| decode / h2d / fwd+bwd / allreduce / opt / snapshot (ms) | "
            f"{breakdown['decode_ms']:.2f} / {breakdown['h2d_ms']:.2f} / "
            f"{breakdown['fwd_bwd_ms']:.2f} / {breakdown['allreduce_ms']:.2f} / "
            f"{breakdown['opt_ms']:.2f} / {breakdown['snapshot_ms']:.2f} |"),
            "",
        ]
    gate3 = report["gates"].get("gate3_roofline")
    if gate3 is not None:
        admitted3 = bool(gate3["admission"]["admitted"])
        system_measured = bool(gate3.get("system_rows_per_hour_measured"))
        system_hour = gate3.get("system_rows_per_hour")
        if system_hour is not None and system_measured:
            qualifier = "" if admitted3 else " (measured evidence; NOT admitted)"
            system_rate_line = (
                f"- system rate (successful optimizer-step TD rows){qualifier}: "
                f"**{system_hour:,.0f} rows/h**")
        else:
            system_rate_line = (
                "- system rate (successful optimizer-step TD rows): "
                "not measured / not admitted")
        projected_hour = gate3.get("projected_system_rows_per_hour")
        projected_line = None
        if not admitted3 and projected_hour is not None:
            projected_line = (
                "- projected isolated-gate estimate (diagnostic only, not a "
                "system measurement, never admission evidence): "
                f"{projected_hour / 1e6:.1f}M rows/h")
        td_rows = gate3.get("successful_optimizer_td_rows")
        td_per_s = gate3.get("successful_optimizer_td_rows_per_second")
        if td_rows is None:
            td_line = "- successful optimizer TD rows: not measured"
        elif td_per_s is None:
            td_line = f"- successful optimizer TD rows: {td_rows:,} (n/a per/s)"
        else:
            td_line = (f"- successful optimizer TD rows: {td_rows:,} "
                       f"({td_per_s:,.1f}/s)")
        commit_rows = gate3.get("commit_ack_delivered")
        if commit_rows is None:
            commit_line = "- CommitAck denominator (independent): not measured"
        else:
            commit_line = (
                f"- CommitAck denominator (independent): {commit_rows:,} delivered; "
                f"{gate3.get('commit_ack_per_s') or 0:,.1f}/s; "
                f"{gate3.get('commit_ack_rows_per_hour') or 0:,.0f} rows/h")
        hardware_line = (
            f"- hardware Roofline (Compute / ncu HBM / 10GbE NIC): "
            f"**{gate3['hardware_roofline_util_pct']:.1f}%** "
            f"({gate3['hardware_tightest_bound']})"
            + ("" if admitted3 else
               " - projected diagnostic only (gate not admitted)"))
        if gate3.get("env_cpu_util_pct") is not None:
            env_qualifier = "" if admitted3 else " (measured evidence; NOT admitted)"
            env_line = (
                f"- env CPU supply: `env_core_ms={gate3['env_core_ms']}` "
                f"at **{gate3['env_cpu_util_pct']:.1f}%** of "
                f"{gate3['env_cores']} cores{env_qualifier} "
                "(diagnostic, never a hardware pass)")
        else:
            env_line = (
                f"- env CPU supply: `env_core_ms={gate3['env_core_ms']}` "
                "not measured (gate not admitted; no supply-sizing claim)")
        lines += [
            "## Gate 3 - 1i+2t Roofline audit",
            "",
            system_rate_line,
        ]
        if projected_line is not None:
            lines.append(projected_line)
        lines += [
            td_line,
            commit_line,
            (f"- TD conversion ratio (successful TD / CommitAck): "
             f"{gate3.get('td_conversion_ratio'):.4f}"
             if gate3.get('td_conversion_ratio') is not None else
             "- TD conversion ratio (successful TD / CommitAck): n/a"),
            f"- verdict: **{gate3['verdict']}**",
            (f"- evidence: `{gate3['evidence_kind']}`; HBM counters: "
             f"{gate3['admission']['hbm_counters']}; /proc env CPU: "
             f"{gate3['admission']['env_cpu_counters']}; /sys NIC: "
             f"{gate3['admission']['nic_counters']}"),
            (f"- Nsight Compute: **{gate3['ncu_unavailable_reason']}** (cluster "
             f"permission; no HBM percentage is claimed, Compute/NIC carry the "
             f"Roofline)" if gate3.get("ncu_counters_waived") else
             "- Nsight Compute: DRAM counters measured/were required"),
            hardware_line,
            (f"- physical Roofline ({report.get('roofline_model', {}).get('hardware', 'a100')} "
             f"min-fused HBM, peak used when copy bandwidth is unknown): "
             f"**{gate3.get('physical_roofline_util_pct', 0.0):.1f}%** peak / "
             f"**{gate3.get('physical_roofline_deliverable_util_pct', 0.0):.1f}%** "
             f"deliverable (ceiling "
             f"{gate3.get('physical_roofline_deliverable_capacity_rows_per_hour', 0.0):,.0f}"
             f"–{gate3.get('physical_roofline_capacity_rows_per_hour', 0.0):,.0f} rows/h)"),
            env_line,
            (f"- NIC: rx {gate3['nic_rx_bytes_per_s'] or 0:,.0f} B/s / "
             f"tx {gate3['nic_tx_bytes_per_s'] or 0:,.0f} B/s "
             f"({gate3['nic_10gbe_util_pct'] or 0:.1f}% of 10GbE)"),
            (f"- tightest bound: **{gate3['tightest_bound']} at "
             f"{gate3['tightest_util_pct']:.1f}%**"),
            (f"- gap to {gate3['target_roofline_pct']:.0f}%: "
             f"**{gate3['gap_to_target_pct']:.1f} points**"),
            (f"- reference milestone attainment: "
             f"{gate3['reference_attainment_pct']:.1f}% "
             f"(required admission floor: {gate3['reference_rows_per_hour']:,.0f} rows/h; "
             f"cleared: {gate3['reference_cleared']})"),
            "",
            "| bound | util | hardware | evidence | capacity rows/h | rows/h at 80% |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        if not admitted3:
            lines += ["", "Admission refused:"] + [
                f"- {reason}" for reason in gate3["admission"]["reasons"]]
        for name, bound in gate3["bounds"].items():
            util = bound.get("util_pct")
            if util is None:
                util_cell = "n/a (not admitted)"
            elif admitted3:
                util_cell = f"{util:.1f}%"
            elif bound.get("rate_basis") == "projected_isolated_gate_rates":
                util_cell = f"{util:.1f}% (projected)"
            else:
                util_cell = f"{util:.1f}% (not admitted)"
            lines.append(
                f"| {name} | {util_cell} | "
                f"{'yes' if bound['hardware'] else 'no (supply)'} | "
                f"{bound['evidence']} | "
                f"{bound['capacity_rows_per_hour']:,.0f} | "
                f"{bound['target_80_rows_per_hour']:,.0f} |")
        starvation = gate3.get("cpu_starvation") or {}
        if (admitted3 and starvation.get("detected")
                and starvation.get("additional_fast_cores_ceil") is not None):
            lines += [
                "",
                "### CPU_STARVING_GPU",
                "",
                (f"- Env CPU is at {starvation['env_cpu_util_pct']:.1f}% while the "
                 f"hardware Roofline is at "
                 f"{starvation['hardware_roofline_util_pct']:.1f}%."),
                (f"- Additional fast cores needed: "
                 f"**{starvation['additional_fast_cores_ceil']}** "
                 f"(current {starvation['measured_env_cores']}, required "
                 f"{starvation['required_fast_cores']:.2f})."),
                (f"- Or target `env_core_ms = "
                 f"{starvation['target_env_core_ms_at_current_cores']:.3f}` ms at the "
                 f"current cores (target system rate "
                 f"{starvation['target_system_rows_per_hour']:,.0f} rows/h)."),
            ]
        lines += ["", "### Next-bottleneck headroom", ""]
        for entry in gate3["next_bottleneck_headroom"]:
            util = entry.get("util_pct")
            util_text = (f"{util:.1f}%" if util is not None
                         else "n/a (not admitted)")
            lines.append(
                f"- `{entry['bound']}` at {util_text}: "
                f"{entry['headroom_rows_per_hour_at_80pct']:,.0f} rows/h at 80% "
                f"({entry['headroom_factor_over_current']:.2f}x the current rate)")
        lines += ["", "### Recommendations", ""]
        lines += [f"- {item}" for item in gate3["recommendations"]]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "rl6-benchmark.json"
    markdown_path = output_dir / "rl6-benchmark.md"
    json_path.write_bytes(json.dumps(report, indent=2, sort_keys=True).encode("utf-8"))
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def run_full_step_calibration(
        *, model_arch: str, device_name: str, total_rows: int = 65536,
        scene_lens: Sequence[int] | None = None, action_len: int = 16,
        action_lens: Sequence[int] | None = None,
        shapes: Sequence[tuple[int, int]] | None = None,
        action_bucket_8: bool = False,
        microbatch_styles: Sequence[tuple[int, int]] = ((2048, 32), (4096, 16)),
        steps: int = 1, target_pct: float = DEFAULT_TARGET_ROOFLINE_PCT,
        compile_model: bool = False, compile_mode: str = "default",
        tight_buckets: bool = True, short_scenes: bool = False,
        hbm_evidence: dict[str, Any] | None = None,
        hbm_bytes_per_second: float = current_hardware().hbm_peak,
        hbm_deliverable_bytes_per_second: float = (current_hardware().hbm_copy or current_hardware().hbm_peak),
) -> dict[str, Any]:
    """One-card full-step physical-limit calibration.

    Measures a complete 65,536-row optimizer step on a single GPU for both
    microbatch layouts (``32 x 2048`` and ``16 x 4096``) at both the 96x16 and
    31x16 shapes.  The per-step time and rows/h are directly comparable with the
    two-card 151.44M TD/h R17 receipt; no DDP scaling is applied.
    """
    if type(total_rows) is not int or total_rows <= 0:
        raise Rl6RunnerError("rl6_benchmark_invalid_full_step_rows", repr(total_rows))
    if shapes is not None:
        shape_list = tuple((int(sc), int(ac)) for sc, ac in shapes)
    elif action_bucket_8:
        if scene_lens is None and action_lens is None:
            shape_list = R20_CALIBRATION_SHAPES
        else:
            scenes = tuple(scene_lens) if scene_lens is not None else (31, 48, 96)
            actions = (tuple(action_lens) if action_lens is not None
                       else (8,))
            shape_list = tuple((int(sc), int(ac))
                               for sc in scenes for ac in actions)
    else:
        scenes = tuple(scene_lens) if scene_lens is not None else (96, 31)
        actions = (tuple(action_lens) if action_lens is not None
                   else (int(action_len),))
        shape_list = tuple((int(sc), int(ac))
                           for sc in scenes for ac in actions)
    if not shape_list or any(sc <= 0 or ac <= 0 for sc, ac in shape_list):
        raise Rl6RunnerError("rl6_benchmark_invalid_full_step_shape")
    reports: list[dict[str, Any]] = []
    for microbatch, accumulation in microbatch_styles:
        if type(microbatch) is not int or type(accumulation) is not int \
                or microbatch <= 0 or accumulation <= 0:
            raise Rl6RunnerError("rl6_benchmark_invalid_microbatch_style",
                                 f"{microbatch}x{accumulation}")
        if microbatch * accumulation != total_rows:
            raise Rl6RunnerError(
                "rl6_benchmark_full_step_row_mismatch",
                f"style {microbatch}x{accumulation}={microbatch * accumulation} "
                f"does not equal requested total_rows={total_rows}")
        for scene_len, shape_action_len in shape_list:
            report = run_training_gate(
                model_arch=model_arch, device_name=device_name,
                rows=int(total_rows), microbatch=int(microbatch),
                steps=max(1, int(steps)), world_size=1, rank=0,
                target_pct=target_pct, ddp_requested=False,
                optimizer_rows=int(total_rows),
                hbm_evidence=hbm_evidence,
                grad_accum_steps=int(accumulation),
                compile_model=bool(compile_model),
                compile_mode=str(compile_mode),
                tight_buckets=bool(tight_buckets),
                short_scenes=bool(short_scenes),
                action_bucket_8=bool(action_bucket_8),
                scene_len_override=int(scene_len),
                action_len_override=int(shape_action_len),
                hbm_bytes_per_second=hbm_bytes_per_second,
                hbm_deliverable_bytes_per_second=(
                    hbm_deliverable_bytes_per_second),
            )
            reports.append({
                "microbatch_rows": int(microbatch),
                "grad_accum_steps": int(accumulation),
                "scene_len": int(scene_len),
                "action_len": int(shape_action_len),
                "rows_per_optimizer_step": int(
                    report["rows_per_optimizer_step"]),
                "full_step_rows": int(report["rows_per_optimizer_step"]),
                "step_ms_median": float(report["step_ms_median"]),
                "step_with_h2d_ms_median": float(
                    report["step_with_h2d_ms_median"]),
                "e2e_wall_ms_median": float(report["e2e_wall_ms_median"]),
                "rows_per_hour": float(report["rows_per_hour"]),
                "update_only_rows_per_hour": float(
                    report["update_only_rows_per_hour"]),
                "step_with_h2d_rows_per_hour": float(
                    report["step_with_h2d_rows_per_hour"]),
                "e2e_rows_per_hour": float(report["e2e_rows_per_hour"]),
                "mfu_pct": float(report["mfu_pct"]),
                "hbm_util_pct": float(report["hbm_util_pct"]),
                "computing_flops_per_row": float(
                    report["computing_flops_per_row"]),
                "computing_flops_scope": report["computing_flops_scope"],
                "exact_matmul_flops_per_row": int(
                    report["exact_matmul_flops_per_row"]),
                "exact_matmul_flops_scope": report["exact_matmul_flops_scope"],
                "compiled": bool(report["compiled"]),
                "compiled_route_batches": int(
                    report["compiled_route_batches"]),
                "rare_route_batches": int(report["rare_route_batches"]),
                "compiled_route_verified": bool(
                    report["compiled_route_verified"]),
                "step_breakdown_ms": report["step_breakdown_ms"],
                "passed": bool(report["passed"]),
            })
            # A 65k fixture is large; do not retain every gate report twice in
            # the JSON (the compact entry above is the calibration evidence).
            shutil.rmtree(report.get("fixture_root", ""), ignore_errors=True)
    passed = bool(reports and all(entry["passed"] for entry in reports))
    return {
        "gate": "full_step_calibration",
        "single_card": True,
        "device": device_name,
        "model_arch": model_arch,
        "requested_total_rows": int(total_rows),
        "microbatch_styles": [
            {"microbatch_rows": int(mb), "grad_accum_steps": int(acc)}
            for mb, acc in microbatch_styles],
        "scene_lens": sorted({int(sc) for sc, _ac in shape_list}),
        "action_len": int(shape_list[0][1]),
        "action_bucket_8": bool(action_bucket_8),
        "shapes": [[int(sc), int(ac)] for sc, ac in shape_list],
        "reports": reports,
        "passed": passed,
        "note": ("single-card 65,536-row optimizer steps; rows_per_hour is the "
                 "physical single-card limit, never doubled for the 1i+2t layout"),
    }


_SDPA_PROBE_SHAPES: tuple[tuple[int, int], ...] = (
    (31, 16), (48, 16), (64, 16), (96, 16), (128, 16), (96, 32))


def _sdpa_backend_flags() -> dict[str, bool | None]:
    """The process's enabled SDPA backend switches (CPU-safe)."""
    import torch.backends.cuda as cuda_backends

    flags: dict[str, bool | None] = {}
    for name, getter in (
            ("flash", getattr(cuda_backends, "flash_sdp_enabled", None)),
            ("efficient", getattr(cuda_backends, "mem_efficient_sdp_enabled", None)),
            ("cudnn", getattr(cuda_backends, "cudnn_sdp_enabled", None)),
            ("math", getattr(cuda_backends, "math_sdp_enabled", None))):
        try:
            flags[name] = None if getter is None else bool(getter())
        except (RuntimeError, AttributeError):
            flags[name] = None
    return flags


def _sdpa_backend_for_op(operator: str) -> str:
    name = operator.lower()
    if "cudnn" in name:
        return "cudnn"
    if "efficient" in name:
        return "efficient"
    if "flash" in name:
        return "flash"
    if "math" in name:
        return "math"
    return operator


def run_sdpa_probe(*, model_arch: str, device_name: str,
                   shapes: Sequence[tuple[int, int]] | None = None,
                   rows: int = 1,
                   action_bucket_8: bool = False) -> dict[str, Any]:
    """Probe which SDPA backend MFast actually dispatches per shape.

    Runs a real forward and forward+backward BF16 (CUDA) or FP32 smoke (CPU) for
    every requested ``(scene, action)`` shape at model length ``scene + 1`` and
    records the dispatched ``aten._scaled_dot_product_*`` operator.  This is a
    backend fact, not a Roofline measurement; on CPU it is an explicit smoke,
    and no CUDA API is touched.
    """
    if shapes is None:
        shapes = (_SDPA_PROBE_SHAPES + R20_CALIBRATION_SHAPES
                  if action_bucket_8 else _SDPA_PROBE_SHAPES)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Rl6RunnerError("rl6_benchmark_cuda_unavailable")
    config = model_config_for_arch(model_arch)
    use_bf16 = bool(device.type == "cuda")
    rows = max(1, int(rows))
    page, vocabulary = build_fixture_page(rows, page_id="rl6-sdpa-probe")
    backends = _sdpa_backend_flags()
    shape_reports: list[dict[str, Any]] = []
    for scene_len, action_len in shapes:
        spec = BucketSpec(scene=(int(scene_len),), action=(int(action_len),))
        batch = wire_rows_to_gpu_batch(
            [page.row(index) for index in range(rows)], spec,
            vocabulary=vocabulary, device=device, verify_digests=False)
        model = Rl6MFast(config).to(device)
        context = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
                   if use_bf16 else contextlib.nullcontext())
        entry: dict[str, Any] = {
            "scene_len": int(scene_len),
            "action_len": int(action_len),
            "model_len": int(scene_len) + 1,
            "rows": int(rows),
            "precision": "bf16" if use_bf16 else "fp32",
            "eligible_backends": dict(backends),
            "forward_dispatched_ops": {},
            "backward_dispatched_ops": {},
            "forward_backends": [],
            "backward_backends": [],
            "forward_ms": None,
            "forward_backward_ms": None,
            "error": None,
        }
        try:
            model.eval()
            counter = _MatmulFlopCounter()
            with torch.no_grad(), context, counter:
                model(batch, validate=False)  # warm-up selects the backend
            if device.type == "cuda":
                _sync(device)
            started = time.perf_counter()
            counter = _MatmulFlopCounter()
            with torch.no_grad(), context, counter:
                model(batch, validate=False)
            if device.type == "cuda":
                _sync(device)
            entry["forward_ms"] = (time.perf_counter() - started) * 1000.0
            entry["forward_dispatched_ops"] = dict(
                sorted(counter.sdpa_ops.items()))
            entry["forward_backends"] = sorted({
                _sdpa_backend_for_op(op) for op in counter.sdpa_ops})
            # Warm up backward once before timing, then capture backward-only
            # SDPA dispatch ops so forward ops never mask a missing backward op.
            model.train()
            model.zero_grad(set_to_none=True)
            with context:
                warm_out = model(batch, validate=False)
                warm_loss = (warm_out.scores.float().sum()
                             + warm_out.hp.float().sum()
                             + warm_out.outcome_logits.float().masked_fill(
                                 ~torch.isfinite(warm_out.outcome_logits), 0.0).sum())
                warm_loss.backward()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                _sync(device)
            bwd_counter = _MatmulFlopCounter()
            started = time.perf_counter()
            with context:
                output = model(batch, validate=False)
                loss = (output.scores.float().sum()
                        + output.hp.float().sum()
                        + output.outcome_logits.float().masked_fill(
                            ~torch.isfinite(output.outcome_logits), 0.0).sum())
            with bwd_counter:
                loss.backward()
            if device.type == "cuda":
                _sync(device)
            entry["forward_backward_ms"] = (
                time.perf_counter() - started) * 1000.0
            entry["backward_dispatched_ops"] = dict(
                sorted(bwd_counter.sdpa_ops.items()))
            entry["backward_backends"] = sorted({
                _sdpa_backend_for_op(op) for op in bwd_counter.sdpa_ops})
        except BaseException as error:  # noqa: BLE001 - one shape must not kill the probe
            entry["error"] = f"{type(error).__name__}: {error}"
        shape_reports.append(entry)
    dispatched = sorted({
        backend for entry in shape_reports
        for backend in (entry["forward_backends"] + entry["backward_backends"])})
    all_shapes_ok = all(entry["error"] is None for entry in shape_reports)
    all_shapes_dispatched_attention = all(
        bool(entry["forward_backends"]) and bool(entry["backward_backends"])
        for entry in shape_reports)
    return {
        "schema": "stpd/rl6-sdpa-probe-1",
        "generated_at": _now_iso(),
        "device": device_name,
        "cpu_smoke": bool(device.type != "cuda"),
        "admitted_hardware_measurement": bool(
            device.type == "cuda" and all_shapes_ok
            and all_shapes_dispatched_attention),
        "model_arch": model_arch,
        "torch_version": torch.__version__,
        "backend_flags": backends,
        "shapes": shape_reports,
        "dispatched_backends": dispatched,
        "all_shapes_dispatched_attention": all_shapes_dispatched_attention,
        "all_shapes_ok": all_shapes_ok,
        "note": ("CUDA reports the real dispatched Flash/Efficient/cuDNN/Math "
                 "kernel for each shape in forward and backward separately; a "
                 "CPU run is an explicit FP32 smoke, not a hardware claim"),
    }


def evaluate_r20_steady_window(
        steady_window_seconds: float = 0.0,
        steady_td_rows: int = 0,
        *,
        steady_rows: int | None = None,
        profile: Mapping[str, Any] | None = None,
        inference: Mapping[str, Any] | None = None,
        training: Mapping[str, Any] | None = None,
        system_evidence: Mapping[str, Any] | None = None,
        measurement_window: Mapping[str, Any] | None = None,
        target_roofline_pct: float | None = None,
        **extra: Any) -> dict[str, Any]:
    """R20 companion evaluator for a steady concurrent measurement window.

    This is deliberately separate from :func:`run_system_gate` so the legacy
    Gate-3 verdict contract is untouched.  ``steady_window_seconds`` is the
    measured window length and ``steady_td_rows`` the successful optimizer TD
    rows observed inside it; the derived rows/s and rows/h are reported with
    the R20 action-bucket-8 calibration shapes.
    """
    if (isinstance(steady_window_seconds, bool)
            or not isinstance(steady_window_seconds, (int, float))
            or not math.isfinite(float(steady_window_seconds))
            or float(steady_window_seconds) <= 0.0):
        raise Rl6RunnerError("rl6_benchmark_invalid_steady_window",
                             repr(steady_window_seconds))
    if type(steady_td_rows) is not int or steady_td_rows < 0:
        raise Rl6RunnerError("rl6_benchmark_invalid_steady_td_rows",
                             repr(steady_td_rows))
    window = float(steady_window_seconds)
    td_rows = int(steady_td_rows)
    observed_rows = int(steady_rows) if steady_rows is not None else td_rows
    if observed_rows < 0:
        raise Rl6RunnerError("rl6_benchmark_invalid_steady_rows",
                             repr(steady_rows))
    profile_map = dict(profile or {})
    reference = float(profile_map.get("reference_rows_per_hour",
                                      DEFAULT_REFERENCE_ROWS_PER_HOUR))
    target = (float(target_roofline_pct)
              if target_roofline_pct is not None
              else float(profile_map.get("target_roofline_pct",
                                         DEFAULT_TARGET_ROOFLINE_PCT)))
    td_per_second = td_rows / window
    rows_per_second = observed_rows / window
    td_per_hour = td_per_second * 3600.0
    rows_per_hour = rows_per_second * 3600.0
    window_info = dict(measurement_window or {})
    training_map = dict(training or {})
    inference_map = dict(inference or {})
    evidence_map = dict(system_evidence or {})
    action_b8 = bool(
        extra.get("action_bucket_8")
        if "action_bucket_8" in extra
        else profile_map.get("action_bucket_8", True)
    )
    cal_shapes = (
        [[int(scene), int(action)] for scene, action in R20_CALIBRATION_SHAPES]
        if action_b8
        else [[31, 16], [48, 16], [96, 16]]
    )
    return {
        "schema": "stpd/rl6-r20-steady-window-1",
        "gate": "r20_steady_window",
        "r20_native": True,
        "action_bucket_8": action_b8,
        "calibration_shapes": cal_shapes,
        "steady_window_seconds": window,
        "steady_td_rows": td_rows,
        "steady_rows": observed_rows,
        "steady_td_rows_per_second": td_per_second,
        "steady_td_rows_per_hour": td_per_hour,
        "steady_rows_per_second": rows_per_second,
        "steady_rows_per_hour": rows_per_hour,
        "rows_per_second": rows_per_second,
        "rows_per_hour": rows_per_hour,
        "target_roofline_pct": target,
        "reference_rows_per_hour": reference,
        "reference_cleared": bool(td_per_hour >= reference),
        "measurement_window": window_info,
        "training": training_map,
        "inference": inference_map,
        "system_evidence_present": bool(evidence_map),
        "measured": bool(td_rows > 0 and window > 0.0),
        "verdict": (
            "STEADY_WINDOW_PASSED"
            if (td_rows > 0 and window > 0.0 and bool(evidence_map)
                and td_per_hour >= reference)
            else "STEADY_WINDOW_MEASURED"
        ),
        "passed": bool(
            td_rows > 0 and window > 0.0 and bool(evidence_map)
            and td_per_hour >= reference
        ),
        "extra": dict(extra),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RL6 Friday Roofline benchmark")
    parser.add_argument("--mode",
                        choices=("inference", "train", "ddp", "all", "sdpa-probe"),
                        default="all")
    parser.add_argument("--model", choices=("mfast_256", "mfast_192"), default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=32,
                        help="rows per measured gate batch (default 32; smoke-safe)")
    parser.add_argument("--microbatch-rows", type=int, default=DEFAULT_MICROBATCH_ROWS)
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="microbatches per optimizer step (Gate 2 accumulation)")
    parser.add_argument("--use-compile", action="store_true",
                        help="also benchmark torch.compile against eager/CUDA graph")
    parser.add_argument("--compile", dest="compile_model", action="store_true",
                        help="run Gate 2 training through torch.compile (CUDA); in "
                             "--mode inference it also compiles the CUDA-graph forward")
    parser.add_argument("--compile-inference", action="store_true",
                        help="torch.compile the Gate 1 inference forward while keeping "
                             "the explicit CudaGraphBucketRunner capture/replay")
    parser.add_argument("--freeze-text-encoder", action="store_true",
                        help="closed vocabulary: freeze the text encoder (DDP "
                             "find_unused_parameters=False, static_graph=True)")
    parser.add_argument("--prefetch-workers", type=int, default=0,
                        help="Gate 2 background decode/pack workers (0 = synchronous)")
    parser.add_argument("--pin-memory", action="store_true",
                        help="pin Gate 2 microbatches for async H2D")
    parser.add_argument("--tight-buckets", action="store_true",
                        help="use tight (48..256)x(16..64) length buckets")
    parser.add_argument("--short-scenes", action="store_true",
                        help="add the 31x16 short-scene bucket (requires "
                             "--tight-buckets)")
    parser.add_argument("--action-bucket-8", action="store_true",
                        help="R20 native action bucket 8 (31x8/48x8/96x8)")
    parser.add_argument("--steady-window-seconds", type=float, default=0.0,
                        help="R20 companion steady-window length (seconds)")
    parser.add_argument("--steady-td-rows", type=int, default=0,
                        help="R20 companion successful TD rows in the window")
    parser.add_argument("--compile-mode",
                        choices=("default", "max-autotune-no-cudagraphs",
                                 "reduce-overhead"),
                        default="default",
                        help="torch.compile mode forwarded to Rl6LiveConfig")
    parser.add_argument("--single-card-full-step", action="store_true",
                        help="measure a 65,536-row optimizer step on one GPU for "
                             "both 32x2048 and 16x4096 layouts at 96x16 and 31x16")
    parser.add_argument("--full-step-rows", type=int, default=65536,
                        help="rows per full-step calibration (default 65,536)")
    parser.add_argument("--full-step-microbatches", type=str,
                        default="2048x32,4096x16",
                        help="comma-separated MICROBATCHxACCUM styles for the "
                             "single-card full-step calibration")
    parser.add_argument("--sdpa-rows", type=int, default=None,
                        help="batch size for --mode sdpa-probe "
                             "(default: 256 on CUDA, 1 on CPU)")
    parser.add_argument("--scene-len", type=int, default=0,
                        help="optional fixed scene bucket length (e.g. 96 for real STS2)")
    parser.add_argument("--action-len", type=int, default=0,
                        help="optional fixed action bucket length (e.g. 16 for real STS2)")
    parser.add_argument("--queue-depth", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--profile", type=str, default=None,
                        help="RL6 Friday TOML profile (default tools/friday/fastchain/"
                             "rl6-100m.toml when present)")
    parser.add_argument("--target-roofline-pct", type=float, default=None)
    parser.add_argument("--env-core-ms", type=float, default=None)
    parser.add_argument("--env-cores", type=float, default=None)
    parser.add_argument("--system-evidence", type=str, default=None,
                        help="JSON with measured concurrent 1i+2t committed rows/s, "
                             "/proc env core-ms, /sys/class/net NIC bytes and "
                             "multi-rank training rows/s")
    parser.add_argument("--evidence-kind", type=str, default=None,
                        help="measured_concurrent_1i2t for an admitted system run")
    parser.add_argument("--measured-committed-rows-per-second", type=float, default=None)
    parser.add_argument("--measured-env-core-ms", type=float, default=None)
    parser.add_argument("--measured-ethernet-bytes-per-second", type=float, default=None,
                        help="alias of the measured peak-direction NIC rate")
    parser.add_argument("--measured-nic-peak-bytes-per-second", type=float, default=None)
    parser.add_argument("--measured-nic-rx-bytes-per-second", type=float, default=None)
    parser.add_argument("--measured-nic-tx-bytes-per-second", type=float, default=None)
    parser.add_argument("--measured-env-cores", type=float, default=None)
    parser.add_argument("--measured-training-rows-per-second", type=float, default=None)
    parser.add_argument("--ncu-dram-json", type=str, default=None,
                        help="exported Nsight Compute DRAM counters (HBM gate evidence)")
    parser.add_argument("--ncu-unavailable-reason", type=str, default=None,
                        help="explicit reason ncu counters are absent; "
                             "ERR_NVGPUCTRPERM waives the HBM-counter gate honestly")
    parser.add_argument("--allow-projected-exit-zero", action="store_true",
                        help="explicit local CPU dry-run only: exit 0 although the "
                             "projected gate is not admitted")
    parser.add_argument("--operator-floor", action="store_true",
                        help="also measure on-device STREAM HBM copy bandwidth and "
                             "isolated cuBLAS BF16 GEMM + SDPA operator floor for the "
                             "exact model shape (proves hardware ceiling without ncu)")
    return parser


def measure_operator_floor(
    *, model_arch: str, device_name: str, microbatch: int,
    scene_len: int, action_len: int, iters: int = 20, warmup: int = 5,
    measured_step_ms: float | None = None,
) -> dict[str, Any]:
    """Measure the irreducible per-operator hardware floor on this GPU/CPU.

    Without Nsight Compute hardware counters (``ERR_NVGPUCTRPERM``), comparing
    the end-to-end training/inference step time against the sum of isolated
    cuBLAS BF16 GEMMs + FlashAttention SDPA + STREAM HBM bandwidth proves how
    close the model is to the card's real physical ceiling.
    """
    device = torch.device(device_name)
    is_cuda = device.type == "cuda"
    dtype = torch.bfloat16 if is_cuda else torch.float32
    cfg = (Rl6ModelConfig.mfast_192() if model_arch == "mfast_192"
           else Rl6ModelConfig.mfast_256())
    b = max(1, int(microbatch))
    s = max(1, int(scene_len)) + 1  # +1 global token
    a = max(1, int(action_len))
    d = cfg.d_model
    f = cfg.ffn_dim
    h = cfg.n_heads
    hd = cfg.head_dim

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    def _time_ms(fn: Any, n_warm: int = warmup, n_iter: int = iters) -> float:
        for _ in range(n_warm):
            fn()
        _sync()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            fn()
        _sync()
        return (time.perf_counter() - t0) * 1000.0 / max(1, n_iter)

    # 1. STREAM continuous HBM copy bandwidth (128 MiB on CUDA, 4 MiB on CPU).
    copy_elems = (64 * 1024 * 1024) if is_cuda else (1 * 1024 * 1024)

    def _measure_copy() -> float:
        src = torch.empty(copy_elems, dtype=torch.bfloat16, device=device)
        dst = torch.empty_like(src)
        src.fill_(1.0)
        return _time_ms(lambda: dst.copy_(src), n_warm=3, n_iter=max(5, iters // 2))

    copy_ms = _measure_copy()
    # Copy reads src + writes dst = 2 * copy_elems * 2 bytes.
    copy_bytes = float(copy_elems * 2 * 2)
    stream_hbm_gbps = (copy_bytes / (copy_ms / 1000.0)) / 1e9 if copy_ms > 0 else 0.0

    # 2. Isolated BF16 GEMM floor for one scene layer + one action cross layer.
    def _measure_gemms() -> float:
        tok = torch.randn(b * s, d, dtype=dtype, device=device)
        w_qkv = torch.randn(d, 3 * d, dtype=dtype, device=device)
        w_out = torch.randn(d, d, dtype=dtype, device=device)
        w_ff1 = torch.randn(d, f, dtype=dtype, device=device)
        w_ff2 = torch.randn(f, d, dtype=dtype, device=device)
        ff_mid = torch.randn(b * s, f, dtype=dtype, device=device)

        def _scene_gemms() -> None:
            _ = tok @ w_qkv
            _ = tok @ w_out
            _ = tok @ w_ff1
            _ = ff_mid @ w_ff2

        return _time_ms(_scene_gemms)

    scene_gemm_fwd_ms = _measure_gemms()

    # 3. Isolated FlashAttention SDPA floor (scene self-attn + action cross-attn).
    def _measure_sdpa() -> tuple[float, float]:
        q_s = torch.randn(b, h, s, hd, dtype=dtype, device=device)
        k_s = torch.randn(b, h, s, hd, dtype=dtype, device=device)
        v_s = torch.randn(b, h, s, hd, dtype=dtype, device=device)
        q_a = torch.randn(b, h, a, hd, dtype=dtype, device=device)
        self_ms = _time_ms(
            lambda: torch.nn.functional.scaled_dot_product_attention(q_s, k_s, v_s))
        cross_ms = _time_ms(
            lambda: torch.nn.functional.scaled_dot_product_attention(q_a, k_s, v_s))
        return self_ms, cross_ms

    sdpa_self_fwd_ms, sdpa_cross_fwd_ms = _measure_sdpa()

    # Forward floor across n_layers scene blocks + cross_layers action blocks.
    fwd_floor_ms = (
        cfg.n_layers * (scene_gemm_fwd_ms + sdpa_self_fwd_ms)
        + cfg.action_cross_layers * sdpa_cross_fwd_ms
    )
    # Backward GEMMs + SDPA are ~2x forward compute/traffic (dX + dW).
    fwd_bwd_floor_ms = 3.0 * fwd_floor_ms
    # Analytical minimum HBM bytes per row (fwd+bwd) vs measured STREAM GB/s.
    model_bytes = int(analytical_parameter_count(cfg)) * 2
    bytes_fwd_bwd = _training_bytes_per_row(
        cfg, model_bytes, b, scene_len, action_len)
    hbm_floor_ms = (
        (bytes_fwd_bwd * b) / (stream_hbm_gbps * 1e9) * 1000.0
        if stream_hbm_gbps > 0 else 0.0
    )
    hardware_floor_ms = max(fwd_bwd_floor_ms, hbm_floor_ms)
    eff_pct = (
        (hardware_floor_ms / measured_step_ms * 100.0)
        if (measured_step_ms is not None and measured_step_ms > 0) else None
    )
    return {
        "device": str(device),
        "model_arch": model_arch,
        "microbatch": b,
        "scene_len": scene_len,
        "action_len": action_len,
        "stream_hbm_gbps": stream_hbm_gbps,
        "scene_gemm_fwd_ms": scene_gemm_fwd_ms,
        "sdpa_self_fwd_ms": sdpa_self_fwd_ms,
        "sdpa_cross_fwd_ms": sdpa_cross_fwd_ms,
        "fwd_operator_floor_ms": fwd_floor_ms,
        "fwd_bwd_operator_floor_ms": fwd_bwd_floor_ms,
        "hbm_stream_floor_ms": hbm_floor_ms,
        "hardware_floor_ms": hardware_floor_ms,
        "single_card_floor_rows_per_hour": (
            (b / (hardware_floor_ms / 1000.0)) * 3600.0
            if hardware_floor_ms > 0 else 0.0
        ),
        "two_card_floor_rows_per_hour": (
            (2.0 * b / (hardware_floor_ms / 1000.0)) * 3600.0
            if hardware_floor_ms > 0 else 0.0
        ),
        "measured_step_ms": measured_step_ms,
        "hardware_floor_efficiency_pct": eff_pct,
    }


def _ddp_environment() -> tuple[int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    return world, rank


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile_path = args.profile
    if profile_path is None:
        candidate = ROOT / "tools" / "friday" / "fastchain" / "rl6-100m.toml"
        profile_path = str(candidate) if candidate.is_file() else None
    try:
        profile = load_profile(profile_path)
        if args.target_roofline_pct is not None:
            profile["target_roofline_pct"] = args.target_roofline_pct
        if args.env_core_ms is not None:
            profile["target_env_core_ms"] = args.env_core_ms
        if args.env_cores is not None:
            profile["env_cores"] = args.env_cores
        model_arch = args.model or str(
            profile.get("model")
            or profile.get("primary_model", "mfast_256"))
        if model_arch not in RL6_ARCHITECTURE_FLOPS:
            raise Rl6RunnerError("rl6_benchmark_unknown_model", model_arch)
        if args.mode == "sdpa-probe":
            sdpa_rows = (int(args.sdpa_rows) if args.sdpa_rows is not None
                         else (256 if args.device == "cuda" else 1))
            probe = run_sdpa_probe(
                model_arch=model_arch, device_name=args.device, rows=sdpa_rows,
                action_bucket_8=bool(args.action_bucket_8))
            output_dir = Path(args.output_dir) if args.output_dir else (
                Path.cwd() / "rl6-benchmark")
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / "rl6-sdpa-probe.json"
            path.write_bytes(json.dumps(probe, indent=2, sort_keys=True).encode())
            print(json.dumps({
                "schema": probe["schema"],
                "json": str(path),
                "device": args.device,
                "rows": sdpa_rows,
                "cpu_smoke": probe["cpu_smoke"],
                "admitted_hardware_measurement": probe[
                    "admitted_hardware_measurement"],
                "dispatched_backends": probe["dispatched_backends"],
                "all_shapes_ok": probe["all_shapes_ok"],
                "all_shapes_dispatched_attention": probe[
                    "all_shapes_dispatched_attention"],
            }, indent=2, sort_keys=True))
            ok = probe["all_shapes_ok"] and (
                probe["cpu_smoke"] or probe["all_shapes_dispatched_attention"])
            return 0 if ok else 1
        if args.short_scenes and not args.tight_buckets:
            raise Rl6RunnerError(
                "rl6_benchmark_short_scenes_requires_tight_buckets")
        world, rank = _ddp_environment()
        if args.single_card_full_step and world > 1:
            raise Rl6RunnerError(
                "rl6_benchmark_full_step_requires_one_card",
                "single-card calibration cannot run under torchrun")
        if args.mode == "ddp" and world == 1 and args.device == "cuda":
            raise Rl6RunnerError(
                "rl6_benchmark_ddp_requires_torchrun",
                "launch with torchrun --nproc_per_node=2 ... --mode ddp")
        target = float(profile.get("target_roofline_pct", DEFAULT_TARGET_ROOFLINE_PCT))
        ncu_path = (args.ncu_dram_json or os.environ.get("FC_RL6_NCU_DRAM_JSON")
                    or os.environ.get("FC_SITE_NCU_DRAM_JSON") or None)
        ncu = load_ncu_evidence(ncu_path)
        ncu_unavailable_reason = (
            args.ncu_unavailable_reason
            or (ncu or {}).get("unavailable_reason")
            or os.environ.get("FC_RL6_NCU_UNAVAILABLE_REASON") or None)
        if ncu_unavailable_reason is not None:
            ncu_unavailable_reason = str(ncu_unavailable_reason)
        evidence: dict[str, Any] | None = None
        if args.system_evidence:
            source = Path(args.system_evidence)
            if not source.is_file():
                raise Rl6RunnerError("rl6_benchmark_system_evidence_missing",
                                     str(source))
            try:
                evidence = json.loads(source.read_bytes())
            except (OSError, ValueError) as error:
                raise Rl6RunnerError("rl6_benchmark_system_evidence_invalid",
                                     str(error)) from None
            if not isinstance(evidence, dict):
                raise Rl6RunnerError("rl6_benchmark_system_evidence_invalid")
        elif any(value is not None for value in (
                args.evidence_kind, args.measured_committed_rows_per_second,
                args.measured_env_core_ms, args.measured_ethernet_bytes_per_second,
                args.measured_nic_peak_bytes_per_second,
                args.measured_training_rows_per_second)):
            nic_peak = (args.measured_nic_peak_bytes_per_second
                        if args.measured_nic_peak_bytes_per_second is not None
                        else args.measured_ethernet_bytes_per_second)
            evidence = {
                "kind": args.evidence_kind or "measured_concurrent_1i2t",
                "committed_rows_per_second": args.measured_committed_rows_per_second,
                "env_core_ms": args.measured_env_core_ms,
                "env_cpu_source": ("proc_stat_worker_cpu"
                                   if args.measured_env_core_ms is not None else None),
                "env_cores": (args.measured_env_cores
                              if args.measured_env_cores is not None else args.env_cores),
                "nic_counter_source": "sysfs_delta" if nic_peak is not None else None,
                "nic_peak_dir_bytes_per_s": nic_peak,
                "nic_rx_bytes_per_s": args.measured_nic_rx_bytes_per_second,
                "nic_tx_bytes_per_s": args.measured_nic_tx_bytes_per_second,
                "ethernet_bytes_per_second": nic_peak,
                "training_rows_per_second": args.measured_training_rows_per_second,
            }
        if evidence is not None and ncu_unavailable_reason is None:
            relayed = (evidence.get("unavailable_reason")
                       or evidence.get("ncu_unavailable_reason"))
            if isinstance(relayed, str) and relayed.strip():
                ncu_unavailable_reason = relayed.strip()
        optimizer_rows = (int(profile["batch_rows"])
                          if profile.get("gradient_accumulation")
                          else args.microbatch_rows)
        hbm_peak = float(current_hardware().hbm_peak)
        hbm_deliverable = float(current_hardware().hbm_copy or current_hardware().hbm_peak)
        tight_buckets = bool(args.tight_buckets)
        short_scenes = bool(args.short_scenes)
        compile_mode = str(args.compile_mode)
        gates: dict[str, Any] = {}
        if args.mode in ("inference", "all") and rank == 0:
            gates["gate1_inference"] = run_inference_gate(
                model_arch=model_arch, device_name=args.device, rows=args.rows,
                microbatch=args.microbatch_rows, queue_depth=args.queue_depth,
                target_pct=target,
                hbm_evidence=(ncu or {}).get("inference"),
                use_compile=args.use_compile,
                compile_inference=bool(
                    args.compile_inference
                    or (args.mode in ("inference", "all") and args.compile_model)),
                tight_buckets=tight_buckets,
                short_scenes=short_scenes,
                action_bucket_8=bool(args.action_bucket_8),
                scene_len_override=int(args.scene_len),
                action_len_override=int(args.action_len),
                hbm_bytes_per_second=hbm_peak,
                hbm_deliverable_bytes_per_second=hbm_deliverable)
        if args.mode in ("train", "ddp", "all") and not args.single_card_full_step:
            training = run_training_gate(
                model_arch=model_arch, device_name=args.device, rows=args.rows,
                microbatch=args.microbatch_rows, steps=args.train_steps,
                world_size=world, rank=rank, target_pct=target,
                ddp_requested=args.mode == "ddp",
                optimizer_rows=optimizer_rows,
                hbm_evidence=(ncu or {}).get("training"),
                grad_accum_steps=args.grad_accum_steps,
                compile_model=args.compile_model,
                freeze_text_encoder=args.freeze_text_encoder,
                prefetch_workers=args.prefetch_workers,
                pin_memory=args.pin_memory,
                tight_buckets=tight_buckets,
                short_scenes=short_scenes,
                action_bucket_8=bool(args.action_bucket_8),
                compile_mode=compile_mode,
                scene_len_override=int(args.scene_len),
                action_len_override=int(args.action_len),
                hbm_bytes_per_second=hbm_peak,
                hbm_deliverable_bytes_per_second=hbm_deliverable)
            if rank == 0:
                gates["gate2_training"] = training
        if args.single_card_full_step and args.mode in ("train", "ddp", "all"):
            styles: list[tuple[int, int]] = []
            for item in str(args.full_step_microbatches).split(","):
                token = item.strip().lower()
                if not token:
                    continue
                left, _, right = token.partition("x")
                try:
                    styles.append((int(left), int(right)))
                except ValueError:
                    raise Rl6RunnerError(
                        "rl6_benchmark_invalid_microbatch_style", item) from None
            if not styles:
                raise Rl6RunnerError("rl6_benchmark_invalid_microbatch_style",
                                     str(args.full_step_microbatches))
            if rank == 0:
                gates["full_step_calibration"] = run_full_step_calibration(
                    model_arch=model_arch, device_name=args.device,
                    total_rows=int(args.full_step_rows),
                    scene_lens=None if args.action_bucket_8 else (96, 31),
                    action_len=8 if args.action_bucket_8 else 16,
                    action_bucket_8=bool(args.action_bucket_8),
                    microbatch_styles=tuple(styles),
                    steps=int(args.train_steps),
                    target_pct=target,
                    compile_model=bool(args.compile_model),
                    compile_mode=compile_mode,
                    tight_buckets=True,
                    short_scenes=short_scenes,
                    hbm_evidence=(ncu or {}).get("training"),
                    hbm_bytes_per_second=hbm_peak,
                    hbm_deliverable_bytes_per_second=hbm_deliverable)
        if rank != 0:
            return 0
        operator_floor = None
        if args.operator_floor:
            ref_gate = gates.get("gate2_training") or gates.get("gate1_inference") or {}
            ref_scene = int(ref_gate.get("scene_len") or args.scene_len or 96)
            ref_action = int(ref_gate.get("action_len") or args.action_len or 16)
            ref_step_ms = (
                float(ref_gate["step_ms_median"]) / max(1, int(ref_gate["grad_accum_steps"]))
                if "step_ms_median" in ref_gate else None
            )
            operator_floor = measure_operator_floor(
                model_arch=model_arch, device_name=args.device,
                microbatch=args.microbatch_rows,
                scene_len=ref_scene, action_len=ref_action,
                measured_step_ms=ref_step_ms)
        if "gate1_inference" in gates and "gate2_training" in gates:
            gates["gate3_roofline"] = run_system_gate(
                inference=gates["gate1_inference"], training=gates["gate2_training"],
                profile=profile, evidence=evidence,
                ncu_unavailable_reason=ncu_unavailable_reason,
                operator_floor=operator_floor)
        gate3 = gates.get("gate3_roofline")
        # With a complete 1i+2t audit, the report's pass fact is the hardware
        # Roofline gate itself; the isolated gate1/gate2 micro-benchmarks keep
        # their own `passed` flags and are never a substitute for Gate 3.
        calibration_only = (
            gate3 is None and "full_step_calibration" in gates
            and len(gates) == 1)
        overall = (False if calibration_only
                   else (bool(gate3.get("passed")) if gate3 is not None
                         else all(bool(gate.get("passed"))
                                  for gate in gates.values())))
        verdict = (
            gate3["verdict"] if gate3 is not None
            else ("CALIBRATION_ONLY_NOT_ADMITTED"
                  if (calibration_only and args.device == "cuda")
                  else ("ADMITTED" if overall else "PROJECTED_ONLY_NOT_ADMITTED")))
        report = {
            "schema": BENCHMARK_SCHEMA,
            "generated_at": _now_iso(),
            "mode": args.mode,
            "device": args.device,
            "model_arch": model_arch,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "profile_path": profile_path,
            "profile": profile,
            "targets": {
                "target_roofline_pct": target,
                "reference_rows_per_hour": float(profile.get(
                    "reference_rows_per_hour", DEFAULT_REFERENCE_ROWS_PER_HOUR)),
                "reference_is_baseline_only": True,
                "reference_is_required_floor": True,
                "target_env_core_ms": float(profile.get(
                    "target_env_core_ms", DEFAULT_TARGET_ENV_CORE_MS)),
                "continue_past_80_if_high_roi": bool(profile.get(
                    "continue_past_80_if_high_roi", True)),
            },
            "roofline_model": {
                "hardware": current_hardware().name,
                "bf16_tflops": current_hardware().bf16_tflops,
                "hbm_bytes_per_second": hbm_peak,
                "hbm_copy_measured_bytes_per_second": current_hardware().hbm_copy,
                "ten_gigabit_bytes_per_second": TEN_GIGABIT_BYTES_PER_S,
                "flops_per_row": {
                    arch: {"fwd": values[0], "fwd_bwd": values[1]}
                    for arch, values in RL6_ARCHITECTURE_FLOPS.items()
                },
                "drift": {
                    arch: release_roofline_estimate(arch)
                    for arch in RL6_ARCHITECTURE_FLOPS
                },
                "canonical_shape": {
                    "scene_len": RL6_CANONICAL_SCENE_LEN,
                    "action_len": RL6_CANONICAL_ACTION_LEN,
                },
            },
            "gates": gates,
            "operator_floor": operator_floor,
            "system_evidence": evidence,
            "ncu_dram_evidence": bool(ncu),
            "ncu_unavailable_reason": ncu_unavailable_reason,
            "ncu_counters_waived": bool(
                gate3 is not None and gate3.get("ncu_counters_waived")),
            "passed": overall,
            "verdict": verdict,
        }
        if (float(getattr(args, "steady_window_seconds", 0.0) or 0.0) > 0.0
                or int(getattr(args, "steady_td_rows", 0) or 0) > 0):
            report["r20_steady_window"] = evaluate_r20_steady_window(
                steady_window_seconds=float(args.steady_window_seconds or 0.0),
                steady_td_rows=int(args.steady_td_rows or 0),
                profile=profile,
                inference=gates.get("gate1_inference"),
                training=gates.get("gate2_training"),
                system_evidence=evidence,
                target_roofline_pct=target)
        output_dir = Path(args.output_dir) if args.output_dir else (
            Path.cwd() / "rl6-benchmark")
        json_path, markdown_path = _write_report(report, output_dir)
        print(json.dumps({
            "schema": BENCHMARK_SCHEMA,
            "passed": overall,
            "verdict": report["verdict"],
            "json": str(json_path),
            "markdown": str(markdown_path),
            "target_roofline_pct": target,
            "tightest_util_pct": (gate3["tightest_util_pct"]
                                  if gate3 is not None else None),
            "tightest_bound": gate3["tightest_bound"] if gate3 is not None else None,
            "hardware_roofline_util_pct": (gate3["hardware_roofline_util_pct"]
                                           if gate3 is not None else None),
            "operator_floor_util_pct": (gate3.get("operator_floor_util_pct")
                                        if gate3 is not None else None),
            "hardware_tightest_bound": (gate3["hardware_tightest_bound"]
                                        if gate3 is not None else None),
            "env_cpu_util_pct": (gate3["env_cpu_util_pct"]
                                 if gate3 is not None else None),
            "env_core_ms": gate3["env_core_ms"] if gate3 is not None else None,
            "cpu_starving_gpu": (gate3["cpu_starving_gpu"]
                                 if gate3 is not None else None),
            "system_rows_per_hour": (gate3["system_rows_per_hour"]
                                    if gate3 is not None else None),
            "system_rows_per_hour_measured": (
                gate3.get("system_rows_per_hour_measured")
                if gate3 is not None else None),
            "system_rows_per_hour_source": (
                gate3.get("system_rows_per_hour_source")
                if gate3 is not None else None),
            "projected_system_rows_per_hour": (
                gate3.get("projected_system_rows_per_hour")
                if gate3 is not None else None),
            "hardware_roofline_measured": (
                gate3.get("hardware_roofline_measured")
                if gate3 is not None else None),
            "env_cpu_util_measured": (
                gate3.get("env_cpu_util_measured")
                if gate3 is not None else None),
            "successful_optimizer_td_rows": (gate3.get("successful_optimizer_td_rows")
                                             if gate3 is not None else None),
            "successful_optimizer_td_rows_per_second": (
                gate3.get("successful_optimizer_td_rows_per_second")
                if gate3 is not None else None),
            "commit_ack_delivered": (gate3.get("commit_ack_delivered")
                                     if gate3 is not None else None),
            "commit_ack_per_s": (gate3.get("commit_ack_per_s")
                                 if gate3 is not None else None),
            "commit_ack_rows_per_hour": (gate3.get("commit_ack_rows_per_hour")
                                         if gate3 is not None else None),
            "td_conversion_ratio": (gate3.get("td_conversion_ratio")
                                    if gate3 is not None else None),
            "reference_rows_per_hour": report["targets"]["reference_rows_per_hour"],
            "ncu_unavailable_reason": ncu_unavailable_reason,
            "ncu_counters_waived": bool(
                gate3 is not None and gate3.get("ncu_counters_waived")),
        }, indent=2, sort_keys=True))
        if overall:
            return 0
        # Strict by default: a failed/projected gate exits non-zero.  The one
        # explicit local CPU dry-run escape hatch must be requested by flag and
        # is ignored as soon as any measured evidence or ncu counters are given.
        projected = gate3 is None or gate3.get("verdict") == "PROJECTED_ONLY_NOT_ADMITTED"
        if (args.allow_projected_exit_zero and args.device == "cpu" and projected
                and args.system_evidence is None and ncu_path is None):
            return 0
        return 1
    except (Rl6RunnerError, Rl6CheckpointError) as error:
        print(json.dumps({"schema": BENCHMARK_SCHEMA,
                          "failed": getattr(error, "code", type(error).__name__),
                          "detail": str(error)}, indent=2))
        return 2


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())
