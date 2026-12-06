#!/usr/bin/env python3
"""Friday RL6 Roofline benchmark and gate harness (1 inference + 2 training cards).

Three gates, each measured on a real immutable ``ColumnarWirePage`` fixture
encoded through the production ``stpd/p1-v3-wire-1`` codec (no private test
schema, no JSON round trip):

1. ``inference`` -- single-card throughput, queue-bounded latency, eager vs
   bucketed CUDA-graph parity (``max|dlogp| <= 1e-4``) and GPU compute + HBM
   Roofline utilisation.
2. ``train`` / ``ddp`` -- MFast fwd+bwd throughput, exact MFU, HBM Roofline and
   the step breakdown (``decode_ms``, ``h2d_ms``, ``fwd_bwd_ms``,
   ``allreduce_ms``, ``snapshot_ms``, ``opt_ms``).  ``ddp`` is launched under
   ``torchrun --nproc_per_node=2`` and reports the real per-rank process group.
3. ``all`` -- the ``1i+2t`` system audit: the sustained rows/h of the split
   layout is ``min(single-card inference, two-card training)``; every hardware
   bound (Compute / HBM / 10GbE / Env CPU) is reported with its utilisation, the
   tightest one against the ``target_roofline_pct = 80`` hard target, the gap,
   and the next-bottleneck headroom recommendations.  ``100M`` successful TD
   rows/h is printed only as the reference baseline: it is never the stop rule
   and never gates the result.

Runs on CPU (projected hardware numbers, useful for the harness smoke) and on
CUDA (real A100 measurements).  Emits ``rl6-benchmark.json`` and
``rl6-benchmark.md`` under ``--output-dir``.

    python tools/friday/fastchain/rl6_benchmark.py --mode all --device cpu --rows 8
    python tools/friday/fastchain/rl6_benchmark.py --mode inference --device cuda
    torchrun --nproc_per_node=2 tools/friday/fastchain/rl6_benchmark.py --mode ddp
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import torch
from stpd.p1.rl6_forward import (
    CudaGraphBucketRunner,
    check_zero_lag_logp_parity,
)
from stpd.p1.rl6_model import (
    Rl6GpuBatch,
    Rl6MFast,
    analytical_parameter_count,
    estimate_flops_per_row,
)
from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.rl.rl6_checkpoint import (
    Rl6CheckpointError,
    Rl6WeightPublisher,
    model_config_for_arch,
)
from stpd.rl.rl6_runner import (
    A100_BF16_TFLOPS,
    A100_HBM_BYTES_PER_S,
    RL6_ARCHITECTURE_FLOPS,
    RL6_CANONICAL_ACTION_LEN,
    RL6_CANONICAL_SCENE_LEN,
    TEN_GIGABIT_BYTES_PER_S,
    Rl6AdvantageConfig,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6RunnerError,
    Rl6TrainConfig,
    build_fixture_page,
    mfu_percent,
    release_roofline_estimate,
    rl6_flops_per_row,
    write_fixture_run,
)
from torch import nn

BENCHMARK_SCHEMA = "stpd/rl6-benchmark-1"
PROFILE_SCHEMA = "spireagent/friday-fastchain-rl6-profile-1"
DEFAULT_TARGET_ROOFLINE_PCT = 80.0
DEFAULT_REFERENCE_ROWS_PER_HOUR = 100_000_000.0
DEFAULT_TARGET_ENV_CORE_MS = 5.0
DEFAULT_ENV_CORES = 304.0
DEFAULT_MICROBATCH_ROWS = 256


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


def _activation_bytes_per_row(config: Any, scene_len: int, action_len: int) -> float:
    """An explicit HBM accounting of one row's activation stream (bytes).

    Per scene layer the row reads and writes the ``d_model`` stream, writes and
    re-reads the attention scores and probabilities; the action cross layer does
    the same at ``action_len``.  The point is a documented, auditable number, not
    a profiler trace: the benchmark reports it beside the measured utilisation so
    a drift in the model shape cannot silently change the roofline story.
    """
    element = 2  # BF16 activation stream
    scene_per_layer = 2 * scene_len * config.d_model * element
    attention_per_layer = 2 * config.n_heads * scene_len * scene_len * element
    cross = 2 * action_len * config.d_model * element
    cross_attention = 2 * config.n_heads * action_len * scene_len * element
    return float(config.n_layers * (scene_per_layer + attention_per_layer)
                 + config.action_cross_layers * (cross + cross_attention))


def _inference_bytes_per_row(config: Any, model_bytes: int, microbatch: int,
                             scene_len: int, action_len: int) -> float:
    return (_activation_bytes_per_row(config, scene_len, action_len)
            + model_bytes / max(1, microbatch))


def _training_bytes_per_row(config: Any, model_bytes: int, microbatch: int,
                            scene_len: int, action_len: int) -> float:
    # fwd+bwd activations, then per step the parameter read/write, gradient and
    # two AdamW moments amortised over the microbatch.
    return (2.0 * _activation_bytes_per_row(config, scene_len, action_len)
            + 6.0 * model_bytes / max(1, microbatch))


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


def _model_bytes(model: Rl6MFast) -> int:
    return int(sum(parameter.numel() * parameter.element_size()
                   for parameter in model.parameters()))


def run_inference_gate(*, model_arch: str, device_name: str, rows: int,
                       microbatch: int, queue_depth: int, target_pct: float
                       ) -> dict[str, Any]:
    """Gate 1: single-card inference throughput, latency, parity, roofline."""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Rl6RunnerError("rl6_benchmark_cuda_unavailable")
    config = model_config_for_arch(model_arch)
    rows = max(1, rows)
    microbatch = max(1, min(microbatch, rows))
    page, vocabulary = build_fixture_page(rows, page_id="rl6-bench-inference")
    decode_started = time.perf_counter()
    decoded = [page.decode(index, vocabulary=vocabulary) for index in range(rows)]
    decode_ms = (time.perf_counter() - decode_started) * 1000.0
    chunks = [decoded[start:start + microbatch] for start in range(0, rows, microbatch)]
    batches = [wire_rows_to_gpu_batch(chunk, vocabulary=vocabulary, device="cpu")
               for chunk in chunks]
    batches = [batch.to(device) for batch in batches]
    torch.manual_seed(7)
    model = Rl6MFast(config).to(device).eval()
    # A100 inference is a BF16 stream (the strict-FP32 score head disables
    # autocast internally); CPU keeps FP32 because autocast there is slower and
    # is not the roofline this report projects.
    precision = torch.autocast(device_type="cuda", dtype=torch.bfloat16) \
        if device.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad(), precision:
        model(batches[0])
    _sync(device)
    latencies: list[float] = []
    total_rows = 0
    began = time.perf_counter()
    with torch.no_grad(), precision:
        for batch in batches:
            _sync(device)
            started = time.perf_counter()
            model(batch)
            _sync(device)
            latencies.append((time.perf_counter() - started) * 1000.0)
            total_rows += batch.batch_size
    elapsed = time.perf_counter() - began
    rows_per_second = total_rows / elapsed if elapsed > 0 else 0.0
    p95 = _percentile(latencies, 0.95) / 1000.0
    batch_rows = batches[0].batch_size if batches else microbatch
    queue_bound = (queue_depth * batch_rows / p95) if p95 > 0 else 0.0
    # The A100 projection streams BF16 weights regardless of the host dtype.
    model_bytes = int(analytical_parameter_count(config)) * 2
    scene_len, action_len = batches[0].scene_len, batches[0].action_len
    inference_bytes = _inference_bytes_per_row(
        config, model_bytes, batch_rows, scene_len, action_len)
    compute_util = 100.0 * rows_per_second * rl6_flops_per_row(
        model_arch, forward_and_backward=False) / (A100_BF16_TFLOPS * 1e12)
    hbm_util = 100.0 * rows_per_second * inference_bytes / A100_HBM_BYTES_PER_S
    parity: dict[str, Any]
    try:
        runner = CudaGraphBucketRunner(model)
        report = check_zero_lag_logp_parity(model, _BucketRunnerModule(runner), batches[0])
        parity = {
            "passed": True,
            "max_abs_logp_delta": float(report["max_abs_logp_delta"]),
            "greedy_agreement": float(report["greedy_agreement"]),
            "mode": ("cuda_graph" if runner.captures else "eager_fallback"),
            "graph_captures": runner.captures,
            "graph_replays": runner.replays,
            "tolerance": 1e-4,
        }
    except ValueError as error:
        parity = {"passed": False, "error": str(error), "tolerance": 1e-4}
    tightest_util = max(compute_util, hbm_util)
    return {
        "gate": "inference",
        "device": device_name,
        "projected_hardware": "A100-80GB-BF16",
        "inference_precision": "bf16" if device.type == "cuda" else "fp32",
        "model_arch": model_arch,
        "rows": total_rows,
        "microbatch_rows": batch_rows,
        "batches": len(batches),
        "elapsed_seconds": elapsed,
        "rows_per_second": rows_per_second,
        "rows_per_hour": rows_per_second * 3600.0,
        "decode_ms": decode_ms,
        "latency_ms_p50": _percentile(latencies, 0.50),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "queue_depth": queue_depth,
        "queue_bounded_rows_per_second": queue_bound,
        "queue_bounded_rows_per_hour": queue_bound * 3600.0,
        "compute_util_pct": compute_util,
        "hbm_util_pct": hbm_util,
        "tightest_util_pct": tightest_util,
        "computing_flops_per_row": float(estimate_flops_per_row(config, scene_len, action_len)),
        "published_flops_per_row": rl6_flops_per_row(model_arch, forward_and_backward=False),
        "inference_bytes_per_row": inference_bytes,
        "wire_bytes_per_row": page.bytes_total / page.row_count,
        "model_bytes": model_bytes,
        "scene_len": scene_len,
        "action_len": action_len,
        "eager_graph_parity": parity,
        "target_roofline_pct": target_pct,
        "gap_to_target_pct": target_pct - tightest_util,
        "passed": bool(parity["passed"] and tightest_util >= target_pct),
    }


def _slice_indices(indices: list[int], start: int, count: int) -> list[int]:
    if not indices:
        raise Rl6RunnerError("rl6_benchmark_empty_dataset")
    return [indices[(start + offset) % len(indices)] for offset in range(count)]


def run_training_gate(*, model_arch: str, device_name: str, rows: int, microbatch: int,
                      steps: int, world_size: int, rank: int, target_pct: float,
                      ddp_requested: bool) -> dict[str, Any]:
    """Gate 2 (single card or DDP): throughput, exact MFU, HBM and breakdown."""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Rl6RunnerError("rl6_benchmark_cuda_unavailable")
    rows = max(1, rows)
    microbatch = max(1, min(microbatch, rows))
    if world_size > 1 and device.type != "cuda":
        raise Rl6RunnerError("rl6_benchmark_ddp_requires_cuda")
    if ddp_requested and world_size == 1 and device.type == "cuda":
        raise Rl6RunnerError("rl6_benchmark_ddp_requires_torchrun_nproc_per_node_2")
    fixture_root = Path(tempfile.mkdtemp(prefix="rl6-bench-train-"))
    fixture = write_fixture_run(fixture_root, rows=max(rows, 64), page_size=64)
    dataset = fixture.dataset()
    config = Rl6LiveConfig(
        model_arch=model_arch,
        train=Rl6TrainConfig(dataset_rows=16384, microbatch_rows=microbatch,
                             target_kl=0.0),
        device=device_name, seed=11, world_size=world_size, rank=rank,
        publish_dir=None, publish_every=1, sync_timing=True, threads=0,
        advantage=Rl6AdvantageConfig(norm="by_combat", combat_end_kappa=0.5))
    trainer = Rl6LiveTrainer(config, vocabulary=fixture.vocabulary)
    indices = dataset.rank_indices(rank, world_size)
    measured_steps = max(1, steps)
    history: list[dict[str, Any]] = []
    wall_ms: list[float] = []
    for step in range(measured_steps + 1):  # first step is a warm-up
        chunk = _slice_indices(indices, step * microbatch, microbatch)
        started = time.perf_counter()
        prepared = dataset.batch(chunk)
        telemetry = trainer.step_ppo(prepared)
        wall_ms.append((time.perf_counter() - started) * 1000.0)
        if step > 0:
            history.append(telemetry)
    if not history:
        history.append(telemetry)
    counted_rows = sum(int(entry["rows"]) for entry in history)
    update_seconds = sum(float(entry["update_ms"]) for entry in history) / 1000.0
    wall_seconds = sum(wall_ms[1:]) / 1000.0
    rows_per_second = counted_rows / update_seconds if update_seconds > 0 else 0.0
    e2e_rows_per_second = counted_rows / wall_seconds if wall_seconds > 0 else 0.0
    snapshot_started = time.perf_counter()
    checkpoint = trainer.snapshot()
    snapshot_ms = (time.perf_counter() - snapshot_started) * 1000.0
    publisher = Rl6WeightPublisher(
        Path(tempfile.mkdtemp(prefix="rl6-bench-publish-")), keep_recent=2)
    publish_started = time.perf_counter()
    publisher.publish(checkpoint)
    publish_ms = (time.perf_counter() - publish_started) * 1000.0
    model_bytes = int(analytical_parameter_count(trainer.model_config)) * 2
    scene_len = prepared.batch.scene_len
    action_len = prepared.batch.action_len
    training_bytes = _training_bytes_per_row(
        trainer.model_config, model_bytes, microbatch, scene_len, action_len)
    compute_util = mfu_percent(model_arch, rows_per_second, world_size)
    hbm_util = 100.0 * rows_per_second * training_bytes / (A100_HBM_BYTES_PER_S * world_size)
    breakdown = {
        "decode_ms": _mean([float(entry["decode_ms"]) for entry in history]),
        "h2d_ms": _mean([float(entry["h2d_ms"]) for entry in history]),
        "fwd_bwd_ms": _mean([float(entry["fwd_bwd_ms"]) for entry in history]),
        "allreduce_ms": _mean([float(entry["allreduce_ms"]) for entry in history]),
        "snapshot_ms": snapshot_ms,
        "publish_ms": publish_ms,
        "opt_ms": _mean([float(entry["opt_ms"]) for entry in history]),
        "update_ms": _mean([float(entry["update_ms"]) for entry in history]),
        "wall_ms": _mean(wall_ms[1:]),
    }
    return {
        "gate": "ddp" if world_size > 1 else "train",
        "device": device_name,
        "projected_hardware": "A100-80GB-BF16 (dense)",
        "model_arch": model_arch,
        "world_size": world_size,
        "rank": rank,
        "ddp_active": bool(trainer.ddp is not None),
        "ddp_requested": bool(ddp_requested),
        "rows": counted_rows,
        "measured_steps": len(history),
        "microbatch_rows": microbatch,
        "rows_per_second": rows_per_second,
        "rows_per_hour": rows_per_second * 3600.0,
        "e2e_rows_per_second": e2e_rows_per_second,
        "e2e_rows_per_hour": e2e_rows_per_second * 3600.0,
        "mfu_pct": compute_util,
        "e2e_mfu_pct": mfu_percent(model_arch, e2e_rows_per_second, world_size),
        "hbm_util_pct": hbm_util,
        "tightest_util_pct": max(compute_util, hbm_util),
        "step_breakdown_ms": breakdown,
        "training_bytes_per_row": training_bytes,
        "model_bytes": model_bytes,
        "scene_len": scene_len,
        "action_len": action_len,
        "last_telemetry": history[-1],
        "target_roofline_pct": target_pct,
        "gap_to_target_pct": target_pct - max(compute_util, hbm_util),
        "passed": bool(max(compute_util, hbm_util) >= target_pct),
        "fixture_root": str(fixture_root),
    }


def _bound_capacity_rows_per_second(name: str, *, inference: dict[str, Any],
                                    training: dict[str, Any], profile: dict[str, Any]
                                    ) -> float:
    """Rows/s at 100% of one hardware bound for the whole ``1i+2t`` system."""
    train_cards = 2.0  # the audit layout is 1 inference + 2 training cards
    if name == "compute":
        inference_capacity = A100_BF16_TFLOPS * 1e12 / rl6_flops_per_row(
            inference["model_arch"], forward_and_backward=False)
        training_capacity = (train_cards * A100_BF16_TFLOPS * 1e12
                             / rl6_flops_per_row(training["model_arch"],
                                                 forward_and_backward=True))
        return min(inference_capacity, training_capacity)
    if name == "hbm":
        inference_capacity = (A100_HBM_BYTES_PER_S
                              / max(1.0, float(inference["inference_bytes_per_row"])))
        training_capacity = (train_cards * A100_HBM_BYTES_PER_S
                             / max(1.0, float(training["training_bytes_per_row"])))
        return min(inference_capacity, training_capacity)
    if name == "ethernet":
        wire_bytes = float(profile.get("wire_bytes_per_row", 0.0))
        if wire_bytes <= 0:
            wire_bytes = float(inference.get("wire_bytes_per_row", 0.0))
        if wire_bytes <= 0:
            wire_bytes = 4096.0  # conservative page row with padding
        return TEN_GIGABIT_BYTES_PER_S / wire_bytes
    if name == "env_cpu":
        core_ms = float(profile.get("target_env_core_ms", DEFAULT_TARGET_ENV_CORE_MS))
        cores = float(profile.get("env_cores", DEFAULT_ENV_CORES))
        return cores / max(1e-9, core_ms / 1000.0)
    raise Rl6RunnerError("rl6_benchmark_unknown_bound", name)


def _recommendations(tightest: str, gap: float, passed: bool) -> list[str]:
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
    out = list(actions[tightest])
    if passed:
        out.insert(0, ">= 80% Roofline reached; continue while high ROI and keep "
                      "re-auditing, because the next bound moves once this one clears")
    else:
        out.insert(0, f"close the {gap:.1f}-point gap on the {tightest} bound first; "
                      "the other bounds have more headroom and raising them will not move "
                      "the system rate")
    return out


def run_system_gate(*, inference: dict[str, Any], training: dict[str, Any],
                    profile: dict[str, Any]) -> dict[str, Any]:
    """Gate 3: the ``1i+2t`` Roofline audit and next-bottleneck headroom."""
    target = float(profile.get("target_roofline_pct", DEFAULT_TARGET_ROOFLINE_PCT))
    reference = float(profile.get("reference_rows_per_hour",
                                  DEFAULT_REFERENCE_ROWS_PER_HOUR))
    world = max(1, int(training["world_size"]))
    inference_per_second = float(inference["rows_per_second"])
    training_per_second = float(training["rows_per_hour"]) / 3600.0 * (2.0 / world)
    system_per_second = min(inference_per_second, training_per_second)
    system_per_hour = system_per_second * 3600.0
    capacities = {
        name: _bound_capacity_rows_per_second(
            name, inference=inference, training=training, profile=profile)
        for name in ("compute", "hbm", "ethernet", "env_cpu")
    }
    bounds = {
        name: {
            "capacity_rows_per_second": capacity,
            "capacity_rows_per_hour": capacity * 3600.0,
            "util_pct": 100.0 * system_per_second / capacity if capacity > 0 else 0.0,
            "target_80_rows_per_hour": 0.8 * capacity * 3600.0,
        }
        for name, capacity in capacities.items()
    }
    tightest = max(bounds, key=lambda name: bounds[name]["util_pct"])
    tightest_util = float(bounds[tightest]["util_pct"])
    gap = target - tightest_util
    passed = bool(tightest_util >= target)
    ordered = sorted(bounds, key=lambda name: bounds[name]["util_pct"], reverse=True)
    headroom = [
        {
            "bound": name,
            "util_pct": bounds[name]["util_pct"],
            "headroom_rows_per_hour_at_80pct": bounds[name]["target_80_rows_per_hour"],
            "headroom_factor_over_current": (
                bounds[name]["target_80_rows_per_hour"] / system_per_hour
                if system_per_hour > 0 else 0.0),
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
        "inference_rows_per_hour": inference["rows_per_hour"],
        "training_rows_per_hour_two_cards": training["rows_per_hour"] * (2.0 / world),
        "target_roofline_pct": target,
        "reference_rows_per_hour": reference,
        "reference_is_baseline_only": True,
        "reference_note": ("100M successful TD rows/h is the historical reference "
                           "milestone only; the hard target is the 80% hardware Roofline"),
        "reference_attainment_pct": (100.0 * system_per_hour / reference
                                     if reference > 0 else 0.0),
        "tightest_bound": tightest,
        "tightest_util_pct": tightest_util,
        "gap_to_target_pct": gap,
        "passed": passed,
        "continue_past_80_if_high_roi": continue_past,
        "bounds": bounds,
        "next_bottleneck_headroom": headroom,
        "recommendations": _recommendations(tightest, gap, passed),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# RL6 Friday Roofline Benchmark",
        "",
        f"- generated: `{report['generated_at']}`",
        (f"- mode: `{report['mode']}`  device: `{report['device']}`  "
        f"model: `{report['model_arch']}`"),
        (f"- hard target: **{report['targets']['target_roofline_pct']:.1f}% Roofline**; "
        f"reference milestone (baseline only): "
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
            f"| rows/s | {gate1['rows_per_second']:,.1f} |",
            f"| rows/h | {gate1['rows_per_hour']:,.0f} |",
            (f"| latency p50 / p95 (ms) | {gate1['latency_ms_p50']:.2f} / "
            f"{gate1['latency_ms_p95']:.2f} |"),
            f"| queue-bounded rows/h | {gate1['queue_bounded_rows_per_hour']:,.0f} |",
            f"| compute util | {gate1['compute_util_pct']:.1f}% |",
            f"| HBM util | {gate1['hbm_util_pct']:.1f}% |",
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
            f"| rows/s | {gate2['rows_per_second']:,.1f} |",
            f"| rows/h | {gate2['rows_per_hour']:,.0f} |",
            f"| MFU | {gate2['mfu_pct']:.1f}% |",
            f"| HBM util | {gate2['hbm_util_pct']:.1f}% |",
            (f"| decode / h2d / fwd+bwd / allreduce / opt / snapshot (ms) | "
            f"{breakdown['decode_ms']:.2f} / {breakdown['h2d_ms']:.2f} / "
            f"{breakdown['fwd_bwd_ms']:.2f} / {breakdown['allreduce_ms']:.2f} / "
            f"{breakdown['opt_ms']:.2f} / {breakdown['snapshot_ms']:.2f} |"),
            "",
        ]
    gate3 = report["gates"].get("gate3_roofline")
    if gate3 is not None:
        lines += [
            "## Gate 3 - 1i+2t Roofline audit",
            "",
            f"- system rate: **{gate3['system_rows_per_hour']:,.0f} rows/h**",
            (f"- tightest bound: **{gate3['tightest_bound']} at "
            f"{gate3['tightest_util_pct']:.1f}%**"),
            (f"- gap to {gate3['target_roofline_pct']:.0f}%: "
            f"**{gate3['gap_to_target_pct']:.1f} points**"),
            (f"- reference milestone attainment: "
            f"{gate3['reference_attainment_pct']:.1f}% "
            f"(baseline only, never a stop rule)"),
            "",
            "| bound | util | capacity rows/h | rows/h at 80% |",
            "| --- | --- | --- | --- |",
        ]
        for name, bound in gate3["bounds"].items():
            lines.append(
                f"| {name} | {bound['util_pct']:.1f}% | "
                f"{bound['capacity_rows_per_hour']:,.0f} | "
                f"{bound['target_80_rows_per_hour']:,.0f} |")
        lines += ["", "### Next-bottleneck headroom", ""]
        for entry in gate3["next_bottleneck_headroom"]:
            lines.append(
                f"- `{entry['bound']}` at {entry['util_pct']:.1f}%: "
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RL6 Friday Roofline benchmark")
    parser.add_argument("--mode", choices=("inference", "train", "ddp", "all"),
                        default="all")
    parser.add_argument("--model", choices=("mfast_256", "mfast_192"), default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=32,
                        help="rows per measured gate batch (default 32; smoke-safe)")
    parser.add_argument("--microbatch-rows", type=int, default=DEFAULT_MICROBATCH_ROWS)
    parser.add_argument("--queue-depth", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--profile", type=str, default=None,
                        help="RL6 Friday TOML profile (default tools/friday/fastchain/"
                             "rl6-100m.toml when present)")
    parser.add_argument("--target-roofline-pct", type=float, default=None)
    parser.add_argument("--env-core-ms", type=float, default=None)
    parser.add_argument("--env-cores", type=float, default=None)
    return parser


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
        model_arch = args.model or str(profile.get("primary_model", "mfast_256"))
        if model_arch not in RL6_ARCHITECTURE_FLOPS:
            raise Rl6RunnerError("rl6_benchmark_unknown_model", model_arch)
        world, rank = _ddp_environment()
        if args.mode == "ddp" and world == 1 and args.device == "cuda":
            raise Rl6RunnerError(
                "rl6_benchmark_ddp_requires_torchrun",
                "launch with torchrun --nproc_per_node=2 ... --mode ddp")
        target = float(profile.get("target_roofline_pct", DEFAULT_TARGET_ROOFLINE_PCT))
        gates: dict[str, Any] = {}
        if args.mode in ("inference", "all") and rank == 0:
            gates["gate1_inference"] = run_inference_gate(
                model_arch=model_arch, device_name=args.device, rows=args.rows,
                microbatch=args.microbatch_rows, queue_depth=args.queue_depth,
                target_pct=target)
        if args.mode in ("train", "ddp", "all"):
            training = run_training_gate(
                model_arch=model_arch, device_name=args.device, rows=args.rows,
                microbatch=args.microbatch_rows, steps=args.train_steps,
                world_size=world, rank=rank, target_pct=target,
                ddp_requested=args.mode == "ddp")
            if rank == 0:
                gates["gate2_training"] = training
        if rank != 0:
            return 0
        if "gate1_inference" in gates and "gate2_training" in gates:
            gates["gate3_roofline"] = run_system_gate(
                inference=gates["gate1_inference"], training=gates["gate2_training"],
                profile=profile)
        gate3 = gates.get("gate3_roofline")
        overall = all(bool(gate.get("passed")) for gate in gates.values())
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
                "target_env_core_ms": float(profile.get(
                    "target_env_core_ms", DEFAULT_TARGET_ENV_CORE_MS)),
                "continue_past_80_if_high_roi": bool(profile.get(
                    "continue_past_80_if_high_roi", True)),
            },
            "roofline_model": {
                "a100_bf16_tflops": A100_BF16_TFLOPS,
                "a100_hbm_bytes_per_second": A100_HBM_BYTES_PER_S,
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
            "passed": overall,
        }
        output_dir = Path(args.output_dir) if args.output_dir else (
            Path.cwd() / "rl6-benchmark")
        json_path, markdown_path = _write_report(report, output_dir)
        print(json.dumps({
            "schema": BENCHMARK_SCHEMA,
            "passed": overall,
            "json": str(json_path),
            "markdown": str(markdown_path),
            "target_roofline_pct": target,
            "tightest_util_pct": (gate3["tightest_util_pct"]
                                  if gate3 is not None else None),
            "tightest_bound": gate3["tightest_bound"] if gate3 is not None else None,
            "system_rows_per_hour": (gate3["system_rows_per_hour"]
                                    if gate3 is not None else None),
            "reference_rows_per_hour": report["targets"]["reference_rows_per_hour"],
        }, indent=2, sort_keys=True))
        return 0
    except (Rl6RunnerError, Rl6CheckpointError) as error:
        print(json.dumps({"schema": BENCHMARK_SCHEMA,
                          "failed": getattr(error, "code", type(error).__name__),
                          "detail": str(error)}, indent=2))
        return 2


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())
