"""Sprint 4C: benchmark-gate accounting and the honest ERR_NVGPUCTRPERM waiver.

Gate 2 must divide a *global* DDP row count by the card count (the old code used
rank 0's local rows against ``world_size`` cards, halving the reported MFU).
Gate 3 must admit a real 1i+2t run when Nsight Compute counters are blocked
cluster-wide with ``ERR_NVGPUCTRPERM`` -- with no fabricated HBM percentage --
and must keep refusing when the reason is absent, the Compute/NIC Roofline is
below target, the CPU starves the GPU, or the 100M rows/h floor is missed.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from stpd.rl.rl6_runner import mfu_percent_at_shape

ROOT = Path(__file__).resolve().parents[2]
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"
BENCHMARK = FASTCHAIN / "rl6_benchmark.py"
ARCH = "mfast_256"
SCENE, ACTION = 128, 32


def _benchmark():
    sys.path.insert(0, str(FASTCHAIN))
    try:
        return __import__("rl6_benchmark")
    finally:
        sys.path.remove(str(FASTCHAIN))


def _profile() -> dict:
    return {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 304.0, "target_env_core_ms": 5.0,
        "continue_past_80_if_high_roi": True, "fallback_model": "mfast_192",
        "wire_bytes_per_row": 4096.0,
    }


def _gates(rate: float, utilization: float, *, world: int = 2,
           hbm_admitted: bool = True):
    """Inference/training gate dicts whose Compute MFU is ``utilization``."""
    capacity = rate / utilization
    inference = {
        "model_arch": ARCH, "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0,
        "computing_flops_per_row": 312.0e12 / capacity,
        "inference_bytes_per_row": 1.0e6, "admitted_bytes_per_row": 1.0e6,
        "wire_bytes_per_row": 4096.0, "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": ("measured_ncu_dram" if hbm_admitted
                                  else "analytical_estimate"),
                         "admitted": hbm_admitted},
    }
    training = {
        "model_arch": ARCH, "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0, "world_size": world,
        "ddp_active": True,
        "computing_flops_per_row": world * 312.0e12 / capacity,
        "training_bytes_per_row": 1.0e7, "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": ("measured_ncu_dram" if hbm_admitted
                                  else "analytical_estimate"),
                         "admitted": hbm_admitted},
    }
    return inference, training


def _evidence(rate: float, *, rows: int | None = None,
              core_ms: float = 0.5, cores: int = 304) -> dict:
    delivered = rows if rows is not None else int(rate * 3600.0)
    nic = rate * 4096.0 * 1.1
    return {
        "kind": "measured_concurrent_1i2t",
        "window_seconds": 3600.0,
        "successful_optimizer_td_rows": delivered,
        "commit_ack_delivered": delivered,
        "committed_rows_per_second": rate,
        "env_core_ms": core_ms,
        "env_cpu_source": "proc_stat_worker_cpu",
        "env_cores": cores,
        "nic_interface": "eth0",
        "nic_counter_source": "sysfs_delta",
        "nic_peak_dir_bytes_per_s": nic,
        "nic_rx_bytes_per_s": nic,
        "nic_tx_bytes_per_s": 1.0e6,
        "training_rows_per_second": rate,
    }


def test_gate2_ddp_global_rows_fix_the_two_times_mfu_undercount():
    benchmark = _benchmark()
    per_rank_rate = 90_000.0
    # The old accounting: rank-0 rate against two cards -> half the true MFU.
    old = mfu_percent_at_shape(ARCH, per_rank_rate, 2, SCENE, ACTION)
    global_rate = per_rank_rate * 2
    fixed = mfu_percent_at_shape(ARCH, global_rate, 2, SCENE, ACTION)
    assert fixed == pytest.approx(2.0 * old, rel=1e-12)
    # Global rows over both cards equal one card's full utilisation; the
    # all-reduce helper must return exactly the summed local count.
    assert benchmark._all_rank_rows(1_000, torch.device("cpu")) == 1_000


def test_gate2_cpu_reports_both_rates_and_runs_accumulation(tmp_path):
    benchmark = _benchmark()
    report = benchmark.run_training_gate(
        model_arch="mfast_192", device_name="cpu", rows=8, microbatch=4,
        steps=1, world_size=1, rank=0, target_pct=80.0, ddp_requested=False,
        grad_accum_steps=2, prefetch_workers=2)
    assert report["grad_accum_steps"] == 2
    assert report["rows_per_optimizer_step"] == 8
    assert report["rows"] == report["rows_per_rank"] == report["global_counted_rows"]
    assert report["rows_per_second"] == pytest.approx(
        report["global_rows_per_second"])
    assert report["per_rank_rows_per_second"] == pytest.approx(
        report["global_rows_per_second"])
    assert report["mfu_pct"] >= 0.0
    assert report["passed"] is False  # CPU projection is never admitted
    assert report["compiled"] is False


def test_gate3_err_nvgpuctrperm_admits_on_measured_compute_without_hbm():
    benchmark = _benchmark()
    rate = 180_000_000.0 / 3600.0
    inference, training = _gates(rate, 0.83, hbm_admitted=False)
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        evidence=_evidence(rate, rows=180_000_000),
        ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert report["verdict"] == "ADMITTED"
    assert report["passed"] is True
    assert report["gpu_hbm_ncu_util_pct"] is None
    assert report["hardware_tightest_bound"] == "gpu_compute_mfu_pct"
    assert report["hardware_roofline_util_pct"] == pytest.approx(83.0)
    assert report["hbm_evidence"]["kind"] == "ncu_unavailable_cluster_perm"
    assert report["hbm_evidence"]["admitted"] is False
    assert report["hbm_evidence"]["unavailable_reason"] == "ERR_NVGPUCTRPERM"
    assert report["ncu_counters_waived"] is True
    assert report["admission"]["hbm_counters_waived"] is True
    assert report["admission"]["hbm_counters"] is False
    assert report["admission"]["reasons"] == []
    assert "HBM" not in report["verdict"]
    # No HBM percentage appears in the Roofline max.
    assert report["hardware_roofline_util_pct"] == max(
        report["gpu_compute_mfu_pct"],
        report["nic_10gbe_util_pct"] or 0.0)


def test_gate3_err_nvgpuctrperm_still_refuses_low_target_starvation_and_floor():
    benchmark = _benchmark()
    # Compute below 80% with the 100M floor cleared: measured, but below target.
    rate = 180_000_000.0 / 3600.0
    inference, training = _gates(rate, 0.60, hbm_admitted=False)
    low = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        evidence=_evidence(rate, rows=180_000_000),
        ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert low["verdict"] == "MEASURED_BELOW_TARGET"
    assert low["passed"] is False
    assert low["ncu_counters_waived"] is True

    # 83% of a small hardware bound but only 20M successful TD rows/h.
    slow_rate = 20_000_000.0 / 3600.0
    inference, training = _gates(slow_rate, 0.83, hbm_admitted=False)
    slow = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        evidence=_evidence(slow_rate, rows=20_000_000),
        ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert slow["verdict"] == "REFERENCE_BASELINE_NOT_CLEARED"
    assert slow["reference_cleared"] is False
    assert slow["passed"] is False

    # The exact CPU-starvation trap: env_cpu at 95% while the GPU is at 20%.
    starved_rate = 20_000_000.0 / 3600.0
    inference, training = _gates(starved_rate, 0.20, hbm_admitted=False)
    core_ms = 0.95 * 64.0 * 1000.0 / starved_rate
    starved = benchmark.run_system_gate(
        inference=inference, training=training,
        profile={**_profile(), "env_cores": 64.0},
        evidence=_evidence(starved_rate, rows=20_000_000, core_ms=core_ms,
                           cores=64),
        ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert starved["verdict"] == "CPU_STARVING_GPU"
    assert starved["cpu_starving_gpu"] is True
    assert starved["passed"] is False


def test_gate3_missing_reason_without_ncu_still_requires_hbm_counters():
    benchmark = _benchmark()
    rate = 180_000_000.0 / 3600.0
    inference, training = _gates(rate, 0.83, hbm_admitted=False)
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        evidence=_evidence(rate, rows=180_000_000))
    assert report["verdict"] == "HBM_COUNTERS_REQUIRED"
    assert report["passed"] is False
    assert report["gpu_hbm_ncu_util_pct"] is None
    assert "Nsight Compute DRAM counters are missing" in \
        report["admission"]["reasons"]
    assert report["ncu_counters_waived"] is False

    # The evidence blob can carry the reason instead of the CLI argument.
    relayed = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        evidence={**_evidence(rate, rows=180_000_000),
                  "unavailable_reason": "ERR_NVGPUCTRPERM"})
    assert relayed["verdict"] == "ADMITTED"
    assert relayed["ncu_counters_waived"] is True


def test_gate1_cpu_reports_eager_throughput_and_compile_fallback():
    benchmark = _benchmark()
    report = benchmark.run_inference_gate(
        model_arch="mfast_192", device_name="cpu", rows=4, microbatch=2,
        queue_depth=2, target_pct=80.0, use_compile=True)
    assert report["throughput_backend"] == "eager"
    assert report["rows_per_second"] > 0.0
    assert report["eager_rows_per_second"] == pytest.approx(
        report["rows_per_second"])
    assert report["cuda_graph"] is None
    assert report["torch_compile"]["enabled"] is False
    assert report["torch_compile"]["reason"] == "cpu"
    assert report["eager_graph_parity"]["passed"] is True
    assert report["latency_ms_p95"] > 0.0


def test_gate1_cpu_compile_inference_is_reported_as_unavailable():
    benchmark = _benchmark()
    report = benchmark.run_inference_gate(
        model_arch="mfast_192", device_name="cpu", rows=4, microbatch=2,
        queue_depth=2, target_pct=80.0, compile_inference=True)
    assert report["compile_inference_requested"] is True
    assert report["compile_inference_active"] is False
    assert report["compile_inference_error"] == "compile_inference_requires_cuda"


class _FakeGraphRunner:
    """Minimal compile-active runner for the Gate 1 parity wiring."""

    compile_active = True
    captures = 1

    def __init__(self, *, replay_on_call: bool = True) -> None:
        self.replays = 1
        self.graphs: dict[tuple[int, int, int], object] = {(96, 16, 512): object()}
        self._replay_on_call = replay_on_call

    def graph_key(self, _batch: object) -> tuple[int, int, int]:
        return (96, 16, 512)


def _record_parity(monkeypatch: pytest.MonkeyPatch, *, fail_second: bool = False):
    benchmark = _benchmark()
    calls: list[tuple[str, str, float]] = []

    def parity(model_a, model_b, _batch, *, tol):
        calls.append((type(model_a).__name__, type(model_b).__name__, tol))
        runner = getattr(model_b, "runner", None)
        if runner is not None and getattr(runner, "_replay_on_call", False):
            runner.replays += 1
        if fail_second and len(calls) == 2:
            raise ValueError("rl6_zero_lag_logp_parity:2.000e-04:1.0000")
        return {"max_abs_logp_delta": 1.108e-3 if len(calls) == 1 else 0.0,
                "greedy_agreement": 1.0}

    monkeypatch.setattr(benchmark, "check_zero_lag_logp_parity", parity)
    monkeypatch.setattr(benchmark, "precision_scope",
                        lambda *_args, **_kwargs: contextlib.nullcontext())
    return benchmark, calls


def test_gate1_parity_allows_the_measured_compiled_bf16_fusion_delta(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A100 measured 1.108e-3 eager-vs-compiled; graph replay stays 1e-4."""
    benchmark, calls = _record_parity(monkeypatch)
    parity = benchmark._eager_graph_parity(
        model=object(), runner=_FakeGraphRunner(), batch=object(),
        device=SimpleNamespace(type="cuda"), use_bf16=True)
    assert [call[2] for call in calls] == [5e-3, 1e-4]
    assert calls[1][0] == "_CompiledForwardModule"
    assert calls[1][1] == "_BucketRunnerModule"
    assert parity["tolerance"] == 5e-3
    assert parity["max_abs_logp_delta"] == pytest.approx(1.108e-3)
    assert parity["greedy_agreement"] == 1.0
    assert parity["compiled_graph_tolerance"] == 1e-4
    assert parity["compiled_graph_max_abs_logp_delta"] == 0.0
    assert parity["passed"] is True


def test_gate1_parity_still_refuses_a_compiled_graph_replay_delta(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A compiled-vs-graph replay delta above 1e-4 refuses the gate."""
    benchmark, calls = _record_parity(monkeypatch, fail_second=True)
    with pytest.raises(ValueError, match="compiled_graph_parity"):
        benchmark._eager_graph_parity(
            model=object(), runner=_FakeGraphRunner(), batch=object(),
            device=SimpleNamespace(type="cuda"), use_bf16=True)
    assert [call[2] for call in calls] == [5e-3, 1e-4]


def test_gate1_parity_tolerance_matches_the_service_ceiling() -> None:
    benchmark = _benchmark()
    from stpd.p1.rl6_inference import (
        COMPILED_BF16_LOGPROB_TOLERANCE as SERVICE_TOLERANCE,
    )

    assert benchmark.COMPILED_BF16_LOGPROB_TOLERANCE == SERVICE_TOLERANCE == 5e-3
    assert benchmark.LOGPROB_TOLERANCE == 1e-4
    assert benchmark._inference_parity_tolerance(
        compile_active=True, use_bf16=True) == 5e-3
    assert benchmark._inference_parity_tolerance(
        compile_active=True, use_bf16=False) == 1e-4
    assert benchmark._inference_parity_tolerance(
        compile_active=False, use_bf16=True) == 1e-4


def test_benchmark_cli_ncu_unavailable_reason_reaches_gate3(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    output = tmp_path / "bench"
    completed = subprocess.run(
        [sys.executable, str(BENCHMARK), "--mode", "all", "--device", "cpu",
         "--model", "mfast_192", "--rows", "2", "--microbatch-rows", "2",
         "--train-steps", "1", "--ncu-unavailable-reason", "ERR_NVGPUCTRPERM",
         "--output-dir", str(output), "--allow-projected-exit-zero"],
        capture_output=True, text=True, env=env, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["ncu_unavailable_reason"] == "ERR_NVGPUCTRPERM"
    assert summary["ncu_counters_waived"] is True
    assert summary["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    report = json.loads((output / "rl6-benchmark.json").read_text())
    gate3 = report["gates"]["gate3_roofline"]
    assert gate3["ncu_counters_waived"] is True
    assert gate3["hbm_evidence"]["kind"] == "ncu_unavailable_cluster_perm"
    assert gate3["gpu_hbm_ncu_util_pct"] is None
    # A CPU projection is still refused even with the counter waiver.
    assert gate3["admission"]["admitted"] is False
    assert gate3["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"


def _gate3_markdown(benchmark, gate3: dict) -> str:
    return benchmark._render_markdown({
        "schema": benchmark.BENCHMARK_SCHEMA,
        "generated_at": "2026-01-01T00:00:00+00:00",
        "mode": "all",
        "device": "cuda",
        "model_arch": ARCH,
        "targets": {
            "target_roofline_pct": gate3["target_roofline_pct"],
            "reference_rows_per_hour": gate3["reference_rows_per_hour"],
        },
        "gates": {"gate3_roofline": gate3},
    })


def test_gate3_r23b_partial_coverage_never_reports_isolated_bucket_as_system():
    """R23b trap: coverage shortfall refused the gate, yet the isolated 31x8
    small-bucket rate (450M/h) was printed as the system successful speed,
    producing a fake 115% CPU utilisation and core-addition advice.  The system
    rate must come from successful optimizer TD rows in the window; the
    isolated bucket rate is only a separately-labelled projection, the CPU
    denominator uses the measured /proc core-ms and cores, and no unadmitted
    report can trigger supply sizing."""
    benchmark = _benchmark()
    bucket_rate = 450_000_000.0 / 3600.0
    td_rate = 60_000_000.0 / 3600.0
    inference, training = _gates(bucket_rate, 0.60, hbm_admitted=False)
    evidence = {
        **_evidence(td_rate, rows=60_000_000, core_ms=2.0, cores=544),
        "kind": "projected_measured_partial",
        "env_coverage_ratio": 0.42,
        "env_coverage_ratio_steady": 0.42,
        "env_coverage_ratio_overall": 0.42,
        "env_coverage_complete": False,
        "env_coverage_samples": 17,
    }
    profile = {**_profile(), "env_cores": 544.0}
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile,
        evidence=evidence, ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert report["passed"] is False
    assert report["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert report["admission"]["admitted"] is False
    assert any("coverage" in reason for reason in report["admission"]["reasons"])
    # The real successful optimizer-step TD rate, not the isolated bucket rate.
    assert report["system_rows_per_hour"] == pytest.approx(60_000_000.0)
    assert report["system_rows_per_hour_measured"] is True
    assert report["system_rows_per_hour_admitted"] is False
    assert report["system_rows_per_hour_source"] == (
        "measured_successful_optimizer_td_rows_not_admitted")
    assert report["projected_system_rows_per_hour"] == pytest.approx(
        450_000_000.0)
    assert report["projected_system_rows_per_hour"] != pytest.approx(
        report["system_rows_per_hour"])
    # Measured /proc denominator (544 cores / 2.0 ms) -> 6.13%, never the
    # profile-target 5.0 ms denominator that produced the fake 115%.
    expected_cpu = 100.0 * td_rate / (544.0 / (2.0 / 1000.0))
    assert report["env_cpu_util_pct"] == pytest.approx(expected_cpu)
    assert report["env_cpu_util_measured"] is True
    assert report["env_cpu_util_admitted"] is False
    assert report["env_cpu_util_pct"] != pytest.approx(115.0, abs=1.0)
    assert report["bounds"]["env_cpu"]["evidence"] == (
        "measured_env_core_ms_unadmitted")
    assert report["bounds"]["env_cpu"]["capacity_rows_per_second"] == (
        pytest.approx(544.0 / (2.0 / 1000.0)))
    assert report["hardware_roofline_measured"] is False
    assert report["reference_cleared"] is False
    assert report["cpu_starving_gpu"] is False
    assert report["cpu_starvation"]["detected"] is False
    assert report["cpu_starvation"]["additional_fast_cores_ceil"] is None
    assert report["cpu_starvation"]["target_env_core_ms_at_current_cores"] is None
    markdown = _gate3_markdown(benchmark, report)
    assert "### CPU_STARVING_GPU" not in markdown
    assert "Additional fast cores needed" not in markdown
    assert "450,000,000 rows/h" not in markdown
    assert "115.0%" not in markdown
    assert "projected isolated-gate estimate" in markdown
    assert "NOT admitted" in markdown


def test_gate3_partial_coverage_refuses_measured_evidence_and_missing_fields():
    benchmark = _benchmark()
    rate = 180_000_000.0 / 3600.0
    inference, training = _gates(rate, 0.83, hbm_admitted=False)
    evidence = {
        **_evidence(rate, rows=180_000_000),
        "env_coverage_ratio": 0.81,
        "env_coverage_ratio_steady": 0.81,
        "env_coverage_complete": False,
        "env_coverage_samples": 5,
    }
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        evidence=evidence, ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert report["passed"] is False
    assert report["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert report["admission"]["admitted"] is False
    assert report["admission"]["env_coverage_ratio"] == pytest.approx(0.81)
    assert report["admission"]["env_coverage_ok"] is False
    assert any("coverage" in reason for reason in report["admission"]["reasons"])

    # Missing system evidence never becomes a system measurement: the isolated
    # CUDA gate rates are reported only as a projection, with no measured CPU
    # supply claim and no advice based on them.
    missing = benchmark.run_system_gate(
        inference=inference, training=training, profile=_profile(),
        ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert missing["passed"] is False
    assert missing["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert missing["system_rows_per_hour"] is None
    assert missing["system_rows_per_hour_measured"] is False
    assert missing["system_rows_per_hour_source"] == "unmeasured"
    assert missing["projected_system_rows_per_hour"] == pytest.approx(
        180_000_000.0)
    assert missing["env_cpu_util_pct"] is None
    assert missing["projected_env_cpu_util_pct"] is not None
    assert missing["cpu_starving_gpu"] is False
    assert missing["cpu_starvation"]["additional_fast_cores_ceil"] is None
    assert "successful_optimizer_td_rows" in missing["admission"]["missing"]
    assert "env_core_ms" in missing["admission"]["missing"]
    markdown = _gate3_markdown(benchmark, missing)
    assert "### CPU_STARVING_GPU" not in markdown
    assert "Additional fast cores needed" not in markdown


def test_gate3_admitted_cpu_utilisation_uses_measured_cores_and_core_ms():
    """A measured run must compute the CPU denominator from /proc evidence,
    not from profile env_cores / target_env_core_ms."""
    benchmark = _benchmark()
    rate = 180_000_000.0 / 3600.0
    inference, training = _gates(rate, 0.83, hbm_admitted=True)
    evidence = _evidence(rate, rows=180_000_000, core_ms=2.0, cores=64)
    profile = {**_profile(), "env_cores": 1000.0, "target_env_core_ms": 5.0}
    report = benchmark.run_system_gate(
        inference=inference, training=training, profile=profile,
        evidence=evidence)
    assert report["passed"] is True
    assert report["verdict"] == "ADMITTED"
    expected_cpu = 100.0 * rate / (64.0 / (2.0 / 1000.0))
    assert report["env_cpu_util_pct"] == pytest.approx(expected_cpu)
    assert report["bounds"]["env_cpu"]["capacity_rows_per_second"] == (
        pytest.approx(64.0 / (2.0 / 1000.0)))
    assert report["bounds"]["env_cpu"]["evidence"] == "measured_env_core_ms"
    assert report["env_cpu_util_measured"] is True
    assert report["env_cpu_util_admitted"] is True
