"""Launcher accounting regressions for all-rank TD rows and steady coverage."""
from __future__ import annotations

import json
import sys
from pathlib import Path

FASTCHAIN = Path(__file__).resolve().parents[2] / "tools" / "friday" / "fastchain"
if str(FASTCHAIN) not in sys.path:
    sys.path.insert(0, str(FASTCHAIN))

import rl6_launch  # noqa: E402


def test_learner_td_rows_are_all_rank_without_double_counting() -> None:
    assert rl6_launch.learner_successful_td_rows(
        {"mode": "ppo", "rows": 70}) == 70
    # Older summaries carry one rank's rows plus world_size: expand once.
    assert rl6_launch.learner_successful_td_rows(
        {"mode": "ppo", "rows": 40, "world_size": 2}) == 80
    # A summary that already reports the aggregate must not be multiplied.
    assert rl6_launch.learner_successful_td_rows(
        {"mode": "ppo", "rows": 40, "world_size": 2, "global_rows": 80}) == 80
    assert rl6_launch.learner_successful_td_rows({
        "mode": "distill_then_ppo", "rows": 5_000_120,
        "distillation": {"rows": 5_000_000},
        "ppo": {"rows": 10, "world_size": 2}}) == 20
    assert rl6_launch.learner_successful_td_rows({
        "mode": "distill_then_ppo", "rows": 5_000_120,
        "ppo": {"rows": 10, "world_size": 2, "global_rows": 20}}) == 20
    assert rl6_launch.learner_successful_td_rows(
        {"mode": "distill", "rows": 100}) == 0
    assert rl6_launch.learner_successful_td_rows(None) is None
    assert rl6_launch.learner_successful_td_rows({"steps": 3}) is None


def test_coverage_splits_startup_from_the_steady_window() -> None:
    samples = [
        {"t": 90.0, "cpu_ms": 0.0, "live_pids": 0},
        {"t": 110.0, "cpu_ms": 10.0, "live_pids": 4},
        {"t": 150.0, "cpu_ms": 20.0, "live_pids": 4},
        {"t": 190.0, "cpu_ms": 30.0, "live_pids": 4},
    ]
    steady, used = rl6_launch.coverage_ratio_in_window(
        samples, 4, start=100.0, end=200.0)
    assert (steady, used) == (1.0, 3)
    startup, startup_used = rl6_launch.coverage_ratio_in_window(
        samples, 4, end=100.0)
    assert (startup, startup_used) == (0.0, 1)
    overall, overall_used = rl6_launch.coverage_ratio_in_window(samples, 4)
    assert (overall, overall_used) == (0.75, 4)
    assert rl6_launch.coverage_ratio_in_window([], 4) == (None, 0)


def _write_stream(run: Path) -> None:
    node = run / "env-n0"
    node.mkdir(parents=True)
    stream = node / "rl6-env-samples.jsonl"
    stream.write_text("\n".join(json.dumps(item) for item in (
        {"t": 90.0, "cpu_ms": 0.0, "live_pids": 0},
        {"t": 110.0, "cpu_ms": 10.0, "live_pids": 4},
        {"t": 150.0, "cpu_ms": 20.0, "live_pids": 4},
        {"t": 190.0, "cpu_ms": 30.0, "live_pids": 4},
    )) + "\n")
    # The cumulative sampler summary is deliberately polluted by startup
    # (0.5); the launcher must prefer the live-pid steady-window value.
    (node / "rl6-env-resources.json").write_text(json.dumps({
        "schema": rl6_launch.RL6_ENV_RESOURCE_SCHEMA, "kind": "env_cpu",
        "node": 0, "pids": [101, 202, 303, 404],
        "source": "proc_stat_worker_cpu",
        "samples_path": str(stream), "ended_unix": 200.0,
        "cpu_ms": 30.0,
        "coverage": {"samples": 4, "live_pids": 4, "expected_pids": 4,
                     "ratio": 0.5, "complete": False}}))
    (run / "rl6-window-start").write_text("100.0\n")
    (run / "rl6-window-end").write_text("200.0\n")
    (run / "rl6-nic-samples.jsonl").write_text("\n".join([
        json.dumps({"schema": rl6_launch.RL6_NIC_SAMPLE_SCHEMA, "kind": "header",
                    "interface": "eth0", "detection": "auto"}),
        json.dumps({"t": 100.0, "rx_bytes": 1_000, "tx_bytes": 500}),
        json.dumps({"t": 200.0, "rx_bytes": 1_000 + 1_000_000_000,
                    "tx_bytes": 500 + 200_000_000}),
    ]) + "\n")
    (run / "rl6-inference-report.json").write_text(json.dumps({
        "runtime": {"commits_acked": 100, "rows_forwarded": 120,
                    "wire_bytes": 10**9}}))
    (run / "learner-summary.json").write_text(json.dumps({
        "schema": "stpd/rl6-run-1", "mode": "ppo", "rows": 40,
        "world_size": 2, "elapsed_seconds": 100.0, "steps": 4,
        "optimizer_step": 4}))


def test_aggregate_env_resources_reports_startup_and_steady_coverage(
        tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_stream(run)
    resources = rl6_launch.aggregate_env_resources(run, 100.0, 200.0)
    assert resources["coverage_ratio"] == 1.0
    assert resources["coverage_ratio_steady"] == 1.0
    assert resources["coverage_ratio_startup"] == 0.0
    assert resources["coverage_ratio_overall"] == 0.75
    assert resources["coverage_samples"] == 3
    assert resources["complete"] is True
    node = resources["nodes"][0]
    assert node["coverage_source"] == "live_pids_window"
    assert node["coverage_ratio"] == 1.0
    assert node["coverage_ratio_startup"] == 0.0


def test_measured_evidence_uses_global_rows_and_steady_coverage(
        tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_stream(run)
    evidence = rl6_launch.measured_system_evidence(
        run, {"env_cores": 8, "workers_per_node": 4})
    # 40 local rows x world_size 2, never the polluted cumulative coverage 0.5.
    assert evidence["successful_optimizer_td_rows"] == 80
    assert evidence["successful_optimizer_td_rows_per_second"] == 0.8
    assert evidence["training_rows_per_second"] == 0.8
    assert evidence["env_coverage_ratio"] == 1.0
    assert evidence["env_coverage_ratio_steady"] == 1.0
    assert evidence["env_coverage_ratio_startup"] == 0.0
    assert evidence["env_coverage_ratio_overall"] == 0.75
    assert evidence["env_coverage_samples"] == 3
    assert evidence["env_coverage_complete"] is True
    assert evidence["kind"] == "measured_concurrent_1i2t"
