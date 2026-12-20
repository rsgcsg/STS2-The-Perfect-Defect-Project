"""R18+ benchmark calibration: bucket/compile pass-through, exact FLOPs, probes.

The R13/R14 regression was silent: ``rl6_benchmark.py`` forgot to hand
``tight_buckets``/``short_scenes`` to ``Rl6LiveConfig``, so 16/16 microbatches
ran eager while the report still said ``compiled``.  These tests pin the
pass-through, the explicit route evidence, the exact matrix-FLOP diagnostic and
the two new calibration modes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from stpd.p1.rl6_model import estimate_flops_per_row
from stpd.rl.rl6_checkpoint import model_config_for_arch

ROOT = Path(__file__).resolve().parents[2]
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"
BENCHMARK = FASTCHAIN / "rl6_benchmark.py"


def _benchmark():
    sys.path.insert(0, str(FASTCHAIN))
    try:
        return __import__("rl6_benchmark")
    finally:
        sys.path.remove(str(FASTCHAIN))


def test_exact_matmul_flops_match_the_r18_dispatch_reference():
    benchmark = _benchmark()
    wide = benchmark.measure_exact_matmul_flops_per_row("mfast_192", 96, 16)
    short = benchmark.measure_exact_matmul_flops_per_row("mfast_192", 31, 16)
    assert wide["exact_matmul_flops_per_row"] == 628_684_800
    assert short["exact_matmul_flops_per_row"] == 208_957_440
    assert wide["exact_matmul_model_len"] == 97
    assert short["exact_matmul_model_len"] == 32
    assert wide["exact_sdpa_ops_per_row"]
    # The frozen analytical roofline is untouched and is a different number:
    # it counts every layer at the bucket length, not the real 97/32 model
    # length, and excludes bias-add / head-readout matrix work.
    config = model_config_for_arch("mfast_192")
    assert estimate_flops_per_row(config, 96, 16) > 0
    assert wide["exact_matmul_flops_per_row"] != estimate_flops_per_row(
        config, 96, 16)


def test_training_gate_passes_bucket_and_compile_knobs_into_live_config(
        monkeypatch: pytest.MonkeyPatch):
    benchmark = _benchmark()
    captured: dict[str, object] = {}
    original = benchmark.Rl6LiveConfig

    def spy(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(benchmark, "Rl6LiveConfig", spy)
    report = benchmark.run_training_gate(
        model_arch="mfast_192", device_name="cpu", rows=8, microbatch=2,
        steps=1, world_size=1, rank=0, target_pct=80.0, ddp_requested=False,
        grad_accum_steps=2, prefetch_workers=0, tight_buckets=True,
        short_scenes=True, compile_mode="max-autotune-no-cudagraphs",
        scene_len_override=31, action_len_override=16)
    assert captured["tight_buckets"] is True
    assert captured["short_scenes"] is True
    assert captured["compile_mode"] == "max-autotune-no-cudagraphs"
    assert report["tight_buckets"] is True
    assert report["short_scenes"] is True
    assert report["compile_mode"] == "max-autotune-no-cudagraphs"
    assert report["scene_len"] == 31
    assert report["action_len"] == 16
    assert report["exact_matmul_flops_per_row"] == 208_957_440
    # Explicit route evidence is always reported, even when compile is off.
    assert report["compiled"] is False
    assert report["compiled_route_batches"] == 0
    assert report["rare_route_batches"] == 0
    assert report["compiled_route_verified"] is True
    assert report["compiled_route_warning"] is None
    assert report["step_breakdown_ms"]["pin_ms"] >= 0.0
    assert report["step_breakdown_ms"]["gc_pause_ms"] >= 0.0


def test_training_gate_marks_requested_but_inactive_compile_loudly():
    benchmark = _benchmark()
    report = benchmark.run_training_gate(
        model_arch="mfast_192", device_name="cpu", rows=4, microbatch=2,
        steps=1, world_size=1, rank=0, target_pct=80.0, ddp_requested=False,
        grad_accum_steps=1, compile_model=True, tight_buckets=True,
        scene_len_override=31, action_len_override=16)
    assert report["compiled"] is False
    assert report["compile_requested"] is True
    assert report["compiled_route_verified"] is False
    assert "inactive" in report["compiled_route_warning"]
    assert report["passed"] is False


def test_sdpa_probe_reports_dispatched_ops_for_every_shape_on_cpu():
    benchmark = _benchmark()
    report = benchmark.run_sdpa_probe(
        model_arch="mfast_192", device_name="cpu",
        shapes=((31, 16), (96, 16)), rows=1)
    assert report["schema"] == "stpd/rl6-sdpa-probe-1"
    assert report["cpu_smoke"] is True
    assert report["admitted_hardware_measurement"] is False
    assert report["all_shapes_ok"] is True
    assert report["all_shapes_dispatched_attention"] is True
    assert [entry["model_len"] for entry in report["shapes"]] == [32, 97]
    for entry in report["shapes"]:
        assert entry["forward_dispatched_ops"]
        assert entry["backward_dispatched_ops"]
        assert entry["forward_ms"] is not None
        assert entry["forward_backward_ms"] is not None


def test_single_card_full_step_calibration_runs_on_cpu():
    benchmark = _benchmark()
    report = benchmark.run_full_step_calibration(
        model_arch="mfast_192", device_name="cpu", total_rows=8,
        scene_lens=(96, 31), action_len=16,
        microbatch_styles=((4, 2), (2, 4)), steps=1)
    assert report["gate"] == "full_step_calibration"
    assert report["single_card"] is True
    assert report["passed"] is False  # CPU projections never pass the gate
    assert len(report["reports"]) == 4
    for entry in report["reports"]:
        assert entry["rows_per_optimizer_step"] == 8
        assert entry["exact_matmul_flops_per_row"] in (
            628_684_800, 208_957_440)
        assert entry["compiled_route_verified"] is True
        assert entry["step_ms_median"] > 0.0
        assert entry["update_only_rows_per_hour"] > 0.0
        assert entry["step_with_h2d_rows_per_hour"] > 0.0
        assert entry["e2e_rows_per_hour"] > 0.0
        assert entry["exact_matmul_flops_scope"] == "cpu_forward_structural_only"


def test_single_card_full_step_rejects_mismatched_total_rows():
    import pytest

    from stpd.rl.rl6_runner import Rl6RunnerError

    benchmark = _benchmark()
    with pytest.raises(Rl6RunnerError, match="rl6_benchmark_full_step_row_mismatch"):
        benchmark.run_full_step_calibration(
            model_arch="mfast_192", device_name="cpu", total_rows=16,
            scene_lens=(31,), action_len=16,
            microbatch_styles=((4, 2),), steps=1)


def test_benchmark_cli_sdpa_probe_writes_clean_json(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    output = tmp_path / "probe"
    completed = subprocess.run(
        [sys.executable, str(BENCHMARK), "--mode", "sdpa-probe",
         "--device", "cpu", "--model", "mfast_192",
         "--output-dir", str(output)],
        capture_output=True, text=True, env=env, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["schema"] == "stpd/rl6-sdpa-probe-1"
    assert summary["all_shapes_ok"] is True
    report = json.loads((output / "rl6-sdpa-probe.json").read_text())
    assert len(report["shapes"]) == 6
    assert report["dispatched_backends"]


def test_benchmark_cli_single_card_full_step_writes_calibration(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    output = tmp_path / "full-step"
    completed = subprocess.run(
        [sys.executable, str(BENCHMARK), "--mode", "train", "--device", "cpu",
         "--model", "mfast_192", "--single-card-full-step",
         "--full-step-rows", "4", "--full-step-microbatches", "2x2",
         "--train-steps", "1", "--output-dir", str(output),
         "--allow-projected-exit-zero"],
        capture_output=True, text=True, env=env, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr
    report = json.loads((output / "rl6-benchmark.json").read_text())
    calibration = report["gates"]["full_step_calibration"]
    assert calibration["single_card"] is True
    assert len(calibration["reports"]) == 2
    assert report["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
