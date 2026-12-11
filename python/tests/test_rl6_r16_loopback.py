"""RL6 R16 local closed-loop bench checks.

The real case uses production ``inference_service rl6-dhr1`` over a real TCP
socket with the fixed synthetic P1v3 frame, the real MFast-192 CPU runtime, real
CommitAck frames and the same-connection decide -> ack -> next-decide order.
It measures counts and row visibility; it does not claim A100 throughput.
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

TOOL = (Path(__file__).resolve().parents[1] / "tools"
        / "rl6_dhr1_loopback.py")
SPEC = importlib.util.spec_from_file_location("rl6_r16_loopback", TOOL)
assert SPEC is not None and SPEC.loader is not None
loopback = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = loopback
SPEC.loader.exec_module(loopback)


def _expected_row(*, process: int = 0, receipt: int = 7,
                  next_snapshot: int | None = 11) -> dict:
    return {
        "connection": 0, "process": process, "phase": "measure",
        "ack_ns": 1_000_000_000, "snapshot_id": 10, "step_index": 3,
        "receipt_id": receipt, "next_snapshot_id": 11,
        "next_decide_snapshot": next_snapshot, "terminal": False,
        "reward": 0.0, "hp_target": 1.0, "outcome_class": 0,
        "ascension": 10, "combat": True, "episode_id": 1,
    }


def _observed_row(*, process: int = 0, receipt: int = 7,
                  seen_ns: int = 1_010_000_000,
                  next_snapshot: int = 11) -> dict:
    row = {
        "receipt_id": receipt, "snapshot_id": 10, "step_index": 3,
        "next_snapshot_id": 11, "terminal": False, "reward": 0.0,
        "hp": 1.0, "outcome_class": 0, "ascension": 10, "combat": True,
        "episode_id": "c00000001-ep0000000000000001",
        "policy_version": 0,
    }
    if next_snapshot != 11:
        row["next_snapshot_id"] = next_snapshot
    return {("inf0" if process == 0 else "inf1", receipt): {
        "seen_ns": seen_ns, "page_id": "inf0-page", "page_rows": 1,
        "row": row}}


def test_simulation_is_arithmetic_not_a100() -> None:
    report = loopback.simulate_report(loopback.SimulateConfig(
        profile="r15-w4", slots=3_072, threshold_mhz=160.0))
    assert report["source"]["profile"]["base_ms"] == pytest.approx(124.735)
    assert report["source"]["profile"]["source"].endswith("matched.txt:13")
    assert report["simulation"]["equivalent_to_a100"] is False
    assert report["projection"]["required_interval_ms_for_threshold"] == \
        pytest.approx(69.12)
    assert report["r15_consistency"]["observed_td_mhz"] == pytest.approx(
        83.581)
    scaled = loopback.simulate_report(loopback.SimulateConfig(
        profile="r15-w4", slots=3_072, rows_per_decision=2.0,
        threshold_mhz=160.0))
    assert scaled["projection"]["nominal_rows_per_h"] == pytest.approx(
        2 * report["projection"]["nominal_decisions_per_h"])
    assert scaled["projection"]["required_interval_ms_for_threshold"] == \
        pytest.approx(138.24)
    assert scaled["projection"]["projected_over_threshold"] is True
    assert scaled["r15_consistency"]["observed_over_nominal"] == pytest.approx(
        report["r15_consistency"]["observed_over_nominal"] / 2.0)
    json.dumps(report)


def test_pacing_is_seeded_and_alignment_has_expected_phase() -> None:
    left_rng = random.Random(7)
    right_rng = random.Random(7)
    left = [loopback._interval_ns(left_rng, base_ms=124.735,
                                  jitter="uniform", jitter_ms=3.965,
                                  sigma=0.15) for _ in range(5)]
    right = [loopback._interval_ns(right_rng, base_ms=124.735,
                                   jitter="uniform", jitter_ms=3.965,
                                   sigma=0.15) for _ in range(5)]
    assert left == right
    rng = random.Random(7)
    assert loopback._phase_offset_ns(
        3, 8, base_ms=124.735, alignment="aligned", rng=rng) == 0
    staggered = loopback._phase_offset_ns(
        3, 8, base_ms=124.735, alignment="staggered", rng=rng)
    assert 0 < staggered < int(124.735 * 1_000_000)
    random_phase = loopback._phase_offset_ns(
        3, 8, base_ms=124.735, alignment="random", rng=rng)
    assert 0 <= random_phase <= int(124.735 * 1_000_000)
    lognormal = [loopback._interval_ns(
        rng, base_ms=124.735, jitter="lognormal", jitter_ms=0.0,
        sigma=0.15) for _ in range(100)]
    assert all(62_367_500 <= value <= 249_470_000 for value in lognormal)


def test_row_verification_closes_ack_labels_and_tail() -> None:
    expected = {(0, 7): _expected_row()}
    observed = _observed_row()
    result = loopback._verify_rows(expected, observed)
    assert result["verified"] == 1
    assert result["mismatched"] == 0
    assert result["missing"] == 0
    assert result["unexpected"] == 0
    assert result["next_decide_checked"] == 1
    assert result["commit_to_page_ns"] == [10_000_000]

    bad = _observed_row()
    bad[("inf0", 7)]["row"]["reward"] = 1.0
    mismatch = loopback._verify_rows(expected, bad)
    assert mismatch["mismatched"] == 1
    assert mismatch["verified"] == 0
    assert mismatch["mismatch_fields"]["reward"] == 1

    missing = loopback._verify_rows(expected, {})
    assert missing["missing"] == 1
    assert missing["verified"] == 0

    unexpected = loopback._verify_rows({}, observed)
    assert unexpected["unexpected"] == 1


def _fake_report(decisions: int) -> dict:
    return {
        "status": "ok",
        "counts": {"measure_decisions": decisions},
        "rates": {"decisions_per_s": float(decisions)},
        "latency_ms": {},
        "row_timeliness": {"commit_to_page_ms": {"count": 0}},
        "success": {"passed": True, "checks": {}},
        "per_connection": [{
            "index": 0, "process": 0, "measure_decisions": decisions,
            "measure_commit_acks": decisions,
            "rows_expected": decisions + 1,
            "rows_expected_measure": decisions,
            "decide_rtt_ms": {"p50_ms": 1.0},
        }],
    }


def test_matrix_pairs_by_connection_and_requires_three_repeats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[int] = []

    def fake_bench(config):
        calls.append(1)
        return _fake_report(10 + len(calls))

    monkeypatch.setattr(loopback, "bench_report", fake_bench)
    report = loopback.matrix_report(loopback.MatrixConfig(
        preset="quick", repeats=3, seconds=1, connections=4,
        output_dir=tmp_path))
    assert report["status"] == "ok"
    assert report["success"]["passed"] is True
    assert len(calls) == 12
    assert report["cases"] and all(case["ok"] == 3 for case in report["cases"])
    paired = {item["case_id"]: item for item in report["paired_counts"]}
    assert len(paired) == 3
    assert all(item["runs"][0]["connections"] == 1 for item in paired.values())
    for item in paired.values():
        for run in item["runs"]:
            assert run["rows_expected_delta"] == run["decisions_delta"]
    assert (tmp_path / "w4-uniform-staggered-r0.json").exists()


@pytest.mark.parametrize("sidecar_format", ["json", "bin"])
def test_real_tcp_bench_counts_acks_and_row_visibility(sidecar_format) -> None:
    report = loopback.bench_report(loopback.BenchConfig(
        processes=1, connections=2, profile="r15-w4", seconds=0.5,
        warmup_seconds=0.2, drain_seconds=3.0, max_batch_rows=64,
        max_wait_ms=4.0, episode_chunk_steps=8, timing_every=1,
        scan_settle_ms=100.0, seed=1601, sidecar_format=sidecar_format))
    assert report["status"] == "ok", report["success"]
    counts = report["counts"]
    assert counts["decide_attempts"] > 0
    assert counts["decide_delivered"] == counts["decide_attempts"]
    assert counts["commit_ack_delivered"] == counts["commit_ack_attempts"]
    assert counts["rows_written_pages"] > 0
    assert counts["rows_verified"] == counts["rows_written_pages"]
    assert report["row_timeliness"]["measured"] is True
    assert report["row_timeliness"]["commit_to_page_ms"]["count"] > 0
    assert report["failures"]["rows_missing_unexplained"] == 0
    assert report["failures"]["causal_violations"] == 0
    assert report["simulation"]["equivalent_to_a100"] is False
    json.dumps(report)


def test_synthetic_greedy_fraction_is_rejected() -> None:
    with pytest.raises(SystemExit, match="control-only"):
        loopback._validate_bench(loopback.BenchConfig(
            processes=1, connections=1, greedy_worker_fraction=0.05))


def test_native_worker_env_and_exit_are_observed(tmp_path: Path) -> None:
    command = (
        f"{sys.executable} -c \"import os,sys;"
        "sys.exit(0 if os.environ.get('STS2_HEADLESS_DIRECT_SOCKET') else 3)\"")
    config = loopback.BenchConfig(
        client_kind="native", native_command=command, native_workers=1,
        native_episodes=1, processes=1, native_timeout_s=20.0)
    workers, elapsed = loopback._run_native_clients(
        [{"port": 9}], config, shards=tmp_path / "shards",
        vocabulary=loopback.NATIVE_VOCAB_PATH)
    assert elapsed > 0
    assert workers and workers[0]["exit_code"] == 0
    assert "STS2_HEADLESS_DIRECT_SOCKET" not in workers[0]


def test_learner_publishes_and_service_reloads() -> None:
    report = loopback.bench_report(loopback.BenchConfig(
        processes=1, connections=4, profile="r15-w8", seconds=1.5,
        warmup_seconds=0.3, drain_seconds=3.0, max_batch_rows=256,
        max_wait_ms=4.0, episode_chunk_steps=8, timing_every=0,
        scan_settle_ms=100.0, learner=True, learner_steps=1,
        learner_wall_seconds=15.0, learner_microbatch_rows=16,
        learner_grad_accum_steps=1, learner_min_new_rows=16, seed=1601))
    assert report["status"] == "ok", report["success"]
    learner = report["learner"]
    assert learner["exit_code"] == 0
    assert learner["summary"]["steps"] == 1
    assert learner["summary"]["published_version"] == 1
    assert report["per_process"][0]["publication"]["reloads"] >= 1
    assert report["counts"]["rows_written_pages"] > 0
    assert report["success"]["checks"]["learner_published_positive"] is True
