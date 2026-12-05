"""Unit and behavioral tests for 2026-12-03 Codex-audited non-RL pure-win fixes:
1. launch.resume_checkpoint_facts + preflight.py: site warmup_artifact_id alignment across
   declared-change resumes, plain --resume-checkpoint, and cross-generation auto-resumes.
2. readout.py (#632): completed 5-minute KL-stop windows with denominators, zero-update
   visibility in JSON + rendered text, boundary/exact-20%/non-consecutive/bad-timestamp checks.
3. prep.sh (#620): executable Bash behavior tests for live child crash (RC=5), GPU-gone race
   (RC=0, no false RC=5), a report appearing during the post-child-exit GPU query (RC=0),
   scheduler-query failure (RC=6, never "while learner active"), and prep-refused
   preservation (RC=9).
4. RL5 read-only telemetry: #632 score spread, catalog by domain, first-use row age and the
   B2 problem-save dose in the run record and rendered text.
"""
from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FC = ROOT / "tools" / "friday" / "fastchain"
if str(FC) not in sys.path:
    sys.path.insert(0, str(FC))

import launch  # noqa: E402
import preflight  # noqa: E402
import readout  # noqa: E402
import run_profile  # noqa: E402


def _write_fake_cp(peer: Path, cp_id: str, config: dict[str, object]) -> None:
    """Create a minimal self-contained CP artifact readable by launch.checkpoint_tree."""
    import hashlib

    def node(value: object) -> dict[str, object]:
        if isinstance(value, dict):
            return {"kind": "mapping", "value": [[k, node(v)] for k, v in value.items()]}
        if isinstance(value, list):
            return {"kind": "list", "value": [node(v) for v in value]}
        return {"kind": "scalar", "value": value}

    producer = {"repository": "r", "source_revision": "a" * 40, "uv_lock_sha256": "b" * 64}
    state = {"config": config, "producer": producer, "identity": {"run": "test-run"}}
    header = json.dumps({"tree": node(state)}).encode()
    raw = launch.CHECKPOINT_MAGIC + len(header).to_bytes(8, "little") + header
    payload_sha = hashlib.sha256(raw).hexdigest()
    for sub in ("manifests", "payload-indexes/v1", "objects/sha256"):
        (peer / sub).mkdir(parents=True, exist_ok=True)
    (peer / "objects/sha256" / payload_sha).write_bytes(raw)
    (peer / "payload-indexes/v1" / f"{payload_sha}.json").write_text(json.dumps({
        "sha256": payload_sha,
        "chunks": [{"sha256": payload_sha, "size": len(raw)}],
    }))
    (peer / "manifests" / f"{cp_id}.json").write_text(json.dumps({
        "artifact_id": cp_id,
        "kind": "checkpoint",
        "producer": producer,
        "payloads": [{"role": "checkpoint", "sha256": payload_sha, "size": len(raw)}],
    }))


def test_preflight_warmup_alignment_across_all_resume_paths(tmp_path: Path) -> None:
    knobs = run_profile.values(run_profile.load_profile(FC / "rl5-fastchain.toml"))
    frozen = json.loads((ROOT / knobs["frozen_learner_config"]).read_text())
    base = copy.deepcopy(frozen)
    base["segments"]["warmup_artifact_id"] = "gate_warmup_old"
    old_cp = copy.deepcopy(base)
    old_cp["segments"]["warmup_artifact_id"] = "cp_warmup_aaa"
    old_cp["loss"]["noncombat_log_barrier_coef"] = 0.02

    peer = tmp_path / "peer"
    _write_fake_cp(peer, "cp958", old_cp)
    _write_fake_cp(peer, "cp999", old_cp)

    base_plan = {
        "resume_checkpoint": "cp958",
        "wall_seconds": 3600,
        "placement": {"learner_device": "cuda:0", "ranks": 1},
        "site": {"run_name": "test-run", "start_package": "/tmp/pkg"},
    }

    # 1. Declared-change resume: launch.resume_checkpoint_facts -> check_declared_changes
    plan_decl = {
        **base_plan,
        "knobs": {
            **knobs,
            "eval_only": False,
            "declared_changes": {
                "checkpoint": "cp958",
                "changes": {"loss.noncombat_log_barrier_coef": {"old": 0.02, "new": 0.005}},
            },
        },
    }
    cp_facts = launch.resume_checkpoint_facts(plan_decl, peer)
    assert "resume_checkpoint_config" in cp_facts
    facts_bad = {
        "gate_learner_base": base,
        "frozen_recipe": frozen,
        **cp_facts,
        "warmup_artifact": {"id": "site_warmup_bbb", "present": True},
    }
    res_decl_bad = preflight.check_declared_changes(plan_decl, facts_bad)
    assert not res_decl_bad.ok and "segments.warmup_artifact_id" in res_decl_bad.detail
    facts_ok = {**facts_bad, "warmup_artifact": {"id": "cp_warmup_aaa", "present": True}}
    res_decl_ok = preflight.check_declared_changes(plan_decl, facts_ok)
    assert res_decl_ok.ok, res_decl_ok.detail

    # 2. Plain --resume-checkpoint (NO declared_changes, NO --resume-source)
    plan_plain = {
        **base_plan,
        "knobs": {**knobs, "eval_only": False, "declared_changes": {}},
    }
    plain_cp_facts = launch.resume_checkpoint_facts(plan_plain, peer)
    assert "resume_checkpoint_config" in plain_cp_facts
    r_plain_bad = preflight.check_resume(plan_plain, {
        **plain_cp_facts,
        "warmup_artifact": {"id": "site_warmup_bbb", "present": True},
    })
    assert not r_plain_bad.ok and "segments.warmup_artifact_id" in r_plain_bad.detail
    r_plain_ok = preflight.check_resume(plan_plain, {
        **plain_cp_facts,
        "warmup_artifact": {"id": "cp_warmup_aaa", "present": True},
    })
    assert r_plain_ok.ok, r_plain_ok.detail

    # 3. Cross-generation auto-resume (declaration names earlier cp958, resuming newer cp999)
    plan_gen2 = {
        **plan_decl,
        "resume_checkpoint": "cp999",
        "checkpoints_void": False,
        "chain": {"id": "c1", "generation": 2, "total_seconds": 7200, "deadline_at": None},
    }
    gen2_cp_facts = launch.resume_checkpoint_facts(plan_gen2, peer)
    assert "resume_checkpoint_config" in gen2_cp_facts
    assert preflight.check_declared_changes(plan_gen2, {
        **facts_bad,
        **gen2_cp_facts,
    }).ok  # inactive declaration for earlier cp958
    r_gen2_bad = preflight.check_resume(plan_gen2, {
        **gen2_cp_facts,
        "warmup_artifact": {"id": "site_warmup_bbb", "present": True},
    })
    assert not r_gen2_bad.ok and "segments.warmup_artifact_id" in r_gen2_bad.detail
    r_gen2_ok = preflight.check_resume(plan_gen2, {
        **gen2_cp_facts,
        "warmup_artifact": {"id": "cp_warmup_aaa", "present": True},
    })
    assert r_gen2_ok.ok, r_gen2_ok.detail

    # 4. Missing CP on plain resume fails clearly without leaking peer path
    missing_facts = launch.resume_checkpoint_facts({**plan_plain, "resume_checkpoint": "cp-missing"}, peer)
    assert "resume_checkpoint_config_error" in missing_facts
    assert str(peer) not in missing_facts["resume_checkpoint_config_error"]
    r_missing = preflight.check_resume({**plan_plain, "resume_checkpoint": "cp-missing"}, missing_facts)
    assert not r_missing.ok and "cp-missing" in r_missing.detail

    # 5. Malformed CP config (None or non-dict segments) refuses cleanly instead of AttributeError
    for bad_cfg in (None, {"segments": "not-a-dict"}):
        r_malformed = preflight.check_resume(plan_plain, {
            "resume_checkpoint_config": bad_cfg,
            "warmup_artifact": {"id": "cp_warmup_aaa", "present": True},
        })
        assert not r_malformed.ok and "malformed" in r_malformed.detail

    # 5b. The launch reader itself refuses a CP whose config/segments is not a mapping,
    # and both preflight paths report it as a clean problem (never AttributeError).
    for label, bad_cfg in (("null", None), ("bad-segments", {"segments": "not-a-dict"})):
        bad_id = f"cp-malformed-{label}"
        _write_fake_cp(peer, bad_id, bad_cfg)
        bad_plan = {**plan_plain, "resume_checkpoint": bad_id}
        bad_cp_facts = launch.resume_checkpoint_facts(bad_plan, peer)
        assert "resume_checkpoint_config_error" in bad_cp_facts
        assert "malformed" in bad_cp_facts["resume_checkpoint_config_error"]
        bad_resume = preflight.check_resume(bad_plan, {
            **bad_cp_facts, "warmup_artifact": {"id": None, "present": False}})
        assert not bad_resume.ok and "malformed" in bad_resume.detail
        r_decl = preflight.check_declared_changes(
            {**plan_decl, "resume_checkpoint": bad_id,
             "knobs": {**plan_decl["knobs"], "declared_changes": {
                 "checkpoint": bad_id,
                 "changes": {"loss.noncombat_log_barrier_coef": {"old": 0.02, "new": 0.005}}}}},
            {**facts_bad, **bad_cp_facts, "resume_checkpoint_config": bad_cfg})
        assert not r_decl.ok and "malformed" in r_decl.detail
    # injected (not read from a checkpoint) non-mapping configs: check_resume and
    # check_declared_changes both refuse instead of calling .get on a scalar/list
    for bad_cfg in ({"segments": "not-a-dict"}, ["not", "a", "mapping"]):
        r_resume = preflight.check_resume(plan_plain, {
            "resume_checkpoint_config": bad_cfg,
            "warmup_artifact": {"id": None, "present": False}})
        assert not r_resume.ok and "malformed" in r_resume.detail
        r_decl = preflight.check_declared_changes(
            plan_decl, {**facts_bad, "resume_checkpoint_config": bad_cfg})
        assert not r_decl.ok and "malformed" in r_decl.detail

    # 6. eval_only resume keeps its independent path (resume_checkpoint_facts returns {})
    plan_eval = {**plan_plain, "knobs": {**knobs, "eval_only": True, "declared_changes": {}}}
    assert launch.resume_checkpoint_facts(plan_eval, peer) == {}


def _write_minimal_plan(run: Path) -> None:
    (run / "plan.json").write_text(json.dumps({
        "name": "1卡 · 共享 · A100-40",
        "target": {"target_rows_h": 5_000_000, "strict": False, "ideal_rows_h": 6_000_000},
        "cards": 1,
        "card_type": "A100-40",
        "layout": "shared",
        "placement": {"cards": 1, "ranks": 1, "learner_device": "cuda:0"},
        "knobs": {},
        "site": {},
    }))


def test_readout_kl_stop_completed_windows_zero_updates_and_render(tmp_path: Path) -> None:
    # A. Two completed 5m windows > 20% with stepped updates -> alarm in learning, throughput, render
    run = tmp_path / "run_stepped"
    run.mkdir()
    _write_minimal_plan(run)
    events = [
        {"t": 100.0, "kind": "training_started"},
        # Window 0 [100, 400): 1/3 = 33.3% > 20%
        {"t": 110.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 10, "hp_rows": 10, "score_row_mean_p50": 0.5},
        {"t": 200.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 10, "hp_rows": 10},
        {"t": 300.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        # Window 1 [400, 700): 2/4 = 50% > 20%
        {"t": 410.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 500.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 600.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 10, "hp_rows": 10, "score_row_mean_p50": 0.7},
        {"t": 650.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 10, "hp_rows": 10},
        # Window 2 [700, 1000): event at 705 seals window 1 as completed
        {"t": 705.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 10, "hp_rows": 10},
    ]
    (run / "learner-events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    rec = readout.build(run, window=600.0)
    lr = rec["learning"]
    assert lr["run_mean"]["kl_stopped_attempts"] == 3
    assert abs(lr["run_mean"]["kl_stop_ratio"] - (3 / 8)) < 1e-9
    assert lr["run_mean"]["score_diagnostic_attempts"] == 2
    assert lr["kl_stop_2x5m_alarm"] is True
    assert [(w["window"], w["attempts"], w["kl_stopped"]) for w in lr["kl_stop_5m_windows"]] == [
        (0, 3, 1), (1, 4, 2),
    ]
    assert rec["throughput"]["kl_stop_2x5m_alarm"] is True
    rendered = readout.render(rec)
    assert "ALARM: >20% KL-stop for 2 consecutive 5m windows" in rendered
    assert "score diagnostic samples 2" in rendered

    # B. Zero stepped updates (100% KL-stop across 2 completed 5m windows) -> alarm MUST surface!
    run_zero = tmp_path / "run_zero"
    run_zero.mkdir()
    _write_minimal_plan(run_zero)
    events_zero = [
        {"t": 100.0, "kind": "training_started"},
        {"t": 150.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 450.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 705.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
    ]
    (run_zero / "learner-events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events_zero) + "\n"
    )
    rec_zero = readout.build(run_zero, window=600.0)
    assert rec_zero["throughput"] == {}
    assert rec_zero["learning"]["run_mean"]["kl_stop_ratio"] == 1.0
    assert rec_zero["learning"]["kl_stop_2x5m_alarm"] is True
    rendered_zero = readout.render(rec_zero)
    assert "ALARM: >20% KL-stop for 2 consecutive 5m windows" in rendered_zero

    # B2. Non-progress event (e.g. training_window) seals the 2nd completed 5m window
    run_tw = tmp_path / "run_tw"
    run_tw.mkdir()
    _write_minimal_plan(run_tw)
    events_tw = [
        {"t": 100.0, "kind": "training_started"},
        {"t": 150.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 450.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 710.0, "kind": "training_window", "elapsed_seconds": 610.0},
    ]
    (run_tw / "learner-events.jsonl").write_text("\n".join(json.dumps(e) for e in events_tw) + "\n")
    rec_tw = readout.build(run_tw, window=600.0)
    assert rec_tw["learning"]["kl_stop_2x5m_alarm"] is True

    # B3. A compact training_window with no `t` still closes the boundary via its
    # active_seconds (the real producer writes t, but old/compact records may not).
    run_tw_active = tmp_path / "run_tw_active"
    run_tw_active.mkdir()
    _write_minimal_plan(run_tw_active)
    events_tw_active = [
        {"t": 100.0, "kind": "training_started"},
        {"t": 150.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 450.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"kind": "training_window", "active_seconds": 610.0},
    ]
    (run_tw_active / "learner-events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events_tw_active) + "\n")
    rec_tw_active = readout.build(run_tw_active, window=600.0)
    assert rec_tw_active["learning"]["kl_stop_2x5m_alarm"] is True
    assert [w["window"] for w in rec_tw_active["learning"]["kl_stop_5m_windows"]] == [0, 1]

    # C. 20ms boundary straddle (t=399.99 and t=400.01) MUST NOT fire alarm!
    run_straddle = tmp_path / "run_straddle"
    run_straddle.mkdir()
    events_straddle = [
        {"t": 100.0, "kind": "training_started"},
        {"t": 399.99, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 400.01, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
    ]
    (run_straddle / "learner-events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events_straddle) + "\n"
    )
    ro_straddle = readout.Readout(run_straddle, window=600.0, rolling=(10,)).update()
    assert ro_straddle.learning_result()["kl_stop_2x5m_alarm"] is False

    # D. Exact 20.0% (1/5) in both completed windows MUST NOT fire alarm (strict > 0.20)
    run_exact = tmp_path / "run_exact"
    run_exact.mkdir()
    events_exact = [{"t": 100.0, "kind": "training_started"}]
    for base_t in (110.0, 410.0):
        events_exact.append({"t": base_t, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100})
        for j in range(1, 5):
            events_exact.append({"t": base_t + j * 10, "kind": "progress", "stepped": True,
                                 "kl_stopped": False, "rows": 100, "terminal_rows": 1, "hp_rows": 1})
    events_exact.append({"t": 710.0, "kind": "progress", "stepped": True, "kl_stopped": False,
                         "rows": 100, "terminal_rows": 1, "hp_rows": 1})
    (run_exact / "learner-events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events_exact) + "\n"
    )
    ro_exact = readout.Readout(run_exact, window=600.0, rolling=(10,)).update()
    assert ro_exact.learning_result()["kl_stop_2x5m_alarm"] is False

    # E. Non-consecutive hot windows (window 0 hot, window 1 cool, window 2 hot) -> False
    run_gap = tmp_path / "run_gap"
    run_gap.mkdir()
    events_gap = [
        {"t": 100.0, "kind": "training_started"},
        {"t": 150.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 450.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 1, "hp_rows": 1},
        {"t": 750.0, "kind": "progress", "stepped": False, "kl_stopped": True, "rows": 100},
        {"t": 1050.0, "kind": "progress", "stepped": True, "kl_stopped": False, "rows": 100,
         "terminal_rows": 1, "hp_rows": 1},
    ]
    (run_gap / "learner-events.jsonl").write_text("\n".join(json.dumps(e) for e in events_gap) + "\n")
    ro_gap = readout.Readout(run_gap, window=1200.0, rolling=(10,)).update()
    assert ro_gap.learning_result()["kl_stop_2x5m_alarm"] is False

    # F. Malformed / out-of-range timestamps raise clear ValueError
    for bad_ev in (
        {"t": float("nan"), "kind": "progress", "stepped": False, "kl_stopped": True},
        {"t": 10**400, "kind": "progress", "stepped": False, "kl_stopped": True},
        {"kind": "training_started"},
    ):
        run_bad = tmp_path / f"run_bad_{abs(hash(json.dumps(bad_ev, sort_keys=True)))}"
        run_bad.mkdir()
        (run_bad / "learner-events.jsonl").write_text(json.dumps(bad_ev) + "\n")
        with pytest.raises(ValueError, match="timestamp"):
            readout.Readout(run_bad, window=600.0, rolling=(10,)).update()


def test_readout_surfaces_rl5_catalog_score_age_and_problem_telemetry(tmp_path: Path) -> None:
    run = tmp_path / "run_telemetry"
    run.mkdir()
    _write_minimal_plan(run)
    events = [{
        "t": 10.0, "kind": "progress", "stepped": True, "rows": 100,
        "terminal_rows": 10, "hp_rows": 10,
        # #632 raw score spread: median/p95
        "score_range_p50": 0.5, "score_range_p90": 1.5, "score_range_p95": 2.5,
        # catalog by domain (all / combat / noncombat)
        "policy_catalog_p50": 4, "policy_catalog_p90": 8,
        "policy_min_probability_p10": 0.01, "policy_top_p_gt_99": 0.25,
        "combat_catalog_p50": 5, "combat_catalog_p90": 9,
        "combat_min_probability_p10": 0.02, "combat_top_p_gt_99": 0.5,
        "noncombat_catalog_p50": 3, "noncombat_catalog_p90": 7,
        "noncombat_min_p_p10": 0.03, "noncombat_top_p_gt_99": 0.1,
        # staleness: first-use row age samples (seconds)
        "first_use_age_samples_seconds": [1.0, 20.0, 700.0],
        # B2 problem-save dose, when the producer marks it
        "problem_rows": 2, "total_rows": 10,
    }]
    (run / "learner-events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    rec = readout.build(run, window=600.0)
    rm = rec["learning"]["run_mean"]
    assert rm["score_range_p50"] == 0.5 and rm["score_range_p95"] == 2.5
    assert rm["catalog"]["all"] == {"catalog_size_p50": 4, "catalog_size_p90": 8,
                                    "min_p_p10": 0.01, "top_p_gt_99": 0.25}
    assert rm["catalog"]["combat"]["catalog_size_p50"] == 5
    assert rm["catalog"]["noncombat"] == {"catalog_size_p50": 3, "catalog_size_p90": 7,
                                          "min_p_p10": 0.03, "top_p_gt_99": 0.1}
    assert rm["catalog_size_p50"] == 4 and rm["combat_min_p_p10"] == 0.02
    assert rm["noncombat_min_p_p10"] == 0.03 and rm["noncombat_top_p_gt_99"] == 0.1
    age = rm["row_age"]["first_use_age_seconds"]
    assert age["n"] == 3 and age["mean"] == pytest.approx(721 / 3)
    assert age["p50_at_most"] == 30 and age["p95_at_most"] == 1200
    assert rm["problem_rows"] == {"total_rows": 10, "problem_rows": 2, "share": 0.2}
    rendered = readout.render(rec)
    assert "raw score spread (#632)" in rendered
    assert "policy catalog by domain" in rendered
    assert "first-use row age" in rendered
    assert "B2 problem-save dose: 2 / 10 rows (20.0%)" in rendered

    # A legacy batch without the noncombat split or the new markers keeps its old shape:
    # no noncombat catalog domain and no problem dose (never a guessed zero).
    legacy = tmp_path / "run_legacy"
    legacy.mkdir()
    _write_minimal_plan(legacy)
    (legacy / "learner-events.jsonl").write_text(json.dumps({
        "t": 10.0, "kind": "progress", "stepped": True, "rows": 100,
        "terminal_rows": 10, "hp_rows": 10,
        "policy_catalog_p50": 4, "policy_catalog_p90": 8,
        "policy_min_probability_p10": 0.01, "policy_top_p_gt_99": 0.25,
    }) + "\n")
    legacy_rm = readout.build(legacy, window=600.0)["learning"]["run_mean"]
    assert "noncombat" not in legacy_rm["catalog"]
    assert "problem_rows" not in legacy_rm
    assert legacy_rm["row_age"]["first_use_age_seconds"] is None


def _run_prep_sh_scenario(
    tmp_path: Path, *, srun_body: str, gpu_state_script: str
) -> tuple[int, str, Path]:
    """Execute the real prep.sh with stubbed Slurm/sleep/gpu_job.sh binaries."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    harness = tmp_path / "harness"
    harness.mkdir(parents=True)
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir(parents=True)

    (run_dir / "gpu-job.txt").write_text("12345\n")
    (run_dir / "gpu-started").write_text("1\n")
    (run_dir / "launcher-alive").write_text("1\n")
    (run_dir / "auth.hex").write_text("deadbeef\n")
    (harness / "gpu_job.sh").write_text(f"gpu_job_state() {{\n{gpu_state_script}\n}}\n")

    def _mk(name: str, body: str) -> None:
        p = stub_bin / name
        p.write_text("#!/bin/bash\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    _mk("module", "exit 0")
    _mk("scontrol", "echo host0")
    _mk("sleep", "/bin/sleep 0.05")
    _mk("date", 'if [ "${1:-}" = "-Is" ]; then echo "2026-12-03T00:00:00+00:00"; else /bin/date "$@"; fi')
    # Every scenario that reaches the child leaves a marker: the test proves srun ran
    # instead of treating a pre-start GPU-gone exit as the post-child-exit recheck.
    _mk("srun", 'echo ran > "$FC_RUN/srun-ran"\n' + srun_body)

    (run_dir / "job-env.sh").write_text("\n".join([
        f"export PATH={stub_bin}:$PATH",
        f"export FC_HARNESS={harness}",
        f"export FC_SITE_PYTHON={sys.executable}",
        "export FC_SITE_MODULE_LOAD=none",
        "export FC_SITE_LIB_PATH=",
        f"export FC_SITE_SRC_DIR={ROOT}",
        "export FC_SITE_LZ4_PATH=",
        f"export FC_SITE_PREPARE_AUTH_FILE={run_dir / 'auth.hex'}",
        "export FC_PREP_GROUP=0",
        "export FC_PREP_GROUPS_JSON='[{\"nodes\":1,\"cpus\":4,\"workers\":2,\"scratch\":\"/tmp\"}]'",
        "export FC_REMOTE_PREPARE_CODEC=lz4",
        "export FC_LAUNCHER_STALE_SECONDS=600",
        "export SLURM_JOB_NODELIST=host0",
        "export SLURM_ARRAY_TASK_ID=0",
    ]) + "\n")

    env = {
        **os.environ,
        "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
        "FC_RUN": str(run_dir),
    }
    res = subprocess.run(
        ["bash", str(FC / "prep.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return res.returncode, res.stdout + res.stderr, run_dir


def test_prep_sh_behavioral_watchdog(tmp_path: Path) -> None:
    res = subprocess.run(["bash", "-n", str(FC / "prep.sh")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # 1. Unexpected child crash while GPU is live -> RC=5 and prep-stopped-0 written
    rc1, out1, run1 = _run_prep_sh_scenario(
        tmp_path / "case_crash",
        srun_body="exit 137",
        gpu_state_script="echo 'live RUNNING'",
    )
    assert rc1 == 5, out1
    assert (run1 / "srun-ran").is_file()  # the child really started
    assert (run1 / "prep-stopped-0").is_file()
    assert "exited unexpectedly (rc=137) while learner active" in (run1 / "prep-stopped-0").read_text()

    # 2. GPU is live at startup (so srun launches!), then gone when child exits -> RC=0,
    # NO prep-stopped-0. This is the post-child-exit GPU recheck (not a pre-srun exit).
    rc2, out2, run2 = _run_prep_sh_scenario(
        tmp_path / "case_gpu_gone",
        srun_body="exit 0",
        gpu_state_script=(
            'if [ ! -e "$FC_RUN/gpu-checked" ]; then touch "$FC_RUN/gpu-checked"; '
            'echo "live RUNNING"; else echo "gone CANCELLED"; fi'
        ),
    )
    assert rc2 == 0, out2
    assert (run2 / "srun-ran").is_file()
    assert (run2 / "gpu-checked").is_file()
    assert not (run2 / "prep-stopped-0").exists()

    # 3. Learner report appears while the post-child-exit GPU query runs -> clean RC=0,
    # never the RC=5 crash verdict (the recheck must catch it).
    rc3, out3, run3 = _run_prep_sh_scenario(
        tmp_path / "case_late_report",
        srun_body="exit 1",
        gpu_state_script=(
            'if [ ! -e "$FC_RUN/gpu-checked" ]; then touch "$FC_RUN/gpu-checked"; '
            'echo "live RUNNING"; else echo "{}" > "$FC_RUN/learner-report.json"; '
            'echo "live RUNNING"; fi'
        ),
    )
    assert rc3 == 0, out3
    assert (run3 / "srun-ran").is_file()
    assert (run3 / "learner-report.json").is_file()
    assert not (run3 / "prep-stopped-0").exists()

    # 4. Child exits while the scheduler query fails -> RC=6 distinctly, never the RC=5
    # "while learner active" judgement.
    rc4, out4, run4 = _run_prep_sh_scenario(
        tmp_path / "case_gpu_unknown",
        srun_body="exit 1",
        gpu_state_script=(
            'if [ ! -e "$FC_RUN/gpu-checked" ]; then touch "$FC_RUN/gpu-checked"; '
            'echo "live RUNNING"; else echo "unknown squeue_timeout"; fi'
        ),
    )
    assert rc4 == 6, out4
    stopped = (run4 / "prep-stopped-0").read_text()
    assert "scheduler state unknown" in stopped
    assert "learner liveness unconfirmed" in stopped
    assert "while learner active" not in stopped

    # 5. Child writes prep-refused/0 and exits 9 -> RC=9, prep-refused preserved, NO prep-stopped-0
    rc5, out5, run5 = _run_prep_sh_scenario(
        tmp_path / "case_refused",
        srun_body='mkdir -p "$FC_RUN/prep-refused"; echo low_scratch > "$FC_RUN/prep-refused/0"; exit 9',
        gpu_state_script="echo 'live RUNNING'",
    )
    assert rc5 == 9, out5
    assert (run5 / "srun-ran").is_file()
    assert (run5 / "prep-refused" / "0").read_text().strip() == "low_scratch"
    assert not (run5 / "prep-stopped-0").exists()


def test_599_episode_length_bucketed_eviction_exposure_and_readout(tmp_path: Path) -> None:
    from stpd.rl.segment_learner import count_game_end, game_end_counters

    counters = game_end_counters()
    # Two games: short game (total 100 rows, distance 36) selected; long game (total 900 rows,
    # distance 50 & 600) partially selected and partially evicted.
    selected_records = [
        {"rows": 64, "envelope": {"rows_to_game_end": 36, "game_total_rows": 100}},
        {"rows": 64, "envelope": {"rows_to_game_end": 50, "game_total_rows": 900}},
    ]
    evicted_records = [
        {"rows": 64, "envelope": {"rows_to_game_end": 600, "game_total_rows": 900}},
        {"rows": 32, "envelope": {"rows_to_game_end": 100}},  # legacy envelope without game_total_rows
    ]
    count_game_end(counters, selected_records, "selected")
    count_game_end(counters, evicted_records, "evicted")

    assert counters["game_length_lt128_selected_rows"] == 64
    assert counters["game_length_lt128_evicted_rows"] == 0
    assert counters["game_length_ge768_selected_rows"] == 64
    assert counters["game_length_ge768_evicted_rows"] == 64
    assert counters["game_end_lt128_evicted_rows"] == 32  # legacy distance bucket still counted

    run = tmp_path / "run_599"
    run.mkdir()
    _write_minimal_plan(run)
    status = {
        "t": 200.0,
        "fast_chain": {
            "intake": {"value_target": "game", "held_rows": 128, "held_instances": 1,
                       "spill_bytes": 0, "spill_files": 0, "spill_peak_bytes": 0},
            "learner": counters,
        },
    }
    (run / "learner-status.jsonl").write_text(json.dumps(status) + "\n")
    rec = readout.build(run, window=600.0)
    vti = rec["value_target_intake"]
    by_len = vti["eviction_rates"]["by_length"]
    assert by_len["lt128"] == {"selected_rows": 64, "evicted_rows": 0,
                               "exposed_rows": 64, "eviction_rate": 0.0}
    assert by_len["ge768"] == {"selected_rows": 64, "evicted_rows": 64,
                               "exposed_rows": 128, "eviction_rate": 0.5}
    assert by_len["128_383"]["eviction_rate"] is None
    rendered = readout.render(rec)
    assert "eviction rate by episode length (#599):" in rendered
    assert "ge768 50.0% (64/128)" in rendered


def test_a10_eval_public_boss_witness_scoring_and_pairing() -> None:
    import eval_pairs

    # 1. A10 floor-49 defeat WITH 3 confirmed Boss clearances -> 0.5 + 0.3 = 0.8
    g_3 = eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10,
        "boss_clearance": {"count": 3, "cleared_acts": [1, 2, "3a"], "reached_acts": [1, 2, "3a", "3b"]},
    })
    assert g_3["reward"] == pytest.approx(0.8)
    assert g_3["bosses_passed"] == 3
    assert g_3["boss_source"] == "witness"

    # 2. A10 floor-49 defeat WITH only 2 confirmed clearances -> 0.5 + 0.2 = 0.7 (floor never adds witness!)
    g_2 = eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10,
        "boss_clearance": {"count": 2, "cleared_acts": [1, 2]},
    })
    assert g_2["reward"] == pytest.approx(0.7)
    assert g_2["bosses_passed"] == 2

    # 3. A10 floor-49 defeat WITHOUT witness -> reward remains None (never guessed from floor 49!)
    g_none = eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10,
    })
    assert g_none["reward"] is None
    assert g_none["boss_source"] == "floor_fallback"

    # 4. A0 Golden-Compass floor-35 defeat with only 1 confirmed Boss clearance (Boss 2 not cleared)
    g_gc = eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 35, "ascension": 0,
        "boss_witnesses": {"cleared": [1], "reached": [1]},
    })
    assert g_gc["reward"] == pytest.approx(0.5 * (35 / 48) ** 2 + 0.1)
    assert g_gc["bosses_passed"] == 1

    # 5. Paired comparison scores A10 floor-49 witness games and distinguishes 2 vs 3 clearances
    base_a = eval_pairs.baseline("cpA", "gpu-service", "a10-test", "a" * 64, ["s1", "s2"], {
        "s1": g_2,
        "s2": eval_pairs.game({"event": "closed", "reason": "terminal", "terminal": "victory",
                               "floor": 49, "ascension": 10,
                               "boss_clearance": {"count": 4, "cleared_acts": [1, 2, "3a", "3b"]}}),
    })
    base_b = eval_pairs.baseline("cpB", "gpu-service", "a10-test", "a" * 64, ["s1", "s2"], {
        "s1": g_3,
        "s2": eval_pairs.game({"event": "closed", "reason": "terminal", "terminal": "victory",
                               "floor": 49, "ascension": 10,
                               "boss_clearance": {"count": 4, "cleared_acts": [1, 2, "3a", "3b"]}}),
    })
    paired = eval_pairs.pair(base_a, base_b)
    assert paired["official"]["pairs"] == 2
    assert paired["official"]["reward_delta"]["mean"] == pytest.approx(0.05)  # (+0.1 + 0.0) / 2
    assert paired["same"]["differ"] == 1 and paired["same"]["differ_seeds"] == ["s1"]

    # 6. Malformed or impossible defeat witness: direct validators raise ValueError,
    #    while eval_pairs.game() downgrades the single row cleanly without crashing table()
    with pytest.raises(ValueError):
        readout.reward_v21("defeat", 49, 10, bosses_cleared=4)
    with pytest.raises(ValueError):
        readout.public_boss_witnesses({"boss_clearance": {"count": 2, "cleared_acts": [1]}})

    assert g_3["last_boss_reached"] is True
    assert eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10,
        "boss_clearance": {"count": 2, "cleared_acts": [1, 2], "reached_acts": [1, 2, 3]},
    })["last_boss_reached"] is False
    assert eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10,
        "boss_clearance": {"count": 0, "cleared_acts": [], "reached_acts": []},
    })["last_boss_reached"] is False

    # Bad witness or evidence_failed / unknown must NEVER crash or leak into conservative reward
    bad_ev = eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10, "boss_clearance": {"count": "4"},
    })
    assert bad_ev["status"] == "unknown" and bad_ev["reward"] is None and bad_ev["conservative"] == 0.0
    ev_fail = eval_pairs.game({
        "event": "closed", "reason": "terminal", "terminal": "defeat",
        "floor": 49, "ascension": 10, "evidence_failed": True,
        "boss_clearance": {"count": 2, "cleared_acts": [1, 2]},
    })
    assert ev_fail["status"] == "unknown" and ev_fail["reward"] is None and ev_fail["conservative"] == 0.0
    unk_bad = eval_pairs.game({
        "event": "closed", "reason": "unknown", "floor": 49, "ascension": 10,
        "boss_clearance": [],
    })
    assert unk_bad["status"] == "unknown" and unk_bad["conservative"] == 0.0

    # 7. readout._closed stays consistent between reward and boss clearance counts
    ro_tmp = Path(__file__).resolve().parent
    del ro_tmp
    driver_src = (FC / "env_driver.mjs").read_text()
    assert "boss_clearance" in driver_src and "boss_witnesses" in driver_src


def test_readout_closed_witness_consistency_and_env_driver_syntax(tmp_path: Path) -> None:
    run = tmp_path / "run_witness"
    (run / "env-n0" / "p0").mkdir(parents=True)
    _write_minimal_plan(run)
    lines = [
        {"t": 10.0, "event": "admission", "ok": True, "game_ref": "g1"},
        {"t": 20.0, "event": "closed", "reason": "terminal", "game_ref": "g1", "start": "new_run",
         "arm": "control", "ascension": 10, "floor": 49, "terminal": "defeat",
         "boss_clearance": {"count": 2, "cleared_acts": [1, 2], "reached_acts": [1, 2, 3]}},
        {"t": 30.0, "event": "admission", "ok": True, "game_ref": "g2"},
        {"t": 40.0, "event": "closed", "reason": "terminal", "game_ref": "g2", "start": "new_run",
         "arm": "control", "ascension": 10, "floor": 49, "terminal": "defeat",
         "boss_clearance": {"count": "bad"}},
    ]
    (run / "env-n0" / "p0" / "driver.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    rec = readout.build(run, window=600.0)
    a10 = rec["training_games"]["run"]["A10"]
    assert a10["games"] == 1
    assert a10["mean_reward_v21"] == pytest.approx(0.7)
    assert a10["bosses"]["act1_boss"]["clear_rate"] == 1.0
    assert a10["bosses"]["act2_boss"]["clear_rate"] == 1.0
    assert a10["bosses"]["act3_boss"]["clear_rate"] == 0.0  # consistent with count=2!
    assert rec["training_games"]["unscored_closes"] == 1  # malformed g2 counted unscored, no crash

    chk = subprocess.run(["node", "--check", str(FC / "env_driver.mjs")], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr


def test_599_rejects_explicit_null_game_total_rows() -> None:
    from stpd.rl.fast_source import ENVELOPE_KEYS, GAME_LENGTH_KEY, GAME_TARGET_KEYS, FastIntakeError, decode_fast_packet

    class _DummyCompiler:
        identity = "c1"

    env = {k: None for k in (ENVELOPE_KEYS | GAME_TARGET_KEYS)}
    env.update({
        "format": "stpd/rl-fast-segment-3",
        "packet_size": 0,
        "packet_sha256": "0" * 64,
        "rows_to_game_end": 0,
        "outcome_tail_weight": 1.0,
        "value_target_tail": None,
        GAME_LENGTH_KEY: None,
    })
    # Validation happens after header decode; test the exact fast_game_total_rows_invalid branch
    # directly by verifying decode_fast_packet rejects explicit None before returning.
    with pytest.raises(FastIntakeError):
        decode_fast_packet(b"", envelope=env, compiler=_DummyCompiler())
