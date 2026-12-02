"""Unit and behavioral tests for 2026-12-03 Codex-audited non-RL pure-win fixes:
1. launch.resume_checkpoint_facts + preflight.py: site warmup_artifact_id alignment across
   declared-change resumes, plain --resume-checkpoint, and cross-generation auto-resumes.
2. readout.py (#632): completed 5-minute KL-stop windows with denominators, zero-update
   visibility in JSON + rendered text, boundary/exact-20%/non-consecutive/bad-timestamp checks.
3. prep.sh (#620): executable Bash behavior tests for live child crash (RC=5), GPU-gone race
   (RC=0, no false RC=5), and prep-refused preservation (RC=9).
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
    _mk("srun", srun_body)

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
    assert (run1 / "prep-stopped-0").is_file()
    assert "exited unexpectedly (rc=137) while learner active" in (run1 / "prep-stopped-0").read_text()

    # 2. GPU is live at startup (so srun launches!), then gone when child exits -> RC=0, NO prep-stopped-0
    rc2, out2, run2 = _run_prep_sh_scenario(
        tmp_path / "case_gpu_gone",
        srun_body="exit 0",
        gpu_state_script=(
            'if [ ! -e "$FC_RUN/gpu-checked" ]; then touch "$FC_RUN/gpu-checked"; '
            'echo "live RUNNING"; else echo "gone CANCELLED"; fi'
        ),
    )
    assert rc2 == 0, out2
    assert (run2 / "gpu-checked").is_file()
    assert not (run2 / "prep-stopped-0").exists()

    # 3. GPU is live at startup, then scheduler returns unknown when child exits -> RC=5 with unknown label
    rc3, out3, run3 = _run_prep_sh_scenario(
        tmp_path / "case_gpu_unknown",
        srun_body="exit 1",
        gpu_state_script=(
            'if [ ! -e "$FC_RUN/gpu-checked" ]; then touch "$FC_RUN/gpu-checked"; '
            'echo "live RUNNING"; else echo "unknown squeue_timeout"; fi'
        ),
    )
    assert rc3 == 5, out3
    assert "GPU job state unknown" in (run3 / "prep-stopped-0").read_text()
    assert "while learner active" not in (run3 / "prep-stopped-0").read_text()

    # 4. Child writes prep-refused/0 and exits 9 -> RC=9, prep-refused preserved, NO prep-stopped-0
    rc4, out4, run4 = _run_prep_sh_scenario(
        tmp_path / "case_refused",
        srun_body='mkdir -p "$FC_RUN/prep-refused"; echo low_scratch > "$FC_RUN/prep-refused/0"; exit 9',
        gpu_state_script="echo 'live RUNNING'",
    )
    assert rc4 == 9, out4
    assert (run4 / "prep-refused" / "0").read_text().strip() == "low_scratch"
    assert not (run4 / "prep-stopped-0").exists()
