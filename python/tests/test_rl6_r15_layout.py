"""R15: measured-budget cells, W6/W8 fallback, and the graph-budget contract.

The tests are CPU-only: they build real launch plans from the example site and
never touch a GPU, Slurm or a run directory.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

FASTCHAIN = Path(__file__).resolve().parents[2] / "tools/friday/fastchain"
PROFILE = FASTCHAIN / "rl6-r15-short.toml"
SITE = FASTCHAIN / "site.example.toml"
NAMES = ("layout", "run_profile", "rl6_launch", "r15", "r15_short_window")


def _load_fastchain():
    """Load the launcher's plain-name modules without leaking them to other tests."""
    saved_path = list(sys.path)
    saved = {name: sys.modules.pop(name) for name in NAMES if name in sys.modules}
    sys.path.insert(0, str(FASTCHAIN))
    try:
        loaded = [importlib.import_module(name) for name in NAMES]
    finally:
        for name in NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        sys.path[:] = saved_path
    return loaded


layout, run_profile, rl6_launch, r15, sweep_mod = _load_fastchain()


def _plan(workers: int, per_core: int, *, allow_candidate: bool = True,
          allow_fallback: bool = True):
    overrides = [
        "smoke_wall_seconds=240",
        f"rl6.inference_workers={workers}",
        f"rl6.workers_per_core={per_core}",
        f"rl6.layout_fallback={'true' if allow_fallback else 'false'}",
    ]
    if workers > 4:
        preset = r15.graph_presets(workers)
        overrides += [
            f"rl6.graph_max_graphs={preset['graph_max_graphs']}",
            "rl6.graph_batch_buckets="
            + json.dumps(preset["graph_batch_buckets"], separators=(",", ":")),
        ]
    profile = run_profile.load_profile(PROFILE, overrides)
    site = run_profile.load_site(SITE)
    return rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / f"run-test-w{workers}c{per_core}",
        runtag=f"test-w{workers}c{per_core}", card_type="A100-40",
        cards=rl6_launch.RL6_CARDS, env_cores=256, smoke=True, dry_run=True,
        allow_candidate=allow_candidate)


def _r15_checks(plan):
    return {check["name"]: check for check in plan["checks"]
            if check["name"].startswith("r15.")}


def test_grid_is_nine_cells_and_w4_6_is_admitted() -> None:
    rows = r15.grid({})
    assert [(row["requested"]["inference_workers"],
             row["requested"]["workers_per_core"]) for row in rows] == [
        (workers, per_core)
        for workers in (4, 6, 8)
        for per_core in (6, 10, 12)]
    baseline = rows[0]
    assert baseline["status"] == "admitted"
    assert baseline["effective"] == baseline["requested"]


def test_measured_bounds_are_the_apportioned_card_peaks() -> None:
    low, high = r15.inference_per_worker_bounds()
    assert low == 26_776 / 4
    assert high == 32_446 / 4
    w4 = r15.assess(4, 6)
    assert (w4.inference_verdict, w4.status) == ("admitted", "admitted")
    w6 = r15.assess(6, 6)
    assert (w6.inference_verdict, w6.status) == ("candidate", "candidate")
    w8 = r15.assess(8, 6)
    assert (w8.inference_verdict, w8.status) == ("refused", "refused")


def test_env_ten_per_core_is_candidate_and_twelve_is_refused() -> None:
    ten = r15.assess(4, 10)
    assert (ten.env_verdict, ten.status) == ("candidate", "candidate")
    assert ten.env_headroom_mib == pytest.approx(49_152 - 48_015, abs=0.01)
    twelve = r15.assess(4, 12)
    assert (twelve.env_verdict, twelve.status) == ("refused", "refused")


def test_refused_w8_falls_back_to_w6_per_core_ten() -> None:
    resolved = r15.resolve({
        "inference_workers": 8, "workers_per_core": 12,
        "layout_fallback": True}, allow_fallback=True)
    assert resolved["requested_status"] == "refused"
    assert resolved["effective"] == {"inference_workers": 6,
                                     "workers_per_core": 10}
    assert resolved["fallback"]["used"] is True
    assert resolved["status"] == "candidate"


def test_no_fallback_leaves_the_refused_request_in_place() -> None:
    resolved = r15.resolve({
        "inference_workers": 8, "workers_per_core": 12}, allow_fallback=False)
    assert resolved["requested_status"] == "refused"
    assert resolved["effective"] == resolved["requested"]
    assert resolved["fallback"]["used"] is False


def test_plan_records_request_effective_and_graph_env() -> None:
    plan = _plan(8, 12, allow_candidate=True, allow_fallback=True)
    assert plan["r15"]["requested"] == {"inference_workers": 8,
                                        "workers_per_core": 12}
    assert plan["r15"]["effective"] == {"inference_workers": 6,
                                        "workers_per_core": 10}
    assert plan["inference_workers"] == 6
    assert plan["env_workers"] == 2_560
    checks = _r15_checks(plan)
    assert checks["r15.memory"]["ok"] is True
    assert checks["r15.memory"]["warn"] is True
    assert checks["r15.counts"]["ok"] is True
    assert checks["r15.fallback"]["ok"] is True
    env = rl6_launch.job_env(plan)
    assert "FC_RL6_R15_REQUESTED='{\"inference_workers\":8,\"workers_per_core\":12}'" in env
    assert "FC_RL6_R15_EFFECTIVE='{\"inference_workers\":6,\"workers_per_core\":10}'" in env
    assert "FC_RL6_GRAPH_CONTRACT=stpd/rl6-graph-budget-1" in env
    assert "FC_RL6_GRAPH_MAX_GRAPHS=32" in env
    assert "FC_RL6_GRAPH_BATCH_BUCKETS=16,32,64,128,256" in env


def test_w6_candidate_blocks_without_the_candidate_flag() -> None:
    plan = _plan(6, 10, allow_candidate=False, allow_fallback=True)
    checks = _r15_checks(plan)
    assert plan["r15"]["status"] == "candidate"
    assert checks["r15.memory"]["ok"] is False
    assert "needs --r15-candidate" in checks["r15.memory"]["detail"]
    assert plan["r15"]["effective"] == {"inference_workers": 6,
                                        "workers_per_core": 10}
    assert all(check["ok"] for check in plan["checks"]
               if check["name"] != "r15.memory")


def test_refused_w8_blocks_even_with_the_candidate_flag() -> None:
    plan = _plan(8, 12, allow_candidate=True, allow_fallback=False)
    assert plan["r15"]["status"] == "refused"
    assert _r15_checks(plan)["r15.memory"]["ok"] is False


def test_graph_contract_rejects_bad_values() -> None:
    bad = ({"graph_max_graphs": 0}, {"graph_max_graphs": 129},
           {"graph_batch_buckets": []}, {"graph_batch_buckets": [64, 32]},
           {"graph_batch_buckets": [0, 16]})
    for rl6 in bad:
        with pytest.raises(ValueError):
            r15.graph_budget(rl6)
    good = r15.graph_budget({
        "graph_max_graphs": 32, "graph_batch_buckets": [16, 64, 256],
        "graph_scene_buckets": [64, 96, 128],
        "graph_action_buckets": [16, 32], "compile_inference": True})
    assert good["active"] is True
    assert good["env"]["FC_RL6_GRAPH_MAX_GRAPHS"] == "32"
    assert good["env"]["FC_RL6_GRAPH_BATCH_BUCKETS"] == "16,64,256"
    assert good["warmup_captures_lower_bound"] == 6


def test_profile_refuses_an_unsorted_bucket_list() -> None:
    with pytest.raises(run_profile.ProfileError):
        run_profile.load_profile(
            PROFILE, ["rl6.graph_batch_buckets=[64,32]"])


def test_sweep_builds_the_nine_real_plans() -> None:
    rows = sweep_mod.sweep()
    assert len(rows) == 9
    commands = sweep_mod.render_commands(rows)
    assert len(commands) == 9
    assert "--r15-candidate" not in commands[0]  # W4/6 admitted
    assert "--r15-candidate" in commands[1]  # W4/10 candidate
    assert "--r15-candidate" in commands[4]  # W6/10
    assert "rl6.graph_max_graphs=32" in commands[4]
    assert "--r15-candidate" in commands[8]  # W8/12 is still a candidate request
    assert "SITE.toml" in commands[0]
    assert [row["requested"] for row in rows] == [
        {"inference_workers": workers, "workers_per_core": per_core}
        for workers in (4, 6, 8) for per_core in (6, 10, 12)]
    assert rows[0]["status"] == "admitted"
    assert rows[0]["checks_ok"] is True
    # W8 and 12/core are refused as requests and land on W6/10.
    assert rows[-1]["requested_status"] == "refused"
    assert rows[-1]["effective"] == {"inference_workers": 6,
                                     "workers_per_core": 10}


def test_mixed_layout_is_evidence_only_not_bounded() -> None:
    evidence = r15.mixed_layout_evidence()
    assert evidence["bounded"] is False
    assert evidence["candidate_mapping"]["total_inference_workers"] == 8
    assert evidence["candidate_mapping"]["extra_inference_workers_per_train_card"] == 2
    assert any("MPS" in reason for reason in evidence["reasons"])
    assert any("layout.py:88-101" in reason for reason in evidence["reasons"])


def test_mixed_layout_mapping_is_refused_by_the_real_placer() -> None:
    """The CPU dry-run of the co-located mapping stops at the real placer."""
    with pytest.raises(layout.LayoutError,
                       match="exactly one inference card"):
        layout.place("inference,inference+train,inference+train", 3, "A100-40",
                     service_cores=16, rank_cores=16)


def test_existing_stage3_dry_run_still_admits_w4() -> None:
    profile = run_profile.load_profile(FASTCHAIN / "rl6-stage3.toml")
    site = run_profile.load_site(SITE)
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-test-stage3",
        runtag="test-stage3", card_type="A100-40", cards=3, dry_run=True)
    assert plan["r15"]["status"] == "admitted"
    assert all(check["ok"] for check in plan["checks"])
