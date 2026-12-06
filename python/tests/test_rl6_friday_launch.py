"""RL6 Friday one-command `1i+2t` launch: topology, dry-run, contract and RL5 parity.

The plan is pure data: one DHR1 inference card, two `torchrun` training cards and
the pinned direct-host `Sts2Headless` environment pool.  These tests pin the
portable contract (vocabulary/shards/publish/model/CommitAck), the distillation
teacher fail-closed rule, the dry-run CLI, and the fact that an RL5 profile never
enters any RL6 branch.
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("fcntl", reason="Friday tools target POSIX Slurm")

FASTCHAIN = Path(__file__).resolve().parents[2] / "tools" / "friday" / "fastchain"
PROFILE = FASTCHAIN / "rl6-100m.toml"
RL5_FAST = FASTCHAIN / "rl5-fastchain.toml"
RL5_TWO = FASTCHAIN / "rl5-two-cell.toml"
SITE = FASTCHAIN / "site.example.toml"
REPO = FASTCHAIN.parents[2]


def load_fastchain():
    """Load the launcher modules by their plain names, then restore sys.modules."""
    names = ("run_profile", "learner_config", "layout", "preflight", "rl6_launch",
             "launch", "readout", "cp_retention", "supervise")
    saved_path = list(sys.path)
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(FASTCHAIN))
    try:
        loaded = [importlib.import_module(name) for name in names]
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        sys.path[:] = saved_path
    return loaded


run_profile, learner_config, layout, preflight, rl6_launch, launch, readout, \
    cp_retention, supervise = load_fastchain()


def site_dict(tmp_path):
    """The example site with only its writable roots moved under tmp_path."""
    site = run_profile.load_site(SITE)
    site = json.loads(json.dumps(site))
    site["work_root"] = str(tmp_path / "runs")
    site["src_dir"] = str(REPO)
    return site


def rl6_plan(tmp_path, overrides=(), *, site=None, run_name="run-rl6"):
    profile = run_profile.load_profile(PROFILE, list(overrides))
    site = site or site_dict(tmp_path)
    return rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / run_name, runtag=run_name[4:])


def role(plan, name):
    return next(item for item in plan["roles"] if item["role"] == name)


def option(command, flag):
    return command[command.index(flag) + 1]


def test_profile_default_ppo_and_distill_teacher_fails_closed(tmp_path):
    profile = run_profile.load_profile(PROFILE)
    rl6 = profile["rl6"]["value"]
    assert rl6["schema"] == "spireagent/friday-fastchain-rl6-profile-1"
    assert rl6["entry"] == "ppo" and rl6["model"] == "mfast_256"
    assert rl6["layout"] == "1i+2t"
    assert rl6["inference_cards"] == 1 and rl6["training_cards"] == 2
    assert rl6["require_commit_ack"] is True
    assert rl6["workers_per_node"] >= 1
    assert rl6["transport"] == "unix"

    # The profile itself still loads for distillation; the planner is the gate.
    distill = run_profile.load_profile(PROFILE, ["rl6.entry=distill_5m"])
    assert distill["rl6"]["value"]["entry"] == "distill_5m"
    with pytest.raises(rl6_launch.Rl6PlanError, match="teacher_dir"):
        rl6_launch.build_rl6_launch_plan(
            distill, site_dict(tmp_path), Path(site_dict(tmp_path)["work_root"]) / "run-d")
    # launch.build_plan is the same gate (the one-command path).
    with pytest.raises(rl6_launch.Rl6PlanError, match="teacher_dir"):
        launch.build_plan("rl6d", run_profile.values(distill), site_dict(tmp_path),
                          cards=3, card_type="A100-40", layout_spec=None,
                          env_cores=None, smoke=False, probe_rows=[])

    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "teacher.json").write_text("[]")
    with_teacher = run_profile.load_profile(
        PROFILE, ["rl6.entry=distill_5m", f"rl6.teacher_dir={teacher}"])
    plan = rl6_launch.build_rl6_launch_plan(
        with_teacher, site_dict(tmp_path),
        Path(site_dict(tmp_path)["work_root"]) / "run-d")
    assert plan["contract"]["runner_mode"] == "distill"
    assert plan["teacher"]["json"] == str(teacher / "teacher.json")
    learner = role(plan, rl6_launch.RL6_ROLE_LEARNER)["command"]
    assert option(learner, "--mode") == "distill"
    assert option(learner, "--teacher-json") == str(teacher / "teacher.json")
    assert option(learner, "--rows") == "5000000"
    assert "--distill-temperature" in learner and "--distill-decay-steps" in learner

    with pytest.raises(rl6_launch.Rl6PlanError, match="require_commit_ack"):
        rl6_plan(tmp_path, ["rl6.require_commit_ack=false"])


def test_plan_wires_the_three_roles_with_one_shared_contract(tmp_path):
    plan = rl6_plan(tmp_path)
    assert plan["schema"] == rl6_launch.RL6_PLAN_SCHEMA
    assert plan["layout"] == "1i+2t" and plan["cards"] == 3
    assert [item["role"] for item in plan["roles"]] == list(rl6_launch.RL6_ROLES)
    contract = plan["contract"]
    for item in plan["roles"]:
        assert item["contract"] == contract

    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    learner = role(plan, rl6_launch.RL6_ROLE_LEARNER)
    environment = role(plan, rl6_launch.RL6_ROLE_ENV)
    assert inference["cards"] == [0]
    assert learner["cards"] == [1, 2]
    assert inference["readiness"]["kind"] == "unix_socket"
    assert inference["readiness"]["ready_file"].endswith("rl6-inference-ready")

    command = inference["command"]
    assert "stpd.p1.inference_service" in command and "rl6-dhr1" in command
    assert option(command, "--socket") == inference["readiness"]["path"]
    assert option(command, "--socket").endswith("dhr1.sock")
    assert option(command, "--shard-dir") == contract["shard_dir"]
    assert option(command, "--publish-dir") == contract["publish_dir"]
    assert option(command, "--vocabulary") == contract["vocab_path"]
    assert option(command, "--model") == "MFast-256"
    assert option(command, "--max-batch-rows") == "256"
    assert inference["env"]["RL6_REQUIRE_COMMIT_ACK"] == "1"
    assert "require_commit_ack" in inference["capabilities"]

    learner_command = learner["command"]
    assert learner_command[:3] == ["torchrun", "--nproc_per_node=2", "--standalone"]
    assert "-m" in learner_command and "stpd.rl.rl6_runner" in learner_command
    assert option(learner_command, "--mode") == "ppo"
    assert option(learner_command, "--model") == contract["model_arch"]
    assert option(learner_command, "--shard-root") == contract["shard_dir"]
    assert option(learner_command, "--publish-dir") == contract["publish_dir"]
    assert option(learner_command, "--vocab-path") == contract["vocab_path"]
    assert option(learner_command, "--dataset-rows") == "16384"
    assert option(learner_command, "--microbatch-rows") == "256"
    assert option(learner_command, "--target-kl") == "0.03"
    assert learner_command.count("--target-kl") == 1
    assert option(learner_command, "--steps") == "1000000000"  # wall-bound
    assert "--advantage-norm" in learner_command
    assert "--checkpoint" not in learner_command

    assert environment["nodes"] == plan["env_nodes"] >= 1
    assert environment["workers_per_node"] == plan["env_workers_per_node"]
    assert len(environment["worker_commands"]) == plan["env_workers_per_node"]
    assert environment["env"]["STS2_HEADLESS_DIRECT"] == "1"
    assert environment["env"]["STS2_DIRECT_HOST"] == "1"
    assert environment["env"]["STS2_HEADLESS_DIRECT_VOCAB"] == contract["vocab_path"]
    assert environment["env"]["STS2_DIRECT_SOCKET"] == inference["readiness"]["path"]
    for worker_command in environment["worker_commands"]:
        assert any("Sts2Headless.dll" in part for part in worker_command)
        assert "taskset" in worker_command
        assert Path(worker_command[-1]).name != "node"

    assert contract["require_commit_ack"] is True
    assert contract["use_bf16"] is True
    assert contract["layout"] == "1i+2t"
    # Cooling v2.1 lives in the runner's config, not in its parser flags; the
    # plan still carries the exact recipe every role must agree on.
    assert plan["recipe"]["cooling"] == "v2.1"
    assert plan["recipe"]["entropy_normalization"] == "ln_k"
    assert plan["recipe"]["head_lr_decoupled"] is True
    assert plan["paths"]["checkpoint_dir"].endswith("/checkpoints")
    gpu = plan["commands"]["gpu"]
    assert any(part.startswith("--gres=gpu:") and part.endswith(":3") for part in gpu)
    env = plan["commands"]["env"]
    assert any(part.startswith("--array=0-") for part in env)
    assert gpu[-1].endswith("/harness/gpu.sh") and env[-1].endswith("/harness/env.sh")

    checks = {item["name"]: item for item in plan["checks"]}
    assert checks["roles"]["ok"] and checks["env.zero-node"]["ok"]
    assert checks["commit-ack"]["ok"] and checks["portability"]["ok"]
    assert all(item["ok"] for item in plan["checks"] if not item.get("warn"))

    # The same plan through launch.build_plan (the one-command entry point).
    via_launch = launch.build_plan(
        "rl6", run_profile.values(run_profile.load_profile(PROFILE)),
        site_dict(tmp_path), cards=3, card_type="A100-40", layout_spec=None,
        env_cores=None, smoke=False, probe_rows=[])
    assert via_launch["schema"] == rl6_launch.RL6_PLAN_SCHEMA
    assert "export FC_RL6=1" in launch.job_env(via_launch).splitlines()
    assert launch.commands(via_launch)["gpu"][-1].endswith("/harness/gpu.sh")


def test_tcp_transport_uses_a_bridge_and_a_local_unix_socket(tmp_path):
    plan = rl6_plan(tmp_path, ["rl6.transport=tcp", "rl6.tcp_bind=relay",
                               "rl6.tcp_port=7000", "rl6.workers_per_node=8"])
    assert plan["tcp"] == {"bind": "relay", "host": "relay", "port": 7000}
    assert plan["env_workers_per_node"] == 8
    assert plan["env_nodes"] == 38 and plan["env_cores"] == 304
    environment = role(plan, rl6_launch.RL6_ROLE_ENV)
    assert environment["env"]["STS2_HEADLESS_DIRECT_SOCKET"] == "$TMPDIR/rl6-dhr1.sock"
    bridge = role(plan, rl6_launch.RL6_ROLE_INFERENCE)["bridge"]
    assert bridge["server"][-4:] == ["--listen-tcp", "relay:7000",
                                     "--connect-unix", str(plan["paths"]["socket"])]
    assert "--listen-unix" in bridge["client"]
    checks = {item["name"]: item for item in plan["checks"]}
    assert checks["transport.tcp"]["ok"] and checks["portability"]["ok"]
    with pytest.raises(rl6_launch.Rl6PlanError, match="tcp_bind"):
        rl6_plan(tmp_path, ["rl6.transport=tcp", "rl6.tcp_port=7000"])


def test_resume_checkpoint_path_reaches_the_learner(tmp_path):
    profile = run_profile.load_profile(PROFILE)
    site = site_dict(tmp_path)
    checkpoint = tmp_path / "resume.pt"
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-rl6",
        runtag="rl6", resume_checkpoint=str(checkpoint))
    learner = role(plan, rl6_launch.RL6_ROLE_LEARNER)["command"]
    assert option(learner, "--checkpoint") == str(checkpoint)
    assert plan["paths"]["checkpoint"] == str(checkpoint)
    environment = launch.job_env(plan).splitlines()
    assert f"export FC_RL6_CHECKPOINT={checkpoint}" in environment


def test_plan_validator_refuses_contract_drift_and_a_host_leak(tmp_path):
    plan = json.loads(json.dumps(rl6_plan(tmp_path)))
    # A learner that lost the shared vocabulary is refused before anything starts.
    drifted = json.loads(json.dumps(plan))
    learner = role(drifted, rl6_launch.RL6_ROLE_LEARNER)
    index = learner["command"].index("--vocab-path") + 1
    learner["command"][index] = "/elsewhere/vocab.json"
    learner["contract"]["vocab_path"] = "/elsewhere/vocab.json"
    checks = {item["name"]: item for item in rl6_launch.checks(drifted, dry_run=True)}
    assert not checks["rl6-learner.contract"]["ok"]
    assert not checks["learner.vocab"]["ok"]

    leaked = json.loads(json.dumps(plan))
    role(leaked, rl6_launch.RL6_ROLE_ENV)["contract"]["vocab_path"] = (
        "deploy@example.invalid:/private/vocab.json")
    checks = {item["name"]: item for item in rl6_launch.checks(leaked, dry_run=True)}
    assert not checks["portability"]["ok"]


def test_dry_run_cli_is_structured_portable_and_needs_no_cluster(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "python"), str(FASTCHAIN), env.get("PYTHONPATH", "")])
    base = [sys.executable, str(FASTCHAIN / "launch.py"),
            "--profile", str(PROFILE), "--dry-run"]
    completed = subprocess.run(base + ["--site", str(SITE)], capture_output=True,
                               text=True, env=env, cwd=tmp_path, timeout=120)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["schema"] == rl6_launch.RL6_PLAN_SCHEMA
    assert summary["dry_run"] is True and summary["ok"] is True
    assert summary["layout"] == "1i+2t" and summary["cards"] == 3
    assert [item["role"] for item in summary["roles"]] == list(rl6_launch.RL6_ROLES)
    assert summary["commands"]["gpu"][-1].endswith("/harness/gpu.sh")

    # The no-argument form defaults to the example site and the profile's stem.
    default = subprocess.run(base, capture_output=True, text=True, env=env,
                             cwd=tmp_path, timeout=120)
    assert default.returncode == 0, default.stderr
    assert json.loads(default.stdout)["runtag"] == PROFILE.stem

    text = completed.stdout + default.stdout
    assert not re.search(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", text)
    assert not re.search(r"/Users/|/home/[^/\s]+/|[A-Za-z]:\\\\", text)
    assert not re.search(r"(?i)(password|secret|api[_-]?key|token)\s*[=:]", text)
    assert "GPU-NODE" not in text and "CLUSTER-QUEUE" not in text
    assert "gpu.sh" in text and "env.sh" in text

    gate0 = subprocess.run(base + ["--site", str(SITE), "--shadow-parity"],
                           capture_output=True, text=True, env=env, cwd=tmp_path,
                           timeout=120)
    assert gate0.returncode == 0, gate0.stderr
    assert json.loads(gate0.stdout)["contract"]["shadow_parity"] is True
    full_speed = subprocess.run(base + ["--site", str(SITE), "--no-shadow-parity"],
                                capture_output=True, text=True, env=env,
                                cwd=tmp_path, timeout=120)
    assert full_speed.returncode == 0, full_speed.stderr
    assert json.loads(full_speed.stdout)["contract"]["shadow_parity"] is False


@pytest.mark.parametrize("profile_path", [RL5_FAST, RL5_TWO])
def test_rl5_profiles_never_enter_an_rl6_branch(profile_path, tmp_path):
    profile = run_profile.load_profile(profile_path)
    assert "rl6" not in profile
    site = site_dict(tmp_path)
    plan = launch.build_plan("t1", run_profile.values(profile), site, cards=3,
                             card_type="A100-40", layout_spec=None, env_cores=None,
                             smoke=False, probe_rows=[], probe_only=True)
    assert plan["schema"] == "spireagent/friday-fastchain-plan-1"
    assert "rl6" not in plan
    assert "rl6" not in launch.commands(plan)
    environment = launch.job_env(plan)
    assert not any(line.startswith("export FC_RL6") for line in environment.splitlines())
    assert not any("rl6" in name for name in launch.HARNESS)

    frozen = launch.freeze(plan, profile, launch.commands(plan))
    harness = sorted(item.name for item in (frozen / "harness").iterdir())
    assert not any(name.startswith("rl6") for name in harness)
    assert "gpu.sh" in harness and "env.sh" in harness and "roles.py" in harness


def test_rl6_freeze_ships_only_the_extra_rl6_files(tmp_path):
    site = site_dict(tmp_path)
    profile = run_profile.load_profile(PROFILE)
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-rl6", runtag="rl6")
    frozen = launch.freeze(plan, profile, launch.commands(plan))
    harness = {item.name for item in (frozen / "harness").iterdir()}
    assert set(launch.RL6_HARNESS) <= harness
    assert "rl6_launch.py" not in launch.HARNESS
    assert (frozen / "job-env.sh").read_text().count("FC_RL6=1") == 1
    assert (frozen / "plan.json").exists()


def test_health_reports_policy_shards_and_worker_exit_codes(tmp_path):
    run = tmp_path / "run"
    (run / "published").mkdir(parents=True)
    (run / "shards").mkdir()
    (run / "rl6-inference-ready").write_text("2026-01-01T00:00:00\n")
    (run / "published" / "latest.json").write_text(
        json.dumps({"schema": "x", "policy_version": 7, "created_unix": 1.0}))
    (run / "shards" / "page-a.p1v3page").write_bytes(b"page")
    (run / "env-n0").mkdir()
    (run / "env-n0" / "p0.rc").write_text("0\n")
    config = {"socket_path": str(run / "dhr1.sock"),
              "publish_dir": str(run / "published"),
              "shard_dir": str(run / "shards")}
    facts = rl6_launch.health(run, config)
    assert facts["schema"] == rl6_launch.RL6_HEALTH_SCHEMA
    assert facts["ok"] is True and facts["fatal"] == []
    assert facts["policy"]["version"] == 7
    assert facts["shards"] == {"pages": 1, "bytes": 4}
    assert facts["workers"] == {"reported": 1, "failed": {}}

    (run / "env-n0" / "p0.rc").write_text("3\n")
    facts = rl6_launch.health(run, config)
    assert facts["ok"] is False
    assert "worker" in "; ".join(facts["fatal"]).lower()


def test_evidence_never_turns_a_profile_target_into_a_measurement(tmp_path):
    run = tmp_path / "run"
    (run / "published").mkdir(parents=True)
    (run / "shards").mkdir()
    config = {"socket_path": str(run / "dhr1.sock"),
              "publish_dir": str(run / "published"),
              "shard_dir": str(run / "shards")}
    evidence = rl6_launch.measured_system_evidence(run, config, wall_seconds=10.0)
    assert evidence["schema"] == rl6_launch.RL6_EVIDENCE_SCHEMA
    assert evidence["kind"] != "measured_concurrent_1i2t"
    assert evidence["env_core_ms"] is None
    assert evidence["committed_rows_per_second"] is None
    evidence_path = tmp_path / "evidence.json"
    command = rl6_launch.benchmark_command(
        PROFILE, tmp_path / "bench", evidence_path, device="cuda", rows=8)
    assert command[1].endswith("rl6_benchmark.py")
    assert "--mode" in command and "--system-evidence" in command
    assert str(evidence_path) in command and "--device" in command


def test_supervise_reads_the_post_window_benchmark_into_final(tmp_path):
    run = tmp_path / "run"
    (run / "rl6-benchmark").mkdir(parents=True)
    (run / "rl6-benchmark" / "rl6-benchmark.json").write_text(json.dumps({
        "schema": "stpd/rl6-benchmark-1", "passed": False,
        "verdict": "PROJECTED_ONLY_NOT_ADMITTED",
        "targets": {"target_roofline_pct": 80.0}}))
    chain = types.SimpleNamespace(
        rl6={"benchmark_after_window": True, "benchmark_device": "cuda"},
        dir=tmp_path / "chain", args=types.SimpleNamespace(profile=PROFILE),
        state={}, note=lambda *args, **kwargs: None)
    chain.dir.mkdir()
    supervise.Chain.rl6_finish(chain, {"run": str(run)})
    record = chain.state["rl6_benchmark"]
    assert record["verdict"] == "PROJECTED_ONLY_NOT_ADMITTED"
    assert record["passed"] is False
    assert record["projected_fallback"] is False
    assert record["report"].endswith("rl6-benchmark.json")


def test_supervise_resumes_from_the_newest_published_checkpoint(tmp_path):
    generations = []
    for index, (version, created) in enumerate(((3, 10.0), (9, 30.0))):
        run = tmp_path / f"run-g{index}"
        (run / "published" / f"versions/rl6-{version:08d}").mkdir(parents=True)
        (run / "published" / "latest.json").write_text(json.dumps({
            "policy_version": version, "created_unix": created,
            "checkpoint": f"versions/rl6-{version:08d}/checkpoint.safetensors"}))
        generations.append({"run": str(run)})
    chain = types.SimpleNamespace(rl6={"layout": "1i+2t"}, state={
        "generations": generations, "start_checkpoint": None})
    newest = supervise.Chain.newest_rl6_checkpoint(chain)
    assert newest is not None
    assert newest.endswith("rl6-00000009/checkpoint.safetensors")
    chain.newest_rl6_checkpoint = types.MethodType(
        supervise.Chain.newest_rl6_checkpoint, chain)
    assert supervise.Chain.newest_checkpoint(chain) == newest


def test_plan_flags_match_the_real_parsers():
    """The plan maps the canonical contract to flags the installed parsers accept."""
    from stpd.p1.inference_service import rl6_dhr1_parser
    from stpd.p1.rl6_inference import Rl6InferenceRuntime
    from stpd.rl.rl6_runner import build_parser

    inference = {option for action in rl6_dhr1_parser()._actions
                 for option in action.option_strings}
    for key, flag in rl6_launch.INFERENCE_FLAGS.items():
        assert flag in inference, key
    assert "--require-commit-ack" not in inference
    assert "--use-bf16" not in inference
    parameter = inspect.signature(Rl6InferenceRuntime.__init__).parameters[
        "require_commit_ack"]
    assert parameter.default is True
    assert inspect.signature(Rl6InferenceRuntime.__init__).parameters[
        "use_bf16"].default is True

    learner = {option for action in build_parser()._actions
               for option in action.option_strings}
    for key, flag in rl6_launch.LEARNER_FLAGS.items():
        assert flag in learner, key
    assert "--teacher-json" in learner and "--teacher-dir" not in learner
    assert "--cooling" not in learner  # Cooling v2.1 lives in Rl6TrainConfig
