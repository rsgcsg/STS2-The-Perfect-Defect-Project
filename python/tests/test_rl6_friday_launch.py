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
import shlex
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from stpd.rl.rl6_hardware import DEVICES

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
    assert rl6["resource_sampling"] is True
    assert rl6["gpu_sample_seconds"] == 2.0
    assert rl6["cpu_witness_seconds"] == 2.0
    assert rl6["learner_alloc_conf"] == ""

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
    assert option(inference["command"], "--ready-file").endswith(
        "rl6-inference-listening")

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
    # Continuous in-process episodes: the worker does not exit after one game.
    assert environment["env"]["STS2_HEADLESS_DIRECT_MAX_EPISODES"] == "0"
    assert environment["env"]["STS2_DIRECT_MAX_EPISODES"] == "0"
    assert environment["env"]["STS2_HEADLESS_DIRECT_MAX_STEPS_PER_EPISODE"] == "4096"
    assert environment["env"]["STS2_DIRECT_MAX_STEPS_PER_EPISODE"] == "4096"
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
    # Slurm must deliver TERM 120 s before SIGKILL so gpu.sh can wait for the
    # learner's final full checkpoint at a wall-time/preemption boundary.
    assert "--signal=B:TERM@120" in gpu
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


def test_tcp_transport_is_native_through_the_worker_endpoint(tmp_path):
    plan = rl6_plan(tmp_path, ["rl6.transport=tcp", "rl6.tcp_bind=relay",
                               "rl6.tcp_port=7000", "rl6.workers_per_node=8"])
    assert plan["tcp"] == {"bind": "relay", "host": "relay", "port": 7000,
                           "endpoint": "tcp://relay:7000",
                           "dial": "tcp://relay:7000"}
    assert plan["env_workers_per_node"] == 8
    assert plan["env_nodes"] == 38 and plan["env_cores"] == 304
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    assert inference["readiness"]["kind"] == "tcp"
    assert inference["readiness"]["endpoint"] == "tcp://relay:7000"
    assert "--socket" in inference["command"]
    assert option(inference["command"], "--socket") == "tcp://relay:7000"
    assert "bridge" not in inference
    environment = role(plan, rl6_launch.RL6_ROLE_ENV)
    assert environment["env"]["STS2_HEADLESS_DIRECT_SOCKET"] == "tcp://relay:7000"
    assert environment["env"]["STS2_HEADLESS_DIRECT_NO_CONTROL"] == "1"
    assert environment["env"]["STS2_DIRECT_SOCKET"] == "tcp://relay:7000"
    checks = {item["name"]: item for item in plan["checks"]}
    assert checks["transport.tcp"]["ok"] and checks["portability"]["ok"]
    assert checks["inference.tcp-endpoint"]["ok"]
    assert not any("bridge" in json.dumps(item) for item in plan["roles"])
    # A site-provided literal address is a job input, not a hardcoded host: the
    # portability check allows exactly the configured endpoint and no other IP.
    literal = rl6_plan(tmp_path, ["rl6.transport=tcp", "rl6.tcp_bind=10.20.30.40",
                                  "rl6.tcp_host=10.20.30.41", "rl6.tcp_port=7000"])
    literal_checks = {item["name"]: item for item in literal["checks"]}
    assert literal["tcp"]["dial"] == "tcp://10.20.30.41:7000"
    assert literal_checks["portability"]["ok"]
    with pytest.raises(rl6_launch.Rl6PlanError, match="tcp_bind"):
        rl6_plan(tmp_path, ["rl6.transport=tcp", "rl6.tcp_port=7000"])


def test_plan_cpu_budget_uses_effective_rl6_service_cores(tmp_path):
    """The plan and gpu.sh must agree on service/learner cores.

    Before this change the generic `knobs.service_cores` stayed 16 while
    `rl6.service_cores=32`; gpu.sh honoured the latter, so a 48-core request left
    only 16 learner cores (8/rank) although the profile said 16/rank.
    """
    plan = rl6_plan(tmp_path, ["rl6.service_cores=32"])
    assert plan["gpu_cores"] == 64
    assert plan["cpu"] == {
        "service_cores": 32, "rank_cores": 16, "ranks": 2, "learner_cores": 32,
        "gpu_cores": 64, "learner_visible": [1, 2], "learner_device": "cuda",
        "mps_scope": "service_card_only"}
    assert "--cpus-per-task=64" in plan["commands"]["gpu"]
    checks = {item["name"]: item for item in plan["checks"]}
    assert checks["gpu.cpu-budget"]["ok"]
    assert checks["gpu.cpu-fit"]["ok"]
    assert checks["learner.rank-cores"]["ok"]
    env = rl6_launch.job_env(plan)
    assert "export FC_RL6_SERVICE_CORES=32" in env.splitlines()
    assert "export FC_RL6_RANK_CORES=16" in env.splitlines()
    assert "export FC_RL6_LEARNER_CORES=32" in env.splitlines()
    assert "export FC_LEARNER_CORES=32" in env.splitlines()
    assert "export FC_LEARNER_DEVICE=cuda" in env.splitlines()
    assert "export FC_LEARNER_VISIBLE=1,2" in env.splitlines()


def test_plan_refuses_a_gpu_cpu_request_above_one_node(tmp_path):
    plan = rl6_plan(tmp_path, ["rl6.service_cores=48"])
    assert plan["gpu_cores"] == 80
    assert "--cpus-per-task=80" in plan["commands"]["gpu"]
    checks = {item["name"]: item for item in plan["checks"]}
    assert not checks["gpu.cpu-fit"]["ok"]
    assert "80 > 64" in checks["gpu.cpu-fit"]["detail"]


def test_plan_records_the_learner_visible_cards_and_allocator_contract(tmp_path):
    plan = rl6_plan(tmp_path, ["rl6.service_cores=32",
                               "rl6.learner_alloc_conf=expandable_segments:True"])
    assert plan["placement"]["learner_visible"] == [1, 2]
    assert plan["placement"]["learner_device"] == "cuda"
    checks = {item["name"]: item for item in plan["checks"]}
    assert checks["inference.mps-scope"]["ok"]
    assert checks["learner.allocator"]["ok"]
    assert "expandable_segments:True" in checks["learner.allocator"]["detail"]
    env = rl6_launch.job_env(plan).splitlines()
    assert "export FC_RL6_LEARNER_ALLOC_CONF=expandable_segments:True" in env
    assert not any(line.startswith("export NCCL_IB_DISABLE=") for line in env)


def test_plan_writes_an_explicit_nccl_override_only_when_set(tmp_path):
    plan = rl6_plan(tmp_path, ["rl6.nccl_ib_disable=true"])
    env = rl6_launch.job_env(plan).splitlines()
    assert "export NCCL_IB_DISABLE=1" in env


def test_graph_trial_flags_reach_the_serving_role(tmp_path):
    trial = ("rl6.vectorized_copies=true", "rl6.reuse_graph_shapes=true",
             "rl6.compact_graph_extra_keys=[[48,16,64]]",
             "rl6.decoded_queue_capacity=3")
    with pytest.raises(rl6_launch.Rl6PlanError, match="require compact_graphs"):
        rl6_plan(tmp_path, trial)
    plan = rl6_plan(tmp_path, (*trial, "rl6.compact_graphs=true"))
    command = role(plan, rl6_launch.RL6_ROLE_INFERENCE)["command"]
    assert "--vectorized-copies" in command
    assert "--reuse-graph-shapes" in command
    assert json.loads(option(command, "--compact-graph-extra-keys")) == [[48, 16, 64]]
    assert option(command, "--decoded-queue-capacity") == "3"


def test_mixed_profile_is_the_measured_four_plus_two_plus_two(tmp_path):
    profile = run_profile.load_profile(FASTCHAIN / "rl6-mixed.toml")
    assert profile["rl6"]["value"]["inference_workers"] == 8
    assert profile["rl6"]["value"]["inference_per_learner_card"] == 2
    site = site_dict(tmp_path)
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-mixed", runtag="mixed",
        card_type="A100-40", env_cores=256)
    assert plan["env_workers"] == 3072 and plan["gpu_cores"] == 64
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    assert inference["worker_cards"] == [0, 0, 0, 0, 1, 1, 2, 2]
    checks = {item["name"]: item for item in plan["checks"]}
    assert checks["inference.worker-cards"]["ok"]
    assert checks["inference.mps-scope"]["ok"]
    assert checks["gpu.cpu-fit"]["ok"]
    assert "export NCCL_IB_DISABLE=1" in rl6_launch.job_env(plan).splitlines()


def test_cpu_witness_classifies_launcher_rank_and_inference_mps():
    base = {"CUDA_VISIBLE_DEVICES": "1,2", "LOCAL_RANK": "1"}
    rank = rl6_launch.classify_rl6_process(
        ["/venv/bin/python", "-m", "stpd.rl.rl6_runner", "--mode", "ppo"], base)
    assert rank == {"kind": "learner-rank", "role": "learner-rank-1",
                    "local_rank": "1", "gpu": "1,2", "mps": False}
    launcher = rl6_launch.classify_rl6_process(
        ["/venv/bin/python", "-m", "torch.distributed.run", "--nproc_per_node=2",
         "-m", "stpd.rl.rl6_runner"], base)
    assert launcher["kind"] == "learner-launcher"
    inference = rl6_launch.classify_rl6_process(
        ["/venv/bin/python", "-m", "stpd.p1.inference_service", "rl6-dhr1",
         "--page-prefix", "inf3"],
        {"CUDA_VISIBLE_DEVICES": "0", "CUDA_MPS_PIPE_DIRECTORY": "/tmp/pipe"})
    assert inference == {"kind": "inference", "role": "inference-inf3",
                         "gpu": "0", "mps": True}
    assert rl6_launch.classify_rl6_process(
        ["/venv/bin/python", "roles.py", "rl6-direct-env", "run", "0", "0"], {}) is None


def test_cpu_witness_samples_the_fake_proc_tree(tmp_path):
    proc = tmp_path / "proc"
    directory = proc / str(os.getpid())
    directory.mkdir(parents=True)
    (directory / "cmdline").write_bytes(
        b"python\0-m\0stpd.rl.rl6_runner\0--mode\0ppo\0")
    (directory / "environ").write_bytes(
        b"LOCAL_RANK=0\0CUDA_VISIBLE_DEVICES=1,2\0")
    (directory / "cgroup").write_text("0::/job_123/step\n")
    (directory / "status").write_text(
        "VmRSS:\t  1024 kB\nCpus_allowed_list:\t0-3\n")
    (directory / "stat").write_text(_stat_line(os.getpid(), 100, 20))
    task = directory / "task" / "100"
    task.mkdir(parents=True)
    (task / "stat").write_text(_stat_line(100, 50, 10))
    schedstat = task / "schedstat"
    schedstat.write_text("600000000 5000000 100\n")
    schedstats = proc / "sys/kernel/sched_schedstats"
    schedstats.parent.mkdir(parents=True)
    schedstats.write_text("1\n")
    times = iter([10.0, 10.1])
    output = tmp_path / "witness.json"
    summary = rl6_launch.sample_rl6_cpu_witness(
        output, seconds=0.1, job=123, proc_root=proc, uid=os.getuid(),
        clock=lambda: next(times),
        sleep=lambda _: schedstat.write_text("600000000 25000000 101\n"))
    assert summary["schema"] == rl6_launch.RL6_CPU_WITNESS_SCHEMA
    assert summary["complete"] is True
    assert [item["role"] for item in summary["targets"]] == ["learner-rank-0"]
    assert summary["targets"][0]["gpu"] == "1,2"
    assert summary["targets"][0]["allowed_count"] > 0
    assert summary["kernel_schedstats"] is True
    assert summary["targets"][0]["runnable_wait_threads"] == 1
    assert summary["targets"][0]["runnable_wait_core_equivalents"] == 0.2
    assert json.loads(output.read_text())["targets"] == summary["targets"]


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
    assert "export FC_RL6_MAX_STEPS_PER_EPISODE=4096" in environment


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
    # RL5 keeps its exact sbatch arguments: the RL6 TERM grace is opt-in.
    assert not any(part.startswith("--signal=B:TERM")
                   for part in launch.commands(plan)["gpu"])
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
        checkpoint = (run / "published" / f"versions/rl6-{version:08d}"
                      / "checkpoint.safetensors")
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        (run / "published" / "latest.json").write_text(json.dumps({
            "policy_version": version, "created_unix": created, "full": True,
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
    # R18+ serving flags are emitted as raw spellings, so pin them here too.
    for flag in ("--compile-mode", "--share-graph-pool",
                 "--no-share-graph-pool", "--narrow-split-staging",
                 "--graph-preset"):
        assert flag in inference, flag
    assert "--require-commit-ack" not in inference
    assert "--use-bf16" not in inference
    parameter = inspect.signature(Rl6InferenceRuntime.__init__).parameters[
        "require_commit_ack"]
    assert parameter.default is True
    assert inspect.signature(Rl6InferenceRuntime.__init__).parameters[
        "use_bf16"].default is True

    learner = {option for action in build_parser()._actions
               for option in action.option_strings}
    # Two R18+ learner flags are forward-declared while the training CLI that
    # accepts them lands on its own branch.  They must be either accepted by the
    # installed parser or explicitly listed with a reason; the declaration list
    # stays closed so an incompatible flag cannot be added silently.
    assert set(rl6_launch.LEARNER_FLAGS_PENDING_PARSER) == {
        "--compile-mode", "--learner-cpu-producer"}
    assert all(reason.strip() for reason in
               rl6_launch.LEARNER_FLAGS_PENDING_PARSER.values())
    for key, flag in rl6_launch.LEARNER_FLAGS.items():
        if flag in rl6_launch.LEARNER_FLAGS_PENDING_PARSER:
            # Forward-declared: the plan's learner.parser-flags check fails
            # closed on submit until the training CLI accepts it.
            continue
        assert flag in learner, key
    assert "--teacher-json" in learner and "--teacher-dir" not in learner
    assert "--cooling" not in learner  # Cooling v2.1 lives in Rl6TrainConfig


# ---------------------------------------------------------------------------
# Real /proc and /sys counters, measured evidence and the Stage-1 probe


def _stat_line(pid: int, utime: int, stime: int,
               comm: str = "dotnet worker") -> str:
    # Fields after the parenthesised comm: state ppid ... utime(14) stime(15).
    return (f"{pid} ({comm}) S 1 1 1 0 -1 0 0 0 0 0 {utime} {stime} "
            "0 0 20 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n")


def _fake_stat(proc: Path, pid: int, utime: int, stime: int,
               comm: str = "dotnet worker") -> None:
    directory = proc / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "stat").write_text(_stat_line(pid, utime, stime, comm))


def _fake_net(sys_root: Path, interface: str, rx: int, tx: int) -> None:
    statistics = sys_root / interface / "statistics"
    statistics.mkdir(parents=True, exist_ok=True)
    (statistics / "rx_bytes").write_text(f"{rx}\n")
    (statistics / "tx_bytes").write_text(f"{tx}\n")


def test_launch_parses_proc_worker_cpu_and_sys_nic_counters(tmp_path):
    proc, sys_root = tmp_path / "proc", tmp_path / "sys"
    _fake_stat(proc, 101, 100, 20)
    _fake_stat(proc, 202, 50, 5, comm="dotnet (worker)")
    assert rl6_launch.parse_proc_stat_cpu(_stat_line(7, 100, 20)) == 120
    assert rl6_launch.read_proc_cpu_ticks(101, proc_root=proc) == 120
    assert rl6_launch.read_proc_cpu_ticks(202, proc_root=proc) == 55
    assert rl6_launch.read_proc_cpu_ticks(999, proc_root=proc) is None
    before = rl6_launch.proc_cpu_snapshot([101, 202], proc_root=proc)
    _fake_stat(proc, 101, 140, 25)
    _fake_stat(proc, 202, 60, 5)
    after = rl6_launch.proc_cpu_snapshot([101, 202], proc_root=proc)
    assert after[101] - before[101] == 45
    assert after[202] - before[202] == 10

    _fake_net(sys_root, "lo", 999, 999)
    _fake_net(sys_root, "eth0", 1_000, 500)
    _fake_net(sys_root, "ib0", 10, 10)
    (proc / "net").mkdir()
    (proc / "net" / "route").write_text(
        "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\n"
        "eth0\t00000000\t0100000A\t0003\t0\t0\t0\t00000000\n")
    assert rl6_launch.detect_network_interface(
        sys_root=sys_root, proc_root=proc) == "eth0"
    assert rl6_launch.choose_network_interface(
        "ib0", sys_root=sys_root, proc_root=proc) == "ib0"
    assert rl6_launch.read_net_counters("eth0", sys_root=sys_root) == {
        "interface": "eth0", "rx_bytes": 1_000, "tx_bytes": 500}

    summary = rl6_launch.summarize_nic_window([
        {"t": 100.0, "rx_bytes": 1_000, "tx_bytes": 500},
        {"t": 200.0, "rx_bytes": 1_000 + 1_000_000_000,
         "tx_bytes": 500 + 200_000_000},
    ], 100.0, 200.0, interface="eth0")
    assert summary["rx_bytes_per_s"] == pytest.approx(10_000_000.0)
    assert summary["tx_bytes_per_s"] == pytest.approx(2_000_000.0)
    assert summary["peak_dir_bytes_per_s"] == pytest.approx(10_000_000.0)


def test_measured_evidence_wires_proc_and_sys_files_into_the_benchmark(tmp_path):
    run = tmp_path / "run"
    (run / "env-n0").mkdir(parents=True)
    (run / "rl6-window-start").write_text("100.0\n")
    (run / "rl6-window-end").write_text("200.0\n")
    (run / "env-n0" / "rl6-env-resources.json").write_text(json.dumps({
        "schema": rl6_launch.RL6_ENV_RESOURCE_SCHEMA, "kind": "env_cpu", "node": 0,
        "pids": [101, 202], "source": "proc_stat_worker_cpu",
        "started_unix": 101.0, "ended_unix": 199.0,
        "samples": [{"t": 101.0, "cpu_ms": 0.0, "live_pids": 2},
                    {"t": 151.0, "cpu_ms": 5_000.0, "live_pids": 2},
                    {"t": 199.0, "cpu_ms": 10_000.0, "live_pids": 2}],
        "cpu_ms": 10_000.0, "workers": {}}))
    (run / "rl6-nic-samples.jsonl").write_text("\n".join([
        json.dumps({"schema": rl6_launch.RL6_NIC_SAMPLE_SCHEMA, "kind": "header",
                    "interface": "eth0", "detection": "auto"}),
        json.dumps({"t": 100.0, "rx_bytes": 1_000, "tx_bytes": 500}),
        json.dumps({"t": 200.0, "rx_bytes": 1_000 + 1_000_000_000,
                    "tx_bytes": 500 + 200_000_000}),
    ]) + "\n")
    (run / "rl6-inference-report.json").write_text(json.dumps({
        "runtime": {"commits_acked": 100, "trained_commits_acked": 95,
                    "greedy_commits_acked": 5, "rows_forwarded": 120,
                    "wire_bytes": 10**12}}))
    (run / "learner-summary.json").write_text(json.dumps({
        "schema": "stpd/rl6-run-1", "mode": "ppo", "rows": 80,
        "elapsed_seconds": 100.0, "steps": 4, "optimizer_step": 4, "ppo_epochs": 4}))
    config = {"env_cores": 304, "workers_per_node": 8}
    evidence = rl6_launch.measured_system_evidence(run, config)
    assert evidence["kind"] == "measured_concurrent_1i2t"
    unplanned = rl6_launch.measured_system_evidence(run, dict(config, r20_native=True))
    assert unplanned["env_coverage_complete"] is False
    plan_file = run / "plan.json"
    original = plan_file.read_text() if plan_file.exists() else None
    plan_file.write_text(json.dumps({"env_nodes": 3, "wall_seconds": 100}))
    missing = rl6_launch.measured_system_evidence(run, config)
    assert missing["kind"] != "measured_concurrent_1i2t"
    assert missing["env_coverage_complete"] is False
    assert missing["env_resource_reads"][-1]["missing"] == [1, 2]
    # A temporarily unreadable summary must not be merged across attempts.
    from unittest.mock import patch
    plan_file.write_text(json.dumps({"env_nodes": 1, "wall_seconds": 100}))
    path = run / "env-n0" / "rl6-env-resources.json"
    body = path.read_text()
    path.write_text("{")
    with patch.object(rl6_launch.time, "sleep", side_effect=lambda _: path.write_text(body)):
        recovered = rl6_launch.measured_system_evidence(run, dict(config, r20_native=True))
    first, last = recovered["env_resource_reads"]
    assert first["errors"] == {"env-n0": "JSONDecodeError"}
    assert last == {"missing": [], "observed": [0], "errors": {}}
    assert recovered["env_coverage_complete"]
    plan_file.write_text(json.dumps({"env_nodes": 3, "wall_seconds": 100}))
    with patch.object(rl6_launch.time, "sleep"):
        absent = rl6_launch.measured_system_evidence(run, dict(config, r20_native=True))
    assert len(absent["env_resource_reads"]) == 3
    assert not absent["env_coverage_complete"]
    if original is None:
        plan_file.unlink()
    else:
        plan_file.write_text(original)
    assert evidence["ppo_epochs"] == 4
    assert evidence["committed_rows_per_second"] == pytest.approx(0.95)
    assert evidence["env_core_ms"] == pytest.approx(100.0)
    assert evidence["env_cpu_source"] == "proc_stat_worker_cpu"
    assert evidence["env_workers"] == 2
    assert evidence["nic_interface"] == "eth0"
    assert evidence["nic_counter_source"] == "sysfs_delta"
    assert evidence["nic_rx_bytes_per_s"] == pytest.approx(10_000_000.0)
    assert evidence["nic_tx_bytes_per_s"] == pytest.approx(2_000_000.0)
    assert evidence["nic_peak_dir_bytes_per_s"] == pytest.approx(10_000_000.0)
    # The application's wire_bytes/wall estimate never becomes the NIC rate.
    assert evidence["ethernet_bytes_per_second"] == pytest.approx(10_000_000.0)
    assert evidence["training_rows_per_second"] == pytest.approx(0.8)
    # The system numerator is successful optimizer-step TD rows in the exact
    # window; CommitAck is a separate denominator and the conversion is explicit.
    assert evidence["window_seconds"] == pytest.approx(100.0)
    assert evidence["successful_optimizer_td_rows"] == 80
    assert evidence["successful_optimizer_td_rows_per_second"] == pytest.approx(0.8)
    # Only the training arm enters the delivered count/conversion ratio; the
    # 5% greedy observation arm stays separately visible.
    assert evidence["commit_ack_delivered"] == 95
    assert evidence["trained_commits_acked"] == 95
    assert evidence["greedy_commits_acked"] == 5
    assert evidence["commit_ack_per_s"] == pytest.approx(0.95)
    assert evidence["commit_ack_rows_per_hour"] == pytest.approx(3420.0)
    assert evidence["td_conversion_ratio"] == pytest.approx(80 / 95)
    assert evidence["counts"]["commits_acked"] == 100
    assert evidence["sources"]["successful_optimizer_td_rows"] == (
        "rl6_runner summary rows in gpu.sh window")
    assert evidence["sources"]["nic"] == "sysfs_net_statistics"

    command = rl6_launch.benchmark_command(
        PROFILE, run / "bench", run / "evidence.json", device="cuda", rows=8)
    assert "--system-evidence" in command and "--device" in command
    ddp = rl6_launch.benchmark_command(
        PROFILE, run / "bench", run / "evidence.json", device="cuda", rows=8,
        ddp=True)
    assert ddp[:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert "--nproc_per_node=2" in ddp and "--standalone" in ddp
    assert ddp[ddp.index("--system-evidence") + 1] == str(run / "evidence.json")
    assert ddp[ddp.index("--device") + 1] == "cuda"
    with_ncu = rl6_launch.benchmark_command(
        PROFILE, run / "bench", run / "evidence.json", device="cuda",
        ncu_dram_json=run / "ncu.json")
    assert with_ncu[with_ncu.index("--ncu-dram-json") + 1] == str(run / "ncu.json")

    # Without the window (or without the real counter files) the same run is
    # partial: no measurement is fabricated from the profile.
    (run / "rl6-window-end").unlink()
    partial = rl6_launch.measured_system_evidence(run, config)
    assert partial["kind"] != "measured_concurrent_1i2t"
    assert partial["env_core_ms"] is None
    assert partial["nic_peak_dir_bytes_per_s"] is None
    assert partial["successful_optimizer_td_rows_per_second"] is None


def test_learner_td_rows_exclude_distillation_and_kl_skipped_rows(tmp_path):
    # `total_rows` advances only on a stepped optimizer update, so the runner's
    # produced `rows` already excludes a KL-gated skip; the distillation warm
    # start is auxiliary and must not enter the TD numerator.
    assert rl6_launch.learner_successful_td_rows({"mode": "ppo", "rows": 70}) == 70
    assert rl6_launch.learner_successful_td_rows({
        "mode": "distill_then_ppo", "rows": 5_000_120,
        "distillation": {"rows": 5_000_000}, "ppo": {"rows": 120}}) == 120
    assert rl6_launch.learner_successful_td_rows(
        {"mode": "initialize_only", "rows": 0}) == 0
    assert rl6_launch.learner_successful_td_rows(None) is None
    assert rl6_launch.learner_successful_td_rows({"steps": 3}) is None


def test_worker_supervisor_pid_directory_follows_restarts(tmp_path):
    slots = tmp_path / "rl6-worker-pids.d"
    slots.mkdir()
    (slots / "p0.json").write_text(json.dumps({"slot": 0, "pid": 101}))
    (slots / "p1.json").write_text(json.dumps({"slot": 1, "pid": 202}))
    assert rl6_launch.read_worker_pids(slots) == [101, 202]
    (slots / "p1.json").write_text(json.dumps({"slot": 1, "pid": 303}))
    assert rl6_launch.read_worker_pids(slots) == [101, 303]
    (slots / "p1.json").write_text(json.dumps({"slot": 1, "pid": 0,
                                               "active": False}))
    assert rl6_launch.read_worker_pids(slots) == [101]
    (slots / "broken.json").write_text("{not json")
    assert rl6_launch.read_worker_pids(slots) == [101]


def test_dynamic_pid_sampler_covers_a_restarted_worker(tmp_path):
    proc = tmp_path / "proc"
    _fake_stat(proc, 101, 20, 0)
    state = {"pid": 101, "clock": 100.0}

    def provider():
        return [state["pid"]]

    def clock() -> float:
        state["clock"] += 1.0
        return state["clock"]

    def advance(_snapshot) -> None:
        if state["clock"] < 101.5:
            _fake_stat(proc, 101, 20, 0)
        else:
            # The slot restarted: a new pid with its own cumulative clock.
            state["pid"] = 202
            _fake_stat(proc, 202, 5, 0)

    summary = rl6_launch.sample_proc_group_cpu(
        [], pid_provider=provider, expected_pids=1, interval_s=0.0,
        duration_s=3.0, proc_root=proc, tick_hz=100, clock=clock,
        sleep=lambda _seconds: None, on_sample=advance)
    assert summary["pids"] == [101, 202]
    assert summary["cpu_ms"] == pytest.approx(250.0)
    assert summary["coverage"]["expected_pids"] == 1
    assert summary["coverage"]["ratio"] == pytest.approx(1.0)
    assert summary["coverage"]["complete"] is True


def test_env_sh_supervises_workers_and_keeps_the_pid_list_live():
    script = (FASTCHAIN / "env.sh").read_text()
    assert "rl6-worker-supervisor" in script
    assert "rl6-worker-pids.d" in script
    assert "STS2_HEADLESS_DIRECT_MAX_EPISODES=0" in script
    assert "rl6-tcp-bridge" not in script
    gpu = (FASTCHAIN / "gpu.sh").read_text()
    assert "rl6-tcp-bridge" not in gpu
    assert "FC_RL6_LISTENING_FILE" in gpu


def _load_stage1():
    saved_path = list(sys.path)
    saved = sys.modules.pop("rl6_stage1_probe", None)
    sys.path.insert(0, str(FASTCHAIN))
    try:
        return importlib.import_module("rl6_stage1_probe")
    finally:
        sys.modules.pop("rl6_stage1_probe", None)
        if saved is not None:
            sys.modules["rl6_stage1_probe"] = saved
        sys.path[:] = saved_path


def test_stage1_probe_cli_parses_all_reusable_options(tmp_path):
    probe = _load_stage1()
    parser = probe.build_parser()
    defaults = parser.parse_args(["--dotnet", "dotnet", "--artifact", "d.dll",
                                  "--vocab", "v.json"])
    assert defaults.mode == "core"
    assert defaults.episodes == 3
    assert defaults.shadow_parity is False
    assert defaults.profile_subphases is False
    assert defaults.require_relic_choice is False
    assert defaults.output_json is None

    output = tmp_path / "out.json"
    parsed = parser.parse_args([
        "--dotnet", "dotnet", "--artifact", "d.dll", "--vocab", "v.json",
        "--mode", "all", "--shadow-parity", "--profile-subphases",
        "--episodes", "7", "--output-json", str(output),
        "--output-md", str(tmp_path / "out.md"), "--timeout", "12.5",
        "--seed-prefix", "SEED", "--extended-seed-prefix", "EXT",
        "--character", "Defect", "--ascension", "10", "--skip-load-save",
        "--require-relic-choice"])
    assert parsed.mode == "all" and parsed.episodes == 7
    assert parsed.require_relic_choice is True
    assert parsed.shadow_parity is True and parsed.profile_subphases is True
    assert parsed.output_json == str(output)
    assert parsed.seed_prefix == "SEED" and parsed.extended_seed_prefix == "EXT"
    assert parsed.ascension == 10 and parsed.skip_load_save is True
    assert probe._modes("all") == ["core", "extended"]
    assert probe._modes("extended") == ["extended"]
    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "nope", "--dotnet", "d", "--artifact", "a",
                           "--vocab", "v"])
    assert probe.main([]) == 2  # missing game inputs fail closed, not with a traceback


def test_stage1_probe_relic_choice_is_opt_in_but_treasure_relic_is_required():
    probe = _load_stage1()
    report = {"summary": {"routes": {
        "deck_card_select": 1, "shop": 1, "relic_choice": 0,
        "deck_upgrade_select": 1, "potion_belt": 1, "treasure_relic": 1,
        "load_save": 1}, "invalid_save_preserved": 1}}
    # v0.111.0 has no reachable standalone relic_choice screen: it does not fail.
    assert probe.probe_missing_routes(report, mode="extended") == []
    assert probe.probe_missing_routes(
        report, mode="extended", require_relic_choice=True) == ["relic_choice"]
    # The chest route that actually exists stays strictly required.
    no_treasure = {"summary": {**report["summary"],
                               "routes": {**report["summary"]["routes"],
                                          "treasure_relic": 0}}}
    assert probe.probe_missing_routes(no_treasure, mode="extended") == [
        "treasure_relic"]
    no_invalid = {"summary": {**report["summary"],
                              "routes": dict(report["summary"]["routes"]),
                              "invalid_save_preserved": 0}}
    assert "invalid_save_preserved" in probe.probe_missing_routes(
        no_invalid, mode="extended")
    assert probe.probe_missing_routes(report, mode="core") == []


def test_stage1_probe_reads_fake_proc_and_sys_trees(tmp_path):
    probe = _load_stage1()
    proc, sys_root = tmp_path / "proc", tmp_path / "sys"
    _fake_stat(proc, 11, 1_000, 200)
    _fake_stat(proc, 12, 50, 50, comm="dotnet worker (native)")
    assert probe.parse_proc_stat_cpu(_stat_line(11, 1_000, 200)) == 1_200
    assert probe.read_proc_cpu_ticks(11, proc_root=proc) == 1_200
    before = {11: probe.read_proc_cpu_ticks(11, proc_root=proc),
              12: probe.read_proc_cpu_ticks(12, proc_root=proc)}
    _fake_stat(proc, 11, 1_100, 250)
    _fake_stat(proc, 12, 60, 55)
    after = {11: probe.read_proc_cpu_ticks(11, proc_root=proc),
             12: probe.read_proc_cpu_ticks(12, proc_root=proc)}
    delta = probe.proc_cpu_delta_ms(before, after, tick_hz=100)
    assert delta["core_ms"] == pytest.approx(1_650.0)
    assert delta["ticks"] == {11: 150, 12: 15}

    _fake_net(sys_root, "eth0", 1_000, 2_000)
    assert probe.read_net_bytes("eth0", sys_root=sys_root) == {
        "interface": "eth0", "rx_bytes": 1_000, "tx_bytes": 2_000}
    _fake_net(sys_root, "eth0", 1_000 + 125_000_000, 2_000 + 50_000_000)
    after_net = probe.read_net_bytes("eth0", sys_root=sys_root)
    rate = probe.net_bytes_delta(
        {"interface": "eth0", "rx_bytes": 1_000, "tx_bytes": 2_000},
        after_net, elapsed_s=0.1)
    assert rate["rx_bytes_per_s"] == pytest.approx(1.25e9)
    assert rate["tx_bytes_per_s"] == pytest.approx(5.0e8)
    assert rate["peak_dir_bytes_per_s"] == pytest.approx(1.25e9)
    with pytest.raises(ValueError, match="reset"):
        probe.net_bytes_delta(
            {"interface": "eth0", "rx_bytes": 10, "tx_bytes": 10},
            {"interface": "eth0", "rx_bytes": 1, "tx_bytes": 20}, elapsed_s=1.0)


def test_stage1_probe_parses_subphases_and_renders_a_markdown_table():
    probe = _load_stage1()
    parsed = probe.parse_subphase_lines("\n".join([
        "[direct-profile] hud=1200us summary=800us",
        "[direct-frame] capture=30us project=20us",
        "[direct-commit] action=combat.play_card elapsed=450us",
        "[direct-commit] action=combat.play_card elapsed=550us",
        "[direct-commit] action=combat.end_turn elapsed=50us",
    ]))
    assert parsed["lines"] == 5
    assert parsed["phases"]["hud_ms"]["mean"] == pytest.approx(1.2)
    assert parsed["phases"]["summary_ms"]["mean"] == pytest.approx(0.8)
    assert parsed["frames"]["capture_ms"]["mean"] == pytest.approx(0.03)
    assert parsed["commit_wall"]["combat.play_card"]["count"] == 2
    assert parsed["commit_wall"]["combat.play_card"]["mean"] == pytest.approx(0.5)
    assert parsed["commit_wall"]["combat.end_turn"]["mean"] == pytest.approx(0.05)

    episode = {
        "mode": "core", "seed": "RL6ENG01", "closed": True,
        "timed_out": False, "returncode": 0, "failure": None,
        "native_events": [], "terminal": {"outcome_class": 49, "reward": 1.0,
                                          "step_index": 3},
        "parity": {"terminal": True, "reward_matches": True,
                   "outcome_matches": True, "shadow_parity": True},
        "load_save": None, "server_stats": {"decisions": 4},
        "acks": {"Delivered": 4}, "scenes": {"combat": 4},
        "actions": {"combat.play_card": 3, "combat.end_turn": 1},
        "states": {"shop_opened": False, "potions_bought": 0,
                   "upgrade_chosen": False},
        "cpu": {
            "source": "process_cpu_clock", "wall_seconds": 1.0,
            "delivered_requests": 4, "child_rusage_core_ms": 12.0,
            "core_ms": probe.cost_stats([1.0, 2.0, 3.0, 4.0]),
            "per_scene": {"combat": probe.cost_stats([1.0, 2.0, 3.0, 4.0])},
            "per_action": {"combat.play_card": probe.cost_stats([1.0, 2.0, 3.0]),
                           "combat.end_turn": probe.cost_stats([4.0])},
            "raw_core_ms": [1.0, 2.0, 3.0, 4.0],
            "raw_scene_core_ms": {"combat": [1.0, 2.0, 3.0, 4.0]},
            "raw_action_core_ms": {"combat.play_card": [1.0, 2.0, 3.0],
                                   "combat.end_turn": [4.0]},
        },
        "subphases": parsed,
        "native_profile": {
            "schema": "sts2.direct-profile-1",
            "verbs": [{"verb": "combat.play_card", "count": 3, "total_cpu_ms": 5.5,
                       "capture_ms": 1.0, "preview_ms": 0.2, "markov_ms": 0.1,
                       "encode_ms": 0.3, "commit_ms": 4.0, "settle_ms": 0.4,
                       "alloc_kb": 1024.5}],
        },
    }
    report = probe.build_report(
        mode="core", episodes=[episode],
        options={"shadow_parity": True, "profile_subphases": True,
                 "dotnet": "dotnet", "artifact": "Sts2Headless.dll",
                 "vocab": "p1v3_vocab_v1.json"},
        started_at="2026-12-07T00:00:00Z", save_generated=None)
    native = report["summary"]["native_profile_by_verb"]["combat.play_card"]
    assert native["count"] == 3 and native["alloc_kb"] == pytest.approx(1024.5)
    assert report["schema"] == probe.PROBE_SCHEMA
    assert report["summary"]["episodes"] == 1
    assert report["summary"]["completed"] == 1
    assert report["summary"]["delivered_requests"] == 4
    assert report["summary"]["cpu_core_ms"]["mean"] == pytest.approx(2.5)
    assert report["summary"]["cpu_core_ms"]["p95"] == pytest.approx(3.0)
    assert report["summary"]["scene_core_ms"]["combat"]["count"] == 4
    assert report["summary"]["action_core_ms"]["combat.play_card"]["count"] == 3
    assert report["summary"]["subphase_core_ms"]["phases.hud_ms"]["count"] == 1
    markdown = probe.render_markdown(report)
    assert "# RL6 Friday Stage-1 Probe" in markdown
    assert "Per scene (core·ms" in markdown
    assert "Per action (core·ms" in markdown
    assert "combat.play_card" in markdown
    assert "## Sub-phases (ms)" in markdown
    assert "| route | episodes covered |" in markdown
    assert "RL6ENG01" in markdown


def test_proc_group_cpu_sampler_is_injectable_and_windowed(tmp_path):
    proc = tmp_path / "proc"
    _fake_stat(proc, 11, 0, 0)
    state = {"seen": 0}
    calls = {"n": 0}

    def clock() -> float:
        value = 100.0 + calls["n"]
        calls["n"] += 1
        return value

    def advance(_snapshot) -> None:
        state["seen"] += 1
        _fake_stat(proc, 11, state["seen"] * 10, 0)

    stream = tmp_path / "samples.jsonl"
    summary = rl6_launch.sample_proc_group_cpu(
        [11], interval_s=0.0, duration_s=2.0, proc_root=proc, tick_hz=100,
        clock=clock, sleep=lambda _seconds: None, on_sample=advance,
        sample_path=stream)
    assert summary["schema"] == rl6_launch.RL6_ENV_RESOURCE_SCHEMA
    assert summary["cpu_ms"] > 0.0
    assert len(summary["samples"]) >= 2
    assert summary["workers"]["11"]["cpu_ms"] > 0.0
    assert summary["samples_path"] == str(stream)
    assert len(stream.read_text().splitlines()) >= 2
    assert rl6_launch._resource_samples(
        {"samples_path": str(stream)}, tmp_path / "resource.json")
    assert rl6_launch._resource_samples(
        {"samples_path": stream.name}, stream.parent / "resource.json"
    ) == rl6_launch._resource_samples(
        {"samples_path": str(stream)}, stream.parent / "resource.json")
    measured = rl6_launch.env_cpu_ms_in_window(summary, 101.5, 102.5)
    assert measured is not None and measured["cpu_ms"] > 0.0

    # A stale pid file (no worker ever visible) does not invent CPU.
    empty = rl6_launch.sample_proc_group_cpu(
        [], interval_s=0.0, duration_s=0.0, proc_root=proc, tick_hz=100,
        clock=lambda: 200.0, sleep=lambda _seconds: None)
    assert empty["cpu_ms"] == 0.0
    assert rl6_launch.env_cpu_ms_in_window(empty, 100.0, 200.0) is None


def test_site_nic_interface_and_ncu_evidence_reach_the_rl6_job_env(tmp_path):
    raw = SITE.read_text().replace(
        'shared_fs_prefixes = ["/scratch", "/home", "/data"]',
        'shared_fs_prefixes = ["/scratch", "/home", "/data"]\n'
        'nic_interface = "eth9"\n'
        'ncu_dram_json = "/scratch/USER/ncu.json"\n'
        'rl6_transport = "tcp"\n'
        'rl6_tcp_bind = "10.20.30.40"\n'
        'rl6_tcp_host = "10.20.30.41"\n'
        'rl6_tcp_port = 7000')
    site_path = tmp_path / "site.toml"
    site_path.write_text(raw)
    loaded = run_profile.load_site(site_path)
    assert loaded["nic_interface"] == "eth9"
    assert loaded["ncu_dram_json"] == "/scratch/USER/ncu.json"
    assert loaded["rl6_transport"] == "tcp"
    assert loaded["rl6_tcp_bind"] == "10.20.30.40"
    assert loaded["rl6_tcp_host"] == "10.20.30.41"
    assert loaded["rl6_tcp_port"] == 7000

    site = site_dict(tmp_path)
    site["nic_interface"] = "eth9"
    site["ncu_dram_json"] = "/scratch/USER/ncu.json"
    site.update({"rl6_transport": "tcp", "rl6_tcp_bind": "10.20.30.40",
                 "rl6_tcp_host": "10.20.30.41", "rl6_tcp_port": 7000})
    plan = rl6_launch.build_rl6_launch_plan(
        run_profile.load_profile(PROFILE), site, Path(site["work_root"]) / "run-rl6")
    assert plan["transport"] == "tcp"
    environment = role(plan, rl6_launch.RL6_ROLE_ENV)
    assert environment["env"]["STS2_HEADLESS_DIRECT_SOCKET"] == (
        "tcp://10.20.30.41:7000")
    job_env = launch.job_env(plan).splitlines()
    assert "export FC_RL6_NIC_INTERFACE=eth9" in job_env
    assert "export FC_RL6_NCU_DRAM_JSON=/scratch/USER/ncu.json" in job_env
    assert "export FC_RL6_DIAL_SOCKET=tcp://10.20.30.41:7000" in job_env
    assert "export FC_RL6_TCP_ENDPOINT=tcp://10.20.30.40:7000" in job_env


def test_stage1_probe_action_policy_covers_core_and_extended_routes():
    probe = _load_stage1()

    state: dict = {}
    assert probe.choose_action(
        scene="combat", kinds=["combat.play_card", "combat.end_turn"],
        labels=["strike", "end turn"], arm=0, extended=False, state=state) == 0
    # The extended policy first observes a full belt, then uses a potion.
    state = {"potions_bought": 1, "potion_belt_full": True}
    assert probe.choose_action(
        scene="combat", kinds=["combat.play_card", "combat.use_potion",
                               "combat.end_turn"],
        labels=["strike", "potion", "end"], arm=0, extended=True, state=state) == 1
    assert state["potions_used"] == 1
    assert probe.choose_action(
        scene="combat", kinds=["combat.play_card", "combat.use_potion",
                               "combat.end_turn"],
        labels=["strike", "potion", "end"], arm=0, extended=True, state=state) == 0

    assert probe.choose_action(
        scene="combat", kinds=["combat.play_card", "combat.use_potion"],
        labels=["strike", "potion"], arm=0, extended=True, state={"potions_bought": 2}) == 0

    # Shop purchases guide probe routing. The wire observation qualifies a full belt.
    state = {}
    for _ in range(3):
        assert probe.choose_action(
            scene="shop", kinds=["shop.buy", "shop.leave"],
            labels=["potion", "leave"], arm=0, extended=True, state=state) == 0
    assert state["potions_bought"] == 3
    assert probe.choose_action(
        scene="shop", kinds=["shop.buy", "shop.leave"],
        labels=["potion", "leave"], arm=0, extended=True, state=state) == 1

    # deck_card_select: pick then confirm (the generic frozen vocabulary).
    state = {}
    assert probe.choose_action(
        scene="deck_card_select", kinds=["select.pick", "select.skip"],
        labels=["card", "skip"], arm=0, extended=True, state=state) == 0
    assert state["selection_pick_done"] is True
    assert probe.choose_action(
        scene="deck_card_select", kinds=["select.pick", "select.confirm"],
        labels=["card", "confirm"], arm=0, extended=True, state=state) == 1

    # relic_choice and deck_upgrade_select use the same selectors.
    assert probe.choose_action(
        scene="relic_choice", kinds=["select.pick", "select.skip"],
        labels=["relic", "skip"], arm=0, extended=True, state={}) == 0
    # The reachable v0.111.0 chest decision takes its native relic action.
    assert probe.choose_action(
        scene="treasure_relic", kinds=["native.treasure_relic", "native.treasure_skip"],
        labels=["relic", "skip"], arm=1, extended=True, state={}) == 0
    state = {}
    assert probe.choose_action(
        scene="deck_upgrade_select", kinds=["select.pick", "select.confirm"],
        labels=["strike", "confirm"], arm=0, extended=True, state=state) == 0
    assert probe.choose_action(
        scene="deck_upgrade_select", kinds=["select.pick", "select.confirm"],
        labels=["strike", "confirm"], arm=0, extended=True, state=state) == 1

    # reward_set prefers the potion reward, then a card.
    assert probe.choose_action(
        scene="reward_set", kinds=["reward.take_card", "reward.skip"],
        labels=["potion", "skip"], arm=0, extended=True, state={}) == 0
    assert probe.choose_action(
        scene="reward_set", kinds=["reward.take_card", "reward.skip"],
        labels=["card", "skip"], arm=0, extended=True, state={}) == 0

    # map_select ranks a shop above a monster; event chooses then continues.
    assert probe.choose_action(
        scene="map_select", kinds=["map.move", "map.move"],
        labels=["monster", "shop"], arm=0, extended=True, state={}) == 1
    state = {}
    assert probe.choose_action(
        scene="event", kinds=["event.choose", "event.continue"],
        labels=["choose", "continue"], arm=0, extended=True, state=state) == 0
    assert probe.choose_action(
        scene="event", kinds=["event.choose", "event.continue"],
        labels=["choose", "continue"], arm=0, extended=True, state=state) == 1


def test_two_inference_workers_keep_single_worker_names_for_one(tmp_path):
    single = rl6_plan(tmp_path)
    assert single["inference_workers"] == 1
    one = role(single, rl6_launch.RL6_ROLE_INFERENCE)
    assert one["readiness"]["listening_file"].endswith("rl6-inference-listening")
    assert "--page-prefix" not in one["command"]
    assert "--compile-inference" not in one["command"]
    assert one["readiness"].get("workers") is None

    plan = rl6_plan(tmp_path, ["rl6.inference_workers=2",
                               "rl6.compile_inference=true",
                               "rl6.episode_log=episodes.jsonl"])
    assert plan["inference_workers"] == 2
    assert plan["contract"]["compile_inference"] is True
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    workers = inference["readiness"]["workers"]
    assert [item["worker"] for item in workers] == [0, 1]
    run = Path(plan["run"])
    assert [item["listening_file"] for item in workers] == [
        str(run / "rl6-inference-listening-0"),
        str(run / "rl6-inference-listening-1")]
    assert [item["report"] for item in workers] == [
        str(run / "rl6-inference-stats-0.json"),
        str(run / "rl6-inference-stats-1.json")]
    assert [item["episode_log"] for item in workers] == [
        str(run / "rl6-episodes-w0.jsonl"),
        str(run / "rl6-episodes-w1.jsonl")]
    assert [item["page_prefix"] for item in workers] == ["inf0", "inf1"]
    assert [item["endpoint"] for item in workers] == [
        str(plan["paths"]["socket"]), f"{plan['paths']['socket']}.1"]
    assert len(inference["commands"]) == 2
    for index, command in enumerate(inference["commands"]):
        assert option(command, "--page-prefix") == f"inf{index}"
        assert option(command, "--report") == workers[index]["report"]
        assert "--compile-inference" in command
        assert option(command, "--ready-file") == workers[index]["listening_file"]
    # Initial weights stay on one shared --seed; only the sampling draw is
    # namespaced per worker so the two services are not statistically identical.
    base_seed = option(inference["commands"][0], "--seed")
    assert [option(command, "--seed") for command in inference["commands"]] == [
        base_seed, base_seed]
    sampling_seeds = [option(command, "--sampling-seed")
                      for command in inference["commands"]]
    assert len(set(sampling_seeds)) == 2
    assert sampling_seeds == [
        str(rl6_launch.worker_sampling_seed(int(base_seed), worker, 2))
        for worker in range(2)]
    env = rl6_launch.job_env(plan)
    assert "export FC_RL6_INFERENCE_WORKERS=2" in env
    assert "FC_RL6_LISTENING_FILES=" in env
    assert "rl6-inference-listening-1" in env
    assert "rl6-episodes-w1.jsonl" in env
    assert "export FC_RL6_COMPILE_INFERENCE=1" in env


def test_worker_routing_is_exactly_balanced_and_deterministic():
    endpoint = "tcp://relay:7000"
    assert rl6_launch.inference_worker_endpoint(endpoint, 0, transport="tcp") \
        == endpoint
    assert rl6_launch.inference_worker_endpoint(endpoint, 1, transport="tcp") \
        == "tcp://relay:7001"
    assert rl6_launch.inference_worker_endpoint("/run/dhr1.sock", 1,
                                                transport="unix") \
        == "/run/dhr1.sock.1"
    nodes, per_node, workers = 7, 8, 3
    routed = [(node * per_node + slot) % workers
              for node in range(nodes) for slot in range(per_node)]
    assert len(routed) == nodes * per_node
    counts = [routed.count(worker) for worker in range(workers)]
    assert max(counts) - min(counts) <= 1
    assert sum(counts) == nodes * per_node
    # R19 raised the service-card worker ceiling from 8 to 16; W=1..8 is
    # unchanged and 17 still fails closed.
    assert rl6_launch.inference_worker_count({"inference_workers": 16}) == 16
    with pytest.raises(rl6_launch.Rl6PlanError):
        rl6_launch.inference_worker_count({"inference_workers": 17})
    with pytest.raises(rl6_launch.Rl6PlanError):
        rl6_launch.inference_worker_count({"inference_workers": True})


def test_stage3_profile_sets_four_workers_and_compiled_inference(tmp_path):
    stage3 = FASTCHAIN / "rl6-stage3.toml"
    profile = run_profile.load_profile(stage3)
    values = profile["rl6"]["value"]
    assert values["inference_workers"] == 4
    assert values["compile_inference"] is True
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site_dict(tmp_path), Path(tmp_path / "runs") / "run-stage3")
    assert all(check["ok"] for check in plan["checks"]
               if not check.get("warn"))
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    assert len(inference["commands"]) == 4
    assert [option(command, "--page-prefix")
            for command in inference["commands"]] == [
        "inf0", "inf1", "inf2", "inf3"]
    assert plan["inference_workers"] == 4


R18PLUS = FASTCHAIN / "rl6-r18plus.toml"


def test_r18plus_profile_is_the_full_split_scene_recipe(tmp_path):
    """The R18+ profile selects every serving knob without touching Stage-3."""
    values = run_profile.load_profile(R18PLUS)["rl6"]["value"]
    expected = {
        "inference_workers": 8, "workers_per_core": 12, "service_cores": 32,
        "env_cores": 416, "prefetch_workers": 2, "compact_graphs": True,
        "graph_preset": "r18plus_compact", "vectorized_copies": True,
        "async_staging": True, "prefetch_h2d": True, "short_scenes": True,
        "split_scenes": True, "narrow_split_staging": True, "async_fetch": True,
        "share_graph_pool": True, "learner_cpu_producer": False,
        "cuda_memory_fraction": 0.115, "compile_mode": "default",
        "learner_compile_mode": None, "ready_timeout_s": 900.0,
    }
    for key, value in expected.items():
        assert values[key] == value, key
    assert values.get("inference_per_learner_card", 0) == 0
    assert values["compile_inference"] is True  # inherited from Stage-3

    # Backward compatibility: the historical profiles keep their defaults and
    # do not silently opt into the R18+ path.
    stage3 = run_profile.load_profile(FASTCHAIN / "rl6-stage3.toml")["rl6"]["value"]
    hundred = run_profile.load_profile(PROFILE)["rl6"]["value"]
    for section in (stage3, hundred):
        assert section.get("split_scenes", False) is False
        assert section.get("narrow_split_staging", False) is False
        assert section.get("share_graph_pool") is True
        assert section.get("compile_mode") == "default"
        assert section.get("learner_cpu_producer", False) is False
    assert stage3["inference_workers"] == 4
    assert stage3["compile_inference"] is True


def test_r18plus_plan_wires_split_pool_and_learner_flags(tmp_path):
    profile = run_profile.load_profile(R18PLUS)
    site = site_dict(tmp_path)
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-r18plus",
        runtag="r18plus")
    contract = plan["contract"]
    assert contract["compile_mode"] == "default"
    assert contract["learner_compile_mode"] == "default"
    assert contract["learner_cpu_producer"] is False
    assert contract["share_graph_pool"] is True
    assert contract["narrow_split_staging"] is True
    assert contract["split_scenes"] is True
    assert contract["graph_preset"] == "r18plus_compact"
    assert plan["inference_workers"] == 8
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    command = inference["commands"][0]
    for flag in ("--compact-graphs", "--split-scenes",
                 "--narrow-split-staging", "--async-staging", "--async-fetch",
                 "--vectorized-copies", "--tight-buckets", "--share-graph-pool",
                 "--compile-inference"):
        assert flag in command, flag
    assert option(command, "--graph-preset") == "r18plus_compact"
    # "default" is torch.compile's default: no flag is emitted, so an older
    # learner CLI is not asked to parse a no-op.
    assert "--compile-mode" not in command
    learner = role(plan, rl6_launch.RL6_ROLE_LEARNER)["command"]
    assert "--learner-cpu-producer" not in learner
    # Turning on the A/B producer override forwards --learner-cpu-producer with
    # zero parser warnings now that rl6_runner accepts it.
    ab_profile = run_profile.load_profile(
        R18PLUS, overrides=["rl6.learner_cpu_producer=true", "rl6.prefetch_workers=0"])
    ab_plan = rl6_launch.build_rl6_launch_plan(
        ab_profile, site, Path(site["work_root"]) / "run-r18plus-ab",
        runtag="r18plus-ab")
    assert ab_plan["contract"]["learner_cpu_producer"] is True
    assert "--learner-cpu-producer" in role(ab_plan, rl6_launch.RL6_ROLE_LEARNER)["command"]
    ab_checks = {check["name"]: check for check in ab_plan["checks"]}
    assert ab_checks["learner.parser-flags"]["ok"]
    assert not ab_checks["learner.parser-flags"].get("warn")
    checks = {check["name"]: check for check in plan["checks"]}
    assert checks["learner.compile-mode"]["ok"]
    assert checks["inference.graph-sharing"]["ok"]
    assert all(check["ok"] for check in plan["checks"])


def test_compile_mode_reaches_both_roles_and_rejects_reduce_overhead(tmp_path):
    with pytest.raises(run_profile.ProfileError, match="compile_mode"):
        run_profile.load_profile(R18PLUS,
                                 ["rl6.compile_mode=reduce-overhead"])
    with pytest.raises(rl6_launch.Rl6PlanError, match="reduce-overhead"):
        rl6_launch.resolved_compile_modes({"compile_mode": "reduce-overhead"})

    profile = run_profile.load_profile(
        R18PLUS, ["rl6.compile_mode=max-autotune-no-cudagraphs"])
    site = site_dict(tmp_path)
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, Path(site["work_root"]) / "run-modes", runtag="modes")
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)["command"]
    learner = role(plan, rl6_launch.RL6_ROLE_LEARNER)["command"]
    assert option(inference, "--compile-mode") == "max-autotune-no-cudagraphs"
    assert option(learner, "--compile-mode") == "max-autotune-no-cudagraphs"

    inherited = run_profile.load_profile(
        R18PLUS,
        ["rl6.compile_mode=max-autotune-no-cudagraphs",
         "rl6.learner_compile_mode=default"])
    plan = rl6_launch.build_rl6_launch_plan(
        inherited, site, Path(site["work_root"]) / "run-modes2",
        runtag="modes2")
    learner = role(plan, rl6_launch.RL6_ROLE_LEARNER)["command"]
    assert "--compile-mode" not in learner


def test_narrow_split_staging_requires_split_scenes(tmp_path):
    with pytest.raises(rl6_launch.Rl6PlanError, match="narrow split staging"):
        rl6_plan(tmp_path, ["rl6.narrow_split_staging=true"])
    with pytest.raises(rl6_launch.Rl6PlanError, match="short graph"):
        rl6_plan(tmp_path, [
            "rl6.tight_buckets=true", "rl6.compact_graphs=true",
            "rl6.compile_inference=true", "rl6.split_scenes=true",
            "rl6.graph_preset=production"])


def test_r18plus_dry_run_cli_is_admissible(tmp_path):
    cli_env = os.environ.copy()
    cli_env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "python"), str(FASTCHAIN),
         cli_env.get("PYTHONPATH", "")])
    completed = subprocess.run(
        [sys.executable, str(FASTCHAIN / "launch.py"),
         "--profile", str(R18PLUS), "--dry-run", "--site", str(SITE)],
        capture_output=True, text=True, env=cli_env, cwd=tmp_path, timeout=180)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["ok"] is True and summary["valid"] is True
    assert summary["inference_workers"] == 8
    inference = next(item for item in summary["roles"]
                     if item["role"] == rl6_launch.RL6_ROLE_INFERENCE)
    assert len(inference["commands"]) == 8
    assert inference["contract"]["graph_preset"] == "r18plus_compact"
    assert inference["contract"]["narrow_split_staging"] is True
    assert inference["readiness"]["timeout_s"] == 900.0


def test_four_inference_workers_plan_artifacts_and_dry_run_cli(tmp_path):
    """W=4 keeps distinct endpoints/reports/seeds and raises the ready floor."""
    plan = rl6_plan(tmp_path, [
        "rl6.inference_workers=4", "rl6.compile_inference=true",
        "rl6.episode_log=episodes.jsonl"], run_name="run-w4")
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    workers = inference["readiness"]["workers"]
    assert [item["worker"] for item in workers] == [0, 1, 2, 3]
    assert [item["page_prefix"] for item in workers] == [
        "inf0", "inf1", "inf2", "inf3"]
    assert [Path(item["report"]).name for item in workers] == [
        f"rl6-inference-stats-{worker}.json" for worker in range(4)]
    assert [Path(item["listening_file"]).name for item in workers] == [
        f"rl6-inference-listening-{worker}" for worker in range(4)]
    assert [Path(item["episode_log"]).name for item in workers] == [
        f"rl6-episodes-w{worker}.jsonl" for worker in range(4)]
    assert len(inference["commands"]) == 4
    base_seed = option(inference["commands"][0], "--seed")
    assert [option(command, "--seed")
            for command in inference["commands"]] == [base_seed] * 4
    sampling_seeds = [option(command, "--sampling-seed")
                      for command in inference["commands"]]
    assert len(set(sampling_seeds)) == 4
    assert sampling_seeds == [
        str(rl6_launch.worker_sampling_seed(int(base_seed), worker, 4))
        for worker in range(4)]
    assert all("--compile-inference" in command
               for command in inference["commands"])
    assert inference["readiness"]["timeout_s"] == 480.0
    assert all(check["ok"] for check in plan["checks"]
               if not check.get("warn"))
    env = rl6_launch.job_env(plan)
    assert "export FC_RL6_INFERENCE_WORKERS=4" in env
    assert "export FC_RL6_READY_TIMEOUT_S=480.0" in env
    assert "rl6-inference-listening-3" in env
    assert "rl6-episodes-w3.jsonl" in env

    # The real dry-run CLI over the checked-in stage-3 profile sees four
    # workers, four page prefixes and the 480 s floor.
    cli_env = os.environ.copy()
    cli_env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "python"), str(FASTCHAIN),
         cli_env.get("PYTHONPATH", "")])
    completed = subprocess.run(
        [sys.executable, str(FASTCHAIN / "launch.py"),
         "--profile", str(FASTCHAIN / "rl6-stage3.toml"), "--dry-run",
         "--site", str(SITE)],
        capture_output=True, text=True, env=cli_env, cwd=tmp_path, timeout=120)
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["ok"] is True
    assert summary["inference_workers"] == 4
    cli_inference = next(item for item in summary["roles"]
                         if item["role"] == rl6_launch.RL6_ROLE_INFERENCE)
    assert len(cli_inference["commands"]) == 4
    assert cli_inference["readiness"]["timeout_s"] == 480.0
    assert [item["page_prefix"]
            for item in cli_inference["readiness"]["workers"]] == [
        "inf0", "inf1", "inf2", "inf3"]


def test_inference_stats_and_episode_aggregation(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "rl6-inference-stats-0.json").write_text(json.dumps({
        "runtime": {"commits_acked": 10, "trained_commits_acked": 9,
                    "greedy_commits_acked": 1, "rows_forwarded": 12,
                    "wire_bytes": 100, "policy_version": 3,
                    "commit_failures": {"NotStarted": 1},
                    "cuda_graph_eager_fallback_reasons": {
                        "disabled_or_cpu": 2, "text_ids": 0},
                    "compile_inference_active": True,
                    "compile_inference_error": None}}))
    (run / "rl6-inference-stats-1.json").write_text(json.dumps({
        "runtime": {"commits_acked": 20, "trained_commits_acked": 19,
                    "greedy_commits_acked": 1, "rows_forwarded": 22,
                    "wire_bytes": 200, "policy_version": 5,
                    "commit_failures": {"NotStarted": 2},
                    "cuda_graph_eager_fallback_reasons": {
                        "disabled_or_cpu": 3, "text_ids": 1},
                    "compile_inference_active": True,
                    "compile_inference_error": "warn"}}))
    merged = rl6_launch.merge_inference_reports(
        rl6_launch.inference_report_paths(run))
    assert merged["commits_acked"] == 30
    assert merged["trained_commits_acked"] == 28
    assert merged["greedy_commits_acked"] == 2
    assert merged["rows_forwarded"] == 34
    assert merged["wire_bytes"] == 300
    # A lagging worker must not hide behind a newer peer: the merged version is
    # the minimum and the spread is explicit.
    assert merged["policy_version"] == 3
    assert merged["policy_version_min"] == 3
    assert merged["policy_version_max"] == 5
    assert merged["workers_reported"] == 2
    assert merged["commit_failures"] == {"NotStarted": 3}
    assert merged["cuda_graph_eager_fallback_reasons"] == {
        "disabled_or_cpu": 5, "text_ids": 1}
    assert merged["compile_inference_active"] is True
    assert merged["compile_inference_error"] == "warn"

    (run / "rl6-episodes-w0.jsonl").write_text(json.dumps({
        "t": 100.0, "arm": "control", "outcome_class": 0,
        "reward": 1.0, "steps": 10}) + "\n")
    (run / "rl6-episodes-w1.jsonl").write_text(json.dumps({
        "t": 101.0, "arm": "greedy", "outcome_class": 49,
        "reward": 2.0, "steps": 20}) + "\n")
    env = {**os.environ, "PYTHONPATH": str(REPO / "python")}
    completed = subprocess.run(
        [sys.executable, str(FASTCHAIN / "rl6_eval.py"), "rolling",
         "--run", str(run), "--now", "102"],
        capture_output=True, text=True, env=env, timeout=120)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["arms"]["control"]["games"] == 1
    assert report["arms"]["greedy"]["games"] == 1


def test_two_inference_processes_share_one_shard_dir(tmp_path):
    shard = tmp_path / "shards"
    env = {**os.environ, "PYTHONPATH": str(REPO / "python")}
    completed = subprocess.run(
        [sys.executable, str(FASTCHAIN / "rl6_inference_bench.py"),
         "--processes", "2", "--connections", "8", "--steps", "3",
         "--batch-rows", "8", "--greedy-fraction", "0",
         "--page-prefix", "wtest",
         "--shard-dir", str(shard), "--timeout-s", "120"],
        capture_output=True, text=True, env=env, timeout=240)
    assert completed.returncode == 0, completed.stderr[-2000:]
    report = json.loads(completed.stdout)
    assert report["rows"] == 24 and report["errors"] == 0
    assert all(code == 0 for code in report["child_exit_codes"])
    for worker in range(2):
        assert list(shard.glob(f"wtest-w{worker}-*.p1v3page"))
    # The real learner read: two OS processes each started at connection 1 /
    # native episode 1; the per-page namespace must keep every trajectory
    # distinct and every step contiguous.
    from stpd.rl.rl6_runner import Rl6ShardDataset

    dataset = Rl6ShardDataset.from_directory(shard, require_committed=True)
    try:
        assert len(dataset.rows) == 24
        trajectories = {row.trajectory_id for row in dataset.rows}
        assert len(trajectories) == 8
        assert all(name.startswith(("wtest-w0-", "wtest-w1-"))
                   for name in trajectories)
        # Both children numbered their first connection 1 / first episode 1, so
        # the exact pair below only exists because of the worker namespace.
        assert {"wtest-w0-c00000001-ep0000000000000001",
                "wtest-w1-c00000001-ep0000000000000001"} <= trajectories
    finally:
        dataset.close()


def test_rl6_dhr1_parser_accepts_page_prefix_and_serve_passes_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-2: the launcher flag exists and reaches Rl6InferenceRuntime."""
    from stpd.p1 import inference_service

    args = inference_service.rl6_dhr1_parser().parse_args(
        ["--socket", str(tmp_path / "dhr1.sock"),
         "--shard-dir", str(tmp_path / "shards"),
         "--page-prefix", "inf0", "--sampling-seed", "17"])
    assert args.page_prefix == "inf0"
    assert args.sampling_seed == 17
    default = inference_service.rl6_dhr1_parser().parse_args(
        ["--socket", str(tmp_path / "dhr1.sock"),
         "--shard-dir", str(tmp_path / "shards")])
    assert default.page_prefix == "rl6"

    recorded: dict[str, object] = {}

    class _FakeRuntime:
        def __init__(self, model: object, **kwargs: object) -> None:
            recorded["model"] = model
            recorded.update(kwargs)
            self.policy_version = int(kwargs.get("policy_version", 0))

        def warmup_graphs(self) -> dict[str, object]:
            recorded["warmed"] = True
            return {}

        def close(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(
        "stpd.p1.rl6_inference.Rl6InferenceRuntime", _FakeRuntime)

    def fake_run(coroutine: object) -> dict[str, object]:
        coroutine.close()  # type: ignore[attr-defined]
        return {"fake": True}

    monkeypatch.setattr(inference_service.asyncio, "run", fake_run)
    report = inference_service.serve_rl6_dhr1(args)
    assert recorded["page_prefix"] == "inf0"
    assert recorded["sampling_seed"] == 17
    assert recorded["shard_dir"] == str(tmp_path / "shards")
    assert recorded["warmed"] is True
    assert report["runtime"] == {}


def test_compiled_workers_raise_the_default_ready_timeout(tmp_path: Path) -> None:
    """P1-2: cold Inductor compilation needs >=420 s, not the 300 s default."""
    assert rl6_launch.effective_ready_timeout_s({}) == 300.0
    assert rl6_launch.effective_ready_timeout_s(
        {"compile_inference": True}) == 420.0
    assert rl6_launch.effective_ready_timeout_s(
        {"compile_inference": True, "inference_workers": 4}) == 480.0
    assert rl6_launch.effective_ready_timeout_s(
        {"compile_inference": True, "ready_timeout_s": 900}) == 900.0
    assert rl6_launch.effective_ready_timeout_s(
        {"compile_inference": True, "inference_workers": 4,
         "ready_timeout_s": 300}) == 480.0
    plan = rl6_plan(tmp_path, ["rl6.compile_inference=true"])
    inference = role(plan, rl6_launch.RL6_ROLE_INFERENCE)
    assert inference["readiness"]["timeout_s"] >= 420.0
    env = rl6_launch.job_env(plan)
    assert "export FC_RL6_READY_TIMEOUT_S=420.0" in env


def test_compile_inference_reserves_wall_time_for_startup_and_gate3(
        tmp_path: Path) -> None:
    """A 12 min compile smoke must not hit Slurm TERM@120 at 900 s again."""
    profile = run_profile.load_profile(
        PROFILE, ["smoke_wall_seconds=720", "rl6.compile_inference=true"])
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site_dict(tmp_path), tmp_path / "runs" / "run-margin",
        runtag="margin", smoke=True)
    assert plan["wall_seconds"] == 720
    # 720 s + 18 min startup/Gate-3 reserve = 30 min, plus the historical 1 min.
    assert plan["gpu_minutes"] == 31
    assert plan["gpu_minutes"] * 60 >= plan["wall_seconds"] + 18 * 60
    gpu = rl6_launch.commands(plan)["gpu"]
    assert "--time=00:31:00" in gpu

    capped_profile = run_profile.load_profile(
        PROFILE, ["smoke_wall_seconds=720", "rl6.compile_inference=true",
                  "rl6.gpu_allocation_cap_minutes=17"])
    capped = rl6_launch.build_rl6_launch_plan(
        capped_profile, site_dict(tmp_path), tmp_path / "runs" / "run-capped",
        runtag="capped", smoke=True)
    assert capped["wall_seconds"] == 720
    assert capped["gpu_minutes"] == 17
    assert "--time=00:17:00" in rl6_launch.commands(capped)["gpu"]

    plain_profile = run_profile.load_profile(
        PROFILE, ["smoke_wall_seconds=720"])
    plain = rl6_launch.build_rl6_launch_plan(
        plain_profile, site_dict(tmp_path), tmp_path / "runs" / "run-plain",
        runtag="plain", smoke=True)
    assert plain["wall_seconds"] == 720
    assert plain["gpu_minutes"] == (720 + 240) // 60 + 1


def test_merge_inference_reports_min_version_weighted_gauge_and_missing(
        tmp_path: Path) -> None:
    """P1-4: a lagging or missing worker is visible, gauges are not summed."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "rl6-inference-stats-0.json").write_text(json.dumps({
        "runtime": {"policy_version": 7, "batches": 10, "rows_forwarded": 80,
                    "avg_batch_size": 8.0, "queue_depth": 3,
                    "queue_capacity": 4096, "commits_acked": 80}}))
    (run / "rl6-inference-stats-1.json").write_text(json.dumps({
        "runtime": {"policy_version": 5, "batches": 20, "rows_forwarded": 40,
                    "avg_batch_size": 2.0, "queue_depth": 7,
                    "queue_capacity": 4096, "commits_acked": 40}}))
    merged = rl6_launch.merge_inference_reports(
        rl6_launch.inference_report_paths(run), expected_workers=3)
    assert merged["policy_version"] == 5
    assert merged["policy_version_min"] == 5
    assert merged["policy_version_max"] == 7
    assert merged["commits_acked"] == 120
    assert merged["avg_batch_size"] == pytest.approx(4.0)  # 120 rows / 30 batches
    assert merged["queue_depth"] == 10  # card-total instantaneous depth
    assert merged["queue_capacity"] == 8192
    assert merged["workers_reported"] == 2
    assert merged["expected_workers"] == 3
    assert merged["missing_worker_reports"] == 1
    assert merged["warnings"] == ["missing_worker_reports=1"]
    complete = rl6_launch.merge_inference_reports(
        rl6_launch.inference_report_paths(run), expected_workers=2)
    assert complete["missing_worker_reports"] == 0
    assert "warnings" not in complete


_GPU_ROLES_STUB = r'''
import json, os, signal, sys, time
from pathlib import Path
role = sys.argv[1]
def stop(*_args):
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
if role == "rl6-nic-sampler":
    while True:
        time.sleep(1)
if role == "rl6-inference":
    print(json.dumps({"gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                      "mps": os.environ.get("CUDA_MPS_PIPE_DIRECTORY")}), flush=True)
    Path(os.environ["FC_RL6_LISTENING_FILE"]).write_text("ready\n")
    Path(os.environ["FC_RL6_SHARD_DIR"], "stub.p1v3page").write_bytes(b"x")
    while True:
        time.sleep(1)
if role == "rl6-learner":
    print(json.dumps({"allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}),
          flush=True)
    Path(os.environ["FC_RUN"], "learner-report.json").write_text(
        '{"failure": null}\n')
    raise SystemExit(0)
if role == "rl6-benchmark":
    Path(os.environ["FC_RUN"], "benchmark-ran").write_text("1\n")
    raise SystemExit(0)
raise SystemExit(0)
'''


def _run_gpu_rl6_branch(tmp_path: Path, workers: int, *,
                        mps_works: bool,
                        pin: bool = False,
                        pin_cpus: int = 16,
                        roles_stub: str = _GPU_ROLES_STUB,
                        extra_env: dict[str, str] | None = None,
                        env_nodes: int = 0,
                        popen: bool = False):
    """Run gpu.sh's RL6 block under `set -u` with stub roles and no GPU.

    ``popen=True`` returns the live ``Popen`` so a test can send SIGTERM to the
    batch shell (the Slurm preemption path) and observe the learner grace wait.
    """
    text = (FASTCHAIN / "gpu.sh").read_text()
    block = text[text.index("# --- RL6 opt-in branch"):
                 text.index("# --- end RL6 branch ---")]
    # All waits are bounded seconds; shorten them so the test exercises the
    # exact control flow without spending a minute on stub shutdown.
    # Keep the one-second learner-grace poll real (the SIGTERM test depends on
    # it); every other wait here completes immediately with the stub roles.
    block = block.replace("sleep 5", "sleep 0.02").replace(
        "sleep 2", "sleep 0.02")
    run = tmp_path / "run"
    run.mkdir(parents=True)
    for index in range(env_nodes):
        node = run / f"env-n{index}"
        node.mkdir()
        resources = node / "rl6-env-resources.json"
        resources.write_text(json.dumps({"coverage": {"live_pids": 1}}))
        # Fresh enough to count as an active node at window-start; the test
        # then holds the post-window update back to exercise the mtime check.
        seeded = time.time()
        os.utime(resources, (seeded, seeded))
    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "roles.py").write_text(roles_stub)
    shard = tmp_path / "shards"
    shard.mkdir()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    compute_mode = bin_dir / "nvidia-smi"
    compute_mode.write_text(
        '#!/bin/sh\n'
        'case "$1" in\n'
        '  -i) [ "$2" = "2" ] && exit 1; '
        'printf "%s\\n" "${TEST_COMPUTE_MODE:-Default}"; exit 0;;\n'
        '  --query-gpu=index,utilization.gpu,memory.used)\n'
        '    [ -n "${TEST_GPU_SAMPLE:-}" ] && printf "%s\\n" "$TEST_GPU_SAMPLE"; '
        'exit 0;;\n'
        '  --query-gpu=index,name,memory.total) '
        'printf "0, A100, 40960\\n1, A100, 40960\\n2, A100, 40960\\n"; '
        'exit 0;;\n'
        '  *) exit 1;;\n'
        'esac\n')
    compute_mode.chmod(0o755)
    mps_log = tmp_path / "mps.log"
    mps = bin_dir / "nvidia-cuda-mps-control"
    date_stub = bin_dir / "date"
    # BSD date on the developer macOS host has no GNU `-Is`; the Friday jobs run
    # GNU date.  Keep the block's exact `date -Is` call and translate it here.
    date_stub.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "+%s.%N" ]; then\n'
        '  exec /usr/bin/python3 -c \'import time; print("%.9f" % time.time())\'\n'
        'fi\n'
        'if [ "$1" = "+%s%3N" ]; then\n'
        '  exec /usr/bin/python3 -c \'import time; print("%d" % (time.time() * 1000))\'\n'
        'fi\n'
        'if [ "$1" = "-Is" ]; then shift; exec /bin/date "+%Y-%m-%dT%H:%M:%S%z" '
        '"$@"; fi\n'
        'exec /bin/date "$@"\n')
    date_stub.chmod(0o755)
    # The developer sandbox denies `/bin/ps`; the RL6 liveness check only needs
    # a non-zombie stat for a live child, which `kill -0` answers.
    ps_stub = bin_dir / "ps"
    ps_stub.write_text(
        '#!/bin/sh\n'
        'pid=""\n'
        'while [ $# -gt 0 ]; do case "$1" in -p) pid=$2; shift 2;; '
        '*) shift;; esac; done\n'
        '[ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || exit 1\n'
        'echo S\n')
    ps_stub.chmod(0o755)
    python_path = "/usr/bin/python3"
    if pin:
        # The Friday hosts expose >=8 CPUs and `taskset`; macOS has neither, so
        # emulate them to exercise the real CPU-pinned worker command path too.
        python_path = str(bin_dir / "python3")
        Path(python_path).write_text(
            '#!/bin/sh\n'
            'if [ "$1" = "-c" ]; then\n'
            '  case "$2" in *sched_getaffinity*)\n'
            f'    echo "{" ".join(str(cpu) for cpu in range(pin_cpus))}"; exit 0;; esac\n'
            'fi\n'
            'exec /usr/bin/python3 "$@"\n')
        Path(python_path).chmod(0o755)
        (bin_dir / "taskset").write_text(
            '#!/bin/sh\nshift 2\nexec "$@"\n')
        (bin_dir / "taskset").chmod(0o755)
    if mps_works:
        mps.write_text(
            "#!/bin/sh\n"
            f'MPS_LOG="{mps_log}"\n'
            'if [ -n "$1" ]; then echo "arg:$1" >> "$MPS_LOG"; exit 0; fi\n'
            'read line; echo "stdin:$line" >> "$MPS_LOG"; exit 0\n')
    else:
        mps.write_text("#!/bin/sh\nexit 1\n")
    mps.chmod(0o755)
    listening = [tmp_path / f"listening-{worker}" for worker in range(workers)]
    reports = [tmp_path / f"report-{worker}.json" for worker in range(workers)]
    logs = [tmp_path / f"inference-{worker}.log" for worker in range(workers)]
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUN": str(run),
        "TMPDIR": str(tmpdir),
        "FC_RUN": str(run),
        "FC_RL6": "1",
        "FC_SERVICE_CARD": "0",
        "FC_LEARNER_VISIBLE": "1,2",
        "CUDA_VISIBLE_DEVICES": "0,1,2",
        "SLURM_JOB_ID": "77",
        "USER": "tester",
        "FC_LAUNCHER_STALE_SECONDS": "120",
        "FC_RL6_SHARD_DIR": str(shard),
        "FC_RL6_LOCAL_SHARDS": "0",
        "FC_RL6_LOCAL_PUBLISH": "0",
        "FC_RL6_INFERENCE_WORKERS": str(workers),
        "FC_RL6_LISTENING_FILES": " ".join(map(str, listening)),
        "FC_RL6_INFERENCE_REPORT_FILES": " ".join(map(str, reports)),
        "FC_RL6_INFERENCE_EPISODE_FILES": " ".join("-" for _ in range(workers)),
        "FC_RL6_INFERENCE_PAGE_PREFIXES": " ".join(
            "rl6" if workers == 1 else f"inf{worker}"
            for worker in range(workers)),
        "FC_RL6_INFERENCE_LOG_FILES": " ".join(map(str, logs)),
        "FC_RL6_INFERENCE_ENDPOINTS": " ".join(
            f"unix://{tmp_path}/dhr1.sock.{worker}"
            if workers > 1 else f"unix://{tmp_path}/dhr1.sock"
            for worker in range(workers)),
        "FC_RL6_READY_FILE": str(run / "ready"),
        "FC_RL6_READY_TIMEOUT_S": "10",
        "FC_RL6_BENCHMARK": "0",
        "FC_RL6_ENV_NODES": "0",
        "FC_RL6_ENV_WORKERS_PER_NODE": "1",
        "FC_RL6_SERVICE_CORES": "0",
        "FC_RL6_MILESTONE_EVERY": "0",
    }
    if extra_env:
        env.update(extra_env)
    prefix = ("set -u\n"
              f"stop_once() {{ printf '%s\\n' \"$1\" > \"$RUN/STOP\"; }}\n"
              f"PY={python_path}\n"
              f"H={harness}\n")
    command = ["bash", "-c", prefix + block]
    if popen:
        return subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
    return subprocess.run(command, env=env, capture_output=True, text=True,
                          timeout=120)


@pytest.mark.parametrize("workers,pin", [(1, False), (2, False),
                                         (1, True), (2, True)])
def test_gpu_sh_rl6_branch_runs_under_set_u_without_the_removed_ip(
        tmp_path: Path, workers: int, pin: bool) -> None:
    """P0-1: W=1 and W=2 traverse the whole RL6 branch with no unbound $IP."""
    out = _run_gpu_rl6_branch(tmp_path, workers, mps_works=True, pin=pin)
    combined = out.stdout + out.stderr
    assert out.returncode == 0, combined[-4000:]
    assert "unbound variable" not in combined
    assert f"{workers} worker(s)" in out.stdout
    assert "rl6 inference ready" in out.stdout
    assert "end=" in out.stdout
    if pin:
        assert "rl6 cpu pinning: service=[" in out.stdout
        assert "decode_threads=" in out.stdout
    else:
        assert "rl6 cpu pinning" not in out.stdout
    if workers > 1:
        assert "rl6 mps daemon started" in out.stdout
        mps_log = (tmp_path / "mps.log").read_text()
        assert "arg:-d" in mps_log
        assert "stdin:get_server_list" in mps_log
        assert "stdin:quit" in mps_log
    else:
        assert "mps daemon" not in out.stdout


def test_gpu_sh_writes_per_card_memory_samples_for_readout(tmp_path):
    result = _run_gpu_rl6_branch(
        tmp_path, 2, mps_works=True,
        extra_env={"FC_RL6_GPU_SAMPLE_SECONDS": "0.05",
                   "TEST_GPU_SAMPLE": "0, 70, 1000\n1, 60, 2000\n2, 50, 3000"})
    assert result.returncode == 0, result.stdout + result.stderr
    cards = readout.gpu_cards(tmp_path / "run", None)
    assert set(cards) == {"0", "1", "2"}
    assert cards["0"]["mem_mib_max"] == 1000
    assert cards["1"]["busy_pct"] == 60
    assert cards["2"]["mem_mib_max"] == 3000


def test_gpu_sh_enforces_the_exact_rank_cpu_budget(tmp_path):
    result = _run_gpu_rl6_branch(
        tmp_path, 2, mps_works=True, pin=True,
        extra_env={"FC_RL6_SERVICE_CORES": "2", "FC_RL6_RANK_CORES": "2",
                   "FC_RANKS": "2"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "rank_cores=2 ranks=2" in result.stdout
    assert "request=6 allocated=16" in result.stdout
    assert "service=[0,1]" in result.stdout
    assert "learner=[2,3,4,5]" in result.stdout
    assert "rl6 cpu witness:" in result.stdout


def test_gpu_sh_sets_the_learner_allocator_only_when_configured(tmp_path):
    result = _run_gpu_rl6_branch(
        tmp_path, 2, mps_works=True,
        extra_env={"FC_RL6_LEARNER_ALLOC_CONF": "expandable_segments:True"})
    assert result.returncode == 0, result.stdout + result.stderr
    line = json.loads((tmp_path / "run/learner.log").read_text().splitlines()[-1])
    assert line["allocator"] == "expandable_segments:True"


def test_gpu_sh_pins_the_measured_r15_w4_w8_split(tmp_path):
    result = _run_gpu_rl6_branch(
        tmp_path, 8, mps_works=True, pin=True, pin_cpus=64,
        extra_env={"FC_RL6_SERVICE_CORES": "32", "FC_RL6_RANK_CORES": "16",
                   "FC_RANKS": "2"})
    assert result.returncode == 0, result.stdout + result.stderr
    expected_service = ",".join(str(cpu) for cpu in range(32))
    expected_learner = ",".join(str(cpu) for cpu in range(32, 64))
    assert f"service=[{expected_service}]" in result.stdout
    assert f"learner=[{expected_learner}]" in result.stdout
    assert "request=64 allocated=64" in result.stdout


def test_gpu_sh_refuses_a_rank_budget_above_the_allocation(tmp_path):
    result = _run_gpu_rl6_branch(
        tmp_path, 2, mps_works=True, pin=True,
        extra_env={"FC_RL6_SERVICE_CORES": "8", "FC_RL6_RANK_CORES": "8",
                   "FC_RANKS": "2"})
    assert result.returncode == 8
    assert "exceeds allocation" in (tmp_path / "run/STOP").read_text()


@pytest.mark.parametrize("compute_mode", ["Default", "Exclusive_Process"])
def test_gpu_sh_places_mixed_inference_outside_service_mps(tmp_path, compute_mode):
    result = _run_gpu_rl6_branch(
        tmp_path, 4, mps_works=True, pin=True,
        extra_env={
            "CUDA_VISIBLE_DEVICES": "2,5,7",
            "FC_RL6_WORKER_CARDS": "0,0,1,2",
            "TEST_COMPUTE_MODE": compute_mode,
        },
    )
    if compute_mode != "Default":
        assert result.returncode == 5
        assert "requires Default CUDA compute mode" in (tmp_path / "run/STOP").read_text()
        assert not (tmp_path / "mps.log").exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    workers = [json.loads((tmp_path / f"inference-{index}.log").read_text())
               for index in range(4)]
    assert [worker["gpu"] for worker in workers] == ["2", "2", "5", "7"]
    mps_pipe = str(tmp_path / "tmp/rl6-mps-pipe")
    assert [worker["mps"] for worker in workers] == [mps_pipe, mps_pipe, None, None]


def test_gpu_sh_rl6_branch_falls_back_without_mps(tmp_path: Path) -> None:
    """P1-6: a dead MPS daemon is a loud fallback, never a failed job."""
    out = _run_gpu_rl6_branch(tmp_path, 2, mps_works=False)
    combined = out.stdout + out.stderr
    assert out.returncode == 0, combined[-4000:]
    assert "unbound variable" not in combined
    assert "mps control did not answer" in out.stdout
    assert "rl6 inference ready" in out.stdout


def test_gpu_sh_waits_for_fresh_post_window_env_resources(
        tmp_path: Path) -> None:
    """Ninth-round 9/10 NFS race: a stale file must not satisfy Gate 3.

    The seeded env file is older than ``rl6-window-end``; only the file written
    after the window is fresh enough, and the benchmark must not start before it.
    """
    process = _run_gpu_rl6_branch(
        tmp_path, 1, mps_works=False, popen=True, env_nodes=1,
        extra_env={"FC_RL6_BENCHMARK": "1", "FC_RL6_ENV_NODES": "1"})
    run = tmp_path / "run"
    deadline = time.monotonic() + 20
    while not (run / "rl6-window-end").exists() and process.poll() is None \
            and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (run / "rl6-window-end").is_file(), "gpu.sh never closed the window"
    # Hold the fresh snapshot back for longer than the old fixed `sleep 2`, so
    # an existence-only check would start the benchmark before this write.
    time.sleep(2.5)
    # Workers must already be draining while the last sample is pending.
    # Capture here, assert after reaping the subprocess.
    stopped = (run / "STOP").is_file()
    fresh = run / "env-n0" / "rl6-env-resources.json"
    fresh.write_text(json.dumps({"coverage": {"live_pids": 1}, "final": True,
                                 "samples": [{"t": time.time()}]}))
    written_at = time.time()
    try:
        output, _ = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
        pytest.fail(f"gpu.sh did not finish after the fresh env file:\n"
                    f"{output[-4000:]}")
    assert stopped, "workers still producing with no learner during resource wait"
    assert process.returncode == 0, output[-4000:]
    assert "rl6 post-window env resources: fresh=1 active=1" in output
    assert "rl6 post-window benchmark start" in output
    benchmark = run / "benchmark-ran"
    assert benchmark.is_file(), output[-4000:]
    assert benchmark.stat().st_mtime >= written_at - 0.05


_GPU_TERM_LEARNER_STUB = r'''
import json, os, signal, sys, time
from pathlib import Path
role = sys.argv[1]
def stop(*_args):
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
if role == "rl6-nic-sampler":
    while True:
        time.sleep(1)
if role == "rl6-inference":
    Path(os.environ["FC_RL6_LISTENING_FILE"]).write_text("ready\n")
    Path(os.environ["FC_RL6_SHARD_DIR"], "stub.p1v3page").write_bytes(b"x")
    while True:
        time.sleep(1)
if role == "rl6-learner":
    Path(os.environ["FC_RUN"], "learner-started").write_text("1\n")
    final = Path(os.environ["FC_RUN"], "final-written")
    def finish(*_args):
        # A real learner spends part of the grace window writing.
        time.sleep(0.5)
        final.write_text("latest-full\n")
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, finish)
    while True:
        time.sleep(0.05)
raise SystemExit(0)
'''


def test_gpu_sh_sigterm_waits_for_the_learner_final_checkpoint(tmp_path: Path) -> None:
    """Slurm preemption: TERM reaches the learner and gpu.sh waits for its file.

    The old `trap 'exit 143' TERM` took the EXIT cleanup at once, killing the
    learner before it could write `latest-full.json`; this exercises the real
    RL6 block with only the roles stubbed.
    """
    process = _run_gpu_rl6_branch(
        tmp_path, 1, mps_works=False, roles_stub=_GPU_TERM_LEARNER_STUB,
        extra_env={"FC_RL6_TERM_GRACE_S": "3"}, popen=True)
    started = tmp_path / "run" / "learner-started"
    deadline = time.monotonic() + 20
    while not started.exists() and process.poll() is None \
            and time.monotonic() < deadline:
        time.sleep(0.05)
    assert started.exists(), "the stub learner never started"
    process.send_signal(signal.SIGTERM)
    try:
        output, _ = process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
        pytest.fail(f"gpu.sh did not exit after SIGTERM:\n{output[-4000:]}")
    assert process.returncode == 143, output[-4000:]
    assert (tmp_path / "run" / "final-written").is_file(), output[-4000:]
    assert (tmp_path / "run" / "gpu-rc").read_text().strip() == "143"
    assert "SIGTERM: learner pid=" in output


def test_gpu_sh_has_valid_syntax_and_no_removed_ip_scalar() -> None:
    """P0-1 static half: `bash -n` and no `rl6_alive "$IP"` survives."""
    script = FASTCHAIN / "gpu.sh"
    completed = subprocess.run(["bash", "-n", str(script)],
                               capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    text = script.read_text()
    assert 'rl6_alive "$IP"' not in text
    assert "rl6_all_inf_alive()" in text
    assert 'if ! rl6_all_inf_alive || [ -e "$RUN/STOP" ]' in text


def test_gpu_sh_propagates_failed_post_window_benchmark(tmp_path: Path) -> None:
    stub = _GPU_ROLES_STUB.replace(
        'if role == "rl6-benchmark":', 'if role == "rl6-benchmark":\n    raise SystemExit(3)')
    out = _run_gpu_rl6_branch(
        tmp_path, 1, mps_works=False, roles_stub=stub,
        extra_env={"FC_RL6_BENCHMARK": "1"})
    assert out.returncode == 7, (out.stdout + out.stderr)[-4000:]
    assert "learner_rc=0 inference_rc=0 benchmark_rc=3" in out.stdout


def device_plan(tmp_path, hardware, *extra):
    profile = FASTCHAIN / ("rl6-r25-a30.toml" if hardware == "a30" else "rl6-r25.toml")
    out = tmp_path / "plan.json"
    subprocess.run(
        [
            sys.executable,
            str(FASTCHAIN / "launch.py"),
            "plan",
            "probe",
            "--profile",
            str(profile),
            "--site",
            str(FASTCHAIN / "site.example.toml"),
            "--cards",
            "3",
            "--card-type",
            "a30" if hardware == "a30" else "A100-40",
            "--no-shadow-parity",
            "--dry-run",
            "--out",
            str(out),
            *extra,
        ],
        check=True,
        capture_output=True,
        cwd=REPO,
    )
    return json.loads(out.read_text())


@pytest.mark.parametrize(("device", "cores", "peak"), [("a30", 48, 165), ("a100", 60, 312)])
def test_handoff(tmp_path, monkeypatch, device, cores, peak):
    monkeypatch.syspath_prepend(str(FASTCHAIN))
    import rl6_benchmark
    import rl6_launch
    import rl6_replay

    p = device_plan(tmp_path, device)
    assert all(c["ok"] for c in p["checks"])
    assert p["env_cores"] == 496 and p["env_workers"] == 3968
    assert p["gpu_minutes"] == 36 and p["job_mem_g"] == 208
    assert f"--gres=gpu:{device}:3" in p["commands"]["gpu"]
    assert f"--cpus-per-task={cores}" in p["commands"]["gpu"]
    assert p["cpu"]["learner_cores"] == cores - 28
    assert p["rl6"]["benchmark_after_window"]
    assert "replay_problem_weight" not in p["rl6"]
    assert p["placement"]["service_card"] == 0
    assert p["placement"]["train_cards"] == [1, 2]
    assert rl6_replay.recipe(p).train.head_lr == 0.0008
    fixture = rl6_replay.fixture_config(p)
    assert fixture.publish_dir is None and fixture.milestone_dir is None
    assert fixture.train.target_kl == 0
    assert rl6_replay.recipe(p).train.target_kl == 0.03
    for line in rl6_launch.job_env(p).splitlines():
        if line.startswith(("export FC_RL6_HARDWARE=", "export FC_RL6_CONFIG=")):
            k, v = shlex.split(line)[1].split("=", 1)
            monkeypatch.setenv(k, v)
    cfg = rl6_benchmark.load_profile(p["profile_path"])
    assert cfg == p["rl6"]
    assert rl6_benchmark.current_hardware().bf16_tflops == peak
    assert (
        rl6_benchmark._bound_capacity_rows_per_second(
            "compute",
            inference={"computing_flops_per_row": 1},
            training={"computing_flops_per_row": 2},
            profile=cfg,
        )
        == peak * 1e12
    )


def test_wrong_card_and_oversubscription(tmp_path):
    for args in (("--card-type", "A100-40"), ("--set", "rl6.benchmark_after_window=false")):
        with pytest.raises(subprocess.CalledProcessError):
            device_plan(tmp_path, "a30", *args)
    assert not all(x["ok"] for x in
                   device_plan(tmp_path, "a30", "--set", "rank_cores=16")["checks"])
    with pytest.raises(ValueError):
        DEVICES["a30"].check("NVIDIA A100", 24 * 2**30)


def test_row_ledger(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FASTCHAIN))
    from rl6_launch import native_accounting

    (tmp_path / "devices.json").write_text(
        json.dumps(
            [{"name": "NVIDIA A30", "total_bytes": 24 * 2**30, "index": i} for i in range(3)]
        )
    )
    summary = {
        "steps": 2,
        "successful_optimizer_td_rows": 8,
        "shm": {
            "expired_rows": 7,
            "future_rows": 0,
            "selected_rows": 25,
            "pending_rows": 2,
            "rejected_plan_rows": 3,
            "unused_prefetch_rows": 2,
        },
    }
    inf = {
        "chunk_rows_published": 37,
        "unanchored_tail_rows_dropped": 1,
        "trained_commits_acked": 38,
        "service_peak_reserved_bytes": 3 * 2**30,
    }

    def write(rank, peak):
        (tmp_path / f"rl6-steps-rank{rank}.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "rows": 4,
                        "step": step,
                        "policy_version": 1,
                        "stepped": step == 1,
                        "kl_gate_triggered": step == 2,
                        "step_tail_rows": 1,
                        "dropped_tail_rows": step,
                        "peak_reserved_bytes": peak * 2**30,
                    }
                )
                for step in [1, 2]
            )
        )

    write(0, 19)
    write(1, 22)
    audit = native_accounting(tmp_path, summary, inf, "a30")
    assert audit["memory_ok"] and audit["rows"]["unpolled"] == 3
    assert audit["rows"]["tail"] == 4 and audit["rows"]["kl_skipped"] == 8
    inf["service_peak_reserved_bytes"] = 23 * 2**30
    assert not native_accounting(tmp_path, summary, inf, "a30")["memory_ok"]
    inf["service_peak_reserved_bytes"] = 3 * 2**30
    write(1, 23)
    assert not native_accounting(tmp_path, summary, inf, "a30")["memory_ok"]
    summary["shm"]["expired_rows"] = 11
    with pytest.raises(ValueError):
        native_accounting(tmp_path, summary, inf, "a30")


def test_device_identity():
    DEVICES["a100"].check("NVIDIA A100-SXM4-40GB", 39 * 2**30)
    for label, size in (("A1000", 40), ("A100 MIG", 40), ("A100", 80)):
        with pytest.raises(ValueError):
            DEVICES["a100"].check(label, size * 2**30)


def test_trace_pairing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FASTCHAIN))
    import rl6_replay

    def write(rank, times, shape="192x32"):
        (tmp_path / f"rl6-steps-rank{rank}.jsonl").write_text(
            "\n".join(
                json.dumps(
                    dict(
                        t=t,
                        rows=32768,
                        step=i,
                        policy_version=i,
                        stepped=True,
                        kl_gate_triggered=False,
                        shm_microbatch_shapes=["31x8"] * 15 + [shape],
                    )
                )
                for i, t in enumerate(times, 1)
            )
        )

    write(0, [1, 121, 841])
    write(1, [1, 121, 841])
    assert len(rl6_replay.trace(tmp_path)) == 1
    write(1, [1, 121, 841], "48x242")
    assert rl6_replay.trace(tmp_path)[0][1][-1] == (48, 242)
    path = tmp_path / "rl6-steps-rank1.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    record = records[-1]
    record["shm_microbatch_shapes"].insert(-1, "128x32")
    record["shm_microbatch_rows"] = [2048] * 15 + [1920, 128]
    path.write_text("\n".join(map(json.dumps, records)))
    assert rl6_replay.trace(tmp_path)[0][1][-2:] == [(128, 32, 1920), (48, 242, 128)]
    record["shm_microbatch_shapes"][-1] = "336x8"
    path.write_text("\n".join(map(json.dumps, records)))
    assert rl6_replay.trace(tmp_path)[0][1][-1] == (336, 8, 128)
    record["shm_microbatch_shapes"][-1] = "48x242"
    record["shm_microbatch_rows"][-2:] = [1919, 129]
    path.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="group size"):
        rl6_replay.trace(tmp_path)
    record["shm_microbatch_shapes"][-2:] = ["128x32"] + ["1024x8"] * 8
    record["shm_microbatch_rows"][-2:] = [1920] + [16] * 8
    path.write_text("\n".join(map(json.dumps, records)))
    assert rl6_replay.trace(tmp_path)[0][1][-8:] == [(1024, 8, 16)] * 8
    for oversized in ("48x257", "385x8"):
        write(1, [1, 121, 841], oversized)
        with pytest.raises(ValueError, match="group size"):
            rl6_replay.trace(tmp_path)
    for invalid in ("48x2049", "48x63", "2049x8", "255x8"):
        write(1, [1, 121, 841], invalid)
        with pytest.raises(ValueError, match="unexpected bucket"):
            rl6_replay.trace(tmp_path)
    for times in ([1, 121], [1, 121, 840], [1, 121, float("nan")]):
        write(1, times)
        if len(times) == 3 and times[-1] == 840:
            write(0, times)
        with pytest.raises(ValueError):
            rl6_replay.trace(tmp_path)


def test_replay_host_shapes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FASTCHAIN))
    import rl6_replay

    dataset = rl6_replay.write_fixture_run(tmp_path, rows=64, page_size=64).dataset()
    pairs = [[[(31, 8), (31, 8)], [(64, 16)]], [[(128, 64), (48, 242)], [(31, 8)]]]
    cache = rl6_replay.fixture_batches(
        dataset, dataset.rank_indices(0, 2), pairs, 0, pin_memory=False)
    assert set(cache) == {(31, 8), (128, 64), (48, 242)}
    assert all(batch.pool_slot is None for batch in cache.values())


def test_allocated_gpu_endpoint(tmp_path, monkeypatch):
    resolve = rl6_launch.allocated_endpoint
    base = "tcp://allocated-gpu:7000"
    assert resolve("/tmp/test.sock", tmp_path, owner=False) == "/tmp/test.sock"
    with pytest.raises(FileNotFoundError):
        resolve(base, tmp_path, owner=False)
    monkeypatch.setattr("socket.gethostbyname", lambda _: "192.0.2.1")
    assert resolve(base, tmp_path, owner=True) == "tcp://192.0.2.1:7000"
    monkeypatch.setattr("socket.gethostbyname", lambda _: "127.0.0.1")
    assert resolve(base, tmp_path, owner=False) == "tcp://192.0.2.1:7000"
    with pytest.raises(rl6_launch.Rl6PlanError):
        resolve(base, tmp_path, owner=True)


def test_sampler_finalizes_at_window_end_before_worker_drain(tmp_path):
    (tmp_path / "effective-profile.json").write_text('{"knobs": {}}')
    slots = tmp_path / "slots"
    slots.mkdir()
    (slots / "p0.json").write_text(json.dumps({"pid": os.getpid()}))
    output = tmp_path / "rl6-env-resources.json"
    env = dict(os.environ, FC_RL6_ENV_WORKERS_PER_NODE="1", FC_RL6_CPU_INTERVAL_S="0.05")
    process = subprocess.Popen([sys.executable, str(FASTCHAIN / "roles.py"),
                                "rl6-env-sampler", str(tmp_path), "0", str(slots), str(output)],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 10
        while not output.exists() and time.monotonic() < deadline and process.poll() is None:
            time.sleep(.02)
        assert output.exists()
        assert not json.loads(output.read_text())["final"]
        end = time.time()
        (tmp_path / "rl6-window-end").write_text(str(end))
        log, _ = process.communicate(timeout=10)
        assert process.returncode == 0, log
        result = json.loads(output.read_text())
        assert result["final"] and result["samples"][-1]["t"] >= end
        assert result["samples_path"] == "rl6-env-samples.jsonl"
        assert len(rl6_launch._resource_samples(result, output)) == result["samples_count"]
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_env_reads_admission_transition_without_directory_visibility(tmp_path):
    script = (FASTCHAIN / "env.sh").read_text()
    func = script[script.index("  rl6_draining()"):script.index("  JOINED=0")]
    subprocess.run(["bash", "-eu", "-c", func + """
    RUN=$1
    READY_FILE=$RUN/ready
    echo ready > "$READY_FILE"
    if rl6_draining; then exit 1; fi
    echo drain > "$READY_FILE"
    rl6_draining
    rm "$READY_FILE"
    if rl6_draining; then exit 2; fi
    touch "$RUN/STOP"
    rl6_draining
    """, "bash", str(tmp_path)], check=True)
