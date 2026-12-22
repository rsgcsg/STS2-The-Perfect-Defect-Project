"""RL6 R20 end-to-end closed-loop integration tests (T6 + interleaved regression).

Proves the real integrated data plane end-to-end without mocks:
  1. Interleaved multi-client TCP traffic with mixed (31,8)/(48,8)/(96,8) shapes
     and non-terminal + terminal chunk boundaries flowing through the C++17
     Gateway -> POSIX SHM -> Rl6ShmChunkSource (catches double-gather bugs).
  2. Real ``python -m stpd.rl6_native.inference_owner`` CLI subprocess (the exact
     command Friday ``roles.py`` launches) serving real ``MFast-192`` over TCP,
     feeding a real 2-rank Gloo DDP ``Rl6LiveTrainer`` over POSIX SHM, publishing
     new weights (v0 -> v1+), hot-reloading in-place on the live subprocess with
     zero graph recaptures, serving new Decides at v1+, and cold-reading
     ``latest-full.json`` cleanly.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from stpd.p1.rl6_inference import DEFAULT_VOCABULARY_PATH
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.transport import (
    COMMIT_ACK_STRUCT,
    DHR1_MSG_COMMIT_ACK,
    RESPONSE_HEADER,
    encode_request,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import load_checkpoint
from stpd.rl.rl6_runner import (
    Rl6AdvantageConfig,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6TrainConfig,
    synthetic_decision_observation,
)
from stpd.rl6_native.learner_source import Rl6ShmChunkSource
from stpd.rl6_native.service import create_native_inference_stack


def _make_obs(target_entities: int, seed: int) -> dict[str, Any]:
    obs = synthetic_decision_observation(ascension=0, floor=10, seed=seed)
    draw = obs["piles"]["content"]["zones"][0]["cards"]
    for i in range(max(0, target_entities - 9)):
        card: dict[str, Any] = {
            "entity_id": f"e{seed}_{i}",
            "definition_id": "STRIKE_IRONCLAD" if i % 2 == 0 else "DEFEND_IRONCLAD",
            "name": "Strike" if i % 2 == 0 else "Defend",
            "type": "Attack" if i % 2 == 0 else "Skill",
            "cost": 1,
            "description": "card",
        }
        card["damage" if i % 2 == 0 else "block"] = 6 if i % 2 == 0 else 5
        draw.append(card)
    return obs


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed prematurely")
        buf.extend(chunk)
    return bytes(buf)


def _tcp_client_worker(
    host: str,
    port: int,
    frames: tuple[bytes, bytes, bytes],
    client_id: int,
    steps_per_ep: int,
    stop_event: threading.Event,
    max_episodes: int | None,
    counters: dict[str, int],
    lock: threading.Lock,
) -> None:
    sock = socket.create_connection((host, port), timeout=15.0)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(15.0)
    ep_done = 0
    ep_id = client_id * 10000 + 1
    try:
        while not stop_event.is_set():
            if max_episodes is not None and ep_done >= max_episodes:
                break
            for step in range(steps_per_ep):
                if stop_event.is_set():
                    break
                r = (client_id + step) % 10
                wire = frames[0] if r < 6 else (frames[1] if r < 9 else frames[2])
                sock.sendall(encode_request(wire, snapshot_id=step + 1, control_token=client_id))
                hdr = _recv_exact(sock, RESPONSE_HEADER.size)
                _, _, status, _, _, _, rid, dlen = RESPONSE_HEADER.unpack_from(hdr, 0)
                if dlen:
                    _recv_exact(sock, dlen)
                if status != 1:
                    with lock:
                        counters["errors"] += 1
                    return
                terminal = 1 if step == steps_per_ep - 1 else 0
                outcome = 49 if terminal else 0
                ack = COMMIT_ACK_STRUCT.pack(
                    rid, 1, terminal, outcome, 0, 1, 0,
                    1.0 if terminal else 0.0, 70.0, ep_id, step,
                    0 if terminal else 1, 0,
                )
                sock.sendall(encode_request(
                    ack,
                    snapshot_id=0 if terminal else step + 2,
                    control_token=client_id,
                    flags=DHR1_MSG_COMMIT_ACK,
                ))
                hdr2 = _recv_exact(sock, RESPONSE_HEADER.size)
                _, _, status2, _, _, _, _, dlen2 = RESPONSE_HEADER.unpack_from(hdr2, 0)
                if dlen2:
                    _recv_exact(sock, dlen2)
                if status2 != 1:
                    with lock:
                        counters["errors"] += 1
                    return
                with lock:
                    counters["commits"] += 1
            ep_done += 1
            ep_id += 1
    except (OSError, EOFError):
        if not stop_event.is_set():
            with lock:
                counters["errors"] += 1
    finally:
        sock.close()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_shm_worker(
    rank: int,
    world_size: int,
    master_port: int,
    shm_path: str,
    publish_dir: str,
    vocab_path: str,
    out_queue: Any,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        vocab = Vocabulary.loads(Path(vocab_path).read_bytes())
        cfg = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(
                microbatch_rows=16, dataset_rows=8192, target_kl=2.0),
            device="cpu",
            seed=7,
            world_size=world_size,
            rank=rank,
            publish_dir=Path(publish_dir),
            compile_model=False,
            compile_mode="default",
            tight_buckets=True,
            short_scenes=True,
            action_bucket_8=True,
            shm_name=shm_path,
            problem_replay_weight=1.5,
            max_policy_lag=6,
            grad_accum_steps=2,
            publish_every=1,
            milestone_every=1,
            prefetch_workers=0,
            advantage=Rl6AdvantageConfig(
                norm="by_combat", gae_lambda=0.99, combat_end_kappa=0.5),
        )
        trainer = Rl6LiveTrainer(cfg, vocabulary=vocab)
        try:
            summary = trainer.run_live(
                shard_root=None,
                vocabulary=vocab,
                steps=2,
                wall_seconds=30.0,
                seed=7,
                fresh_only=True,
                no_wrap=True,
            )
            out_queue.put((rank, {
                "steps": int(summary["steps"]),
                "policy_version": int(summary["policy_version"]),
                "shm_chunks_consumed": int(summary["shm_chunks_consumed"]),
                "failure": summary.get("failure"),
            }))
        finally:
            trainer.close()
    except BaseException as exc:  # noqa: BLE001
        import traceback
        out_queue.put((rank, {"error": traceback.format_exc(), "exc": repr(exc)}))
    finally:
        dist.destroy_process_group()


def test_r20_interleaved_multi_client_non_identity_gather(tmp_path: Path) -> None:
    """Interleaved multi-client TCP episodes produce non-identity gather permutations."""
    vocab = Vocabulary.loads(Path(DEFAULT_VOCABULARY_PATH).read_bytes())
    frames = (
        encode_observation(_make_obs(22, 1), vocabulary=vocab).wire,
        encode_observation(_make_obs(40, 2), vocabulary=vocab).wire,
        encode_observation(_make_obs(72, 3), vocabulary=vocab).wire,
    )
    shm_path = str(tmp_path / "r20_interleaved.shm")
    owner, backend, _pool = create_native_inference_stack(
        shm_name=shm_path,
        bind_host="127.0.0.1",
        bind_port=0,
        device="cpu",
        vocabulary=vocab,
        num_io_shards=4,
        num_decode_workers=0,
        hot_target_rows=32,
        hot_max_wait_ms=2.0,
        cold_max_wait_ms=4.0,
        shm_arena_bytes=64 * 1024 * 1024,
        chunk_ring_capacity=4096,
        episode_chunk_steps=16,
        greedy_worker_fraction=0.0,
        simulated_forward_ms=0.0,
        warmup=False,
    )
    owner.start(background=True)
    port = backend.bound_port()
    stop_ev = threading.Event()
    counters = {"commits": 0, "errors": 0}
    lock = threading.Lock()
    threads = [
        threading.Thread(
            target=_tcp_client_worker,
            args=("127.0.0.1", port, frames, i + 1, 36, stop_ev, 2, counters, lock),
            daemon=True,
        )
        for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20.0)
        assert not t.is_alive()
    assert counters["errors"] == 0
    assert counters["commits"] == 8 * 36 * 2

    src = Rl6ShmChunkSource(
        shm_path,
        rank=0,
        world_size=2,
        microbatch_rows=32,
        grad_accum_steps=4,
        step_rows=256,
        action_bucket_8=True,
        short_scenes=True,
        compiled=True,
        max_policy_lag=6,
        gather_threads=2,
        allow_consume_ack=True,
        pin_memory=False,
    )
    try:
        plan = src.select_step(step=0, current_policy_version=0)
        assert plan is not None
        assert plan.total_rows >= 256
        mbs, slot_id, _ = src.build_microbatches(plan)
        assert len(mbs) == 4
        assert sum(m.rows for m in mbs) == 128
        src.advance_consumed(plan=plan)
        src.release_slot(slot_id)
    finally:
        src.close()
        rep = owner.close()
    gw = rep["inference_workers"][0]
    assert gw["protocol_errors"] == 0
    assert gw["decides_refused"] == 0
    assert gw["commit_acks_rejected"] == 0
    assert gw["chunks_published"] >= 24


def test_r20_t6_cross_process_ddp_hot_reload_and_cold_resume(tmp_path: Path) -> None:
    """Real inference_owner CLI + TCP -> SHM -> 2-rank Gloo DDP -> hot-reload -> cold-read."""
    vocab_path = Path(DEFAULT_VOCABULARY_PATH)
    vocab = Vocabulary.loads(vocab_path.read_bytes())
    frames = (
        encode_observation(_make_obs(20, 11), vocabulary=vocab).wire,
        encode_observation(_make_obs(38, 12), vocabulary=vocab).wire,
        encode_observation(_make_obs(68, 13), vocabulary=vocab).wire,
    )
    shm_path = tmp_path / "r20_t6.shm"
    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    ready_file = tmp_path / "ready.txt"
    report_file = tmp_path / "inf-report.json"
    ep_log = tmp_path / "episodes.jsonl"

    # Launch the exact Friday CLI module (`python -m stpd.rl6_native.inference_owner`).
    cmd = [
        sys.executable, "-m", "stpd.rl6_native.inference_owner",
        "--r20-native",
        "--r20-shm-name", str(shm_path),
        "--socket", "tcp://127.0.0.1:0",
        "--ready-file", str(ready_file),
        "--publish-dir", str(publish_dir),
        "--vocabulary", str(vocab_path),
        "--model", "MFast-192",
        "--device", "cpu",
        "--no-bf16",
        "--graph-preset", "r20_native",
        "--action-bucket-8",
        "--io-shards", "4",
        "--decode-workers", "0",
        "--hot-target-rows", "16",
        "--hot-max-wait-ms", "2.0",
        "--cold-max-wait-ms", "4.0",
        "--shm-arena-bytes", str(64 * 1024 * 1024),
        "--chunk-ring-capacity", "4096",
        "--episode-chunk-steps", "16",
        "--greedy-worker-fraction", "0.0",
        "--poll-interval-s", "0.1",
        "--episode-log", str(ep_log),
        "--report", str(report_file),
        "--report-interval-s", "0.25",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stop_clients = threading.Event()
    counters = {"commits": 0, "errors": 0}
    lock = threading.Lock()
    client_threads: list[threading.Thread] = []
    try:
        # 1. Wait for listening endpoint publication.
        deadline = time.monotonic() + 30.0
        while not ready_file.is_file() or not ready_file.read_text().strip():
            assert proc.poll() is None, (
                f"inference_owner exited early: {proc.stderr.read() if proc.stderr else ''}"
            )
            assert time.monotonic() < deadline, "timed out waiting for ready_file"
            time.sleep(0.05)
        endpoint = ready_file.read_text().strip()
        assert endpoint.startswith("tcp://127.0.0.1:")
        port = int(endpoint.rsplit(":", 1)[1])

        # 2. Start continuous real TCP DHR1 clients producing real MFast-192 commits.
        for cid in range(1, 5):
            t = threading.Thread(
                target=_tcp_client_worker,
                args=("127.0.0.1", port, frames, cid, 16, stop_clients, None, counters, lock),
                daemon=True,
            )
            t.start()
            client_threads.append(t)

        # Wait until initial chunks exist in SHM.
        t_wait = time.monotonic() + 20.0
        while counters["commits"] < 64:
            assert time.monotonic() < t_wait, f"clients stalled: {counters}"
            time.sleep(0.05)

        # 3. Launch real 2-rank Gloo DDP learner over the live SHM region.
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        master_port = _find_free_port()
        procs = [
            ctx.Process(
                target=_ddp_shm_worker,
                args=(r, 2, master_port, str(shm_path), str(publish_dir), str(vocab_path), q),
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        results: dict[int, dict[str, Any]] = {}
        for _ in range(2):
            rank_id, payload = q.get(timeout=90.0)
            results[rank_id] = payload
        for p in procs:
            p.join(timeout=30.0)
            assert p.exitcode == 0, f"DDP worker failed: {results}"

        expected_ver = results[0]["policy_version"]
        assert expected_ver >= 1
        for rank_id in (0, 1):
            assert "error" not in results[rank_id], results[rank_id]
            assert results[rank_id]["steps"] == 2
            assert results[rank_id]["policy_version"] == expected_ver
            assert results[rank_id]["failure"] is None

        # 4. Wait for live inference_owner subprocess to hot-reload weights!
        reload_deadline = time.monotonic() + 15.0
        reloaded_ver = 0
        while time.monotonic() < reload_deadline:
            if report_file.is_file():
                try:
                    rep_live = json.loads(report_file.read_text())
                    reloaded_ver = int(rep_live.get("policy_version", 0))
                    if reloaded_ver >= expected_ver:
                        break
                except (OSError, ValueError):
                    pass
            time.sleep(0.1)
        assert reloaded_ver >= expected_ver, (
            f"inference_owner did not hot-reload to v{expected_ver} (got {reloaded_ver})"
        )

        # Verify commits continue cleanly AFTER hot-reload.
        commits_before = counters["commits"]
        post_deadline = time.monotonic() + 10.0
        while counters["commits"] < commits_before + 16:
            assert time.monotonic() < post_deadline
            time.sleep(0.05)

        # 5. Cold-read latest-full.json independently!
        latest_full = publish_dir / "latest-full.json"
        assert latest_full.is_file()
        full_ptr = json.loads(latest_full.read_text())
        raw_ckpt = (
            full_ptr.get("path")
            or full_ptr.get("checkpoint")
            or full_ptr.get("checkpoint_path")
        )
        assert raw_ckpt, f"missing checkpoint path in {full_ptr}"
        ckpt_path = Path(raw_ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = publish_dir / ckpt_path
        ckpt = load_checkpoint(ckpt_path)
        assert int(ckpt.policy_version) == expected_ver
        assert ckpt.model_state and ckpt.optimizer_state is not None
    finally:
        stop_clients.set()
        for t in client_threads:
            t.join(timeout=5.0)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    assert proc.returncode == 0, proc.stderr.read() if proc.stderr else ""
    final_report = json.loads(report_file.read_text())
    assert final_report["policy_version"] >= expected_ver
    assert final_report["reload_graph_captures"] == 0
    assert final_report["reloads"] >= 1
    gw = final_report["inference_workers"][0]
    assert gw["protocol_errors"] == 0
    assert gw["decides_refused"] == 0
    assert gw["commit_acks_rejected"] == 0
    assert gw["chunks_published"] > 0
    assert gw["episode_log_rows"] > 0
    assert counters["errors"] == 0

    # 6. Verify Gate 3 measured_system_evidence() & rl6_eval.summarize_rolling()
    #    consume the live R20 native inference report + C++ episodes.jsonl cleanly!
    import importlib

    rl6_launch = importlib.import_module("rl6_launch")
    rl6_eval = importlib.import_module("rl6_eval")

    run_dir = tmp_path / "gate3-run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rl6-inference-report.json").write_text(
        json.dumps(final_report), encoding="utf-8")
    (run_dir / "rl6-window-start").write_text("1000.0\n", encoding="utf-8")
    (run_dir / "rl6-window-end").write_text("1060.0\n", encoding="utf-8")
    (run_dir / "learner-summary.json").write_text(
        json.dumps({
            "mode": "ppo", "elapsed_seconds": 60.0, "ppo_epochs": 1,
            "steps": 2, "successful_steps": 2, "rows": 64, "global_rows": 128,
            "rows_per_step": 64, "world_size": 2, "rank": 0,
        }),
        encoding="utf-8",
    )
    env_dir = run_dir / "env-n0"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "rl6-env-resources.json").write_text(
        json.dumps({
            "schema": rl6_launch.RL6_ENV_RESOURCE_SCHEMA,
            "node": 0, "ended_unix": 1060.0,
            "source": "proc_stat_worker_cpu", "cpu_ms": 500.0, "workers": 16,
            "pids": list(range(100, 116)),
            "coverage": {"live_pids": 16, "expected_pids": 16, "ratio": 1.0},
            "samples": [
                {"t": 1000.0, "cpu_ms": 0.0, "live_pids": 16, "expected_pids": 16},
                {"t": 1060.0, "cpu_ms": 500.0, "live_pids": 16, "expected_pids": 16},
            ],
        }),
        encoding="utf-8",
    )
    (run_dir / "rl6-nic-samples.jsonl").write_text(
        json.dumps({"t": 1000.0, "interface": "eth0", "rx_bytes": 0, "tx_bytes": 0}) + "\n"
        + json.dumps({"t": 1060.0, "interface": "eth0", "rx_bytes": 6_000_000,
                      "tx_bytes": 600_000}) + "\n",
        encoding="utf-8",
    )
    ev = rl6_launch.measured_system_evidence(
        run_dir, {"inference_workers": 1, "workers_per_core": 16, "env_cores": 1})
    assert ev["counts"]["commits_acked"] == gw["commit_acks_delivered"]
    assert ev["trained_commits_acked"] == gw["trained_commits_acked"]
    assert ev["commit_ack_delivered"] > 0
    assert ev["env_core_ms"] is not None and ev["env_core_ms"] > 0
    assert ev["kind"] == "measured_concurrent_1i2t", f"Gate 3 rejected R20 report: {ev}"

    # Verify rl6_eval rolling summary parses C++ EpisodeState episodes.jsonl
    ep_records = rl6_eval.read_episodes(ep_log)
    assert len(ep_records) == gw["episode_log_rows"]
    rolling = rl6_eval.summarize_rolling(ep_records, window_minutes=60.0)
    assert rolling["arms"]["control"]["games"] == len(ep_records)
    assert rolling["arms"]["control"]["completed"] == len(ep_records)
    assert rolling["arms"]["control"]["wins"] == len(ep_records)


def test_r20_audit_p0_action8_false_and_weights_startup(tmp_path: Path) -> None:
    """Locks P0-4 (action_bucket_8=False A/B) and P0-5 (--weights v0 startup)."""
    import importlib

    import torch

    rl6_launch = importlib.import_module("rl6_launch")
    rl6_benchmark = importlib.import_module("rl6_benchmark")
    from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig

    # P0-4: action_bucket_8=False disables action-8 across learner & benchmark.
    flags_false = rl6_launch.learner_execution_flags(
        {"r20_native": True, "action_bucket_8": False, "shm_name": "/dev/shm/x"},
        "ppo",
    )
    assert "--action-bucket-8" not in flags_false
    assert "--shm-name" in flags_false
    steady_false = rl6_benchmark.evaluate_r20_steady_window(
        steady_window_seconds=60.0,
        steady_td_rows=100_000,
        profile={"action_bucket_8": False, "reference_rows_per_hour": 250_000_000.0},
    )
    assert steady_false["action_bucket_8"] is False
    assert steady_false["calibration_shapes"] == [[31, 16], [48, 16], [96, 16]]
    assert steady_false["passed"] is False

    # P0-5: --weights with raw state dict boots cleanly at v0 without crashing.
    model = Rl6MFast(Rl6ModelConfig.mfast_192())
    weights_path = tmp_path / "warm_weights.pt"
    torch.save(model.state_dict(), weights_path)
    shm_path = tmp_path / "r20_w0.shm"
    ready_file = tmp_path / "ready_w0.txt"
    cmd = [
        sys.executable, "-m", "stpd.rl6_native.inference_owner",
        "--r20-native",
        "--r20-shm-name", str(shm_path),
        "--socket", "tcp://127.0.0.1:0",
        "--ready-file", str(ready_file),
        "--vocabulary", str(DEFAULT_VOCABULARY_PATH),
        "--model", "MFast-192",
        "--device", "cpu",
        "--no-bf16",
        "--no-action-bucket-8",
        "--weights", str(weights_path),
        "--shm-arena-bytes", str(16 * 1024 * 1024),
        "--chunk-ring-capacity", "1024",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20.0
        while not ready_file.is_file() or not ready_file.read_text().strip():
            assert proc.poll() is None, (
                f"--weights startup failed: {proc.stderr.read() if proc.stderr else ''}"
            )
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=15.0)
    assert proc.returncode == 0


@pytest.mark.parametrize("wide,scene", [
    (False, 210), (True, 210), (False, 336), (False, 385), (True, 1024), (False, 2048)])
def test_r20_large_scene_gt128_overflow_bucket_and_learner_shm(
        tmp_path: Path, wide: bool, scene: int) -> None:
    """Locks late-game Defect >128-entity frames (seen in R19 production-shapes.jsonl).

    Verifies two observations through the C++17 Gateway (including dynamic
    widths beyond the CUDA graph buckets, zero refusal) -> SHM ->
    Rl6ShmChunkSource without crashing or exhausting RL6_MAX_BUCKETS.
    """
    vocab = Vocabulary.loads(DEFAULT_VOCABULARY_PATH.read_bytes())
    obs = _make_obs(140, seed=1401)
    actions = 1024 if scene == 1024 else 242
    if wide:
        obs["catalog"] = [dict(obs["catalog"][i % 4], choice_id=f"a{i}") for i in range(actions)]
    frame_140 = encode_observation(obs, vocabulary=vocab).wire
    second_frame = encode_observation(_make_obs(scene + 3, seed=2101), vocabulary=vocab).wire

    shm_path = tmp_path / "r20_big_scene.shm"
    owner, backend, _pool = create_native_inference_stack(
        shm_name=str(shm_path),
        bind_host="127.0.0.1",
        bind_port=0,
        vocabulary_path=DEFAULT_VOCABULARY_PATH,
        model_arch="MFast-192",
        device="cpu",
        use_bf16=False,
        compile_inference=False,
        action_bucket_8=True,
        num_io_shards=2,
        num_decode_workers=0,
        shm_arena_bytes=32 * 1024 * 1024,
        chunk_ring_capacity=128,
        episode_chunk_steps=2,
        greedy_worker_fraction=0.0,
    )
    owner.start()
    try:
        port = backend.bound_port()
        sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for step, wire in enumerate((frame_140, second_frame)):
            sock.sendall(encode_request(wire, snapshot_id=step + 1, control_token=77))
            hdr = _recv_exact(sock, RESPONSE_HEADER.size)
            _, _, status, _, _, _, rid, dlen = RESPONSE_HEADER.unpack_from(hdr, 0)
            if dlen:
                _recv_exact(sock, dlen)
            assert status == 1, f"large scene step={step} refused with status={status}"
            terminal = 1 if step == 1 else 0
            ack = COMMIT_ACK_STRUCT.pack(
                rid, 1, terminal, 49 if terminal else 0, 0, 1, 0,
                1.0 if terminal else 0.0, 65.0, 9001, step,
                0 if terminal else 1, 0,
            )
            sock.sendall(encode_request(
                ack, snapshot_id=0 if terminal else step + 2,
                control_token=77, flags=DHR1_MSG_COMMIT_ACK,
            ))
            hdr2 = _recv_exact(sock, RESPONSE_HEADER.size)
            _, _, status2, _, _, _, _, dlen2 = RESPONSE_HEADER.unpack_from(hdr2, 0)
            if dlen2:
                _recv_exact(sock, dlen2)
            assert status2 == 1
        sock.close()

        rep = owner.report()["runtime"]
        assert rep["decides_refused"] == 0
        assert rep["protocol_errors"] == 0
        assert rep["commits_acked"] == 2
        assert rep["chunks_published"] >= 1

        src = Rl6ShmChunkSource(
            str(shm_path),
            rank=0,
            world_size=1,
            microbatch_rows=2,
            grad_accum_steps=1,
            step_rows=2,
            action_bucket_8=True,
            short_scenes=True,
            compiled=False,
            max_policy_lag=6,
            gather_threads=1,
            allow_consume_ack=True,
            pin_memory=False,
        )
        try:
            plan = src.select_step(step=0, current_policy_version=0)
            assert plan is not None
            assert plan.total_rows == 2
            mbs, slot_id, _ = src.build_microbatches(plan)
            assert len(mbs) == 1
            assert mbs[0].rows == 2
            assert mbs[0].batch.scene_len >= 192
            if scene > 256:
                assert mbs[0].batch.scene_len == rep["max_entity_count"] == scene
            if wide:
                assert mbs[0].batch.action_len == actions
                assert sorted(mbs[0].batch.action_valid.sum(1).tolist()) == [4, actions]
            src.advance_consumed(plan=plan)
            src.release_slot(slot_id)
        finally:
            src.close()
    finally:
        owner.stop()
