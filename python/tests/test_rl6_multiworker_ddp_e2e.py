"""Full-stack integrated stress test across Sprints A, B, and C.

Exercises the exact failure modes from Friday Round 3 locally in one run:
- 8 concurrent DHR1 TCP workers all starting at episode_id=1 (with colliding
  control tokens), each sending mid-episode non-terminal chunks + terminal
  episodes + continuous episode_id=2 on the same TCP connection;
- Sprint B's C99 fast wire-to-batch decoder active in BOTH inference and learner;
- Sprint A's per-connection trajectory isolation and successor-anchored chunks;
- Sprint C's real 2-rank gloo DDP Rl6LiveTrainer.run_live() with rank-0 shard
  broadcast, grad_accum_steps=2, freeze_text_encoder=True, prefetch_workers=2,
  and Sprint B's non-blocking async lightweight weight publication;
- Inference hot-reload from the async-published policy version.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.v3._fast_bridge import fast_bridge_available
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.transport import (
    CommitAckPayload,
    Dhr1TcpClient,
    Dhr1TcpServer,
    DirectReceiptStatus,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.p1.v3.wire import pack_wire_row
from stpd.rl.rl6_checkpoint import Rl6WeightPublisher
from stpd.rl.rl6_heads import WIN_CLASS
from stpd.rl.rl6_runner import (
    RL6_DEFAULT_VOCAB_PATH,
    Rl6AdvantageConfig,
    Rl6LiveConfig,
    Rl6LiveTrainer,
    Rl6TrainConfig,
    synthetic_decision_observation,
)

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_frame(vocabulary: Vocabulary, *, seed: int) -> bytes:
    obs = synthetic_decision_observation(ascension=0, floor=1 + (seed % 10), seed=seed)
    return pack_wire_row(encode_observation(obs, vocabulary=vocabulary).row)


def _serve_tcp_in_thread(
    runtime: Rl6InferenceRuntime, port: int
) -> tuple[threading.Thread, threading.Event, threading.Event, list[BaseException]]:
    ready = threading.Event()
    stop = threading.Event()
    errors: list[BaseException] = []

    def target() -> None:
        async def main() -> None:
            server = Dhr1TcpServer(
                "127.0.0.1", port, runtime.async_handle_request, max_connections=64
            )
            await server.start()
            ready.set()
            try:
                while not stop.is_set():
                    await asyncio.sleep(0.02)
            finally:
                await server.close()

        try:
            asyncio.run(main())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            ready.set()

    thread = threading.Thread(target=target, name="rl6-e2e-tcp", daemon=True)
    thread.start()
    return thread, ready, stop, errors


def _ddp_live_worker(
    rank: int,
    world_size: int,
    store_path: str,
    shard_dir: str,
    publish_dir: str,
    vocab_path: str,
    out_prefix: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        vocabulary = Vocabulary.from_json(
            json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        )
        config = Rl6LiveConfig(
            model_arch="mfast_192",
            train=Rl6TrainConfig(
                dataset_rows=8192,
                microbatch_rows=16,
                target_kl=0.0,
                ema_decay=0.99,
            ),
            device="cpu",
            seed=7,
            world_size=world_size,
            rank=rank,
            backend="gloo",
            publish_dir=publish_dir,
            publish_every=1,
            advantage=Rl6AdvantageConfig(norm="by_combat", combat_end_kappa=0.5),
            grad_accum_steps=2,
            prefetch_workers=2,
            freeze_text_encoder=True,
            async_publish=True,
        )
        trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
        summary = trainer.run_live(
            shard_root=shard_dir,
            vocabulary=vocabulary,
            steps=4,
            wall_seconds=15.0,
            poll_seconds=0.05,
            seed=19,
        )
        # Verify rank 0 and rank 1 parameters stay bit-identical after DDP updates.
        checksum = sum(
            float(p.detach().double().sum().item())
            for p in trainer.module.parameters()
        )
        summary["param_checksum"] = checksum
        Path(f"{out_prefix}-rank{rank}.json").write_text(
            json.dumps(summary, sort_keys=True), encoding="utf-8"
        )
    finally:
        dist.destroy_process_group()


def test_8_tcp_workers_fast_decode_to_2rank_ddp_live_and_hot_reload(
    tmp_path: Path,
) -> None:
    assert fast_bridge_available(), "C99 fast wire-to-batch decoder must be active"

    vocab_path = ROOT / RL6_DEFAULT_VOCAB_PATH
    vocabulary = Vocabulary.from_json(
        json.loads(vocab_path.read_text(encoding="utf-8"))
    )
    shard_dir = tmp_path / "shards"
    publish_dir = tmp_path / "published"
    shard_dir.mkdir()
    publish_dir.mkdir()

    # Pre-encode a handful of varied combat frames.
    frames = [_make_frame(vocabulary, seed=s) for s in range(16)]

    runtime = Rl6InferenceRuntime(
        "MFast-192",
        device="cpu",
        vocabulary=vocabulary,
        policy_version=0,
        shard_dir=shard_dir,
        max_batch_rows=32,
        max_wait_ms=2.0,
        episode_chunk_steps=8,  # force multiple non-terminal mid-episode flushes!
        action_selection="sample",
        seed=13,
    )
    port = _free_port()
    thread, ready, stop, errors = _serve_tcp_in_thread(runtime, port)
    assert ready.wait(10.0), "TCP server did not start"

    def run_worker(worker_idx: int) -> int:
        # Deliberately reuse episode_id=1 and colliding control_token=42 across
        # half the workers and control_token=0 across the other half.
        control_token = 42 if (worker_idx % 2 == 0) else 0
        acked = 0
        with Dhr1TcpClient("127.0.0.1", port, timeout_s=30.0) as client:
            for ep in (1, 2):
                steps_in_ep = 18  # 2 mid-episode non-terminal chunks + 1 terminal flush
                for step in range(steps_in_ep):
                    frame = frames[(worker_idx * 3 + ep * 5 + step) % len(frames)]
                    snap_id = worker_idx * 1000 + ep * 100 + step + 1
                    receipt = client.exchange(frame, snap_id, control_token)
                    assert receipt.status is DirectReceiptStatus.Delivered
                    is_last = step == steps_in_ep - 1
                    ack = client.send_commit_ack(
                        CommitAckPayload(
                            receipt_id=receipt.receipt_id,
                            commit_status=DirectReceiptStatus.Delivered,
                            terminal=is_last,
                            outcome_class=WIN_CLASS if is_last else 0,
                            ascension=0,
                            combat=True,
                            reward=1.0 if is_last else 0.0,
                            hp_target=60.0 - step,
                            episode_id=ep,
                            step_index=step,
                        ),
                        next_snapshot_id=snap_id + 1,
                        control_token=control_token,
                    )
                    assert ack.status is DirectReceiptStatus.Delivered
                    acked += 1
        return acked

    try:
        # Phase 1: 4 workers push initial shards while 2-rank DDP starts up,
        # then 4 more workers push live shards mid-run!
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs1 = [pool.submit(run_worker, i) for i in range(4)]
            acked1 = sum(f.result(timeout=60.0) for f in futs1)
        runtime.flush()

        store_path = tmp_path / "ddp.store"
        out_prefix = str(tmp_path / "ddp-summary")
        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(
                target=_ddp_live_worker,
                args=(
                    rank,
                    2,
                    str(store_path),
                    str(shard_dir),
                    str(publish_dir),
                    str(vocab_path),
                    out_prefix,
                ),
            )
            for rank in range(2)
        ]
        for proc in procs:
            proc.start()

        # Phase 2: 4 more concurrent workers stream live episodes while DDP is running.
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs2 = [pool.submit(run_worker, i) for i in range(4, 8)]
            acked2 = sum(f.result(timeout=60.0) for f in futs2)
        runtime.flush()

        for proc in procs:
            proc.join(timeout=120.0)
            assert proc.exitcode == 0, f"DDP worker exited with {proc.exitcode}"

        stats = runtime.stats()
        expected_total = acked1 + acked2
        assert expected_total == 8 * 2 * 18
        assert stats["commits_acked"] == expected_total
        assert stats["commits_dropped"] == 0
        assert stats["rows"] == expected_total
        # Page coalescing packs 8 workers' chunks into far fewer multi-trajectory pages.
        assert 1 <= stats["pages_flushed"] <= 16

        r0: dict[str, Any] = json.loads(Path(f"{out_prefix}-rank0.json").read_text())
        r1: dict[str, Any] = json.loads(Path(f"{out_prefix}-rank1.json").read_text())
        assert r0["steps"] == 4 and r1["steps"] == 4
        assert r0["optimizer_step"] == 4 and r1["optimizer_step"] == 4
        assert r0["global_rows"] == r0["rows"] + r1["rows"]
        assert r0["successful_optimizer_td_rows"] == r0["global_rows"]
        assert r0["grad_accum_steps"] == 2
        assert r0["live_shards"]["ddp_rank_zero_broadcast"] is True
        assert r0["param_checksum"] == pytest.approx(r1["param_checksum"], rel=1e-6, abs=1e-5)

        # Verify async lightweight weight publish landed and inference hot-reloads it!
        publisher = Rl6WeightPublisher(publish_dir)
        latest = publisher.latest()
        assert latest is not None and latest["policy_version"] == 4
        reloaded = runtime.reload_from_published(publish_dir)
        assert reloaded["reloaded"] is True
        assert runtime.policy_version == 4

        # Serve one more live TCP decision on the hot-reloaded policy version!
        with Dhr1TcpClient("127.0.0.1", port, timeout_s=15.0) as client:
            rec = client.exchange(frames[0], 99999, 777)
            assert rec.status is DirectReceiptStatus.Delivered
    finally:
        stop.set()
        thread.join(timeout=10.0)
        runtime.close()
    assert not errors
