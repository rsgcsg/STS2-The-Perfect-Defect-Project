"""Multi-worker ``DHR1`` TCP isolation and successor-anchored shard tests.

Every synthetic C# worker starts its native ``episode_id`` at ``1`` and may
send ``control_token=0`` (or a colliding token).  These tests drive eight real
TCP connections concurrently through :class:`Dhr1TcpServer` and prove that:

* the connection-scoped trajectory id keeps all 400 CommitAck rows;
* every non-terminal page tail is anchored by the real next-step row;
* the assembled shards load under ``Rl6ShardDataset(require_committed=True)``
  without a single ``rl6_bootstrap_requires_successor`` error;
* a forced ``flush()``/``close()`` emits ``N-1`` anchored rows and drops the
  lone unanchored tail instead of writing a self-bootstrapped shard.
"""
from __future__ import annotations

import asyncio
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.transport import (
    CommitAckPayload,
    Dhr1TcpClient,
    Dhr1TcpServer,
    DirectReceiptStatus,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_runner import Rl6ShardDataset
from test_p1_v3_contract import (
    combat_observation,
    event_observation,
    map_observation,
    select_observation,
    shop_observation,
)

ROOT = Path(__file__).resolve().parents[2]
VOCAB_FILE = ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_v1.json"
WORKERS = 8
EPISODES = (1, 2)
STEPS = 25
CHUNK_STEPS = 8


@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_FILE.read_bytes())


@pytest.fixture(scope="module")
def frames(vocabulary: Vocabulary) -> list[bytes]:
    observations = (
        combat_observation(),
        shop_observation(),
        event_observation(),
        select_observation(),
        map_observation(),
    )
    return [encode_observation(value, vocabulary=vocabulary).wire
            for value in observations]


def _runtime(tmp_path: Path, vocabulary: Vocabulary, *,
             state_dict: dict[str, torch.Tensor] | None = None,
             chunk_steps: int = CHUNK_STEPS) -> Rl6InferenceRuntime:
    return Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        shard_dir=tmp_path / "shards", state_dict=state_dict,
        require_commit_ack=True, episode_chunk_steps=chunk_steps,
        max_batch_rows=64, max_wait_ms=2.0, shard_fsync=False)


def _varied_state_dict() -> dict[str, torch.Tensor]:
    """A deterministic non-uniform outcome head for synthetic row fixtures.

    The fresh ``rl6_model`` initializes its final outcome layer to zero, so
    every observation would produce the same uniform distribution.  A real
    trained checkpoint is not constant; perturbing only that output layer keeps
    this test focused on successor anchoring instead of the runner's
    distribution-based self-bootstrap heuristic.
    """
    model = Rl6MFast(Rl6ModelConfig.mfast_192())
    state = {name: value.detach().cpu().clone()
             for name, value in model.state_dict().items()}
    generator = torch.Generator().manual_seed(7)
    weight = state["outcome_hp.outcome.mlp.4.weight"]
    bias = state["outcome_hp.outcome.mlp.4.bias"]
    weight.copy_(torch.randn(weight.shape, generator=generator) * 0.1)
    bias.copy_(torch.randn(bias.shape, generator=generator) * 0.1)
    return state


def _ack(receipt: object, *, episode: int, step: int, token: int) -> CommitAckPayload:
    return CommitAckPayload(
        receipt_id=receipt.receipt_id,  # type: ignore[attr-defined]
        commit_status=DirectReceiptStatus.Delivered,
        terminal=step == STEPS - 1,
        outcome_class=0,
        ascension=0,
        combat=False,
        reward=1.0 if step == STEPS - 1 else 0.0,
        hp_target=1.0,
        episode_id=episode,
        step_index=step,
    )


class _TcpServerThread:
    """Run one real ``Dhr1TcpServer`` on its own event loop/thread."""

    def __init__(self, runtime: Rl6InferenceRuntime, *,
                 max_connections: int = 64) -> None:
        self.runtime = runtime
        self.max_connections = max_connections
        self.port = 0
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="rl6-test-tcp-server")

    def start(self) -> int:
        self._thread.start()
        if not self._ready.wait(timeout=60.0):
            raise TimeoutError("DHR1 TCP test server did not start")
        if self._error is not None:
            raise self._error
        return self.port

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def serve() -> None:
            server = Dhr1TcpServer(
                "127.0.0.1", 0, self.runtime.async_handle_request,
                max_connections=self.max_connections)
            await server.start()
            self.port = int(server.bound_port or 0)
            self._ready.set()
            try:
                while not self._stop.is_set():
                    await asyncio.sleep(0.02)
            finally:
                await server.close()

        try:
            loop.run_until_complete(serve())
        except BaseException as error:  # noqa: BLE001 - surface to the test thread
            self._error = error
        finally:
            if not self._ready.is_set():
                self._ready.set()
            loop.run_until_complete(loop.shutdown_default_executor())
            loop.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=30.0)
        if self._thread.is_alive():  # pragma: no cover - teardown guard
            raise TimeoutError("DHR1 TCP test server did not stop")


def _worker(port: int, token: int, frames: list[bytes],
            barrier: threading.Barrier, errors: list[BaseException]) -> None:
    try:
        with Dhr1TcpClient("127.0.0.1", port, timeout_s=120.0) as client:
            # Keep all eight connections in flight at the same time, so the
            # server must assign distinct connection ids concurrently.
            barrier.wait(timeout=60.0)
            for episode in EPISODES:
                for step in range(STEPS):
                    snapshot_id = episode * 1000 + step + 1
                    receipt = client.exchange(frames[step % len(frames)],
                                              snapshot_id, token)
                    assert receipt.status is DirectReceiptStatus.Delivered, \
                        receipt.detail
                    ack = _ack(receipt, episode=episode, step=step, token=token)
                    acked = client.send_commit_ack(
                        ack, next_snapshot_id=snapshot_id + 1,
                        control_token=token)
                    assert acked.status is DirectReceiptStatus.Delivered, \
                        acked.detail
    except BaseException as error:  # noqa: BLE001 - reported by the test
        errors.append(error)


def _sidecars(shards: Path) -> list[dict]:
    return [json.loads(path.read_text())
            for path in sorted(shards.glob("*.rollout.json"))]


def _rows_by_trajectory(sidecars: list[dict]) -> dict[str, dict[int, dict]]:
    grouped: dict[str, dict[int, dict]] = {}
    for sidecar in sidecars:
        for row in sidecar["rows"]:
            grouped.setdefault(row["trajectory_id"], {})[row["step_index"]] = row
    return grouped


@pytest.mark.parametrize("control_token", [0, 42])
def test_eight_tcp_workers_keep_episode_scopes_and_true_successors(
        tmp_path: Path, vocabulary: Vocabulary, frames: list[bytes],
        control_token: int) -> None:
    runtime = _runtime(tmp_path, vocabulary)
    server = _TcpServerThread(runtime, max_connections=128)
    port = server.start()
    errors: list[BaseException] = []
    barrier = threading.Barrier(WORKERS)
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(_worker, port, control_token, frames,
                                   barrier, errors)
                       for _ in range(WORKERS)]
            for future in futures:
                future.result(timeout=180.0)
        assert errors == []
        stats = runtime.flush()
        expected_total = WORKERS * len(EPISODES) * STEPS
        assert stats["commits_acked"] == expected_total
        assert stats["commits_dropped"] == 0
        assert stats["rows"] == expected_total
        assert stats["unanchored_tail_rows_dropped"] == 0

        shards = tmp_path / "shards"
        sidecars = _sidecars(shards)
        assert sidecars
        assert sum(sidecar["row_count"] for sidecar in sidecars) == expected_total
        # 8 workers x 2 native episodes, all uniquely scoped by connection.
        grouped = _rows_by_trajectory(sidecars)
        assert len(grouped) == WORKERS * len(EPISODES)
        prefix_episodes: dict[str, set[int]] = {}
        for trajectory in grouped:
            assert trajectory.startswith("c")
            prefix, episode = trajectory.split("-ep", 1)
            assert len(prefix) == 9 and len(episode) == 16
            prefix_episodes.setdefault(prefix, set()).add(int(episode, 16))
        assert len(prefix_episodes) == WORKERS
        assert all(episodes == {1, 2} for episodes in prefix_episodes.values())

        # Every non-terminal page tail carries the *next real row's*
        # distribution/value/snapshot, not its own.
        for sidecar in sidecars:
            assert sidecar["committed"] is True
            rows = sidecar["rows"]
            assert rows
            last = rows[-1]
            if last["terminal"]:
                assert last["boundary_probs"] is None
                assert last["bootstrap_value"] is None
                continue
            assert last["boundary_probs"] is not None
            assert last["bootstrap_value"] is not None
            successor = grouped[last["trajectory_id"]][last["step_index"] + 1]
            assert last["boundary_probs"] == successor["outcome_probs"]
            assert last["bootstrap_value"] == successor["value"]
            assert last["bootstrap_successor_snapshot_id"] == successor["snapshot_id"]
            assert last["next_snapshot_id"] == successor["snapshot_id"]

        # The real acceptance gate: every assembled trajectory is contiguous
        # and readable, with no rl6_bootstrap_requires_successor rejection.
        dataset = Rl6ShardDataset.from_directory(
            shards, vocabulary=vocabulary, require_committed=True)
        try:
            assert len(dataset.rows) == expected_total
        finally:
            dataset.close()
    finally:
        server.close()
        runtime.close()


@pytest.mark.parametrize("teardown", ["flush", "close"])
def test_forced_teardown_emits_n_minus_one_rows_and_drops_lone_tail(
        tmp_path: Path, vocabulary: Vocabulary, frames: list[bytes],
        teardown: str) -> None:
    runtime = _runtime(tmp_path, vocabulary, state_dict=_varied_state_dict())
    total_steps = 5
    try:
        for step in range(total_steps):
            decision = runtime.process(
                frames[step % len(frames)], snapshot_id=step + 1,
                control_token=0, connection_id=1,
                episode_id="worker-1", step_index=step)
            ack = CommitAckPayload(
                receipt_id=decision.receipt_id,
                commit_status=DirectReceiptStatus.Delivered,
                terminal=False, outcome_class=0, ascension=0, combat=False,
                reward=0.0, hp_target=1.0, episode_id=1, step_index=step)
            result = runtime.acknowledge_commit(
                ack, next_snapshot_id=step + 2, control_token=0,
                connection_id=1)
            assert result["committed"] is True

        stats = runtime.flush() if teardown == "flush" else runtime.close()
        assert stats["unanchored_tail_rows_dropped"] == 1
        shards = tmp_path / "shards"
        sidecars = _sidecars(shards)
        assert len(sidecars) == 1
        rows = sidecars[0]["rows"]
        assert [row["step_index"] for row in rows] == list(
            range(total_steps - 1))
        last = rows[-1]
        assert last["terminal"] is False
        assert last["boundary_probs"] is not None
        assert last["bootstrap_value"] is not None
        assert not torch.allclose(
            torch.tensor(last["boundary_probs"], dtype=torch.float64),
            torch.tensor(last["outcome_probs"], dtype=torch.float64),
            atol=1e-9, rtol=0.0)
        assert math.isfinite(float(last["bootstrap_value"]))

        dataset = Rl6ShardDataset.from_directory(
            shards, vocabulary=vocabulary, require_committed=True)
        try:
            assert len(dataset.rows) == total_steps - 1
        finally:
            dataset.close()
    finally:
        runtime.close()


def test_sixty_four_concurrent_tcp_workers_break_past_32_thread_cap(
        tmp_path: Path, vocabulary: Vocabulary, frames: list[bytes]) -> None:
    """Async Dhr1TcpServer + inline CommitAck must never cap batch size at 32."""
    workers = 64
    runtime = Rl6InferenceRuntime(
        model=Rl6ModelConfig.mfast_192(),
        device="cpu",
        vocabulary=vocabulary,
        shard_dir=tmp_path / "shards",
        require_commit_ack=True,
        use_cuda_graph=False,
        use_bf16=False,
        max_batch_rows=128,
        max_wait_ms=40.0,
        episode_chunk_steps=8,
        action_selection="sample",
        seed=17,
    )
    server = _TcpServerThread(runtime, max_connections=128)
    port = server.start()
    barrier = threading.Barrier(workers)
    errors: list[BaseException] = []

    def run_client(idx: int) -> None:
        try:
            with Dhr1TcpClient("127.0.0.1", port, timeout_s=120.0) as client:
                barrier.wait(timeout=60.0)
                receipt = client.exchange(frames[0], idx + 1, 0)
                assert receipt.status is DirectReceiptStatus.Delivered, receipt.detail
                ack = CommitAckPayload(
                    receipt_id=receipt.receipt_id,
                    commit_status=DirectReceiptStatus.Delivered,
                    terminal=True, outcome_class=49, ascension=0, combat=True,
                    reward=1.0, hp_target=70.0, episode_id=1, step_index=0)
                acked = client.send_commit_ack(
                    ack, next_snapshot_id=idx + 1000, control_token=0)
                assert acked.status is DirectReceiptStatus.Delivered, acked.detail
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_client, idx) for idx in range(workers)]
            for fut in futs:
                fut.result(timeout=120.0)
        assert errors == []
        stats = runtime.flush()
        assert stats["commits_acked"] == workers
        assert stats["commits_dropped"] == 0
        # All 64 concurrent workers must batch well above Python's 32-thread cap.
        assert stats["avg_batch_size"] > 32.0, stats
    finally:
        server.close()
        runtime.close()
