"""Unit pins for the CommitAck hot-path clean-ups."""
from __future__ import annotations

import time

import numpy as np
import torch

from stpd.p1.rl6_inference import (
    Rl6InferenceRuntime,
    _PendingCommit,
    _PendingRow,
)
from stpd.p1.v3.transport import CommitAckView


def _runtime() -> Rl6InferenceRuntime:
    return Rl6InferenceRuntime("mfast-192", device="cpu",
                               require_commit_ack=True, start=False)


def _row(index: int) -> _PendingRow:
    return _PendingRow(
        frame=b"x" * (16 + index), snapshot_id=index + 1,
        control_token=index + 1, episode_id=f"e{index}", step_index=index,
        terminal=False, reward=0.0, outcome_class=None, future=None,
        draft={"row": index}, connection_id=index + 1)


def test_one_pending_lock_expiry_and_clock_per_whole_batch(monkeypatch) -> None:
    runtime = _runtime()
    try:
        calls: list[str] = []
        original_expire = runtime._expire_pending_locked

        def expire(now: float) -> None:
            calls.append("expire")
            original_expire(now)

        runtime._expire_pending_locked = expire  # type: ignore[method-assign]
        ticks = 0
        original_clock = time.monotonic

        def clock() -> float:
            nonlocal ticks
            ticks += 1
            return original_clock()

        import stpd.p1.rl6_inference as module

        monkeypatch.setattr(module.time, "monotonic", clock)
        rows = [_row(index) for index in range(64)]
        runtime._remember_pending_batch(list(range(1, 65)), rows)
        assert calls == ["expire"]
        assert ticks == 1
        assert len(runtime._pending_commits) == 64
        assert runtime._pending_bytes == sum(len(row.frame) for row in rows)
    finally:
        runtime.close()


def test_batch_pending_capacity_keeps_newest_receipts() -> None:
    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=True,
        max_pending_commits=2, start=False)
    try:
        rows = [_row(index) for index in range(4)]
        runtime._remember_pending_batch([1, 2, 3, 4], rows)
        assert list(runtime._pending_commits) == [3, 4]
        assert runtime._pending_bytes == sum(len(row.frame) for row in rows[-2:])
        assert runtime._stats["commits_expired"] == 2
    finally:
        runtime.close()


def test_reward_table_correction_uses_numpy_and_no_torch_tensor(monkeypatch) -> None:
    runtime = _runtime()
    try:
        probs = np.linspace(0.01, 0.02, 53)
        probs = probs / probs.sum()
        draft = {
            "outcome_probs": probs, "ascension": 0, "policy_version": 0,
            "step_index": 0, "terminal": True, "value": 0.0,
            "episode_id": "e", "trajectory_id": "e", "snapshot_id": 1,
            "next_snapshot_id": 2,
        }
        entry = _PendingCommit(
            frame=b"x" * 16, draft=draft, episode_id="e", step_index=0,
            snapshot_id=1, control_token=1, created=time.monotonic(),
            connection_id=0)
        runtime._pending_commits[9] = entry
        runtime._pending_bytes = len(entry.frame)

        def forbidden(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("acknowledge_commit built a torch tensor")

        monkeypatch.setattr(torch, "as_tensor", forbidden)
        runtime.acknowledge_commit(CommitAckView(
            receipt_id=9, commit_status=1, terminal=True, outcome_class=0,
            ascension=1, combat=False, reward=0.0, hp_target=70.0,
            episode_id=1, step_index=0))
        expected = float(np.dot(probs, runtime._reward_table_np[1]))
        assert draft["value"] == expected
    finally:
        runtime.close()
