"""Async lightweight RL6 weight publication and weights-only checkpoint tests."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch

from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl import rl6_checkpoint
from stpd.rl.rl6_checkpoint import (
    Rl6CheckpointError,
    Rl6Contract,
    Rl6WeightPublisher,
    decode_checkpoint,
    encode_weights_checkpoint,
)


def _runtime() -> Rl6InferenceRuntime:
    return Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=Vocabulary.empty(),
        action_selection="greedy", start=False)


def _model_state(runtime: Rl6InferenceRuntime) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone()
            for name, tensor in runtime.model.state_dict().items()}


def test_weights_only_checkpoint_roundtrip_has_no_ema_or_optimizer():
    state = {
        "entity_def.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "head.weight": torch.full((2, 4), 0.25),
    }
    raw = encode_weights_checkpoint(
        model_state=state, model_arch="mfast_256", policy_version=7,
        optimizer_step=3, total_rows=99, metrics={"loss": 1.5})
    checkpoint = decode_checkpoint(raw)
    assert checkpoint.policy_version == 7
    assert checkpoint.optimizer_step == 3
    assert checkpoint.total_rows == 99
    assert checkpoint.model_arch == "mfast_256"
    assert checkpoint.metrics == {"loss": 1.5}
    assert checkpoint.optimizer_state == {}
    assert set(checkpoint.model_state) == set(state)
    # The EMA slot aliases the model tensors: no duplicate payload, but the
    # existing reload API (which can ask for EMA) stays usable.
    assert checkpoint.ema_state is checkpoint.model_state
    assert all(torch.equal(checkpoint.model_state[name], state[name])
               for name in state)

    with pytest.raises(Rl6CheckpointError, match="missing_model_state"):
        encode_weights_checkpoint(model_state={}, model_arch="mfast_256",
                                  policy_version=1, optimizer_step=0,
                                  total_rows=0)
    bad = {"x": torch.tensor([float("inf")])}
    with pytest.raises(Rl6CheckpointError, match="non_finite"):
        encode_weights_checkpoint(model_state=bad, model_arch="mfast_256",
                                  policy_version=1, optimizer_step=0,
                                  total_rows=0)


def test_async_publish_returns_fast_and_reloads_exact_weights(tmp_path: Path):
    runtime = _runtime()
    try:
        state = _model_state(runtime)
        contract = runtime._checkpoint_contract()
        publisher = Rl6WeightPublisher(tmp_path / "published",
                                       expected_contract=contract)
        start = time.perf_counter()
        publisher.publish_weights_async(
            policy_version=2, optimizer_step=2, total_rows=16,
            model_state=state, metrics={"loss": 0.125}, contract=contract)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert elapsed_ms < 20.0, elapsed_ms
        publisher.flush_async(30.0)
        latest = publisher.latest()
        assert latest is not None
        assert latest["schema"] == rl6_checkpoint.RL6_LATEST_SCHEMA
        assert latest["policy_version"] == 2
        assert latest["milestone"] is False
        assert latest["checkpoint"].endswith("/checkpoint.safetensors")
        assert latest["metrics"] == {"loss": 0.125}
        assert (publisher.root / latest["checkpoint"]).is_file()

        loaded = publisher.load_latest(expected=contract)
        assert loaded is not None and loaded.policy_version == 2
        assert loaded.optimizer_state == {}
        for name, tensor in state.items():
            assert torch.equal(loaded.model_state[name], tensor), name

        report = runtime.reload_from_published(publisher.root)
        assert report["reloaded"] is True
        assert report["policy_version"] == 2
        assert report["checkpoint_policy_version"] == 2
        installed = runtime.model.state_dict()
        for name, tensor in state.items():
            assert torch.equal(installed[name], tensor), name
        publisher.close()
    finally:
        runtime.close()


def test_async_publish_coalesces_superseded_jobs(tmp_path: Path,
                                                 monkeypatch):
    publisher = Rl6WeightPublisher(tmp_path / "published")
    original = rl6_checkpoint.encode_weights_checkpoint
    encoded: list[int] = []

    def slow_encode(**kwargs):
        encoded.append(int(kwargs["policy_version"]))
        time.sleep(0.02)
        return original(**kwargs)

    monkeypatch.setattr(rl6_checkpoint, "encode_weights_checkpoint", slow_encode)
    state = {"x": torch.zeros(4)}
    for version in range(1, 6):
        publisher.publish_weights_async(
            policy_version=version, optimizer_step=version, total_rows=version,
            model_state=state, metrics={})
    publisher.flush_async(30.0)
    latest = publisher.latest()
    assert latest is not None and latest["policy_version"] == 5
    # The writer never had to serialize every intermediate version.
    assert len(encoded) < 5
    assert 5 in encoded
    publisher.close()


def test_async_publish_error_is_fail_closed_on_next_publish_and_flush(
        tmp_path: Path, monkeypatch):
    publisher = Rl6WeightPublisher(tmp_path / "published")

    def failing_encode(**_kwargs):
        raise Rl6CheckpointError("rl6_injected_write_failure")

    monkeypatch.setattr(rl6_checkpoint, "encode_weights_checkpoint",
                        failing_encode)
    publisher.publish_weights_async(
        policy_version=1, optimizer_step=1, total_rows=1,
        model_state={"x": torch.zeros(2)}, metrics={})
    with pytest.raises(Rl6CheckpointError, match="rl6_async_publish_failed"):
        publisher.flush_async(30.0)
    with pytest.raises(Rl6CheckpointError, match="rl6_async_publish_failed"):
        publisher.publish_weights_async(
            policy_version=2, optimizer_step=2, total_rows=2,
            model_state={"x": torch.zeros(2)}, metrics={})
    with pytest.raises(Rl6CheckpointError, match="rl6_async_publish_failed"):
        publisher.close()
    # No partial version or pointer escaped the failed write.
    assert publisher.latest() is None


def test_async_publish_rejects_contract_and_version_violations(tmp_path: Path):
    publisher = Rl6WeightPublisher(
        tmp_path / "published",
        expected_contract=Rl6Contract(model_arch="mfast_192",
                                      vocab_digest="a" * 64))
    state = {"x": torch.zeros(2)}
    with pytest.raises(Rl6CheckpointError, match="vocab_digest"):
        publisher.publish_weights_async(
            policy_version=1, optimizer_step=1, total_rows=1, model_state=state,
            contract=Rl6Contract(model_arch="mfast_192", vocab_digest="b" * 64))
    with pytest.raises(Rl6CheckpointError, match="invalid_policy_version"):
        publisher.publish_weights_async(
            policy_version=-1, optimizer_step=1, total_rows=1, model_state=state)
    publisher.publish_weights_async(
        policy_version=1, optimizer_step=1, total_rows=1, model_state=state,
        contract=Rl6Contract(model_arch="mfast_192", vocab_digest="a" * 64))
    publisher.flush_async(30.0)
    with pytest.raises(Rl6CheckpointError, match="already_published"):
        publisher.publish_weights_async(
            policy_version=1, optimizer_step=1, total_rows=1, model_state=state,
            contract=Rl6Contract(model_arch="mfast_192", vocab_digest="a" * 64))
    publisher.close()
