"""CPU scoring parity, SplitMix64 draws and the off-lock 256x53 benchmark.

The production hot path fetches raw scores/outcome logits/HP from the GPU and
then scores them with :meth:`Rl6InferenceRuntime._score_batch_cpu` on the
finalize thread.  These tests pin the NumPy path against the old torch formula
that lived inside the model lock, and against an independent scalar SplitMix64
implementation.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from stpd.p1.rl6_inference import (
    _PACKED_ACTION_OFFSET,
    _PACKED_HP_OFFSET,
    _PACKED_LOGP_OFFSET,
    _PACKED_VALUE_OFFSET,
    Rl6InferenceRuntime,
)
from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.rl.rl6_heads import OUTCOME_CLASSES, outcome_reward_table

_U64_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_RECEIPT = 0xD1B54A32D192ED03
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_UNIT = 1.0 / float(1 << 53)


def _scorer(*, temperature: float = 0.7,
            selection: str = "sample") -> Rl6InferenceRuntime:
    """A runtime shell with only the immutable scoring inputs populated."""
    runtime = object.__new__(Rl6InferenceRuntime)
    runtime.config = Rl6ModelConfig.mfast_192()
    runtime.temperature = temperature
    runtime.sampling_seed = 20261206
    runtime.action_selection = selection
    runtime.device = torch.device("cpu")
    runtime.max_batch_rows = 256
    runtime._raw_host = None
    runtime._raw_pack_calls = 0
    runtime._raw_device = None
    runtime._reward_table_np = np.asarray(
        outcome_reward_table(dtype=torch.float64), dtype=np.float64)
    return runtime


def _reference_scalar(seed: int, version: int, receipt_id: int) -> float:
    state = (seed + version * _GOLDEN + receipt_id * _RECEIPT) & _U64_MASK
    z = (state + _GOLDEN) & _U64_MASK
    z = ((z ^ (z >> 30)) * _MIX1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _MIX2) & _U64_MASK
    z ^= z >> 31
    return (z >> 11) * _UNIT


def _old_torch_scoring(scores: torch.Tensor, outcome_logits: torch.Tensor,
                       hp: torch.Tensor, *, valid: torch.Tensor,
                       ascension: torch.Tensor, temperature: float,
                       selection: str, greedy_rows: list[bool] | None,
                       receipt_ids: list[int],
                       uniforms: np.ndarray) -> dict[str, torch.Tensor]:
    """The exact old ``_score_and_fetch`` arithmetic, minus the D2H copy."""
    classes = OUTCOME_CLASSES
    logits = scores.float() / temperature
    logp = F.log_softmax(logits, dim=-1)
    greedy = [bool(value) for value in (greedy_rows or [])]
    if len(greedy) != logits.shape[0]:
        greedy = [selection == "greedy"] * logits.shape[0]
    if all(greedy):
        actions = logits.masked_fill(~valid, -torch.inf).argmax(-1)
    else:
        if selection == "greedy":
            sampled = logits.masked_fill(~valid, -torch.inf).argmax(-1)
        else:
            draws = torch.tensor(uniforms, dtype=torch.float32)
            cumulative = logp.exp().cumsum(-1)
            sampled = (cumulative < draws[:, None]).sum(-1).clamp(
                max=logits.shape[-1] - 1)
            last_legal = ((logits.shape[-1] - 1)
                          - valid.flip(1).to(torch.int8).argmax(1))
            sampled = torch.where(
                valid.gather(1, sampled[:, None]).squeeze(1), sampled, last_legal)
        if any(greedy):
            greedy_mask = torch.tensor(greedy, dtype=torch.bool)
            greedy_actions = logits.masked_fill(~valid, -torch.inf).argmax(-1)
            actions = torch.where(greedy_mask, greedy_actions, sampled)
        else:
            actions = sampled
    logp_selected = logp.gather(1, actions[:, None]).squeeze(1)
    probs = F.softmax(outcome_logits.float(), dim=-1)
    values = (probs * outcome_reward_table(dtype=torch.float32)[ascension]).sum(-1)
    packed = torch.empty((logits.shape[0], 2 * classes + 4), dtype=torch.float32)
    packed[:, :classes] = outcome_logits.float()
    packed[:, classes:2 * classes] = probs
    packed[:, 2 * classes + _PACKED_HP_OFFSET] = hp.float()
    packed[:, 2 * classes + _PACKED_VALUE_OFFSET] = values
    packed[:, 2 * classes + _PACKED_ACTION_OFFSET] = actions.float()
    packed[:, 2 * classes + _PACKED_LOGP_OFFSET] = logp_selected
    return {"packed": packed, "actions": actions, "logp": logp_selected,
            "probs": probs, "values": values}


def _make_batch(rows: int, action_len: int, *, seed: int = 7):
    torch.manual_seed(seed)
    scores = torch.randn(rows, action_len) * 0.5
    valid = torch.rand(rows, action_len) < 0.75
    valid[:, 0] = True
    # Keep illegal scores finite in this fixture: the old torch path did NOT
    # mask before log_softmax, so a mask-before-normalise regression must fail.
    outcome_logits = torch.randn(rows, OUTCOME_CLASSES) * 1.5
    unreachable = torch.rand(rows, OUTCOME_CLASSES) < 0.15
    unreachable[:, 0] = False
    outcome_logits = outcome_logits.masked_fill(unreachable, -torch.inf)
    hp = torch.randn(rows)
    ascension = torch.randint(0, 11, (rows,))
    batch = SimpleNamespace(action_valid=valid, ascension=ascension,
                            batch_size=rows, action_len=action_len)
    return scores, outcome_logits, hp, batch


def test_splitmix64_uniforms_are_vectorised_exact_and_scalar_identical(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _scorer()
    receipts = [0, 1, 2, 17, 12345, 2 ** 32, 2 ** 63, _U64_MASK]
    draws = runtime._uniforms_np(receipts, 7)
    assert draws.shape == (len(receipts),)
    assert np.array_equal(draws, runtime._uniforms_np(receipts, 7))
    for receipt_id, draw in zip(receipts, draws, strict=True):
        expected = _reference_scalar(runtime.sampling_seed, 7, receipt_id)
        assert float(draw) == expected
        assert runtime._uniform(receipt_id, 7) == float(draw)
        assert 0.0 <= float(draw) < 1.0
    assert runtime._uniform(17, 7) != runtime._uniform(17, 8)
    assert runtime._uniform(17, 7) != runtime._uniform(18, 7)
    alternate = _scorer()
    alternate.sampling_seed = 123456789
    assert alternate._uniform(17, 7) == _reference_scalar(123456789, 7, 17)
    assert alternate._uniform(17, 7) != runtime._uniform(17, 7)
    negative = _scorer()
    negative.sampling_seed = -1
    assert negative._uniform(17, 7) == _reference_scalar(-1, 7, 17)

    # The sampling draw is intentionally hashlib-free on the finalize hot path.
    def forbidden(*_args: object, **_kwargs: object) -> bytes:
        raise AssertionError("sampling draw called hashlib.sha256")

    import stpd.p1.rl6_inference as module
    monkeypatch.setattr(module.hashlib, "sha256", forbidden)
    assert runtime._uniform(99, 3) == _reference_scalar(
        runtime.sampling_seed, 3, 99)


@pytest.mark.parametrize("selection,greedy_rows", [
    ("sample", None),
    ("sample", [True, False] * 128),
    ("sample", [True] * 256),
    ("greedy", None),
])
def test_cpu_scoring_matches_old_torch_formula(
        selection: str, greedy_rows: list[bool] | None) -> None:
    runtime = _scorer(selection=selection)
    scores, outcome_logits, hp, batch = _make_batch(256, 53)
    receipt_ids = list(range(1, 257))
    uniforms = runtime._uniforms_np(receipt_ids, 0)
    packed = runtime._score_batch_cpu(
        scores.numpy(), outcome_logits.numpy(), hp.numpy(), batch, 0,
        receipt_ids, greedy_rows)
    assert packed.dtype == torch.float32
    assert packed.shape == (256, 2 * OUTCOME_CLASSES + 4)

    old = _old_torch_scoring(
        scores, outcome_logits, hp, valid=batch.action_valid,
        ascension=batch.ascension, temperature=runtime.temperature,
        selection=selection, greedy_rows=greedy_rows,
        receipt_ids=receipt_ids, uniforms=uniforms)
    actual = packed.numpy()
    base = 2 * OUTCOME_CLASSES
    assert np.array_equal(actual[:, base + _PACKED_ACTION_OFFSET].astype(np.int64),
                          old["actions"].numpy())
    assert np.abs(actual[:, base + _PACKED_LOGP_OFFSET]
                  - old["logp"].numpy()).max() < 1e-6
    assert np.abs(actual[:, base + _PACKED_VALUE_OFFSET]
                  - old["values"].numpy()).max() < 1e-6
    assert np.abs(actual[:, OUTCOME_CLASSES:2 * OUTCOME_CLASSES]
                  - old["probs"].numpy()).max() < 1e-6
    assert np.array_equal(actual[:, base + _PACKED_HP_OFFSET], hp.numpy())
    # Outcome logits intentionally keep -inf for unreachable classes; every
    # scored/sampled column must be finite.
    assert np.isfinite(actual[:, OUTCOME_CLASSES:]).all()

    # The compatibility helper must produce the identical packed host layout.
    output = SimpleNamespace(scores=scores, outcome_logits=outcome_logits, hp=hp)
    compatibility = runtime._score_and_fetch(
        batch, output, 0, receipt_ids, greedy_rows)
    assert torch.equal(compatibility, packed)
    assert runtime._raw_pack_calls == 3


def test_cpu_scoring_all_unreachable_outcome_classes_fall_back_uniform() -> None:
    runtime = _scorer()
    scores, _outcome, hp, batch = _make_batch(4, 53)
    outcome_logits = torch.full((4, OUTCOME_CLASSES), -torch.inf)
    receipt_ids = [1, 2, 3, 4]
    packed = runtime._score_batch_cpu(
        scores.numpy(), outcome_logits.numpy(), hp.numpy(), batch, 0,
        receipt_ids, [True] * 4)
    actual = packed.numpy()
    assert np.isfinite(actual[:, OUTCOME_CLASSES:]).all()
    probs = actual[:, OUTCOME_CLASSES:2 * OUTCOME_CLASSES]
    assert np.allclose(probs, 1.0 / OUTCOME_CLASSES)
    expected_value = runtime._reward_table_np[batch.ascension.numpy()].mean(-1)
    assert np.allclose(actual[:, 2 * OUTCOME_CLASSES + _PACKED_VALUE_OFFSET],
                       expected_value, atol=1e-6)

    with pytest.raises(ValueError, match="receipt_row_mismatch"):
        runtime._score_batch_cpu(
            scores.numpy(), outcome_logits.numpy(), hp.numpy(), batch, 0,
            [1], [True] * 4)


def test_cpu_scoring_256x53_micro_benchmark(capsys: pytest.CaptureFixture[str]) -> None:
    runtime = _scorer()
    scores, outcome_logits, hp, batch = _make_batch(256, 53)
    receipt_ids = list(range(1, 257))
    uniforms = runtime._uniforms_np(receipt_ids, 0)
    args = (scores.numpy(), outcome_logits.numpy(), hp.numpy(), batch, 0,
            receipt_ids, None)

    def new_scoring() -> torch.Tensor:
        return runtime._score_batch_cpu(*args)

    def old_scoring() -> torch.Tensor:
        return _old_torch_scoring(
            scores, outcome_logits, hp, valid=batch.action_valid,
            ascension=batch.ascension, temperature=runtime.temperature,
            selection="sample", greedy_rows=None, receipt_ids=receipt_ids,
            uniforms=uniforms)["packed"]

    new_scoring()  # warm both paths
    old_scoring()
    iterations = 30
    started = time.perf_counter()
    for _ in range(iterations):
        new_scoring()
    numpy_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(iterations):
        old_scoring()
    torch_seconds = time.perf_counter() - started
    print(f"256x53 scoring: numpy={numpy_seconds / iterations * 1e3:.3f} ms "
          f"torch={torch_seconds / iterations * 1e3:.3f} ms")
    # A generous wall-clock ceiling catches an accidental per-row Python loop
    # or a device synchronisation without being sensitive to CI noise.
    assert numpy_seconds / iterations < 0.25
    captured = capsys.readouterr()
    assert "256x53 scoring" in captured.out


def test_cpu_scoring_rejects_non_finite_and_handles_negative_receipt_ids() -> None:
    from stpd.p1.rl6_inference import Rl6InferenceError

    runtime = _scorer()
    # Negative / >2^64 receipt ids wrap via uint64 mask without OverflowError.
    draws = runtime._uniforms_np([-1, 0, (1 << 64) + 7], 3)
    assert draws.shape == (3,)
    assert np.isfinite(draws).all()
    assert ((draws >= 0.0) & (draws < 1.0)).all()
    assert float(draws[0]) == runtime._uniform(-1, 3)

    scores, outcome_logits, hp, batch = _make_batch(4, 16)
    bad_hp = hp.clone()
    bad_hp[2] = float("nan")
    with pytest.raises(Rl6InferenceError, match="non-finite"):
        runtime._score_batch_cpu(
            scores.numpy(), outcome_logits.numpy(), bad_hp.numpy(), batch, 0,
            [1, 2, 3, 4], [True] * 4)
