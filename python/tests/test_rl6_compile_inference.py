"""compile_inference: fused forward stays correct through in-place weight swaps."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    compile_inference_callable,
)
from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig


def _tiny_model() -> Rl6MFast:
    return Rl6MFast(Rl6ModelConfig.mfast_192()).eval().requires_grad_(False)


def test_compile_inference_callable_is_a_noop_off_cuda():
    model = _tiny_model()
    compiled, reason = compile_inference_callable(model, enabled=True,
                                                  device="cpu")
    assert compiled is None
    assert reason == "compile_inference_requires_cuda"
    compiled, reason = compile_inference_callable(model, enabled=False,
                                                  device="cpu")
    assert compiled is None and reason == "not_requested"


def test_compile_failure_falls_back_to_eager_without_changing_the_model():
    model = _tiny_model()

    def broken(_model, **_kwargs):
        raise RuntimeError("inductor boom")

    runner = CudaGraphBucketRunner(
        model, BucketSpec.common(), device="cpu", enabled=False,
        compile_inference=True, compiler=broken)
    assert runner.compiled is False
    assert runner.compile_error and "inductor boom" in runner.compile_error
    assert runner.model is model and runner._raw_model is model


def test_compiled_forward_tracks_in_place_weight_copy_and_never_captures():
    model = _tiny_model()
    calls: list[int] = []

    def fake_compile(compiled_model, **_kwargs):
        def forward(*args, **kwargs):
            calls.append(1)
            return compiled_model(*args, **kwargs)
        return forward

    runner = CudaGraphBucketRunner(
        model, BucketSpec.common(), device="cpu", enabled=False,
        compile_inference=True, compiler=fake_compile)
    assert runner.compiled is True
    from stpd.p1.rl6_inference import Rl6InferenceRuntime

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", vocabulary=None,
        require_commit_ack=False, start=False)
    try:
        batch = runtime._synthetic_batch(4, 48, 16)
        before = runner.run(batch, clone=False).scores.clone()
        assert calls
        # Mutate one real parameter in place, exactly like _copy_state_into_model.
        with torch.no_grad():
            next(model.parameters()).add_(0.25)
        after = runner.run(batch, clone=False).scores.clone()
        assert not torch.equal(before, after)
        assert runner.captures == 0
    finally:
        runtime.close()


def test_runtime_compile_flag_reports_the_cpu_fallback():
    from stpd.p1.rl6_inference import Rl6InferenceRuntime

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False,
        compile_inference=True, start=False)
    try:
        stats = runtime.stats()
        assert stats["compile_inference"] is True
        assert stats["compile_inference_active"] is False
        assert stats["compile_inference_error"] == "compile_inference_requires_cuda"
        with pytest.raises(ValueError, match="compile_inference_must_be_boolean"):
            Rl6InferenceRuntime("mfast-192", device="cpu", compile_inference=1,
                                start=False)
    finally:
        runtime.close()


def test_compile_cache_size_limit_covers_all_static_bucket_graphs(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-2: 18 tight shapes x row buckets must fit Dynamo's cache."""
    model = _tiny_model()

    def fake_compile(compiled_model, **_kwargs):
        return compiled_model

    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 64)
    wrapper, reason = compile_inference_callable(
        model, enabled=True, compiler=fake_compile)
    assert reason is None and wrapper is model
    assert torch._dynamo.config.cache_size_limit >= 256


def test_default_warmup_shapes_match_the_tight_production_buckets(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-2: the five production shapes are the default, filtered by buckets."""
    from stpd.p1.rl6_inference import Rl6InferenceRuntime

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False, start=False,
        buckets=BucketSpec.tight())
    try:
        report = runtime.warmup_graphs()
        assert report["enabled"] is False
        assert [tuple(shape) for shape in report["requested"]] == [
            (48, 16), (64, 16), (96, 16), (128, 16), (128, 32)]
        assert report["skipped"] == []
    finally:
        runtime.close()
    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False, start=False,
        buckets=BucketSpec.common())
    try:
        report = runtime.warmup_graphs()
        assert [tuple(shape) for shape in report["skipped"]] == [
            (48, 16), (64, 16), (96, 16), (128, 16)]
    finally:
        runtime.close()


def test_parity_tolerance_is_loose_only_for_compiled_bf16() -> None:
    """BF16 Inductor fuses in another order: 5e-3 applies to compile+BF16 only."""
    from stpd.p1.rl6_inference import (
        COMPILED_BF16_LOGPROB_TOLERANCE,
        _parity_tolerance,
    )

    assert COMPILED_BF16_LOGPROB_TOLERANCE == 5e-3
    assert _parity_tolerance(compile_active=True, use_bf16=True) == 5e-3
    assert _parity_tolerance(compile_active=True, use_bf16=False) == 1e-4
    assert _parity_tolerance(compile_active=False, use_bf16=True) == 1e-4
    assert _parity_tolerance(compile_active=False, use_bf16=False) == 1e-4


def test_warmup_graphs_captures_under_enable_grad(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """P0: production warmup must not inherit the caller's grad-enabled context.

    The runner's real ``graph_key()`` is kept, so a missing ``torch.no_grad()``
    in ``warmup_graphs()`` reproduces the ninth-round startup failure
    (``rl6_batch_not_graphable`` -> compile fallback, zero pre-captures).
    """
    from stpd.p1.rl6_inference import Rl6InferenceRuntime

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False, start=False,
        buckets=BucketSpec.tight())
    model = runtime.model

    def fake_compile(compiled_model, **_kwargs):
        return compiled_model

    runner = CudaGraphBucketRunner(
        model, runtime.buckets, device="cuda", enabled=True,
        compile_inference=True, compiler=fake_compile)
    assert runner.compile_active is True

    def fake_capture(batch):
        key = CudaGraphBucketRunner.graph_key(runner, batch)
        if key is None:
            raise ValueError("rl6_batch_not_graphable")
        if key in runner.graphs:
            return key
        runner.graphs[key] = object()
        runner.captures += 1
        return key

    def fake_batch(rows: int, scene_len: int, action_len: int):
        # graph_key() only reads entity_kind.device, text_ids and the shape;
        # no CUDA allocation is needed for this capture-flow regression.
        return SimpleNamespace(
            entity_kind=SimpleNamespace(device=torch.device("cuda")),
            text_ids=None, scene_len=scene_len, action_len=action_len,
            batch_size=rows)

    monkeypatch.setattr(runner, "capture", fake_capture)
    monkeypatch.setattr(runtime, "_synthetic_batch", fake_batch)
    monkeypatch.setattr(runtime, "device", torch.device("cuda"))
    runtime.runner = runner
    try:
        with torch.enable_grad():
            report = runtime.warmup_graphs(shapes=[(48, 16)])
    finally:
        runtime.close()
    assert runner.compile_active is True
    assert report["compiled"] is True
    assert report["failed"] == []
    assert report["total_captures"] > 0
    assert report["captured"]
    stats = runtime.stats()
    assert stats["compile_inference_active"] is True


def test_remember_probe_capture_runs_without_grad(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe capture is the second production call site of runner.capture."""
    from stpd.p1.rl6_inference import Rl6InferenceRuntime

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False, start=False,
        buckets=BucketSpec.tight())
    runner = CudaGraphBucketRunner(
        runtime.model, runtime.buckets, device="cuda", enabled=True)
    seen: list[bool] = []
    monkeypatch.setattr(runner, "capture",
                        lambda _batch: seen.append(torch.is_grad_enabled()))
    monkeypatch.setattr(runtime, "runner", runner)
    probe = runtime._synthetic_batch(4, 48, 16)
    monkeypatch.setattr(runtime, "_build_batch", lambda _frames: probe)
    # The probe stays a CPU tensor tree; only the mocked capture stands in for
    # the CUDA upload the production path would perform.
    monkeypatch.setattr(type(probe), "to", lambda self, _device=None: self)
    monkeypatch.setattr(runtime, "device", torch.device("cuda"))
    monkeypatch.setattr(torch.version, "cuda", "12.1", raising=False)
    try:
        with torch.enable_grad():
            runtime._remember_probe([b"frame"])
    finally:
        runtime.close()
    assert runtime._probe is not None
    assert seen == [False]


def test_compiled_parity_failure_falls_back_and_still_installs_weights(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-1: a compile-only parity failure must not pin the service to v0."""
    from stpd.p1.rl6_inference import Rl6InferenceError, Rl6InferenceRuntime

    model = _tiny_model()

    def fake_compile(compiled_model, **_kwargs):
        def forward(*args, **kwargs):
            return compiled_model(*args, **kwargs)
        return forward

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False, start=False)
    runtime.runner = CudaGraphBucketRunner(
        model, runtime.buckets, device="cpu", enabled=False,
        compile_inference=True, compiler=fake_compile)
    assert runtime.runner.compile_active is True
    runtime._probe = runtime._synthetic_batch(2, 48, 16)
    calls: list[int] = []

    def parity(*_args, **_kwargs):
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise Rl6InferenceError("reload_parity", "compiled delta 4e-4")
        return {"retried": True}

    monkeypatch.setattr(runtime, "_bucket_parity", parity)
    try:
        report = runtime._install_weights(runtime.model.state_dict(), 1)
        assert calls == [1, 2]
        assert report["policy_version"] == 1
        assert runtime.policy_version == 1
        assert runtime.runner.compile_active is False
        assert report["compile_fallback_reason"]
        stats = runtime.stats()
        assert stats["compile_inference_active"] is False
        assert stats["compile_fallback_reason"]
    finally:
        runtime.close()
