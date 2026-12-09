"""compile_inference: fused forward stays correct through in-place weight swaps."""
from __future__ import annotations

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
