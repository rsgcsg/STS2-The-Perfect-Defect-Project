"""Sprint 4C: ``torch.compile`` opt-in and multi-batch CUDA-graph replay contract.

CPU runs cannot capture a CUDA graph, so these tests pin the graceful fallback:
compile is a no-op, and ``CudaGraphBucketRunner.run_many`` returns the same
outputs as eager for every requested microbatch size (256/512/1024 semantics are
the same code path; the CPU test uses small batches for speed).
"""
from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import pytest
import torch
from test_rl6_model_and_heads import tiny_batch, tiny_config

from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    enable_torch_compile,
    isolate_compile_cache,
    pack_token_budget_microbatches,
    precision_scope,
)
from stpd.p1.rl6_graph_policy import CompactGraphPlan
from stpd.p1.rl6_model import Rl6ForwardOutput, Rl6MFast


def test_enable_torch_compile_is_a_graceful_cpu_noop():
    model = Rl6MFast(tiny_config()).eval()
    original = copy.deepcopy(model.state_dict())
    assert enable_torch_compile(model, enabled=False) is False
    assert enable_torch_compile(model, enabled=True, device="cpu") is False
    assert enable_torch_compile(model, enabled=True,
                                device="mps" if torch.backends.mps.is_available()
                                else "cpu") is False
    batch = tiny_batch(model.config)
    with torch.no_grad(), precision_scope("cpu", True):
        output = model(batch)
    assert bool(torch.isfinite(output.scores[batch.action_valid]).all())
    assert set(model.state_dict()) == set(original)


def test_cuda_graph_runner_multi_batch_replay_falls_back_eager_on_cpu():
    model = Rl6MFast(tiny_config()).eval()
    config = model.config
    small = tiny_batch(config, batch_size=2, seed=5)
    medium = tiny_batch(config, batch_size=2, seed=6)
    large = tiny_batch(config, batch_size=2, seed=7)
    # Distinct row counts alone are not enough to be graphable: the scene/action
    # shape must be a configured bucket.  Tiny batches use the exact fallback.
    runner = CudaGraphBucketRunner(model, BucketSpec.common())
    with torch.no_grad():
        outputs = runner.run_many([small, medium, large])
        eager = [model(batch) for batch in (small, medium, large)]
    assert runner.captures == 0
    assert runner.replays == 0
    assert runner.eager_fallbacks == 3
    for captured, reference in zip(outputs, eager, strict=True):
        assert torch.equal(captured.scores, reference.scores)
        assert torch.equal(captured.outcome_logits, reference.outcome_logits)
        assert torch.equal(captured.hp, reference.hp)


def test_pack_256_buckets_cover_every_row_once():
    rows = [{"scene_len": 128, "action_len": 32} for _ in range(600)]
    microbatches = pack_token_budget_microbatches(rows, token_budget=32768,
                                                  max_rows=256)
    assert sorted(index for batch in microbatches for index in batch.row_indices) \
        == list(range(600))
    assert all(batch.rows <= 256 for batch in microbatches)
    assert all(batch.scene_bucket == 128 for batch in microbatches)


def test_graph_runner_reports_dynamic_text_batches_as_eager():
    model = Rl6MFast(tiny_config()).eval()
    batch = tiny_batch(model.config)
    batch.text_ids = torch.ones(2, 3, dtype=torch.long)
    batch.text_valid = torch.ones(2, 3, dtype=torch.bool)
    batch.text_owner = torch.tensor([0, 7])
    runner = CudaGraphBucketRunner(model)
    with torch.no_grad():
        output = runner.run(batch)
    assert runner.graph_key(batch) is None
    assert runner.eager_fallbacks == 1
    assert bool(torch.isfinite(output.scores[batch.action_valid]).all())


def test_isolate_compile_cache_assigns_distinct_rank_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    ind0, tri0 = isolate_compile_cache(rank=0)
    ind1, tri1 = isolate_compile_cache(rank=1)
    assert ind0 != ind1 and tri0 != tri1
    assert ind0.is_dir() and ind1.is_dir()
    assert tri0.is_dir() and tri1.is_dir()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(ind1)
    assert os.environ["TRITON_CACHE_DIR"] == str(tri1)


def test_compiled_runner_pads_tiny_batches_to_first_warmed_bucket():
    model = Rl6MFast(tiny_config()).eval()
    runner = CudaGraphBucketRunner(model, BucketSpec.tight(), device="cpu",
                                   enabled=False)
    # compile_active is the production switch for padding; no CUDA is needed to
    # exercise the padding predicate itself.
    runner.compiled = True
    assert [runner._padded_batch_size(rows) for rows in range(1, 16)] == [16] * 15
    assert runner._padded_batch_size(16) == 16
    assert runner._padded_batch_size(17) == 32
    runner.compiled = False
    # Without compilation the old exact-row behaviour below the first bucket is
    # preserved (BF16 accumulation parity).
    assert [runner._padded_batch_size(rows) for rows in range(1, 16)] == list(
        range(1, 16))
    assert runner._padded_batch_size(17) == 32
    assert runner._padded_batch_size(10_000) == 10_000


def _fake_cuda_batch(rows: int, *, text_ids: object | None = None,
                     scene_len: int = 64, action_len: int = 16):
    return SimpleNamespace(
        entity_kind=SimpleNamespace(device=torch.device("cuda")),
        text_ids=text_ids, scene_len=scene_len, action_len=action_len,
        batch_size=rows)


def test_compiled_graph_key_pads_tiny_rows_to_warmed_bucket():
    model = Rl6MFast(tiny_config()).eval()
    runner = CudaGraphBucketRunner(model, BucketSpec.tight(), device="cpu",
                                   enabled=False)
    runner.device = torch.device("cuda")
    runner.enabled = True
    runner.compiled = True
    with torch.no_grad():
        for rows in range(1, 16):
            assert runner.graph_key(_fake_cuda_batch(rows)) == (64, 16, 16)
        assert runner.graph_key(_fake_cuda_batch(16)) == (64, 16, 16)
        assert runner.graph_key(_fake_cuda_batch(17)) == (64, 16, 32)
    runner.compiled = False
    with torch.no_grad():
        assert runner.graph_key(_fake_cuda_batch(3)) == (64, 16, 3)


def test_eager_fallback_reason_helper_names_every_condition():
    model = Rl6MFast(tiny_config()).eval()
    runner = CudaGraphBucketRunner(model, BucketSpec.tight(), device="cpu",
                                   enabled=False)
    batch = tiny_batch(model.config)
    assert runner._eager_fallback_reason(batch) == "disabled_or_cpu"
    assert runner._eager_fallback_reason(batch, value_config=True) == "value_config"

    runner.device = torch.device("cuda")
    runner.enabled = True
    fake = _fake_cuda_batch(4)
    with torch.no_grad():
        assert runner._eager_fallback_reason(fake) is None
        fake.text_ids = torch.ones(4, 2, dtype=torch.long)
        assert runner._eager_fallback_reason(fake) == "text_ids"
        fake.text_ids = None
        fake.scene_len = 10_000
        assert runner._eager_fallback_reason(fake) == "ungraphable_shape"
        fake.scene_len = 64
    with torch.enable_grad():
        assert runner._eager_fallback_reason(fake) == "grad_or_training"


def test_run_counts_one_reason_per_fallback(monkeypatch):
    model = Rl6MFast(tiny_config()).eval()
    batch = tiny_batch(model.config)
    runner = CudaGraphBucketRunner(model, device="cpu", enabled=False)
    with torch.no_grad():
        runner.run(batch)
    assert runner.eager_fallbacks == 1
    assert runner.eager_fallback_reasons["disabled_or_cpu"] == 1
    with torch.no_grad():
        runner.run(batch, value_config=torch.zeros(batch.batch_size, 4))
    assert runner.eager_fallbacks == 2
    assert runner.eager_fallback_reasons["value_config"] == 1

    # A capture failure is the sixth reason and must also increment exactly once.
    monkeypatch.setattr(runner, "_eager_fallback_reason", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner, "capture",
                        lambda _batch: (_ for _ in ()).throw(
                            RuntimeError("synthetic capture failure")))
    with torch.no_grad():
        runner.run(batch)
    assert runner.capture_failures == 1
    assert runner.eager_fallbacks == 3
    assert runner.eager_fallback_reasons["capture_failed"] == 1
    assert sum(runner.eager_fallback_reasons.values()) == runner.eager_fallbacks


# -- optional compact graph plan -------------------------------------------
#
# CPU cannot capture a CUDA graph, so these tests pin the host-side routing,
# reason accounting and buffer lifetime with fake CUDA batches/graphs.  The
# real numeric parity of a captured graph remains a CUDA gate.


class _FakeGraph:
    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


def _fake_output(rows: int, action_len: int, value: float) -> Rl6ForwardOutput:
    return Rl6ForwardOutput(
        scores=torch.full((rows, action_len), value),
        outcome_logits=torch.full((rows, 3), value),
        hp=torch.full((rows,), value),
        pooled=torch.full((rows, 1), value))


def _compact_runner(model: Rl6MFast, plan: CompactGraphPlan, **options: object
                    ) -> CudaGraphBucketRunner:
    values: dict[str, object] = {
        "device": "cuda", "enabled": True, "use_bf16": False,
        "compact_plan": plan,
    }
    values.update(options)
    return CudaGraphBucketRunner(model, BucketSpec.tight(), **values)  # type: ignore[arg-type]


def _install_fake_graph(runner: CudaGraphBucketRunner, key: tuple[int, int, int],
                        value: float = 1.0) -> tuple[int, int, int]:
    runner.graphs[key] = _FakeGraph()
    runner._static_batches[key] = object()
    runner._static_outputs[key] = _fake_output(key[2], key[1], value)
    runner.captures += 1
    return key


def _patch_fake_eager(monkeypatch: pytest.MonkeyPatch,
                      runner: CudaGraphBucketRunner, value: float = 7.0) -> None:
    def fake_eager(batch: object, *, value_config: object = None,
                   validate: bool = False, raw: bool) -> Rl6ForwardOutput:
        del value_config, validate, raw
        return _fake_output(batch.batch_size, batch.action_len, value)

    monkeypatch.setattr(runner, "_run_eager", fake_eager)


def test_compact_plan_serves_unplanned_and_uncaptured_keys_eager(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    plan = CompactGraphPlan(((64, 16),), (16, 32))
    runner = _compact_runner(model, plan)
    _patch_fake_eager(monkeypatch, runner)
    captures: list[object] = []
    monkeypatch.setattr(runner, "capture", lambda batch: captures.append(batch))
    planned = _fake_cuda_batch(16)
    unplanned = _fake_cuda_batch(16, scene_len=128)
    with torch.no_grad():
        assert runner.graph_key(planned) is None
        assert runner.graph_key(unplanned) is None
        planned_output = runner.run(planned)
        unplanned_output = runner.run(unplanned)
    assert captures == []
    assert planned_output.scores[0, 0].item() == 7.0
    assert unplanned_output.scores[0, 0].item() == 7.0
    assert runner.eager_fallback_reasons["graph_not_captured"] == 1
    assert runner.eager_fallback_reasons["not_in_graph_plan"] == 1
    assert runner.captures == 0
    assert runner.replays == 0


def test_compact_runner_run_never_captures_a_missing_planned_graph(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    runner = _compact_runner(model, CompactGraphPlan(((64, 16),), (16,)))
    _patch_fake_eager(monkeypatch, runner)
    monkeypatch.setattr(runner, "capture",
                        lambda batch: pytest.fail("run() attempted a capture"))
    with torch.no_grad():
        runner.run(_fake_cuda_batch(16))
    assert runner.eager_fallback_reasons["graph_not_captured"] == 1
    assert runner.capture_failures == 0


def test_compact_capture_refuses_an_unplanned_key_and_counts_it() -> None:
    model = Rl6MFast(tiny_config()).eval()
    runner = _compact_runner(model, CompactGraphPlan(((64, 16),), (16,)))
    unplanned = _fake_cuda_batch(16, scene_len=128)
    with torch.no_grad(), pytest.raises(ValueError, match="not_in_compact_plan"):
        runner.capture(unplanned)
    assert runner.capture_refusals == 1
    assert runner.captures == 0
    assert runner.graphs == {}


def test_compact_reason_counts_stay_one_per_eager_fallback(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    runner = _compact_runner(model, CompactGraphPlan(((64, 16),), (16,)))
    _patch_fake_eager(monkeypatch, runner)
    planned = _fake_cuda_batch(16)
    unplanned = _fake_cuda_batch(16, scene_len=128)
    ungraphable = _fake_cuda_batch(16, scene_len=65)
    text = _fake_cuda_batch(16, text_ids=torch.ones(16, 2, dtype=torch.long))
    value_config = torch.zeros(16, 4)
    with torch.no_grad():
        runner.run(unplanned)
        runner.run(ungraphable)
        runner.run(text)
        runner.run(planned)
        runner.run(planned, value_config=value_config)
    with torch.enable_grad():
        runner.run(planned)
    assert runner.eager_fallbacks == 6
    assert runner.eager_fallback_reasons == {
        "value_config": 1,
        "disabled_or_cpu": 0,
        "grad_or_training": 1,
        "text_ids": 1,
        "ungraphable_shape": 1,
        "capture_failed": 0,
        "not_in_graph_plan": 1,
        "graph_not_captured": 1,
    }
    assert sum(runner.eager_fallback_reasons.values()) == runner.eager_fallbacks
    # The default mapping keeps exactly the historical six-key schema.
    legacy = CudaGraphBucketRunner(model, device="cpu", enabled=False)
    assert set(legacy.eager_fallback_reasons) == {
        "value_config", "disabled_or_cpu", "grad_or_training",
        "text_ids", "ungraphable_shape", "capture_failed",
    }


def test_compact_router_boundaries_cover_arbitrary_and_oversized_rows() -> None:
    model = Rl6MFast(tiny_config()).eval()
    plan = CompactGraphPlan(((64, 16),), (16, 32, 64, 128, 256, 512))
    runner = _compact_runner(model, plan)
    with torch.no_grad():
        for rows in list(range(1, 600)) + [10_000, 10 ** 9]:
            reason = runner._eager_fallback_reason(_fake_cuda_batch(rows))
            if rows < 16 or rows > 512:
                assert reason == "not_in_graph_plan", rows
            else:
                # Every padded bucket from 16 through 512 is planned.
                assert reason is None, rows
        # Graphable but unplanned dimensions are explicit plan misses; truly
        # unbucketed dimensions keep the historical ungraphable reason.
        assert runner._eager_fallback_reason(
            _fake_cuda_batch(16, scene_len=48)) == "not_in_graph_plan"
        assert runner._eager_fallback_reason(
            _fake_cuda_batch(16, scene_len=65)) == "ungraphable_shape"
        assert runner._eager_fallback_reason(
            _fake_cuda_batch(16, action_len=32)) == "not_in_graph_plan"
        assert runner._eager_fallback_reason(
            _fake_cuda_batch(16, action_len=17)) == "ungraphable_shape"
        for rows in (1, 15, 16, 17, 512, 513):
            assert runner.graph_key(_fake_cuda_batch(rows)) is None
    assert runner.captures == 0


def test_compact_output_lifecycle_has_no_cross_key_aliasing(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    plan = CompactGraphPlan(((64, 16), (96, 16)), (16,))
    runner = _compact_runner(model, plan)
    key_a = _install_fake_graph(runner, (64, 16, 16), value=1.0)
    key_b = _install_fake_graph(runner, (96, 16, 16), value=2.0)
    monkeypatch.setattr(runner, "_copy_batch", lambda source, target: None)
    with torch.no_grad():
        clone_a = runner.run(_fake_cuda_batch(16, scene_len=64), clone=True)
        clone_b = runner.run(_fake_cuda_batch(16, scene_len=96), clone=True)
        view_a = runner.run(_fake_cuda_batch(16, scene_len=64), clone=False)
    assert clone_a.scores[0, 0].item() == 1.0
    assert clone_b.scores[0, 0].item() == 2.0
    assert view_a is runner._static_outputs[key_a]
    # A clone never tracks a later mutation of its key's static buffer, and a
    # different key's buffer is a different allocation.
    runner._static_outputs[key_a].scores.fill_(9.0)
    assert clone_a.scores[0, 0].item() == 1.0
    assert clone_b.scores[0, 0].item() == 2.0
    assert view_a.scores[0, 0].item() == 9.0
    assert runner._static_outputs[key_a] is not runner._static_outputs[key_b]
    assert runner.graphs[key_a].replays == 2
    assert runner.graphs[key_b].replays == 1


def test_compact_compile_fallback_does_not_recapture_until_explicit(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    plan = CompactGraphPlan(((64, 16),), (16,))
    runner = _compact_runner(model, plan)
    _install_fake_graph(runner, (64, 16, 16))
    batch = _fake_cuda_batch(16)
    runner.fallback_to_eager_graphs("synthetic_parity_failure")
    assert runner.graphs == {}
    _patch_fake_eager(monkeypatch, runner)
    monkeypatch.setattr(runner, "capture",
                        lambda _batch: pytest.fail("hot path recaptured"))
    with torch.no_grad():
        assert runner.graph_key(batch) is None
        runner.run(batch)
    assert runner.eager_fallback_reasons["graph_not_captured"] == 1
    # Only an explicit maintenance call may restore the planned graph.
    monkeypatch.setattr(runner, "capture",
                        lambda _batch: _install_fake_graph(
                            runner, (64, 16, 16), value=3.0))
    with torch.no_grad():
        runner.capture(batch)
        assert runner.graph_key(batch) == (64, 16, 16)
    assert runner.captures == 2


def test_compact_runner_keeps_cpu_eager_parity_for_planned_and_extra_shapes() -> None:
    model = Rl6MFast(tiny_config()).eval()
    buckets = BucketSpec(scene=(6, 8), action=(4,))
    plan = CompactGraphPlan(((6, 4),), (2,))
    runner = CudaGraphBucketRunner(model, buckets, device="cpu", enabled=False,
                                   compact_plan=plan, batch_buckets=(2,))
    batches = [
        tiny_batch(model.config, batch_size=2, scene_len=6, action_len=4),
        tiny_batch(model.config, batch_size=2, scene_len=8, action_len=4),
    ]
    with torch.no_grad():
        for batch in batches:
            compact = runner.run(batch)
            eager = model(batch)
            assert torch.equal(compact.scores, eager.scores)
            assert torch.equal(compact.outcome_logits, eager.outcome_logits)
            assert torch.equal(compact.hp, eager.hp)
            assert torch.equal(compact.pooled, eager.pooled)
    assert runner.captures == 0
    assert runner.eager_fallback_reasons["disabled_or_cpu"] == 2
    assert sum(runner.eager_fallback_reasons.values()) == runner.eager_fallbacks


def test_compact_plan_is_validated_at_runner_construction() -> None:
    model = Rl6MFast(tiny_config()).eval()
    with pytest.raises(ValueError, match="max_graphs"):
        CudaGraphBucketRunner(model, BucketSpec.tight(), device="cpu",
                              max_graphs=11,
                              compact_plan=CompactGraphPlan.production())
    with pytest.raises(ValueError, match="shape_not_graphable"):
        CudaGraphBucketRunner(model, BucketSpec.common(), device="cpu",
                              compact_plan=CompactGraphPlan.production())
    with pytest.raises(ValueError, match="row_not_reachable"):
        CudaGraphBucketRunner(model, BucketSpec.tight(), device="cpu",
                              compact_plan=CompactGraphPlan(((64, 16),), (48,)))
    with pytest.raises(TypeError, match="CompactGraphPlan"):
        CudaGraphBucketRunner(model, BucketSpec.tight(), device="cpu",
                              compact_plan=object())  # type: ignore[arg-type]


def test_compact_graph_policy_report_describes_captured_and_planned_keys() -> None:
    model = Rl6MFast(tiny_config()).eval()
    runner = _compact_runner(model, CompactGraphPlan.production())
    _install_fake_graph(runner, (64, 16, 16))
    report = runner.graph_policy_report()
    assert report["mode"] == "compact"
    assert report["planned_graphs"] == 12
    assert report["captured_graphs"] == 1
    assert report["captured_keys"] == [[64, 16, 16]]
    assert report["capture_refusals"] == 0
    assert report["capture_failures"] == 0
    legacy = CudaGraphBucketRunner(model, device="cpu", enabled=False)
    assert legacy.graph_policy_report()["mode"] == "legacy"
    assert legacy.graph_policy_report()["planned_graphs"] == 0


def test_compact_production_plan_matches_the_compiled_warmup_contract() -> None:
    """Keep the evidence-based plan tied to the serving warmup it mirrors."""
    from stpd.p1.rl6_inference import Rl6InferenceRuntime

    runtime = Rl6InferenceRuntime(
        "mfast-192", device="cpu", require_commit_ack=False, start=False,
        buckets=BucketSpec.tight(), compile_inference=True,
        max_batch_rows=512)
    try:
        report = runtime.warmup_graphs()
        rows = tuple(bucket for bucket in runtime.runner.batch_buckets
                     if bucket <= runtime.max_batch_rows)
    finally:
        runtime.close()
    plan = CompactGraphPlan.production()
    assert report["enabled"] is False  # CPU: no capture, request still visible
    assert [tuple(shape) for shape in report["requested"]] == list(
        plan.scene_action)
    assert rows == plan.row_tiers


def test_compact_eager_bypasses_compiled_forward_when_graphs_are_disabled(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """An opt-in compact runner must keep its no-compile-storm promise."""
    model = Rl6MFast(tiny_config()).eval()
    compiled_calls: list[int] = []

    def fake_compile(compiled_model: object, **_kwargs: object) -> object:
        def forward(*args: object, **kwargs: object) -> object:
            compiled_calls.append(1)
            return compiled_model(*args, **kwargs)  # type: ignore[operator]

        return forward

    runner = CudaGraphBucketRunner(
        model, BucketSpec.tight(), device="cuda", enabled=False, use_bf16=False,
        compile_inference=True, compiler=fake_compile,
        compact_plan=CompactGraphPlan(((64, 16),), (16,)))
    assert runner.compiled is True
    monkeypatch.setattr(runner, "_raw_model",
                        lambda batch, **kwargs: _fake_output(16, 16, 5.0))
    with torch.no_grad():
        output = runner.run(_fake_cuda_batch(16))
    assert output.scores[0, 0].item() == 5.0
    assert compiled_calls == []


def test_compact_parity_probe_never_captures_from_the_grad_enabled_key_call(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Mirror ``rl6_inference._bucket_parity``: key outside, run inside no_grad.

    The runtime asks ``graph_key()`` before entering ``torch.no_grad()``, so a
    grad-enabled context reports the key as unavailable.  A compact runner must
    still serve the probe without allocating a graph; when the planned graph
    already exists, the no-grad replay below must be the only device work.
    """
    model = Rl6MFast(tiny_config()).eval()
    runner = _compact_runner(model, CompactGraphPlan(((64, 16),), (16,)))
    batch = _fake_cuda_batch(16)
    monkeypatch.setattr(runner, "capture",
                        lambda _batch: pytest.fail("parity probe captured"))
    _patch_fake_eager(monkeypatch, runner)
    with torch.enable_grad():
        assert runner.graph_key(batch) is None
    with torch.no_grad():
        runner.run(batch)
    assert runner.eager_fallback_reasons["graph_not_captured"] == 1
    assert runner.captures == 0

    # With the planned graph present, the same probe shape replays and never
    # reaches the eager counter again.
    key = _install_fake_graph(runner, (64, 16, 16))
    monkeypatch.setattr(runner, "_copy_batch", lambda source, target: None)
    with torch.enable_grad():
        assert runner.graph_key(batch) is None  # still not a capture request
    with torch.no_grad():
        runner.run(batch)
    assert runner.graphs[key].replays == 1
    assert runner.eager_fallbacks == 1
