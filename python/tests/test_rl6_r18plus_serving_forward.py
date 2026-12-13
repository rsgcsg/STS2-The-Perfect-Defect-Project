"""R18+ forward/staging contract: narrow scene staging, shared pool, row tiers.

These tests run on CPU.  They pin the host-side split plan, the exact packed
output ordering, the per-shape padded graph keys and the CUDA-graph pool wiring
(through a fake ``torch.cuda.graph``); the A100 numeric/VRAM A/B still belongs to
a Friday run.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
from test_rl6_model_and_heads import tiny_batch, tiny_config
from test_rl6_r17_serving import _repeat_rows

from stpd.p1.rl6_forward import (
    _ACTION_FIELDS,
    _SCENE_FIELDS,
    BucketSpec,
    CudaGraphBucketRunner,
    SceneSplit,
    compile_inference_callable,
    validate_inference_compile_mode,
)
from stpd.p1.rl6_graph_policy import (
    R18PLUS_HOT_ROW_TIERS,
    CompactGraphPlan,
    graph_preset,
    r18plus_compact_preset,
    resolve_graph_preset,
)
from stpd.p1.rl6_model import Rl6ForwardOutput, Rl6MFast


def _runner(model: Rl6MFast, plan: CompactGraphPlan | None = None,
            **options: object) -> CudaGraphBucketRunner:
    values: dict[str, object] = {
        "device": "cpu", "enabled": False, "use_bf16": False,
    }
    if plan is not None:
        values["compact_plan"] = plan
    values.update(options)
    return CudaGraphBucketRunner(model, BucketSpec.tight(), **values)  # type: ignore[arg-type]


def _split_batch(*, rows: int = 128, short_rows: int = 96,
                 action_len: int = 32) -> object:
    """A (96, action_len) batch where the first ``short_rows`` are 31/16-short."""
    from dataclasses import replace

    config = tiny_config()
    batch = _repeat_rows(tiny_batch(config), rows)
    fields: dict[str, object] = {}
    for name, value in batch.__dict__.items():
        if value is None:
            fields[name] = None
            continue
        if name in _SCENE_FIELDS:
            target = (rows, 96, *value.shape[2:])
        elif name in _ACTION_FIELDS:
            target = (rows, action_len, *value.shape[2:])
        else:
            target = (rows, *value.shape[1:])
        grown = torch.zeros(target, dtype=value.dtype)
        source = value[:rows]
        if source.ndim == 1:
            grown[: source.shape[0]] = source
        else:
            width = min(source.shape[1], target[1])
            grown[: source.shape[0], :width] = source[:, :width]
        fields[name] = grown
    field_batch = replace(batch, **fields)
    field_batch.scene_valid[:, 0] = True
    field_batch.pos_mask[:, 0] = True
    field_batch.action_valid[:, 0] = True
    field_batch.action_src_idx.fill_(-1)
    field_batch.action_dst_idx.fill_(-1)
    mask = torch.arange(rows) < short_rows
    # The wide rows really use an entity at index 31 (a 48+ entity frame); the
    # short rows never do.  This is exactly the SceneSplit admission rule.
    field_batch.scene_valid[~mask, 31] = True
    field_batch.scene_valid[mask, 31:] = False
    field_batch.action_valid[mask, 16:] = False
    field_batch.global_nums[:, 0] = torch.arange(rows) / rows
    return field_batch


def test_narrow_plan_keeps_the_batch_untouched_and_builds_31x16_views() -> None:
    batch = _split_batch()
    keys = ((31, 16, 96), (96, 32, 32), (48, 16, 64), (96, 16, 32))
    plan, packed = SceneSplit.plan(
        batch, (16, 32, 64, 96), keys, long_tiers=(16, 32, 64, 128),
        narrow_staging=True)
    assert plan is not None and plan.narrow
    # The narrow path must not build the full-width reordered copy.
    assert packed is batch
    assert plan.short == 96
    short, long = plan.narrow_batches(batch)
    assert (short.scene_len, short.action_len, short.batch_size) == (31, 16, 96)
    assert (long.scene_len, long.action_len, long.batch_size) == (96, 32, 32)
    # Only the used columns are copied for the short graph...
    assert short.entity_nums.shape[1] == 31
    assert short.action_nums.shape[1] == 16
    # ... and the row selection preserves the original order and values.
    expected_rows = torch.arange(96)
    assert torch.equal(short.global_nums[:, 0], batch.global_nums[expected_rows, 0])
    assert torch.equal(long.global_nums[:, 0], batch.global_nums[96:, 0])
    assert torch.equal(short.entity_kind, batch.entity_kind[:96, :31])
    assert torch.equal(long.action_kind, batch.action_kind[96:])
    # The inverse map restores the caller's row order for short rows first.
    assert torch.equal(torch.as_tensor(plan.restore), torch.arange(128))


def test_narrow_and_legacy_split_are_bit_exact_against_unsplit() -> None:
    model = Rl6MFast(tiny_config()).eval()
    runner = _runner(model, batch_buckets=(16, 32, 64, 96, 128, 192, 256, 512))
    batch = _split_batch()
    keys = ((31, 16, 96), (96, 32, 32))
    legacy_plan, sorted_batch = SceneSplit.plan(batch, (16, 32, 64, 96), keys)
    assert legacy_plan is not None and sorted_batch is not batch
    narrow_plan, packed = SceneSplit.plan(
        batch, (16, 32, 64, 96), keys, narrow_staging=True)
    assert narrow_plan is not None and packed is batch
    with torch.no_grad():
        reference = runner.run(batch)
        legacy = legacy_plan.run(runner, sorted_batch)
        short, long = narrow_plan.narrow_batches(batch)
        narrow = narrow_plan.run_staged(runner, short, long)
    # The two split implementations share the identical graph inputs, so their
    # packed bytes (and row order) must match exactly.
    for name in ("scores", "outcome_logits", "hp", "pooled"):
        assert torch.equal(getattr(legacy, name), getattr(narrow, name)), name
    # Unsplit keeps the same valid outputs; only FP reduction order may differ
    # when the padded 96-wide attention is replaced by the 31-wide graph.
    for name in ("scores", "outcome_logits", "hp", "pooled"):
        actual = getattr(narrow, name)[narrow_plan.restore]
        expected = getattr(reference, name)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(
        narrow.scores[narrow_plan.restore].argmax(-1),
        reference.scores.argmax(-1))


class _AliasingRunner:
    """A runner whose two replays reuse one output allocation."""

    def __init__(self) -> None:
        self.calls = 0
        self.scores = torch.zeros(8, 32)
        self.outcome = torch.zeros(8, 3)
        self.hp = torch.zeros(8)
        self.pooled = torch.zeros(8, 1)

    def run(self, batch: object, *, validate: bool = False,
            clone: bool = False) -> Rl6ForwardOutput:
        self.calls += 1
        rows = int(batch.batch_size)  # type: ignore[attr-defined]
        width = int(batch.action_len)  # type: ignore[attr-defined]
        self.scores.fill_(float(self.calls))
        self.outcome.fill_(float(self.calls))
        self.hp.fill_(float(self.calls))
        self.pooled.fill_(float(self.calls))
        return Rl6ForwardOutput(self.scores[:rows, :width],
                                self.outcome[:rows], self.hp[:rows],
                                self.pooled[:rows])


def test_split_copies_short_output_before_the_long_replay() -> None:
    runner = _AliasingRunner()
    plan = SceneSplit(
        original=SimpleNamespace(), restore=torch.arange(8).numpy(), short=5)
    short = SimpleNamespace(batch_size=5, action_len=16)
    long = SimpleNamespace(batch_size=3, action_len=32)
    packed = plan.run_staged(runner, short, long)  # type: ignore[arg-type]
    assert runner.calls == 2
    # If the short bytes had been read after the second replay the shared
    # allocation would have overwritten them with 2.0.
    assert torch.equal(packed.scores[:5, :16], torch.full((5, 16), 1.0))
    assert torch.equal(packed.scores[:5, 16:],
                       torch.full((5, 16), -torch.inf))
    assert torch.equal(packed.scores[5:], torch.full((3, 32), 2.0))
    assert torch.equal(packed.outcome_logits[:5], torch.ones(5, 3))
    assert torch.equal(packed.hp[5:], torch.full((3,), 2.0))


class _FakeStream:
    def __init__(self) -> None:
        self.waited: list[object] = []

    def wait_stream(self, other: object) -> None:
        self.waited.append(other)


class _FakeGraphScope:
    def __init__(self, calls: list[object]) -> None:
        self.calls = calls

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> None:
        return None


def _fake_output(rows: int, action_len: int = 16) -> Rl6ForwardOutput:
    return Rl6ForwardOutput(
        scores=torch.zeros(rows, action_len),
        outcome_logits=torch.zeros(rows, 3),
        hp=torch.zeros(rows),
        pooled=torch.zeros(rows, 1))


def _pool_capture_runner(monkeypatch: pytest.MonkeyPatch, *,
                         share: bool = True,
                         plan: CompactGraphPlan | None = None
                         ) -> tuple[CudaGraphBucketRunner, list[dict[str, object]],
                                    list[object]]:
    model = Rl6MFast(tiny_config()).eval()
    handles: list[object] = []
    scopes: list[dict[str, object]] = []

    def make_handle() -> object:
        handle = object()
        handles.append(handle)
        return handle

    def fake_graph(graph: object, pool: object = None, **_kwargs: object
                   ) -> _FakeGraphScope:
        scopes.append({"graph": graph, "pool": pool})
        return _FakeGraphScope(scopes)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.graphs, "graph_pool_handle", make_handle)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    runner = CudaGraphBucketRunner(
        model, BucketSpec.tight(), device="cuda", enabled=True,
        use_bf16=False, share_graph_pool=share,
        compact_plan=plan or CompactGraphPlan(((64, 16), (96, 16)), (16,)))
    monkeypatch.setattr(runner, "_allocate_static_batch",
                        lambda batch, key: batch)
    monkeypatch.setattr(runner, "_forward",
                        lambda batch, **_kwargs: _fake_output(batch.batch_size))
    monkeypatch.setattr(runner, "_forward_model",
                        lambda batch, **_kwargs: _fake_output(batch.batch_size))
    return runner, scopes, handles


def test_one_graph_pool_is_created_and_passed_to_every_capture(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scopes, handles = _pool_capture_runner(monkeypatch)
    assert runner.share_graph_pool is True
    assert runner._graph_pool is not None
    assert len(handles) == 1
    with torch.no_grad():
        runner.capture(_fake_cuda_batch(16, scene_len=64))
        runner.capture(_fake_cuda_batch(16, scene_len=96))
    assert runner.captures == 2
    assert len(scopes) == 2
    assert all(scope["pool"] is runner._graph_pool for scope in scopes)
    # ``_disable_compile`` drops the graphs and the pool token; an explicit
    # re-capture creates exactly one fresh shared pool.
    runner.fallback_to_eager_graphs("test_fallback")
    assert runner._graph_pool is None
    # The fallback restores the raw model as the forward callable; keep the
    # test fake so this stays a host-only pool-wiring check.
    monkeypatch.setattr(runner, "_forward_model",
                        lambda batch, **_kwargs: _fake_output(batch.batch_size))
    with torch.no_grad():
        runner.capture(_fake_cuda_batch(16, scene_len=64))
    assert len(handles) == 2
    assert scopes[-1]["pool"] is handles[-1]


def test_share_graph_pool_off_keeps_private_pools(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scopes, handles = _pool_capture_runner(monkeypatch, share=False)
    assert runner._graph_pool is None
    assert handles == []
    with torch.no_grad():
        runner.capture(_fake_cuda_batch(16, scene_len=64))
    assert scopes[0]["pool"] is None
    assert runner.graph_policy_report()["graph_pool_active"] is False


def _fake_cuda_batch(rows: int, *, scene_len: int = 64,
                     action_len: int = 16) -> SimpleNamespace:
    return SimpleNamespace(
        entity_kind=SimpleNamespace(device=torch.device("cuda")),
        text_ids=None, scene_len=scene_len, action_len=action_len,
        batch_size=rows)


def test_graph_pool_creation_failure_is_visible_not_fatal(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def boom() -> object:
        raise RuntimeError("pool boom")

    monkeypatch.setattr(torch.cuda.graphs, "graph_pool_handle", boom)
    runner = CudaGraphBucketRunner(model, device="cuda", enabled=False,
                                   share_graph_pool=True)
    assert runner._graph_pool is None
    assert runner.graph_pool_error is not None
    assert "pool boom" in runner.graph_pool_error
    report = runner.graph_policy_report()
    assert report["share_graph_pool"] is True
    assert report["graph_pool_active"] is False
    assert "pool boom" in report["graph_pool_error"]


def test_compile_mode_validation_and_plumbing(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    assert validate_inference_compile_mode("default") == "default"
    assert validate_inference_compile_mode("max-autotune-no-cudagraphs") == (
        "max-autotune-no-cudagraphs")
    for bad in ("reduce-overhead", "bogus", None):
        with pytest.raises(ValueError, match="compile_mode"):
            validate_inference_compile_mode(bad)
    with pytest.raises(ValueError, match="reduce_overhead"):
        CudaGraphBucketRunner(model, device="cpu",
                              compile_mode="reduce-overhead")
    with pytest.raises(ValueError, match="compile_mode"):
        CudaGraphBucketRunner(model, device="cpu", compile_mode="fast")
    with pytest.raises(ValueError, match="reduce_overhead"):
        compile_inference_callable(model, enabled=False,
                                   mode="reduce-overhead")
    modes: list[str] = []

    def compiler(module: object, *, mode: str, dynamic: bool) -> object:
        modes.append(mode)
        return module

    runner = CudaGraphBucketRunner(
        model, device="cuda", compile_inference=True, compiler=compiler,
        compile_mode="max-autotune-no-cudagraphs")
    assert runner.compiled is True
    assert runner.compile_mode == "max-autotune-no-cudagraphs"
    assert modes == ["max-autotune-no-cudagraphs"]
    assert runner.graph_policy_report()["compile_mode"] == (
        "max-autotune-no-cudagraphs")


def test_per_shape_row_tiers_never_pollute_a_rare_shape(
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = Rl6MFast(tiny_config()).eval()
    hot = (16, 32, 48, 64, 80, 96)
    plan = CompactGraphPlan.explicit(
        [(31, 16, 48), (96, 16, 48), (96, 32, 48), (48, 16, 64), (96, 32, 96)])
    runner = CudaGraphBucketRunner(
        model, BucketSpec.tight(short_scenes=True), device="cuda", enabled=True,
        compact_plan=plan, use_bf16=False,
        batch_buckets=(16, 32, 64, 128, 256, 512),
        per_shape_batch_buckets={(31, 16): hot, (96, 16): hot, (96, 32): hot})
    # Hot shapes use the fine tiers...
    assert runner._shape_key(_fake_cuda_batch(40, scene_len=96, action_len=32)) == (
        96, 32, 48)
    assert runner._shape_key(_fake_cuda_batch(70, scene_len=96, action_len=16)) == (
        96, 16, 80)
    # ... while (48, 16) keeps its pre-R18 global key and therefore still hits
    # its planned (48, 16, 64) graph instead of falling back eagerly.
    assert runner._shape_key(_fake_cuda_batch(40, scene_len=48)) == (48, 16, 64)
    runner.graphs[(48, 16, 64)] = SimpleNamespace(replay=lambda: None)
    runner._static_batches[(48, 16, 64)] = object()
    runner._static_outputs[(48, 16, 64)] = _fake_output(64)
    monkeypatch.setattr(runner, "_copy_batch", lambda source, target: None)
    with torch.no_grad():
        assert runner.graph_key(_fake_cuda_batch(40, scene_len=48)) == (
            48, 16, 64)
        runner.run(_fake_cuda_batch(40, scene_len=48))
    assert runner.replays == 1
    assert runner.eager_fallbacks == 0

    # A hot shape without an override (here (96, 32) when only (31,16)/(96,16)
    # are hot) keeps the coarse global key and still hits its planned graph.
    partial = CompactGraphPlan.explicit(
        [(31, 16, 48), (96, 16, 48), (96, 32, 64)])
    partial_runner = CudaGraphBucketRunner(
        model, BucketSpec.tight(short_scenes=True), device="cuda", enabled=True,
        compact_plan=partial, use_bf16=False,
        batch_buckets=(16, 32, 64, 128, 256, 512),
        per_shape_batch_buckets={(31, 16): hot, (96, 16): hot})
    partial_runner.graphs[(96, 32, 64)] = SimpleNamespace(replay=lambda: None)
    partial_runner._static_batches[(96, 32, 64)] = object()
    partial_runner._static_outputs[(96, 32, 64)] = _fake_output(64, 32)
    monkeypatch.setattr(partial_runner, "_copy_batch",
                        lambda source, target: None)
    with torch.no_grad():
        assert partial_runner._shape_key(
            _fake_cuda_batch(40, scene_len=96, action_len=32)) == (96, 32, 64)
        assert partial_runner.graph_key(
            _fake_cuda_batch(40, scene_len=96, action_len=32)) == (96, 32, 64)
        partial_runner.run(_fake_cuda_batch(40, scene_len=96, action_len=32))
    assert partial_runner.eager_fallbacks == 0

    # The pre-fix global union maps the same batch to 48 and misses the plan.
    polluted = CudaGraphBucketRunner(
        model, BucketSpec.tight(short_scenes=True), device="cuda", enabled=True,
        compact_plan=plan, use_bf16=False,
        batch_buckets=(16, 32, 48, 64, 80, 96, 128, 256, 512))
    assert polluted._shape_key(_fake_cuda_batch(40, scene_len=48)) == (48, 16, 48)
    assert polluted.per_shape_batch_buckets is None


def test_per_shape_batch_bucket_validation_and_row_tiers_for() -> None:
    model = Rl6MFast(tiny_config()).eval()
    for bad in ({"x": (16,)}, {(64, 16): ()}, {(64, 16): (32, 16)},
                {(64, 16): "16"}, {(0, 16): (16,)}):
        with pytest.raises(ValueError, match="per_shape_batch_buckets"):
            CudaGraphBucketRunner(
                model, device="cpu", per_shape_batch_buckets=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        CudaGraphBucketRunner(model, device="cpu",
                              per_shape_batch_buckets=(16,))  # type: ignore[arg-type]
    runner = CudaGraphBucketRunner(
        model, device="cpu", batch_buckets=(16, 64),
        per_shape_batch_buckets={(96, 32): (16, 48)})
    assert runner.row_tiers_for((96, 32)) == (16, 48)
    assert runner.row_tiers_for((48, 16)) == (16, 64)


def test_r18plus_preset_bounds_hot_tiers_and_keeps_rare_shapes_coarse() -> None:
    preset = r18plus_compact_preset()
    buckets = BucketSpec.tight(short_scenes=True)
    plan = preset.plan(graphable=buckets.graphable, max_batch_rows=512)
    assert preset.name == "r18plus_compact"
    assert plan.graph_count == 38
    hot: dict[tuple[int, int], set[int]] = {}
    for scene, action, rows in plan.keys:
        if (scene, action) in preset.hot_shapes:
            hot.setdefault((scene, action), set()).add(rows)
    assert set(hot) == set(preset.hot_shapes)
    assert hot[(31, 16)] == set(R18PLUS_HOT_ROW_TIERS)
    # (64, 16) is graphable but not hot: it keeps the coarse tiers only.
    assert {rows for scene, action, rows in plan.keys
            if (scene, action) == (64, 16)} == {16, 32, 64, 128, 256}
    overrides = preset.per_shape_buckets(graphable=buckets.graphable,
                                         max_batch_rows=512)
    assert set(overrides) == set(preset.hot_shapes)
    assert overrides[(96, 32)] == R18PLUS_HOT_ROW_TIERS
    # The production preset is unchanged.
    production = graph_preset("production")
    assert production.plan(graphable=BucketSpec.tight().graphable,
                           max_batch_rows=512).graph_count == 10
    assert resolve_graph_preset("auto", split_scenes=True).name == (
        "r18plus_compact")
    assert resolve_graph_preset("auto", split_scenes=False).name == "production"
    with pytest.raises(ValueError, match="graph_preset"):
        graph_preset("nope")
