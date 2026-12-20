"""R20 Track B contract: action-bucket-8, r20 presets, and the single GPU owner.

CPU-only tests.  They pin ``BucketSpec.tight(action_bucket_8=True)``, the two
R20 graph presets, exact MFast-192 FP32 parity between ``(S, 8)`` and masked
``(S, 16)`` graphs (including ``reuse_graph_shapes``), dummy-tail isolation,
and the ``Rl6NativeGpuOwner`` loop against an in-memory ``GatewayBackend``:
staging pointers/views, real CPU forward, D2H pointer packing, batch-boundary
in-place weight hot reload, simulated forward mode, ``fail_batch`` refusal and
clean shutdown draining.  CUDA capture/timing remains a Friday GPU gate.
"""
from __future__ import annotations

import ctypes
import json
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
import torch

from stpd.p1.rl6_forward import BucketSpec, CudaGraphBucketRunner
from stpd.p1.rl6_graph_policy import (
    R18PLUS_HOT_ROW_TIERS,
    R19_EXTRA_ROW_TIERS,
    CompactGraphPlan,
    graph_preset,
    r18plus_compact_preset,
    r19_compact_preset,
    resolve_graph_preset,
)
from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast, Rl6ModelConfig
from stpd.rl.rl6_checkpoint import Rl6Contract, Rl6WeightPublisher
from stpd.rl6_native.inference_owner import (
    RL6_OUTCOME_CLASSES,
    STAGING_PTR_FIELDS,
    GatewayBackend,
    PublicationPoller,
    Rl6NativeGpuOwner,
    Rl6NativeOwnerError,
    Rl6ReadyBatch,
)

_ACTION_FIELDS = (
    "action_kind", "action_src_idx", "action_dst_idx", "action_nums",
    "action_num_mask", "action_valid",
)

_R20_NATIVE_EXPECTED: dict[tuple[int, int], tuple[int, ...]] = {
    (31, 8): (16, 32, 64, 96, 128, 160, 192, 256),
    (48, 8): (16, 32, 64, 96, 128, 192, 256),
    (96, 8): (16, 32, 64, 96, 128),
    (31, 16): (16, 32, 64, 128),
    (48, 16): (16, 32, 64, 128),
    (96, 16): (16, 32, 64),
    (96, 32): (16, 32),
    (128, 32): (16,),
}
_R20_A16_EXPECTED: dict[tuple[int, int], tuple[int, ...]] = {
    (31, 16): (16, 32, 64, 96, 128, 160, 192, 256),
    (48, 16): (16, 32, 64, 96, 128, 192, 256),
    (96, 16): (16, 32, 64, 96, 128),
    (96, 32): (16, 32),
    (128, 32): (16,),
}


def _make_mfast192(*, seed: int) -> Rl6MFast:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return Rl6MFast(Rl6ModelConfig.mfast_192()).eval()


@pytest.fixture(scope="module")
def mfast192_model() -> Rl6MFast:
    return _make_mfast192(seed=2026)


def _make_batch(config: Rl6ModelConfig, *, rows: int, scene_len: int,
                action_len: int, seed: int) -> Rl6GpuBatch:
    generator = torch.Generator().manual_seed(seed)
    return Rl6GpuBatch(
        entity_kind=torch.randint(
            0, config.num_kinds, (rows, scene_len), generator=generator),
        entity_def=torch.randint(
            1, config.vocab_size, (rows, scene_len), generator=generator),
        entity_zone=torch.randint(
            0, config.num_zones, (rows, scene_len), generator=generator),
        entity_flags=torch.randint(
            0, 255, (rows, scene_len), generator=generator),
        entity_nums=torch.randn(
            rows, scene_len, config.num_numeric_features,
            generator=generator),
        entity_num_mask=torch.ones(
            rows, scene_len, config.num_numeric_features, dtype=torch.int8),
        scene_valid=torch.ones(rows, scene_len, dtype=torch.bool),
        global_nums=torch.randn(
            rows, config.num_global_features, generator=generator),
        global_mask=torch.ones(
            rows, config.num_global_features, dtype=torch.int8),
        action_kind=torch.randint(
            0, config.num_action_kinds, (rows, action_len),
            generator=generator),
        action_src_idx=torch.zeros(rows, action_len, dtype=torch.long),
        action_dst_idx=torch.zeros(rows, action_len, dtype=torch.long),
        action_nums=torch.randn(
            rows, action_len, config.num_action_numeric_features,
            generator=generator),
        action_num_mask=torch.ones(
            rows, action_len, config.num_action_numeric_features,
            dtype=torch.int8),
        action_valid=torch.ones(rows, action_len, dtype=torch.bool),
        entity_pos=torch.arange(scene_len).repeat(rows, 1),
        pos_mask=torch.ones(rows, scene_len, dtype=torch.bool),
        floor=torch.zeros(rows, dtype=torch.long),
        bosses_cleared=torch.zeros(rows, dtype=torch.long),
        ascension=torch.zeros(rows, dtype=torch.long),
    )


def _action_masked_8_vs_16(config: Rl6ModelConfig, *, scene_len: int,
                           rows: int = 16,
                           seed: int = 31) -> tuple[Rl6GpuBatch, Rl6GpuBatch]:
    batch16 = _make_batch(
        config, rows=rows, scene_len=scene_len, action_len=16, seed=seed)
    sliced = {
        name: (getattr(batch16, name)[:, :8].contiguous()
               if name in _ACTION_FIELDS else getattr(batch16, name))
        for name in batch16.__dict__}
    batch8 = replace(batch16, **sliced)
    masked = replace(
        batch16, action_valid=batch16.action_valid.clone())
    masked.action_valid[:, 8:] = False
    return batch8, masked


def _max_finite_diff(left: torch.Tensor,
                     right: torch.Tensor) -> float:
    left_finite = torch.isfinite(left)
    right_finite = torch.isfinite(right)
    assert torch.equal(left_finite, right_finite)
    both = left_finite & right_finite
    if not bool(both.any()):
        return 0.0
    return float((left[both] - right[both]).abs().max())


def _read_float_ptr(pointer: int, count: int) -> np.ndarray:
    return np.ctypeslib.as_array(
        (ctypes.c_float * int(count)).from_address(int(pointer))).copy()


class _FakeBackend:
    """In-memory GatewayBackend for owner tests."""

    def __init__(self, ready: list[Rl6ReadyBatch] | None = None) -> None:
        self.ready: list[Rl6ReadyBatch] = list(ready or [])
        self.completed: list[tuple[int, int, int, int]] = []
        self.failed: list[tuple[int, str]] = []
        self.versions: list[int] = []
        self.events: list[tuple[object, ...]] = []
        self.stats = {"decides_received": 11, "fake_counter": 7}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self.on_complete = None
        self.on_drain_and_stop = None
        self.on_destroy = None

    def start(self) -> None:
        self.events.append(("start",))

    def poll_batch(self, timeout_ms: int) -> Rl6ReadyBatch | None:
        with self._lock:
            return self.ready.pop(0) if self.ready else None

    def complete_batch(self, batch_id: int, scores: int,
                       outcome_logits: int, hp: int) -> None:
        with self._condition:
            self.completed.append(
                (batch_id, scores, outcome_logits, hp))
            self.events.append(("complete", batch_id))
            self._condition.notify_all()
        if self.on_complete is not None:
            self.on_complete(batch_id)

    def fail_batch(self, batch_id: int, reason: str) -> None:
        self.events.append(("fail", batch_id))
        self.failed.append((batch_id, reason))

    def set_policy_version(self, policy_version: int) -> None:
        self.events.append(("set_policy_version", policy_version))
        self.versions.append(policy_version)

    def get_stats(self) -> dict[str, object]:
        return dict(self.stats)

    def drain_and_stop(self, timeout_ms: int) -> None:
        self.events.append(("drain_and_stop", timeout_ms))
        if self.on_drain_and_stop is not None:
            self.on_drain_and_stop()

    def destroy(self) -> None:
        self.events.append(("destroy",))
        if self.on_destroy is not None:
            self.on_destroy()

    def wait_completed(self, count: int, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while len(self.completed) < count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True


# -- 1. BucketSpec action_bucket_8 ---------------------------------------


def test_bucket_spec_action_bucket_8_maps_and_default_is_unchanged() -> None:
    buckets8 = BucketSpec.tight(short_scenes=True, action_bucket_8=True)
    assert buckets8.scene == BucketSpec.tight(short_scenes=True).scene
    assert buckets8.action == (8, 16, 32, 64)
    for length in range(1, 9):
        assert buckets8.action_bucket(length) == 8
    for length in range(9, 17):
        assert buckets8.action_bucket(length) == 16
    for length in range(17, 33):
        assert buckets8.action_bucket(length) == 32
    for length in range(33, 65):
        assert buckets8.action_bucket(length) == 64
    assert buckets8.bucket_for(31, 1) == (31, 8)
    assert buckets8.bucket_for(48, 8) == (48, 8)
    assert buckets8.bucket_for(96, 9) == (96, 16)
    assert buckets8.graphable(31, 8) is True
    assert buckets8.graphable(31, 16) is True

    default = BucketSpec.tight(short_scenes=True)
    explicit_false = BucketSpec.tight(
        short_scenes=True, action_bucket_8=False)
    assert default == explicit_false
    assert default.action == (16, 32, 64)
    assert default.bucket_for(31, 8) == (31, 16)
    assert default.graphable(31, 8) is False
    with pytest.raises(ValueError, match="action_bucket_8"):
        BucketSpec.tight(short_scenes=True, action_bucket_8=1)  # type: ignore[arg-type]


# -- 2. R20 presets -------------------------------------------------------


def _shape_tiers(plan: CompactGraphPlan) -> dict[tuple[int, int], tuple[int, ...]]:
    grouped: dict[tuple[int, int], list[int]] = {}
    for scene, action, rows in plan.keys:
        grouped.setdefault((scene, action), []).append(rows)
    return {shape: tuple(tiers) for shape, tiers in grouped.items()}


def test_r20_native_presets_have_exact_keys_and_leave_old_presets_untouched() -> None:
    buckets8 = BucketSpec.tight(short_scenes=True, action_bucket_8=True)
    buckets16 = BucketSpec.tight(short_scenes=True)

    native = resolve_graph_preset("r20_native")
    assert native.name == "r20_native"
    native_plan = native.plan(
        graphable=buckets8.graphable, max_batch_rows=256)
    assert native_plan.graph_count == 34
    assert len(native_plan.keys) == 34
    assert _shape_tiers(native_plan) == _R20_NATIVE_EXPECTED
    assert resolve_graph_preset(
        "r20_native", split_scenes=True).name == "r20_native"
    assert resolve_graph_preset(
        "r20_native", split_scenes=False).name == "r20_native"

    control = resolve_graph_preset("r20_native_a16")
    assert control.name == "r20_native_a16"
    control_plan = control.plan(
        graphable=buckets16.graphable, max_batch_rows=256)
    assert control_plan.graph_count == 23
    assert _shape_tiers(control_plan) == _R20_A16_EXPECTED
    assert graph_preset("r20_native_a16").name == "r20_native_a16"

    # Existing presets stay byte-identical.
    r18 = graph_preset("r18plus_compact")
    r18_plan = r18.plan(
        graphable=buckets16.graphable, max_batch_rows=256)
    assert r18_plan.graph_count == 38
    assert r18plus_compact_preset().scene_action == r18.scene_action
    assert r18plus_compact_preset().hot_shapes == ((31, 16), (96, 16), (96, 32))
    assert r18plus_compact_preset().hot_row_tiers == R18PLUS_HOT_ROW_TIERS

    r19 = graph_preset("r19_compact")
    r19_plan = r19.plan(
        graphable=buckets16.graphable, max_batch_rows=256)
    assert r19_plan.graph_count == 51
    assert r19_compact_preset().describe()["shape_row_tiers"] == [
        [[48, 16], list(R19_EXTRA_ROW_TIERS)]]
    with pytest.raises(ValueError, match="graph_preset"):
        graph_preset("r20_unknown")


# -- 3. Exact MFast-192 parity: action 8 vs masked action 16 --------------


@pytest.mark.parametrize("scene_len", [31, 48, 96])
def test_mfast192_action8_matches_masked_action16(
        mfast192_model: Rl6MFast, scene_len: int) -> None:
    batch8, batch16 = _action_masked_8_vs_16(
        mfast192_model.config, scene_len=scene_len)
    with torch.no_grad():
        output8 = mfast192_model(batch8, validate=False)
        output16 = mfast192_model(batch16, validate=False)
    assert output8.scores.shape == (16, 8)
    assert output16.scores.shape == (16, 16)
    assert not bool(torch.isfinite(output16.scores[:, 8:]).any())
    score_delta = float(
        (output8.scores - output16.scores[:, :8]).abs().max())
    assert score_delta < 1e-5
    assert _max_finite_diff(
        output8.outcome_logits, output16.outcome_logits) < 1e-5
    assert float((output8.hp - output16.hp).abs().max()) < 1e-5


def test_reuse_graph_shapes_serves_31x8_from_31x16_and_keeps_logp_parity(
        mfast192_model: Rl6MFast,
        monkeypatch: pytest.MonkeyPatch) -> None:
    model = mfast192_model
    batch8, _masked16 = _action_masked_8_vs_16(
        model.config, scene_len=31, rows=16, seed=41)
    buckets = BucketSpec.tight(short_scenes=True, action_bucket_8=True)
    # No (31, 8, 16) graph exists: only the A/B control action-16 graph.
    plan = CompactGraphPlan.explicit([(31, 16, 16)])
    runner = CudaGraphBucketRunner(
        model, buckets, device="cpu", enabled=False,
        compact_plan=plan, reuse_graph_shapes=True,
        batch_buckets=(16, 32, 64, 128, 256),
        per_shape_batch_buckets={(31, 16): (16, 32, 64, 128, 256)})
    canonical = runner._shape_key(batch8)
    assert canonical == (31, 8, 16)
    assert canonical not in plan
    assert runner._reuse_key(batch8, canonical) == (31, 16, 16)
    assert runner._planned_key(batch8) == (31, 16, 16)

    static = runner._allocate_static_batch(batch8, (31, 16, 16))
    runner._copy_batch(batch8, static)
    assert not bool(static.action_valid[:, 8:].any())
    assert bool((static.action_src_idx[:, 8:] == -1).all())
    assert bool((static.action_dst_idx[:, 8:] == -1).all())

    class _CPUReplayGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            with torch.no_grad():
                runner._static_outputs[(31, 16, 16)] = model(
                    runner._static_batches[(31, 16, 16)], validate=False)

    graph = _CPUReplayGraph()
    key = (31, 16, 16)
    runner.graphs[key] = graph  # type: ignore[assignment]
    runner._static_batches[key] = static
    runner._static_outputs[key] = model(static, validate=False)
    monkeypatch.setattr(
        runner, "_batch_fallback_reason",
        lambda batch, value_config=False: None)
    with torch.no_grad():
        eager = model(batch8, validate=False)
        reused = runner.run(batch8, validate=False, clone=True)
    assert reused.scores.shape == (16, 8)
    assert runner.replays == 1
    assert runner.reuse_replays == 1
    assert runner.captures == 0
    assert runner.eager_fallbacks == 0
    assert graph.replays == 1
    valid = batch8.action_valid
    logp_eager = torch.log_softmax(eager.scores.float(), dim=-1)
    logp_reused = torch.log_softmax(reused.scores.float(), dim=-1)
    max_delta = float(
        (logp_eager - logp_reused).abs().masked_fill(~valid, 0.0).max())
    assert max_delta < 1e-5
    assert float((eager.hp - reused.hp).abs().max()) < 1e-5
    assert _max_finite_diff(
        eager.outcome_logits, reused.outcome_logits) < 1e-5


# -- 4. Dummy tail isolation ----------------------------------------------


def test_padded_dummy_tail_rows_are_bit_identical(
        mfast192_model: Rl6MFast) -> None:
    model = mfast192_model
    batch32 = _make_batch(
        model.config, rows=32, scene_len=31, action_len=8, seed=51)
    # The first 20 rows are the real batch; rows 20..31 are valid dummy rows.
    batch20 = replace(batch32, **{
        name: (value[:20].clone() if isinstance(value, torch.Tensor)
               else value)
        for name, value in batch32.__dict__.items()})
    # An independent batch with different row data in the dummy tail only.
    other = _make_batch(
        model.config, rows=32, scene_len=31, action_len=8, seed=52)
    alt_tail = replace(batch32, **{
        name: (
            torch.cat((value[:20], getattr(other, name)[20:]), dim=0)
            if isinstance(value, torch.Tensor) else value)
        for name, value in batch32.__dict__.items()})
    with torch.no_grad():
        out20 = model(batch20, validate=False)
        out32 = model(batch32, validate=False)
        out32_alt = model(alt_tail, validate=False)
    assert torch.equal(out20.scores, out32.scores[:20])
    assert torch.equal(out20.outcome_logits, out32.outcome_logits[:20])
    assert torch.equal(out20.hp, out32.hp[:20])
    assert torch.equal(out32.scores[:20], out32_alt.scores[:20])
    assert torch.equal(
        out32.outcome_logits[:20], out32_alt.outcome_logits[:20])
    assert torch.equal(out32.hp[:20], out32_alt.hp[:20])


# -- 5. Rl6NativeGpuOwner end-to-end --------------------------------------


def test_owner_moves_weights_before_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_mfast192(seed=7)
    moved = []
    original_to = type(model).to
    original_warmup = Rl6NativeGpuOwner.warmup_graphs

    def move(module, device):
        moved.append((module, device))
        return original_to(module, device)

    def warmup(owner):
        assert any(m is owner.model and d == owner.device for m, d in moved)
        return original_warmup(owner)

    monkeypatch.setattr(type(model), "to", move)
    monkeypatch.setattr(Rl6NativeGpuOwner, "warmup_graphs", warmup)
    for supplied in (model, None):
        owner = Rl6NativeGpuOwner(_FakeBackend(), supplied, device="cpu")
        owner.close()


def test_owner_end_to_end_cpu_forward_staging_and_telemetry() -> None:
    backend = _FakeBackend()
    model = _make_mfast192(seed=7)
    owner = Rl6NativeGpuOwner(
        backend, model, device="cpu", policy_version=3)
    try:
        assert isinstance(backend, GatewayBackend)
        assert owner.warmup_report is not None
        assert owner.warmup_report["enabled"] is False
        assert owner.warmup_report["planned_graphs"] == 34
        assert owner.warmup_report["parity"]["max_abs_logp_delta"] < 1e-5

        ptrs = owner.staging_slot_ptrs()
        assert len(ptrs) == 4
        assert all(len(slot_ptrs) == 20 for slot_ptrs in ptrs)
        assert len({slot_ptrs[0] for slot_ptrs in ptrs}) == 4
        slot0 = owner.staging_pool.slots[0]
        assert tuple(
            slot0.host[name].data_ptr() for name in STAGING_PTR_FIELDS
        ) == ptrs[0]
        assert slot0.host["entity_kind"].dtype == torch.int64
        assert slot0.host["entity_nums"].dtype == torch.float32
        assert slot0.host["entity_num_mask"].dtype == torch.int8
        assert slot0.host["scene_valid"].dtype == torch.uint8
        assert slot0.host["action_nums"].dtype == torch.float32
        assert owner.staging_slot_ptr_dicts()[0]["entity_def"] == ptrs[0][1]

        raw = _make_batch(
            model.config, rows=16, scene_len=31, action_len=8, seed=11)
        owner.write_staging_batch(0, raw)
        view = owner.staging_batch(0, 16, 31, 8)
        assert view.entity_kind.shape == (16, 31)
        assert view.entity_nums.shape == (16, 31, 36)
        assert view.action_nums.shape == (16, 8, 15)
        assert view.scene_valid.dtype is torch.bool
        assert view.action_valid.dtype is torch.bool
        assert torch.equal(view.entity_kind, raw.entity_kind)
        assert torch.equal(view.action_nums, raw.action_nums)
        assert torch.equal(view.action_valid, raw.action_valid)

        # A raw C++ style write through the ABI pointer is visible in the view.
        entity_def_ptr = ptrs[0][STAGING_PTR_FIELDS.index("entity_def")]
        raw_entity_def = (ctypes.c_int64 * (16 * 31)).from_address(
            entity_def_ptr)
        raw_entity_def[0] = 12345
        assert int(view.entity_def[0, 0]) == 12345
        owner.write_staging_batch(0, raw)
        assert int(view.entity_def[0, 0]) == int(raw.entity_def[0, 0])

        # valid_rows=12 of 16 staged rows: the tail is a valid dummy row block.
        with torch.no_grad():
            expected = model(view, validate=False)
        backend.ready.append(Rl6ReadyBatch(
            batch_id=1, slot_index=0, scene_len=31, action_len=8,
            padded_rows=16, valid_rows=12, policy_version=3))
        report = owner.run(max_batches=1)
        assert len(backend.completed) == 1
        assert backend.failed == []
        batch_id, scores_ptr, logits_ptr, hp_ptr = backend.completed[0]
        assert batch_id == 1
        scores = _read_float_ptr(scores_ptr, 12 * 8).reshape(12, 8)
        logits = _read_float_ptr(logits_ptr, 12 * RL6_OUTCOME_CLASSES).reshape(
            12, RL6_OUTCOME_CLASSES)
        hp = _read_float_ptr(hp_ptr, 12)
        expected_scores = expected.scores[:12].detach().numpy()
        assert np.max(np.abs(scores - expected_scores)) < 1e-5
        expected_logits = expected.outcome_logits[:12].detach().numpy()
        finite = np.isfinite(expected_logits) & np.isfinite(logits)
        assert np.array_equal(
            np.isfinite(expected_logits), np.isfinite(logits))
        assert np.max(np.abs(logits[finite] - expected_logits[finite])) < 1e-5
        assert np.max(
            np.abs(hp - expected.hp[:12].detach().numpy())) < 1e-5

        # Staging pointers are stable across batches (zero tensor alloc churn).
        assert owner.staging_slot_ptrs() == ptrs
        assert report["owner_batches"] == 1
        assert report["owner_valid_rows"] == 12
        assert report["owner_padded_rows"] == 16
        assert report["owner_completed_batches"] == 1
        assert report["owner_failed_batches"] == 0
        assert report["owner_submit_us_sum"] > 0.0
        assert report["owner_gpu_exec_ms_sum"] > 0.0
        assert report["owner_idle_polls"] == 0
        assert report["reload_count"] == 0
        assert report["reload_graph_captures"] == 0
        assert report["policy_version"] == 3
        assert report["cuda_graph_replays"] == 0
        assert report["cuda_graph_eager_fallbacks"] >= 1
        assert report["cuda_graph_eager_fallback_reasons"]["disabled_or_cpu"] >= 1
        assert report["backend"]["fake_counter"] == 7
        assert report["decides_received"] == 11
        assert report["runtime"]["owner_batches"] == 1
        assert report["owner"]["owner_batches"] == 1
        assert report["inference_workers"][0]["worker"] == 0
        assert report["inference_workers"][0]["owner_batches"] == 1
        assert report["inference_workers"][0]["policy_version"] == 3
        assert json.loads(json.dumps(report))["owner_batches"] == 1
    finally:
        final = owner.close()
    assert final["closed"] is True
    assert owner.staging_pool.released is True
    assert owner.closed is True
    event_kinds = [event[0] for event in backend.events]
    assert event_kinds[0] == "start"
    assert event_kinds.index("complete") < event_kinds.index("drain_and_stop")
    assert event_kinds.index("drain_and_stop") < event_kinds.index("destroy")


def test_owner_batch_boundary_in_place_weight_hot_reload(
        tmp_path: object) -> None:
    model = _make_mfast192(seed=9)
    param_ptr_before = next(model.parameters()).data_ptr()
    old_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()}
    new_state = {
        name: (value.detach() + 0.05 if value.is_floating_point()
               else value.detach().clone())
        for name, value in model.state_dict().items()}
    contract = Rl6Contract(model_arch="mfast_192", vocab_digest="0" * 64)
    publisher = Rl6WeightPublisher(
        tmp_path, expected_contract=contract, fsync=False)
    publisher.publish_weights_async(
        policy_version=2, optimizer_step=2, total_rows=16,
        model_state=new_state, contract=contract)
    publisher.flush_async(30.0)
    try:
        backend = _FakeBackend()
        owner = Rl6NativeGpuOwner(
            backend, model, device="cpu", policy_version=1,
            publish_dir=tmp_path, poll_interval_s=0.0)
        try:
            raw = _make_batch(
                model.config, rows=16, scene_len=31, action_len=8, seed=13)
            owner.write_staging_batch(0, raw)
            view = owner.staging_batch(0, 16, 31, 8)
            with torch.no_grad():
                old_expected = model(view, validate=False)
            backend.ready.append(Rl6ReadyBatch(
                batch_id=5, slot_index=0, scene_len=31, action_len=8,
                padded_rows=16, valid_rows=16, policy_version=2))
            report = owner.run(max_batches=1)

            assert owner.policy_version == 2
            assert backend.versions == [2]
            assert owner.reload_count == 1
            assert owner.reload_graph_captures == 0
            assert report["policy_version"] == 2
            assert report["reload_count"] == 1
            assert report["reload_graph_captures"] == 0
            assert report["publication"]["reloads"] == 1
            assert report["publication"]["last_error"] is None
            assert report["inference_workers"][0]["policy_version"] == 2
            assert report["inference_workers"][0]["reload_count"] == 1
            assert report["inference_workers"][0][
                "reload_graph_captures"] == 0

            # In-place copy keeps parameter object storage; values really moved.
            assert next(model.parameters()).data_ptr() == param_ptr_before
            current = model.state_dict()
            assert not torch.equal(
                current["entity_def.weight"], old_state["entity_def.weight"])
            assert torch.equal(
                current["entity_def.weight"], new_state["entity_def.weight"])
            with torch.no_grad():
                new_expected = model(view, validate=False)
            assert float(
                (new_expected.scores - old_expected.scores).abs().max()) > 1e-3

            assert len(backend.completed) == 1
            _bid, scores_ptr, logits_ptr, hp_ptr = backend.completed[0]
            scores = _read_float_ptr(scores_ptr, 16 * 8).reshape(16, 8)
            new_scores = new_expected.scores.detach().numpy()
            old_scores = old_expected.scores.detach().numpy()
            assert np.max(np.abs(scores - new_scores)) < 1e-5
            assert np.max(np.abs(scores - old_scores)) > 1e-3
            hp = _read_float_ptr(hp_ptr, 16)
            assert np.max(
                np.abs(hp - new_expected.hp.detach().numpy())) < 1e-5
            logits = _read_float_ptr(
                logits_ptr, 16 * RL6_OUTCOME_CLASSES).reshape(
                    16, RL6_OUTCOME_CLASSES)
            expected_logits = new_expected.outcome_logits.detach().numpy()
            finite = np.isfinite(expected_logits) & np.isfinite(logits)
            assert np.max(np.abs(
                logits[finite] - expected_logits[finite])) < 1e-5
            json.dumps(owner.report())
        finally:
            owner.close()
    finally:
        publisher.close()


def test_owner_reload_refuses_bad_version_and_non_finite_weights() -> None:
    model = _make_mfast192(seed=21)
    backend = _FakeBackend()
    owner = Rl6NativeGpuOwner(
        backend, model, device="cpu", policy_version=2)
    try:
        before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()}
        with pytest.raises(Rl6NativeOwnerError, match="reload_policy_version"):
            owner.reload_weights_in_place(before, 2)
        bad = {
            name: value.detach().clone()
            for name, value in before.items()}
        bad["entity_def.weight"][0, 0] = float("nan")
        with pytest.raises(Rl6NativeOwnerError, match="non_finite"):
            owner.reload_weights_in_place(bad, 3)
        assert owner.policy_version == 2
        assert owner.reload_count == 0
        assert backend.versions == []
        assert torch.equal(
            model.state_dict()["entity_def.weight"],
            before["entity_def.weight"])
    finally:
        owner.close()


def test_owner_refuses_invalid_batch_and_continues() -> None:
    backend = _FakeBackend()
    model = _make_mfast192(seed=23)
    owner = Rl6NativeGpuOwner(backend, model, device="cpu")
    try:
        raw = _make_batch(
            model.config, rows=16, scene_len=31, action_len=8, seed=17)
        owner.write_staging_batch(0, raw)
        view = owner.staging_batch(0, 16, 31, 8)
        with torch.no_grad():
            expected = model(view, validate=False)
        backend.ready.extend([
            Rl6ReadyBatch(70, 4, 31, 8, 16, 16, 0),  # slot out of range
            Rl6ReadyBatch(71, 0, 31, 8, 0, 16, 0),   # padded_rows invalid
            Rl6ReadyBatch(72, 0, 31, 8, 16, 16, 0),  # valid batch
        ])
        report = owner.run(max_batches=1)
        assert [item[0] for item in backend.failed] == [70, 71]
        assert all(reason for _bid, reason in backend.failed)
        assert [item[0] for item in backend.completed] == [72]
        assert report["owner_batches"] == 1
        assert report["owner_completed_batches"] == 1
        assert report["owner_failed_batches"] == 2
        assert report["last_batch_error"] is not None
        _bid, scores_ptr, _logits_ptr, _hp_ptr = backend.completed[0]
        scores = _read_float_ptr(scores_ptr, 16 * 8).reshape(16, 8)
        assert np.max(
            np.abs(scores - expected.scores.detach().numpy())) < 1e-5
    finally:
        owner.close()


def test_owner_simulated_forward_mode_returns_zero_finite_scores() -> None:
    backend = _FakeBackend()
    owner = Rl6NativeGpuOwner(
        backend, None, device="cpu", simulated_forward_ms=0.5,
        graph_preset="r20_native",
        plan=CompactGraphPlan.explicit([(31, 8, 16)]),
        max_batch_rows=16, num_slots=4, max_inflight_gpu_batches=3)
    try:
        assert owner.warmup_report is not None
        assert owner.warmup_report["skipped_reason"] == "simulated_forward"
        assert owner.model is None and owner.runner is None
        for index in range(4):
            backend.ready.append(Rl6ReadyBatch(
                index + 1, index % 4, 31, 8, 16, 16, 0))
        report = owner.run(max_batches=4)
        assert [item[0] for item in backend.completed] == [1, 2, 3, 4]
        assert backend.failed == []
        for _bid, scores_ptr, logits_ptr, hp_ptr in backend.completed:
            scores = _read_float_ptr(scores_ptr, 16 * 8)
            logits = _read_float_ptr(
                logits_ptr, 16 * RL6_OUTCOME_CLASSES)
            hp = _read_float_ptr(hp_ptr, 16)
            assert bool(np.all(np.isfinite(scores)))
            assert bool(np.all(scores == 0.0))
            assert bool(np.all(np.isfinite(logits)))
            assert bool(np.all(logits == 0.0))
            assert bool(np.all(np.isfinite(hp)))
            assert bool(np.all(hp == 0.0))
        assert report["owner_batches"] == 4
        assert report["owner_valid_rows"] == 64
        assert report["owner_padded_rows"] == 64
        assert report["owner_simulated_batches"] == 4
        assert 1 <= report["owner_inflight_peak"] <= 3
        assert report["cuda_graph_eager_fallbacks"] == 0
        assert report["cuda_graph_replays"] == 0
        assert report["policy_version"] == 0
        assert report["inference_workers"][0][
            "owner_simulated_batches"] == 4
        json.dumps(report)
    finally:
        owner.close()


def test_owner_clean_shutdown_drains_inflight_before_release_and_destroy(
        ) -> None:
    backend = _FakeBackend()
    owner = Rl6NativeGpuOwner(
        backend, None, device="cpu", simulated_forward_ms=60.0,
        graph_preset="r20_native",
        plan=CompactGraphPlan.explicit([(31, 8, 16)]),
        max_batch_rows=16, max_inflight_gpu_batches=3)
    complete_saw_released: list[bool] = []
    drain_saw_released: list[bool] = []
    destroy_saw_released: list[bool] = []
    backend.on_complete = lambda _batch_id: complete_saw_released.append(
        owner.staging_pool.released)
    backend.on_drain_and_stop = lambda: drain_saw_released.append(
        owner.staging_pool.released)
    backend.on_destroy = lambda: destroy_saw_released.append(
        owner.staging_pool.released)
    try:
        backend.ready.extend([
            Rl6ReadyBatch(1, 0, 31, 8, 16, 16, 0),
            Rl6ReadyBatch(2, 1, 31, 8, 16, 16, 0),
        ])
        owner.start()
        deadline = time.monotonic() + 2.0
        while owner.owner_batches < 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert owner.owner_batches == 2
        final = owner.stop(timeout_s=5.0)
        assert len(backend.completed) == 2
        assert final["owner_completed_batches"] == 2
        assert final["closed"] is True
        assert owner.staging_pool.released is True
        assert complete_saw_released == [False, False]
        assert drain_saw_released == [False]
        assert destroy_saw_released == [True]
        event_kinds = [event[0] for event in backend.events]
        assert event_kinds[0] == "start"
        last_complete = max(
            index for index, kind in enumerate(event_kinds)
            if kind == "complete")
        assert last_complete < event_kinds.index("drain_and_stop")
        assert event_kinds.index("drain_and_stop") < event_kinds.index(
            "destroy")
        assert final["backend"]["fake_counter"] == 7
        json.dumps(final)
        # Second close is an idempotent no-op.
        assert owner.close()["closed"] is True
    finally:
        if not owner.closed:
            owner.close()


# -- PublicationPoller ----------------------------------------------------


def test_publication_poller_throttles_and_tracks_pointer_changes(
        tmp_path: object) -> None:
    path = tmp_path / "latest.json"  # type: ignore[operator]
    pointer = {"policy_version": 3, "checkpoint": "versions/a/checkpoint"}
    path.write_text(json.dumps(pointer))
    clock = [10.0]
    poller = PublicationPoller(
        tmp_path, poll_interval_s=0.5, clock=lambda: clock[0])
    update = poller.poll(current_version=2)
    assert update is not None
    assert update.policy_version == 3
    assert update.checkpoint_relative == "versions/a/checkpoint"
    polls = poller.polls
    # Inside the interval no filesystem stat happens.
    assert poller.poll(current_version=2) is None
    assert poller.polls == polls
    clock[0] += 0.6
    # Same pointer version is not a reload candidate.
    assert poller.poll(current_version=3) is None
    assert poller.polls == polls + 1
    # A newer pointer with a changed size/mtime is picked up after the interval.
    new_pointer = {
        "policy_version": 4,
        "checkpoint": "versions/bbbbbbbbbb/checkpoint",
    }
    path.write_text(json.dumps(new_pointer))
    clock[0] += 0.6
    update = poller.poll(current_version=3)
    assert update is not None and update.policy_version == 4
    assert update.checkpoint_path is not None
    # Missing latest.json is a clean no-op.
    path.unlink()
    clock[0] += 0.6
    assert poller.poll(current_version=4) is None
