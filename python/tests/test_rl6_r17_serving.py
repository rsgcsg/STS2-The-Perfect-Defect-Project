"""R17 serving hot path: opt-in multi-tensor copies are byte-identical.

The ``vectorized_copies`` switch replaces one Python ``Tensor.copy_``/fill
dispatch per field with one ``torch._foreach_*`` dispatch per dtype.  It must
not change any byte, transfer count, padding clear or model output.  Sampling
consumes the same packed tensor, so this also protects its inputs.  These tests
exercise the parent process on CPU only.  They assert dispatch counts and
numerical equality, never CUDA throughput; the A/B gain still needs the site
A100 run.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import torch
from test_rl6_model_and_heads import tiny_batch, tiny_config

from stpd.p1 import rl6_forward, rl6_inference
from stpd.p1.rl6_forward import BucketSpec, CudaGraphBucketRunner
from stpd.p1.rl6_inference import (
    Rl6InferenceRuntime,
    _AsyncBatchStaging,
    _PinnedBatchStaging,
)
from stpd.p1.rl6_model import Rl6MFast


def _repeat_rows(batch, rows: int):
    """Expand a tiny batch to ``rows`` by repeating whole rows."""
    fields = {}
    for name, value in batch.__dict__.items():
        if value is None:
            fields[name] = None
        else:
            fields[name] = value.repeat(
                (rows // value.shape[0],) + (1,) * (value.ndim - 1))
    return replace(batch, **fields)


def _with_text(batch, rows: int):
    ids = (torch.arange(rows * 3).reshape(rows, 3) % 11)
    return replace(
        batch,
        text_ids=ids,
        text_valid=ids.remainder(2).eq(0),
        text_owner=torch.arange(rows) % 2,
    )


def _assert_same_batch(left, right) -> None:
    for name in left.__dict__:
        a, b = getattr(left, name), getattr(right, name)
        if a is None:
            assert b is None, name
        else:
            assert b is not None, name
            assert a.dtype == b.dtype, name
            assert a.shape == b.shape, name
            assert torch.equal(a, b), name


def test_vectorized_staging_matches_loop_and_cuts_dispatch_count():
    config = tiny_config()
    rows = 512
    batch = _with_text(_repeat_rows(
        tiny_batch(config, batch_size=2, scene_len=6, action_len=4), rows),
        rows)

    loop = _PinnedBatchStaging(max_rows=512, device=torch.device("cpu"))
    vector = _PinnedBatchStaging(
        max_rows=512, device=torch.device("cpu"), vectorized_copies=True)
    loop_device = loop.prepare(batch)
    vector_device = vector.prepare(batch)

    _assert_same_batch(loop_device, vector_device)
    # Same H2D transfers, fewer host-side Python dispatches.
    assert loop.transfers == vector.transfers == 7
    assert loop.copy_calls == 22
    assert vector.copy_calls == 7
    # The cached plan is per live row count and covers all four dtypes.
    slot = vector._slots[(6, 4)]
    assert len(slot["plans"][rows][0]) == 4
    assert sum(len(pairs) for _dtype, pairs, _used in slot["plans"][rows][0]) == 19


def test_vectorized_staging_feeds_identical_model_output():
    config = tiny_config()
    batch = _with_text(_repeat_rows(
        tiny_batch(config, batch_size=2, scene_len=6, action_len=4), 8), 8)
    model = Rl6MFast(config).eval()
    loop = _PinnedBatchStaging(max_rows=16, device=torch.device("cpu"))
    vector = _PinnedBatchStaging(
        max_rows=16, device=torch.device("cpu"), vectorized_copies=True)
    with torch.no_grad():
        loop_output = model(loop.prepare(batch), validate=False)
        vector_output = model(vector.prepare(batch), validate=False)
    assert torch.equal(loop_output.scores, vector_output.scores)
    assert torch.equal(loop_output.outcome_logits,
                       vector_output.outcome_logits)
    assert torch.equal(loop_output.hp, vector_output.hp)


def test_vectorized_staging_reuses_plans_across_live_row_counts():
    config = tiny_config()
    small = _repeat_rows(
        tiny_batch(config, batch_size=2, scene_len=6, action_len=4), 2)
    large = _repeat_rows(
        tiny_batch(config, batch_size=2, scene_len=6, action_len=4), 24)
    vector = _PinnedBatchStaging(
        max_rows=32, device=torch.device("cpu"), vectorized_copies=True)
    loop = _PinnedBatchStaging(max_rows=32, device=torch.device("cpu"))

    for source in (large, small, large):
        assert torch.equal(vector.prepare(source).entity_nums,
                           loop.prepare(source).entity_nums)
    # Three batches, but only the two live row counts allocate a plan.
    assert sorted(vector._slots[(6, 4)]["plans"]) == [2, 24]


def test_vectorized_graph_copy_matches_loop_after_larger_batch(monkeypatch):
    cleared = []

    def zero_group(values):
        assert len({value.dtype for value in values}) == 1
        cleared.append(values[0].dtype)
        return torch._foreach_zero_(values)

    monkeypatch.setattr(rl6_forward, "_FOREACH_ZERO", zero_group)

    config = tiny_config()
    model = Rl6MFast(config).eval()
    rows = 512
    small = _repeat_rows(
        tiny_batch(config, batch_size=2, scene_len=6, action_len=4), rows)

    def runner(flag: bool):
        graph_runner = CudaGraphBucketRunner(
            model, BucketSpec(scene=(6,), action=(4,)), device="cpu",
            enabled=False, vectorized_copies=flag)
        static = graph_runner._allocate_static_batch(small, (10, 7, 512))
        graph_runner._static_batches[(10, 7, 512)] = static
        graph_runner._static_keys[id(static)] = (static, (10, 7, 512))
        return graph_runner, static

    loop_runner, loop_static = runner(False)
    vector_runner, vector_static = runner(True)
    # First replay a full-size source whose padding slots are marked live, so
    # the next smaller replay must clear scene/action padding.
    full = replace(
        loop_static,
        scene_valid=loop_static.scene_valid.clone(),
        action_valid=loop_static.action_valid.clone(),
        action_src_idx=loop_static.action_src_idx.clone(),
        action_dst_idx=loop_static.action_dst_idx.clone(),
    )
    full.scene_valid[:, 6:] = True
    full.action_valid[:, 4:] = True
    full.action_src_idx[:, 4:] = 5
    full.action_dst_idx[:, 4:] = 5

    for graph_runner, static in ((loop_runner, loop_static),
                                 (vector_runner, vector_static)):
        graph_runner._copy_batch(full, static)
        graph_runner._copy_batch(small, static)

    _assert_same_batch(loop_static, vector_static)
    assert bool(vector_static.scene_valid[:, 6:].eq(False).all())
    assert bool(vector_static.action_valid[:, 4:].eq(False).all())
    assert bool(vector_static.action_src_idx[:, 4:].eq(-1).all())
    # 19 per-field copies versus 4 same-dtype dispatches on each replay.
    assert loop_runner.copy_calls == 2 * 19
    assert vector_runner.copy_calls == 2 * 4
    # One clear per dtype plus the two index fields filled with -1.
    assert loop_runner.clear_calls == 15
    assert len(set(cleared)) == len(cleared) > 1
    assert vector_runner.clear_calls == len(cleared) + 2


def test_vectorized_fetch_raw_pack_matches_default_without_cuda(monkeypatch):
    config = tiny_config()
    rows, action_len = 24, 4
    classes = config.outcome_classes
    width = action_len + classes + 1

    class _NoopStream:
        def synchronize(self) -> None:
            pass

    monkeypatch.setattr(
        rl6_inference.torch.cuda, "current_stream",
        lambda device=None: _NoopStream())

    batch = _repeat_rows(
        tiny_batch(config, batch_size=2, scene_len=6,
                   action_len=action_len), rows)
    output = SimpleNamespace(
        scores=torch.randn(rows, action_len),
        outcome_logits=torch.randn(rows, classes),
        hp=torch.randn(rows),
    )

    def fetch(flag: bool):
        fake = SimpleNamespace(
            device=torch.device("cuda"),
            max_batch_rows=32,
            config=SimpleNamespace(outcome_classes=classes),
            _raw_buffers={
                width: (torch.empty((32, width)),
                        torch.empty((32, width)))},
            vectorized_copies=flag,
            _raw_pack_calls=0,
        )
        packed = Rl6InferenceRuntime._fetch_raw(fake, batch, output)
        return fake, output, packed

    loop_fake, loop_output, loop_packed = fetch(False)
    vector_fake, vector_output, vector_packed = fetch(True)
    assert torch.equal(loop_packed, vector_packed)
    expected = torch.cat(
        [loop_output.scores, loop_output.outcome_logits,
         loop_output.hp.unsqueeze(-1)], dim=-1)
    assert torch.equal(loop_packed, expected)
    # One packed D2H follows either pack; only the D2D dispatch count changes.
    assert loop_fake._raw_pack_calls == 3
    assert vector_fake._raw_pack_calls == 1


def test_runtime_wires_vectorized_flag_to_runner_and_stats():
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", max_batch_rows=4, max_wait_ms=1.0,
        require_commit_ack=False, start=False, vectorized_copies=True)
    try:
        assert runtime.vectorized_copies is True
        assert runtime.runner.vectorized_copies is True
        assert runtime.stats()["vectorized_copies"] is True
        assert runtime.stats()["pinned_staging_copy_calls"] == 0
        assert runtime.stats()["raw_pack_calls"] == 0
    finally:
        runtime.close()

    stager = _AsyncBatchStaging(
        max_rows=8, device=torch.device("cpu"), vectorized_copies=True)
    try:
        assert stager.copy_calls == 0
        assert stager.report()["async_staging_copy_calls"] == 0
    finally:
        stager.close()
