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
from stpd.p1.rl6_model import Rl6MFast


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


def _fake_cuda_batch(rows: int, *, text_ids: object | None = None):
    return SimpleNamespace(
        entity_kind=SimpleNamespace(device=torch.device("cuda")),
        text_ids=text_ids, scene_len=64, action_len=16, batch_size=rows)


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
