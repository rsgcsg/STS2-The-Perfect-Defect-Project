"""Sprint 4C: ``torch.compile`` opt-in and multi-batch CUDA-graph replay contract.

CPU runs cannot capture a CUDA graph, so these tests pin the graceful fallback:
compile is a no-op, and ``CudaGraphBucketRunner.run_many`` returns the same
outputs as eager for every requested microbatch size (256/512/1024 semantics are
the same code path; the CPU test uses small batches for speed).
"""
from __future__ import annotations

import copy

import torch
from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    enable_torch_compile,
    pack_token_budget_microbatches,
    precision_scope,
)
from stpd.p1.rl6_model import Rl6MFast
from test_rl6_model_and_heads import tiny_batch, tiny_config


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
    import os
    from stpd.p1.rl6_forward import isolate_compile_cache

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    ind0, tri0 = isolate_compile_cache(rank=0)
    ind1, tri1 = isolate_compile_cache(rank=1)
    assert ind0 != ind1 and tri0 != tri1
    assert ind0.is_dir() and ind1.is_dir()
    assert tri0.is_dir() and tri1.is_dir()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(ind1)
    assert os.environ["TRITON_CACHE_DIR"] == str(tri1)
