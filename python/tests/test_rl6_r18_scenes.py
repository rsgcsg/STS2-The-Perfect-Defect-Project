"""Mixed-length batches must preserve decisions, legal masks and rank membership."""
from types import SimpleNamespace

import numpy as np
import torch
from test_rl6_model_and_heads import tiny_batch, tiny_config
from test_rl6_r17_serving import _repeat_rows, _with_text

from stpd.p1.rl6_forward import BucketSpec, CudaGraphBucketRunner, SceneSplit
from stpd.p1.rl6_model import Rl6MFast
from stpd.rl.rl6_runner import Rl6ShardDataset


def test_split_preserves_model_output_and_original_indices():
    cfg = tiny_config()
    model = Rl6MFast(cfg).eval()
    runner = CudaGraphBucketRunner(
        model, BucketSpec.tight(short_scenes=True), device="cpu", enabled=False,
        batch_buckets=(16, 32, 64, 96, 128, 192, 256, 512))
    small = _repeat_rows(tiny_batch(cfg), 128)
    batch = runner._allocate_static_batch(small, (96, 32, 128))
    batch.scene_valid[::4, 31] = True
    batch.action_valid[::4, 16] = True
    batch.global_nums[:, 0] = torch.arange(128) / 128
    keys = ((31, 16, 96), (96, 32, 32))
    plan, packed = SceneSplit.plan(batch, runner.batch_buckets, keys)
    assert plan is not None and plan.short == 96
    assert plan.original is batch
    with torch.no_grad():
        ref = runner.run(batch)
        split = plan.run(runner, packed)
        for name, expected in vars(ref).items():
            actual = getattr(split, name)[plan.restore]
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        assert torch.equal(split.scores[plan.restore].argmax(1), ref.scores.argmax(1))
    assert SceneSplit.plan(batch, runner.batch_buckets, keys[:1])[0] is None
    assert SceneSplit.plan(_with_text(batch, 128), runner.batch_buckets, keys)[0] is None
    batch.scene_valid[:, 31] = True
    assert SceneSplit.plan(batch, runner.batch_buckets, keys)[0] is None


def test_short_grouping_does_not_move_rows_across_local_updates():
    counts = np.array([[32, 1], [31, 16], [22, 17], [12, 9]])
    page = SimpleNamespace(row_count=4, row_shape_counts=lambda: counts)
    dataset = object.__new__(Rl6ShardDataset)
    dataset._pages = [page, page]
    dataset._arr_page_index = np.repeat([0, 1], 4)
    dataset._arr_page_row = np.tile(np.arange(4), 2)
    rows = [0, 7, 6, 1, 4, 2, 5, 3]
    dataset.bucket_spec = BucketSpec.tight()
    original = dataset.sort_indices_by_bucket(rows)
    dataset.bucket_spec = BucketSpec.tight(short_scenes=True)
    assert dataset.sort_indices_by_bucket(rows) == original
    # Three stable scene tiers (<=31 -> 32..48 -> >48) with action<=16 first
    # inside each tier.  The first step's (32,1) row moves behind the two
    # <=31 rows, and the 22/17 row stays ahead of it; membership is unchanged.
    grouped = dataset.group_short_scenes(rows, 4)
    assert grouped == [7, 1, 6, 0, 5, 3, 2, 4]
    assert sorted(grouped) == sorted(rows)


def test_learner_dispatch_reads_independent_bucket_options(tmp_path):
    import pytest
    from stpd.rl.rl6_runner import Rl6RunnerError, live_config_from_learner

    def dispatch(**options):
        return live_config_from_learner(SimpleNamespace(), tmp_path, {"rl6": options})

    baseline = dispatch(tight_buckets=True)
    assert baseline.tight_buckets and not baseline.short_scenes
    assert dispatch(tight_buckets=True, short_scenes=True).short_scenes
    with pytest.raises(Rl6RunnerError, match="short_scenes_requires_tight"):
        dispatch(tight_buckets=False, short_scenes=True)
