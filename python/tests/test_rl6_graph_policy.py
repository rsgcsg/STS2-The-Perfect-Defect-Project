"""Host-side contract for the opt-in compact CUDA-graph plan.

These tests import no CUDA and capture no graph: they pin the finite key set,
validation and JSON-safe description that the runtime integration will use.
"""
from __future__ import annotations

import pytest

from stpd.p1.rl6_graph_policy import (
    MAX_ROW_TIER,
    PRODUCTION_ROW_TIERS,
    PRODUCTION_SCENE_ACTION,
    CompactGraphPlan,
    GraphShapeTally,
)


def test_production_plan_is_the_twelve_evidence_based_startup_keys():
    plan = CompactGraphPlan.production()
    assert plan.scene_action == PRODUCTION_SCENE_ACTION == ((64, 16), (96, 16))
    assert plan.row_tiers == PRODUCTION_ROW_TIERS == (
        16, 32, 64, 128, 256, 512)
    assert plan.graph_count == 12
    assert plan.keys == tuple(
        (scene, action, rows)
        for scene, action in ((64, 16), (96, 16))
        for rows in (16, 32, 64, 128, 256, 512))
    assert plan.contains((96, 16, 512)) is True
    assert plan.contains((96, 16, 1024)) is False
    assert plan.contains((128, 16, 16)) is False
    assert plan.contains([96, 16, 512]) is False  # keys are tuples, not lists


def test_production_plan_describes_itself_without_cuda():
    description = CompactGraphPlan.production().describe()
    assert description["scene_action"] == [[64, 16], [96, 16]]
    assert description["row_tiers"] == [16, 32, 64, 128, 256, 512]
    assert description["graph_count"] == 12
    assert len(description["keys"]) == 12
    assert description["keys"][0] == [64, 16, 16]
    assert description["keys"][-1] == [96, 16, 512]


@pytest.mark.parametrize(
    ("scene_action", "row_tiers", "message"),
    [
        ((), (16,), "scene_action_must_not_be_empty"),
        (((64, 16), (64, 16)), (16,), "scene_action_must_be_unique"),
        (((96, 16), (64, 16)), (16,), "scene_action_must_be_sorted"),
        (((64,),), (16,), "scene_action_must_be_pairs"),
        (((0, 16),), (16,), "scene_must_be_positive"),
        (((64, 0),), (16,), "action_must_be_positive"),
        (((64, True),), (16,), "action_must_be_positive"),
        (((64, 16),), (), "row_tiers_must_not_be_empty"),
        (((64, 16),), (32, 16), "row_tiers_must_be_sorted"),
        (((64, 16),), (16, 16), "row_tiers_must_be_unique"),
        (((64, 16),), (0,), "row_must_be_positive"),
        (((64, 16),), (MAX_ROW_TIER + 1,), "exceeds_service_limit"),
    ],
)
def test_plan_rejects_ambiguous_or_out_of_range_keys(
        scene_action: tuple[tuple[int, int], ...], row_tiers: tuple[int, ...],
        message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CompactGraphPlan(scene_action, row_tiers)


def test_from_keys_builds_the_sorted_dense_cross_product():
    plan = CompactGraphPlan.from_keys(
        [(96, 16, 32), (64, 16, 16), (96, 16, 16), (64, 16, 32)])
    assert plan.scene_action == ((64, 16), (96, 16))
    assert plan.row_tiers == (16, 32)
    assert plan.graph_count == 4


def test_from_keys_refuses_a_sparse_set_instead_of_inventing_keys():
    # A sparse caller probably meant "these exact four graphs".  The runner
    # plans by cross product, so say so instead of capturing extra shapes.
    with pytest.raises(ValueError, match="cross_product"):
        CompactGraphPlan.from_keys([(64, 16, 16), (96, 16, 32)])
    with pytest.raises(ValueError, match="triples"):
        CompactGraphPlan.from_keys([(64, 16)])
    with pytest.raises(ValueError, match="must_not_be_empty"):
        CompactGraphPlan.from_keys([])


def test_serving_plan_is_the_ten_keys_r15_w8_actually_captured():
    serving = CompactGraphPlan.serving(512)
    assert serving.graph_count == 10
    assert serving.keys == tuple(
        (scene, action, rows)
        for scene, action in ((64, 16), (96, 16))
        for rows in (16, 32, 64, 128, 256))
    assert serving.row_tiers == (16, 32, 64, 128, 256)
    # The historical compiled warmup contract still names the 512 tier.
    assert CompactGraphPlan.production().graph_count == 12
    assert CompactGraphPlan.serving(128).graph_count == 8
    assert CompactGraphPlan.serving(64).graph_count == 6
    with pytest.raises(ValueError, match="positive"):
        CompactGraphPlan.serving(0)
    with pytest.raises(ValueError, match="serving_row_tier"):
        CompactGraphPlan.serving(8)


def test_explicit_plan_keeps_sparse_keys_instead_of_a_cross_product():
    with pytest.raises(ValueError, match="row_tier_exceeds_service_limit"):
        CompactGraphPlan.explicit([(64, 16, MAX_ROW_TIER + 1)])
    plan = CompactGraphPlan.explicit([(96, 16, 32), (64, 16, 16)])
    assert plan.keys == ((64, 16, 16), (96, 16, 32))
    assert plan.graph_count == 2
    assert plan.contains((96, 16, 32)) is True
    assert plan.contains((64, 16, 32)) is False  # not invented by a cross product
    assert plan.scene_action == ((64, 16), (96, 16))
    assert plan.row_tiers == (16, 32)
    assert plan.describe()["keys"] == [[64, 16, 16], [96, 16, 32]]
    assert plan.describe()["cross_product"] is False
    assert CompactGraphPlan.production().describe()["cross_product"] is True


def test_from_counts_keeps_required_then_the_hottest_keys_deterministically():
    counts = {
        (64, 16, 64): 100,
        (96, 16, 64): 100,
        (64, 16, 32): 50,
        (128, 16, 64): 0,
    }
    # Equal counts break lexicographically, not by dict insertion order.
    assert CompactGraphPlan.from_counts(counts, max_graphs=2).keys == (
        (64, 16, 64), (96, 16, 64))
    assert CompactGraphPlan.from_counts(
        counts, max_graphs=2, required=[(64, 16, 32)]).keys == (
            (64, 16, 32), (64, 16, 64))
    assert CompactGraphPlan.from_counts(
        counts, max_graphs=2,
        allowed=[(96, 16, 64), (128, 16, 64)]).keys == ((96, 16, 64),)
    with pytest.raises(ValueError, match="required_exceeds_max_graphs"):
        CompactGraphPlan.from_counts(
            counts, max_graphs=1,
            required=[(64, 16, 32), (96, 16, 64)])
    with pytest.raises(ValueError, match="required_not_allowed"):
        CompactGraphPlan.from_counts(
            counts, max_graphs=2, allowed=[(96, 16, 64)],
            required=[(64, 16, 32)])
    with pytest.raises(ValueError, match="nonnegative"):
        CompactGraphPlan.from_counts({(64, 16, 64): -1}, max_graphs=1)
    with pytest.raises(ValueError, match="from_counts_is_empty"):
        CompactGraphPlan.from_counts({(64, 16, 64): 0}, max_graphs=1)
    with pytest.raises(ValueError, match="max_graphs"):
        CompactGraphPlan.from_counts(counts, max_graphs=0)


def test_shape_tally_counts_outcomes_and_bounds_distinct_keys():
    tally = GraphShapeTally(max_keys=2)
    tally.observe((64, 16, 64), "hit", (64, 16, 64))
    tally.observe((96, 16, 64), "miss", (96, 16, 64))
    tally.observe((128, 16, 64), "miss", (128, 16, 64))  # requested table full
    tally.observe((64, 32, 64), "other")
    report = tally.report(top=2)
    assert report["schema"] == GraphShapeTally.SCHEMA
    assert report["batches"] == 4
    assert (report["hits"], report["misses"], report["other"]) == (1, 2, 1)
    assert report["hit_rate"] == 0.25
    assert report["requested_keys"] == 2
    assert report["overflow_batches"] == 2
    assert report["top_requested"][0] == [64, 16, 64, 1, 0, 0]
    assert report["top_missed_targets"] == [[96, 16, 64, 1]]
    assert tally.traffic(by="target") == {
        (64, 16, 64): 1, (96, 16, 64): 1}
    assert tally.misses() == {(96, 16, 64): 1}
    assert tally.traffic_rows() == [
        [64, 16, 64, 1], [96, 16, 64, 1]]
    with pytest.raises(ValueError, match="outcome"):
        tally.observe((64, 16, 64), "unknown")
    with pytest.raises(ValueError, match="top"):
        tally.report(top=0)
    with pytest.raises(ValueError, match="by_must"):
        tally.traffic(by="bogus")


def test_shape_tally_reports_a_full_target_table_separately():
    tally = GraphShapeTally(max_keys=1)
    tally.observe((64, 16, 64), "hit", (64, 16, 64))
    tally.observe((64, 16, 64), "miss", (96, 16, 64))
    report = tally.report()
    assert report["requested_keys"] == 1
    assert report["target_keys"] == 1
    assert report["target_overflow_batches"] == 1
    assert tally.traffic(by="target") == {(64, 16, 64): 1}
