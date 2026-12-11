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
