"""Regression tests for minimal eval-only 2-item backport onto 2574aebc:
1. SegmentLearner._fast_control refuses FAST_INSTANCE_ADMISSION before sharded dispatch
   for BOTH serve_checkpoint AND --eval-start-package (eval_only=True).
2. preflight.served_checkpoint_problems stays pure-stdlib (no torch), validates kind,
   parents, readable schema, and config/segments dict shape; launch.served_checkpoint_facts
   handles malformed manifest parameters without AttributeError.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
FC = ROOT / "tools" / "friday" / "fastchain"
if str(FC) not in sys.path:
    sys.path.insert(0, str(FC))

import launch  # noqa: E402
import learner_config  # noqa: E402
import preflight  # noqa: E402
from stpd.rl.checkpoint_state import READABLE_SCHEMAS  # noqa: E402
from stpd.rl.segment_learner import FAST_INSTANCE_ADMISSION, SegmentLearner  # noqa: E402


def test_eval_only_fast_control_refuses_admission_for_both_cp_and_start_package() -> None:
    class _BoomShards:
        def control(self, op: str, req: dict[str, object]) -> dict[str, object]:
            raise AssertionError("shards.control must not be reached on eval_only admission")

    for cfg in (
        SimpleNamespace(eval_only=True, serve_checkpoint="cp-served"),
        SimpleNamespace(eval_only=True, serve_checkpoint=None),   # --eval-start-package
        SimpleNamespace(eval_only=False, serve_checkpoint="cp-served"),
    ):
        dummy = SegmentLearner.__new__(SegmentLearner)
        dummy.config = cfg
        dummy.shards = _BoomShards()
        dummy.fast_intake = None
        reply = SegmentLearner._fast_control(dummy, FAST_INSTANCE_ADMISSION, {"actor": "a1"})
        assert reply == {"admitted": False, "reason": "eval_only_refuses_training_segments"}


def test_learner_config_sets_eval_only_for_start_package() -> None:
    import run_profile

    knobs = run_profile.values(run_profile.load_profile(FC / "rl5-fastchain.toml"))
    knobs["eval_only"] = True
    frozen = json.loads((ROOT / knobs["frozen_learner_config"]).read_text())
    cfg, _ = learner_config.learner_base(frozen, frozen, knobs, {
        "run_name": "eval-start", "peer_dir": "-", "start_package": "/tmp/pkg",
        "wall_seconds": 600, "device": "cuda:0", "generation": "g0",
        "warmup_artifact_id": None, "rendezvous_path": "-", "ranks": 1,
        "resume_checkpoint": None,
    })
    assert cfg["eval_only"] is True
    assert "serve_checkpoint" not in cfg


def test_served_checkpoint_problems_torch_free_and_strict(tmp_path: Path) -> None:
    assert preflight.READABLE_CHECKPOINT_SCHEMAS == READABLE_SCHEMAS
    plan = {"resume_checkpoint": "cp1", "knobs": {"eval_only": True}}
    good = {
        "served_checkpoint": {
            "kind": "checkpoint",
            "parents": 0,
            "schema": "stpd/rl-segment-checkpoint-3",
            "config": {"segments": {"value_config_input": False}},
        }
    }
    assert preflight.served_checkpoint_problems(plan, good) == []

    for bad_served in (
        {**good["served_checkpoint"], "schema": "unsupported-99"},
        {**good["served_checkpoint"], "config": None},
        {**good["served_checkpoint"], "config": {"segments": True}},
    ):
        probs = preflight.served_checkpoint_problems(plan, {"served_checkpoint": bad_served})
        assert probs and "served CP cp1" in probs[0]

    # Malformed manifest parameters="bad" must not raise AttributeError in served_checkpoint_facts
    peer = tmp_path / "peer"
    (peer / "manifests").mkdir(parents=True)
    (peer / "manifests" / "cp1.json").write_text(json.dumps({
        "kind": "checkpoint", "parents": [], "parameters": "bad", "payloads": [],
    }))
    facts = launch.served_checkpoint_facts(plan, peer)
    assert "error" in facts["served_checkpoint"]

    # Pure-stdlib verification: preflight.served_checkpoint_problems must not import torch!
    code = (
        f"import sys; sys.modules['torch'] = None; sys.path.insert(0, {str(FC)!r}); "
        "import preflight; "
        "res = preflight.served_checkpoint_problems({'resume_checkpoint': 'cp1', 'knobs': {'eval_only': True}}, "
        "{'served_checkpoint': {'kind': 'checkpoint', 'parents': 0, "
        "'schema': 'stpd/rl-segment-checkpoint-3', 'config': {'segments': {}}}}); "
        "assert res == [], res"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
