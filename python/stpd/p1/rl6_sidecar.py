"""Canonical RL6 rollout sidecar contract shared by inference and training.

Wave 4B's ``Rl6InferenceRuntime`` wrote ``stpd/p1-rl6-rollout-1`` while Wave
4C's :class:`~stpd.rl.rl6_runner.Rl6ShardDataset` read
``stpd/rl6-rollout-sidecar-1``.  That parallel-authoring gap meant the live
emitter's own bytes were not directly admissible by the learner.  One schema is
canonical now; readers still admit the historical Wave 4B name so shards that
were already written remain readable, but nothing emits it any more.

This module is intentionally dependency-free: both sides import the same
constants without importing each other's heavy runtime/training modules.
"""
from __future__ import annotations

RL6_SIDECAR_SCHEMA = "stpd/rl6-rollout-sidecar-1"
# Historical Wave 4B emitter name.  Read-only compatibility, never emitted.
RL6_LEGACY_SIDECAR_SCHEMAS = ("stpd/p1-rl6-rollout-1",)
RL6_SIDECAR_SCHEMAS = (RL6_SIDECAR_SCHEMA, *RL6_LEGACY_SIDECAR_SCHEMAS)

__all__ = [
    "RL6_LEGACY_SIDECAR_SCHEMAS",
    "RL6_SIDECAR_SCHEMA",
    "RL6_SIDECAR_SCHEMAS",
]
