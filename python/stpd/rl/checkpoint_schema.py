"""Torch-free schema identifiers for self-contained learner checkpoints."""

# RL4.1 self-contained format, registered in the shared VERSION-SLOT before publication.
SCHEMA = "stpd/rl-segment-checkpoint-3"
READABLE_SCHEMAS = frozenset(("stpd/rl-segment-checkpoint-2", SCHEMA))
