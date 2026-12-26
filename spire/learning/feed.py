"""Read a sealed R20 CPU game as one batch of consecutive producer chunks.

Use read_batch(..., start=0, stop=2) to replay the two chunks originally
selected by the 64-row CPU learner. Omitting stop includes the terminal.
The entire game and its behavior are checked before selecting the batch.
"""
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from spire.library import Library
from spire.players import load_policy
from spire.players.batch import CPU_BATCH_SIZE, pack

from .critic import load_critic, predict
from .native import FILES, Row, read_capture
from .targets import Segment, Targets, derive_targets


@dataclass(frozen=True)
class Batch:
    rows: list[Row]
    segments: list[Segment]
    targets: Targets
    provenance: dict

    def summary(self) -> dict:
        t = self.targets
        combat = torch.tensor([r.combat for r in self.rows])
        return dict(self.provenance, rows=len(self.rows), chunks=len(self.segments),
                    first_step=self.segments[0].start, terminal_rows=int(t.terminal.sum()),
                    policy_rows=int(t.policy_mask.sum()), hp_valid_rows=int(t.hp_valid.sum()),
                    combat_rows=int(combat.sum()), combat_hp_valid_rows=int((t.hp_valid & combat).sum()),
                    mean_zero_target=float(t.outcome_soft[:, 0].mean()))


@torch.inference_mode()
def _audit(player, critic, rows, segments, retention):
    recorded = torch.from_numpy(np.concatenate([s.probabilities for s in segments]))
    errors = torch.zeros(3)
    for i in range(0, len(rows), CPU_BATCH_SIZE):
        block = rows[i:i + CPU_BATCH_SIZE]
        batch = pack([r.inputs for r in block])
        actual = predict(player.actor, critic, batch, retention=retention)
        chosen = actual.scores.log_softmax(1)[torch.arange(len(block)), [r.action for r in block]]
        errors = torch.maximum(errors, torch.stack([
            (chosen - torch.tensor([r.logp for r in block])).abs().max(),
            (actual.value - torch.tensor([r.value for r in block])).abs().max(),
            (actual.probabilities - recorded[i:i + len(block)]).abs().max()]))
    if not errors.max() <= 1e-4:
        raise ValueError(f"behavior differs from recorded logp, value or outcomes: {errors.tolist()}")
    return dict(zip(("logp", "value", "probabilities"), errors.tolist(), strict=True))


def read_batch(library: Library, name: str, *, expected_sha256: str, retention: float,
               start: int = 0, stop: int | None = None) -> Batch:
    """Chunk indices are zero-based, stop exclusive. Row order is unchanged."""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "capture"
        library.restore(name, root, expected_sha256=expected_sha256, files=FILES)
        checkpoint = root / "start/checkpoint.safetensors"
        player = load_policy(checkpoint, root / "start/vocab.json")
        trial, rows, segments = read_capture(root, player.version, player.vocab.digest)
        if stop is None:
            stop = len(segments)
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(segments):
            raise ValueError("expected a nonempty range of available chunks")
        initial = trial["start"]
        choice = initial["choice"]
        with safe_open(checkpoint, framework="pt") as tensors:
            meta = json.loads(tensors.get_tensor("__meta__").numpy().tobytes())
        origin = meta["cooling_state"]["training_origin"]
        if choice["mode"] == "resume":
            if choice["parent_sha256"] != initial["checkpoint_sha256"] or choice["parent_version"] != player.version:
                raise ValueError("resume differs from the selected behavior checkpoint")
        elif choice != origin:
            raise ValueError("start differs from behavior checkpoint origin")
        behavior_retention = initial["model"]["action_retention_1000"]
        errors = _audit(player, load_critic(checkpoint), rows, segments, behavior_retention)

    selected = segments[start:stop]
    first, last = selected[0].start, selected[-1]
    targets = derive_targets(selected, retention, r20_trace=True)
    provenance = dict(source=name, source_sha256=expected_sha256, seed=trial["episode"]["seed"],
                      rollout_sha256=trial["selected"]["rollout.shm"],
                      checkpoint_sha256=initial["checkpoint_sha256"], weights="raw",
                      policy_version=player.version, start_choice=choice, training_origin=origin,
                      behavior_retention=behavior_retention, retention=retention,
                      capture_rows=len(rows), capture_chunks=len(segments), start=start, stop=stop,
                      max_abs_error=errors)
    return Batch(rows[first:last.start + len(last.values)], selected, targets, provenance)
