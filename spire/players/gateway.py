"""Synchronous CPU inference on ABI 4 batches from the native A0 gateway."""

import torch

from spire.learning.critic import Critic, predict

from . import MFastPlayer
from .actor import DenseBatch


def _inputs(gateway, batch, *, compact) -> DenseBatch:
    if not 0 <= batch.slot_index < len(gateway.slots):
        raise ValueError("expected a gateway-owned CPU staging slot")
    rows, scene, actions = batch.padded_rows, batch.scene_len, batch.action_len
    if (not 1 <= batch.valid_rows <= rows <= gateway.max_rows
            or not 1 <= scene <= gateway.max_scene or not 1 <= actions <= gateway.max_action):
        raise ValueError("invalid gateway batch dimensions")

    # CPU eager kernels can skip the unused tail of every column. Old
    # checkpoints keep the original batch shape for numerical continuity.
    if compact:
        rows = batch.valid_rows
    # gather_compact_rows writes each column as a packed prefix of its
    # allocation. Its row stride is the dispatched width, not max_scene or
    # max_action. Keep these views only while we own the slot.
    fields = {}
    for name, array in gateway.slots[batch.slot_index].arrays.items():
        tensor = torch.from_numpy(array)
        if name.startswith("entity_") or name in ("pos_mask", "scene_valid"):
            width = scene
        elif name.startswith("action_"):
            width = actions
        else:
            fields[name] = tensor[:rows]  # global features, progress, clock
            continue
        tail = tensor.shape[2:]
        fields[name] = tensor.view(-1, *tail)[:rows * width].view(rows, width, *tail)
    inputs = DenseBatch(**fields)
    if inputs.step_fraction is None:
        raise ValueError("gateway batch lacks the decision clock")
    return inputs


@torch.inference_mode()
def serve_batch(gateway, batch, player: MFastPlayer, critic: Critic, *, retention: float = .995,
                compact: bool = False) -> int:
    """Serve one poll_batch result using matched raw heads and the gateway clock.

    Native completion samples actions, derives outcome probabilities and values,
    and releases the slot. The count is submitted rows, not committed receipts.
    On error the poll owner handles fail_batch. Never retry a submission.
    """
    if batch.policy_version != player.version:
        raise ValueError("gateway batch and player policy versions differ")
    inputs = _inputs(gateway, batch, compact=compact)
    inputs.validate(player.actor.config)
    prediction = predict(player.actor, critic, inputs, retention=retention)
    count = batch.valid_rows
    rc = gateway.complete_batch(batch.batch_id, prediction.scores[:count].numpy(),
                                prediction.outcome_logits[:count].numpy(),
                                prediction.hp[:count].numpy(), action_stride=batch.action_len)
    if rc != 0:
        raise RuntimeError(f"gateway complete_batch failed for batch {batch.batch_id}: {rc}")
    return count
