"""CPU FP32 inference for validated MFast rows, in original catalog order.

Callers supply singletons from the native reader or prepare(). Text
owners index the flattened padded scene, unlike row-local action roles.
The scalar player remains authoritative for individual game decisions.
"""
from collections.abc import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from .actor import Actor, DenseBatch


CPU_BATCH_SIZE = 8


def pack(rows: list[DenseBatch]) -> DenseBatch:
    packed = {}
    for name, first in vars(rows[0]).items():
        if first is None or name.startswith("text_"):
            continue
        values = [getattr(row, name) for row in rows]
        if all(v.shape == first.shape for v in values):
            packed[name] = torch.cat(values)
        else:
            fill = -1 if name in ("action_src_idx", "action_dst_idx") else 0
            packed[name] = pad_sequence([v.squeeze(0) for v in values],
                                        batch_first=True, padding_value=fill)
    # Text rows are sparse: some observations have none, some have many.
    text = [(i, row) for i, row in enumerate(rows) if row.text_ids is not None]
    if text:
        width = packed["entity_kind"].shape[1]
        packed["text_owner"] = torch.cat([row.text_owner + i * width for i, row in text])
        for name in ("text_ids", "text_valid"):
            packed[name] = pad_sequence([tokens for _, row in text for tokens in getattr(row, name)],
                                        batch_first=True)
    return DenseBatch(**packed)


@torch.inference_mode()
def scores(actor: Actor, rows: Sequence[DenseBatch], *, batch_size: int = CPU_BATCH_SIZE) -> list[torch.Tensor]:
    """Return only valid logits per input. Padding never enters softmax or argmax."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("expected a positive batch size")
    for row in rows:
        if row.entity_kind.shape[0] != 1 or row.entity_kind.device.type != "cpu":
            raise ValueError("expected one CPU observation per row")
        if row.text_ids is not None or row.text_valid is not None or row.text_owner is not None:
            row.validate(actor.config)
        if (row.step_fraction is None) != (rows[0].step_fraction is None):
            raise ValueError("cannot combine clocked and unclocked observations")

    # Nearby entity lengths reduce padded attention. Keep indices separate:
    # this order must never reach the trajectory, optimizer or caller.
    order = sorted(range(len(rows)), key=lambda i: rows[i].entity_kind.shape[1])
    result: dict[int, torch.Tensor] = {}
    with torch.autocast("cpu", enabled=False):
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = pack([rows[i] for i in indices])
            logits = actor(batch)
            for i, values, valid in zip(indices, logits, batch.action_valid, strict=True):
                choices = values[valid]
                if not choices.numel() or not torch.isfinite(choices).all():
                    raise ValueError(f"invalid scores at row {i}")
                result[i] = choices
    return [result[i] for i in range(len(rows))]
