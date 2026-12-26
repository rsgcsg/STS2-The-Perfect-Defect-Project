"""Load one RL6 MFast-192 player for CPU decisions on public P1v3 frames."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from spire.contracts import Choice
from spire.p1 import Vocabulary, schema

from .actor import Actor
from .features import prepare

__all__ = ["load_policy", "MFastPlayer"]


@dataclass
class MFastPlayer:
    version: int
    actor: Actor
    vocab: Vocabulary
    experiment: dict | None

    @torch.inference_mode()
    def choose(self, frame: bytes, *, step: int, budget: int) -> Choice:
        with torch.device("cpu"), torch.autocast("cpu", enabled=False):
            batch = prepare(frame, self.vocab, self.actor.config, step=step, budget=budget)
            logits = self.actor(batch)[batch.action_valid]
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite RL6 policy scores")
        return Choice(index=int(logits.argmax()), scores=tuple(logits.tolist()))


def load_policy(checkpoint: Path, vocab: Path, *, ema: bool = False) -> MFastPlayer:
    """Load the requested actor. A weights-only publication cannot supply EMA.

    The optimizer and critic are not used for decisions. Their presence or
    validity for training cannot be inferred from successful policy loading.
    """
    if type(ema) is not bool:
        raise TypeError("ema must be a boolean")
    vocabulary = Vocabulary.loads(vocab.read_bytes())
    expected = {
        "schema": "stpd/rl6-checkpoint-1",
        "model_arch": "mfast_192",
        "schema_hash_u64": schema.SCHEMA_HASH_U64,
        "encoder_sha_u64": schema.ENCODER_SHA_U64,
        "vocab_digest": vocabulary.digest,
    }
    with safe_open(checkpoint, framework="pt", device="cpu") as tensors:
        names = set(tensors.keys())
        if "__meta__" not in names:
            raise ValueError("missing RL6 metadata")
        raw = tensors.get_tensor("__meta__")
        if raw.dtype != torch.uint8 or raw.ndim != 1 or raw.numel() > 16 * 1024 * 1024:
            raise ValueError("invalid RL6 metadata tensor")
        meta = json.loads(raw.numpy().tobytes().decode("utf-8"))
        if not isinstance(meta, dict):
            raise TypeError("invalid RL6 metadata")
        for key, value in expected.items():
            if type(meta.get(key)) is not type(value) or meta[key] != value:
                raise ValueError(f"RL6 checkpoint mismatch: {key}")
        version = meta.get("policy_version")
        if type(version) is not int or version < 0:
            raise ValueError("invalid RL6 policy_version")
        weights_only = meta.get("weights_only", False)
        if type(weights_only) is not bool or (ema and weights_only):
            raise ValueError("expected independent EMA weights")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            actor = Actor()
        # Check both actor layouts before selecting one. A hot publication
        # has no second set of tensors. Never alias its raw state to EMA.
        layout = actor.state_dict()
        prefix = "ema/" if ema else "model/"
        selected = {}
        for group in ("model/", "ema/"):
            keys = {name[len(group):] for name in names
                    if name.startswith(group) and not name.startswith(group + "outcome_hp.")}
            if group == "ema/" and weights_only:
                if keys:
                    raise ValueError("unexpected EMA in weights-only checkpoint")
                continue
            if keys != layout.keys():
                raise ValueError(f"incomplete or incompatible {group} actor")
            for key, target in layout.items():
                value = tensors.get_tensor(group + key)
                if (value.shape != target.shape or not value.is_floating_point()
                        or not torch.isfinite(value).all()):
                    raise ValueError(f"invalid actor tensor: {group}{key}")
                if group == prefix:
                    selected[key] = value
        actor.load_state_dict(selected, strict=True)
    return MFastPlayer(version, actor.eval(), vocabulary, meta.get("experiment"))
