"""One CPU policy-head experiment on an archived native training episode.

The behavior critic stays fixed. Compute advantages across the whole episode,
then make one ordered pass in blocks with clipped policy loss and SGD momentum.
Only this experiment can be resumed here. No C1 optimizer, critic or EMA update.
"""
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from spire.library import Library
from spire.p1 import schema
from spire.players import load_policy
from spire.players.batch import CPU_BATCH_SIZE, scores

from .native import FILES, Row, capture, digest
from .targets import _traces, normalize

_BLOCK = 64
_MODEL = "checkpoint.safetensors"
_STATE = "momentum.safetensors"
_VOCAB = "vocab.json"


def advantages(rows: list[Row], retention: float) -> torch.Tensor:
    """Both GAE traces pay for every transition, including forced actions."""
    rewards = np.array([[r.reward for r in rows]], dtype=np.float64)
    values = np.array([[r.value for r in rows]], dtype=np.float64)
    combat = np.array([[r.combat for r in rows]], dtype=bool)
    return torch.from_numpy(_traces(rewards, values, combat, retention ** .001, 0.)[0])


def _normalize(rows, values):
    active = torch.tensor([int(r.inputs.action_valid.sum()) > 1 for r in rows])
    combat = torch.tensor([r.combat for r in rows])
    return normalize(values, active, combat)


def _logp(actor, row):
    return actor(row.inputs)[0].log_softmax(0)[row.action]


def _resume(root, plan, actor, optimizer, version):
    prior = json.loads((root / "result.json").read_bytes())
    step = prior["optimizer_step"]
    if (prior["plan"] != plan or type(step) is not int or step < 1
            or prior["stop"] != min(step * _BLOCK, plan["rows"])
            or prior["policy_version"] != version + step
            or prior["checkpoint_sha256"] != digest(root / _MODEL)
            or prior["momentum_sha256"] != digest(root / _STATE)
            or plan["vocab_sha256"] != digest(root / _VOCAB)):
        raise ValueError("resume plan or saved state mismatch")
    if prior["stop"] >= plan["rows"]:
        raise ValueError("training episode already consumed")
    saved = load_policy(root / _MODEL, root / _VOCAB)
    with safe_open(root / _MODEL, framework="pt") as checkpoint:
        meta = json.loads(checkpoint.get_tensor("__meta__").numpy().tobytes())
    if meta.get("experiment") != plan or saved.version != version + step:
        raise ValueError("resume version mismatch")
    actor.score_head.load_state_dict(saved.actor.score_head.state_dict())
    buffers = load_file(root / _STATE)
    params = dict(actor.score_head.named_parameters())
    if set(buffers) != set(params):
        raise ValueError("incomplete momentum state")
    for key, param in params.items():
        value = buffers[key]
        if (value.shape != param.shape or value.dtype != param.dtype
                or not value.isfinite().all()):
            raise ValueError("invalid momentum")
        optimizer.state[param]["momentum_buffer"] = value
    return step


def _save(root, actor, optimizer, vocab, result):
    meta = dict(schema="stpd/rl6-checkpoint-1", model_arch="mfast_192",
                schema_hash_u64=schema.SCHEMA_HASH_U64, encoder_sha_u64=schema.ENCODER_SHA_U64,
                vocab_digest=vocab, policy_version=result["policy_version"], weights_only=True,
                experiment=result["plan"])
    tensors = {"model/" + k: v for k, v in actor.state_dict().items()}
    tensors["__meta__"] = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)
    save_file(tensors, root / _MODEL)
    save_file({k: optimizer.state[p]["momentum_buffer"]
               for k, p in actor.score_head.named_parameters()}, root / _STATE)
    result.update(checkpoint_sha256=digest(root / _MODEL), momentum_sha256=digest(root / _STATE))
    (root / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def _run(source, output, pin, retention, resume):
    initial = source / "start"
    player = load_policy(initial / _MODEL, initial / _VOCAB)
    actor = player.actor
    actor.requires_grad_(False)
    actor.score_head.requires_grad_(True)
    episode, rows = capture(source, player.version, player.vocab.digest)
    plan = dict(method="native-head-gae-1", source_sha256=pin,
                behavior_sha256=digest(initial / _MODEL), vocab_sha256=digest(initial / _VOCAB),
                seed=episode["seed"], rows=len(rows), action_retention_1000=retention,
                block_rows=_BLOCK, lr=.001, momentum=.9)
    optimizer = torch.optim.SGD(actor.score_head.parameters(), lr=plan["lr"], momentum=plan["momentum"])
    # Validate recorded action probabilities against the actual behavior player,
    # never against the subsequently trained policy.
    with torch.no_grad():
        # Only this audit uses padded batches. Keep forward and backward
        # accumulation order unchanged for the optimizer and resumed plans.
        logits = scores(actor, [r.inputs for r in rows])
        original = torch.stack([v.log_softmax(0)[r.action]
                                for v, r in zip(logits, rows, strict=True)])
        error = (original - torch.tensor([r.logp for r in rows])).abs().max().item()
    if not error <= 1e-4:
        raise ValueError("recorded probability disagrees with behavior model")

    step = 0 if resume is None else _resume(resume, plan, actor, optimizer, player.version)
    start = step * _BLOCK
    stop = min(start + _BLOCK, len(rows))
    sample = rows[start:stop]
    raw = advantages(rows, retention)
    targets = _normalize(rows, raw)
    losses = []
    decisions = []
    for i, row in enumerate(sample, start):
        if int(row.inputs.action_valid.sum()) > 1:
            logp = _logp(actor, row)
            ratio = (logp - row.logp).exp()
            losses.append(-torch.minimum(ratio * targets[i], ratio.clamp(.8, 1.26) * targets[i]))
            decisions.append((row, logp.detach()))
    if not losses:
        raise ValueError("block contains no policy decisions")
    loss = torch.stack(losses).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.score_head.parameters(), 1., error_if_nonfinite=True)
    if not norm > 0:
        raise ValueError("zero policy gradient")
    optimizer.step()
    with torch.no_grad():
        delta = max(abs(float(_logp(actor, row).exp() - old.exp())) for row, old in decisions)
    if not delta > 0:
        raise ValueError("no observable policy change")
    result = dict(plan=plan, start=start, stop=stop, policy_rows=len(decisions),
                  finished=stop == len(rows), optimizer_step=step + 1,
                  policy_version=player.version + step + 1, behavior_logp_max_error=error,
                  behavior_batch_size=CPU_BATCH_SIZE,
                  first_advantage=float(raw[start]), loss=loss.item(), gradient_norm=float(norm),
                  max_chosen_probability_change=delta,
                  parent_sha256=digest((resume or initial) / _MODEL))
    shutil.copyfile(initial / _VOCAB, output / _VOCAB)
    _save(output, actor, optimizer, player.vocab.digest, result)
    load_policy(output / _MODEL, output / _VOCAB)
    return result


def update(library: Library, name: str, destination: Path, *, expected_sha256: str,
           retention: float = .995, resume: Path | None = None) -> dict:
    """Write one new block to a fresh directory. Resume with the same pinned plan."""
    if type(retention) not in (float, int) or not math.isfinite(retention) or not 0 < retention <= 1:
        raise ValueError("expected action retention in (0, 1]")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(library.root):
        raise ValueError("output must be outside retained library")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        source = Path(temporary) / "source"
        output = Path(temporary) / "output"
        library.restore(name, source, expected_sha256=expected_sha256, files=FILES)
        output.mkdir(mode=0o700)
        result = _run(source, output, expected_sha256, float(retention), resume)
        destination.mkdir(mode=0o700)
        output.rename(destination)
        return result
