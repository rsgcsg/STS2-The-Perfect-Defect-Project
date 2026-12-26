"""MFast-192 control-arm predictions for research on DirectHost A0.

Use load_policy and load_critic on the same ordinary checkpoint. Prepare each
decision with include_progress=True and the collection clock. Both readouts
share one actor scene. Call predict under no_grad for collection, leave
gradients enabled for training. The policy-only player never loads these heads.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from spire.players.actor import Actor, ActorConfig, DenseBatch


# Class facts and values from R20 scorer.cpp. Classes 0..48 are standard
# losses, 49 wins, 50 is Golden Compass. 51/52 are unreachable on A0.
_FLOORS = torch.arange(49)
_WITNESSES = (_FLOORS > 17).long() + (_FLOORS > 33).long()
# Cut-tail expectations use the original payouts before FP32 rounding.
REWARDS64 = torch.tensor(
    [.5 * (f / 48) ** 2 + .1 * b for f, b in enumerate(_WITNESSES.tolist())]
    + [1., .5 * (35 / 48) ** 2 + .1, .7, .8], dtype=torch.float64)
REWARDS = REWARDS64.float()


class _Readout(nn.Module):
    def __init__(self, outputs: int):
        super().__init__()
        width = ActorConfig().d_model
        self.query = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(2 * width, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
            nn.Linear(256, outputs))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, scene: Tensor, valid: Tensor, mean: Tensor) -> Tensor:
        query = self.query.expand(scene.shape[0], -1, -1)
        pooled, _ = self.attention(query, scene, scene, key_padding_mask=~valid,
                                   need_weights=False)
        return self.mlp(torch.cat((pooled[:, 0], mean), dim=1))


class Critic(nn.Module):
    """The model/outcome_hp.* portion of an R20 checkpoint."""

    def __init__(self):
        super().__init__()
        self.outcome = _Readout(53)
        self.hp = _Readout(1)
        # R20 control supplies no value_config. Its four inputs would all
        # be zero (T=1, mix=0 for combat and noncombat). Keep this learned
        # projection for checkpoint round trips without changing either head.
        self.value_config_input = nn.Linear(4, 512, bias=False)
        nn.init.zeros_(self.value_config_input.weight)

    def forward(self, scene: Tensor, valid: Tensor, mean: Tensor) -> tuple[Tensor, Tensor]:
        return self.outcome(scene, valid, mean), self.hp(scene, valid, mean)[:, 0]


def load_critic(checkpoint: Path) -> Critic:
    """Read only the raw heads. The matching load_policy checks model and vocab."""
    prefix = "model/outcome_hp."
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        critic = Critic()
    layout = critic.state_dict()
    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        keys = {key.removeprefix(prefix) for key in source.keys() if key.startswith(prefix)}
        if keys != layout.keys():
            raise ValueError("incomplete or incompatible raw critic")
        state = {}
        for key, expected in layout.items():
            tensor = source.get_tensor(prefix + key)
            if (tensor.shape != expected.shape or not tensor.is_floating_point()
                    or not torch.isfinite(tensor.float()).all()):
                raise ValueError(f"invalid critic tensor: {prefix}{key}")
            state[key] = tensor
        critic.load_state_dict(state)
    return critic.eval()


def _legal(batch: DenseBatch) -> Tensor:
    rows = len(batch.entity_kind)
    floor, level, bosses = batch.floor, batch.ascension, batch.bosses_cleared
    for fact in (floor, level, bosses):
        if (fact is None or fact.shape != (rows,) or fact.dtype != torch.long
                or fact.device.type != 'cpu'):
            raise ValueError("expected CPU progress, prepare with include_progress=True")
    if (level != 0).any() or (floor < 0).any() or ((bosses < 0) | (bosses > 3)).any():
        raise ValueError("invalid progress for the A0 critic")
    if not (torch.equal(floor, batch.global_nums[:, 4]) and
            torch.equal(level, batch.global_nums[:, 5])):
        raise ValueError("progress disagrees with model inputs")

    legal = torch.zeros((rows, 53), dtype=torch.bool)
    legal[:, :49] = (floor[:, None] <= _FLOORS) & (bosses[:, None] <= _WITNESSES)
    # Saturated losses include later floors. A timed game can also exhaust
    # its budget after defeating the last boss, before the victory screen.
    legal[:, 48] = bosses <= 2
    if batch.step_fraction is not None:
        legal[:, 48] |= (batch.step_fraction > 0) & (bosses == 3)
    legal[:, 49] = True
    legal[:, 50] = (floor <= 35) & (bosses <= 1)
    return legal


@dataclass(frozen=True)
class Prediction:
    scores: Tensor          # [B, actions], padded scores are -inf
    outcome_logits: Tensor  # [B, 53], unreachable outcomes are -inf
    hp: Tensor              # [B], unconstrained, in HP units
    probabilities: Tensor   # [B, 53]
    value: Tensor           # [B], expected return


def predict(actor: Actor, critic: Critic, batch: DenseBatch, *, retention: float) -> Prediction:
    """Predict on validated CPU rows. Retention is per 1000 actions."""
    if type(retention) not in (float, int) or not 0 < retention <= 1:
        raise ValueError("expected action retention in (0, 1]")
    legal = _legal(batch)
    device = next(actor.parameters()).device
    if next(critic.parameters()).device != device:
        raise ValueError("actor and critic must be on the same device")
    if device.type != "cpu":
        # Public progress is validated on CPU before moving this packed batch.
        batch = DenseBatch(**{key: tensor.to(device) for key, tensor in vars(batch).items()
                              if tensor is not None})
        legal = legal.to(device)
    with torch.autocast(device.type, enabled=False):
        scene = actor.encode_scene(batch)
        scores = actor.score_scene(batch, scene).masked_fill(~batch.action_valid, -torch.inf)
        raw, hp = critic(scene.hidden, scene.valid, scene.mean)
        if (not torch.isfinite(scores[batch.action_valid]).all()
                or not torch.isfinite(raw).all() or not torch.isfinite(hp).all()):
            raise ValueError("non-finite MFast prediction")
        logits = raw.masked_fill(~legal, -torch.inf)
        if retention < 1:
            # Zero becomes a return atom with learned log odds. The remaining
            # distribution is conditional on positive return (rl6_model.py).
            logits = torch.cat((raw[:, :1] - 8., logits[:, 1:].log_softmax(1)), dim=1)
        probabilities = logits.softmax(1)
        value = probabilities @ REWARDS.to(device)
        return Prediction(scores, logits, hp, probabilities, value)
