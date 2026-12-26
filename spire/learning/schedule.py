"""Successful-update clock, joint gradient clipping and independent EMA."""
from dataclasses import dataclass
import math

import torch


def parameters(actor, critic):
    yield from actor.named_parameters()
    yield from critic.named_parameters(prefix="outcome_hp")


@dataclass(frozen=True)
class Schedule:
    actor_lr: float
    critic_lr: float
    warmup_steps: int
    ema_decay: float
    fused: bool | None = None

    def __post_init__(self):
        if (not all(type(x) in (float, int) and math.isfinite(x) and x > 0
                    for x in (self.actor_lr, self.critic_lr, self.ema_decay))
                or self.ema_decay >= 1 or type(self.warmup_steps) is not int or self.warmup_steps < 0
                or self.fused is not None and type(self.fused) is not bool):
            raise ValueError("invalid learning rate, warmup, EMA or AdamW kernel")

    def rate(self, update):
        return self.actor_lr * min(1., update / max(1, self.warmup_steps))

    def optimizer(self, actor, critic):
        return torch.optim.AdamW([
            dict(name="actor", params=actor.parameters(), lr=self.actor_lr),
            dict(name="heads", params=critic.parameters(), lr=self.critic_lr),
        ], weight_decay=0., fused=self.fused)


@dataclass
class ScheduledUpdate:
    optimizer: torch.optim.AdamW
    ema: dict[str, torch.Tensor]
    step: int
    schedule: Schedule

    def __post_init__(self):
        self.optimizer.param_groups[0]["lr"] = self.schedule.rate(self.step + 1)

    @torch.no_grad()
    def advance_ema(self, actor, critic):
        live = dict(parameters(actor, critic))
        bound = [p for group in self.optimizer.param_groups for p in group["params"]]
        if (list(live) != list(self.ema)
                or any(p is not q for p, q in zip(bound, live.values(), strict=True))):
            raise ValueError("EMA model differs from optimizer")
        decay = min(self.schedule.ema_decay, (1 + self.step) / (10 + self.step))
        shadow = list(self.ema.values())
        torch._foreach_mul_(shadow, decay)
        torch._foreach_add_(shadow, list(live.values()), alpha=1 - decay)
        self.step += 1
        return decay

    def apply(self, actor, critic):
        """Run only after the entire batch has passed the behavior checks."""
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in parameters(actor, critic)], 1.,
                                              error_if_nonfinite=True)
        lr = self.schedule.rate(self.step + 1)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        decay = self.advance_ema(actor, critic)
        return dict(grad_norm=norm.item(), ema_decay_effective=decay,
                    lr_actor=lr, lr_head=self.optimizer.param_groups[1]["lr"])
