"""A recorded observation can also be sent to another policy. It confers no control."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Turn:
    frame: bytes  # original public P1v3 wire bytes
    action: int  # candidate index actually acknowledged, zero-based


@dataclass(frozen=True)
class Episode:
    turns: tuple[Turn, ...]
    checkpoint_sha256: str
    vocab_sha256: str
    policy_version: int
    step_budget: int  # zero means no clock
    host_sha256: str
    game_sha256: str
    won: bool
    floor: int
    budget_loss: bool


@dataclass(frozen=True)
class Choice:
    index: int
    scores: tuple[float, ...]  # unpadded candidate logits in wire order


class Policy(Protocol):
    version: int

    def choose(self, frame: bytes, *, step: int, budget: int) -> Choice:
        """step is zero-based. A positive budget activates the visible clock."""
        ...
