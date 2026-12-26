"""Deliver committed DHR1 control decisions while the hosts are still active."""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .collect import Step, _write
from .critic import predict
from .parallel import _run
from .targets import Segment


@dataclass(frozen=True)
class Page:
    index: int  # zero-based position in seeds
    version: int
    behavior_retention: float
    rows: list[Step]
    segment: Segment


PAGE_ROWS = 32


class _Stream:
    def __init__(self, critic, retention, version, consume, lanes):
        self.critic = critic
        self.retention = retention
        self.version = version
        self.consume = consume
        self.run = uuid4().hex
        self.pending = [[] for _ in range(lanes)]

    def score(self, actor, batch, indices):
        behavior = predict(actor, self.critic, batch, retention=self.retention)
        for j, i in enumerate(indices):
            self.pending[i].append((float(behavior.value[j]), behavior.probabilities[j].numpy().copy()))
        return behavior.scores

    def publish(self, i, trial):
        # _run joins all submissions and closes any settled game first. Thus
        # even the lookahead belongs to an action confirmed by the host.
        forecasts = self.pending[i]
        if len(forecasts) != len(trial.rows):
            raise ValueError("behavior and confirmed rows disagree")
        while len(forecasts) > PAGE_ROWS or (trial.receipt and forecasts):
            rows = trial.rows[:PAGE_ROWS]
            n = len(rows)
            terminal = n == len(forecasts)
            value, successor = (None, None) if terminal else forecasts[n]
            values, probabilities = zip(*forecasts[:n])
            segment = Segment(
                (self.run, i), trial.released, values, np.stack(probabilities),
                [r.reward for r in rows], [r.combat for r in rows],
                [r.hp_target for r in rows], [int(r.inputs.action_valid.sum()) for r in rows],
                outcome_class=rows[-1].outcome_class if terminal else None,
                successor=None if terminal else successor.copy(), successor_value=value)
            self.consume(Page(i, self.version, self.retention, rows, segment))
            del forecasts[:n], trial.rows[:n]
            trial.released += n


def collect_live(dll: Path, vocab: Path, *, host_mvid: str, policy, critic,
                 seeds: list[str], rngs: list[torch.Generator], directory: Path,
                 retention: float, consume: Callable[[Page], None]) -> list[dict]:
    """Use the same independent hosts, RNGs and journals as collect_many.

    Keep policy and critic fixed throughout collection. The caller owns model
    identity and any updates to a separate learner. consume runs synchronously
    on the calling thread and owns each page, including the tensors. Return
    normally to accept, raise to stop all hosts without retries. Earlier calls
    are not rolled back. Worker receipt.json proves settlement only. On failure
    check pages.jsonl for an offered page with unknown consumer outcome.
    """
    if not callable(consume):
        raise TypeError("expected a page consumer")

    def deliver(page):
        key = dict(episode=page.segment.episode, start=page.segment.start, rows=len(page.rows),
                   terminal=page.segment.outcome_class is not None, version=page.version,
                   behavior_retention=page.behavior_retention)
        with (directory / "pages.jsonl").open("a") as log:
            _write(log, event="offer", **key)
            consume(page)
            _write(log, event="accepted", **key)
            if policy.version != page.version:
                raise ValueError("policy changed during collection")

    stream = _Stream(critic, retention, policy.version, deliver, len(seeds))
    trials = _run(dll, vocab, host_mvid=host_mvid, policy=policy, seeds=seeds, rngs=rngs,
                  directory=directory, stream=stream)
    return [trial.receipt for trial in trials]
