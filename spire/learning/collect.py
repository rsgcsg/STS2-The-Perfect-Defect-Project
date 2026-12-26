"""One fresh CPU control game. Only a settled episode may reach the learner."""
import base64
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import TextIO

import torch

from spire.direct import Game, Sampling, sample
from spire.players.actor import DenseBatch
from spire.players.features import prepare
from spire.records.evidence import _loss_class

BUDGET = 8192


@dataclass(frozen=True)
class Step:
    """Observation and behavior at decision time, with that action's native targets."""
    inputs: DenseBatch
    action: int
    logp: float
    reward: float
    combat: bool
    frame: bytes
    hp_target: float
    outcome_class: int


def _write(stream, **fields):
    stream.write(json.dumps(fields, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


@dataclass
class _Trial:
    game: Game
    journal: TextIO
    rng: torch.Generator
    rows: list[Step] = field(default_factory=list)
    receipt: dict = field(default_factory=dict)
    released: int = 0

    def inputs(self, policy) -> DenseBatch:
        # These tensors must remain usable in the learner's backward pass.
        with torch.inference_mode(False), torch.device("cpu"):
            return prepare(self.game.frame, policy.vocab, policy.actor.config,
                           step=self.game.step, budget=BUDGET, include_progress=True)

    def draw(self, logits: torch.Tensor) -> dict:
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            if not logits.numel() or not torch.isfinite(logits).all():
                raise ValueError("invalid sampling scores")
            probabilities = logits.softmax(0)
            action = int(torch.multinomial(probabilities, 1, generator=self.rng))
            logp = float(probabilities[action].log())
        return dict(logits=logits.tolist(), index=action, logp=logp)

    def play(self, inputs: DenseBatch, decision: dict, **batch):
        game = self.game
        _write(self.journal, event="attempt", snapshot=game.snapshot, step=game.step,
               public_input=base64.b64encode(game.frame).decode("ascii"), **decision, **batch)
        ack = game.submit(decision["index"])
        _write(self.journal, event="commit", ack=ack)
        self.rows.append(Step(inputs, decision["index"], decision["logp"], ack["reward"],
                              ack["combat"], game.frame, ack["hp_target"], ack["outcome_class"]))
        game.advance()


def _settle(end: dict, steps: int) -> dict:
    # Direct checks the exit against the final commit. Also check the
    # worker's public progress and targets for this A0 research run.
    if (type(steps) is not int or not 1 <= steps <= BUDGET or end is None or end["status"] not in ("terminal", "budget_loss")
            or end["terminal"] is not True or end["steps"] != steps):
        raise ValueError("incomplete control game")
    floor, bosses = end["floor"], end["bosses_cleared"]
    won = end["victory"]
    exhausted = end["status"] == "budget_loss"
    if (type(won) is not bool or type(floor) is not int or not 0 <= floor < 2**31 or type(bosses) is not int
            or not 0 <= bosses <= 3 or (exhausted and (won or steps != BUDGET))):
        raise ValueError("invalid control game progress")
    outcome = 49 if won else _loss_class(0, floor, bosses, exhausted)
    reward = 1. if won else .5 * min(floor / 48, 1.) ** 2 + .1 * bosses
    if (type(end["outcome_class"]) is not int or end["outcome_class"] != outcome
            or type(end["reward"]) not in (int, float) or not math.isclose(end["reward"], reward, abs_tol=1e-6)
            or type(end["hp_target"]) not in (int, float) or not math.isfinite(end["hp_target"])
            or end["hp_target"] < 0 or (not won and end["hp_target"] != 0)):
        raise ValueError("inconsistent control game targets")
    return end


@contextmanager
def _trial(dll, vocab, *, host_mvid, policy, seed, rng, directory):
    if not isinstance(rng, torch.Generator) or rng.device.type != "cpu":
        raise TypeError("expected a CPU generator")
    directory.mkdir(mode=0o700, parents=True)
    path = directory / "events.jsonl"
    game = None
    with path.open("x") as journal:
        try:
            with sample(dll, vocab, seed=seed, budget=BUDGET, sampling=Sampling(episodes=1),
                        log=directory / "worker.log") as games:
                game = next(games)
                runtime = game.start["runtime"]
                version = policy.version
                _write(journal, event="start", schema="spire/control-sample-1", arm="control",
                       seed=seed, origin=game.origin, budget=BUDGET, snapshot=game.snapshot,
                       runtime=runtime, progress_sha256=game.baseline["progress_sha256"],
                       policy_version=version, vocab_digest=game.start["vocab_digest"],
                       temperature=1, sampler="torch.multinomial", torch_version=torch.__version__,
                       rng_state=base64.b64encode(rng.get_state().numpy()).decode("ascii"))
                if runtime["sts2_mvid"] != host_mvid:
                    raise ValueError("loaded assembly differs from retained host")
                if game.start["vocab_digest"] != policy.vocab.digest:
                    raise ValueError("loaded vocabulary differs from behavior player")
                trial = _Trial(game, journal, rng)
                yield trial
                _write(journal, event="exit", result=game.result)
                steps = trial.released + len(trial.rows)
                end = _settle(game.result, steps)
                if policy.version != version:
                    raise ValueError("policy changed during collection")
        except BaseException as error:
            _write(journal, event="failure", error=type(error).__name__, detail=str(error),
                   state=game.status if game else "starting", ack=game.ack if game else None)
            raise
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = dict(ok=True, seed=seed, steps=steps, events_sha256=digest,
                   budget=BUDGET, runtime=runtime, policy_version=version,
                   status=end["status"], won=end["victory"], floor=end["floor"],
                   outcome_class=end["outcome_class"], reward=end["reward"],
                   hp_target=end["hp_target"], result=end)
    with (directory / "receipt.json").open("x") as stream:
        _write(stream, **receipt)
    trial.receipt = receipt


def collect(dll: Path, vocab: Path, *, host_mvid: str, policy, seed: str,
            rng: torch.Generator, directory: Path) -> tuple[list[Step], dict]:
    """Use load_policy's actor and an exclusive CPU generator, including forced turns.

    The caller owns source pins and supplies a new directory outside the library.
    On failure keep the worker log and partial journal. Never retry a submission.
    """
    with _trial(dll, vocab, host_mvid=host_mvid, policy=policy, seed=seed,
                rng=rng, directory=directory) as trial:
        while trial.game.frame is not None:
            inputs = trial.inputs(policy)
            with torch.no_grad(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
                logits = policy.actor(inputs)[inputs.action_valid]
            trial.play(inputs, trial.draw(logits))
    return trial.rows, trial.receipt
