"""Synchronous local rollouts. Only the caller runs the shared policy."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch

from spire.direct import validate_limits
from spire.players.batch import CPU_BATCH_SIZE, pack
from .collect import BUDGET, Step, _trial


def collect_many(dll: Path, vocab: Path, *, host_mvid: str, policy, seeds: list[str],
                 rngs: list[torch.Generator], directory: Path) -> list[tuple[list[Step], dict]]:
    """One independent worker per seed, one fixed learner version until all settle.

    The caller owns the policy exclusively and supplies one dedicated RNG per
    game. New subdirectories 1, 2, ... and returned rows follow request order.
    Fail the whole group on any error. Never resubmit an unresolved action.
    """
    trials = _run(dll, vocab, host_mvid=host_mvid, policy=policy, seeds=seeds, rngs=rngs,
                  directory=directory)
    return [(trial.rows, trial.receipt) for trial in trials]


def _run(dll, vocab, *, host_mvid, policy, seeds, rngs, directory, stream=None):
    if not isinstance(seeds, list) or not seeds or not isinstance(rngs, list) or len(seeds) != len(rngs):
        raise ValueError("expected a generator for each of one or more games")
    for seed in seeds:
        validate_limits(seed, BUDGET)
    if any(not isinstance(r, torch.Generator) or r.device.type != "cpu" for r in rngs):
        raise TypeError("expected CPU generators")
    if len(set(rngs)) != len(seeds):
        raise ValueError("each game requires its own generator")
    directory.mkdir(mode=0o700, parents=True)
    version = policy.version

    # Join in-flight submissions before unwinding any game context, even on
    # Ctrl-C. A separate stack per game lets a short game finish immediately.
    with ExitStack() as group, ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        stacks = [group.enter_context(ExitStack()) for _ in seeds]

        def start(i):
            return stacks[i].enter_context(_trial(
                dll, vocab, host_mvid=host_mvid, policy=policy, seed=seeds[i],
                rng=rngs[i], directory=directory / str(i+1)))

        trials = list(pool.map(start, range(len(seeds))))

        def play(i, inputs, decision, size, index):
            # Finish this host with its own error or settlement, even when
            # another submission in the same round fails first.
            try:
                trials[i].play(inputs, decision, batch_size=size, batch_index=index)
            except BaseException as error:
                stacks[i].__exit__(type(error), error, error.__traceback__)
                raise
            if trials[i].game.frame is None:
                stacks[i].close()

        active = list(range(len(seeds)))
        while active:
            pending = []
            for offset in range(0, len(active), CPU_BATCH_SIZE):
                indices = active[offset:offset+CPU_BATCH_SIZE]
                inputs = [trials[i].inputs(policy) for i in indices]
                with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
                    batch = pack(inputs)
                    logits = (policy.actor(batch) if stream is None
                              else stream.score(policy.actor, batch, indices))
                    if policy.version != version:
                        raise ValueError("policy changed during collection")
                    decisions = [trials[i].draw(logits[j, batch.action_valid[j]])
                                 for j, i in enumerate(indices)]
                for j, i in enumerate(indices):
                    pending.append(pool.submit(play, i, inputs[j], decisions[j], len(indices), j))
            for task in pending:
                task.result()
            if stream is not None:
                for i in active:
                    stream.publish(i, trials[i])
            active = [i for i in active if trials[i].game.frame is not None]
    return trials
