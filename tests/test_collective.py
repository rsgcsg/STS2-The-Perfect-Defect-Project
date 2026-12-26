"""Reused local gradient workers must act like independent groups of fresh workers."""
import json
import os
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from spire.learning import distributed
from spire.learning.critic import load_critic
from spire.learning.gateway import inspect_group
from spire.learning.multibatch import prepare_segments
from spire.learning.schedule import parameters
from spire.learning.pipeline import behavior
from spire.learning.state import MODEL, VOCAB
from spire.players import load_policy


def test_serial_loop_starts_no_group(monkeypatch):
    monkeypatch.setattr(mp, "spawn", lambda *a, **kw: pytest.fail("unexpected launch"))
    with distributed.learner_group(1) as workers:
        assert workers is None


def test_lost_worker_invalidates_group():
    parent, child = mp.Pipe()
    child.close()
    with parent:
        workers = distributed._Group([parent], torch.get_num_threads())
        request = dict(recipe=dict(learners=1))
        with pytest.raises(RuntimeError, match="lost learner"):
            workers.run(Path("job"), None, request, {})
        with pytest.raises(RuntimeError, match="unavailable"):
            workers.run(Path("job"), None, request, {})


def test_real_gradients_are_reset_between_requests(monkeypatch):
    """Replay an existing multi-worker step twice, then reject a changed digest."""
    if "SPIRE_WORKER_NEXT" not in os.environ:
        pytest.skip("requires a native step and its successor")
    parent = Path(os.environ["SPIRE_WORKER_STEP"])
    step = Path(os.environ["SPIRE_WORKER_NEXT"])
    result = json.loads((step / "result.json").read_bytes())
    request = json.loads((step / "request.json").read_bytes())
    directory = step / "game"
    recipe = request["recipe"]
    count = recipe["learners"]
    assert count > 1
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(request["threads"])
        actor = load_policy(parent / MODEL, parent / VOCAB).actor
        critic = load_critic(parent / MODEL)
        _, pages, hashes, _ = inspect_group(directory, request, result["plan"]["native_files"])
        _, targets, _ = prepare_segments(pages, behavior(request), recipe["action_retention_1000"])
        named = dict(parameters(actor, critic))

        launched = []
        spawn = mp.spawn

        def record(*args, **kwargs):
            context = spawn(*args, **kwargs)
            launched.extend(context.processes)
            return context

        monkeypatch.setattr(mp, "spawn", record)
        with distributed.learner_group(count) as workers:
            def reduce(files):
                actor.zero_grad(set_to_none=True)
                critic.zero_grad(set_to_none=True)
                metrics = distributed.reduce_gradients(actor, critic, targets, directory, request, files, workers)
                assert metrics["ranks"] == result["metrics"]["ranks"]
                return {k: p.grad.clone() for k, p in named.items() if p.grad is not None}

            first = reduce(hashes)
            second = reduce(hashes)
            assert first and first.keys() == second.keys()
            assert all(torch.equal(first[key], second[key]) for key in first)
            assert len(launched) == count and all(p.is_alive() for p in launched)
            with pytest.raises(RuntimeError, match="native recording differs"):
                reduce({})
            assert all(p.grad is None for p in named.values())
        assert not any(p.is_alive() for p in launched)
    finally:
        torch.set_num_threads(previous)
