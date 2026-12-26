from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spire.learning import distributed
from spire.learning.reproduce import reproduce_group
from spire.library import Library


@pytest.mark.parametrize("n", [0, -1, True, 1.5, "2"])
def test_bad_worker_count(n):
    with pytest.raises(ValueError):
        distributed.check_workers(n)


def test_missing_terminal_is_not_a_complete_group():
    targets = SimpleNamespace(terminal=torch.tensor([False, True]), policy_mask=torch.tensor([True, True]),
                              hp_valid=torch.tensor([False, False]))
    contribution = dict(rows=1, terminal_rows=0, policy_rows=1, hp_valid_rows=0)
    with pytest.raises(ValueError, match="counts"):
        distributed._combine([contribution, contribution], targets)


def test_failed_rank_stops_before_installing_gradients(monkeypatch):
    def fail(*args, **kwargs):
        raise distributed.mp.ProcessRaisedException("worker rejected input", 1, 42)

    actor, critic = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    monkeypatch.setattr(distributed.mp, "spawn", fail)
    monkeypatch.setattr(distributed, "check_workers", lambda n: None)
    request = dict(recipe=dict(learners=2))
    with pytest.raises(ValueError, match="not enough"):
        distributed.reduce_gradients(actor, critic, SimpleNamespace(terminal=[True]), None, request, {})
    with pytest.raises(RuntimeError, match="worker rejected input"):
        distributed.reduce_gradients(actor, critic, SimpleNamespace(terminal=[True]*32), None, request, {})
    assert all(p.grad is None for p in (*actor.parameters(), *critic.parameters()))


def test_replay_real_cpu_workers(tmp_path, monkeypatch):
    if "SPIRE_WORKER_STEP" not in os.environ:
        pytest.skip("requires first native group with multiple gradient workers and its library")
    scratch = tmp_path / "local work 步"
    scratch.mkdir()
    monkeypatch.setattr(distributed.tempfile, "tempdir", str(scratch))
    step = Path(os.environ["SPIRE_WORKER_STEP"])
    result = json.loads((step / "result.json").read_bytes())
    with torch_thread_count(result["plan"]["threads"]):
        replay = reproduce_group(Library(Path(os.environ["SPIRE_FEED_LIBRARY"])), step)
    assert replay["ok"] and all(replay["matched"].values())
    ranks = replay["metrics"]["ranks"]
    assert len(ranks) == result["plan"]["recipe"]["learners"] > 1
    assert ranks == result["metrics"]["ranks"]



@contextmanager
def torch_thread_count(threads):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        yield
    finally:
        torch.set_num_threads(previous)


def test_gradient_contribution_is_measured_before_sum_without_presence_flags(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    present = torch.nn.Parameter(torch.zeros(2))
    unused = torch.nn.Parameter(torch.zeros(1))
    present.grad = torch.tensor([3., -4.])
    def add_other_rank(flat, dst, op):
        assert dst == 0 and op == torch.distributed.ReduceOp.SUM
        flat += torch.tensor([1., 1., -3., 4., 12.])

    monkeypatch.setattr(torch.distributed, "reduce", add_other_rank)
    norm = distributed._reduce(dict(x=present, y=unused), tmp_path, 0, measure=True)
    assert norm == 5.
    assert load_file(tmp_path / "gradient")["sum"].tolist() == [2., 1., 0., 0., 12.]
