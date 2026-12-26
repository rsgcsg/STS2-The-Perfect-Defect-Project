import json

import pytest
import torch

from spire.learning.critic import Critic
from spire.learning.native import digest
from spire.learning.state import METHOD, STATE, save, training_state
from spire.learning.status import status
from spire.p1 import Vocabulary
from spire.players import MFastPlayer
from spire.players.actor import Actor
from tests.test_player import VOCAB


def journal(path, version, seed, *, stop=4):
    path.mkdir(parents=True)
    end = dict(snapshot=2, steps=1, outcome_class=24, arm="control", status="terminal",
               terminal=True, victory=False, floor=24, bosses_cleared=0, reward=.125, hp_target=0)
    records = [
        dict(event="start", schema="spire/control-sample-1", arm="control", runtime={},
             seed=seed, policy_version=version, budget=8192, snapshot=1),
        dict(event="attempt", snapshot=1, step=0),
        dict(event="commit", ack=dict(status="Delivered", step_index=0, receipt_id=1,
                                     episode_id=1, terminal=True, successor=2, outcome_class=24)),
        dict(event="exit", result=end)
    ]
    events = path / "events.jsonl"
    events.write_text("".join(json.dumps(r) + "\n" for r in records[:stop]))
    if stop == 4:
        receipt = dict(ok=True, seed=seed, policy_version=version, budget=8192,
                       steps=1, events_sha256=digest(events), result=end, status="terminal",
                       won=False, runtime={}, floor=24, outcome_class=24, reward=.125, hp_target=0)
        (path / "receipt.json").write_text(json.dumps(receipt))
    return digest(events)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr("spire.learning.status.restore_host", lambda *args, **kwargs: None)
    source = tmp_path / "source.json"
    source.write_bytes(VOCAB)
    model = MFastPlayer(0, Actor(), Vocabulary.loads(VOCAB), None)
    critic = Critic()
    recipe = dict(rng_seed=3, actor_lr=.001, critic_lr=.001)
    training = training_state(model, critic, recipe, host="host")

    def publish(step=1, parent=None, *, group=False):
        folder = tmp_path / f"step-{step}"
        folder.mkdir()
        request = dict(method=METHOD, step=step, parent_sha256=parent, torch=str(torch.__version__),
                       threads=torch.get_num_threads(), host="host", host_pin="b"*64,
                       vocab_sha256=digest(source), recipe=recipe)
        if group:
            recipe.update(parallel=2)
            request.update(seeds=["A", "B"])
            events = [journal(folder / "game" / str(i), step-1, seed)
                      for i, seed in enumerate(request["seeds"], 1)]
        else:
            request.update(seed="A")
            events = journal(folder / "game", step-1, "A")
        (folder / "request.json").write_text(json.dumps(request))
        model.actor.score_head(torch.ones((1, 384))).sum().backward()
        training.optimizer.step()
        model.version = step
        plan = dict(request, events_sha256=events, rows=2 if group else 1)
        return save(folder, model, critic, training, source, plan, {})["checkpoint_sha256"]
    return publish


def test_cold_read_fallback_with_corrupt_optimizer(tmp_path, run):
    first = run()
    second = run(2, first)
    clean = status(None, tmp_path)
    assert clean["ok"] and clean["resume"]["checkpoint_pin"] == second
    step = tmp_path / "step-2"
    assert status(None, step)["ok"]
    (step / STATE).write_bytes((tmp_path / "step-1" / STATE).read_bytes())
    broken = status(None, tmp_path)
    assert not broken["ok"] and broken["resume"]["checkpoint_pin"] == first
    assert broken["resume_step"] == 1
    row = broken["steps"][-1]
    assert row["checkpoint_sha256"] == second and not row["state_verified"]
    assert "training_state" in row["issues"] and row["games"][0]["settled"]


def test_group_breakage_does_not_erase_checkpoint_or_sibling(tmp_path, run):
    pin = run(group=True)
    clean = status(None, tmp_path)
    assert clean["ok"] and clean["seeds_per_update"] == 2
    (tmp_path / "step-1/game/1/events.jsonl").write_bytes(b'{"event"')
    report = status(None, tmp_path)
    assert not report["ok"] and report["resume"]["checkpoint_pin"] == pin
    first, second = report["steps"][0]["games"]
    assert not first["settled"] and second["settled"]


def test_unrelated_second_step_has_no_authority_over_run(tmp_path, run):
    pin = run()
    run(2, "d"*64)
    report = status(None, tmp_path)
    assert not report["ok"] and report["resume"]["checkpoint_pin"] == pin
    assert "lineage" in report["steps"][1]["issues"]


def test_missing_host_does_not_erase_training_progress(tmp_path, run, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("host missing")

    run()
    monkeypatch.setattr("spire.learning.status.restore_host", missing)
    report = status(None, tmp_path)
    assert not report["ok"] and report["resume"] is None
    assert report["steps"][0]["state_verified"]
    assert "host" in report["steps"][0]["issues"]


def test_interrupted_group_reports_each_attempt_without_replay(tmp_path):
    folder = tmp_path / "step-9"
    request = dict(method=METHOD, step=9, seeds=["A", "B", "C", "D"], parent_sha256="e"*64)
    for i, seed in enumerate(request["seeds"][:3], 1):
        journal(folder / "game" / str(i), 8, seed, stop=i+1)
    (folder / "request.json").write_text(json.dumps(request))
    with (folder / "game/1/events.jsonl").open("a") as stream:
        stream.write('{"event":"failure","error":"HostError","state":"unknown","detail":"lost"}\n')
    report = status(None, tmp_path)
    assert not report["ok"] and report["resume"] is None
    row, = report["steps"]
    assert "checkpoint" in row["issues"] and not row["state_verified"]
    pending, confirmed, settled, absent = row["games"]
    assert pending["attempts"] == 1 and pending["unknown_submission"] and "lost" in pending["error"]
    assert confirmed["confirmed"] == 1 and not confirmed["settled"]
    assert settled["settled"] and absent["attempts"] == 0 and not absent["settled"]
    assert not (folder / "game/4").exists()


def test_nested_request_types_must_match():
    from spire.learning.state import same_request

    assert not same_request({"loss": {"hp_coef": False}}, {"loss": {"hp_coef": 0.0}})
    assert same_request({"hp_coef": 0.0, "value_coef": .1}, {"value_coef": .1, "hp_coef": 0.0})


def test_conflicting_request_holds_resume_but_keeps_the_readable_state(tmp_path, run):
    run()
    path = tmp_path / "step-1/request.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), seed="other")))
    report = status(None, tmp_path)
    row, = report["steps"]
    assert not report["ok"] and report["resume"] is None
    assert "request" in row["issues"] and row["state_verified"]
    assert row["games"][0]["seed"] == "A"


def test_interrupted_update_preserves_the_earlier_boundary(tmp_path, run):
    pin = run()
    folder = tmp_path / "step-2"
    journal(folder / "game", 1, "B")
    request = dict(method=METHOD, step=2, seed="B", parent_sha256=pin)
    (folder / "request.json").write_text(json.dumps(request))
    (folder / "result.json").write_text('{"plan":')
    report = status(None, tmp_path)
    assert not report["ok"] and report["resume_step"] == 1
    assert report["resume"]["checkpoint_pin"] == pin
    row = report["steps"][1]
    assert row["games"][0]["settled"] and "rows" not in row
    assert set(row["issues"]) == {"checkpoint"}
