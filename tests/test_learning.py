from types import SimpleNamespace

import pytest
import torch

from spire.learning import _normalize, _resume, _save, advantages, update
from spire.learning.native import Row, digest
from spire.library import Library
from spire.p1 import Vocabulary
from spire.players.actor import Actor
from tests.public_frame import VOCAB


def row(reward=0., *, combat=False, count=2):
    return Row(SimpleNamespace(action_valid=torch.ones((1, count), dtype=torch.bool)),
               0, 0., 0., reward, combat)


def test_cost_through_forced_actions_and_combat_cut():
    rows = [row(combat=True), row(count=1), row(1.)]
    for retention in (1., .995):
        trace = .99 * retention ** .001
        targets = advantages(rows, retention)
        # Local combat trace stops before the forced non-combat successor.
        assert targets.tolist() == pytest.approx([.5 * trace ** 2, trace, 1.])
        assert _normalize(rows, targets).tolist() == [-1., 0., 1.]


def test_no_reset_every_32_steps():
    rows = [row()] * 64 + [row(.5)]
    targets = advantages(rows, .995)
    assert targets[0] == pytest.approx(.5 * (.99 * .995 ** .001) ** 64)


@pytest.mark.parametrize('bad', [True, None, 0., -1., 1.01, float("nan")])
def test_invalid_retention(tmp_path, bad):
    with pytest.raises(ValueError, match="retention"):
        update(Library(tmp_path), "invalid", tmp_path, expected_sha256="", retention=bad)


def test_resume_matches_uninterrupted_head_and_rejects_mixed_state(tmp_path):
    vocab = Vocabulary.loads(VOCAB)
    path = tmp_path / "vocab.json"
    path.write_bytes(VOCAB)
    plan = dict(rows=128, action_retention_1000=.995, vocab_sha256=digest(path))

    with torch.random.fork_rng(devices=[]):
        actor = Actor()
        recovered = Actor()

    def take_step(model, optimizer):
        optimizer.zero_grad()
        model.score_head(torch.ones((1, 384))).sum().backward()
        optimizer.step()

    optimizer = torch.optim.SGD(actor.score_head.parameters(), lr=.001, momentum=.9)
    take_step(actor, optimizer)
    result = dict(plan=plan, optimizer_step=1, stop=64, policy_version=1)
    _save(tmp_path, actor, optimizer, vocab.digest, result)
    take_step(actor, optimizer)
    other = torch.optim.SGD(recovered.score_head.parameters(), lr=.001, momentum=.9)
    assert _resume(tmp_path, plan, recovered, other, 0) == 1
    take_step(recovered, other)
    for left, right in zip(actor.score_head.parameters(), recovered.score_head.parameters(), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(ValueError, match="mismatch"):
        _resume(tmp_path, dict(plan, action_retention_1000=1.), recovered, other, 0)
    (tmp_path / "momentum.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="mismatch"):
        _resume(tmp_path, plan, recovered, other, 0)


def test_local_player_rejects_contradictory_parent_at_selection(tmp_path, monkeypatch):
    import json
    from spire import selection
    source = tmp_path / "local"
    source.mkdir()
    (source / "checkpoint.safetensors").write_bytes(b"player")
    (source / "vocab.json").write_bytes(b"vocab")
    plan = dict(parent_sha256="1" * 64, vocab_sha256=digest(source / "vocab.json"))
    metadata = dict(plan=plan, policy_version=2, checkpoint_sha256=digest(source / "checkpoint.safetensors"))
    monkeypatch.setattr(selection, "load_policy", lambda *_, ema=False: SimpleNamespace(experiment=plan, version=2))
    (source / "result.json").write_text(json.dumps(metadata))
    _, identity = selection.local_player(source, tmp_path / "valid")
    assert identity["parent_sha256"] == plan["parent_sha256"]
    (source / "result.json").write_text(json.dumps(dict(metadata, parent_sha256="2" * 64)))
    with pytest.raises(ValueError, match="parent"):
        selection.local_player(source, tmp_path / "invalid")
