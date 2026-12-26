"""Distinct choices in one checkpoint, with no retained assets or worker process."""
from contextlib import nullcontext
import hashlib
from io import StringIO
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from spire import __main__ as cli, exchange, play, players, research
from spire.contracts import Episode, Turn
from spire.players.actor import ActorConfig
from spire.selection import LocalPlayer, local_player
from tests.test_player import FRAME, VOCAB, game, metadata
from tests.test_session import case


class _Preference(torch.nn.Module):
    """Use the real safetensors selection and P1 decoding with a one-number scorer."""
    config = ActorConfig()

    def __init__(self):
        super().__init__()
        self.register_buffer("kind", torch.zeros(1))

    def forward(self, batch):
        return (batch.action_kind == self.kind).float()


@pytest.fixture
def step(game, monkeypatch):
    monkeypatch.setattr(players, "Actor", _Preference)
    vocab, _, meta = game
    plan = dict(vocab_sha256=hashlib.sha256(VOCAB).hexdigest(), parent_sha256="a" * 64)
    checkpoint = vocab.with_name("checkpoint.safetensors")

    def write(hot=False):
        tensors = {"__meta__": metadata(dict(meta, weights_only=hot, experiment=plan)),
                   "model/kind": torch.tensor([2.])}
        if not hot:
            tensors["ema/kind"] = torch.tensor([1.])
        save_file(tensors, checkpoint)
        receipt = dict(policy_version=0, plan=plan, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        vocab.with_name("result.json").write_text(json.dumps(receipt))
        return vocab.parent

    return write


def test_hot_checkpoint_does_not_substitute_raw_for_ema(step, tmp_path):
    directory = step(hot=True)
    raw, identity = local_player(directory, tmp_path / "normal")
    assert raw.choose(FRAME, step=0, budget=0).index == 1 and identity["weights"] == "raw"
    with pytest.raises(ValueError, match="EMA"):
        local_player(LocalPlayer(directory, "ema"), tmp_path / "average")
    with pytest.raises(ValueError, match="raw or ema"):
        LocalPlayer(directory, "other")


@pytest.fixture
def command(tmp_path, monkeypatch, capsys, case):
    # Exercise recording and review with a single synthetic terminal commit.
    rows, _ = case
    runtime = dict(rows[0]["runtime"], sts2_mvid="id", vocab_sha256=hashlib.sha256(VOCAB).hexdigest())
    host = dict(name="host", sha256="2" * 64, set=dict(metadata=dict(runtime, kind="host")))
    library = SimpleNamespace(root=tmp_path / "library", read=lambda *a, **kw: host)
    monkeypatch.setattr(cli, "Library", lambda *a, **kw: library)

    def launch(*args, **kwargs):
        game = SimpleNamespace(start=dict(runtime=runtime), baseline=dict(progress_sha256="c" * 64),
                               step=0, frame=FRAME, snapshot=1, result=None)
        game.submit = lambda index: rows[2]["ack"]

        def finish():
            game.step, game.frame, game.snapshot, game.result = 1, None, 2, rows[3]["result"]

        game.advance = finish
        return nullcontext(game)

    for module in (play, exchange):
        monkeypatch.setattr(module, "launch", launch)
        monkeypatch.setattr(module, "restore_host", lambda *a, **kw:
                            SimpleNamespace(dll=None, identity=dict(runtime, sha256=host["sha256"])))

    def run(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["spire", *map(str, args)])
        status = cli.main()
        output = capsys.readouterr().out.splitlines()
        assert status == code, output
        return json.loads(output[-1])

    return run


def test_pair_records_and_replays_the_exact_side(step, command, tmp_path):
    directory = step()
    out = tmp_path / "pair"
    pair = command("paired", out, "--host", "host", "--seed", "one",
                   "--from-trained", directory, "--weights", "raw",
                   "--trained", directory, "--alt-weights", "ema")
    left, right = pair["plan"]["players"].values()
    assert left["checkpoint_sha256"] == right["checkpoint_sha256"]
    assert (left["weights"], right["weights"]) == ("raw", "ema")
    assert pair["rows"][0]["first_change"] == dict(turn=1, source=1, alternative=0)
    for name, expected in pair["plan"]["players"].items():
        result = command("review", out / "1" / name, "--trained", directory)
        assert result["player"] == expected and result["source_matches"] == 1
    args = ["review", out / "1/alternative", "--trained", directory]
    assert "weights differ" in command(*args, "--weights", "raw", code=2)["detail"]
    assert "player" in command(*args, "--repeat", out / "1/source", code=2)["detail"]


def test_exchange_uses_recorded_ema_and_never_relabels_it(step, command, monkeypatch, tmp_path):
    directory = step()
    out = tmp_path / "paused"
    monkeypatch.setattr(sys, "stdin", StringIO('{"stop":true}\n'))
    run = command("play", out, "--host", "host", "--seed", "one", "--exchange",
                  "--trained", directory, "--weights", "ema", code=1)
    assert run["player"]["weights"] == "ema"
    args = ["review", out, "--trained", directory, "--exchange"]
    case = command(*args, "--cases", code=1)["cases"][0]
    assert case["suggestion"] == 0 and case["scores"] == [1., 0.]
    assert command(*args, "--weights", "ema", code=1)["status"] == "stopped"
    assert "weights differ" in command(*args, "--weights", "raw", code=2)["detail"]


def test_study_selects_local_alternative_independently(step, command, monkeypatch, tmp_path):
    directory = step()
    model, identity = local_player(directory, tmp_path / "original")
    episode = Episode((Turn(FRAME, 1),), "m", identity["training"]["vocab_sha256"], 0, 0, "h", "g", False, 1, False)
    monkeypatch.setattr(research, "recording", lambda *a: (dict(sha256="r"), episode))
    monkeypatch.setattr(research, "restore_player", lambda *a, **kw: (model, identity))
    args = ["study", "report", "--source", "original", "--weights", "raw", "--seed", "one",
            "--trained", directory]
    assert command(*args)["changed_choices"] == 0
    result = command(*args, "--alt-weights", "ema")
    assert result["alternative"]["weights"] == "ema" and result["changed_choices"] == 1
    assert "checkpoint differs" in command(*args, "--checkpoint-pin", "b" * 64, code=2)["detail"]


def test_play_keeps_raw_default_and_records_ema_choice(step, command, tmp_path):
    directory = step()
    common = ["--host", "host", "--seed", "one", "--trained", directory]
    for name, args, index in (("raw", [], 1), ("ema", ["--weights", "ema"], 0)):
        out = tmp_path / name
        receipt = command("play", out, *common, *args)
        rows = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        assert rows[0]["player"] == receipt["player"] and receipt["player"]["weights"] == name
        assert rows[1]["index"] == index
    conflict = command("play", tmp_path / "wrong", *common, "--source-pin", "x", code=2)
    assert "--checkpoint-pin" in conflict["detail"]
