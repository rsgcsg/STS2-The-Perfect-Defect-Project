from pathlib import Path

import pytest

from spire.archive import retain_step
from spire.learning.native import digest
from spire.library import Library
from spire.selection import Player, restore_player
from tests.test_status import run


@pytest.fixture
def library(tmp_path):
    return Library(tmp_path / "private", create=True)


def hashes(folder: Path):
    return {p.relative_to(folder): digest(p) for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("group", [False, True])
def test_private_round_trip_and_name_ownership(tmp_path, library, run, group):
    checkpoint = run(group=group)
    step = tmp_path / "step-1"
    if not group:
        (step / "game/worker.log").write_bytes(b"")
    record = retain_step(library, "step/a", step)
    metadata = record["set"]["metadata"]
    assert metadata["kind"] == "train-step" and metadata["checkpoint_sha256"] == checkpoint
    assert metadata["plan"]["host_pin"] == "b"*64
    with pytest.raises(FileExistsError):
        retain_step(library, "step/a", step)
    for name in ("a", "report/a", "step/../a"):
        with pytest.raises(ValueError):
            retain_step(library, name, step)
    reopened = Library(library.root)
    assert reopened.names() == ["step/a"]
    with pytest.raises(ValueError, match="RL6"):
        restore_player(reopened, tmp_path / "player", Player("step/a", "raw"))
    dest = tmp_path / "other"
    reopened.restore("step/a", dest, expected_sha256=record["sha256"])
    assert hashes(dest) == hashes(step)
    assert retain_step(library, "step/b", dest)["sha256"] == record["sha256"]


def test_bad_journal_and_linked_inputs(tmp_path, library, run):
    run(group=True)
    step = tmp_path / "step-1"
    events = step / "game/2/events.jsonl"
    events.write_bytes(events.read_bytes()[:-10])
    with pytest.raises(ValueError, match="incomplete"):
        retain_step(library, "step/x", step)
    other = tmp_path / "other"
    events.parent.rename(other)
    events.parent.symlink_to(other)
    with pytest.raises(ValueError, match="unlinked"):
        retain_step(library, "step/x", step)
    events.parent.unlink()
    with pytest.raises(ValueError):
        retain_step(library, "step/x", step)
    assert library.names() == []


def test_interrupted_write_and_corrupt_reuse(tmp_path, library, run, monkeypatch):
    run()
    step = tmp_path / "step-1"
    publish = library._publish

    def interrupted(path, data, *, reuse=False):
        if not reuse:
            raise OSError("full")
        publish(path, data, reuse=reuse)

    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish", interrupted)
        with pytest.raises(OSError, match="full"):
            retain_step(library, "step/x", step)
    assert library.names() == []
    blob = library.root / "objects/sha256" / digest(step / "request.json")
    blob.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        retain_step(library, "step/x", step)
    assert blob.read_bytes() == b"damaged"
    blob.unlink()
    blob.symlink_to(step / "request.json")
    with pytest.raises(ValueError, match="linked"):
        retain_step(library, "step/x", step)
    assert library.names() == []


def test_pending_names_hidden_and_writes_explicit(tmp_path, library, run, monkeypatch):
    import os

    run()
    step = tmp_path / "step-1"
    with pytest.raises(PermissionError):
        retain_step(Library(library.root), "step/x", step)
    link = os.link

    def before_publish(source, target):
        if target.name == "x":
            assert library.names() == []
            raise OSError("interrupted")
        link(source, target)

    monkeypatch.setattr(os, "link", before_publish)
    with pytest.raises(OSError, match="interrupted"):
        retain_step(library, "step/x", step)
    assert library.names() == []


def test_player_requires_exact_receipt_but_no_optimizer_or_recordings(tmp_path, library, run):
    from spire.archive import retain_player

    pin = run()
    step = tmp_path / "step-1"
    (step / "optimizer.safetensors").unlink()
    with pytest.raises(ValueError, match="checkpoint differs"):
        retain_player(library, "player/mine", step, checkpoint_pin="0"*64)
    assert not library.names()
    receipt = retain_player(library, "player/mine", step, checkpoint_pin=pin)
    assert receipt["set"]["metadata"] == dict(kind="rl6", policy_version=1, weights=["raw"])
    assert set(receipt["set"]["files"]) == {"checkpoint.safetensors", "vocab.json"}
    restored = tmp_path / "read"
    player, identity = restore_player(library, restored, Player("player/mine", "raw", receipt["sha256"]))
    assert player.version == 1 and identity["checkpoint_sha256"] == pin
    with pytest.raises(ValueError, match="EMA"):
        restore_player(library, tmp_path / "ema", Player("player/mine", "ema"))
    with pytest.raises(FileExistsError):
        retain_player(library, "player/mine", step)
    (step / "vocab.json").write_bytes(b"other")
    with pytest.raises(ValueError, match="receipt"):
        retain_player(library, "player/changed", step)
    assert library.names() == ["player/mine"]
