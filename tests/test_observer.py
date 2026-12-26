"""Synthetic stdout checks. These exercise the reader, not the game UI."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

from client import verify


@pytest.fixture
def observe(monkeypatch):
    session = uuid4()
    package = Path("example")
    receipt = dict(version="0.2.0", manifest_sha256="m", executable_sha256="e",
                   observer="o", game="g", godot="d")
    monkeypatch.setattr(verify, "read_package", lambda path: receipt)

    def read(*phases, legacy=False, matched=True, enabled=True, index=0):
        receipt["version"] = "0.1.0" if legacy else "0.2.0"
        loaded = dict(receipt, control=False, input_capture=False, copied_saves=False)
        for name in ("observer", "game", "godot"):
            loaded[name] = dict(sha256=receipt[name], mvid=str(uuid4()))
        lines = []

        def emit(kind, data):
            event = dict(kind=kind, data=data, session=str(session), pid=7, sequence=len(lines)+1)
            lines.append(verify.PREFIX + json.dumps(event))

        emit("loaded", loaded)
        seat = dict(run=1, controller="unknown", local_single_player=True)
        for holders in ([], [dict(index=index, relic="RELIC.GORGET", enabled=enabled)]):
            chest = dict(room="1", holders=holders, button=None)
            if not legacy:
                chest.update(matched=matched and bool(holders))
            emit("scene", dict(seat, visible="NTreasureRoom", treasure=chest))
        for phase in phases:
            if phase == "overlay":
                emit("scene", dict(seat, visible="NMapScreen", treasure=None))
            elif phase == "new_run":
                emit("scene", dict(seat, visible=None, treasure=None) | {"run": 2})
            else:
                emit("treasure", dict(scene=3, phase=phase) if isinstance(phase, str) else phase)
        return verify.verify(package, lines, 7, session)

    return read


def test_legacy_scene_and_unmatched_holder(observe):
    for result in (observe(legacy=True), observe(matched=False)):
        assert result["treasure_appeared"]["after"] == 3 and not result["treasure_turns"]
    with pytest.raises(ValueError):
        observe("take", legacy=True)
    with pytest.raises(ValueError):
        observe("take", matched=False)


@pytest.mark.parametrize(("phases", "outcome"), [
    ("take award added overlay exit", "obtained"), ("skip overlay skip_exit", "skipped"),
    ("", "unknown"), ("take", "unknown"), ("skip exit", "unknown"),
    ("take award exit", "unknown"), ("award added exit", "unknown"),
    ("take award added", "unknown"), ("take lost", "unknown"),
])
def test_only_complete_chains_count(observe, phases, outcome):
    turn, = observe(*phases.split())["treasure_turns"]
    assert turn["outcome"] == outcome
    assert turn["awarded"] == ("award" in phases)
    assert turn["added"] == ("added" in phases)
    assert turn["exited"] == ("exit" in phases)


@pytest.mark.parametrize("phases", [
    ["take", "added"], ["skip", "award"], ["take", "skip_exit"], ["skip_exit"],
    ["take", "take"], ["take", "new_run", "award"], ["take", "exit", "added"],
    ["take", "award", "lost", "added"], [dict(scene=2, phase="take")],
])
def test_foreign_or_contradictory_facts(observe, phases):
    with pytest.raises(ValueError):
        observe(*phases)


def test_binding_requires_active_holder(observe):
    with pytest.raises(ValueError):
        observe(enabled=False)
    with pytest.raises(ValueError):
        observe(index=1)
