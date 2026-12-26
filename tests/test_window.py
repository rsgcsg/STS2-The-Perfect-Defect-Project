"""Use a miniature retained client, real clonefile and scripted signature verdicts."""
import json
from pathlib import Path
import sys
from uuid import uuid4

import pytest

from client import build, window
from test_games import client, store
from test_library import sha

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS clonefile")


@pytest.fixture
def candidate(store, monkeypatch):
    source = client(store).resolve()
    pin = source.parent.name
    monkeypatch.setattr(window, "NAME", "client")
    monkeypatch.setattr(window, "PIN", pin)
    monkeypatch.setattr(build, "PIN", pin)
    receipt = dict(client=pin, version="0.2.0", game=sha(b"logic"), godot=sha(b"godot"),
                   executable_sha256=sha(b"game"), observer=sha(b"dll"),
                   manifest_sha256=sha(b"manifest"))
    package = store.out.parent / build.package_id(receipt)
    folder = package / build.MOD
    folder.mkdir(parents=True)
    (folder / "SpireObserver.dll").write_bytes(b"dll")
    (folder / "SpireObserver.json").write_bytes(b"manifest")
    (package / "receipt.json").write_text(json.dumps(receipt))
    return source, (store.library, package, uuid4(), store.out.resolve())


@pytest.mark.parametrize("failure", ["source", "clone", "with_observer", "restored", None])
def test_isolated_signature_sequence(candidate, monkeypatch, failure):
    source, args = candidate
    steps = ["source", "clone", "with_observer", "restored"]
    calls = []

    def signature(app):
        step = steps[len(calls)]
        calls.append(step)
        assert (app.parent == source) == (step == "source")
        mods = app / "Contents/MacOS/mods"
        assert mods.exists() == (step == "with_observer")
        return {"code": int(step == failure)}

    monkeypatch.setattr(window, "_signature", signature)
    result = window.preflight(*args)
    assert calls == (steps[:steps.index(failure) + 1] if failure in ("source", "clone") else steps)
    if failure in ("with_observer", None):
        assert result["restoration_verified"]
        assert (Path(result["work"]) / "removed" / build.MOD / "SpireObserver.dll").is_file()
        assert not (Path(result["work"]) / "game/SlayTheSpire2.app/Contents/MacOS/mods").exists()
    else:
        assert not result.get("restoration_verified")
    assert result["ok"] == (failure is None)
    assert not result["launched"]
    assert not (source / "SlayTheSpire2.app/Contents/MacOS/mods").exists()
    report = Path(result["work"]) / "report.json"
    with pytest.raises(FileExistsError):
        window.preflight(*args)
    assert json.loads(report.read_bytes()) == result


def test_recheck_cloned_files(candidate, monkeypatch):
    source, args = candidate
    clone = window._clone

    def damage(src, dst):
        clone(src, dst)
        next(dst.rglob("*.pck")).write_bytes(b"fake")

    monkeypatch.setattr(window, "_signature", lambda app: {"code": 0})
    monkeypatch.setattr(window, "_clone", damage)
    result = window.preflight(*args)
    assert not result["ok"] and "pck" in result["error"]
    assert next(source.rglob("*.pck")).read_bytes() == b"pack"
    assert list(result["signatures"]) == ["source"]


@pytest.mark.parametrize("change", ["extra", "replacement", "game"])
def test_only_remove_our_own_unchanged_package(candidate, monkeypatch, change):
    source, args = candidate

    def signature(app):
        mods = app / "Contents/MacOS/mods"
        if mods.exists():
            if change == "extra":
                (mods / "other").write_bytes(b"keep")
            elif change == "replacement":
                (mods / build.MOD / "SpireObserver.dll").write_bytes(b"changed")
            else:
                next(app.rglob("*.pck")).write_bytes(b"wrong game")
        return {"code": 0}

    monkeypatch.setattr(window, "_signature", signature)
    result = window.preflight(*args)
    assert not result["ok"] and not result.get("restoration_verified")
    if change != "game":
        assert (Path(result["work"]) / "game/SlayTheSpire2.app/Contents/MacOS/mods").exists()
    assert next(source.rglob("*.pck")).read_bytes() == b"pack"


def test_enable_only_new_isolated_mod_preference(tmp_path):
    from client.session import DATA, enable
    home = tmp_path.resolve() / "home"
    settings = home / DATA / "default/1/settings.save"
    settings.parent.mkdir(parents=True)
    data = dict(schema_version=8, mod_settings=None, seen_ea_disclaimer=False, other=[4])
    for changes in (dict(schema_version=7), dict(mod_settings=dict(mods_enabled=False))):
        raw = json.dumps(data | changes)
        settings.write_text(raw)
        with pytest.raises(ValueError):
            enable(home)
        assert settings.read_text() == raw
    settings.write_text(json.dumps(data))
    enable(home)
    assert (home.parent / "before.save").read_text() == json.dumps(data)
    assert json.loads(settings.read_bytes()) == data | {"mod_settings": {"mods_enabled": True}}
    with pytest.raises(ValueError):
        enable(home)


def test_launch_failure_restores_when_stopped(candidate, monkeypatch):
    from client import session
    _, args = candidate
    monkeypatch.setattr(window, "_signature", lambda _: {"code": 0})
    monkeypatch.setattr(session, "games", lambda: [])

    def refuse(*args, **kwargs):
        raise ValueError("client refused")

    monkeypatch.setattr(session, "observe", refuse)
    result = window.preflight(*args, test_load=True)
    assert result["restoration_verified"] and result["error"] == "client refused"
    assert not result["ok"]


@pytest.mark.parametrize("version,mode", [
    ("0.2.0", {"combat": True}),
    ("0.4.0", {"combat": True}),
    ("0.5.0", {"route": True}),
    ("0.5.0", {"combat": "battle"}),
    ("0.11.0", {"combat": "battle"}),
    ("0.11.0", {"combat": "rooms", "seed": "SPIREOPEN7", "rooms": 2}),
    ("0.6.0", {}),
    ("0.6.0", {"route": True}),
    ("0.5.0", {}),
    ("0.5.0", {"combat": True, "route": True}),
])
def test_combat_requires_matching_explicit_mode(candidate, monkeypatch, version, mode):
    _, args = candidate
    monkeypatch.setattr(window, "read_package", lambda _: dict(version=version))
    monkeypatch.setattr(window, "verify_client_copy", lambda *_a, **_k: pytest.fail("unexpected staging"))
    result = window.preflight(*args, test_load=True, **mode)
    assert not result["ok"] and not result["launched"] and "control mode" in result["error"]
