import os
from pathlib import Path

import pytest

from spire.games import inspect_game
from spire.games.rebuild import rebuild
from spire.library import Library


def test_copy_selected_set_only(tmp_path, monkeypatch):
    vault = Library(tmp_path / "source", create=True)
    input_file = tmp_path / "payload"
    input_file.write_bytes(b"selected")
    ref = vault._retain("source/example", dict(kind="host-source"), {"host.cs": input_file})
    vault._retain("unrelated", {}, {"other": input_file})
    destination = tmp_path / "other"
    with pytest.raises(ValueError, match="different contents"):
        vault.copy_to("source/example", destination, expected_sha256="0"*64)
    assert not destination.exists()
    with pytest.raises(ValueError, match="separate"):
        vault.copy_to("source/example", vault.root / "child", expected_sha256=ref["sha256"])
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError, match="separate"):
        vault.copy_to("source/example", Path("~/source/child"), expected_sha256=ref["sha256"])
    assert not (vault.root / "child").exists()
    assert vault.copy_to("source/example", Path("~/other"), expected_sha256=ref["sha256"]) == ref
    saved = Library(destination)
    assert saved.names() == ["source/example"]
    with pytest.raises(FileExistsError):
        vault.copy_to("source/example", destination, expected_sha256=ref["sha256"])
    saved.restore("source/example", tmp_path / "load", expected_sha256=ref["sha256"])
    assert (tmp_path / "load/host.cs").read_bytes() == b"selected"
    with pytest.raises(ValueError, match="requested contents"):
        vault._retain("wrong", {}, {"file": input_file}, expected_sha256=ref["sha256"])
    assert "wrong" not in vault.names()


def test_untrusted_build_never_starts(tmp_path):
    vault = Library(tmp_path / "library", create=True)
    project = tmp_path / "project"
    project.write_text("untrusted")
    vault._retain("source/a", dict(kind="host-source"), {"example.csproj": project})
    out = tmp_path / "out"
    for pin in (None, "", "0"*64):
        with pytest.raises(ValueError, match="different contents|trusted"):
            rebuild(vault, "source/a", out, pin=pin)
    assert not out.exists()


def test_clean_source_reconstructs_complete_host(tmp_path):
    if "SPIRE_BUILD_LIBRARY" not in os.environ:
        pytest.skip("requires pinned SDK and private host materials")
    material = Library(Path(os.environ["SPIRE_BUILD_LIBRARY"]))
    out = tmp_path / "build space"
    result = rebuild(material, "source/decisions-111", out,
                     pin="7043823f59b36ab10cb1a5d991344b2453678bb04c1cf60b999a714218979723")
    assert len(result["compiled"]) == 4 and result["reused"] == 104
    actual = inspect_game(Library(out / "library"), result["host"], expected_sha256=result["host_pin"])
    assert actual["verified_files"] == 108
    assert actual["host_sha256"] == result["compiled"]["src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"]
