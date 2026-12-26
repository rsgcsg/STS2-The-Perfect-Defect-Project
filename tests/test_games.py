"""Use real Library restores with small synthetic retained sets, never installed files."""
import json
import pytest

import test_library as storage
from spire.games import (inspect_game, require_same_game, restore_host, verify_client_copy,
                         _APP, _BIN, _BUILD, _DLL, _EXE, _GAME, _LIBS, _PACK, _RELEASE,
                         _RES, _TABLES)


@pytest.fixture
def store():
    case = storage.LibraryTest()
    case.setUp()
    try:
        yield case
    finally:
        case.doCleanups()


def save(store, name, files, metadata):
    store.publish(name, files)
    path = store.inputs / name
    record = json.loads(path.read_bytes())
    record["set"]["metadata"] = metadata
    if _EXE in files:
        record["set"]["files"][_EXE]["execute"] = 0o100
    record["sha256"] = storage.sha(storage.encode(record["set"]))
    path.write_bytes(storage.encode(record))
    return record["sha256"]


def host(store, name="old", program=b"original", missing=None, replace=None):
    game = dict(platform="darwin", machine="arm64", game_version="v3", sts2_mvid="test",
                sts2_dll_sha256=storage.sha(b"logic"), dll_verified_from_disk=True)
    adapter = dict(headless_dll_sha256=storage.sha(program))
    vocab = dict(digest=storage.sha(b"vocabulary"))
    build = dict(schema="stpd/rl6-3d-build-manifest-2", game=game, adapter=adapter, vocab=vocab)
    rows = [dict(language="eng", table="cards.json", sha256=storage.sha(b"table"))]
    tables = dict(schema="sts2.headless/native-localization-1", files=rows,
                  source_pack_sha256=storage.sha(b"pack"),
                  localization_sha256=storage.sha(json.dumps(rows, separators=(",", ":")).encode()))
    files = {_BUILD: storage.encode(build), _GAME: b"logic", _DLL: program,
             _TABLES + "manifest.json": storage.encode(tables), _TABLES + "eng/cards.json": b"table",
             _BIN + "Sts2Headless.deps.json": b"{}", _BIN + "Sts2Headless.runtimeconfig.json": b"{}",
             _BIN + "GodotSharp.dll": b"godot", **{f"lib/{x}.dll": b"lib" for x in _LIBS}}
    if missing:
        del files[missing]
    files.update(replace or {})
    return save(store, name, files, dict(kind="host", dll=_DLL, vocab_digest=vocab["digest"],
                                         **game, **adapter))


def client(store):
    data = _RES + "data_sts2_macos_arm64/"
    release = dict(commit="abc", version="v3")
    files = {_PACK: b"pack", _APP + "Info.plist": b"info", _RELEASE: storage.encode(release),
             _EXE: b"game", data + "sts2.dll": b"logic", data + "GodotSharp.dll": b"godot"}
    meta = dict(kind="client", platform="darwin", architecture="arm64", **release,
                executable_sha256=storage.sha(b"game"), sts2_dll_sha256=storage.sha(b"logic"),
                godotsharp_sha256=storage.sha(b"godot"))
    pin = save(store, "client", files, meta)
    root = store.root / "clients" / pin / "game"
    for key, value in files.items():
        (root / key).parent.mkdir(parents=True, exist_ok=True)
        (root / key).write_bytes(value)
    (root / _EXE).chmod(0o700)
    return root


def test_select_and_return_without_overwriting(store):
    pin = host(store)
    host(store, "new", b"new")
    restored = restore_host(store.library, "new", store.out)
    with pytest.raises(FileExistsError):
        restore_host(store.library, "old", store.out)
    back = restore_host(store.library, "old", store.out.parent / "back", expected_sha256=pin)
    assert back.dll.read_bytes() == b"original"
    assert restored.dll.read_bytes() == b"new"
    assert back.game_dll.read_bytes() == restored.game_dll.read_bytes()
    assert back.identity["host_sha256"] != restored.identity["host_sha256"]


@pytest.mark.parametrize("field", ["expected_sha256", "host_sha256", "game_sha256", "vocab_digest"])
def test_wrong_pin_leaves_no_candidate(store, field):
    host(store)
    with pytest.raises(ValueError):
        restore_host(store.library, "old", store.out, **{field: "0" * 64})
    assert not store.out.exists()


@pytest.mark.parametrize("changes", [
    dict(missing=_TABLES + "eng/cards.json"), dict(missing=_BIN + "Sts2Headless.deps.json"),
    dict(replace={_DLL: b"other"}), dict(replace={_GAME: b"other"}),
    dict(replace={_BIN + "sts2.dll": b"shadow"}), dict(replace={_TABLES + "eng/cards.json": b"x"}),
])
def test_inconsistent_set_even_with_correct_pin(store, changes):
    pin = host(store, **changes)
    with pytest.raises(ValueError):
        restore_host(store.library, "old", store.out, expected_sha256=pin)
    assert not store.out.exists()


def test_client_identity_and_copy_are_separate(store):
    host(store)
    root = client(store)
    h = inspect_game(store.library, "old")
    c = verify_client_copy(store.library, "client")
    assert c["verified_files"] == 4 < c["verified_copy_files"] == c["total_files"]
    require_same_game(h, c)
    for key in ("game_sha256", "game_version", "machine", "declared_pack_sha256"):
        with pytest.raises(ValueError):
            require_same_game(h, dict(c, **{key: "other"}))
    with pytest.raises(ValueError):
        restore_host(store.library, "client", store.out)
    (root / _PACK).write_bytes(b"fake")
    assert inspect_game(store.library, "client")["verified_files"] == 4
    with pytest.raises(ValueError, match="pck"):
        verify_client_copy(store.library, "client")
    (root / _PACK).unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_client_copy(store.library, "client")
    (root / _PACK).symlink_to(root / _EXE)
    with pytest.raises(ValueError, match="linked"):
        verify_client_copy(store.library, "client")


@pytest.mark.parametrize("change", ["game_version", "game_sha256", "sts2_mvid",
                                    "source_pack_sha256", "machine", "platform",
                                    "direct_baseline", "direct_input"])
def test_research_selection_is_separate_from_file_integrity(change):
    from spire.games.target import GAME, BASELINE, DIRECT, research_game
    adapter = dict(direct_baseline=BASELINE, direct_input=DIRECT)
    identity = dict(GAME, adapter=adapter, kind="host")
    assert research_game(identity)["game_version"] == "v0.111.0"
    (adapter if change in adapter else identity)[change] = "different"
    with pytest.raises(ValueError):
        research_game(identity)
