"""Choose retained game inputs. File checks confer no launch or save authority."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from spire.library import Library


@dataclass(frozen=True)
class Host:
    dll: Path
    game_dll: Path
    build: Path
    identity: dict


_BIN = "src/Sts2Headless/bin/Release/net9.0/"
_DLL = _BIN + "Sts2Headless.dll"
_GAME = "lib/sts2.dll"
_BUILD = "direct-build.json"
_TABLES = "lib/native-localization/"
_LIBS = ("0Harmony", "MonoMod.Backports", "MonoMod.ILHelpers", "Sentry.Godot",
         "Sentry", "SmartFormat.ZString", "SmartFormat", "Steamworks.NET", "System.IO.Hashing")


def _check(label, actual, expected):
    if not actual or actual != expected:
        raise ValueError(f"{label} mismatch: got {actual!r}, expected {expected!r}")


def _payload(files, key):
    if key not in files or files[key]["payload"]["size"] <= 0:
        raise ValueError(f"missing or empty game file: {key}")
    return files[key]["payload"]["sha256"]


def _host_identity(record, root):
    meta = record["set"]["metadata"]
    files = record["set"]["files"]
    _check("host DLL path", meta["dll"], _DLL)
    required = {_BUILD, _DLL, _GAME, _TABLES + "manifest.json",
                _BIN + "Sts2Headless.deps.json", _BIN + "Sts2Headless.runtimeconfig.json",
                _BIN + "GodotSharp.dll", *(f"lib/{name}.dll" for name in _LIBS)}
    for key in sorted(required):
        _payload(files, key)

    build = json.loads((root / _BUILD).read_bytes())
    _check("build schema", build["schema"], "stpd/rl6-3d-build-manifest-2")
    game = build["game"]
    adapter = build["adapter"]
    for key in ("platform", "machine", "game_version", "sts2_dll_sha256", "sts2_mvid"):
        _check(key, game[key], meta[key])
    if game["dll_verified_from_disk"] is not True or meta["dll_verified_from_disk"] is not True:
        raise ValueError("unverified game assembly in build receipt")
    _check("game DLL", _payload(files, _GAME), game["sts2_dll_sha256"])
    _check("host DLL", _payload(files, _DLL), adapter["headless_dll_sha256"])
    _check("host receipt", adapter["headless_dll_sha256"], meta["headless_dll_sha256"])
    _check("vocabulary", build["vocab"]["digest"], meta["vocab_digest"])

    # Rebuild the ordered localization digest from the verified payloads.
    tables = json.loads((root / _TABLES / "manifest.json").read_bytes())
    _check("localization schema", tables["schema"], "sts2.headless/native-localization-1")
    required_before_tables = len(required)
    rows = []
    for entry in tables["files"]:
        language, table = entry["language"], entry["table"]
        key = f"{_TABLES}{language}/{table}"
        _check(key, _payload(files, key), entry["sha256"])
        required.add(key)
        rows.append(dict(language=language, table=table, sha256=entry["sha256"]))
    if not rows or len(required) != len(rows) + required_before_tables:
        raise ValueError("empty or repeated localization inputs")
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    _check("localization", digest, tables["localization_sha256"])
    # No extra assemblies beside the executable that can shadow the chosen game.
    if extra := files.keys() - required:
        raise ValueError(f"unexpected host inputs: {sorted(extra)}")

    return dict(name=record["name"], sha256=record["sha256"], kind="host",
                platform=game["platform"], machine=game["machine"],
                game_version=game["game_version"], game_sha256=game["sts2_dll_sha256"],
                sts2_mvid=game["sts2_mvid"], host_sha256=adapter["headless_dll_sha256"],
                adapter=adapter, vocab_digest=meta["vocab_digest"],
                source_pack_sha256=tables["source_pack_sha256"],
                verified_files=len(files), total_files=len(files))


def restore_host(library: Library, name: str, destination: Path, *,
                 expected_sha256: str | None = None, host_sha256: str | None = None,
                 game_sha256: str | None = None, vocab_digest: str | None = None) -> Host:
    """Publish only a verified new directory. Re-select a previous pin to roll back.

    vocab_digest is the vocabulary content identity, not the JSON file digest.
    The caller owns the selected directory and supplies the runtime and vocabulary.
    """
    record = library.read(name, expected_sha256=expected_sha256)
    _check("kind", record["set"]["metadata"].get("kind"), "host")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(library.root):
        raise ValueError("restore outside the read-only library")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        root = Path(work) / "host"
        library.restore(name, root, expected_sha256=record["sha256"])
        identity = _host_identity(record, root)
        for key, value in (("host_sha256", host_sha256), ("game_sha256", game_sha256),
                           ("vocab_digest", vocab_digest)):
            if value is not None:
                _check(key, identity[key], value)
        destination.mkdir(mode=0o700)
        root.rename(destination)
    return Host(destination / _DLL, destination / _GAME, destination / _BUILD, identity)


_APP = "SlayTheSpire2.app/Contents/"
_RES = _APP + "Resources/"
_EXE = _APP + "MacOS/Slay the Spire 2"
_RELEASE = _RES + "release_info.json"
_PACK = _RES + "Slay the Spire 2.pck"


def inspect_game(library: Library, name: str, *, expected_sha256: str | None = None) -> dict:
    """Verify the complete host or just the four client identity files."""
    record = library.read(name, expected_sha256=expected_sha256)
    meta = record["set"]["metadata"]
    files = record["set"]["files"]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "game"
        if meta.get("kind") == "host":
            return restore_host(library, name, root, expected_sha256=record["sha256"]).identity
        _check("kind", meta.get("kind"), "client")
        _check("platform", meta["platform"], "darwin")
        machine = meta["architecture"]
        if machine not in ("arm64", "x86_64"):
            raise ValueError(f"unsupported client architecture: {machine}")
        data = f"{_RES}data_sts2_macos_{machine}/"
        selected = {_EXE: "executable_sha256", data + "sts2.dll": "sts2_dll_sha256",
                    data + "GodotSharp.dll": "godotsharp_sha256"}
        for key, field in selected.items():
            _check(field, _payload(files, key), meta[field])
        _payload(files, _APP + "Info.plist")
        pack = _payload(files, _PACK)
        keys = (*selected, _RELEASE)
        library.restore(name, root, expected_sha256=record["sha256"], files=keys)
        if not (root / _EXE).stat().st_mode & 0o100:
            raise ValueError("client lacks owner execute permission")
        release = json.loads((root / _RELEASE).read_bytes())
        for key in ("version", "commit"):
            _check(key, release[key], meta[key])
        return dict(name=name, sha256=record["sha256"], kind="client",
                    platform=meta["platform"], machine=machine, game_version=release["version"],
                    game_sha256=meta["sts2_dll_sha256"], commit=release["commit"],
                    executable_sha256=meta["executable_sha256"],
                    godotsharp_sha256=meta["godotsharp_sha256"], declared_pack_sha256=pack,
                    verified_files=len(keys), total_files=len(files))


def require_same_game(host_identity: dict, client_identity: dict) -> None:
    """Compare verified identities only. Equality does not establish save compatibility."""
    _check("host kind", host_identity["kind"], "host")
    _check("client kind", client_identity["kind"], "client")
    for key in ("platform", "machine", "game_version", "game_sha256"):
        _check(key, client_identity[key], host_identity[key])
    _check("localization source", client_identity["declared_pack_sha256"],
           host_identity["source_pack_sha256"])


def verify_client_copy(library: Library, name: str, *, expected_sha256: str | None = None,
                       copy_root: Path | None = None) -> dict:
    """Read only the existing isolated game tree. Never follow a link or open a profile."""
    record = library.read(name, expected_sha256=expected_sha256)
    _check("kind", record["set"]["metadata"].get("kind"), "client")
    identity = inspect_game(library, name, expected_sha256=record["sha256"])
    root = copy_root if copy_root is not None else library.root / "clients" / record["sha256"] / "game"
    if root.resolve(strict=True) != root:
        raise ValueError("linked isolated game directory")
    files = record["set"]["files"]
    seen = set()

    def visit(directory):
        for path in directory.iterdir():
            key = path.relative_to(root).as_posix()
            if path.is_symlink():
                raise ValueError(f"linked client entry: {key}")
            if path.is_dir():
                visit(path)
                continue
            if not path.is_file() or key not in files:
                raise ValueError(f"unexpected client entry: {key}")
            entry = files[key]
            if (path.stat().st_mode & 0o111) != entry["execute"]:
                raise ValueError(f"client execute permissions changed: {key}")
            _check(f"client size {key}", path.stat().st_size, entry["payload"]["size"])
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            _check(key, digest, entry["payload"]["sha256"])
            seen.add(key)

    visit(root)
    if missing := files.keys() - seen:
        raise ValueError(f"missing client files: {sorted(missing)}")
    return dict(identity, verified_copy_files=len(seen), copy_root=str(root))
