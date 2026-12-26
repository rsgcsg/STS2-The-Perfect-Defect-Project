"""macOS observer staging and removal. Offline unless --test-load is requested."""
import argparse
import ctypes
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from uuid import UUID

from client.build import POLICY_VERSION, ROOM_VERSIONS, COMBAT_VERSIONS, MOD, NAME, PIN, read_package
from spire.games import verify_client_copy
from spire.library import Library


def _clone(source: Path, target: Path):
    # clonefile creates a new tree or fails. Never fall back to hard links.
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    if clonefile(bytes(source), bytes(target), 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _signature(app: Path) -> dict:
    result = subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "--verbose=2", app],
                            capture_output=True, text=True, timeout=60)
    return dict(code=result.returncode, detail=result.stderr.strip())


def preflight(library: Library, package: Path, session: UUID, base: Path, *, test_load=False, route=False, combat=False, decide=None, seed=None, rooms=None) -> dict:
    if sys.platform != "darwin" or session.version != 4:
        raise ValueError("requires macOS and a fresh UUIDv4")
    if base.resolve() != base or base.is_relative_to(library.root):
        raise ValueError("expected an unlinked scratch directory outside the library")
    work = base / str(session)
    work.mkdir(mode=0o700, parents=True)
    report = dict(ok=False, launched=False, work=str(work), package=package.name,
                  session=str(session), signatures={})

    def check(step, game):
        result = _signature(game / "SlayTheSpire2.app")
        report["signatures"][step] = result
        if result["code"]:
            raise ValueError(f"signature check failed: {step}")

    try:
        receipt = read_package(package)
        if receipt["version"] == POLICY_VERSION and test_load and combat is not True:
            raise ValueError("policy control mode requires the first turn goal")
        if combat == "rooms":
            if (receipt["version"] not in ROOM_VERSIONS or not isinstance(seed, str)
                    or not re.fullmatch("[A-Z0-9]{1,32}", seed)
                    or type(rooms) is not int or rooms < 1 or rooms > 99):
                raise ValueError("rooms requires a rooms package, seed (1–32 uppercase letters/digits) and 1–99 rooms")
            report.update(seed=seed, rooms=rooms)
        elif seed is not None or rooms is not None:
            raise ValueError("seed and rooms require --combat rooms")
        elif combat is not True and combat is not False and combat != "battle":
            raise ValueError("unknown combat goal")
        if route and combat:
            raise ValueError("select one control mode")
        if decide is not None and not (route or combat):
            raise ValueError("a controller requires a gameplay mode")
        if (route or combat) and not test_load:
            raise ValueError("control requires test-load")
        if test_load and (route != (receipt["version"] == "0.4.0")
                          or bool(combat) != (receipt["version"] in COMBAT_VERSIONS)
                          or (combat == "battle" and receipt["version"] == "0.5.0")):
            raise ValueError("wrong control mode for the selected package")
        if route or combat:
            report["route"] = True
        if combat:
            report["combat"] = combat
        original = verify_client_copy(library, NAME, expected_sha256=PIN)
        report["source"] = original
        for field, key in (("game", "game_sha256"), ("godot", "godotsharp_sha256"),
                           ("executable_sha256", "executable_sha256")):
            if receipt[field] != original[key]:
                raise ValueError(f"observer targets another {field}")
        source = Path(original["copy_root"])
        check("source", source)
        game = work / "game"
        _clone(source, game)
        report["clone"] = verify_client_copy(library, NAME, expected_sha256=PIN, copy_root=game)
        check("clone", game)

        # 0.115 ModManager.Initialize scans mods beside the executable without Steam.
        mods = game / "SlayTheSpire2.app/Contents/MacOS/mods"
        mods.mkdir()
        target = mods / MOD
        target.mkdir()
        report["staged"] = {}
        for suffix, key in ((".dll", "observer"), (".json", "manifest_sha256")):
            name = MOD + suffix
            path = target / name
            path.write_bytes((package / MOD / name).read_bytes())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != receipt[key]:
                raise ValueError(f"changed staged file: {name}")
            report["staged"][name] = digest
        # A modded bundle and an intact original are separate claims. Keep
        # the staged signature verdict, even when removal succeeds.
        try:
            if test_load:
                from client.session import observe
                report["signatures"]["with_observer"] = _signature(game / "SlayTheSpire2.app")
                observe(work, package, session, report, decide=decide)
            else:
                check("with_observer", game)
        finally:
            if test_load:
                from client.session import games
                if games():
                    raise ValueError("game still running, retain staging directory")
            if mods.resolve(strict=True) != mods or target.resolve(strict=True) != target:
                raise ValueError("unexpected link in staging tree")
            if list(mods.iterdir()) != [target] or {p.name for p in target.iterdir()} != set(report["staged"]):
                raise ValueError("unexpected file in staging tree")
            for name, digest in report["staged"].items():
                path = target / name
                if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"staged file changed: {name}")
            # Only this run created the directory. Retain both files as evidence.
            removed = work / "removed"
            if os.path.lexists(removed):
                raise FileExistsError(removed)
            mods.rename(removed)
            report["restored"] = verify_client_copy(library, NAME, expected_sha256=PIN, copy_root=game)
            check("restored", game)
            report["restoration_verified"] = True
        report["ok"] = True
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("session", type=UUID)
    parser.add_argument("--test-load", action="store_true",
                        help="authorize two offline launches and enable Mods in a new profile")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--combat", nargs="?", choices=("turn", "battle", "rooms"), const="turn",
                      help="first turn, first battle or a bounded series through rewards")
    parser.add_argument("--seed", help="explicit game seed for --combat rooms")
    parser.add_argument("--rooms", type=int, help="stop on the map after this many fights")
    mode.add_argument("--route", action="store_true", help="play an isolated Defect opening")
    args = parser.parse_args()
    try:
        library = Library(Path.home() / ".local/share/spireagent/retained")
        report = preflight(library, args.package, args.session,
                           Path.home() / "Library/Caches/SpireAgent/windows", test_load=args.test_load,
                           route=args.route, combat=True if args.combat == "turn" else args.combat or False,
                           seed=args.seed, rooms=args.rooms)
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(ok=False, launched=False, error=str(exc))))
        return 2
    print(json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
