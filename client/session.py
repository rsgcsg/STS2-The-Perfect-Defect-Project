"""Bounded, offline macOS load test on a fresh copy and an empty profile."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from uuid import uuid4

from client.verify import verify

DATA = Path("Library/Application Support/SlayTheSpire2")
EXE = "Slay the Spire 2"


def _snapshot(root):
    tree = hashlib.sha256()
    count = 0
    if not root.exists():
        return dict(files=0, exists=False)
    for folder, dirs, files in os.walk(root, onerror=_fail):
        dirs.sort()
        for name in sorted(dirs + files):
            path = Path(folder) / name
            if path.is_symlink():
                raise ValueError("unexpected link in profile")
            tree.update(os.fsencode(path.relative_to(root)) + b"\0")
            if name in files:
                with path.open("rb") as stream:
                    tree.update(hashlib.file_digest(stream, "sha256").digest())
                count += 1
    return dict(files=count, digest=tree.hexdigest(), exists=root.exists())


def _fail(error):
    raise error


def enable(home):
    settings = home / DATA / "default/1/settings.save"
    if settings.resolve(strict=True) != settings or settings.stat().st_nlink != 1:
        raise ValueError("linked settings")
    raw = settings.read_bytes()
    data = json.loads(raw)
    if data["schema_version"] != 8 or data["mod_settings"] is not None:
        raise ValueError("expected fresh client settings, schema 8")
    data["mod_settings"] = {"mods_enabled": True}
    with (home.parent / "before.save").open("xb") as backup:
        backup.write(raw)
    tmp = settings.with_suffix(".tmp")
    with tmp.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    tmp.replace(settings)
    return dict(schema_version=8, mods_enabled=True)


def games():
    result = subprocess.run(["/bin/ps", "-ax", "-o", "pid=,comm="], check=True,
                            capture_output=True, text=True)
    return [int(line.split()[0]) for line in result.stdout.splitlines() if line.endswith(EXE)]


def _owns(pid, executable):
    buf = ctypes.create_string_buffer(4096)
    size = ctypes.CDLL(None).proc_pidpath(pid, buf, len(buf))
    return size > 0 and buf.value == bytes(executable)


def launch(work, report, *, bootstrap, decide=None):
    if games():
        raise ValueError("game in use")
    app = work / "game/SlayTheSpire2.app"
    executable = app / "Contents/MacOS" / EXE
    home = work / "home"
    tag = "bootstrap" if bootstrap else "observer"
    session = str(uuid4()) if bootstrap else report["session"]
    stdout = work / (tag + ".stdout")
    stderr = work / (tag + ".stderr")
    stdout.touch(exist_ok=False)
    stderr.touch(exist_ok=False)
    run = report[tag] = dict(session=session, requested=True)
    start = time.monotonic()
    route = not bootstrap and report.get("route", False)
    if route:
        from client.route import answer, example
        if decide is None:
            decide = example
        turns = home / "turns"
        turns.mkdir(mode=0o700)
        run["replies"] = []
    params = ["--env", f"SPIRE_ROUTE={session}"] if route else []
    battle = route and report.get("combat") in ("battle", "rooms")
    frames, timeout = (3000, 120) if route else (480, 55)
    if battle:
        frames, timeout = 5400, 200
        params.extend(["--env", f"SPIRE_BATTLE={session}"])
        if report["combat"] == "rooms":
            timeout = 120 + report["rooms"] * 120
            frames = (timeout - 20) * 30
            params.extend(["--env", f"SPIRE_ROOMS={session}", "--env", "SPIRE_SEED=" + report["seed"],
                           "--env", "SPIRE_LIMIT=" + str(report["rooms"])])
    elif route and report.get("combat"):
        params.extend(["--env", f"SPIRE_FIRST_TURN={session}"])
    # Use LaunchServices. Neither re-sign nor override any system prompt.
    subprocess.run(["/usr/bin/open", "-n", "-g", "--stdout", stdout, "--stderr", stderr,
                    "--env", f"HOME={home}", "--env", f"USERPROFILE={home}",
                    "--env", f"SPIRE_OBSERVER_SESSION={session}", *params, app, "--args",
                    "--headless", "--verbose", "--force-steam=off", "--clientId=1",
                    "--max-fps", "30", "--quit-after", str(frames)], check=True, timeout=30)
    while time.monotonic()-start < 10:
        pid = next((pid for pid in games() if _owns(pid, executable)), None)
        if pid:
            break
        time.sleep(.2)
    else:
        raise ValueError("no matching client process observed, inspect the launch request")
    report["launched"] = True
    run["pid"] = pid
    while _owns(pid, executable) and time.monotonic()-start < timeout:
        if route and "decision_error" not in run:
            try:
                reply = answer(turns, len(run["replies"])+1, decide)
                if reply is not None:
                    run["replies"].append(reply)
            except Exception as error:
                run["decision_error"] = type(error).__name__
        time.sleep(.1 if route else .4)
    if _owns(pid, executable):
        run["stop_requested"] = True
        os.kill(pid, signal.SIGINT)
        for _ in range(20):
            time.sleep(.25)
            if not _owns(pid, executable):
                break
    run["seconds"] = time.monotonic()-start
    if _owns(pid, executable):
        raise ValueError("client has not stopped")
    text = stdout.read_text(errors="replace") + stderr.read_text(errors="replace")
    run["steam_disabled"] = bool(re.search(
        "Steam not initialized|Skipping Steam initialization|Steam initialization skipped", text, re.I))
    if not run["steam_disabled"]:
        raise ValueError("offline startup unconfirmed")
    return pid


def observe(work, package, session, report, *, decide=None):
    profile = Path.home() / DATA
    original = _snapshot(profile)
    home = work / "home"
    (home / DATA).mkdir(parents=True)
    try:
        launch(work, report, bootstrap=True)
        if original != _snapshot(profile):
            raise ValueError("shared profile changed during bootstrap")
        report["setting"] = enable(home)
        for name, digest in report["staged"].items():
            path = work / "game/SlayTheSpire2.app/Contents/MacOS/mods/SpireObserver" / name
            if path.resolve(strict=True) != path or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("staged observer changed before restart")
        pid = launch(work, report, bootstrap=False, decide=decide)
        with (work / "observer.stdout").open() as stream:
            report["observation"] = verify(package, stream, pid, session)
        if report.get("route"):
            opening = report["observation"]["opening"]
            replies = opening["replies"]
            if report.get("combat") == "rooms":
                journey = report["observation"]["rooms"]
                if (not journey["complete"] or report["seed"] != journey["seed"]
                        or report["rooms"] != journey["limit"]):
                    raise ValueError(f'rooms incomplete: {journey["stage"]}')
                replies = journey["replies"]
            elif report.get("combat"):
                combat = report["observation"]["combat"]
                goal = "battle" if report["combat"] == "battle" else "turn"
                if not combat["complete"] or combat["goal"] != goal:
                    raise ValueError(f"incomplete combat goal: {goal}")
                replies = replies + combat["replies"]
            if replies != report["observer"]["replies"] or not opening["complete"]:
                raise ValueError("incomplete opening or unmatched controller replies")
    finally:
        report["shared_files"] = original["files"]
        report["shared_unchanged"] = original == _snapshot(profile)
        if not report["shared_unchanged"]:
            raise ValueError("shared profile changed")
