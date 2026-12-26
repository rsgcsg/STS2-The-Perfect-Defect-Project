"""Freeze local evidence without copying a whole working directory."""
import os
from pathlib import Path
import re
import shutil
import tempfile

from .learning.state import MODEL, STATE, VOCAB
from .learning.status import _inspect
from .library import Library, _CHUNK, _write_chunk
from .records.evidence import _load


def _take(source: Path, copy: Path, key: str, files: dict):
    if (source.resolve() != source or not source.is_file() or source.stat().st_nlink != 1):
        raise ValueError(f"expected an unlinked regular file: {key}")
    target = copy / key
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        while data := src.read(_CHUNK):
            _write_chunk(dst, data)
        dst.truncate()
    shutil.copymode(source, target)
    files[key] = target


def _snapshot(step: Path, copy: Path) -> dict[str, Path]:
    files = {}

    def take(key):
        _take(step / key, copy, key, files)

    for key in ("request.json", "result.json", MODEL, VOCAB, STATE):
        take(key)
    request = _load(files["request.json"].read_bytes())
    if request.get("recipe", {}).get("gateway"):
        from .learning.gateway import files as native_files
        for key in native_files(len(request["seeds"]), request):
            take("game/" + key)
        return files
    if "seeds" in request:
        if not isinstance(request["seeds"], list):
            raise ValueError("expected a training seed list")
        folders = [f"game/{i+1}" for i in range(len(request["seeds"]))]
    else:
        folders = ["game"]
    if "prefix_pages" in request.get("recipe", {}):
        take("game/pages.jsonl")
        take("game/update.json")
    for folder in folders:
        take(folder + "/events.jsonl")
        take(folder + "/receipt.json")
        if os.path.lexists(step / folder / "worker.log"):
            take(folder + "/worker.log")
    return files


def retain_player(library: Library, name: str, step: Path, *, checkpoint_pin=None) -> dict:
    """Deliver the original checkpoint and vocabulary without a training archive."""
    from safetensors import safe_open
    from .selection import MODEL_FILES, local_player

    if not name.startswith("player/"):
        raise ValueError("use player/<name> for a playable checkpoint")
    if library._receipt(name).exists():
        raise FileExistsError(name)
    if step.is_symlink() or step.resolve().is_relative_to(library.root):
        raise ValueError("select an independent training directory")
    step = step.resolve(strict=True)
    for key in (*MODEL_FILES, "result.json"):
        if (step / key).is_symlink() or not (step / key).is_file():
            raise ValueError(f"expected a regular training file: {key}")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "player"
        # Validate the private copies. The loader checks both actor layouts
        # and the embedded plan against the producer receipt.
        player, _ = local_player(step, snapshot, checkpoint_pin=checkpoint_pin)
        with safe_open(snapshot / MODEL, framework="pt") as tensors:
            # The loader required all actor parameters, or none for raw-only.
            has_ema = "ema/" + next(iter(player.actor.state_dict())) in tensors.keys()
            weights = ["raw", "ema"] if has_ema else ["raw"]
        meta = dict(kind="rl6", policy_version=player.version, weights=weights)
        return library._retain(name, meta, {key: snapshot / key for key in MODEL_FILES})


def retain_step(library: Library, name: str, step: Path) -> dict:
    """Validate the exact copy being stored. Host and earlier steps stay external."""
    if not name.startswith("step/"):
        raise ValueError("use step/<name> for a local training step")
    if library._receipt(name).exists():
        raise FileExistsError(name)
    if step.is_symlink():
        raise ValueError("linked training directory")
    step = step.resolve(strict=True)
    if step.is_relative_to(library.root) or library.root.is_relative_to(step):
        raise ValueError("keep the library separate from the training directory")
    number = re.fullmatch(r"step-([1-9][0-9]*)", step.name)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)
        files = _snapshot(step, copy)
        row, selection = _inspect(copy, int(number[1]) if number else None)
        if not selection or row["issues"] or not all(game["settled"] for game in row["games"]):
            raise ValueError(f'incomplete training step: {row["issues"]}, {row["games"]}')
        plan = _load(files["result.json"].read_bytes())["plan"]
        metadata = dict(kind="train-step", checkpoint_sha256=row["checkpoint_sha256"], plan=plan)
        return library._retain(name, metadata, files)


def retain_client(library: Library, name: str, window: Path, package: Path) -> dict:
    """Retain the observation and decision files, including unsuccessful attempts."""
    from client.build import MOD, read_package
    from .records.client import client_cases

    if not name.startswith("client/"):
        raise ValueError("use client/<name> for a client recording")
    if library._receipt(name).exists():
        raise FileExistsError(name)
    for source in (window, package):
        if source.is_symlink() or source.resolve().is_relative_to(library.root) or library.root.is_relative_to(source.resolve()):
            raise ValueError("keep the original recording and package separate from the library")
    window, package = window.resolve(strict=True), package.resolve(strict=True)
    read_package(package)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp).resolve()
        files = {}
        for key in ("report.json", "observer.stdout"):
            _take(window / key, copy, key, files)
        for path in sorted((window / "home/turns").glob("*")):
            if path.suffix in (".offer", ".choice", ".policy"):
                _take(path, copy, str(path.relative_to(window)), files)
        for key in ("receipt.json", f"{MOD}/{MOD}.dll", f"{MOD}/{MOD}.json"):
            _take(package / key, copy, f"package/{package.name}/{key}", files)
        result = client_cases(copy, copy / "package" / package.name)
        metadata = dict(kind="client-session", goal_ok=result["ok"],
                        **{key: result[key] for key in ("session", "package", "version", "turns",
                                                        "confirmed", "missing_turn_files", "usage")})
        return library._retain(name, metadata, files)


def retain_exchange(library: Library, name: str, directory: Path, *, trained=None) -> dict:
    """Freeze a checked handoff or diagnostic prefix. Keep host and player separate."""
    from .exchange import exchange_cases

    if not name.startswith("exchange/"):
        raise ValueError("use exchange/<name> for a handoff")
    if library._receipt(name).exists():
        raise FileExistsError(name)
    if directory.is_symlink():
        raise ValueError("linked exchange directory")
    directory = directory.resolve(strict=True)
    if directory.is_relative_to(library.root) or library.root.is_relative_to(directory):
        raise ValueError("keep the library separate from the exchange directory")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)
        files = {}
        _take(directory / "events.jsonl", copy, "events.jsonl", files)
        if os.path.lexists(directory / "receipt.json"):
            _take(directory / "receipt.json", copy, "receipt.json", files)
        result = exchange_cases(library, copy, trained=trained)
        last = result["cases"][-1] if result["cases"] else None
        metadata = dict(kind="exchange", last_delivery=last["delivery"] if last else None,
                        **{key: result[key] for key in (
                            "sealed", "status", "steps", "external_steps", "overrides",
                            "host", "host_pin", "player", "seed", "budget", "limit",
                            "events_sha256", "usage")})
        return library._retain(name, metadata, files)
