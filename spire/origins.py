"""Resolve a settled recording against retained/v1 manifests, never by version number."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import Episode
from .library import Library, _digest
from .records import read_episode
from .records.evidence import _load
from .selection import MODEL_FILES


def _file(ref: dict, key: str) -> str:
    return _digest(ref["set"]["files"][key]["payload"]["sha256"])


def _pin(ref: dict) -> dict:
    return {"name": ref["name"], "set_sha256": ref["sha256"]}


def _parent(library: Library, ref: dict) -> dict | None:
    """Follow an explicit recorded start. Same weights don't imply the same trial."""
    files = ref["set"]["files"]
    trial = "trial.json" in files
    prefix = "start/" if trial else ""
    start_key = prefix + "start.json"
    if start_key not in files and not trial:
        return None
    with TemporaryDirectory() as folder:
        root = Path(folder) / "evidence"
        keys = (start_key, "trial.json") if trial else (start_key,)
        library.restore(ref["name"], root, expected_sha256=ref["sha256"], files=keys)
        start = _load((root / start_key).read_bytes())
        choice = start["choice"]
        if (start["schema"] != "stpd/rl6-start-1"
                or start["checkpoint_sha256"] != _file(ref, prefix + MODEL_FILES[0])
                or start["vocab_sha256"] != _file(ref, MODEL_FILES[1])
                or choice["plan_sha256"] != _file(ref, prefix + "plan.json")):
            raise ValueError("start differs from saved model inputs")
        if trial:
            evidence = _load((root / "trial.json").read_bytes())
            if (evidence["schema"] != "stpd/rl6-cpu-trial-1" or evidence["start"] != start
                    or evidence["final"]["sha256"] != _file(ref, MODEL_FILES[0])):
                raise ValueError("trial differs from saved model")
    mode = choice["mode"]
    if mode == "fresh":
        return {"mode": mode}
    if mode not in ("raw", "ema", "resume"):
        raise ValueError("unknown starting mode")
    source = start["retained"]
    return dict(mode=mode, name=source["name"], set_sha256=_digest(source["sha256"]),
                checkpoint_sha256=_digest(choice["parent_sha256"]), version=choice["parent_version"])


def _lineage(library: Library, ref: dict, models: dict, vocab: str) -> list[dict]:
    chain = []
    seen = set()
    while True:
        if ref["name"] in seen:
            raise ValueError("circular trial history")
        seen.add(ref["name"])
        link = _parent(library, ref)
        if link is None:
            return chain
        chain.append(link)
        if link["mode"] == "fresh":
            return chain
        ref = models.get(link["name"])
        if ref is None:
            link["missing"] = True
            return chain
        if (ref["sha256"] != link["set_sha256"] or _file(ref, MODEL_FILES[0]) != link["checkpoint_sha256"]
                or _file(ref, MODEL_FILES[1]) != vocab
                or ref["set"]["metadata"]["policy_version"] != link["version"]):
            raise ValueError("named parent differs from recorded start")


def matches(library: Library, episode: Episode, *, lineage: bool) -> dict:
    """A match names inputs only. Verify bytes again on use, including the set pin."""
    models = {}
    hosts = []
    for name in library.names():
        ref = library.read(name)
        meta = ref["set"]["metadata"]
        if meta["kind"] == "rl6":
            models[name] = ref
        elif (meta["kind"] == "host" and _file(ref, meta["dll"]) == episode.host_sha256
              and _file(ref, "lib/sts2.dll") == episode.game_sha256):
            hosts.append(_pin(ref))
    players = []
    for ref in models.values():
        if (ref["set"]["metadata"]["policy_version"] != episode.policy_version
                or _file(ref, MODEL_FILES[0]) != episode.checkpoint_sha256
                or _file(ref, MODEL_FILES[1]) != episode.vocab_sha256):
            continue
        match = _pin(ref)
        if lineage:
            match["recorded_starts"] = _lineage(library, ref, models, episode.vocab_sha256)
        players.append(match)
    return {"models": players, "hosts": hosts}


def recording(library: Library, root: Path, report: str, seed: str, weights: str,
              pin: str | None) -> tuple[dict, Episode]:
    ref = library.read(report, expected_sha256=pin)
    if ref["set"]["metadata"]["kind"] != "evaluation":
        raise ValueError("expected a retained evaluation")
    library.restore(report, root, expected_sha256=ref["sha256"])
    path = root / "report.json"
    episode = read_episode(path, seed=seed, variant=weights)
    inputs = _load(path.read_bytes())["inputs"]
    selected = {}
    if "retained" in inputs:
        for role in ("host", "model"):
            source = inputs["retained"][role]
            name = source["name"]
            if not isinstance(name, str) or not name:
                raise ValueError("empty retained input name")
            selected[role] = {"name": name, "set_sha256": _digest(source["sha256"])}
    return dict(ref, recorded_selection=selected), episode


def _pin_matches(candidate: dict, requested: dict) -> bool:
    return all(candidate[key] == requested[key] for key in ("name", "set_sha256"))


def trace(library: Library, report: str, seed: str, weights: str, pin: str | None = None) -> dict:
    with TemporaryDirectory() as temp:
        ref, episode = recording(library, Path(temp) / "report", report, seed, weights, pin)
    found = matches(library, episode, lineage=True)
    for role, requested in ref["recorded_selection"].items():
        requested["available"] = any(_pin_matches(candidate, requested) for candidate in found[role + "s"])
    return dict(ok=True, schema="spire/recorded-inputs-1", report=_pin(ref), seed=seed,
                weights=weights, step_budget=episode.step_budget, version=episode.policy_version,
                checkpoint_sha256=episode.checkpoint_sha256, vocab_sha256=episode.vocab_sha256,
                host_sha256=episode.host_sha256, game_sha256=episode.game_sha256,
                recorded_selection=ref["recorded_selection"], manifest_matches=found)
