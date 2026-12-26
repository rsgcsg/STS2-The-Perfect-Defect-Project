"""Resolve only the inputs needed by the RL6 actor, without training state."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import Episode, Policy
from .library import Library
from .players import load_policy
from .records.evidence import _digest

MODEL_FILES = ("checkpoint.safetensors", "vocab.json")


@dataclass(frozen=True)
class Player:
    name: str
    weights: str
    pin: str | None = None


@dataclass(frozen=True)
class LocalPlayer:
    """Choose weights inside a local training checkpoint."""
    directory: Path
    weights: str = "raw"

    def __post_init__(self):
        if self.weights not in ("raw", "ema"):
            raise ValueError("expected raw or ema weights")


# New runs using a bare training directory retain the original raw default.
Selection = Player | LocalPlayer | Path


def restore_player(library: Library, root: Path, player: Player, *,
                   expected: Episode | None = None, vocab_sha256: str | None = None) -> tuple[Policy, dict[str, Any]]:
    ref = library.read(player.name, expected_sha256=player.pin)
    meta = ref["set"]["metadata"]
    if meta["kind"] != "rl6" or player.weights not in ("raw", "ema"):
        raise ValueError("expected an RL6 model and raw or ema weights")
    files = ref["set"]["files"]
    checkpoint = files[MODEL_FILES[0]]["payload"]["sha256"]
    if expected is not None:
        vocab_sha256 = expected.vocab_sha256
    if vocab_sha256 is not None and files[MODEL_FILES[1]]["payload"]["sha256"] != vocab_sha256:
        raise ValueError("vocabulary differs from recorded decision inputs")
    if expected is not None and checkpoint != expected.checkpoint_sha256:
        raise ValueError("source player differs from the checkpoint actually loaded")
    library.restore(player.name, root, expected_sha256=ref["sha256"], files=MODEL_FILES)
    policy = load_policy(root / MODEL_FILES[0], root / MODEL_FILES[1], ema=player.weights == "ema")
    if policy.version != meta["policy_version"] or (expected is not None and policy.version != expected.policy_version):
        raise ValueError("loaded policy version disagrees with receipt")
    return policy, dict(name=player.name, weights=player.weights, version=policy.version,
                        checkpoint_sha256=checkpoint, set_sha256=ref["sha256"])


def local_player(directory: Path | LocalPlayer, root: Path, *,
                 checkpoint_pin: str | None = None) -> tuple[Policy, dict]:
    """Select a local training result using the exact files to be played."""
    import hashlib
    import json
    import shutil

    selected = directory if isinstance(directory, LocalPlayer) else LocalPlayer(directory)
    directory = selected.directory
    receipt = json.loads((directory / "result.json").read_bytes())
    root.mkdir()
    for key, expected in zip(MODEL_FILES, (receipt["checkpoint_sha256"], receipt["plan"]["vocab_sha256"])):
        shutil.copyfile(directory / key, root / key)
        with (root / key).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"experiment differs from receipt: {key}")
    if checkpoint_pin is not None and checkpoint_pin != receipt["checkpoint_sha256"]:
        raise ValueError("selected experiment checkpoint differs")
    policy = load_policy(root / MODEL_FILES[0], root / MODEL_FILES[1], ema=selected.weights == "ema")
    if policy.experiment != receipt["plan"] or policy.version != receipt["policy_version"]:
        raise ValueError("experiment plan or version differs from loaded model")
    # A fresh run pins its parent inside the checkpoint. Older head trials
    # record the predecessor only in the external receipt.
    plan = policy.experiment
    if not isinstance(plan, dict):
        raise ValueError("expected a local training plan")
    parent = plan["parent_sha256"] if "parent_sha256" in plan else receipt["parent_sha256"]
    if receipt.get("parent_sha256", parent) != parent:
        raise ValueError("training parent differs from loaded model")
    return policy, dict(weights=selected.weights, checkpoint_sha256=receipt["checkpoint_sha256"],
                        version=policy.version, training=receipt["plan"],
                        parent_sha256=parent)


def recorded_player(library: Library, root: Path, source: dict,
                    trained: Path | LocalPlayer | None) -> tuple[Policy, dict]:
    """The caller supplies the path. The recording fixes the checkpoint and weights."""
    if "name" in source:
        if trained is not None:
            raise ValueError("expected the recorded retained player, omit --trained")
        player = Player(source["name"], source["weights"], _digest(source, "set_sha256"))
        return restore_player(library, root, player)
    if trained is None:
        raise ValueError("supply --trained with the recorded training output")
    if not isinstance(trained, LocalPlayer):
        trained = LocalPlayer(trained, source["weights"])
    if trained.weights != source["weights"]:
        raise ValueError("requested weights differ from recording")
    return local_player(trained, root, checkpoint_pin=_digest(source, "checkpoint_sha256"))
