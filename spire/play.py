"""One single-controller research run. A journal without a receipt is incomplete."""
import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .direct import launch
from .games.target import research_host as restore_host
from .library import Library
from .p1 import Vocabulary
from .selection import Player, Selection, local_player, restore_player


def _write(stream, **fields):
    stream.write(json.dumps(fields, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def _drive(game, policy, clock, stream):
    while game.frame is not None:
        choice = policy.choose(game.frame, step=game.step, budget=clock)
        _write(stream, event="attempt", snapshot=game.snapshot, step=game.step,
               public_input=base64.b64encode(game.frame).decode("ascii"), index=choice.index)
        try:
            ack = game.submit(choice.index)
        except Exception:
            _write(stream, event="unconfirmed", state=game.status, ack=game.ack)
            raise
        _write(stream, event="commit", ack=ack)
        game.advance()


def play(library: Library, destination: Path, *, player: Selection, host: str,
         seed: str, budget: int, limit: int = 4096, host_pin: str | None = None,
         checkpoint_pin: str | None = None) -> dict:
    if destination.resolve().is_relative_to(library.root):
        raise ValueError("run outside the retained library")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with TemporaryDirectory() as work:
        root = Path(work)
        if isinstance(player, Player):
            policy, identity = restore_player(library, root / "player", player)
        else:
            policy, identity = local_player(player, root / "player", checkpoint_pin=checkpoint_pin)
        vocab = root / "player/vocab.json"
        selected = restore_host(library, host, root / "host", expected_sha256=host_pin,
                                vocab_digest=Vocabulary.loads(vocab.read_bytes()).digest)
        destination.mkdir(mode=0o700, parents=True)
        path = destination / "events.jsonl"
        with launch(selected.dll, vocab, seed=seed, budget=budget,
                    limit=limit, log=destination / "worker.log") as game, path.open("x") as journal:
            runtime = game.start["runtime"]
            if runtime["sts2_mvid"] != selected.identity["sts2_mvid"]:
                raise ValueError("loaded assembly differs from retained host")
            _write(journal, event="start", schema="spire/direct-greedy-1", controller="policy",
                   player=identity, host=host, host_pin=selected.identity["sha256"],
                   runtime=runtime, seed=seed, budget=budget, limit=budget or limit,
                   snapshot=game.snapshot, progress_sha256=game.baseline["progress_sha256"])
            _drive(game, policy, budget, journal)
            end = game.result
            _write(journal, event="exit", result=end)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt = dict(ok=end["status"] in ("terminal", "budget_loss"), status=end["status"],
                       steps=end["steps"], events_sha256=digest, seed=seed, player=identity,
                       host=host, host_pin=selected.identity["sha256"])
        if receipt["ok"]:
            receipt.update(won=end["victory"], floor=end["floor"], reward=end["reward"],
                           outcome_class=end["outcome_class"])
        with (destination / "receipt.json").open("x") as stream:
            _write(stream, **receipt)
        return receipt


def probe_starts(library: Library, destination: Path, *, player: Player, host: str,
                 seed: str, budget: int, sampling, host_pin: str | None = None) -> dict:
    """Inspect actual native starts with deterministic choices, without training on them."""
    from dataclasses import asdict
    from .direct import sample

    if destination.resolve().is_relative_to(library.root):
        raise ValueError("run outside the retained library")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    runs = []
    with TemporaryDirectory() as work:
        root = Path(work)
        policy, identity = restore_player(library, root / "player", player)
        vocab = root / "player/vocab.json"
        selected = restore_host(library, host, root / "host", expected_sha256=host_pin,
                                vocab_digest=Vocabulary.loads(vocab.read_bytes()).digest)
        destination.mkdir(mode=0o700, parents=True)
        with sample(selected.dll, vocab, seed=seed, budget=budget, log=destination / "worker.log",
                    sampling=sampling) as games, (destination / "events.jsonl").open("x") as journal:
            for game in games:
                if game.start["runtime"]["sts2_mvid"] != selected.identity["sts2_mvid"]:
                    raise ValueError("loaded assembly differs from retained host")
                episode = game.episode
                start = {key: episode[key] for key in ("episode", "seed", "save_id", "save_act",
                                                       "loaded_floor", "save_from_greedy")}
                start["origin"] = game.origin
                _write(journal, event="start", **start)
                _drive(game, policy, budget, journal)
                _write(journal, event="exit", result=game.result)
                runs.append(dict(**start, steps=game.step, status=game.status,
                                 save_load_failures=game.result.get("save_load_failures")))
        result = dict(ok=all(run["status"] in ("terminal", "budget_loss") for run in runs),
                      schema="spire/start-probe-1", policy="greedy", training_rows=0,
                      requested=asdict(sampling), first_seed=seed, budget=budget,
                      host=host, host_pin=selected.identity["sha256"], player=identity, runs=runs)
        with (destination / "receipt.json").open("x") as stream:
            _write(stream, **result)
        return result
