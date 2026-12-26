"""Hold observed inputs fixed. A changed choice is not a simulated continuation."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .contracts import Episode, Policy
from .library import Library
from .origins import matches, recording
from .records import read_session
from .records.evidence import _expect, _load
from .p1 import Vocabulary
from .selection import LocalPlayer, Player, Selection, local_player, recorded_player, restore_player


def compare(episode: Episode, original: Policy, alternative: Policy | None = None) -> dict[str, Any]:
    """Policies see only the frame and the clock. Never send the answer or the future."""
    if not episode.turns:
        raise ValueError("empty recording")
    changes = []
    mismatches = []
    multiple = 0
    for i, turn in enumerate(episode.turns):
        observed = original.choose(turn.frame, step=i, budget=episode.step_budget)
        multiple += len(observed.scores) > 1
        if observed.index != turn.action:
            mismatches.append(dict(turn=i + 1, recorded=turn.action, computed=observed.index))
        if alternative is not None:
            other = alternative.choose(turn.frame, step=i, budget=episode.step_budget)
            if len(other.scores) != len(observed.scores):
                raise ValueError(f"policies disagree on candidate count at turn {i + 1}")
            if observed.index != other.index:
                changes.append(dict(turn=i + 1, source=observed.index, alternative=other.index))
    result = dict(turns=len(episode.turns), multi_choice_turns=multiple, source_mismatches=mismatches,
                  source_matches=len(episode.turns) - len(mismatches))
    if alternative is not None and not mismatches:
        result.update(changed_choices=len(changes), changes=changes)
    return result


def study(library: Library, report: str, seed: str, source: Player, *,
          alternative: Selection | None = None, report_pin: str | None = None,
          checkpoint_pin: str | None = None) -> dict[str, Any]:
    if checkpoint_pin is not None and not isinstance(alternative, (Path, LocalPlayer)):
        raise ValueError("--checkpoint-pin requires --trained")
    with TemporaryDirectory(prefix="spire-") as temp:
        root = Path(temp)
        ref, episode = recording(library, root / "report", report, seed, source.weights, report_pin)
        selected = ref.get("recorded_selection", {}).get("model")
        if not source.name and selected:
            source = Player(selected["name"], source.weights, selected["set_sha256"])
        if not source.name:
            candidates = matches(library, episode, lineage=False)["models"]
            if len(candidates) != 1:
                raise ValueError(f"{len(candidates)} matching models; check trace and specify --source")
            match = candidates[0]
            source = Player(match["name"], source.weights, match["set_sha256"])
        model, identity = restore_player(library, root / "original", source, expected=episode)
        if selected and (selected["name"] != identity["name"]
                         or selected["set_sha256"] != identity["set_sha256"]):
            raise ValueError("weight match but not the recorded set; use trace and --alternative")
        other = None
        result = dict(schema="spire/fixed-input-study-1", report=report, report_sha256=ref["sha256"],
                      seed=seed, source=identity, host_sha256=episode.host_sha256,
                      game_sha256=episode.game_sha256, vocab_sha256=episode.vocab_sha256,
                      step_budget=episode.step_budget, recorded_end=dict(won=episode.won,
                          floor=episode.floor, budget_loss=episode.budget_loss))
        if isinstance(alternative, (Path, LocalPlayer)):
            other, identity = local_player(alternative, root / "alternative", checkpoint_pin=checkpoint_pin)
            if identity["training"]["vocab_sha256"] != episode.vocab_sha256:
                raise ValueError("vocabulary differs from recorded decision inputs")
            result["alternative"] = identity
        elif alternative is not None:
            other, result["alternative"] = restore_player(
                library, root / "alternative", alternative, vocab_sha256=episode.vocab_sha256)
        result.update(compare(episode, model, other))
        result["ok"] = not result["source_mismatches"]
        return result


def _changed_input(left, right, vocab):
    """Find changed wire columns. Interpret scalar extensions only at aligned indices."""
    import numpy as np
    from .p1.schema import TABLES, TextTable
    from .p1.wire import unpack_wire_row

    a, b = (unpack_wire_row(frame, vocabulary=vocab) for frame in (left, right))
    columns = []
    for name, cls in TABLES:
        x, y = getattr(a, name), getattr(b, name)
        if cls == TextTable:
            if x.blob != y.blob or not np.array_equal(x.offsets, y.offsets):
                columns.append(name)
            continue
        for col in cls.COLUMNS:
            if not np.array_equal(getattr(x, col.name), getattr(y, col.name)):
                columns.append(f"{name}.{col.name}")
    fields = []
    if columns == ["extensions.value"]:
        x, y = a.extensions, b.extensions
        for i in np.flatnonzero(x.value != y.value):
            key = int(x.field_id[i])
            fields.append(dict(field=vocab.identifier("field", key) if key else None,
                               owner=int(x.owner_entity_idx[i]), left=int(x.value[i]), right=int(y.value[i])))
    return dict(columns=columns, extension_values=fields)


def _repeat(episode, other, vocab):
    # Catalog indices lose their common meaning after a change of inputs.
    inputs, actions = [], []
    for i, (x, y) in enumerate(zip(episode.turns, other.turns), 1):
        if x.frame != y.frame:
            inputs.append(i)
        if x.action != y.action:
            actions.append(i)
    same_end = (episode.won, episode.floor, episode.budget_loss) == (other.won, other.floor, other.budget_loss)
    same_length = len(episode.turns) == len(other.turns)
    result = dict(ok=not inputs and not actions and same_length and same_end,
                  compared_turns=min(len(episode.turns), len(other.turns)),
                  differing_inputs=inputs, differing_indices=actions, same_end=same_end)
    if inputs:
        i = inputs[0] - 1
        result["first_input_difference"] = _changed_input(episode.turns[i].frame, other.turns[i].frame, vocab)
    return result


def review(library: Library, folder: Path, trained: Path | LocalPlayer | None = None, repeat: Path | None = None) -> dict:
    """Only the caller can supply a training path. The journal never selects a local file."""

    with (folder / "events.jsonl").open("rb") as stream:
        source = _load(stream.readline())["player"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "player"
        policy, identity = recorded_player(library, root, source, trained)
        raw = (root / "vocab.json").read_bytes()
        start, episode = read_session(folder, Vocabulary.loads(raw))
        if identity != start["player"] or hashlib.sha256(raw).hexdigest() != episode.vocab_sha256:
            raise ValueError("player differs from recording")
        host = library.read(start["host"], expected_sha256=start["host_pin"])["set"]
        meta = host["metadata"]
        _expect(meta, kind="host", headless_dll_sha256=episode.host_sha256,
                sts2_dll_sha256=episode.game_sha256, sts2_mvid=start["runtime"]["sts2_mvid"])
        result = compare(episode, policy)
        report = dict(ok=not result["source_mismatches"], seed=start["seed"], player=identity,
                    host=start["host"], won=episode.won, floor=episode.floor,
                    budget_loss=episode.budget_loss, **result)
        if repeat is not None:
            if folder.samefile(repeat):
                raise ValueError("expected a separate run")
            vocab = Vocabulary.loads(raw)
            again, other = read_session(repeat, vocab)
            for key in ("seed", "budget", "limit", "host", "host_pin", "player", "runtime", "progress_sha256"):
                _expect(again, **{key: start[key]})
            match = _repeat(episode, other, vocab)
            match.update(compare(other, policy))
            match["ok"] = match["ok"] and not match["source_mismatches"]
            report.update(repeat=match, ok=report["ok"] and match["ok"])
        return report
