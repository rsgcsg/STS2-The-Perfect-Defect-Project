"""Look for development questions in verified local learner ancestry.

Consume only successful updates. Training observations, pretraining, seed
aliases, tuning and evaluation use elsewhere are not certified by this check.
"""
from pathlib import Path

from .evidence import _digest, _load, _number


def _history(roots):
    candidates = {}
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
        folders = [root] if (root / "result.json").exists() else sorted(root.glob("step-*"))
        if not folders:
            raise ValueError(f"expected a training run or a step: {root}")
        for folder in folders:
            result = folder / "result.json"
            if result.exists():
                # A manifest is a lookup hint. Inspect the matching bytes below.
                key = _digest(_load(result.read_bytes()), "checkpoint_sha256")
                candidates.setdefault(key, folder)
    return candidates


def _step(folder, key):
    from spire.learning.status import _inspect

    row, resume = _inspect(folder, None)
    if (resume is None or row["issues"] or row["checkpoint_sha256"] != key
            or not row["games"] or not all(g.get("settled") for g in row["games"])):
        raise ValueError(f"unverified training evidence for {key}: {row['issues']}")
    return row


def training_overlap(plan, roots: list[Path]):
    """Report exact seed matches separately for the two players of a verified panel."""
    candidates = _history(roots)
    seen = {}
    sides = {}
    questions = set(plan["seeds"])
    for name, player in plan["players"].items():
        current = player["checkpoint_sha256"]
        version = player["version"]
        hits = []
        checked = []
        saves = starts = 0
        while current in candidates:
            if current not in seen:
                seen[current] = _step(candidates[current], current)
            row = seen[current]
            if row["step"] != version:
                raise ValueError("nonconsecutive learner ancestry")
            visit = dict(step=version, checkpoint_sha256=current, matched_seeds=[])
            checked.append(visit)
            for game in row["games"]:
                # Loaded games have no new seed. Their start is a previous
                # state in this host's pool. Count them separately.
                if game["seed"] is None:
                    saves += 1
                else:
                    starts += 1
                    if game["seed"] in questions:
                        hits.append(dict(seed=game["seed"], step=version))
                        visit["matched_seeds"].append(game["seed"])
            current = row["parent_sha256"]
            origin = row.get("origin", {})
            if version == 1 and origin.get("mode") == "raw":
                # A raw restart resets Adam and numbering, not exposure.
                # Only follow a checkpoint referenced by the checked plan.
                if origin.get("weights") != "raw" or _digest(origin, "checkpoint_sha256") != current:
                    raise ValueError("raw origin differs from the first update's parent")
                version = _number(origin, "version")
                visit["restarted_from"] = dict(step=version, checkpoint_sha256=current)
            else:
                version -= 1
        sides[name] = dict(checked=checked, missing_parent_sha256=current, matches=hits,
                           fresh_games=starts, loaded_games=saves)
    return dict(scope="exact_seed_in_checked_local_updates", proves_unseen=False, players=sides)
