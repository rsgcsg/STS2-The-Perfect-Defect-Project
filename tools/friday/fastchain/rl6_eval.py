#!/usr/bin/env python3
"""Lightweight fixed-seed RL6 evaluation and rolling-window readout.

Two independent entry points, both Node.js-free:

``eval``
    Start one local ``rl6-dhr1 --eval-only`` inference service, assign an exact
    seed list to parallel native ``Sts2Headless`` workers (each worker runs its
    own list and exits), then summarize wins / floors / acts / Boss survival and
    mean reward.  ``--weights both`` evaluates raw and EMA checkpoints in turn.
    ``unknown`` games are excluded from the denominator, counted separately and
    never retried.

``rolling``
    Read ``$RUN/rl6-episodes.jsonl`` and report the last N-minute sliding-window
    win rate for the control and greedy arms, using natural new runs only
    (``save_start == False``).

The statistics are pure functions (:func:`summarize_episodes`,
:func:`paired_bootstrap`, :func:`summarize_rolling`) so unit tests exercise the
exact arithmetic without a GPU, game binary or cluster.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA = "stpd/rl6-fast-eval-1"
ROLLING_SCHEMA = "stpd/rl6-rolling-window-1"
SEED_MANIFEST_SCHEMA = "stpd/evaluation-suite-v1"
WIN_CLASS = 49
OUTCOME_CLASSES = 53

ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))
DEFAULT_VOCAB = ROOT / "components" / "direct-host" / "fixtures" / "p1v3_vocab_sts2_v01110.json"
DEFAULT_DLL = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"


# ---------------------------------------------------------------------------
# pure statistics


def _class_floor(outcome_class: int) -> int | None:
    from stpd.rl.rl6_heads import CLASS_FLOORS

    if not 0 <= outcome_class < OUTCOME_CLASSES:
        return None
    return int(CLASS_FLOORS[outcome_class])


def _class_bosses(outcome_class: int, ascension: int) -> int | None:
    from stpd.rl.rl6_heads import CLASS_BOSS_WITNESSES, WIN_WITNESS_CAP

    if outcome_class == WIN_CLASS:
        # A win witnesses the last required Boss, not the total count: the class
        # contract in rl6_heads caps it at total - 1 (A0=2, A10=3).
        return int(WIN_WITNESS_CAP.get(ascension, 2))
    if not 0 <= outcome_class < OUTCOME_CLASSES:
        return None
    return int(CLASS_BOSS_WITNESSES[outcome_class])


_NON_NATURAL_TERMINATIONS = frozenset(("max_steps", "truncated", "error", "unknown", "aborted"))


def _is_truncated_record(record: Mapping[str, Any]) -> bool:
    if record.get("max_steps") is True:
        return True
    reason = str(record.get("termination_reason") or "").strip().lower()
    return reason in ("max_steps", "truncated")


def _is_non_natural_record(record: Mapping[str, Any]) -> bool:
    if _is_truncated_record(record):
        return True
    reason = str(record.get("termination_reason") or "").strip().lower()
    return bool(reason) and reason in _NON_NATURAL_TERMINATIONS


def _completed(outcome_class: Any) -> bool:
    return type(outcome_class) is int and 0 <= outcome_class < OUTCOME_CLASSES


def summarize_episodes(episodes: Sequence[Mapping[str, Any]], *,
                       ascension: int = 0) -> dict[str, Any]:
    """Win rate, floor distribution, act/Boss survival and reward.

    A game without an ``outcome_class`` (or with one outside ``0..52``) is
    ``unknown``: it is counted, excluded from every denominator, and not
    retried here.
    """
    if type(ascension) is not int or not 0 <= ascension <= 10:
        raise ValueError("rl6_ascension_must_be_0_to_10")
    wins = 0
    losses = 0
    unknown = 0
    floors: list[int] = []
    rewards: list[float] = []
    act_counts: Counter[str] = Counter()
    boss_counts: Counter[int] = Counter()
    by_arm: dict[str, dict[str, Any]] = {}
    natural = save_started = problems = 0
    max_steps = 0
    max_steps_seeds: list[str] = []
    for episode in episodes:
        if not isinstance(episode, Mapping):
            unknown += 1
            continue
        outcome = episode.get("outcome_class")
        arm = str(episode.get("arm") or "control")
        bucket = by_arm.setdefault(arm, {"games": 0, "wins": 0, "completed": 0,
                                         "unknown": 0, "max_steps": 0,
                                         "reward_sum": 0.0})
        bucket["games"] += 1
        if _is_truncated_record(episode):
            max_steps += 1
            bucket["max_steps"] += 1
            seed = episode.get("seed")
            if seed is not None:
                max_steps_seeds.append(str(seed))
        if episode.get("save_start"):
            save_started += 1
        else:
            natural += 1
        if episode.get("problem"):
            problems += 1
        if _is_non_natural_record(episode) or not _completed(outcome):
            unknown += 1
            bucket["unknown"] += 1
            continue
        completed_class = int(outcome)
        floor = episode.get("floor")
        if type(floor) is not int or floor < 0:
            floor = _class_floor(completed_class)
        bosses = episode.get("bosses_cleared")
        if type(bosses) is not int or bosses < 0:
            bosses = _class_bosses(completed_class, ascension)
        reward = episode.get("reward")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) \
                or not math.isfinite(float(reward)):
            reward = 0.0
        reward = float(reward)
        reward_record = episode.get("won")
        if isinstance(reward_record, bool) and (completed_class == WIN_CLASS) != reward_record:
            # Contradictory outcome_class vs won flag: never count as a win.
            unknown += 1
            bucket["unknown"] += 1
            continue
        won = (bool(reward_record) if isinstance(reward_record, bool)
               else completed_class == WIN_CLASS)
        bucket["completed"] += 1
        bucket["reward_sum"] += reward
        if won:
            wins += 1
            bucket["wins"] += 1
            act_counts["win"] += 1
        else:
            losses += 1
            if floor is not None:
                if floor <= 17:
                    act_counts["act1"] += 1
                elif floor <= 33:
                    act_counts["act2"] += 1
                else:
                    act_counts["act3"] += 1
        if floor is not None:
            floors.append(floor)
        if bosses is not None:
            boss_counts[bosses] += 1
        rewards.append(reward)
    completed = wins + losses
    for bucket in by_arm.values():
        games_completed = int(bucket["completed"])
        bucket["win_rate"] = (bucket["wins"] / games_completed
                              if games_completed else None)
        bucket["mean_reward"] = (bucket["reward_sum"] / games_completed
                                 if games_completed else None)
        bucket.pop("reward_sum", None)
    return {
        "schema": "stpd/rl6-eval-summary-1",
        "ascension": ascension,
        "games": len(episodes),
        "completed": completed,
        "wins": wins,
        "losses": losses,
        "unknown": unknown,
        "win_rate": (wins / completed if completed else None),
        "mean_floor": (sum(floors) / len(floors) if floors else None),
        "median_floor": (float(statistics.median(floors)) if floors else None),
        "mean_reward": (sum(rewards) / len(rewards) if rewards else None),
        "acts": dict(act_counts),
        "bosses_cleared": {str(key): value
                           for key, value in sorted(boss_counts.items())},
        "natural_starts": natural,
        "save_starts": save_started,
        "problem_rows": problems,
        "max_steps": max_steps,
        "max_steps_seeds": sorted(max_steps_seeds),
        "arms": by_arm,
    }


_RESULT_WIN = frozenset(("win", "won", "victory", "true"))
_RESULT_LOSS = frozenset(("loss", "lost", "defeat", "false"))


def _record_won(record: Mapping[str, Any]) -> int | None:
    """One episode record's win bit from every admitted result vocabulary."""
    # P0-04: Never classify truncated / max_steps / unknown episodes as natural losses.
    if _is_non_natural_record(record):
        return None
    won = record.get("won")
    if isinstance(won, bool):
        return int(won)
    outcome = record.get("outcome_class")
    if _completed(outcome):
        return int(int(outcome) == WIN_CLASS)
    for key in ("winner", "victory"):
        value = record.get(key)
        if isinstance(value, bool):
            return int(value)
    result = record.get("result")
    if isinstance(result, str):
        normalised = result.strip().lower()
        if normalised in _RESULT_WIN:
            return 1
        if normalised in _RESULT_LOSS:
            return 0
    return None


def _win_map(records: Mapping[Any, Any] | Iterable[Mapping[str, Any]]
             ) -> dict[Any, int]:
    """Normalise ``seed -> won`` mappings or episode records to ``seed -> 0/1``."""
    out: dict[Any, int] = {}
    if isinstance(records, Mapping):
        for key, value in records.items():
            if isinstance(value, Mapping):
                bit = _record_won(value)
                if bit is not None:
                    out[key] = bit
            elif isinstance(value, bool):
                out[key] = int(value)
            elif type(value) is int and value in (0, 1):
                out[key] = value
            elif isinstance(value, str):
                bit = _record_won({"result": value})
                if bit is not None:
                    out[key] = bit
        return out
    for record in records:
        if not isinstance(record, Mapping):
            continue
        seed = record.get("seed")
        if seed is None:
            continue
        bit = _record_won(record)
        if bit is not None:
            out[seed] = bit
    return out


def paired_bootstrap(treatment: Mapping[Any, Any] | Iterable[Mapping[str, Any]],
                     control: Mapping[Any, Any] | Iterable[Mapping[str, Any]], *,
                     resamples: int = 10_000, seed: int = 20_261_206,
                     confidence: float = 0.95) -> dict[str, Any]:
    """Paired per-seed win-rate difference with a percentile bootstrap CI.

    Only seeds present in both arms are paired; the point estimate is the exact
    paired difference in percentage points (treatment - control).
    """
    if type(resamples) is not int or resamples < 100:
        raise ValueError("rl6_bootstrap_resamples_must_be_at_least_100")
    if type(seed) is not int:
        raise ValueError("rl6_bootstrap_seed_must_be_an_integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("rl6_bootstrap_confidence_must_be_in_0_1")
    treated = _win_map(treatment)
    base = _win_map(control)
    seeds = sorted(set(treated) & set(base), key=str)
    if not seeds:
        raise ValueError("rl6_bootstrap_requires_paired_seeds")
    differences = [treated[key] - base[key] for key in seeds]
    pairs = len(differences)
    treatment_rate = sum(treated[key] for key in seeds) / pairs
    control_rate = sum(base[key] for key in seeds) / pairs
    observed = treatment_rate - control_rate
    generator = random.Random(seed)
    samples: list[float] = []
    for _ in range(resamples):
        total = 0
        for _ in range(pairs):
            total += differences[generator.randrange(pairs)]
        samples.append(total / pairs)
    samples.sort()
    tail = (1.0 - confidence) / 2.0
    low = samples[math.floor(tail * (resamples - 1))]
    high = samples[math.ceil((1.0 - tail) * (resamples - 1))]
    return {
        "pairs": pairs,
        "treatment_win_rate": treatment_rate,
        "control_win_rate": control_rate,
        "delta_pp": observed * 100.0,
        "ci95_low_pp": low * 100.0,
        "ci95_high_pp": high * 100.0,
        "confidence": confidence,
        "resamples": resamples,
        "bootstrap_seed": seed,
        "difference_counts": dict(Counter(differences)),
    }


def summarize_rolling(episodes: Sequence[Mapping[str, Any]], *,
                      window_minutes: float = 30.0,
                      now: float | None = None,
                      partial_lines_skipped: int = 0) -> dict[str, Any]:
    """Sliding-window arm readout over natural new runs only."""
    if isinstance(window_minutes, bool) or not isinstance(window_minutes, (int, float)) \
            or not math.isfinite(float(window_minutes)) or window_minutes <= 0:
        raise ValueError("rl6_rolling_window_must_be_positive")
    stamps = [float(record["t"]) for record in episodes
              if isinstance(record, Mapping)
              and isinstance(record.get("t"), (int, float))]
    end = float(now) if now is not None else (max(stamps) if stamps else time.time())
    began = end - float(window_minutes) * 60.0
    arms: dict[str, dict[str, Any]] = {
        "control": {"games": 0, "completed": 0, "max_steps": 0, "unknown": 0,
                    "wins": 0, "reward_sum": 0.0, "steps_sum": 0},
        "greedy": {"games": 0, "completed": 0, "max_steps": 0, "unknown": 0,
                   "wins": 0, "reward_sum": 0.0, "steps_sum": 0},
    }
    for record in episodes:
        if not isinstance(record, Mapping):
            continue
        stamp = record.get("t")
        if not isinstance(stamp, (int, float)) or not began <= float(stamp) <= end:
            continue
        if record.get("save_start"):
            continue  # natural new openings only
        arm = str(record.get("arm") or "control")
        bucket = arms.setdefault(arm, {"games": 0, "completed": 0, "max_steps": 0,
                                       "unknown": 0, "wins": 0, "reward_sum": 0.0,
                                       "steps_sum": 0})
        bucket["games"] += 1
        if _is_truncated_record(record):
            bucket["max_steps"] += 1
            bucket["unknown"] += 1
            continue
        if _is_non_natural_record(record) or not _completed(record.get("outcome_class")):
            bucket["unknown"] += 1
            continue
        bucket["completed"] += 1
        if (record.get("won") is True
                or int(record["outcome_class"]) == WIN_CLASS):
            bucket["wins"] += 1
        reward = record.get("reward")
        if isinstance(reward, (int, float)) and not isinstance(reward, bool):
            bucket["reward_sum"] += float(reward)
        steps = record.get("steps")
        if type(steps) is int and steps >= 0:
            bucket["steps_sum"] += steps
    for bucket in arms.values():
        completed = int(bucket["completed"])
        games = int(bucket["games"])
        bucket["win_rate"] = bucket["wins"] / completed if completed else None
        bucket["confirmed_win_rate_all_games"] = (
            bucket["wins"] / games if games else None
        )
        bucket["max_steps_rate"] = (
            bucket["max_steps"] / games if games else None
        )
        bucket["mean_reward"] = (bucket["reward_sum"] / completed
                                 if completed else None)
        bucket["mean_steps"] = (bucket["steps_sum"] / completed
                                if completed else None)
        bucket.pop("reward_sum", None)
        bucket.pop("steps_sum", None)
    return {
        "schema": ROLLING_SCHEMA,
        "window_minutes": float(window_minutes),
        "window_start": began,
        "window_end": end,
        "partial_lines_skipped": int(partial_lines_skipped),
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# files / workers


def read_episodes(path: str | os.PathLike[str],
                  stats: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """Read one episode JSONL, skipping a trailing half-written line.

    Two inference workers append concurrently while the rolling readout runs,
    so the final line can be a prefix of a record that is still being written.
    Only a JSON error on the *last* line is skipped (and counted in
    ``stats["partial_lines_skipped"]``); corruption anywhere else still raises.
    """
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        pending = handle.readline()
        line_number = 0
        while pending:
            line_number += 1
            line = pending
            pending = handle.readline()
            is_last = not pending
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except ValueError as error:
                if is_last:
                    if stats is not None:
                        stats["partial_lines_skipped"] = (
                            int(stats.get("partial_lines_skipped", 0)) + 1)
                    break
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {error}") from None
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: episode must be an object")
            records.append(value)
    return records


def read_episodes_many(paths: Sequence[str | os.PathLike[str]],
                       stats: dict[str, int] | None = None
                       ) -> list[dict[str, Any]]:
    """Concatenate episode JSONLs; one file and N files share this reader."""
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(read_episodes(path, stats))
    return records


def rolling_episode_paths(run: str | os.PathLike[str]) -> list[Path]:
    """Every ``rl6-episodes*.jsonl`` under a run directory, sorted.

    One inference worker writes ``rl6-episodes.jsonl``; W workers write
    ``rl6-episodes-w0.jsonl``... so the rolling readout must merge them without
    changing the one-file call path.
    """
    return sorted(Path(run).glob("rl6-episodes*.jsonl"))


def _looks_like_json_seed_file(path: Path) -> bool:
    """A ``.json`` suffix or a first non-space byte ``{`` selects the manifest."""
    if path.suffix.lower() == ".json":
        return True
    try:
        with path.open("rb") as handle:
            head = handle.read(4096)
    except OSError:
        return False
    return head.lstrip().startswith(b"{")


def load_seed_manifest(path: str | os.PathLike[str], *, ascension: int = 0,
                       character: str = "Defect"
                       ) -> tuple[list[str], dict[str, Any]]:
    """Read one frozen ``stpd/evaluation-suite-v1`` seed manifest.

    The manifest is the RL5 permanent holdout list.  Its ``ascension`` and
    ``character`` are a contract: asking for a different arm must refuse rather
    than silently evaluate the wrong suite.  The raw-file SHA-256 is returned so
    the evaluation report can name the exact list it consumed.
    """
    raw = Path(path).read_bytes()
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("rl6_seed_manifest_invalid_json") from None
    if not isinstance(document, dict):
        raise TypeError("rl6_seed_manifest_must_be_an_object")
    schema = document.get("schema")
    if schema != SEED_MANIFEST_SCHEMA:
        raise ValueError(f"rl6_seed_manifest_unsupported_schema:{schema}")
    values = document.get("seeds")
    if not isinstance(values, list) or not values:
        raise ValueError("rl6_seed_manifest_is_empty")
    seeds: list[str] = []
    for index, value in enumerate(values):
        if isinstance(value, str) and value.strip():
            seeds.append(value.strip())
        elif type(value) is int:
            seeds.append(str(value))
        else:
            raise ValueError(f"rl6_seed_manifest_seed_{index}_invalid")
    if len(set(seeds)) != len(seeds):
        raise ValueError("rl6_seed_manifest_has_duplicates")
    manifest_ascension = document.get("ascension")
    if manifest_ascension is not None:
        if type(manifest_ascension) is not int:
            raise ValueError("rl6_seed_manifest_ascension_invalid")
        if manifest_ascension != ascension:
            raise ValueError(
                "rl6_seed_manifest_ascension_mismatch:"
                f"{manifest_ascension}!={ascension}")
    manifest_character = document.get("character")
    if manifest_character is not None:
        if not isinstance(manifest_character, str):
            raise ValueError("rl6_seed_manifest_character_invalid")
        if manifest_character != character:
            raise ValueError(
                "rl6_seed_manifest_character_mismatch:"
                f"{manifest_character}!={character}")
    episode_count = document.get("episode_count")
    if episode_count is not None:
        if type(episode_count) is not int or episode_count < 1:
            raise ValueError("rl6_seed_manifest_episode_count_invalid")
        if episode_count != len(seeds):
            raise ValueError(
                "rl6_seed_manifest_episode_count_mismatch:"
                f"{episode_count}!={len(seeds)}")
    metadata = {
        "schema": schema,
        "suite_id": (document.get("suite_id")
                     if isinstance(document.get("suite_id"), str) else None),
        "version": (document.get("version")
                    if isinstance(document.get("version"), str) else None),
        "game_version": (document.get("game_version")
                         if isinstance(document.get("game_version"), str) else None),
        "ascension": manifest_ascension,
        "character": manifest_character,
        "episode_count": episode_count,
        "seeds": seeds,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return seeds, {key: value for key, value in metadata.items()
                   if value is not None}


def _seed_spec(*, seeds_file: str | None, seed_prefix: str | None,
               num_seeds: int, ascension: int = 0,
               character: str = "Defect"
               ) -> tuple[list[str], dict[str, Any] | None]:
    if seeds_file:
        if seed_prefix:
            raise ValueError("rl6_eval_takes_seeds_file_or_seed_prefix_not_both")
        path = Path(seeds_file)
        if _looks_like_json_seed_file(path):
            seeds, manifest = load_seed_manifest(
                path, ascension=ascension, character=character)
            return seeds, manifest
        seeds: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            seeds.append(text)
        if not seeds:
            raise ValueError("rl6_seed_file_is_empty")
        if len(set(seeds)) != len(seeds):
            raise ValueError("rl6_seed_file_has_duplicates")
        return seeds, None
    if type(num_seeds) is not int or num_seeds < 1:
        raise ValueError("rl6_num_seeds_must_be_positive")
    prefix = seed_prefix or "RL6EVAL"
    return [f"{prefix}{index:06d}" for index in range(1, num_seeds + 1)], None


def parse_seed_spec(*, seeds_file: str | None, seed_prefix: str | None,
                    num_seeds: int, ascension: int = 0,
                    character: str = "Defect") -> list[str]:
    """Exact ordered seed strings from a text list, a JSON manifest or a prefix.

    A JSON ``--seeds-file`` is an RL5 ``stpd/evaluation-suite-v1`` manifest; a
    plain text file keeps the historical one-seed-per-line contract byte for
    byte.
    """
    return _seed_spec(seeds_file=seeds_file, seed_prefix=seed_prefix,
                      num_seeds=num_seeds, ascension=ascension,
                      character=character)[0]


def _split(items: Sequence[str], workers: int) -> list[list[str]]:
    if type(workers) is not int or workers < 1:
        raise ValueError("rl6_eval_workers_must_be_positive")
    count = min(workers, len(items))
    return [list(items[index::count]) for index in range(count)]


def _wait_ready(path: Path, process: subprocess.Popen[Any], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        if process.poll() is not None:
            raise RuntimeError(f"inference service exited {process.returncode}")
        time.sleep(0.1)
    raise RuntimeError(f"inference service not ready after {timeout}s")


def _worker_env(socket_path: Path, vocab: Path, seeds: Sequence[str], *,
                ascension: int, character: str,
                timeout_ms: int, max_steps_per_episode: int = 4096,
                direct_baseline: str | None = None
                ) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "STS2_HEADLESS_DIRECT": "1",
        "STS2_HEADLESS_SHADOW": "0",
        "STS2_HEADLESS_DIRECT_SOCKET": str(socket_path),
        "STS2_HEADLESS_DIRECT_VOCAB": str(vocab),
        "STS2_HEADLESS_DIRECT_CHARACTER": character,
        "STS2_HEADLESS_DIRECT_ASCENSION": str(ascension),
        "STS2_HEADLESS_DIRECT_SEED_LIST": ",".join(seeds),
        "STS2_HEADLESS_DIRECT_MAX_EPISODES": "0",
        "STS2_HEADLESS_DIRECT_MAX_STEPS_PER_EPISODE": str(
            max_steps_per_episode),
        "STS2_HEADLESS_DIRECT_TIMEOUT_MS": str(timeout_ms),
        "STS2_HEADLESS_DIRECT_SAVE_STARTS_SHARE": "0.0",
        "STS2_HEADLESS_DIRECT_NO_CONTROL": "1",
        "STS2_HEADLESS_FAST_CHAIN": "1",
        "STS2_HEADLESS_QUIET": "1",
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    })
    baseline = (
        direct_baseline
        if direct_baseline is not None
        else os.environ.get("STS2_HEADLESS_DIRECT_BASELINE")
    )
    if direct_baseline == "":
        env.pop("STS2_HEADLESS_DIRECT_BASELINE", None)
    elif baseline:
        env["STS2_HEADLESS_DIRECT_BASELINE"] = str(baseline)
    return env


def _parse_worker_output(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Map ``direct_episode`` seed ids to terminal ``direct_exit`` facts."""
    seed_by_episode: dict[int, str] = {}
    seen_episodes: set[int] = set()
    seen_seeds: set[str] = set()
    episodes: list[dict[str, Any]] = []
    errors: list[str] = []
    for line in text.splitlines():
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        kind = payload.get("type")
        if kind == "direct_episode":
            episode_id = payload.get("episode_id")
            seed = payload.get("seed")
            if isinstance(episode_id, int) and isinstance(seed, str):
                seed_by_episode[episode_id] = seed
        elif kind == "direct_exit":
            status = payload.get("status")
            episode_id = payload.get("episode_id")
            if status == "max_steps":
                seed = payload.get("seed")
                if not isinstance(seed, str):
                    seed = seed_by_episode.get(episode_id) if isinstance(
                        episode_id, int) else None
                if isinstance(episode_id, int) and episode_id in seen_episodes:
                    errors.append(f"duplicate_episode_receipt:{episode_id}")
                    continue
                if isinstance(seed, str) and seed in seen_seeds:
                    errors.append(f"duplicate_seed_receipt:{seed}")
                    continue
                if isinstance(episode_id, int):
                    seen_episodes.add(episode_id)
                if isinstance(seed, str):
                    seen_seeds.add(seed)
                episodes.append({
                    "seed": seed,
                    "arm": "greedy",
                    "save_start": False,
                    "problem": False,
                    "max_steps": True,
                    "steps": payload.get("steps"),
                })
                continue
            if status != "terminal":
                errors.append(str(status or "direct_exit"))
                continue
            seed = seed_by_episode.get(episode_id) if isinstance(
                episode_id, int) else None
            if isinstance(episode_id, int) and episode_id in seen_episodes:
                errors.append(f"duplicate_episode_receipt:{episode_id}")
                continue
            if isinstance(seed, str) and seed in seen_seeds:
                errors.append(f"duplicate_seed_receipt:{seed}")
                continue
            if isinstance(episode_id, int):
                seen_episodes.add(episode_id)
            if isinstance(seed, str):
                seen_seeds.add(seed)
            outcome_class = payload.get("outcome_class")
            victory = payload.get("victory")
            if (_completed(outcome_class) and isinstance(victory, bool)
                    and (int(outcome_class) == WIN_CLASS) != victory):
                errors.append(
                    f"contradictory_terminal_outcome:seed={seed}:"
                    f"outcome_class={outcome_class}:victory={victory}")
                episodes.append({
                    "seed": seed,
                    "outcome_class": None,
                    "won": None,
                    "arm": "greedy",
                    "save_start": False,
                    "problem": False,
                })
                continue
            won = (int(outcome_class) == WIN_CLASS
                   if _completed(outcome_class)
                   else (victory if isinstance(victory, bool) else False))
            episodes.append({
                "seed": seed,
                "outcome_class": outcome_class,
                "won": won,
                "reward": payload.get("reward"),
                "hp": payload.get("hp_target"),
                "floor": payload.get("floor"),
                "bosses_cleared": payload.get("bosses_cleared"),
                "ascension": payload.get("ascension"),
                "arm": "greedy",
                "save_start": False,
                "problem": False,
            })
        elif kind == "error":
            errors.append(str(payload.get("message") or "worker_error"))
    return episodes, errors


def _records_from_mapping(container: Mapping[Any, Any]) -> list[dict[str, Any]]:
    """``seed -> record/bool/0-1/result-string`` as episode records."""
    out: list[dict[str, Any]] = []
    for seed, item in container.items():
        if isinstance(item, Mapping):
            record = dict(item)
            record.setdefault("seed", seed)
        elif isinstance(item, bool):
            record = {"seed": seed, "won": item}
        elif type(item) is int and item in (0, 1):
            record = {"seed": seed, "won": bool(item)}
        elif isinstance(item, str):
            record = {"seed": seed, "result": item}
        else:
            continue
        out.append(record)
    return out


def _baseline_records(value: Any) -> list[dict[str, Any]] | None:
    """Episode records from the shapes an RL5/RL6 result file may use.

    Admitted containers: a list of records; a ``seed -> record`` mapping; the
    aligned ``{"seeds": [...], "results": [...]}`` form; and the nested
    ``table.games`` mapping of an RL5-E2 permanent evaluation result.  Scalar
    result values (``true``/``false``, ``0``/``1``, ``"win"``/``"loss"``) are
    wrapped as one-field records so :func:`_win_map` stays the single decoder.
    """
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    if not isinstance(value, Mapping):
        return None
    seeds = value.get("seeds")
    aligned = value.get("results")
    if isinstance(seeds, list) and seeds \
            and all(isinstance(seed, (str, int)) for seed in seeds) \
            and isinstance(aligned, list) and len(aligned) == len(seeds):
        out: list[dict[str, Any]] = []
        for seed, result in zip(seeds, aligned):
            if isinstance(result, Mapping):
                record = dict(result)
                record.setdefault("seed", seed)
            elif isinstance(result, bool):
                record = {"seed": seed, "won": result}
            elif type(result) is int and result in (0, 1):
                record = {"seed": seed, "won": bool(result)}
            elif isinstance(result, str):
                record = {"seed": seed, "result": result}
            else:
                continue
            out.append(record)
        return out
    if isinstance(seeds, Mapping):
        return _records_from_mapping(seeds)
    for key in ("episodes", "games", "results"):
        if key not in value:
            continue
        container = value[key]
        if isinstance(container, Mapping):
            return _records_from_mapping(container)
        if isinstance(container, list):
            return [dict(item) for item in container if isinstance(item, Mapping)]
    if isinstance(seeds, list) and all(isinstance(item, Mapping) for item in seeds):
        return [dict(item) for item in seeds]
    return None


def _parse_baseline(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    records = _baseline_records(value)
    if records is None and isinstance(value, Mapping):
        table = value.get("table")
        if isinstance(table, Mapping):
            records = _baseline_records(table)
    if records is None and isinstance(value, Mapping) and "outcome_class" in value:
        records = [dict(value)]
    if records is None:
        raise ValueError("rl6_baseline_json_has_no_episodes")
    return records


def _markdown(report: Mapping[str, Any]) -> str:
    lines = ["# RL6 fixed-seed evaluation", ""]
    lines.append(f"- checkpoint: `{report.get('checkpoint')}`")
    lines.append(f"- weights: `{report.get('weights')}`  ascension: "
                 f"A{report.get('ascension')}  baseline: `{report.get('direct_baseline', '')}`")
    if report.get("manifest_sha256"):
        lines.append(f"- seed manifest: `{report.get('suite_id')}` "
                     f"sha256 `{report['manifest_sha256']}`")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    summary = report["summary"]
    lines.append(f"| win rate | {_pct(summary.get('win_rate'))} "
                 f"({summary['wins']}/{summary['completed']}) |")
    lines.append(f"| unknown (excluded) | {summary['unknown']} |")
    lines.append(f"| max steps (unknown) | {summary['max_steps']} |")
    lines.append(f"| mean / median floor | {_num(summary.get('mean_floor'))} / "
                 f"{_num(summary.get('median_floor'))} |")
    lines.append(f"| mean reward | {_num(summary.get('mean_reward'))} |")
    lines.append(f"| acts | `{json.dumps(summary.get('acts'), sort_keys=True)}` |")
    lines.append("| Boss survival | `"
                 + json.dumps(summary.get("bosses_cleared"), sort_keys=True) + "` |")
    paired = report.get("paired_vs_baseline")
    if paired and "error" not in paired:
        lines.append("")
        lines.append("Paired vs baseline: "
                     f"{paired['pairs']} seeds, "
                     f"{paired['delta_pp']:+.2f}pp "
                     f"[{paired['ci95_low_pp']:+.2f}, "
                     f"{paired['ci95_high_pp']:+.2f}]")
    variants = report.get("variants")
    if isinstance(variants, list) and len(variants) > 1:
        lines += ["", "## Variants", "",
                  "| variant | win rate | unknown | max steps | mean floor |",
                  "|---|---|---|---|---|"]
        for item in variants:
            summary = item["summary"]
            lines.append(
                f"| {item['variant']} | {_pct(summary.get('win_rate'))} "
                f"({summary['wins']}/{summary['completed']}) | "
                f"{summary['unknown']} | {summary['max_steps']} | "
                f"{_num(summary.get('mean_floor'))} |")
    return "\n".join(lines) + "\n"


def _pct(value: Any) -> str:
    return "未量" if value is None else f"{float(value) * 100.0:.2f}%"


def _num(value: Any) -> str:
    return "未量" if value is None else f"{float(value):.3f}"


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run one or both weight variants and write ``report.json``/``report.md``."""
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seeds, seed_manifest = _seed_spec(
        seeds_file=args.seeds_file, seed_prefix=args.seed_prefix,
        num_seeds=args.num_seeds, ascension=args.ascension,
        character=args.character)
    if type(args.max_steps_per_episode) is not int \
            or args.max_steps_per_episode < 0:
        raise SystemExit("--max-steps-per-episode must be 0 or a positive integer")
    dll = Path(args.headless_dll)
    if not dll.is_file():
        raise SystemExit(f"headless DLL not found: {dll}")
    raw_baseline = getattr(args, "direct_baseline", None)
    if raw_baseline is None:
        direct_baseline = os.environ.get("STS2_HEADLESS_DIRECT_BASELINE") or "normal-sp-all-unlocked-v1"
    else:
        direct_baseline = str(raw_baseline).strip()
    if not direct_baseline and not bool(getattr(args, "allow_unpinned_baseline", False)):
        raise SystemExit(
            "--direct-baseline must be pinned (default: normal-sp-all-unlocked-v1); "
            "pass --allow-unpinned-baseline only for explicit legacy tests")
    resolved_args = argparse.Namespace(**{**vars(args), "direct_baseline": direct_baseline})
    variants = ["raw", "ema"] if args.weights == "both" else [args.weights]
    reports: list[dict[str, Any]] = []
    for variant in variants:
        reports.append(_evaluate_variant(resolved_args, seeds, dll, variant, output))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "checkpoint": str(args.checkpoint),
        "ascension": args.ascension,
        "character": args.character,
        "direct_baseline": direct_baseline,
        "seeds": len(seeds),
        "weights": args.weights,
        "variants": reports,
    }
    if seed_manifest is not None:
        report["seed_manifest"] = seed_manifest
        report["manifest_sha256"] = seed_manifest["manifest_sha256"]
        report["suite_id"] = seed_manifest.get("suite_id")
        report["seed_schema"] = seed_manifest["schema"]
    # A single variant is also the top-level summary for convenience.
    report.update({key: reports[0][key] for key in
                   ("summary", "episodes", "paired_vs_baseline")})
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True),
                                        encoding="utf-8")
    (output / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _service_command(args: argparse.Namespace, socket_path: Path,
                     ready_file: Path, episode_log: Path, variant: str) -> list[str]:
    """The exact ``rl6-dhr1 --eval-only`` command for one checkpoint arm."""
    command = [
        sys.executable, "-m", "stpd.p1.inference_service", "rl6-dhr1",
        "--socket", str(socket_path), "--ready-file", str(ready_file),
        "--eval-only", "--episode-log", str(episode_log),
        "--checkpoint", str(args.checkpoint),
        "--model", args.model, "--device", args.device,
        "--vocabulary", str(args.vocab),
        # One native worker per seed chunk; the DHR1 server refuses connections
        # beyond this bound.  The old hardcoded default rejected --workers>256.
        "--max-connections", str(max(256, int(args.workers) + 32)),
    ]
    if variant == "ema":
        command.append("--use-ema")
    return command


def _read_tail(path: Path, limit: int = 4000) -> str:
    """Bounded tail of one service log; a diagnostic never re-reads to RAM."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit * 4))
            return handle.read().decode("utf-8", "replace")[-limit:]
    except OSError:
        return ""


def _evaluate_variant(args: argparse.Namespace, seeds: Sequence[str], dll: Path,
                      variant: str, output: Path) -> dict[str, Any]:
    socket_path = output / f"dhr1-{variant}.sock"
    ready_file = output / f"ready-{variant}.json"
    episode_log = output / f"episodes-{variant}.jsonl"
    service_log = output / f"service-{variant}.log"
    for path in (socket_path, ready_file):
        path.unlink(missing_ok=True)
    episode_log.unlink(missing_ok=True)
    service_log.unlink(missing_ok=True)
    command = _service_command(args, socket_path, ready_file, episode_log, variant)
    episodes: list[dict[str, Any]] = []
    worker_errors: list[str] = []
    # A file handle, never an unread PIPE: service output above ~64 KiB would
    # fill the pipe buffer and block the service while this process waited for
    # workers, which looked exactly like a checkpoint/forward hang.
    with service_log.open("w", encoding="utf-8") as service_handle:
        service = subprocess.Popen(command, stdout=service_handle,
                                   stderr=subprocess.STDOUT)
        try:
            _wait_ready(ready_file, service, args.startup_timeout)
            chunks = _split(seeds, args.workers)
            workers: list[tuple[subprocess.Popen[Any], list[str]]] = []
            for chunk in chunks:
                env = _worker_env(
                    socket_path, Path(args.vocab), chunk,
                    ascension=args.ascension, character=args.character,
                    timeout_ms=args.direct_timeout_ms,
                    max_steps_per_episode=args.max_steps_per_episode,
                    direct_baseline=getattr(args, "direct_baseline", None))
                process = subprocess.Popen([args.dotnet, str(dll)], env=env,
                                           stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True)
                workers.append((process, list(chunk)))
            for process, chunk in workers:
                try:
                    text, _ = process.communicate(timeout=args.worker_timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    text, _ = process.communicate()
                    worker_errors.append(
                        f"worker timeout after {args.worker_timeout}s")
                found, errors = _parse_worker_output(text or "")
                if process.returncode not in (0, None):
                    worker_errors.append(f"worker rc {process.returncode}")
                worker_errors.extend(errors)
                # Enforce strict 1-to-1 seed reconciliation against the chunk:
                # reject unexpected or duplicate seeds; missing seeds -> unknown.
                expected_chunk = set(chunk)
                seen: set[str] = set()
                for episode in found:
                    seed = episode.get("seed")
                    if seed not in expected_chunk:
                        worker_errors.append(f"unexpected_seed_receipt:{seed}")
                        continue
                    if seed in seen:
                        worker_errors.append(f"duplicate_seed_receipt:{seed}")
                        continue
                    seen.add(seed)
                    episodes.append(episode)
                for seed in chunk:
                    if seed not in seen:
                        episodes.append({"seed": seed, "arm": "greedy",
                                         "save_start": False, "problem": False})
        finally:
            exited_before_stop = service.poll()
            if exited_before_stop is None:
                service.send_signal(signal.SIGTERM)
                try:
                    service.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    service.kill()
                    try:
                        service.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            if exited_before_stop not in (0, None):
                worker_errors.append(f"inference service rc {exited_before_stop}")
    service_output = _read_tail(service_log)
    summary = summarize_episodes(episodes, ascension=args.ascension)
    paired = None
    if args.baseline_json:
        baseline = _parse_baseline(args.baseline_json)
        treatment = {episode["seed"]: episode for episode in episodes
                     if episode.get("seed") is not None}
        control = {episode["seed"]: episode for episode in baseline
                   if episode.get("seed") is not None}
        try:
            paired = paired_bootstrap(treatment, control, resamples=args.resamples)
        except ValueError as error:
            paired = {"error": str(error)}
    return {
        "variant": variant,
        "checkpoint": str(args.checkpoint),
        "ascension": args.ascension,
        "summary": summary,
        "episodes": episodes,
        "paired_vs_baseline": paired,
        "worker_errors": worker_errors,
        "service_output_tail": service_output[-4000:],
        "episode_log": str(episode_log),
    }


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = sub.add_parser("eval", help="fixed-seed checkpoint evaluation")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--weights", choices=("raw", "ema", "both"),
                                 default="raw")
    evaluate_parser.add_argument("--seeds-file", default=None)
    evaluate_parser.add_argument("--seed-prefix", default=None)
    evaluate_parser.add_argument("--num-seeds", type=int, default=600)
    evaluate_parser.add_argument("--ascension", type=int, default=0)
    evaluate_parser.add_argument("--workers", type=int, default=1)
    evaluate_parser.add_argument("--device", default="cuda:0")
    evaluate_parser.add_argument("--model", choices=("MFast-256", "MFast-192"),
                                 default="MFast-192")
    evaluate_parser.add_argument("--headless-dll", default=os.environ.get(
        "STS2_HEADLESS_DLL", DEFAULT_DLL))
    evaluate_parser.add_argument("--dotnet", default="dotnet")
    evaluate_parser.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    evaluate_parser.add_argument("--character", default="Defect")
    evaluate_parser.add_argument("--output-dir", required=True)
    evaluate_parser.add_argument("--baseline-json", default=None)
    evaluate_parser.add_argument("--resamples", type=int, default=10_000)
    evaluate_parser.add_argument("--startup-timeout", type=float, default=300.0)
    evaluate_parser.add_argument("--worker-timeout", type=float, default=86_400.0)
    evaluate_parser.add_argument("--direct-timeout-ms", type=int, default=60_000)
    evaluate_parser.add_argument(
        "--max-steps-per-episode", type=int, default=4096,
        help="native per-episode step guard (default 4096; 0 = unlimited)")
    evaluate_parser.add_argument(
        "--direct-baseline",
        default=(os.environ.get("STS2_HEADLESS_DIRECT_BASELINE")
                 or "normal-sp-all-unlocked-v1"),
        help="explicit STS2_HEADLESS_DIRECT_BASELINE (default: normal-sp-all-unlocked-v1)")
    evaluate_parser.add_argument(
        "--allow-unpinned-baseline", action="store_true",
        help="permit empty --direct-baseline only for explicit legacy diagnostics")
    rolling_parser = sub.add_parser("rolling", help="30-minute arm readout")
    rolling_parser.add_argument("--run", default=None,
                                help="run directory holding rl6-episodes.jsonl")
    rolling_parser.add_argument("--episodes", default=None,
                                help="explicit episode JSONL path")
    rolling_parser.add_argument("--window-minutes", type=float, default=30.0)
    rolling_parser.add_argument("--now", type=float, default=None)
    rolling_parser.add_argument("--output", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "eval":
        report = evaluate(args)
        print(json.dumps({key: report[key] for key in
                          ("schema", "checkpoint", "summary",
                           "paired_vs_baseline")}, indent=2, sort_keys=True))
        return 0
    if args.episodes:
        paths = [args.episodes]
    else:
        if not args.run:
            raise SystemExit("rolling needs --run or --episodes")
        paths = rolling_episode_paths(args.run)
        if not paths:
            # Keep the historical single-file diagnostics for an empty run.
            paths = [Path(args.run) / "rl6-episodes.jsonl"]
    read_stats: dict[str, int] = {}
    report = summarize_rolling(read_episodes_many(paths, read_stats),
                               window_minutes=args.window_minutes, now=args.now,
                               partial_lines_skipped=read_stats.get(
                                   "partial_lines_skipped", 0))
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
