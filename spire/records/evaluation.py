"""Read a settled direct-host evaluation from its report and local evidence.

The report is the source of the expected hashes. Recorded paths to models,
game binaries and worker logs are identities only and are never opened.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import TypeVar

from spire.contracts import Episode, Turn
from spire.p1 import Vocabulary
from spire.p1.wire import unpack_wire_row

from .evidence import Record, _digest, _expect, _load, _number, _settled
T = TypeVar("T")


def _one(items: list[T], label: str) -> T:
    if len(items) != 1:
        raise ValueError(f"expected one {label}, found {len(items)}")
    return items[0]


def _verify_run(data: Record, arm: Record, seed: str) -> int:
    """Bind the selected service and workers to the request. Return the visible clock."""
    inputs = data["inputs"]
    _expect(inputs, schema="stpd/rl6-eval-inputs-1", record_decisions=True)
    runtime, files = inputs["expected_runtime"], inputs["files"]
    _digest(runtime, "sts2_dll_sha256")
    for name in ("headless_dll", "vocab"):
        _expect(files[name], sha256=_digest(runtime, name + "_sha256"))
    checkpoint = files["checkpoint"]
    sha = _digest(checkpoint, "sha256")
    character, baseline = inputs["character"], inputs["direct_baseline"]
    for text in (character, baseline, runtime["sts2_mvid"], checkpoint["path"]):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("incomplete runtime identity")
    _expect(runtime, direct_input="p1v3-direct-2")
    ascension = _number(inputs, "ascension")
    if ascension > 10:
        raise ValueError("invalid ascension")
    seeds = inputs["seeds"]
    if (
        not isinstance(seeds, list)
        or not all(isinstance(s, str) and s.strip() for s in seeds)
        or len(set(seeds)) != len(seeds)
        or seed not in seeds
        or sorted(e["seed"] for e in arm["episodes"]) != sorted(seeds)
    ):
        raise ValueError("episode seeds disagree with request")
    _expect(
        data,
        character=character,
        ascension=ascension,
        direct_baseline=baseline,
        checkpoint=checkpoint["path"],
        seeds=len(seeds),
    )
    variant = arm["variant"]
    requested = ["raw", "ema"] if data["weights"] == "both" else [data["weights"]]
    if inputs["variants"] != requested or variant not in requested:
        raise ValueError("unrequested variant")
    limit = _number(inputs, "max_steps_per_episode")
    enabled = inputs["step_budget"]
    if type(enabled) is not bool or (enabled and not 0 < limit <= 1_000_000):
        raise ValueError("invalid step budget")
    # Some reports repeat request fields on the arm, report or episode.
    # Extra witnesses may be absent, but cannot contradict the actual request.
    for record in (data, arm, *arm["episodes"]):
        for key in (
            "expected_runtime",
            "step_budget",
            "max_steps_per_episode",
            "direct_baseline",
            "character",
            "ascension",
        ):
            if key in record:
                _expect(record, **{key: inputs[key]})
    clock = limit if enabled else 0
    _expect(
        arm,
        ascension=ascension,
        checkpoint=checkpoint["path"],
        checkpoint_sha256=sha,
        runtime_verified=True,
        worker_errors=[],
        max_steps_per_episode=limit,
        step_budget=enabled,
        service_step_budget=clock,
    )
    _expect(
        arm["initial_checkpoint"],
        checkpoint=checkpoint["path"],
        checkpoint_sha256=sha,
        use_ema=variant == "ema",
    )
    workers = min(_number(inputs, "workers", 1), len(seeds))
    expected_logs = sorted(f"worker-{variant}-{i}.log" for i in range(workers))
    if sorted(start["log"] for start in arm["worker_starts"]) != expected_logs:
        raise ValueError("missing or duplicate worker start")
    if sorted(a["worker"] for a in arm["decisions"]) != expected_logs:
        raise ValueError("missing or duplicate decision file")
    progress = set()
    for worker in arm["worker_starts"]:
        _expect(
            worker,
            runtime=runtime,
            baseline=baseline,
            character=character,
            ascension=ascension,
            arm="greedy",
            max_steps=limit,
            step_budget=enabled,
        )
        progress.add(_digest(worker, "progress_sha256"))
    if len(progress) != 1:
        raise ValueError("missing or conflicting initial progress")
    return clock


def _turns(
    root: Path, arm: Record, result: Record, vocab: Vocabulary, budget_loss: bool
) -> tuple[Turn, ...]:
    artifact, start = _one(
        [
            (a, e)
            for a in arm["decisions"]
            for e in a["episodes"]
            if e["type"] == "direct_episode" and e["seed"] == result["seed"]
        ],
        "episode start",
    )
    episode = _number(start, "episode", 1)
    episode_id = _number(start, "episode_id", 1)
    snapshot = _number(start, "snapshot", 1)
    _one(
        [
            e
            for e in artifact["episodes"]
            if e["type"] == "direct_episode"
            and (e["episode"] == episode or e["episode_id"] == episode_id)
        ],
        "worker episode",
    )
    end = _one(
        [
            e
            for e in artifact["episodes"]
            if e["type"] == "direct_exit" and e["episode_id"] == episode_id
        ],
        "exit",
    )
    if end.get("seed") not in (None, result["seed"]):
        raise ValueError("conflicting exit seed")
    _expect(
        end,
        episode=episode,
        episode_id=episode_id,
        steps=result["steps"],
        status="budget_loss" if budget_loss else "terminal",
        outcome_class=result["outcome_class"],
    )
    worker = artifact["worker"]
    path = root / Path(worker).with_suffix(".decisions.jsonl")
    _expect(artifact, file=path.name)
    digest = hashlib.sha256()
    turns = []
    last_request = 0
    with path.open("rb") as stream:
        for line in stream:
            reply = next(stream, None)
            if reply is None:
                raise ValueError("attempt without acknowledgement")
            digest.update(line)
            digest.update(reply)
            attempt = _load(line)
            if _number(attempt, "episode", 1) != episode:
                continue
            request = _number(attempt, "attempt", 1)
            if request <= last_request:
                raise ValueError("repeated or out-of-order request")
            last_request = request
            _expect(attempt, snapshot=snapshot)
            ack = _load(reply)
            final = len(turns) + 1 == result["steps"]
            _expect(
                ack,
                ack=request,
                episode_id=episode_id,
                step=len(turns),
                status="Delivered",
                truncated=False,
                terminal=final,
                budget_loss=final and budget_loss,
                outcome=result["outcome_class"] if final else 0,
            )
            successor = _number(ack, "successor", 1)
            if successor == snapshot:
                raise ValueError("unchanged successor")
            snapshot = successor
            frame = base64.b64decode(attempt["frame"], validate=True)
            row = unpack_wire_row(frame, vocabulary=vocab)
            action = _number(attempt, "action")
            if action >= row.actions.count:
                raise ValueError("action outside recorded catalog")
            turns.append(Turn(frame, action))
    _expect(artifact, sha256=digest.hexdigest())
    _expect(end, snapshot=snapshot, steps=len(turns))
    return tuple(turns)


def read_episode(report: Path, *, seed: str, variant: str) -> Episode:
    """Return original wire bytes in zero-based ACK order. Reject incomplete evidence."""
    if variant not in ("raw", "ema") or not isinstance(seed, str) or not seed.strip():
        raise ValueError("expected a seed and raw or ema")
    try:
        data = _load(report.read_bytes())
        _expect(data, schema="stpd/rl6-fast-eval-1")
        arm = _one([a for a in data["variants"] if a["variant"] == variant], "variant")
        clock = _verify_run(data, arm, seed)
        inputs = data["inputs"]
        runtime = inputs["expected_runtime"]
        content = (report.parent / "decision-vocab.json").read_bytes()
        _expect(runtime, vocab_sha256=hashlib.sha256(content).hexdigest())
        vocab = Vocabulary.loads(content)
        result = _one([e for e in arm["episodes"] if e["seed"] == seed], "episode")
        budget_loss = _settled(result, inputs, clock)
        return Episode(
            turns=_turns(report.parent, arm, result, vocab, budget_loss),
            checkpoint_sha256=arm["checkpoint_sha256"],
            vocab_sha256=runtime["vocab_sha256"],
            policy_version=_number(arm["initial_checkpoint"], "policy_version"),
            step_budget=clock,
            host_sha256=runtime["headless_dll_sha256"],
            game_sha256=runtime["sts2_dll_sha256"],
            won=result["won"],
            floor=result["floor"],
            budget_loss=budget_loss,
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete recording: {exc}") from exc
