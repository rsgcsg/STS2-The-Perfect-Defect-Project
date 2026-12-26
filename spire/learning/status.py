"""Inspect a stopped local train run. Never start the host or retry an action."""
import hashlib
from pathlib import Path
import re
import tempfile

from safetensors import SafetensorError

from spire.games.target import research_host as restore_host
from spire.library import Library
from spire.records.evidence import _digest, _expect, _load, _number
from spire.selection import local_player
from .collect import BUDGET, _settle
from .critic import load_critic
from .state import METHOD, MODEL, same_request, training_state

_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, SafetensorError)


def _journal(folder, game, version, expected):
    """Keep the observed prefix even if the next write was interrupted."""
    digest = hashlib.sha256()
    phase = "start"
    with (folder / "events.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            item = _load(line)
            event = item["event"]
            if not isinstance(event, str):
                raise TypeError("expected an event name")
            game["last_event"] = event
            if event == "failure":
                raise ValueError(f'{item["state"]}: {item["error"]}: {item["detail"]}')
            _expect(item, event=phase)
            step = game["confirmed"]
            if event == "start":
                start = item
                _expect(start, schema="spire/control-sample-1", arm="control", seed=game["seed"],
                        policy_version=version, budget=BUDGET)
                snapshot = _number(start, "snapshot", 1)
                phase = "attempt"
            elif event == "attempt":
                _expect(item, snapshot=snapshot, step=step)
                game["attempts"] += 1
                phase = "commit"
            elif event == "commit":
                ack = item["ack"]
                _expect(ack, status="Delivered", step_index=step, receipt_id=step+1, episode_id=1)
                successor = _number(ack, "successor", 1)
                if successor == snapshot or type(ack["terminal"]) is not bool:
                    raise ValueError("invalid commit successor")
                snapshot = successor
                game["confirmed"] += 1
                phase = "exit" if ack["terminal"] else "attempt"
            elif event == "exit":
                end = item["result"]
                _expect(end, snapshot=snapshot, outcome_class=ack["outcome_class"], arm="control")
                _settle(end, step)
                phase = None
    if phase:
        raise ValueError(f"journal ended before {phase}")
    receipt = _load((folder / "receipt.json").read_bytes())
    _expect(receipt, ok=True, seed=start["seed"], policy_version=version, budget=BUDGET,
            steps=game["confirmed"], events_sha256=digest.hexdigest(), result=end,
            status=end["status"], won=end["victory"], runtime=start["runtime"], floor=end["floor"],
            outcome_class=end["outcome_class"], reward=end["reward"], hp_target=end["hp_target"])
    if expected is not None and digest.hexdigest() != expected:
        raise ValueError("journal differs from training checkpoint")
    game.update(settled=True, status=end["status"], won=end["victory"])


def _prefix(folder, plan, counts, version):
    from .live import PAGE_ROWS

    recipe = plan["recipe"]
    limit = _number(recipe, "prefix_pages", 1) * PAGE_ROWS
    used = [min(n, limit) for n in counts]
    _expect(plan, rows=sum(used), sampled_rows=sum(counts), used_per_game=used)
    raw = (folder / "update.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _digest(plan, "update_sha256"):
        raise ValueError("update record differs from checkpoint")
    _expect(_load(raw), behavior_version=version, used=used, terminal=[n <= limit for n in counts])

    # Delivery IDs belong to the run, not the model. Verify the entire
    # schedule against the confirmed journals without embedding UUIDs in weights.
    run = None
    with (folder / "pages.jsonl").open("rb") as stream:
        offsets = [0] * len(counts)
        for line in stream:
            item = _load(line)
            episode = item["episode"]
            if (not isinstance(episode, list) or len(episode) != 2
                    or not isinstance(episode[0], str) or not episode[0]
                    or type(episode[1]) is not int or not 0 <= episode[1] < len(counts)):
                raise ValueError("invalid page identity")
            if run is None:
                run = episode[0]
            i = episode[1]
            offset, count = offsets[i], counts[i]
            if offset >= count:
                raise ValueError("extra page after terminal")
            size = min(count-offset, PAGE_ROWS)
            _expect(item, event="offer", episode=[run, i], start=offset, rows=size,
                    terminal=count == offset+size, version=version,
                    behavior_retention=recipe["action_retention_1000"])
            _expect(_load(next(stream, b"")), **dict(item, event="accepted"))
            offsets[i] += size
        if offsets != counts:
            raise ValueError("missing delivery records")
    return used


def _games(folder, row, request, plan):
    grouped = "seeds" in request
    seeds = request["seeds"] if grouped else [request["seed"]]
    if (not isinstance(seeds, list) or not seeds or "seed" in request and grouped
            or not all(isinstance(seed, str) and seed for seed in seeds)):
        raise ValueError("invalid training seeds")
    recipe = request.get("recipe", {})
    if not isinstance(recipe, dict):
        raise TypeError("expected a training recipe")
    if recipe.get("gateway"):
        from .gateway import composition, inspect_group
        if not grouped or len(seeds) != request["recipe"]["parallel"]:
            raise ValueError("invalid gateway cohort")
        if plan is None:
            raise ValueError("unpublished cohort, inspect worker logs and gateway.json before any restart")
        if not isinstance(plan["native_files"], dict):
            raise ValueError("missing gateway file hashes")
        games, pages, _, stats = inspect_group(folder / "game", request, plan["native_files"])
        if "pipeline" in recipe:
            from .pipeline import behavior
            row.update(behavior_version=behavior(request), input_sha256=_digest(request, "input_sha256"),
                       behavior_sha256=_digest(request, "behavior_sha256"))
        row["gateway_sha256"] = _digest(request["recipe"], "gateway_sha256")
        _expect(plan, rows=sum(len(page.rows) for page in pages))
        if "sampling" in recipe:
            row["by_origin"] = composition(games)
        row.update(games=games, batches=stats["batches_completed"], segments=len(pages))
        return
    hashes = [None] * len(seeds)
    if plan:
        hashes = plan["events_sha256"] if grouped else [_digest(plan, "events_sha256")]
        if len(seeds) != row.get("seeds_per_update", len(seeds)):
            raise ValueError("group size differs from recipe")
        if not isinstance(hashes, list) or len(hashes) != len(seeds) or None in hashes:
            raise ValueError("journal count differs from training request")
    for index, (seed, expected) in enumerate(zip(seeds, hashes), 1):
        path = folder / "game"
        if grouped:
            path /= str(index)
        game = dict(seed=seed, attempts=0, confirmed=0, settled=False)
        row["games"].append(game)
        try:
            _journal(path, game, row["step"]-1, expected)
        except _ERRORS as error:
            game["error"] = str(error)
            game["unknown_submission"] = (game["attempts"] > game["confirmed"]
                                          if game["attempts"] else None)
    if plan and all(game["settled"] for game in row["games"]):
        counts = [game["confirmed"] for game in row["games"]]
        if "prefix_pages" in plan["recipe"]:
            row["used_per_game"] = _prefix(folder / "game", plan, counts, row["step"]-1)
            row["sampled_rows"] = sum(counts)
        else:
            _expect(plan, rows=sum(counts))


def _unpublished(folder, row, request):
    """Count all sealed games even if no learner result was ever written."""
    from .gateway import inspect_group
    from .pipeline import admit, settings

    issues = row["issues"]
    issues["unpublished"] = "inspect sampled games before continuing, do not resend"
    sample = _load((folder / "game/sampling.json").read_bytes())
    if row["step"] is not None:
        _expect(sample, step=row["step"])
    row.update(seeds=sample["seeds"], behavior_version=sample["behavior_version"])
    rejected, unused = folder / "rejected.json", folder / "unused.json"
    expected = None
    if request is not None:
        row["parent_sha256"] = request["parent_sha256"]
    if rejected.exists():
        attempt = _load(rejected.read_bytes())
        _expect(attempt, updated=False, reason="target_kl")
        recorded = attempt["plan"]
        original = {k: v for k, v in recorded.items() if k not in ("native_files", "rows")}
        if not same_request(request, original):
            raise ValueError("KL rejection differs from request")
        expected = recorded["native_files"]
    elif not (folder / "request.json").exists():
        issues.pop("request", None)
        row["prefetched_only"] = True
        if unused.exists():
            receipt = _load(unused.read_bytes())
            _expect(receipt, request=sample, updated=False)
            if "error" in receipt:
                raise ValueError(receipt["error"])
            expected = receipt["native_files"]
    games, pages, _, _ = inspect_group(folder / "game", request if request is not None else sample, expected)
    rows = sum(len(page.rows) for page in pages)
    decisions = sum(n > 1 for page in pages for n in page.segment.action_counts)
    row.update(games=games, rows=rows, policy_rows=decisions, updated=None)
    if rejected.exists():
        metrics = attempt["metrics"]
        _expect(recorded, rows=rows)
        _expect(metrics, rows=rows, policy_rows=decisions, kl_gate_triggered=True)
        kl = dict(kl_sum=metrics["kl_sum"], policy_rows=decisions)
        if not decisions or admit(kl, settings(**request["recipe"]["pipeline"])):
            raise ValueError("KL rejection contradicts the recorded threshold")
        _expect(metrics, approx_kl=kl["approx_kl"])
        row.update(rejected="target_kl", approx_kl=kl["approx_kl"], updated=False)
        issues["unpublished"] = "KL rejection, no new checkpoint"
    elif row.get("prefetched_only"):
        if unused.exists():
            _expect(receipt, games=games)
        row.update(updated=False)
        issues["unpublished"] = "sampled without a learner request, no new checkpoint"
    else:
        issues["unpublished"] = "sampling complete, update unknown, no new checkpoint"


def _inspect(folder, number):
    row = dict(directory=folder.name, step=number, games=[], state_verified=False, issues={})
    issues = row["issues"]
    request = plan = None
    try:
        request = _load((folder / "request.json").read_bytes())
    except _ERRORS as error:
        issues["request"] = str(error)

    selection = None
    if not (folder / "result.json").exists() and (folder / "game/sampling.json").is_file():
        try:
            _unpublished(folder, row, request)
        except _ERRORS as error:
            issues["recording"] = str(error)
        return row, None
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "player"
        try:
            model, identity = local_player(folder, root)
            saved = model.experiment
            _expect(saved, method=METHOD, step=model.version)
            if number is not None and number != model.version:
                raise ValueError("directory differs from checkpoint version")
            row.update(step=model.version, checkpoint_sha256=identity["checkpoint_sha256"],
                       rows=_number(saved, "rows", 1), parent_sha256=identity["parent_sha256"])
            plan = saved
        except _ERRORS as error:
            issues["checkpoint"] = str(error)
        if plan:
            try:
                host, pin = plan["host"], _digest(plan, "host_pin")
                recipe = plan["recipe"]
                row["seeds_per_update"] = _number(recipe, "parallel", 1) if "parallel" in recipe else 1
                critic = load_critic(root / MODEL)
                training = training_state(model, critic, recipe, resume=folder, host=host, host_pin=pin,
                                          checkpoint=root / MODEL)
                if recipe.get("gateway"):
                    from dataclasses import asdict
                    from .objective import Loss
                    row["loss"] = asdict(Loss.from_recipe(recipe))
                if training.scheduled or "origin" in recipe:
                    row["origin"] = recipe["origin"]
                if training.scheduled:
                    schedule = training.scheduled.schedule
                    row.update(ema=True, next_actor_lr=schedule.rate(model.version + 1),
                               critic_lr=schedule.critic_lr)
                row["state_verified"] = True
                selection = (dict(resume=str(folder), checkpoint_pin=identity["checkpoint_sha256"],
                                  host=host, host_pin=pin), model.vocab.digest)
            except _ERRORS as error:
                issues["training_state"] = str(error)

    if plan:
        generated = {"events_sha256", "rows", "optimizer_sha256"}
        if plan["recipe"].get("gateway"):
            generated.add("native_files")
        if "prefix_pages" in plan["recipe"]:
            generated.update(("sampled_rows", "used_per_game", "update_sha256"))
        original = {k: v for k, v in plan.items() if k not in generated}
        if request is not None and not same_request(request, original):
            issues["request"] = "request differs from the published checkpoint"
            selection = None
        request = original
    if request is not None:
        try:
            _expect(request, method=METHOD)
            row["parent_sha256"] = (_digest(request, "parent_sha256")
                                    if request["parent_sha256"] is not None else None)
            if number is not None:
                _expect(request, step=number)
            row["step"] = _number(request, "step", 1)
            _games(folder, row, request, plan)
        except _ERRORS as error:
            issues["recording"] = str(error)
            selection = None
    return row, selection


def status(library: Library, run: Path) -> dict:
    """Check a run or an individual published step, even without its earlier history."""
    if not run.is_dir():
        raise NotADirectoryError(run)
    single = re.fullmatch(r"step-([1-9][0-9]*)", run.name)
    folders = sorted((int(m[1]), path) for path in run.iterdir()
                     if (m := re.fullmatch(r"step-([1-9][0-9]*)", path.name)))
    if not folders and (single or (run / "result.json").exists() or (run / "request.json").exists()):
        folders = [(int(single[1]) if single else None, run)]
    if not folders:
        raise ValueError("expected a local train directory containing step-N")
    steps = []
    candidate = None
    connected = True
    for number, folder in folders:
        row, selection = _inspect(folder, number)
        if steps and not row.get("prefetched_only"):
            previous = steps[-1]
            if (number != previous["step"]+1 or "checkpoint_sha256" not in previous
                    or row.get("parent_sha256") != previous["checkpoint_sha256"]):
                connected = False
                row["issues"]["lineage"] = "no verified link to the preceding step"
            if (row.get("behavior_version") == number-2 and "behavior_sha256" in row
                    and previous.get("input_sha256") != row["behavior_sha256"]):
                connected = False
                row["issues"]["sampler"] = "sampler differs from preceding step input"
        if selection and connected:
            candidate = row, selection
        steps.append(row)

    resume = resume_step = seeds_per_update = None
    if candidate:
        row, (options, vocab) = candidate
        try:
            with tempfile.TemporaryDirectory() as tmp:
                restore_host(library, options["host"], Path(tmp) / "host",
                             expected_sha256=options["host_pin"], vocab_digest=vocab)
            if "gateway_sha256" in row:
                from .gateway import native_build
                native_build(row["gateway_sha256"])
            resume = options
            resume_step = row["step"]
            seeds_per_update = row["seeds_per_update"]
        except _ERRORS as error:
            row["issues"]["host"] = str(error)
    ok = resume is not None and all(not row["issues"] and all(g["settled"] for g in row["games"])
                                   for row in steps)
    return dict(ok=ok, steps=steps, resume=resume, resume_step=resume_step,
                seeds_per_update=seeds_per_update)
