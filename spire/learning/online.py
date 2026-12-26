"""Fresh local training, independent of the archived head trial and C1."""
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import torch

from spire.direct import Sampling, validate_limits
from spire.games.target import research_host as restore_host
from spire.library import Library
from spire.p1 import Vocabulary
from spire.players import MFastPlayer
from spire.players.actor import Actor
from spire.selection import Player, local_player, restore_player
from .collect import collect, BUDGET
from .critic import Critic, load_critic
from .native import digest
from .objective import optimize_many
from .parallel import collect_many
from .objective import Loss
from .schedule import Schedule
from .state import METHOD, MODEL, VOCAB, save, training_state


def _start(library, root, source, scratch_vocab, pin, resume, checkpoint_pin, retention, rng_seed,
           *, carry=None, schedule=None):
    if sum(x is not None for x in (source, scratch_vocab, resume, carry)) != 1:
        raise ValueError("choose one start: raw weights, scratch, imported learner or local step")
    if resume is not None:
        if any(x is not None for x in (pin, retention, rng_seed, schedule)):
            raise ValueError("resume uses the original recipe and sampling state")
        model, identity = local_player(resume, root, checkpoint_pin=checkpoint_pin)
        if not model.experiment or model.experiment.get("method") != METHOD:
            raise ValueError("expected a complete online training checkpoint")
        recipe = model.experiment["recipe"]
        return model, load_critic(root / MODEL), recipe, identity["checkpoint_sha256"], None

    if checkpoint_pin is not None:
        raise ValueError("--checkpoint-pin requires --resume")
    if type(rng_seed) is not int or not 0 <= rng_seed < 2**63:
        raise ValueError("supply an integer --rng-seed in [0, 2^63)")
    carried = None
    if carry is not None:
        if retention is not None or schedule is not None:
            raise ValueError("--carry inherits the saved return recipe and schedule")
        source = carry
    if carry is None and (type(retention) not in (float, int) or not 0 < retention <= 1):
        raise ValueError("supply --retention in (0, 1]")
    if source is not None:
        model, identity = restore_player(library, root, Player(source, "raw", pin))
        critic = load_critic(root / MODEL)
        parent = identity["checkpoint_sha256"]
        if carry is None:
            origin = dict(mode="raw", **identity)
            model.version = 0
        else:
            from .historical import restore_state
            info = library.read(source, expected_sha256=identity["set_sha256"])["set"]["metadata"]
            retention = info["action_retention_1000"]
            if type(retention) not in (float, int) or not 0 < retention <= 1:
                raise ValueError("invalid saved retention")
            carried = restore_state(root / MODEL, model.actor, critic, retention=retention)
            if model.version != carried.step or info["optimizer_step"] != carried.step:
                raise ValueError("imported learner step differs")
            schedule = carried.schedule
            origin = dict(mode="carry", **identity)
    else:
        ref = library.read(scratch_vocab, expected_sha256=pin)
        library.restore(scratch_vocab, root, expected_sha256=ref["sha256"], files=(VOCAB,))
        vocabulary = Vocabulary.loads((root / VOCAB).read_bytes())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(rng_seed)
            model = MFastPlayer(0, Actor().eval(), vocabulary, None)
            critic = Critic().eval()
            with torch.no_grad():
                for layer in model.actor.modules():
                    if isinstance(layer, torch.nn.Embedding):
                        layer.weight.normal_(std=.02)
                        if layer.padding_idx is not None:
                            layer.weight[layer.padding_idx].zero_()
        origin = dict(mode="scratch", vocabulary_source=scratch_vocab, set_sha256=ref["sha256"])
        parent = None
    recipe = dict(origin=origin, rng_seed=rng_seed, budget=BUDGET, temperature=1,
                  action_retention_1000=retention)
    if schedule is not None:
        recipe["schedule"] = asdict(schedule)
    else:
        recipe.update(actor_lr=3e-5, critic_lr=1e-4)
    return model, critic, recipe, parent, carried


def _prefix_update(dll, vocab, model, critic, optimizer, *, pages_per_game, retention,
                   host_mvid, seeds, rngs, directory):
    """Update once while collecting. Finish the original games with frozen weights."""
    from .live import collect_live
    from .multibatch import optimize_segments

    waiting = set(range(len(seeds)))
    picked = [[] for _ in seeds]
    metrics = {}

    def accept(page):
        i = page.index
        if i not in waiting:
            return  # follow-up, never used by this update
        picked[i].append(page)
        if len(picked[i]) == pages_per_game or page.segment.outcome_class is not None:
            waiting.remove(i)
        if waiting:
            return
        pages = [p for lane in picked for p in lane]
        begin = perf_counter()
        metrics.update(optimize_segments(model, critic, optimizer, pages, retention=retention))
        metrics.update(update_seconds=perf_counter()-begin, used_per_game=[
            sum(len(p.rows) for p in lane) for lane in picked])
        with (directory / "update.json").open("x") as stream:
            json.dump(dict(behavior_version=model.version, used=metrics["used_per_game"],
                           terminal=[lane[-1].segment.outcome_class is not None for lane in picked]),
                      stream, allow_nan=False)
        picked.clear()

    behavior = MFastPlayer(model.version, deepcopy(model.actor), model.vocab, model.experiment)
    receipts = collect_live(dll, vocab, policy=behavior, critic=deepcopy(critic),
                            host_mvid=host_mvid, seeds=seeds, rngs=rngs, directory=directory,
                            retention=retention, consume=accept)
    if waiting:
        raise ValueError("missing training prefix")
    return receipts, metrics


def train(library: Library, out: Path, *, host: str, seeds: list[str], source: str | None = None,
          scratch_vocab: str | None = None, pin: str | None = None, host_pin: str | None = None,
          resume: Path | None = None, checkpoint_pin: str | None = None,
          retention: float | None = None, rng_seed: int | None = None,
          parallel: int | None = None, prefix_pages: int | None = None,
          carry: str | None = None, schedule: Schedule | None = None,
          learners: int | None = None, learner_device: str | None = None,
          pipeline: dict | None = None, loss: Loss | None = None,
          gateway: bool | None = None, sampling: Sampling | None = None) -> dict:
    if loss is not None and (not isinstance(loss, Loss) or resume or carry or not gateway):
        raise ValueError("set loss coefficients on new --gateway runs with --source or --scratch-vocab")
    if not seeds or not isinstance(seeds, list):
        raise ValueError("provide training seeds in play order")
    for seed in seeds:
        validate_limits(seed, BUDGET)
    if out.resolve().is_relative_to(library.root) or os.path.lexists(out):
        raise ValueError("expected a new output outside the retained library")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        start = root / "player"
        model, critic, recipe, parent, carried = _start(
            library, start, source, scratch_vocab, pin, resume, checkpoint_pin, retention, rng_seed,
            carry=carry, schedule=schedule)
        if resume is not None and parallel is not None:
            raise ValueError("resume inherits the original group size")
        if resume is not None:
            if prefix_pages is not None:
                raise ValueError("resume inherits the original prefix setting")
            prefix_pages = recipe.get("prefix_pages")
        if parallel is None:
            parallel = recipe.get("parallel", 1)
        if type(parallel) is not int or parallel < 1 or len(seeds) % parallel:
            raise ValueError("provide full groups of --parallel games per update")
        if parallel > 1:
            recipe["parallel"] = parallel
        if prefix_pages is not None:
            if type(prefix_pages) is not int or prefix_pages < 1 or parallel < 2:
                raise ValueError("prefix learning requires positive --prefix-pages and --parallel >= 2")
            recipe["prefix_pages"] = prefix_pages
        if resume is not None:
            if gateway is not None:
                raise ValueError("resume inherits the original sampler")
            gateway = recipe.get("gateway", False)
        if learners is not None:
            if resume is not None or not gateway:
                raise ValueError("set --learners only on a new --gateway run")
            recipe["learners"] = learners
        if learner_device is not None:
            if resume is not None or not gateway:
                raise ValueError("set --learner-device only on a new --gateway run")
            recipe["learner_device"] = learner_device
        if sampling is not None:
            if resume is not None or not gateway or sampling.episodes < 2:
                raise ValueError("set multiple episodes only on a new --gateway run")
            recipe["sampling"] = dict(asdict(sampling), act_weights=list(sampling.act_weights))
        if pipeline is not None:
            if resume is not None or not gateway:
                raise ValueError("set pipeline options only on a new --gateway run")
            recipe["pipeline"] = pipeline
        if gateway:
            if resume is None:
                recipe["loss"] = asdict(loss or Loss())
                recipe["cpu_dispatch"] = "eager"
            from .multibatch import device_for
            device_for(recipe, require_available=True)
            from .gateway import native_build
            if prefix_pages is not None or parallel < 2:
                raise ValueError("use --gateway with complete --parallel groups of at least two")
            build = native_build(recipe["gateway_sha256"] if resume else None)
            recipe.update(gateway=True, gateway_sha256=build)
        training = training_state(model, critic, recipe, resume=resume, host=host, host_pin=host_pin,
                                  checkpoint=start / MODEL, carried=carried)
        optimizer, rng, host_pin = training.optimizer, training.rng, training.host_pin
        selected = restore_host(library, host, root / "host", expected_sha256=host_pin,
                                vocab_digest=model.vocab.digest)
        vocab = start / VOCAB
        base = dict(method=METHOD, recipe=recipe, torch=str(torch.__version__),
                    threads=torch.get_num_threads(), host=host, host_pin=selected.identity["sha256"],
                    vocab_sha256=digest(vocab))
        out.mkdir(mode=0o700, parents=True)
        if gateway:
            from .pipeline import run_groups
            return run_groups(out, base, selected, vocab, model, critic, training, parent, seeds)
        results = []
        for i in range(0, len(seeds), parallel):
            group = seeds[i:i + parallel]
            folder = out / f"step-{model.version+1}"
            folder.mkdir(mode=0o700)
            inputs = dict(seed=group[0]) if parallel == 1 else dict(seeds=group)
            request = dict(**base, step=model.version+1, parent_sha256=parent, **inputs)
            (folder / "request.json").write_text(json.dumps(request, allow_nan=False))
            before = perf_counter()
            directory = folder / "game"
            options = dict(host_mvid=selected.identity["sts2_mvid"], directory=directory)
            retention = recipe["action_retention_1000"]
            if parallel > 1:
                keys = torch.randint(2**63-1, (parallel,), generator=rng, dtype=torch.int64)
                options.update(seeds=group, rngs=[torch.Generator().manual_seed(k) for k in keys.tolist()])
            if prefix_pages is not None:
                receipts, metrics = _prefix_update(selected.dll, vocab, model, critic, optimizer,
                    pages_per_game=prefix_pages, retention=retention, **options)
                metrics["collect_seconds"] = perf_counter()-before-metrics["update_seconds"]
            else:
                if parallel == 1:
                    runs = [collect(selected.dll, vocab, policy=model, seed=group[0], rng=rng, **options)]
                else:
                    runs = collect_many(selected.dll, vocab, policy=model, **options)
                collected = perf_counter()
                receipts = [receipt for _, receipt in runs]
                metrics = optimize_many(model.actor, critic, optimizer, [g for g, _ in runs], retention)
                metrics.update(collect_seconds=collected-before, update_seconds=perf_counter()-collected)
                del runs

            def field(name):
                values = [receipt[name] for receipt in receipts]
                return values[0] if parallel == 1 else values

            plan = dict(**request, rows=metrics["rows"])
            plan["events_sha256"] = field("events_sha256")
            if prefix_pages is not None:
                plan.update(sampled_rows=sum(r["steps"] for r in receipts),
                            used_per_game=metrics["used_per_game"],
                            update_sha256=digest(directory / "update.json"))
            if "sampling" not in recipe:
                metrics.update(sample_floor=field("floor"), sample_won=field("won"))
            model.version += 1
            result = save(folder, model, critic, training, vocab, plan, metrics)
            parent = result["checkpoint_sha256"]
            results.append(dict(directory=folder.name, **result))
        return dict(ok=True, steps=results)
