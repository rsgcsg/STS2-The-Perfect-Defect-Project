"""Overlap collection with one update. A sealed batch has one exact sampler.

A snapshot is the raw parameters used for action and outcome prediction, not
optimizer, EMA or recovery state. Keep it only for a lagged cohort. Its digest
must match the input to the immediate parent update, even on offline replay.
"""
from copy import deepcopy
import hashlib
import math

from safetensors.torch import load, save
import torch

from spire.records.evidence import _digest, _number
from .schedule import parameters


def settings(clip=.2, clip_high=.26, target_kl=.03):
    if not all(type(n) in (int, float) and 0 < n < 1 for n in (clip, clip_high, target_kl)):
        raise ValueError("expected positive clip, clip_high and target_kl below one")
    return dict(clip=clip, clip_high=clip_high, target_kl=target_kl)


def snapshot(actor, critic):
    return save(dict(parameters(actor, critic)))


def sha(data):
    return hashlib.sha256(data).hexdigest()


KL_MATH = "expm1-f64"


def objective_settings(request):
    """Pre-fix observations are immutable. Use old rounding only to replay them."""
    ppo = request["recipe"].get("pipeline")
    if "kl_math" in request:
        if request["kl_math"] != KL_MATH or ppo is None:
            raise ValueError("unexpected KL computation")
        return ppo
    return None if ppo is None else dict(ppo, legacy_kl=True)


def behavior(request):
    objective_settings(request)
    current = _number(request, "step", 1) - 1
    if "pipeline" not in request["recipe"]:
        if "behavior_version" in request:
            raise ValueError("unexpected sampler version")
        return current
    version = _number(request, "behavior_version")
    if version not in (current, current - 1):
        raise ValueError("sampler is not current or one version behind")
    return version


def check_lineage(request, parent):
    version = behavior(request)
    if "pipeline" not in request["recipe"]:
        return
    target = _digest(request, "input_sha256")
    if version != request["step"] - 1:
        if parent is None or version != parent["step"] - 1:
            raise ValueError("missing preceding sampler")
        target = _digest(parent, "input_sha256")
    if _digest(request, "behavior_sha256") != target:
        raise ValueError("sampler differs from the corresponding training input")


def load_sampler(directory, request, actor, critic):
    if "pipeline" not in request["recipe"]:
        return None
    if sha(snapshot(actor, critic)) != _digest(request, "input_sha256"):
        raise ValueError("learner differs from original training input")
    if behavior(request) == request["step"] - 1:
        return None
    data = (directory / "sampler.safetensors").read_bytes()
    if sha(data) != _digest(request, "behavior_sha256"):
        raise ValueError("changed sampler weights")
    sampler = deepcopy(actor), deepcopy(critic)
    weights = load(data)
    with torch.no_grad():
        for key, tensor in parameters(*sampler):
            value = weights.pop(key)
            if value.shape != tensor.shape or value.dtype != tensor.dtype:
                raise ValueError("invalid sampler parameter")
            tensor.copy_(value)
    if weights:
        raise ValueError("unexpected sampler parameters")
    return sampler


def admit(metrics, ppo):
    # One global decision. Never average rank means or mutate Adam/EMA here.
    value = metrics["kl_sum"] / metrics["policy_rows"]
    if not math.isfinite(value):
        raise ValueError("nonfinite policy divergence")
    metrics.update(approx_kl=value, kl_gate_triggered=value > ppo["target_kl"])
    return not metrics["kl_gate_triggered"]


def run_groups(out, base, selected, vocab, player, critic, training, parent, seeds):
    """Publish in seed order. Advance the saved RNG only for consumed groups."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    from time import perf_counter

    from spire.players import MFastPlayer
    from .distributed import learner_group
    from .gateway import collect_group, composition, learn_group
    from .state import save as publish

    recipe = base["recipe"]
    width = recipe["parallel"]
    pipeline = "pipeline" in recipe
    if pipeline:
        base = dict(base, kl_math=KL_MATH)
    base = dict(base, host_sha256=selected.identity["host_sha256"], vocab_digest=player.vocab.digest)
    results = []
    pending = None
    previous_update = None

    def draw(generator):
        return torch.randint(2**63 - 1, (), generator=generator).item()

    with learner_group(recipe.get("learners", 1)) as workers, ThreadPoolExecutor(1) as pool:
        for index in range(0, len(seeds), width):
            version = player.version
            folder = out / f"step-{version+1}"
            sample = dict(base, step=version+1, seeds=seeds[index:index+width], sampling_seed=draw(training.rng))
            if pipeline:
                weights = snapshot(player.actor, critic)
                checksum = sha(weights)
                if pending:
                    prepared, future = pending
                    sample.update(behavior_version=prepared["behavior_version"],
                                  behavior_sha256=prepared["behavior_sha256"])
                    if prepared != sample:
                        raise ValueError("pending collector differs from requested group")
                else:
                    sample.update(behavior_version=version, behavior_sha256=checksum)
            request = dict(sample, parent_sha256=parent)
            if pipeline:
                request["input_sha256"] = checksum
            if not pending:
                folder.mkdir(mode=0o700)
            (folder / "request.json").write_text(json.dumps(request, allow_nan=False))
            directory = folder / "game"
            data, start, end = (future.result() if pending else
                                collect_group(directory, selected.dll, vocab, sample, player, critic))
            games, pages, hashes, stats = data
            pending = None
            if pipeline and index + width < len(seeds):
                # Snapshot before the optimizer mutates anything. A failed update
                # cannot publish or automatically retry its in-flight successor.
                frozen = MFastPlayer(version, deepcopy(player.actor), player.vocab, None)
                following = dict(base, step=version+2, seeds=seeds[index+width:index+2*width],
                                 sampling_seed=draw(training.rng.clone_state()),
                                 behavior_version=version, behavior_sha256=checksum)
                ahead = out / f"step-{version+2}"
                ahead.mkdir(mode=0o700)
                pending = following, pool.submit(collect_group, ahead / "game", selected.dll, vocab,
                                                 following, frozen, deepcopy(critic), weights)
            begin = perf_counter()
            metrics = learn_group(directory, request, hashes, player, critic, training, pages, workers=workers)
            finished = perf_counter()
            if pipeline:
                overlap = 0.
                if previous_update is not None:
                    left, right = previous_update
                    overlap = max(0., min(end, right) - max(start, left))
                metrics["overlap_previous_update_seconds"] = overlap
                previous_update = begin, finished
            metrics.update(collect_seconds=end-start, update_seconds=finished-begin,
                           batches=stats["batches_completed"], padded_rows=stats["total_padded_rows_forwarded"])
            if "sampling" in recipe:
                sources = composition(games)
                for key in ("rows", "policy_rows", "games"):
                    if sum(group[key] for group in sources.values()) != metrics[key]:
                        raise ValueError(f"source totals differ from the update: {key}")
                metrics.update(by_origin=sources, starts=games)
            else:
                metrics.update(sample_floor=[g["floor"] for g in games], sample_won=[g["won"] for g in games])
            plan = dict(request, rows=metrics["rows"], native_files=hashes)
            if metrics.get("kl_gate_triggered"):
                rejected = dict(plan=plan, metrics=metrics, reason="target_kl", updated=False)
                (folder / "rejected.json").write_text(json.dumps(rejected, allow_nan=False))
                unused = None
                if pending:
                    sample, collecting = pending
                    try:
                        (games, _, hashes, _), _, _ = collecting.result()
                        unused = dict(request=sample, games=games, native_files=hashes, updated=False)
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                        unused = dict(request=sample, updated=False, error=str(exc))
                    (ahead / "unused.json").write_text(json.dumps(unused, allow_nan=False))
                return dict(ok=False, steps=results, rejected=rejected, unused=unused)
            player.version += 1
            result = publish(folder, player, critic, training, vocab, plan, metrics)
            parent = result["checkpoint_sha256"]
            player.experiment = result["plan"]
            results.append(dict(directory=folder.name, **result))
            del pages, data
    return dict(ok=True, steps=results)
