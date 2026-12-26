"""Recompute a recorded, fresh-only R20 CPU update and quantify numerical drift.

A measurement, not a resumable publication. Historical two-chunk trials and
local complete native groups keep their original recipes and separate inputs.
"""
import json
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open

from spire.library import Library
from spire.players import load_policy
from spire.players.batch import pack, scores
from spire.players.actor import DenseBatch
from .critic import load_critic, predict
from .feed import read_batch
from .native import digest
from .objective import loss_terms
from .state import parameters


def _differences(actual, reference, prefix):
    expected = {k.removeprefix(prefix) for k in reference.keys() if k.startswith(prefix)}
    if not expected or actual.keys() != expected:
        raise ValueError(f"reference tensor set differs: {prefix}")
    exact, maximum, worst = 0, 0., None
    for name, value in actual.items():
        old = reference.get_tensor(prefix + name)
        if value.shape != old.shape or value.dtype != old.dtype:
            raise ValueError(f"incompatible reference: {prefix}{name}")
        delta = (old - value.detach()).abs()
        if not delta.isfinite().all():
            raise ValueError(f"nonfinite difference: {prefix}{name}")
        error = float(delta.max())
        exact += int(error == 0)
        if error > maximum:
            maximum, worst = error, name
    return dict(tensors=len(expected), equal=exact, max_abs=maximum, worst=worst)


def _pack(rows, shape):
    # Replay the original host's padded matrix so a different reduction
    # layout isn't confused with a change to the update.
    batch = pack([row.inputs for row in rows])
    fields = vars(batch).copy()
    for key, field in fields.items():
        if key.startswith("entity_") or key in ("scene_valid", "pos_mask"):
            width = shape[0]
        elif key.startswith("action_"):
            width = shape[1]
        else:
            continue
        if width < field.shape[1]:
            raise ValueError("logged batch shape too small")
        padding = (0, 0)*(field.ndim-2) + (0, width-field.shape[1])
        fill = -1 if key in ("action_src_idx", "action_dst_idx") else 0
        fields[key] = torch.nn.functional.pad(field, padding, value=fill)
    return DenseBatch(**fields)


def _step(actor, critic, state, sample, seed, shape):
    rows, targets = sample.rows, sample.targets
    count = int(targets.policy_mask.sum())
    if not count or len(rows) != 64 or targets.terminal.any():
        raise ValueError("expected two full nonterminal chunks with policy decisions")
    # R20 CPU trial runs one epoch, one rank, and a single 64-row
    # microbatch. Grouping shuffles by the *job-local* step (always 0).
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))
    rows = [rows[i] for i in order.tolist()]
    batch = _pack(rows, shape)
    optimizer = state.optimizer
    optimizer.zero_grad(set_to_none=True)
    output = predict(actor, critic, batch, retention=sample.provenance["retention"])
    # The shared fresh-policy check rejects log-ratios outside +/- 1e-4.
    # This is strictly inside the recorded clip interval and KL gate.
    loss, terms, _ = loss_terms(output, batch, rows, targets, order,
                                policy_count=count, terminal_count=0,
                                hp_count=int(targets.hp_valid.sum()))
    loss.backward()
    return dict(loss=loss.item(), value_loss=terms[1].item(), **state.apply(actor, critic))


@torch.inference_mode()
def _choices(rows, actor, original):
    inputs = [row.inputs for row in rows]
    actual, expected = scores(actor, inputs), scores(original, inputs)
    changed, maximum = [], 0.
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if int(a.argmax()) != int(b.argmax()):
            changed.append(i)
        maximum = max(maximum, float((a.softmax(0) - b.softmax(0)).abs().max()))
    return dict(rows=len(rows), multi=sum(x.numel() > 1 for x in expected),
                changed=changed, max_probability_error=maximum)


def reproduce(library: Library, name: str, *, expected_sha256: str):
    from .historical import check_loss, restore_state

    sample = read_batch(library, name, expected_sha256=expected_sha256, retention=.995, stop=2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "reference"
        library.restore(name, root, expected_sha256=expected_sha256,
                        files=("trial.json", "start/plan.json", "learner.json", "start/checkpoint.safetensors", "start/vocab.json",
                               "checkpoint.safetensors"))
        trial = json.loads((root / "trial.json").read_bytes())
        plan = root / "start/plan.json"
        if digest(plan) != sample.provenance["start_choice"]["plan_sha256"]:
            raise ValueError("plan differs from recorded choice")
        roles = json.loads(plan.read_bytes())["roles"]
        command, = [role["command"] for role in roles if role["role"] == "rl6-learner"]
        if command.count("--seed") != 1 or command[-1] == "--seed":
            raise ValueError("missing or ambiguous shuffle seed")
        seed = int(command[command.index("--seed")+1])
        run = json.loads((root / "learner.json").read_bytes())
        if (run["steps"] != 1 or run["world_size"] != 1 or run["ppo_epochs"] != 1
                or run["shm_microbatch_shapes"] != ["96x16"]
                or run["device"] != "cpu" or run["mode"] != "ppo" or run["grad_accum_steps"] != 1):
            raise ValueError("expected one CPU PPO update")
        checkpoint = root / "start/checkpoint.safetensors"
        final = root / "checkpoint.safetensors"
        reference = trial["final"]
        if (trial["trained_rows"] != 64 or trial["native"]["selected_chunks"] != 2
                or sample.provenance["behavior_retention"] != .995
                or digest(final) != reference["sha256"] or not reference["full"]):
            raise ValueError("expected the original 64-row CPU update and its full result")
        actor = load_policy(checkpoint, root / "start/vocab.json").actor
        critic = load_critic(checkpoint)
        state = restore_state(checkpoint, actor, critic)
        with safe_open(final, framework="pt") as saved:
            meta = json.loads(saved.get_tensor("__meta__").numpy().tobytes())
            if (meta["policy_version"] != state.step+1 or meta["optimizer_step"] != state.step+1
                    or meta["total_rows"] != (state.step+1)*64):
                raise ValueError("reference counters differ from recorded transition")
            config = meta["cooling_state"]["config"]
            check_loss(config)
            current = _step(actor, critic, state, sample, seed, (96, 16))
            metrics = {key: dict(actual=value, recorded=meta["metrics"][key],
                                 abs_error=abs(value-meta["metrics"][key]))
                       for key, value in current.items()}
            moments = {f"{i}/{key}": v for i, fields in state.optimizer.state_dict()["state"].items()
                       for key, v in fields.items()}
            differences = dict(model=_differences(dict(parameters(actor, critic)), saved, "model/"),
                               ema=_differences(state.ema, saved, "ema/"),
                               optimizer=_differences(moments, saved, "optimizer/"))
            recorded = load_policy(final, root / "start/vocab.json").actor
            choices = _choices(sample.rows, actor, recorded)
            return dict(choices=choices, batch=sample.summary(), shuffle_seed=seed, result_sha256=reference["sha256"],
                        step=state.step, metrics=metrics, differences=differences,
                        exact=all(v["max_abs"] == 0 for v in differences.values()))


def reproduce_group(library, step: Path, *, parent: Path | None = None, pin=None):
    """Run the same update from sealed rows. Never re-sample or publish."""
    from spire.records.evidence import _expect, _load
    from spire.selection import local_player
    from .gateway import inspect_group, learn_group
    from .online import _start
    from .schedule import Schedule
    from .state import METHOD, MODEL, STATE, VOCAB, same_request, save, training_state

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference, identity = local_player(step, root / "reference", checkpoint_pin=pin)
        plan = reference.experiment
        _expect(plan, method=METHOD, step=reference.version, threads=torch.get_num_threads(),
                torch=str(torch.__version__))
        recipe = plan["recipe"]
        _expect(recipe, gateway=True, budget=8192, temperature=1)
        origin = recipe["origin"]
        imported = origin["mode"] == "carry"
        first = origin["version"] + 1 if imported else 1
        if (parent is None) != (reference.version == first):
            raise ValueError("provide --parent only after the first local update, using the exact prior step")
        if digest(step / STATE) != plan["optimizer_sha256"]:
            raise ValueError("stored optimizer differs from recorded result")
        request = _load((step / "request.json").read_bytes())
        generated = ("native_files", "rows", "optimizer_sha256")
        original = {k: v for k, v in plan.items() if k not in generated}
        if not same_request(request, original):
            raise ValueError("training request differs from the checkpoint")
        start = root / "start"
        retention = recipe["action_retention_1000"]
        source = scratch = pin_start = carry = schedule = None
        if parent is None:
            pin_start = origin["set_sha256"]
            if imported:
                carry = origin["name"]
            else:
                source, scratch = origin.get("name"), origin.get("vocabulary_source")
                if "schedule" in recipe:
                    schedule = Schedule(**recipe["schedule"])
        player, critic, actual, previous, carried = _start(
            library, start, source, scratch, pin_start, parent, plan["parent_sha256"] if parent else None,
            None if parent or imported else retention, None if parent else recipe["rng_seed"],
            carry=carry, schedule=schedule)
        if not parent:
            for key in ("sampling", "learners", "learner_device", "pipeline", "loss", "cpu_dispatch"):
                if key in recipe:
                    actual[key] = recipe[key]
            actual.update(parallel=recipe["parallel"], gateway=True, gateway_sha256=recipe["gateway_sha256"])
        if (player.version != reference.version-1 or previous != plan["parent_sha256"]
                or not same_request(actual, recipe) or player.vocab.digest != plan["vocab_digest"]):
            raise ValueError("mismatched initial model or recipe")
        training = training_state(player, critic, recipe, resume=parent, host=plan["host"],
                                  host_pin=plan["host_pin"], checkpoint=start / MODEL, carried=carried)
        _expect(plan, sampling_seed=torch.randint(2**63-1, (), generator=training.rng).item())
        games, pages, _, _ = inspect_group(step / "game", request, plan["native_files"])
        metrics = learn_group(step / "game", request, plan["native_files"], player, critic, training, pages)
        if metrics.get("kl_gate_triggered"):
            raise ValueError("recorded step should have been rejected by KL gate")
        _expect(plan, rows=metrics["rows"])
        player.version += 1
        out = root / "replay"
        out.mkdir()
        replay = save(out, player, critic, training, start / VOCAB, plan, metrics)
        matched = {key: digest(out / key) == digest(step / key) for key in (MODEL, STATE, VOCAB)}
        with safe_open(step / MODEL, framework="pt") as stored:
            weights = dict(player.actor.state_dict())
            weights.update({"outcome_hp." + k: v for k, v in critic.state_dict().items()})
            deltas = _differences(weights, stored, "model/")
        return dict(ok=all(matched.values()), step=player.version, games=games,
                    source_sha256=identity["checkpoint_sha256"], replay_sha256=replay["checkpoint_sha256"],
                    matched=matched, parameters=deltas, metrics=metrics)
