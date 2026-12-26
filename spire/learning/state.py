"""Independent local AdamW run. Only a completed game is a resume boundary."""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import torch
from safetensors.torch import save_file, load_file

from spire.p1 import schema
from spire.players import load_policy
from spire.selection import MODEL_FILES
from .native import digest
from .schedule import Schedule, ScheduledUpdate, parameters

MODEL, VOCAB = MODEL_FILES
STATE = 'optimizer.safetensors'
METHOD = "mfast-local-game-1"


def same_request(request, recorded):
    """Both documents come from the same JSON request. Keep nested types, including bool."""
    return json.dumps(request, sort_keys=True) == json.dumps(recorded, sort_keys=True)


@dataclass
class Training:
    optimizer: torch.optim.AdamW
    rng: torch.Generator
    host_pin: str | None
    scheduled: ScheduledUpdate | None


def save(root, player, critic, training, vocab, plan, metrics):
    optimizer, rng, scheduled = training.optimizer, training.rng, training.scheduled
    state = {"generator": rng.get_state()}
    for name, parameter in parameters(player.actor, critic):
        # Unseen text and other unused branches have no Adam history yet.
        for field, tensor in optimizer.state.get(parameter, {}).items():
            if not tensor.isfinite().all():
                raise ValueError("invalid optimizer state")
            state[name + "/" + field] = tensor
    save_file(state, root / STATE)
    plan = dict(plan, optimizer_sha256=digest(root / STATE))
    meta = dict(schema="stpd/rl6-checkpoint-1", model_arch="mfast_192",
                schema_hash_u64=schema.SCHEMA_HASH_U64, encoder_sha_u64=schema.ENCODER_SHA_U64,
                vocab_digest=player.vocab.digest, policy_version=player.version,
                weights_only=scheduled is None, experiment=plan)
    weights = {"model/" + k: v for k, v in player.actor.state_dict().items()}
    weights.update({"model/outcome_hp." + k: v for k, v in critic.state_dict().items()})
    if scheduled is not None:
        if scheduled.step != player.version or scheduled.optimizer is not optimizer:
            raise ValueError("scheduled update differs from publication")
        weights.update({"ema/" + k: v for k, v in scheduled.ema.items()})
    if not all(t.isfinite().all() for t in weights.values()):
        raise ValueError("invalid updated weights")
    weights["__meta__"] = torch.tensor(list(json.dumps(meta, sort_keys=True, allow_nan=False).encode()),
                                     dtype=torch.uint8)
    save_file(weights, root / MODEL)
    shutil.copyfile(vocab, root / VOCAB)
    if digest(root / VOCAB) != plan["vocab_sha256"]:
        raise ValueError("training vocabulary changed")
    loaded = load_policy(root / MODEL, root / VOCAB)
    if loaded.experiment != plan or loaded.version != player.version:
        raise ValueError("published actor mismatch")
    result = dict(plan=plan, policy_version=player.version,
                  checkpoint_sha256=digest(root / MODEL), metrics=metrics)
    # Publish the result last. A partial directory never authorizes a resume.
    with (root / "result.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    return result


def recover(root: Path, player, critic, optimizer, rng):
    plan = player.experiment
    if (not plan or plan.get("method") != METHOD or plan["step"] != player.version
            or plan["torch"] != torch.__version__ or plan["threads"] != torch.get_num_threads()
            or digest(root / STATE) != plan["optimizer_sha256"]):
        raise ValueError("incompatible local training state")
    tensors = load_file(root / STATE)
    rng.set_state(tensors.pop("generator"))
    seen = False
    for name, parameter in parameters(player.actor, critic):
        key = name + "/"
        if "schedule" in plan["recipe"]:
            active = not name.startswith(("text_", "outcome_hp.value_config_input."))
            if active != (key + "step" in tensors):
                raise ValueError(f"unexpected Adam history for {name}")
        if key + "step" not in tensors:
            continue
        current = {}
        for field in ("step", "exp_avg", "exp_avg_sq"):
            tensor = tensors.pop(key + field)
            if tensor.dtype != parameter.dtype or not tensor.isfinite().all():
                raise ValueError("invalid Adam state")
            if field == "step":
                if tensor.ndim or not 1 <= tensor.item() <= player.version or tensor.item() % 1:
                    raise ValueError("invalid Adam step")
                if "schedule" in plan["recipe"] and tensor.item() != player.version:
                    raise ValueError("Adam and schedule steps differ")
                seen |= tensor.item() == player.version
            elif tensor.shape != parameter.shape or (field == "exp_avg_sq" and tensor.min() < 0):
                raise ValueError("invalid Adam moment")
            current[field] = tensor
        optimizer.state[parameter] = current
    if tensors or not seen:
        raise ValueError("unmatched or incomplete optimizer")


def _resume_ema(path, actor, critic):
    from safetensors import safe_open

    result = {}
    with safe_open(path, framework="pt") as tensors:
        for name, param in parameters(actor, critic):
            value = tensors.get_tensor("ema/" + name)
            if value.shape != param.shape or value.dtype != param.dtype or not value.isfinite().all():
                raise ValueError(f"bad EMA tensor {name}")
            result[name] = value
        if {k[4:] for k in tensors.keys() if k.startswith("ema/")} != result.keys():
            raise ValueError("unexpected EMA parameters")
    return result


def training_state(model, critic, recipe, *, resume=None, host, host_pin=None,
                   checkpoint=None, carried=None):
    """Bind the learner, sampler and original host before any game request."""
    rng = torch.Generator().manual_seed(recipe["rng_seed"])
    if "cpu_dispatch" in recipe and (not recipe.get("gateway") or recipe["cpu_dispatch"] != "eager"):
        raise ValueError("unknown native CPU dispatch")
    if "loss" in recipe:
        from .objective import Loss
        coefficients = Loss.from_recipe(recipe)
        if not recipe.get("gateway"):
            raise ValueError("custom loss requires the native gateway")
        if recipe["origin"]["mode"] == "carry" and coefficients != Loss():
            raise ValueError("imported optimizer requires its original loss")
    if "pipeline" in recipe:
        from .pipeline import settings
        if not recipe.get("gateway") or settings(**recipe["pipeline"]) != recipe["pipeline"]:
            raise ValueError("invalid native pipeline settings")
    if "learner_device" in recipe:
        from .multibatch import device_for
        if not recipe.get("gateway"):
            raise ValueError("learner device requires the native gateway")
        device_for(recipe, require_available=False)
    if "learners" in recipe:
        from .distributed import check_workers
        if not recipe.get("gateway"):
            raise ValueError("learner grouping requires the native gateway")
        check_workers(recipe["learners"])
    scheduled = None
    if "schedule" in recipe:
        schedule = Schedule(**recipe["schedule"])
        if not recipe.get("gateway"):
            raise ValueError("scheduled updates require the native gateway")
        if carried is not None:
            if resume or carried.step != model.version or schedule != carried.schedule:
                raise ValueError("incompatible imported update")
            scheduled = carried
        else:
            if resume is not None:
                ema = _resume_ema(checkpoint, model.actor, critic)
            else:
                if model.version != 0:
                    raise ValueError("missing imported update")
                ema = {k: p.detach().clone() for k, p in parameters(model.actor, critic)}
            scheduled = ScheduledUpdate(schedule.optimizer(model.actor, critic), ema, model.version, schedule)
        optimizer = scheduled.optimizer
    else:
        optimizer = torch.optim.AdamW([dict(params=model.actor.parameters(), lr=recipe["actor_lr"]),
                                       dict(params=critic.parameters(), lr=recipe["critic_lr"])],
                                      weight_decay=0., foreach=False)
    if resume is not None:
        recover(resume, model, critic, optimizer, rng)
        original = model.experiment
        if original["host"] != host or host_pin not in (None, original["host_pin"]):
            raise ValueError("resume requires the original host")
        host_pin = original["host_pin"]
    return Training(optimizer, rng, host_pin, scheduled)
