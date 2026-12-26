"""Import RL6 AdamW groups, successful updates and EMA by canonical parameter order."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .schedule import Schedule, ScheduledUpdate, parameters


# Legacy Rl6MFast.parameter_groups saved numeric IDs only. Bind them to the
# newline-joined names in that exact order, even for same-shaped parameters.
_ORDER = "57861699f8f312738c0f73ee372f1c215c19cca78214d726df89840c18376b13"
_LOSS = dict(max_grad_norm=1., entropy_normalization="ln_k", ema_kl_coef=0.,
             clip=.2, clip_high=.26, target_kl=.03)
_SLOTS = ("step", "exp_avg", "exp_avg_sq")


def check_loss(config):
    from dataclasses import asdict
    from .objective import Loss
    if any(config[k] != v for k, v in {**_LOSS, **asdict(Loss())}.items()):
        raise ValueError("unsupported R20 loss configuration")


def _metadata(meta, actor, critic):
    step = meta["optimizer_step"]
    cooling = meta["cooling_state"]
    config = cooling["config"]
    if (meta["schema"] != "stpd/rl6-checkpoint-1" or meta["model_arch"] != "mfast_192"
            or type(step) is not int or step < 0 or meta["policy_version"] != step
            or cooling["optimizer_step"] != step or cooling["policy_version"] != step
            or cooling["warmup_anchor_step"] != 0 or cooling["cooling_fork_initialized"] is not False
            or cooling["head_lr_decoupled"] is not True or config["warmup_head"] is not False
            or config["ema_warmup"] is not True or config["decay_mode"] != "none"
            or config["decay_head"] is not False or config["weight_decay"] != 0):
        raise ValueError("unsupported R20 optimizer recipe or version")
    check_loss(config)
    schedule = Schedule(config["learning_rate"], config["head_lr"], config["warmup_steps"],
                        config["ema_decay"], meta["optimizer"]["param_groups"][0]["fused"])
    optimizer = schedule.optimizer(actor, critic)
    # The historical control branch did not use text or value_config_input.
    active = [*range(100), *range(123, 145)] if step else []
    expected = optimizer.state_dict()
    if step:
        expected["param_groups"][0]["lr"] = schedule.rate(step)
    expected["state"] = {
        str(i): {k: {"tensor": f"optimizer/{i}/{k}"} for k in _SLOTS} for i in active}
    # JSON stores beta pairs as arrays.
    for group in expected["param_groups"]:
        group["betas"] = list(group["betas"])
    if meta["optimizer"] != expected:
        raise ValueError("R20 AdamW groups or moment references differ")
    return step, active, schedule, optimizer


def restore_state(checkpoint: Path, actor, critic, *, retention=None) -> ScheduledUpdate:
    """Return AdamW with the next update's learning rates and the pre-update EMA."""
    named = dict(parameters(actor, critic))
    if hashlib.sha256("\n".join(named).encode()).hexdigest() != _ORDER:
        raise ValueError("incompatible R20 optimizer parameter order")
    tensors = load_file(checkpoint, device="cpu")
    try:
        meta = json.loads(tensors.pop("__meta__").numpy().tobytes())
        if retention is not None:
            # Pre-clock RL6 checkpoints had no discount. Raw starts may switch
            # objectives, but carrying optimizer history must keep the critic.
            saved = meta["metrics"].get("action_retention_1000", 1.)
            if type(saved) not in (int, float) or not 0 < saved <= 1 or saved != retention:
                raise ValueError("historical return recipe differs")
        step, active, schedule, optimizer = _metadata(meta, actor, critic)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("incomplete R20 optimizer metadata") from exc

    def take(key, shape):
        value = tensors.pop(key, None)
        if (value is None or value.shape != shape or value.dtype != torch.float32
                or not torch.isfinite(value).all()):
            raise ValueError(f"invalid R20 tensor {key}")
        return value

    ema = {}
    for i, (name, param) in enumerate(named.items()):
        if (param.device.type != "cpu" or param.dtype != torch.float32
                or not param.equal(take("model/" + name, param.shape))):
            raise ValueError(f"raw model differs from R20 checkpoint at {name}")
        ema[name] = take("ema/" + name, param.shape)
        if i in active:
            slots = {k: take(f"optimizer/{i}/{k}", () if k == "step" else param.shape)
                     for k in _SLOTS}
            if slots["step"].item() != step or (slots["exp_avg_sq"] < 0).any():
                raise ValueError(f"invalid R20 AdamW history for {name}")
            optimizer.state[param] = slots
    if tensors:
        raise ValueError(f"unexpected R20 tensor {next(iter(tensors))}")
    return ScheduledUpdate(optimizer, ema, step, schedule)
