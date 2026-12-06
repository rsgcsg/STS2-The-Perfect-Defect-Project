"""Public P1 trajectory v1, independent of a future RL learner or sampler.

The current producer is deterministic M-std: probability one for its argmax,
no temperature, and no value head. Missing model outputs remain explicit nulls.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, NoReturn, cast

from sts2_platform_evidence import AgentSessionRunEvidence, read_global_artifact

from spireagent.json_boundary import BoundaryError, json_bytes

from .sampling import distribution

LEGACY_SCHEMA = "stpd/p1-trajectory-1"
SCHEMA = "stpd/p1-trajectory-2"
MAX_EPISODE_BYTES = 256 * 1024**2
IDENTITY_FIELDS = {"producer", "host_pin", "runtime_pin", "model_artifact_id", "model_sha256",
                   "input_spec", "seed", "ascension", "character", "initial_progress_sha256",
                   "retention", "behavior_policy"}


def reject(reason: str) -> NoReturn:
    raise BoundaryError("trajectory", reason)


def _finite(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def softmax(scores: list[float]) -> list[float]:
    if not scores or not all(_finite(v) for v in scores):
        reject("invalid_scores")
    weights = [math.exp(v - max(scores)) for v in scores]
    total = sum(weights)
    return [v / total for v in weights]


def validate_behavior(behavior: dict[str, Any], count: int, selected: int) -> None:
    """Check recorded probabilities; this function never chooses an action."""
    probabilities = behavior.get("probabilities")
    raw = behavior.get("model_probabilities")
    if (type(count) is not int or count < 1 or type(selected) is not int
            or not 0 <= selected < count):
        reject("invalid_selection")
    for vector in (probabilities, raw):
        if (not isinstance(vector, list) or len(vector) != count
                or not all(_finite(v) and 0 <= v <= 1 for v in vector)
                or not math.isclose(sum(vector), 1, abs_tol=1e-7)):
            reject("invalid_probabilities")
    probabilities = cast(list[float], probabilities)
    raw = cast(list[float], raw)
    if behavior.get("model_logits") is not None:
        derived = softmax(behavior["model_logits"])
        if len(derived) != count or any(not math.isclose(a, b, abs_tol=1e-7)
                                        for a, b in zip(derived, raw, strict=True)):
            reject("model_probability_mismatch")
    if behavior.get("mode") == "argmax":
        if behavior.get("temperature") is not None or behavior.get("uniform_mix") != 0:
            reject("argmax_is_not_sampling")
        expected = [float(i == selected) for i in range(count)]
        if selected != max(range(count), key=raw.__getitem__):
            reject("argmax_selection_changed")
    elif behavior.get("mode") == "temperature_uniform":
        temperature: Any = behavior.get("temperature")
        mix: Any = behavior.get("uniform_mix")
        if (not _finite(temperature) or not 1 <= temperature <= 1.3
                or not _finite(mix) or not 0 <= mix <= 1):
            reject("invalid_sampling_parameters")
        temperature, mix = cast(float, temperature), cast(float, mix)
        weights = [p ** (1 / temperature) for p in raw]
        expected = [(1 - mix) * w / sum(weights) + mix / count for w in weights]
    else:
        reject("unsupported_behavior")
        return
    if (any(not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-9)
            for a, b in zip(probabilities, expected, strict=True))
            or not _finite(behavior.get("selected_probability"))
            or not math.isclose(behavior["selected_probability"], probabilities[selected],
                                rel_tol=1e-7, abs_tol=1e-9)
            or probabilities[selected] <= 0):
        reject("behavior_probability_mismatch")


def _optional_public_object(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        reject("invalid_boss_witness_source")
    return value


def _boss_slot_key(value: object) -> object | None:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        if text.casefold() in {"second", "second_boss"}:
            return 1
        return text
    return None


def _boss_witness_identity(witness: dict[str, Any]) -> tuple[str, object, object] | None:
    """Public Boss identity inside one act: ``(kind, key, slot)``.

    Each witness occupies one Boss slot.  A named Boss keeps its explicit
    ``boss_slot``/``order_index`` (default 0; ``is_second_boss`` implies 1);
    an anonymous witness without an explicit slot is slot 0.  A named Boss's
    slot may live in the private ``_boss_slot`` field: the public witness shape
    of earlier trajectories omitted it and must keep validating byte for byte.
    """
    slot: object | None = witness.get("_boss_slot")
    if slot is None:
        for field in ("boss_slot", "order_index", "slot"):
            if field in witness:
                slot = _boss_slot_key(witness.get(field))
                if slot is not None:
                    break
    if slot is None and witness.get("second_boss") is True:
        slot = 1
    if slot is None:
        slot = 0
    boss_id = witness.get("boss_id")
    if isinstance(boss_id, str) and boss_id:
        return "named", boss_id, slot
    return "slot", slot, slot


def _record_boss_witness(witnesses: list[dict[str, Any]], *, act: int, boss_id: str,
                         kind: str, observation_index: int,
                         next_act: int | None = None, second_boss: bool = False,
                         boss_slot: object | None = None) -> None:
    witness: dict[str, Any] = {"kind": kind, "act": act,
                               "observation_index": observation_index}
    if boss_id:
        witness["boss_id"] = boss_id
        # The old public witness for a named Boss did not carry its slot.  Keep
        # the exact historical JSON shape and dedupe on a private field instead.
        if boss_slot is not None or second_boss:
            witness["_boss_slot"] = boss_slot if boss_slot is not None else 1
    elif boss_slot is not None:
        witness["boss_slot"] = boss_slot
    elif second_boss:
        witness["second_boss"] = True
    if kind == "public_act_advance":
        witness["next_act"] = next_act
    witnesses.append(witness)


def _deduplicate_boss_witnesses(
        witnesses: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int]]:
    """Drop duplicate/absorbed witnesses; return kept witnesses and their acts.

    A named Boss owns its slot inside the act, so an anonymous witness for that
    same slot is the same clear.  Anonymous rewards default to slot 0 and a
    second anonymous Boss marked ``second_boss``/``boss_slot`` is a distinct
    clear; a repeat copy of one witness adds no progress.
    """
    named_by_act: dict[int, dict[object, object]] = {}
    slots_by_act: dict[int, set[object]] = {}
    for witness in witnesses:
        act = witness["act"]
        identity = _boss_witness_identity(witness)
        if identity is None:
            continue
        kind, key, slot = identity
        if kind == "named":
            named_by_act.setdefault(act, {}).setdefault(key, slot)
        else:
            slots_by_act.setdefault(act, set()).add(key)
    keep: dict[int, set[tuple[str, object]]] = {}
    for act in set(named_by_act) | set(slots_by_act):
        named = named_by_act.get(act, {})
        named_slots = set(named.values())
        kept = {("named", key) for key in named}
        kept |= {("slot", slot) for slot in slots_by_act.get(act, set())
                 if slot not in named_slots}
        keep[act] = kept
    emitted: list[dict[str, Any]] = []
    seen: set[tuple[int, str, object]] = set()
    for witness in witnesses:
        act = witness["act"]
        identity = _boss_witness_identity(witness)
        if identity is None:
            continue
        kind, value, _slot = identity
        key = (kind, value)
        if key not in keep.get(act, set()):
            continue
        seen_key = (act, kind, value)
        if seen_key in seen:
            continue
        seen.add(seen_key)
        # ``_boss_slot`` is dedupe metadata only; the public witness JSON keeps
        # the historical shape so already stored trajectories still validate.
        witness.pop("_boss_slot", None)
        emitted.append(witness)
    return emitted, sorted(act for act, keys in keep.items() if keys)


def boss_clearance(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Count only public consecutive-act advances or completed Boss rewards.

    Witnesses are deduplicated per act: a named Boss absorbs the anonymous
    act-advance witness for that act, anonymous Boss rewards occupy distinct
    slots (0 by default, ``is_second_boss``/``boss_slot`` for the second Boss),
    and repeated copies of one witness add no progress.  The count is exactly
    the number of confirmed public Bosses.
    """
    witnesses: list[dict[str, Any]] = []
    previous = None
    for item in observations:
        if not isinstance(item, dict) or type(item.get("index")) is not int:
            reject("invalid_boss_witness_source")
        observation = _optional_public_object(item.get("observation"))
        run_part = _optional_public_object(observation.get("run"))
        run = _optional_public_object(run_part.get("content"))
        act = run.get("act")
        if type(act) is not int or act < 1:
            continue
        scene = _optional_public_object(observation.get("scene"))
        content = _optional_public_object(scene.get("content"))
        surface = _optional_public_object(content.get("surface"))
        boss_id = surface.get("boss_id")
        if not isinstance(boss_id, str) or not boss_id:
            boss_id = ""
        second_boss = (surface.get("is_second_boss") is True
                       or surface.get("second_boss") is True)
        boss_slot = surface.get("boss_slot")
        if boss_slot is None:
            boss_slot = surface.get("order_index")
        if previous is not None and act == previous + 1 and not any(
                witness["act"] == previous for witness in witnesses):
            _record_boss_witness(witnesses, act=previous, boss_id="",
                                 kind="public_act_advance",
                                 observation_index=item["index"], next_act=act)
        if (scene.get("native_kind") == "reward_completion"
                and surface.get("is_boss") is True):
            _record_boss_witness(witnesses, act=act, boss_id=boss_id,
                                 kind="completed_boss_reward",
                                 observation_index=item["index"],
                                 second_boss=second_boss, boss_slot=boss_slot)
        previous = act
    emitted, acts = _deduplicate_boss_witnesses(witnesses)
    return {"count": len(emitted) if emitted else None,
            "cleared_acts": acts, "witnesses": emitted}


def trajectory_score_eligible(identity: dict[str, Any]) -> bool:
    retention = identity.get("retention") or {}
    return (retention.get("schema") == "spireagent/managed-retention-v2"
            and retention.get("tier") == "trajectory"
            and retention.get("purpose") == "evaluation"
            and retention.get("score_eligible") is True)


def extract_trajectory(verified: AgentSessionRunEvidence, *, identity: dict[str, Any],
                       outcome: dict[str, Any], status: str, reason: str | None,
                       max_floor: int | None) -> dict[str, Any]:
    """Project only the already typed-verified original; never query a live Host."""
    if verified.agent_manifest.get("adapter", {}).get("id") != "stpd-p1-mstd-agent":
        reject("unsupported_trajectory_producer")
    root = verified.directory
    inputs: dict[str, int] = {}
    observations: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    directive = None
    results = {}
    for line in (root / "events.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        payload, kind = event["payload"], event["kind"]
        if kind == "global_input":
            value = json.loads(read_global_artifact(root, payload["artifact"]))
            observation = value["observation"]
            if observation["catalog"] != value["catalog"]:
                reject("incomplete_catalog")
            inputs[payload["acquisition_id"]] = len(observations)
            observations.append({"index": len(observations), "event_sequence": event["sequence"],
                "acquisition_id": payload["acquisition_id"],
                "source_ordinal": payload["source_ordinal"],
                "occurrence": payload["occurrence"], "consumption_unit": value["consumption_unit"],
                "input_spec": value["input_spec"], "observation": observation,
                "combat": observation.get("combat"), "scene": observation.get("scene")})
        elif kind == "agent_directive":
            directive = payload["output"]["directive"]
        elif kind == "global_choice":
            if (directive is None or directive["type"] != "act"
                    or directive["basis_acquisition_id"] != payload["acquisition_id"]
                    or directive["selection"]["action_id"] != payload["choice_id"]):
                reject("choice_without_original_directive")
            index = inputs[payload["acquisition_id"]]
            catalog = observations[index]["observation"]["catalog"]
            selected = [i for i, c in enumerate(catalog) if c["choice_id"] == payload["choice_id"]]
            scores = directive.get("scores", {}).get("values")
            if len(selected) != 1 or not isinstance(scores, list) or len(scores) != len(catalog):
                reject("complete_original_scores_required")
            policy = identity["behavior_policy"]
            if policy.get("mode") == "temperature_uniform":
                # The sampler drew from exactly this function of the recorded logits.
                probabilities, sampled = distribution(scores, policy["temperature"],
                                                      policy["uniform_mix"])
                behavior = {"mode": policy["mode"], "temperature": policy["temperature"],
                    "uniform_mix": policy["uniform_mix"], "probabilities": sampled,
                    "selected_probability": sampled[selected[0]],
                    "model_probabilities": probabilities,
                    "model_probability_source": "softmax_of_recorded_logits",
                    "model_logits": scores}
            else:
                probabilities = softmax(scores)
                behavior = {"mode": "argmax", "temperature": None, "uniform_mix": 0,
                    "probabilities": [float(i == selected[0]) for i in range(len(catalog))],
                    "selected_probability": 1.0, "model_probabilities": probabilities,
                    "model_probability_source": "softmax_of_recorded_logits",
                    "model_logits": scores}
            validate_behavior(behavior, len(catalog), selected[0])
            steps.append({"index": len(steps), "observation_index": index,
                "acquisition_id": payload["acquisition_id"], "event_sequence": event["sequence"],
                "action_id": payload["choice_id"], "action_index": selected[0],
                "behavior": behavior,
                "generated_at": datetime.fromisoformat(
                    event["recorded_at"].replace("Z", "+00:00")).timestamp(),
                "state_value": None, "action_values": None,
                "value_status": "model_has_no_value_head"})
        elif kind == "global_result":
            results[payload["acquisition_id"]] = payload
    for i, step in enumerate(steps):
        after = (steps[i + 1]["observation_index"] if i + 1 < len(steps)
                 else len(observations) - 1)
        step["next_step_index"] = i + 1 if i + 1 < len(steps) else None
        step["next_observation_index"] = after if after > step["observation_index"] else None
        step["delivery"] = results.get(step["acquisition_id"])
    spans = []
    active = None
    for item in observations:
        fighting = (item["combat"] or {}).get("availability") == "available"
        if fighting and active is None:
            active = {"start_observation_index": item["index"], "end_observation_index": None}
            spans.append(active)
        elif not fighting and active is not None:
            active["end_observation_index"] = item["index"]
            active = None
    value = {"schema": SCHEMA, "run_id": verified.manifest["run_id"],
        "identity": identity, "original_content_id": verified.content_id,
        "observations": observations, "steps": steps, "combat_spans": spans,
        "outcome": {"status": status, "reason": reason, "unknown": status == "unknown",
                    "terminal": outcome.get("terminal_observation"),
                    "max_observed_floor": max_floor,
                    "boss_clearance": boss_clearance(observations)},
        "rl_ready": False, "rl_unavailable_reason": (
            "no_value_head" if identity["behavior_policy"].get("mode") == "temperature_uniform"
            else "argmax_and_no_value_head"),
        "score_eligible": trajectory_score_eligible(identity)}
    validate_trajectory(value)
    return value


def validate_trajectory(value: dict[str, Any]) -> None:
    if (value.get("schema") not in {LEGACY_SCHEMA, SCHEMA}
            or not isinstance(value.get("identity"), dict)
            or not set(value["identity"]) >= IDENTITY_FIELDS
            or not isinstance(value.get("observations"), list)
            or not isinstance(value.get("steps"), list)
            or len(json_bytes(value)) > MAX_EPISODE_BYTES):
        reject("invalid_trajectory")
    expected_eligible = (value.get("schema") == SCHEMA
                         and trajectory_score_eligible(value["identity"]))
    if value.get("score_eligible") is not expected_eligible:
        reject("invalid_score_intent")
    observations, steps = value["observations"], value["steps"]
    if (value["schema"] == SCHEMA
            and json_bytes(value.get("outcome", {}).get("boss_clearance"))
            != json_bytes(boss_clearance(observations))):
        reject("boss_clearance_witness_mismatch")
    for i, item in enumerate(observations):
        if (item.get("index") != i
                or item.get("input_spec") != value["identity"]["input_spec"]
                or not isinstance(item.get("observation", {}).get("catalog"), list)):
            reject("invalid_observation_sequence")
    outcome = value.get("outcome", {})
    if (outcome.get("status") not in {"finished", "censored", "unknown"}
            or outcome.get("unknown") is not (outcome.get("status") == "unknown")
            or outcome.get("status") == "unknown" and not outcome.get("reason")):
        reject("invalid_outcome")
    previous = -1
    for i, step in enumerate(steps):
        index = step.get("observation_index")
        if (step.get("index") != i or type(index) is not int
                or not previous <= index < len(observations)):
            reject("invalid_step_sequence")
        catalog = observations[index]["observation"]["catalog"]
        selected = step.get("action_index")
        if (type(selected) is not int or not 0 <= selected < len(catalog)
                or catalog[selected]["choice_id"] != step.get("action_id")):
            reject("invalid_action")
        validate_behavior(step["behavior"], len(catalog), selected)
        if any(step["behavior"].get(key) != value["identity"]["behavior_policy"].get(key)
               for key in ("mode", "temperature", "uniform_mix")):
            reject("episode_behavior_policy_changed")
        for scores in ([step.get("state_value")] if step.get("state_value") is not None else [],
                       step.get("action_values") or []):
            if not all(_finite(v) for v in scores):
                reject("invalid_value")
        if step.get("action_values") is not None and len(step["action_values"]) != len(catalog):
            reject("incomplete_action_values")
        next_step = i + 1 if i + 1 < len(steps) else None
        next_observation = step.get("next_observation_index")
        if (step.get("next_step_index") != next_step
                or next_observation is not None and (type(next_observation) is not int
                    or not index < next_observation < len(observations))
                or next_step is not None and next_observation != steps[i + 1]["observation_index"]):
            reject("broken_successor_link")
        if value.get("rl_ready") is True and (step["behavior"]["mode"] != "temperature_uniform"
                or step.get("state_value") is None):
            reject("missing_rl_outputs")
        previous = index
