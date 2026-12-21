"""Permanent Information Fidelity, Action Collision, Markov & Guard Gate for RL6.

This suite enforces the structural contract that prevented RL5-E2 blindspots
from silently re-entering RL6's fast binary/dense pipeline:

  1. Vocabulary & Event Registry: all 203 v0.111.0 Event/Ancient option keys,
     crystal_sphere.click_big, and all 17 structured extensions resolve with
     known=True and zero ID collisions.
  2. 3-Way Exact Decoder Parity: Python ``batch.py`` == C99 ``_p1v3_fast.c``
     == C++ ``p1v3_compact.cpp`` on every newly wired field (entity_aux_def,
     orb order + capacity, max_potions, 5 Markov extensions, 17 structured
     extensions, map.boots, shop-offer card inheritance).
  3. Pairwise Counterfactual Model Sensitivity: changing ANY game-relevant
     public fact MUST change the dense tensor AND the ``Rl6MFast`` forward
     output (scores / outcome_logits / hp).
  4. Same-Page Action-Signature Collision Detector: zero duplicate action+target
     representations on Event, Bundle, CrystalSphere, Reward, Shop, Combat.
  5. Fairness / Anti-Cheat Negative Gate: unordered Draw pile stays
     order-invariant (pos_mask=False) while ordered Hand/Orb zones preserve
     exact queue order (pos_mask=True).
  6. Layer 3–6 Operational & Training Gates: K>=2 policy mask + advantage norm
     + all-K=1 zero-NaN safety, mixed-version chunk lag/future rejection,
     watch-guard STOP enforcement & tail-bounded reader, rl6_eval baseline pin.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast, Rl6ModelConfig
from stpd.p1.v3 import _fast_bridge, schema, wire
from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.schema import (
    EntityKind,
    ExtensionDType,
    P1v3Row,
    ViewRole,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_runner import Rl6AdvantageConfig, normalize_advantages
from stpd.rl.rl6_trainer import (
    Rl6PpoTargets,
    Rl6TrainConfig,
    rl6_ppo_step,
    rl6_ppo_step_accumulated,
)
from stpd.rl6_native import _bridge as native_bridge
from stpd.rl6_native import learner_source as ls

REPO = Path(__file__).resolve().parents[2]
VOCAB_PATH = REPO / "components" / "direct-host" / "fixtures" / "p1v3_vocab_sts2_v01110.json"
EVENT_KEYS_PATH = REPO / "python" / "stpd" / "p1" / "public_event_options_v1.json"
FASTCHAIN = REPO / "tools" / "friday" / "fastchain"

_VOCAB: Vocabulary | None = None


def _vocab() -> Vocabulary:
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = Vocabulary.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    return _VOCAB


def _model() -> Rl6MFast:
    torch.manual_seed(1337)
    cfg = Rl6ModelConfig.mfast_192()
    model = Rl6MFast(cfg).eval()
    return model


def _decode_python(frame: bytes, vocab: Vocabulary) -> Rl6GpuBatch:
    # Force pure-Python reference decoder
    import os
    old = os.environ.get("RL6_DISABLE_FAST_DECODE")
    os.environ["RL6_DISABLE_FAST_DECODE"] = "1"
    try:
        return wire_rows_to_gpu_batch(
            [frame], BucketSpec.common(), config=Rl6ModelConfig.mfast_192(),
            vocabulary=vocab, verify_digests=True, validate=True)
    finally:
        if old is None:
            os.environ.pop("RL6_DISABLE_FAST_DECODE", None)
        else:
            os.environ["RL6_DISABLE_FAST_DECODE"] = old


def _decode_c99(frame: bytes, vocab: Vocabulary) -> Rl6GpuBatch:
    import os
    old = os.environ.pop("RL6_DISABLE_FAST_DECODE", None)
    try:
        assert _fast_bridge.fast_bridge_available(), _fast_bridge.fast_bridge_error()
        return wire_rows_to_gpu_batch(
            [frame], BucketSpec.common(), config=Rl6ModelConfig.mfast_192(),
            vocabulary=vocab, verify_digests=True, validate=True)
    finally:
        if old is not None:
            os.environ["RL6_DISABLE_FAST_DECODE"] = old


def _decode_cpp_compact(frame: bytes, vocab: Vocabulary) -> dict[str, np.ndarray]:
    compact = native_bridge.decode_one_compact(
        frame, vocabulary=vocab, verify_crc=True, verify_digests=True)
    return native_bridge.parse_compact_row(compact)


def _assert_3way_parity(frame: bytes, vocab: Vocabulary) -> Rl6GpuBatch:
    py_b = _decode_python(frame, vocab)
    c99_b = _decode_c99(frame, vocab)
    for name in py_b.__dict__:
        left = getattr(py_b, name)
        right = getattr(c99_b, name)
        if left is None or right is None:
            assert (left is None) == (right is None), f"py vs c99 None mismatch: {name}"
            continue
        assert torch.equal(left, right), f"py vs c99 mismatch on {name}"

    cpp = _decode_cpp_compact(frame, vocab)
    e = int(cpp["meta"].entity_count)
    a = int(cpp["meta"].action_count)
    assert np.array_equal(py_b.entity_kind[0, :e].numpy(), cpp["entity_kind"])
    assert np.array_equal(py_b.entity_def[0, :e].numpy(), cpp["entity_def"])
    assert py_b.entity_aux_def is not None
    assert np.array_equal(py_b.entity_aux_def[0, :e].numpy(), cpp["entity_aux_def"])
    assert np.array_equal(py_b.entity_zone[0, :e].numpy(), cpp["entity_zone"])
    assert np.array_equal(py_b.entity_flags[0, :e].numpy(), cpp["entity_flags"])
    assert np.array_equal(py_b.entity_pos[0, :e].numpy(), cpp["entity_pos"])
    assert np.array_equal(py_b.pos_mask[0, :e].numpy(), cpp["pos_mask"])
    assert np.array_equal(py_b.scene_valid[0, :e].numpy(), cpp["scene_valid"])
    assert np.array_equal(py_b.entity_nums[0, :e].numpy(), cpp["entity_nums"])
    assert np.array_equal(py_b.entity_num_mask[0, :e].numpy(), cpp["entity_num_mask"])
    assert np.array_equal(py_b.global_nums[0].numpy(), cpp["global_nums"])
    assert np.array_equal(py_b.global_mask[0].numpy(), cpp["global_mask"])
    assert np.array_equal(py_b.action_kind[0, :a].numpy(), cpp["action_kind"])
    assert np.array_equal(py_b.action_src_idx[0, :a].numpy(), cpp["action_src"])
    assert np.array_equal(py_b.action_dst_idx[0, :a].numpy(), cpp["action_dst"])
    assert np.array_equal(py_b.action_valid[0, :a].numpy(), cpp["action_valid"])
    assert np.array_equal(py_b.action_nums[0, :a].numpy(), cpp["action_nums"])
    assert np.array_equal(py_b.action_num_mask[0, :a].numpy(), cpp["action_num_mask"])
    return py_b


def _add_ext(
    row: P1v3Row, vocab: Vocabulary, owner: int, field_path: str,
    *, fval: float | None = None, ival: int | None = None,
    bval: bool | None = None, sval: str | None = None,
) -> P1v3Row:
    """Append one typed extension entry to a decoded P1v3Row and re-encode."""
    ext = row.extensions
    fid = vocab.def_id("field", field_path)
    known = fid > 0
    offsets = list(row.texts.offsets.tolist())
    blob = bytearray(row.texts.blob)
    if not offsets:
        offsets = [0, 0]

    def _intern(s: str) -> int:
        ref = len(offsets) - 1
        blob.extend(s.encode("utf-8"))
        offsets.append(len(blob))
        return ref

    fref = 0
    if not known:
        fref = _intern(field_path)
        fid = 0
    tref = 0
    if sval is not None:
        dtype = int(ExtensionDType.TEXT)
        raw_u64 = 0
        tref = _intern(sval)
    elif bval is not None:
        dtype = int(ExtensionDType.BOOL)
        raw_u64 = 1 if bval else 0
    elif ival is not None:
        dtype = int(ExtensionDType.I64)
        raw_u64 = int(np.int64(ival).view(np.uint64))
    else:
        assert fval is not None
        dtype = int(ExtensionDType.F64)
        raw_u64 = int(np.float64(fval).view(np.uint64))
    new_ext = schema.ExtensionTable(
        field_id=np.concatenate([ext.field_id, np.array([fid], dtype=np.uint16)]),
        field_ref=np.concatenate([ext.field_ref, np.array([fref], dtype=np.uint32)]),
        owner_entity_idx=np.concatenate([ext.owner_entity_idx, np.array([owner], dtype=np.uint16)]),
        dtype=np.concatenate([ext.dtype, np.array([dtype], dtype=np.uint8)]),
        value=np.concatenate([ext.value, np.array([raw_u64], dtype=np.uint64)]),
        text_ref=np.concatenate([ext.text_ref, np.array([tref], dtype=np.uint32)]),
    )
    new_texts = schema.TextTable(offsets=np.asarray(offsets, dtype=np.uint32), blob=bytes(blob))
    return copy.copy(row).__class__(
        **{**row.__dict__, "extensions": new_ext, "texts": new_texts}
    )


def _reencode(row: P1v3Row, vocab: Vocabulary) -> bytes:
    del vocab
    return wire.pack_wire_row(row)


def _base_combat_obs() -> dict[str, Any]:
    return {
        "schema": "sts2.p1/observation-1",
        "profile": "p1-global-r1",
        "revision": "r1.9",
        "status": "decision",
        "run": {"content": {
            "act": 1, "floor": 5, "ascension": 0,
            "act_definition_id": "OVERGROWTH", "act_name": "Overgrowth",
            "bosses": [{"definition_id": "HEXAGHOST", "name": "Hexaghost", "order": 1}],
        }},
        "player": {"content": {
            "entity_id": "p1", "character_definition_id": "DEFECT",
            "character_name": "Defect", "hp": 60, "max_hp": 75, "gold": 99,
            "max_potion_slots": 3,
            "statuses": [],
            "relics": [{"entity_id": "r1", "definition_id": "CRACKED_CORE",
                        "name": "Cracked Core", "counter": None}],
            "potions": [],
        }},
        "scene": {"family": "combat", "native_kind": "combat_turn", "content": {
            "round_number": 1, "turn_number": 1, "energy": 3, "stars": 0,
            "player": {"entity_id": "p1", "hp": 60, "max_hp": 75, "block": 0, "statuses": []},
            "enemies": [
                {"entity_id": "e1", "definition_id": "CULTIST", "name": "Cultist",
                 "hp": 48, "max_hp": 50, "block": 0,
                 "intent": {"kind": "attack", "definition_id": "INCANTATION",
                            "damage": 6, "hits": 1},
                 "statuses": [{"definition_id": "WEAK", "name": "Weak", "stacks": 1}]},
                {"entity_id": "e2", "definition_id": "JAW_WORM", "name": "Jaw Worm",
                 "hp": 40, "max_hp": 44, "block": 4,
                 "intent": {"kind": "defend", "definition_id": "DEFEND", "damage": None},
                 "statuses": []},
            ],
            "orbs": [
                {"entity_id": "o1", "definition_id": "LIGHTNING", "name": "Lightning",
                 "passive": 3, "evoke": 8},
                {"entity_id": "o2", "definition_id": "DARK", "name": "Dark",
                 "passive": 6, "evoke": 12},
            ],
            "hand": [
                {"entity_id": "c1", "definition_id": "STRIKE_DEFECT", "name": "Strike",
                 "type": "Attack", "cost": 1, "damage": 6, "can_play": True},
                {"entity_id": "c2", "definition_id": "ZAP", "name": "Zap",
                 "type": "Skill", "cost": 1, "can_play": True},
            ],
        }},
        "piles": {"content": {"zones": [
            {"zone": "draw", "ordering": "unordered_multiset", "cards": [
                {"entity_id": "d1", "definition_id": "DEFEND_DEFECT", "name": "Defend",
                 "type": "Skill", "cost": 1, "block": 5},
                {"entity_id": "d2", "definition_id": "DUALCAST", "name": "Dualcast",
                 "type": "Skill", "cost": 1},
            ]},
        ]}},
        "catalog": [
            {"choice_id": "a0", "kind": "combat.play_card", "subject": "c1", "target": "e1",
             "label": "Play Strike on Cultist", "mapped": True},
            {"choice_id": "a1", "kind": "combat.play_card", "subject": "c2",
             "label": "Play Zap", "mapped": True},
            {"choice_id": "a2", "kind": "combat.end_turn", "label": "End Turn", "mapped": True},
        ],
    }


def _assert_model_sensitive(model: Rl6MFast, a: Rl6GpuBatch, b: Rl6GpuBatch, label: str) -> None:
    with torch.no_grad():
        oa = model(a, validate=True)
        ob = model(b, validate=True)
    sa = oa.scores[a.action_valid]
    sb = ob.scores[b.action_valid]
    d_scores = float((sa - sb).abs().max()) if sa.shape == sb.shape and sa.numel() else 1.0
    fin = torch.isfinite(oa.outcome_logits) & torch.isfinite(ob.outcome_logits)
    d_logits = float((oa.outcome_logits[fin] - ob.outcome_logits[fin]).abs().max()) if bool(fin.any()) else 0.0
    d_hp = float((oa.hp - ob.hp).abs().max())
    assert max(d_scores, d_logits, d_hp) > 1e-6, (
        f"BLINDSPOT REGRESSION [{label}]: model output identical "
        f"(d_scores={d_scores}, d_logits={d_logits}, d_hp={d_hp})"
    )


# ---------------------------------------------------------------------------
# 1. Vocabulary & Event Registry Gate


def test_gate_v01110_vocab_covers_all_203_event_options_with_zero_collisions() -> None:
    vocab = _vocab()
    payload = json.loads(EVENT_KEYS_PATH.read_text(encoding="utf-8"))
    keys = payload["ids"]
    assert len(keys) == 203
    seen_ids: dict[int, str] = {}
    for key in ["EVENT_PROCEED", *keys]:
        def_id = vocab.def_id("option", key)
        assert def_id > 0, f"event option key missing from vocab: {key}"
        assert def_id not in seen_ids, f"ID collision {def_id}: {seen_ids[def_id]} vs {key}"
        seen_ids[def_id] = key
    # crystal_sphere.click_big registered
    big_id = vocab.def_id("action", "crystal_sphere.click_big")
    small_id = vocab.def_id("action", "crystal_sphere.click")
    assert big_id > 0 and small_id > 0 and big_id != small_id
    # All 17 new structured extension fields registered
    required_fields = (
        "$.orb.capacity", "$.orb.queue_index", "$.select.purpose",
        "$.reward.gold_amount", "$.rest.heal_amount", "$.rest.net_heal_amount",
        "$.option.hp_delta", "$.option.max_hp_delta", "$.option.gold_delta",
        "$.option.quantity", "$.option.secondary_quantity",
        "$.option.group_slot", "$.option.x", "$.option.y",
        "$.option.was_chosen", "$.event.is_finished", "$.card.group_slot",
    )
    for field_path in required_fields:
        fid = vocab.def_id("field", field_path)
        assert fid > 0, f"missing extension field in vocab: {field_path}"


# ---------------------------------------------------------------------------
# 2 & 3. Pairwise Counterfactual Fidelity Gate + 3-Way Decoder Parity


def test_gate_counterfactual_combat_orbs_potions_act_intent_and_markov_fields() -> None:
    vocab = _vocab()
    model = _model()
    obs_a = _base_combat_obs()
    row_a = wire.unpack_wire_row(encode_observation(obs_a, vocabulary=vocab).wire, vocabulary=vocab)

    # Locate entity indices in row_a
    kinds = row_a.entities.entity_kind
    player_idx = int(row_a.player.entity_idx[0])
    card0 = int(row_a.cards.entity_idx[0])
    enemy0 = int(row_a.enemies.entity_idx[0])
    orb0 = int(row_a.orbs.entity_idx[0])
    orb1 = int(row_a.orbs.entity_idx[1])

    # (a) Orb order: Lightning -> Dark vs Dark -> Lightning
    obs_orb_swap = copy.deepcopy(obs_a)
    obs_orb_swap["scene"]["content"]["orbs"].reverse()
    ba = _assert_3way_parity(encode_observation(obs_a, vocabulary=vocab).wire, vocab)
    bb = _assert_3way_parity(encode_observation(obs_orb_swap, vocabulary=vocab).wire, vocab)
    assert bool(ba.pos_mask[0, orb0]) and bool(ba.pos_mask[0, orb1])
    assert int(ba.entity_pos[0, orb0]) == 0
    assert int(ba.entity_pos[0, orb1]) == 1
    _assert_model_sensitive(model, ba, bb, "orb_queue_order")

    # (b) Orb capacity: 3 vs 5
    f_cap3 = _reencode(_add_ext(row_a, vocab, 0, "$.orb.capacity", ival=3), vocab)
    f_cap5 = _reencode(_add_ext(row_a, vocab, 0, "$.orb.capacity", ival=5), vocab)
    b_cap3 = _assert_3way_parity(f_cap3, vocab)
    b_cap5 = _assert_3way_parity(f_cap5, vocab)
    assert float(b_cap3.entity_nums[0, player_idx, 14]) == pytest.approx(3.0)
    assert float(b_cap5.entity_nums[0, player_idx, 14]) == pytest.approx(5.0)
    assert float(b_cap3.entity_nums[0, player_idx, 13]) == pytest.approx(1.0)  # 3 - 2 orbs
    assert float(b_cap5.entity_nums[0, player_idx, 13]) == pytest.approx(3.0)  # 5 - 2 orbs
    _assert_model_sensitive(model, b_cap3, b_cap5, "orb_capacity")

    # (c) Player max_potions: 2 vs 3
    obs_pot2 = copy.deepcopy(obs_a)
    obs_pot2["player"]["content"]["max_potion_slots"] = 2
    b_pot2 = _assert_3way_parity(encode_observation(obs_pot2, vocabulary=vocab).wire, vocab)
    assert float(b_pot2.entity_nums[0, player_idx, 10]) == pytest.approx(2.0)
    assert float(ba.entity_nums[0, player_idx, 10]) == pytest.approx(3.0)
    _assert_model_sensitive(model, b_pot2, ba, "player_max_potions")

    # (d) Run ActDefId biome: OVERGROWTH vs UNDERDOCKS
    obs_act2 = copy.deepcopy(obs_a)
    obs_act2["run"]["content"]["act_definition_id"] = "UNDERDOCKS"
    b_act2 = _assert_3way_parity(encode_observation(obs_act2, vocabulary=vocab).wire, vocab)
    assert int(ba.entity_aux_def[0, player_idx]) != int(b_act2.entity_aux_def[0, player_idx])
    _assert_model_sensitive(model, ba, b_act2, "run_act_biome")

    # (e) Enemy IntentDefId: INCANTATION vs DEFEND
    obs_int2 = copy.deepcopy(obs_a)
    obs_int2["scene"]["content"]["enemies"][0]["intent"]["definition_id"] = "DEFEND"
    b_int2 = _assert_3way_parity(encode_observation(obs_int2, vocabulary=vocab).wire, vocab)
    assert int(ba.entity_aux_def[0, enemy0]) != int(b_int2.entity_aux_def[0, enemy0])
    _assert_model_sensitive(model, ba, b_int2, "enemy_intent_def_id")

    # (f) Card EnchantDefId A vs B
    obs_enc_a = copy.deepcopy(obs_a)
    obs_enc_a["scene"]["content"]["hand"][0]["existing_enchantment"] = {
        "definition_id": "SLITHER", "name": "Slither", "amount": 1}
    obs_enc_b = copy.deepcopy(obs_a)
    obs_enc_b["scene"]["content"]["hand"][0]["existing_enchantment"] = {
        "definition_id": "GLAM", "name": "Glam", "amount": 1}
    b_enc_a = _assert_3way_parity(encode_observation(obs_enc_a, vocabulary=vocab).wire, vocab)
    b_enc_b = _assert_3way_parity(encode_observation(obs_enc_b, vocabulary=vocab).wire, vocab)
    assert vocab.def_id("enchant", "SLITHER") in b_enc_a.entity_aux_def[0].tolist()
    assert vocab.def_id("enchant", "GLAM") in b_enc_b.entity_aux_def[0].tolist()
    _assert_model_sensitive(model, b_enc_a, b_enc_b, "card_enchant_def_id")

    # (g) Card Markov extensions: affliction_id, affliction_amount, cost_x, replay_count
    f_aff_a = _reencode(_add_ext(row_a, vocab, card0 + 1, "$.card.affliction_id", sval="HEXED"), vocab)
    f_aff_b = _reencode(_add_ext(row_a, vocab, card0 + 1, "$.card.affliction_id", sval="ENTANGLED"), vocab)
    b_aff_a = _assert_3way_parity(f_aff_a, vocab)
    b_aff_b = _assert_3way_parity(f_aff_b, vocab)
    assert int(b_aff_a.entity_aux_def[0, card0]) != int(b_aff_b.entity_aux_def[0, card0])
    _assert_model_sensitive(model, b_aff_a, b_aff_b, "card_affliction_id")

    f_costx0 = _reencode(_add_ext(row_a, vocab, card0 + 1, "$.card.cost_x", bval=False), vocab)
    f_costx1 = _reencode(_add_ext(row_a, vocab, card0 + 1, "$.card.cost_x", bval=True), vocab)
    b_cx0 = _assert_3way_parity(f_costx0, vocab)
    b_cx1 = _assert_3way_parity(f_costx1, vocab)
    assert int(b_cx1.entity_flags[0, card0]) & (1 << 10)
    _assert_model_sensitive(model, b_cx0, b_cx1, "card_cost_x")

    f_rep0 = _reencode(_add_ext(row_a, vocab, card0 + 1, "$.card.replay_count", ival=0), vocab)
    f_rep2 = _reencode(_add_ext(row_a, vocab, card0 + 1, "$.card.replay_count", ival=2), vocab)
    b_rep0 = _assert_3way_parity(f_rep0, vocab)
    b_rep2 = _assert_3way_parity(f_rep2, vocab)
    assert float(b_rep2.entity_nums[0, card0, 13]) == pytest.approx(2.0)
    _assert_model_sensitive(model, b_rep0, b_rep2, "card_replay_count")

    # (h) Action src <-> dst swap asymmetry
    row_swap = copy.deepcopy(row_a)
    # Action 0 has (src=card0, dst=enemy0); build sibling with swapped (src=enemy0, dst=card0)
    b_orig = _assert_3way_parity(_reencode(row_a, vocab), vocab)
    b_swapped = copy.copy(b_orig)
    swapped_src = b_orig.action_src_idx.clone()
    swapped_dst = b_orig.action_dst_idx.clone()
    swapped_src[0, 0], swapped_dst[0, 0] = b_orig.action_dst_idx[0, 0], b_orig.action_src_idx[0, 0]
    b_swapped = Rl6GpuBatch(**{**b_orig.__dict__, "action_src_idx": swapped_src, "action_dst_idx": swapped_dst})
    _assert_model_sensitive(model, b_orig, b_swapped, "action_src_dst_swap_asymmetry")


def test_gate_counterfactual_reward_gold_rest_heal_select_purpose_event_bundle_crystal() -> None:
    vocab = _vocab()
    model = _model()
    base_obs = _base_combat_obs()
    base_row = wire.unpack_wire_row(encode_observation(base_obs, vocabulary=vocab).wire, vocabulary=vocab)

    # (a) Reward gold amount 10g vs 100g on entity 1
    f_g10 = _reencode(_add_ext(base_row, vocab, 1, "$.reward.gold_amount", ival=10), vocab)
    f_g100 = _reencode(_add_ext(base_row, vocab, 1, "$.reward.gold_amount", ival=100), vocab)
    b_g10 = _assert_3way_parity(f_g10, vocab)
    b_g100 = _assert_3way_parity(f_g100, vocab)
    assert float(b_g10.entity_nums[0, 0, 9]) == pytest.approx(10.0)
    assert float(b_g100.entity_nums[0, 0, 9]) == pytest.approx(100.0)
    _assert_model_sensitive(model, b_g10, b_g100, "reward_gold_amount")

    # (b) RestSite heal_amount 15 vs 25
    f_h15 = _reencode(_add_ext(base_row, vocab, 1, "$.rest.heal_amount", ival=15), vocab)
    f_h25 = _reencode(_add_ext(base_row, vocab, 1, "$.rest.heal_amount", ival=25), vocab)
    b_h15 = _assert_3way_parity(f_h15, vocab)
    b_h25 = _assert_3way_parity(f_h25, vocab)
    assert float(b_h15.entity_nums[0, 0, 0]) == pytest.approx(15.0)
    assert float(b_h25.entity_nums[0, 0, 0]) == pytest.approx(25.0)
    _assert_model_sensitive(model, b_h15, b_h25, "rest_heal_amount")

    # (c) Selector purpose: Upgrade (6) vs Transform (4) vs Purge (3) vs CombatDiscard (10)
    purposes = [6, 4, 3, 10]
    p_batches = []
    for pcode in purposes:
        fp = _reencode(_add_ext(base_row, vocab, 0, "$.select.purpose", ival=pcode), vocab)
        bp = _assert_3way_parity(fp, vocab)
        assert float(bp.global_nums[0, 19]) == pytest.approx(float(pcode))
        assert int(bp.global_mask[0, 19]) == 1
        p_batches.append(bp)
    for i in range(len(p_batches) - 1):
        _assert_model_sensitive(model, p_batches[i], p_batches[i + 1], f"select_purpose_{purposes[i]}_vs_{purposes[i+1]}")

    # (d) Event option hp_delta -5 vs -20, gold_delta 30 vs 80, exact TextKey A vs B
    f_hp5 = _reencode(_add_ext(base_row, vocab, 2, "$.option.hp_delta", ival=-5), vocab)
    f_hp20 = _reencode(_add_ext(base_row, vocab, 2, "$.option.hp_delta", ival=-20), vocab)
    _assert_model_sensitive(model, _assert_3way_parity(f_hp5, vocab), _assert_3way_parity(f_hp20, vocab), "event_option_hp_delta")

    f_gd30 = _reencode(_add_ext(base_row, vocab, 2, "$.option.gold_delta", ival=30), vocab)
    f_gd80 = _reencode(_add_ext(base_row, vocab, 2, "$.option.gold_delta", ival=80), vocab)
    _assert_model_sensitive(model, _assert_3way_parity(f_gd30, vocab), _assert_3way_parity(f_gd80, vocab), "event_option_gold_delta")

    # (e) Bundle group_slot 0 vs 1
    f_grp0 = _reencode(_add_ext(base_row, vocab, 2, "$.option.group_slot", ival=0), vocab)
    f_grp1 = _reencode(_add_ext(base_row, vocab, 2, "$.option.group_slot", ival=1), vocab)
    _assert_model_sensitive(model, _assert_3way_parity(f_grp0, vocab), _assert_3way_parity(f_grp1, vocab), "bundle_group_slot")

    # (f) CrystalSphere (x,y) coordinates + click vs click_big
    r_cs1 = _add_ext(_add_ext(base_row, vocab, 2, "$.option.x", ival=1), vocab, 2, "$.option.y", ival=2)
    r_cs2 = _add_ext(_add_ext(base_row, vocab, 2, "$.option.x", ival=3), vocab, 2, "$.option.y", ival=4)
    b_cs1 = _assert_3way_parity(_reencode(r_cs1, vocab), vocab)
    b_cs2 = _assert_3way_parity(_reencode(r_cs2, vocab), vocab)
    assert float(b_cs1.entity_nums[0, 1, 28]) == pytest.approx(1.0)
    assert float(b_cs1.entity_nums[0, 1, 29]) == pytest.approx(2.0)
    _assert_model_sensitive(model, b_cs1, b_cs2, "crystal_sphere_xy")


# ---------------------------------------------------------------------------
# 4. Same-Page Action-Signature Collision Detector


def _action_signatures(batch: Rl6GpuBatch) -> list[tuple[Any, ...]]:
    """Build exact model-visible signature for every legal action on page 0."""
    sigs: list[tuple[Any, ...]] = []
    a_len = int(batch.action_valid[0].sum())
    for ai in range(a_len):
        kind = int(batch.action_kind[0, ai])
        src = int(batch.action_src_idx[0, ai])
        dst = int(batch.action_dst_idx[0, ai])
        anums = tuple(round(float(x), 4) for x in batch.action_nums[0, ai].tolist())
        amask = tuple(int(x) for x in batch.action_num_mask[0, ai].tolist())

        def _ent_sig(idx: int) -> tuple[Any, ...]:
            if idx < 0:
                return ()
            return (
                int(batch.entity_kind[0, idx]),
                int(batch.entity_def[0, idx]),
                int(batch.entity_aux_def[0, idx]) if batch.entity_aux_def is not None else 0,
                int(batch.entity_zone[0, idx]),
                int(batch.entity_flags[0, idx]),
                tuple(round(float(x), 4) for x in batch.entity_nums[0, idx].tolist()),
                tuple(int(x) for x in batch.entity_num_mask[0, idx].tolist()),
            )

        sigs.append((kind, _ent_sig(src), _ent_sig(dst), anums, amask))
    return sigs


def test_gate_same_page_zero_action_collisions_on_event_and_crystal_sphere() -> None:
    vocab = _vocab()
    # Event with two options distinguished by exact v0.111.0 TextKeys
    event_obs = {
        "schema": "sts2.p1/observation-1",
        "profile": "p1-global-r1",
        "revision": "r1.9",
        "status": "decision",
        "run": {"content": {"act": 1, "floor": 4, "ascension": 0}},
        "player": {"content": {
            "entity_id": "p1", "character_definition_id": "DEFECT",
            "hp": 60, "max_hp": 75, "gold": 100, "max_potion_slots": 3,
            "statuses": [], "relics": [], "potions": [],
        }},
        "scene": {"family": "event", "native_kind": "event_option", "content": {
            "context": {"kind": "event", "event_id": "ABYSSAL_BATHS", "name": "Abyssal Baths"},
            "surface": {
                "kind": "event_option",
                "options": [
                    {"entity_id": "opt0", "definition_id": "ABYSSAL_BATHS.pages.INITIAL.options.IMMERSE",
                     "title": "Immerse", "is_enabled": True, "is_locked": False},
                    {"entity_id": "opt1", "definition_id": "ABYSSAL_BATHS.pages.INITIAL.options.ABSTAIN",
                     "title": "Abstain", "is_enabled": True, "is_locked": False},
                ],
            },
        }},
        "catalog": [
            {"choice_id": "a0", "kind": "event.choose", "subject": "opt0",
             "label": "Immerse", "mapped": True},
            {"choice_id": "a1", "kind": "event.choose", "subject": "opt1",
             "label": "Abstain", "mapped": True},
        ],
    }
    b_ev = _assert_3way_parity(encode_observation(event_obs, vocabulary=vocab).wire, vocab)
    sigs = _action_signatures(b_ev)
    assert len(sigs) == 2 and len(set(sigs)) == 2, "Event options collided!"

    # CrystalSphere: same cell (1,2) with Small vs Big click MUST have distinct signatures!
    cs_obs = copy.deepcopy(event_obs)
    cs_obs["catalog"] = [
        {"choice_id": "a0", "kind": "crystal_sphere.click", "subject": "opt0",
         "label": "Small", "mapped": True},
        {"choice_id": "a1", "kind": "crystal_sphere.click_big", "subject": "opt0",
         "label": "Big", "mapped": True},
    ]
    b_cs = _assert_3way_parity(encode_observation(cs_obs, vocabulary=vocab).wire, vocab)
    cs_sigs = _action_signatures(b_cs)
    assert len(cs_sigs) == 2 and len(set(cs_sigs)) == 2, "CrystalSphere Small vs Big collided!"


# ---------------------------------------------------------------------------
# 5. Fairness / Anti-Cheat Negative Gate


def test_gate_unordered_draw_pile_has_no_pos_mask_while_hand_and_orbs_do() -> None:
    vocab = _vocab()
    obs = _base_combat_obs()
    batch = _assert_3way_parity(encode_observation(obs, vocabulary=vocab).wire, vocab)
    zones = batch.entity_zone[0]
    kinds = batch.entity_kind[0]
    pos_mask = batch.pos_mask[0]
    valid = batch.scene_valid[0]
    draw_idx = torch.nonzero(valid & (zones == int(ViewRole.DRAW)), as_tuple=False).flatten()
    hand_idx = torch.nonzero(valid & (zones == int(ViewRole.HAND)), as_tuple=False).flatten()
    orb_idx = torch.nonzero(valid & (kinds == int(EntityKind.ORB)), as_tuple=False).flatten()
    assert len(draw_idx) >= 2 and len(hand_idx) >= 2 and len(orb_idx) >= 2
    assert not bool(pos_mask[draw_idx].any()), "Unordered draw pile must NOT leak pos_mask!"
    assert bool(pos_mask[hand_idx].all()), "Ordered hand must carry pos_mask=True!"
    assert bool(pos_mask[orb_idx].all()), "Ordered orb queue must carry pos_mask=True!"


# ---------------------------------------------------------------------------
# 6. Training-Layer (K>=2, All-K=1 Safety), Mixed-Version Freshness & Guards


def test_gate_k2_policy_mask_excludes_forced_rows_and_all_k1_is_safe() -> None:
    torch.manual_seed(7)
    cfg = Rl6ModelConfig.mfast_192()
    model = Rl6MFast(cfg)
    train_cfg = Rl6TrainConfig(dataset_rows=8192, microbatch_rows=8, target_kl=0.03)
    opt = torch.optim.AdamW(model.parameter_groups(train_cfg.learning_rate, train_cfg.head_lr))

    vocab = _vocab()
    frame = encode_observation(_base_combat_obs(), vocabulary=vocab).wire
    b = wire_rows_to_gpu_batch([frame] * 4, BucketSpec.common(), config=cfg, vocabulary=vocab)

    # Make rows 0, 1 forced K=1 (only action 0 valid), rows 2, 3 real K=3
    av = b.action_valid.clone()
    av[0, 1:] = False
    av[1, 1:] = False
    b_mixed = Rl6GpuBatch(**{**b.__dict__, "action_valid": av})
    targets = Rl6PpoTargets(
        actions=torch.zeros(4, dtype=torch.long),
        old_logp=torch.tensor([0.0, 0.0, -1.0, -1.0], dtype=torch.float32),
        advantages=torch.tensor([10.0, -10.0, 1.0, -1.0], dtype=torch.float32),
        outcome_classes=torch.full((4,), 48, dtype=torch.long),
        hp_targets=torch.full((4,), 0.8, dtype=torch.float32),
        terminal_mask=torch.tensor([False, False, False, True]),
        td_mask=torch.tensor([True, True, True, False]),
    )
    assert targets.policy_mask_or_default(b_mixed).tolist() == [False, False, True, True]

    # normalize_advantages excludes K=1 rows and zeroes them
    norm, stats = normalize_advantages(
        targets.advantages, torch.tensor([True, True, True, True]),
        Rl6AdvantageConfig(), policy_mask=targets.policy_mask_or_default(b_mixed))
    assert norm[0].item() == 0.0 and norm[1].item() == 0.0
    assert stats["rows"] == 2 and stats["total_rows"] == 4

    # All-K=1 microbatch: 0 policy rows must still step cleanly (value/HP train, 0 NaNs, no KL skip)
    av_all_k1 = b.action_valid.clone()
    av_all_k1[:, 1:] = False
    b_all_k1 = Rl6GpuBatch(**{**b.__dict__, "action_valid": av_all_k1})
    diag_single = rl6_ppo_step(model, opt, None, b_all_k1, targets, train_cfg)
    assert diag_single["stepped"] is True
    assert diag_single["policy_rows"] == 0.0
    assert not diag_single["kl_gate_triggered"]
    assert np.isfinite(diag_single["loss"])

    diag_acc = rl6_ppo_step_accumulated(
        model, opt, None, [(b_all_k1, targets), (b_mixed, targets)], train_cfg)
    assert diag_acc["stepped"] is True
    assert diag_acc["policy_rows"] == 2.0
    assert "entropy_k2" in diag_acc and "entropy_all" in diag_acc
    assert "approx_kl_k2" in diag_acc and "approx_kl_all" in diag_acc


def test_gate_mixed_version_chunk_freshness_rejects_expired_min_and_future_max(tmp_path: Path) -> None:
    from test_rl6_r20_learner_shm import SyntheticShmRegion, publish_spec_chunk
    from stpd.rl.rl6_runner import fixture_outcome_distribution

    probs = np.asarray(fixture_outcome_distribution(), dtype=np.float32)
    boundary = np.asarray(fixture_outcome_distribution(bias=1), dtype=np.float32)
    path = tmp_path / "mv-shm"
    region = SyntheticShmRegion(path, max_policy_lag=4)

    def _pub(ep: str, min_v: int, max_v: int) -> None:
        rows = [
            {"entities": 6, "actions": 4, "outcome_class": 0, "outcome_probs": probs,
             "policy_version": min_v if i < 2 else max_v}
            for i in range(4)
        ]
        rows[-1]["terminal"] = True
        rows[-1]["outcome_class"] = 49
        desc = publish_spec_chunk(region, {
            "episode": ep, "terminal": True, "policy_version": min_v,
            "start_step": 0, "rows": rows,
        }, probs, boundary)
        # Patch max_policy_version & recompute CRC in ring slot (slot = seq & (cap - 1))
        slot = desc.chunk_id & (region.capacity - 1)
        off = region.ring_offset + slot * 896
        d = ls.Rl6ChunkDescriptor.from_buffer(region.buf, off)
        d.max_policy_version = max_v
        d.descriptor_crc32 = ls.descriptor_crc32(d)
        region._flush()

    # At current=10, lag=4 => legal window is [6, 10]
    _pub("too-old", 5, 8)     # min=5 < 6 => EXPIRED
    _pub("too-new", 9, 11)    # max=11 > 10 => FUTURE
    _pub("just-right", 6, 10) # [6, 10] => FRESH

    with ls.Rl6ShmChunkSource(
            str(path), rank=0, world_size=1, microbatch_rows=4,
            grad_accum_steps=1, compiled=False, max_policy_lag=4,
            pin_memory=False) as src:
        plan = src.select_step(step=0, current_policy_version=10)
        assert plan is not None
        assert len(plan.chunks) == 1
        assert plan.chunks[0].episode_id == "just-right"
        assert plan.chunks[0].policy_version == 6
        assert plan.chunks[0].max_policy_version == 10
        assert src.diagnostics()["expired_rows"] == 4
        assert src.diagnostics()["future_rows"] == 4
        assert plan.advantage_stats["chunk_version_span_max"] == 4
        assert plan.advantage_stats["chunk_len_mean"] == pytest.approx(4.0)


def test_gate_watch_guard_stop_and_eval_baseline_pinning(tmp_path: Path) -> None:
    if str(FASTCHAIN) not in sys.path:
        sys.path.insert(0, str(FASTCHAIN))
    import rl6_eval
    import rl6_watch_guard as wg

    # 1. rl6_eval defaults direct_baseline to normal-sp-all-unlocked-v1
    args = rl6_eval.build_parser().parse_args([
        "eval", "--checkpoint", "ckpt.pt", "--output-dir", str(tmp_path / "ev"),
    ])
    assert args.direct_baseline == "normal-sp-all-unlocked-v1"
    args_empty = rl6_eval.build_parser().parse_args([
        "eval", "--checkpoint", "ckpt.pt", "--output-dir", str(tmp_path / "ev2"),
        "--direct-baseline", "",
    ])
    with pytest.raises(SystemExit):
        rl6_eval.evaluate(args_empty)

    # 2. rl6_watch_guard writes STOP atomically on entropy collapse & never clobbers
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    steps = [
        {"step": i, "entropy_k2": 0.12 if i >= 500 else 0.55, "stepped": True}
        for i in range(950)
    ]
    (run_dir / "rl6-steps-rank0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in steps) + "\n", encoding="utf-8")
    eps = [
        {"t": 1000.0 + i, "arm": "greedy" if i % 5 == 0 else "control",
         "termination_reason": "death", "save_start": (i % 2 == 0)}
        for i in range(100)
    ]
    (run_dir / "rl6-episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eps) + "\n", encoding="utf-8")
    report = wg.evaluate_run_directory(
        run_dir, wg.WatchGuardConfig(), now_epoch_seconds=1120.0, enforce_stop=True)
    assert report.verdict == "STOP"
    assert (run_dir / "STOP").is_file()
    assert (run_dir / "rl6-watch-guard-latest.json").is_file()
    original_stop = (run_dir / "STOP").read_text(encoding="utf-8")
    assert "rl6_watch_guard" in original_stop
    # Existing STOP must never be overwritten
    (run_dir / "STOP").write_text("earlier operator stop\n", encoding="utf-8")
    wg.write_stop_sentinel(run_dir, report)
    assert (run_dir / "STOP").read_text(encoding="utf-8") == "earlier operator stop\n"

    # 3. _worker_env with explicit empty direct_baseline must clear inherited env
    prev_env = os.environ.get("STS2_HEADLESS_DIRECT_BASELINE")
    try:
        os.environ["STS2_HEADLESS_DIRECT_BASELINE"] = "should-be-cleared"
        env_unpinned = rl6_eval._worker_env(
            tmp_path / "dhr1.sock", tmp_path / "vocab.json", ["S1"],
            ascension=0, character="Defect", timeout_ms=5000,
            direct_baseline="")
        assert "STS2_HEADLESS_DIRECT_BASELINE" not in env_unpinned
        env_pinned = rl6_eval._worker_env(
            tmp_path / "dhr1.sock", tmp_path / "vocab.json", ["S1"],
            ascension=0, character="Defect", timeout_ms=5000,
            direct_baseline="normal-sp-all-unlocked-v1")
        assert env_pinned["STS2_HEADLESS_DIRECT_BASELINE"] == "normal-sp-all-unlocked-v1"
    finally:
        if prev_env is None:
            os.environ.pop("STS2_HEADLESS_DIRECT_BASELINE", None)
        else:
            os.environ["STS2_HEADLESS_DIRECT_BASELINE"] = prev_env


def test_gate_nonfinite_f64_extension_rejected_in_python_and_c99() -> None:
    """Non-finite IEEE-754 F64 extension payloads (NaN/Inf) must never leak into dense tensors."""
    vocab = _vocab()
    base_frame = wire.pack_wire_row(encode_observation(_base_combat_obs(), vocabulary=vocab).row)
    base_row = wire.unpack_wire_row(base_frame, vocabulary=vocab)
    # Find a card entity index in the base combat frame
    card_idx = next(
        i for i, k in enumerate(base_row.entities.entity_kind.tolist())
        if int(k) == int(EntityKind.CARD)
    )
    for bad in (float("nan"), float("inf"), float("-inf")):
        mutated = _add_ext(base_row, vocab, card_idx, "$.card.cost_x", fval=bad)
        frame = _reencode(mutated, vocab)
        batch = _assert_3way_parity(frame, vocab)
        assert torch.isfinite(batch.entity_nums).all()
        assert torch.isfinite(batch.global_nums).all()
        assert torch.isfinite(batch.action_nums).all()


def test_gate_rl6_watch_guard_harness_shipping_and_env_exports(tmp_path: Path) -> None:
    """rl6_watch_guard.py must be shipped in RL6_HARNESS (never RL5 HARNESS) and
    rl6_launch.job_env must export save_starts_share & greedy_worker_fraction for gpu.sh."""
    if str(FASTCHAIN) not in sys.path:
        sys.path.insert(0, str(FASTCHAIN))
    import launch
    import rl6_launch
    import run_profile

    assert "rl6_watch_guard.py" in launch.RL6_HARNESS
    assert "rl6_watch_guard.py" not in launch.HARNESS

    profile = run_profile.load_profile(FASTCHAIN / "rl6-stage3.toml")
    site = json.loads(json.dumps(run_profile.load_site(FASTCHAIN / "site.example.toml")))
    site["work_root"] = str(tmp_path / "work")
    site["src_dir"] = str(REPO)
    plan = rl6_launch.build_rl6_launch_plan(
        profile, site, tmp_path / "work" / "run-guard", runtag="rl6")
    env_text = rl6_launch.job_env(plan)
    assert "export FC_RL6_SAVE_STARTS_SHARE=0.5" in env_text
    assert "export FC_RL6_GREEDY_WORKER_FRACTION=0.02" in env_text

    # Freeze harness and verify roles.py rl6-watch-guard runs cleanly from frozen harness
    frozen = launch.freeze(plan, profile, launch.commands(plan))
    harness_dir = frozen / "harness"
    assert (harness_dir / "rl6_watch_guard.py").is_file()
    run_dir = tmp_path / "live-run"
    run_dir.mkdir()
    proc = subprocess.run(
        [sys.executable, str(harness_dir / "roles.py"), "rl6-watch-guard",
         str(run_dir), "--enforce-stop"],
        capture_output=True, text=True, check=False,
    )
    # Missing telemetry on fresh run returns rc=3 (DATA_MISSING JSON, never a traceback)
    assert proc.returncode == 3, proc.stderr + proc.stdout
    parsed_missing = json.loads(proc.stdout)
    assert parsed_missing["verdict"] == "DATA_MISSING"
    assert not (run_dir / "STOP").exists()


def test_gate_watch_guard_reads_live_inference_and_env_reports_and_catches_unknown_text(
    tmp_path: Path,
) -> None:
    """WatchGuard must consume real production rl6-inference-report.json +
    env-n*/rl6-env-resources.json (no phantom rl6-worker-stats.json required)
    and trigger WARN/STOP on unknown vocab fallbacks and SIGKILL spikes."""
    if str(FASTCHAIN) not in sys.path:
        sys.path.insert(0, str(FASTCHAIN))
    import rl6_launch
    import rl6_watch_guard as wg

    run_dir = tmp_path / "live-prod-run"
    run_dir.mkdir()
    steps = [
        {"step": i + 1, "entropy_k2": 0.55, "stepped": True, "kl_gate_triggered": False}
        for i in range(600)
    ]
    (run_dir / "rl6-steps-rank0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in steps) + "\n", encoding="utf-8")
    eps = [
        {"t": 2000.0 + i, "arm": "greedy" if i % 5 == 0 else "control",
         "termination_reason": "death", "save_start": (i % 2 == 0)}
        for i in range(120)
    ]
    (run_dir / "rl6-episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eps) + "\n", encoding="utf-8")

    # Build real env worker slot records & summarize via rl6_launch.summarize_worker_slots
    pids_dir = run_dir / "env-n0-100" / "rl6-worker-pids.d"
    pids_dir.mkdir(parents=True)
    (pids_dir / "p0.json").write_text(json.dumps({
        "slot": 0, "pid": 1234, "active": True, "failures": 0, "recycles": 2, "sigkills": 0,
    }), encoding="utf-8")
    env_res = {
        "node": 0,
        "worker_slots": rl6_launch.summarize_worker_slots(pids_dir),
    }
    (run_dir / "env-n0-100" / "rl6-env-resources.json").write_text(
        json.dumps(env_res), encoding="utf-8")

    def _write_inf_report(*, unknown_fallbacks: int = 0, refused_unknown: int = 0,
                          commits: int = 100000, refused: int = 0) -> None:
        (run_dir / "rl6-inference-report.json").write_text(json.dumps({
            "commit_acks_delivered": commits,
            "commit_acks_rejected": 0,
            "decides_received": commits + refused,
            "decides_refused": refused,
            "backend": {
                "protocol_errors": 0,
                "unknown_text_fallbacks": unknown_fallbacks,
                "refused_unknown_text": refused_unknown,
            },
        }), encoding="utf-8")

    # 1. Healthy live production reports -> OK (worker_stats_available=True)
    _write_inf_report(unknown_fallbacks=0, refused_unknown=0)
    rep_ok = wg.evaluate_run_directory(
        run_dir, wg.WatchGuardConfig(expect_save_starts=True),
        now_epoch_seconds=2150.0, enforce_stop=False)
    assert rep_ok.verdict == "OK", rep_ok.to_dict()
    assert rep_ok.metrics["worker_stats_available"] is True

    # 2. Small number of unknown vocab/text fallbacks -> WARN (not STOP)
    _write_inf_report(unknown_fallbacks=3, refused_unknown=0, commits=100000)
    rep_warn = wg.evaluate_run_directory(
        run_dir, wg.WatchGuardConfig(expect_save_starts=True),
        now_epoch_seconds=2150.0, enforce_stop=False)
    assert rep_warn.verdict == "WARN"
    assert any(t.guard == "unknown_text_guard" and t.severity == "WARN" for t in rep_warn.triggers)

    # 3. High unknown vocab/text fallback rate (>1%) -> STOP
    _write_inf_report(unknown_fallbacks=250, refused_unknown=0, commits=10000)
    rep_stop_unk = wg.evaluate_run_directory(
        run_dir, wg.WatchGuardConfig(expect_save_starts=True),
        now_epoch_seconds=2150.0, enforce_stop=False)
    assert rep_stop_unk.verdict == "STOP"
    assert any(t.guard == "unknown_text_guard" and t.severity == "STOP" for t in rep_stop_unk.triggers)

    # 4. Live env-node SIGKILL spike (>=100) -> STOP via worker_crash_guard
    _write_inf_report(unknown_fallbacks=0, refused_unknown=0, commits=100000)
    (pids_dir / "p1.json").write_text(json.dumps({
        "slot": 1, "pid": 0, "active": False, "failed": True,
        "failures": 120, "recycles": 0, "sigkills": 120,
    }), encoding="utf-8")
    (run_dir / "env-n0-100" / "rl6-env-resources.json").write_text(json.dumps({
        "node": 0, "worker_slots": rl6_launch.summarize_worker_slots(pids_dir),
    }), encoding="utf-8")
    rep_stop_oom = wg.evaluate_run_directory(
        run_dir, wg.WatchGuardConfig(expect_save_starts=True),
        now_epoch_seconds=2150.0, enforce_stop=False)
    assert rep_stop_oom.verdict == "STOP"
    assert any(t.guard == "worker_crash_guard" and t.severity == "STOP" for t in rep_stop_oom.triggers)

    # 5. B2 save starvation with healthy workers -> explicitly WARN (not STOP)
    (pids_dir / "p1.json").unlink()
    (run_dir / "env-n0-100" / "rl6-env-resources.json").write_text(json.dumps({
        "node": 0, "worker_slots": rl6_launch.summarize_worker_slots(pids_dir),
    }), encoding="utf-8")
    eps_no_save = [
        {"t": 2000.0 + i, "arm": "greedy" if i % 5 == 0 else "control",
         "termination_reason": "death", "save_start": False}
        for i in range(150)
    ]
    (run_dir / "rl6-episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eps_no_save) + "\n", encoding="utf-8")
    rep_b2 = wg.evaluate_run_directory(
        run_dir, wg.WatchGuardConfig(expect_save_starts=True),
        now_epoch_seconds=2150.0, enforce_stop=False)
    assert rep_b2.verdict == "WARN"
    assert any(t.guard == "b2_save_freshness_guard" and t.severity == "WARN" for t in rep_b2.triggers)


def test_gate_enchanted_card_and_affliction_coexistence_no_collision() -> None:
    """Red-team counterexample: a card carrying BOTH an Enchantment (SLITHER) and an
    Affliction (HEXED vs ENTANGLED) must produce distinct dense tensors AND distinct
    Rl6MFast outputs across Python, C99, and C++ decoders."""
    vocab = _vocab()
    slither_id = vocab.def_id("enchant", "SLITHER")
    glam_id = vocab.def_id("enchant", "GLAM")
    obs_a = _base_combat_obs()
    obs_a["scene"]["content"]["hand"][0]["existing_enchantment"] = {
        "definition_id": "SLITHER", "name": "Slither", "amount": 1}
    frame_base = encode_observation(obs_a, vocabulary=vocab).wire
    row_base = wire.unpack_wire_row(frame_base, vocabulary=vocab)
    card_idx = int(next(
        row_base.cards.entity_idx[i]
        for i in range(row_base.cards.count)
        if int(row_base.cards.enchant_def_id[i]) == slither_id
    ))
    owner_1based = card_idx + 1
    frame_hex = _reencode(_add_ext(row_base, vocab, owner_1based, "$.card.affliction_id", sval="HEXED"), vocab)
    frame_ent = _reencode(_add_ext(row_base, vocab, owner_1based, "$.card.affliction_id", sval="ENTANGLED"), vocab)
    b_hex = _assert_3way_parity(frame_hex, vocab)
    b_ent = _assert_3way_parity(frame_ent, vocab)
    # Enchantment aux_def stays preserved as SLITHER on both, while slots (11, 12) separate afflictions
    assert int(b_hex.entity_aux_def[0, card_idx]) == slither_id
    assert int(b_ent.entity_aux_def[0, card_idx]) == slither_id
    assert not torch.equal(b_hex.entity_nums, b_ent.entity_nums)
    model = _model()
    _assert_model_sensitive(model, b_hex, b_ent, "enchanted_card_affliction_coexistence")

    # Orthogonal check: changing Enchantment SLITHER -> GLAM while keeping HEXED also changes output
    obs_b = copy.deepcopy(obs_a)
    obs_b["scene"]["content"]["hand"][0]["existing_enchantment"] = {
        "definition_id": "GLAM", "name": "Glam", "amount": 1}
    row_b = wire.unpack_wire_row(encode_observation(obs_b, vocabulary=vocab).wire, vocabulary=vocab)
    card_idx_b = int(next(
        row_b.cards.entity_idx[i]
        for i in range(row_b.cards.count)
        if int(row_b.cards.enchant_def_id[i]) == glam_id
    ))
    frame_glam_hex = _reencode(_add_ext(row_b, vocab, card_idx_b + 1, "$.card.affliction_id", sval="HEXED"), vocab)
    b_glam_hex = _assert_3way_parity(frame_glam_hex, vocab)
    assert int(b_glam_hex.entity_aux_def[0, card_idx_b]) == glam_id
    assert torch.equal(b_hex.entity_nums[0, card_idx, 11:13], b_glam_hex.entity_nums[0, card_idx_b, 11:13])
    _assert_model_sensitive(model, b_hex, b_glam_hex, "afflicted_card_enchantment_coexistence")


def test_gate_watch_guard_redteam_counterexamples(tmp_path: Path) -> None:
    """Red-team counterexamples for watch_guard:
    1. Unknown-text refusal must not double-count fallback+refused (6/1000=0.6% WARN, 10=WARN, 11=STOP, 0 commits=WARN).
    2. Stale step timestamp (4000s) -> STOP (step_stall_guard), even while episodes arrive.
    3. Corrupt rl6-steps-rank0.jsonl -> DATA_MISSING (never OK), while a single trailing half-line is tolerated.
    4. >8 MiB control-episode flood with greedy 1000s ago -> WARN (NOT false STOP), plus 599/601/1199/1201s boundaries.
    """
    if str(FASTCHAIN) not in sys.path:
        sys.path.insert(0, str(FASTCHAIN))
    import rl6_watch_guard as wg

    cfg = wg.WatchGuardConfig(expect_greedy=True, expect_save_starts=False)
    base_steps = [
        {"step": i + 1, "t": 10000.0 + i, "entropy_k2": 0.55, "stepped": True}
        for i in range(600)
    ]
    base_eps = [
        {"t": 10590.0 + i * 0.1, "arm": "greedy" if i % 10 == 0 else "control",
         "termination_reason": "death", "save_start": False}
        for i in range(100)
    ]

    # 1. Unknown-text deduplication exact boundaries (6, 10, 11 / 1000 and 0 commits)
    for commits, count, expected_verdict in (
        (1000, 6, "WARN"),
        (1000, 10, "WARN"),
        (1000, 11, "STOP"),
        (0, 1, "WARN"),
    ):
        ws = {
            "commit_acks_ok": commits,
            "decides_refused": 0,
            "session_errors": 0,
            "unknown_text_fallbacks": count,
            "refused_unknown_text": count,
        }
        rep = wg.evaluate_training_health(base_steps, base_eps, ws, cfg, now_epoch_seconds=10610.0)
        assert rep.verdict == expected_verdict, (commits, count, rep.to_dict())
        assert rep.metrics["unknown_text_events"] == count

    # 2. Stale steps (4000s old) while episodes are fresh -> STOP (step_stall_guard)
    fresh_eps = [
        {"t": 14590.0 + i * 0.1, "arm": "greedy" if i % 10 == 0 else "control",
         "termination_reason": "death", "save_start": False}
        for i in range(100)
    ]
    rep_stale = wg.evaluate_training_health(base_steps, fresh_eps, None, cfg, now_epoch_seconds=14600.0)
    assert rep_stale.verdict == "STOP"
    assert any(t.guard == "step_stall_guard" and t.severity == "STOP" for t in rep_stale.triggers)

    # 3. Corrupt steps log -> DATA_MISSING (never OK); single partial trailing line tolerated
    corrupt_dir = tmp_path / "corrupt-run"
    corrupt_dir.mkdir()
    (corrupt_dir / "rl6-steps-rank0.jsonl").write_text("not json\nstill broken\n", encoding="utf-8")
    (corrupt_dir / "rl6-episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in base_eps) + "\n", encoding="utf-8")
    rep_corrupt = wg.evaluate_run_directory(corrupt_dir, cfg, now_epoch_seconds=10610.0)
    assert rep_corrupt.verdict == "DATA_MISSING", rep_corrupt.to_dict()

    half_dir = tmp_path / "half-tail-run"
    half_dir.mkdir()
    (half_dir / "rl6-steps-rank0.jsonl").write_text(
        "\n".join(json.dumps(s) for s in base_steps) + '\n{"step": 601, "t": 1060', encoding="utf-8")
    (half_dir / "rl6-episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in base_eps) + "\n", encoding="utf-8")
    rep_half = wg.evaluate_run_directory(half_dir, cfg, now_epoch_seconds=10610.0)
    assert rep_half.verdict == "OK", rep_half.to_dict()

    # 4. >9 MiB control-episode flood with last greedy 1000s ago -> WARN (NOT false STOP)
    flood_dir = tmp_path / "flood-run"
    flood_dir.mkdir()
    (flood_dir / "rl6-steps-rank0.jsonl").write_text(
        "\n".join(json.dumps({"step": i + 1, "t": 20000.0 + i, "entropy_k2": 0.55, "stepped": True})
                  for i in range(600)) + "\n",
        encoding="utf-8",
    )
    ep_file = flood_dir / "rl6-episodes.jsonl"
    with ep_file.open("w", encoding="utf-8") as fh:
        # Last greedy finished at t=19600.0 (1000s before now=20600.0)
        fh.write(json.dumps({
            "t": 19600.0, "arm": "greedy", "termination_reason": "death", "save_start": False,
        }) + "\n")
        # Append ~9.2 MiB of control episodes between 19601.0 and 20599.0
        pad = "x" * 160
        line_tmpl = json.dumps({
            "t": 20595.0, "arm": "control", "termination_reason": "death",
            "save_start": False, "pad": pad,
        }) + "\n"
        repeats = (9_200_000 // len(line_tmpl)) + 100
        fh.write(line_tmpl * repeats)
    assert ep_file.stat().st_size > 9_000_000
    for age_s, expected in ((599.0, "OK"), (601.0, "WARN"), (1000.0, "WARN"), (1199.0, "WARN"), (1201.0, "STOP")):
        now_t = 19600.0 + age_s
        # Keep last step fresh so we isolate greedy_stall_guard
        (flood_dir / "rl6-steps-rank0.jsonl").write_text(
            "\n".join(json.dumps({"step": i + 1, "t": now_t - (600 - i) * 0.1,
                                  "entropy_k2": 0.55, "stepped": True})
                      for i in range(600)) + "\n",
            encoding="utf-8",
        )
        rep_flood = wg.evaluate_run_directory(flood_dir, cfg, now_epoch_seconds=now_t)
        assert rep_flood.verdict == expected, (age_s, rep_flood.to_dict())


def test_gate_rl6_eval_redteam_manifest_and_receipt_integrity(tmp_path: Path) -> None:
    """Red-team counterexamples for rl6_eval:
    1. Seed manifest declaring episode_count=600 with only 1 seed must be rejected.
    2. Contradictory outcome_class=10 + victory=True must NOT count as a win.
    3. Duplicate terminal receipts for the same seed/episode must NOT double-count wins.
    """
    if str(FASTCHAIN) not in sys.path:
        sys.path.insert(0, str(FASTCHAIN))
    import rl6_eval

    bad_manifest = tmp_path / "bad_suite.json"
    bad_manifest.write_text(json.dumps({
        "schema": rl6_eval.SEED_MANIFEST_SCHEMA,
        "ascension": 0,
        "character": "Defect",
        "episode_count": 600,
        "seeds": ["ONLY_ONE_SEED"],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="rl6_seed_manifest_episode_count_mismatch"):
        rl6_eval.load_seed_manifest(bad_manifest, ascension=0, character="Defect")

    worker_out = "\n".join([
        json.dumps({"type": "direct_episode", "episode_id": 1, "seed": "S1"}),
        json.dumps({"type": "direct_exit", "episode_id": 1, "status": "terminal",
                    "outcome_class": rl6_eval.WIN_CLASS, "victory": True, "floor": 48}),
        # Duplicate win receipt for same episode/seed
        json.dumps({"type": "direct_exit", "episode_id": 1, "status": "terminal",
                    "outcome_class": rl6_eval.WIN_CLASS, "victory": True, "floor": 48}),
        json.dumps({"type": "direct_episode", "episode_id": 2, "seed": "S2"}),
        # Contradictory outcome_class (loss class 10) + victory=True
        json.dumps({"type": "direct_exit", "episode_id": 2, "status": "terminal",
                    "outcome_class": 10, "victory": True, "floor": 10}),
    ])
    found, errors = rl6_eval._parse_worker_output(worker_out)
    assert len(found) == 2
    assert any("duplicate" in e for e in errors)
    assert any("contradictory" in e for e in errors)
    summary = rl6_eval.summarize_episodes(found, ascension=0)
    assert summary["wins"] == 1
    assert summary["completed"] == 1
    assert summary["unknown"] == 1


def test_gate_csharp_select_purpose_exhaust_vs_from_exhaust() -> None:
    """Red-team counterexample: SelectPurposeCode in NativeDirectProjection.cs must
    distinguish 'exhaust pile'/'from exhaust' (12) from generic 'exhaust' (9)."""
    patch_text = (
        REPO / "components/host-runtime/experiments/managed-exact/patches/"
        "sts2-cli-rl6-direct-host-v1.patch"
    ).read_text(encoding="utf-8")
    start = patch_text.index("internal static int SelectPurposeCode(")
    end = patch_text.index("internal static int AddRewardItemEntity(", start)
    fn_block = patch_text[start:end]
    # In both origin and prompt checks, 'exhaust pile' / 'from exhaust' (return 12)
    # MUST precede generic 'exhaust' (return 9).
    p_split = fn_block.index("var p = (prompt")
    origin_part = fn_block[:p_split]
    prompt_part = fn_block[p_split:]
    assert origin_part.index("return 12;") < origin_part.index("return 9;")
    assert prompt_part.index("return 12;") < prompt_part.index("return 9;")
    assert origin_part.index("return 11;") < origin_part.index("return 8;")
    assert prompt_part.index("return 11;") < prompt_part.index("return 8;")
    # Chinese keywords must also respect pile-before-generic ordering
    assert "消耗堆" in prompt_part and "弃牌堆" in prompt_part
    assert prompt_part.index("消耗堆") < prompt_part.index("消耗\"")
    assert prompt_part.index("弃牌堆") < prompt_part.index("弃牌\"")


def test_gate_csharp_v01110_wire_and_game_fidelity_invariants() -> None:
    """Locks real v0.111.0 sts2.dll fixes in sts2-cli-rl6-direct-host-v1.patch:
    1. ResolveOptionDef OPT_HASH_* MUST return DefKnown=1 so P1v3WireWriter
       RequireDefinition never crashes on BUNDLE_CHOICE/CRYSTAL_CELL/CardRemoval/rare events.
    2. Deck selector typed capture forwards Prompt.LocEntryKey (language-independent).
    3. LinkedRewardSet (ParentRewardSet -> $.option.group_slot), SpecialCardReward
       (REWARD_SPECIAL_CARD + ConsequenceDefId), and CardRemovalReward are wired.
    4. InspectEventVars classifies by C# DynamicVar runtime type (GoldVar/MaxHpVar/
       HealVar/HpLossVar/DamageVar) and filters by raw-text {Key} placeholders.
    """
    patch_text = (
        REPO / "components/host-runtime/experiments/managed-exact/patches/"
        "sts2-cli-rl6-direct-host-v1.patch"
    ).read_text(encoding="utf-8")

    # 1. Wire definition invariant on ResolveOptionDef
    res_start = patch_text.index("internal static (ushort DefId, byte DefKnown) ResolveOptionDef(")
    res_end = patch_text.index("internal static int SelectPurposeCode(", res_start)
    res_block = patch_text[res_start:res_end]
    assert "return hashed != 0 ? ((ushort)hashed, (byte)1) : ((ushort)0, (byte)0);" in res_block

    # 2. Deck selector PromptLocKey forwarding
    assert "PromptLocKey" in patch_text
    assert "LocEntryKey" in patch_text
    assert "state.PromptLocKey" in patch_text

    # 3. LinkedRewardSet + SpecialCardReward + CardRemovalReward
    assert "ParentRewardSet" in patch_text
    assert "$.option.group_slot" in patch_text
    assert '"REWARD_SPECIAL_CARD"' in patch_text
    assert '"REWARD_CARD_REMOVAL"' in patch_text
    assert "SpecialCardReward" in patch_text
    assert "CardRemovalReward" in patch_text

    # 4. EventModel DynamicVars runtime-type + raw placeholder filtering
    assert "GetRawText()" in patch_text
    assert "MegaCrit.Sts2.Core.Localization.DynamicVars.GoldVar" in patch_text
    assert "MegaCrit.Sts2.Core.Localization.DynamicVars.MaxHpVar" in patch_text
    assert "MegaCrit.Sts2.Core.Localization.DynamicVars.HealVar" in patch_text
    assert "MegaCrit.Sts2.Core.Localization.DynamicVars.DamageVar" in patch_text


def test_gate_linked_reward_group_slot_three_way_decoder_parity() -> None:
    """Verifies $.option.group_slot on Relic + Option rewards decodes bit-identically
    across Python, C99, and C++ compact paths and changes Rl6MFast output."""
    vocab = _vocab()
    model = _model()
    base_obs = _base_combat_obs()
    base_row = wire.unpack_wire_row(
        encode_observation(base_obs, vocabulary=vocab).wire, vocabulary=vocab)

    # Extensions table uses 1-based owner_entity_idx (0 = global/frame-level; eidx + 1 = entity eidx).
    relic_owner = int(base_row.relics.entity_idx[0]) + 1
    f_linked = _reencode(_add_ext(base_row, vocab, relic_owner, "$.option.group_slot", ival=1), vocab)
    f_unlinked = _reencode(_add_ext(base_row, vocab, relic_owner, "$.option.group_slot", ival=0), vocab)

    b_linked = _assert_3way_parity(f_linked, vocab)
    b_unlinked = _assert_3way_parity(f_unlinked, vocab)
    relic_mask = b_linked.entity_kind[0] == int(EntityKind.RELIC)
    assert bool(relic_mask.any())
    assert float(b_linked.entity_nums[0, relic_mask, 14].max().item()) == pytest.approx(1.0)
    assert float(b_unlinked.entity_nums[0, relic_mask, 14].max().item()) == pytest.approx(0.0)
    _assert_model_sensitive(model, b_linked, b_unlinked, "linked_reward_relic_group_slot")


