"""End-to-end P1v3 wire -> columnar page -> Rl6GpuBatch -> RL6 learner test.

The test takes the real RL5 public observations used by the P1v3 contract suite
(combat, draw-pile combat, shop, event, card-select, map, an unknown new card
and the A0/A10 terminal progress states), encodes them through
``stpd/p1-v3-wire-1``, packs them into an immutable mmap page, converts the page
to Track 2's dense batch and then runs both MFast candidates through a full
forward/backward, an E2-style PPO step and an audited distillation step.

The A10 floor-49 terminal is the two-witness/three-witness split the 53-class
head exists for: the label is derived from ``reward.py`` through
``outcome_class_for_terminal`` rather than hard-coded here.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time

import numpy as np
import pytest
import torch

# Real RL5 public fixtures shared with the P1v3 contract / input suites.
from test_p1_input_r18 import claws, trial
from test_p1_input_r19 import sphere
from test_p1_input_v2 import combat_with_draw_pile, public_state
from test_p1_v3_contract import (
    combat_observation,
    combat_vocabulary,
    event_observation,
    map_observation,
    select_observation,
    shop_observation,
)
from torch import Tensor, nn
from torch.nn import functional as F

from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    check_zero_lag_logp_parity,
)
from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast, Rl6ModelConfig
from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import (
    ACTION_NUMERIC_FEATURES,
    ACTION_PREVIEW_DAMAGE_MAX_INDEX,
    ACTION_PREVIEW_DAMAGE_MIN_INDEX,
    ENTITY_INTENT_HISTORY_SLOT_SIGNATURE_INDEX,
    ENTITY_NUMERIC_FEATURES,
    GLOBAL_CARDS_PLAYED_INDEX,
    GLOBAL_NUMERIC_FEATURES,
    TEXT_SEPARATOR_ID,
    ColumnarWirePage,
    PageError,
    open_page,
    wire_rows_to_gpu_batch,
    write_page,
)
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.vocab import Vocabulary, vocabulary_from_observations
from stpd.rl.rl6_heads import (
    OUTCOME_CLASSES,
    discrete_lambda_targets,
    legal_outcome_mask,
    outcome_class_for_terminal,
)
from stpd.rl.rl6_trainer import (
    Rl6PpoTargets,
    Rl6TrainConfig,
    rl6_distill_step,
    rl6_ppo_step,
)

COST_FEATURE = ENTITY_NUMERIC_FEATURES.index("cost")
A0_FLOOR48_CLASS = 48
A10_FLOOR49_CLASS = 52


def _terminal_observation(ascension: int, floor: int, bosses: int) -> dict:
    """A combat decision at public terminal progress with `bosses` witnesses."""
    observation = copy.deepcopy(combat_observation())
    run = observation["run"]["content"]
    run["ascension"] = ascension
    run["floor"] = floor
    definitions = ("HEXAGHOST", "CHAMP", "AWAKENED_ONE", "DOUBLE_BOSS")
    # The roster lists the act's Boss encounters; it is not clearance progress.
    run["bosses"] = [
        {"definition_id": definitions[index], "name": definitions[index].title(),
         "order": index + 1}
        for index in range(max(1, bosses))
    ]
    run["boss_clearance"] = {
        "witnesses": [
            {"kind": "completed_boss_reward", "act": index + 1,
             "boss_id": definitions[index]}
            for index in range(bosses)
        ],
    }
    return observation


def _pipeline_observations() -> dict[str, dict]:
    return {
        "combat_unknown_card": combat_observation(),
        "draw": combat_with_draw_pile(),
        "shop": shop_observation(),
        "event": event_observation(),
        "select": select_observation(),
        "map": map_observation(),
        "public_state": public_state(),
        "trial": trial(),
        "claws": claws(),
        "sphere": sphere(),
        "a0_floor48": _terminal_observation(0, 48, 2),
        "a10_floor49": _terminal_observation(10, 49, 3),
    }


def _encoded_rows() -> tuple[list[str], list[schema.P1v3Row], list[bytes], Vocabulary]:
    observations = _pipeline_observations()
    vocabulary = vocabulary_from_observations(list(observations.values()))
    names = list(observations)
    encoded = [encode_observation(observation, vocabulary=vocabulary)
               for observation in observations.values()]
    return names, [item.row for item in encoded], [item.wire for item in encoded], vocabulary


def _pipeline_batch(vocabulary: Vocabulary, *,
                    include_sphere: bool = False) -> Rl6GpuBatch:
    names, rows, _, _ = _encoded_rows()
    selected = [row for name, row in zip(names, rows, strict=True)
                if include_sphere or name != "sphere"]
    return wire_rows_to_gpu_batch(selected, vocabulary=vocabulary)


def _true_labels(batch: Rl6GpuBatch) -> Tensor:
    labels: list[int] = []
    for index in range(batch.batch_size):
        ascension = int(batch.ascension[index]) if batch.ascension is not None else 0
        floor = int(batch.floor[index]) if batch.floor is not None else 0
        bosses = int(batch.bosses_cleared[index]) if batch.bosses_cleared is not None else 0
        legal = legal_outcome_mask(ascension, floor, bosses)
        if ascension == 10 and floor >= 49 and bosses >= 3:
            label = outcome_class_for_terminal(ascension=10, result="loss", floor=49,
                                               bosses_cleared=3)
            assert label == A10_FLOOR49_CLASS
        elif ascension == 0 and floor == 48:
            label = outcome_class_for_terminal(ascension=0, result="loss", floor=48,
                                               bosses_cleared=2)
            assert label == A0_FLOOR48_CLASS
        else:
            label = int(legal.nonzero()[0])
        assert 0 <= label < OUTCOME_CLASSES
        assert bool(legal[label])
        labels.append(label)
    return torch.tensor(labels, dtype=torch.long)


def _noncombat_rows(batch: Rl6GpuBatch) -> Tensor:
    """Public domain flag from the bridge's scene-family global feature.

    A missing scene family is not combat (a combat decision always carries its
    family), but the trainer itself still refuses to guess: this helper is the
    caller's explicit admission decision.
    """
    from stpd.p1.v3.batch import GLOBAL_SCENE_FAMILY_INDEX
    from stpd.p1.v3.schema import SceneFamily

    family = batch.global_nums[:, GLOBAL_SCENE_FAMILY_INDEX]
    present = batch.global_mask[:, GLOBAL_SCENE_FAMILY_INDEX] == 1
    return (~present) | (family.long() != int(SceneFamily.COMBAT))


def _ppo_targets(model: Rl6MFast, batch: Rl6GpuBatch, *,
                 terminal_rows: tuple[int, ...] = (),
                 old_logp_shift: float = 0.0) -> Rl6PpoTargets:
    with torch.no_grad():
        output = model(batch)
    logp = output.scores.float().masked_fill(~batch.action_valid, -torch.inf).log_softmax(-1)
    actions = batch.action_valid.long().argmax(1)
    old_logp = logp.gather(1, actions[:, None])[:, 0] + old_logp_shift
    terminal_mask = torch.zeros(batch.batch_size, dtype=torch.bool)
    terminal_mask[list(terminal_rows)] = True
    return Rl6PpoTargets(
        actions=actions,
        old_logp=old_logp.detach(),
        advantages=torch.linspace(-0.5, 0.5, batch.batch_size),
        outcome_classes=_true_labels(batch),
        hp_targets=torch.full((batch.batch_size,), 10.0),
        policy_mask=torch.ones(batch.batch_size, dtype=torch.bool),
        terminal_mask=terminal_mask,
        td_mask=~terminal_mask,
        hp_mask=torch.ones(batch.batch_size, dtype=torch.bool),
        noncombat=_noncombat_rows(batch),
    )


def _optimizer(model: Rl6MFast, lr: float = 3.0e-4,
               head_lr: float = 1.0e-3) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameter_groups(lr, head_lr))


def _all_batch_tensors(batch: Rl6GpuBatch) -> dict[str, Tensor | None]:
    return {name: getattr(batch, name) for name in batch.__dict__}


def _assert_batches_equal(left: Rl6GpuBatch, right: Rl6GpuBatch) -> None:
    for name, value in _all_batch_tensors(left).items():
        other = getattr(right, name)
        if value is None:
            assert other is None, name
            continue
        assert other is not None and torch.equal(value, other), name


# ---------------------------------------------------------------------------
# immutable page store


def test_columnar_page_is_immutable_zero_copy_and_crc_checked(tmp_path):
    _, rows, raw_rows, vocabulary = _encoded_rows()
    page = ColumnarWirePage.build(raw_rows, page_id="wave2a-e2e-page")
    assert page.page_id == "wave2a-e2e-page"
    assert page.row_count == len(rows)
    assert page.bytes_total == sum(len(raw) for raw in raw_rows)
    assert page.row_offsets[0] == 0 and page.row_offsets[-1] == page.bytes_total
    cumulative = np.cumsum([len(raw) for raw in raw_rows]).tolist()
    assert page.row_offsets == (0, *cumulative)
    for index, raw in enumerate(raw_rows):
        assert page.digest(index) == hashlib.sha256(raw).digest()
        assert bytes(page.row(index)) == raw
    # Zero-copy: the slice points into the same backing object, read-only.
    view = page.row(0)
    assert view.obj is page.data.obj
    assert view.readonly
    with pytest.raises(TypeError):
        view[0] = 0  # type: ignore[index]
    with pytest.raises(AttributeError, match="immutable"):
        page.page_id = "other"  # type: ignore[misc]
    with pytest.raises(IndexError):
        page.row(page.row_count)

    path = write_page(page, tmp_path / "page.p1v3")
    assert not list(tmp_path.glob(".*tmp*"))
    opened = open_page(path, vocabulary=vocabulary, full=True)
    try:
        assert opened.page_id == page.page_id
        assert opened.row_offsets == page.row_offsets
        assert opened.row_digests == page.row_digests
        assert opened.bytes_total == page.bytes_total
        assert opened.page_sha256 == page.page_sha256
        assert bytes(opened.row(0)) == raw_rows[0]
        assert opened.row(0).obj is opened.data.obj
        decoded = opened.decode(0, vocabulary=vocabulary)
        assert wire.pack_wire_row(decoded) == raw_rows[0]
        opened.verify(vocabulary=vocabulary, full=True)
    finally:
        opened.close()

    original = path.read_bytes()
    corruptions = {
        "page_crc": (200, 0xFF),
        "page_magic": (0, 0xFF),
        "page_index_crc": (len(original) - 1, 0xFF),
    }
    for code, (offset, mask) in corruptions.items():
        mutated = bytearray(original)
        mutated[offset] ^= mask
        broken = tmp_path / f"{code}.p1v3"
        broken.write_bytes(mutated)
        with pytest.raises(PageError, match=code):
            open_page(broken)
    truncated = tmp_path / "truncated.p1v3"
    truncated.write_bytes(original[:100])
    with pytest.raises(PageError, match="page_truncated"):
        open_page(truncated)
    short = tmp_path / "short.p1v3"
    short.write_bytes(original[:160])
    with pytest.raises(PageError, match="page_length"):
        open_page(short)
    # A same-length data corruption is caught by the CRC before any digest check.
    tampered = bytearray(original)
    tampered[144 + 500] ^= 0x01
    broken = tmp_path / "payload.p1v3"
    broken.write_bytes(tampered)
    with pytest.raises(PageError, match="page_crc"):
        open_page(broken, full=True)


# ---------------------------------------------------------------------------
# wire -> dense batch semantics


def test_bridge_preserves_tristate_ordering_variable_actions_and_text():
    observation = copy.deepcopy(combat_observation())
    # c3 loses the optional cost leaf -> MISSING; c4 keeps "X" -> N/A; c1 is
    # VALUE. Track 2's mask codes are 0 N/A, 1 present, 2 missing (the wire's
    # TriState codes differ, so this also pins the translation).
    for card in observation["scene"]["content"]["hand"]:
        if card["entity_id"] == "c3":
            card.pop("cost", None)
    vocabulary = combat_vocabulary()
    encoded = encode_observation(observation, vocabulary=vocabulary)
    row = encoded.row
    batch = wire_rows_to_gpu_batch(row, vocabulary=vocabulary)
    batch.validate(Rl6ModelConfig())

    assert batch.scene_len == 128 and batch.action_len == 32
    expected_scene = (
        int(row.entities.count)
        + int(row.statuses.count)
        + int(row.run_bosses.count)
        + int(row.event.count)
    )
    assert int(batch.scene_valid.sum()) == expected_scene
    cards = int(row.cards.count)
    cost_masks = {int(value) for value in batch.entity_num_mask[0, :cards, COST_FEATURE]}
    assert cost_masks == {0, 1, 2}
    for index in range(cards):
        if int(batch.entity_num_mask[0, index, COST_FEATURE]) != 1:  # not present
            assert float(batch.entity_nums[0, index, COST_FEATURE]) == 0.0

    hand = row.views.entity_idx[row.views.role == int(schema.ViewRole.HAND)]
    draw = row.views.entity_idx[row.views.role == int(schema.ViewRole.DRAW)]
    deck = row.views.entity_idx[row.views.role == int(schema.ViewRole.DECK)]
    assert bool(batch.pos_mask[0, hand].all())
    assert not bool(batch.pos_mask[0, draw].any())
    deck_only = sorted({int(value) for value in deck} - {int(value) for value in hand})
    assert not bool(batch.pos_mask[0, deck_only].any())
    # A deck-only row (the public-state fixture) gets no RoPE position either.
    public_row = encode_observation(public_state(), vocabulary=vocabulary).row
    public_batch = wire_rows_to_gpu_batch(public_row)
    public_deck = public_row.views.entity_idx[
        public_row.views.role == int(schema.ViewRole.DECK)]
    assert public_deck.size and not bool(public_batch.pos_mask[0, public_deck].any())
    assert torch.equal(batch.entity_pos[0, hand],
                       torch.as_tensor(row.views.order_index[
                           row.views.role == int(schema.ViewRole.HAND)]).long())

    # Action 0 has one target preview; action 2 has five targets and five
    # (damage-missing) previews: counts, aggregate mask and aggregate total.
    preview_counts = row.actions.preview_count
    single = int(np.flatnonzero(preview_counts == 1)[0])
    multi = int(np.flatnonzero(preview_counts == 5)[0])
    assert float(batch.action_nums[0, single, 1]) == 1.0
    assert float(batch.action_nums[0, single, 2]) == 1.0
    assert int(batch.action_num_mask[0, single, 6]) == 1  # present
    assert float(batch.action_nums[0, single, 6]) == 6.0
    assert float(batch.action_nums[0, multi, 1]) == 5.0
    assert float(batch.action_nums[0, multi, 2]) == 5.0
    assert int(batch.action_num_mask[0, multi, 6]) == 2  # missing
    assert float(batch.action_nums[0, multi, 6]) == 0.0
    assert int(batch.action_dst_idx[0, single]) == int(row.previews.target_entity_idx[0])
    assert int(batch.action_src_idx[0, single]) >= 0

    # Unknown definition keeps text; a complete vocabulary never calls the encoder.
    assert batch.text_ids is not None and batch.text_valid is not None
    assert batch.text_owner is not None
    unknown_card = int(row.cards.entity_idx[row.cards.def_known == 0][0])
    owners = [int(value) for value in batch.text_owner]
    assert unknown_card in owners
    text_index = owners.index(unknown_card)
    tokens = batch.text_ids[text_index][batch.text_valid[text_index]]
    name = row.texts.text(int(row.cards.name_ref[
        row.cards.entity_idx == unknown_card][0])).encode("utf-8")
    assert tokens[:len(name)].tolist() == [value + 1 for value in name]
    assert int(tokens[len(name)]) == TEXT_SEPARATOR_ID
    complete = vocabulary.extend({"card": ["UNKNOWN_NEW_CARD"]})
    no_text = wire_rows_to_gpu_batch(
        encode_observation(combat_observation(), vocabulary=complete).row)
    assert no_text.text_ids is None and no_text.text_owner is None

    # Every accepted input form produces the identical dense batch.
    from_bytes = wire_rows_to_gpu_batch(encoded.wire, vocabulary=vocabulary)
    from_frame = wire_rows_to_gpu_batch(
        wire.pack_wire_batch([encoded.row]), vocabulary=vocabulary)
    from_page = wire_rows_to_gpu_batch(
        ColumnarWirePage.build([encoded.wire]), vocabulary=vocabulary)
    for candidate in (from_bytes, from_frame, from_page):
        _assert_batches_equal(batch, candidate)


def test_bridge_runs_host_validation_before_any_device_move(monkeypatch):
    import stpd.p1.v3.batch as batch_module

    calls: list[str] = []
    original = batch_module.validate_batch_host

    def spy(batch, config):
        calls.append(batch.entity_kind.device.type)
        return original(batch, config)

    monkeypatch.setattr(batch_module, "validate_batch_host", spy)
    vocabulary = combat_vocabulary()
    row = encode_observation(combat_observation(), vocabulary=vocabulary).row
    wire_rows_to_gpu_batch(row, vocabulary=vocabulary)
    assert calls == ["cpu"]


def test_act_boss_roster_is_not_cumulative_bosses_cleared():
    """Act 1 Floor 5 with one Boss on the map roster means zero clears."""
    observation = combat_observation()
    assert observation["run"]["content"]["act"] == 1
    assert observation["run"]["content"]["floor"] == 5
    assert len(observation["run"]["content"]["bosses"]) == 1
    vocabulary = combat_vocabulary()
    row = encode_observation(observation, vocabulary=vocabulary).row
    assert row.run_bosses.count == 1
    batch = wire_rows_to_gpu_batch(row, vocabulary=vocabulary)
    assert batch.bosses_cleared.tolist() == [0]
    assert bool(legal_outcome_mask(10, 5, 0)[10])
    assert not bool(legal_outcome_mask(10, 5, 1)[10])


def test_confirmed_cumulative_boss_witnesses_distinguish_a10_floor49_and_golden_compass():
    vocabulary = combat_vocabulary()

    def bridge(observation):
        row = encode_observation(observation, vocabulary=vocabulary).row
        return row, wire_rows_to_gpu_batch(row, vocabulary=vocabulary)

    # The roster never contributes: Act 1 Floor 5 remains 0 even with 1 Boss.
    two = _terminal_observation(10, 49, 2)
    three = _terminal_observation(10, 49, 3)
    row_two, batch_two = bridge(two)
    row_three, batch_three = bridge(three)
    assert row_two.run_bosses.count == 2 and row_three.run_bosses.count == 3
    assert batch_two.bosses_cleared.tolist() == [2]
    assert batch_three.bosses_cleared.tolist() == [3]

    # Deduped by (act, boss_id): a repeated witness does not add progress, while
    # two different Bosses in the same act do (A10 DoubleBoss).
    duplicate = _terminal_observation(10, 49, 2)
    duplicate["run"]["content"]["boss_clearance"]["witnesses"].append(
        {"kind": "completed_boss_reward", "act": 1, "boss_id": "HEXAGHOST"})
    assert bridge(duplicate)[1].bosses_cleared.tolist() == [2]
    same_act = _terminal_observation(10, 49, 2)
    same_act["run"]["content"]["boss_clearance"]["witnesses"] = [
        {"kind": "completed_boss_reward", "act": 4, "boss_id": "AWAKENED_ONE"},
        {"kind": "completed_boss_reward", "act": 4, "boss_id": "DOUBLE_BOSS"},
    ]
    assert bridge(same_act)[1].bosses_cleared.tolist() == [2]

    # Golden Compass: Act 2 Floor 35 with only the Act-1 Boss confirmed is one
    # witness even though the Act-2 roster names two Bosses.
    golden = copy.deepcopy(combat_observation())
    run = golden["run"]["content"]
    run["act"] = 2
    run["floor"] = 35
    run["ascension"] = 0
    run["bosses"] = [
        {"definition_id": "AUTOMATON", "name": "Automaton", "order": 0},
        {"definition_id": "CHAMP", "name": "Champ", "order": 1},
    ]
    run["boss_clearance"] = {
        "witnesses": [{"kind": "public_act_advance", "act": 1,
                       "boss_id": "HEXAGHOST"}]}
    golden_row, golden_batch = bridge(golden)
    assert golden_row.run_bosses.count == 2
    assert golden_batch.bosses_cleared.tolist() == [1]
    assert bool(legal_outcome_mask(0, 35, 1)[50])


def test_model_input_preserves_cards_played_intent_history_and_per_target_previews():
    vocabulary = combat_vocabulary()

    def bridge(observation):
        row = encode_observation(observation, vocabulary=vocabulary).row
        return row, wire_rows_to_gpu_batch(row, vocabulary=vocabulary)

    base_row, base = bridge(combat_observation())
    assert float(base.global_nums[0, GLOBAL_CARDS_PLAYED_INDEX]) == 1.0
    assert int(base.global_mask[0, GLOBAL_CARDS_PLAYED_INDEX]) == 1
    # turn_number and free travel are public Markov facts, not hidden state.
    from stpd.p1.v3.batch import GLOBAL_TURN_INDEX
    assert float(base.global_nums[0, GLOBAL_TURN_INDEX]) == 3.0
    assert float(base.global_nums[0, GLOBAL_NUMERIC_FEATURES.index(
        "free_travel_times_used")]) == 1.0
    assert float(base.global_nums[0, GLOBAL_NUMERIC_FEATURES.index(
        "free_travel_used_up")]) == 0.0

    more_cards = copy.deepcopy(combat_observation())
    more_cards["scene"]["content"]["context"]["cards_played_this_turn"] = 2
    _, changed_cards = bridge(more_cards)
    assert float(changed_cards.global_nums[0, GLOBAL_CARDS_PLAYED_INDEX]) == 2.0
    assert not torch.equal(base.global_nums, changed_cards.global_nums)

    changed_history = copy.deepcopy(combat_observation())
    entry = changed_history["scene"]["content"]["context"]["enemies"][0][
        "intent_history"][0]
    entry["label"] = "A different rendered intent"
    entry["description"] = "Deal 9 damage."
    history_row, history_batch = bridge(changed_history)
    cultist = vocabulary.def_id("enemy", "CULTIST")
    enemy_index = int(base_row.enemies.entity_idx[
        np.flatnonzero(base_row.enemies.def_id == cultist)[0]])
    signature_feature = ENTITY_INTENT_HISTORY_SLOT_SIGNATURE_INDEX
    assert float(base.entity_nums[0, enemy_index, signature_feature]) != float(
        history_batch.entity_nums[0, enemy_index, signature_feature])
    assert not torch.equal(base.entity_nums, history_batch.entity_nums)

    first = copy.deepcopy(combat_observation())
    second = copy.deepcopy(combat_observation())
    first["catalog"][0]["previews"] = [
        {"target_entity_id": "e1", "damage": 6},
        {"target_entity_id": "e2", "damage": 2},
    ]
    second["catalog"][0]["previews"] = [
        {"target_entity_id": "e1", "damage": 4},
        {"target_entity_id": "e2", "damage": 4},
    ]
    first_row, first_batch = bridge(first)
    second_row, second_batch = bridge(second)
    assert int(first_row.actions.preview_count[0]) == 2
    assert int(second_row.actions.preview_count[0]) == 2
    # The aggregate total is identical; the distribution is not.
    assert float(first_batch.action_nums[0, 0, 6]) == float(
        second_batch.action_nums[0, 0, 6]) == 8.0
    assert float(first_batch.action_nums[0, 0, ACTION_PREVIEW_DAMAGE_MAX_INDEX]) == 6.0
    assert float(second_batch.action_nums[0, 0, ACTION_PREVIEW_DAMAGE_MAX_INDEX]) == 4.0
    assert float(first_batch.action_nums[0, 0, ACTION_PREVIEW_DAMAGE_MIN_INDEX]) == 2.0
    assert float(second_batch.action_nums[0, 0, ACTION_PREVIEW_DAMAGE_MIN_INDEX]) == 4.0
    assert not torch.equal(first_batch.action_nums, second_batch.action_nums)
    assert not torch.equal(first_batch.entity_nums, second_batch.entity_nums)


def test_long_tail_rows_are_never_truncated_and_page_roundtrips(tmp_path):
    big = sphere()
    cells = [{"entity_id": f"cell-{x}-{y}", "x": x, "y": y, "cleared": x == 0,
              **({"empty": y != 2} if x == 0 else {})}
             for y in range(20) for x in range(20)]
    surface = big["scene"]["content"]["surface"]
    surface["cells"] = cells
    surface["width"] = surface["height"] = 20
    big["catalog"] = [
        {"choice_id": f"c-{tool['tool']}-{cell['x']}-{cell['y']}",
         "kind": "event.choose", "subject": cell["entity_id"],
         "target": tool["entity_id"],
         "label": f"{tool['label']} at ({cell['x']}, {cell['y']})", "mapped": True}
        for tool in surface["tools"] for cell in cells]
    vocabulary = vocabulary_from_observations([big])
    encoded = encode_observation(big, vocabulary=vocabulary)
    batch = wire_rows_to_gpu_batch(encoded.row, vocabulary=vocabulary)
    batch.validate(Rl6ModelConfig())
    assert encoded.row.entities.count == 409
    assert encoded.row.actions.count == 800
    expected_scene = (
        int(encoded.row.entities.count)
        + int(encoded.row.statuses.count)
        + int(encoded.row.run_bosses.count)
        + int(encoded.row.event.count)
    )
    assert batch.scene_len == expected_scene  # beyond the 256 common bucket: exact
    assert batch.action_len == 800  # beyond the 64 common bucket: exact
    assert int(batch.scene_valid.sum()) == expected_scene
    assert int(batch.action_valid.sum()) == 800

    page = ColumnarWirePage.build([encoded.wire])
    path = write_page(page, tmp_path / "long.p1v3")
    opened = open_page(path, vocabulary=vocabulary, full=True)
    try:
        assert opened.bytes_total == encoded.byte_size
        decoded = opened.decode(0, vocabulary=vocabulary)
        assert decoded.actions.count == 800
        assert decoded.entities.count == 409
    finally:
        opened.close()


# ---------------------------------------------------------------------------
# MFast forward / backward / PPO for both candidates


@pytest.mark.parametrize("config_factory", [Rl6ModelConfig.mfast_256,
                                            Rl6ModelConfig.mfast_192])
def test_mfast_forward_backward_and_ppo_step(config_factory):
    _, rows, _, vocabulary = _encoded_rows()
    batch = _pipeline_batch(vocabulary)
    batch.validate(Rl6ModelConfig())
    config = config_factory()
    torch.manual_seed(11)
    model = Rl6MFast(config)
    with torch.no_grad():  # the heads start at zero; give them a gradient path
        for readout in (model.outcome_hp.outcome, model.outcome_hp.hp):
            readout.mlp[-1].weight.normal_(0.0, 0.05)
    model.train()
    ema = copy.deepcopy(model).eval()

    # Direct forward/backward reaches the trunk, the score head and both heads.
    valid = batch.action_valid
    output = model(batch)
    loss = (output.scores.float().masked_fill(~valid, 0.0).sum()
            + torch.logsumexp(output.outcome_logits, dim=-1).sum()
            + output.hp.square().sum())
    loss.backward()
    for module in (model.layers[0].qkv, model.cross_layers[0].query,
                   model.score_head[0], model.outcome_hp.outcome.mlp[-1],
                   model.outcome_hp.hp.mlp[-1]):
        assert module.weight.grad is not None
        assert float(module.weight.grad.abs().sum()) > 0
    assert output.scores.dtype is torch.float32
    assert output.outcome_logits.dtype is torch.float32
    model.zero_grad(set_to_none=True)

    optimizer = _optimizer(model)
    before = {name: parameter.detach().clone()
              for name, parameter in model.named_parameters()}
    ema_before = {name: parameter.detach().clone()
                  for name, parameter in ema.named_parameters()}
    terminal_rows = (batch.batch_size - 2, batch.batch_size - 1)
    targets = _ppo_targets(model, batch, terminal_rows=terminal_rows)
    diagnostics = rl6_ppo_step(model, optimizer, ema, batch, targets,
                               Rl6TrainConfig(), update=0, validate_batch=True)
    assert diagnostics["stepped"] is True
    for name in ("loss", "policy_loss", "value_loss", "terminal_loss", "hp_loss",
                 "entropy_nats", "entropy_normalized", "approx_kl", "grad_norm"):
        assert math.isfinite(float(diagnostics[name])), name
    assert diagnostics["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert diagnostics["clip_low_fraction"] == 0.0
    assert diagnostics["clip_high_fraction"] == 0.0
    assert diagnostics["entropy_nats"] >= 0.0
    assert 0.0 <= diagnostics["entropy_normalized"] <= 1.0 + 1e-6
    assert diagnostics["policy_rows"] == len(rows) - 1  # sphere excluded
    assert diagnostics["combat_rows"] + diagnostics["noncombat_rows"] == len(rows) - 1
    assert diagnostics["combat_rows"] > 0 and diagnostics["noncombat_rows"] > 0
    for name in ("combat_top_p_gt_99", "noncombat_top_p_gt_99"):
        assert 0.0 <= float(diagnostics[name]) <= 1.0
    assert any(not torch.equal(parameter.detach(), before[name])
               for name, parameter in model.named_parameters())
    ema_parameters = dict(ema.named_parameters())
    assert any(not torch.equal(parameter.detach(), ema_before[name])
               for name, parameter in ema.named_parameters())
    assert any(not torch.equal(parameter.detach(), ema_parameters[name].detach())
               for name, parameter in model.named_parameters())

    # Cooling v2.1: the actor decays, the head group stays decoupled.
    cooling = Rl6TrainConfig(decay_mode="steps", decay_steps=100,
                             decay_start_fraction=0.5, decay_min_ratio=0.1)
    actor_rate, head_rate = cooling.learning_rates(80)
    assert actor_rate < cooling.learning_rate
    assert head_rate == pytest.approx(cooling.head_lr)
    cooled = rl6_ppo_step(model, optimizer, ema, batch, _ppo_targets(model, batch),
                          cooling, update=80)
    assert cooled["stepped"] is True
    assert cooled["lr_actor"] == pytest.approx(actor_rate)
    assert cooled["lr_head"] == pytest.approx(head_rate)
    assert cooled["head_lr_decoupled"] is True
    assert optimizer.param_groups[0]["lr"] == pytest.approx(actor_rate)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(head_rate)
    assert cooling.learning_rates(0)[1] == pytest.approx(cooling.head_lr)

    # PPO's pre-step target-KL gate skips the update and leaves weights/EMA alone.
    gated_model = copy.deepcopy(model)
    gated_optimizer = _optimizer(gated_model)
    gated_ema = copy.deepcopy(gated_model).eval()
    snapshot = {name: parameter.detach().clone()
                for name, parameter in gated_model.named_parameters()}
    ema_snapshot = {name: parameter.detach().clone()
                    for name, parameter in gated_ema.named_parameters()}
    gated_targets = _ppo_targets(gated_model, batch, old_logp_shift=-0.25)
    gated = rl6_ppo_step(
        gated_model, gated_optimizer, gated_ema, batch, gated_targets,
        Rl6TrainConfig(target_kl=1e-4), update=0)
    assert gated["kl_gate_triggered"] is True and gated["stepped"] is False
    assert float(gated["approx_kl"]) > 1e-4
    assert all(torch.equal(parameter.detach(), snapshot[name])
               for name, parameter in gated_model.named_parameters())
    assert all(torch.equal(parameter.detach(), ema_snapshot[name])
               for name, parameter in gated_ema.named_parameters())


# ---------------------------------------------------------------------------
# short policy distillation


def _distill_batch() -> tuple[Rl6GpuBatch, Tensor, Tensor]:
    vocabulary = combat_vocabulary()
    row = encode_observation(combat_observation(), vocabulary=vocabulary).row
    batch = wire_rows_to_gpu_batch([row] * 4)
    teacher = torch.zeros(batch.batch_size, batch.action_len)
    teacher[:, 2] = 0.7
    teacher[:, 0] = 0.1
    teacher[:, 1] = 0.1
    teacher[:, 3] = 0.05
    teacher[:, 4] = 0.05
    teacher = teacher.masked_fill(~batch.action_valid, 0.0)
    teacher = teacher / teacher.sum(-1, keepdim=True)
    return batch, teacher, _true_labels(batch)


def test_ppo_consumes_soft_lambda_targets_with_hard_terminal_rows_and_masks_illegal_logits():
    vocabulary = combat_vocabulary()
    row = encode_observation(combat_observation(), vocabulary=vocabulary).row
    batch = wire_rows_to_gpu_batch([row] * 4, vocabulary=vocabulary)
    batch.validate(Rl6ModelConfig())
    config = Rl6ModelConfig.mfast_192()
    torch.manual_seed(13)
    model = Rl6MFast(config)
    with torch.no_grad():
        for readout in (model.outcome_hp.outcome, model.outcome_hp.hp):
            readout.mlp[-1].weight.normal_(0.0, 0.05)
    optimizer = _optimizer(model)
    ema = copy.deepcopy(model).eval()

    torch.manual_seed(3)
    probabilities = torch.rand(4, OUTCOME_CLASSES).softmax(-1)
    boundary = torch.rand(OUTCOME_CLASSES).softmax(-1)
    soft, _advantage = discrete_lambda_targets(
        probabilities, boundary, gae_lambda=0.9, ascension=10)
    assert soft.shape == (4, OUTCOME_CLASSES)
    legal = legal_outcome_mask(10, 5, 0)
    illegal_a = 4  # floor-4 class was already passed at public floor 5
    illegal_b = 3
    assert not bool(legal[illegal_a]) and not bool(legal[illegal_b])
    legal_base = soft.masked_fill(~legal, 0.0)
    legal_base = legal_base / legal_base.sum(-1, keepdim=True)
    soft_a = 0.9 * legal_base
    soft_a[:, illegal_a] += 0.1
    soft_b = 0.9 * legal_base
    soft_b[:, illegal_b] += 0.1
    assert torch.allclose(soft_a.sum(-1), torch.ones(4))
    assert torch.allclose(soft_b.sum(-1), torch.ones(4))
    terminal = torch.tensor([False, False, False, True])
    with torch.no_grad():
        old_logp = model(batch, validate=False).scores.log_softmax(-1)[:, 0]
    targets = {
        "actions": torch.zeros(4, dtype=torch.long),
        "old_logp": old_logp,
        "advantages": torch.linspace(-0.5, 0.5, 4),
        "outcome_classes": torch.full((4,), 5, dtype=torch.long),
        "hp_targets": torch.full((4,), 10.0),
        "terminal_mask": terminal,
        "td_mask": ~terminal,
        "hp_mask": torch.ones(4, dtype=torch.bool),
    }
    with torch.no_grad():
        logits = model(batch, validate=False).outcome_logits
    assert torch.isneginf(logits[:, illegal_a]).all()
    assert torch.isneginf(logits[:, illegal_b]).all()
    twin = copy.deepcopy(model)
    twin_optimizer = _optimizer(twin)
    twin_ema = copy.deepcopy(twin).eval()
    diagnostics_a = rl6_ppo_step(
        model, optimizer, ema, batch, Rl6PpoTargets(outcome_soft=soft_a, **targets),
        Rl6TrainConfig(), update=0, validate_batch=True)
    assert diagnostics_a["stepped"] is True
    assert math.isfinite(float(diagnostics_a["value_loss"]))
    assert math.isfinite(float(diagnostics_a["terminal_loss"]))

    # The illegal mass is discarded and the legal distribution is renormalised:
    # moving it between two illegal classes cannot change the TD loss.
    diagnostics_b = rl6_ppo_step(
        twin, twin_optimizer, twin_ema, batch,
        Rl6PpoTargets(outcome_soft=soft_b, **targets),
        Rl6TrainConfig(), update=0, validate_batch=True)
    assert diagnostics_b["stepped"] is True
    assert diagnostics_b["value_loss"] == pytest.approx(
        diagnostics_a["value_loss"], rel=1e-6, abs=1e-7)
    assert diagnostics_b["terminal_loss"] == pytest.approx(
        diagnostics_a["terminal_loss"], rel=1e-6, abs=1e-7)


def test_pure_td_row_accepts_placeholder_hard_class_but_terminal_row_cannot():
    """MAJOR: hard-class legality applies only where hard supervision is used."""
    vocabulary = combat_vocabulary()
    row = encode_observation(combat_observation(), vocabulary=vocabulary).row
    batch = wire_rows_to_gpu_batch(row, vocabulary=vocabulary)
    assert int(batch.floor[0]) == 5 and int(batch.ascension[0]) == 10
    legal = legal_outcome_mask(10, 5, 0)
    assert not bool(legal[0])  # the placeholder class is illegal at Floor 5
    torch.manual_seed(19)
    weights = torch.rand(1, OUTCOME_CLASSES) * legal.float()
    soft = weights / weights.sum(-1, keepdim=True)
    assert bool((soft.masked_fill(~legal, 0.0).sum(-1) > 0).all())

    config = Rl6ModelConfig.mfast_192()
    model = Rl6MFast(config)
    optimizer = _optimizer(model)
    ema = copy.deepcopy(model).eval()
    with torch.no_grad():
        old_logp = model(batch, validate=False).scores.log_softmax(-1)[:, 0]
    common = {
        "actions": torch.zeros(1, dtype=torch.long),
        "old_logp": old_logp,
        "advantages": torch.zeros(1),
        "outcome_classes": torch.zeros(1, dtype=torch.long),  # placeholder
        "hp_targets": torch.full((1,), 10.0),
        "hp_mask": torch.ones(1, dtype=torch.bool),
        "noncombat": torch.tensor([False]),
    }
    pure_td = Rl6PpoTargets(
        **common, outcome_soft=soft,
        terminal_mask=torch.tensor([False]), td_mask=torch.tensor([True]))
    diagnostics = rl6_ppo_step(
        model, optimizer, ema, batch, pure_td, Rl6TrainConfig(), update=0,
        validate_batch=True)
    assert diagnostics["stepped"] is True
    assert math.isfinite(float(diagnostics["value_loss"]))
    assert float(diagnostics["terminal_loss"]) == 0.0

    # The same illegal class on a row that really consumes the hard label is
    # still rejected before any optimizer step.
    terminal = Rl6PpoTargets(
        **common, outcome_soft=soft,
        terminal_mask=torch.tensor([True]), td_mask=torch.tensor([False]))
    with pytest.raises(ValueError, match="outcome_class_illegal_at_progress"):
        rl6_ppo_step(
            model, optimizer, ema, batch, terminal, Rl6TrainConfig(), update=0,
            validate_batch=True)


def test_distill_drives_kl_down_monotonically_and_heads_use_true_labels():
    batch, teacher, labels = _distill_batch()
    zeros = torch.zeros(batch.batch_size, dtype=torch.bool)
    torch.manual_seed(5)
    student = Rl6MFast(Rl6ModelConfig.mfast_192())
    policy_only = Rl6TrainConfig(learning_rate=1e-2, head_lr=1e-2,
                                 distill_temperature=2.0)
    optimizer = torch.optim.SGD(student.parameter_groups(1e-2, 1e-2))
    kls: list[float] = []
    for step in range(40):
        diagnostics = rl6_distill_step(
            student, optimizer, batch, teacher, labels,
            torch.zeros(batch.batch_size), config=policy_only,
            outcome_mask=zeros, hp_mask=zeros, update=step)
        kls.append(float(diagnostics["student_kl"]))
        assert diagnostics["temperature"] == 2.0
    for previous, current in zip(kls[:-1], kls[1:], strict=True):
        assert current < previous
    assert kls[-1] < 0.85 * kls[0]

    # Outcome/HP heads train on the true labels only; a different teacher cannot
    # change either supervised loss at the same student state.
    hp_targets = torch.full((batch.batch_size,), 12.0)
    supervised = Rl6TrainConfig(learning_rate=3e-2, head_lr=3e-2, value_coef=1.0,
                                hp_coef=1.0, distill_temperature=2.0)
    torch.manual_seed(9)
    student_a = Rl6MFast(Rl6ModelConfig.mfast_192())
    student_b = copy.deepcopy(student_a)
    other_teacher = torch.zeros_like(teacher)
    other_teacher[:, 1] = 1.0
    other_teacher = other_teacher.masked_fill(~batch.action_valid, 0.0)
    optimizer_a = torch.optim.SGD(student_a.parameter_groups(3e-2, 3e-2))
    optimizer_b = torch.optim.SGD(student_b.parameter_groups(3e-2, 3e-2))
    first = rl6_distill_step(student_a, optimizer_a, batch, teacher, labels,
                             hp_targets, config=supervised, update=0)
    twin = rl6_distill_step(student_b, optimizer_b, batch, other_teacher, labels,
                            hp_targets, config=supervised, update=0)
    assert first["outcome_loss"] == twin["outcome_loss"]
    assert first["hp_loss"] == twin["hp_loss"]
    assert not math.isclose(float(first["student_kl"]), float(twin["student_kl"]),
                            rel_tol=1e-9)
    outcome_grad = student_a.outcome_hp.outcome.mlp[-1].weight.grad
    assert outcome_grad is not None and float(outcome_grad.abs().sum()) > 0

    torch.manual_seed(9)
    student_c = Rl6MFast(Rl6ModelConfig.mfast_192())
    optimizer_c = torch.optim.SGD(student_c.parameter_groups(3e-2, 3e-2))
    outcome_losses: list[float] = []
    hp_losses: list[float] = []
    for step in range(30):
        diagnostics = rl6_distill_step(student_c, optimizer_c, batch, teacher, labels,
                                       hp_targets, config=supervised, update=step)
        outcome_losses.append(float(diagnostics["outcome_loss"]))
        hp_losses.append(float(diagnostics["hp_loss"]))
    assert all(current <= previous + 1e-9 for previous, current
               in zip(outcome_losses[:-1], outcome_losses[1:], strict=True))
    assert all(current <= previous + 1e-9 for previous, current
               in zip(hp_losses[:-1], hp_losses[1:], strict=True))
    assert outcome_losses[-1] < 0.25 * outcome_losses[0]
    assert hp_losses[-1] < hp_losses[0]
    assert supervised.distill_weight_at(0) == pytest.approx(1.0)
    assert supervised.distill_weight_at(500) == pytest.approx(0.5)
    assert supervised.distill_weight_at(1000) == pytest.approx(0.0)
    assert supervised.distill_weight_at(2000) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# parity / invariance


class _RunnerModule(nn.Module):
    """Adapt ``CudaGraphBucketRunner`` to the two-model parity helper."""

    def __init__(self, runner: CudaGraphBucketRunner) -> None:
        super().__init__()
        self.runner = runner

    def forward(self, batch: Rl6GpuBatch, **kwargs: object) -> object:
        return self.runner.run(batch, validate=bool(kwargs.get("validate", False)))


def test_zero_lag_parity_bucketed_path_and_fp32_bf16_score_head(capsys):
    _, rows, _, vocabulary = _encoded_rows()
    # Keep the forward cheap; the parity gate is shape-exact either way.
    batch = wire_rows_to_gpu_batch(rows[:4], vocabulary=vocabulary)
    torch.manual_seed(17)
    model = Rl6MFast(Rl6ModelConfig.mfast_256()).eval()
    twin = copy.deepcopy(model)
    report = check_zero_lag_logp_parity(model, twin, batch)
    assert report["max_abs_logp_delta"] == 0.0
    assert report["greedy_agreement"] == 1.0

    runner = CudaGraphBucketRunner(model)
    eager_report = check_zero_lag_logp_parity(model, _RunnerModule(runner), batch)
    assert eager_report["max_abs_logp_delta"] <= 1e-4
    assert runner.graphs == {}  # CPU must transparently fall back
    assert runner.eager_fallbacks >= 1

    padded = wire_rows_to_gpu_batch(rows[:4], BucketSpec(scene=(192, 256), action=(64,)),
                                    vocabulary=vocabulary)
    with torch.no_grad():
        reference = model(batch).scores
        bucketed = model(padded).scores[:, :batch.action_len]
    valid = batch.action_valid
    delta = (F.log_softmax(reference, -1)
             - F.log_softmax(bucketed, -1)).abs().masked_fill(~valid, 0.0).max()
    assert float(delta) <= 1e-4
    assert torch.allclose(reference, bucketed, atol=1e-6, rtol=0.0)

    features = torch.randn(4, 32, 2 * model.config.d_model) + 30_000.0
    with torch.no_grad():
        exact = model.score_actions(features)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            strict = model.score_actions(features)
    assert exact.dtype is torch.float32 and strict.dtype is torch.float32
    assert torch.equal(exact, strict)
    assert float((F.log_softmax(exact, -1) - F.log_softmax(strict, -1)).abs().max()) <= 1e-4

    # Full-model BF16 score precision is trunk-limited; the strict score head above
    # is the 1e-4 gate. Report the observed trunk delta for the record.
    complete = combat_vocabulary().extend({"card": ["UNKNOWN_NEW_CARD"]})
    no_text = wire_rows_to_gpu_batch(
        encode_observation(combat_observation(), vocabulary=complete).row)
    assert no_text.text_ids is None
    with torch.no_grad():
        fp32 = model(no_text)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            mixed = model(no_text)
    assert mixed.scores.dtype is torch.float32
    assert mixed.outcome_logits.dtype is torch.float32
    assert mixed.hp.dtype is torch.float32
    assert bool(torch.isfinite(mixed.scores[no_text.action_valid]).all())
    trunk_delta = float((F.log_softmax(fp32.scores, -1)
                         - F.log_softmax(mixed.scores, -1)).abs().masked_fill(
                             ~no_text.action_valid, 0.0).max())
    assert trunk_delta < 0.02
    with capsys.disabled():
        print(f"\nrl6 parity: eager/bucketed logp delta=0.0, "
              f"fp32/bfloat16 score-head delta=0.0, full-trunk bf16 delta={trunk_delta:.2e}")


def test_hidden_field_mutation_is_identical_end_to_end():
    vocabulary = combat_vocabulary()
    base = combat_observation()
    mutated = copy.deepcopy(base)
    mutated["envelope"] = {"source_snapshot_id": "another-private-binding",
                           "rng_state": 987654}
    for index, entry in enumerate(mutated["catalog"]):
        entry["choice_id"] = f"renamed-{index}"
    mutated["piles"]["content"]["zones"][0]["cards"].reverse()  # draw order is hidden
    first = encode_observation(base, vocabulary=vocabulary)
    second = encode_observation(mutated, vocabulary=vocabulary)
    assert first.wire == second.wire
    first_batch = wire_rows_to_gpu_batch(first.row)
    second_batch = wire_rows_to_gpu_batch(second.row)
    _assert_batches_equal(first_batch, second_batch)
    torch.manual_seed(23)
    model = Rl6MFast(Rl6ModelConfig.mfast_256()).eval()
    with torch.no_grad():
        left = model(first_batch)
        right = model(second_batch)
    assert torch.equal(left.scores, right.scores)
    assert torch.equal(left.outcome_logits, right.outcome_logits)
    assert torch.equal(left.hp, right.hp)


# ---------------------------------------------------------------------------
# measured conversion speed and packed page size


def _measure_ms_per_row(convert, rounds: int = 5) -> float:
    convert()  # warm-up
    start = time.perf_counter()
    for _ in range(rounds):
        convert()
    return (time.perf_counter() - start) / rounds * 1000.0 / 64


def test_conversion_speed_and_packed_8192_row_page_size(capsys):
    _, _, _, vocabulary = _encoded_rows()
    typed = encode_observation(combat_observation(), vocabulary=vocabulary).row
    combat = wire.pack_wire_row(typed)
    rows_64 = [combat] * 64
    typed_64 = [typed] * 64
    page = ColumnarWirePage.build([combat] * 8192, page_id="wave2a-8192")

    # The page path decodes + validates each immutable row; the typed-row path
    # is the already-decoded hot path used by the trainer's cache.
    page_ms = _measure_ms_per_row(
        lambda: wire_rows_to_gpu_batch(rows_64, vocabulary=vocabulary))
    typed_ms = _measure_ms_per_row(
        lambda: wire_rows_to_gpu_batch(typed_64, vocabulary=vocabulary))
    assert page_ms < 5.0 and typed_ms < 5.0
    assert page.bytes_total // page.row_count == len(combat)

    megabytes = page.bytes_total / 1_000_000.0
    assert page.row_count == 8192
    assert 10.0 < megabytes < 64.0
    assert page.digest(0) == hashlib.sha256(combat).digest()
    with capsys.disabled():
        print(f"\np1v3 -> Rl6GpuBatch: {page_ms:.3f} ms/row from wire, "
              f"{typed_ms:.3f} ms/row from decoded rows (64 rows/round); "
              f"8192-row packed page={megabytes:.2f} MB ({len(combat)} B/row); "
              f"fields={len(ENTITY_NUMERIC_FEATURES)} entity, "
              f"{len(GLOBAL_NUMERIC_FEATURES)} global, "
              f"{len(ACTION_NUMERIC_FEATURES)} action numerics")
