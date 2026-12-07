"""RL6 model race, discrete A0-A10 outcome table, FP32 head and graph fallback."""
from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
from stpd.p1.rl6_forward import (
    BucketSpec,
    CudaGraphBucketRunner,
    Rl6RowShape,
    check_zero_lag_logp_parity,
    pack_token_budget_microbatches,
)
from stpd.p1.rl6_model import (
    Rl6GpuBatch,
    Rl6MFast,
    Rl6ModelConfig,
    analytical_parameter_count,
    estimate_flops_breakdown,
    estimate_flops_per_row,
)
from stpd.rl.reward import episode_reward
from stpd.rl.rl6_heads import (
    BOSS_FLOORS,
    BOSS_TOTALS,
    OUTCOME_CLASSES,
    Rl6OutcomeHpHeads,
    categorical_lambda_targets,
    class_reward_values,
    legal_outcome_mask,
    legal_outcome_mask_batch,
    outcome_class_for_terminal,
    outcome_reward_table,
    verify_reward_parity,
)
from stpd.rl.rl6_trainer import Rl6TrainConfig


def tiny_config(**overrides):
    base = {
        "name": "rl6-test", "d_model": 64, "n_layers": 2, "n_heads": 2,
        "ffn_dim": 128, "vocab_size": 32, "num_kinds": 4, "num_zones": 4,
        "num_flag_bits": 8, "num_numeric_features": 4, "num_global_features": 3,
        "num_action_kinds": 6, "num_action_numeric_features": 3, "text_width": 32,
        "text_heads": 2, "text_ffn": 64, "text_vocab_size": 32, "action_hidden": 32,
        "head_hidden": 32, "head_heads": 2,
    }
    base.update(overrides)
    return Rl6ModelConfig(**base)


def tiny_batch(config, *, batch_size=2, scene_len=6, action_len=4, seed=3):
    generator = torch.Generator().manual_seed(seed)
    scene_valid = torch.ones(batch_size, scene_len, dtype=torch.bool)
    scene_valid[:, -2:] = False
    action_valid = torch.ones(batch_size, action_len, dtype=torch.bool)
    action_valid[1, -1] = False
    sources = torch.tensor([[0, 1, 2, -1], [3, 0, -1, 2]])[:, :action_len]
    targets = torch.tensor([[1, 2, -1, 0], [2, 1, 0, -1]])[:, :action_len]
    return Rl6GpuBatch(
        entity_kind=torch.randint(0, config.num_kinds, (batch_size, scene_len),
                                  generator=generator),
        entity_def=torch.randint(0, config.vocab_size, (batch_size, scene_len),
                                 generator=generator),
        entity_zone=torch.randint(0, config.num_zones, (batch_size, scene_len),
                                  generator=generator),
        entity_flags=torch.randint(0, 2 ** config.num_flag_bits - 1,
                                   (batch_size, scene_len), generator=generator),
        entity_nums=torch.randn(batch_size, scene_len, config.num_numeric_features,
                                generator=generator),
        entity_num_mask=torch.ones(batch_size, scene_len, config.num_numeric_features,
                                   dtype=torch.int8),
        scene_valid=scene_valid,
        global_nums=torch.randn(batch_size, config.num_global_features, generator=generator),
        global_mask=torch.ones(batch_size, config.num_global_features, dtype=torch.int8),
        action_kind=torch.randint(0, config.num_action_kinds, (batch_size, action_len),
                                  generator=generator),
        action_src_idx=sources,
        action_dst_idx=targets,
        action_nums=torch.randn(batch_size, action_len,
                                config.num_action_numeric_features, generator=generator),
        action_num_mask=torch.ones(batch_size, action_len,
                                   config.num_action_numeric_features, dtype=torch.int8),
        action_valid=action_valid,
        entity_pos=torch.arange(scene_len).repeat(batch_size, 1),
        pos_mask=torch.ones(batch_size, scene_len, dtype=torch.bool),
        floor=torch.tensor([3, 10]),
        ascension=torch.tensor([0, 10]),
    )


def forward_loss(output, batch):
    valid = batch.action_valid
    scores = output.scores.masked_fill(~valid, 0.0)
    return (scores.sum() + output.hp.square().sum()
            + torch.logsumexp(output.outcome_logits, dim=-1).sum())


def reward(ascension, result, floor, bosses):
    value, disposition = episode_reward({
        "identity": {"ascension": ascension},
        "outcome": {"status": "finished", "unknown": False,
                    "terminal": {"status": "observed", "result": result},
                    "max_observed_floor": floor,
                    "boss_clearance": {"count": bosses}},
    })
    assert value is not None and disposition == result
    return value


def test_mfast_presets_are_the_two_head_to_head_candidates():
    first = Rl6ModelConfig.mfast_256()
    second = Rl6ModelConfig.mfast_192()
    assert (first.d_model, first.n_layers, first.n_heads, first.head_dim,
            first.ffn_dim, first.ffn_type, first.action_cross_layers,
            first.vocab_size) == (256, 6, 4, 64, 1024, "gelu", 1, 16384)
    assert (second.d_model, second.n_layers, second.n_heads, second.head_dim,
            second.ffn_dim, second.ffn_type, second.action_cross_layers,
            second.vocab_size) == (192, 6, 3, 64, 768, "gelu", 1, 16384)
    assert Rl6ModelConfig.mfast_256(ffn_type="swiglu").ffn_type == "swiglu"
    layernorm = tiny_config(norm="layernorm")
    assert sum(parameter.numel() for parameter in Rl6MFast(layernorm).parameters()) == (
        analytical_parameter_count(layernorm))
    with pytest.raises(ValueError, match="action_cross_layers"):
        Rl6ModelConfig.mfast_256(action_cross_layers=2)
    with pytest.raises(ValueError, match="divisible_by_heads"):
        Rl6ModelConfig.mfast_256(n_heads=5)


def test_parameter_counts_are_exact_and_analytical():
    pinned = ((Rl6ModelConfig.mfast_256(), 11_845_431),
              (Rl6ModelConfig.mfast_192(), 8_020_791))
    for config, expected in pinned:
        model = Rl6MFast(config)
        actual = sum(parameter.numel() for parameter in model.parameters())
        assert actual == expected
        assert analytical_parameter_count(config) == expected
        assert all(parameter.requires_grad for parameter in model.parameters())
    swiglu = Rl6ModelConfig.mfast_256(ffn_type="swiglu")
    assert sum(parameter.numel() for parameter in Rl6MFast(swiglu).parameters()) == (
        analytical_parameter_count(swiglu))
    assert analytical_parameter_count(swiglu) > analytical_parameter_count(
        Rl6ModelConfig.mfast_256())


def test_analytical_flops_match_the_codex_roofline():
    first = Rl6ModelConfig.mfast_256()
    second = Rl6ModelConfig.mfast_192()
    breakdown = estimate_flops_breakdown(first, 128, 64)
    assert breakdown["scene"] == 1_308_622_848  # Codex section 4: 1.31 GFLOP
    assert breakdown["total"] == 1_436_613_632
    assert estimate_flops_per_row(first, 128, 64) == breakdown["total"]
    second_breakdown = estimate_flops_breakdown(second, 128, 64)
    assert second_breakdown["scene"] == 754_974_720
    assert second_breakdown["total"] == 831_978_496
    swiglu = Rl6ModelConfig.mfast_256(ffn_type="swiglu")
    swiglu_scene = estimate_flops_breakdown(swiglu, 128, 0)["scene"]
    assert swiglu_scene - breakdown["scene"] == 402_653_184  # +2 d h per layer
    assert estimate_flops_per_row(first, 128, 64, text_tokens=16) > breakdown["total"]
    assert estimate_flops_per_row(first, 128, 0) < breakdown["total"]
    with pytest.raises(ValueError, match="flop_shape"):
        estimate_flops_per_row(first, -1, 4)


def test_a0_a10_reward_parity_is_exact_against_reward_py():
    report = verify_reward_parity()
    assert report["ascensions"] == 11
    assert report["classes_checked"] == 563
    assert report["max_abs_delta"] <= 1e-6
    table = outcome_reward_table()
    assert table.shape == (11, OUTCOME_CLASSES)
    assert bool(torch.isfinite(table).all())
    assert torch.equal(table[0], table[9])
    assert not torch.equal(table[0], table[10])
    assert float(table[0, 48]) == pytest.approx(reward(0, "loss", 48, 2))
    assert float(table[0, 48]) == pytest.approx(0.7)
    assert float(table[0, 50]) == pytest.approx(reward(0, "loss", 35, 1))
    assert float(table[0, 49]) == pytest.approx(1.0)
    assert float(table[10, 51]) == pytest.approx(reward(10, "loss", 49, 2))
    assert float(table[10, 51]) == pytest.approx(0.7)
    assert float(table[10, 52]) == pytest.approx(reward(10, "loss", 49, 3))
    assert float(table[10, 52]) == pytest.approx(0.8)
    assert float(table[10, 48]) == pytest.approx(reward(10, "loss", 48, 2))


def test_outcome_class_for_terminal_covers_a0_a10_and_golden_compass():
    assert outcome_class_for_terminal(
        ascension=0, result="loss", floor=18, bosses_cleared=1) == 18
    assert outcome_class_for_terminal(
        ascension=0, result="loss", floor=35, bosses_cleared=1) == 50
    assert outcome_class_for_terminal(
        ascension=0, result="loss", floor=35, bosses_cleared=2) == 35
    assert outcome_class_for_terminal(
        ascension=0, result="loss", floor=48, bosses_cleared=2) == 48
    assert outcome_class_for_terminal(
        ascension=0, result="win", floor=48, bosses_cleared=2) == 49
    assert outcome_class_for_terminal(
        ascension=10, result="loss", floor=49, bosses_cleared=2) == 51
    assert outcome_class_for_terminal(
        ascension=10, result="loss", floor=49, bosses_cleared=3) == 52
    assert outcome_class_for_terminal(
        ascension=10, result="loss", floor=48, bosses_cleared=2) == 48
    assert outcome_class_for_terminal(
        ascension=10, result="win", floor=49, bosses_cleared=3) == 49
    with pytest.raises(ValueError, match="reward_mismatch"):
        outcome_class_for_terminal(
            ascension=0, result="loss", floor=50, bosses_cleared=3)
    with pytest.raises(ValueError, match="unsupported_ascension"):
        outcome_class_for_terminal(
            ascension=11, result="loss", floor=1, bosses_cleared=0)


def test_legal_outcome_mask_is_monotone_and_contains_every_terminal():
    for ascension in (0, 5, 10):
        for bosses in range(BOSS_TOTALS[ascension] + 1):
            previous = None
            for floor in range(0, 53):
                current = legal_outcome_mask(ascension, floor, bosses)
                assert current.shape == (OUTCOME_CLASSES,) and current.dtype is torch.bool
                if previous is not None:
                    assert not bool((current & ~previous).any())
                previous = current
        for floor in range(0, 53):
            previous = None
            for bosses in range(BOSS_TOTALS[ascension] + 1):
                current = legal_outcome_mask(ascension, floor, bosses)
                if previous is not None:
                    assert not bool((current & ~previous).any())
                previous = current
    # The A10 floor-49 split: 2 witnesses keeps both classes reachable, 3 drops
    # the 2-witness class; A0 has neither class, and class 48 ends at floor 48.
    two = legal_outcome_mask(10, 49, 2)
    three = legal_outcome_mask(10, 49, 3)
    assert bool(two[51]) and bool(two[52]) and bool(two[49])
    assert not bool(three[51]) and bool(three[52]) and bool(three[49])
    assert not bool(three[48])
    assert not bool(legal_outcome_mask(0, 49, 2)[51])
    assert not bool(legal_outcome_mask(0, 49, 2)[52])
    # A victory is reachable from every public state (its reward is checked at
    # terminal admission, not guessed from the current witness count).
    assert bool(legal_outcome_mask(0, 0, 3)[49])
    assert bool(legal_outcome_mask(10, 60, 4)[49])
    for ascension in (0, 10):
        finish = 49 if ascension == 10 else 48
        for floor in range(finish + 1):
            if ascension == 10 and floor == finish:
                cases = ((2, 51), (3, 52))
            else:
                bosses = sum(boss < floor for boss in BOSS_FLOORS)
                cases = ((bosses, outcome_class_for_terminal(
                    ascension=ascension, result="loss", floor=floor,
                    bosses_cleared=bosses)),)
            for bosses, label in cases:
                assert bool(legal_outcome_mask(ascension, floor, bosses)[label])
            if floor == 35:
                assert bool(legal_outcome_mask(ascension, floor, 1)[50])
        assert bool(legal_outcome_mask(
            ascension, finish, BOSS_TOTALS[ascension] - 1)[49])


def test_outcome_head_zero_value_config_is_backward_compatible_and_fp32():
    torch.manual_seed(11)
    heads = Rl6OutcomeHpHeads(32, OUTCOME_CLASSES, 4, hidden=48, n_heads=4)
    assert torch.equal(heads.value_config_input.weight,
                       torch.zeros_like(heads.value_config_input.weight))
    scene = torch.randn(3, 7, 32)
    valid = torch.ones(3, 7, dtype=torch.bool)
    valid[0, 5:] = False
    with torch.no_grad():
        control = heads(scene, valid)
        configured = heads(scene, valid, config=torch.zeros(3, 4))
    assert torch.equal(control[0], configured[0])
    assert torch.equal(control[1], configured[1])
    assert control[0].dtype is torch.float32 and control[1].dtype is torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amplified = heads(scene.bfloat16(), valid, config=torch.zeros(3, 4))
    assert amplified[0].dtype is torch.float32 and amplified[1].dtype is torch.float32
    with torch.no_grad():
        for readout in (heads.outcome, heads.hp):
            readout.mlp[-1].weight.normal_(0.0, 0.05)
        heads.value_config_input.weight.normal_(0.0, 0.1)
        shifted = heads(scene, valid, config=torch.ones(3, 4))
    assert not torch.equal(shifted[1], control[1])
    with pytest.raises(ValueError, match="batch_mismatch"):
        heads.config_shifts(torch.zeros(2, 4), 3)
    plain = Rl6OutcomeHpHeads(32, OUTCOME_CLASSES, 0, hidden=48, n_heads=4)
    with pytest.raises(ValueError, match="without_it"):
        plain.config_shifts(torch.zeros(2, 4), 2)


def test_strict_fp32_score_head_matches_under_large_offsets():
    torch.manual_seed(17)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    features = torch.randn(8, 5, 2 * config.d_model) + 30_000.0
    with torch.no_grad():
        exact = model.score_actions(features)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            strict = model.score_actions(features)
    assert exact.dtype is torch.float32 and strict.dtype is torch.float32
    assert torch.equal(exact, strict)
    logp_exact = torch.log_softmax(exact, dim=-1)
    logp_strict = torch.log_softmax(strict, dim=-1)
    assert float((logp_exact - logp_strict).abs().max()) <= 1e-4
    assert bool((exact.argmax(-1) == strict.argmax(-1)).all())
    loose = Rl6MFast(replace(config, strict_fp32_scores=False)).eval()
    loose.load_state_dict(model.state_dict())
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        rounded = loose.score_actions(features)
    assert not torch.equal(rounded, exact)
    batch = tiny_batch(config)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(batch)
    assert output.scores.dtype is torch.float32
    assert output.outcome_logits.dtype is torch.float32
    assert output.hp.dtype is torch.float32
    assert bool(torch.isfinite(output.scores[batch.action_valid]).all())


def test_padding_and_invalid_actions_change_no_valid_logit_or_gradient():
    torch.manual_seed(23)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    first = model(batch)
    forward_loss(first, batch).backward()
    gradients = {name: (None if parameter.grad is None else parameter.grad.detach().clone())
                 for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    perturbed = copy.deepcopy(batch)
    with torch.no_grad():
        perturbed.entity_kind[:, -2:] = config.num_kinds - 1
        perturbed.entity_def[:, -2:] = config.vocab_size - 1
        perturbed.entity_zone[:, -2:] = config.num_zones - 1
        perturbed.entity_flags[:, -2:] = 2 ** config.num_flag_bits - 1
        perturbed.entity_nums[:, -2:] = torch.randn(2, 2, config.num_numeric_features) * 50
        perturbed.entity_num_mask[:, -2:] = 0
        perturbed.entity_pos[:, -2:] = 99
        perturbed.pos_mask[:, -2:] = False
        perturbed.action_kind[1, -1] = config.num_action_kinds - 1
        perturbed.action_nums[1, -1] = torch.randn(config.num_action_numeric_features) * 50
        perturbed.action_num_mask[1, -1] = 2
    second = model(perturbed)
    assert torch.equal(first.scores, second.scores)
    assert torch.equal(first.outcome_logits, second.outcome_logits)
    assert torch.equal(first.hp, second.hp)
    forward_loss(second, batch).backward()
    for name, parameter in model.named_parameters():
        expected = gradients[name]
        actual = None if parameter.grad is None else parameter.grad.detach()
        if expected is None:
            assert actual is None, name
        else:
            assert actual is not None and torch.equal(expected, actual), name
    model.zero_grad(set_to_none=True)
    unordered = copy.deepcopy(batch)
    unordered.pos_mask = torch.zeros_like(batch.pos_mask)
    with torch.no_grad():
        before = model(unordered)
        unordered.entity_pos = unordered.entity_pos + 17
        after = model(unordered)
    assert torch.equal(before.scores, after.scores)


def test_numeric_mask_keeps_zero_present_missing_and_na_distinct():
    torch.manual_seed(27)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    present_zero = copy.deepcopy(batch)
    with torch.no_grad():
        present_zero.entity_nums.zero_()
        present_zero.entity_num_mask.fill_(1)
        missing = copy.deepcopy(present_zero)
        missing.entity_num_mask.fill_(2)
        not_applicable = copy.deepcopy(present_zero)
        not_applicable.entity_num_mask.fill_(0)
        outputs = [model(candidate).scores for candidate in (
            present_zero, missing, not_applicable)]
    assert not torch.equal(outputs[0], outputs[1])
    assert not torch.equal(outputs[0], outputs[2])
    assert not torch.equal(outputs[1], outputs[2])
    assert torch.isfinite(outputs[0][batch.action_valid]).all()


def test_rope_is_active_on_ordered_tokens_and_preserves_the_stream_dtype():
    torch.manual_seed(28)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    shifted = copy.deepcopy(batch)
    shifted.entity_pos = shifted.entity_pos + 1
    with torch.no_grad():
        assert not torch.equal(model(batch).scores, model(shifted).scores)
    value = torch.randn(1, 3, 2, config.head_dim, dtype=torch.bfloat16)
    positions = torch.arange(3).expand(1, 3)
    mask = torch.ones(1, 3, dtype=torch.bool)
    inverse = model.layers[0].rope_inverse
    from stpd.p1.rl6_model import _rope
    assert _rope(value, positions, mask, inverse).dtype is torch.bfloat16


def test_unknown_definition_text_is_active_only_when_requested():
    torch.manual_seed(29)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    skipped = model(batch)
    assert model.text_encoder_calls == 0
    forward_loss(skipped, batch).backward()
    assert model.text_projection.weight.grad is None
    model.zero_grad(set_to_none=True)
    text = copy.deepcopy(batch)
    text.text_ids = torch.tensor([[1, 2, 3, 4, 0], [5, 6, 0, 0, 0]])
    text.text_valid = torch.tensor([[True, True, True, True, False],
                                    [True, True, False, False, False]])
    text.text_owner = torch.tensor([1, 8])
    active = model(text)
    assert model.text_encoder_calls == 1
    assert not torch.equal(skipped.scores, active.scores)
    forward_loss(active, text).backward()
    assert model.text_projection.weight.grad is not None
    assert model.text_projection.weight.grad.abs().sum() > 0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        autocast_output = model(text)
    assert autocast_output.scores.dtype is torch.float32
    assert bool(torch.isfinite(autocast_output.scores[text.action_valid]).all())


def test_token_budget_packing_reaches_256_rows_and_keeps_long_tail_whole():
    rows = [Rl6RowShape(128, 32) for _ in range(300)] + [Rl6RowShape(40_000, 70)]
    microbatches = pack_token_budget_microbatches(rows)
    assert [(batch.rows, batch.scene_bucket, batch.action_bucket) for batch in microbatches] == [
        (256, 128, 32), (44, 128, 32), (1, 40_000, 70)]
    assert microbatches[0].scene_tokens == 32_768
    assert microbatches[-1].scene_tokens == 40_000  # exact, never truncated
    assert sorted(index for batch in microbatches for index in batch.row_indices) == list(
        range(len(rows)))
    bounded = pack_token_budget_microbatches(
        [Rl6RowShape(128, 32) for _ in range(20)], token_budget=1024)
    assert [batch.rows for batch in bounded] == [8, 8, 4]
    assert all(batch.action_bucket == 32 for batch in bounded)
    mixed = pack_token_budget_microbatches(
        [Rl6RowShape(100, 20), Rl6RowShape(200, 40), Rl6RowShape(300, 70)],
        buckets=BucketSpec())
    assert [(batch.scene_bucket, batch.action_bucket) for batch in mixed] == [
        (128, 32), (256, 64), (300, 70)]
    oversized = pack_token_budget_microbatches(
        [Rl6RowShape(64, 8), Rl6RowShape(500, 8)], token_budget=128)
    assert [batch.rows for batch in oversized] == [1, 1]
    assert oversized[-1].scene_bucket == 500
    with pytest.raises(ValueError, match="token_budget"):
        pack_token_budget_microbatches(rows, token_budget=0)
    with pytest.raises(ValueError, match="max_rows"):
        pack_token_budget_microbatches(rows, max_rows=0)
    with pytest.raises(ValueError, match="scene_length"):
        pack_token_budget_microbatches([Rl6RowShape(0, 1)])


def test_cuda_graph_runner_falls_back_to_eager_on_cpu_and_keeps_gradients():
    torch.manual_seed(31)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    runner = CudaGraphBucketRunner(model)
    assert runner.graph_key(batch) is None
    output = runner.run(batch)
    reference = model(batch)
    assert torch.equal(output.scores, reference.scores)
    assert runner.graphs == {}
    assert runner.eager_fallbacks == 1
    with pytest.raises(ValueError, match="not_graphable"):
        runner.capture(batch)
    forward_loss(output, batch).backward()
    assert model.score_head[0].weight.grad.abs().sum() > 0
    assert model.layers[0].qkv.weight.grad.abs().sum() > 0
    runner.enabled = False
    assert torch.equal(runner.run(batch).scores, reference.scores)


def test_zero_lag_logp_parity_gate_checks_full_valid_action_set():
    torch.manual_seed(37)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    twin = copy.deepcopy(model)
    report = check_zero_lag_logp_parity(model, twin, batch)
    assert report["max_abs_logp_delta"] == 0.0
    assert report["greedy_agreement"] == 1.0
    assert report["valid_actions"] == int(batch.action_valid.sum())
    with torch.no_grad():
        twin.score_head[-1].weight.mul_(3.0)
    with pytest.raises(ValueError, match="zero_lag_logp_parity"):
        check_zero_lag_logp_parity(model, twin, batch)
    empty = copy.deepcopy(batch)
    empty.action_valid[0] = False
    with pytest.raises(ValueError, match="without_legal_actions"):
        check_zero_lag_logp_parity(model, model, empty)


def test_model_masks_illegal_outcome_classes_for_each_ascension():
    torch.manual_seed(41)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    batch.floor = torch.tensor([3, 49])
    batch.bosses_cleared = torch.tensor([0, 2])
    batch.ascension = torch.tensor([0, 10])
    with torch.no_grad():
        output = model(batch)
    assert torch.equal(torch.isfinite(output.outcome_logits[0]),
                       legal_outcome_mask(0, 3, 0))
    assert torch.equal(torch.isfinite(output.outcome_logits[1]),
                       legal_outcome_mask(10, 49, 2))
    assert not bool(torch.isfinite(output.outcome_logits[0, 51]))
    assert bool(torch.isfinite(output.outcome_logits[1, 51]))
    assert torch.isneginf(output.scores[1, -1])


def test_cooling_v21_keeps_head_lr_unscaled_from_step_zero():
    """MINOR: the actor-only warm-up/decay must never scale the head group."""
    config = Rl6TrainConfig(
        learning_rate=3.0e-4, head_lr=1.0e-3, warmup_steps=10,
        decay_mode="steps", decay_steps=100, decay_start_fraction=0.5,
        decay_min_ratio=0.1)
    actor_zero, head_zero = config.learning_rates(0)
    assert actor_zero == pytest.approx(config.learning_rate / 10)
    assert head_zero == pytest.approx(config.head_lr)

    model = Rl6MFast(tiny_config())
    optimizer = torch.optim.AdamW(model.parameter_groups(3e-4, 1e-3))
    config.apply_learning_rates(optimizer, 0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(actor_zero)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(config.head_lr)
    actor_late, head_late = config.learning_rates(80)
    assert actor_late < config.learning_rate
    assert head_late == pytest.approx(config.head_lr)

    warmed = Rl6TrainConfig(warmup_steps=10, warmup_head=True)
    assert warmed.learning_rates(0)[1] == pytest.approx(warmed.head_lr / 10)
    assert warmed.learning_rates(9)[1] == pytest.approx(warmed.head_lr)


def test_parameter_groups_split_and_gradient_flow():
    torch.manual_seed(43)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    groups = model.parameter_groups(3e-4, 7e-4)
    assert [group["name"] for group in groups] == ["actor", "heads"]
    assert [group["lr"] for group in groups] == [3e-4, 7e-4]
    covered = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(covered) == len(set(covered))
    assert set(covered) == {id(parameter) for parameter in model.parameters()}
    head_ids = {id(parameter) for parameter in groups[1]["params"]}
    for name, parameter in model.named_parameters():
        assert (id(parameter) in head_ids) == name.startswith("outcome_hp."), name
    with torch.no_grad():
        for readout in (model.outcome_hp.outcome, model.outcome_hp.hp):
            readout.mlp[-1].weight.normal_(0.0, 0.05)
    value_config = torch.randn(batch.batch_size, config.value_config_dim)
    output = model(batch, value_config=value_config)
    forward_loss(output, batch).backward()
    assert model.layers[0].qkv.weight.grad.abs().sum() > 0
    assert model.cross_layers[0].query.weight.grad.abs().sum() > 0
    assert model.score_head[0].weight.grad.abs().sum() > 0
    assert model.entity_def.weight.grad.abs().sum() > 0
    assert model.outcome_hp.outcome.mlp[-1].weight.grad.abs().sum() > 0
    assert model.outcome_hp.hp.mlp[-1].weight.grad.abs().sum() > 0
    assert model.outcome_hp.value_config_input.weight.grad.abs().sum() > 0


def test_batch_contract_rejects_bad_shapes_codes_and_indices():
    config = tiny_config()
    batch = tiny_batch(config)
    bad = copy.deepcopy(batch)
    bad.entity_num_mask[0, 0, 0] = 3
    with pytest.raises(ValueError, match="mask_code"):
        bad.validate(config)
    bad = copy.deepcopy(batch)
    bad.action_src_idx[0, 0] = batch.scene_len
    with pytest.raises(ValueError, match="src_out_of_range"):
        bad.validate(config)
    bad = copy.deepcopy(batch)
    bad.entity_nums = bad.entity_nums[:, :, :1]
    with pytest.raises(ValueError, match="entity_nums_shape"):
        bad.validate(config)
    bad = copy.deepcopy(batch)
    bad.text_ids = torch.ones(1, 2, dtype=torch.long)
    with pytest.raises(ValueError, match="all_or_none"):
        bad.validate(config)
    bad = copy.deepcopy(batch)
    bad.ascension[0] = 11
    with pytest.raises(ValueError, match="ascension"):
        bad.validate(config)


def test_forward_validate_false_has_zero_host_syncs(monkeypatch):
    """BLOCKER: forward/replay never build host tensors or sync GPU->host."""
    torch.manual_seed(30)
    config = tiny_config()
    model = Rl6MFast(config).eval()
    batch = tiny_batch(config)
    runner = CudaGraphBucketRunner(model)
    floors = torch.zeros_like(batch.floor)
    # Warm every path (including the standalone per-device table fallback)
    # before spying; the hot call must then reuse registered/cached buffers.
    with torch.no_grad():
        model(batch, validate=False)
        runner.run(batch, validate=False)
        legal_outcome_mask_batch(batch.ascension, batch.floor, floors,
                                 device=batch.floor.device, validate=False)
    calls: list[tuple[str, tuple[int, ...]]] = []

    def spy_bool(tensor):
        calls.append(("bool", tuple(tensor.shape)))
        raise AssertionError("GPU->host sync via bool(tensor) in forward")

    def spy_item(tensor):
        calls.append(("item", tuple(tensor.shape)))
        raise AssertionError("GPU->host sync via tensor.item() in forward")

    def spy_tensor(*args, **kwargs):
        calls.append(("tensor", ()))
        raise AssertionError("host-to-device tensor construction in forward/replay")

    def spy_as_tensor(*args, **kwargs):
        calls.append(("as_tensor", ()))
        raise AssertionError("host-to-device tensor construction in forward/replay")

    monkeypatch.setattr(torch.Tensor, "__bool__", spy_bool)
    monkeypatch.setattr(torch.Tensor, "item", spy_item)
    monkeypatch.setattr(torch, "tensor", spy_tensor)
    monkeypatch.setattr(torch, "as_tensor", spy_as_tensor)
    with torch.no_grad():
        output = model(batch, validate=False)
        replayed = runner.run(batch, validate=False)
        standalone = legal_outcome_mask_batch(
            batch.ascension, batch.floor, floors,
            device=batch.floor.device, validate=False)
    assert calls == []
    assert torch.equal(output.scores, replayed.scores)
    assert torch.equal(standalone, legal_outcome_mask_batch(
        batch.ascension, batch.floor, floors, device=batch.floor.device))
    buffers = dict(model.outcome_hp.named_buffers())
    for name in ("_outcome_floor", "_outcome_act", "_outcome_clears",
                 "_outcome_is_win", "_outcome_boss_totals"):
        assert name in buffers and not buffers[name].requires_grad
    monkeypatch.undo()
    # The admission-boundary validator still rejects a bad host batch.
    from stpd.p1.rl6_model import validate_batch_host
    broken = copy.deepcopy(batch)
    broken.entity_kind[0, 0] = config.num_kinds
    with pytest.raises(ValueError, match="entity_kind_out_of_range"):
        validate_batch_host(broken, config)


def test_lambda_targets_stay_exact_over_the_discrete_table():
    torch.manual_seed(47)
    count = 6
    probabilities = torch.rand(count, OUTCOME_CLASSES).softmax(-1)
    boundary = torch.rand(OUTCOME_CLASSES).softmax(-1)
    targets, advantage = categorical_lambda_targets(
        probabilities, boundary, gae_lambda=0.99, ascension=10)
    values = class_reward_values(10)
    expected = []
    future = 0.0
    current = probabilities @ values
    for index in reversed(range(count)):
        if index == count - 1:
            delta = boundary @ values - current[index]
        else:
            delta = current[index + 1] - current[index]
        future = delta + 0.99 * future
        expected.append(future)
    assert torch.allclose(targets.sum(1), torch.ones(count), atol=1e-5)
    assert torch.allclose(advantage, torch.stack(list(reversed(expected))), atol=2e-6)
    terminal, terminal_advantage = categorical_lambda_targets(
        probabilities[:1], None, terminal_class=51, ascension=10)
    assert terminal[0, 51] == 1.0 and float(terminal.sum()) == pytest.approx(1.0)
    one_hot = torch.nn.functional.one_hot(torch.tensor([51]), OUTCOME_CLASSES).float()
    assert torch.allclose(terminal_advantage, (one_hot - probabilities[:1]) @ values)
    with pytest.raises(ValueError, match="confirmed_boundary"):
        categorical_lambda_targets(probabilities, None)
