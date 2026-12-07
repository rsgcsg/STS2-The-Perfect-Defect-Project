"""Sprint 4C: registered hot-path buffers, attention-mask contract and freezing.

The model's hot path may not re-allocate ``torch.arange`` per forward, and the
SDPA key mask must stay an exact view of ``scene_valid``.  Freezing the
closed-vocabulary text encoder is what lets DDP drop
``find_unused_parameters``; it must never change parameter names, ``state_dict``
keys or forward outputs.
"""
from __future__ import annotations

import copy

import torch
from stpd.p1.rl6_model import Rl6MFast, _attention_mask
from test_rl6_model_and_heads import tiny_batch, tiny_config


def test_hot_path_buffers_are_registered_non_persistent_and_equivalent():
    config = tiny_config()
    model = Rl6MFast(config).eval()
    state_keys = set(model.state_dict())
    assert "flag_bit_shifts" not in state_keys
    assert "entity_positions_default" not in state_keys
    assert model.flag_bit_shifts.tolist() == list(range(config.num_flag_bits))
    assert model.flag_bit_shifts.dtype is torch.long

    flags = torch.randint(0, 2 ** config.num_flag_bits, (3, 5))
    manual_bits = torch.arange(config.num_flag_bits)
    manual = ((flags.unsqueeze(-1) >> manual_bits) & 1).to(
        model.flag_bits.weight.dtype) @ model.flag_bits.weight
    assert torch.equal(model._flag_vectors(flags), manual)

    batch = tiny_batch(config)
    with torch.no_grad():
        implicit = model(batch)
        explicit = copy.deepcopy(batch)
        explicit.entity_pos = torch.arange(batch.scene_len).repeat(
            batch.batch_size, 1)
        explicit.pos_mask = torch.ones_like(batch.scene_valid)
        explicit_out = model(explicit)
    assert torch.equal(implicit.scores, explicit_out.scores)
    assert torch.equal(implicit.outcome_logits, explicit_out.outcome_logits)


def test_attention_mask_is_the_exact_boolean_view_on_cpu():
    valid = torch.tensor([[True, True, False], [True, False, False]])
    mask = _attention_mask(valid, torch.float32)
    assert mask.dtype is torch.bool
    assert mask.shape == (2, 1, 1, 3)
    assert torch.equal(mask[:, 0, 0, :], valid)
    # A padded row still has at least the always-valid global token key.
    assert bool(valid.any(1).all())


def test_freeze_text_encoder_keeps_state_dict_and_forward_outputs():
    config = tiny_config()
    model = Rl6MFast(config).eval()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    frozen = model.freeze_text_encoder_for_closed_vocab()
    assert frozen
    assert all(not parameter.requires_grad for parameter in model.text_token.parameters())
    assert all(not parameter.requires_grad for parameter in model.text_layers.parameters())
    assert all(not parameter.requires_grad
               for parameter in model.text_projection.parameters())
    assert all(parameter.requires_grad
               for name, parameter in model.named_parameters()
               if not name.startswith(("text_token", "text_layers", "text_projection")))
    after = model.state_dict()
    assert set(after) == set(before)
    assert all(torch.equal(before[name], after[name]) for name in before)

    batch = tiny_batch(config)
    with torch.no_grad():
        output = model(batch)
    assert bool(torch.isfinite(output.scores[batch.action_valid]).all())

    # A text row still runs the (now frozen) encoder and adds no gradients.
    text = copy.deepcopy(batch)
    text.text_ids = torch.ones(2, 3, dtype=torch.long)
    text.text_valid = torch.ones(2, 3, dtype=torch.bool)
    text.text_owner = torch.tensor([0, 7])
    output = model(text)
    output.pooled.sum().backward()
    assert model.text_token.weight.grad is None
    assert model.entity_def.weight.grad is not None
