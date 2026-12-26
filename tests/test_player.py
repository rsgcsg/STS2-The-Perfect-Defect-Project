"""Small analytical policy, frozen P1v3 frame and safetensors reader."""
import base64
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from spire.players import load_policy
from spire.players.actor import Actor


# Reproduce with 7ff71aa08 tests/test_player.py game: vocabulary.dumps() and frame.
# Combat turn with player HP 20/30, end_turn then play_card.
VOCAB = (
    b'{"digest":"9b80ff205c4d12dcbe81cc36fc7b824b99ef396177c12b73d914413e910bcbdb","namespaces'
    b'":{"action":[{"id":"combat.end_turn"},{"id":"combat.play_card"}],"card":[],"character":['
    b'],"companion":[],"enchant":[],"enemy":[],"event":[],"field":[],"intent":[],"keyword":[],'
    b'"node":[],"option":[],"orb":[],"potion":[],"relic":[],"status":[]},"schema":"stpd/p1-v3-'
    b'vocab-1","version":1}'
)
FRAME = base64.b64decode(
    b'UDFWMwEAsAAeAAEA+uiB2M1Lf3lyzar2U5udUpuA/yBcTRLcGB8jAU8ffaBmPArKXp6C91AhXB1s/1FXauHi0v35'
    b'yFeJn0dfcUIpQPt34Gfm4kYij7YiMYQvk+iAO6Nhk5Qm0eIAAACSAQAAkZ2xZAEAAAAAAAEAAAAAAAAAAAAAAAEA'
    b'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAIAAAAFACoAAAADAAAAAAAAAAEAAAAAAAAAAwAAAAAA'
    b'AAAAAAAAAAAAAGKwI47D0XxqAAAAAhQAAgAeAAEAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAIAAQEAAAAAAAAAAAAA'
    b'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAABAAAAAAAAAAQGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQA'
    b'AAAAAAAAAAAAAAAAAAAPAAAAFwAAACIAAAAqAAAAJC5zY2VuZS5jb250ZW50JC5zdGF0dXNjb21iYXRfdHVybmRl'
    b'Y2lzaW9u'
)


@pytest.fixture
def game(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_bytes(VOCAB)
    return path, FRAME, {
        "schema": "stpd/rl6-checkpoint-1", "model_arch": "mfast_192",
        "schema_hash_u64": 8754799548104304890, "encoder_sha_u64": 5953085067376643442,
        "vocab_digest": '9b80ff205c4d12dcbe81cc36fc7b824b99ef396177c12b73d914413e910bcbdb', "policy_version": 0,
    }


def metadata(values):
    return torch.tensor(list(json.dumps(values).encode()), dtype=torch.uint8)


def test_choice_and_clock(tmp_path, game):
    vocab, frame, meta = game
    data = {"__meta__": metadata(meta)}
    # Zeroing the attention and feed-forward layers leaves their residuals.
    # Pooled dimension 0 = (-0.04 * step / budget) / (player + global).
    with torch.random.fork_rng(devices=[]):
        state = Actor().state_dict()
    for prefix, preferred in (("model", 2), ("ema", 1)):
        tensors = {k: torch.zeros_like(v) for k, v in state.items()}
        tensors["action_kind.weight"][preferred, 0] = 1
        tensors["score_head.0.weight"][0, 0] = 1
        tensors["score_head.0.weight"][0, 192] = 100
        tensors["score_head.2.weight"][0, 0] = 1
        data.update({f"{prefix}/{k}": v for k, v in tensors.items()})
    checkpoint = tmp_path / "model.safetensors"
    save_file(data, checkpoint)
    raw = load_policy(checkpoint, vocab)
    ema = load_policy(checkpoint, vocab, ema=True)
    assert raw.version == ema.version == 0
    first = raw.choose(frame, step=0, budget=8192)
    assert first == raw.choose(frame, step=4096, budget=0)
    gelu = 0.5 * (1 + math.erf(1 / math.sqrt(2)))
    assert first.index == 1
    assert first.scores == pytest.approx((0, gelu))
    averaged = ema.choose(frame, step=0, budget=8192)
    assert averaged.index == 0
    assert averaged.scores == pytest.approx((gelu, 0))
    halfway = raw.choose(frame, step=4096, budget=8192)
    assert halfway.scores == pytest.approx((gelu - 1, 0), abs=1e-6)
    assert halfway.index == 1
    for step, budget in ((-1, 0), (True, 1), (0, -1), (8192, 8192), (0, False)):
        with pytest.raises(ValueError):
            raw.choose(frame, step=step, budget=budget)
    with pytest.raises(ValueError, match="crc"):
        raw.choose(frame[:-1] + bytes([frame[-1] ^ 1]), step=0, budget=0)


@pytest.mark.parametrize(("key", "bad"), [
    ("schema", "unknown"), ("model_arch", "mfast_256"), ("schema_hash_u64", 0),
    ("encoder_sha_u64", 0), ("vocab_digest", "invalid"), ("policy_version", True),
])
def test_mismatched_checkpoint(tmp_path, game, key, bad):
    vocab, _, meta = game
    checkpoint = tmp_path / "bad.safetensors"
    save_file({"__meta__": metadata({**meta, key: bad})}, checkpoint)
    with pytest.raises(ValueError, match=key):
        load_policy(checkpoint, vocab)


def test_no_ema_fallback(tmp_path, game):
    vocab, _, meta = game
    checkpoint = tmp_path / "light.safetensors"
    save_file({"__meta__": metadata({**meta, "weights_only": True})}, checkpoint)
    with pytest.raises(ValueError, match="EMA"):
        load_policy(checkpoint, vocab, ema=True)


def test_incomplete_actor_rejected(tmp_path, game):
    vocab, _, meta = game
    checkpoint = tmp_path / "incomplete.safetensors"
    save_file({"__meta__": metadata(meta), "model/global_base": torch.zeros(192)}, checkpoint)
    with pytest.raises(ValueError, match="incomplete"):
        load_policy(checkpoint, vocab)
