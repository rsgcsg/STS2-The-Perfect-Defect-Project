"""Independent corruption controls for the frozen one-action release frame."""
import hashlib
import json
import zlib

import pytest

from spire.p1 import Vocabulary
from spire.p1.wire import WireError, unpack_wire_row
from tests.public_frame import FRAME, VOCAB


@pytest.fixture
def vocab():
    return Vocabulary.loads(VOCAB)


def test_release_frame(vocab):
    row = unpack_wire_row(FRAME, vocabulary=vocab)
    assert row.header.encoder_sha == 5953085067376643442
    assert row.actions.kind_id.tolist() == [1]
    assert not row.actions.kind_id.flags.writeable
    assert vocab.identifier("action", 1) == "combat.end_turn"
    assert vocab.identifier("action", 0) is None
    assert row.texts.text(2) == "decision"


@pytest.mark.parametrize("offset, code", [
    (12, "wire_schema_hash"), (20, "wire_encoder"), (28, "wire_vocabulary"),
    (36, "observation digest"), (68, "catalog digest"),
    (108, "wire_crc"), (172, "wire_length"),
])
def test_damaged_header(vocab, offset, code):
    data = bytearray(FRAME)
    data[offset] ^= 1
    with pytest.raises(WireError, match=code):
        unpack_wire_row(bytes(data), vocabulary=vocab)


@pytest.mark.parametrize("offset, value, reason", [
    (0, 2, "unknown action id"), (2, 0, "kind_known disagree"),
    (4, 3, "references text"), (12, 1, "operand counts"), (14, 1, "preview counts"),
    (28, 1, "extension owner"), (30, 255, "wire_enum"),
    (52, 1, "text offsets"), (64, 255, "UTF-8"),
])
def test_invalid_payload_even_with_fresh_checksums(vocab, offset, value, reason):
    # Only this fixture has a 20-byte catalog at payload offset zero.
    data = bytearray(FRAME)
    data[176 + offset] = value
    data[36:68] = hashlib.sha256(data[196:]).digest()
    data[68:100] = hashlib.sha256(data[176:196]).digest()
    data[108:112] = zlib.crc32(data[176:]).to_bytes(4, "little")
    with pytest.raises(WireError, match=reason):
        unpack_wire_row(bytes(data), vocabulary=vocab)


def test_vocabulary_normalization(vocab):
    data = json.loads(VOCAB)
    data["namespaces"] = {"action": ["combat.end_turn"]}
    assert Vocabulary.loads(json.dumps(data)) == vocab
    data["namespaces"]["action"] = [{"id": "combat.end_turn", "name": "Changed"}]
    with pytest.raises(ValueError, match="digest"):
        Vocabulary.loads(json.dumps(data))


@pytest.mark.parametrize("field, value, reason", [
    ("version", True, "version"), ("namespaces", None, "fields"),
    ("namespaces", {"action": {}}, "registry"),
    ("namespaces", {"action": [{}]}, "id"),
    ("namespaces", {"action": ["x", "x"]}, "duplicate"),
])
def test_invalid_vocabulary(field, value, reason):
    with pytest.raises(ValueError, match=reason):
        Vocabulary.loads(json.dumps({**json.loads(VOCAB), field: value}))
