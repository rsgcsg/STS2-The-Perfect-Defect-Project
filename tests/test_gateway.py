"""A DHR1 client driving the compiled gateway and its real shared-memory pages."""
import ctypes
import hashlib
import json
import socket
import struct
import zlib

import numpy as np
import pytest

from spire.direct import _COMMIT, _HEADER, _REPLY, _read
from spire.gateway import _bridge as bridge
from spire.p1 import Vocabulary, schema
from spire.p1.wire import HEADER_BYTES, HEADER_STRUCT, _header_digests, unpack_wire_row
from tests.test_player import FRAME, VOCAB


def known_player():
    # The single player in the test frame has no registered character.
    # Give it id 1 in this fixture. The native decoder refuses unknown text.
    registry = json.loads(VOCAB)
    del registry["digest"]
    registry["namespaces"]["character"].append({"id": "DEFECT"})
    canonical = json.dumps(registry, sort_keys=True, separators=(",", ":")).encode()
    registry["digest"] = hashlib.sha256(canonical).hexdigest()
    vocab = Vocabulary.loads(json.dumps(registry))
    frame = bytearray(FRAME)
    payload = memoryview(frame)[HEADER_BYTES:]
    struct.pack_into("<HB", payload, 40, 1, 1)
    header = list(HEADER_STRUCT.unpack_from(frame))
    header[8] = vocab.version_token
    header[9:11] = _header_digests(payload, 72, 112)
    header[-1] = zlib.crc32(payload)
    HEADER_STRUCT.pack_into(frame, 0, *header)
    row = unpack_wire_row(frame, vocabulary=vocab)
    assert row.player.character_def_id[0] == 1
    return bytes(frame), vocab


def config(tmp_path, vocab):
    return bridge.build_gateway_config(
        bind_host="127.0.0.1", shm_name=tmp_path / "region.shm", vocabulary=vocab,
        encoder_sha_u64=schema.ENCODER_SHA_U64, num_io_shards=1, num_decode_workers=0,
        max_batch_rows=16, hot_target_rows=16, greedy_worker_fraction=0,
        episode_log_path=tmp_path / "episodes.jsonl")


def reply(sock):
    magic, version, status, pad, index, reserved, receipt, detail = _REPLY.unpack(_read(sock, _REPLY.size))
    assert (magic, version, pad, reserved, detail) == (b"DHR1", 1, 0, 0, 0)
    return status, index, receipt


def decide(gateway, sock, frame, snapshot, fraction):
    sock.sendall(_HEADER.pack(b"DHR1", 1, 8, len(frame), snapshot, 0, 0) + frame)
    ready = gateway.poll_batch(3000)
    assert ready is not None and ready.valid_rows == 1
    arrays = gateway.slots[ready.slot_index].arrays
    assert arrays["step_fraction"][0] == fraction
    assert list(arrays["action_valid"][0, :2]) == [True, True]
    rows = ready.padded_rows
    scores = np.zeros((rows, ready.action_len), np.float32)
    scores[:, 1] = 100
    outcome = np.full((rows, 53), -np.inf, np.float32)
    outcome[:, 49] = 0
    assert gateway.complete_batch(ready, scores, outcome, np.zeros(rows, np.float32)) == 0
    status, action, receipt = reply(sock)
    assert (status, action) == (1, 1)
    return receipt


def commit(sock, receipt, step, terminal=False):
    ack = _COMMIT.pack(receipt, 1, terminal, 49 if terminal else 0,
                       0, 1, 0, float(terminal), 20, 1, step, 0 if terminal else 1, 0)
    sock.sendall(_HEADER.pack(b"DHR1", 1, 9, len(ack), step+2, 0, 0) + ack)
    return reply(sock)


@pytest.mark.parametrize("options", [{}, {"step_budget": 8192}])
def test_dhr1_to_committed_arena(tmp_path, monkeypatch, options):
    monkeypatch.setenv("FC_RL6_STEP_BUDGET", "1")
    frame, vocab = known_player()
    bundle = config(tmp_path, vocab)
    with bridge.Gateway(bundle, max_rows=16, **options) as gateway:
        gateway.start()
        assert gateway.set_policy_version(7) == 0
        with (socket.create_connection(("127.0.0.1", gateway.bound_port()), timeout=4) as sock,
              bridge.ShmRegionReader(tmp_path / "region.shm") as reader):
            assert reader.header.abi_version == 4
            assert reader.header.vocab_version_token == vocab.version_token
            first = decide(gateway, sock, frame, 1, 0)
            assert not reader.chunks()
            assert commit(sock, first, 0) == (1, 0, first)
            assert not reader.chunks()
            fraction = 1/8192 if options else 0
            last = decide(gateway, sock, frame, 2, fraction)
            assert commit(sock, last, 1, terminal=True) == (1, 0, last)
            chunk, = reader.chunks()
            assert chunk.row_count == 2 and chunk.flags == bridge.RL6_CHUNK_FLAG_TERMINAL
            assert chunk.descriptor_crc32 == bridge.chunk_crc(chunk)
            for i, rid in enumerate([first, last]):
                row = reader.chunk_row(chunk, i)
                meta = row["meta"]
                assert meta.receipt_id == rid and meta.commit_status == 1
                assert meta.step_index == i and meta.action_index == 1 and meta.policy_version == 7
                assert meta.step_fraction == i * fraction
                assert meta.flags & bridge.RL6_ROW_FLAG_COMMITTED
                assert meta.payload_crc32 == zlib.crc32(row["payload"][:meta.payload_bytes])
                assert row["outcome_probs"][49] == meta.value == 1
        assert gateway.stats_dict()["trained_commits_acked"] == 2


def test_clock_rejects_skipped_step_before_publication(tmp_path):
    frame, vocab = known_player()
    with bridge.Gateway(config(tmp_path, vocab), step_budget=8192, max_rows=16) as gateway:
        gateway.start()
        with (socket.create_connection(("127.0.0.1", gateway.bound_port()), timeout=4) as sock,
              bridge.ShmRegionReader(tmp_path / "region.shm") as reader):
            receipt = decide(gateway, sock, frame, 1, 0)
            assert commit(sock, receipt, 1, terminal=True) == (3, 0, receipt)
            assert not reader.chunks()
            assert gateway.stats_dict()["commit_acks_rejected"] == 1


def test_config_layout_and_decoder_refusal():
    assert bridge.native_abi_version() == 4
    config_type = bridge.Rl6GatewayConfig
    assert ctypes.sizeof(config_type) == 216
    assert config_type.step_budget.offset == 204 and config_type.episode_log_path.offset == 208
    assert bridge.decode_one_compact_result(FRAME, vocabulary=Vocabulary.loads(VOCAB))[0] == -3
    frame, vocab = known_player()
    assert bridge.decode_one_compact_result(frame, vocabulary=vocab)[0] == 0
    assert bridge.decode_one_compact_result(frame[:-1], vocabulary=vocab)[0] != 0


@pytest.mark.parametrize("budget", [True, -1, 1.5, "8192", 1000001, 2**32])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="step_budget"):
        bridge.Gateway(step_budget=budget)


def test_write_permission_failure_is_reported(tmp_path, monkeypatch):
    import os

    path = tmp_path / "region"
    path.write_bytes(bytes(320))
    open_file = os.open

    def readonly(file, flags):
        if flags == os.O_RDWR:
            raise PermissionError("region locked")
        return open_file(file, flags)

    monkeypatch.setattr(os, "open", readonly)
    with pytest.raises(PermissionError, match="region locked"):
        bridge.ShmRegionReader(path, writable=True)


def test_existing_arena_is_never_truncated_or_unlinked(tmp_path):
    _, vocab = known_player()
    path = tmp_path / "region.shm"
    path.write_bytes(b"previous capture")
    with pytest.raises(bridge.NativeBridgeError, match="shm_open_failed"):
        with bridge.Gateway(config(tmp_path, vocab), max_rows=16):
            pytest.fail("the original region was replaced")
    assert path.read_bytes() == b"previous capture"
