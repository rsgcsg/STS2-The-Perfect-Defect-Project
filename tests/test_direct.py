"""DHR1 negative cases on actual sockets. Only the wire peer is simulated."""
import json
import socket
import struct

import pytest

from spire.direct import Game, HostError, PROGRESS
from spire.p1 import Vocabulary
from tests.public_frame import FRAME, VOCAB


def request(flags, snapshot, payload):
    return struct.pack("<4sHHIQQI", b"DHR1", 1, flags, len(payload), snapshot, 99, 0) + payload


def commit(status=1, receipt=1, flags=1):
    return request(5, 2, struct.pack("<QBBHBBHffQQII", receipt, status, 0, 0, 0, 0,
                                    0, 0., 50., 1, 0, flags, 0))


@pytest.fixture
def pair(tmp_path):
    vocab = Vocabulary.loads(VOCAB)
    frame = FRAME
    log = tmp_path / "worker.log"
    records = [
        dict(type="direct_baseline_verified", baseline="normal-sp-all-unlocked-v1",
             strict_verified=True, progress_sha256=PROGRESS),
        dict(type="direct_ready", runtime={}, character="Defect", arm="greedy", ascension=0,
             save_pool=False, shadow=False, step_budget=False, max_steps=5,
             snapshot=1, control_token=99, vocab_digest=vocab.digest,
             vocab_version=vocab.version_token),
        dict(type="direct_episode", seed="seed", episode=1, episode_id=1, snapshot=1,
             control_token=99, problem=False, save_start=False),
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    conn, peer = socket.socketpair()
    with conn, peer:
        conn.settimeout(1)
        peer.sendall(request(4, 1, frame))
        yield Game(conn, None, log, vocab, {}, "seed", 5, False), peer


@pytest.mark.parametrize("payload,status", [
    (commit(2, flags=0), "NotStarted"), (commit(3, flags=0), "Unknown"),
    (commit(4, flags=0), "EnvCrash"), (commit(receipt=2), "unknown"),
    (commit(flags=16), "unknown"), (commit()[:-1], "unknown"), (b"", "unknown"),
])
def test_failed_submission_is_never_reissued(pair, payload, status):
    game, peer = pair
    peer.sendall(payload)
    peer.shutdown(socket.SHUT_WR)
    with pytest.raises(HostError):
        game.submit(0)
    assert game.status == status
    assert (game.ack is None) == (status == "unknown")
    with pytest.raises(HostError):
        game.submit(0)
    with pytest.raises(HostError):
        game.advance()
    assert peer.recv(128) == struct.pack("<4sHBBHHQI", b"DHR1", 1, 1, 0, 0, 0, 1, 0)


def test_lost_or_wrong_successor_keeps_commit(pair):
    game, peer = pair
    for index in (True, -1, 1):
        with pytest.raises(ValueError):
            game.submit(index)
    peer.sendall(commit() + request(4, 7, game.frame))
    ack = game.submit(0)
    assert ack["status"] == "Delivered"
    with pytest.raises(HostError, match="snapshot"):
        game.advance()
    assert game.ack == ack and game.frame is None and game.result is None
    with pytest.raises(HostError):
        game.advance()
    with pytest.raises(HostError):
        game.submit(0)


@pytest.mark.parametrize("flags", [5, 7])
def test_greedy_rejects_save_markers(pair, flags):
    game, peer = pair
    peer.sendall(commit(flags=flags))
    with pytest.raises(HostError, match="successor"):
        game.submit(0)
    assert game.status == "unknown"
