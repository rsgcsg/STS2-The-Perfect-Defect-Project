import json
import socket
import struct
from unittest.mock import Mock

import pytest

from spire.direct import HostError, Sampling, sample
from spire.p1 import Vocabulary
from tests.public_frame import FRAME, VOCAB


@pytest.mark.parametrize("options", [
    dict(episodes=True), dict(episodes=0), dict(uses=-1), dict(capacity=1.5),
    dict(save_share=float("nan")), dict(problem_share=True), dict(act_floor=.34),
    dict(act_weights=(0, 0, 0)), dict(act_weights=(1, 1)), dict(problem_mode="typo"),
])
def test_invalid_sampling(options):
    with pytest.raises(ValueError):
        Sampling(**{"episodes": 2, **options})


def test_requested_and_observed_settings():
    sampling = Sampling(3, .5, problem_mode="target")
    options = sampling.options("A")
    assert options["ARM"] == "control" and "SEED_LIST" not in options
    assert options["SAVE_PROBLEM_ACT_MODE"] == "target"
    actual = dict(mode="fixed", initial=[.35, .33, .32], draws=True, floor=.1,
                  problem_mode="target")
    assert sampling.matches(dict(save_starts_share=.5, save_sampling=actual))
    for changes in [dict(draws=False), dict(initial=[.33, .35, .32]), dict(mode="greedy_cell")]:
        assert not sampling.matches(dict(save_starts_share=.5, save_sampling=actual | changes))


def packet(kind, snapshot, token, payload):
    return struct.pack("<4sHHIQQI", b"DHR1", 1, 8 | kind, len(payload), snapshot, token, 0) + payload


def final(ep, snapshot, token, flags):
    return packet(1, snapshot, token, struct.pack("<QBBHBBHffQQII", ep, 1, 1, 3, 0, 0,
                                                  0, 0., 0., ep, 0, flags, 0))


@pytest.mark.parametrize("flags", [6, 4, 0, 22])
def test_control_validates_episode_markers(tmp_path, monkeypatch, flags):
    """An actual terminal, then a problem save. Last commit must name both markers."""
    vocab = Vocabulary.loads(VOCAB)
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_bytes(VOCAB)
    dll = tmp_path / "src/worker/bin/Release/net9.0/host.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(VOCAB)
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/sts2.dll").write_bytes(VOCAB)
    import hashlib
    digest = hashlib.sha256(VOCAB).hexdigest()
    # The fake game DLL is the vocabulary fixture.
    monkeypatch.setattr("spire.direct.GAME", dict(game_sha256=digest, sts2_mvid="fixture"))
    monkeypatch.setattr("spire.direct.PROGRESS", digest)
    runtime = dict(sts2_mvid="fixture", direct_input="p1v3-direct-2", headless_dll_sha256=digest,
                   sts2_dll_sha256=digest, vocab_sha256=digest)
    log = tmp_path / "worker.log"

    def write(**event):
        with log.open("ab") as out:
            out.write(json.dumps(event).encode() + b"\n")

    def start(args, *, env, **kw):
        write(type="direct_baseline_verified", baseline="normal-sp-all-unlocked-v1",
              strict_verified=True, progress_sha256=digest)
        write(type="direct_ready", runtime=runtime, character="Defect", arm="control",
              ascension=0, save_pool=True, shadow=False, step_budget=False, max_steps=4096,
              snapshot=1, control_token=99, vocab_digest=vocab.digest,
              vocab_version=vocab.version_token, save_starts_share=1,
              save_sampling=dict(mode="fixed", initial=[.35, .33, .32], draws=True,
                                 floor=.1, problem_mode="natural"))
        write(type="direct_episode", seed="A", episode=1, episode_id=1, snapshot=1,
              control_token=99, problem=False, save_start=False, save_act=None,
              save_from_greedy=None, save_id=None, loaded_floor=0)
        peer.connect(env["STS2_HEADLESS_DIRECT_SOCKET"])
        peer.sendall(packet(0, 1, 99, FRAME))
        return Mock(**{"poll.return_value": None, "wait.return_value": 0})

    def end(number, snapshot, saved):
        write(type="direct_exit", status="terminal", episode=number, episode_id=number,
              snapshot=snapshot, terminal=True, victory=False, arm="control", ascension=0,
              steps=1, problem=saved, save_start=saved, outcome_class=3, reward=0, hp_target=0)

    monkeypatch.setattr("spire.direct.subprocess.Popen", start)
    with socket.socket(socket.AF_UNIX) as peer, sample(
            dll, vocab_file, seed="A", log=log, budget=0, sampling=Sampling(2, 1)) as games:
        first = next(games)
        peer.sendall(final(1, 2, 99, 0))
        assert first.submit(0)["receipt_id"] == 1
        end(1, 2, False)
        write(type="direct_episode", seed=None, episode=2, episode_id=2, snapshot=4,
              control_token=88, problem=True, save_start=True, save_act=1,
              save_from_greedy=False, save_id="1" * 16, loaded_floor=2)
        peer.sendall(packet(0, 4, 88, FRAME))
        assert first.advance() is None
        second = next(games)
        assert second.origin == "problem" and second.step == 0
        peer.sendall(final(2, 5, 88, flags))
        if flags != 6:
            with pytest.raises(HostError, match="successor"):
                second.submit(0)
            with pytest.raises(HostError, match="unfinished"):
                next(games)
            return
        assert second.submit(0)["receipt_id"] == 2
        end(2, 5, True)
        assert second.advance() is None and second.result["problem"]
        assert next(games, None) is None


@pytest.mark.parametrize("invalid", [
    {"seed": "another"}, {"save_from_greedy": True}, {"save_id": "NOT_AN_ID"},
    {"loaded_floor": True}, {"save_act": 0}, {"problem": 1},
])
def test_gateway_and_direct_reject_invalid_save_identity(invalid):
    from spire.direct import episode_origin
    birth = dict(seed=None, save_start=True, problem=True, loaded_floor=27, save_act=2,
                 save_from_greedy=False, save_id="4576ed7c1b1e0ce3")
    pool = Sampling(2, 1.)
    assert episode_origin(birth, 2, "A", pool) == (6, "problem")
    with pytest.raises(HostError):
        episode_origin(dict(birth, **invalid), 2, "A", pool)


def test_gateway_counts_episodes_and_effective_policy_rows_separately():
    from spire.learning.gateway import composition
    observed = composition([
        dict(origin="general", confirmed=9, policy_rows=3, won=True),
        dict(origin="fresh", confirmed=100, policy_rows=80, won=False),
        dict(origin="fresh", confirmed=75, policy_rows=70, won=False)])
    assert observed["fresh"] == dict(games=2, rows=175, policy_rows=150, wins=0)
    assert observed["general"] == dict(games=1, rows=9, policy_rows=3, wins=1)
    assert observed["problem"] == dict(games=0, rows=0, policy_rows=0, wins=0)
