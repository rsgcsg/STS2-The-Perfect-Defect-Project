"""RL6 R20 Track A native gateway tests.

Covers:
  * DHR1 framing differential + malformed frame refusals (zero training rows)
  * P1v3 one-pass compact decode/gather bit-for-bit parity vs the Python batch
  * SplitMix64 + softmax + expected value parity vs ``_score_batch_cpu``
  * CommitAck / chunk / version / gap / greedy / disconnect adversarial cases
  * Live TCP multi-client and Unix-socket closed loops against SHM + JSONL
  * Sanitizer build + standalone ASan/UBSan harness
"""
from __future__ import annotations

import contextlib
import copy
import json
import socket
import struct
import threading
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from test_p1_v3_contract import combat_observation

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_inference import (
    _PACKED_ACTION_OFFSET,
    _PACKED_LOGP_OFFSET,
    _PACKED_VALUE_OFFSET,
    Rl6InferenceRuntime,
)
from stpd.p1.rl6_inference import (
    greedy_connection as py_greedy_connection,
)
from stpd.p1.rl6_model import Rl6ModelConfig
from stpd.p1.v3 import transport as T
from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_heads import OUTCOME_CLASSES, outcome_reward_table
from stpd.rl6_native import _bridge as bridge
from stpd.rl6_native.build import build_native_library

VOCAB_PATH = (Path(__file__).resolve().parents[2]
              / "components" / "direct-host" / "fixtures"
              / "p1v3_vocab_sts2_v01110.json")


@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_PATH.read_bytes())


@pytest.fixture(scope="module")
def reward_table32() -> np.ndarray:
    return outcome_reward_table(dtype=torch.float32).numpy().copy()


def _clean_observation(*, cards: int = 4, actions: int = 5,
                       ascension: int = 10, enemies: int = 3) -> dict[str, Any]:
    obs = copy.deepcopy(combat_observation(cards=cards))
    obs["run"]["content"]["ascension"] = int(ascension)
    for card in obs["scene"]["content"]["hand"]:
        if card.get("definition_id") == "UNKNOWN_NEW_CARD":
            card.update(definition_id="STRIKE_IRONCLAD", name="Strike",
                        type="Attack", cost=1, description="Deal 6 damage.",
                        can_play=True)
            card.pop("unplayable_reason", None)
            card.pop("keywords", None)
    base_enemies = obs["scene"]["content"]["enemies"]
    enemy_defs = [("CULTIST", "Cultist"), ("JAW_WORM", "Jaw Worm"),
                  ("LOUSE", "Louse")]
    new_enemies = []
    for index in range(enemies):
        if index < len(base_enemies):
            new_enemies.append(base_enemies[index])
        else:
            definition_id, name = enemy_defs[index % 3]
            enemy = copy.deepcopy(base_enemies[0])
            enemy["entity_id"] = f"e{index + 1}"
            enemy["definition_id"] = definition_id
            enemy["name"] = name
            enemy["intent"] = {
                "kind": "attack", "definition_id": "INCANTATION",
                "damage": 3, "hits": 1,
            }
            new_enemies.append(enemy)
    obs["scene"]["content"]["enemies"] = new_enemies
    catalog = []
    kinds = ["combat.play_card", "potion.use", "combat.end_turn",
             "select.pick", "reward.skip"]
    for index in range(actions):
        kind = kinds[index % len(kinds)]
        entry: dict[str, Any] = {
            "choice_id": f"a{index}", "kind": kind, "label": f"act{index}",
            "mapped": bool(index % 2),
        }
        if kind == "combat.play_card":
            entry["subject"] = "c1"
            entry["target"] = None
        elif kind == "potion.use":
            entry["subject"] = "potion1"
            entry["target"] = "p1"
        catalog.append(entry)
    obs["catalog"] = catalog
    return obs


def _clean_frame(vocabulary: Vocabulary, **kwargs: Any) -> bytes:
    return encode_observation(_clean_observation(**kwargs),
                              vocabulary=vocabulary).wire


def _outcome_logits_one_hot(row_count: int, cls: int = 48) -> np.ndarray:
    outcome = np.full((row_count, OUTCOME_CLASSES), -np.inf, dtype=np.float32)
    outcome[:, cls] = 0.0
    return outcome


class Dhr1Client:
    """Synchronous DHR1 test client over a real socket."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.file = sock.makefile("rb")

    def send_raw(self, payload: bytes) -> None:
        self.sock.sendall(payload)

    def decide(self, frame: bytes, *, snapshot_id: int, control_token: int = 0,
               flags: int = 0) -> T.Dhr1Receipt:
        self.sock.sendall(T.encode_request(
            frame, snapshot_id, control_token, flags=flags))
        return T.read_response(self.file)

    def read_response(self) -> T.Dhr1Receipt:
        return T.read_response(self.file)

    def send_ack(self, ack: T.CommitAckPayload, *, next_snapshot_id: int = 0,
                 control_token: int = 0) -> None:
        self.sock.sendall(T.encode_commit_ack_request(
            ack, next_snapshot_id, control_token))

    def ack(self, receipt_id: int, *, episode_id: int, step_index: int,
            terminal: bool = False, outcome_class: int = 0,
            ascension: int = 0, combat: bool = False, reward: float = 0.0,
            hp_target: float = 1.0, next_flags: int = 0,
            next_snapshot_id: int = 0, control_token: int = 0,
            status: T.DirectReceiptStatus = T.DirectReceiptStatus.Delivered,
            ) -> T.Dhr1Receipt:
        payload = T.CommitAckPayload(
            receipt_id=receipt_id, commit_status=status, terminal=terminal,
            outcome_class=outcome_class, ascension=ascension, combat=combat,
            reward=reward, hp_target=hp_target, episode_id=episode_id,
            step_index=step_index, next_flags=next_flags)
        self.send_ack(payload, next_snapshot_id=next_snapshot_id,
                      control_token=control_token)
        return self.read_response()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.file.close()
        with contextlib.suppress(OSError):
            self.sock.close()


class StubGpu(threading.Thread):
    """Deterministic stub GPU owner: poll -> complete with fixed logits."""

    def __init__(self, gateway: bridge.Gateway, *,
                 outcome_class: int = 48, score_first: float = 5.0,
                 hp_value: float = 7.0) -> None:
        super().__init__(daemon=True)
        self.gateway = gateway
        self.outcome_class = outcome_class
        self.score_first = score_first
        self.hp_value = hp_value
        self._stop_event = threading.Event()
        self.completed: list[bridge.Rl6ReadyBatch] = []
        self.errors: list[BaseException] = []

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                ready = self.gateway.poll_batch(10)
            except bridge.NativeBridgeError:
                return
            if ready is None:
                continue
            scores = np.zeros((ready.padded_rows, ready.action_len),
                              dtype=np.float32)
            if ready.action_len > 0:
                scores[:, 0] = self.score_first
            outcome = _outcome_logits_one_hot(ready.padded_rows,
                                              self.outcome_class)
            hp = np.full(ready.padded_rows, self.hp_value, dtype=np.float32)
            try:
                rc = self.gateway.complete_batch(
                    ready.batch_id, scores, outcome, hp, ready.action_len)
            except bridge.NativeBridgeError as error:
                self.errors.append(error)
                return
            if rc != 0:
                self.errors.append(RuntimeError(f"complete_batch={rc}"))
            self.completed.append(ready)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=3.0)
        if self.is_alive():
            raise AssertionError("stub GPU thread did not stop")


@dataclass
class GatewayEnv:
    gateway: bridge.Gateway
    gpu: StubGpu
    shm_path: Path
    log_path: Path
    port: int

    def client(self) -> Dhr1Client:
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=3.0)
        return Dhr1Client(sock)

    def reader(self, *, writable: bool = True) -> bridge.ShmRegionReader:
        return bridge.ShmRegionReader(self.shm_path, writable=writable)

    def stats(self) -> dict[str, Any]:
        return self.gateway.stats_dict()


@contextlib.contextmanager
def gateway_env(
    tmp_path: Path,
    vocabulary: Vocabulary,
    *,
    stub_kwargs: dict[str, Any] | None = None,
    staging_slots: int = 2,
    max_rows: int = 256,
    max_scene: int = 256,
    max_action: int = 64,
    **overrides: Any,
) -> Iterator[GatewayEnv]:
    options: dict[str, Any] = {
        "shm_name": tmp_path / "region.shm",
        "episode_log_path": tmp_path / "episode.jsonl",
        "bind_host": "127.0.0.1",
        "bind_port": 0,
        "vocabulary": vocabulary,
        "greedy_worker_fraction": 0.0,
        "num_io_shards": 2,
        "num_decode_workers": 2,
        "max_batch_rows": 64,
        "hot_target_rows": 16,
        "hot_max_wait_ms": 5.0,
        "cold_max_wait_ms": 5.0,
        "action_bucket_8": 1,
        "episode_chunk_steps": 32,
        "audit_sample_modulus": 0,
        "sampling_seed": 20261206,
        "temperature": 1.0,
        "page_prefix": "r20",
    }
    options.update(overrides)
    bundle = bridge.build_gateway_config(**options)
    gateway = bridge.Gateway(
        bundle, staging_slots=staging_slots, max_rows=max_rows,
        max_scene=max_scene, max_action=max_action)
    gateway.start()
    gpu = StubGpu(gateway, **(stub_kwargs or {}))
    gpu.start()
    env = GatewayEnv(
        gateway=gateway, gpu=gpu,
        shm_path=Path(options["shm_name"]),
        log_path=Path(options["episode_log_path"]),
        port=gateway.bound_port())
    try:
        yield env
    finally:
        gpu.stop()
        with contextlib.suppress(Exception):
            gateway.drain_and_stop(500)
        with contextlib.suppress(Exception):
            gateway.destroy()


def _wait_until(predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def _verify_chunk(reader: bridge.ShmRegionReader,
                  descriptor: bridge.Rl6ChunkDescriptor) -> list[dict[str, Any]]:
    assert descriptor.chunk_id >= 1
    assert 1 <= descriptor.row_count <= bridge.RL6_MAX_CHUNK_ROWS
    assert descriptor.descriptor_crc32 == bridge.chunk_crc(descriptor)
    assert bridge.episode_id_of(descriptor)
    flags = int(descriptor.flags)
    if flags & bridge.RL6_CHUNK_FLAG_TERMINAL:
        assert not (flags & bridge.RL6_CHUNK_FLAG_HAS_BOUNDARY)
        assert descriptor.bootstrap_value == 0.0
        assert all(float(x) == 0.0 for x in descriptor.boundary_probs)
        assert descriptor.successor_snapshot_id == 0
    else:
        assert flags & bridge.RL6_CHUNK_FLAG_HAS_BOUNDARY
        assert flags & bridge.RL6_CHUNK_FLAG_HAS_SNAPSHOT
    rows: list[dict[str, Any]] = []
    previous_offset = -1
    for index in range(int(descriptor.row_count)):
        offset = int(descriptor.row_offsets[index])
        total = int(descriptor.row_total_bytes[index])
        generation = int(descriptor.row_generations[index])
        assert offset >= previous_offset
        previous_offset = offset
        raw = reader.row_bytes(offset, total)
        info = bridge.parse_compact_row(raw)
        meta = info["meta"]
        assert int(meta.generation) == generation
        assert int(meta.flags) & bridge.RL6_ROW_FLAG_COMMITTED
        assert int(meta.payload_bytes) == info["layout"].payload_bytes
        assert total == info["layout"].total_row_bytes
        crc = zlib.crc32(bytes(info["payload"])[:int(meta.payload_bytes)]
                         ) & 0xFFFFFFFF
        assert int(meta.payload_crc32) == crc
        rows.append(info)
    max_v = max(int(descriptor.policy_version), int(descriptor.max_policy_version))
    for row in rows:
        rv = int(row["meta"].policy_version)
        assert int(descriptor.policy_version) <= rv <= max_v
    for left, right in zip(rows, rows[1:], strict=False):
        assert int(right["meta"].step_index) == int(left["meta"].step_index) + 1
        assert int(right["meta"].policy_version) >= int(left["meta"].policy_version)
    return rows


def _step_ack(client: Dhr1Client, frame: bytes, *, episode_id: int,
              step_index: int, snapshot_base: int = 1000,
              control_token: int = 0, terminal: bool = False,
              outcome_class: int = 48, ascension: int = 0,
              combat: bool = True, reward: float = 0.0,
              hp_target: float = 50.0, next_flags: int = 0,
              status: T.DirectReceiptStatus = T.DirectReceiptStatus.Delivered,
              ) -> T.Dhr1Receipt:
    decision = client.decide(frame, snapshot_id=snapshot_base + step_index,
                             control_token=control_token)
    assert decision.status is T.DirectReceiptStatus.Delivered
    assert 0 <= decision.action_index < 64
    return client.ack(
        decision.receipt_id, episode_id=episode_id, step_index=step_index,
        terminal=terminal, outcome_class=outcome_class, ascension=ascension,
        combat=combat, reward=reward, hp_target=hp_target,
        next_flags=next_flags, next_snapshot_id=snapshot_base + step_index + 1,
        control_token=control_token, status=status)


# ---------------------------------------------------------------------------
# T1: DHR1 framing differential + malformed frames


def test_t1_dhr1_fragmented_coalesced_and_commit_ack(tmp_path: Path,
                                                     vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        # Byte-by-byte fragmented Decide + CommitAck.
        client = env.client()
        try:
            request = T.encode_request(frame, snapshot_id=41,
                                       control_token=7, flags=0)
            for byte in request:
                client.send_raw(bytes([byte]))
            receipt = client.read_response()
            assert receipt.status is T.DirectReceiptStatus.Delivered
            assert receipt.receipt_id >= 1
            assert receipt.action_index == 0
            ack = T.CommitAckPayload(
                receipt_id=receipt.receipt_id,
                commit_status=T.DirectReceiptStatus.Delivered,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=0.5, hp_target=12.0, episode_id=0x11, step_index=0)
            ack_bytes = T.encode_commit_ack_request(
                ack, next_snapshot_id=42, control_token=7)
            for index in range(0, len(ack_bytes), 5):
                client.send_raw(ack_bytes[index:index + 5])
                time.sleep(0.001)
            ack_reply = client.read_response()
            assert ack_reply.status is T.DirectReceiptStatus.Delivered
            assert ack_reply.receipt_id == receipt.receipt_id
            assert ack_reply.action_index == 0
        finally:
            client.close()

        # Two Decide frames coalesced in one send(), then two coalesced acks.
        client = env.client()
        try:
            payload = (
                T.encode_request(frame, snapshot_id=100, control_token=9)
                + T.encode_request(frame, snapshot_id=101, control_token=9))
            client.send_raw(payload)
            first = client.read_response()
            second = client.read_response()
            assert first.status is T.DirectReceiptStatus.Delivered
            assert second.status is T.DirectReceiptStatus.Delivered
            assert first.receipt_id != second.receipt_id
            acks = (
                T.encode_commit_ack_request(
                    T.CommitAckPayload(
                        receipt_id=first.receipt_id,
                        commit_status=T.DirectReceiptStatus.Delivered,
                        terminal=True, outcome_class=48, ascension=0,
                        combat=True, reward=0.1, hp_target=5.0,
                        episode_id=0x22, step_index=0),
                    next_snapshot_id=102, control_token=9)
                + T.encode_commit_ack_request(
                    T.CommitAckPayload(
                        receipt_id=second.receipt_id,
                        commit_status=T.DirectReceiptStatus.Delivered,
                        terminal=True, outcome_class=48, ascension=0,
                        combat=True, reward=0.2, hp_target=6.0,
                        episode_id=0x23, step_index=0),
                    next_snapshot_id=103, control_token=9))
            client.send_raw(acks)
            assert client.read_response().status is T.DirectReceiptStatus.Delivered
            assert client.read_response().status is T.DirectReceiptStatus.Delivered
        finally:
            client.close()
        stats = env.stats()
        assert stats["decides_received"] == 3
        assert stats["decides_delivered"] == 3
        assert stats["commit_acks_received"] == 3
        assert stats["commit_acks_delivered"] == 3
        assert stats["chunks_published"] == 3
        assert stats["chunk_rows_published"] == 3


def test_t1_malformed_dhr1_and_commit_ack_payloads_zero_rows(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        bad_headers = [
            struct.pack("<4sHHIQQI", b"BAD!", 1, 0, 4, 1, 1, 0),
            struct.pack("<4sHHIQQI", b"DHR1", 2, 0, 4, 1, 1, 0),
            struct.pack("<4sHHIQQI", b"DHR1", 1, 0, 4, 1, 1, 1),
            struct.pack("<4sHHIQQI", b"DHR1", 1, 0, 0, 1, 1, 0),
            struct.pack("<4sHHIQQI", b"DHR1", 1, 0, (1 << 20) + 1, 1, 1, 0),
            struct.pack("<4sHHIQQI", b"DHR1", 1, 2, 4, 1, 1, 0),
            struct.pack("<4sHHIQQI", b"DHR1", 1, 1, 10, 1, 1, 0),
        ]
        for header in bad_headers:
            client = env.client()
            try:
                client.send_raw(header)
                reply = client.read_response()
                assert reply.status is T.DirectReceiptStatus.EnvCrash
                assert reply.action_index == 0
                assert reply.receipt_id == 0
                assert reply.detail == ""
            finally:
                client.close()
        assert env.stats()["protocol_errors"] >= len(bad_headers)
        assert env.stats()["decides_refused"] >= len(bad_headers)

        # Malformed CommitAck payloads: exact 24-byte EnvCrash reply, stream stays
        # framed so a valid Decide can still follow on the same connection.
        client = env.client()
        try:
            valid_ack = struct.pack(
                "<QBBHBBHffQQII", 0, 1, 0, 0, 0, 0, 0, 0.0, 1.0, 1, 0, 0, 0)
            mutations = [
                (8, bytes([0])), (8, bytes([5])),        # status invalid
                (9, bytes([2])), (13, bytes([2])),       # terminal/combat invalid
                (10, struct.pack("<H", 53)),             # outcome_class >= 53
                (12, bytes([11])),                       # ascension > 10
                (14, struct.pack("<H", 1)),              # reserved_u16 != 0
                (40, struct.pack("<I", 16)),             # next_flags unknown bit
                (44, struct.pack("<I", 1)),              # reserved_u32 != 0
            ]
            for offset, replacement in mutations:
                payload = bytearray(valid_ack)
                payload[offset:offset + len(replacement)] = replacement
                client.send_raw(T.encode_request(
                    bytes(payload), snapshot_id=1, control_token=1,
                    flags=T.DHR1_MSG_COMMIT_ACK))
                reply = client.read_response()
                assert reply.status is T.DirectReceiptStatus.EnvCrash
                assert reply.receipt_id == 0
            # NaN / Inf reward and hp_target.
            for reward_float, hp_float in (
                    (float("nan"), 1.0), (1.0, float("inf")),
                    (float("-inf"), 1.0)):
                payload = T.COMMIT_ACK_STRUCT.pack(
                    0, 1, 0, 0, 0, 0, 0, reward_float, hp_float, 1, 0, 0, 0)
                client.send_raw(T.encode_request(
                    payload, snapshot_id=1, control_token=1,
                    flags=T.DHR1_MSG_COMMIT_ACK))
                reply = client.read_response()
                assert reply.status is T.DirectReceiptStatus.EnvCrash
            # The connection still works for a genuine Decide.
            decision = client.decide(frame, snapshot_id=55,
                                     control_token=3)
            assert decision.status is T.DirectReceiptStatus.Delivered
        finally:
            client.close()

        # Malformed P1v3 frame (CRC/digest corrupted) and unknown-text row.
        corrupted = bytearray(frame)
        corrupted[-1] ^= 0xFF
        client = env.client()
        try:
            reply = client.decide(bytes(corrupted), snapshot_id=1,
                                  control_token=1)
            assert reply.status is T.DirectReceiptStatus.EnvCrash
            assert reply.detail == ""
        finally:
            client.close()
        unknown_frame = encode_observation(
            combat_observation(), vocabulary=vocabulary).wire
        client = env.client()
        try:
            reply = client.decide(unknown_frame, snapshot_id=1,
                                  control_token=1)
            assert reply.status is T.DirectReceiptStatus.NotStarted
            assert reply.detail == ""
        finally:
            client.close()
        stats = env.stats()
        assert stats["unknown_text_fallbacks"] >= 1
        assert stats["decides_refused"] >= 9
        assert stats["chunks_published"] == 0
        with env.reader() as reader:
            assert int(reader.header.write_chunk_seq) == 0


# ---------------------------------------------------------------------------
# T2: compact decode + gather parity


def test_t2_compact_decode_and_gather_parity(tmp_path: Path,
                                             vocabulary: Vocabulary) -> None:
    frames = [
        _clean_frame(vocabulary, cards=4, actions=5),    # E<=31, A<=8
        _clean_frame(vocabulary, cards=4, actions=12),   # E<=31, 9..16
        _clean_frame(vocabulary, cards=25, actions=12),  # 32..48, 9..16
        _clean_frame(vocabulary, cards=40, actions=20),  # >48, >16
        _clean_frame(vocabulary, cards=4, actions=40),   # dynamic overflow A
    ]
    assembled = []
    compact_rows = []
    for frame in frames:
        status, result = bridge.decode_one_compact_result(
            frame, vocabulary=vocabulary)
        assert status == 0, (status, result.p1v3_error)
        raw = bridge.decode_one_compact(frame, vocabulary=vocabulary)
        info = bridge.parse_compact_row(raw)
        assert int(info["meta"].entity_count) == result.entities
        assert int(info["meta"].action_count) == result.actions
        assert len(raw) == info["layout"].total_row_bytes
        assert int(info["meta"].payload_bytes) == info["layout"].payload_bytes
        crc = zlib.crc32(bytes(info["payload"])[
            :int(info["meta"].payload_bytes)]) & 0xFFFFFFFF
        assert int(info["meta"].payload_crc32) == crc
        assert int(info["meta"].catalog_len) == result.actions
        assert np.all(info["outcome_probs"] == 0.0)
        compact_rows.append(raw)
        assembled.append(frame)

    spec = BucketSpec(scene=(31, 48, 96, 128), action=(8, 16, 32, 64))
    reference = wire_rows_to_gpu_batch(assembled, bucket_spec=spec,
                                       vocabulary=vocabulary)
    scene_len = int(reference.entity_kind.shape[1])
    action_len = int(reference.action_kind.shape[1])
    valid_rows = len(compact_rows)
    padded_rows = valid_rows + 3
    dense = bridge.gather_dense(
        compact_rows, valid_rows=valid_rows, padded_rows=padded_rows,
        scene_len=scene_len, action_len=action_len)
    names = [
        "entity_kind", "entity_def", "entity_zone", "entity_flags",
        "entity_nums", "entity_num_mask", "scene_valid", "entity_pos",
        "pos_mask", "global_nums", "global_mask", "action_kind",
        "action_src_idx", "action_dst_idx", "action_nums", "action_num_mask",
        "action_valid", "floor", "bosses_cleared", "ascension",
    ]
    for name in names:
        expected = getattr(reference, name).numpy()
        actual = dense[name][:valid_rows]
        if actual.dtype == np.bool_:
            actual = actual.astype(bool)
        if expected.dtype != actual.dtype:
            actual = actual.astype(expected.dtype)
        assert expected.shape == actual.shape, name
        assert np.array_equal(expected, actual), name
    # Action src/dst -1 sentinels, 0/1/2 masks and padding all exercised.
    assert (dense["action_src_idx"][:valid_rows] == -1).any()
    assert (dense["action_dst_idx"][:valid_rows] >= 0).any()
    assert {0, 1, 2}.issubset(np.unique(dense["entity_num_mask"]).tolist())
    assert set(np.unique(dense["action_num_mask"]).tolist()) <= {0, 1, 2}
    assert {0, 1}.issubset(np.unique(dense["action_num_mask"]).tolist())
    for index, row in enumerate(compact_rows):
        info = bridge.parse_compact_row(row)
        entities = int(info["meta"].entity_count)
        actions = int(info["meta"].action_count)
        assert not dense["scene_valid"][index, entities:].any()
        assert not dense["action_valid"][index, actions:].any()
        assert np.all(dense["action_src_idx"][index, actions:] == -1)
        assert np.all(dense["action_dst_idx"][index, actions:] == -1)
    # Dummy tail rows: valid zeros, src/dst -1, ascension 0.
    for index in range(valid_rows, padded_rows):
        assert dense["scene_valid"][index, 0]
        assert not dense["scene_valid"][index, 1:].any()
        assert dense["action_valid"][index, 0]
        assert not dense["action_valid"][index, 1:].any()
        assert np.all(dense["action_src_idx"][index] == -1)
        assert np.all(dense["action_dst_idx"][index] == -1)
        assert int(dense["ascension"][index]) == 0
        assert int(dense["floor"][index]) == 0
        assert int(dense["bosses_cleared"][index]) == 0
        assert not dense["entity_nums"][index].any()
        assert not dense["entity_num_mask"][index].any()
        assert not dense["action_nums"][index].any()
        assert not dense["action_num_mask"][index].any()
        assert not dense["global_nums"][index].any()
        assert not dense["global_mask"][index].any()

    # Unknown text frame is refused fail-closed without any partial row.
    unknown = encode_observation(combat_observation(),
                                 vocabulary=vocabulary).wire
    status, result = bridge.decode_one_compact_result(
        unknown, vocabulary=vocabulary)
    assert status == -3
    assert result.total_row_bytes == 0

    # Direct standalone decode/gather helpers are also callable through C.
    assert bridge.native_abi_version() == bridge.RL6_NATIVE_ABI_VERSION
    for raw in compact_rows:
        assert len(raw) >= bridge.ctypes.sizeof(bridge.Rl6RowMeta)


def test_t2_compact_row_rejection_on_bad_frame(vocabulary: Vocabulary) -> None:
    frame = bytearray(_clean_frame(vocabulary))
    status, result = bridge.decode_one_compact_result(
        bytes(frame), vocabulary=vocabulary, verify_crc=False,
        verify_digests=False)
    assert status == 0 and result.entities > 0
    corrupted = bytearray(frame)
    corrupted[-1] ^= 0xFF
    status, result = bridge.decode_one_compact_result(
        bytes(corrupted), vocabulary=vocabulary)
    assert status == -2 and result.p1v3_error != 0
    # Truncated / garbage frames never crash.
    for bad in (b"", b"P1V3", bytes([0] * 200)):
        status, _ = bridge.decode_one_compact_result(bad, vocabulary=vocabulary)
        assert status < 0


# ---------------------------------------------------------------------------
# T3: scorer / SplitMix64 / softmax expected value parity


def _runtime_shell(*, temperature: float = 0.7,
                   selection: str = "sample",
                   seed: int = 20261206) -> Rl6InferenceRuntime:
    runtime = object.__new__(Rl6InferenceRuntime)
    runtime.config = Rl6ModelConfig.mfast_192()
    runtime.temperature = temperature
    runtime.sampling_seed = seed
    runtime.action_selection = selection
    runtime.device = torch.device("cpu")
    runtime.max_batch_rows = 256
    runtime._raw_host = None
    runtime._raw_pack_calls = 0
    runtime._raw_device = None
    runtime._reward_table_np = np.asarray(
        outcome_reward_table(dtype=torch.float64), dtype=np.float64)
    return runtime


def test_t3_splitmix64_greedy_and_softmax_parity(
        reward_table32: np.ndarray) -> None:
    rng = np.random.default_rng(17)
    rows = 64
    action_len = 16
    scores = (rng.standard_normal((rows, action_len)) * 0.8).astype(np.float32)
    outcome = (rng.standard_normal((rows, OUTCOME_CLASSES)) * 1.2).astype(np.float32)
    unreachable = rng.random((rows, OUTCOME_CLASSES)) < 0.2
    unreachable[:, 0] = False
    outcome[unreachable] = -np.inf
    hp = rng.standard_normal(rows).astype(np.float32)
    ascension = (np.arange(rows) % 11).astype(np.uint8)
    arms = (rng.random(rows) < 0.5).astype(np.uint8)
    arms[0] = 1
    receipt_ids = (np.arange(rows, dtype=np.uint64) * 37 + 3)
    valid = (rng.random((rows, action_len)) < 0.7)
    valid[:, -1] = True

    all_greedy_arms = np.ones(rows, dtype=np.uint8)
    cases = (
        (0.7, "sample", arms),
        (1.0, "sample", arms),
        (1.5, "sample", arms),
        (0.7, "sample", all_greedy_arms),
        (0.7, "greedy", all_greedy_arms),
    )
    for temperature, selection, active_arms in cases:
        runtime = _runtime_shell(temperature=temperature, selection=selection)
        batch = SimpleNamespace(
            action_valid=torch.from_numpy(valid),
            ascension=torch.from_numpy(ascension.astype(np.int64)))
        greedy_rows = [bool(x) for x in active_arms]
        packed = runtime._score_batch_cpu(
            scores, outcome, hp, batch, 5, receipt_ids.astype(np.int64).tolist(),
            greedy_rows).numpy()
        native = bridge.score_batch_ref(
            scores, outcome, hp, valid.astype(np.uint8),
            ascension=ascension, arm=active_arms, receipt_ids=receipt_ids,
            policy_version=5, sampling_seed=runtime.sampling_seed,
            temperature=temperature, reward_table_11x53=reward_table32)
        base = 2 * OUTCOME_CLASSES
        assert np.array_equal(
            native["action_index"],
            packed[:, base + _PACKED_ACTION_OFFSET].astype(np.int64))
        assert np.max(np.abs(
            native["old_logp"] - packed[:, base + _PACKED_LOGP_OFFSET])) < 1e-6
        assert np.max(np.abs(
            native["value"] - packed[:, base + _PACKED_VALUE_OFFSET])) < 1e-6
        assert np.max(np.abs(
            native["outcome_probs"] - packed[:, OUTCOME_CLASSES:2 * OUTCOME_CLASSES])
        ) < 1e-6
        assert np.all(native["error_code"] == 0)

    # Deterministic SplitMix64 parity across receipt ids and policy versions:
    # an explicit scalar reference draw must produce the same sampled action.
    uniform_rows = 6
    uniform_scores = np.zeros((uniform_rows, action_len), dtype=np.float32)
    uniform_valid = np.ones((uniform_rows, action_len), dtype=np.uint8)
    one_outcome = np.zeros((uniform_rows, OUTCOME_CLASSES), dtype=np.float32)
    one_hp = np.ones(uniform_rows, dtype=np.float32)
    receipts = [0, 1, 17, 12345, 2 ** 32, 2 ** 63]
    seed = 20261206
    version = 9

    def scalar_uniform(receipt_id: int) -> float:
        golden = 0x9E3779B97F4A7C15
        receipt = 0xD1B54A32D192ED03
        mix1 = 0xBF58476D1CE4E5B9
        mix2 = 0x94D049BB133111EB
        mask = (1 << 64) - 1
        state = (seed + version * golden + receipt_id * receipt) & mask
        z = (state + golden) & mask
        z = ((z ^ (z >> 30)) * mix1) & mask
        z = ((z ^ (z >> 27)) * mix2) & mask
        z ^= z >> 31
        return (z >> 11) * (1.0 / float(1 << 53))

    native = bridge.score_batch_ref(
        uniform_scores, one_outcome, one_hp, uniform_valid,
        arm=np.zeros(uniform_rows, dtype=np.uint8),
        receipt_ids=np.asarray(receipts, dtype=np.uint64),
        policy_version=version, sampling_seed=seed, temperature=1.0,
        reward_table_11x53=reward_table32)
    for index, receipt_id in enumerate(receipts):
        draw = np.float32(scalar_uniform(receipt_id))
        cumulative = np.cumsum(
            np.exp(np.full(action_len, -np.log(action_len), dtype=np.float32)))
        expected = int(np.minimum((cumulative < draw).sum(), action_len - 1))
        assert int(native["action_index"][index]) == expected

    # Greedy connection Bresenham parity with Python ``greedy_connection``.
    for fraction in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
        for connection_id in range(1, 80):
            assert bridge.greedy_connection(connection_id, fraction) == (
                py_greedy_connection(connection_id, fraction))


def test_t3_score_nonfinite_and_uniform_fallback(
        reward_table32: np.ndarray) -> None:
    rows = 5
    action_len = 8
    scores = np.zeros((rows, action_len), dtype=np.float32)
    outcome = np.zeros((rows, OUTCOME_CLASSES), dtype=np.float32)
    outcome[0, :] = np.nan
    outcome[1, :] = -np.inf
    hp = np.ones(rows, dtype=np.float32)
    valid = np.ones((rows, action_len), dtype=np.uint8)
    receipt_ids = np.arange(1, rows + 1, dtype=np.uint64)
    rtab = outcome_reward_table(dtype=torch.float64).numpy()
    native = bridge.score_batch_ref(
        scores, outcome, hp, valid, receipt_ids=receipt_ids,
        sampling_seed=7, temperature=1.0,
        reward_table_11x53=reward_table32)
    assert np.all(native["error_code"] == 0)
    expected_uniform = np.full(OUTCOME_CLASSES, 1.0 / OUTCOME_CLASSES)
    assert np.allclose(native["outcome_probs"][0], expected_uniform, atol=1e-6)
    assert np.allclose(native["outcome_probs"][1], expected_uniform, atol=1e-6)
    expected_value = float(np.dot(
        native["outcome_probs"][0].astype(np.float64), rtab[0]))
    assert abs(float(native["value"][0]) - expected_value) < 1e-5

    bad_scores = scores.copy()
    bad_scores[2, 0] = np.nan
    bad_hp = hp.copy()
    bad_hp[3] = np.inf
    result = bridge.score_batch_ref(
        bad_scores, outcome, bad_hp, valid, receipt_ids=receipt_ids,
        policy_version=0, sampling_seed=7, temperature=1.0,
        reward_table_11x53=reward_table32)
    assert int(result["error_code"][2]) == 1
    assert int(result["error_code"][3]) == 1
    assert int(result["error_code"][4]) == 0


# ---------------------------------------------------------------------------
# T4: CommitAck / chunk / version / gap / greedy / disconnect adversarial cases


def _episode_rows(env: GatewayEnv, client: Dhr1Client, frame: bytes, *,
                  episode_id: int, count: int, terminal: bool = True,
                  control_token: int = 0, snapshot_base: int = 1000,
                  outcome_class: int = 48,
                  start_step: int = 0) -> T.Dhr1Receipt | None:
    last = None
    for offset in range(count):
        step = start_step + offset
        is_terminal = terminal and offset == count - 1
        last = _step_ack(
            client, frame, episode_id=episode_id, step_index=step,
            snapshot_base=snapshot_base, control_token=control_token,
            terminal=is_terminal, outcome_class=outcome_class,
            reward=0.5 if is_terminal else 0.0,
            hp_target=20.0 + step)
        assert last.status is T.DirectReceiptStatus.Delivered
    return last


def test_t4_chunk_boundary_32_and_terminal(tmp_path: Path,
                                           vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            for step in range(33):
                reply = _step_ack(
                    client, frame, episode_id=1, step_index=step,
                    snapshot_base=1000, control_token=1, terminal=False)
                assert reply.status is T.DirectReceiptStatus.Delivered
            with env.reader() as reader:
                chunks = reader.chunks()
                assert len(chunks) == 1
                descriptor = chunks[0]
                assert descriptor.row_count == 32
                assert descriptor.first_step == 0
                assert descriptor.flags == (
                    bridge.RL6_CHUNK_FLAG_HAS_BOUNDARY
                    | bridge.RL6_CHUNK_FLAG_HAS_SNAPSHOT)
                assert bridge.episode_id_of(descriptor) == (
                    "r20-c00000001-ep0000000000000001")
                assert int(descriptor.successor_snapshot_id) == 1032
                rows = _verify_chunk(reader, descriptor)
                assert [int(r["meta"].step_index) for r in rows] == list(range(32))
                assert int(rows[-1]["meta"].flags) & bridge.RL6_ROW_FLAG_HAS_BOOTSTRAP
                first_boundary = list(descriptor.boundary_probs)
                first_bootstrap = float(descriptor.bootstrap_value)
            # Terminal step 33 closes the remaining rows 32..33.
            reply = _step_ack(
                client, frame, episode_id=1, step_index=33,
                snapshot_base=1000, control_token=1, terminal=True,
                outcome_class=48, reward=0.5, hp_target=25.0)
            assert reply.status is T.DirectReceiptStatus.Delivered
            with env.reader() as reader:
                chunks = reader.chunks()
                assert len(chunks) == 2
                second = chunks[1]
                assert second.row_count == 2
                assert second.first_step == 32
                assert second.flags == bridge.RL6_CHUNK_FLAG_TERMINAL
                rows = _verify_chunk(reader, second)
                assert [int(r["meta"].step_index) for r in rows] == [32, 33]
                assert int(rows[1]["meta"].flags) & bridge.RL6_ROW_FLAG_TERMINAL
                assert not (int(rows[0]["meta"].flags) & bridge.RL6_ROW_FLAG_TERMINAL)
                assert np.allclose(first_boundary, rows[0]["outcome_probs"])
                assert float(rows[0]["meta"].value) == pytest.approx(
                    first_bootstrap, abs=1e-6)
        finally:
            client.close()


def test_t4_terminal_immediate_no_boundary(tmp_path: Path,
                                           vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            _episode_rows(env, client, frame, episode_id=7, count=4,
                          terminal=True, control_token=2)
        finally:
            client.close()
        with env.reader() as reader:
            chunks = reader.chunks()
            assert len(chunks) == 1
            descriptor = chunks[0]
            assert descriptor.row_count == 4
            assert descriptor.flags == bridge.RL6_CHUNK_FLAG_TERMINAL
            rows = _verify_chunk(reader, descriptor)
            assert [int(r["meta"].step_index) for r in rows] == [0, 1, 2, 3]
            assert all(
                int(r["meta"].flags) & bridge.RL6_ROW_FLAG_TERMINAL == 0
                for r in rows[:-1])
            assert int(rows[-1]["meta"].flags) & bridge.RL6_ROW_FLAG_TERMINAL
        assert env.stats()["chunks_published"] == 1
        assert env.stats()["chunk_rows_published"] == 4


def test_t4_version_switch_contiguous_anchors_and_continues(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    """Mixed-version chunks stay contiguous across policy version updates (no artificial cut)."""
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            for step in (0, 1):
                _step_ack(client, frame, episode_id=5, step_index=step,
                          snapshot_base=2000, control_token=5)
            env.gateway.set_policy_version(1)
            assert _wait_until(
                lambda: env.gateway.stats_dict()["policy_version"] == 1)
            _step_ack(client, frame, episode_id=5, step_index=2,
                      snapshot_base=2000, control_token=5)
            with env.reader() as reader:
                # Contiguous step across version change must NOT flush early!
                assert len(reader.chunks()) == 0
            _step_ack(client, frame, episode_id=5, step_index=3,
                      snapshot_base=2000, control_token=5, terminal=True,
                      outcome_class=48, reward=1.0, hp_target=15.0)
            with env.reader() as reader:
                chunks = reader.chunks()
                assert len(chunks) == 1
                chunk = chunks[0]
                assert chunk.policy_version == 0
                assert chunk.max_policy_version == 1
                assert chunk.row_count == 4
                assert chunk.flags == bridge.RL6_CHUNK_FLAG_TERMINAL
                assert bridge.episode_id_of(chunk) == (
                    "r20-c00000001-ep0000000000000005")
                rows = _verify_chunk(reader, chunk)
                assert [int(r["meta"].step_index) for r in rows] == [0, 1, 2, 3]
                assert [int(r["meta"].policy_version) for r in rows] == [0, 0, 1, 1]
        finally:
            client.close()


def test_t4_version_switch_noncontiguous_flushes_old(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            for step in (0, 1, 2):
                _step_ack(client, frame, episode_id=6, step_index=step,
                          snapshot_base=3000, control_token=6)
            env.gateway.set_policy_version(2)
            assert _wait_until(
                lambda: env.gateway.stats_dict()["policy_version"] == 2)
            _step_ack(client, frame, episode_id=6, step_index=5,
                      snapshot_base=3000, control_token=6)
            _step_ack(client, frame, episode_id=6, step_index=6,
                      snapshot_base=3000, control_token=6, terminal=True,
                      outcome_class=48, reward=0.5, hp_target=10.0)
            with env.reader() as reader:
                chunks = reader.chunks()
                assert len(chunks) == 2
                first = _verify_chunk(reader, chunks[0])
                assert [int(r["meta"].step_index) for r in first] == [0, 1]
                assert chunks[0].flags & bridge.RL6_CHUNK_FLAG_HAS_BOUNDARY
                second = chunks[1]
                assert second.flags == bridge.RL6_CHUNK_FLAG_TERMINAL
                assert bridge.episode_id_of(second) == (
                    "r20-c00000001-ep0000000000000006-s1")
                assert [int(r["meta"].step_index)
                        for r in _verify_chunk(reader, second)] == [5, 6]
            stats = env.stats()
            assert stats["unanchored_tail_rows_dropped"] >= 1
            assert stats["episode_gaps"] >= 1
        finally:
            client.close()


def test_t4_gap_flushes_anchored_prefix_and_drops_tail(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            _step_ack(client, frame, episode_id=8, step_index=0,
                      snapshot_base=4000, control_token=8)
            _step_ack(client, frame, episode_id=8, step_index=1,
                      snapshot_base=4000, control_token=8)
            _step_ack(client, frame, episode_id=8, step_index=3,
                      snapshot_base=4000, control_token=8)
            with env.reader() as reader:
                chunks = reader.chunks()
                assert len(chunks) == 1
                descriptor = chunks[0]
                assert descriptor.row_count == 1
                assert descriptor.first_step == 0
                assert descriptor.flags == (
                    bridge.RL6_CHUNK_FLAG_HAS_BOUNDARY
                    | bridge.RL6_CHUNK_FLAG_HAS_SNAPSHOT)
                assert int(descriptor.successor_snapshot_id) == 4001
                rows = _verify_chunk(reader, descriptor)
                assert int(rows[0]["meta"].step_index) == 0
            stats = env.stats()
            assert stats["episode_gaps"] == 1
            assert stats["unanchored_tail_rows_dropped"] == 1
        finally:
            client.close()
        assert _wait_until(
            lambda: env.gateway.stats_dict()["unanchored_tail_rows_dropped"] >= 2)


def test_t4_late_duplicate_step_dropped(tmp_path: Path,
                                        vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            _step_ack(client, frame, episode_id=9, step_index=0,
                      snapshot_base=5000, control_token=9)
            _step_ack(client, frame, episode_id=9, step_index=1,
                      snapshot_base=5000, control_token=9)
            _step_ack(client, frame, episode_id=9, step_index=0,
                      snapshot_base=5000, control_token=9)
            _step_ack(client, frame, episode_id=9, step_index=2,
                      snapshot_base=5000, control_token=9, terminal=True,
                      outcome_class=48, reward=0.5, hp_target=10.0)
            with env.reader() as reader:
                chunks = reader.chunks()
                assert len(chunks) == 1
                rows = _verify_chunk(reader, chunks[0])
                assert [int(r["meta"].step_index) for r in rows] == [0, 1, 2]
            assert env.stats()["episode_gaps"] >= 1
        finally:
            client.close()


def test_t4_commit_status_failures_and_unknown_receipts(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            decision = client.decide(frame, snapshot_id=1, control_token=1)
            reply = client.ack(
                decision.receipt_id, episode_id=10, step_index=0,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=1.0, hp_target=3.0,
                status=T.DirectReceiptStatus.Unknown, control_token=1)
            assert reply.status is T.DirectReceiptStatus.Delivered
            # Replayed receipt is unknown once discarded.
            reply = client.ack(
                decision.receipt_id, episode_id=10, step_index=0,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=1.0, hp_target=3.0, control_token=1)
            assert reply.status is T.DirectReceiptStatus.NotStarted
            # Completely unknown receipt is rejected fail-closed.
            reply = client.ack(
                987654, episode_id=10, step_index=0, terminal=True,
                outcome_class=48, ascension=0, control_token=1)
            assert reply.status is T.DirectReceiptStatus.NotStarted
            # Malformed ack payload on the same live connection.
            client.send_raw(T.encode_request(
                struct.pack("<QBBHBBHffQQII", 1, 0, 0, 0, 0, 0, 0,
                            0.0, 1.0, 1, 0, 0, 0),
                snapshot_id=1, control_token=1,
                flags=T.DHR1_MSG_COMMIT_ACK))
            malformed_reply = client.read_response()
            assert malformed_reply.status is T.DirectReceiptStatus.EnvCrash
            assert malformed_reply.detail == ""
        finally:
            client.close()
        stats = env.stats()
        assert stats["commit_acks_rejected"] >= 4
        assert stats["chunks_published"] == 0
        assert stats["trained_commits_acked"] == 0
        assert stats["protocol_errors"] >= 1


def test_t4_cross_connection_and_control_token_ownership(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary) as env:
        owner = env.client()
        impostor = env.client()
        try:
            decision = owner.decide(frame, snapshot_id=11, control_token=42)
            assert decision.status is T.DirectReceiptStatus.Delivered
            # Cross-connection ack is refused without consuming the pending row.
            reply = impostor.ack(
                decision.receipt_id, episode_id=11, step_index=0,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=0.25, hp_target=4.0, control_token=42)
            assert reply.status is T.DirectReceiptStatus.NotStarted
            assert env.stats()["commit_acks_rejected"] == 1
            legit = owner.ack(
                decision.receipt_id, episode_id=11, step_index=0,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=0.25, hp_target=4.0, control_token=42)
            assert legit.status is T.DirectReceiptStatus.Delivered
            assert env.stats()["trained_commits_acked"] == 1

            # Control token mismatch: rejected and pending receipt consumed.
            second = owner.decide(frame, snapshot_id=12, control_token=42)
            mismatch = owner.ack(
                second.receipt_id, episode_id=12, step_index=0,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=0.25, hp_target=4.0, control_token=99)
            assert mismatch.status is T.DirectReceiptStatus.NotStarted
            replay = owner.ack(
                second.receipt_id, episode_id=12, step_index=0,
                terminal=True, outcome_class=48, ascension=0, combat=True,
                reward=0.25, hp_target=4.0, control_token=42)
            assert replay.status is T.DirectReceiptStatus.NotStarted
        finally:
            owner.close()
            impostor.close()
        assert env.stats()["commit_acks_rejected"] >= 3
        assert env.stats()["chunks_published"] == 1


def test_t4_greedy_observation_arm_never_emits_chunks(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary, all_greedy=1,
                     greedy_worker_fraction=0.05) as env:
        client = env.client()
        try:
            _step_ack(client, frame, episode_id=1, step_index=0,
                      snapshot_base=6000, control_token=1, terminal=False,
                      outcome_class=49, reward=0.0, hp_target=5.0)
            _step_ack(client, frame, episode_id=1, step_index=1,
                      snapshot_base=6000, control_token=1, terminal=True,
                      outcome_class=49, reward=1.0, hp_target=6.0)
        finally:
            client.close()
        assert _wait_until(
            lambda: env.gateway.stats_dict()["episode_log_rows"] >= 1)
        stats = env.stats()
        assert stats["greedy_commits_acked"] == 2
        assert stats["trained_commits_acked"] == 0
        assert stats["chunks_published"] == 0
        assert stats["chunk_rows_published"] == 0
        lines = env.log_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["arm"] == "greedy"
        assert record["won"] is True
        assert record["episode_id"] == (
            "r20-c00000001-ep0000000000000001")
        assert record["steps"] == 2
        with env.reader() as reader:
            assert int(reader.header.write_chunk_seq) == 0


def test_t4_problem_save_start_terminal_log_and_value_recompute(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary, ascension=0)
    with gateway_env(tmp_path, vocabulary) as env:
        client = env.client()
        try:
            decision = client.decide(frame, snapshot_id=7001,
                                     control_token=3)
            assert decision.status is T.DirectReceiptStatus.Delivered
            reply = client.ack(
                decision.receipt_id, episode_id=0xABC, step_index=4,
                terminal=True, outcome_class=49, ascension=10, combat=True,
                reward=0.75, hp_target=11.5, next_flags=6,
                next_snapshot_id=7002, control_token=3)
            assert reply.status is T.DirectReceiptStatus.Delivered
        finally:
            client.close()
        assert _wait_until(
            lambda: env.gateway.stats_dict()["episode_log_rows"] >= 1)
        with env.reader() as reader:
            chunks = reader.chunks()
            assert len(chunks) == 1
            descriptor = chunks[0]
            rows = _verify_chunk(reader, descriptor)
            meta = rows[0]["meta"]
            assert int(meta.step_index) == 4
            assert int(meta.outcome_class) == 49
            assert int(meta.ascension) == 10
            assert float(meta.reward) == pytest.approx(0.75, abs=1e-6)
            assert float(meta.hp_target) == pytest.approx(11.5, abs=1e-6)
            assert int(meta.next_snapshot_id) == 7002
            assert int(meta.next_flags) == 6
            assert float(meta.weight) == 1.0
            assert int(meta.commit_status) == 1
            flags = int(meta.flags)
            for bit in (bridge.RL6_ROW_FLAG_COMMITTED,
                        bridge.RL6_ROW_FLAG_TERMINAL,
                        bridge.RL6_ROW_FLAG_COMBAT,
                        bridge.RL6_ROW_FLAG_PROBLEM,
                        bridge.RL6_ROW_FLAG_SAVE_START,
                        bridge.RL6_ROW_FLAG_HAS_OUTCOME):
                assert flags & bit
            expected_value = float(np.dot(
                rows[0]["outcome_probs"].astype(np.float64),
                outcome_reward_table(dtype=torch.float64).numpy()[10]))
            assert abs(float(meta.value) - expected_value) < 1e-5
            assert float(meta.value) != pytest.approx(0.7, abs=1e-4)
        record = json.loads(
            env.log_path.read_text(encoding="utf-8").splitlines()[0])
        assert set(record) == {
            "t", "policy_version", "episode_id", "arm", "ascension",
            "outcome_class", "won", "reward", "hp", "steps", "save_start",
            "problem", "termination_reason"}
        assert record["termination_reason"] == "terminal"
        assert record["episode_id"] == (
            "r20-c00000001-ep0000000000000abc")
        assert record["won"] is True
        assert record["problem"] is True and record["save_start"] is True
        assert record["steps"] == 5
        assert record["ascension"] == 10
        assert record["reward"] == pytest.approx(0.75)
        assert record["hp"] == pytest.approx(11.5)
        assert record["arm"] == "control"


def test_t4_disconnect_and_drain_drop_unanchored_tail(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path / "disconnect", vocabulary) as env:
        client = env.client()
        _step_ack(client, frame, episode_id=21, step_index=0,
                  snapshot_base=8000, control_token=1)
        _step_ack(client, frame, episode_id=21, step_index=1,
                  snapshot_base=8000, control_token=1)
        client.close()
        assert _wait_until(
            lambda: env.gateway.stats_dict()["unanchored_tail_rows_dropped"] >= 1)
        with env.reader() as reader:
            chunks = reader.chunks()
            assert len(chunks) == 1
            rows = _verify_chunk(reader, chunks[0])
            assert [int(r["meta"].step_index) for r in rows] == [0]
            assert chunks[0].flags == (
                bridge.RL6_CHUNK_FLAG_HAS_BOUNDARY
                | bridge.RL6_CHUNK_FLAG_HAS_SNAPSHOT)
        assert env.stats()["connections_active"] == 0

    with gateway_env(tmp_path / "drain", vocabulary) as env:
        client = env.client()
        _step_ack(client, frame, episode_id=22, step_index=0,
                  snapshot_base=9000, control_token=1)
        _step_ack(client, frame, episode_id=22, step_index=1,
                  snapshot_base=9000, control_token=1)
        env.gpu.stop()
        assert env.gateway.drain_and_stop(500) == 0
        with env.reader() as reader:
            chunks = reader.chunks()
            assert len(chunks) == 1
            rows = _verify_chunk(reader, chunks[0])
            assert [int(r["meta"].step_index) for r in rows] == [0]
            assert int(reader.header.state) == bridge.RL6_REGION_DRAINING
        stats = env.gateway.stats_dict()
        assert stats["unanchored_tail_rows_dropped"] >= 1
        client.close()


def test_t4_pending_ttl_and_shm_arena_backpressure(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path / "ttl", vocabulary) as env:
        client = env.client()
        try:
            decision = client.decide(frame, snapshot_id=1,
                                     control_token=1)
            assert decision.status is T.DirectReceiptStatus.Delivered
            # Close without ack: pending receipt is removed on disconnect, so a
            # late ack on a new connection is refused.
        finally:
            client.close()
        assert _wait_until(
            lambda: env.gateway.stats_dict()["connections_active"] == 0)
        assert env.stats()["chunks_published"] == 0

    # Tiny arena can hold only one E=16/A=5 compact row -> in-flight Decides
    # stay in gateway heap (no producer head-of-line blocking), the first
    # finalized terminal chunk publishes into SHM, and a second terminal chunk
    # while the consumer has not advanced hits fail-closed consumer backpressure
    # without overwriting chunk 1.
    entities, actions = _decoded_shape(vocabulary, frame)
    row_size = bridge.compact_layout(entities, actions).total_row_bytes
    arena_bytes = ((row_size + 63) // 64) * 64
    with gateway_env(tmp_path / "bp", vocabulary,
                     shm_arena_bytes=arena_bytes,
                     chunk_ring_capacity=4) as env:
        client = env.client()
        try:
            first = client.decide(frame, snapshot_id=1, control_token=1)
            assert first.status is T.DirectReceiptStatus.Delivered
            ack1 = client.ack(
                first.receipt_id, episode_id=101, step_index=0,
                terminal=True, outcome_class=49, reward=1.0,
                control_token=1)
            assert ack1.status is T.DirectReceiptStatus.Delivered
            assert env.stats()["chunks_published"] == 1

            second = client.decide(frame, snapshot_id=2, control_token=1)
            assert second.status is T.DirectReceiptStatus.Delivered
            ack2 = client.ack(
                second.receipt_id, episode_id=102, step_index=0,
                terminal=True, outcome_class=49, reward=1.0,
                control_token=1)
            assert ack2.status is T.DirectReceiptStatus.Delivered
        finally:
            client.close()
        stats = env.stats()
        assert stats["backpressure_events"] >= 1
        assert stats["chunks_published"] == 1
        assert stats["unanchored_tail_rows_dropped"] >= 1
        assert stats["episode_gaps"] >= 1


def test_r21_decoupled_shm_no_head_of_line_deadlock_across_10_laps(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    """Locks the R20 Step-22 SHM deadlock fix.

    With a tiny 64 KiB SHM arena (holds ~20 rows):
      1. A slow connection commits step 0 (non-terminal) and stalls for 10+
         full SHM ring wraps.
      2. An abandoning connection receives a non-Delivered CommitAck mid-episode
         and restarts fresh episodes on the same TCP socket.
      3. Fast connections push 400+ rows across 10+ full SHM laps while a live
         consumer drains chunks and advances arena_safe_tail & consumed_chunk_seq.
      4. Zero backpressure, zero Decide refusals, zero corrupt rows, and when
         the slow connection finally finishes after 10+ laps its buffered rows
         still publish bit-cleanly with valid CRC32 & generation.
    """
    from stpd.rl6_native.learner_source import Rl6ShmChunkSource

    frame = _clean_frame(vocabulary)
    row_size = ((bridge.compact_layout(16, 5).total_row_bytes + 63) // 64) * 64
    arena_bytes = 64 * 1024  # ~20 rows -> 400 rows = ~20 full laps!
    assert arena_bytes >= 8 * row_size

    with gateway_env(
        tmp_path / "r21_laps",
        vocabulary,
        shm_arena_bytes=arena_bytes,
        chunk_ring_capacity=128,
        episode_chunk_steps=4,
        num_io_shards=4,
        num_decode_workers=0,
    ) as env:
        src = Rl6ShmChunkSource(
            str(env.shm_path),
            rank=0,
            world_size=1,
            microbatch_rows=4,
            grad_accum_steps=1,
            step_rows=4,
            action_bucket_8=True,
            short_scenes=True,
            compiled=False,
            max_policy_lag=6,
            encoder_sha_u64=0,
            gather_threads=1,
            allow_consume_ack=True,
            pin_memory=False,
        )
        try:
            # 1. Slow connection pins an unfinished episode BEFORE lap 1.
            slow = env.client()
            slow_d0 = slow.decide(frame, snapshot_id=10, control_token=9001)
            assert slow_d0.status is T.DirectReceiptStatus.Delivered
            slow_a0 = slow.ack(
                slow_d0.receipt_id, episode_id=9001, step_index=0,
                terminal=False, next_flags=1, next_snapshot_id=11,
                control_token=9001)
            assert slow_a0.status is T.DirectReceiptStatus.Delivered

            # 2. Abandoning connection sends step 0, then non-Delivered ACK on
            #    step 1 (abandoning episode 8001), then starts episode 8002.
            abandon = env.client()
            ab_d0 = abandon.decide(frame, snapshot_id=20, control_token=8001)
            assert ab_d0.status is T.DirectReceiptStatus.Delivered
            ab_a0 = abandon.ack(
                ab_d0.receipt_id, episode_id=8001, step_index=0,
                terminal=False, next_flags=1, next_snapshot_id=21,
                control_token=8001)
            assert ab_a0.status is T.DirectReceiptStatus.Delivered
            ab_d1 = abandon.decide(frame, snapshot_id=21, control_token=8001)
            assert ab_d1.status is T.DirectReceiptStatus.Delivered
            ab_a1 = abandon.ack(
                ab_d1.receipt_id, episode_id=8001, step_index=1,
                status=T.DirectReceiptStatus.EnvCrash,
                terminal=False, next_flags=0, control_token=8001)
            assert ab_a1.status is T.DirectReceiptStatus.Delivered
            # Same connection immediately starts and finishes a fresh 4-step episode 8002.
            for ab_step in range(4):
                ab_term = ab_step == 3
                ab_d = abandon.decide(
                    frame, snapshot_id=30 + ab_step, control_token=8001)
                assert ab_d.status is T.DirectReceiptStatus.Delivered
                ab_a = abandon.ack(
                    ab_d.receipt_id, episode_id=8002, step_index=ab_step,
                    terminal=ab_term, outcome_class=49 if ab_term else 0,
                    reward=1.0 if ab_term else 0.0,
                    next_flags=0 if ab_term else 1,
                    next_snapshot_id=0 if ab_term else 31 + ab_step,
                    control_token=8001)
                assert ab_a.status is T.DirectReceiptStatus.Delivered
            with env.reader() as py_reader:
                ab_chunks = py_reader.chunks()
                assert len(ab_chunks) == 1
                assert int(ab_chunks[0].row_count) == 4
                assert "0000000000001f42" in ab_chunks[0].episode_id.decode()
            ab_plan = src.select_step(step=0, current_policy_version=0)
            assert ab_plan is not None and ab_plan.total_rows == 4
            ab_mbs, ab_slot, _ = src.build_microbatches(ab_plan)
            assert sum(m.rows for m in ab_mbs) == 4
            src.advance_consumed(plan=ab_plan)
            src.release_slot(ab_slot)

            # 3. Fast connections drive 100 episodes x 4 steps = 400 rows
            #    (>15x arena_bytes!) while consumer continuously drains SHM.
            fast = env.client()
            total_consumed_chunks = 0
            total_consumed_rows = 0
            for ep in range(1, 101):
                for step in range(4):
                    term = step == 3
                    d = fast.decide(frame, snapshot_id=1000 + ep * 10 + step,
                                    control_token=1)
                    assert d.status is T.DirectReceiptStatus.Delivered, (
                        f"Refused at ep={ep} step={step}: {env.stats()}")
                    a = fast.ack(
                        d.receipt_id, episode_id=ep, step_index=step,
                        terminal=term, outcome_class=49 if term else 0,
                        reward=1.0 if term else 0.0,
                        next_flags=0 if term else 1,
                        next_snapshot_id=0 if term else 1000 + ep * 10 + step + 1,
                        control_token=1)
                    assert a.status is T.DirectReceiptStatus.Delivered
                plan = src.select_step(step=ep - 1, current_policy_version=0)
                assert plan is not None
                mbs, slot_id, _ = src.build_microbatches(plan)
                assert sum(m.rows for m in mbs) == 4
                src.advance_consumed(plan=plan)
                src.release_slot(slot_id)
                total_consumed_chunks += plan.derived.chunks_consumed
                total_consumed_rows += plan.total_rows

            # Confirm we wrapped the SHM arena well over 10 full laps!
            with env.reader() as py_reader:
                assert int(py_reader.header.arena_write_cursor) > 10 * arena_bytes

            # 4. Now the 10-lap-old slow connection finishes its episode!
            slow_d1 = slow.decide(frame, snapshot_id=11, control_token=9001)
            assert slow_d1.status is T.DirectReceiptStatus.Delivered
            slow_a1 = slow.ack(
                slow_d1.receipt_id, episode_id=9001, step_index=1,
                terminal=True, outcome_class=49, reward=1.0,
                next_flags=0, control_token=9001)
            assert slow_a1.status is T.DirectReceiptStatus.Delivered

            # Drain and CRC-verify the slow connection's 2-row terminal chunk!
            with env.reader() as py_reader:
                all_chunks = py_reader.chunks()
                last_desc = all_chunks[-1]
                assert int(last_desc.row_count) == 2
                assert int(last_desc.first_step) == 0
                verified = _verify_chunk(py_reader, last_desc)
                assert len(verified) == 2

            stats = env.stats()
            assert stats["backpressure_events"] == 0, stats
            assert stats["decides_refused"] == 0, stats
            assert stats["protocol_errors"] == 0, stats
            assert total_consumed_chunks >= 100
            assert total_consumed_rows >= 400
            slow.close()
            abandon.close()
            fast.close()
        finally:
            src.close()


# ---------------------------------------------------------------------------
# Live TCP multi-client + Unix socket closed loop


def test_live_tcp_multi_client_closed_loop(tmp_path: Path,
                                           vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    with gateway_env(tmp_path, vocabulary, num_io_shards=4,
                     num_decode_workers=3) as env:
        expected_rows = 0
        expected_episodes = 0
        for client_index in range(3):
            client = env.client()
            try:
                for episode_offset in range(2):
                    episode_id = 0x100 * (client_index + 1) + episode_offset
                    steps = 3 + (client_index + episode_offset) % 2
                    _episode_rows(
                        env, client, frame, episode_id=episode_id,
                        count=steps, terminal=True,
                        control_token=client_index + 1,
                        snapshot_base=10_000 * (client_index + 1))
                    expected_rows += steps
                    expected_episodes += 1
            finally:
                client.close()
        assert _wait_until(
            lambda: env.log_path.exists() and len(
                env.log_path.read_text(encoding="utf-8").splitlines())
            >= expected_episodes)
        stats = env.stats()
        assert stats["connections_accepted"] >= 3
        assert stats["decides_delivered"] == expected_rows
        assert stats["commit_acks_delivered"] == expected_rows
        assert stats["trained_commits_acked"] == expected_rows
        assert stats["chunks_published"] >= expected_episodes
        assert stats["chunk_rows_published"] == expected_rows
        assert stats["protocol_errors"] == 0
        records = [json.loads(line) for line in
                   env.log_path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == expected_episodes
        assert all(record["arm"] == "control" for record in records)
        assert all(record["won"] is False for record in records)
        assert all(record["outcome_class"] == 48 for record in records)
        with env.reader() as reader:
            descriptor_list = reader.chunks()
            published_rows = sum(int(d.row_count) for d in descriptor_list)
            assert published_rows == expected_rows
            seen_steps: dict[str, list[int]] = {}
            for descriptor in descriptor_list:
                rows = _verify_chunk(reader, descriptor)
                episode = bridge.episode_id_of(descriptor)
                seen_steps.setdefault(episode, []).extend(
                    int(row["meta"].step_index) for row in rows)
                assert int(descriptor.descriptor_crc32) != 0
            for steps in seen_steps.values():
                assert steps == list(range(len(steps)))
        env.gpu.stop()
        assert env.gateway.drain_and_stop(500) == 0
        final = env.gateway.stats_dict()
        assert final["connections_active"] == 0
        env.gateway.destroy()
        assert not env.shm_path.exists()


def test_live_unix_socket_closed_loop(tmp_path: Path,
                                      vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    import os
    unix_path = Path(f"/tmp/rl6r20_{os.getpid()}_{time.time_ns()}.sock")
    with gateway_env(tmp_path, vocabulary, unix_path=unix_path,
                     bind_host=None) as env:
        assert env.gateway.bound_port() == 0
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        sock.connect(str(unix_path))
        client = Dhr1Client(sock)
        try:
            _episode_rows(env, client, frame, episode_id=0x55, count=2,
                          terminal=True, control_token=4)
        finally:
            client.close()
        assert _wait_until(
            lambda: env.gateway.stats_dict()["chunk_rows_published"] == 2)
        with env.reader() as reader:
            chunks = reader.chunks()
            assert len(chunks) == 1
            rows = _verify_chunk(reader, chunks[0])
            assert not (int(rows[0]["meta"].flags)
                        & bridge.RL6_ROW_FLAG_TERMINAL)
            assert int(rows[1]["meta"].flags) & bridge.RL6_ROW_FLAG_TERMINAL
        env.gpu.stop()
        assert env.gateway.drain_and_stop(500) == 0
        assert not unix_path.exists()
        unix_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Sanitizer build + standalone ASan/UBSan harness


def test_sanitizer_build_and_standalone_harness(tmp_path: Path) -> None:
    library = build_native_library(sanitizer=True)
    assert library.is_file()
    assert library.stat().st_size > 0

    import shutil
    import subprocess

    compilers = [
        ("cc", "c++"), (shutil.which("cc") or "cc", shutil.which("c++") or "c++"),
    ]
    core = Path(__file__).resolve().parents[1] / "stpd" / "rl6_native" / "core"
    p1v3_c = (Path(__file__).resolve().parents[1]
              / "stpd" / "p1" / "v3" / "_p1v3_fast.c")
    assert (core / "shm_arena.cpp").is_file() and p1v3_c.is_file()
    harness = tmp_path / "harness.cpp"
    harness.write_text(
        r'''
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "shm_arena.hpp"
#include "scorer.hpp"
#include "p1v3_compact.hpp"

int main(int argc, char **argv) {
    assert(argc == 2);
    std::unique_ptr<rl6::ShmArena> arena;
    std::string error;
    const std::string path = std::string(argv[1]) + "/region.shm";
    const uint64_t big = 64 * 1024 * 1024;
    assert(rl6::ShmArena::create(path, big, 64, 0x797F4BCDD881E8FAULL,
                                 0, 0, 6, arena, error));
    rl6::RowAllocation alloc;
    assert(arena->allocate_row(6144, alloc));
    assert(alloc.generation == 1 && alloc.total_row_bytes == 6144);
    std::memset(alloc.data, 0, 6144);
    Rl6ChunkDescriptor desc{};
    desc.row_count = 1;
    desc.row_offsets[0] = alloc.offset;
    desc.row_generations[0] = alloc.generation;
    desc.row_total_bytes[0] = alloc.total_row_bytes;
    desc.episode_id[0] = 'e';
    uint64_t seq = 0;
    assert(arena->publish_chunk(desc, &seq));
    assert(seq == 1 && arena->write_chunk_seq() == 1);
    /* backpressure on a tiny arena with no consumer progress */
    std::unique_ptr<rl6::ShmArena> tiny;
    assert(rl6::ShmArena::create(std::string(argv[1]) + "/tiny.shm", 6144,
                                 2, 0x797F4BCDD881E8FAULL, 0, 0, 6,
                                 tiny, error));
    assert(tiny->allocate_row(6144, alloc));
    rl6::RowAllocation second;
    assert(!tiny->allocate_row(6144, second));
    assert(tiny->backpressure_events() == 1);
    // Consumer advancing arena_safe_tail immediately frees space across laps
    // (no producer head-of-line pins exist in decoupled SHM).
    tiny->header()->arena_safe_tail = 6144;
    assert(tiny->allocate_row(3072, second));
    assert(second.offset == 6144);
    assert(tiny->allocate_row(3072, alloc));
    assert(!tiny->allocate_row(64, alloc));
    tiny->header()->arena_safe_tail = 12288;
    assert(tiny->allocate_row(6144, alloc));
    assert(alloc.offset == 12288);
    /* Exercise publish_rows_as_chunk under ASan/UBSan across a lap wrap. */
    tiny->header()->arena_safe_tail = 18432;
    auto rbuf = std::make_shared<std::vector<uint8_t>>(256, 0);
    Rl6RowMeta rmeta{};
    rmeta.snapshot_id = 42;
    std::memcpy(rbuf->data(), &rmeta, sizeof(Rl6RowMeta));
    Rl6ChunkDescriptor cdesc{};
    cdesc.row_count = 1;
    cdesc.episode_id[0] = 'x';
    uint64_t pseq = 0;
    bool paudit = false;
    assert(tiny->publish_rows_as_chunk({rbuf}, cdesc, true, 1, &pseq, &paudit));
    assert(pseq == 1 && paudit);
    float table[11 * RL6_OUTCOME_CLASSES];
    for (int i = 0; i < 11 * (int)RL6_OUTCOME_CLASSES; ++i) {
        table[i] = static_cast<float>(i) / 1000.0f;
    }
    rl6::Scorer scorer(1234, 0.7, table);
    rl6::ScoreRowRequest request;
    float scores[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    float outcomes[RL6_OUTCOME_CLASSES];
    for (int i = 0; i < (int)RL6_OUTCOME_CLASSES; ++i) {
        outcomes[i] = i == 5 ? 0.0f : -1.0e30f;
    }
    request.scores = scores;
    request.outcome_logits = outcomes;
    request.score_stride = 4;
    request.action_len = 4;
    const uint8_t valid[4] = {1, 0, 1, 0};
    request.action_valid = valid;
    request.valid_len = 4;
    request.hp = 3.0f;
    request.ascension = 1;
    request.arm = RL6_ARM_GREEDY;
    request.receipt_id = 1;
    request.policy_version = 2;
    rl6::ScoreRowResult result;
    scorer.score(request, result);
    assert(result.status == 0);
    assert(result.action_index == 2);
    assert(std::isfinite(result.old_logp));
    assert(std::isfinite(result.value));
    request.scores = nullptr;
    request.outcome_logits = nullptr;
    request.action_valid = nullptr;
    rl6::CompactDecodeParams params;
    std::vector<uint8_t> out;
    rl6::CompactDecodeOutcome decode_outcome;
    assert(rl6::decode_one_compact_into_vector(nullptr, 0, params, out,
                                               decode_outcome) < 0);
    std::unique_ptr<rl6::ShmArena> scorer_arena;
    assert(rl6::ShmArena::create(std::string(argv[1]) + "/score.shm", 6144,
                                 2, 0x797F4BCDD881E8FAULL, 0, 0, 6,
                                 scorer_arena, error));
    return 0;
}
''',
        encoding="utf-8",
    )
    cc, cxx = compilers[-1]
    c_obj = tmp_path / "p1v3_fast.o"
    cmd = [cc, "-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
           "-fno-omit-frame-pointer", "-c", str(p1v3_c), "-o", str(c_obj)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        pytest.skip(f"sanitizer compiler unavailable: {result.stderr[-400:]}")
    binary = tmp_path / "harness"
    cmd = [cxx, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
           "-fno-omit-frame-pointer", f"-I{core}", str(harness),
           str(core / "shm_arena.cpp"), str(core / "scorer.cpp"),
           str(core / "p1v3_compact.cpp"), str(c_obj), "-o", str(binary),
           "-pthread"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        pytest.skip(f"sanitizer harness link unavailable: {result.stderr[-800:]}")
    run_dir = tmp_path / "san"
    run_dir.mkdir()
    env = {
        "PATH": "/usr/bin:/bin",
        "ASAN_OPTIONS": "detect_leaks=0",
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
    }
    result = subprocess.run([str(binary), str(run_dir)], capture_output=True,
                            text=True, check=False, env=env)
    assert result.returncode == 0, result.stderr[-2000:]


def test_r22_scheduler_overdue_cold_bucket_not_starved_by_hot(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    """R22: BatchScheduler serves overdue cold bucket (>= 2x cold_max_wait_ms)
    ahead of full hot batches so cold buckets cannot starve under heavy load."""
    hot_frame = _clean_frame(vocabulary, actions=4)
    cold_frame = _clean_frame(vocabulary, cards=45, enemies=15, actions=12)
    bundle = bridge.build_gateway_config(
        shm_name=str(tmp_path / "r22-sched.shm"),
        shm_arena_bytes=4 << 20,
        chunk_ring_capacity=64,
        episode_log_path=str(tmp_path / "r22-ep.jsonl"),
        bind_host="127.0.0.1",
        bind_port=0,
        vocabulary=vocabulary,
        greedy_worker_fraction=0.0,
        num_io_shards=2,
        num_decode_workers=2,
        max_batch_rows=64,
        hot_target_rows=4,
        hot_max_wait_ms=4.0,
        cold_max_wait_ms=10.0,
        action_bucket_8=1,
        episode_chunk_steps=32,
        audit_sample_modulus=0,
        sampling_seed=20261206,
        temperature=1.0,
        page_prefix="r22",
    )
    gateway = bridge.Gateway(
        bundle, staging_slots=2, max_rows=64, max_scene=128, max_action=32)
    gateway.start()
    clients: list[Dhr1Client] = []
    try:
        port = gateway.bound_port()
        cold_client = Dhr1Client(socket.create_connection(("127.0.0.1", port)))
        clients.append(cold_client)
        hot_clients = [
            Dhr1Client(socket.create_connection(("127.0.0.1", port)))
            for _ in range(4)
        ]
        clients.extend(hot_clients)

        # Enqueue 1 cold request and let it age past 2 * cold_max_wait_ms (20 ms)
        cold_fut = threading.Thread(
            target=lambda: cold_client.decide(
                cold_frame, snapshot_id=1, control_token=101),
            daemon=True)
        cold_fut.start()
        assert _wait_until(lambda: gateway.stats().decides_received >= 1)
        time.sleep(0.030)

        # Now enqueue a full hot batch (4 >= hot_target_rows=4)
        hot_threads = [
            threading.Thread(
                target=lambda c=c, i=i: c.decide(
                    hot_frame, snapshot_id=10 + i, control_token=200 + i),
                daemon=True)
            for i, c in enumerate(hot_clients)
        ]
        for t in hot_threads:
            t.start()
        assert _wait_until(lambda: gateway.stats().decides_received >= 5)

        first = gateway.poll_batch(timeout_ms=500)
        assert first is not None
        assert (first.scene_len, first.action_len) == (96, 16), (
            f"Expected overdue cold (96,16) first, got "
            f"({first.scene_len},{first.action_len})")
        assert first.valid_rows == 1
        scores = np.zeros((first.padded_rows, first.action_len), dtype=np.float32)
        logits = _outcome_logits_one_hot(first.padded_rows)
        hp = np.full((first.padded_rows,), 0.8, dtype=np.float32)
        gateway.complete_batch(first.batch_id, scores, logits, hp)

        second = gateway.poll_batch(timeout_ms=500)
        assert second is not None
        assert (second.scene_len, second.action_len) == (31, 8)
        assert second.valid_rows == 4
        scores2 = np.zeros((second.padded_rows, second.action_len), dtype=np.float32)
        logits2 = _outcome_logits_one_hot(second.padded_rows)
        hp2 = np.full((second.padded_rows,), 0.8, dtype=np.float32)
        gateway.complete_batch(second.batch_id, scores2, logits2, hp2)

        cold_fut.join(timeout=2.0)
        for t in hot_threads:
            t.join(timeout=2.0)
        assert not cold_fut.is_alive()
        assert all(not t.is_alive() for t in hot_threads)
    finally:
        for c in clients:
            with contextlib.suppress(Exception):
                c.close()
        with contextlib.suppress(Exception):
            gateway.drain_and_stop(500)
        with contextlib.suppress(Exception):
            gateway.destroy()


# ---------------------------------------------------------------------------
# R24: permanent oversize is non-retryable and transient refusals stay retryable


_REFUSAL_BREAKDOWN_KEYS = (
    "refused_protocol",
    "refused_unknown_text",
    "refused_oversize",
    "refused_backpressure",
    "refused_scheduler",
    "refused_scorer",
)


def _decoded_shape(vocabulary: Vocabulary, frame: bytes) -> tuple[int, int]:
    status, result = bridge.decode_one_compact_result(
        frame, vocabulary=vocabulary)
    assert status == 0, (status, result.p1v3_error)
    return int(result.entities), int(result.actions)


def _assert_no_rows_admitted(env: GatewayEnv) -> None:
    assert env.stats()["chunks_published"] == 0
    assert env.stats()["chunk_rows_published"] == 0
    assert env.stats()["trained_commits_acked"] == 0
    assert env.stats()["episode_log_rows"] == 0
    assert env.stats()["batches_dispatched"] == 0
    assert env.stats()["total_valid_rows_forwarded"] == 0
    assert env.gpu.completed == []
    assert not env.log_path.exists() or env.log_path.read_text(
        encoding="utf-8") == ""
    with env.reader() as reader:
        assert int(reader.header.write_chunk_seq) == 0
        assert reader.chunks() == []


def test_r24_oversize_entities_aborts_session_nonretryable(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    legal = _clean_frame(vocabulary)
    oversized = _clean_frame(vocabulary, cards=80, actions=5)
    legal_entities, legal_actions = _decoded_shape(vocabulary, legal)
    entities, actions = _decoded_shape(vocabulary, oversized)
    assert legal_entities <= 48 and legal_actions <= 8
    assert entities > 48 and actions <= 8
    with gateway_env(tmp_path, vocabulary, max_scene=48,
                     max_action=8) as env:
        client = env.client()
        try:
            reply = client.decide(oversized, snapshot_id=101,
                                  control_token=7)
            assert reply.status is T.DirectReceiptStatus.EnvCrash
            assert reply.action_index == 0
            assert reply.receipt_id == 0
            assert not reply.is_retryable
            assert "rl6_oversize_entities" in reply.detail
            assert f"entities={entities}" in reply.detail
            assert "max_scene=48" in reply.detail
            assert "rl6_oversize_actions" not in reply.detail
            # The permanent failure aborts this DHR1 session/connection.
            with pytest.raises((OSError, T.Dhr1ProtocolError, EOFError)):
                client.decide(oversized, snapshot_id=102, control_token=7)
        finally:
            client.close()
        assert _wait_until(
            lambda: env.stats()["connections_active"] == 0)
        stats = env.stats()
        assert stats["decides_received"] == 1
        assert stats["decides_delivered"] == 0
        assert stats["decides_refused"] == 1
        assert stats["refused_oversize"] == 1
        assert stats["refused_oversize_entities"] == 1
        assert stats["refused_oversize_actions"] == 0
        assert sum(stats[key] for key in _REFUSAL_BREAKDOWN_KEYS
                   ) == stats["decides_refused"]
        assert stats["protocol_errors"] == 0
        assert stats["max_entity_count"] == entities
        assert stats["max_action_count"] == actions
        _assert_no_rows_admitted(env)

        # Only the oversize session is aborted; another session still trains a
        # legal frame without clamping or fabricating a terminal row.
        healthy = env.client()
        try:
            decision = healthy.decide(legal, snapshot_id=201,
                                      control_token=8)
            assert decision.status is T.DirectReceiptStatus.Delivered
            ack = healthy.ack(
                decision.receipt_id, episode_id=0x24, step_index=0,
                terminal=True, outcome_class=49, reward=1.0, hp_target=12.0,
                control_token=8)
            assert ack.status is T.DirectReceiptStatus.Delivered
        finally:
            healthy.close()
        assert _wait_until(
            lambda: env.stats()["chunk_rows_published"] == 1)
        after = env.stats()
        assert after["refused_oversize"] == 1
        assert after["refused_oversize_entities"] == 1
        assert after["refused_oversize_actions"] == 0
        assert sum(after[key] for key in _REFUSAL_BREAKDOWN_KEYS
                   ) == after["decides_refused"]
        assert after["trained_commits_acked"] == 1
        assert after["max_entity_count"] == entities
        assert after["max_action_count"] == actions


def test_r24_oversize_actions_aborts_session_nonretryable(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    oversized = _clean_frame(vocabulary, actions=12)
    entities, actions = _decoded_shape(vocabulary, oversized)
    assert entities <= 48 and actions > 8
    with gateway_env(tmp_path, vocabulary, max_scene=48,
                     max_action=8) as env:
        client = env.client()
        try:
            reply = client.decide(oversized, snapshot_id=301,
                                  control_token=9)
            assert reply.status is T.DirectReceiptStatus.EnvCrash
            assert not reply.is_retryable
            assert "rl6_oversize_actions" in reply.detail
            assert f"actions={actions}" in reply.detail
            assert "max_action=8" in reply.detail
            assert "rl6_oversize_entities" not in reply.detail
        finally:
            client.close()
        stats = env.stats()
        assert stats["decides_received"] == 1
        assert stats["decides_refused"] == 1
        assert stats["refused_oversize"] == 1
        assert stats["refused_oversize_entities"] == 0
        assert stats["refused_oversize_actions"] == 1
        assert sum(stats[key] for key in _REFUSAL_BREAKDOWN_KEYS
                   ) == stats["decides_refused"]
        assert stats["max_entity_count"] == entities
        assert stats["max_action_count"] == actions
        _assert_no_rows_admitted(env)


def test_r24_oversize_both_dimensions_counted_and_aborts(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    oversized = _clean_frame(vocabulary, cards=80, actions=12)
    entities, actions = _decoded_shape(vocabulary, oversized)
    assert entities > 48 and actions > 8
    with gateway_env(tmp_path, vocabulary, max_scene=48,
                     max_action=8) as env:
        client = env.client()
        try:
            reply = client.decide(oversized, snapshot_id=401,
                                  control_token=10)
            assert reply.status is T.DirectReceiptStatus.EnvCrash
            assert not reply.is_retryable
            assert "rl6_oversize_entities" in reply.detail
            assert "rl6_oversize_actions" in reply.detail
        finally:
            client.close()
        stats = env.stats()
        assert stats["decides_refused"] == 1
        assert stats["refused_oversize"] == 1
        assert stats["refused_oversize_entities"] == 1
        assert stats["refused_oversize_actions"] == 1
        assert sum(stats[key] for key in _REFUSAL_BREAKDOWN_KEYS
                   ) == stats["decides_refused"]
        assert stats["max_entity_count"] == entities
        assert stats["max_action_count"] == actions
        _assert_no_rows_admitted(env)


def test_r24_padded_shape_oversize_is_permanent_not_scheduler_retry(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    entities, actions = _decoded_shape(vocabulary, frame)
    assert entities <= 24 and actions <= 8
    with gateway_env(tmp_path, vocabulary, max_scene=24,
                     max_action=8) as env:
        client = env.client()
        try:
            reply = client.decide(frame, snapshot_id=451,
                                  control_token=13)
            assert reply.status is T.DirectReceiptStatus.EnvCrash
            assert not reply.is_retryable
            assert "rl6_oversize_entities" in reply.detail
            assert "padded_scene=31" in reply.detail
        finally:
            client.close()
        stats = env.stats()
        assert stats["decides_refused"] == 1
        assert stats["refused_oversize"] == 1
        assert stats["refused_oversize_entities"] == 1
        assert stats["refused_oversize_actions"] == 0
        assert stats["refused_scheduler"] == 0
        assert sum(stats[key] for key in _REFUSAL_BREAKDOWN_KEYS
                   ) == stats["decides_refused"]
        assert stats["max_entity_count"] == entities
        assert stats["max_action_count"] == actions
        _assert_no_rows_admitted(env)


def test_r24_legal_boundary_shape_delivered_without_truncation(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary, actions=8)
    entities, actions = _decoded_shape(vocabulary, frame)
    assert entities <= 48 and actions == 8
    with gateway_env(tmp_path, vocabulary, max_scene=48,
                     max_action=8) as env:
        client = env.client()
        try:
            decision = client.decide(frame, snapshot_id=501,
                                     control_token=11)
            assert decision.status is T.DirectReceiptStatus.Delivered
            assert 0 <= decision.action_index < actions
            ack = client.ack(
                decision.receipt_id, episode_id=0x25, step_index=0,
                terminal=True, outcome_class=49, reward=1.0, hp_target=15.0,
                control_token=11)
            assert ack.status is T.DirectReceiptStatus.Delivered
        finally:
            client.close()
        assert _wait_until(
            lambda: env.stats()["chunk_rows_published"] == 1)
        stats = env.stats()
        assert stats["refused_oversize"] == 0
        assert sum(stats[key] for key in _REFUSAL_BREAKDOWN_KEYS
                   ) == stats["decides_refused"]
        assert stats["trained_commits_acked"] == 1
        assert stats["max_entity_count"] == entities
        assert stats["max_action_count"] == actions
        with env.reader() as reader:
            chunks = reader.chunks()
            assert len(chunks) == 1
            rows = _verify_chunk(reader, chunks[0])
            assert len(rows) == 1
            row = rows[0]
            assert int(row["meta"].entity_count) == entities
            assert int(row["meta"].action_count) == actions
            assert int(row["meta"].catalog_len) == actions
            assert len(row["action_valid"]) == actions
            assert bool(np.all(row["action_valid"]))
            assert int(row["meta"].flags) & bridge.RL6_ROW_FLAG_TERMINAL


def test_r24_transient_backpressure_stays_retryable_not_aborted(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    frame = _clean_frame(vocabulary)
    entities, actions = _decoded_shape(vocabulary, frame)
    row_bytes = bridge.compact_layout(entities, actions).total_row_bytes
    with gateway_env(
            tmp_path, vocabulary,
            shm_arena_bytes=64 * row_bytes,
            chunk_ring_capacity=32,
            episode_chunk_steps=1) as env:
        client = env.client()
        try:
            for index in range(29):
                decision = client.decide(
                    frame, snapshot_id=1000 + index, control_token=12)
                assert decision.status is T.DirectReceiptStatus.Delivered
                ack = client.ack(
                    decision.receipt_id, episode_id=0x100 + index,
                    step_index=0, terminal=True, outcome_class=49,
                    reward=1.0, hp_target=20.0, control_token=12)
                assert ack.status is T.DirectReceiptStatus.Delivered
            assert _wait_until(
                lambda: env.stats()["chunks_published"] == 29)
            refused = client.decide(frame, snapshot_id=2000,
                                    control_token=12)
            assert refused.status is T.DirectReceiptStatus.NotStarted
            assert refused.is_retryable
            assert refused.detail == ""
            stats = env.stats()
            assert stats["refused_backpressure"] == 1
            assert stats["refused_oversize"] == 0
            assert stats["refused_oversize_entities"] == 0
            assert stats["refused_oversize_actions"] == 0
            assert sum(stats[key] for key in _REFUSAL_BREAKDOWN_KEYS
                       ) == stats["decides_refused"]
            assert stats["chunks_published"] == 29
            assert stats["max_entity_count"] == entities
            assert stats["max_action_count"] == actions

            # Simulate the consumer catching up: the same connection retries.
            with env.reader(writable=True) as reader:
                write_seq = int(reader.header.write_chunk_seq)
                reader.header.consumed_chunk_seq = write_seq
                reader.header.arena_safe_tail = int(
                    reader.header.arena_write_cursor)
            retry = client.decide(frame, snapshot_id=2001,
                                  control_token=12)
            assert retry.status is T.DirectReceiptStatus.Delivered
            ack = client.ack(
                retry.receipt_id, episode_id=0x999, step_index=0,
                terminal=True, outcome_class=49, reward=1.0,
                hp_target=20.0, control_token=12)
            assert ack.status is T.DirectReceiptStatus.Delivered
            after = env.stats()
            assert after["refused_backpressure"] == 1
            assert after["refused_oversize"] == 0
            assert after["chunks_published"] == 30
            assert sum(after[key] for key in _REFUSAL_BREAKDOWN_KEYS
                       ) == after["decides_refused"]
        finally:
            client.close()


def test_live_overflow_shapes_outnumber_telemetry_slots(
        tmp_path: Path, vocabulary: Vocabulary) -> None:
    """Distinct legal widths must stay deliverable after all stat slots fill."""
    widths = [*range(65, 82), 242, 65]
    with gateway_env(tmp_path, vocabulary, max_action=256,
                     episode_chunk_steps=1) as env:
        client = env.client()
        try:
            for i, width in enumerate(widths):
                frame = _clean_frame(vocabulary, cards=4, actions=width)
                reply = client.decide(frame, snapshot_id=900+i, control_token=13)
                assert reply.status is T.DirectReceiptStatus.Delivered, width
                assert 0 <= reply.action_index < width
                ack = client.ack(reply.receipt_id, episode_id=500+i, step_index=0,
                                 terminal=True, outcome_class=49, reward=1.0,
                                 hp_target=20.0, control_token=13)
                assert ack.status is T.DirectReceiptStatus.Delivered
        finally:
            client.close()
        stats = env.stats()
        assert stats["refused_scheduler"] == 0
        assert sum(stats["bucket_row_counts"]) == len(widths)


def test_live_scene_tail_and_capacity(tmp_path, vocabulary):
    from stpd.rl6_native.service import NATIVE_SCENE_CAPACITY

    offset = _decoded_shape(vocabulary, _clean_frame(vocabulary, cards=80))[0] - 80
    with gateway_env(tmp_path, vocabulary, max_scene=NATIVE_SCENE_CAPACITY,
                     episode_chunk_steps=1) as env:
        client = env.client()
        try:
            for width in (256, 257, 336, 384, 385, 1024, 2048, 2049):
                frame = _clean_frame(vocabulary, cards=width-offset)
                assert _decoded_shape(vocabulary, frame)[0] == width
                if width <= NATIVE_SCENE_CAPACITY:
                    _step_ack(client, frame, episode_id=width, step_index=0,
                              snapshot_base=width, terminal=True, control_token=11)
                else:
                    reply = client.decide(frame, snapshot_id=width, control_token=11)
                    assert reply.status is T.DirectReceiptStatus.EnvCrash
                    assert "entities=2049 max_scene=2048" in reply.detail
        finally:
            client.close()
        assert env.stats()["trained_commits_acked"] == 7
        assert env.stats()["refused_oversize_entities"] == 1


def test_long_shape_obeys_physical_rows_before_padding(tmp_path, vocabulary):
    offset = _decoded_shape(vocabulary, _clean_frame(vocabulary, cards=80))[0] - 80
    with gateway_env(tmp_path, vocabulary, max_rows=16, max_batch_rows=256,
                     max_scene=2048, episode_chunk_steps=1) as env:
        client = env.client()
        try:
            frame = _clean_frame(vocabulary, cards=1024-offset)
            assert _decoded_shape(vocabulary, frame)[0] == 1024
            _step_ack(client, frame, episode_id=1, step_index=0, snapshot_base=1,
                      terminal=True, control_token=11)
            assert env.stats()["total_padded_rows_forwarded"] == 4
        finally:
            client.close()
