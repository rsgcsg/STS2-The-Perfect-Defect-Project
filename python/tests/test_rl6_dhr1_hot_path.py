"""DHR1 zero-copy hot path: response bytes and CommitAck validation parity."""
from __future__ import annotations

import math

import pytest

from stpd.p1.v3.transport import (
    COMMIT_ACK_BYTES,
    COMMIT_ACK_STRUCT,
    RESPONSE_HEADER,
    RESPONSE_HEADER_BYTES,
    CommitAckPayload,
    CommitAckView,
    Dhr1ProtocolError,
    DirectReceiptStatus,
    _Dhr1ProtocolConnection,
    _Dhr1ProtocolServer,
    encode_response,
)


class _Transport:
    def __init__(self) -> None:
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.writes.append(bytes(data))

    def is_closing(self) -> bool:
        return False

    def close(self) -> None:
        self.writes.append(b"")

    def get_extra_info(self, _name: str, default: object = None) -> object:
        return default

    def set_write_buffer_limits(self, **_kwargs: int) -> None:
        return None


class _Handler:
    def dhr1_fast_attach(self, *_args: object, **_kwargs: object) -> None:
        return None


def _connection() -> tuple[_Dhr1ProtocolConnection, _Transport]:
    server = _Dhr1ProtocolServer(
        _Handler(), {"connections": 0}, max_frame_bytes=1 << 20,
        max_connections=8)
    connection = _Dhr1ProtocolConnection(server, 1)
    transport = _Transport()
    connection.transport = transport  # type: ignore[assignment]
    return connection, transport


def _payload(**overrides: object) -> bytes:
    values = {
        "receipt_id": 7, "status": 1, "terminal": 0, "outcome_class": 3,
        "ascension": 2, "combat": 0, "reward": 1.5, "hp": 70.0,
        "episode": 11, "step": 4, "next_flags": 0,
    }
    values.update(overrides)
    return COMMIT_ACK_STRUCT.pack(
        values["receipt_id"], values["status"], values["terminal"],
        values["outcome_class"], values["ascension"], values["combat"], 0,
        values["reward"], values["hp"], values["episode"], values["step"],
        values["next_flags"], 0)


def test_fast_response_pack_is_byte_identical_to_encode_response() -> None:
    connection, transport = _connection()
    server = connection.server
    server._deliver([(connection, int(DirectReceiptStatus.Delivered), 123, 456, "")])
    expected = encode_response(DirectReceiptStatus.Delivered, 123, 456, "")
    assert transport.writes == [expected]
    assert len(expected) == RESPONSE_HEADER_BYTES
    assert RESPONSE_HEADER.unpack(expected) == (
        b"DHR1", 1, 1, 0, 123, 0, 456, 0)


def test_commit_ack_view_matches_the_frozen_payload() -> None:
    payload = CommitAckPayload(
        receipt_id=7, commit_status=DirectReceiptStatus.Delivered,
        terminal=False, outcome_class=3, ascension=2, combat=True,
        reward=1.5, hp_target=70.0, episode_id=11, step_index=4,
        next_flags=2)
    raw = payload.pack()
    view = CommitAckView.unpack_from(raw, 0)
    assert view.receipt_id == payload.receipt_id
    assert view.commit_status == int(payload.commit_status)
    assert view.terminal is payload.terminal
    assert view.outcome_class == payload.outcome_class
    assert view.ascension == payload.ascension
    assert view.combat is payload.combat
    assert view.reward == payload.reward
    assert view.hp_target == payload.hp_target
    assert view.episode_id == payload.episode_id
    assert view.step_index == payload.step_index
    assert view.next_flags == payload.next_flags


@pytest.mark.parametrize("field,value,code", [
    ("status", 9, "dhr1_commit_ack_status"),
    ("terminal", 2, "dhr1_commit_ack_flag"),
    ("combat", 2, "dhr1_commit_ack_flag"),
    ("next_flags", 8, "dhr1_commit_ack_next_flags"),
    ("reward", float("nan"), "dhr1_commit_ack_reward"),
    ("hp", float("inf"), "dhr1_commit_ack_hp_target"),
])
def test_commit_ack_view_keeps_every_validation_code(field: str,
                                                     value: object,
                                                     code: str) -> None:
    raw = _payload(**{field: value})
    with pytest.raises(Dhr1ProtocolError) as fast:
        CommitAckView.unpack_from(raw, 0)
    with pytest.raises(Dhr1ProtocolError) as frozen:
        CommitAckPayload.unpack(raw)
    assert fast.value.code == code
    assert frozen.value.code == code


def test_commit_ack_view_checks_reserved_fields_and_length() -> None:
    raw = bytearray(_payload())
    raw[14] = 1  # reserved_u16
    with pytest.raises(Dhr1ProtocolError, match="reserved"):
        CommitAckView.unpack_from(raw, 0)
    with pytest.raises(Dhr1ProtocolError, match="length"):
        CommitAckView.unpack_from(raw[:COMMIT_ACK_BYTES - 1], 0)
    assert math.isfinite(CommitAckView.unpack_from(_payload(), 0).reward)
