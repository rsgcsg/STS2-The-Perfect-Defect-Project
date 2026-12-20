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
    ("next_flags", 16, "dhr1_commit_ack_next_flags"),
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


class _RecordingHandler:
    def __init__(self) -> None:
        self.decisions: list[tuple[bytes, int, int]] = []
        self.commits: list[int] = []

    def dhr1_fast_attach(self, *_args: object, **_kwargs: object) -> None:
        return None

    def dhr1_fast_decide(self, frame: bytes, *, snapshot_id: int,
                         control_token: int, connection_id: int,
                         responder: object) -> None:
        self.decisions.append((frame, snapshot_id, control_token))
        # The real forward thread answers through _deliver; reply inline here so
        # a coalesced second Decide is legal (one in-flight Decide per connection).
        responder._send(DirectReceiptStatus.Delivered, 0, len(self.decisions), "")  # type: ignore[attr-defined]

    def dhr1_fast_commit(self, ack: CommitAckView, *, next_snapshot_id: int,
                         control_token: int, connection_id: int) -> None:
        self.commits.append(ack.receipt_id)


def _parsing_connection() -> tuple[_Dhr1ProtocolConnection, _Transport,
                                  _RecordingHandler]:
    handler = _RecordingHandler()
    server = _Dhr1ProtocolServer(
        handler,
        {"requests": 0, "decisions": 0, "commit_acks": 0,
         "protocol_errors": 0, "handler_errors": 0, "connections": 0},
        max_frame_bytes=1 << 20, max_connections=8)
    connection = _Dhr1ProtocolConnection(server, 1)
    transport = _Transport()
    connection.transport = transport  # type: ignore[assignment]
    return connection, transport, handler


def test_fast_parser_waits_for_a_whole_frame_byte_by_byte() -> None:
    from stpd.p1.v3.transport import encode_request

    connection, _transport, handler = _parsing_connection()
    data = encode_request(b"frame-bytes", snapshot_id=7, control_token=9)
    for byte in data[:-1]:
        connection.data_received(bytes([byte]))
        assert handler.decisions == []
    connection.data_received(data[-1:])
    assert handler.decisions == [(b"frame-bytes", 7, 9)]


def test_fast_parser_accepts_coalesced_frames_in_one_read() -> None:
    from stpd.p1.v3.transport import encode_request

    connection, _transport, handler = _parsing_connection()
    first = encode_request(b"one", snapshot_id=1, control_token=2)
    second = encode_request(b"two", snapshot_id=3, control_token=4)
    connection.data_received(first + second)
    assert [item[0] for item in handler.decisions] == [b"one", b"two"]
    assert [item[1] for item in handler.decisions] == [1, 3]


@pytest.mark.parametrize("field,value,code", [
    ("reserved", 1, "dhr1_reserved"),
    ("frame_len", 0, "dhr1_empty_frame"),
])
def test_fast_parser_refuses_the_same_malformed_headers_as_the_stream_path(
        field: str, value: int, code: str) -> None:
    from stpd.p1.v3.transport import REQUEST_HEADER, decode_request_header

    expected = {"magic": b"DHR1", "version": 1, "flags": 0, "frame_len": 1,
                "snapshot_id": 0, "control_token": 0, "reserved": 0}
    expected[field] = value
    header = REQUEST_HEADER.pack(
        expected["magic"], expected["version"], expected["flags"],
        expected["frame_len"], expected["snapshot_id"],
        expected["control_token"], expected["reserved"])
    with pytest.raises(Dhr1ProtocolError) as stream_error:
        decode_request_header(header)
    assert stream_error.value.code == code
    connection, transport, handler = _parsing_connection()
    connection.data_received(header)
    assert handler.decisions == []
    assert connection.server.stats["protocol_errors"] == 1
    assert connection._closed is True
    assert any(code.encode() in write for write in transport.writes)


def test_commit_ack_reply_does_not_release_the_decide_guard() -> None:
    from stpd.p1.v3.transport import encode_request

    connection, transport, handler = _parsing_connection()
    connection._decide_in_flight = True
    ack = encode_request(_payload(), snapshot_id=2, control_token=3,
                         flags=1)
    connection.data_received(ack)
    assert handler.commits == [7]
    # The Decide response is still outstanding; a CommitAck reply must not
    # let a pipelined Decide through.
    assert connection._decide_in_flight is True
    assert transport.writes
    connection._send(DirectReceiptStatus.Delivered, 0, 7, "")
    assert connection._decide_in_flight is False
