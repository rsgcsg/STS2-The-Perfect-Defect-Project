"""Byte-exact ``DHR1`` binary transport for the live RL6 data plane.

The wire contract is owned by
``components/direct-host/DirectHost.Core/Host/DirectBinaryTransport.cs``:
a request is a 32-byte header followed by exactly one ``stpd/p1-v3-wire-1``
row, and a response is a 24-byte header followed by optional UTF-8 detail.

::

    request  = magic | version | flags | frame_len | snapshot_id |
               control_token | reserved | frame
    response = magic | version | status | reserved | action_index |
               reserved | receipt_id | detail_len | detail

``flags & 0x0003`` selects the message: ``0`` is the Decide request above and
``1`` is a CommitAck request, whose header is followed by exactly 48 payload
bytes (:class:`CommitAckPayload`, ``<QBBHBBHffQQII``) and whose header
``snapshot_id`` is the successor snapshot id.  Its response is the same
24-byte header with ``status=Delivered`` and ``action_index=0``.

Every integer is little-endian.  The Python codec below is deliberately
independent of the P1v3 row codec: it only frames bytes, so a C# host worker
and a Python aggregator can share the same socket without a JSON step.

``read_request``/``write_response`` and their ``asyncio`` counterparts accept
any binary stream, so the same bytes run over a Unix-domain socket or TCP.
:class:`Dhr1UnixServer` / :class:`Dhr1UnixClient` are the Unix-domain defaults
used by the live inference service; :class:`Dhr1TcpServer` /
:class:`Dhr1TcpClient` / :class:`AsyncDhr1TcpClient` speak the exact same
framing directly across nodes, with ``TCP_NODELAY`` and no proxy hop.

:func:`parse_dhr1_endpoint` accepts the three endpoint spellings the Friday
topology uses: ``unix:///absolute/path``, a bare ``/absolute/path`` and
``tcp://host:port``.  A TCP endpoint is carried to the native host as-is; the
harness never invents a host or resolves a site address itself.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import os
import socket
import struct
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .timing import Dhr1TimingRecorder, Dhr1TimingSample

MAGIC = b"DHR1"
VERSION = 1
REQUEST_HEADER_BYTES = 32
RESPONSE_HEADER_BYTES = 24
MAX_FRAME_BYTES = 1 << 20
MAX_DETAIL_BYTES = 1 << 20

# ``flags & 0x0003`` selects the DHR1 message.  Higher bits stay free for the
# decision header's ``next_flags`` and are ignored by this codec.
DHR1_MSG_DECIDE = 0
DHR1_MSG_COMMIT_ACK = 1
DHR1_MSG_FLAGS_MASK = 0x0003

# The locked CommitAck payload (see DirectBinaryTransport.cs):
#   receipt_id u64 | commit_status u8 | terminal u8 | outcome_class u16 |
#   ascension u8 | combat u8 | reserved_u16 | reward f32 | hp_target f32 |
#   episode_id u64 | step_index u64 | next_flags u32 | reserved_u32
COMMIT_ACK_BYTES = 48
COMMIT_ACK_STRUCT = struct.Struct("<QBBHBBHffQQII")
if COMMIT_ACK_STRUCT.size != COMMIT_ACK_BYTES:  # pragma: no cover - import invariant
    raise RuntimeError("dhr1_commit_ack_layout")

# ``CommitAck.next_flags`` is a locked uint32 bit field.  The C# constants are
# the source of truth; the Python codec validates the same mask so an unknown
# bit is refused rather than silently ignored by one side only.
COMMIT_ACK_HAS_SUCCESSOR_FLAG = 1
COMMIT_ACK_PROBLEM_SAVE_FLAG = 2
COMMIT_ACK_SAVE_START_FLAG = 4
COMMIT_ACK_TRUNCATED_FLAG = 8
COMMIT_ACK_NEXT_FLAGS_MASK = (COMMIT_ACK_HAS_SUCCESSOR_FLAG
                              | COMMIT_ACK_PROBLEM_SAVE_FLAG
                              | COMMIT_ACK_SAVE_START_FLAG
                              | COMMIT_ACK_TRUNCATED_FLAG)

REQUEST_HEADER = struct.Struct("<4sHHIQQI")
RESPONSE_HEADER = struct.Struct("<4sHBBHHQI")

_READ_CHUNK = 256 * 1024

DHR1_ENDPOINT_SCHEMES = ("unix", "tcp")


@dataclass(frozen=True)
class Dhr1Endpoint:
    """One parsed DHR1 listener/dial endpoint.

    ``scheme == "unix"`` carries ``path`` and empty ``host``/``port``;
    ``scheme == "tcp"`` carries ``host``/``port`` and no path.  ``raw`` is the
    operator's original spelling (never a resolved address).
    """

    scheme: str
    raw: str
    path: Path | None = None
    host: str = ""
    port: int = 0

    @property
    def is_tcp(self) -> bool:
        return self.scheme == "tcp"

    @property
    def is_unix(self) -> bool:
        return self.scheme == "unix"

    @property
    def uri(self) -> str:
        """The canonical URI for this endpoint."""
        if self.is_tcp:
            host = f"[{self.host}]" if ":" in self.host else self.host
            return f"tcp://{host}:{self.port}"
        assert self.path is not None
        return (f"unix://{self.path}" if self.path.is_absolute()
                else str(self.path))

    def __str__(self) -> str:
        return self.uri


def parse_dhr1_endpoint(endpoint: str | os.PathLike[str]) -> Dhr1Endpoint:
    """Parse ``unix:///path``, ``/path`` or ``tcp://host:port`` fail-closed.

    A bare path is always a Unix-domain path (the backward-compatible default).
    A scheme we do not own, a missing TCP port, a Unix URI with a host part or a
    credential/query/fragment is refused rather than silently reinterpreted.
    """
    try:
        text = os.fspath(endpoint)
    except TypeError as error:
        raise Dhr1ProtocolError("dhr1_endpoint", "endpoint must be a string or path") \
            from error
    if not isinstance(text, str):
        raise Dhr1ProtocolError("dhr1_endpoint", "endpoint must decode to a string")
    if not text:
        raise Dhr1ProtocolError("dhr1_endpoint", "endpoint is required")
    if "\x00" in text:
        raise Dhr1ProtocolError("dhr1_endpoint", "endpoint contains NUL")
    if "://" not in text:
        if text.startswith(("tcp:", "unix:")):
            raise Dhr1ProtocolError(
                "dhr1_endpoint", f"endpoint {text!r} needs a // scheme separator")
        return Dhr1Endpoint(scheme="unix", raw=text, path=Path(text))
    try:
        parsed = urlsplit(text)
    except ValueError as error:
        raise Dhr1ProtocolError("dhr1_endpoint", f"invalid endpoint {text!r}") from error
    scheme = parsed.scheme.lower()
    if scheme not in DHR1_ENDPOINT_SCHEMES:
        raise Dhr1ProtocolError(
            "dhr1_endpoint", f"unsupported endpoint scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise Dhr1ProtocolError("dhr1_endpoint", "endpoint may not carry credentials")
    if parsed.query or parsed.fragment:
        raise Dhr1ProtocolError(
            "dhr1_endpoint", "endpoint may not carry a query or fragment")
    if scheme == "unix":
        if parsed.netloc:
            raise Dhr1ProtocolError(
                "dhr1_endpoint",
                "unix endpoints are unix:///absolute/path (no host part)")
        if not parsed.path:
            raise Dhr1ProtocolError("dhr1_endpoint", "unix endpoint path is empty")
        return Dhr1Endpoint(scheme="unix", raw=text,
                            path=Path(unquote(parsed.path)))
    # tcp
    if parsed.path not in ("", "/"):
        raise Dhr1ProtocolError(
            "dhr1_endpoint", "tcp endpoint is tcp://host:port (no path)")
    try:
        host = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise Dhr1ProtocolError("dhr1_endpoint", f"invalid tcp endpoint {text!r}") \
            from error
    if not host:
        raise Dhr1ProtocolError("dhr1_endpoint", "tcp endpoint needs a host")
    if port is None:
        raise Dhr1ProtocolError("dhr1_endpoint", "tcp endpoint needs a port")
    if not 0 <= int(port) < 1 << 16:
        raise Dhr1ProtocolError("dhr1_endpoint", f"invalid tcp port {port!r}")
    return Dhr1Endpoint(scheme="tcp", raw=text, host=host, port=int(port))


def _tcp_target(host: str, port: int | None) -> tuple[str, int]:
    """Resolve the ``(host, port)`` constructor pair or one ``tcp://`` URI."""
    if port is None:
        parsed = parse_dhr1_endpoint(host)
        if not parsed.is_tcp:
            raise Dhr1ProtocolError(
                "dhr1_endpoint", "a TCP client needs tcp://host:port")
        if parsed.port <= 0:
            raise Dhr1ProtocolError(
                "dhr1_endpoint", "a TCP client needs a real port")
        return parsed.host, parsed.port
    if not isinstance(host, str) or not host:
        raise Dhr1ProtocolError("dhr1_endpoint", "tcp host is required")
    if type(port) is not int or not 0 < port < 1 << 16:
        raise Dhr1ProtocolError("dhr1_endpoint", f"invalid tcp port {port!r}")
    return host, port


def _tcp_nodelay(sock: Any) -> None:
    """Set TCP_NODELAY on an IPv4/IPv6 data socket (never on a Unix one)."""
    if getattr(sock, "family", None) not in (socket.AF_INET, socket.AF_INET6):
        return
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class DirectReceiptStatus(IntEnum):
    """The C# ``DirectReceiptStatus`` enum, byte for byte."""

    Delivered = 1
    NotStarted = 2
    Unknown = 3
    EnvCrash = 4


class Dhr1ProtocolError(ValueError):
    """Fail-closed framing violation; no partial frame is ever returned."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class Dhr1RequestHeader:
    flags: int
    frame_len: int
    snapshot_id: int
    control_token: int


@dataclass(frozen=True)
class Dhr1Request:
    """One validated DHR1 frame plus its server-local connection identity.

    ``connection_id`` is never on the wire: a server assigns it monotonically
    when a client connection is accepted, so two native workers that both send
    ``episode_id=1`` remain distinguishable.  Codec helpers default it to
    ``0`` (an unknown/direct-call request) and every pre-existing caller keeps
    its original behavior.
    """

    header: Dhr1RequestHeader
    frame: memoryview
    connection_id: int = 0

    @property
    def snapshot_id(self) -> int:
        return self.header.snapshot_id

    @property
    def control_token(self) -> int:
        return self.header.control_token

    @property
    def message_type(self) -> int:
        """``DHR1_MSG_DECIDE`` (0) or ``DHR1_MSG_COMMIT_ACK`` (1)."""
        return self.header.flags & DHR1_MSG_FLAGS_MASK

    @property
    def is_commit_ack(self) -> bool:
        return self.message_type == DHR1_MSG_COMMIT_ACK


@dataclass(frozen=True)
class Dhr1Receipt:
    status: DirectReceiptStatus
    action_index: int
    receipt_id: int
    detail: str = ""

    @property
    def is_retryable(self) -> bool:
        return self.status == DirectReceiptStatus.NotStarted


@dataclass(frozen=True)
class CommitAckPayload:
    """The locked 48-byte ``DHR1`` CommitAck payload, byte for byte.

    ``commit_status`` uses :class:`DirectReceiptStatus` (``Delivered`` settles
    the receipt; every other status discards the pending row).  ``episode_id``
    and ``step_index`` are native identifiers, ``next_flags`` is the decision
    header flags the host intends for the successor request.  The request
    header's ``snapshot_id`` carries the successor snapshot id.
    """

    receipt_id: int
    commit_status: DirectReceiptStatus
    terminal: bool
    outcome_class: int
    ascension: int
    combat: bool
    reward: float
    hp_target: float
    episode_id: int
    step_index: int
    next_flags: int = 0

    def __post_init__(self) -> None:
        try:
            if isinstance(self.commit_status, bool):
                raise TypeError("boolean is not a receipt status")
            status = DirectReceiptStatus(self.commit_status)
        except (TypeError, ValueError) as error:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_status",
                f"unknown commit status {self.commit_status!r}") from error
        object.__setattr__(self, "commit_status", status)
        if type(self.terminal) is not bool or type(self.combat) is not bool:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_flag", "terminal/combat must be booleans")
        for name, value, limit in (
                ("receipt_id", self.receipt_id, 1 << 64),
                ("outcome_class", self.outcome_class, 1 << 16),
                ("ascension", self.ascension, 1 << 8),
                ("episode_id", self.episode_id, 1 << 64),
                ("step_index", self.step_index, 1 << 64),
                ("next_flags", self.next_flags, 1 << 32)):
            if type(value) is not int or not 0 <= value < limit:
                raise Dhr1ProtocolError(
                    f"dhr1_commit_ack_{name}", f"invalid uint {value!r} for {name}")
        if self.next_flags & ~COMMIT_ACK_NEXT_FLAGS_MASK:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_next_flags",
                f"unsupported next_flags bits {self.next_flags:#x}")
        for name in ("reward", "hp_target"):
            value = getattr(self, name)
            if isinstance(value, bool) or type(value) not in (int, float) \
                    or not math.isfinite(float(value)):
                raise Dhr1ProtocolError(
                    f"dhr1_commit_ack_{name}", f"{name} must be finite")

    def pack(self) -> bytes:
        """The exact 48 payload bytes (both reserved fields are zero)."""
        return COMMIT_ACK_STRUCT.pack(
            self.receipt_id, int(self.commit_status), int(self.terminal),
            self.outcome_class, self.ascension, int(self.combat), 0,
            float(self.reward), float(self.hp_target), self.episode_id,
            self.step_index, self.next_flags, 0)

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> CommitAckPayload:
        raw = bytes(data)
        if len(raw) != COMMIT_ACK_BYTES:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_length",
                f"CommitAck needs {COMMIT_ACK_BYTES} bytes, got {len(raw)}")
        (receipt_id, status, terminal, outcome_class, ascension, combat,
         reserved_u16, reward, hp_target, episode_id, step_index, next_flags,
         reserved_u32) = COMMIT_ACK_STRUCT.unpack(raw)
        if reserved_u16 != 0 or reserved_u32 != 0:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_reserved",
                "CommitAck reserved fields must be zero")
        if terminal > 1 or combat > 1:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_flag", "terminal/combat must be 0 or 1")
        return cls(
            receipt_id=receipt_id, commit_status=status, terminal=bool(terminal),
            outcome_class=outcome_class, ascension=ascension, combat=bool(combat),
            reward=reward, hp_target=hp_target, episode_id=episode_id,
            step_index=step_index, next_flags=next_flags)

    @classmethod
    def from_request(cls, request: Dhr1Request) -> CommitAckPayload:
        """Decode one already-framed CommitAck request (flags and length checked)."""
        if request.message_type != DHR1_MSG_COMMIT_ACK:
            raise Dhr1ProtocolError(
                "dhr1_flags",
                f"request flags {request.header.flags:#06x} are not CommitAck")
        if request.header.frame_len != COMMIT_ACK_BYTES:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_length",
                f"CommitAck frame_len {request.header.frame_len} != "
                f"{COMMIT_ACK_BYTES}")
        return cls.unpack(request.frame)


def _as_status(status: DirectReceiptStatus | int) -> DirectReceiptStatus:
    try:
        value = DirectReceiptStatus(status)
    except ValueError as error:
        raise Dhr1ProtocolError("dhr1_status", f"unknown receipt status {status!r}") from error
    return value


class CommitAckView:
    """A slotted, non-frozen CommitAck for the protocol hot path.

    ``CommitAckPayload.unpack`` builds a frozen dataclass, runs
    ``__post_init__`` and converts the status through ``DirectReceiptStatus``
    for every ack.  This view performs the identical byte-level validation
    (reserved/flag/status/next-flags/finite) but stores the status as its
    validated integer value; comparisons against ``DirectReceiptStatus`` remain
    true because that type is an ``IntEnum``.  The ordinary codec API stays
    unchanged for every non-hot caller.
    """

    __slots__ = ("receipt_id", "commit_status", "terminal", "outcome_class",
                 "ascension", "combat", "reward", "hp_target", "episode_id",
                 "step_index", "next_flags")

    def __init__(self, *, receipt_id: int, commit_status: int, terminal: bool,
                 outcome_class: int, ascension: int, combat: bool, reward: float,
                 hp_target: float, episode_id: int, step_index: int,
                 next_flags: int = 0) -> None:
        self.receipt_id = receipt_id
        self.commit_status = commit_status
        self.terminal = terminal
        self.outcome_class = outcome_class
        self.ascension = ascension
        self.combat = combat
        self.reward = reward
        self.hp_target = hp_target
        self.episode_id = episode_id
        self.step_index = step_index
        self.next_flags = next_flags

    @classmethod
    def unpack_from(cls, data: bytes | bytearray | memoryview,
                    offset: int = 0) -> CommitAckView:
        """Decode at ``offset`` without copying the receive buffer."""
        if offset < 0 or len(data) - offset < COMMIT_ACK_BYTES:
            available = max(0, len(data) - offset)
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_length",
                f"CommitAck needs {COMMIT_ACK_BYTES} bytes, got {available}")
        (receipt_id, status, terminal, outcome_class, ascension, combat,
         reserved_u16, reward, hp_target, episode_id, step_index, next_flags,
         reserved_u32) = COMMIT_ACK_STRUCT.unpack_from(data, offset)
        if reserved_u16 != 0 or reserved_u32 != 0:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_reserved",
                "CommitAck reserved fields must be zero")
        if status not in (DirectReceiptStatus.Delivered,
                          DirectReceiptStatus.NotStarted,
                          DirectReceiptStatus.Unknown,
                          DirectReceiptStatus.EnvCrash):
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_status", f"unknown commit status {status!r}")
        if terminal > 1 or combat > 1:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_flag", "terminal/combat must be 0 or 1")
        if next_flags & ~COMMIT_ACK_NEXT_FLAGS_MASK:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_next_flags",
                f"unsupported next_flags bits {next_flags:#x}")
        for name, value in (("reward", reward), ("hp_target", hp_target)):
            if not math.isfinite(value):
                raise Dhr1ProtocolError(
                    f"dhr1_commit_ack_{name}", f"{name} must be finite")
        return cls(receipt_id=receipt_id, commit_status=status,
                   terminal=bool(terminal), outcome_class=outcome_class,
                   ascension=ascension, combat=bool(combat), reward=reward,
                   hp_target=hp_target, episode_id=episode_id,
                   step_index=step_index, next_flags=next_flags)


def _check_detail(detail: str, max_detail_bytes: int) -> bytes:
    if not isinstance(detail, str):
        raise TypeError("DHR1 detail must be a string")
    payload = detail.encode("utf-8")
    if len(payload) > max_detail_bytes:
        raise Dhr1ProtocolError(
            "dhr1_detail_oversized",
            f"detail is {len(payload)} bytes, limit is {max_detail_bytes}")
    return payload


def encode_request(frame: bytes | bytearray | memoryview, snapshot_id: int,
                   control_token: int, *, flags: int = 0,
                   max_frame_bytes: int = MAX_FRAME_BYTES) -> bytes:
    """Encode one request header plus the exact P1v3 row bytes."""
    raw = bytes(frame)
    if not raw:
        raise Dhr1ProtocolError("dhr1_empty_frame", "a request frame is required")
    if len(raw) > max_frame_bytes:
        raise Dhr1ProtocolError(
            "dhr1_frame_oversized",
            f"frame is {len(raw)} bytes, limit is {max_frame_bytes}")
    if type(snapshot_id) is not int or not 0 <= snapshot_id < 1 << 64:
        raise Dhr1ProtocolError("dhr1_snapshot_id", "snapshot id must be a uint64")
    if type(control_token) is not int or not 0 <= control_token < 1 << 64:
        raise Dhr1ProtocolError("dhr1_control_token", "control token must be a uint64")
    if type(flags) is not int or not 0 <= flags < 1 << 16:
        raise Dhr1ProtocolError("dhr1_flags", "flags must be a uint16")
    header = REQUEST_HEADER.pack(MAGIC, VERSION, flags, len(raw), snapshot_id,
                                 control_token, 0)
    return header + raw


def encode_commit_ack_request(ack: CommitAckPayload, next_snapshot_id: int = 0,
                              control_token: int = 0) -> bytes:
    """Frame one CommitAck request: 32-byte header + exact 48-byte payload.

    The request header's ``snapshot_id`` is the *successor* snapshot id and its
    ``frame_len`` is exactly :data:`COMMIT_ACK_BYTES`.
    """
    if not isinstance(ack, CommitAckPayload):
        raise TypeError("DHR1 commit ack must be a CommitAckPayload")
    return encode_request(ack.pack(), next_snapshot_id, control_token,
                          flags=DHR1_MSG_COMMIT_ACK)


def read_commit_ack(request: Dhr1Request) -> CommitAckPayload:
    """Decode a CommitAck request (server side); Decide requests are refused."""
    if not isinstance(request, Dhr1Request):
        raise TypeError("DHR1 request is required")
    return CommitAckPayload.from_request(request)


def decode_commit_ack(data: bytes | bytearray | memoryview) -> CommitAckPayload:
    """Decode the bare 48-byte CommitAck payload."""
    return CommitAckPayload.unpack(data)


def decode_request_header(header: bytes | bytearray | memoryview, *,
                          max_frame_bytes: int = MAX_FRAME_BYTES) -> Dhr1RequestHeader:
    if len(header) != REQUEST_HEADER_BYTES:
        raise Dhr1ProtocolError(
            "dhr1_truncated",
            f"request header needs {REQUEST_HEADER_BYTES} bytes, got {len(header)}")
    magic, version, flags, frame_len, snapshot_id, control_token, reserved = (
        REQUEST_HEADER.unpack(bytes(header)))
    if magic != MAGIC:
        raise Dhr1ProtocolError("dhr1_magic", "not a DHR1 request")
    if version != VERSION:
        raise Dhr1ProtocolError("dhr1_version", f"unsupported request version {version}")
    if reserved != 0:
        raise Dhr1ProtocolError("dhr1_reserved", "request reserved field must be zero")
    if frame_len == 0:
        raise Dhr1ProtocolError("dhr1_empty_frame", "frame length must be positive")
    if frame_len > max_frame_bytes:
        raise Dhr1ProtocolError(
            "dhr1_frame_oversized",
            f"frame is {frame_len} bytes, limit is {max_frame_bytes}")
    return Dhr1RequestHeader(flags=flags, frame_len=frame_len, snapshot_id=snapshot_id,
                             control_token=control_token)


def decode_request(data: bytes | bytearray | memoryview, *,
                   max_frame_bytes: int = MAX_FRAME_BYTES) -> Dhr1Request:
    """Decode one complete request from an in-memory buffer."""
    raw = bytes(data)
    header = decode_request_header(raw[:REQUEST_HEADER_BYTES],
                                   max_frame_bytes=max_frame_bytes)
    if len(raw) != REQUEST_HEADER_BYTES + header.frame_len:
        raise Dhr1ProtocolError(
            "dhr1_length",
            f"request is {len(raw)} bytes, header says "
            f"{REQUEST_HEADER_BYTES + header.frame_len}")
    return Dhr1Request(header=header,
                       frame=memoryview(raw[REQUEST_HEADER_BYTES:]).toreadonly())


def encode_response(status: DirectReceiptStatus | int, action_index: int, receipt_id: int,
                    detail: str = "", *,
                    max_detail_bytes: int = MAX_DETAIL_BYTES) -> bytes:
    """Encode one response header plus optional UTF-8 detail bytes."""
    receipt_status = _as_status(status)
    if type(action_index) is not int or not 0 <= action_index < 1 << 16:
        raise Dhr1ProtocolError("dhr1_action_index", "action index must be a uint16")
    if type(receipt_id) is not int or not 0 <= receipt_id < 1 << 64:
        raise Dhr1ProtocolError("dhr1_receipt_id", "receipt id must be a uint64")
    payload = _check_detail(detail, max_detail_bytes)
    header = RESPONSE_HEADER.pack(MAGIC, VERSION, int(receipt_status), 0, action_index, 0,
                                  receipt_id, len(payload))
    return header + payload


def decode_response_header(header: bytes | bytearray | memoryview, *,
                           max_detail_bytes: int = MAX_DETAIL_BYTES,
                           ) -> tuple[DirectReceiptStatus, int, int, int]:
    """Return ``(status, action_index, receipt_id, detail_len)``."""
    if len(header) != RESPONSE_HEADER_BYTES:
        raise Dhr1ProtocolError(
            "dhr1_truncated",
            f"response header needs {RESPONSE_HEADER_BYTES} bytes, got {len(header)}")
    magic, version, status_byte, reserved, action_index, reserved2, receipt_id, detail_len = (
        RESPONSE_HEADER.unpack(bytes(header)))
    if magic != MAGIC:
        raise Dhr1ProtocolError("dhr1_magic", "not a DHR1 response")
    if version != VERSION:
        raise Dhr1ProtocolError("dhr1_version", f"unsupported response version {version}")
    if reserved != 0 or reserved2 != 0:
        raise Dhr1ProtocolError("dhr1_reserved", "response reserved fields must be zero")
    status = _as_status(status_byte)
    if detail_len > max_detail_bytes:
        raise Dhr1ProtocolError(
            "dhr1_detail_oversized",
            f"detail is {detail_len} bytes, limit is {max_detail_bytes}")
    return status, action_index, receipt_id, detail_len


def decode_response(data: bytes | bytearray | memoryview, *,
                    max_detail_bytes: int = MAX_DETAIL_BYTES) -> Dhr1Receipt:
    """Decode one complete response from an in-memory buffer."""
    raw = bytes(data)
    status, action_index, receipt_id, detail_len = decode_response_header(
        raw[:RESPONSE_HEADER_BYTES], max_detail_bytes=max_detail_bytes)
    if len(raw) != RESPONSE_HEADER_BYTES + detail_len:
        raise Dhr1ProtocolError(
            "dhr1_length",
            f"response is {len(raw)} bytes, header says "
            f"{RESPONSE_HEADER_BYTES + detail_len}")
    try:
        detail = raw[RESPONSE_HEADER_BYTES:].decode("utf-8")
    except UnicodeDecodeError as error:
        raise Dhr1ProtocolError("dhr1_detail_utf8", "detail is not UTF-8") from error
    return Dhr1Receipt(status=status, action_index=action_index, receipt_id=receipt_id,
                       detail=detail)


# ---------------------------------------------------------------------------
# synchronous streams


def _read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise Dhr1ProtocolError(
                "dhr1_truncated",
                f"stream ended with {remaining} of {size} bytes still required")
        chunks.append(bytes(chunk))
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_exact_or_eof(stream: Any, size: int) -> bytes | None:
    first = stream.read(size)
    if not first:
        return None
    chunks = [bytes(first)]
    remaining = size - len(first)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise Dhr1ProtocolError(
                "dhr1_truncated",
                f"stream ended with {remaining} of {size} header bytes still required")
        chunks.append(bytes(chunk))
        remaining -= len(chunk)
    return b"".join(chunks)


def read_request(stream: Any, *,
                 max_frame_bytes: int = MAX_FRAME_BYTES) -> Dhr1Request | None:
    """Read one request; ``None`` on a clean EOF at a request boundary."""
    header_bytes = _read_exact_or_eof(stream, REQUEST_HEADER_BYTES)
    if header_bytes is None:
        return None
    header = decode_request_header(header_bytes, max_frame_bytes=max_frame_bytes)
    frame = _read_exact(stream, header.frame_len)
    return Dhr1Request(header=header, frame=memoryview(frame).toreadonly())


def write_request(stream: Any, frame: bytes | bytearray | memoryview, snapshot_id: int,
                  control_token: int, *, flags: int = 0,
                  max_frame_bytes: int = MAX_FRAME_BYTES) -> int:
    payload = encode_request(frame, snapshot_id, control_token, flags=flags,
                             max_frame_bytes=max_frame_bytes)
    stream.write(payload)
    flush = getattr(stream, "flush", None)
    if flush is not None:
        flush()
    return len(payload)


def read_response(stream: Any, *,
                  max_detail_bytes: int = MAX_DETAIL_BYTES) -> Dhr1Receipt:
    header_bytes = _read_exact(stream, RESPONSE_HEADER_BYTES)
    status, action_index, receipt_id, detail_len = decode_response_header(
        header_bytes, max_detail_bytes=max_detail_bytes)
    detail = ""
    if detail_len:
        try:
            detail = _read_exact(stream, detail_len).decode("utf-8")
        except UnicodeDecodeError as error:
            raise Dhr1ProtocolError("dhr1_detail_utf8", "detail is not UTF-8") from error
    return Dhr1Receipt(status=status, action_index=action_index, receipt_id=receipt_id,
                       detail=detail)


def write_response(stream: Any, status: DirectReceiptStatus | int, action_index: int,
                   receipt_id: int, detail: str = "", *,
                   max_detail_bytes: int = MAX_DETAIL_BYTES) -> int:
    payload = encode_response(status, action_index, receipt_id, detail,
                              max_detail_bytes=max_detail_bytes)
    stream.write(payload)
    flush = getattr(stream, "flush", None)
    if flush is not None:
        flush()
    return len(payload)


# ---------------------------------------------------------------------------
# asyncio streams


async def async_read_request(reader: asyncio.StreamReader, *,
                             max_frame_bytes: int = MAX_FRAME_BYTES
                             ) -> Dhr1Request | None:
    """Read one request from an ``asyncio`` stream; ``None`` on a clean EOF."""
    try:
        header_bytes = await reader.readexactly(REQUEST_HEADER_BYTES)
    except asyncio.IncompleteReadError as error:
        if not error.partial:
            return None
        raise Dhr1ProtocolError(
            "dhr1_truncated",
            f"stream ended with {len(error.partial)} of "
            f"{REQUEST_HEADER_BYTES} header bytes") from error
    header = decode_request_header(header_bytes, max_frame_bytes=max_frame_bytes)
    try:
        frame = await reader.readexactly(header.frame_len)
    except asyncio.IncompleteReadError as error:
        raise Dhr1ProtocolError(
            "dhr1_truncated",
            f"stream ended with {len(error.partial)} of {header.frame_len} frame "
            "bytes") from error
    return Dhr1Request(header=header, frame=memoryview(frame).toreadonly())


async def async_write_request(writer: asyncio.StreamWriter,
                              frame: bytes | bytearray | memoryview, snapshot_id: int,
                              control_token: int, *, flags: int = 0,
                              max_frame_bytes: int = MAX_FRAME_BYTES) -> int:
    payload = encode_request(frame, snapshot_id, control_token, flags=flags,
                             max_frame_bytes=max_frame_bytes)
    writer.write(payload)
    await writer.drain()
    return len(payload)


async def async_read_response(reader: asyncio.StreamReader, *,
                              max_detail_bytes: int = MAX_DETAIL_BYTES
                              ) -> Dhr1Receipt:
    try:
        header_bytes = await reader.readexactly(RESPONSE_HEADER_BYTES)
    except asyncio.IncompleteReadError as error:
        raise Dhr1ProtocolError(
            "dhr1_truncated",
            f"stream ended with {len(error.partial)} of "
            f"{RESPONSE_HEADER_BYTES} response header bytes") from error
    status, action_index, receipt_id, detail_len = decode_response_header(
        header_bytes, max_detail_bytes=max_detail_bytes)
    detail = ""
    if detail_len:
        try:
            detail_bytes = await reader.readexactly(detail_len)
        except asyncio.IncompleteReadError as error:
            raise Dhr1ProtocolError(
                "dhr1_truncated",
                f"stream ended with {len(error.partial)} of {detail_len} detail "
                "bytes") from error
        try:
            detail = detail_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise Dhr1ProtocolError("dhr1_detail_utf8", "detail is not UTF-8") from error
    return Dhr1Receipt(status=status, action_index=action_index, receipt_id=receipt_id,
                       detail=detail)


async def async_write_response(writer: asyncio.StreamWriter,
                               status: DirectReceiptStatus | int, action_index: int,
                               receipt_id: int, detail: str = "", *,
                               max_detail_bytes: int = MAX_DETAIL_BYTES) -> int:
    payload = encode_response(status, action_index, receipt_id, detail,
                              max_detail_bytes=max_detail_bytes)
    writer.write(payload)
    await writer.drain()
    return len(payload)


# ---------------------------------------------------------------------------
# Unix-domain server / client


Dhr1Handler = Callable[[Dhr1Request], Dhr1Receipt | Awaitable[Dhr1Receipt]]


def _validate_server_request(request: Dhr1Request) -> None:
    """Dispatch by ``flags & 0x0003`` before the handler ever sees the request."""
    message = request.message_type
    if message == DHR1_MSG_DECIDE:
        return
    if message == DHR1_MSG_COMMIT_ACK:
        if request.header.frame_len != COMMIT_ACK_BYTES:
            raise Dhr1ProtocolError(
                "dhr1_commit_ack_length",
                f"CommitAck frame_len {request.header.frame_len} != "
                f"{COMMIT_ACK_BYTES}")
        # Decode once at the server boundary so a malformed payload (reserved
        # bytes, non-finite reward, bad status) never reaches any handler.
        CommitAckPayload.unpack(request.frame)
        return
    raise Dhr1ProtocolError(
        "dhr1_flags", f"unsupported DHR1 message flags {request.header.flags:#06x}")


class _Dhr1ProtocolConnection(asyncio.Protocol):
    """Zero-coroutine DHR1 connection for the inference hot path."""

    def __init__(self, server: _Dhr1ProtocolServer, connection_id: int) -> None:
        self.server = server
        self.connection_id = connection_id
        self.transport: asyncio.Transport | None = None
        self._buffer = bytearray()
        self._decide_in_flight = False
        self._closed = False
        self._paused = False
        self._reject = False
        # First-byte clock of the oldest byte currently buffered.  It is only
        # read when closed-loop timing is enabled.
        self._buffer_started_ns = 0
        # Same-connection timeline state, updated only on the event-loop
        # thread.  Zero means "not observed", never "zero latency".
        self._dhr1_timing_control_token: int | None = None
        self._clear_timing_edges()

    def _clear_timing_edges(self) -> None:
        self._dhr1_timing_terminal = False
        self._dhr1_timing_last_decide_write_ns = 0
        self._dhr1_timing_last_decide_receipt = -1
        self._dhr1_timing_last_commit_ack_ns = 0
        self._dhr1_timing_last_commit_ack_receipt = -1
        self._dhr1_timing_last_commit_ack_reply_ns = 0

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]
        if getattr(self, "_reject", False):
            transport.close()
            return
        _tcp_nodelay(transport.get_extra_info("socket"))
        transport.set_write_buffer_limits(high=1 << 20, low=1 << 16)

    def pause_writing(self) -> None:
        self._paused = True

    def resume_writing(self) -> None:
        self._paused = False
        self._parse()

    def data_received(self, data: bytes) -> None:
        if self._closed:
            return
        timing = self.server.timing
        chunk_ns = time.perf_counter_ns() if timing.enabled else 0
        prior_len = len(self._buffer)
        if timing.enabled and prior_len == 0 and data:
            self._buffer_started_ns = chunk_ns
        self._buffer += data
        if not self._paused:
            self._parse(chunk_ns=chunk_ns, prior_len=prior_len)

    def _protocol_error(self, error: BaseException) -> None:
        if self._closed:
            return
        detail = str(error)[:4096]
        self._send(DirectReceiptStatus.EnvCrash, 0, 0, detail)
        self._close()

    def _parse(self, *, chunk_ns: int = 0, prior_len: int = 0) -> None:
        buf = self._buffer
        offset = 0
        timing = self.server.timing
        try:
            while len(buf) - offset >= REQUEST_HEADER_BYTES:
                frame_start = offset
                magic, version, flags, frame_len, snapshot_id, control_token, reserved = (
                    REQUEST_HEADER.unpack_from(buf, offset))
                if magic != MAGIC:
                    raise Dhr1ProtocolError("dhr1_magic", "not a DHR1 request")
                if version != VERSION:
                    raise Dhr1ProtocolError(
                        "dhr1_version", f"unsupported DHR1 version {version}")
                # Byte-for-byte parity with ``decode_request_header``: a
                # non-zero reserved field or an empty frame is refused here too,
                # not only on the stream path.
                if reserved != 0:
                    raise Dhr1ProtocolError(
                        "dhr1_reserved", "request reserved field must be zero")
                if frame_len == 0:
                    raise Dhr1ProtocolError(
                        "dhr1_empty_frame", "frame length must be positive")
                if frame_len > self.server.max_frame_bytes:
                    raise Dhr1ProtocolError(
                        "dhr1_frame_oversized",
                        f"frame is {frame_len} bytes, limit is "
                        f"{self.server.max_frame_bytes}")
                message = flags & DHR1_MSG_FLAGS_MASK
                if message == DHR1_MSG_DECIDE:
                    if len(buf) - offset < REQUEST_HEADER_BYTES + frame_len:
                        break
                    frame = bytes(buf[offset + REQUEST_HEADER_BYTES:
                                      offset + REQUEST_HEADER_BYTES + frame_len])
                    offset += REQUEST_HEADER_BYTES + frame_len
                    self.server.stats["requests"] += 1
                    self.server.stats["decisions"] += 1
                    if self._decide_in_flight:
                        raise Dhr1ProtocolError(
                            "dhr1_pipeline", "only one in-flight Decide per connection")
                    self._decide_in_flight = True
                    sample: Dhr1TimingSample | None = None
                    if timing.enabled:
                        # The frame's first byte is either in this received
                        # chunk (frame_start >= prior_len) or in an older,
                        # still-buffered chunk.
                        if chunk_ns and frame_start >= prior_len:
                            first_byte_ns = chunk_ns
                        else:
                            first_byte_ns = self._buffer_started_ns or chunk_ns
                        frame_ns = time.perf_counter_ns()
                        timing.observe_decide(self, frame_ns, int(control_token))
                        self._clear_timing_edges()
                        sample = timing.begin_decide(
                            self.connection_id, first_byte_ns, frame_ns)
                    try:
                        if sample is None:
                            self.server.handler.dhr1_fast_decide(
                                frame, snapshot_id=int(snapshot_id),
                                control_token=int(control_token),
                                connection_id=self.connection_id, responder=self)
                        else:
                            self.server.handler.dhr1_fast_decide(
                                frame, snapshot_id=int(snapshot_id),
                                control_token=int(control_token),
                                connection_id=self.connection_id, responder=self,
                                timing=sample)
                    except Exception as error:  # noqa: BLE001 - fail closed
                        timing.drop(sample, "handler_exception")
                        if hasattr(error, "fatal"):
                            self._decide_in_flight = False
                            status = (DirectReceiptStatus.EnvCrash
                                      if bool(error.fatal)
                                      else DirectReceiptStatus.NotStarted)
                            self._send(status, 0, 0, str(error)[:4096])
                            continue
                        self.server.stats["handler_errors"] += 1
                        self._decide_in_flight = False
                        self._send(
                            DirectReceiptStatus.EnvCrash, 0, 0,
                            f"handler_failed:{type(error).__name__}:"
                            f"{str(error)[:512]}")
                elif message == DHR1_MSG_COMMIT_ACK:
                    if frame_len != COMMIT_ACK_BYTES:
                        raise Dhr1ProtocolError(
                            "dhr1_commit_ack_length",
                            f"CommitAck frame_len {frame_len} != {COMMIT_ACK_BYTES}")
                    if len(buf) - offset < REQUEST_HEADER_BYTES + frame_len:
                        break
                    ack_offset = offset + REQUEST_HEADER_BYTES
                    offset += REQUEST_HEADER_BYTES + frame_len
                    self.server.stats["requests"] += 1
                    self.server.stats["commit_acks"] += 1
                    try:
                        ack = CommitAckView.unpack_from(buf, ack_offset)
                    except Dhr1ProtocolError as error:
                        self.server.stats["handler_errors"] += 1
                        self._send(
                            DirectReceiptStatus.EnvCrash, 0, 0,
                            f"commit_ack_failed:Dhr1ProtocolError:{str(error)[:512]}",
                            reply_to_decide=False)
                        continue
                    if timing.enabled:
                        timing.observe_commit(self, ack.receipt_id,
                                              time.perf_counter_ns(),
                                              terminal=ack.terminal)
                    self._commit(ack, int(snapshot_id), int(control_token))
                else:
                    raise Dhr1ProtocolError(
                        "dhr1_flags",
                        f"unsupported DHR1 message flags {flags:#06x}")
        except Dhr1ProtocolError as error:
            self.server.stats["protocol_errors"] += 1
            self._protocol_error(error)
            return
        if offset:
            del buf[:offset]
            if not buf:
                self._buffer_started_ns = 0
            elif chunk_ns:
                # Bytes after a completed frame in this chunk start in this
                # chunk; the older first-byte clock no longer applies.
                self._buffer_started_ns = chunk_ns

    def _commit(self, ack: CommitAckView, next_snapshot_id: int,
                control_token: int) -> None:
        try:
            self.server.handler.dhr1_fast_commit(
                ack, next_snapshot_id=next_snapshot_id,
                control_token=control_token,
                connection_id=self.connection_id)
        except Exception as error:  # noqa: BLE001 - malformed ack is a typed refusal
            if not hasattr(error, "fatal"):
                self.server.stats["handler_errors"] += 1
            status = (DirectReceiptStatus.EnvCrash if bool(
                getattr(error, "fatal", True)) else DirectReceiptStatus.NotStarted)
            detail = (str(error)[:4096] if hasattr(error, "fatal")
                      else f"commit_ack_failed:{type(error).__name__}:"
                           f"{str(error)[:512]}")
            self._send(status, 0, ack.receipt_id, detail, reply_to_decide=False)
            return
        self._send(DirectReceiptStatus.Delivered, 0, ack.receipt_id, "",
                   reply_to_decide=False)

    def _send(self, status: DirectReceiptStatus | int, action_index: int,
              receipt_id: int, detail: str, *, reply_to_decide: bool = True,
              timing: Dhr1TimingSample | None = None, callback_ns: int = 0) -> None:
        loop_ns = (callback_ns or time.perf_counter_ns()) if timing is not None else 0
        if reply_to_decide:
            # Only a Decide reply releases the one-in-flight-Decide guard; a
            # CommitAck reply must leave the next Decide blocked until its own
            # response arrives.
            self._decide_in_flight = False
        transport = self.transport
        if self._closed or transport is None or transport.is_closing():
            self.server.timing.drop(timing, "no_transport")
            return
        if timing is not None:
            timing.loop_ns = loop_ns
        if (detail == "" and type(action_index) is int and 0 <= action_index < 1 << 16
                and type(receipt_id) is int and 0 <= receipt_id < 1 << 64
                and type(status) is int and 1 <= status <= 4):
            # The entire successful Decide/CommitAck reply path: no enum
            # construction, no UTF-8 detail encode and no range re-validation.
            payload = RESPONSE_HEADER.pack(
                MAGIC, VERSION, status, 0, action_index, 0, receipt_id, 0)
        else:
            try:
                payload = encode_response(status, action_index, receipt_id, detail)
            except Dhr1ProtocolError:
                payload = encode_response(status, 0, 0, "")
        if timing is not None:
            timing.write_enter_ns = time.perf_counter_ns()
        transport.write(payload)
        if not self.server.timing.enabled:
            return
        write_return_ns = time.perf_counter_ns()
        buffer_bytes = -1
        if timing is not None:
            # A diagnostic failure cannot interrupt the remaining batch replies.
            with contextlib.suppress(Exception):
                buffer_bytes = transport.get_write_buffer_size()
        delivered = int(status) == int(DirectReceiptStatus.Delivered)
        if timing is not None:
            timing.write_return_ns = write_return_ns
            timing.write_buffer_bytes = buffer_bytes
        if delivered:
            if reply_to_decide:
                self.server.timing.note_decide_reply(
                    self, receipt_id, write_return_ns)
            else:
                self.server.timing.note_commit_reply(
                    self, receipt_id, write_return_ns)
        self.server.timing.record_reply(
            timing, receipt_id=receipt_id, write_ns=write_return_ns,
            buffer_bytes=buffer_bytes, delivered=delivered)

    def _close(self) -> None:
        self._closed = True
        if self.transport is not None:
            self.transport.close()

    def connection_lost(self, exc: BaseException | None) -> None:
        self._closed = True
        self.server._connections.discard(self)


class _Dhr1ProtocolServer:
    """``asyncio.Protocol`` listener used by the RL6 inference service.

    It parses the byte-exact 32-byte request header and writes the 24-byte
    response directly from ``data_received``.  There is no ``StreamReader``,
    no per-request coroutine and no executor hop; the runtime hands a whole
    forward batch of receipts back with one ``call_soon_threadsafe``.
    """

    def __init__(self, handler: Any, stats: dict[str, int], *,
                 max_frame_bytes: int, max_connections: int,
                 backlog: int = 128, reuse_port: bool = False,
                 timing_sample_every: int = 0) -> None:
        self.handler = handler
        self.stats = stats
        self.max_frame_bytes = max_frame_bytes
        self.max_connections = max_connections
        self.backlog = backlog
        self.reuse_port = bool(reuse_port)
        self.timing = Dhr1TimingRecorder(timing_sample_every)
        self._connections: set[_Dhr1ProtocolConnection] = set()
        self._server: asyncio.AbstractServer | None = None
        self._next_connection_id = 0
        self._loop: asyncio.AbstractEventLoop | None = None

    async def open(self, host: str, port: int, **kwargs: Any) -> asyncio.AbstractServer:
        self._loop = asyncio.get_running_loop()
        self.handler.dhr1_fast_attach(self._loop, self._deliver)
        if self.timing.enabled:
            setter = getattr(self.handler, "dhr1_enable_timing", None)
            if callable(setter):
                setter()
        options: dict[str, Any] = {
            "backlog": max(int(self.backlog), min(int(self.max_connections), 4096))}
        if self.reuse_port:
            options["reuse_port"] = True
        options.update(kwargs)
        self._server = await self._loop.create_server(
            self._factory, host, port, **options)
        return self._server

    def _factory(self) -> _Dhr1ProtocolConnection:
        self._next_connection_id += 1
        connection_id = self._next_connection_id
        connection = _Dhr1ProtocolConnection(self, connection_id)
        if len(self._connections) >= self.max_connections:
            connection._reject = True
            return connection
        self._connections.add(connection)
        self.stats["connections"] += 1
        self.stats["connection_id_max"] = connection_id
        return connection

    def timing_snapshot(self) -> dict[str, Any]:
        """The final timing report for direct protocol-server users."""
        return self.timing.snapshot()

    def reset_timing(self) -> None:
        """Drop warmup measurements when benchmark clients are all idle."""
        self.timing.reset()
        for connection in self._connections:
            connection._clear_timing_edges()
            connection._dhr1_timing_control_token = None

    def _deliver(self, deliveries: list[tuple[Any, ...]]) -> None:
        callback_ns = time.perf_counter_ns() if self.timing.enabled else 0
        for delivery in deliveries:
            if len(delivery) == 5:
                responder, status, action_index, receipt_id, detail = delivery
                timing = None
            else:
                responder, status, action_index, receipt_id, detail, timing = delivery
            # ``status`` is already the wire integer produced by the runtime;
            # _send's detail-free path packs it without an Enum round-trip.
            responder._send(status, action_index, receipt_id, detail,
                            timing=timing, callback_ns=callback_ns)

    async def close(self) -> dict[str, int]:
        server = self._server
        if server is not None:
            server.close()
            await server.wait_closed()
        for connection in list(self._connections):
            connection._close()
        self._connections.clear()
        self._server = None
        return dict(self.stats)


class _Dhr1StreamServer:
    """Shared DHR1 connection loop for Unix-domain and TCP listeners.

    ``handler`` receives one validated :class:`Dhr1Request` and returns a
    :class:`Dhr1Receipt` (or an awaitable of one).  A synchronous handler such
    as ``Rl6InferenceRuntime.handle_request`` runs in the default executor by
    default, so one slow inference call never blocks other connections.
    Framing, status dispatch, malformed-request rejection and error replies are
    identical for every transport; only the listen call differs.
    """

    def __init__(self, handler: Dhr1Handler, *,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES,
                 max_connections: int = 256, backlog: int = 128,
                 run_handler_in_thread: bool = True) -> None:
        if not isinstance(handler, Callable):  # type: ignore[arg-type]
            raise TypeError("DHR1 server handler must be callable")
        if type(max_connections) is not int or max_connections <= 0:
            raise ValueError("DHR1 max_connections must be positive")
        self.handler = handler
        self.max_frame_bytes = max_frame_bytes
        self.max_detail_bytes = max_detail_bytes
        self.max_connections = max_connections
        self.backlog = backlog
        self.run_handler_in_thread = bool(run_handler_in_thread)
        self.stats: dict[str, int] = {"requests": 0, "decisions": 0,
                                      "commit_acks": 0, "protocol_errors": 0,
                                      "handler_errors": 0, "connections": 0,
                                      "connection_id_max": 0}
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task[Any]] = set()
        self._semaphore = asyncio.Semaphore(max_connections)
        self._next_connection_id = 0
        self._closed = False
        self._started = False

    async def _open(self) -> asyncio.AbstractServer:
        raise NotImplementedError

    @property
    def listen_backlog(self) -> int:
        """The kernel accept queue, at least one slot per allowed client.

        A 416-worker Friday run connects in a burst; keeping the default
        ``backlog=128`` would let the accept queue overflow before the event
        loop can drain it.  ``max_connections`` may be 512+ and is the useful
        upper bound here.
        """
        return max(int(self.backlog), min(int(self.max_connections), 4096))

    async def _cleanup(self) -> None:
        """Transport-specific teardown (a Unix listener unlinks its path)."""

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await self._open()
        self._closed = False
        self._started = True

    async def serve_forever(self) -> None:
        if self._server is None:
            raise RuntimeError("DHR1 server is not started")
        await self._server.serve_forever()

    async def _client(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        self.stats["connections"] += 1
        # Server-local identity, never a wire field: 1, 2, 3, ... in accept
        # order.  It is attached to every request on this connection so a
        # worker-local ``episode_id=1`` cannot collide with another worker.
        self._next_connection_id += 1
        connection_id = self._next_connection_id
        self.stats["connection_id_max"] = connection_id
        peer_socket = writer.get_extra_info("socket")
        if peer_socket is not None:
            with contextlib.suppress(AttributeError, OSError):
                if getattr(peer_socket, "family", None) in (socket.AF_INET,
                                                             socket.AF_INET6):
                    peer_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            async with self._semaphore:
                while not self._closed:
                    try:
                        request = await async_read_request(
                            reader, max_frame_bytes=self.max_frame_bytes)
                    except Dhr1ProtocolError as error:
                        self.stats["protocol_errors"] += 1
                        await self._reply(writer, DirectReceiptStatus.EnvCrash, 0, 0,
                                          f"{error.code}: {error.detail}".strip(": "))
                        return
                    if request is None:
                        return
                    if request.connection_id != connection_id:
                        request = replace(request, connection_id=connection_id)
                    self.stats["requests"] += 1
                    try:
                        _validate_server_request(request)
                    except Dhr1ProtocolError as error:
                        self.stats["protocol_errors"] += 1
                        await self._reply(writer, DirectReceiptStatus.EnvCrash, 0, 0,
                                          f"{error.code}: {error.detail}".strip(": "))
                        return
                    if request.is_commit_ack:
                        self.stats["commit_acks"] += 1
                    else:
                        self.stats["decisions"] += 1
                    try:
                        receipt = await self._call_handler(request)
                    except Exception as error:  # noqa: BLE001 - fail closed per request
                        self.stats["handler_errors"] += 1
                        await self._reply(
                            writer, DirectReceiptStatus.EnvCrash, 0, 0,
                            f"handler_failed:{type(error).__name__}:{str(error)[:512]}")
                        return
                    await self._reply(writer, receipt.status, receipt.action_index,
                                      receipt.receipt_id, receipt.detail)
        except (ConnectionError, OSError, asyncio.IncompleteReadError):
            pass
        finally:
            if task is not None:
                self._connections.discard(task)
            writer.close()
            with contextlib.suppress(ConnectionError, OSError):
                await writer.wait_closed()

    async def _call_handler(self, request: Dhr1Request) -> Dhr1Receipt:
        if inspect.iscoroutinefunction(self.handler):
            result = await self.handler(request)  # type: ignore[misc]
        elif self.run_handler_in_thread:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, self.handler, request)
        else:
            result = self.handler(request)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, Dhr1Receipt):
            raise TypeError("DHR1 handler must return a Dhr1Receipt")
        return result

    async def _reply(self, writer: asyncio.StreamWriter, status: DirectReceiptStatus | int,
                     action_index: int, receipt_id: int, detail: str) -> None:
        # A diagnostic detail must never make the reply itself unframeable.
        safe = detail[:4096]
        try:
            await async_write_response(writer, status, action_index, receipt_id, safe,
                                       max_detail_bytes=self.max_detail_bytes)
        except Dhr1ProtocolError:
            await async_write_response(writer, status, action_index, receipt_id, "",
                                       max_detail_bytes=self.max_detail_bytes)

    async def close(self) -> dict[str, int]:
        if self._closed:
            return dict(self.stats)
        self._closed = True
        server = self._server
        if server is not None:
            server.close()
            await server.wait_closed()
        for task in list(self._connections):
            task.cancel()
        if self._connections:
            await asyncio.gather(*self._connections, return_exceptions=True)
        await self._cleanup()
        self._started = False
        self._server = None
        return dict(self.stats)


class Dhr1UnixServer(_Dhr1StreamServer):
    """A small Unix-socket DHR1 server (the default local transport)."""

    def __init__(self, socket_path: str | os.PathLike[str], handler: Dhr1Handler, *,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES,
                 max_connections: int = 256, backlog: int = 128,
                 run_handler_in_thread: bool = True) -> None:
        super().__init__(
            handler, max_frame_bytes=max_frame_bytes,
            max_detail_bytes=max_detail_bytes, max_connections=max_connections,
            backlog=backlog, run_handler_in_thread=run_handler_in_thread)
        self.socket_path = Path(socket_path)

    @property
    def endpoint(self) -> Dhr1Endpoint:
        return Dhr1Endpoint(scheme="unix", raw=str(self.socket_path),
                            path=self.socket_path)

    async def _open(self) -> asyncio.AbstractServer:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            if self.socket_path.exists():
                self.socket_path.unlink()
        return await asyncio.start_unix_server(
            self._client, path=str(self.socket_path), backlog=self.listen_backlog)

    async def _cleanup(self) -> None:
        if self._started and self.socket_path.exists():
            with contextlib.suppress(OSError):
                self.socket_path.unlink()

    async def __aenter__(self) -> Dhr1UnixServer:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


class Dhr1TcpServer(_Dhr1StreamServer):
    """A native cross-node TCP DHR1 server (no proxy, no local socket).

    Accepts either ``Dhr1TcpServer(host, port, handler)``,
    ``Dhr1TcpServer("tcp://host:port", handler)`` or the keyword form
    ``Dhr1TcpServer(host, port, handler=...)``.  ``port=0`` binds an ephemeral
    port; ``bound_port`` then names the real one.  Every accepted connection
    gets ``TCP_NODELAY`` and the exact Unix-server framing/validation loop.
    """

    def __init__(self, host: str, port: int = 0,
                 handler: Dhr1Handler | None = None, *,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES,
                 max_connections: int = 256, backlog: int = 128,
                 run_handler_in_thread: bool = True,
                 use_protocol: bool = True,
                 reuse_port: bool = False,
                 timing_sample_every: int = 0) -> None:
        if handler is None and callable(port):
            handler = port  # Dhr1TcpServer("tcp://host:port", handler)
            port = 0
        if not isinstance(host, str) or not host:
            raise Dhr1ProtocolError("dhr1_endpoint", "tcp host is required")
        if "://" in host:
            parsed = parse_dhr1_endpoint(host)
            if not parsed.is_tcp:
                raise Dhr1ProtocolError(
                    "dhr1_endpoint", "Dhr1TcpServer needs a tcp:// endpoint")
            if port not in (0, None):
                raise Dhr1ProtocolError(
                    "dhr1_endpoint", "a tcp:// endpoint already carries its port")
            host, port = parsed.host, parsed.port
        if type(port) is not int or not 0 <= port < 1 << 16:
            raise Dhr1ProtocolError("dhr1_endpoint", f"invalid tcp port {port!r}")
        if handler is None:
            raise TypeError("DHR1 server handler must be callable")
        super().__init__(
            handler, max_frame_bytes=max_frame_bytes,
            max_detail_bytes=max_detail_bytes, max_connections=max_connections,
            backlog=backlog, run_handler_in_thread=run_handler_in_thread)
        self.host = host
        self.requested_port = port
        self.bound_port: int | None = None
        owner = getattr(handler, "__self__", None)
        self._fast_owner = (owner if hasattr(owner, "dhr1_fast_decide") else None)
        self._use_protocol = bool(use_protocol and self._fast_owner is not None)
        if type(timing_sample_every) is not int or timing_sample_every < 0:
            raise Dhr1ProtocolError(
                "dhr1_timing_sample_every",
                "timing_sample_every must be a non-negative integer")
        if timing_sample_every and not self._use_protocol:
            raise Dhr1ProtocolError(
                "dhr1_timing_requires_protocol",
                "closed-loop timing needs the asyncio.Protocol TCP hot path")
        self.timing_sample_every = timing_sample_every
        self._protocol_impl: _Dhr1ProtocolServer | None = None
        self.reuse_port = bool(reuse_port)

    @property
    def endpoint(self) -> Dhr1Endpoint:
        return Dhr1Endpoint(scheme="tcp", raw=f"tcp://{self.host}:"
                            f"{self.bound_port or self.requested_port}",
                            host=self.host,
                            port=int(self.bound_port or self.requested_port))

    def timing_snapshot(self) -> dict[str, Any]:
        """The final timing report; call before ``close`` clears the protocol."""
        impl = self._protocol_impl
        if impl is None:
            return {"enabled": False,
                    "reason": "not_started_or_stream_transport"}
        return impl.timing.snapshot()

    def timing_compact(self) -> dict[str, Any]:
        """Cumulative timing counters for the two-second sample series."""
        impl = self._protocol_impl
        if impl is None:
            return {"enabled": False}
        return impl.timing.compact()

    def reset_timing(self) -> None:
        """Drop warmup measurements from the closed-loop timing window."""
        impl = self._protocol_impl
        if impl is not None:
            impl.timing.reset()

    async def _open(self) -> asyncio.AbstractServer:
        if self._use_protocol and self._fast_owner is not None:
            self._protocol_impl = _Dhr1ProtocolServer(
                self._fast_owner, self.stats,
                max_frame_bytes=self.max_frame_bytes,
                max_connections=self.max_connections,
                backlog=self.listen_backlog,
                reuse_port=self.reuse_port,
                timing_sample_every=self.timing_sample_every)
            server = await self._protocol_impl.open(
                self.host, self.requested_port)
            sockets = server.sockets or []
            if sockets:
                self.bound_port = int(sockets[0].getsockname()[1])
            return server
        server = await asyncio.start_server(
            self._client, host=self.host, port=self.requested_port,
            backlog=self.listen_backlog)
        sockets = server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        return server

    async def close(self) -> dict[str, int]:
        if self._protocol_impl is not None:
            self._closed = True
            await self._protocol_impl.close()
            self._protocol_impl = None
            self._server = None
            self._started = False
            return dict(self.stats)
        return await super().close()

    async def __aenter__(self) -> Dhr1TcpServer:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


class _Dhr1SyncClient:
    """Shared synchronous client loop: one request, one 24-byte response."""

    def __init__(self, *, timeout_s: float = 5.0,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES) -> None:
        if timeout_s <= 0:
            raise ValueError("DHR1 client timeout must be positive")
        self.timeout_s = float(timeout_s)
        self.max_frame_bytes = max_frame_bytes
        self.max_detail_bytes = max_detail_bytes
        self._socket: socket.socket | None = None
        self._reader: Any = None
        self.request_count = 0

    def _connect_socket(self) -> socket.socket:
        raise NotImplementedError

    def connect(self) -> None:
        if self._socket is not None:
            return
        sock = self._connect_socket()
        sock.settimeout(self.timeout_s)
        self._socket = sock
        self._reader = sock.makefile("rb", buffering=0)

    def exchange(self, frame: bytes | bytearray | memoryview, snapshot_id: int,
                 control_token: int, *, flags: int = 0) -> Dhr1Receipt:
        if not frame:
            raise Dhr1ProtocolError("dhr1_empty_frame", "a request frame is required")
        self.connect()
        assert self._socket is not None and self._reader is not None
        payload = encode_request(frame, snapshot_id, control_token, flags=flags,
                                 max_frame_bytes=self.max_frame_bytes)
        self._socket.sendall(payload)
        try:
            receipt = read_response(self._reader, max_detail_bytes=self.max_detail_bytes)
        except Dhr1ProtocolError:
            self.close()
            raise
        self.request_count += 1
        return receipt

    def send_commit_ack(self, ack: CommitAckPayload, *,
                        next_snapshot_id: int = 0,
                        control_token: int = 0) -> Dhr1Receipt:
        """Send one CommitAck request and read its standard DHR1 response."""
        if not isinstance(ack, CommitAckPayload):
            raise TypeError("DHR1 commit ack must be a CommitAckPayload")
        return self.exchange(ack.pack(), next_snapshot_id, control_token,
                             flags=DHR1_MSG_COMMIT_ACK)

    @staticmethod
    def read_commit_ack(request: Dhr1Request) -> CommitAckPayload:
        """Symmetric decode helper for a server-side CommitAck request."""
        return read_commit_ack(request)

    def close(self) -> None:
        reader, sock = self._reader, self._socket
        self._reader, self._socket = None, None
        if reader is not None:
            reader.close()
        if sock is not None:
            sock.close()

    def __enter__(self) -> _Dhr1SyncClient:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class Dhr1UnixClient(_Dhr1SyncClient):
    """Synchronous Unix-socket DHR1 client, matching ``DirectBinaryTransport``."""

    def __init__(self, socket_path: str | os.PathLike[str], *,
                 timeout_s: float = 5.0, max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES) -> None:
        super().__init__(timeout_s=timeout_s, max_frame_bytes=max_frame_bytes,
                         max_detail_bytes=max_detail_bytes)
        self.socket_path = Path(socket_path)

    def _connect_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        try:
            sock.connect(str(self.socket_path))
        except BaseException:
            sock.close()
            raise
        return sock

    def __enter__(self) -> Dhr1UnixClient:
        self.connect()
        return self


class Dhr1TcpClient(_Dhr1SyncClient):
    """Synchronous TCP DHR1 client with ``TCP_NODELAY``.

    ``Dhr1TcpClient("host", port)`` and ``Dhr1TcpClient("tcp://host:port")``
    are equivalent; both exchange the exact same bytes as the Unix client.
    """

    def __init__(self, host: str, port: int | None = None, *,
                 timeout_s: float = 5.0, max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES) -> None:
        super().__init__(timeout_s=timeout_s, max_frame_bytes=max_frame_bytes,
                         max_detail_bytes=max_detail_bytes)
        self.host, self.port = _tcp_target(host, port)
        self.endpoint = Dhr1Endpoint(scheme="tcp", raw=f"tcp://{self.host}:"
                                     f"{self.port}", host=self.host, port=self.port)

    def _connect_socket(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port),
                                        timeout=self.timeout_s)
        try:
            _tcp_nodelay(sock)
        except BaseException:
            sock.close()
            raise
        return sock

    def __enter__(self) -> Dhr1TcpClient:
        self.connect()
        return self


class _AsyncDhr1Client:
    """Shared ``asyncio`` client loop for Unix-domain and TCP streams."""

    def __init__(self, *, max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES) -> None:
        self.max_frame_bytes = max_frame_bytes
        self.max_detail_bytes = max_detail_bytes
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self.request_count = 0

    async def _open_stream(self) -> tuple[asyncio.StreamReader,
                                          asyncio.StreamWriter]:
        raise NotImplementedError

    async def connect(self) -> None:
        if self._writer is not None:
            return
        self._reader, self._writer = await self._open_stream()

    async def exchange(self, frame: bytes | bytearray | memoryview, snapshot_id: int,
                       control_token: int, *, flags: int = 0) -> Dhr1Receipt:
        if not frame:
            raise Dhr1ProtocolError("dhr1_empty_frame", "a request frame is required")
        await self.connect()
        assert self._reader is not None and self._writer is not None
        await async_write_request(self._writer, frame, snapshot_id, control_token,
                                  flags=flags, max_frame_bytes=self.max_frame_bytes)
        try:
            receipt = await async_read_response(self._reader,
                                                max_detail_bytes=self.max_detail_bytes)
        except Dhr1ProtocolError:
            await self.close()
            raise
        self.request_count += 1
        return receipt

    async def send_commit_ack(self, ack: CommitAckPayload, *,
                              next_snapshot_id: int = 0,
                              control_token: int = 0) -> Dhr1Receipt:
        """Send one CommitAck request and read its standard DHR1 response."""
        if not isinstance(ack, CommitAckPayload):
            raise TypeError("DHR1 commit ack must be a CommitAckPayload")
        return await self.exchange(ack.pack(), next_snapshot_id, control_token,
                                   flags=DHR1_MSG_COMMIT_ACK)

    @staticmethod
    def read_commit_ack(request: Dhr1Request) -> CommitAckPayload:
        """Symmetric decode helper for a server-side CommitAck request."""
        return read_commit_ack(request)

    async def close(self) -> None:
        writer = self._writer
        self._reader, self._writer = None, None
        if writer is not None:
            writer.close()
            with contextlib.suppress(ConnectionError, OSError):
                await writer.wait_closed()

    async def __aenter__(self) -> _AsyncDhr1Client:
        await self.connect()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


class AsyncDhr1UnixClient(_AsyncDhr1Client):
    """``asyncio`` Unix-socket client for callers already in an event loop."""

    def __init__(self, socket_path: str | os.PathLike[str], *,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES) -> None:
        super().__init__(max_frame_bytes=max_frame_bytes,
                         max_detail_bytes=max_detail_bytes)
        self.socket_path = Path(socket_path)

    async def _open_stream(self) -> tuple[asyncio.StreamReader,
                                          asyncio.StreamWriter]:
        return await asyncio.open_unix_connection(str(self.socket_path))

    async def __aenter__(self) -> AsyncDhr1UnixClient:
        await self.connect()
        return self


class AsyncDhr1TcpClient(_AsyncDhr1Client):
    """``asyncio`` TCP DHR1 client with ``TCP_NODELAY``."""

    def __init__(self, host: str, port: int | None = None, *,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_detail_bytes: int = MAX_DETAIL_BYTES) -> None:
        super().__init__(max_frame_bytes=max_frame_bytes,
                         max_detail_bytes=max_detail_bytes)
        self.host, self.port = _tcp_target(host, port)
        self.endpoint = Dhr1Endpoint(scheme="tcp", raw=f"tcp://{self.host}:"
                                     f"{self.port}", host=self.host, port=self.port)

    async def _open_stream(self) -> tuple[asyncio.StreamReader,
                                          asyncio.StreamWriter]:
        reader, writer = await asyncio.open_connection(self.host, self.port)
        peer_socket = writer.get_extra_info("socket")
        if peer_socket is not None:
            with contextlib.suppress(AttributeError, OSError):
                if getattr(peer_socket, "family", None) in (socket.AF_INET,
                                                             socket.AF_INET6):
                    peer_socket.setsockopt(
                        socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return reader, writer

    async def __aenter__(self) -> AsyncDhr1TcpClient:
        await self.connect()
        return self


__all__ = [
    "COMMIT_ACK_BYTES",
    "COMMIT_ACK_HAS_SUCCESSOR_FLAG",
    "COMMIT_ACK_NEXT_FLAGS_MASK",
    "COMMIT_ACK_PROBLEM_SAVE_FLAG",
    "COMMIT_ACK_SAVE_START_FLAG",
    "COMMIT_ACK_STRUCT",
    "DHR1_MSG_COMMIT_ACK",
    "DHR1_MSG_DECIDE",
    "DHR1_MSG_FLAGS_MASK",
    "MAGIC",
    "MAX_DETAIL_BYTES",
    "MAX_FRAME_BYTES",
    "REQUEST_HEADER",
    "REQUEST_HEADER_BYTES",
    "RESPONSE_HEADER",
    "RESPONSE_HEADER_BYTES",
    "VERSION",
    "AsyncDhr1TcpClient",
    "AsyncDhr1UnixClient",
    "CommitAckPayload",
    "Dhr1Endpoint",
    "Dhr1Handler",
    "Dhr1ProtocolError",
    "Dhr1Receipt",
    "Dhr1Request",
    "Dhr1RequestHeader",
    "Dhr1TcpClient",
    "Dhr1TcpServer",
    "Dhr1UnixClient",
    "Dhr1UnixServer",
    "DirectReceiptStatus",
    "async_read_request",
    "async_read_response",
    "async_write_request",
    "async_write_response",
    "decode_commit_ack",
    "decode_request",
    "decode_request_header",
    "decode_response",
    "decode_response_header",
    "encode_commit_ack_request",
    "encode_request",
    "encode_response",
    "parse_dhr1_endpoint",
    "read_commit_ack",
    "read_request",
    "read_response",
    "write_request",
    "write_response",
]
