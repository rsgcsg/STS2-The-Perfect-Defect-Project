"""DHR1 transport connection-identity regressions.

The wire framing is unchanged: ``connection_id`` is server-local, strictly
monotonic in accept order, and attached to every request on that connection so
multi-worker trajectory isolation has a collision-free scope.
"""
from __future__ import annotations

import asyncio
import io
import os
from itertools import count
from pathlib import Path

import pytest
from stpd.p1.v3.transport import (
    DHR1_MSG_COMMIT_ACK,
    DHR1_MSG_DECIDE,
    AsyncDhr1TcpClient,
    AsyncDhr1UnixClient,
    CommitAckPayload,
    Dhr1Receipt,
    Dhr1TcpServer,
    Dhr1UnixServer,
    DirectReceiptStatus,
    decode_request,
    encode_request,
    read_commit_ack,
    read_request,
)

_SOCKET_SEQUENCE = count()


def _socket_path() -> Path:
    return Path("/tmp") / f"dhr1-transport-{os.getpid()}-" \
        f"{next(_SOCKET_SEQUENCE)}.sock"


def _ack() -> CommitAckPayload:
    return CommitAckPayload(
        receipt_id=1, commit_status=DirectReceiptStatus.Delivered,
        terminal=True, outcome_class=0, ascension=0, combat=False,
        reward=1.0, hp_target=1.0, episode_id=1, step_index=0)


def test_codec_requests_default_to_connection_zero() -> None:
    encoded = encode_request(b"frame", 7, 9)
    request = decode_request(encoded)
    assert request.connection_id == 0
    assert request.snapshot_id == 7 and request.control_token == 9
    stream_request = read_request(io.BytesIO(encoded))
    assert stream_request is not None
    assert stream_request.connection_id == 0


def test_unix_server_assigns_strictly_monotonic_connection_ids() -> None:
    path = _socket_path()
    seen: list[int] = []

    async def handler(request: object) -> Dhr1Receipt:
        seen.append(request.connection_id)  # type: ignore[attr-defined]
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, 0, "")

    async def scenario() -> dict[str, int]:
        server = Dhr1UnixServer(path, handler, max_connections=8)
        await server.start()
        try:
            for _ in range(3):
                async with AsyncDhr1UnixClient(path) as client:
                    receipt = await client.exchange(b"frame", 1, 2)
                    assert receipt.status is DirectReceiptStatus.Delivered
        finally:
            stats = await server.close()
        return stats

    stats = asyncio.run(scenario())
    assert seen == [1, 2, 3]
    assert stats["connections"] == 3
    assert stats["connection_id_max"] == 3


def test_tcp_server_attaches_one_scope_to_every_request_on_a_connection() -> None:
    seen: list[tuple[int, int]] = []

    async def handler(request: object) -> Dhr1Receipt:
        message = request.header.flags & 0x0003  # type: ignore[attr-defined]
        if message == DHR1_MSG_COMMIT_ACK:
            read_commit_ack(request)  # type: ignore[arg-type]
        seen.append((request.connection_id, message))  # type: ignore[attr-defined]
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, 0, "")

    async def client(port: int) -> None:
        async with AsyncDhr1TcpClient("127.0.0.1", port) as connection:
            receipt = await connection.exchange(b"frame", 1, 2)
            assert receipt.status is DirectReceiptStatus.Delivered
            ack = await connection.send_commit_ack(_ack(), next_snapshot_id=2,
                                                   control_token=2)
            assert ack.status is DirectReceiptStatus.Delivered

    async def scenario() -> tuple[dict[str, int], int, int]:
        server = Dhr1TcpServer("127.0.0.1", 0, handler,
                               max_connections=512, backlog=1)
        await server.start()
        try:
            assert server.bound_port
            assert server.listen_backlog == 512
            await asyncio.gather(*(client(int(server.bound_port))
                                   for _ in range(4)))
        finally:
            stats = await server.close()
        return stats, server.listen_backlog, int(server.max_connections)

    stats, backlog, max_connections = asyncio.run(scenario())
    decide_ids = {connection_id for connection_id, message in seen
                  if message == DHR1_MSG_DECIDE}
    ack_ids = {connection_id for connection_id, message in seen
               if message == DHR1_MSG_COMMIT_ACK}
    assert len(seen) == 8
    assert decide_ids == ack_ids == {1, 2, 3, 4}
    assert stats["connections"] == 4 and stats["connection_id_max"] == 4
    assert stats["decisions"] == 4 and stats["commit_acks"] == 4
    assert backlog == 512 and max_connections == 512


def test_tcp_server_rejects_zero_connections() -> None:
    with pytest.raises(ValueError, match="max_connections"):
        Dhr1TcpServer("127.0.0.1", 0, lambda _request: None,  # type: ignore[arg-type]
                      max_connections=0)
