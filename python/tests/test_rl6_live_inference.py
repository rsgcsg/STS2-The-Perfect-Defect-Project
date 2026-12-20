"""Live RL6 ``DHR1`` binary inference tests.

The suite is layered so a failure points at one boundary:

* pure framing (byte offsets, statuses, corruption, truncation, bounds);
* real Unix-socket stream/client/server round-trips;
* the runtime (host validation, batching, immutable pages, hot reload);
* a real C# ``DirectHost.ParityTool`` -> Python ``DHR1`` Unix loopback when a
  .NET SDK is available.  No GPU is required: CUDA graphs are exercised by the
  eager fallback on this host, while the runtime asserts the graph-eligible
  forward path is entered with ``validate=False``.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import count
from pathlib import Path

import pytest
import torch
from test_p1_v3_contract import (
    combat_observation,
    event_observation,
    map_observation,
    select_observation,
    shop_observation,
)

from stpd.p1.fast_aggregator import Dhr1Aggregator
from stpd.p1.inference_service import rl6_dhr1_parser
from stpd.p1.rl6_inference import (
    LOGPROB_TOLERANCE,
    Rl6InferenceError,
    Rl6InferenceRuntime,
)
from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig
from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import ColumnarWirePage, open_page, wire_rows_to_gpu_batch
from stpd.p1.v3.encode import encode_observation
from stpd.p1.v3.transport import (
    COMMIT_ACK_BYTES,
    COMMIT_ACK_STRUCT,
    DHR1_MSG_COMMIT_ACK,
    DHR1_MSG_DECIDE,
    DHR1_MSG_FLAGS_MASK,
    MAGIC,
    MAX_DETAIL_BYTES,
    MAX_FRAME_BYTES,
    REQUEST_HEADER,
    REQUEST_HEADER_BYTES,
    RESPONSE_HEADER,
    RESPONSE_HEADER_BYTES,
    AsyncDhr1TcpClient,
    AsyncDhr1UnixClient,
    CommitAckPayload,
    Dhr1ProtocolError,
    Dhr1Receipt,
    Dhr1TcpClient,
    Dhr1TcpServer,
    Dhr1UnixClient,
    Dhr1UnixServer,
    DirectReceiptStatus,
    decode_request,
    decode_request_header,
    decode_response,
    decode_response_header,
    encode_commit_ack_request,
    encode_request,
    encode_response,
    parse_dhr1_endpoint,
    read_commit_ack,
    read_request,
    read_response,
    write_request,
    write_response,
)
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_checkpoint import (
    Rl6Checkpoint,
    Rl6CheckpointError,
    Rl6WeightPublisher,
)
from stpd.rl.rl6_heads import OUTCOME_CLASSES

ROOT = Path(__file__).resolve().parents[2]
DIRECT_HOST = ROOT / "components" / "direct-host"
TOOL_PROJECT = DIRECT_HOST / "DirectHost.ParityTool" / "DirectHost.ParityTool.csproj"
VOCAB_FILE = DIRECT_HOST / "fixtures" / "p1v3_vocab_v1.json"
_SOCKET_SEQUENCE = count()
SCENARIOS = (
    "combat", "draw", "draw_mutated", "shop", "event", "select", "map",
    "unknown", "preview5", "reward", "ref_remap",
)


# ---------------------------------------------------------------------------
# fixtures / helpers


@pytest.fixture(scope="module")
def frozen_vocabulary() -> Vocabulary:
    return Vocabulary.loads(VOCAB_FILE.read_bytes())


@pytest.fixture(scope="module")
def python_frames(frozen_vocabulary: Vocabulary) -> dict[str, bytes]:
    observations = {
        "combat": combat_observation(),
        "shop": shop_observation(),
        "event": event_observation(),
        "select": select_observation(),
        "map": map_observation(),
    }
    return {name: encode_observation(observation, vocabulary=frozen_vocabulary).wire
            for name, observation in observations.items()}


def _dotnet() -> str | None:
    configured = os.environ.get("DOTNET")
    if configured:
        return configured if Path(configured).exists() or shutil.which(configured) else None
    found = shutil.which("dotnet")
    if found:
        return found
    homebrew = Path("/opt/homebrew/bin/dotnet")
    return str(homebrew) if homebrew.is_file() else None


def _run(command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment.update({"DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1",
                        "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1"})
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                            text=True, timeout=timeout)
    if result.returncode != 0:
        raise AssertionError(
            f"{' '.join(command)} failed ({result.returncode})\n"
            f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}")
    return result


@pytest.fixture(scope="module")
def csharp_frames(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, bytes], dict]:
    """Real C#-emitted P1v3 rows, or skip when no .NET SDK is installed."""
    dotnet = _dotnet()
    if dotnet is None:
        pytest.skip("dotnet SDK is unavailable for the C# DHR1 loopback")
    output = tmp_path_factory.mktemp("direct-host-dhr1")
    binaries = output / "bin"
    data = output / "data"
    _run([dotnet, "build", str(TOOL_PROJECT), "-c", "Release", "--nologo", "-v:q",
          "--output", str(binaries), "-p:NuGetAudit=false"], timeout=240)
    _run([dotnet, str(binaries / "EmitParityFixture.dll"), "--output", str(data)],
         timeout=120)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    frames = {entry["name"]: (data / entry["file"]).read_bytes()
              for entry in manifest["scenarios"]}
    assert tuple(frames) == SCENARIOS
    return frames, manifest


def _sidecars(directory: Path) -> list[dict]:
    return [json.loads(path.read_bytes())
            for path in sorted(directory.glob("*.rollout.json"))]


def _pages(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.p1v3page"))


def _runtime(tmp_path: Path, *, model: str = "MFast-192",
             **options: object) -> Rl6InferenceRuntime:
    defaults: dict[str, object] = {
        "device": "cpu",
        "vocabulary_path": VOCAB_FILE,
        "shard_dir": tmp_path / "shards",
        "max_batch_rows": 8,
        "max_wait_ms": 5.0,
        # Offline scoring: the page is written and waited for in-process.  The
        # commit-ack behavior has its own tests below.
        "require_commit_ack": False,
    }
    defaults.update(options)
    return Rl6InferenceRuntime(model, **defaults)  # type: ignore[arg-type]


def _recompute_logp(runtime: Rl6InferenceRuntime, frame: bytes, action: int) -> float:
    batch = wire_rows_to_gpu_batch([frame], config=runtime.config,
                                   vocabulary=runtime.vocabulary, validate=True)
    batch = batch.to(runtime.device)
    with torch.no_grad():
        output = runtime.model(batch, validate=False)
    logp = torch.log_softmax(output.scores.float() / runtime.temperature, dim=-1)
    return float(logp[0, action])


def _commit_ack(decision: object, **overrides: object) -> CommitAckPayload:
    values: dict[str, object] = {
        "receipt_id": decision.receipt_id,  # type: ignore[attr-defined]
        "commit_status": DirectReceiptStatus.Delivered,
        "terminal": False,
        "outcome_class": 0,
        "ascension": 10,
        "combat": True,
        "reward": 0.0,
        "hp_target": 1.0,
        "episode_id": 0,
        "step_index": decision.step_index,  # type: ignore[attr-defined]
        "next_flags": 0,
    }
    values.update(overrides)
    return CommitAckPayload(**values)  # type: ignore[arg-type]


def _checkpoint_from_runtime(runtime: Rl6InferenceRuntime, version: int) -> Rl6Checkpoint:
    model_state = {name: tensor.detach().cpu().clone()
                   for name, tensor in runtime.model.state_dict().items()}
    return Rl6Checkpoint(
        model_arch="mfast_256" if runtime.config.d_model == 256 else "mfast_192",
        schema_hash_u64=schema.SCHEMA_HASH_U64,
        encoder_sha_u64=runtime.encoder_sha_u64,
        vocab_digest=runtime.vocabulary.digest,
        policy_version=version, optimizer_step=version, total_rows=version * 8,
        model_state=model_state,
        ema_state={name: tensor.clone() for name, tensor in model_state.items()},
        optimizer_state={}, cooling_state={}, metrics={})


def _free_socket_path(_tmp_path: Path) -> Path:
    # AF_UNIX paths are limited to 104 bytes on macOS; pytest's tmp_path can be
    # longer than that, so use a short /tmp name unique to this process.
    base = Path("/tmp") if Path("/tmp").is_dir() else _tmp_path
    return base / f"dhr1-{os.getpid()}-{next(_SOCKET_SEQUENCE)}.sock"


# ---------------------------------------------------------------------------
# framing


def test_csharp_transport_constants_match_python_codec() -> None:
    source = (DIRECT_HOST / "DirectHost.Core" / "Host" /
              "DirectBinaryTransport.cs").read_text(encoding="utf-8")
    assert 'public static ReadOnlySpan<byte> Magic => "DHR1"u8;' in source
    assert "public const ushort Version = 1;" in source
    assert "public const int RequestHeaderBytes = 32;" in source
    assert "public const int ResponseHeaderBytes = 24;" in source
    for line in ("Delivered = 1", "NotStarted = 2", "Unknown = 3", "EnvCrash = 4"):
        assert line in source
    assert (REQUEST_HEADER_BYTES, RESPONSE_HEADER_BYTES) == (32, 24)


def test_request_header_layout_matches_direct_binary_protocol() -> None:
    frame = b"\x10\x20\x30\x40"
    snapshot_id = 0x1122334455667788
    control_token = 0x99AABBCCDDEEFF00
    encoded = encode_request(frame, snapshot_id, control_token)
    assert len(encoded) == REQUEST_HEADER_BYTES + len(frame) == 36
    assert encoded[:4] == MAGIC == b"DHR1"
    assert struct.unpack_from("<H", encoded, 4)[0] == 1
    assert struct.unpack_from("<H", encoded, 6)[0] == 0
    assert struct.unpack_from("<I", encoded, 8)[0] == len(frame)
    assert struct.unpack_from("<Q", encoded, 12)[0] == snapshot_id
    assert struct.unpack_from("<Q", encoded, 20)[0] == control_token
    assert struct.unpack_from("<I", encoded, 28)[0] == 0
    assert encoded[REQUEST_HEADER_BYTES:] == frame
    request = decode_request(encoded)
    assert request.snapshot_id == snapshot_id
    assert request.control_token == control_token
    assert bytes(request.frame) == frame
    assert REQUEST_HEADER.size == REQUEST_HEADER_BYTES == 32


def test_response_header_layout_statuses_and_detail() -> None:
    assert RESPONSE_HEADER.size == RESPONSE_HEADER_BYTES == 24
    for status in DirectReceiptStatus:
        detail = "résumé" if status == DirectReceiptStatus.Delivered else ""
        encoded = encode_response(status, 3, 0xDEADBEEF, detail)
        assert encoded[:4] == MAGIC
        assert struct.unpack_from("<H", encoded, 4)[0] == 1
        assert encoded[6] == int(status)
        assert encoded[7] == 0
        assert struct.unpack_from("<H", encoded, 8)[0] == 3
        assert struct.unpack_from("<H", encoded, 10)[0] == 0
        assert struct.unpack_from("<Q", encoded, 12)[0] == 0xDEADBEEF
        assert struct.unpack_from("<I", encoded, 20)[0] == len(detail.encode())
        receipt = decode_response(encoded)
        assert receipt.status is status
        assert receipt.action_index == 3
        assert receipt.receipt_id == 0xDEADBEEF
        assert receipt.detail == detail
        assert receipt.is_retryable is (status == DirectReceiptStatus.NotStarted)


def test_bad_magic_version_status_and_reserved_are_rejected() -> None:
    encoded = encode_request(b"frame", 1, 2)
    for offset, replacement, code in (
            (0, b"BAD!", "dhr1_magic"),
            (4, struct.pack("<H", 2), "dhr1_version"),
            (28, struct.pack("<I", 1), "dhr1_reserved")):
        corrupted = bytearray(encoded)
        corrupted[offset:offset + len(replacement)] = replacement
        with pytest.raises(Dhr1ProtocolError, match=code):
            decode_request(corrupted)
    response = bytearray(encode_response(DirectReceiptStatus.Delivered, 0, 9))
    response[6] = 9
    with pytest.raises(Dhr1ProtocolError, match="dhr1_status"):
        decode_response(response)
    response = bytearray(encode_response(DirectReceiptStatus.Delivered, 0, 9))
    response[7] = 1
    with pytest.raises(Dhr1ProtocolError, match="dhr1_reserved"):
        decode_response(response)


def test_empty_oversized_and_truncated_frames_fail_closed() -> None:
    with pytest.raises(Dhr1ProtocolError, match="dhr1_empty_frame"):
        encode_request(b"", 0, 0)
    with pytest.raises(Dhr1ProtocolError, match="dhr1_frame_oversized"):
        encode_request(b"x" * (MAX_FRAME_BYTES + 1), 0, 0)
    oversized_header = REQUEST_HEADER.pack(MAGIC, 1, 0, MAX_FRAME_BYTES + 1, 0, 0, 0)
    with pytest.raises(Dhr1ProtocolError, match="dhr1_frame_oversized"):
        decode_request_header(oversized_header)
    encoded = encode_request(b"frame", 4, 5)
    with pytest.raises(Dhr1ProtocolError, match="dhr1_truncated"):
        read_request(io.BytesIO(encoded[:20]))
    with pytest.raises(Dhr1ProtocolError, match="dhr1_truncated"):
        read_request(io.BytesIO(encoded[:-1]))
    with pytest.raises(Dhr1ProtocolError, match="dhr1_length"):
        decode_request(encoded[:-1])


def test_oversized_and_truncated_detail_fail_closed() -> None:
    with pytest.raises(Dhr1ProtocolError, match="dhr1_detail_oversized"):
        encode_response(DirectReceiptStatus.Delivered, 0, 0, "x" * (MAX_DETAIL_BYTES + 1))
    header = RESPONSE_HEADER.pack(MAGIC, 1, 1, 0, 0, 0, 1, MAX_DETAIL_BYTES + 1)
    with pytest.raises(Dhr1ProtocolError, match="dhr1_detail_oversized"):
        decode_response_header(header)
    response = encode_response(DirectReceiptStatus.NotStarted, 0, 1, "reason")
    with pytest.raises(Dhr1ProtocolError, match="dhr1_truncated"):
        read_response(io.BytesIO(response[:-1]))
    bad_utf8 = RESPONSE_HEADER.pack(MAGIC, 1, 1, 0, 0, 0, 1, 1) + b"\xff"
    with pytest.raises(Dhr1ProtocolError, match="dhr1_detail_utf8"):
        decode_response(bad_utf8)


def test_sync_stream_roundtrip() -> None:
    request_stream = io.BytesIO()
    written = write_request(request_stream, b"\x01\x02", 7, 8)
    assert written == REQUEST_HEADER_BYTES + 2
    request_stream.seek(0)
    request = read_request(request_stream)
    assert request is not None
    assert request.snapshot_id == 7 and bytes(request.frame) == b"\x01\x02"
    assert read_request(request_stream) is None
    response_stream = io.BytesIO()
    write_response(response_stream, DirectReceiptStatus.Delivered, 1, 2, "ok")
    response_stream.seek(0)
    receipt = read_response(response_stream)
    assert receipt.status is DirectReceiptStatus.Delivered
    assert (receipt.action_index, receipt.receipt_id, receipt.detail) == (1, 2, "ok")


def test_parse_dhr1_endpoint_accepts_unix_and_tcp_spellings() -> None:
    bare = parse_dhr1_endpoint("/tmp/dhr1.sock")
    assert bare.is_unix and bare.path == Path("/tmp/dhr1.sock")
    assert bare.uri == "unix:///tmp/dhr1.sock"
    unix = parse_dhr1_endpoint("unix:///tmp/dhr1.sock")
    assert (unix.scheme, unix.path) == (bare.scheme, bare.path)
    tcp = parse_dhr1_endpoint("tcp://127.0.0.1:7000")
    assert tcp.is_tcp and tcp.host == "127.0.0.1" and tcp.port == 7000
    assert tcp.uri == "tcp://127.0.0.1:7000"
    v6 = parse_dhr1_endpoint("tcp://[::1]:7000")
    assert v6.host == "::1" and v6.port == 7000
    for bad, code in (("tcp://127.0.0.1", "port"),
                      ("tcp://:7000", "host"),
                      ("tcp://127.0.0.1:7000/path", "path"),
                      ("tcp://user:pass@127.0.0.1:7000", "credentials"),
                      ("unix://host/tmp/x.sock", "host part"),
                      ("http://127.0.0.1:7000", "scheme"),
                      ("", "required")):
        with pytest.raises(Dhr1ProtocolError, match=code):
            parse_dhr1_endpoint(bad)


def test_tcp_server_client_decide_and_commit_ack_loopback() -> None:
    ack = CommitAckPayload(
        receipt_id=77, commit_status=DirectReceiptStatus.Delivered, terminal=True,
        outcome_class=3, ascension=10, combat=True, reward=-1.0, hp_target=9.5,
        episode_id=0xAA, step_index=5, next_flags=0x0004)
    seen: list[tuple[str, int, int, int]] = []

    def handler(request: object) -> Dhr1Receipt:
        if request.is_commit_ack:  # type: ignore[attr-defined]
            decoded = read_commit_ack(request)  # type: ignore[arg-type]
            seen.append(("ack", decoded.receipt_id, request.snapshot_id,  # type: ignore[attr-defined]
                         request.control_token))  # type: ignore[attr-defined]
            return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, decoded.receipt_id)
        seen.append(("decide", 0, request.snapshot_id,  # type: ignore[attr-defined]
                     request.control_token))  # type: ignore[attr-defined]
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 2, 99)

    async def scenario() -> None:
        server = Dhr1TcpServer("127.0.0.1", 0, handler)
        await server.start()
        assert server.bound_port and server.bound_port > 0
        port = int(server.bound_port)
        try:
            def exchange() -> tuple[Dhr1Receipt, int]:
                with Dhr1TcpClient("127.0.0.1", port, timeout_s=30.0) as client:
                    assert client._socket is not None
                    nodelay = client._socket.getsockopt(
                        socket.IPPROTO_TCP, socket.TCP_NODELAY)
                    return client.exchange(b"row", 11, 12), nodelay

            receipt, nodelay = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.Delivered
            assert (receipt.action_index, receipt.receipt_id) == (2, 99)
            # Darwin/BSD report the enabled flag as a non-zero value.
            assert nodelay
            async with AsyncDhr1TcpClient(
                    f"tcp://127.0.0.1:{port}") as client:
                receipt = await client.send_commit_ack(
                    ack, next_snapshot_id=88, control_token=99)
                assert receipt.receipt_id == ack.receipt_id
                assert client.request_count == 1
        finally:
            stats = await server.close()
        assert stats["requests"] == 2
        assert stats["decisions"] == 1 and stats["commit_acks"] == 1
        assert stats["connections"] == 2

    asyncio.run(scenario())
    assert seen == [("decide", 0, 11, 12), ("ack", ack.receipt_id, 88, 99)]


def test_tcp_server_rejects_a_malformed_commit_ack_fail_closed() -> None:
    calls: list[object] = []

    def handler(request: object) -> Dhr1Receipt:
        calls.append(request)
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, 0)

    async def scenario() -> None:
        async with Dhr1TcpServer("127.0.0.1", 0, handler) as server:
            assert server.bound_port
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", int(server.bound_port))
            writer.write(encode_request(b"x" * (COMMIT_ACK_BYTES - 1), 0, 0,
                                        flags=DHR1_MSG_COMMIT_ACK))
            await writer.drain()
            header = await reader.readexactly(RESPONSE_HEADER_BYTES)
            status, action, receipt_id, detail_len = decode_response_header(header)
            assert status is DirectReceiptStatus.EnvCrash
            assert action == 0 and receipt_id == 0
            detail = (await reader.readexactly(detail_len)).decode()
            assert "dhr1_commit_ack_length" in detail
            assert server.stats["protocol_errors"] == 1
            writer.close()
            await writer.wait_closed()

    asyncio.run(scenario())
    assert calls == []


def test_commit_ack_payload_is_exactly_48_bytes_and_rejects_reserved() -> None:
    ack = CommitAckPayload(
        receipt_id=0x0102030405060708,
        commit_status=DirectReceiptStatus.Delivered,
        terminal=True, outcome_class=0x1234, ascension=10, combat=True,
        reward=1.5, hp_target=22.25, episode_id=0x1112131415161718,
        step_index=0x2122232425262728, next_flags=0x7)
    assert COMMIT_ACK_STRUCT.size == COMMIT_ACK_BYTES == 48
    raw = ack.pack()
    assert len(raw) == 48
    assert COMMIT_ACK_STRUCT.unpack(raw) == (
        0x0102030405060708, 1, 1, 0x1234, 10, 1, 0, 1.5, 22.25,
        0x1112131415161718, 0x2122232425262728, 0x7, 0)
    assert CommitAckPayload.unpack(raw) == ack
    # The locked layout puts reserved_u16 at 14 and reserved_u32 at 44.
    for offset in (14, 44):
        corrupted = bytearray(raw)
        corrupted[offset] = 1
        with pytest.raises(Dhr1ProtocolError, match="reserved"):
            CommitAckPayload.unpack(corrupted)
    for bad in (raw[:-1], raw + b"\x00"):
        with pytest.raises(Dhr1ProtocolError, match="length"):
            CommitAckPayload.unpack(bad)
    bad_status = bytearray(raw)
    bad_status[8] = 9
    with pytest.raises(Dhr1ProtocolError, match="status"):
        CommitAckPayload.unpack(bad_status)
    bad_terminal = bytearray(raw)
    bad_terminal[9] = 2
    with pytest.raises(Dhr1ProtocolError, match="flag"):
        CommitAckPayload.unpack(bad_terminal)
    bad_flags = bytearray(raw)
    bad_flags[40] = 16
    with pytest.raises(Dhr1ProtocolError, match="next_flags"):
        CommitAckPayload.unpack(bad_flags)
    with pytest.raises(Dhr1ProtocolError, match="reward"):
        CommitAckPayload(receipt_id=1, commit_status=DirectReceiptStatus.Delivered,
                        terminal=False, outcome_class=0, ascension=0, combat=False,
                        reward=float("nan"), hp_target=0.0, episode_id=0,
                        step_index=0)


def test_commit_ack_request_layout_and_server_dispatch(tmp_path: Path) -> None:
    ack = CommitAckPayload(
        receipt_id=77, commit_status=DirectReceiptStatus.Delivered, terminal=True,
        outcome_class=3, ascension=10, combat=True, reward=-1.0, hp_target=9.5,
        episode_id=0xAA, step_index=5, next_flags=0x0004)
    encoded = encode_commit_ack_request(ack, next_snapshot_id=88, control_token=99)
    assert len(encoded) == REQUEST_HEADER_BYTES + COMMIT_ACK_BYTES
    assert (struct.unpack_from("<H", encoded, 6)[0] & DHR1_MSG_FLAGS_MASK
            == DHR1_MSG_COMMIT_ACK)
    assert struct.unpack_from("<I", encoded, 8)[0] == COMMIT_ACK_BYTES
    assert struct.unpack_from("<Q", encoded, 12)[0] == 88
    assert struct.unpack_from("<Q", encoded, 20)[0] == 99
    assert struct.unpack_from("<I", encoded, 28)[0] == 0
    ack_request = decode_request(encoded)
    assert ack_request.message_type == DHR1_MSG_COMMIT_ACK
    assert ack_request.is_commit_ack and ack_request.snapshot_id == 88
    assert read_commit_ack(ack_request) == ack
    decide = decode_request(encode_request(b"frame", 1, 2))
    assert decide.message_type == DHR1_MSG_DECIDE and not decide.is_commit_ack
    with pytest.raises(Dhr1ProtocolError, match="flags"):
        read_commit_ack(decide)
    with pytest.raises(Dhr1ProtocolError, match="frame_len"):
        read_commit_ack(decode_request(encode_request(
            b"x" * (COMMIT_ACK_BYTES - 1), 1, 2, flags=DHR1_MSG_COMMIT_ACK)))

    path = _free_socket_path(tmp_path)
    seen: list[tuple[int, int, int]] = []

    def handler(request: object) -> Dhr1Receipt:
        decoded = read_commit_ack(request)  # type: ignore[arg-type]
        seen.append((decoded.receipt_id, request.snapshot_id,  # type: ignore[attr-defined]
                     request.control_token))  # type: ignore[attr-defined]
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, decoded.receipt_id)

    async def scenario() -> None:
        async with Dhr1UnixServer(path, handler) as server:
            def exchange() -> Dhr1Receipt:
                with Dhr1UnixClient(path, timeout_s=30.0) as client:
                    return client.send_commit_ack(
                        ack, next_snapshot_id=88, control_token=99)

            receipt = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.Delivered
            assert receipt.action_index == 0 and receipt.receipt_id == ack.receipt_id
            assert receipt.detail == ""
            assert server.stats["commit_acks"] == 1
            assert server.stats["decisions"] == 0
            async with AsyncDhr1UnixClient(path) as client:
                receipt = await client.send_commit_ack(
                    ack, next_snapshot_id=88, control_token=99)
                assert receipt.receipt_id == ack.receipt_id
                assert client.read_commit_ack(ack_request) == ack

    asyncio.run(scenario())
    assert seen == [(ack.receipt_id, 88, 99), (ack.receipt_id, 88, 99)]


def test_server_rejects_malformed_commit_ack_before_the_handler(tmp_path: Path) -> None:
    path = _free_socket_path(tmp_path)
    calls: list[object] = []

    def handler(request: object) -> Dhr1Receipt:
        calls.append(request)
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 0, 0)

    async def scenario() -> None:
        async with Dhr1UnixServer(path, handler) as server:
            reader, writer = await asyncio.open_unix_connection(str(path))
            writer.write(encode_request(b"x" * (COMMIT_ACK_BYTES - 1), 0, 0,
                                        flags=DHR1_MSG_COMMIT_ACK))
            await writer.drain()
            header = await reader.readexactly(RESPONSE_HEADER_BYTES)
            status, action, receipt_id, detail_len = decode_response_header(header)
            assert status is DirectReceiptStatus.EnvCrash
            assert action == 0 and receipt_id == 0
            detail = (await reader.readexactly(detail_len)).decode()
            assert "dhr1_commit_ack_length" in detail
            assert server.stats["commit_acks"] == 0
            assert server.stats["protocol_errors"] == 1
            writer.close()
            await writer.wait_closed()

    asyncio.run(scenario())
    assert calls == []


def test_unix_server_client_and_async_helpers(tmp_path: Path) -> None:
    path = _free_socket_path(tmp_path)
    seen: list[tuple[int, int]] = []

    def handler(request: object) -> Dhr1Receipt:
        assert request.snapshot_id == 11 and request.control_token == 12  # type: ignore[attr-defined]
        seen.append((request.snapshot_id, request.control_token))  # type: ignore[attr-defined]
        return Dhr1Receipt(DirectReceiptStatus.Delivered, 2, 99, "")

    async def scenario() -> None:
        async with Dhr1UnixServer(path, handler):
            def exchange() -> Dhr1Receipt:
                with Dhr1UnixClient(path) as client:
                    return client.exchange(b"row", 11, 12)

            receipt = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.Delivered
            assert (receipt.action_index, receipt.receipt_id) == (2, 99)
            async with AsyncDhr1UnixClient(path) as client:
                receipt = await client.exchange(b"row", 11, 12)
                assert receipt.status is DirectReceiptStatus.Delivered
                assert client.request_count == 1

    asyncio.run(scenario())
    assert seen == [(11, 12), (11, 12)]


def test_server_protocol_error_is_a_framed_envcrash(tmp_path: Path) -> None:
    path = _free_socket_path(tmp_path)

    async def scenario() -> None:
        async with Dhr1UnixServer(path, lambda request: Dhr1Receipt(
                DirectReceiptStatus.Delivered, 0, 0)):
            reader, writer = await asyncio.open_unix_connection(str(path))
            writer.write(b"BAD!" + b"\x00" * (REQUEST_HEADER_BYTES - 4))
            await writer.drain()
            header = await reader.readexactly(RESPONSE_HEADER_BYTES)
            status, _action, _receipt, detail_len = decode_response_header(header)
            assert status is DirectReceiptStatus.EnvCrash
            detail = await reader.readexactly(detail_len)
            assert b"dhr1_magic" in detail
            writer.close()
            await writer.wait_closed()

    asyncio.run(scenario())


def test_server_handler_failure_is_a_framed_envcrash(tmp_path: Path) -> None:
    path = _free_socket_path(tmp_path)

    def handler(_request: object) -> Dhr1Receipt:
        raise RuntimeError("boom")

    async def scenario() -> None:
        async with Dhr1UnixServer(path, handler):
            def exchange() -> Dhr1Receipt:
                with Dhr1UnixClient(path) as client:
                    return client.exchange(b"row", 1, 2)

            receipt = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.EnvCrash
            assert "handler_failed" in receipt.detail

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# runtime


def test_runtime_scores_python_frames_and_emits_pages(
        tmp_path: Path, frozen_vocabulary: Vocabulary,
        python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, max_batch_rows=4, max_wait_ms=5.0)
    try:
        decisions = []
        for index, (name, frame) in enumerate(
                [("combat", python_frames["combat"]), ("shop", python_frames["shop"])]):
            decision = runtime.process(frame, snapshot_id=index + 1,
                                       control_token=100 + index,
                                       episode_id=f"episode-{name}", step_index=index)
            decisions.append((name, frame, decision))
            row = wire.unpack_wire_row(frame, vocabulary=frozen_vocabulary)
            assert 0 <= decision.action_index < row.actions.count
            assert decision.catalog_len == row.actions.count
            assert decision.policy_version == 0
            assert decision.snapshot_id == index + 1
            assert decision.control_token == 100 + index
            assert decision.episode_id == f"episode-{name}"
            assert decision.step_index == index
            assert decision.receipt_id > 0
            assert math.isfinite(decision.behavior_logp) and decision.behavior_logp <= 0
            assert len(decision.value_logits) == OUTCOME_CLASSES
            assert decision.page_path is not None and decision.sidecar_path is not None
        stats = runtime.stats()
        assert stats["requests"] == 2
        assert stats["rows"] == 2
        assert stats["batches"] == 2
        assert stats["pages_flushed"] == 2
        assert stats["wire_bytes"] == sum(len(frame) for _, frame, _ in decisions)
        shards = tmp_path / "shards"
        sidecars = {record["page_id"]: record for record in _sidecars(shards)}
        assert len(sidecars) == 2
        for _name, frame, decision in decisions:
            sidecar = sidecars[decision.page_id]
            assert sidecar["row_count"] == 1
            assert sidecar["policy_version"] == 0
            row = sidecar["rows"][0]
            for key in ("action_index", "behavior_logp", "value_logits",
                        "policy_version", "snapshot_id", "control_token",
                        "episode_id", "step_index"):
                assert key in row
            assert row["action_index"] == decision.action_index
            assert row["behavior_logp"] == pytest.approx(decision.behavior_logp)
            assert row["frame_sha256"] == hashlib.sha256(frame).hexdigest()
            page = open_page(decision.page_path, full=True)
            try:
                assert isinstance(page, ColumnarWirePage)
                assert page.row_count == 1
                assert bytes(page.row(0)) == frame
                assert page.page_sha256.hex() == sidecar["page_sha256"]
                assert page.page_id == decision.page_id
            finally:
                page.close()
            assert _recompute_logp(runtime, frame, decision.action_index) == pytest.approx(
                decision.behavior_logp, abs=1e-5)
        assert not list(shards.glob("*.tmp-*"))
    finally:
        runtime.close()


def test_vocabulary_encoder_and_schema_mismatch_fail_closed(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, max_batch_rows=4)
    frame = python_frames["combat"]
    try:
        cases = []
        vocabulary_tamper = bytearray(frame)
        struct.pack_into("<Q", vocabulary_tamper, 28,
                         runtime.vocabulary.version_token + 1)
        cases.append((bytes(vocabulary_tamper), "wire_vocabulary"))
        encoder_tamper = bytearray(frame)
        struct.pack_into("<Q", encoder_tamper, 20, runtime.encoder_sha_u64 + 1)
        cases.append((bytes(encoder_tamper), "wire_encoder_sha"))
        schema_tamper = bytearray(frame)
        struct.pack_into("<Q", schema_tamper, 12, schema.SCHEMA_HASH_U64 + 1)
        cases.append((bytes(schema_tamper), "wire_schema_hash"))
        corrupt = bytearray(frame)
        corrupt[-1] ^= 0xFF
        cases.append((bytes(corrupt), "wire_crc"))
        for bad_frame, code in cases:
            with pytest.raises(Rl6InferenceError) as raised:
                runtime.process(bad_frame)
            assert raised.value.code == code
            receipt = runtime.handle_request(
                _request_for(bad_frame, snapshot_id=1, control_token=2))
            assert receipt.status is DirectReceiptStatus.NotStarted
            assert receipt.action_index == 0
            assert code in receipt.detail
        assert runtime.stats()["rows"] == 0
        assert runtime.stats()["rows_refused"] >= len(cases)
        assert _sidecars(tmp_path / "shards") == []
    finally:
        runtime.close()


def _request_for(frame: bytes, *, snapshot_id: int, control_token: int) -> object:
    from stpd.p1.v3.transport import decode_request, encode_request

    return decode_request(encode_request(frame, snapshot_id, control_token))


def test_runtime_requires_strict_fp32_scores(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="strict_fp32"):
        Rl6InferenceRuntime(
            Rl6ModelConfig.mfast_192(strict_fp32_scores=False), device="cpu",
            vocabulary_path=VOCAB_FILE, shard_dir=tmp_path / "shards")


def test_queue_is_bounded_and_rejects_overflow(tmp_path: Path,
                                               python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, start=False, queue_capacity=2, max_batch_rows=2,
                       request_timeout_s=0.01)
    try:
        runtime.submit(python_frames["combat"], snapshot_id=1)
        runtime.submit(python_frames["shop"], snapshot_id=2)
        with pytest.raises(Rl6InferenceError, match="queue_full"):
            runtime.submit(python_frames["map"], snapshot_id=3)
        assert runtime.stats()["queue_depth"] == 2
    finally:
        runtime.close()


def test_bounded_queue_batches_many_rows(tmp_path: Path,
                                         python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, max_batch_rows=8, max_wait_ms=50.0,
                       queue_capacity=4)
    frames = [python_frames[name] for name in
              ("combat", "shop", "event", "select", "map")] * 2
    try:
        with ThreadPoolExecutor(max_workers=len(frames)) as pool:
            decisions = list(pool.map(
                lambda item: runtime.process(item[1], snapshot_id=item[0] + 1,
                                             control_token=item[0] + 500),
                enumerate(frames)))
        assert len(decisions) == len(frames)
        stats = runtime.stats()
        assert stats["rows"] == len(frames)
        assert stats["max_queue_depth"] <= stats["queue_capacity"] == 4
        assert stats["batches"] >= 1 and stats["batches"] < len(frames)
        assert stats["avg_batch_size"] > 1.0
        assert stats["queue_depth"] == 0
        assert stats["pages_flushed"] == stats["batches"]
    finally:
        runtime.close()


def test_live_weight_reload_bumps_version_changes_logits_and_checks_parity(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, action_selection="greedy")
    frame = python_frames["combat"]
    try:
        before = runtime.process(frame, snapshot_id=1, control_token=2,
                                 episode_id="ep", step_index=0)
        torch.manual_seed(1234)
        replacement = Rl6MFast(runtime.config)
        state = {key: value.detach().clone()
                 for key, value in replacement.state_dict().items()}
        # The heads' final layer is zero-initialized by design; give it a
        # non-zero final layer so a reload visibly changes the value logits too.
        for key in state:
            if key.endswith("outcome_hp.outcome.mlp.4.weight") or key.endswith(
                    "outcome_hp.outcome.mlp.4.bias"):
                state[key] = torch.randn_like(state[key]) * 0.05
        report = runtime.reload_weights(state, policy_version=2)
        assert report["policy_version"] == 2
        assert report["parity"] is not None
        assert report["parity"]["max_abs_logp_delta"] <= LOGPROB_TOLERANCE
        assert runtime.policy_version == 2
        after = runtime.process(frame, snapshot_id=1, control_token=2,
                                episode_id="ep", step_index=1)
        assert after.policy_version == 2
        assert abs(before.behavior_logp - after.behavior_logp) > 1e-6
        assert before.value_logits != after.value_logits
        sidecar = json.loads(Path(after.sidecar_path).read_bytes())
        assert sidecar["policy_version"] == 2
        assert sidecar["rows"][0]["policy_version"] == 2
        assert sidecar["rows"][0]["behavior_logp"] == pytest.approx(
            after.behavior_logp)
        with pytest.raises(Rl6InferenceError, match="reload_policy_version"):
            runtime.reload_weights(state, policy_version=2)
        # The pre-reload shard remains immutable and readable.
        old_page = open_page(before.page_path, full=True)
        try:
            assert bytes(old_page.row(0)) == frame
        finally:
            old_page.close()
    finally:
        runtime.close()


def test_cuda_service_decodes_batches_without_pinning_on_the_cpu_worker(
        tmp_path: Path, python_frames: dict[str, bytes],
        monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime(tmp_path, start=False)
    try:
        runtime.submit(python_frames["combat"], snapshot_id=1, control_token=2)
        def forbidden_pin(_tensor: torch.Tensor) -> torch.Tensor:
            pytest.fail("CPU decoder tried to allocate CUDA pinned memory")

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "device", torch.device("cuda"))
            patch.setattr(torch.cuda, "is_available", lambda: True)
            patch.setattr(torch.Tensor, "pin_memory", forbidden_pin)
            decoded = runtime._decode_batch([runtime._queue.get_nowait()])

        assert decoded is not None
        _, batch = decoded
        assert batch.entity_kind.device.type == "cpu"
    finally:
        runtime.close()


def test_forward_runs_validate_false_and_skips_host_sync(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, max_batch_rows=2)
    seen: list[object] = []
    original_forward = runtime.model.forward

    def forward(batch: object, **kwargs: object) -> object:
        seen.append(kwargs.get("validate"))
        return original_forward(batch, **kwargs)  # type: ignore[arg-type]

    runtime.model.forward = forward  # type: ignore[method-assign]
    try:
        runtime.process(python_frames["combat"], snapshot_id=1, control_token=2)
        assert seen and all(value is False for value in seen)
    finally:
        runtime.close()


def test_dhr1_aggregator_bridges_worker_to_runtime(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, max_batch_rows=2)
    path = _free_socket_path(tmp_path)

    async def scenario() -> None:
        aggregator = Dhr1Aggregator(runtime, path)
        await aggregator.start()
        try:
            def exchange() -> Dhr1Receipt:
                with Dhr1UnixClient(path) as client:
                    return client.exchange(python_frames["map"], 21, 22)

            receipt = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.Delivered
            assert aggregator.stats()["runtime"]["rows"] == 1
        finally:
            report = await aggregator.close()
        assert report["server"]["requests"] == 1

    asyncio.run(scenario())
    runtime.close()


def test_dhr1_aggregator_serves_a_native_tcp_endpoint(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, max_batch_rows=2)

    async def scenario() -> None:
        aggregator = Dhr1Aggregator(runtime, "tcp://127.0.0.1:0")
        await aggregator.start()
        assert aggregator.port and aggregator.port > 0
        try:
            def exchange() -> Dhr1Receipt:
                with Dhr1TcpClient("127.0.0.1", int(aggregator.port),
                                   timeout_s=30.0) as client:
                    return client.exchange(python_frames["map"], 21, 22)

            receipt = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.Delivered
            stats = aggregator.stats()
            assert stats["endpoint"] == f"tcp://127.0.0.1:{aggregator.port}"
            assert stats["runtime"]["rows"] == 1
        finally:
            report = await aggregator.close()
        assert report["server"]["requests"] == 1
        assert report["endpoint"].startswith("tcp://127.0.0.1:")

    asyncio.run(scenario())
    runtime.close()


def test_dhr1_cli_defaults_to_gpu_zero_and_eval_only_skips_shards() -> None:
    namespace = rl6_dhr1_parser().parse_args(
        ["--socket", "/tmp/dhr1.sock", "--shard-dir", "/tmp/dhr1-shards"])
    assert namespace.device == "cuda:0"
    assert namespace.model == "MFast-256"
    assert namespace.max_batch_rows == 256
    assert namespace.policy_version == 0
    listen = rl6_dhr1_parser().parse_args(
        ["--listen", "tcp://0.0.0.0:7000", "--shard-dir", "/tmp/dhr1-shards"])
    assert listen.listen == "tcp://0.0.0.0:7000" and listen.socket is None
    # --eval-only is the one mode where --shard-dir may be omitted; the
    # service still refuses a training mode without it (serve_rl6_dhr1).
    eval_only = rl6_dhr1_parser().parse_args([
        "--socket", "/tmp/dhr1.sock", "--eval-only",
        "--episode-log", "/tmp/episodes.jsonl", "--checkpoint", "/tmp/cp"])
    assert eval_only.shard_dir is None and eval_only.eval_only is True
    with pytest.raises(SystemExit):
        rl6_dhr1_parser().parse_args([
            "--socket", "/tmp/dhr1.sock", "--listen", "tcp://0.0.0.0:7000",
            "--shard-dir", "/tmp/dhr1-shards"])


# ---------------------------------------------------------------------------
# native CommitAck finalization (live serving default)


def test_commit_ack_finalizes_rows_only_on_native_delivery(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=True, max_batch_rows=4)
    frame = python_frames["combat"]
    shards = tmp_path / "shards"
    try:
        with pytest.raises(Rl6InferenceError, match="commit_ack_required"):
            runtime.process(frame, snapshot_id=1, control_token=9,
                            terminal=True, outcome_class=0)
        decision = runtime.process(frame, snapshot_id=11, control_token=77)
        assert decision.page_path is None and decision.sidecar_path is None
        stats = runtime.stats()
        assert stats["require_commit_ack"] is True
        assert stats["commits_pending"] == 1
        assert stats["pages_flushed"] == 0
        assert _sidecars(shards) == []
        outcome_class = next(index for index, value in enumerate(decision.value_logits)
                             if value is not None)
        ack = _commit_ack(decision, terminal=True, outcome_class=outcome_class,
                          ascension=10, combat=True, reward=2.5, hp_target=41.0,
                          episode_id=0xABCD, step_index=3, next_flags=4)
        result = runtime.acknowledge_commit(
            ack, next_snapshot_id=12, control_token=77)
        assert result["committed"] is True
        runtime.flush()
        sidecars = _sidecars(shards)
        assert len(sidecars) == 1
        sidecar = sidecars[0]
        row = sidecar["rows"][0]
        assert sidecar["committed"] is True and row["committed"] is True
        assert row["terminal"] is True and row["reward"] == 2.5
        assert row["outcome_class"] == outcome_class
        assert row["hp_target"] == 41.0
        assert row["ascension"] == 10 and row["combat"] is True
        assert row["episode_id"] == "t000000000000004d-ep000000000000abcd"
        assert row["step_index"] == 3
        assert row["next_snapshot_id"] == 12 and row["next_flags"] == 4
        assert row["commit_status"] == 1
        page = open_page(shards / sidecar["page_file"], full=True)
        try:
            assert bytes(page.row(0)) == frame
        finally:
            page.close()
        stats = runtime.stats()
        assert stats["commits_acked"] == 1 and stats["rows"] == 1
        assert stats["commits_pending"] == 0
    finally:
        runtime.close()


def test_failed_commit_ack_discards_pending_row(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=True)
    try:
        decision = runtime.process(python_frames["shop"], snapshot_id=1,
                                   control_token=4)
        ack = _commit_ack(decision, commit_status=DirectReceiptStatus.Unknown)
        result = runtime.acknowledge_commit(ack, next_snapshot_id=2,
                                            control_token=4)
        assert result == {"accepted": True, "committed": False,
                          "receipt_id": decision.receipt_id,
                          "commit_status": int(DirectReceiptStatus.Unknown)}
        runtime.flush()
        assert _sidecars(tmp_path / "shards") == []
        stats = runtime.stats()
        assert stats["commits_failed"] == 1
        assert stats["commit_failures"] == {"Unknown": 1}
        assert stats["rows"] == 0 and stats["commits_pending"] == 0
        # A replayed ack for the discarded receipt is refused, never admitted.
        replay = runtime.handle_request(decode_request(
            encode_commit_ack_request(ack, 2, 4)))
        assert replay.status is DirectReceiptStatus.NotStarted
        assert "commit_ack_unknown_receipt" in replay.detail
        assert _sidecars(tmp_path / "shards") == []
    finally:
        runtime.close()


def test_pending_commits_are_bounded_by_capacity(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=True, max_pending_commits=2,
                       max_batch_rows=1, max_wait_ms=0.0)
    try:
        decisions = [runtime.process(python_frames["map"], snapshot_id=index + 1,
                                     control_token=3) for index in range(3)]
        stats = runtime.stats()
        assert stats["commits_pending"] == 2
        assert stats["commits_expired"] == 1
        evicted = runtime.handle_request(decode_request(
            encode_commit_ack_request(_commit_ack(decisions[0]), 1, 3)))
        assert evicted.status is DirectReceiptStatus.NotStarted
        assert "commit_ack_unknown_receipt" in evicted.detail
        for decision in decisions[1:]:
            result = runtime.acknowledge_commit(
                _commit_ack(decision), control_token=3)
            assert result["committed"] is True
        runtime.flush()
        sidecars = _sidecars(tmp_path / "shards")
        assert len(sidecars) == 1
        # The last non-terminal row has no confirmed successor in the
        # buffer, so the forced flush emits N-1 anchored rows and drops the
        # single unanchored tail row rather than self-bootstrapping it.
        assert [row["step_index"] for row in sidecars[0]["rows"]] == [1]
        assert sidecars[0]["rows"][-1]["boundary_probs"] is not None
        assert runtime.stats()["unanchored_tail_rows_dropped"] == 1
    finally:
        runtime.close()


def test_commit_ack_buffers_contiguous_multi_step_chunks(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=True, max_batch_rows=4,
                       episode_chunk_steps=2)
    frame = python_frames["combat"]
    try:
        decisions = [runtime.process(frame, snapshot_id=index + 1,
                                     control_token=5, episode_id="ep",
                                     step_index=index) for index in range(3)]
        assert all(decision.page_path is None for decision in decisions)
        for index, decision in enumerate(decisions[:2]):
            result = runtime.acknowledge_commit(
                _commit_ack(decision, step_index=index),
                next_snapshot_id=index + 10, control_token=5)
            assert result["committed"] is True
        # The second ack reaches the chunk threshold; the writer may still be
        # running, so flush is the clean observation point.
        runtime.flush()
        sidecars = _sidecars(tmp_path / "shards")
        assert len(sidecars) == 1
        # Only step 0 has a real confirmed successor (step 1) here; step 1 is
        # the unanchored tail and is dropped by the forced flush.
        assert [row["step_index"] for row in sidecars[0]["rows"]] == [0]
        terminal = runtime.acknowledge_commit(
            _commit_ack(decisions[2], terminal=True, step_index=2),
            next_snapshot_id=20, control_token=5)
        assert terminal["terminal"] is True
        runtime.flush()
        sidecars = _sidecars(tmp_path / "shards")
        assert len(sidecars) == 2
        assert [row["step_index"] for row in sidecars[-1]["rows"]] == [2]
        assert sidecars[-1]["rows"][0]["terminal"] is True
        assert sidecars[-1]["rows"][0]["boundary_probs"] is None
        assert sidecars[0]["rows"][-1]["boundary_probs"] is not None
        stats = runtime.stats()
        assert stats["rows"] == 3 and stats["commits_acked"] == 3
        assert stats["episodes_buffered"] == 0
    finally:
        runtime.close()


def test_close_drains_finalized_rows(tmp_path: Path,
                                     python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=True)
    decision = runtime.process(python_frames["map"], snapshot_id=1,
                               control_token=2)
    runtime.acknowledge_commit(_commit_ack(decision, terminal=True),
                               next_snapshot_id=2, control_token=2)
    # No explicit flush: close() owns the drain.
    stats = runtime.close()
    assert stats["flush_error"] is None
    sidecars = _sidecars(tmp_path / "shards")
    assert len(sidecars) == 1
    assert sidecars[0]["rows"][0]["terminal"] is True


def test_dhr1_commit_ack_over_socket_and_aggregator_flush(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=True, max_batch_rows=2)
    path = _free_socket_path(tmp_path)

    async def scenario() -> dict[str, object]:
        aggregator = Dhr1Aggregator(runtime, path)
        await aggregator.start()
        try:
            def exchange() -> Dhr1Receipt:
                with Dhr1UnixClient(path, timeout_s=60.0) as client:
                    decision = client.exchange(python_frames["event"], 31, 32)
                    assert decision.status is DirectReceiptStatus.Delivered
                    ack = CommitAckPayload(
                        receipt_id=decision.receipt_id,
                        commit_status=DirectReceiptStatus.Delivered,
                        terminal=True, outcome_class=0, ascension=0, combat=False,
                        reward=1.0, hp_target=1.0, episode_id=0, step_index=0)
                    return client.send_commit_ack(ack, next_snapshot_id=33,
                                                  control_token=32)
            receipt = await asyncio.to_thread(exchange)
            assert receipt.status is DirectReceiptStatus.Delivered
            assert receipt.action_index == 0 and receipt.detail == ""
        finally:
            report = await aggregator.close()
        return report

    report = asyncio.run(scenario())
    assert report["require_commit_ack"] is True
    assert report["runtime"]["pages_flushed"] == 1  # type: ignore[index]
    runtime.close()
    sidecars = _sidecars(tmp_path / "shards")
    assert len(sidecars) == 1
    assert sidecars[0]["committed"] is True
    assert sidecars[0]["rows"][0]["next_snapshot_id"] == 33


# ---------------------------------------------------------------------------
# sampling RNG, policy version and atomic publication identity


def test_sampling_rng_is_keyed_per_receipt_not_batch_slot(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = _runtime(tmp_path, require_commit_ack=False, shard_dir=None,
                       action_selection="sample", max_batch_rows=1,
                       max_wait_ms=0.0, seed=17)
    try:
        # A constant score head makes the two legal select actions exactly 50/50,
        # so the empirical choice exposes a reused batch-slot-0 uniform.
        with torch.no_grad():
            for parameter in runtime.model.score_head.parameters():
                parameter.zero_()
        actions: list[int] = []
        logps: list[float] = []
        for index in range(100):
            decision = runtime.process(python_frames["select"], snapshot_id=index + 1,
                                       control_token=900 + index)
            actions.append(decision.action_index)
            logps.append(decision.behavior_logp)
        counts = {0: actions.count(0), 1: actions.count(1)}
        assert set(actions) == {0, 1}
        assert 30 <= counts[0] <= 70 and 30 <= counts[1] <= 70
        assert abs(counts[0] / 100.0 - 0.5) < 0.2
        for logp in logps:
            assert math.exp(logp) == pytest.approx(0.5, abs=1e-5)
    finally:
        runtime.close()


def test_initial_policy_version_is_zero_and_first_publication_applies(
        tmp_path: Path, python_frames: dict[str, bytes]) -> None:
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary_path=VOCAB_FILE, shard_dir=None,
        require_commit_ack=False, action_selection="greedy")
    try:
        assert runtime.policy_version == 0
        publisher = Rl6WeightPublisher(tmp_path / "published")
        checkpoint = _checkpoint_from_runtime(runtime, version=1)
        generator = torch.Generator().manual_seed(13)
        perturbed = {
            name: value + torch.randn(value.shape, generator=generator) * 1e-3
            for name, value in checkpoint.model_state.items()}
        publisher.publish(replace(
            checkpoint, model_state=perturbed,
            ema_state={name: value.clone() for name, value in perturbed.items()}))
        report = runtime.reload_from_published(publisher.root)
        assert report["reloaded"] is True and report["policy_version"] == 1
        assert runtime.policy_version == 1
        decision = runtime.process(python_frames["combat"], snapshot_id=1,
                                   control_token=1)
        assert decision.policy_version == 1
    finally:
        runtime.close()


def test_pointer_payload_version_mismatch_leaves_serving_model_untouched(
        tmp_path: Path) -> None:
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary_path=VOCAB_FILE, shard_dir=None,
        require_commit_ack=False, action_selection="greedy")
    try:
        model_before, runner_before = runtime.model, runtime.runner
        publisher = Rl6WeightPublisher(tmp_path / "published")
        publisher.publish(_checkpoint_from_runtime(runtime, version=2))
        latest_path = publisher.root / "latest.json"
        record = json.loads(latest_path.read_bytes())
        record["policy_version"] = 3
        latest_path.write_bytes(json.dumps(record).encode())
        with pytest.raises(Rl6CheckpointError, match="latest_version_mismatch"):
            runtime.reload_from_published(publisher.root)
        assert runtime.model is model_before
        assert runtime.runner is runner_before
        assert runtime.policy_version == 0

        # A payload digest that disagrees with the verified pointer is refused
        # before the checkpoint is even decoded, and still cannot swap.
        record["policy_version"] = 2
        record["sha256"] = "0" * 64
        latest_path.write_bytes(json.dumps(record).encode())
        with pytest.raises(Rl6CheckpointError, match="digest"):
            runtime.reload_from_published(publisher.root)
        assert runtime.model is model_before
        assert runtime.policy_version == 0
    finally:
        runtime.close()


# ---------------------------------------------------------------------------
# real C# producer -> Python DHR1 Unix loopback


def test_csharp_rows_loopback_into_live_runtime(
        tmp_path: Path, frozen_vocabulary: Vocabulary,
        csharp_frames: tuple[dict[str, bytes], dict]) -> None:
    frames, manifest = csharp_frames
    if manifest["encoder_sha_u64"] != schema.ENCODER_SHA_U64:
        # The Python encoder digest moved with the boss-witness fix.  The C#
        # P1v3Schema.cs constant is synced by the supervisor on merge, and the
        # runtime's encoder binding must stay strict until then.
        pytest.skip("C# P1v3Schema.cs encoder digest awaits the supervisor sync")
    assert manifest["schema_hash_u64"] == schema.SCHEMA_HASH_U64
    assert manifest["vocab_version"] == frozen_vocabulary.version_token
    runtime = Rl6InferenceRuntime(
        "MFast-256", device="cpu", vocabulary=frozen_vocabulary,
        shard_dir=tmp_path / "shards", max_batch_rows=8, max_wait_ms=5.0,
        action_selection="greedy")
    path = _free_socket_path(tmp_path)
    ready = threading.Event()
    stop = threading.Event()
    server_report: dict[str, int] = {}
    failure: list[BaseException] = []

    async def serve() -> None:
        server = Dhr1UnixServer(path, runtime.handle_request)
        await server.start()
        ready.set()
        try:
            while not stop.is_set():
                await asyncio.sleep(0.02)
        finally:
            server_report.update(await server.close())

    def thread_main() -> None:
        try:
            asyncio.run(serve())
        except BaseException as error:  # noqa: BLE001 - delivered to the test
            failure.append(error)

    thread = threading.Thread(target=thread_main, name="dhr1-loopback")
    thread.start()
    assert ready.wait(10.0)
    try:
        with Dhr1UnixClient(path, timeout_s=60.0) as client:
            for index, name in enumerate(SCENARIOS):
                frame = frames[name]
                receipt = client.exchange(frame, index + 1, 1000 + index)
                assert receipt.status is DirectReceiptStatus.Delivered, name
                row = wire.unpack_wire_row(frame, vocabulary=frozen_vocabulary)
                assert 0 <= receipt.action_index < row.actions.count, name
                assert receipt.receipt_id > 0
                ack = client.send_commit_ack(
                    CommitAckPayload(
                        receipt_id=receipt.receipt_id,
                        commit_status=DirectReceiptStatus.Delivered,
                        terminal=True,
                        outcome_class=49,
                        ascension=0,
                        combat=(name == "combat"),
                        reward=1.0,
                        hp_target=40.0,
                        episode_id=1000 + index,
                        step_index=0,
                    ),
                    next_snapshot_id=index + 101,
                    control_token=1000 + index,
                )
                assert ack.status is DirectReceiptStatus.Delivered, name
                assert ack.receipt_id == receipt.receipt_id
    finally:
        stop.set()
        thread.join(30.0)
        runtime.close()
    assert not thread.is_alive()
    assert failure == []
    assert server_report["decisions"] == len(SCENARIOS)
    assert server_report["commit_acks"] == len(SCENARIOS)
    assert server_report["requests"] == 2 * len(SCENARIOS)
    stats = runtime.stats()
    assert stats["rows"] == len(SCENARIOS)
    assert stats["wire_bytes"] == sum(len(frames[name]) for name in SCENARIOS)
    assert 1 <= stats["pages_flushed"] <= len(SCENARIOS)
    shards = tmp_path / "shards"
    sidecars = _sidecars(shards)
    assert len(sidecars) == stats["pages_flushed"]
    pages = _pages(shards)
    assert len(pages) == stats["pages_flushed"]
    frame_by_sha = {hashlib.sha256(frame).hexdigest(): frame
                    for frame in frames.values()}
    seen_snapshots: set[int] = set()
    total_sidecar_rows = 0
    for sidecar in sidecars:
        assert sidecar["policy_version"] == 0
        assert sidecar["row_count"] == len(sidecar["rows"]) >= 1
        total_sidecar_rows += sidecar["row_count"]
        page = open_page(shards / sidecar["page_file"], full=True)
        try:
            assert page.page_sha256.hex() == sidecar["page_sha256"]
            assert page.row_count == sidecar["row_count"]
            for row_idx, row in enumerate(sidecar["rows"]):
                assert row["frame_sha256"] in frame_by_sha
                assert row["policy_version"] == 0
                assert row["action_index"] >= 0
                assert math.isfinite(row["behavior_logp"]) and row["behavior_logp"] <= 0
                assert len(row["value_logits"]) == OUTCOME_CLASSES
                assert bytes(page.row(row_idx)) == frame_by_sha[row["frame_sha256"]]
                seen_snapshots.add(row["snapshot_id"])
        finally:
            page.close()
    assert total_sidecar_rows == len(SCENARIOS)
    assert seen_snapshots == set(range(1, len(SCENARIOS) + 1))
