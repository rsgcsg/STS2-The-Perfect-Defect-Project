using System.Buffers;
using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Text;

namespace DirectHost.Core.Host;

public enum DirectReceiptStatus : byte
{
    Delivered = 1,
    NotStarted = 2,
    Unknown = 3,
    EnvCrash = 4,
}

public readonly record struct DirectReceipt(
    DirectReceiptStatus Status,
    ushort ActionIndex,
    ulong ReceiptId,
    string Detail)
{
    public bool IsRetryable => Status == DirectReceiptStatus.NotStarted;
}

/// <summary>
/// One native commit acknowledgement.  The payload is the fixed 48-byte
/// little-endian <c>&lt;QBBHBBHffQQII&gt;</c> record from the locked DHR1
/// CommitAck contract; it is separate from the 32-byte request header.
/// </summary>
public readonly record struct DirectCommitAck(
    ulong ReceiptId,
    DirectReceiptStatus CommitStatus,
    bool Terminal,
    ushort OutcomeClass,
    byte Ascension,
    bool Combat,
    float Reward,
    float HpTarget,
    ulong EpisodeId,
    ulong StepIndex,
    uint NextFlags)
{
    public const uint HasSuccessorFlag = 1u;
    /// <summary>Episode came from a B2 <c>died_later</c> problem save.</summary>
    public const uint ProblemSaveFlag = 2u;
    /// <summary>Episode started by loading any map save (general or problem).</summary>
    public const uint SaveStartFlag = 4u;
    /// <summary>Episode hit its configured step cap (non-terminal truncation).</summary>
    public const uint TruncatedFlag = 8u;
    public const uint SupportedNextFlags =
        HasSuccessorFlag | ProblemSaveFlag | SaveStartFlag | TruncatedFlag;

    public bool HasSuccessor => (NextFlags & HasSuccessorFlag) != 0;
    public bool ProblemSave => (NextFlags & ProblemSaveFlag) != 0;
    public bool SaveStart => (NextFlags & SaveStartFlag) != 0;
    public bool Truncated => (NextFlags & TruncatedFlag) != 0;
}

public sealed class DirectBinaryProtocolException : DirectHostSessionException
{
    public DirectBinaryProtocolException(string detail)
        : base("transport_protocol", detail)
    {
    }
}

/// <summary>
/// Length-prefixed binary DHR1 client for Unix-domain sockets and cross-node
/// TCP.  One request is
/// <c>magic|version|flags|frame_len|snapshot_id|control_token|reserved</c>
/// followed by the exact P1v3 row bytes.  The response carries the only
/// decision output: a status, an action index and a receipt id.
/// </summary>
public sealed class DirectBinaryTransport : IDisposable
{
    private enum EndpointKind
    {
        Unix,
        Tcp,
    }

    private readonly EndpointKind _kind;
    private readonly string _socketPath;
    private readonly string _host;
    private readonly int _port;
    private readonly int _timeoutMs;
    private readonly ushort _armFlags;
    private Socket? _socket;
    private NetworkStream? _stream;
    private byte[] _request = Array.Empty<byte>();
    private byte[] _responseHeader = Array.Empty<byte>();

    /// <summary>
    /// Accepts a Unix socket path (<c>/path/to.sock</c> or
    /// <c>unix:///path/to.sock</c>) or a cross-node TCP endpoint
    /// (<c>tcp://host:port</c>).  The wire contract is identical on both: the
    /// 32-byte DHR1 header, 48-byte CommitAck and 24-byte response header.
    /// </summary>
    public DirectBinaryTransport(string endpoint, int timeoutMs = 60000, ushort armFlags = 0)
    {
        if (string.IsNullOrWhiteSpace(endpoint))
        {
            throw new ArgumentException("endpoint is required", nameof(endpoint));
        }
        if ((armFlags & DirectBinaryProtocol.MessageTypeMask) != 0)
        {
            throw new ArgumentException("armFlags must not overlap message type bits", nameof(armFlags));
        }
        _timeoutMs = timeoutMs;
        _armFlags = armFlags;
        if (endpoint.StartsWith("tcp://", StringComparison.OrdinalIgnoreCase))
        {
            var authority = endpoint["tcp://".Length..];
            if (authority.Length == 0 || authority.Contains('/'))
            {
                throw new ArgumentException("tcp endpoint must be tcp://host:port",
                    nameof(endpoint));
            }
            var split = authority.LastIndexOf(':');
            if (split <= 0 || split == authority.Length - 1)
            {
                throw new ArgumentException("tcp endpoint must name host and port",
                    nameof(endpoint));
            }
            _host = authority[..split].Trim('[', ']');
            if (!int.TryParse(authority[(split + 1)..], out _port)
                || _port is < 1 or > 65535)
            {
                throw new ArgumentException("tcp port is outside 1..65535", nameof(endpoint));
            }
            _kind = EndpointKind.Tcp;
            _socketPath = string.Empty;
        }
        else
        {
            _socketPath = endpoint.StartsWith("unix://", StringComparison.OrdinalIgnoreCase)
                ? endpoint["unix://".Length..]
                : endpoint;
            if (_socketPath.Length == 0)
            {
                throw new ArgumentException("unix socket path is required", nameof(endpoint));
            }
            _kind = EndpointKind.Unix;
            _host = string.Empty;
            _port = 0;
        }
    }

    public int RequestCount { get; private set; }

    public bool IsTcp => _kind == EndpointKind.Tcp;

    public string Endpoint => _kind == EndpointKind.Tcp
        ? $"tcp://{_host}:{_port}" : _socketPath;

    public void Connect()
    {
        if (_stream is not null)
        {
            return;
        }
        var socket = _kind == EndpointKind.Tcp
            ? ConnectTcp()
            : new Socket(AddressFamily.Unix, SocketType.Stream,
                ProtocolType.Unspecified);
        socket.SendTimeout = _timeoutMs;
        socket.ReceiveTimeout = _timeoutMs;
        try
        {
            if (_kind == EndpointKind.Tcp)
            {
                // TCP_NODELAY keeps one frame/one response from waiting on Nagle.
                socket.NoDelay = true;
            }
            else
            {
                socket.Connect(new UnixDomainSocketEndPoint(_socketPath));
            }
            _socket = socket;
            _stream = new NetworkStream(socket, ownsSocket: true);
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }

    private Socket ConnectTcp()
    {
        IPAddress[] addresses;
        try
        {
            addresses = IPAddress.TryParse(_host, out var literal)
                ? new[] { literal } : Dns.GetHostAddresses(_host);
        }
        catch (SocketException error)
        {
            throw new IOException($"tcp host resolution failed: {_host}", error);
        }
        foreach (var address in addresses)
        {
            var socket = new Socket(address.AddressFamily, SocketType.Stream,
                ProtocolType.Tcp)
            {
                NoDelay = true,
                SendTimeout = _timeoutMs,
                ReceiveTimeout = _timeoutMs,
            };
            try
            {
                socket.Connect(new IPEndPoint(address, _port));
                return socket;
            }
            catch
            {
                socket.Dispose();
            }
        }
        throw new IOException($"tcp endpoint unreachable: {_host}:{_port}");
    }

    public DirectReceipt Exchange(ReadOnlySpan<byte> frame, ulong snapshotId,
        ulong controlToken)
    {
        if (frame.Length == 0)
        {
            throw new DirectBinaryProtocolException("empty frame");
        }
        try
        {
            Connect();
        }
        catch (Exception error) when (error is IOException or SocketException
                                          or ObjectDisposedException)
        {
            throw new DirectHostEnvCrashException(error.Message);
        }
        var total = DirectBinaryProtocol.RequestHeaderBytes + frame.Length;
        var request = EnsureRequestBuffer(total);
        DirectBinaryProtocol.WriteRequest(request, frame, snapshotId, controlToken, _armFlags);
        try
        {
            _stream!.Write(request);
            _stream.Flush();
            var receipt = ReadResponseHeader();
            string detail = string.Empty;
            if (receipt.DetailLength != 0)
            {
                var detailBytes = new byte[receipt.DetailLength];
                _stream.ReadExactly(detailBytes, 0, detailBytes.Length);
                detail = Encoding.UTF8.GetString(detailBytes);
            }
            RequestCount++;
            return new DirectReceipt(receipt.Status, receipt.ActionIndex, receipt.ReceiptId,
                detail);
        }
        catch (Exception error) when (error is IOException or SocketException
                                          or ObjectDisposedException)
        {
            throw new DirectHostEnvCrashException(error.Message);
        }
    }

    /// <summary>
    /// Send exactly one CommitAck request and verify the standard Delivered
    /// response.  The request uses the pooled buffer; the normal detail_len=0
    /// path performs no allocation after warmup.
    /// </summary>
    public void SendCommitAck(in DirectCommitAck ack, ulong nextSnapshotId,
        ulong controlToken)
    {
        try
        {
            Connect();
        }
        catch (Exception error) when (error is IOException or SocketException
                                          or ObjectDisposedException)
        {
            throw new DirectHostEnvCrashException(error.Message);
        }
        var total = DirectBinaryProtocol.RequestHeaderBytes +
                    DirectBinaryProtocol.CommitAckPayloadBytes;
        var request = EnsureRequestBuffer(total);
        DirectBinaryProtocol.WriteCommitAckRequest(request, ack, nextSnapshotId,
            controlToken, _armFlags);
        try
        {
            _stream!.Write(request);
            _stream.Flush();
            var response = ReadResponseHeader();
            if (response.Status != DirectReceiptStatus.Delivered)
            {
                throw new DirectBinaryProtocolException(
                    $"commit ack was refused with status {(byte)response.Status}");
            }
            if (response.ActionIndex != 0)
            {
                throw new DirectBinaryProtocolException(
                    "commit ack response must not name an action");
            }
            if (response.ReceiptId != ack.ReceiptId)
            {
                throw new DirectBinaryProtocolException(
                    $"commit ack receipt {ack.ReceiptId} != response {response.ReceiptId}");
            }
            if (response.DetailLength != 0)
            {
                throw new DirectBinaryProtocolException(
                    "commit ack response must not carry detail bytes");
            }
            RequestCount++;
        }
        catch (DirectBinaryProtocolException)
        {
            throw;
        }
        catch (Exception error) when (error is IOException or SocketException
                                          or ObjectDisposedException)
        {
            throw new DirectHostEnvCrashException(error.Message);
        }
    }

    private Span<byte> EnsureRequestBuffer(int total)
    {
        if (_request.Length < total)
        {
            if (_request.Length != 0)
            {
                ArrayPool<byte>.Shared.Return(_request, clearArray: false);
            }
            _request = ArrayPool<byte>.Shared.Rent(total);
        }
        return _request.AsSpan(0, total);
    }

    private (DirectReceiptStatus Status, ushort ActionIndex, ulong ReceiptId,
        uint DetailLength) ReadResponseHeader()
    {
        if (_responseHeader.Length < DirectBinaryProtocol.ResponseHeaderBytes)
        {
            _responseHeader = new byte[DirectBinaryProtocol.ResponseHeaderBytes];
        }
        _stream!.ReadExactly(_responseHeader, 0, DirectBinaryProtocol.ResponseHeaderBytes);
        var receipt = DirectBinaryProtocol.ReadResponseHeader(_responseHeader);
        if (receipt.DetailLength > 1 << 20)
        {
            throw new DirectBinaryProtocolException("response detail is too large");
        }
        return receipt;
    }

    public void Dispose()
    {
        _stream?.Dispose();
        _stream = null;
        _socket?.Dispose();
        _socket = null;
        if (_request.Length != 0)
        {
            ArrayPool<byte>.Shared.Return(_request, clearArray: false);
            _request = Array.Empty<byte>();
        }
    }
}

public static class DirectBinaryProtocol
{
    public static ReadOnlySpan<byte> Magic => "DHR1"u8;
    public const ushort Version = 1;
    public const ushort MessageTypeMask = 0x0003;
    public const ushort CommitAckFlags = 1;
    public const ushort GreedyArmFlag = 0x0004;
    public const ushort ControlArmFlag = 0x0008;
    public const int RequestHeaderBytes = 32;
    public const int ResponseHeaderBytes = 24;
    public const int CommitAckPayloadBytes = 48;

    public static void WriteRequest(Span<byte> destination, ReadOnlySpan<byte> frame,
        ulong snapshotId, ulong controlToken, ushort extraFlags = 0)
    {
        if (destination.Length != RequestHeaderBytes + frame.Length)
        {
            throw new ArgumentException("request buffer has the wrong size",
                nameof(destination));
        }
        Magic.CopyTo(destination);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[4..], Version);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[6..], (ushort)(extraFlags & ~MessageTypeMask));
        BinaryPrimitives.WriteUInt32LittleEndian(destination[8..], checked((uint)frame.Length));
        BinaryPrimitives.WriteUInt64LittleEndian(destination[12..], snapshotId);
        BinaryPrimitives.WriteUInt64LittleEndian(destination[20..], controlToken);
        BinaryPrimitives.WriteUInt32LittleEndian(destination[28..], 0);
        frame.CopyTo(destination[RequestHeaderBytes..]);
    }

    /// <summary>
    /// Write one CommitAck request: the unchanged 32-byte header with
    /// <c>flags = 1 | extraFlags</c> and <c>frame_len = 48</c>, followed by the fixed
    /// little-endian CommitAck payload.
    /// </summary>
    public static void WriteCommitAckRequest(Span<byte> destination,
        in DirectCommitAck ack, ulong snapshotId, ulong controlToken,
        ushort extraFlags = 0)
    {
        if (destination.Length != RequestHeaderBytes + CommitAckPayloadBytes)
        {
            throw new ArgumentException("commit ack buffer has the wrong size",
                nameof(destination));
        }
        Magic.CopyTo(destination);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[4..], Version);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[6..], (ushort)(CommitAckFlags | (extraFlags & ~MessageTypeMask)));
        BinaryPrimitives.WriteUInt32LittleEndian(destination[8..], CommitAckPayloadBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(destination[12..], snapshotId);
        BinaryPrimitives.WriteUInt64LittleEndian(destination[20..], controlToken);
        BinaryPrimitives.WriteUInt32LittleEndian(destination[28..], 0);
        WriteCommitAckPayload(destination[RequestHeaderBytes..], ack);
    }

    public static void WriteCommitAckPayload(Span<byte> payload, in DirectCommitAck ack)
    {
        if (payload.Length != CommitAckPayloadBytes)
        {
            throw new ArgumentException("commit ack payload has the wrong size",
                nameof(payload));
        }
        if (ack.CommitStatus is < DirectReceiptStatus.Delivered
            or > DirectReceiptStatus.EnvCrash)
        {
            throw new ArgumentOutOfRangeException(nameof(ack),
                "commit status is outside the DHR1 receipt enum");
        }
        if (ack.OutcomeClass > 52)
        {
            throw new ArgumentOutOfRangeException(nameof(ack),
                "outcome class is outside 0..52");
        }
        if (ack.Ascension > 10)
        {
            throw new ArgumentOutOfRangeException(nameof(ack),
                "ascension is outside 0..10");
        }
        if (!float.IsFinite(ack.Reward) || !float.IsFinite(ack.HpTarget))
        {
            throw new ArgumentOutOfRangeException(nameof(ack),
                "commit ack reward/hp must be finite");
        }
        if ((ack.NextFlags & ~DirectCommitAck.SupportedNextFlags) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(ack),
                "next_flags has unsupported bits");
        }
        BinaryPrimitives.WriteUInt64LittleEndian(payload, ack.ReceiptId);
        payload[8] = (byte)ack.CommitStatus;
        payload[9] = ack.Terminal ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteUInt16LittleEndian(payload[10..], ack.OutcomeClass);
        payload[12] = ack.Ascension;
        payload[13] = ack.Combat ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteUInt16LittleEndian(payload[14..], 0);
        BinaryPrimitives.WriteSingleLittleEndian(payload[16..], ack.Reward);
        BinaryPrimitives.WriteSingleLittleEndian(payload[20..], ack.HpTarget);
        BinaryPrimitives.WriteUInt64LittleEndian(payload[24..], ack.EpisodeId);
        BinaryPrimitives.WriteUInt64LittleEndian(payload[32..], ack.StepIndex);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[40..], ack.NextFlags);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[44..], 0);
    }

    public static DirectCommitAck ReadCommitAckPayload(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != CommitAckPayloadBytes)
        {
            throw new DirectBinaryProtocolException(
                "commit ack payload has the wrong size");
        }
        var status = (DirectReceiptStatus)payload[8];
        if (status is < DirectReceiptStatus.Delivered or > DirectReceiptStatus.EnvCrash)
        {
            throw new DirectBinaryProtocolException(
                $"unknown commit ack status {(byte)status}");
        }
        if (payload[9] > 1)
        {
            throw new DirectBinaryProtocolException("commit ack terminal is not a bool");
        }
        var outcomeClass = BinaryPrimitives.ReadUInt16LittleEndian(payload[10..]);
        if (outcomeClass > 52)
        {
            throw new DirectBinaryProtocolException("commit ack outcome class exceeds 52");
        }
        if (payload[12] > 10)
        {
            throw new DirectBinaryProtocolException("commit ack ascension exceeds 10");
        }
        if (payload[13] > 1)
        {
            throw new DirectBinaryProtocolException("commit ack combat is not a bool");
        }
        if (BinaryPrimitives.ReadUInt16LittleEndian(payload[14..]) != 0)
        {
            throw new DirectBinaryProtocolException("commit ack reserved_u16 must be zero");
        }
        var reward = BinaryPrimitives.ReadSingleLittleEndian(payload[16..]);
        var hpTarget = BinaryPrimitives.ReadSingleLittleEndian(payload[20..]);
        if (!float.IsFinite(reward) || !float.IsFinite(hpTarget))
        {
            throw new DirectBinaryProtocolException("commit ack reward/hp is not finite");
        }
        var nextFlags = BinaryPrimitives.ReadUInt32LittleEndian(payload[40..]);
        if ((nextFlags & ~DirectCommitAck.SupportedNextFlags) != 0)
        {
            throw new DirectBinaryProtocolException("commit ack next_flags has unknown bits");
        }
        if (BinaryPrimitives.ReadUInt32LittleEndian(payload[44..]) != 0)
        {
            throw new DirectBinaryProtocolException("commit ack reserved_u32 must be zero");
        }
        return new DirectCommitAck(
            BinaryPrimitives.ReadUInt64LittleEndian(payload),
            status,
            payload[9] == 1,
            outcomeClass,
            payload[12],
            payload[13] == 1,
            reward,
            hpTarget,
            BinaryPrimitives.ReadUInt64LittleEndian(payload[24..]),
            BinaryPrimitives.ReadUInt64LittleEndian(payload[32..]),
            nextFlags);
    }

    public static (DirectReceiptStatus Status, ushort ActionIndex, ulong ReceiptId,
        uint DetailLength) ReadResponseHeader(ReadOnlySpan<byte> header)
    {
        if (header.Length != ResponseHeaderBytes)
        {
            throw new DirectBinaryProtocolException("response header has the wrong size");
        }
        if (!header[..4].SequenceEqual(Magic))
        {
            throw new DirectBinaryProtocolException("bad response magic");
        }
        if (BinaryPrimitives.ReadUInt16LittleEndian(header[4..]) != Version)
        {
            throw new DirectBinaryProtocolException("bad response version");
        }
        if (header[7] != 0)
        {
            throw new DirectBinaryProtocolException(
                "response reserved byte 7 must be zero");
        }
        if (header[10] != 0 || header[11] != 0)
        {
            throw new DirectBinaryProtocolException(
                "response reserved bytes 10-11 must be zero");
        }
        var status = (DirectReceiptStatus)header[6];
        if (status is < DirectReceiptStatus.Delivered or > DirectReceiptStatus.EnvCrash)
        {
            throw new DirectBinaryProtocolException($"unknown receipt status {(byte)status}");
        }
        return (
            status,
            BinaryPrimitives.ReadUInt16LittleEndian(header[8..]),
            BinaryPrimitives.ReadUInt64LittleEndian(header[12..]),
            BinaryPrimitives.ReadUInt32LittleEndian(header[20..]));
    }

    public static void WriteResponse(Span<byte> header, DirectReceiptStatus status,
        ushort actionIndex, ulong receiptId, uint detailLength)
    {
        if (header.Length != ResponseHeaderBytes)
        {
            throw new ArgumentException("response header has the wrong size", nameof(header));
        }
        Magic.CopyTo(header);
        BinaryPrimitives.WriteUInt16LittleEndian(header[4..], Version);
        header[6] = (byte)status;
        header[7] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(header[8..], actionIndex);
        BinaryPrimitives.WriteUInt16LittleEndian(header[10..], 0);
        BinaryPrimitives.WriteUInt64LittleEndian(header[12..], receiptId);
        BinaryPrimitives.WriteUInt32LittleEndian(header[20..], detailLength);
    }
}
