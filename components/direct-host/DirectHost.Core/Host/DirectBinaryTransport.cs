using System.Buffers;
using System.Buffers.Binary;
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

public sealed class DirectBinaryProtocolException : DirectHostSessionException
{
    public DirectBinaryProtocolException(string detail)
        : base("transport_protocol", detail)
    {
    }
}

/// <summary>
/// Length-prefixed binary Unix-domain-socket client.  One request is
/// <c>magic|version|flags|frame_len|snapshot_id|control_token|reserved</c>
/// followed by the exact P1v3 row bytes.  The response carries the only
/// decision output: a status, an action index and a receipt id.
/// </summary>
public sealed class DirectBinaryTransport : IDisposable
{
    private readonly string _socketPath;
    private readonly int _timeoutMs;
    private Socket? _socket;
    private NetworkStream? _stream;
    private byte[] _request = Array.Empty<byte>();
    private byte[] _responseHeader = Array.Empty<byte>();

    public DirectBinaryTransport(string socketPath, int timeoutMs = 5000)
    {
        if (string.IsNullOrWhiteSpace(socketPath))
        {
            throw new ArgumentException("socket path is required", nameof(socketPath));
        }
        _socketPath = socketPath;
        _timeoutMs = timeoutMs;
    }

    public int RequestCount { get; private set; }

    public void Connect()
    {
        if (_stream is not null)
        {
            return;
        }
        var socket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
        {
            SendTimeout = _timeoutMs,
            ReceiveTimeout = _timeoutMs,
        };
        try
        {
            socket.Connect(new UnixDomainSocketEndPoint(_socketPath));
            _socket = socket;
            _stream = new NetworkStream(socket, ownsSocket: true);
        }
        catch
        {
            socket.Dispose();
            throw;
        }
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
        if (_request.Length < total)
        {
            if (_request.Length != 0)
            {
                ArrayPool<byte>.Shared.Return(_request, clearArray: false);
            }
            _request = ArrayPool<byte>.Shared.Rent(total);
        }
        var request = _request.AsSpan(0, total);
        DirectBinaryProtocol.WriteRequest(request, frame, snapshotId, controlToken);
        try
        {
            _stream!.Write(request);
            _stream.Flush();
            if (_responseHeader.Length < DirectBinaryProtocol.ResponseHeaderBytes)
            {
                _responseHeader = new byte[DirectBinaryProtocol.ResponseHeaderBytes];
            }
            _stream.ReadExactly(_responseHeader, 0, DirectBinaryProtocol.ResponseHeaderBytes);
            var receipt = DirectBinaryProtocol.ReadResponseHeader(_responseHeader);
            if (receipt.DetailLength > 1 << 20)
            {
                throw new DirectBinaryProtocolException("response detail is too large");
            }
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
    public const int RequestHeaderBytes = 32;
    public const int ResponseHeaderBytes = 24;

    public static void WriteRequest(Span<byte> destination, ReadOnlySpan<byte> frame,
        ulong snapshotId, ulong controlToken)
    {
        if (destination.Length != RequestHeaderBytes + frame.Length)
        {
            throw new ArgumentException("request buffer has the wrong size",
                nameof(destination));
        }
        Magic.CopyTo(destination);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[4..], Version);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[6..], 0);
        BinaryPrimitives.WriteUInt32LittleEndian(destination[8..], checked((uint)frame.Length));
        BinaryPrimitives.WriteUInt64LittleEndian(destination[12..], snapshotId);
        BinaryPrimitives.WriteUInt64LittleEndian(destination[20..], controlToken);
        BinaryPrimitives.WriteUInt32LittleEndian(destination[28..], 0);
        frame.CopyTo(destination[RequestHeaderBytes..]);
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
