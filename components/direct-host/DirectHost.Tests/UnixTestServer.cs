using System.Buffers.Binary;
using System.Net.Sockets;
using System.Text;
using DirectHost.Core.Host;

namespace DirectHost.Tests;

/// <summary>A one-connection synchronous aggregator stub for the binary protocol.</summary>
internal sealed class UnixTestServer : IDisposable
{
    private readonly string _path;
    private readonly int _expectedRequests;
    private readonly Func<int, byte[], DirectReceipt> _handler;
    private readonly Socket _listener;
    private readonly Task _task;
    private readonly List<byte[]> _frames = new();
    private readonly List<byte[]> _commitAcks = new();
    private readonly List<ulong> _snapshots = new();
    private readonly List<ulong> _tokens = new();
    private int _connections;
    private int _requests;
    private int _committed;

    public UnixTestServer(string path, int expectedRequests,
        Func<int, byte[], DirectReceipt> handler)
    {
        _path = path;
        _expectedRequests = expectedRequests;
        _handler = handler;
        if (File.Exists(path))
        {
            File.Delete(path);
        }
        _listener = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        _listener.Bind(new UnixDomainSocketEndPoint(path));
        _listener.Listen(1);
        _task = Task.Run(Run);
    }

    public int Connections => Volatile.Read(ref _connections);
    public int Requests => Volatile.Read(ref _requests);
    public int CommitAcks => Volatile.Read(ref _committed);

    public byte[][] Frames()
    {
        lock (_frames)
        {
            return _frames.ToArray();
        }
    }

    public byte[][] CommitAckPayloads()
    {
        lock (_frames)
        {
            return _commitAcks.ToArray();
        }
    }

    public ulong[] Snapshots()
    {
        lock (_frames)
        {
            return _snapshots.ToArray();
        }
    }

    public ulong[] Tokens()
    {
        lock (_frames)
        {
            return _tokens.ToArray();
        }
    }

    private void Run()
    {
        try
        {
            using var client = _listener.Accept();
            Interlocked.Increment(ref _connections);
            using var stream = new NetworkStream(client, ownsSocket: false);
            while (true)
            {
                // Decisions are expected quickly.  After the last expected
                // decision the session may still send its CommitAck; give that
                // one request a short window, then stop without blocking the
                // test host teardown.
                var timeoutMicroseconds = Volatile.Read(ref _requests) >= _expectedRequests
                    ? 1_000_000 : 5_000_000;
                if (!client.Poll(timeoutMicroseconds, SelectMode.SelectRead))
                {
                    return;
                }
                var header = new byte[DirectBinaryProtocol.RequestHeaderBytes];
                if (!ReadExactly(stream, header))
                {
                    return;
                }
                if (!header.AsSpan(0, 4).SequenceEqual(DirectBinaryProtocol.Magic))
                {
                    return;
                }
                var flags = BinaryPrimitives.ReadUInt16LittleEndian(header.AsSpan(6));
                var frameLength = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(
                    header.AsSpan(8)));
                var frame = new byte[frameLength];
                if (!ReadExactly(stream, frame))
                {
                    return;
                }
                var snapshot = BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(12));
                var token = BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(20));
                if (flags == DirectBinaryProtocol.CommitAckFlags)
                {
                    if (frame.Length != DirectBinaryProtocol.CommitAckPayloadBytes)
                    {
                        return;
                    }
                    var receiptId = BinaryPrimitives.ReadUInt64LittleEndian(frame);
                    lock (_frames)
                    {
                        _commitAcks.Add(frame);
                    }
                    Interlocked.Increment(ref _committed);
                    var ackResponse = new byte[DirectBinaryProtocol.ResponseHeaderBytes];
                    DirectBinaryProtocol.WriteResponse(ackResponse,
                        DirectReceiptStatus.Delivered, 0, receiptId, 0);
                    stream.Write(ackResponse, 0, ackResponse.Length);
                    stream.Flush();
                    continue;
                }
                lock (_frames)
                {
                    _frames.Add(frame);
                    _snapshots.Add(snapshot);
                    _tokens.Add(token);
                }
                var requestIndex = Interlocked.Increment(ref _requests) - 1;
                var receipt = _handler(requestIndex, frame);
                var detail = Encoding.UTF8.GetBytes(receipt.Detail ?? string.Empty);
                var response = new byte[DirectBinaryProtocol.ResponseHeaderBytes];
                DirectBinaryProtocol.WriteResponse(response, receipt.Status,
                    receipt.ActionIndex, receipt.ReceiptId, (uint)detail.Length);
                stream.Write(response, 0, response.Length);
                if (detail.Length != 0)
                {
                    stream.Write(detail, 0, detail.Length);
                }
                stream.Flush();
            }
        }
        catch (Exception)
        {
            // The test assertions own failures; a closed test socket is expected.
        }
    }

    private static bool ReadExactly(NetworkStream stream, byte[] buffer)
    {
        var offset = 0;
        while (offset < buffer.Length)
        {
            var read = stream.Read(buffer, offset, buffer.Length - offset);
            if (read == 0) return false;
            offset += read;
        }
        return true;
    }

    public void Dispose()
    {
        try
        {
            _listener.Dispose();
        }
        catch (Exception)
        {
            // best effort
        }
        try
        {
            _task.Wait(TimeSpan.FromSeconds(8));
        }
        catch (Exception)
        {
            // best effort
        }
        try
        {
            if (File.Exists(_path))
            {
                File.Delete(_path);
            }
        }
        catch (Exception)
        {
            // best effort
        }
    }
}
