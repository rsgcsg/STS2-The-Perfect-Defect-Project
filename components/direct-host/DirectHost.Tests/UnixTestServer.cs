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
    private readonly List<ulong> _snapshots = new();
    private readonly List<ulong> _tokens = new();
    private int _connections;
    private int _requests;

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

    public byte[][] Frames()
    {
        lock (_frames)
        {
            return _frames.ToArray();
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
            for (var index = 0; index < _expectedRequests; index++)
            {
                var header = new byte[DirectBinaryProtocol.RequestHeaderBytes];
                stream.ReadExactly(header, 0, header.Length);
                if (!header.AsSpan(0, 4).SequenceEqual(DirectBinaryProtocol.Magic))
                {
                    return;
                }
                var frameLength = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(
                    header.AsSpan(8)));
                var frame = new byte[frameLength];
                stream.ReadExactly(frame, 0, frame.Length);
                var snapshot = BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(12));
                var token = BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(20));
                lock (_frames)
                {
                    _frames.Add(frame);
                    _snapshots.Add(snapshot);
                    _tokens.Add(token);
                }
                Interlocked.Increment(ref _requests);
                var receipt = _handler(index, frame);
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
            _task.Wait(TimeSpan.FromSeconds(5));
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
