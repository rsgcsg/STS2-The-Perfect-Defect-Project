using System.Buffers.Binary;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;

namespace DirectHost.Tests;

public sealed class DirectHostSessionTests
{
    private sealed class TestBridge : INativeGameBridge, INativeIntentSource
    {
        private readonly string _scenario;
        private readonly IReadOnlyList<NativeRenderedIntent> _intents;

        public TestBridge(string scenario, int intentCount = 0)
        {
            _scenario = scenario;
            _intents = Enumerable.Range(0, intentCount).Select(index =>
                new NativeRenderedIntent(IntentKind.Attack, (ushort)(index + 1),
                    $"Intent {index}", 6f + index, 1, 3)).ToArray();
        }

        public ulong SnapshotId { get; private set; } = 0x1111_2222_3333_4444UL;
        public ulong ControlToken { get; private set; } = 0x5555_6666_7777_8888UL;
        public int AppliedAction { get; private set; } = -1;
        public int ApplyCount { get; private set; }
        public int LoadCount { get; private set; }
        public int ResetCount { get; private set; }
        public bool RefuseApply { get; set; }
        public byte[] LastSave { get; private set; } = Array.Empty<byte>();

        public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
        {
            ParityFixtures.Populate(_scenario, builder, vocab);
            return builder.Build();
        }

        public bool ApplyAction(int actionIndex)
        {
            ApplyCount++;
            AppliedAction = actionIndex;
            SnapshotId++;
            return !RefuseApply;
        }

        public bool LoadMapSave(ReadOnlySpan<byte> save)
        {
            LoadCount++;
            LastSave = save.ToArray();
            SnapshotId++;
            return true;
        }

        public void Reset()
        {
            ResetCount++;
            SnapshotId++;
        }

        public IReadOnlyList<NativeRenderedIntent> RenderedIntents() => _intents;
    }

    private static string SocketPath() =>
        Path.Combine(Path.GetTempPath(), $"dh-{Guid.NewGuid():N}.sock");

    private static DirectReceipt Receipt(DirectReceiptStatus status, ushort action = 0,
        string detail = "") => new(status, action, 42, detail);

    [Fact]
    public void UnixSocketRoundTripAppliesOneAction()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 2));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.Equal(DirectReceiptStatus.Delivered, outcome.Status);
        Assert.Equal((ushort)2, outcome.ActionIndex);
        Assert.Equal(42UL, outcome.ReceiptId);
        Assert.False(outcome.CanRetry);
        Assert.Equal(2, bridge.AppliedAction);
        Assert.Equal(1, bridge.ApplyCount);
        Assert.Equal(1, session.Accounting.Requests);
        Assert.Equal(1, session.Accounting.Delivered);
        var frames = server.Frames();
        Assert.Single(frames);
        Assert.True(frames[0].AsSpan(0, 4).SequenceEqual("P1V3"u8));
        Assert.Equal(new[] { 0x1111_2222_3333_4444UL }, server.Snapshots());
        Assert.Equal(new[] { 0x5555_6666_7777_8888UL }, server.Tokens());
    }

    [Fact]
    public void UnknownIsNeverRetriedByTheSession()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Unknown, 0, "lost"));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.Equal(DirectReceiptStatus.Unknown, outcome.Status);
        Assert.False(outcome.CanRetry);
        Assert.Equal(1, server.Requests);
        Assert.Equal(1, transport.RequestCount);
        Assert.Equal(1, session.Accounting.Unknown);
        Assert.Equal(0, session.Accounting.Delivered);
        Assert.Equal(0, bridge.ApplyCount);
    }

    [Fact]
    public void NotStartedIsTrackedSeparatelyAndCallerCanRetry()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 2,
            (index, _) => index == 0
                ? Receipt(DirectReceiptStatus.NotStarted, 0, "queue full")
                : Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var first = session.Step();
        Assert.Equal(DirectReceiptStatus.NotStarted, first.Status);
        Assert.True(first.CanRetry);
        Assert.Equal(1, server.Requests);
        Assert.Equal(0, bridge.ApplyCount);
        var second = session.Step();
        Assert.Equal(DirectReceiptStatus.Delivered, second.Status);
        Assert.Equal(2, server.Requests);
        Assert.Equal(1, bridge.ApplyCount);
        Assert.Equal(1, session.Accounting.NotStarted);
        Assert.Equal(1, session.Accounting.Delivered);
    }

    [Fact]
    public void EnvCrashFaultsAndIsolatesTheSession()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.EnvCrash, 0, "native died"));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostEnvCrashException>(() => session.Step());
        Assert.Contains("native died", error.Message);
        Assert.True(session.Faulted);
        Assert.Equal(1, session.Accounting.EnvCrash);
        Assert.Equal(0, session.Accounting.Delivered);
        Assert.Equal(0, bridge.ApplyCount);
        var second = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("session_faulted", second.Code);
        Assert.Equal(1, server.Requests);
    }

    [Fact]
    public void HiddenDrawOrderMutationSendsByteIdenticalFrames()
    {
        var ordered = CaptureFrame("draw");
        var mutated = CaptureFrame("draw_mutated");
        Assert.Equal(ordered, mutated);
    }

    private static byte[] CaptureFrame(string scenario)
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge(scenario);
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        session.Step();
        return server.Frames().Single();
    }

    [Fact]
    public void IntentHistoryIsBoundedToFourAndHasNoMoveId()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat", intentCount: 6);
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        session.Step();
        Assert.Equal(4, session.IntentHistory.Capacity);
        Assert.Equal(4, session.IntentHistory.Count);
        var items = session.IntentHistory.ToArray();
        Assert.Equal(new[] { "Intent 2", "Intent 3", "Intent 4", "Intent 5" },
            items.Select(item => item.Label).ToArray());
        Assert.Null(typeof(NativeRenderedIntent).GetProperty("MoveId"));
        Assert.Null(typeof(NativeIntentRecord).GetProperty("MoveId"));
    }

    [Fact]
    public void LoadMapSaveStaysInProcessAndKeepsTheSameConnection()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 2,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        session.Step();
        var firstSnapshot = bridge.SnapshotId;
        session.LoadMapSave(new byte[] { 1, 2, 3, 4 });
        Assert.Equal(1, session.LoadMapSaveCount);
        Assert.Equal(1, bridge.LoadCount);
        Assert.Equal(new byte[] { 1, 2, 3, 4 }, bridge.LastSave);
        Assert.True(bridge.SnapshotId > firstSnapshot);
        Assert.Equal(1, server.Connections);
        Assert.Equal(1, server.Requests);
        session.Step();
        Assert.Equal(1, server.Connections);
        Assert.Equal(2, server.Requests);
        Assert.True(server.Snapshots()[1] > server.Snapshots()[0]);
    }

    [Fact]
    public void ActionOutsideTheCatalogFaultsWithoutApplying()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 999));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("action_index", error.Code);
        Assert.True(session.Faulted);
        Assert.Equal(0, bridge.ApplyCount);
        Assert.Equal(1, session.Accounting.Delivered);
    }

    [Fact]
    public void ApplyRefusalIsFailClosed()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat") { RefuseApply = true };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("apply_refused", error.Code);
        Assert.Equal(1, bridge.ApplyCount);
        Assert.Equal(0, bridge.AppliedAction);
    }
}
