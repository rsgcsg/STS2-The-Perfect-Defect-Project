using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;

namespace DirectHost.Tests;

public sealed class DirectBinaryTransportTcpTests
{
    private sealed class TcpBridge : INativeGameBridge, INativeIntentSource,
        INativeTerminalSource
    {
        public ulong SnapshotId { get; private set; } = 0xA1A2_A3A4_A5A6_A7A8UL;
        public ulong ControlToken { get; private set; } = 0xB1B2_B3B4_B5B6_B7B8UL;
        public int AppliedAction { get; private set; } = -1;
        public int CommitCount { get; private set; }
        public DirectCommitFacts Facts { get; set; } = new(
            Terminal: false, OutcomeClass: 0, Combat: true, Reward: 0f,
            HpTarget: 12f, EpisodeId: 7, StepIndex: 1);
        public LoweredActionBinding? LastCommitted { get; private set; }
        public IReadOnlyList<LoweredActionBinding> LastBindings { get; private set; } =
            Array.Empty<LoweredActionBinding>();

        public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
        {
            ParityFixtures.Populate("combat", builder, vocab, SnapshotId, ControlToken);
            var frame = builder.Build();
            LastBindings = frame.LoweredActions.ToArray();
            return frame;
        }

        public CommitResult CommitAction(LoweredActionBinding binding)
        {
            CommitCount++;
            if (binding.ExpectedSnapshotId != SnapshotId
                || binding.ControlToken != ControlToken
                || binding.ActionIndex >= LastBindings.Count)
                return new CommitResult(false, SnapshotId, "stale binding");
            AppliedAction = binding.ActionIndex;
            LastCommitted = binding;
            SnapshotId++;
            return new CommitResult(true, SnapshotId, "committed",
                DirectReceiptStatus.Delivered, Facts);
        }

        public bool LoadMapSave(ReadOnlySpan<byte> save)
        {
            SnapshotId++;
            return true;
        }

        public void Reset() => SnapshotId++;

        public bool IsTerminal => false;

        public IReadOnlyList<NativeRenderedIntent> RenderedIntents() =>
            Array.Empty<NativeRenderedIntent>();
    }

    private static DirectReceipt Receipt(DirectReceiptStatus status,
        ushort action = 0, string detail = "") => new(status, action, 42, detail);

    [Fact]
    public void TcpLoopbackRoundTripDecidesAndAcknowledges()
    {
        using var server = new TcpTestServer(1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 2));
        var bridge = new TcpBridge();
        using var transport = new DirectBinaryTransport(server.Endpoint);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.True(transport.IsTcp);
        Assert.StartsWith("tcp://127.0.0.1:", transport.Endpoint);
        Assert.Equal(DirectReceiptStatus.Delivered, outcome.Status);
        Assert.Equal((ushort)2, outcome.ActionIndex);
        Assert.Equal(42UL, outcome.ReceiptId);
        Assert.Equal(2, bridge.AppliedAction);
        Assert.Equal(1, bridge.CommitCount);
        Assert.Equal(1, session.Accounting.Delivered);
        Assert.Equal(1, server.Connections);
        Assert.Equal(1, server.Requests);
        Assert.Single(server.Frames());
        Assert.True(server.Frames()[0].AsSpan(0, 4).SequenceEqual("P1V3"u8));
        var acks = server.CommitAckPayloads();
        Assert.Single(acks);
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(acks[0]);
        Assert.Equal(42UL, ack.ReceiptId);
        Assert.Equal(7UL, ack.EpisodeId);
        Assert.Equal(DirectReceiptStatus.Delivered, ack.CommitStatus);
        Assert.Equal(new[] { 0xA1A2_A3A4_A5A6_A7A8UL }, server.Snapshots());
    }

    [Fact]
    public void TcpReservedByteInResponseIsRejectedAndFaultsTheSession()
    {
        using var server = new TcpTestServer(1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0))
        {
            CorruptResponseReservedByte = true,
        };
        var bridge = new TcpBridge();
        using var transport = new DirectBinaryTransport(server.Endpoint);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostEnvCrashException>(() => session.Step());
        Assert.Contains("reserved byte", error.Message);
        Assert.True(session.Faulted);
        Assert.Equal(0, bridge.CommitCount);
        Assert.Equal(1, server.Requests);
        Assert.Empty(server.CommitAckPayloads());
        var second = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("session_faulted", second.Code);
    }

    [Fact]
    public void TcpCommitAckUsesTheSamePersistentConnection()
    {
        using var server = new TcpTestServer(1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TcpBridge
        {
            Facts = new DirectCommitFacts(false, 0, true, 0f, 9f, 11, 3),
        };
        using var transport = new DirectBinaryTransport(server.Endpoint);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        session.Step();
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(
            server.CommitAckPayloads().Single());
        Assert.Equal(11UL, ack.EpisodeId);
        Assert.Equal(3UL, ack.StepIndex);
        Assert.True(ack.HasSuccessor);
        Assert.Equal(1, server.Connections);
        Assert.Equal(2, transport.RequestCount);
    }
}
