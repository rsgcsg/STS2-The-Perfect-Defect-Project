using System.Buffers.Binary;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;

namespace DirectHost.Tests;

public sealed class DirectCommitAckTests
{
    private sealed class AckBridge : INativeGameBridge, INativeTerminalSource,
        INativeEpisodeMarkers
    {
        public ulong SnapshotId { get; private set; } = 0x1111_2222_3333_4444UL;
        public ulong ControlToken { get; private set; } = 0x5555_6666_7777_8888UL;
        public bool IsTerminal { get; set; }
        public bool EpisodeIsSaveStart { get; set; }
        public bool EpisodeIsProblemSave { get; set; }
        public bool EmptyFrame { get; set; }
        public bool Refuse { get; set; }
        public DirectReceiptStatus RefuseStatus { get; set; } =
            DirectReceiptStatus.NotStarted;
        public DirectCommitFacts Facts { get; set; }
        private IReadOnlyList<LoweredActionBinding> _bindings =
            Array.Empty<LoweredActionBinding>();

        public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
        {
            if (EmptyFrame) return builder.Build();
            ParityFixtures.Populate("combat", builder, vocab, SnapshotId, ControlToken);
            var frame = builder.Build();
            _bindings = frame.LoweredActions.ToArray();
            return frame;
        }

        public CommitResult CommitAction(LoweredActionBinding binding)
        {
            if (Refuse)
                return new CommitResult(false, SnapshotId, "refused", RefuseStatus, Facts);
            SnapshotId++;
            return new CommitResult(true, SnapshotId, "committed",
                DirectReceiptStatus.Delivered, Facts);
        }

        public bool LoadMapSave(ReadOnlySpan<byte> save) => false;
        public void Reset() => SnapshotId++;
    }

    private static DirectCommitAck SampleAck() => new(
        ReceiptId: 0x0102_0304_0506_0708UL,
        CommitStatus: DirectReceiptStatus.Delivered,
        Terminal: true,
        OutcomeClass: 52,
        Ascension: 10,
        Combat: true,
        Reward: 0.7f,
        HpTarget: 12.5f,
        EpisodeId: 0x9999_8888_7777_6666UL,
        StepIndex: 0x1234_5678_9ABC_DEF0UL,
        NextFlags: 0);

    [Fact]
    public void CommitAckPayloadUsesTheLocked48ByteLayout()
    {
        var ack = SampleAck();
        var payload = new byte[DirectBinaryProtocol.CommitAckPayloadBytes];
        DirectBinaryProtocol.WriteCommitAckPayload(payload, ack);

        Assert.Equal(ack.ReceiptId, BinaryPrimitives.ReadUInt64LittleEndian(payload));
        Assert.Equal((byte)DirectReceiptStatus.Delivered, payload[8]);
        Assert.Equal(1, payload[9]);
        Assert.Equal((ushort)52, BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(10)));
        Assert.Equal(10, payload[12]);
        Assert.Equal(1, payload[13]);
        Assert.Equal(0, BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(14)));
        Assert.Equal(0.7f, BinaryPrimitives.ReadSingleLittleEndian(payload.AsSpan(16)));
        Assert.Equal(12.5f, BinaryPrimitives.ReadSingleLittleEndian(payload.AsSpan(20)));
        Assert.Equal(ack.EpisodeId, BinaryPrimitives.ReadUInt64LittleEndian(payload.AsSpan(24)));
        Assert.Equal(ack.StepIndex, BinaryPrimitives.ReadUInt64LittleEndian(payload.AsSpan(32)));
        Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(40)));
        Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(44)));
        Assert.Equal(ack, DirectBinaryProtocol.ReadCommitAckPayload(payload));
    }

    [Fact]
    public void CommitAckCarriesSaveStartAndProblemFlagsInTheLockedLayout()
    {
        var ack = SampleAck() with
        {
            NextFlags = DirectCommitAck.SaveStartFlag | DirectCommitAck.ProblemSaveFlag,
        };
        var payload = new byte[DirectBinaryProtocol.CommitAckPayloadBytes];
        DirectBinaryProtocol.WriteCommitAckPayload(payload, ack);
        Assert.Equal(6u, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(40)));
        Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(44)));
        var decoded = DirectBinaryProtocol.ReadCommitAckPayload(payload);
        Assert.True(decoded.SaveStart);
        Assert.True(decoded.ProblemSave);
        Assert.False(decoded.HasSuccessor);
        Assert.Equal(ack, decoded);
    }

    [Fact]
    public void CommitAckRequestCarriesFlagsOneAndFrameLengthFortyEight()
    {
        var ack = SampleAck();
        var request = new byte[DirectBinaryProtocol.RequestHeaderBytes +
                               DirectBinaryProtocol.CommitAckPayloadBytes];
        DirectBinaryProtocol.WriteCommitAckRequest(request, ack, 0xABCD_EF01_2345_6789UL,
            0xFEDC_BA98_7654_3210UL);
        Assert.Equal("DHR1"u8.ToArray(), request[..4]);
        Assert.Equal(DirectBinaryProtocol.Version,
            BinaryPrimitives.ReadUInt16LittleEndian(request.AsSpan(4)));
        Assert.Equal(DirectBinaryProtocol.CommitAckFlags,
            BinaryPrimitives.ReadUInt16LittleEndian(request.AsSpan(6)));
        Assert.Equal(48u, BinaryPrimitives.ReadUInt32LittleEndian(request.AsSpan(8)));
        Assert.Equal(0xABCD_EF01_2345_6789UL,
            BinaryPrimitives.ReadUInt64LittleEndian(request.AsSpan(12)));
        Assert.Equal(0xFEDC_BA98_7654_3210UL,
            BinaryPrimitives.ReadUInt64LittleEndian(request.AsSpan(20)));
        Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(request.AsSpan(28)));
        Assert.Equal(ack, DirectBinaryProtocol.ReadCommitAckPayload(
            request.AsSpan(DirectBinaryProtocol.RequestHeaderBytes)));
    }

    [Theory]
    [InlineData(8, 0)]
    [InlineData(9, 2)]
    [InlineData(10, 53)]
    [InlineData(12, 11)]
    [InlineData(13, 2)]
    [InlineData(14, 1)]
    [InlineData(40, 16)]
    [InlineData(40, 32)]
    [InlineData(44, 1)]
    public void CommitAckPayloadRejectsInvalidFields(int offset, int value)
    {
        var payload = new byte[DirectBinaryProtocol.CommitAckPayloadBytes];
        DirectBinaryProtocol.WriteCommitAckPayload(payload, SampleAck());
        if (offset == 14) BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(offset),
            (ushort)value);
        else if (offset == 10) BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(offset),
            (ushort)value);
        else if (offset is 40 or 44) BinaryPrimitives.WriteUInt32LittleEndian(
            payload.AsSpan(offset), (uint)value);
        else payload[offset] = (byte)value;
        Assert.Throws<DirectBinaryProtocolException>(() =>
            DirectBinaryProtocol.ReadCommitAckPayload(payload));
    }

    [Fact]
    public void ResponseHeaderRejectsNonZeroReservedByteSeven()
    {
        var header = new byte[DirectBinaryProtocol.ResponseHeaderBytes];
        DirectBinaryProtocol.WriteResponse(header, DirectReceiptStatus.Delivered, 0, 9, 0);
        header[7] = 1;
        var error = Assert.Throws<DirectBinaryProtocolException>(() =>
            DirectBinaryProtocol.ReadResponseHeader(header));
        Assert.Contains("reserved byte 7", error.Message);
    }

    [Theory]
    [InlineData(10)]
    [InlineData(11)]
    public void ResponseHeaderRejectsNonZeroReservedBytesTenAndEleven(int offset)
    {
        var header = new byte[DirectBinaryProtocol.ResponseHeaderBytes];
        DirectBinaryProtocol.WriteResponse(header, DirectReceiptStatus.Delivered, 0, 9, 0);
        header[offset] = 1;
        var error = Assert.Throws<DirectBinaryProtocolException>(() =>
            DirectBinaryProtocol.ReadResponseHeader(header));
        Assert.Contains("reserved bytes 10-11", error.Message);
    }

    [Fact]
    public void TerminalCommitSendsExactlyOneAckTiedToTheDecisionReceipt()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dh-ack-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1, (_, _) =>
            new DirectReceipt(DirectReceiptStatus.Delivered, 0, 42, string.Empty));
        var bridge = new AckBridge
        {
            IsTerminal = true,
            Facts = new DirectCommitFacts(true, 52, true, 0.7f, 12.5f,
                0x9999_8888_7777_6666UL, 7),
        };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.True(outcome.Terminal);
        Assert.Equal(1, session.Accounting.CommitAcks);
        Assert.Equal(1, session.Accounting.Delivered);
        Assert.Equal(1, server.CommitAcks);
        var payload = Assert.Single(server.CommitAckPayloads());
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(payload);
        Assert.Equal(42UL, ack.ReceiptId);
        Assert.Equal(DirectReceiptStatus.Delivered, ack.CommitStatus);
        Assert.True(ack.Terminal);
        Assert.True(ack.Combat);
        Assert.Equal((ushort)52, ack.OutcomeClass);
        Assert.Equal(0.7f, ack.Reward);
        Assert.Equal(12.5f, ack.HpTarget);
        Assert.Equal(0x9999_8888_7777_6666UL, ack.EpisodeId);
        Assert.Equal(7UL, ack.StepIndex);
        Assert.False(ack.HasSuccessor);
        Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(44)));
    }

    [Fact]
    public void DeliveredCommitAckNamesTheSuccessorAndPublicStep()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dh-ack-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1, (_, _) =>
            new DirectReceipt(DirectReceiptStatus.Delivered, 0, 43, string.Empty));
        var bridge = new AckBridge
        {
            Facts = new DirectCommitFacts(false, 0, true, 0f, 21f, 0, 0),
        };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.False(outcome.Terminal);
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(
            Assert.Single(server.CommitAckPayloads()));
        Assert.Equal(43UL, ack.ReceiptId);
        Assert.Equal(DirectReceiptStatus.Delivered, ack.CommitStatus);
        Assert.False(ack.Terminal);
        Assert.True(ack.HasSuccessor);
        Assert.Equal(0UL, ack.StepIndex);
        Assert.Equal(bridge.ControlToken, ack.EpisodeId);
        Assert.Equal(21f, ack.HpTarget);
    }

    [Fact]
    public void SessionWritesEpisodeMarkersIntoTheTerminalAck()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dh-save-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1, (_, _) =>
            new DirectReceipt(DirectReceiptStatus.Delivered, 0, 44, string.Empty));
        var bridge = new AckBridge
        {
            IsTerminal = true,
            EpisodeIsSaveStart = true,
            EpisodeIsProblemSave = true,
            Facts = new DirectCommitFacts(true, 49, true, 0.8f, 4f, 9, 3),
        };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        session.Step();
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(
            Assert.Single(server.CommitAckPayloads()));
        Assert.True(ack.SaveStart);
        Assert.True(ack.ProblemSave);
        Assert.False(ack.HasSuccessor);
    }

    [Fact]
    public void FailedCommitStillSendsANonTerminalAckBeforeRaising()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dh-ack-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1, (_, _) =>
            new DirectReceipt(DirectReceiptStatus.Delivered, 0, 77, string.Empty));
        var bridge = new AckBridge
        {
            Refuse = true,
            RefuseStatus = DirectReceiptStatus.NotStarted,
        };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("apply_refused", error.Code);
        Assert.Equal(1, session.Accounting.CommitAcks);
        Assert.Equal(0, session.Accounting.Delivered);
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(
            Assert.Single(server.CommitAckPayloads()));
        Assert.Equal(77UL, ack.ReceiptId);
        Assert.Equal(DirectReceiptStatus.NotStarted, ack.CommitStatus);
        Assert.False(ack.Terminal);
        Assert.False(ack.HasSuccessor);
    }

    [Fact]
    public void TerminalEmptyFrameDoesNotRequireAStanfordExchange()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dh-terminal-{Guid.NewGuid():N}.sock");
        var bridge = new AckBridge { IsTerminal = true, EmptyFrame = true };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.True(outcome.Terminal);
        Assert.Equal(0, transport.RequestCount);
        Assert.Equal(0, session.Accounting.Requests);
    }

    [Fact]
    public void TruncatedCommitSendsTruncatedFlagWithoutHasSuccessor()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dh-trunc-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1, (_, _) =>
            new DirectReceipt(DirectReceiptStatus.Delivered, 0, 88, string.Empty));
        var bridge = new AckBridge
        {
            IsTerminal = false,
            Facts = new DirectCommitFacts(false, 12, false, 0f, 0f, 0, 0, Truncated: true),
        };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var outcome = session.Step();
        Assert.False(outcome.Terminal);
        Assert.True(outcome.Truncated);
        var ack = DirectBinaryProtocol.ReadCommitAckPayload(
            Assert.Single(server.CommitAckPayloads()));
        Assert.Equal(88UL, ack.ReceiptId);
        Assert.False(ack.Terminal);
        Assert.True(ack.Truncated);
        Assert.False(ack.HasSuccessor);
        Assert.Equal(DirectCommitAck.TruncatedFlag, ack.NextFlags);
    }
}
