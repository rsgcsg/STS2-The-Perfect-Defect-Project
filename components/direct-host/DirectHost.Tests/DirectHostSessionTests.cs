using System.Buffers.Binary;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;

namespace DirectHost.Tests;

public sealed class DirectHostSessionTests
{
    private sealed class TestBridge : INativeGameBridge, INativeIntentSource,
        INativeTerminalSource, INativeLoadSaveDiagnostics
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
        public int CommitCount { get; private set; }
        public int LoadCount { get; private set; }
        public int ResetCount { get; private set; }
        public ulong EpisodeId { get; private set; } = 1;
        public bool RefuseCommit { get; set; }
        public bool RefuseSave { get; set; }
        public string LastLoadSaveError { get; private set; } = string.Empty;
        public bool TamperVocabVersion { get; set; }
        public bool IsTerminal { get; set; }
        public bool EmptyTerminalFrame { get; set; }
        public DirectReceiptStatus CommitStatus { get; set; } =
            DirectReceiptStatus.NotStarted;
        public DirectCommitFacts Facts { get; set; }
        public LoweredActionBinding? LastCommitted { get; private set; }
        public IReadOnlyList<LoweredActionBinding> LastBindings { get; private set; } =
            Array.Empty<LoweredActionBinding>();
        public byte[] LastSave { get; private set; } = Array.Empty<byte>();

        public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
        {
            if (EmptyTerminalFrame)
            {
                return builder.Build();
            }
            ParityFixtures.Populate(_scenario, builder, vocab, SnapshotId, ControlToken);
            var frame = builder.Build();
            if (TamperVocabVersion)
            {
                frame.VocabVersion = 0;
            }
            LastBindings = frame.LoweredActions.ToArray();
            return frame;
        }

        public CommitResult CommitAction(LoweredActionBinding binding)
        {
            CommitCount++;
            if (binding.ExpectedSnapshotId != SnapshotId ||
                binding.ControlToken != ControlToken)
            {
                return new CommitResult(false, SnapshotId, "stale binding");
            }
            if (binding.ActionIndex >= LastBindings.Count ||
                !binding.Equals(LastBindings[binding.ActionIndex]))
            {
                return new CommitResult(false, SnapshotId, "binding mismatch");
            }
            if (RefuseCommit)
            {
                return new CommitResult(false, SnapshotId, "refused", CommitStatus, Facts);
            }
            AppliedAction = binding.ActionIndex;
            LastCommitted = binding;
            SnapshotId++;
            return new CommitResult(true, SnapshotId, "committed",
                DirectReceiptStatus.Delivered, Facts);
        }

        public void AdvanceSnapshot() => SnapshotId++;

        public void AdvanceControlToken() => ControlToken++;

        public bool LoadMapSave(ReadOnlySpan<byte> save)
        {
            LoadCount++;
            LastSave = save.ToArray();
            if (RefuseSave)
            {
                LastLoadSaveError = "invalid save: schema_version is not a valid integer";
                return false;
            }
            LastLoadSaveError = string.Empty;
            SnapshotId++;
            return true;
        }

        public void Reset()
        {
            ResetCount++;
            EpisodeId++;
            SnapshotId++;
            ControlToken++;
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
        Assert.Equal(1, bridge.CommitCount);
        Assert.Equal(1, session.Accounting.Requests);
        Assert.Equal(1, session.Accounting.Delivered);
        var frames = server.Frames();
        Assert.Single(frames);
        Assert.True(frames[0].AsSpan(0, 4).SequenceEqual("P1V3"u8));
        var header = WireView.Parse(frames[0]);
        Assert.NotEqual(0UL, header.VocabVersion);
        Assert.Equal(DefVocab.Standard().VersionToken, header.VocabVersion);
        Assert.Equal(session.VocabVersion, header.VocabVersion);
        Assert.Equal(new[] { 0x1111_2222_3333_4444UL }, server.Snapshots());
        Assert.Equal(new[] { 0x5555_6666_7777_8888UL }, server.Tokens());
    }

    [Fact]
    public void MultiEpisodeLoopReusesOneTransportAndRotatesEpisodeId()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 2,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var episodeIds = new List<ulong>();
        for (var episode = 0; episode < 2; episode++)
        {
            bridge.Facts = new DirectCommitFacts(true, 49, true, 1f, 10f,
                bridge.EpisodeId, (ulong)(episode + 1));
            var outcome = session.Step();
            Assert.True(outcome.Terminal);
            Assert.Equal(DirectReceiptStatus.Delivered, outcome.Status);
            episodeIds.Add(bridge.EpisodeId);
            if (episode == 0)
            {
                session.ResetEpisode();
                Assert.Equal(2, session.EpisodesStarted);
                Assert.Equal(1, bridge.ResetCount);
            }
        }
        Assert.Equal(new[] { 1UL, 2UL }, episodeIds);
        Assert.Equal(2, server.Requests);
        Assert.Equal(2, server.CommitAcks);
        Assert.Equal(1, server.Connections);
        var frames = server.Frames();
        Assert.Equal(2, frames.Length);
        var snapshots = server.Snapshots();
        var tokens = server.Tokens();
        Assert.NotEqual(snapshots[0], snapshots[1]);
        Assert.NotEqual(tokens[0], tokens[1]);
        var acks = server.CommitAckPayloads()
            .Select(payload => DirectBinaryProtocol.ReadCommitAckPayload(payload))
            .ToArray();
        Assert.Equal(2, acks.Length);
        Assert.Equal(new[] { 1UL, 2UL }, acks.Select(ack => ack.EpisodeId).ToArray());
        Assert.All(acks, ack => Assert.True(ack.Terminal));
        Assert.Equal(4, transport.RequestCount); // two decisions + two acks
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
        Assert.Equal(0, bridge.CommitCount);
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
        Assert.Equal(0, bridge.CommitCount);
        var second = session.Step();
        Assert.Equal(DirectReceiptStatus.Delivered, second.Status);
        Assert.Equal(2, server.Requests);
        Assert.Equal(1, bridge.CommitCount);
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
        Assert.Equal(0, bridge.CommitCount);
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
    public void RefusedLoadSaveCarriesNativeDetailAndKeepsSessionUsable()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 2,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat") { RefuseSave = true };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        session.Step();
        var snapshot = bridge.SnapshotId;
        var error = Assert.Throws<DirectHostSessionException>(() =>
            session.LoadMapSave(new byte[] { 1, 2, 3 }));
        Assert.Contains("invalid save", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, session.LoadMapSaveCount);
        Assert.False(session.Faulted);
        // The refused save did not rotate the snapshot or fault the session.
        Assert.Equal(snapshot, bridge.SnapshotId);
        var outcome = session.Step();
        Assert.Equal(DirectReceiptStatus.Delivered, outcome.Status);
        Assert.Equal(2, server.Requests);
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
        Assert.Equal(0, bridge.CommitCount);
        Assert.Equal(0, session.Accounting.Delivered);
    }

    [Fact]
    public void ApplyRefusalIsFailClosedAndNeverCountsDelivered()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 0));
        var bridge = new TestBridge("combat") { RefuseCommit = true };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("apply_refused", error.Code);
        Assert.Equal(1, bridge.CommitCount);
        Assert.Equal(-1, bridge.AppliedAction);
        Assert.Null(bridge.LastCommitted);
        Assert.Equal(0, session.Accounting.Delivered);
        Assert.False(session.Faulted);
    }

    [Fact]
    public void SnapshotChangeMidFlightRefusesTheCommit()
    {
        var path = SocketPath();
        var bridge = new TestBridge("combat");
        using var server = new UnixTestServer(path, 1, (_, _) =>
        {
            bridge.AdvanceSnapshot();
            return Receipt(DirectReceiptStatus.Delivered, 0);
        });
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("stale_snapshot", error.Code);
        Assert.Equal(0, bridge.CommitCount);
        Assert.Equal(0, session.Accounting.Delivered);
        Assert.Equal(1, session.Accounting.Requests);
        Assert.False(session.Faulted);
    }

    [Fact]
    public void ControlTokenChangeMidFlightRefusesTheCommit()
    {
        var path = SocketPath();
        var bridge = new TestBridge("combat");
        using var server = new UnixTestServer(path, 1, (_, _) =>
        {
            bridge.AdvanceControlToken();
            return Receipt(DirectReceiptStatus.Delivered, 0);
        });
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("stale_snapshot", error.Code);
        Assert.Equal(0, bridge.CommitCount);
        Assert.Equal(0, session.Accounting.Delivered);
        Assert.Equal(1, session.Accounting.Requests);
        Assert.False(session.Faulted);
    }

    [Fact]
    public void RewardOneToManyBindsTheExactLoweredNativeOp()
    {
        var path = SocketPath();
        using var server = new UnixTestServer(path, 1,
            (_, _) => Receipt(DirectReceiptStatus.Delivered, 1));
        var bridge = new TestBridge("reward");
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        _ = session.Step();

        Assert.Equal(3, bridge.LastBindings.Count);
        var first = bridge.LastBindings[0];
        var second = bridge.LastBindings[1];
        var skip = bridge.LastBindings[2];
        Assert.Equal("reward.take_card", first.ActionKind);
        Assert.Equal("reward.take_card", second.ActionKind);
        Assert.Equal("reward.skip", skip.ActionKind);
        Assert.Equal(NativeActionOpcode.TakeReward, first.NativeOp.Opcode);
        Assert.Equal(NativeActionOpcode.TakeReward, second.NativeOp.Opcode);
        Assert.Equal(NativeActionOpcode.SkipReward, skip.NativeOp.Opcode);
        Assert.Equal(first.NativeOp.Handle, second.NativeOp.Handle);
        Assert.Equal(first.NativeOp.Handle, skip.NativeOp.Handle);
        Assert.Equal(0, first.NativeOp.SplitOrdinal);
        Assert.Equal(1, second.NativeOp.SplitOrdinal);
        Assert.Equal(2, skip.NativeOp.SplitOrdinal);
        Assert.NotEqual(first.NativeOp, second.NativeOp);
        Assert.NotEqual(second.NativeOp, skip.NativeOp);
        Assert.Single(first.NativeOp.TargetDrafts);
        Assert.Single(second.NativeOp.TargetDrafts);
        Assert.Empty(skip.NativeOp.TargetDrafts);
        Assert.NotEqual(first.NativeOp.TargetDrafts[0], second.NativeOp.TargetDrafts[0]);
        Assert.Equal(first.NativeOp.SubjectDraft, second.NativeOp.SubjectDraft);

        var committed = Assert.IsType<LoweredActionBinding>(bridge.LastCommitted);
        Assert.Same(second, committed);
        Assert.Equal((ushort)1, committed.ActionIndex);
        Assert.Equal(NativeActionOpcode.TakeReward, committed.NativeOp.Opcode);
        Assert.Equal(1, committed.NativeOp.SplitOrdinal);
        Assert.Equal(committed.NativeOp.TargetDrafts[0],
            committed.Operands[1].EntityIdx);
        Assert.Equal(OperandRole.Card, committed.Operands[1].Role);
        Assert.Equal(OperandRole.Reward, committed.Operands[0].Role);
        Assert.Equal(1, bridge.CommitCount);
        Assert.Equal(1, session.Accounting.Delivered);
    }

    [Fact]
    public void SessionRequiresAFrozenVocabulary()
    {
        var path = SocketPath();
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        var error = Assert.Throws<ArgumentException>(() =>
            new DirectHostSession(new TestBridge("combat"), transport, writer,
                new DefVocab()));
        Assert.Contains("frozen", error.Message);
    }

    [Fact]
    public void MismatchedFrameVocabTokenIsRejectedBeforeExchange()
    {
        // No server is needed: the token check must fail before the transport
        // ever connects.  A listening zero-request stub would leave Accept
        // blocked and make the test host teardown nondeterministic.
        var path = SocketPath();
        var bridge = new TestBridge("combat") { TamperVocabVersion = true };
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard());
        var error = Assert.Throws<DirectHostSessionException>(() => session.Step());
        Assert.Equal("vocab_token", error.Code);
        Assert.Equal(0, transport.RequestCount);
        Assert.Equal(0, session.Accounting.Requests);
        Assert.Equal(0, session.Accounting.Delivered);
    }
}
