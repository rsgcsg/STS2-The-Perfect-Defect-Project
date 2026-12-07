using System.Diagnostics;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using Xunit;

namespace DirectHost.Tests;

public sealed class DirectHostProfileTests
{

    private static long StopwatchTicks(double milliseconds) =>
        (long)(Stopwatch.Frequency * milliseconds / 1000.0);

    private static long ProcessTicks(double milliseconds) =>
        (long)(TimeSpan.TicksPerMillisecond * milliseconds);

    [Fact]
    public void DisabledProfileIsANoopAndAllocatesNoBuckets()
    {
        var profile = new DirectHostProfile(false);
        profile.BeginStep();
        profile.Add(DirectProfilePhase.Capture, StopwatchTicks(3));
        profile.EndStep(DirectProfileVerb.CombatPlayCard, ProcessTicks(9), 4096);
        var report = profile.Report();
        Assert.False(report.Enabled);
        Assert.Equal(0, report.Steps);
        Assert.Empty(report.Verbs);
        Assert.Equal("profile disabled", report.Detail);
        var writer = new StringWriter();
        profile.WriteJson(writer);
        Assert.Equal(string.Empty, writer.ToString());
    }

    [Fact]
    public void PerVerbBreakdownKeepsNestedCaptureAndSettleInsideCommit()
    {
        var profile = new DirectHostProfile(true);
        profile.BeginStep();
        profile.Add(DirectProfilePhase.Capture, StopwatchTicks(2.5));
        profile.Add(DirectProfilePhase.Preview, StopwatchTicks(0.75));
        profile.Add(DirectProfilePhase.Markov, StopwatchTicks(1.25));
        profile.Add(DirectProfilePhase.Encode, StopwatchTicks(0.0625));
        profile.Add(DirectProfilePhase.Commit, StopwatchTicks(4.0));
        profile.Add(DirectProfilePhase.Settle, StopwatchTicks(3.5));
        profile.EndStep(DirectProfileVerb.CombatPlayCard, ProcessTicks(7.5), 2048);

        profile.BeginStep();
        profile.Add(DirectProfilePhase.Capture, StopwatchTicks(1.5));
        profile.Add(DirectProfilePhase.Encode, StopwatchTicks(0.03125));
        profile.EndStep(DirectProfileVerb.CombatEndTurn, ProcessTicks(3.5), 1024);

        var report = profile.Report();
        Assert.True(report.Enabled);
        Assert.Equal(2, report.Steps);
        Assert.Equal(11.0, report.CpuMs, 6);
        Assert.Equal(3.0, report.AllocKb, 6);
        Assert.Equal(2, report.Verbs.Count);

        var play = Assert.Single(report.Verbs,
            value => value.Verb == DirectProfileVerb.CombatPlayCard);
        Assert.Equal(1, play.Count);
        Assert.Equal(7.5, play.CpuMs, 6);
        Assert.Equal(2.5, play.CaptureMs, 6);
        Assert.Equal(0.75, play.PreviewMs, 6);
        Assert.Equal(1.25, play.MarkovMs, 6);
        Assert.Equal(0.0625, play.EncodeMs, 6);
        Assert.Equal(4.0, play.CommitMs, 6);
        Assert.Equal(3.5, play.SettleMs, 6);
        Assert.Equal(2.0, play.AllocKb, 6);
        Assert.Equal(7.5, play.MeanCpuMs, 6);
        Assert.Equal(2.0, play.MeanAllocKb, 6);

        var endTurn = Assert.Single(report.Verbs,
            value => value.Verb == DirectProfileVerb.CombatEndTurn);
        Assert.Equal(1, endTurn.Count);
        Assert.Equal(3.5, endTurn.CpuMs, 6);
        Assert.Equal(0.0, endTurn.PreviewMs, 6);
        Assert.Equal(0.0, endTurn.SettleMs, 6);

        var json = report.ToJsonObject();
        Assert.Equal("sts2.direct-profile-1", json["schema"]);
        Assert.Equal(2, json["steps"]);
        var verbs = Assert.IsType<List<Dictionary<string, object?>>>(json["verbs"]);
        var playJson = Assert.Single(verbs,
            value => (string)value["verb"]! == "combat.play_card");
        Assert.Equal(1, playJson["count"]);
        Assert.Equal(7.5, playJson["total_cpu_ms"]);
        Assert.Equal(2.5, playJson["capture_ms"]);
        Assert.Equal(0.75, playJson["preview_ms"]);
        Assert.Equal(1.25, playJson["markov_ms"]);
        Assert.Equal(0.0625, playJson["encode_ms"]);
        Assert.Equal(4.0, playJson["commit_ms"]);
        Assert.Equal(3.5, playJson["settle_ms"]);
        Assert.Equal(2.0, playJson["alloc_kb"]);
    }

    [Fact]
    public void EnabledProfileEmitsOneStructuredCloseLine()
    {
        var profile = new DirectHostProfile(true);
        profile.BeginStep();
        profile.Add(DirectProfilePhase.Capture, StopwatchTicks(0.5));
        profile.EndStep(DirectProfileVerb.Select, ProcessTicks(1), 128);
        var writer = new StringWriter();
        profile.WriteJson(writer);
        var line = writer.ToString();
        Assert.StartsWith("[direct-profile] ", line, StringComparison.Ordinal);
        Assert.Contains("\"schema\":\"sts2.direct-profile-1\"", line,
            StringComparison.Ordinal);
        Assert.Contains("\"verb\":\"select\"", line, StringComparison.Ordinal);
        Assert.Contains("\"count\":1", line, StringComparison.Ordinal);
        Assert.Contains("\"alloc_kb\":0.125", line, StringComparison.Ordinal);
    }

    [Fact]
    public void LoadSaveHasItsOwnVerbBucket()
    {
        var profile = new DirectHostProfile(true);
        profile.RecordLoadSave(ProcessTicks(12), 8192);
        var report = profile.Report();
        var load = Assert.Single(report.Verbs);
        Assert.Equal(DirectProfileVerb.LoadSave, load.Verb);
        Assert.Equal(1, load.Count);
        Assert.Equal(12.0, load.CpuMs, 6);
        Assert.Equal(8.0, load.AllocKb, 6);
        Assert.Equal("load_save", DirectProfileReport.VerbName(load.Verb));
    }

    [Theory]
    [InlineData("combat.play_card", SceneFamily.Combat, DirectProfileVerb.CombatPlayCard)]
    [InlineData("combat.end_turn", SceneFamily.Combat, DirectProfileVerb.CombatEndTurn)]
    [InlineData("combat.use_potion", SceneFamily.Combat, DirectProfileVerb.CombatPotion)]
    [InlineData("map.move", SceneFamily.Map, DirectProfileVerb.MapMove)]
    [InlineData("native.reward_take", SceneFamily.Reward, DirectProfileVerb.Reward)]
    [InlineData("native.reward_skip", SceneFamily.Reward, DirectProfileVerb.Reward)]
    [InlineData("event.choose", SceneFamily.Event, DirectProfileVerb.Event)]
    [InlineData("event.choose", SceneFamily.Rest, DirectProfileVerb.Rest)]
    [InlineData("select.pick", SceneFamily.Select, DirectProfileVerb.Select)]
    [InlineData("deck.card_select", SceneFamily.Select, DirectProfileVerb.Select)]
    [InlineData("bundle.select", SceneFamily.Select, DirectProfileVerb.Select)]
    [InlineData("crystal_sphere.click", SceneFamily.Event, DirectProfileVerb.Select)]
    [InlineData("shop.buy", SceneFamily.Shop, DirectProfileVerb.Shop)]
    [InlineData("native.shop_buy_card", SceneFamily.Shop, DirectProfileVerb.Shop)]
    [InlineData("run.abandon", SceneFamily.Event, DirectProfileVerb.Event)]
    [InlineData("unknown.kind", SceneFamily.Rest, DirectProfileVerb.Rest)]
    public void VerbMappingIsTransportOnly(string kind, SceneFamily family,
        DirectProfileVerb expected) =>
        Assert.Equal(expected, DirectHostProfile.VerbFor(kind, family));

    [Fact]
    public void SessionRecordsLoadSaveAllocationWithoutChangingTheBridge()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dpp-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1,
            (_, _) => new DirectReceipt(DirectReceiptStatus.Delivered, 0, 1, ""));
        var bridge = new ProfileBridge();
        var profile = new DirectHostProfile(true);
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard(), profile: profile);
        // Establish the socket connection first: the test aggregator only
        // accepts a connecting session, and this mirrors the live loop.
        session.Step();
        session.LoadMapSave(new byte[] { 9, 8, 7 });
        Assert.Equal(1, session.LoadMapSaveCount);
        var report = profile.Report();
        var load = Assert.Single(report.Verbs,
            value => value.Verb == DirectProfileVerb.LoadSave);
        Assert.Equal(1, load.Count);
        Assert.True(load.AllocKb >= 0);
        Assert.True(load.CpuMs >= 0);
        Assert.Equal(1, bridge.LoadCount);
    }

    [Fact]
    public void SessionStepBucketsCaptureEncodeAndCommitByLoweredVerb()
    {
        var path = Path.Combine(Path.GetTempPath(), $"dpv-{Guid.NewGuid():N}.sock");
        using var server = new UnixTestServer(path, 1,
            (_, _) => new DirectReceipt(DirectReceiptStatus.Delivered, 0, 7, ""));
        var bridge = new ProfileBridge();
        var profile = new DirectHostProfile(true);
        using var transport = new DirectBinaryTransport(path);
        using var writer = new P1v3WireWriter();
        using var session = new DirectHostSession(bridge, transport, writer,
            DefVocab.Standard(), profile: profile);
        var outcome = session.Step();
        Assert.Equal(DirectReceiptStatus.Delivered, outcome.Status);
        var report = profile.Report();
        Assert.Equal(1, report.Steps);
        var verb = Assert.Single(report.Verbs);
        Assert.Equal(DirectProfileVerb.CombatEndTurn, verb.Verb);
        Assert.Equal(1, verb.Count);
        Assert.True(verb.CaptureMs > 0);
        Assert.True(verb.EncodeMs > 0);
        Assert.True(verb.CommitMs >= 0);
        Assert.True(verb.AllocKb >= 0);
        Assert.True(verb.CpuMs >= 0);
    }

    [Fact]
    public void NativeSpeedBudgetGroupsSamplesByVerb()
    {
        var budget = new NativeSpeedBudget();
        budget.Record(NativeSpeedSample.Create(1000, 0, 10, 1000, 100, 0, 5,
            false, true, "combat.play_card"));
        budget.Record(NativeSpeedSample.Create(2000, 0, 20, 2000, 200, 0, 7,
            false, true, "combat.play_card"));
        budget.Record(NativeSpeedSample.Create(500, 0, 5, 500, 50, 0, 2,
            false, true, "map.move"));
        var groups = budget.VerbReport();
        Assert.Equal(2, groups.Count);
        var play = Assert.Single(groups,
            value => value.Verb == "combat.play_card");
        Assert.Equal(2, play.Count);
        Assert.Equal(300, play.WireBytes);
        Assert.Equal(2, play.Committed);
        Assert.Equal(12, play.Rows);
        var map = Assert.Single(groups, value => value.Verb == "map.move");
        Assert.Equal(1, map.Count);
    }

    private sealed class ProfileBridge : INativeGameBridge, INativeTerminalSource
    {
        private int _frames;
        public ulong SnapshotId { get; private set; } = 11;
        public ulong ControlToken => 22;
        public bool IsTerminal => false;
        public int LoadCount { get; private set; }

        public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
        {
            _frames++;
            builder.AddEntity(EntityKind.Player, 1, "player");
            var kind = vocab.Id("action", "combat.end_turn");
            builder.AddAction(new ActionRow
            {
                KindId = (ushort)kind,
                KindKnown = 1,
                Mapped = 1,
                LabelRef = (uint)builder.Texts.Add("End turn"),
                OperandCount = 0,
                PreviewCount = 0,
            });
            builder.AddLoweredAction(new LoweredActionBinding(0,
                new NativeActionOp(NativeActionOpcode.EndTurn, 1, 0, -1, -1,
                    Array.Empty<int>()),
                builder.SnapshotId, builder.ControlToken, "combat.end_turn",
                Array.Empty<LoweredActionOperand>()));
            var frame = builder.Build();
            return frame;
        }

        public CommitResult CommitAction(LoweredActionBinding binding)
        {
            SnapshotId++;
            return new(true, SnapshotId, "committed", DirectReceiptStatus.Delivered);
        }

        public bool LoadMapSave(ReadOnlySpan<byte> save)
        {
            LoadCount++;
            return true;
        }

        public void Reset() { }
    }
}
