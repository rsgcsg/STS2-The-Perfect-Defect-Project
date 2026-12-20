using System.Buffers.Binary;
using DirectHost.Core.Host;
using Xunit;

namespace DirectHost.Tests;

public sealed class DirectSavePoolTests
{
    [Fact]
    public void ActBoundariesMatchRl5E2TicketsExactFloors()
    {
        Assert.Equal(1, DirectSavePool.ActFromFloor(1));
        Assert.Equal(1, DirectSavePool.ActFromFloor(17));
        Assert.Equal(2, DirectSavePool.ActFromFloor(18));
        Assert.Equal(2, DirectSavePool.ActFromFloor(33));
        Assert.Equal(3, DirectSavePool.ActFromFloor(34));
        Assert.Equal(3, DirectSavePool.ActFromFloor(51));
    }

    [Fact]
    public void ActFloorAndNaturalProblemWeightsMatchRl5E2Formula()
    {
        // Exact tickets.mjs formula: f + (1 - n*f) * p_a over the n acts with saves.
        // For raw [0.8, 0.2, 0.0], n=3, f=0.10 -> [0.1 + 0.7*0.8, 0.1 + 0.7*0.2, 0.1] = [0.66, 0.24, 0.10].
        var w3 = DirectSavePool.ComputeActDrawWeights(
            new[] { 1, 2, 3 }, new[] { 0.8, 0.2, 0.0 }, new long[] { 0, 0, 0 }, actFloor: 0.10);
        Assert.Equal(0.66, w3[0], precision: 6);
        Assert.Equal(0.24, w3[1], precision: 6);
        Assert.Equal(0.10, w3[2], precision: 6);
        Assert.Equal(1.0, w3.Sum(), precision: 6);

        // When only 2 acts have saves (Acts 1 and 2), n=2, f=0.10 -> scale = 0.80.
        var w2 = DirectSavePool.ComputeActDrawWeights(
            new[] { 1, 2 }, new[] { 0.8, 0.2, 0.0 }, new long[] { 0, 0, 0 }, actFloor: 0.10);
        Assert.Equal(0.10 + 0.80 * 0.8, w2[0], precision: 6);
        Assert.Equal(0.10 + 0.80 * 0.2, w2[1], precision: 6);
        Assert.Equal(1.0, w2.Sum(), precision: 6);

        // Natural problem-act draw respects act_floor protection across available acts.
        var pn = DirectSavePool.ComputeProblemNaturalWeights(
            new[] { 1, 2, 3 }, new[] { 90, 9, 1 }, actFloor: 0.10);
        Assert.Equal(0.10 + 0.70 * 0.90, pn[0], precision: 6);
        Assert.Equal(0.10 + 0.70 * 0.09, pn[1], precision: 6);
        Assert.Equal(0.10 + 0.70 * 0.01, pn[2], precision: 6);

        // Warmup (< minGames) stays uniform 1/3 each.
        var warmup = DirectSavePool.ComputeRawActTargets(100, 10, 0, games: 29, minGames: 30);
        Assert.Equal(1.0 / 3.0, warmup[0], precision: 6);
        Assert.Equal(1.0 / 3.0, warmup[1], precision: 6);
        Assert.Equal(1.0 / 3.0, warmup[2], precision: 6);
    }

    [Fact]
    public void GreedyWorkerIsNewRunsOnlyExportsAndZeroShareExcludesGreedy()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"rl6-savepool-{Guid.NewGuid():N}");
        var poolDir = Path.Combine(tmp, "node-pool");
        var exportDir = Path.Combine(tmp, "greedy-export");
        try
        {
            var greedy = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 1.0,
                DiedLaterWeight: 0.5,
                UsesPerSave: 2,
                MaxPerBucket: 16,
                PoolDir: poolDir,
                GreedyExportDir: exportDir,
                WorkerSlot: 7,
                IsGreedyWorker: true,
                RefreshSeconds: 0.0));

            greedy.AddGeneral("{\"id\":\"g-act2\"}", act: 2);
            greedy.PromoteProblem("{\"id\":\"gp-act3\"}", act: 3);
            // 35 games reaching floor 40 -> 17 Act1, 16 Act2, 7 Act3 (exact RL5-E2 split!).
            for (var i = 0; i < 35; i++)
                greedy.RecordGreedyEpisode(totalFloor: 40, forceFlush: i == 34);

            // Greedy workers NEVER draw save-starts even when share == 1.0.
            Assert.False(greedy.TryChoose(out _));

            // Control worker with greedy shares == 0 strictly excludes greedy saves.
            var controlNoGreedy = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 1.0, DiedLaterWeight: 0.5, UsesPerSave: 2, MaxPerBucket: 16,
                GreedySaveShare: 0.0, GreedyProblemShare: 0.0,
                PoolDir: poolDir, GreedyExportDir: exportDir,
                WorkerSlot: 2, IsGreedyWorker: false, RefreshSeconds: 0.0));
            Assert.False(controlNoGreedy.TryChoose(out _, new Random(1)));

            // Control worker on another node (new PoolDir, shared GreedyExportDir) imports once and respects uses.
            var remotePoolDir = Path.Combine(tmp, "remote-node-pool");
            var control = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 1.0,
                DiedLaterWeight: 1.0,
                UsesPerSave: 2,
                MaxPerBucket: 16,
                ActTarget: "greedy_cell",
                ActFloor: 0.10,
                GreedySaveShare: 1.0,
                GreedyProblemShare: 1.0,
                ProblemActMode: "natural",
                PoolDir: remotePoolDir,
                GreedyExportDir: exportDir,
                WorkerSlot: 1,
                IsGreedyWorker: false,
                RefreshSeconds: 0.0,
                ActTargetMinGames: 30));

            control.RefreshFromShared(force: true);
            Assert.True(control.TryChoose(out var e1, new Random(123)));
            Assert.Equal("{\"id\":\"gp-act3\"}", e1.Json);
            Assert.True(e1.Problem && e1.FromGreedy && e1.Act == 3);
            control.RecordLoadSuccess(e1);

            Assert.True(control.TryChoose(out var e2, new Random(124)));
            Assert.Equal("{\"id\":\"gp-act3\"}", e2.Json);
            control.RecordLoadSuccess(e2);

            // UsesPerSave=2 exhausted for gp-act3: even after forced refresh it NEVER resurrects!
            control.RefreshFromShared(force: true);
            // Next draw falls back to the general save g-act2 (2 uses), then empty!
            Assert.True(control.TryChoose(out var e3, new Random(125)));
            Assert.Equal("{\"id\":\"g-act2\"}", e3.Json);
            control.RecordLoadSuccess(e3);
            Assert.True(control.TryChoose(out var e4, new Random(126)));
            Assert.Equal("{\"id\":\"g-act2\"}", e4.Json);
            control.RecordLoadSuccess(e4);

            // Completely exhausted: subsequent Refresh + TryChoose MUST return false (no resurrection!).
            control.RefreshFromShared(force: true);
            Assert.False(control.TryChoose(out _, new Random(127)));

            // Verify exact floor 40 Act split: 17 / 40 = 0.425, 16 / 40 = 0.40, 7 / 40 = 0.175.
            var raw = control.CurrentRawActTargets();
            Assert.Equal(17.0 / 40.0, raw[0], precision: 6);
            Assert.Equal(16.0 / 40.0, raw[1], precision: 6);
            Assert.Equal(7.0 / 40.0, raw[2], precision: 6);
        }
        finally
        {
            if (Directory.Exists(tmp)) Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public void NodeSharedPoolEnforcesExactUsesAcrossMultipleWorkersAndNeverResurrects()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"rl6-nodepool-{Guid.NewGuid():N}");
        try
        {
            var producer = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 0.5, UsesPerSave: 2, MaxPerBucket: 8,
                PoolDir: tmp, WorkerSlot: 2, IsGreedyWorker: false, RefreshSeconds: 0.0));
            producer.AddGeneral("{\"save\":\"act1-a\"}", act: 1);

            var workerA = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 1.0, DiedLaterWeight: 0.0, UsesPerSave: 2, MaxPerBucket: 8,
                PoolDir: tmp, WorkerSlot: 5, IsGreedyWorker: false, RefreshSeconds: 0.0));
            var workerB = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 1.0, DiedLaterWeight: 0.0, UsesPerSave: 2, MaxPerBucket: 8,
                PoolDir: tmp, WorkerSlot: 6, IsGreedyWorker: false, RefreshSeconds: 0.0));

            // Claim 1 by workerA, fail load -> refunded so still 2 uses total.
            Assert.True(workerA.TryChoose(out var first, new Random(1)));
            workerA.RecordLoadFailure(first, "transient");
            Assert.Equal(1, workerA.LoadFailures);

            // Claim 1 by workerA (succeeds) + Claim 2 by workerB (succeeds).
            Assert.True(workerA.TryChoose(out var second, new Random(2)));
            workerA.RecordLoadSuccess(second);
            Assert.True(workerB.TryChoose(out var third, new Random(3)));
            workerB.RecordLoadSuccess(third);

            // Exact 2 uses across BOTH workers: 3rd claim by either worker MUST fail.
            Assert.False(workerA.TryChoose(out _, new Random(4)));
            Assert.False(workerB.TryChoose(out _, new Random(5)));
            Assert.False(workerA.HasAny);
        }
        finally
        {
            if (Directory.Exists(tmp)) Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public void DirectBinaryProtocolEncodesExplicitArmFlagsWithoutBreakingMessageBits()
    {
        var frame = new byte[] { 1, 2, 3, 4 };
        var req = new byte[DirectBinaryProtocol.RequestHeaderBytes + frame.Length];
        DirectBinaryProtocol.WriteRequest(req, frame, 11, 22, DirectBinaryProtocol.GreedyArmFlag);
        var decideFlags = BinaryPrimitives.ReadUInt16LittleEndian(req.AsSpan(6, 2));
        Assert.Equal(DirectBinaryProtocol.GreedyArmFlag, decideFlags);
        Assert.Equal(0, decideFlags & DirectBinaryProtocol.MessageTypeMask);

        var ack = new DirectCommitAck(
            ReceiptId: 9, CommitStatus: DirectReceiptStatus.Delivered, Terminal: false,
            OutcomeClass: 0, Ascension: 0, Combat: true, Reward: 0f, HpTarget: 1f,
            EpisodeId: 1, StepIndex: 0, NextFlags: DirectCommitAck.HasSuccessorFlag);
        var ackBuf = new byte[DirectBinaryProtocol.RequestHeaderBytes + DirectBinaryProtocol.CommitAckPayloadBytes];
        DirectBinaryProtocol.WriteCommitAckRequest(ackBuf, ack, 12, 22, DirectBinaryProtocol.ControlArmFlag);
        var ackFlags = BinaryPrimitives.ReadUInt16LittleEndian(ackBuf.AsSpan(6, 2));
        Assert.Equal((ushort)(DirectBinaryProtocol.CommitAckFlags | DirectBinaryProtocol.ControlArmFlag), ackFlags);
        Assert.Equal(DirectBinaryProtocol.CommitAckFlags, ackFlags & DirectBinaryProtocol.MessageTypeMask);
    }

    [Fact]
    public void TransactionalGreedyImportRetriesAfterTransientCorruptFileAndCommitsOnSuccess()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"rl6-b2-tx-{Guid.NewGuid():N}");
        var exportDir = Path.Combine(tmp, "export");
        var poolDir = Path.Combine(tmp, "pool");
        try
        {
            var greedyAct2Dir = Path.Combine(exportDir, "greedy_general", "act2");
            Directory.CreateDirectory(greedyAct2Dir);
            var srcFile = Path.Combine(greedyAct2Dir, "s_save123.json");
            // Attempt 1: truncated/corrupt JSON simulating a transient NFS read error.
            File.WriteAllText(srcFile, "{\"broken\":");

            var consumer = new DirectSavePool(new DirectSavePool.PoolOptions(
                Share: 1.0, DiedLaterWeight: 0.0, UsesPerSave: 2, MaxPerBucket: 8,
                GreedySaveShare: 1.0, PoolDir: poolDir, GreedyExportDir: exportDir,
                WorkerSlot: 1, IsGreedyWorker: false, RefreshSeconds: 0.0));

            consumer.RefreshFromShared(force: true);
            Assert.Equal(1, consumer.ImportAttempts);
            Assert.Equal(0, consumer.ImportSuccesses);
            Assert.Equal(1, consumer.ImportErrors);
            // Marker MUST NOT exist after failure, nor any leftover .importing lock.
            Assert.False(File.Exists(Path.Combine(poolDir, ".imported", "g_2_save123")));
            Assert.False(File.Exists(Path.Combine(poolDir, ".imported", "g_2_save123.importing")));
            Assert.False(consumer.TryChoose(out _, new Random(1)));

            // Attempt 2: source file becomes valid JSON -> retry MUST succeed and commit marker!
            File.WriteAllText(srcFile, "{\"save\":\"valid-act2\",\"floor\":20}");
            consumer.RefreshFromShared(force: true);
            Assert.True(consumer.ImportAttempts >= 2);
            Assert.Equal(1, consumer.ImportSuccesses);
            Assert.Equal(consumer.ImportAttempts - 1, consumer.ImportErrors);
            Assert.True(File.Exists(Path.Combine(poolDir, ".imported", "g_2_save123")));
            Assert.True(consumer.TryChoose(out var entry, new Random(2)));
            Assert.Contains("valid-act2", entry.Json);
            Assert.True(entry.FromGreedy);
            Assert.Equal(2, entry.Act);
        }
        finally
        {
            if (Directory.Exists(tmp)) Directory.Delete(tmp, recursive: true);
        }
    }
}
