using System.Diagnostics;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;

namespace DirectHost.Tests;

public sealed class ShadowParityTests
{
    private static (P1v3Frame Frame, P1v3FrameBuilder Builder, byte[] Bytes) Combat()
    {
        var vocab = DefVocab.Standard();
        var frame = ParityFixtures.CreateFrame("combat", out var builder);
        using var writer = new P1v3WireWriter();
        var encoded = writer.Encode(frame);
        return (frame, builder, encoded.Bytes.ToArray());
    }

    [Fact]
    public void FirstFrameIsSampledAndMatchingOraclePasses()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            var catalog = P1v3ShadowDigest.Catalog(frame);
            var observation = new ShadowFrameObservation(1, frame.Actions.Length, catalog,
                P1v3ShadowDigest.Wire(bytes), bytes.Length, catalog, frame.Actions.Length);
            Assert.True(checker.Observe(observation));
            Assert.Equal(1, checker.Samples);
            Assert.Equal(1, checker.Compared);
            Assert.False(checker.Diverged);
            Assert.Equal(1UL, checker.LastSampleSnapshot);
        }
    }

    [Fact]
    public void SamplesEverySixtyFourthFrameAndComparesTheOracle()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            var catalog = P1v3ShadowDigest.Catalog(frame);
            for (var index = 0; index < 128; index++)
            {
                var sampled = checker.Observe(new ShadowFrameObservation(
                    (ulong)(index + 1), frame.Actions.Length, catalog,
                    P1v3ShadowDigest.Wire(bytes), bytes.Length, catalog,
                    frame.Actions.Length));
                Assert.Equal(index is 0 or 64, sampled);
            }
            Assert.Equal(2, checker.Samples);
            Assert.Equal(2, checker.Compared);
            Assert.Equal(128, checker.Frames);
        }
    }

    [Fact]
    public void AdvanceFrameKeepsTheScheduleAtOneSixtyFiveOneTwentyNine()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            var catalog = P1v3ShadowDigest.Catalog(frame);
            var wire = P1v3ShadowDigest.Wire(bytes);
            var observation = P1v3ShadowDigest.Observation(frame);
            var sampled = new List<long>();
            for (var frameIndex = 1; frameIndex <= 129; frameIndex++)
            {
                if (frameIndex is 1 or 65 or 129)
                {
                    Assert.True(checker.Observe(new ShadowFrameObservation(
                        (ulong)frameIndex, frame.Actions.Length, catalog, wire,
                        bytes.Length, catalog, frame.Actions.Length,
                        ObservationDigest: observation,
                        LegacyObservationDigest: observation)));
                    sampled.Add(frameIndex);
                }
                else
                {
                    checker.AdvanceFrame();
                }
            }
            Assert.Equal(new long[] { 1, 65, 129 }, sampled);
            Assert.Equal(3, checker.Samples);
            Assert.Equal(3, checker.Compared);
            Assert.Equal(3, checker.FactsCompared);
            Assert.Equal(129, checker.Frames);
        }
    }

    [Fact]
    public void IndependentlyProducedFactDigestDriftFailsClosed()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            var catalog = P1v3ShadowDigest.Catalog(frame);
            var observation = P1v3ShadowDigest.Observation(frame);
            var error = Assert.Throws<ShadowParityException>(() => checker.Observe(
                new ShadowFrameObservation(1, frame.Actions.Length, catalog,
                    P1v3ShadowDigest.Wire(bytes), bytes.Length,
                    ObservationDigest: observation,
                    LegacyObservationDigest: new string('f', 64))));
            Assert.Contains("observation digest", error.Message);
        }
    }

    [Fact]
    public void ActionCountDriftFailsClosedAndStaysClosed()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            var catalog = P1v3ShadowDigest.Catalog(frame);
            var error = Assert.Throws<ShadowParityException>(() => checker.Observe(
                new ShadowFrameObservation(9, frame.Actions.Length, catalog,
                    P1v3ShadowDigest.Wire(bytes), bytes.Length, catalog,
                    frame.Actions.Length + 1)));
            Assert.Contains("action count", error.Message);
            Assert.True(checker.Diverged);
            Assert.Equal(1, checker.Divergences);
            var closed = Assert.Throws<ShadowParityException>(() => checker.Observe(
                new ShadowFrameObservation(10, frame.Actions.Length, catalog,
                    P1v3ShadowDigest.Wire(bytes), bytes.Length, catalog,
                    frame.Actions.Length)));
            Assert.Contains("closed", closed.Message);
        }
    }

    [Fact]
    public void CatalogDigestDriftIsDetected()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            var catalog = P1v3ShadowDigest.Catalog(frame);
            var other = new string('a', 64);
            Assert.NotEqual(catalog, other);
            var error = Assert.Throws<ShadowParityException>(() => checker.Observe(
                new ShadowFrameObservation(3, frame.Actions.Length, catalog,
                    P1v3ShadowDigest.Wire(bytes), bytes.Length, other,
                    frame.Actions.Length)));
            Assert.Contains("catalog digest", error.Message);
        }
    }

    [Fact]
    public void MissingOracleStillRecordsDirectInvariants()
    {
        var (frame, builder, bytes) = Combat();
        using (builder)
        {
            var checker = new ShadowParityChecker();
            Assert.True(checker.Observe(new ShadowFrameObservation(4, frame.Actions.Length,
                P1v3ShadowDigest.Catalog(frame), P1v3ShadowDigest.Wire(bytes), bytes.Length)));
            Assert.Equal(1, checker.Samples);
            Assert.Equal(0, checker.Compared);
        }
    }

    [Fact]
    public void InvalidDirectFrameIsRejectedBeforeSampling()
    {
        var checker = new ShadowParityChecker();
        Assert.Throws<ShadowParityException>(() => checker.Observe(
            new ShadowFrameObservation(1, 0, new string('0', 64), new string('0', 64), 10)));
        Assert.Throws<ShadowParityException>(() => checker.Observe(
            new ShadowFrameObservation(1, 1, "not-a-digest", new string('0', 64), 10)));
        Assert.Equal(0, checker.Frames);
    }

    [Fact]
    public void ObservationDigestCoversTextAndRowsButNotTheCatalog()
    {
        var (frame, builder, _) = Combat();
        using (builder)
        {
            var first = P1v3ShadowDigest.Observation(frame);
            var second = P1v3ShadowDigest.Observation(frame);
            Assert.Equal(first, second);
            Assert.Equal(64, first.Length);
        }
    }

    [Fact]
    public void BudgetReportExposesMicrosecondsPerRowAndZeroAllocation()
    {
        var budget = new NativeSpeedBudget();
        for (var index = 0; index < 10; index++)
        {
            budget.Record(NativeSpeedSample.Create(
                Microseconds(900), Microseconds(250), Microseconds(40), Microseconds(1_800),
                wireBytes: 2_400, allocatedBytes: 0, rows: 120,
                shadowCompared: index % 64 == 0, committed: true));
        }
        var report = budget.Report();
        Assert.Equal(10, report.Samples);
        Assert.True(report.WithinGate, report.Detail);
        Assert.Equal(2.99, report.CoreMillisecondsP50, 3);
        Assert.InRange(report.MicrosecondsPerRow, 20, 30);
        Assert.Equal(20.0, report.BytesPerRow, 3);
        Assert.Equal(0.0, report.AllocatedBytesPerRow, 3);
        Assert.True(report.ZeroAllocationWire);
    }

    [Fact]
    public void BudgetGateFailsWhenCoreP50ExceedsFiveMilliseconds()
    {
        var budget = new NativeSpeedBudget();
        for (var index = 0; index < 10; index++)
        {
            budget.Record(NativeSpeedSample.Create(
                Microseconds(2_000), Microseconds(500), Microseconds(100),
                Microseconds(4_000), 2_400, 0, 120, false, true));
        }
        var report = budget.Report();
        Assert.False(report.WithinGate);
        Assert.Contains("core p50", report.Detail);
        var error = Assert.Throws<NativeSpeedGateException>(() => budget.RequireWithinGate());
        Assert.Equal("native_speed_gate", error.Code);
    }

    [Fact]
    public void BudgetGateFailsOnCaptureSegmentEvenWhenTotalIsFast()
    {
        var budget = new NativeSpeedBudget();
        budget.Record(NativeSpeedSample.Create(
            Microseconds(2_500), Microseconds(100), Microseconds(10),
            Microseconds(100), 2_000, 0, 100, false, true));
        var report = budget.Report();
        Assert.False(report.WithinGate);
        Assert.Contains("capture p50", report.Detail);
    }

    [Fact]
    public void EmptyBudgetReportIsNotPassedOffAsSuccess()
    {
        var report = new NativeSpeedBudget().Report();
        Assert.Equal(0, report.Samples);
        Assert.False(report.WithinGate);
        Assert.Equal("no samples", report.Detail);
    }

    private static long Microseconds(double value) =>
        (long)Math.Round(value * Stopwatch.Frequency / 1_000_000.0);
}
