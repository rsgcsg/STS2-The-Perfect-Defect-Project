using System.Diagnostics;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DirectHost.Tests;

public sealed class P1v3WireWriterTests
{
    private readonly ITestOutputHelper _output;

    public P1v3WireWriterTests(ITestOutputHelper output) => _output = output;

    private static byte[] Encode(P1v3Frame frame, out int length)
    {
        using var writer = new P1v3WireWriter();
        var encoded = writer.Encode(frame);
        length = encoded.Bytes.Length;
        return encoded.Bytes.ToArray();
    }

    [Fact]
    public void HeaderAndDigestsMatchThePythonContract()
    {
        var fixture = ParityFixtures.Build("combat");
        var view = WireView.Parse(fixture.Bytes);
        Assert.Equal(P1v3Wire.HeaderBytes, view.Raw.Length - view.PayloadBytes);
        Assert.Equal(P1v3Wire.SchemaHashU64, view.SchemaHash);
        Assert.Equal(P1v3Wire.EncoderShaU64, view.EncoderSha);
        Assert.Equal(DefVocab.Standard().VersionToken, view.VocabVersion);
        Assert.NotEqual(0UL, view.VocabVersion);
        Assert.Equal(fixture.Bytes.Length, view.TotalBytes);
        Assert.Equal(fixture.Bytes.Length - P1v3Wire.HeaderBytes, view.PayloadBytes);
        Assert.Equal(Crc32.Compute(view.Payload), view.Crc);
        Assert.Equal(view.RecomputeObservationDigest(), view.ObservationDigest.ToArray());
        Assert.Equal(view.RecomputeCatalogDigest(), view.CatalogDigest.ToArray());
        Assert.Equal(fixture.Entities, view.Counts[0]);
        Assert.Equal(fixture.Actions, view.Counts[24]);
        Assert.Equal(fixture.Previews, view.Counts[26]);
        Assert.True(view.Counts[29] > 0);
        Assert.Equal(0, view.Counts[3] is 0 or 1 ? 0 : 1);
        Assert.Equal(1, view.Counts[4]);
    }

    [Fact]
    public void TextTableIsFrozenAfterBuild()
    {
        var frame = ParityFixtures.CreateFrame("combat", out var builder);
        using (builder)
        {
            var error = Assert.Throws<P1v3WireException>(() => frame.Texts.Add("late"));
            Assert.Equal("text_frozen", error.Code);
        }
    }

    [Fact]
    public void EmptyFrameHasTheExactContractSize()
    {
        using var builder = new P1v3FrameBuilder();
        var frame = builder.Build();
        using var writer = new P1v3WireWriter();
        var encoded = writer.Encode(frame);
        Assert.Equal(184, encoded.Bytes.Length);
        Assert.Equal(8, encoded.PayloadBytes);
        var view = WireView.Parse(encoded.Bytes.ToArray());
        Assert.Equal(1, view.Counts[29]);
        Assert.Equal(0, view.TextBytes);
        Assert.Equal("", view.Text(0));
    }

    [Fact]
    public void EncodingIsAllocationFreeAfterWarmup()
    {
        var frame = ParityFixtures.CreateFrame("combat", out var builder);
        using (builder)
        using (var writer = new P1v3WireWriter())
        {
            for (var index = 0; index < 8; index++)
            {
                _ = writer.Encode(frame);
            }
            var before = GC.GetAllocatedBytesForCurrentThread();
            var encoded = writer.Encode(frame);
            var after = GC.GetAllocatedBytesForCurrentThread();
            _output.WriteLine($"encode bytes={encoded.Bytes.Length} allocated={after - before}");
            Assert.True(encoded.Bytes.Length > P1v3Wire.HeaderBytes);
            Assert.Equal(0, after - before);
        }
    }

    [Fact]
    public void ReportsMicrosecondsAndBytesPerRow()
    {
        var frame = ParityFixtures.CreateFrame("combat", out var builder);
        using (builder)
        using (var writer = new P1v3WireWriter())
        {
            var bytes = 0;
            for (var index = 0; index < 32; index++)
            {
                bytes = writer.Encode(frame).Bytes.Length;
            }
            const int iterations = 500;
            var before = GC.GetAllocatedBytesForCurrentThread();
            var started = Stopwatch.GetTimestamp();
            for (var index = 0; index < iterations; index++)
            {
                _ = writer.Encode(frame);
            }
            var elapsed = Stopwatch.GetElapsedTime(started);
            var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            var microseconds = elapsed.TotalMilliseconds * 1000.0 / iterations;
            var allocatedPerRow = (double)allocated / iterations;
            _output.WriteLine(
                $"combat frame: {microseconds:F2} us/row, {allocatedPerRow:F1} bytes allocated/row, " +
                $"{bytes} wire bytes/row, {iterations} iterations");
            Assert.True(microseconds > 0);
            Assert.True(bytes > 0);
            Assert.Equal(0, allocated);
        }
    }

    [Fact]
    public void HiddenDrawOrderMutationIsByteIdentical()
    {
        var ordered = ParityFixtures.Build("draw");
        var mutated = ParityFixtures.Build("draw_mutated");
        Assert.Equal(ordered.Entities, mutated.Entities);
        Assert.Equal(ordered.Bytes, mutated.Bytes);
        Assert.Equal(ordered.Sha256, mutated.Sha256);
    }

    [Fact]
    public void UnorderedViewRanksFollowPublicKeysNotHiddenOrder()
    {
        var view = WireView.Parse(ParityFixtures.Build("draw").Bytes);
        var cards = view.Counts[1];
        var keys = new Dictionary<ushort, ulong>();
        for (var row = 0; row < cards; row++)
        {
            keys[view.U16(1, 0, row)] = view.U64(1, 1, row);
        }
        foreach (var role in new[] { ViewRole.Draw, ViewRole.Deck })
        {
            var roleKeys = new List<ulong>();
            var expectedRank = 0;
            for (var row = 0; row < view.Counts[2]; row++)
            {
                if (view.U8(2, 0, row) != (byte)role)
                {
                    continue;
                }
                Assert.Equal(expectedRank, view.U16(2, 2, row));
                expectedRank++;
                roleKeys.Add(keys[view.U16(2, 1, row)]);
            }
            Assert.True(roleKeys.Count > 0);
            Assert.Equal(roleKeys.OrderBy(value => value).ToArray(), roleKeys.ToArray());
        }
    }

    [Fact]
    public void OrderedHandPreservesVisibleOrder()
    {
        var view = WireView.Parse(ParityFixtures.Build("combat").Bytes);
        var names = new Dictionary<ushort, string>();
        for (var row = 0; row < view.Counts[1]; row++)
        {
            names[view.U16(1, 0, row)] = view.Text(view.U32(1, 18, row));
        }
        var hand = new List<string>();
        for (var row = 0; row < view.Counts[2]; row++)
        {
            if (view.U8(2, 0, row) == (byte)ViewRole.Hand)
            {
                hand.Add(names[view.U16(2, 1, row)]);
            }
        }
        Assert.Equal(new[] { "Strike", "Defend", "Bash", "Zap", "Future Card" },
            hand.ToArray());
    }

    [Fact]
    public void TriStatesAreExplicitNotSentinelNumbers()
    {
        var view = WireView.Parse(ParityFixtures.Build("unknown").Bytes);
        var states = new List<byte>();
        for (var row = 0; row < view.Counts[1]; row++)
        {
            states.Add(view.U8(1, 6, row));
            states.Add(view.U8(1, 8, row));
            states.Add(view.U8(1, 10, row));
        }
        Assert.All(states, value => Assert.InRange(value, 0, 2));
        Assert.Contains((byte)TriState.Value, states);
        Assert.Contains((byte)TriState.Missing, states);
    }

    [Fact]
    public void FiveTargetPreviewsAreUncappedAndGrouped()
    {
        var fixture = ParityFixtures.Build("preview5");
        var view = WireView.Parse(fixture.Bytes);
        Assert.Equal(5, CountActionPreviews(view, 5));
        var action = -1;
        for (var row = 0; row < view.Counts[24]; row++)
        {
            if (view.U16(24, 6, row) == 5)
            {
                action = row;
                Assert.Equal(6, view.U16(24, 5, row));
                break;
            }
        }
        Assert.True(action >= 0);
        var targets = new HashSet<ushort>();
        var previews = 0;
        for (var row = 0; row < view.Counts[26]; row++)
        {
            if (view.U16(26, 0, row) == action)
            {
                previews++;
                targets.Add(view.U16(26, 1, row));
                Assert.Equal((byte)TriState.Value, view.U8(26, 2, row));
                Assert.Equal(8f, view.F32(26, 3, row));
            }
        }
        Assert.Equal(5, previews);
        Assert.Equal(5, targets.Count);
    }

    private static int CountActionPreviews(WireView view, int expected)
    {
        for (var row = 0; row < view.Counts[24]; row++)
        {
            if (view.U16(24, 6, row) == expected)
            {
                return expected;
            }
        }
        return 0;
    }

    [Fact]
    public void UnknownCardAndActionKeepTextFallback()
    {
        var view = WireView.Parse(ParityFixtures.Build("unknown").Bytes);
        var unknownCards = 0;
        for (var row = 0; row < view.Counts[1]; row++)
        {
            if (view.U8(1, 3, row) == 0)
            {
                unknownCards++;
                Assert.Equal(0, view.U16(1, 2, row));
                Assert.False(string.IsNullOrEmpty(view.Text(view.U32(1, 19, row))));
            }
        }
        Assert.True(unknownCards > 0);
        var unknownActions = 0;
        for (var row = 0; row < view.Counts[24]; row++)
        {
            if (view.U8(24, 1, row) == 0)
            {
                unknownActions++;
                Assert.Equal(0, view.U16(24, 0, row));
                Assert.Equal("combat.future_action", view.Text(view.U32(24, 4, row)));
            }
        }
        Assert.Equal(1, unknownActions);
    }

    [Fact]
    public void ExtensionRefFollowsCanonicalEntityReorder()
    {
        var view = WireView.Parse(ParityFixtures.Build("ref_remap").Bytes);
        Assert.Equal(1, view.Counts[27]);
        Assert.Equal((byte)ExtensionDType.Ref, view.U8(27, 3, 0));
        Assert.Equal("$.object.ref_target", view.Text(view.U32(27, 1, 0)));
        var ownerSlot = view.U16(27, 2, 0);
        var target = checked((ushort)view.U64(27, 4, 0));
        Assert.Equal((ushort)2, ownerSlot);
        Assert.Equal((ushort)0, target);
        var owner = (ushort)(ownerSlot - 1);
        Assert.NotEqual(owner, target);
        Assert.Equal("Ref Owner", view.Text(view.U32(28, 2, owner)));
        Assert.Equal("Ref Target", view.Text(view.U32(28, 2, target)));
        Assert.True(view.U64(28, 1, owner) > view.U64(28, 1, target));
    }
}
