using DirectHost.Core.P1v3;
using Xunit;

namespace DirectHost.Tests;

public sealed class CardTargetingTests
{
    [Fact]
    public void NoCreatureBindingDiffersFromNoEligibleCreature()
    {
        Assert.True(CardTargeting.CanPlay(true, null));
        Assert.False(CardTargeting.CanPlay(true, []));
        Assert.False(CardTargeting.CanPlay(true, [""]));
        Assert.True(CardTargeting.CanPlay(true, ["a", "b"]));
        Assert.False(CardTargeting.CanPlay(false, ["a"]));
        Assert.False(CardTargeting.CanPlay(false, null));
    }
}
