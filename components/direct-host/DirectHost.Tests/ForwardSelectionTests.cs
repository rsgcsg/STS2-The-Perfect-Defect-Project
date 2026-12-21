using DirectHost.Core.P1v3;
using Xunit;

namespace DirectHost.Tests;

public sealed class ForwardSelectionTests
{
    [Theory]
    [InlineData(0, 1, true, false, true)]
    [InlineData(1, 1, true, false, false)]
    [InlineData(1, 2, true, false, true)]
    [InlineData(1, 2, true, true, false)]
    [InlineData(1, 2, false, false, false)]
    [InlineData(2, 2, true, false, false)]
    [InlineData(0, 0, true, false, false)]
    public void NativeClickMayOnlyAppend(int count, int max, bool selectable, bool selected, bool expected)
    {
        Assert.Equal(expected, new ForwardSelection(count, max).CanPick(selectable, selected));
    }
}
