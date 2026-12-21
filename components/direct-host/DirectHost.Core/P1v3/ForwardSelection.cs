namespace DirectHost.Core.P1v3;

/// <summary>P1 appends to a staged selection. A native click can also replace
/// the last choice, which must not be advertised as another append.</summary>
internal readonly record struct ForwardSelection(int Count, int Max)
{
    internal bool CanPick(bool selectable, bool selected) =>
        selectable && !selected && Count < Max;
}
