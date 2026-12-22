using System.Collections.Generic;

namespace DirectHost.Core.P1v3;

/// <summary>Only null means a play without a creature operand. An empty native
/// target list means the card requires a creature but none can be bound.</summary>
internal static class CardTargeting
{
    internal static bool CanPlay(bool nativePlayable, IReadOnlyList<string>? targets)
    {
        if (!nativePlayable || targets is null) return nativePlayable;
        for (int i = 0; i < targets.Count; ++i)
            if (!string.IsNullOrEmpty(targets[i])) return true;
        return false;
    }
}
