using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

public readonly record struct NativePreview(
    int TargetDraft,
    TriState DamageState,
    float Damage,
    TriState BlockState,
    float Block,
    ushort Flags);

/// <summary>
/// One native (game-visible) catalog entry.  <see cref="Kind"/> is the native
/// action kind; <see cref="SubjectDraft"/> and targets are builder draft ids,
/// never transport aliases or hidden move ids.
/// </summary>
public sealed class NativeCatalogEntry
{
    public string Kind { get; init; } = string.Empty;
    public string Label { get; init; } = string.Empty;
    public int SubjectDraft { get; init; } = -1;
    public int TargetDraft { get; init; } = -1;
    public IReadOnlyList<int> TargetDrafts { get; init; } = Array.Empty<int>();
    public IReadOnlyList<NativePreview> Previews { get; init; } = Array.Empty<NativePreview>();
    public bool Mapped { get; init; } = true;

    // True when one native action carries an already-expanded public target
    // set (for example an AoE card with one preview per target).  False keeps
    // the normal one-action-per-(card,target) executable catalog shape.
    public bool MultiTarget { get; init; }
    public string ExtraJson { get; init; } = string.Empty;

    // Optional native payload operand (shop card/relic/potion, event option
    // consequence, etc.).  It is a public entity, not an alias.
    public int AttachedDraft { get; init; } = -1;
    public OperandRole AttachedRole { get; init; } = OperandRole.Ref;

    // Stable native handle for this legal catalog entry.  Zero means the
    // lowering falls back to the catalog ordinal; a real Sts2Headless bridge
    // supplies the exact native action handle.  One-to-many lowerings further
    // distinguish their alternatives by SplitOrdinal and exact operands.
    public ulong NativeHandle { get; init; }

    // Optional override; Unknown derives the opcode from the lowered kind.
    public NativeActionOpcode NativeOpcode { get; init; } = NativeActionOpcode.Unknown;
}

public sealed class NativeCatalog
{
    public IReadOnlyList<NativeCatalogEntry> Entries { get; init; } =
        Array.Empty<NativeCatalogEntry>();
}

public readonly record struct ActionBinding(ulong SnapshotId, ulong ControlToken)
{
    public void Validate()
    {
        if (SnapshotId == 0 || ControlToken == 0)
        {
            throw new P1ActionLoweringException("binding_missing",
                "snapshot id and control token must be non-zero");
        }
    }
}

public sealed class P1ActionLoweringException : Exception
{
    public P1ActionLoweringException(string code, string detail = "")
        : base(string.IsNullOrEmpty(detail) ? code : $"{code}: {detail}")
    {
        Code = code;
    }

    public string Code { get; }
}
