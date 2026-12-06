using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

/// <summary>Exact native operation kind for one lowered P1 action.</summary>
public enum NativeActionOpcode : ushort
{
    Unknown = 0,
    PlayCard = 1,
    UsePotion = 2,
    EndTurn = 3,
    TakeReward = 4,
    SkipReward = 5,
    ShopBuy = 6,
    ShopPurge = 7,
    ShopLeave = 8,
    EventChoose = 9,
    EventContinue = 10,
    SelectPick = 11,
    SelectConfirm = 12,
    SelectSkip = 13,
    MapMove = 14,
}

/// <summary>
/// The native action one P1 row was lowered from.  <see cref="Handle"/> is the
/// stable native handle supplied by the game bridge (a non-zero catalog ordinal
/// is used when the bridge omits it); <see cref="SplitOrdinal"/> distinguishes
/// one-to-many lowerings such as reward alternatives.  Draft ids are remapped
/// to canonical entity indices when the frame is built.
/// </summary>
public readonly struct NativeActionOp : IEquatable<NativeActionOp>
{
    private readonly int[] _targets;

    public NativeActionOp(NativeActionOpcode opcode, ulong handle, int splitOrdinal,
        int subjectDraft, int attachedDraft, IReadOnlyList<int> targetDrafts)
    {
        if (splitOrdinal < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(splitOrdinal));
        }
        ArgumentNullException.ThrowIfNull(targetDrafts);
        Opcode = opcode;
        Handle = handle;
        SplitOrdinal = splitOrdinal;
        SubjectDraft = subjectDraft;
        AttachedDraft = attachedDraft;
        _targets = new int[targetDrafts.Count];
        for (var index = 0; index < targetDrafts.Count; index++)
        {
            _targets[index] = targetDrafts[index];
        }
    }

    public NativeActionOpcode Opcode { get; }
    public ulong Handle { get; }
    public int SplitOrdinal { get; }
    public int SubjectDraft { get; }
    public int AttachedDraft { get; }
    public IReadOnlyList<int> TargetDrafts => _targets ?? Array.Empty<int>();

    public bool Equals(NativeActionOp other)
    {
        var targets = TargetDrafts;
        var otherTargets = other.TargetDrafts;
        if (Opcode != other.Opcode || Handle != other.Handle ||
            SplitOrdinal != other.SplitOrdinal ||
            SubjectDraft != other.SubjectDraft || AttachedDraft != other.AttachedDraft ||
            targets.Count != otherTargets.Count)
        {
            return false;
        }
        for (var index = 0; index < targets.Count; index++)
        {
            if (targets[index] != otherTargets[index])
            {
                return false;
            }
        }
        return true;
    }

    public override bool Equals(object? obj) => obj is NativeActionOp other && Equals(other);

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(Opcode);
        hash.Add(Handle);
        hash.Add(SplitOrdinal);
        hash.Add(SubjectDraft);
        hash.Add(AttachedDraft);
        foreach (var target in TargetDrafts)
        {
            hash.Add(target);
        }
        return hash.ToHashCode();
    }

    public static bool operator ==(NativeActionOp left, NativeActionOp right) =>
        left.Equals(right);

    public static bool operator !=(NativeActionOp left, NativeActionOp right) =>
        !left.Equals(right);
}

/// <summary>One already-lowered operand in canonical entity-index space.</summary>
public readonly record struct LoweredActionOperand(OperandRole Role, ushort EntityIdx);

/// <summary>
/// Everything the native bridge must verify before committing the action
/// selected by the aggregator.  Submission is never a bare action index: the
/// binding names the exact native op, the snapshot and control token the frame
/// was built against, and the lowered kind/operands.
/// </summary>
public sealed class LoweredActionBinding : IEquatable<LoweredActionBinding>
{
    private readonly LoweredActionOperand[] _operands;

    public LoweredActionBinding(ushort actionIndex, NativeActionOp nativeOp,
        ulong expectedSnapshotId, ulong controlToken, string actionKind,
        IReadOnlyList<LoweredActionOperand> operands)
    {
        if (expectedSnapshotId == 0 || controlToken == 0)
        {
            throw new ArgumentException(
                "binding snapshot id and control token must be non-zero");
        }
        if (string.IsNullOrEmpty(actionKind))
        {
            throw new ArgumentException("binding action kind is required", nameof(actionKind));
        }
        ArgumentNullException.ThrowIfNull(operands);
        ActionIndex = actionIndex;
        NativeOp = nativeOp;
        ExpectedSnapshotId = expectedSnapshotId;
        ControlToken = controlToken;
        ActionKind = actionKind;
        _operands = new LoweredActionOperand[operands.Count];
        for (var index = 0; index < operands.Count; index++)
        {
            _operands[index] = operands[index];
        }
    }

    public ushort ActionIndex { get; }
    public NativeActionOp NativeOp { get; }
    public ulong ExpectedSnapshotId { get; }
    public ulong ControlToken { get; }
    public string ActionKind { get; }
    public IReadOnlyList<LoweredActionOperand> Operands => _operands;

    internal LoweredActionBinding Remap(ushort[] remap)
    {
        var operands = new LoweredActionOperand[_operands.Length];
        for (var index = 0; index < _operands.Length; index++)
        {
            operands[index] = new LoweredActionOperand(_operands[index].Role,
                Map(remap, _operands[index].EntityIdx));
        }
        var targets = new int[NativeOp.TargetDrafts.Count];
        for (var index = 0; index < targets.Length; index++)
        {
            targets[index] = Map(remap, NativeOp.TargetDrafts[index]);
        }
        var op = new NativeActionOp(NativeOp.Opcode, NativeOp.Handle,
            NativeOp.SplitOrdinal, MapOptional(remap, NativeOp.SubjectDraft),
            MapOptional(remap, NativeOp.AttachedDraft), targets);
        return new LoweredActionBinding(ActionIndex, op, ExpectedSnapshotId, ControlToken,
            ActionKind, operands);
    }

    public bool Equals(LoweredActionBinding? other)
    {
        if (other is null || ActionIndex != other.ActionIndex ||
            !NativeOp.Equals(other.NativeOp) ||
            ExpectedSnapshotId != other.ExpectedSnapshotId ||
            ControlToken != other.ControlToken ||
            !string.Equals(ActionKind, other.ActionKind, StringComparison.Ordinal) ||
            _operands.Length != other._operands.Length)
        {
            return false;
        }
        for (var index = 0; index < _operands.Length; index++)
        {
            if (_operands[index] != other._operands[index])
            {
                return false;
            }
        }
        return true;
    }

    public override bool Equals(object? obj) => obj is LoweredActionBinding other && Equals(other);

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(ActionIndex);
        hash.Add(NativeOp);
        hash.Add(ExpectedSnapshotId);
        hash.Add(ControlToken);
        hash.Add(ActionKind);
        foreach (var operand in _operands)
        {
            hash.Add(operand);
        }
        return hash.ToHashCode();
    }

    private static ushort Map(ushort[] remap, int draft)
    {
        if (draft < 0 || draft >= remap.Length)
        {
            throw new P1v3WireException("wire_bounds",
                $"lowered binding draft {draft} outside the row");
        }
        return remap[draft];
    }

    private static int MapOptional(ushort[] remap, int draft) =>
        draft < 0 ? -1 : Map(remap, draft);
}

/// <summary>
/// Native commit receipt.  <see cref="Delivered"/> is true only when the exact
/// native op executed; <see cref="SuccessorSnapshotId"/> is the verified state
/// after that commit.
/// </summary>
public readonly record struct CommitResult(
    bool Delivered,
    ulong SuccessorSnapshotId,
    string Detail = "",
    DirectReceiptStatus CommitStatus = DirectReceiptStatus.NotStarted,
    DirectCommitFacts Facts = default);
