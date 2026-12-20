using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

/// <summary>
/// The only game-engine seam.  A real <c>Sts2Headless</c> adapter fills typed
/// public rows and applies one P1 action index; tests use the same interface.
/// No hidden move id, draw order or RNG state crosses this boundary.
/// </summary>
public interface INativeGameBridge
{
    ulong SnapshotId { get; }
    ulong ControlToken { get; }

    /// <summary>Populate and build one public P1v3 decision frame.</summary>
    P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab);

    /// <summary>
    /// Commit exactly one lowered action.  The bridge must re-verify the native
    /// handle, expected snapshot and control token against its current state and
    /// return a successor only after the exact native operation executed.
    /// </summary>
    CommitResult CommitAction(LoweredActionBinding binding);

    /// <summary>Load a map save in-process; false means the save was refused.</summary>
    bool LoadMapSave(ReadOnlySpan<byte> save);

    void Reset();
}

/// <summary>One already-rendered enemy intent.  Deliberately has no move id.</summary>
public readonly record struct NativeRenderedIntent(
    IntentKind Kind,
    ushort IntentDefId,
    string Label,
    float Incoming,
    short IncomingHits,
    short Turn);

/// <summary>
/// Public facts captured immediately after one native Commit.  The session turns
/// these into the locked 48-byte CommitAck payload; no hidden state is read.
/// </summary>
public readonly record struct DirectCommitFacts(
    bool Terminal,
    ushort OutcomeClass,
    bool Combat,
    float Reward,
    float HpTarget,
    ulong EpisodeId,
    ulong StepIndex,
    bool Truncated = false);

/// <summary>
/// Optional bridge extension carrying the current episode's start provenance.
/// The session ORs these into <c>CommitAck.NextFlags</c>; a bridge that does
/// not implement it keeps the legacy all-zero save flags.
/// </summary>
public interface INativeEpisodeMarkers
{
    /// <summary>True when this episode started by loading any map save.</summary>
    bool EpisodeIsSaveStart { get; }

    /// <summary>True when that save came from the B2 died-later pool.</summary>
    bool EpisodeIsProblemSave { get; }
}

/// <summary>
/// Optional bridge extension used when the native run is already terminal and
/// therefore has no decision catalog to exchange.
/// </summary>
public interface INativeTerminalSource
{
    bool IsTerminal { get; }
}

/// <summary>
/// Optional bridge extension carrying the native refusal detail for a rejected
/// in-process save.  The detail is diagnostic only; it never changes the
/// session's fail-closed receipt semantics.
/// </summary>
public interface INativeLoadSaveDiagnostics
{
    string LastLoadSaveError { get; }
}

public readonly record struct NativeIntentRecord(
    ulong SnapshotId,
    IntentKind Kind,
    ushort IntentDefId,
    string Label,
    float Incoming,
    short IncomingHits,
    short Turn);

/// <summary>Fixed public ring of the last K rendered intents (K = 4).</summary>
public sealed class RenderIntentRing
{
    private readonly NativeIntentRecord[] _items;
    private int _next;
    private int _count;

    public RenderIntentRing(int capacity = 4)
    {
        if (capacity <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(capacity));
        }
        _items = new NativeIntentRecord[capacity];
    }

    public int Capacity => _items.Length;
    public int Count => _count;

    public void Record(ulong snapshotId, NativeRenderedIntent intent)
    {
        if (!float.IsFinite(intent.Incoming))
        {
            throw new DirectHostSessionException("intent_non_finite",
                "rendered intent has a non-finite incoming value");
        }
        _items[_next] = new NativeIntentRecord(snapshotId, intent.Kind, intent.IntentDefId,
            intent.Label ?? string.Empty, intent.Incoming, intent.IncomingHits, intent.Turn);
        _next = (_next + 1) % _items.Length;
        if (_count < _items.Length)
        {
            _count++;
        }
    }

    /// <summary>Oldest to newest.</summary>
    public void Clear()
    {
        Array.Clear(_items);
        _next = 0;
        _count = 0;
    }

    public NativeIntentRecord[] ToArray()
    {
        var result = new NativeIntentRecord[_count];
        var start = (_next - _count + _items.Length) % _items.Length;
        for (var index = 0; index < _count; index++)
        {
            result[index] = _items[(start + index) % _items.Length];
        }
        return result;
    }
}

public class DirectHostSessionException : Exception
{
    public DirectHostSessionException(string code, string detail = "")
        : base(string.IsNullOrEmpty(detail) ? code : $"{code}: {detail}")
    {
        Code = code;
    }

    public string Code { get; }
}

public sealed class DirectHostEnvCrashException : DirectHostSessionException
{
    public DirectHostEnvCrashException(string detail)
        : base("env_crash", detail)
    {
    }
}
