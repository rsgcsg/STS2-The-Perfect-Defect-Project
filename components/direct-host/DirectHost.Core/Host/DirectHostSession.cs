using System.Diagnostics;
using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

public sealed class ReceiptAccounting
{
    public long Requests { get; private set; }
    public long CommitAcks { get; private set; }
    public long Delivered { get; private set; }
    public long NotStarted { get; private set; }
    public long Unknown { get; private set; }
    public long EnvCrash { get; private set; }

    /// <summary>
    /// Count one request and its transport status.  <see cref="Delivered"/> is
    /// deliberately not incremented here: a server-side "delivered" receipt only
    /// starts the native commit and the session settles it after the bridge
    /// returns a verified successor.
    /// </summary>
    public void Record(DirectReceiptStatus status)
    {
        Requests++;
        switch (status)
        {
            case DirectReceiptStatus.Delivered:
                break;
            case DirectReceiptStatus.NotStarted:
                NotStarted++;
                break;
            case DirectReceiptStatus.Unknown:
                Unknown++;
                break;
            case DirectReceiptStatus.EnvCrash:
                EnvCrash++;
                break;
            default:
                throw new DirectHostSessionException("receipt_status",
                    $"unknown receipt status {(byte)status}");
        }
    }

    public void RecordDelivered() => Delivered++;

    public void RecordCommitAck() => CommitAcks++;
}

public readonly record struct DirectStepOutcome(
    DirectReceiptStatus Status,
    ushort ActionIndex,
    ulong ReceiptId,
    bool CanRetry,
    string Detail,
    bool Terminal = false,
    bool Truncated = false);

/// <summary>
/// Direct in-process host loop: capture a P1v3 frame, send it on the binary
/// Unix socket, receive exactly one action index, then apply it to the native
/// bridge.  Receipt semantics are fail-closed:
/// <list type="bullet">
/// <item><c>unknown</c> is never retried by the session (CanRetry=false);</item>
/// <item><c>not_started</c> is tracked separately and may be retried by the caller;</item>
/// <item><c>env_crash</c> faults and isolates the session from later requests.</item>
/// </list>
/// <c>LoadMapSave</c> only calls the in-process bridge hook; it never respawns a
/// process or reconnects the socket.
/// </summary>
public sealed class DirectHostSession : IDisposable
{
    private readonly INativeGameBridge _bridge;
    private readonly DirectBinaryTransport _transport;
    private readonly P1v3WireWriter _writer;
    private readonly DefVocab _vocab;
    private readonly DirectHostProfile? _profile;
    private bool _faulted;
    private bool _disposed;

    public DirectHostSession(INativeGameBridge bridge, DirectBinaryTransport transport,
        P1v3WireWriter writer, DefVocab vocab, int intentCapacity = 4,
        DirectHostProfile? profile = null)
    {
        _bridge = bridge ?? throw new ArgumentNullException(nameof(bridge));
        _transport = transport ?? throw new ArgumentNullException(nameof(transport));
        _writer = writer ?? throw new ArgumentNullException(nameof(writer));
        _vocab = vocab ?? throw new ArgumentNullException(nameof(vocab));
        if (!vocab.IsFrozen)
        {
            throw new ArgumentException("DirectHostSession requires a frozen DefVocab",
                nameof(vocab));
        }
        if (vocab.VersionToken == 0)
        {
            throw new ArgumentException("vocabulary version token must be non-zero",
                nameof(vocab));
        }
        IntentHistory = new RenderIntentRing(intentCapacity);
        _profile = profile;
    }

    public ReceiptAccounting Accounting { get; } = new();
    public RenderIntentRing IntentHistory { get; }
    public DirectHostProfile? Profile => _profile;
    public ulong VocabVersion => _vocab.VersionToken;
    public int LoadMapSaveCount { get; private set; }
    public int EpisodesStarted { get; private set; } = 1;
    public bool Faulted => _faulted;

    /// <summary>
    /// Begin the next episode on the same in-process bridge and persistent
    /// transport.  The bridge rotates its snapshot/control identity and episode
    /// id; the session drops the previous episode's rendered-intent ring.  No
    /// socket reconnect or process respawn happens here.
    /// </summary>
    public void ResetEpisode()
    {
        ThrowIfDisposed();
        if (_faulted)
        {
            throw new DirectHostSessionException("session_faulted",
                "a previous request isolated an environment crash");
        }
        _bridge.Reset();
        IntentHistory.Clear();
        LoadMapSaveCount = 0;
        EpisodesStarted++;
    }

    public DirectStepOutcome Step()
    {
        ThrowIfDisposed();
        if (_faulted)
        {
            throw new DirectHostSessionException("session_faulted",
                "a previous request isolated an environment crash");
        }
        var profile = _profile;
        var profileCpuStart = profile is null ? 0 : DirectHostProfile.ProcessCpuTicks();
        var profileAllocStart = profile is null
            ? 0 : GC.GetAllocatedBytesForCurrentThread();
        var profileVerb = DirectProfileVerb.Other;
        profile?.BeginStep();
        try
        {
            var snapshotId = _bridge.SnapshotId;
            var controlToken = _bridge.ControlToken;
            using var builder = new P1v3FrameBuilder
            {
                VocabVersion = _vocab.VersionToken,
                SnapshotId = snapshotId,
                ControlToken = controlToken,
            };
            var captureStarted = profile is null ? 0 : Stopwatch.GetTimestamp();
            var frame = _bridge.BuildFrame(builder, _vocab);
            if (profile is not null)
                profile.Add(DirectProfilePhase.Capture,
                    Stopwatch.GetTimestamp() - captureStarted);
            if (frame.VocabVersion != _vocab.VersionToken)
            {
                throw new DirectHostSessionException("vocab_token",
                    $"frame vocabulary token {frame.VocabVersion} != " +
                    $"frozen token {_vocab.VersionToken}");
            }
            if (frame.Actions.Length == 0)
            {
                // A terminal run has no decision catalog.  It is a successful final
                // state, not an empty catalog: the killing/finishing action already
                // carried its terminal CommitAck on the previous Step.
                if (_bridge is INativeTerminalSource { IsTerminal: true })
                {
                    profileVerb = DirectProfileVerb.Terminal;
                    return new DirectStepOutcome(DirectReceiptStatus.Delivered, 0, 0, false,
                        "terminal", Terminal: true);
                }
                throw new DirectHostSessionException("empty_catalog",
                    "a decision frame needs at least one action");
            }
            var encodeStarted = profile is null ? 0 : Stopwatch.GetTimestamp();
            var encoded = _writer.Encode(frame);
            if (profile is not null)
                profile.Add(DirectProfilePhase.Encode,
                    Stopwatch.GetTimestamp() - encodeStarted);
            DirectReceipt receipt;
            try
            {
                receipt = _transport.Exchange(encoded.Bytes, snapshotId, controlToken);
            }
            catch (DirectHostEnvCrashException)
            {
                Accounting.Record(DirectReceiptStatus.EnvCrash);
                _faulted = true;
                throw;
            }
            catch (DirectBinaryProtocolException error)
            {
                Accounting.Record(DirectReceiptStatus.EnvCrash);
                _faulted = true;
                throw new DirectHostEnvCrashException(error.Message);
            }
            Accounting.Record(receipt.Status);
            if (receipt.Status == DirectReceiptStatus.EnvCrash)
            {
                _faulted = true;
                throw new DirectHostEnvCrashException(receipt.Detail);
            }
            if (receipt.Status == DirectReceiptStatus.Delivered)
            {
                if (receipt.ActionIndex >= frame.Actions.Length)
                {
                    _faulted = true;
                    throw new DirectHostSessionException("action_index",
                        $"server returned action {receipt.ActionIndex} outside the catalog");
                }
                var binding = frame.LoweredAction(receipt.ActionIndex);
                if (binding is null)
                {
                    _faulted = true;
                    throw new DirectHostSessionException("binding_missing",
                        $"action {receipt.ActionIndex} has no native binding");
                }
                profileVerb = DirectHostProfile.VerbFor(binding.ActionKind,
                    SceneFamilyOf(frame));
                // The aggregator may have waited on the GPU.  The binding carries the
                // exact state the frame was built against, so a changed snapshot or
                // control token refuses the commit before the native call.
                if (_bridge.SnapshotId != binding.ExpectedSnapshotId ||
                    _bridge.ControlToken != binding.ControlToken)
                {
                    throw new DirectHostSessionException("stale_snapshot",
                        $"native snapshot/token changed while awaiting action " +
                        $"{receipt.ActionIndex}; commit refused");
                }
                var commitStarted = profile is null ? 0 : Stopwatch.GetTimestamp();
                var commit = _bridge.CommitAction(binding);
                if (profile is not null)
                    profile.Add(DirectProfilePhase.Commit,
                        Stopwatch.GetTimestamp() - commitStarted);
                var terminal = commit.Delivered && commit.Facts.Terminal;
                var truncated = commit.Delivered && !terminal && commit.Facts.Truncated;
                var ack = BuildCommitAck(receipt.ReceiptId, commit, frame, terminal,
                    truncated, controlToken);
                SendCommitAck(ack, _bridge.SnapshotId, controlToken);
                Accounting.RecordCommitAck();
                if (!commit.Delivered)
                {
                    throw new DirectHostSessionException("apply_refused",
                        $"native bridge refused action {receipt.ActionIndex}: {commit.Detail}");
                }
                if (commit.SuccessorSnapshotId == 0 ||
                    commit.SuccessorSnapshotId == binding.ExpectedSnapshotId ||
                    _bridge.SnapshotId != commit.SuccessorSnapshotId)
                {
                    _faulted = true;
                    throw new DirectHostSessionException("commit_successor",
                        $"native commit for action {receipt.ActionIndex} has no verified " +
                        $"successor (receipt {commit.SuccessorSnapshotId}, " +
                        $"bridge {_bridge.SnapshotId})");
                }
                if (terminal)
                {
                    // A killing/finishing action has no successor decision.  It is
                    // settled by its terminal CommitAck, not by asking for another
                    // frame that would expose an empty catalog.
                    Accounting.RecordDelivered();
                    RecordRenderedIntents(snapshotId);
                    profileVerb = DirectProfileVerb.Terminal;
                    return new DirectStepOutcome(receipt.Status, receipt.ActionIndex,
                        receipt.ReceiptId, receipt.IsRetryable, receipt.Detail,
                        Terminal: true);
                }
                if (truncated)
                {
                    Accounting.RecordDelivered();
                    RecordRenderedIntents(snapshotId);
                    return new DirectStepOutcome(receipt.Status, receipt.ActionIndex,
                        receipt.ReceiptId, receipt.IsRetryable, receipt.Detail,
                        Terminal: false, Truncated: true);
                }
                // Only a confirmed native commit with a verified successor settles
                // a delivered request.
                Accounting.RecordDelivered();
            }
            RecordRenderedIntents(snapshotId);
            return new DirectStepOutcome(receipt.Status, receipt.ActionIndex, receipt.ReceiptId,
                receipt.IsRetryable, receipt.Detail);
        }
        finally
        {
            if (profile is not null)
            {
                profile.EndStep(profileVerb,
                    DirectHostProfile.ProcessCpuTicks() - profileCpuStart,
                    GC.GetAllocatedBytesForCurrentThread() - profileAllocStart);
            }
        }
    }

    private static SceneFamily SceneFamilyOf(P1v3Frame frame) =>
        frame.Scene.Length == 0 ? SceneFamily.Other : frame.Scene[0].Family;

    private DirectCommitAck BuildCommitAck(ulong receiptId, in CommitResult commit,
        P1v3Frame frame, bool terminal, bool truncated, ulong controlToken)
    {
        var facts = commit.Facts;
        var ascension = frame.Run.Length != 0 &&
                        frame.Run[0].AscensionState == TriState.Value
            ? Math.Min(frame.Run[0].Ascension, (byte)10)
            : (byte)0;
        var nextFlags = commit.Delivered && !terminal && !truncated &&
                        commit.SuccessorSnapshotId != 0 &&
                        _bridge.SnapshotId == commit.SuccessorSnapshotId
            ? DirectCommitAck.HasSuccessorFlag
            : 0u;
        if (truncated)
        {
            nextFlags |= DirectCommitAck.TruncatedFlag;
        }
        if (_bridge is INativeEpisodeMarkers markers)
        {
            if (markers.EpisodeIsSaveStart)
                nextFlags |= DirectCommitAck.SaveStartFlag;
            if (markers.EpisodeIsProblemSave)
                nextFlags |= DirectCommitAck.ProblemSaveFlag;
        }
        var status = commit.Delivered ? DirectReceiptStatus.Delivered : commit.CommitStatus;
        var reward = terminal && float.IsFinite(facts.Reward) ? facts.Reward : 0f;
        var hpTarget = float.IsFinite(facts.HpTarget) ? facts.HpTarget : 0f;
        return new DirectCommitAck(
            receiptId,
            status,
            terminal,
            (terminal || truncated) ? Math.Min(facts.OutcomeClass, (ushort)52) : (ushort)0,
            ascension,
            facts.Combat,
            reward,
            hpTarget,
            facts.EpisodeId != 0 ? facts.EpisodeId : controlToken,
            facts.StepIndex,
            nextFlags);
    }

    private void SendCommitAck(in DirectCommitAck ack, ulong nextSnapshotId,
        ulong controlToken)
    {
        try
        {
            _transport.SendCommitAck(ack, nextSnapshotId, controlToken);
        }
        catch (DirectBinaryProtocolException error)
        {
            _faulted = true;
            throw new DirectHostEnvCrashException(error.Message);
        }
    }

    private void RecordRenderedIntents(ulong snapshotId)
    {
        foreach (var intent in CaptureRenderedIntents())
        {
            IntentHistory.Record(snapshotId, intent);
        }
    }

    private IReadOnlyList<NativeRenderedIntent> CaptureRenderedIntents() =>
        _bridge is INativeIntentSource source
            ? source.RenderedIntents()
            : Array.Empty<NativeRenderedIntent>();

    public void LoadMapSave(ReadOnlySpan<byte> save)
    {
        var profile = _profile;
        var profileCpuStart = profile is null ? 0 : DirectHostProfile.ProcessCpuTicks();
        var profileAllocStart = profile is null
            ? 0 : GC.GetAllocatedBytesForCurrentThread();
        try
        {
            ThrowIfDisposed();
            if (_faulted)
            {
                throw new DirectHostSessionException("session_faulted",
                    "a previous request isolated an environment crash");
            }
            if (save.Length == 0)
            {
                throw new DirectHostSessionException("save_empty", "map save is empty");
            }
            if (!_bridge.LoadMapSave(save))
            {
                var detail = (_bridge as INativeLoadSaveDiagnostics)?.LastLoadSaveError;
                throw new DirectHostSessionException("save_refused",
                    string.IsNullOrWhiteSpace(detail)
                        ? "native bridge refused the save" : detail);
            }
            LoadMapSaveCount++;
        }
        finally
        {
            if (profile is not null)
            {
                profile.RecordLoadSave(
                    DirectHostProfile.ProcessCpuTicks() - profileCpuStart,
                    GC.GetAllocatedBytesForCurrentThread() - profileAllocStart);
            }
        }
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(DirectHostSession));
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        try { _profile?.WriteJson(Console.Error); }
        finally
        {
            _transport.Dispose();
            _writer.Dispose();
        }
    }
}

/// <summary>Optional bridge extension for the K=4 rendered-intent ring.</summary>
public interface INativeIntentSource
{
    IReadOnlyList<NativeRenderedIntent> RenderedIntents();
}
