using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

public sealed class ReceiptAccounting
{
    public long Requests { get; private set; }
    public long Delivered { get; private set; }
    public long NotStarted { get; private set; }
    public long Unknown { get; private set; }
    public long EnvCrash { get; private set; }

    public void Record(DirectReceiptStatus status)
    {
        Requests++;
        switch (status)
        {
            case DirectReceiptStatus.Delivered:
                Delivered++;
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
}

public readonly record struct DirectStepOutcome(
    DirectReceiptStatus Status,
    ushort ActionIndex,
    ulong ReceiptId,
    bool CanRetry,
    string Detail);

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
    private bool _faulted;
    private bool _disposed;

    public DirectHostSession(INativeGameBridge bridge, DirectBinaryTransport transport,
        P1v3WireWriter writer, DefVocab vocab, int intentCapacity = 4)
    {
        _bridge = bridge ?? throw new ArgumentNullException(nameof(bridge));
        _transport = transport ?? throw new ArgumentNullException(nameof(transport));
        _writer = writer ?? throw new ArgumentNullException(nameof(writer));
        _vocab = vocab ?? throw new ArgumentNullException(nameof(vocab));
        IntentHistory = new RenderIntentRing(intentCapacity);
    }

    public ReceiptAccounting Accounting { get; } = new();
    public RenderIntentRing IntentHistory { get; }
    public int LoadMapSaveCount { get; private set; }
    public bool Faulted => _faulted;

    public DirectStepOutcome Step()
    {
        ThrowIfDisposed();
        if (_faulted)
        {
            throw new DirectHostSessionException("session_faulted",
                "a previous request isolated an environment crash");
        }
        var snapshotId = _bridge.SnapshotId;
        var controlToken = _bridge.ControlToken;
        using var builder = new P1v3FrameBuilder { VocabVersion = 0 };
        var frame = _bridge.BuildFrame(builder, _vocab);
        if (frame.Actions.Length == 0)
        {
            throw new DirectHostSessionException("empty_catalog",
                "a decision frame needs at least one action");
        }
        var encoded = _writer.Encode(frame);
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
            if (!_bridge.ApplyAction(receipt.ActionIndex))
            {
                throw new DirectHostSessionException("apply_refused",
                    $"native bridge refused action {receipt.ActionIndex}");
            }
        }
        foreach (var intent in CaptureRenderedIntents())
        {
            IntentHistory.Record(snapshotId, intent);
        }
        return new DirectStepOutcome(receipt.Status, receipt.ActionIndex, receipt.ReceiptId,
            receipt.IsRetryable, receipt.Detail);
    }

    private IReadOnlyList<NativeRenderedIntent> CaptureRenderedIntents() =>
        _bridge is INativeIntentSource source
            ? source.RenderedIntents()
            : Array.Empty<NativeRenderedIntent>();

    public void LoadMapSave(ReadOnlySpan<byte> save)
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
            throw new DirectHostSessionException("save_refused", "native bridge refused the save");
        }
        LoadMapSaveCount++;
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
        _transport.Dispose();
        _writer.Dispose();
    }
}

/// <summary>Optional bridge extension for the K=4 rendered-intent ring.</summary>
public interface INativeIntentSource
{
    IReadOnlyList<NativeRenderedIntent> RenderedIntents();
}
