using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

/// <summary>
/// One public observation of a decision frame used by shadow parity.  The
/// native bridge fills the direct side from the typed P1v3 frame and the legacy
/// side from the canonical JSON oracle.  <see cref="LegacyCatalogDigest"/> may
/// be null on frames where the oracle cannot provide one; the checker then
/// verifies the direct-only invariants and records the gap.
/// </summary>
public readonly record struct ShadowFrameObservation(
    ulong SnapshotId,
    int ActionCount,
    string CatalogDigest,
    string WireSha256,
    int WireBytes,
    string? LegacyCatalogDigest = null,
    int? LegacyActionCount = null,
    string? LegacyStateDigest = null,
    string? ObservationDigest = null,
    string? LegacyObservationDigest = null);

public sealed class ShadowParityException : DirectHostSessionException
{
    public ShadowParityException(string detail)
        : base("shadow_parity_divergence", detail)
    {
    }
}

/// <summary>
/// Built-in 64-frame shadow parity mode.  Every <see cref="SampleEvery"/>th
/// frame is compared against the legacy JSON oracle.  A mismatch is fatal and
/// sticky: the checker refuses every later observation instead of silently
/// falling back, so the direct path can never drift while continuing to serve
/// frames.
///
/// The checker deliberately compares only quantities that are representations
/// of the same public catalog plus a byte-identity witness of the direct wire
/// frame.  It never inspects hidden state, draw order, RNG or a move id.
/// </summary>
public sealed class ShadowParityChecker
{
    public const int DefaultSampleEvery = 64;

    private readonly int _sampleEvery;
    private ShadowParityException? _divergence;
    private int _frames;
    private int _samples;
    private int _compared;
    private int _factsCompared;
    private ulong _lastSampleSnapshot;

    public ShadowParityChecker(int sampleEvery = DefaultSampleEvery)
    {
        if (sampleEvery < 1 || sampleEvery > 4096)
        {
            throw new ArgumentOutOfRangeException(nameof(sampleEvery));
        }
        _sampleEvery = sampleEvery;
    }

    public int SampleEvery => _sampleEvery;

    /// <summary>True when the next observed frame is the sampled frame.</summary>
    public bool ShouldSampleNext => _frames % _sampleEvery == 0;
    public long Frames => _frames;
    public long Samples => _samples;
    public long Compared => _compared;
    public long FactsCompared => _factsCompared;
    public long Divergences => _divergence is null ? 0 : 1;
    public ulong LastSampleSnapshot => _lastSampleSnapshot;
    public bool Diverged => _divergence is not null;
    public string? Divergence => _divergence?.Message;

    /// <summary>
    /// Advance one frame that was not selected for the oracle comparison.  The
    /// bridge calls this (or <see cref="Observe"/>) on every frame so the
    /// 1, 65, 129, ... schedule cannot stick at frame one.
    /// </summary>
    public void AdvanceFrame()
    {
        ThrowIfDiverged();
        _frames++;
    }

    /// <summary>
    /// Record one frame.  Returns true when this frame was selected for the
    /// legacy comparison.  The first frame is always sampled; later samples
    /// are every <see cref="SampleEvery"/>th frame.
    /// </summary>
    public bool Observe(in ShadowFrameObservation observation)
    {
        ThrowIfDiverged();
        Validate(observation);
        _frames++;
        var sampled = (_frames - 1) % _sampleEvery == 0;
        if (!sampled)
        {
            return false;
        }
        _samples++;
        _lastSampleSnapshot = observation.SnapshotId;
        if (observation.LegacyActionCount is { } legacyActions &&
            legacyActions != observation.ActionCount)
        {
            Fail($"action count {observation.ActionCount} != legacy {legacyActions} " +
                 $"at snapshot {observation.SnapshotId}");
        }
        if (observation.LegacyCatalogDigest is { } legacyCatalog)
        {
            if (!IsDigest(legacyCatalog))
            {
                Fail($"legacy catalog digest is not SHA-256 hex at snapshot " +
                     $"{observation.SnapshotId}");
            }
            if (!string.Equals(legacyCatalog, observation.CatalogDigest,
                    StringComparison.Ordinal))
            {
                Fail($"catalog digest {observation.CatalogDigest} != legacy " +
                     $"{legacyCatalog} at snapshot {observation.SnapshotId}");
            }
            _compared++;
        }
        if (observation.LegacyObservationDigest is { } legacyObservation)
        {
            if (!IsDigest(legacyObservation))
            {
                Fail($"legacy observation digest is not SHA-256 hex at snapshot " +
                     $"{observation.SnapshotId}");
            }
            if (observation.ObservationDigest is null)
            {
                Fail($"direct observation digest is missing at snapshot " +
                     $"{observation.SnapshotId}");
            }
            if (!string.Equals(legacyObservation, observation.ObservationDigest,
                    StringComparison.Ordinal))
            {
                Fail($"observation digest {observation.ObservationDigest} != legacy " +
                     $"{legacyObservation} at snapshot {observation.SnapshotId}");
            }
            _factsCompared++;
        }
        return true;
    }

    private void ThrowIfDiverged()
    {
        if (_divergence is not null)
        {
            throw new ShadowParityException(
                "shadow parity already diverged; the direct path is closed: " +
                _divergence.Message);
        }
    }

    private static void Validate(in ShadowFrameObservation observation)
    {
        if (observation.SnapshotId == 0)
        {
            throw new ShadowParityException("shadow frame has a zero snapshot id");
        }
        if (observation.ActionCount <= 0)
        {
            throw new ShadowParityException("shadow frame has no actions");
        }
        if (observation.WireBytes <= 0)
        {
            throw new ShadowParityException("shadow frame has no wire bytes");
        }
        if (!IsDigest(observation.CatalogDigest))
        {
            throw new ShadowParityException("direct catalog digest is not SHA-256 hex");
        }
        if (!IsDigest(observation.WireSha256))
        {
            throw new ShadowParityException("direct wire digest is not SHA-256 hex");
        }
        if (observation.LegacyActionCount is < 0)
        {
            throw new ShadowParityException("legacy action count is negative");
        }
        if (observation.ObservationDigest is { } observationDigest &&
            !IsDigest(observationDigest))
        {
            throw new ShadowParityException(
                "direct observation digest is not SHA-256 hex");
        }
        if (observation.LegacyObservationDigest is { } legacyObservation &&
            !IsDigest(legacyObservation))
        {
            throw new ShadowParityException(
                "legacy observation digest is not SHA-256 hex");
        }
    }

    private static bool IsDigest(string? value) =>
        value is { Length: 64 } && value.All(character =>
            character is >= '0' and <= '9' or >= 'a' and <= 'f');

    private void Fail(string detail)
    {
        _divergence = new ShadowParityException(detail);
        throw _divergence;
    }
}

/// <summary>
/// Canonical SHA-256 digests of a built P1v3 frame.  They are used only by
/// shadow parity and test evidence; the wire header keeps its own binary
/// observation/catalog digests.
/// </summary>
public static class P1v3ShadowDigest
{
    /// <summary>Digest of the public action catalog: actions, operands, previews.</summary>
    public static string Catalog(P1v3Frame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> number = stackalloc byte[8];
        Append(hash, "p1v3-action-catalog-1");
        BinaryPrimitives.WriteInt32LittleEndian(number, frame.Actions.Length);
        hash.AppendData(number[..4]);
        var operandCursor = 0;
        var previewCursor = 0;
        for (var index = 0; index < frame.Actions.Length; index++)
        {
            ref readonly var action = ref frame.Actions[index];
            BinaryPrimitives.WriteUInt16LittleEndian(number, action.KindId);
            hash.AppendData(number[..2]);
            hash.AppendData(new[] { action.KindKnown, action.Mapped });
            AppendText(hash, frame, action.LabelRef);
            AppendText(hash, frame, action.KindRef);
            BinaryPrimitives.WriteUInt16LittleEndian(number, action.OperandCount);
            hash.AppendData(number[..2]);
            for (var operand = 0; operand < action.OperandCount; operand++, operandCursor++)
            {
                ref readonly var row = ref frame.Operands[operandCursor];
                hash.AppendData(new[] { (byte)row.Role });
                BinaryPrimitives.WriteUInt16LittleEndian(number, row.EntityIdx);
                hash.AppendData(number[..2]);
            }
            BinaryPrimitives.WriteUInt16LittleEndian(number, action.PreviewCount);
            hash.AppendData(number[..2]);
            for (var preview = 0; preview < action.PreviewCount; preview++, previewCursor++)
            {
                ref readonly var row = ref frame.Previews[previewCursor];
                BinaryPrimitives.WriteUInt16LittleEndian(number, row.TargetEntityIdx);
                hash.AppendData(number[..2]);
                hash.AppendData(new[] { (byte)row.DamageState });
                BinaryPrimitives.WriteSingleLittleEndian(number, row.Damage);
                hash.AppendData(number[..4]);
                hash.AppendData(new[] { (byte)row.BlockState });
                BinaryPrimitives.WriteSingleLittleEndian(number, row.Block);
                hash.AppendData(number[..4]);
                BinaryPrimitives.WriteUInt16LittleEndian(number, row.Flags);
                hash.AppendData(number[..2]);
            }
        }
        if (operandCursor != frame.Operands.Length ||
            previewCursor != frame.Previews.Length)
        {
            throw new ShadowParityException(
                "catalog operand/preview counts do not match the action rows");
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>SHA-256 of the exact encoded wire bytes.</summary>
    public static string Wire(ReadOnlySpan<byte> bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    /// <summary>
    /// Digest of the public observation rows, excluding the action catalog.
    /// Text is read through the frame interner, never from live objects.
    /// </summary>
    public static string Observation(P1v3Frame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> number = stackalloc byte[8];
        Append(hash, "p1v3-observation-1");
        AppendRows(hash, frame.Entities);
        AppendRows(hash, frame.Cards);
        AppendRows(hash, frame.Views);
        AppendRows(hash, frame.Scene);
        AppendRows(hash, frame.Combat);
        AppendRows(hash, frame.Enemies);
        AppendRows(hash, frame.Statuses);
        AppendRows(hash, frame.Orbs);
        AppendRows(hash, frame.Companions);
        AppendRows(hash, frame.Players);
        AppendRows(hash, frame.Relics);
        AppendRows(hash, frame.Potions);
        AppendRows(hash, frame.Run);
        AppendRows(hash, frame.RunBosses);
        AppendRows(hash, frame.Shop);
        AppendRows(hash, frame.ShopOffers);
        AppendRows(hash, frame.Event);
        AppendRows(hash, frame.EventOptions);
        AppendRows(hash, frame.Select);
        AppendRows(hash, frame.SelectCandidates);
        AppendRows(hash, frame.Map);
        AppendRows(hash, frame.MapNodes);
        AppendRows(hash, frame.MapEdges);
        AppendRows(hash, frame.Targets);
        AppendRows(hash, frame.Extensions);
        AppendRows(hash, frame.Objects);
        var textCount = frame.Texts.Count;
        BinaryPrimitives.WriteInt32LittleEndian(number, textCount);
        hash.AppendData(number[..4]);
        for (var reference = 1; reference < textCount; reference++)
        {
            Append(hash, frame.Texts.Text(reference));
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    private static void AppendRows<T>(IncrementalHash hash, ReadOnlySpan<T> rows)
        where T : struct =>
        hash.AppendData(MemoryMarshal.AsBytes(rows));

    private static void AppendText(IncrementalHash hash, P1v3Frame frame, uint reference)
    {
        if (reference == 0)
        {
            Append(hash, string.Empty);
            return;
        }
        if (reference >= frame.Texts.Count)
        {
            throw new ShadowParityException($"text ref {reference} outside the frame");
        }
        Append(hash, frame.Texts.Text((int)reference));
    }

    private static void Append(IncrementalHash hash, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        Span<byte> length = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(length, bytes.Length);
        hash.AppendData(length);
        hash.AppendData(bytes);
    }
}
