using System.Diagnostics;
using System.Text.Json;
using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

/// <summary>
/// Public action verb used by the opt-in per-step profile.  The grouping is
/// deliberately transport-level: it never adds a rule concept or a hidden
/// operand, it only names the native action kind the bridge already committed.
/// </summary>
public enum DirectProfileVerb : byte
{
    CombatPlayCard = 0,
    CombatEndTurn = 1,
    CombatPotion = 2,
    MapMove = 3,
    Reward = 4,
    Event = 5,
    Select = 6,
    Shop = 7,
    Rest = 8,
    LoadSave = 9,
    Terminal = 10,
    Other = 11,
}

/// <summary>One nested direct-step segment. Capture contains preview/markov.</summary>
public enum DirectProfilePhase : byte
{
    Capture = 0,
    Preview = 1,
    Markov = 2,
    Encode = 3,
    Commit = 4,
    Settle = 5,
}

/// <summary>
/// One verb bucket.  Phase values are totals in milliseconds for the bucket;
/// <see cref="MeanCpuMs"/> and <see cref="MeanAllocKb"/> are per request.
/// </summary>
public readonly record struct DirectVerbProfile(
    DirectProfileVerb Verb,
    int Count,
    double CpuMs,
    double CaptureMs,
    double PreviewMs,
    double MarkovMs,
    double EncodeMs,
    double CommitMs,
    double SettleMs,
    double AllocKb)
{
    public double MeanCpuMs => Count == 0 ? 0 : CpuMs / Count;
    public double MeanCaptureMs => Count == 0 ? 0 : CaptureMs / Count;
    public double MeanPreviewMs => Count == 0 ? 0 : PreviewMs / Count;
    public double MeanMarkovMs => Count == 0 ? 0 : MarkovMs / Count;
    public double MeanEncodeMs => Count == 0 ? 0 : EncodeMs / Count;
    public double MeanCommitMs => Count == 0 ? 0 : CommitMs / Count;
    public double MeanSettleMs => Count == 0 ? 0 : SettleMs / Count;
    public double MeanAllocKb => Count == 0 ? 0 : AllocKb / Count;
}

public readonly record struct DirectProfileReport(
    bool Enabled,
    int Steps,
    double CpuMs,
    double AllocKb,
    IReadOnlyList<DirectVerbProfile> Verbs,
    string Detail)
{
    public bool HasSamples => Steps > 0;

    public Dictionary<string, object?> ToJsonObject()
    {
        var verbs = new List<Dictionary<string, object?>>(Verbs.Count);
        foreach (var value in Verbs)
        {
            verbs.Add(new Dictionary<string, object?>
            {
                ["verb"] = VerbName(value.Verb),
                ["count"] = value.Count,
                ["total_cpu_ms"] = Round(value.CpuMs),
                ["mean_cpu_ms"] = Round(value.MeanCpuMs),
                ["capture_ms"] = Round(value.CaptureMs),
                ["mean_capture_ms"] = Round(value.MeanCaptureMs),
                ["preview_ms"] = Round(value.PreviewMs),
                ["mean_preview_ms"] = Round(value.MeanPreviewMs),
                ["markov_ms"] = Round(value.MarkovMs),
                ["mean_markov_ms"] = Round(value.MeanMarkovMs),
                ["encode_ms"] = Round(value.EncodeMs),
                ["mean_encode_ms"] = Round(value.MeanEncodeMs),
                ["commit_ms"] = Round(value.CommitMs),
                ["mean_commit_ms"] = Round(value.MeanCommitMs),
                ["settle_ms"] = Round(value.SettleMs),
                ["mean_settle_ms"] = Round(value.MeanSettleMs),
                ["alloc_kb"] = Round(value.AllocKb),
                ["mean_alloc_kb"] = Round(value.MeanAllocKb),
            });
        }
        return new Dictionary<string, object?>
        {
            ["schema"] = "sts2.direct-profile-1",
            ["enabled"] = Enabled,
            ["steps"] = Steps,
            ["total_cpu_ms"] = Round(CpuMs),
            ["alloc_kb"] = Round(AllocKb),
            ["verbs"] = verbs,
            ["detail"] = Detail,
        };
    }

    internal static double Round(double value) => Math.Round(value, 6,
        MidpointRounding.ToZero);

    internal static string VerbName(DirectProfileVerb verb) => verb switch
    {
        DirectProfileVerb.CombatPlayCard => "combat.play_card",
        DirectProfileVerb.CombatEndTurn => "combat.end_turn",
        DirectProfileVerb.CombatPotion => "combat.potion",
        DirectProfileVerb.MapMove => "map.move",
        DirectProfileVerb.Reward => "reward",
        DirectProfileVerb.Event => "event",
        DirectProfileVerb.Select => "select",
        DirectProfileVerb.Shop => "shop",
        DirectProfileVerb.Rest => "rest",
        DirectProfileVerb.LoadSave => "load_save",
        DirectProfileVerb.Terminal => "terminal",
        _ => "other",
    };
}

/// <summary>
/// Lightweight opt-in per-step CPU/allocation breakdown
/// (<c>RL6_DIRECT_PROFILE=1</c> or legacy <c>STS2_HEADLESS_DIRECT_PROFILE=1</c>).
/// Off, every entry point is a single static boolean check: no stopwatch, no
/// dictionary and no allocation is created.  On, the host measures one step at
/// a time on the native main thread; the profile is diagnostic only and never
/// changes an action, an operand, a receipt or a Commit rule.
/// </summary>
public sealed class DirectHostProfile
{
    public const string Schema = "sts2.direct-profile-1";

    private static readonly bool ProcessEnabled = ReadEnabled();
    private static readonly double StopwatchTicksToMilliseconds =
        1000.0 / Stopwatch.Frequency;
    private static readonly double ProcessTicksToMilliseconds =
        1.0 / TimeSpan.TicksPerMillisecond;
    private static readonly Process CurrentProcess = Process.GetCurrentProcess();

    private sealed class Bucket
    {
        internal int Count;
        internal long CpuTicks;
        internal long CaptureTicks;
        internal long PreviewTicks;
        internal long MarkovTicks;
        internal long EncodeTicks;
        internal long CommitTicks;
        internal long SettleTicks;
        internal long AllocatedBytes;
    }

    private readonly Dictionary<DirectProfileVerb, Bucket> _buckets = new();
    private readonly bool _enabled;
    private long _stepCaptureTicks;
    private long _stepPreviewTicks;
    private long _stepMarkovTicks;
    private long _stepEncodeTicks;
    private long _stepCommitTicks;
    private long _stepSettleTicks;
    private bool _stepOpen;

    public DirectHostProfile() : this(ProcessEnabled)
    {
    }

    /// <summary>Test/embedding constructor; production uses the environment.</summary>
    internal DirectHostProfile(bool enabled) => _enabled = enabled;

    public static bool Enabled => ProcessEnabled;

    public bool IsEnabled => _enabled;

    public int Steps { get; private set; }

    /// <summary>Create a profile only when the opt-in environment is set.</summary>
    public static DirectHostProfile? FromEnvironment() =>
        ProcessEnabled ? new DirectHostProfile() : null;

    private static bool ReadEnabled() =>
        Environment.GetEnvironmentVariable("RL6_DIRECT_PROFILE") == "1"
        || Environment.GetEnvironmentVariable("STS2_HEADLESS_DIRECT_PROFILE") == "1";

    /// <summary>Open one request step.  Off: no-op.</summary>
    public void BeginStep()
    {
        if (!_enabled) return;
        _stepCaptureTicks = 0;
        _stepPreviewTicks = 0;
        _stepMarkovTicks = 0;
        _stepEncodeTicks = 0;
        _stepCommitTicks = 0;
        _stepSettleTicks = 0;
        _stepOpen = true;
    }

    /// <summary>Add one nested segment to the open step.  Off: no-op.</summary>
    public void Add(DirectProfilePhase phase, long ticks)
    {
        if (!_enabled || !_stepOpen || ticks < 0) return;
        switch (phase)
        {
            case DirectProfilePhase.Capture:
                _stepCaptureTicks += ticks;
                break;
            case DirectProfilePhase.Preview:
                _stepPreviewTicks += ticks;
                break;
            case DirectProfilePhase.Markov:
                _stepMarkovTicks += ticks;
                break;
            case DirectProfilePhase.Encode:
                _stepEncodeTicks += ticks;
                break;
            case DirectProfilePhase.Commit:
                _stepCommitTicks += ticks;
                break;
            case DirectProfilePhase.Settle:
                _stepSettleTicks += ticks;
                break;
        }
    }

    /// <summary>Close one request step into its verb bucket.  Off: no-op.</summary>
    public void EndStep(DirectProfileVerb verb, long processCpuTicks, long allocatedBytes)
    {
        if (!_enabled || !_stepOpen) return;
        _stepOpen = false;
        var bucket = BucketFor(verb);
        bucket.Count++;
        bucket.CpuTicks += Math.Max(0, processCpuTicks);
        bucket.CaptureTicks += _stepCaptureTicks;
        bucket.PreviewTicks += _stepPreviewTicks;
        bucket.MarkovTicks += _stepMarkovTicks;
        bucket.EncodeTicks += _stepEncodeTicks;
        bucket.CommitTicks += _stepCommitTicks;
        bucket.SettleTicks += _stepSettleTicks;
        bucket.AllocatedBytes += Math.Max(0, allocatedBytes);
        Steps++;
    }

    /// <summary>Record one in-process load_save control request.</summary>
    public void RecordLoadSave(long processCpuTicks, long allocatedBytes)
    {
        if (!_enabled) return;
        var bucket = BucketFor(DirectProfileVerb.LoadSave);
        bucket.Count++;
        bucket.CpuTicks += Math.Max(0, processCpuTicks);
        bucket.AllocatedBytes += Math.Max(0, allocatedBytes);
        Steps++;
    }

    public DirectProfileReport Report()
    {
        if (!_enabled)
        {
            return new DirectProfileReport(false, 0, 0, 0,
                Array.Empty<DirectVerbProfile>(), "profile disabled");
        }
        var verbs = new List<DirectVerbProfile>(_buckets.Count);
        long cpuTicks = 0, allocated = 0;
        foreach (var verb in Enum.GetValues<DirectProfileVerb>())
        {
            if (!_buckets.TryGetValue(verb, out var bucket) || bucket.Count == 0) continue;
            cpuTicks += bucket.CpuTicks;
            allocated += bucket.AllocatedBytes;
            verbs.Add(new DirectVerbProfile(
                verb,
                bucket.Count,
                bucket.CpuTicks * ProcessTicksToMilliseconds,
                bucket.CaptureTicks * StopwatchTicksToMilliseconds,
                bucket.PreviewTicks * StopwatchTicksToMilliseconds,
                bucket.MarkovTicks * StopwatchTicksToMilliseconds,
                bucket.EncodeTicks * StopwatchTicksToMilliseconds,
                bucket.CommitTicks * StopwatchTicksToMilliseconds,
                bucket.SettleTicks * StopwatchTicksToMilliseconds,
                bucket.AllocatedBytes / 1024.0));
        }
        return new DirectProfileReport(true, Steps,
            cpuTicks * ProcessTicksToMilliseconds, allocated / 1024.0, verbs,
            Steps == 0 ? "no samples" : "capture contains preview/markov; settle is inside commit");
    }

    /// <summary>
    /// Emit one machine-readable line on session close.  <paramref name="writer"/>
    /// is stderr in the real process so the direct stdout protocol is untouched.
    /// </summary>
    public void WriteJson(TextWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);
        if (!_enabled) return;
        writer.WriteLine("[direct-profile] " + JsonSerializer.Serialize(Report().ToJsonObject()));
        writer.Flush();
    }

    /// <summary>Map one lowered native kind plus scene family to its verb bucket.</summary>
    public static DirectProfileVerb VerbFor(string? actionKind, SceneFamily family)
    {
        var kind = actionKind ?? string.Empty;
        if (kind.StartsWith("combat.play_card", StringComparison.Ordinal))
            return DirectProfileVerb.CombatPlayCard;
        if (kind.StartsWith("combat.end_turn", StringComparison.Ordinal))
            return DirectProfileVerb.CombatEndTurn;
        if (kind is "combat.use_potion" or "potion.use" or "potion.discard")
            return DirectProfileVerb.CombatPotion;
        if (kind.StartsWith("map.", StringComparison.Ordinal))
            return DirectProfileVerb.MapMove;
        if (kind.StartsWith("shop.", StringComparison.Ordinal)
            || kind.StartsWith("native.shop_", StringComparison.Ordinal))
            return DirectProfileVerb.Shop;
        if (kind is "relic.choose" or "relic.skip" or "upgrade.choose"
            or "upgrade.finish" or "upgrade.confirm")
            return family == SceneFamily.Rest ? DirectProfileVerb.Rest
                : DirectProfileVerb.Select;
        if (kind.StartsWith("select.", StringComparison.Ordinal)
            || kind.StartsWith("bundle.", StringComparison.Ordinal)
            || kind.StartsWith("crystal_sphere.", StringComparison.Ordinal)
            || kind.StartsWith("deck.", StringComparison.Ordinal))
            return DirectProfileVerb.Select;
        if (kind.StartsWith("event.", StringComparison.Ordinal))
            return family == SceneFamily.Rest ? DirectProfileVerb.Rest
                : DirectProfileVerb.Event;
        if (kind is "native.proceed" or "native.reward_take" or "native.reward_skip"
            or "native.reward_alternative" or "native.treasure_open"
            or "native.treasure_relic" or "native.treasure_skip")
            return family == SceneFamily.Rest ? DirectProfileVerb.Rest
                : family == SceneFamily.Reward || kind.StartsWith("native.reward", StringComparison.Ordinal)
                    ? DirectProfileVerb.Reward
                    : DirectProfileVerb.Event;
        if (kind is "run.abandon" or "run.abandon_cancel")
            return DirectProfileVerb.Event;
        if (kind is "game_over" or "terminal")
            return DirectProfileVerb.Terminal;
        return family switch
        {
            SceneFamily.Rest => DirectProfileVerb.Rest,
            SceneFamily.Shop => DirectProfileVerb.Shop,
            SceneFamily.Reward => DirectProfileVerb.Reward,
            SceneFamily.Event => DirectProfileVerb.Event,
            SceneFamily.Select => DirectProfileVerb.Select,
            SceneFamily.Map => DirectProfileVerb.MapMove,
            SceneFamily.Combat => DirectProfileVerb.Other,
            _ => DirectProfileVerb.Other,
        };
    }

    /// <summary>Current process CPU time in <see cref="TimeSpan"/> ticks.</summary>
    public static long ProcessCpuTicks() => CurrentProcess.TotalProcessorTime.Ticks;

    private Bucket BucketFor(DirectProfileVerb verb)
    {
        if (!_buckets.TryGetValue(verb, out var bucket))
        {
            bucket = new Bucket();
            _buckets[verb] = bucket;
        }
        return bucket;
    }
}
