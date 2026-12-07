using System.Diagnostics;

namespace DirectHost.Core.Host;

/// <summary>
/// One end-to-end direct request sample.  Segments are raw
/// <see cref="Stopwatch"/> timestamps so recording is allocation-free and does
/// not perturb the measured request.  <see cref="Rows"/> is the public encoded
/// row count used by the µs/row report (entities + actions); it is not a
/// hidden-card or draw-order count.
/// </summary>
public readonly record struct NativeSpeedSample(
    long CaptureTicks,
    long MarkovTicks,
    long EncodeTicks,
    long StepTicks,
    long WireBytes,
    long AllocatedBytes,
    int Rows,
    bool ShadowCompared,
    bool Committed,
    string Verb = "other")
{
    public static NativeSpeedSample Create(long captureTicks, long markovTicks,
        long encodeTicks, long stepTicks, long wireBytes, long allocatedBytes, int rows,
        bool shadowCompared, bool committed, string verb = "other") =>
        new(captureTicks, markovTicks, encodeTicks, stepTicks, wireBytes, allocatedBytes,
            rows, shadowCompared, committed, verb);
}

public sealed class NativeSpeedGateException : DirectHostSessionException
{
    public NativeSpeedGateException(string detail)
        : base("native_speed_gate", detail)
    {
    }
}

/// <summary>
/// Microbenchmark and live budget report for the native direct path.  The
/// segment gates are those in NativeSpeedAndMarkovSpec §6; the total gate is
/// p50 ≤ 5.0 core·ms per request.  A failed gate is reported, never converted
/// into a pass by averaging a different percentile.
/// </summary>
public sealed class NativeSpeedBudget
{
    public const double DefaultCoreMilliseconds = 5.0;
    public const double DefaultCaptureMicroseconds = 2_000;
    public const double DefaultMarkovMicroseconds = 400;
    public const double DefaultEncodeMicroseconds = 60;
    public const double DefaultStepMicroseconds = 2_600;

    private readonly List<NativeSpeedSample> _samples = new();
    private readonly double _coreMilliseconds;
    private readonly double _captureMicroseconds;
    private readonly double _markovMicroseconds;
    private readonly double _encodeMicroseconds;
    private readonly double _stepMicroseconds;

    public NativeSpeedBudget(double coreMilliseconds = DefaultCoreMilliseconds,
        double captureMicroseconds = DefaultCaptureMicroseconds,
        double markovMicroseconds = DefaultMarkovMicroseconds,
        double encodeMicroseconds = DefaultEncodeMicroseconds,
        double stepMicroseconds = DefaultStepMicroseconds)
    {
        _coreMilliseconds = Positive(coreMilliseconds, nameof(coreMilliseconds));
        _captureMicroseconds = Positive(captureMicroseconds, nameof(captureMicroseconds));
        _markovMicroseconds = Positive(markovMicroseconds, nameof(markovMicroseconds));
        _encodeMicroseconds = Positive(encodeMicroseconds, nameof(encodeMicroseconds));
        _stepMicroseconds = Positive(stepMicroseconds, nameof(stepMicroseconds));
    }

    public int Count => _samples.Count;
    public IReadOnlyList<NativeSpeedSample> Samples => _samples;

    public void Record(in NativeSpeedSample sample)
    {
        if (sample.CaptureTicks < 0 || sample.MarkovTicks < 0 || sample.EncodeTicks < 0 ||
            sample.StepTicks < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sample), "timestamps must be non-negative");
        }
        if (sample.WireBytes < 0 || sample.AllocatedBytes < 0 || sample.Rows < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sample), "counters must be non-negative");
        }
        _samples.Add(sample);
    }

    public void Clear() => _samples.Clear();

    /// <summary>
    /// Per-action-verb aggregate used by the opt-in profile.  It groups the
    /// same raw samples as <see cref="Report"/> (no percentile substitution and
    /// no dropped cold native transitions).
    /// </summary>
    public IReadOnlyList<NativeVerbSpeedReport> VerbReport()
    {
        var groups = new List<NativeVerbSpeedReport>();
        foreach (var group in _samples.GroupBy(value => value.Verb ?? "other",
                     StringComparer.Ordinal).OrderBy(group => group.Key, StringComparer.Ordinal))
        {
            var items = group.ToArray();
            groups.Add(new NativeVerbSpeedReport(
                group.Key,
                items.Length,
                items.Average(value => TicksToMicroseconds(value.CaptureTicks +
                    value.MarkovTicks + value.EncodeTicks + value.StepTicks)) / 1000.0,
                items.Sum(value => value.WireBytes),
                items.Sum(value => value.AllocatedBytes),
                items.Sum(value => (long)value.Rows),
                items.Count(value => value.Committed),
                items.Count(value => value.ShadowCompared)));
        }
        return groups;
    }

    public NativeSpeedReport Report()
    {
        if (_samples.Count == 0)
        {
            return new NativeSpeedReport(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                Array.Empty<double>(), false, "no samples");
        }
        var capture = _samples.Select(value => TicksToMicroseconds(value.CaptureTicks)).ToArray();
        var markov = _samples.Select(value => TicksToMicroseconds(value.MarkovTicks)).ToArray();
        var encode = _samples.Select(value => TicksToMicroseconds(value.EncodeTicks)).ToArray();
        var step = _samples.Select(value => TicksToMicroseconds(value.StepTicks)).ToArray();
        var total = _samples.Select(value => TicksToMicroseconds(value.CaptureTicks +
            value.MarkovTicks + value.EncodeTicks + value.StepTicks)).ToArray();
        var rows = _samples.Sum(value => (long)value.Rows);
        var bytes = _samples.Sum(value => value.WireBytes);
        var allocated = _samples.Sum(value => value.AllocatedBytes);
        var microseconds = _samples.Sum(value => TicksToMicroseconds(value.CaptureTicks +
            value.MarkovTicks + value.EncodeTicks + value.StepTicks));
        var within = P50(total) <= _coreMilliseconds * 1000
            && P50(capture) <= _captureMicroseconds
            && P50(markov) <= _markovMicroseconds
            && P50(encode) <= _encodeMicroseconds
            && P50(step) <= _stepMicroseconds;
        return new NativeSpeedReport(
            _samples.Count,
            P50(total) / 1000.0,
            P95(total) / 1000.0,
            total.Max() / 1000.0,
            P50(capture),
            P50(markov),
            P50(encode),
            P50(step),
            rows == 0 ? 0 : microseconds / rows,
            rows == 0 ? 0 : (double)bytes / rows,
            rows == 0 ? 0 : (double)allocated / rows,
            bytes,
            allocated,
            total,
            within,
            within ? "within gate" : GateFailure(total, capture, markov, encode, step));
    }

    private string GateFailure(IReadOnlyList<double> total, IReadOnlyList<double> capture,
        IReadOnlyList<double> markov, IReadOnlyList<double> encode,
        IReadOnlyList<double> step)
    {
        var failures = new List<string>();
        if (P50(total) > _coreMilliseconds * 1000)
            failures.Add($"core p50 {P50(total) / 1000.0:F3} ms > {_coreMilliseconds:F3} ms");
        if (P50(capture) > _captureMicroseconds)
            failures.Add($"capture p50 {P50(capture):F1} µs > {_captureMicroseconds:F1} µs");
        if (P50(markov) > _markovMicroseconds)
            failures.Add($"markov p50 {P50(markov):F1} µs > {_markovMicroseconds:F1} µs");
        if (P50(encode) > _encodeMicroseconds)
            failures.Add($"encode p50 {P50(encode):F1} µs > {_encodeMicroseconds:F1} µs");
        if (P50(step) > _stepMicroseconds)
            failures.Add($"step p50 {P50(step):F1} µs > {_stepMicroseconds:F1} µs");
        return string.Join("; ", failures);
    }

    /// <summary>Throw when the most recent report is outside the configured gate.</summary>
    public NativeSpeedReport RequireWithinGate()
    {
        var report = Report();
        if (!report.WithinGate)
        {
            throw new NativeSpeedGateException(report.Detail);
        }
        return report;
    }

    public static double TicksToMicroseconds(long ticks) =>
        ticks * 1_000_000.0 / Stopwatch.Frequency;

    private static double P50(IReadOnlyList<double> values) => Percentile(values, 0.50);

    private static double P95(IReadOnlyList<double> values) => Percentile(values, 0.95);

    private static double Percentile(IReadOnlyList<double> values, double percentile)
    {
        if (values.Count == 0)
        {
            return 0;
        }
        var ordered = values.OrderBy(value => value).ToArray();
        var index = (int)Math.Ceiling(percentile * ordered.Length) - 1;
        return ordered[Math.Clamp(index, 0, ordered.Length - 1)];
    }

    private static double Positive(double value, string name)
    {
        if (!double.IsFinite(value) || value <= 0)
        {
            throw new ArgumentOutOfRangeException(name, "gate must be finite and positive");
        }
        return value;
    }
}

public readonly record struct NativeVerbSpeedReport(
    string Verb,
    int Count,
    double MeanCoreMilliseconds,
    long WireBytes,
    long AllocatedBytes,
    long Rows,
    int Committed,
    int ShadowCompared);

public readonly record struct NativeSpeedReport(
    int Samples,
    double CoreMillisecondsP50,
    double CoreMillisecondsP95,
    double CoreMillisecondsMax,
    double CaptureMicrosecondsP50,
    double MarkovMicrosecondsP50,
    double EncodeMicrosecondsP50,
    double StepMicrosecondsP50,
    double MicrosecondsPerRow,
    double BytesPerRow,
    double AllocatedBytesPerRow,
    long WireBytes,
    long AllocatedBytes,
    IReadOnlyList<double> TotalMicroseconds,
    bool WithinGate,
    string Detail)
{
    public bool ZeroAllocationWire => AllocatedBytes == 0;
}
