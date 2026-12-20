using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace DirectHost.Core.Host;

/// <summary>
/// E2-grade cross-Act B2 map-save pool for the direct host.
///
/// Exact RL5-E2 semantics (tickets.mjs parity):
/// - Act boundaries: floors 1..17 = Act 1, 18..33 = Act 2, 34+ = Act 3.
/// - General draw: fill-the-gap across acts with available saves relative to
///   target weights (greedy_cell or fixed), protected by per-act floor
///   <c>f + (1 - n*f) * p_a</c> over the <c>n</c> acts that have saves.
/// - Natural problem draw: proportional to eligible problem-save counts per act
///   with the same <c>f + (1 - n*f) * p_a</c> floor protection.
/// - Source filter: when <c>GreedySaveShare == 0</c> (or <c>GreedyProblemShare == 0</c>),
///   greedy saves are strictly excluded (never used as a fallback).
/// - Greedy workers are strictly <c>new_runs_only</c>: they never draw saves,
///   but export throttled greedy saves and per-act floor tallies.
///
/// Concurrency &amp; I/O architecture (256 workers/node):
/// - When <see cref="PoolDir"/> is set (node-local /tmp), disk files
///   <c>s_{saveId}_u{rem}.json</c> are authoritative.  Claiming a save uses
///   kernel-atomic POSIX rename (<c>u{k} -&gt; u{k-1}</c>, or claim-and-delete on
///   <c>u1</c>), enforcing exact node-wide <c>uses_per_save</c> with zero races
///   and zero resurrection.
/// - Cross-node <see cref="GreedyExportDir"/> is synced into <see cref="PoolDir"/>
///   by at most ONE worker per node per refresh window (via atomic node-local
///   sync stamp + per-save <c>.imp_{saveId}</c> dedup markers), cutting NFS
///   traffic by ~256x while keeping every worker's RAM footprint tiny.
/// </summary>
public sealed class DirectSavePool
{
    public sealed class Entry
    {
        public Entry(string json, int uses, bool problem, int act, bool fromGreedy,
            string? saveId = null, bool claimedFromDisk = false)
        {
            Json = json;
            RemainingUses = uses;
            Problem = problem;
            Act = ClampAct(act);
            FromGreedy = fromGreedy;
            SaveId = saveId ?? ComputeSaveId(json);
            ClaimedFromDisk = claimedFromDisk;
        }

        public string Json { get; }
        public int RemainingUses { get; set; }
        public bool Problem { get; }
        public int Act { get; }
        public bool FromGreedy { get; }
        public string SaveId { get; }
        internal bool ClaimedFromDisk { get; }
    }

    public readonly record struct PoolOptions(
        double Share,
        double DiedLaterWeight = 0.5,
        int UsesPerSave = 8,
        int MaxPerBucket = 16,
        string ActTarget = "greedy_cell",
        double ActFloor = 0.10,
        double GreedySaveShare = 0.25,
        double GreedyProblemShare = 0.35,
        string ProblemActMode = "natural",
        string? PoolDir = null,
        string? GreedyExportDir = null,
        int WorkerSlot = 0,
        bool IsGreedyWorker = false,
        double RefreshSeconds = 60.0,
        int ActTargetMinGames = 30);

    private readonly List<Entry>[] _controlGeneral = { new(), new(), new() };
    private readonly List<Entry>[] _controlProblem = { new(), new(), new() };
    private readonly List<Entry>[] _greedyGeneral = { new(), new(), new() };
    private readonly List<Entry>[] _greedyProblem = { new(), new(), new() };
    private readonly HashSet<string> _exhaustedIds = new(StringComparer.Ordinal);
    private readonly Queue<string> _exhaustedOrder = new();
    private const int MaxExhaustedMemory = 4096;

    private readonly object _lock = new();
    private readonly long _refreshTicks;
    private readonly long _exportThrottleTicks;

    // Live per-act covered floors (control worker fill-the-gap proxy, tickets.mjs).
    private readonly long[] _coveredFloors = new long[3];
    // Live greedy act-visit tally (maintained by greedy workers).
    private readonly long[] _localGreedyActFloors = new long[3];
    private long _localGreedyGames;
    private long _lastStatsFlushTicks;
    private long _lastRefreshTicks;
    private long _lastGreedyGeneralExportTicks;
    private long _importAttempts;
    private long _importSuccesses;
    private long _importErrors;
    private long _exportAttempts;
    private long _exportSuccesses;
    private long _exportErrors;

    public long ImportAttempts => Interlocked.Read(ref _importAttempts);
    public long ImportSuccesses => Interlocked.Read(ref _importSuccesses);
    public long ImportErrors => Interlocked.Read(ref _importErrors);
    public long ExportAttempts => Interlocked.Read(ref _exportAttempts);
    public long ExportSuccesses => Interlocked.Read(ref _exportSuccesses);
    public long ExportErrors => Interlocked.Read(ref _exportErrors);
    private long _lastGreedyProblemExportTicks;
    private double[] _targetActWeights = { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 };

    public double Share { get; }
    public double DiedLaterWeight { get; }
    public int UsesPerSave { get; }
    public int MaxPerBucket { get; }
    public string ActTarget { get; }
    public double ActFloor { get; }
    public double GreedySaveShare { get; }
    public double GreedyProblemShare { get; }
    public string ProblemActMode { get; }
    public string? PoolDir { get; }
    public string? GreedyExportDir { get; }
    public int WorkerSlot { get; }
    public bool IsGreedyWorker { get; }
    public int ActTargetMinGames { get; }
    public long LoadFailures { get; private set; }

    public int GeneralCount
    {
        get
        {
            if (PoolDir is not null)
                return CountDiskBuckets(problem: false);
            lock (_lock)
                return Total(_controlGeneral) + Total(_greedyGeneral);
        }
    }

    public int ProblemCount
    {
        get
        {
            if (PoolDir is not null)
                return CountDiskBuckets(problem: true);
            lock (_lock)
                return Total(_controlProblem) + Total(_greedyProblem);
        }
    }

    public bool HasAny => GeneralCount + ProblemCount > 0;

    public DirectSavePool(PoolOptions options)
    {
        if (!double.IsFinite(options.Share) || options.Share <= 0.0 || options.Share > 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), "share must be in (0, 1]");
        if (!double.IsFinite(options.DiedLaterWeight) || options.DiedLaterWeight < 0.0 || options.DiedLaterWeight > 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), "diedLaterWeight must be in [0, 1]");
        if (options.UsesPerSave < 1 || options.MaxPerBucket < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "usesPerSave and maxPerBucket must be >= 1");
        if (!double.IsFinite(options.ActFloor) || options.ActFloor < 0.0 || options.ActFloor > 1.0 / 3.0 + 1e-9)
            throw new ArgumentOutOfRangeException(nameof(options), "actFloor must be in [0, 1/3]");
        if (!double.IsFinite(options.GreedySaveShare) || options.GreedySaveShare < 0.0 || options.GreedySaveShare > 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), "greedySaveShare must be in [0, 1]");
        if (!double.IsFinite(options.GreedyProblemShare) || options.GreedyProblemShare < 0.0 || options.GreedyProblemShare > 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), "greedyProblemShare must be in [0, 1]");

        Share = options.Share;
        DiedLaterWeight = options.DiedLaterWeight;
        UsesPerSave = options.UsesPerSave;
        MaxPerBucket = options.MaxPerBucket;
        ActTarget = string.Equals(options.ActTarget, "fixed", StringComparison.OrdinalIgnoreCase)
            ? "fixed" : "greedy_cell";
        ActFloor = Math.Clamp(options.ActFloor, 0.0, 1.0 / 3.0);
        GreedySaveShare = options.GreedySaveShare;
        GreedyProblemShare = options.GreedyProblemShare;
        ProblemActMode = string.Equals(options.ProblemActMode, "target", StringComparison.OrdinalIgnoreCase)
            ? "target" : "natural";
        PoolDir = string.IsNullOrWhiteSpace(options.PoolDir) ? null : options.PoolDir.Trim();
        GreedyExportDir = string.IsNullOrWhiteSpace(options.GreedyExportDir) ? null : options.GreedyExportDir.Trim();
        WorkerSlot = Math.Max(0, options.WorkerSlot);
        IsGreedyWorker = options.IsGreedyWorker;
        ActTargetMinGames = Math.Max(1, options.ActTargetMinGames);
        var refreshSec = double.IsFinite(options.RefreshSeconds) && options.RefreshSeconds >= 0.0
            ? options.RefreshSeconds : 60.0;
        _refreshTicks = (long)(refreshSec * Stopwatch.Frequency);
        _exportThrottleTicks = (long)(Math.Min(refreshSec, 30.0) * Stopwatch.Frequency);
    }

    public static DirectSavePool? FromEnvironment(bool isGreedyWorker = false)
    {
        var share = ParseNumber("STS2_HEADLESS_DIRECT_SAVE_STARTS_SHARE", 0.0);
        if (share <= 0.0) return null;  // zero overhead when disabled
        var died = ParseNumber("STS2_HEADLESS_DIRECT_DIED_LATER_WEIGHT", 0.5);
        var uses = ParseInteger("STS2_HEADLESS_DIRECT_USES_PER_SAVE", 8);
        var max = ParseInteger("STS2_HEADLESS_DIRECT_SAVE_POOL_MAX", 16);
        var actTarget = Environment.GetEnvironmentVariable("STS2_HEADLESS_DIRECT_SAVE_ACT_TARGET") ?? "greedy_cell";
        var actFloor = ParseNumber("STS2_HEADLESS_DIRECT_SAVE_ACT_FLOOR", 0.10);
        var greedyShare = ParseNumber("STS2_HEADLESS_DIRECT_SAVE_GREEDY_SHARE", 0.25);
        var greedyProblemShare = ParseNumber("STS2_HEADLESS_DIRECT_SAVE_GREEDY_PROBLEM_SHARE", 0.35);
        var problemActMode = Environment.GetEnvironmentVariable("STS2_HEADLESS_DIRECT_SAVE_PROBLEM_ACT_MODE") ?? "natural";
        var poolDir = Environment.GetEnvironmentVariable("STS2_HEADLESS_DIRECT_SAVE_POOL_DIR");
        var greedyExportDir = Environment.GetEnvironmentVariable("STS2_HEADLESS_DIRECT_GREEDY_EXPORT_DIR");
        var workerSlot = ParseNonNegativeInteger("STS2_HEADLESS_DIRECT_WORKER_SLOT", 0);
        var refreshSec = ParseNumber("STS2_HEADLESS_DIRECT_SAVE_REFRESH_SECONDS", 60.0);
        var minGames = ParseInteger("STS2_HEADLESS_DIRECT_ACT_TARGET_MIN_GAMES", 30);

        if (share > 1.0 || died < 0.0 || died > 1.0 || uses < 1 || max < 1
            || actFloor < 0.0 || actFloor > 1.0 / 3.0 + 1e-9
            || greedyShare < 0.0 || greedyShare > 1.0
            || greedyProblemShare < 0.0 || greedyProblemShare > 1.0)
        {
            throw new InvalidOperationException("[direct] invalid save-start pool environment values");
        }
        return new DirectSavePool(new PoolOptions(
            Share: share,
            DiedLaterWeight: died,
            UsesPerSave: uses,
            MaxPerBucket: max,
            ActTarget: actTarget,
            ActFloor: actFloor,
            GreedySaveShare: greedyShare,
            GreedyProblemShare: greedyProblemShare,
            ProblemActMode: problemActMode,
            PoolDir: poolDir,
            GreedyExportDir: greedyExportDir,
            WorkerSlot: workerSlot,
            IsGreedyWorker: isGreedyWorker,
            RefreshSeconds: refreshSec,
            ActTargetMinGames: minGames));
    }

    public static int ClampAct(int act) => act < 1 ? 1 : (act > 3 ? 3 : act);

    /// <summary>
    /// Exact RL5-E2 act boundary (tickets.mjs <c>actOf</c>):
    /// floors 1..17 = Act 1, 18..33 = Act 2, 34+ = Act 3.
    /// </summary>
    public static int ActFromFloor(int totalFloor)
    {
        if (totalFloor <= 17) return 1;
        if (totalFloor <= 33) return 2;
        return 3;
    }

    public static string ComputeSaveId(string json)
    {
        ulong hash = 14695981039346656037UL;
        foreach (var ch in json)
        {
            hash ^= ch;
            hash *= 1099511628211UL;
        }
        return hash.ToString("x16", CultureInfo.InvariantCulture);
    }

    /// <summary>
    /// Raw greedy_cell target shares (before per-act floor).  Matches tickets.mjs:
    /// uniform [1/3, 1/3, 1/3] until <paramref name="minGames"/> completed.
    /// </summary>
    public static double[] ComputeRawActTargets(long act1Floors, long act2Floors, long act3Floors,
        long games, int minGames)
    {
        if (games < minGames)
            return new[] { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 };
        var total = (double)(act1Floors + act2Floors + act3Floors);
        if (total <= 0.0)
            return new[] { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 };
        return new[] { act1Floors / total, act2Floors / total, act3Floors / total };
    }

    /// <summary>
    /// Exact RL5-E2 <c>#pickAct</c> distribution over <paramref name="availableActs"/>
    /// (1-based subset of {1,2,3} that currently hold saves):
    /// fill-the-gap <c>below_a = max(0, target_a - covered_a/played)</c> (or target
    /// when none is below), then <c>f + (1 - n*f) * u_a / sum(u)</c>.
    /// </summary>
    public static double[] ComputeActDrawWeights(IReadOnlyList<int> availableActs,
        double[] targetWeights, long[] coveredFloors, double actFloor)
    {
        var n = availableActs.Count;
        if (n == 0) return Array.Empty<double>();
        var totalTarget = targetWeights[0] + targetWeights[1] + targetWeights[2];
        if (totalTarget <= 0.0) totalTarget = 1.0;
        var played = (double)(coveredFloors[0] + coveredFloors[1] + coveredFloors[2]);
        var target = new double[n];
        var below = new double[n];
        var anyBelow = false;
        for (var i = 0; i < n; i++)
        {
            var idx = ClampAct(availableActs[i]) - 1;
            target[i] = Math.Max(0.0, targetWeights[idx]) / totalTarget;
            var cur = played > 0.0 ? coveredFloors[idx] / played : 0.0;
            var gap = Math.Max(0.0, target[i] - cur);
            below[i] = gap;
            if (gap > 0.0) anyBelow = true;
        }
        var use = anyBelow ? below : target;
        return ApplyActFloor(use, actFloor);
    }

    /// <summary>
    /// Exact RL5-E2 <c>#pickProblemAct</c> natural distribution over
    /// <paramref name="availableActs"/>: proportional to eligible save counts
    /// per act, protected by <c>f + (1 - n*f) * p_a</c>.
    /// </summary>
    public static double[] ComputeProblemNaturalWeights(IReadOnlyList<int> availableActs,
        int[] countsByAct, double actFloor)
    {
        var n = availableActs.Count;
        if (n == 0) return Array.Empty<double>();
        var use = new double[n];
        for (var i = 0; i < n; i++)
            use[i] = Math.Max(0, countsByAct[ClampAct(availableActs[i]) - 1]);
        return ApplyActFloor(use, actFloor);
    }

    /// <summary>
    /// Exact RL5-E2 floor formula (tickets.mjs:305,320):
    /// <c>p_a -&gt; f + (1 - n*f) * p_a</c> over the <c>n</c> available acts.
    /// </summary>
    public static double[] ApplyActFloor(double[] weights, double actFloor)
    {
        var n = weights.Length;
        if (n == 0) return Array.Empty<double>();
        var floor = Math.Clamp(actFloor, 0.0, 1.0 / n);
        var sum = 0.0;
        for (var i = 0; i < n; i++) sum += Math.Max(0.0, weights[i]);
        var result = new double[n];
        if (sum <= 0.0)
        {
            if (floor <= 0.0) return result;  // all zeros
            var equal = 1.0 / n;
            for (var i = 0; i < n; i++) result[i] = equal;
            return result;
        }
        var scale = Math.Max(0.0, 1.0 - n * floor);
        for (var i = 0; i < n; i++)
            result[i] = floor + scale * (Math.Max(0.0, weights[i]) / sum);
        return result;
    }

    public double[] CurrentActWeights()
    {
        lock (_lock)
            return ApplyActFloor((double[])_targetActWeights.Clone(), ActFloor);
    }

    public double[] CurrentRawActTargets()
    {
        lock (_lock)
            return (double[])_targetActWeights.Clone();
    }

    public void RecordControlEpisode(int startFloor, int endFloor)
    {
        if (endFloor < 1 || endFloor < startFloor) return;
        var s = Math.Max(1, startFloor);
        var f1 = Math.Max(0, Math.Min(endFloor, 17) - s + 1);
        var f2Start = Math.Max(s, 18);
        var f2 = Math.Max(0, Math.Min(endFloor, 33) - f2Start + 1);
        var f3Start = Math.Max(s, 34);
        var f3 = Math.Max(0, endFloor - f3Start + 1);
        lock (_lock)
        {
            _coveredFloors[0] += f1;
            _coveredFloors[1] += f2;
            _coveredFloors[2] += f3;
        }
    }

    public void AddGeneral(string json, int act = 1, bool? fromGreedy = null)
    {
        var greedy = fromGreedy ?? IsGreedyWorker;
        var clamped = ClampAct(act);
        var saveId = ComputeSaveId(json);
        if (PoolDir is null)
        {
            lock (_lock)
            {
                if (_exhaustedIds.Contains(saveId)) return;
                var bucket = (greedy ? _greedyGeneral : _controlGeneral)[clamped - 1];
                AddToRing(bucket, new Entry(json, UsesPerSave, problem: false, clamped, greedy, saveId));
            }
        }
        else
        {
            WriteNodePoolSaveFailSoft(PoolDir, json, saveId, problem: false, clamped, greedy, UsesPerSave);
        }
        if (greedy && GreedyExportDir is not null
            && !string.Equals(GreedyExportDir, PoolDir, StringComparison.Ordinal))
        {
            MaybeExportGreedySaveFailSoft(json, saveId, problem: false, clamped);
        }
    }

    public void PromoteProblem(string json, int act = 1, bool? fromGreedy = null)
    {
        var greedy = fromGreedy ?? IsGreedyWorker;
        var clamped = ClampAct(act);
        var saveId = ComputeSaveId(json);
        if (PoolDir is null)
        {
            lock (_lock)
            {
                if (_exhaustedIds.Contains(saveId)) return;
                // Avoid double-counting the same save in both general and problem rings.
                RemoveByIdLocked((greedy ? _greedyGeneral : _controlGeneral)[clamped - 1], saveId);
                var bucket = (greedy ? _greedyProblem : _controlProblem)[clamped - 1];
                AddToRing(bucket, new Entry(json, UsesPerSave, problem: true, clamped, greedy, saveId));
            }
        }
        else
        {
            RemoveFromNodePoolFailSoft(PoolDir, saveId, problem: false, clamped, greedy);
            WriteNodePoolSaveFailSoft(PoolDir, json, saveId, problem: true, clamped, greedy, UsesPerSave);
        }
        if (greedy && GreedyExportDir is not null
            && !string.Equals(GreedyExportDir, PoolDir, StringComparison.Ordinal))
        {
            MaybeExportGreedySaveFailSoft(json, saveId, problem: true, clamped);
        }
    }

    /// <summary>
    /// Record one completed natural greedy episode's reached floor for live
    /// <c>act_target = "greedy_cell"</c> weighting (exact Act 1..17 / 18..33 / 34+ split).
    /// </summary>
    public void RecordGreedyEpisode(int totalFloor, bool forceFlush = false)
    {
        if (totalFloor < 1) return;
        var f1 = Math.Min(totalFloor, 17);
        var f2 = Math.Clamp(totalFloor - 17, 0, 16);
        var f3 = Math.Max(0, totalFloor - 33);
        bool shouldFlush;
        long s1, s2, s3, games;
        lock (_lock)
        {
            _localGreedyActFloors[0] += f1;
            _localGreedyActFloors[1] += f2;
            _localGreedyActFloors[2] += f3;
            _localGreedyGames++;
            var now = Stopwatch.GetTimestamp();
            shouldFlush = forceFlush || _lastStatsFlushTicks == 0
                || (now - _lastStatsFlushTicks) >= _refreshTicks;
            if (shouldFlush) _lastStatsFlushTicks = now;
            s1 = _localGreedyActFloors[0];
            s2 = _localGreedyActFloors[1];
            s3 = _localGreedyActFloors[2];
            games = _localGreedyGames;
        }
        if (shouldFlush && GreedyExportDir is not null)
        {
            WriteActStatsFailSoft(GreedyExportDir, WorkerSlot, s1, s2, s3, games);
        }
    }

    /// <summary>
    /// Low-frequency sync from cross-node <see cref="GreedyExportDir"/> into
    /// node-local <see cref="PoolDir"/> (or memory when PoolDir is null).
    /// When <see cref="PoolDir"/> is set, at most ONE worker per node performs
    /// the NFS scan per refresh interval using a node-local stamp file.
    /// </summary>
    public void RefreshFromShared(bool force = false)
    {
        if (GreedyExportDir is null) return;
        var now = Stopwatch.GetTimestamp();
        lock (_lock)
        {
            if (!force && _lastRefreshTicks != 0 && (now - _lastRefreshTicks) < _refreshTicks)
                return;
            _lastRefreshTicks = now;
        }
        if (PoolDir is not null)
        {
            SyncGreedyExportToNodePoolFailSoft(GreedyExportDir, PoolDir, force);
            ReadNodeActWeightsCacheFailSoft(PoolDir, GreedyExportDir, force);
        }
        else
        {
            ImportGreedyExportToMemoryFailSoft(GreedyExportDir);
            if (ActTarget == "greedy_cell")
                RefreshActWeightsDirectlyFailSoft(GreedyExportDir);
        }
    }

    public bool TryChoose(out Entry entry, Random? rng = null)
    {
        entry = null!;
        // Greedy arm is strictly new_runs_only (RL5-E2 contract).
        if (IsGreedyWorker) return false;
        rng ??= Random.Shared;
        if (rng.NextDouble() >= Share) return false;

        // Throttled cross-node greedy refresh (never force-scans NFS on empty).
        RefreshFromShared(force: false);

        if (PoolDir is not null)
            return TryChooseFromNodePool(rng, out entry);
        return TryChooseFromMemory(rng, out entry);
    }

    public void RecordLoadSuccess(Entry entry)
    {
        if (entry.ClaimedFromDisk)
        {
            // Disk rename already atomically consumed 1 use across the node.
            return;
        }
        lock (_lock)
        {
            entry.RemainingUses--;
            if (entry.RemainingUses > 0)
            {
                var ring = BucketForLocked(entry.Problem, entry.FromGreedy, entry.Act);
                ring.Insert(0, entry);
                while (ring.Count > MaxPerBucket)
                    ring.RemoveAt(ring.Count - 1);
            }
            else
            {
                MarkExhaustedLocked(entry.SaveId);
            }
        }
    }

    public void RecordLoadFailure(Entry entry, string detail)
    {
        if (entry.ClaimedFromDisk && PoolDir is not null)
        {
            // Refused load costs no use: atomically refund 1 use on disk.
            RefundNodePoolUseFailSoft(PoolDir, entry.Json, entry.SaveId,
                entry.Problem, entry.Act, entry.FromGreedy);
            lock (_lock) LoadFailures++;
        }
        else
        {
            lock (_lock)
            {
                var ring = BucketForLocked(entry.Problem, entry.FromGreedy, entry.Act);
                ring.Insert(0, entry);
                while (ring.Count > MaxPerBucket)
                    ring.RemoveAt(ring.Count - 1);
                LoadFailures++;
            }
        }
        Console.Error.WriteLine("[direct] save load failed: " + detail);
    }

    // ── Node-shared atomic disk pool (authoritative when PoolDir != null) ────

    private bool TryChooseFromNodePool(Random rng, out Entry entry)
    {
        entry = null!;
        var allowGreedyGeneral = GreedySaveShare > 0.0;
        var allowGreedyProblem = GreedyProblemShare > 0.0;
        var hasGeneral = CountDiskBuckets(problem: false, includeGreedy: allowGreedyGeneral) > 0;
        var hasProblem = CountDiskBuckets(problem: true, includeGreedy: allowGreedyProblem) > 0;
        if (!hasGeneral && !hasProblem) return false;

        var wantProblem = hasProblem && (!hasGeneral || rng.NextDouble() < DiedLaterWeight);
        if (wantProblem)
        {
            if (TryClaimDiskKind(rng, problem: true, out entry)) return true;
            if (TryClaimDiskKind(rng, problem: false, out entry)) return true;
        }
        else
        {
            if (TryClaimDiskKind(rng, problem: false, out entry)) return true;
            if (TryClaimDiskKind(rng, problem: true, out entry)) return true;
        }
        return false;
    }

    private bool TryClaimDiskKind(Random rng, bool problem, out Entry entry)
    {
        entry = null!;
        var greedyShare = problem ? GreedyProblemShare : GreedySaveShare;
        var allowGreedy = greedyShare > 0.0;
        var ctrlCounts = new int[3];
        var greedyCounts = new int[3];
        var ctrlFiles = new string[3][];
        var greedyFiles = new string[3][];
        var availActs = new List<int>(3);
        var totalByAct = new int[3];

        for (var act = 1; act <= 3; act++)
        {
            ctrlFiles[act - 1] = ListSaveFilesFailSoft(PoolDir!, problem, fromGreedy: false, act);
            ctrlCounts[act - 1] = ctrlFiles[act - 1].Length;
            if (allowGreedy)
            {
                greedyFiles[act - 1] = ListSaveFilesFailSoft(PoolDir!, problem, fromGreedy: true, act);
                greedyCounts[act - 1] = greedyFiles[act - 1].Length;
            }
            else
            {
                greedyFiles[act - 1] = Array.Empty<string>();
                greedyCounts[act - 1] = 0;
            }
            totalByAct[act - 1] = ctrlCounts[act - 1] + greedyCounts[act - 1];
            if (totalByAct[act - 1] > 0) availActs.Add(act);
        }
        if (availActs.Count == 0) return false;

        var actWeights = ComputeDrawWeightsForActs(availActs, totalByAct, problem);
        var chosenAct = DrawFromWeights(availActs, actWeights, rng);
        if (chosenAct == 0) return false;

        var preferGreedy = allowGreedy && rng.NextDouble() < greedyShare;
        // Order candidate (source, files) lists strictly respecting allowGreedy.
        if (TryClaimFromAct(chosenAct, preferGreedy, allowGreedy, ctrlFiles, greedyFiles, problem, rng, out entry))
            return true;
        foreach (var altAct in availActs)
        {
            if (altAct == chosenAct) continue;
            if (TryClaimFromAct(altAct, preferGreedy, allowGreedy, ctrlFiles, greedyFiles, problem, rng, out entry))
                return true;
        }
        return false;
    }

    private bool TryClaimFromAct(int act, bool preferGreedy, bool allowGreedy,
        string[][] ctrlFiles, string[][] greedyFiles, bool problem, Random rng, out Entry entry)
    {
        entry = null!;
        var idx = act - 1;
        if (preferGreedy && allowGreedy)
        {
            if (TryAtomicClaimOne(greedyFiles[idx], problem, fromGreedy: true, act, rng, out entry)) return true;
            if (TryAtomicClaimOne(ctrlFiles[idx], problem, fromGreedy: false, act, rng, out entry)) return true;
            return false;
        }
        if (TryAtomicClaimOne(ctrlFiles[idx], problem, fromGreedy: false, act, rng, out entry)) return true;
        if (allowGreedy && TryAtomicClaimOne(greedyFiles[idx], problem, fromGreedy: true, act, rng, out entry))
            return true;
        return false;
    }

    private static bool TryAtomicClaimOne(string[] files, bool problem, bool fromGreedy, int act,
        Random rng, out Entry entry)
    {
        entry = null!;
        if (files.Length == 0) return false;
        var start = rng.Next(files.Length);
        var attempts = Math.Min(files.Length, 4);
        for (var i = 0; i < attempts; i++)
        {
            var path = files[(start + i) % files.Length];
            var fileName = Path.GetFileName(path);
            if (!TryParseSaveFilename(fileName, out var saveId, out var remaining) || remaining < 1)
                continue;
            var dir = Path.GetDirectoryName(path)!;
            var nextRemaining = remaining - 1;
            var target = nextRemaining > 0
                ? Path.Combine(dir, $"s_{saveId}_u{nextRemaining}.json")
                : Path.Combine(dir, $".done_{saveId}_{Environment.ProcessId}_{Guid.NewGuid():N}.json");
            try
            {
                // Kernel-atomic POSIX rename: exactly one worker wins this use.
                File.Move(path, target, overwrite: false);
            }
            catch
            {
                continue;
            }
            try
            {
                var json = File.ReadAllText(target, Encoding.UTF8);
                if (nextRemaining == 0)
                {
                    try { File.Delete(target); } catch { }
                }
                if (string.IsNullOrWhiteSpace(json)) continue;
                entry = new Entry(json, nextRemaining, problem, act, fromGreedy,
                    saveId, claimedFromDisk: true);
                return true;
            }
            catch
            {
                if (nextRemaining == 0)
                {
                    try { File.Delete(target); } catch { }
                }
            }
        }
        return false;
    }

    private static bool TryParseSaveFilename(string name, out string saveId, out int remaining)
    {
        saveId = string.Empty;
        remaining = 0;
        if (!name.StartsWith("s_", StringComparison.Ordinal)
            || !name.EndsWith(".json", StringComparison.Ordinal))
            return false;
        var body = name[2..^5];
        var uIdx = body.LastIndexOf("_u", StringComparison.Ordinal);
        if (uIdx <= 0) return false;
        saveId = body[..uIdx];
        return int.TryParse(body[(uIdx + 2)..], NumberStyles.Integer,
            CultureInfo.InvariantCulture, out remaining) && remaining >= 1;
    }

    private int CountDiskBuckets(bool problem, bool includeGreedy = true)
    {
        var count = 0;
        for (var act = 1; act <= 3; act++)
        {
            count += ListSaveFilesFailSoft(PoolDir!, problem, fromGreedy: false, act).Length;
            if (includeGreedy)
                count += ListSaveFilesFailSoft(PoolDir!, problem, fromGreedy: true, act).Length;
        }
        return count;
    }

    private static string[] ListSaveFilesFailSoft(string rootDir, bool problem, bool fromGreedy, int act)
    {
        var dir = Path.Combine(rootDir, SubdirName(problem, fromGreedy, act));
        if (!Directory.Exists(dir)) return Array.Empty<string>();
        try
        {
            return Directory.GetFiles(dir, "s_*_u*.json");
        }
        catch
        {
            return Array.Empty<string>();
        }
    }

    private bool WriteNodePoolSaveFailSoft(string poolDir, string json, string saveId,
        bool problem, int act, bool fromGreedy, int uses)
    {
        try
        {
            var dir = Path.Combine(poolDir, SubdirName(problem, fromGreedy, act));
            Directory.CreateDirectory(dir);
            // Skip if this saveId already exists in this bucket.
            if (Directory.GetFiles(dir, $"s_{saveId}_u*.json").Length > 0)
                return true;
            var target = Path.Combine(dir, $"s_{saveId}_u{uses}.json");
            var temp = Path.Combine(dir, $".tmp_{Environment.ProcessId}_{Guid.NewGuid():N}.json");
            File.WriteAllText(temp, json, new UTF8Encoding(false));
            try
            {
                File.Move(temp, target, overwrite: false);
            }
            catch (IOException) when (File.Exists(target))
            {
                try { File.Delete(temp); } catch { }
                return true;
            }
            catch
            {
                try { File.Delete(temp); } catch { }
                return false;
            }
            // Enforce per-bucket cap by pruning oldest files beyond MaxPerBucket.
            var existing = Directory.GetFiles(dir, "s_*_u*.json");
            if (existing.Length > MaxPerBucket)
            {
                Array.Sort(existing, (a, b) =>
                    File.GetLastWriteTimeUtc(a).CompareTo(File.GetLastWriteTimeUtc(b)));
                var drop = existing.Length - MaxPerBucket;
                for (var i = 0; i < drop; i++)
                {
                    try { File.Delete(existing[i]); } catch { }
                }
            }
            return true;
        }
        catch
        {
            // Best-effort node-local I/O; signal failure so callers never commit a dedup marker.
            return false;
        }
    }

    private void RefundNodePoolUseFailSoft(string poolDir, string json, string saveId,
        bool problem, int act, bool fromGreedy)
    {
        try
        {
            var dir = Path.Combine(poolDir, SubdirName(problem, fromGreedy, act));
            Directory.CreateDirectory(dir);
            var existing = Directory.GetFiles(dir, $"s_{saveId}_u*.json");
            if (existing.Length > 0
                && TryParseSaveFilename(Path.GetFileName(existing[0]), out _, out var rem))
            {
                var next = Path.Combine(dir, $"s_{saveId}_u{Math.Min(UsesPerSave, rem + 1)}.json");
                if (!string.Equals(existing[0], next, StringComparison.Ordinal))
                {
                    try { File.Move(existing[0], next, overwrite: false); return; }
                    catch { }
                }
                else
                {
                    return;
                }
            }
            WriteNodePoolSaveFailSoft(poolDir, json, saveId, problem, act, fromGreedy, uses: 1);
        }
        catch { }
    }

    private static void RemoveFromNodePoolFailSoft(string poolDir, string saveId,
        bool problem, int act, bool fromGreedy)
    {
        try
        {
            var dir = Path.Combine(poolDir, SubdirName(problem, fromGreedy, act));
            if (!Directory.Exists(dir)) return;
            foreach (var file in Directory.GetFiles(dir, $"s_{saveId}_u*.json"))
            {
                try { File.Delete(file); } catch { }
            }
        }
        catch { }
    }

    // ── In-memory fallback (when PoolDir is null) ────────────────────────────

    private bool TryChooseFromMemory(Random rng, out Entry entry)
    {
        entry = null!;
        lock (_lock)
        {
            var allowGreedyGeneral = GreedySaveShare > 0.0;
            var allowGreedyProblem = GreedyProblemShare > 0.0;
            var hasGeneral = Total(_controlGeneral) + (allowGreedyGeneral ? Total(_greedyGeneral) : 0) > 0;
            var hasProblem = Total(_controlProblem) + (allowGreedyProblem ? Total(_greedyProblem) : 0) > 0;
            if (!hasGeneral && !hasProblem) return false;

            var wantProblem = hasProblem && (!hasGeneral || rng.NextDouble() < DiedLaterWeight);
            if (wantProblem)
            {
                if (TryPopMemoryKindLocked(rng, problem: true, out entry)) return true;
                if (TryPopMemoryKindLocked(rng, problem: false, out entry)) return true;
            }
            else
            {
                if (TryPopMemoryKindLocked(rng, problem: false, out entry)) return true;
                if (TryPopMemoryKindLocked(rng, problem: true, out entry)) return true;
            }
            return false;
        }
    }

    private bool TryPopMemoryKindLocked(Random rng, bool problem, out Entry entry)
    {
        entry = null!;
        var greedyShare = problem ? GreedyProblemShare : GreedySaveShare;
        var allowGreedy = greedyShare > 0.0;
        var ctrl = problem ? _controlProblem : _controlGeneral;
        var greedy = problem ? _greedyProblem : _greedyGeneral;
        var availActs = new List<int>(3);
        var totalByAct = new int[3];
        for (var act = 1; act <= 3; act++)
        {
            totalByAct[act - 1] = ctrl[act - 1].Count + (allowGreedy ? greedy[act - 1].Count : 0);
            if (totalByAct[act - 1] > 0) availActs.Add(act);
        }
        if (availActs.Count == 0) return false;

        var actWeights = ComputeDrawWeightsForActsLocked(availActs, totalByAct, problem);
        var chosenAct = DrawFromWeights(availActs, actWeights, rng);
        if (chosenAct == 0) return false;

        var preferGreedy = allowGreedy && rng.NextDouble() < greedyShare;
        var idx = chosenAct - 1;
        if (preferGreedy)
        {
            if (TryPopFromBucket(greedy[idx], out entry)) return true;
            if (TryPopFromBucket(ctrl[idx], out entry)) return true;
        }
        else
        {
            if (TryPopFromBucket(ctrl[idx], out entry)) return true;
            if (allowGreedy && TryPopFromBucket(greedy[idx], out entry)) return true;
        }
        return false;
    }

    private double[] ComputeDrawWeightsForActs(IReadOnlyList<int> availActs, int[] totalByAct, bool problem)
    {
        lock (_lock)
            return ComputeDrawWeightsForActsLocked(availActs, totalByAct, problem);
    }

    private double[] ComputeDrawWeightsForActsLocked(IReadOnlyList<int> availActs, int[] totalByAct, bool problem)
    {
        if (problem && ProblemActMode == "natural")
            return ComputeProblemNaturalWeights(availActs, totalByAct, ActFloor);
        return ComputeActDrawWeights(availActs, _targetActWeights, _coveredFloors, ActFloor);
    }

    private static int DrawFromWeights(IReadOnlyList<int> acts, double[] weights, Random rng)
    {
        var sum = 0.0;
        for (var i = 0; i < weights.Length; i++) sum += Math.Max(0.0, weights[i]);
        if (sum <= 0.0) return 0;
        var r = rng.NextDouble() * sum;
        var acc = 0.0;
        for (var i = 0; i < acts.Count; i++)
        {
            acc += Math.Max(0.0, weights[i]);
            if (r <= acc) return acts[i];
        }
        return acts[^1];
    }

    // ── Cross-node greedy export & single-worker-per-node NFS sync ──────────

    private void MaybeExportGreedySaveFailSoft(string json, string saveId, bool problem, int act)
    {
        var now = Stopwatch.GetTimestamp();
        lock (_lock)
        {
            ref var last = ref (problem ? ref _lastGreedyProblemExportTicks : ref _lastGreedyGeneralExportTicks);
            if (_exportThrottleTicks > 0 && last != 0 && (now - last) < _exportThrottleTicks)
                return;
            last = now;
        }
        Interlocked.Increment(ref _exportAttempts);
        try
        {
            var dir = Path.Combine(GreedyExportDir!, SubdirName(problem, fromGreedy: true, act));
            Directory.CreateDirectory(dir);
            var target = Path.Combine(dir, $"s_{saveId}.json");
            if (File.Exists(target))
            {
                Interlocked.Increment(ref _exportSuccesses);
                return;
            }
            var temp = Path.Combine(dir, $".tmp_{Environment.ProcessId}_{Guid.NewGuid():N}.json");
            File.WriteAllText(temp, json, new UTF8Encoding(false));
            try
            {
                File.Move(temp, target, overwrite: false);
            }
            catch
            {
                try { File.Delete(temp); } catch { }
                if (File.Exists(target))
                    Interlocked.Increment(ref _exportSuccesses);
                else
                    Interlocked.Increment(ref _exportErrors);
                return;
            }
            Interlocked.Increment(ref _exportSuccesses);
            var files = Directory.GetFiles(dir, "s_*.json");
            if (files.Length > MaxPerBucket)
            {
                Array.Sort(files, (a, b) =>
                    File.GetLastWriteTimeUtc(a).CompareTo(File.GetLastWriteTimeUtc(b)));
                var drop = files.Length - MaxPerBucket;
                for (var i = 0; i < drop; i++)
                {
                    try { File.Delete(files[i]); } catch { }
                }
            }
        }
        catch
        {
            Interlocked.Increment(ref _exportErrors);
        }
    }

    private void SyncGreedyExportToNodePoolFailSoft(string exportDir, string poolDir, bool force)
    {
        // Only ONE worker per node performs the cross-node NFS import per refresh window.
        if (!force && !TryAcquireNodeSyncLease(poolDir, ".greedy_import_stamp"))
            return;
        var markerDir = Path.Combine(poolDir, ".imported");
        try { Directory.CreateDirectory(markerDir); } catch { return; }

        foreach (var problem in new[] { false, true })
        {
            for (var act = 1; act <= 3; act++)
            {
                var srcDir = Path.Combine(exportDir, SubdirName(problem, fromGreedy: true, act));
                if (!Directory.Exists(srcDir)) continue;
                string[] files;
                try { files = Directory.GetFiles(srcDir, "s_*.json"); }
                catch { continue; }
                foreach (var file in files)
                {
                    var name = Path.GetFileName(file);
                    if (!name.StartsWith("s_", StringComparison.Ordinal) || !name.EndsWith(".json", StringComparison.Ordinal))
                        continue;
                    var saveId = name[2..^5];
                    var marker = Path.Combine(markerDir, $"{(problem ? "p" : "g")}_{act}_{saveId}");
                    if (File.Exists(marker))
                        continue;  // Already successfully imported by this node; never resurrect.

                    // Transactional import: claim temporary .importing lock, read & parse JSON,
                    // write to node pool, and ONLY on verified success commit the .imported marker.
                    var claimPath = marker + ".importing";
                    try
                    {
                        using var claim = new FileStream(claimPath, FileMode.CreateNew, FileAccess.Write, FileShare.None);
                    }
                    catch
                    {
                        try
                        {
                            if (File.Exists(claimPath)
                                && (DateTime.UtcNow - File.GetLastWriteTimeUtc(claimPath)) > TimeSpan.FromMinutes(5))
                            {
                                File.Delete(claimPath);
                            }
                        }
                        catch { }
                        continue;
                    }

                    Interlocked.Increment(ref _importAttempts);
                    var committed = false;
                    try
                    {
                        var text = File.ReadAllText(file, Encoding.UTF8);
                        if (string.IsNullOrWhiteSpace(text))
                        {
                            Interlocked.Increment(ref _importErrors);
                            continue;
                        }
                        // Reject partial/truncated NFS writes before committing into node pool.
                        using (JsonDocument.Parse(text)) { }
                        var wrote = WriteNodePoolSaveFailSoft(poolDir, text, saveId, problem, act,
                            fromGreedy: true, uses: UsesPerSave);
                        if (wrote)
                        {
                            try
                            {
                                File.Move(claimPath, marker, overwrite: false);
                                committed = true;
                                Interlocked.Increment(ref _importSuccesses);
                            }
                            catch (IOException) when (File.Exists(marker))
                            {
                                committed = true;
                                Interlocked.Increment(ref _importSuccesses);
                            }
                        }
                        else
                        {
                            Interlocked.Increment(ref _importErrors);
                        }
                    }
                    catch
                    {
                        Interlocked.Increment(ref _importErrors);
                    }
                    finally
                    {
                        if (!committed)
                        {
                            try { if (File.Exists(claimPath)) File.Delete(claimPath); } catch { }
                        }
                    }
                }
            }
        }
    }

    private void ImportGreedyExportToMemoryFailSoft(string exportDir)
    {
        foreach (var problem in new[] { false, true })
        {
            for (var act = 1; act <= 3; act++)
            {
                var srcDir = Path.Combine(exportDir, SubdirName(problem, fromGreedy: true, act));
                if (!Directory.Exists(srcDir)) continue;
                string[] files;
                try { files = Directory.GetFiles(srcDir, "s_*.json"); }
                catch { continue; }
                foreach (var file in files)
                {
                    var name = Path.GetFileName(file);
                    if (!name.StartsWith("s_", StringComparison.Ordinal) || !name.EndsWith(".json", StringComparison.Ordinal))
                        continue;
                    var saveId = name[2..^5];
                    lock (_lock)
                    {
                        if (_exhaustedIds.Contains(saveId)) continue;
                    }
                    try
                    {
                        var text = File.ReadAllText(file, Encoding.UTF8);
                        if (string.IsNullOrWhiteSpace(text)) continue;
                        lock (_lock)
                        {
                            if (_exhaustedIds.Contains(saveId)) continue;
                            var ring = BucketForLocked(problem, fromGreedy: true, act);
                            AddToRing(ring, new Entry(text, UsesPerSave, problem, act, fromGreedy: true, saveId));
                        }
                    }
                    catch { }
                }
            }
        }
    }

    private bool TryAcquireNodeSyncLease(string poolDir, string stampName)
    {
        try
        {
            Directory.CreateDirectory(poolDir);
            var stamp = Path.Combine(poolDir, stampName);
            var minInterval = TimeSpan.FromSeconds(
                Math.Max(1.0, (double)_refreshTicks / Stopwatch.Frequency));
            if (File.Exists(stamp)
                && (DateTime.UtcNow - File.GetLastWriteTimeUtc(stamp)) < minInterval)
            {
                return false;
            }
            var lockPath = stamp + ".lock";
            try
            {
                using var fs = new FileStream(lockPath, FileMode.CreateNew, FileAccess.Write, FileShare.None);
            }
            catch
            {
                // Stale lock recovery (> 2x interval).
                if (File.Exists(lockPath)
                    && (DateTime.UtcNow - File.GetLastWriteTimeUtc(lockPath)) > minInterval + minInterval)
                {
                    try { File.Delete(lockPath); } catch { }
                }
                return false;
            }
            try
            {
                WriteAtomicFileFailSoft(poolDir, stampName, DateTime.UtcNow.ToString("O"));
                return true;
            }
            finally
            {
                try { File.Delete(lockPath); } catch { }
            }
        }
        catch
        {
            return false;
        }
    }

    private void ReadNodeActWeightsCacheFailSoft(string poolDir, string exportDir, bool force)
    {
        if (ActTarget != "greedy_cell") return;
        var cachePath = Path.Combine(poolDir, "act_weights.cache");
        if (force || TryAcquireNodeSyncLease(poolDir, ".act_weights_stamp"))
        {
            var raw = AggregateActTargetsFailSoft(exportDir);
            if (raw is not null)
            {
                var json = JsonSerializer.Serialize(raw);
                WriteAtomicFileFailSoft(poolDir, "act_weights.cache", json);
                lock (_lock) _targetActWeights = raw;
                return;
            }
        }
        try
        {
            if (File.Exists(cachePath))
            {
                var parsed = JsonSerializer.Deserialize<double[]>(File.ReadAllText(cachePath, Encoding.UTF8));
                if (parsed is { Length: 3 })
                {
                    lock (_lock) _targetActWeights = parsed;
                }
            }
        }
        catch { }
    }

    private void RefreshActWeightsDirectlyFailSoft(string exportDir)
    {
        var raw = AggregateActTargetsFailSoft(exportDir);
        if (raw is not null)
        {
            lock (_lock) _targetActWeights = raw;
        }
    }

    private double[]? AggregateActTargetsFailSoft(string exportDir)
    {
        var statsDir = Path.Combine(exportDir, "act_stats");
        if (!Directory.Exists(statsDir)) return null;
        long a1 = 0, a2 = 0, a3 = 0, games = 0;
        try
        {
            foreach (var file in Directory.GetFiles(statsDir, "w_*.json"))
            {
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(file, Encoding.UTF8));
                    var root = doc.RootElement;
                    if (root.TryGetProperty("act1", out var v1)) a1 += v1.GetInt64();
                    if (root.TryGetProperty("act2", out var v2)) a2 += v2.GetInt64();
                    if (root.TryGetProperty("act3", out var v3)) a3 += v3.GetInt64();
                    if (root.TryGetProperty("games", out var vg)) games += vg.GetInt64();
                }
                catch { }
            }
        }
        catch
        {
            return null;
        }
        return ComputeRawActTargets(a1, a2, a3, games, ActTargetMinGames);
    }

    // ── Small internal helpers ───────────────────────────────────────────────

    private static bool TryPopFromBucket(List<Entry> ring, out Entry entry)
    {
        if (ring.Count == 0)
        {
            entry = null!;
            return false;
        }
        entry = ring[^1];
        ring.RemoveAt(ring.Count - 1);
        return true;
    }

    private List<Entry> BucketForLocked(bool problem, bool fromGreedy, int act)
    {
        var idx = ClampAct(act) - 1;
        if (problem) return (fromGreedy ? _greedyProblem : _controlProblem)[idx];
        return (fromGreedy ? _greedyGeneral : _controlGeneral)[idx];
    }

    private void AddToRing(List<Entry> ring, Entry entry)
    {
        foreach (var existing in ring)
        {
            if (string.Equals(existing.SaveId, entry.SaveId, StringComparison.Ordinal))
                return;
        }
        ring.Add(entry);
        while (ring.Count > MaxPerBucket)
            ring.RemoveAt(0);
    }

    private static void RemoveByIdLocked(List<Entry> ring, string saveId)
    {
        for (var i = ring.Count - 1; i >= 0; i--)
        {
            if (string.Equals(ring[i].SaveId, saveId, StringComparison.Ordinal))
                ring.RemoveAt(i);
        }
    }

    private void MarkExhaustedLocked(string saveId)
    {
        if (_exhaustedIds.Add(saveId))
        {
            _exhaustedOrder.Enqueue(saveId);
            while (_exhaustedOrder.Count > MaxExhaustedMemory)
                _exhaustedIds.Remove(_exhaustedOrder.Dequeue());
        }
    }

    private static int Total(List<Entry>[] buckets) =>
        buckets[0].Count + buckets[1].Count + buckets[2].Count;

    private static string SubdirName(bool problem, bool fromGreedy, int act)
    {
        var prefix = fromGreedy
            ? (problem ? "greedy_problem" : "greedy_general")
            : (problem ? "problem" : "general");
        return Path.Combine(prefix, $"act{ClampAct(act)}");
    }

    private static void WriteAtomicFileFailSoft(string directory, string filename, string content)
    {
        try
        {
            Directory.CreateDirectory(directory);
            var target = Path.Combine(directory, filename);
            var temp = Path.Combine(directory,
                $".tmp_{Environment.ProcessId}_{Guid.NewGuid():N}.json");
            File.WriteAllText(temp, content, new UTF8Encoding(false));
            File.Move(temp, target, overwrite: true);
        }
        catch { }
    }

    private static void WriteActStatsFailSoft(string exportDir, int workerSlot,
        long act1, long act2, long act3, long games)
    {
        var json = JsonSerializer.Serialize(new { act1, act2, act3, games });
        WriteAtomicFileFailSoft(Path.Combine(exportDir, "act_stats"),
            $"w_{workerSlot}.json", json);
    }

    private static double ParseNumber(string name, double fallback)
    {
        var text = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrWhiteSpace(text)) return fallback;
        if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture,
                out var value) || !double.IsFinite(value) || value < 0.0)
            throw new InvalidOperationException($"[direct] {name} must be a non-negative number");
        return value;
    }

    private static int ParseInteger(string name, int fallback)
    {
        var text = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrWhiteSpace(text)) return fallback;
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture,
                out var value) || value < 1)
            throw new InvalidOperationException($"[direct] {name} must be a positive integer");
        return value;
    }

    private static int ParseNonNegativeInteger(string name, int fallback)
    {
        var text = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrWhiteSpace(text)) return fallback;
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture,
                out var value) || value < 0)
            throw new InvalidOperationException($"[direct] {name} must be a non-negative integer");
        return value;
    }
}
