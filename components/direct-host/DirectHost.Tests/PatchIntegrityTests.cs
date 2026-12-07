using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Xunit;

namespace DirectHost.Tests;

/// <summary>
/// Static admission checks for the real Sts2Headless stack patch.  They run
/// without the proprietary game: the base patch is the only source of truth for
/// the post-image, and every stack hunk must name context that exists there.
/// </summary>
public sealed class PatchIntegrityTests
{
    private static readonly string[] AllowedNewPaths =
    {
        "scripts/link-direct-host-core.sh",
        "src/Sts2Headless/NativeDirectCapture.cs",
        "src/Sts2Headless/NativeDirectControl.cs",
        "src/Sts2Headless/NativeDirectMemo.cs",
        "src/Sts2Headless/NativeDirectMode.cs",
        "src/Sts2Headless/NativeDirectProjection.cs",
        "src/Sts2Headless/NativeDirectTypedCapture.cs",
        "src/Sts2Headless/NativeDirectTypedProjection.cs",
        "src/Sts2Headless/Sts2NativeBridge.cs",
    };

    private static readonly string[] ForbiddenTokens =
    {
        "move_id", "shuffle_seed", "rng_state", "draw_pile_order",
        "Kusarigama", "LastingCandy", "EnqueueWithoutSynchronizing",
    };

    private static string RepoRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (Directory.Exists(Path.Combine(directory.FullName,
                    "components", "host-runtime", "experiments", "managed-exact")))
            {
                return directory.FullName;
            }
            directory = directory.Parent;
        }
        throw new InvalidOperationException("repository root not found from " +
            AppContext.BaseDirectory);
    }

    private static (string BasePath, string StackPath, JsonElement Direct) Manifest()
    {
        var root = RepoRoot();
        var directory = Path.Combine(root, "components", "host-runtime", "experiments",
            "managed-exact");
        var manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory,
            "manifest.json"))).RootElement;
        var direct = manifest.GetProperty("rl6_direct_host");
        var basePath = Path.Combine(directory, direct.GetProperty("base_source_patch").GetString()!);
        var stackPath = Path.Combine(directory, direct.GetProperty("stack_patch").GetString()!);
        return (basePath, stackPath, direct);
    }

    private static string Sha256(string path) =>
        Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

    [Fact]
    public void ManifestPinsBothPatchHashes()
    {
        var (basePath, stackPath, direct) = Manifest();
        Assert.True(File.Exists(basePath), basePath);
        Assert.True(File.Exists(stackPath), stackPath);
        Assert.Equal(direct.GetProperty("base_source_patch_sha256").GetString(),
            Sha256(basePath));
        Assert.Equal(direct.GetProperty("stack_patch_sha256").GetString(),
            Sha256(stackPath));
    }

    [Fact]
    public void StackAddsOnlyTheReviewedPaths()
    {
        var (_, stackPath, _) = Manifest();
        var patch = File.ReadAllText(stackPath);
        var added = AddedPaths(patch).OrderBy(value => value, StringComparer.Ordinal).ToArray();
        Assert.Equal(AllowedNewPaths.OrderBy(value => value, StringComparer.Ordinal), added);
        foreach (var path in added)
        {
            Assert.False(Path.IsPathRooted(path));
            Assert.DoesNotContain("..", path.Split('/'));
        }
    }

    [Fact]
    public void BaseAddedFileHunksMatchTheKnownPostImage()
    {
        var (basePath, stackPath, _) = Manifest();
        var baseText = File.ReadAllText(basePath);
        var postImages = PostImageByFile(baseText);
        var baseAdded = AddedPaths(baseText).ToHashSet(StringComparer.Ordinal);
        var checkedFiles = 0;
        foreach (var (file, hunks) in Hunks(File.ReadAllText(stackPath)))
        {
            // Existing base files have unchanged regions outside every base hunk;
            // the authoritative context check for those is the optional
            // `git apply --check` in verify-direct-host-series.mjs.  Files the
            // base patch added have a complete known post-image here.
            if (!baseAdded.Contains(file) || !postImages.TryGetValue(file, out var postImage))
            {
                continue;
            }
            checkedFiles++;
            foreach (var hunk in hunks)
            {
                if (hunk.NewFile)
                {
                    continue;
                }
                var anchors = hunk.LeadingContext
                    .Where(line => !string.IsNullOrWhiteSpace(line))
                    .Where(line => line.Trim() is not ("}" or "{" or "};" or ")" or "};"))
                    .ToArray();
                if (anchors.Length != 0)
                {
                    Assert.True(anchors.All(anchor => postImage.Contains(anchor)),
                        $"stack hunk for {file} at {hunk.Header} has a leading anchor " +
                        "absent from the base post-image");
                }
            }
        }
        Assert.True(checkedFiles >= 2,
            "at least the two base-added native source files must be context-checked");
    }

    [Fact]
    public void FairnessRedLinesArePresentAndHiddenStateIsAbsent()
    {
        var (_, stackPath, _) = Manifest();
        var patch = File.ReadAllText(stackPath);
        var additions = string.Join("\n", patch.Split('\n')
            .Where(line => line.StartsWith('+') && !line.StartsWith("+++"))
            .Select(line => line[1..]));
        foreach (var token in ForbiddenTokens)
        {
            Assert.DoesNotContain(token, additions, StringComparison.OrdinalIgnoreCase);
        }
        Assert.DoesNotContain("Thread.Sleep", additions);
        Assert.Contains("IsHealthBarVisible", additions);
        Assert.Contains("ShowsNumbers()", additions);
        Assert.Contains("fact.Amount == fact.DisplayAmount", additions);
        Assert.Contains("OfType<CardPlayStartedEntry>()", additions);
        Assert.Contains("IsPopulated", additions);
        Assert.Contains("PreviewNumbers", additions);
        Assert.Contains("ReadOnlySpan<byte> save", additions);
    }

    [Fact]
    public void StackCarriesTheRL6FinalFixSurfaces()
    {
        var (_, stackPath, _) = Manifest();
        var additions = string.Join("\n", File.ReadAllText(stackPath).Split('\n')
            .Where(line => line.StartsWith('+') && !line.StartsWith("+++"))
            .Select(line => line[1..]));
        foreach (var required in new[]
                 {
                     "total_floor", "relic_choice", "deck_upgrade_select",
                     "potion_slots_full", "AddPotionDiscardPlans",
                     "BuildRelicChoiceCatalog", "BuildDeckUpgradeCatalog",
                     "IntentHistoryTracker", "NativeDirectProjector.IntentSignature",
                     "_parity.AdvanceFrame()", "CaptureNativeCommitFacts",
                     "RecordDirectBossClear", "TerminalOutcomeClass",
                     "includeMap || !NativeDirectMode.Enabled",
                     "NativeDirectMode.SettlePause(",
                     "IsHealthBarVisible",
                 })
        {
            Assert.Contains(required, additions, StringComparison.Ordinal);
        }
        Assert.Contains("BossesCleared = _directBossClears.Count", additions);
        Assert.Contains("Floor = Short(context.GetValueOrDefault(\"total_floor\"))",
            additions);
        Assert.DoesNotContain("Thread.Sleep", additions);
    }

    [Fact]
    public void StackClosesTheDeckBundleSphereAndAbandonDecisionSurfaces()
    {
        var (_, stackPath, _) = Manifest();
        var additions = string.Join("\n", File.ReadAllText(stackPath).Split('\n')
            .Where(line => line.StartsWith('+') && !line.StartsWith("+++"))
            .Select(line => line[1..]));
        foreach (var required in new[]
                 {
                     "case \"deck_card_select\":",
                     "BuildDeckCardSelectCatalog",
                     "deck.select_card",
                     "deck.deselect_card",
                     "deck.preview",
                     "deck.confirm",
                     "case \"bundle_select\":",
                     "BuildBundleCatalog",
                     "bundle.select",
                     "bundle.preview",
                     "case \"crystal_sphere\":",
                     "BuildCrystalSphereCatalog",
                     "crystal_sphere.click",
                     "case \"abandon_confirm\":",
                     "BuildAbandonCatalog",
                     "run.abandon",
                     "confirm_upgrade_selection",
                     "upgrade.confirm",
                     "is_selectable",
                     "is_deselectable",
                 })
        {
            Assert.Contains(required, additions, StringComparison.Ordinal);
        }
        // The direct deck-card catalog must not depend on the legacy JSON
        // before/after preview payload, and the preview cache key must gate the
        // visible HP read rather than reading raw hidden target HP.
        Assert.DoesNotContain("AfterUpgrade", additions);
        Assert.Contains("visible.CurrentHp.ToString()", additions);
        Assert.DoesNotContain("target.CurrentHp.ToString()", additions);
        Assert.Contains("owner?.Relics", additions);
        Assert.Contains("owner?.PlayerCombatState?.Energy", additions);
        // The intent memo key has the same visibility gate: hidden enemy HP is
        // never read into a cache key.
        Assert.Contains("visibleHp ? (ulong)creature.CurrentHp : 0", additions);
    }

    [Fact]
    public void StackKeepsLoadSaveAtomicAndProfilesEveryVerb()
    {
        var (_, stackPath, _) = Manifest();
        var additions = string.Join("\n", File.ReadAllText(stackPath).Split('\n')
            .Where(line => line.StartsWith('+') && !line.StartsWith("+++"))
            .Select(line => line[1..]));
        foreach (var required in new[]
                 {
                     "PrepareSave(",
                     "ApplyPreparedSave",
                     "if (!PrepareSave(",
                     "native session is not quiescent",
                     "loaded save settled on an unknown decision surface",
                     "LoadSaveThroughSession",
                     "LastLoadSaveError",
                     "INativeLoadSaveDiagnostics",
                     "NativeDirectMode.ResetSettle()",
                     "LastMarkovTicks",
                     "LastPreviewTicks",
                     "LastSettleTicks",
                     "DirectProfilePhase.Capture",
                     "DirectHostProfile.VerbFor",
                     "RL6_DIRECT_PROFILE",
                     "[direct-profile]",
                 })
        {
            Assert.Contains(required, additions, StringComparison.Ordinal);
        }
        // The stack must not call the bridge save hook directly from the control
        // loop; the session owns the profile and the refusal detail.
        Assert.DoesNotContain("bridge.LoadMapSave(System.Text.Encoding.UTF8", additions);
        Assert.Contains("public string LastLoadSaveError", additions);
    }

    [Fact]
    public void SpecUsesTheCurrentCommitActionAndFrozenVocabContract()
    {
        var spec = File.ReadAllText(Path.Combine(RepoRoot(), "components", "direct-host",
            "NativeSpeedAndMarkovSpec.md"));
        Assert.DoesNotContain("ApplyAction(int)", spec);
        Assert.DoesNotContain("ApplyAction(", spec);
        Assert.Contains("CommitAction(LoweredActionBinding binding)", spec);
        Assert.Contains("VersionToken", spec);
        Assert.Contains("SnapshotId", spec);
        Assert.Contains("ControlToken", spec);
        Assert.Contains("$.status.logical_amount", spec);
        Assert.Contains("$.card.affliction_amount", spec);
        Assert.Contains("$.card.replay_count", spec);
        Assert.Contains("$.combat.cards_played_this_turn", spec);
        Assert.Contains("$.map.free_travel_is_used_up", spec);
        Assert.Contains("bosses_cleared", spec);
    }

    [Fact]
    public void ManagedExactManifestKeepsThePrimarySinglePatchLedger()
    {
        var (_, _, direct) = Manifest();
        var root = RepoRoot();
        var manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(root,
            "components", "host-runtime", "experiments", "managed-exact",
            "manifest.json"))).RootElement;
        Assert.Equal("patches/sts2-cli-d11aa88-v01110.patch",
            manifest.GetProperty("source_patch").GetString());
        Assert.Equal("67afbf315a823d9626e2eb7c271b1c9b24006a06c0bfc588921ee214739ecf02",
            manifest.GetProperty("expected_build").GetProperty("source_patch_sha256")
                .GetString());
        Assert.Equal("patches/sts2-cli-d11aa88-v01110.patch",
            direct.GetProperty("base_source_patch").GetString());
    }

    private readonly record struct Hunk(string Header, bool NewFile,
        IReadOnlyList<string> PreImage, IReadOnlyList<string> PostImage,
        IReadOnlyList<string> LeadingContext);

    private static IEnumerable<string> AddedPaths(string patch)
    {
        var lines = patch.Replace("\r\n", "\n").Split('\n');
        for (var index = 0; index + 1 < lines.Length; index++)
        {
            if (!lines[index].StartsWith("diff --git ", StringComparison.Ordinal)) continue;
            var parts = lines[index].Split(' ');
            var b = parts[^1];
            if (!b.StartsWith("b/", StringComparison.Ordinal)) continue;
            var newFile = index + 1 < lines.Length &&
                lines[index + 1].StartsWith("new file mode ", StringComparison.Ordinal);
            if (newFile) yield return b[2..];
        }
    }

    private static Dictionary<string, List<string>> PostImageByFile(string patch)
    {
        var result = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var (file, hunks) in Hunks(patch))
        {
            var lines = new List<string>();
            foreach (var hunk in hunks)
            {
                // The post-image lines are context and additions; removed lines
                // are not present after the base patch.
                lines.AddRange(hunk.PostImage);
            }
            result[file] = lines;
        }
        return result;
    }

    private static Dictionary<string, List<Hunk>> Hunks(string patch)
    {
        var result = new Dictionary<string, List<Hunk>>(StringComparer.Ordinal);
        var lines = patch.Replace("\r\n", "\n").Split('\n');
        string? file = null;
        var newFile = false;
        List<Hunk>? hunks = null;
        for (var index = 0; index < lines.Length; index++)
        {
            var line = lines[index];
            if (line.StartsWith("diff --git ", StringComparison.Ordinal))
            {
                var parts = line.Split(' ');
                file = parts[^1].StartsWith("b/", StringComparison.Ordinal)
                    ? parts[^1][2..] : null;
                newFile = index + 1 < lines.Length &&
                    lines[index + 1].StartsWith("new file mode ", StringComparison.Ordinal);
                hunks = file is null ? null : new List<Hunk>();
                if (file is not null) result[file] = hunks!;
                continue;
            }
            if (hunks is null || !line.StartsWith("@@", StringComparison.Ordinal)) continue;
            var header = line;
            var preImage = new List<string>();
            var postImage = new List<string>();
            var leading = new List<string>();
            var seenAddition = false;
            for (index++; index < lines.Length; index++)
            {
                var body = lines[index];
                if (body.StartsWith("@@", StringComparison.Ordinal) ||
                    body.StartsWith("diff --git ", StringComparison.Ordinal))
                {
                    index--;
                    break;
                }
                if (body.StartsWith('+') && !body.StartsWith("+++"))
                {
                    postImage.Add(body[1..]);
                    seenAddition = true;
                }
                else if (body.StartsWith('-') && !body.StartsWith("---"))
                {
                    preImage.Add(body[1..]);
                }
                else if (body.StartsWith(' '))
                {
                    preImage.Add(body[1..]);
                    postImage.Add(body[1..]);
                    if (!seenAddition) leading.Add(body[1..]);
                }
            }
            hunks.Add(new Hunk(header, newFile, preImage, postImage, leading));
        }
        return result;
    }

    private static bool ContainsSequence(IReadOnlyList<string> haystack,
        IReadOnlyList<string> needle)
    {
        if (needle.Count == 0) return true;
        for (var start = 0; start + needle.Count <= haystack.Count; start++)
        {
            var match = true;
            for (var offset = 0; offset < needle.Count; offset++)
            {
                if (!string.Equals(haystack[start + offset], needle[offset],
                        StringComparison.Ordinal))
                {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    }
}
