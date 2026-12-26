using Godot;
using MegaCrit.Sts2.Core.Entities.TreasureRelicPicking;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using Spire.Native115;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Runs;
using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text.Json;

namespace SpireObserver;

[ModInitializer(nameof(Initialize))]
public static class Observer
{
    private static Observation? active;
    internal static Observation? ActiveTreasure => active;
    private static Guid session;
    private static int sequence;
    private static int run;
    private static RunState? state;
    private static string? previous;
    private static bool ready;
    private static ulong nextSample;
    private static SceneTree? tree;

    public static void Initialize()
    {
        if (!Guid.TryParseExact(System.Environment.GetEnvironmentVariable("SPIRE_OBSERVER_SESSION"),
                                "D", out session) || session == Guid.Empty)
        {
            GD.PrintErr("SpireObserver inactive: no session UUID");
            return;
        }
        tree = (SceneTree)Engine.GetMainLoop();
        tree.ProcessFrame += Observe;
    }

    // Compare loaded module IDs with those from the same files we hash.
    private static string Sha(Stream stream) => Convert.ToHexStringLower(SHA256.HashData(stream));

    private static object Module(Assembly assembly, string? expected = null)
    {
        using var file = File.OpenRead(assembly.Location);
        var sha256 = Sha(file);
        if (expected != null && sha256 != expected)
            throw new InvalidDataException(assembly.GetName().Name);
        file.Position = 0;
        using var pe = new PEReader(file);
        var reader = pe.GetMetadataReader();
        Guid mvid = reader.GetGuid(reader.GetModuleDefinition().Mvid);
        if (mvid != assembly.ManifestModule.ModuleVersionId)
            throw new InvalidDataException("loaded module changed");
        return new { sha256, mvid };
    }

    private static void Loaded()
    {
        var assembly = typeof(Observer).Assembly;
        var mod = ModManager.Mods.Single(m => m.state == ModLoadState.Loaded);
        if (!mod.assemblies.Contains(assembly) || mod.manifest?.id != "SpireObserver"
            || mod.manifest.version != assembly.GetName().Version?.ToString(3)
            || mod.errors is { Count: > 0 } || !ModManager.PlayerAgreedToModLoading)
            throw new InvalidDataException("unexpected mod status");
        using var manifest = File.OpenRead(Path.Combine(mod.path, "SpireObserver.json"));
        using var executable = File.OpenRead(OS.GetExecutablePath());
        var identity = new
        {
            game = Module(typeof(NRun).Assembly, "370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d"),
            godot = Module(typeof(SceneTree).Assembly),
            observer = Module(assembly),
            version = mod.manifest.version,
            manifest_sha256 = Sha(manifest),
            executable_sha256 = Sha(executable),
            copied_saves = ModManager.UnmoddedSavesWereCopied,
#if ROUTE
            control = true,
#else
            control = false,
#endif
            input_capture = false
        };
        RunManager.Instance.RunStarted += Started;
        Emit("loaded", identity);
        ready = true;
#if ROUTE
        Route.Initialize(session, Emit);
#endif
    }

    private static void Emit(string kind, object data) =>
        GD.Print("SpireObserver " + JsonSerializer.Serialize(new {
            session, pid = System.Environment.ProcessId, sequence = ++sequence, kind, data
        }));

    private static void Started(RunState next)
    {
        Detach();
        state = next;
        run++;
        previous = null;
    }

    private static void Observe() => Guard(Sample);

    private static void Guard(Action observe)
    {
        try { observe(); }
        catch (Exception error)
        {
            Detach();
            tree!.ProcessFrame -= Observe;
            RunManager.Instance.RunStarted -= Started;
            state = null;
#if TRANSFER
            Emit("stopped", new { reason = error.GetType().Name,
                detail = error is NotSupportedException ? error.Message : null });
#else
            Emit("stopped", new { reason = error.GetType().Name });
#endif
        }
    }

    private static void Sample()
    {
        if (!ready)
        {
            if (ModManager.State == ModManagerState.Initialized)
                Loaded();
            return;
        }
        // Bound per-frame allocations. Brief states may be missed.
        ulong now = Time.GetTicksMsec();
        if (now < nextSample)
            return;
        nextSample = now + 100;
        active?.CheckDelivery();
#if ROUTE
        Route.Tick(now, state);
#endif
        var manager = RunManager.Instance;
        if (!manager.IsInProgress)
        {
            Detach();
            state = null;
            return;
        }
        if (state == null || manager.NetService is not NetSingleplayerGameService ||
            state.Players.Count != 1 || LocalContext.NetId != state.Players[0].NetId ||
            manager.NetService.NetId != state.Players[0].NetId || NRun.Instance is not { } node
            || !node.IsNodeReady())
            return;

        var screen = ActiveScreenContext.Instance.GetCurrentScreen();
        string? visible = screen is CanvasItem item && Visible(item) ? item.GetType().Name : null;
        object? treasure = visible != null && screen is NTreasureRoom room
            && room == node.TreasureRoom && room.IsNodeReady() ? Treasure(room) : null;
        var sample = new { run, local_single_player = true, controller = "unknown", visible, treasure };
        string key = JsonSerializer.Serialize(sample);
        if (key != previous)
        {
            Emit("scene", sample);
            previous = key;
        }
    }

    private static void Detach()
    {
        active?.Dispose();
        active = null;
    }

    internal static bool Visible(CanvasItem item) =>
        GodotObject.IsInstanceValid(item) && item.IsVisibleInTree() &&
        item.Modulate.A > 0 && item.SelfModulate.A > 0;

    private static object Treasure(NTreasureRoom room)
    {
        var collection = room.GetNodeOrNull<NTreasureRoomRelicCollection>("%RelicCollection");
        var button = room.ProceedButton;
        var holders = new List<object>();
        if (collection != null && Visible(collection))
        {
            foreach (var holder in collection.HoldersInUse)
                if (Visible(holder) && holder.Relic != null && Visible(holder.Relic))
                    holders.Add(new { index = holder.Index, relic = holder.Relic.Model.Id.ToString(),
                                      enabled = holder.IsEnabled });
        }
        var id = room.GetInstanceId().ToString();
        var sync = RunManager.Instance.TreasureRoomRelicSynchronizer;
        bool matched = false;
        if (active == null && holders.Count == 1 && collection?.HoldersInUse.Count == 1 &&
            collection.HoldersInUse[0] is { Index: 0, IsEnabled: true } only &&
            sync.CurrentRelics is { Count: 1 } relics && only.Relic!.Model == relics[0])
        {
            TreasureOffer offer;
            try { offer = new TreasureOffer(state!, sync); }
            catch (InvalidOperationException) { return Snapshot(); } // unsupported or already voted
            active = new Observation(offer, sync, sequence + 1);
            previous = null;
            matched = true;
        }
        return Snapshot();

        object Snapshot() => new { room = id, holders, matched,
                     button = button != null && Visible(button) && button.IsEnabled
                         ? (button.IsSkip ? "skip" : "proceed") : null };
    }

    // All callbacks run on the game thread. Link to the scene that bound the offer,
    // even while an overlay or map hides the room.
    internal sealed class Observation : IDisposable
    {
        private readonly TreasureOffer offer;
        private readonly TreasureRoomRelicSynchronizer sync;
        private readonly int scene;
        private readonly IReadOnlyList<RelicModel> round;
        private readonly RelicModel[] before;
        private string? vote;
        private bool awarded;
        private RelicModel? obtained;
        public int Scene => scene;
        public TreasureOffer Offer => offer;
        public string? Vote => vote;
        public bool Added { get; private set; }
        public string? Outcome { get; private set; }

        public Observation(TreasureOffer offer, TreasureRoomRelicSynchronizer sync, int scene)
        {
            this.offer = offer;
            this.sync = sync;
            this.scene = scene;
            round = sync.CurrentRelics!;
            before = offer.Player.Relics.ToArray();
            sync.VotesChanged += Voted;
            sync.RelicsAwarded += Awarded;
            offer.Player.RelicObtained += Obtained;
            RunManager.Instance.RoomExited += Exited;
        }

        public void Dispose()
        {
            sync.VotesChanged -= Voted;
            sync.RelicsAwarded -= Awarded;
            offer.Player.RelicObtained -= Obtained;
            RunManager.Instance.RoomExited -= Exited;
        }

        private void Record(string phase) => Emit("treasure", new { scene, phase });

        private void Lost()
        {
            Record("lost");
            Detach();
        }

        private void Voted() => Guard(() =>
        {
            // A synchronous execution may finish before the local prediction callback.
            if (awarded && vote == "take" && sync.CurrentRelics == null) return;
            if (sync.CurrentRelics != round || round.Count != 1 || round[0] != offer.Relic)
            {
                Lost();
                return;
            }
            var current = sync.GetPlayerVote(offer.Player);
            if (!current.voteReceived) return;
            string choice = current.index switch { 0 => "take", null => "skip", _ => "lost" };
            if (vote == choice) return;
            if (vote != null || choice == "lost")
            {
                Lost();
                return;
            }
            Record(choice);
            vote = choice;
        });

        private void Awarded(List<RelicPickingResult> results, bool finished) => Guard(() =>
        {
            awarded = vote != "skip" && offer.MatchesAward(results, finished);
            Record(awarded ? "award" : "lost");
            if (!awarded) Detach();
        });

        private void Obtained(RelicModel relic) => Guard(() =>
        {
            // Later effects can add other relics. This is a single-offer check.
            offer.Player.RelicObtained -= Obtained;
            obtained = relic;
            CheckDelivery();
        });

        // The collection can receive the native award first and call Obtain
        // synchronously. Wait for both callbacks and the end of voting.
        public void CheckDelivery()
        {
            if (!Added && awarded && obtained != null && offer.WasAdded(obtained))
            {
                Added = true;
                Record("added");
            }
        }

        private void Exited() => Guard(() =>
        {
            // Single-player skips produce no award. Only OnRoomExited clears them.
            bool skipped = vote == "skip" && !awarded && sync.CurrentRelics == null &&
                round.Count == 1 && round[0] == offer.Relic && before.SequenceEqual(offer.Player.Relics);
            if (skipped) Outcome = "skipped";
            else if (vote == "take" && Added) Outcome = "obtained";
            Record(skipped ? "skip_exit" : "exit");
            Detach();
        });
    }
}
