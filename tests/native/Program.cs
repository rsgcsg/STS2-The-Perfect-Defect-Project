using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Unlocks;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Test;
using MegaCrit.Sts2.Core.TestSupport;
using Spire.Native115;
using MegaCrit.Sts2.Core.Rooms;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;

// This test observes one particular client build. Check the exact bytes we load.
const string expected = "370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d";
const string hashing = "fbe8c2fcb4adc01da5c3c8ed0d727903b8fda1e6b84da3c447c9794615f30664";
var game = args.Single();
LoadChecked(game, expected);
LoadChecked(Path.Combine(Path.GetDirectoryName(game)!, "System.IO.Hashing.dll"), hashing);
LoadChecked(Path.Combine(Path.GetDirectoryName(game)!, "SmartFormat.dll"), "6220cde1dafffde5c51a4e23db4bb16e8ec620ef52bac51c0ad5f48c4769f168");
LoadChecked(Path.Combine(Path.GetDirectoryName(game)!, "SmartFormat.ZString.dll"), "723e9ffdb9cec9565d9bbbdb27b4d19a9b0ba4ff006e1ab8b94022ae5c426450");
var cases = new[]
{
    Skip(rounds: 1, current: 0, submitted: 0),
    Skip(rounds: 2, current: 1, submitted: 1),
    Skip(rounds: 2, current: 1, submitted: 0),
    Skip(rounds: 2, current: 0, submitted: 1)
};
InitializeModels();
Console.WriteLine(JsonSerializer.Serialize(new
{
    game_sha256 = expected, hashing_sha256 = hashing, cases, treasure = Treasure(), neow = UpgradeCheck.Run()
}));
return 0;

// Keep game types out of the entry point until the verified assembly is loaded.
[MethodImpl(MethodImplOptions.NoInlining)]
static object Skip(int rounds, int current, int submitted)
{
    // Synthetic active selection. No run initialization, Godot scene or save data.
    var player = Shell<Player>();
    var state = Shell<RunState>();
    Set(state, "_players", new List<Player> { player });
    var sync = new TreasureRoomRelicSynchronizer(state, player.NetId, null!, null!, null!);
    Set(sync, "_currentRound", current);
    Set(sync, "_rounds", rounds);
    var relics = new List<RelicModel>();
    for (int i = current; i < rounds; i++)
        relics.Add(Shell<Gorget>());
    Set(sync, "_currentRelics", relics);
    int awards = 0;
    sync.RelicsAwarded += (_, _) => awards++;

    var action = new PickRelicAction(player, null, submitted) { TestSynchronizer = sync };
    int completed = 0;
    action.OnEnqueued(_ => completed++, 1);
    action.Execute().GetAwaiter().GetResult();
    if (action.Exception is not null)
        throw action.Exception;
    bool active = sync.CurrentRelics is not null;
    sync.OnRoomExited();
    bool cleared = sync.CurrentRelics is null;
    if (completed != 1 || !active || awards != 0 || cleared != (submitted == current))
        throw new InvalidOperationException($"Unexpected single-player skip {submitted} on {current}");

    return new { rounds, current, submitted, completed, awards,
                 active_before_exit = active, cleared_after_exit = cleared };
}

static T Shell<T>() => (T)RuntimeHelpers.GetUninitializedObject(typeof(T));

static void Set(object target, string name, object value) =>
    target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!
        .SetValue(target, value);

[MethodImpl(MethodImplOptions.NoInlining)]
static void InitializeModels()
{
    TestMode.IsOn = true;
    SaveManager.MockInstanceForTesting(new SaveManager(new MockGodotFileIo("user://test"), true));
    Type[] models = AbstractModelSubtypes.All.ToArray();
    // No client mod loader here. Use the built-in registry for all model enumerations.
    typeof(ModelDb).GetField("_allAbstractModelSubtypes", BindingFlags.Static | BindingFlags.NonPublic)!
        .SetValue(null, models);
    ModelDb.Init(models);
}

[MethodImpl(MethodImplOptions.NoInlining)]
static object Treasure()
{
    var (run, sync) = FirstChest();
    var stale = new ResearchTreasure(run, sync);
    run.PopCurrentRoom();
    run.PushRoom(new TreasureRoom(0));
    ExpectRejected(stale);
    if (sync.CurrentRelics?.Count != 1 || run.Players.Single().Relics.Count != 1)
        throw new InvalidOperationException("Stale choice changed the room");
    // No UI and no Obtain call. The native award alone must never imply delivery.
    var (isolated, source) = FirstChest();
    var offer = new TreasureOffer(isolated, source);
    int matched = 0;
    source.RelicsAwarded += (results, done) => {
        if (offer.MatchesAward(results, done)) matched++;
    };
    source.OnPicked(offer.Player, 0, 0);
    if (matched != 1 || source.CurrentRelics is not null || offer.Player.Relics.Count != 1 ||
        offer.WasAdded(offer.Relic.ToMutable()))
        throw new InvalidOperationException("Award and delivery were not distinguished");

    return new { take = Choose(true), skip = Choose(false), stale_room_rejected = true,
                 award_without_delivery = matched };
}

static (RunState, TreasureRoomRelicSynchronizer) FirstChest()
{
    var player = Player.CreateForNewRun<Defect>(new UnlockState([], [], 0), 1);
    var state = RunState.CreateForTest([player], [], seed: "TEST");
    state.PushRoom(new TreasureRoom(0));
    state.AppendToMapPointHistory(MapPointType.Treasure, RoomType.Treasure, null);
    var rng = new Rng(123);
    player.RelicGrabBag.Populate([ModelDb.Relic<Gorget>()], rng);
    state.SharedRelicGrabBag.Populate([ModelDb.Relic<Gorget>()], rng);
    var sync = new TreasureRoomRelicSynchronizer(state, player.NetId, null!,
        state.SharedRelicGrabBag, state.Rng.TreasureRoomRelics);
    sync.BeginRelicPicking();
    return (state, sync);
}

static object Choose(bool take)
{
    var (state, sync) = FirstChest();
    var decision = new ResearchTreasure(state, sync);
    var player = state.Players.Single();
    var before = player.Relics.Select(r => r.Id.ToString()).ToArray();
    var offered = decision.Offer.Relic;
    if (offered != ModelDb.Relic<Gorget>() || !before.SequenceEqual(["RELIC.CRACKED_CORE"]))
        throw new InvalidOperationException("Unexpected initial treasure state");

    int awards = 0;
    var received = new List<RelicModel>();
    player.RelicObtained += received.Add;
    sync.RelicsAwarded += (_, _) => awards++;
    var result = decision.Choose(take).GetAwaiter().GetResult();
    ExpectRejected(decision);
    var choices = state.CurrentMapPointHistoryEntry!.GetEntry(player.NetId).RelicChoices;
    int count = take ? 1 : 0;
    if (sync.CurrentRelics is not null || awards != count || received.Count != count ||
        choices.Count != count || player.Relics.Count != before.Length + count ||
        player.Relics.First().CanonicalInstance != ModelDb.Relic<CrackedCore>())
        throw new InvalidOperationException("Unexpected inventory or event count");
    if (take && (result is null || received.Single() != result || result.Owner != player ||
                 result != player.Relics.Last() || result.CanonicalInstance != offered ||
                 !choices.Single().wasPicked || choices.Single().choice != offered.Id))
        throw new InvalidOperationException("Obtained relic does not match the award");
    if (!take && result is not null)
        throw new InvalidOperationException($"Unexpected treasure successor, take={take}");
    return new { player = player.NetId, offered = offered.Id.ToString(), awards, before,
                 after = player.Relics.Select(r => r.Id.ToString()).ToArray(),
                 obtained = received.Count, picked_history = choices.Count, repeat_rejected = true };
}

static void ExpectRejected(ResearchTreasure decision)
{
    try { decision.Choose(true).GetAwaiter().GetResult(); }
    catch (InvalidOperationException) { return; }
    throw new InvalidOperationException("Accepted a stale or reused choice");
}

static void LoadChecked(string path, string expected)
{
    using var stream = File.OpenRead(path);
    string digest = Convert.ToHexStringLower(SHA256.HashData(stream));
    if (digest != expected)
        throw new InvalidDataException($"Expected {Path.GetFileName(path)} {expected}, got {digest}");
    stream.Position = 0;
    AssemblyLoadContext.Default.LoadFromStream(stream);
}
