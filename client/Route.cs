#if ROUTE
using Godot;
using System.Text.Json;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Unlocks;

namespace SpireObserver;

// Explicitly separate build. No calls from the passive observer package.
internal static class Route
{
    private static string Seed = "SPIREOPEN7";
    private static Action<string, object> emit = null!;
    private static Task<RunState>? start;
    private static Task? introduction;
    private static ulong after;
    private static bool running, done, entered;
    private static MapCoord? destination;
    private static EventOption? chosen;
    private static bool proceeded, confirmed, checkedDeck;
    private static CardModel? selected;
    private static CardModel[] deck = [];
    private static int slot;
    private static string folder = null!;
    private static int turn;
    private static string? pending;
    private static string token = "";

#if COMBAT
    private static CombatDriver? battle;
    private static TreasureDriver? chest;
    private static ShopDriver? shop;
    private static bool fullBattle;
    private static RewardsDriver? rewards;
    private static EventDriver? activeEvent;
    private static bool inEvent;
    private static int roomLimit, cleared;
    private static ulong changed;
#endif

    // Only one outstanding decision. Recheck both the public options and the
    // bound scene objects on every tick. Never reissue an uncertain click.
    private static int? Ask(string kind, object[] options, ulong[] nodes, object? position = null)
    {
        var identity = JsonSerializer.Serialize(new { kind, options, nodes, position });
        if (pending == null)
        {
            pending = identity;
            token = Guid.NewGuid().ToString("N");
            turn++;
            object request = position == null ? new { turn, token, kind, options }
                                              : new { turn, token, kind, options, position };
            var path = Path.Combine(folder, turn + ".offer");
            File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(request));
            File.Move(path + ".tmp", path);
            emit("offer", request);
            return null;
        }
        if (identity != pending) throw new InvalidOperationException("changed offer");
        var reply = Path.Combine(folder, turn + ".choice");
        if (!File.Exists(reply)) return null;
        using var data = JsonDocument.Parse(File.ReadAllText(reply));
        var root = data.RootElement;
        if (root.GetProperty("token").GetString() != token) throw new InvalidOperationException("stale reply");
        int index = root.GetProperty("index").GetInt32();
        if (index < 0 || index >= options.Length) throw new InvalidOperationException("invalid reply");
        pending = null;
        emit("reply", new { turn, token, index });
        return index;
    }

    private static void Upgrade(NDeckUpgradeSelectScreen screen, Player player)
    {
        if (confirmed || chosen is not { WasChosen: true }) return;
        var preview = screen.GetNode<Control>("%UpgradeSinglePreviewContainer");
        if (selected == null)
        {
            if (preview.Visible) throw new InvalidOperationException("unexpected existing selection");
            var holders = UiHelper.FindAll<NGridCardHolder>(screen)
                .Where(h => h.IsVisibleInTree() && h.CardModel != null).ToArray();
            deck = player.Deck.Cards.ToArray();
            if (holders.Length != deck.Length || deck.Any(c => c.IsUpgraded)) return;
            var slots = holders.Select(h => Array.FindIndex(deck, c => ReferenceEquals(h.CardModel, c))).ToArray();
            if (slots.Contains(-1) || slots.Distinct().Count() != deck.Length) return;
            var options = slots.Select(i => new { slot = i, card = deck[i].Id.ToString() }).ToArray();
            if (Ask("upgrade", options, holders.Select(h => h.GetInstanceId()).ToArray()) is not int index)
                return;
            slot = slots[index];
            selected = deck[slot];
            var holder = holders[Array.IndexOf(slots, slot)];
            emit("upgrade", new { accepted = chosen.TextKey, deck = deck.Select(c => c.Id.ToString()).ToArray(),
                                  options = slots, selected = slot });
            holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
        }
        else if (preview.IsVisibleInTree() && preview.GetNode<NConfirmButton>("Confirm") is { IsEnabled: true } button)
        {
            confirmed = true;
            emit("confirm", new { slot });
            button.ForceClick();
        }
    }

    public static void Initialize(Guid session, Action<string, object> write)
    {
        if (System.Environment.GetEnvironmentVariable("SPIRE_ROUTE") != session.ToString()
            || !OS.GetCmdlineArgs().Contains("--force-steam=off")
            || DisplayServer.GetName() != "headless")
            throw new InvalidOperationException("requires isolated session");
#if COMBAT
        fullBattle = System.Environment.GetEnvironmentVariable("SPIRE_BATTLE") == session.ToString();
        if (fullBattle == (System.Environment.GetEnvironmentVariable("SPIRE_FIRST_TURN") == session.ToString()))
            throw new InvalidOperationException("requires explicit combat session");
        if (System.Environment.GetEnvironmentVariable("SPIRE_ROOMS") == session.ToString())
        {
            if (!fullBattle || !int.TryParse(System.Environment.GetEnvironmentVariable("SPIRE_LIMIT"), out roomLimit)
                || roomLimit < 1 || System.Environment.GetEnvironmentVariable("SPIRE_SEED") is not string seed
                || string.IsNullOrEmpty(seed))
                throw new InvalidOperationException("invalid room request");
            Seed = seed;
            inEvent = true;
        }
#endif
        var home = System.Environment.GetEnvironmentVariable("HOME") ?? "";
        folder = Path.Combine(home, "turns");
        if (!Directory.Exists(folder) || new DirectoryInfo(home).Parent?.Name != session.ToString()
            || !OS.GetExecutablePath().StartsWith(Path.Combine(Path.GetDirectoryName(home)!, "game/"),
                                                  StringComparison.Ordinal))
            throw new InvalidOperationException("wrong client or profile");
        emit = (kind, data) => {
#if COMBAT
            changed = Time.GetTicksMsec();
#endif
            write(kind, data);
        };
    }

    private static void Entered() => entered = true;

    public static void Tick(ulong now, RunState? state)
    {
#if COMBAT
        if (roomLimit > 0 && !done)
        {
            try
            {
                if (changed > 0 && now > changed + 25000)
                    throw new TimeoutException(shop is { MapOpened: false } ? shop.WaitReason : "no confirmed progress");
                Step(now, state);
            }
            catch (Exception error)
            {
                battle?.Dispose();
                shop?.Dispose();
                activeEvent?.Dispose();
                var top = ActiveScreenContext.Instance.GetCurrentScreen();
                emit("boundary", new { screen = top?.GetType().Name, reason = error.GetType().Name, turn,
                    detail = error is NotSupportedException or TimeoutException ? error.Message : null });
                done = true;
                after = now;
            }
            return;
        }
#endif
        Step(now, state);
    }

    private static void Step(ulong now, RunState? state)
    {
        if (now < after || NGame.Instance is not { } game) return;
        if (done)
        {
            after = ulong.MaxValue;
            game.Quit();
            return;
        }
        var manager = RunManager.Instance;
        if (start == null)
        {
            if (game.MainMenu is not { } menu || !menu.IsNodeReady() || manager.IsInProgress) return;
            if (after == 0) { after = now + 1500; return; }
            var visible = ActiveScreenContext.Instance.GetCurrentScreen();
            if (visible is NEarlyAccessDisclaimer info)
            {
                introduction ??= info.CloseScreen();
                return;
            }
            if (visible != menu) return;
            introduction?.GetAwaiter().GetResult();
            SaveManager.Instance.SetFtuesEnabled(false);
            var player = Player.CreateForNewRun<Defect>(UnlockState.all, NetSingleplayerGameService.defaultNetId);
#if COMBAT
            if (roomLimit > 0) emit("rooms_start", new { seed = Seed, limit = roomLimit });
#endif
            emit("start", new { seed = Seed });
            start = game.StartNewSingleplayerRun(player, false, ActModel.GetDefaultList(),
                Array.Empty<ModifierModel>(), Seed, GameMode.Standard, false);
            return;
        }
        if (!start.IsCompleted) return;
        if (start.GetAwaiter().GetResult() != state || state == null ||
            manager.NetService is not NetSingleplayerGameService || state.Players.Count != 1 ||
            state.Players[0].NetId != manager.NetService.NetId)
            throw new InvalidOperationException("wrong run");
        if (!running)
        {
            running = true;
            emit("started", new { seed = state.Rng.StringSeed, character = state.Players[0].Character.Id.ToString(),
                ascension = state.AscensionLevel, mode = state.GameMode.ToString() });
        }
        var screen = ActiveScreenContext.Instance.GetCurrentScreen();
        if (destination is MapCoord goal)
        {
            if (!entered) return;
            manager.RoomEntered -= Entered;
            if (!goal.Equals(state.CurrentMapCoord)) throw new InvalidOperationException("destination mismatch");
#if COMBAT
            if (shop != null)
            {
                shop.RequireExit();
                shop = null;
            }
            if (chest != null)
            {
                chest.RequireExit();
                chest = null;
            }
#endif
            emit("arrived", new { row = goal.row, col = goal.col, room = state.CurrentRoom!.GetType().Name,
                visited = state.VisitedMapCoords.Count });
            destination = null;
#if COMBAT
            if (state.CurrentRoom is CombatRoom)
                battle = new CombatDriver(state, emit, Ask, fullBattle);
            else if (roomLimit > 0 && state.CurrentRoom is MerchantRoom merchant)
                shop = new ShopDriver(state, merchant, emit, Ask);
            else if (roomLimit > 0 && state.CurrentRoom is TreasureRoom)
                chest = new TreasureDriver(state, emit, Ask);
            else if (roomLimit > 0 && state.CurrentRoom is EventRoom)
                inEvent = true;
            else
                throw new NotSupportedException("unsupported room");
#else
            if (goal.row > 0) done = true;
#endif
            after = now + 1200;
            return;
        }
#if COMBAT
        if (shop != null && !shop.MapOpened)
        {
            shop.Tick(screen);
            return;
        }
        if (chest != null && !chest.MapOpened)
        {
            chest.Tick(screen);
            return;
        }
        if (battle != null)
        {
            try { if (!battle.Tick(screen)) return; }
            catch { battle.Dispose(); battle = null; throw; }
            battle.Dispose();
            battle = null;
            if (roomLimit == 0 || screen is not NRewardsScreen list)
                done = true;
            else
            {
                rewards = new RewardsDriver(list, state.Players[0], emit, Ask);
                after = now + 650;
            }
            return;
        }
        if (rewards != null)
        {
            if (!rewards.Tick(screen)) return;
            rewards = null;
            cleared++;
            after = now + 300;
            return;
        }
#endif
        if (screen is NDeckUpgradeSelectScreen upgrade)
        {
#if COMBAT
            if (roomLimit > 0)
            {
                if (activeEvent?.Pending is not { WasChosen: true } option || checkedDeck)
                    throw new NotSupportedException("unbound upgrade");
                chosen = option;
            }
#endif
            Upgrade(upgrade, state.Players[0]);
            return;
        }
        if (confirmed && !checkedDeck)
        {
            if (selected?.CurrentUpgradeLevel != 1) return;
            var cards = state.Players[0].Deck.Cards;
            if (cards.Count != deck.Length || !deck.Select((c, i) => ReferenceEquals(c, cards[i]) &&
                c.CurrentUpgradeLevel == (slot == i ? 1 : 0)).All(x => x))
                throw new InvalidOperationException("deck mismatch");
            checkedDeck = true;
            emit("upgraded", new { slot, levels = deck.Select(c => c.CurrentUpgradeLevel).ToArray() });
        }
#if COMBAT
        if (inEvent)
        {
            if (activeEvent == null)
            {
                if (screen is not NEventRoom current || !current.IsNodeReady() ||
                    !Observer.Visible(current) || current.Layout == null) return;
                activeEvent = new EventDriver(current, state.Players[0], emit, Ask);
                return;
            }
            if (activeEvent.Tick(screen))
            {
                activeEvent.Dispose();
                activeEvent = null;
                inEvent = false;
                after = now + 300;
            }
            return;
        }
#endif
        if (screen is NMapScreen map && map.IsOpen && map.IsTravelEnabled)
        {
#if COMBAT
            if (roomLimit > 0 && cleared == roomLimit)
            {
                emit("rooms_done", new { cleared });
                done = true;
                return;
            }
#endif
            var points = UiHelper.FindAll<NMapPoint>(map).Where(p => p.IsVisibleInTree() &&
                p.IsEnabled && p.State == MapPointState.Travelable).OrderBy(p => p.Point.coord.col).ToArray();
            if (points.Length == 0) return;
            object[] options = points.Select(p => new { p.Point.coord.row, p.Point.coord.col }).ToArray();
#if COMBAT
            if (roomLimit > 0)
                options = points.Select(p => new { p.Point.coord.row, p.Point.coord.col,
                    type = p.Point.PointType.ToString() }).ToArray();
#endif
            if (Ask("travel", options, points.Select(p => p.GetInstanceId()).ToArray()) is not int index)
                return;
            var point = points[index];
            destination = point.Point.coord;
            entered = false;
            manager.RoomEntered += Entered;
            emit("travel", new { options, selected = index, visited = state.VisitedMapCoords.Count });
            point.ForceClick();
            return;
        }
#if COMBAT
        if (roomLimit > 0) return;
#endif
        if (screen is not NEventRoom room || room.Layout is not NAncientEventLayout layout) return;
        var buttons = UiHelper.FindAll<NEventOptionButton>(layout).Where(b =>
            b.IsVisibleInTree() && b.IsEnabled && !b.Option.IsLocked).ToArray();
        if (chosen == null)
        {
            if (buttons.Length == 0)
            {
                var box = layout.GetNodeOrNull<NButton>("%DialogueHitbox");
                if (box is { IsEnabled: true } && box.IsVisibleInTree())
                {
                    box.ForceClick();
                    after = now + 600;
                }
                return;
            }
            var model = manager.EventSynchronizer.GetEventForPlayer(state.Players[0]);
            if (buttons.Any(b => b.Event != model || b.Option.IsProceed || b.Option.WasChosen
                || !model.CurrentOptions.Contains(b.Option))) throw new InvalidOperationException("stale option");
            var options = buttons.Select(b => b.Option.TextKey).ToArray();
            if (Ask("choose", options, buttons.Select(b => b.GetInstanceId()).ToArray()) is not int index)
                return;
            chosen = buttons[index].Option;
            emit("choose", new { options, selected = index });
            buttons[index].ForceClick();
        }
        else if (!proceeded && chosen.WasChosen && buttons.Length == 1 && buttons[0].Option.IsProceed)
        {
            proceeded = true;
            emit("proceed", new { accepted = chosen.TextKey, inventory = state.Players[0].Relics.Select(r => r.Id.ToString()).ToArray() });
            buttons[0].ForceClick();
        }
    }
}
#endif
