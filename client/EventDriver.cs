#if COMBAT
using Godot;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

// Bound to one native event model. The same loop handles the ancient and later
// event rooms. A submitted option can open a child screen before changing page.
internal sealed class EventDriver : IDisposable
{
    private readonly Player player;
    private readonly NEventRoom room;
    private readonly EventModel model;
    private readonly Action<string, object> emit;
    private readonly Func<string, object[], ulong[], object?, int?> ask;
    private RewardsDriver? rewards;
    private CardModel? selection;
    private CardModel[] deck = [];
    private int lines, selectedSlot;
    private object? previous;
    private bool changed, resolved;
    public EventOption? Pending { get; private set; }

    public EventDriver(NEventRoom room, Player player, Action<string, object> emit,
        Func<string, object[], ulong[], object?, int?> ask)
    {
        this.player = player;
        this.room = room;
        this.emit = emit;
        this.ask = ask;
        model = RunManager.Instance.EventSynchronizer.GetEventForPlayer(player);
        model.StateChanged += OnChanged;
        emit("event_start", new { id = model.Id.ToString(), ancient = model is AncientEventModel });
    }

    public void Dispose() => model.StateChanged -= OnChanged;

    // FinishAfterFault can expose a proceed button without setting a new
    // description. Do not treat that as a resolved page.
    private void OnChanged(EventModel source)
    {
        if (source == model && Pending != null && source.Description != null &&
            !ReferenceEquals(previous, source.Description)) changed = true;
    }

    public bool Tick(IScreenContext? screen)
    {
        if (NEventRoom.Instance != room || model.Owner != player ||
            RunManager.Instance.EventSynchronizer.GetEventForPlayer(player) != model)
            throw new InvalidOperationException("event changed");
        if (Pending is { IsProceed: true } leave)
        {
            if (!leave.WasChosen || !model.IsFinished ||
                screen is not NMapScreen { IsTravelEnabled: true, IsOpen: true } map ||
                !Observer.Visible(map)) return false;
            emit("event_left", new { id = model.Id.ToString(), key = leave.TextKey });
            return true;
        }
        if (Pending is { WasChosen: false }) return false;
        if (Pending != null && screen is NRewardsScreen list && rewards == null)
        {
            rewards = new RewardsDriver(list, player, emit, ask, room);
            emit("event_rewards", new { key = Pending.TextKey });
            return false;
        }
        if (rewards != null)
        {
            if (rewards.Tick(screen)) rewards = null;
            return false;
        }
        if (Pending != null && screen is NSimpleCardSelectScreen grid)
        {
            if (selection == null && Observer.Visible(grid)) ChooseGrid(grid);
            return false;
        }
        if (!ReferenceEquals(screen, room) || !Observer.Visible(room) ||
            room.Layout is not NEventLayout layout) return false;
        if (Pending != null)
        {
            if (!changed) return false;
            if (selection != null)
            {
                var cards = player.Deck.Cards;
                if (cards.Count != deck.Length + 1 || !cards.Contains(selection) ||
                    !cards.Where(c => !ReferenceEquals(c, selection)).SequenceEqual(deck))
                    throw new NotSupportedException("unverified grid delivery");
                emit("grid_added", new { after = RewardsDriver.Resources(player) });
                selection = null;
            }
            if (model is AncientEventModel && (Pending.Relic == null ||
                !player.Relics.Any(r => ReferenceEquals(r, Pending.Relic))))
                throw new NotSupportedException("unverified ancient reward");
            emit("event_resolved", new { key = Pending.TextKey, slot = selectedSlot, page = model.Description!.LocEntryKey,
                finished = model.IsFinished, after = RewardsDriver.Resources(player) });
            resolved = true;
            Pending = null;
            return false;
        }
        if (model.IsFinished && !resolved)
            throw new NotSupportedException("event already finished without confirmed choice");
        if (layout is NAncientEventLayout ancient && Dialogue(ancient)) return false;
        var buttons = layout.OptionButtons.Where(b => !b.Option.IsLocked).ToArray();
        if (buttons.Length == 0 || buttons.Any(b => !b.IsEnabled || !Observer.Visible(b))) return false;
        if (buttons.Any(b => b.Event != model || b.Option.WasChosen || b.Option.IsProceed != model.IsFinished ||
                (!b.Option.IsProceed && !model.CurrentOptions.Contains(b.Option))) ||
            buttons.Length != (model.IsFinished ? 1 : model.CurrentOptions.Count(o => !o.IsLocked)))
            throw new NotSupportedException("unmatched event buttons");
        var options = buttons.Select((b, slot) => new {
            slot, event_id = model.Id.ToString(), action = b.Option.IsProceed ? "proceed" : "choose", key = b.Option.TextKey,
            relic = b.Option.Relic?.Id.ToString(), page = model.Description!.LocEntryKey,
            text = b.GetNode<RichTextLabel>("%Text").GetParsedText()
        }).ToArray();
        if (ask("event", options, buttons.Select(b => b.GetInstanceId()).ToArray(),
                RewardsDriver.Resources(player)) is not int index) return false;
        selectedSlot = index;
        Pending = buttons[index].Option;
        previous = model.Description;
        changed = false;
        emit("event", options[index]);
        buttons[index].ForceClick();
        return false;
    }

    private bool Dialogue(NAncientEventLayout layout)
    {
        var box = layout.GetNode<NButton>("%DialogueHitbox");
        if (lines == 0 && !box.IsEnabled) return false;
        var visible = UiHelper.FindAll<NAncientDialogueLine>(layout).Where(Observer.Visible).ToArray();
        if (lines > 0)
        {
            if (visible.Length <= lines) return true;
            emit("dialogue_advanced", new { lines = visible.Length });
            lines = 0;
            return true;
        }
        if (visible.Length == 0 || !Observer.Visible(box)) return true;
        var next = new { action = "dialogue", event_id = model.Id.ToString(), lines = visible.Length };
        if (ask("event", [next], [box.GetInstanceId()], RewardsDriver.Resources(player)) != null)
        {
            lines = visible.Length;
            emit("event", next);
            box.ForceClick();
        }
        return true;
    }

    private void ChooseGrid(NSimpleCardSelectScreen screen)
    {
        var grid = screen.GetNode<NCardGrid>("%CardGrid");
        var holders = grid.CurrentlyDisplayedCardHolders.Where(Observer.Visible).ToArray();
        if (holders.Length == 0 || holders.Length != grid.SortedCards.Count) return;
        var options = holders.Select((h, slot) => new {
            slot, card = h.CardModel!.Id.ToString(), level = h.CardModel.CurrentUpgradeLevel
        }).ToArray();
        if (ask("event_grid", options, holders.Select(h => h.GetInstanceId()).ToArray(),
                RewardsDriver.Resources(player)) is not int index) return;
        var holder = holders[index];
        selection = holder.CardModel;
        deck = player.Deck.Cards.ToArray();
        emit("event_grid", options[index]);
        holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
    }
}
#endif
