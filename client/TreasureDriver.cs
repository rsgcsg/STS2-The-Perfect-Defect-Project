#if COMBAT
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.TreasureRooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

// Drive only the native controls. Observer binds the live offer, award,
// inventory and room-exit callbacks to the same single-player round.
internal sealed class TreasureDriver(RunState run, Action<string, object> emit,
    Func<string, object[], ulong[], object?, int?> ask)
{
    private NTreasureRoom? room;
    private Observer.Observation? observed;
    private PickRelicAction? pick;
    private bool opened, skipped, collected, leaving;
    public bool MapOpened { get; private set; }

    public void RequireExit()
    {
        if (!MapOpened || observed?.Outcome != (skipped ? "skipped" : "obtained"))
            throw new InvalidOperationException("unconfirmed treasure exit");
        emit("chest_exit", new { scene = observed.Scene, outcome = observed.Outcome });
    }

    public void Tick(IScreenContext? top)
    {
        var player = run.Players.Single();
        if (observed != null && observed != Observer.ActiveTreasure)
            throw new InvalidOperationException("lost treasure observation");
        if (pick != null)
        {
            if (pick.Exception != null || pick.State == GameActionState.Canceled)
                throw new InvalidOperationException("treasure vote failed");
            if (pick.State != GameActionState.Finished) return;
            if (observed!.Vote != (skipped ? "skip" : "take"))
                throw new InvalidOperationException("treasure vote mismatch");
        }
        if (leaving)
        {
            if (top is not NMapScreen { IsOpen: true, IsTravelEnabled: true } map ||
                !Observer.Visible(map)) return;
            MapOpened = true;
            emit("chest_map", new { scene = observed!.Scene, id = pick!.Id,
                after = RewardsDriver.Resources(player) });
            return;
        }
        if (top is not NTreasureRoom current || current != NRun.Instance?.TreasureRoom ||
            !current.IsNodeReady() || !Observer.Visible(current)) return;
        room ??= current;
        if (room != current) throw new InvalidOperationException("treasure room changed");
        var key = room.GetInstanceId().ToString();
        if (!opened)
        {
            var chest = room.GetNode<NTreasureButton>("%Chest");
            if (!Observer.Visible(chest) || !chest.IsEnabled) return;
            var choice = new { action = "open", room = key };
            if (ask("chest", [choice], [chest.GetInstanceId()], RewardsDriver.Resources(player)) == null)
                return;
            emit("chest", choice);
            opened = true;
            chest.ForceClick();
            return;
        }
        var proceed = room.ProceedButton;
        if (!Observer.Visible(proceed) || !proceed.IsEnabled) return;
        if (pick == null)
        {
            // Skip becomes available later than the relic. Offer both together.
            if (!proceed.IsSkip || Observer.ActiveTreasure is not { } binding) return;
            var collection = room.GetNode<NTreasureRoomRelicCollection>("%RelicCollection");
            if (!Observer.Visible(collection) || collection.HoldersInUse.Count != 1) return;
            var holder = collection.HoldersInUse[0];
            binding.Offer.RequireCurrent();
            if (!holder.IsEnabled || !Observer.Visible(holder) || holder.Index != 0 ||
                holder.Relic == null || !Observer.Visible(holder.Relic) ||
                holder.Relic.Model != binding.Offer.Relic || binding.Offer.Player != player) return;
            var relic = binding.Offer.Relic.Id.ToString();
            var scene = binding.Scene;
            if (observed == null)
            {
                observed = binding;
                emit("chest_opened", new { room = key, scene, relic, after = RewardsDriver.Resources(player) });
            }
            object[] options = [new { action = "take", scene, relic }, new { action = "skip", scene, relic }];
            if (ask("chest", options, [holder.GetInstanceId(), proceed.GetInstanceId()],
                    RewardsDriver.Resources(player)) is not int index) return;
            skipped = index == 1;
            emit("chest", options[index]);
            Submit(skipped ? proceed : holder);
            leaving = skipped;
            return;
        }
        if (proceed.IsSkip || !observed!.Added) return;
        if (!collected)
        {
            collected = true;
            emit("chest_taken", new { scene = observed.Scene, id = pick.Id,
                after = RewardsDriver.Resources(player) });
        }
        var leave = new { action = "proceed", scene = observed.Scene };
        if (ask("chest", [leave], [proceed.GetInstanceId()], RewardsDriver.Resources(player)) == null) return;
        emit("chest", leave);
        leaving = true;
        proceed.ForceClick();
    }

    private void Submit(NButton button)
    {
        var queue = RunManager.Instance.ActionQueueSet;
        var queued = new List<PickRelicAction>();
        void Track(GameAction action)
        {
            if (action is PickRelicAction vote) queued.Add(vote);
        }
        queue.ActionEnqueued += Track;
        try { button.ForceClick(); }
        finally { queue.ActionEnqueued -= Track; }
        pick = queued.Single();
        if (pick.Id == null || pick.OwnerId != observed!.Offer.Player.NetId ||
            pick.ToNetAction() is not NetPickRelicAction net ||
            net.roundIndex != 0 || net.relicIndex != (skipped ? (int?)null : 0))
            throw new InvalidOperationException("treasure queue mismatch");
        emit("queued", new { scene = observed.Scene, id = pick.Id, index = net.relicIndex, round = net.roundIndex });
    }
}
#endif
