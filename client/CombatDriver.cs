#if COMBAT
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

// Single-player opening only. Wait for a stable play phase before each decision
// and before confirming its successor. Never consume a second reply while pending.
internal sealed class CombatDriver : IDisposable
{
    private readonly RunState run;
    private readonly CombatRoom room;
    private readonly Player player;
    private readonly Action<string, object> emit;
    private readonly Func<string, object[], ulong[], object?, int?> ask;
    private readonly bool battle;

    public CombatDriver(RunState run, Action<string, object> emit,
        Func<string, object[], ulong[], object?, int?> ask, bool battle)
    {
        this.run = run;
        this.emit = emit;
        this.ask = ask;
        this.battle = battle;
        room = (CombatRoom)run.CurrentRoom!;
        player = run.Players.Single();
        var combat = CombatManager.Instance;
        combat.CombatWon += Won;
        combat.CombatEnded += Ended;
        combat.PlayerEndedTurn += OnEnd;
        combat.History.Changed += TrackPlay;
        emit("combat_start", new { goal = battle ? "battle" : "turn", encounter = room.Encounter.Id.ToString() });
    }

    public void Dispose()
    {
        var combat = CombatManager.Instance;
        combat.CombatWon -= Won;
        combat.CombatEnded -= Ended;
        combat.PlayerEndedTurn -= OnEnd;
        combat.History.Changed -= TrackPlay;
    }
#if TRANSFER
    private bool projected;
#endif
    internal record Move(CardModel? Card, Creature? Target, object Description);
    private Move[]? offered;
    private Move? pending;
    private GameAction? action;
    private int turn = 1;
    private int finishedPlays;
    private bool matched, ended, won, over;
    private void Won(CombatRoom source) => won = source == room;
    private void Ended(CombatRoom source) => over = source == room;

    // CombatManager clears history before CombatWon. Capture each finished play as it arrives.
    private void TrackPlay()
    {
        if (pending?.Card == null ||
            CombatManager.Instance.History.Entries.LastOrDefault() is not CardPlayFinishedEntry entry)
            return;
        finishedPlays++;
        var play = entry.CardPlay;
        matched = play.Player == player && !play.IsAutoPlay &&
            ReferenceEquals(play.Card, pending.Card) && ReferenceEquals(play.Target, pending.Target);
    }

    private void RequireExecution()
    {
        if (action?.State != GameActionState.Finished || pending == null ||
            (pending.Card == null ? !ended : !matched || finishedPlays != 1))
            throw new InvalidOperationException("missing combat execution");
    }

    private bool Finish(IScreenContext? top)
    {
        if (top is not (NRewardsScreen or NGameOverScreen) ||
            top is not Godot.Control view || !Observer.Visible(view) || !view.IsNodeReady())
            return Wait("combat result screen");
        RequireExecution();
        var manager = RunManager.Instance;
        if (manager.IsAbandoned || CombatManager.Instance.IsInProgress ||
            won != room.IsPreFinished || won == player.Creature.IsDead ||
            won == manager.HasRunEnded || won != (top is NRewardsScreen))
            throw new InvalidOperationException("inconsistent combat result");
        var played = action as PlayCardAction;
        emit("battle_end", new {
            id = action!.Id, turn, instance = played?.NetCombatCard.CombatCardIndex,
            target = played?.TargetId, outcome = won ? "won" : "lost",
            screen = top.GetType().Name, hp = player.Creature.CurrentHp,
            combat_won = won, room_finished = room.IsPreFinished, run_ended = manager.HasRunEnded
        });
        return true;
    }
    private string? waiting;

    private bool Wait(string reason)
    {
        if (waiting != reason) Godot.GD.Print("SpireCombat waiting for " + reason);
        waiting = reason;
        if (offered != null) throw new InvalidOperationException("combat offer interrupted");
        return false;
    }

    private static object Position(Player player, CombatState state, Creature[] targets)
    {
        var combat = player.PlayerCombatState!;
        return new {
            round = state.RoundNumber, turn = combat.TurnNumber, energy = combat.Energy,
            hp = player.Creature.CurrentHp, block = player.Creature.Block,
            hand = combat.Hand.Cards.Select((c, slot) => new {
                slot, instance = NetCombatCard.FromModel(c).CombatCardIndex,
                card = c.Id.ToString(), level = c.CurrentUpgradeLevel, cost = c.EnergyCost.GetAmountToSpend(),
                requires_target = !c.IsValidTarget(null)
            }).ToArray(),
            enemies = state.Enemies.Select(c => new {
                target = c.CombatId, enemy = c.Monster!.Id.ToString(), hp = c.CurrentHp,
                block = c.Block, targetable = targets.Contains(c)
            }).ToArray()
        };
    }

    private Move[] Moves(Creature[] targets)
    {
        var moves = new List<Move>();
        var hand = player.PlayerCombatState!.Hand.Cards;
        for (int slot = 0; slot < hand.Count; slot++)
        {
            var card = hand[slot];
            void Add(Creature? target)
            {
                if (!card.CanPlayTargeting(target)) return;
                moves.Add(new Move(card, target, new {
                    action = "play", slot, instance = NetCombatCard.FromModel(card).CombatCardIndex,
                    card = card.Id.ToString(), level = card.CurrentUpgradeLevel,
                    cost = card.EnergyCost.GetAmountToSpend(), target = target?.CombatId,
                    enemy = target?.Monster?.Id.ToString()
                }));
            }
            if (card.IsValidTarget(null)) Add(null);
            else if (card.CanPlayTargeting(player.Creature))
                throw new NotSupportedException("ally targeting");
            else foreach (var enemy in targets) Add(enemy);
        }
        moves.Add(new Move(null, null, new { action = "end" }));
        return moves.ToArray();
    }

    public bool Tick(IScreenContext? top)
    {
        var manager = RunManager.Instance;
        var combat = CombatManager.Instance;
        var state = room.CombatState;
        var pc = player.PlayerCombatState;
        if (run.CurrentRoom != room || run.Players.Single() != player || LocalContext.NetId != player.NetId)
            throw new InvalidOperationException("combat changed");
        if (action?.Exception != null || action?.State == GameActionState.Canceled)
            throw new InvalidOperationException("combat action failed");
        if (over) return Finish(top);
        if (top is not NCombatRoom screen || screen != NCombatRoom.Instance || !screen.IsVisibleInTree())
            return Wait("active combat screen");
        if (combat.IsOverOrEnding || combat.IsPaused || combat.PlayerActionsDisabled ||
            player.Creature.CombatState != state || pc?.Phase != PlayerTurnPhase.Play ||
            !combat.IsPartOfPlayerTurn(player) || combat.IsPlayerReadyToEndTurn(player))
            return Wait("player play phase");
        if (manager.ActionQueueSynchronizer.CombatState != ActionSynchronizerCombatState.PlayPhase ||
            manager.ActionExecutor.IsRunning || !manager.ActionQueueSet.IsEmpty)
            return Wait("idle play queue");
        if (!screen.Ui.EndTurnButton.IsEnabled || screen.Ui.Hand.CurrentMode != NPlayerHand.Mode.Play ||
            screen.Ui.Hand.InCardPlay || screen.Ui.Hand.PeekButton.IsPeeking)
            return Wait("hand and end button");
        if (pc.Hand.Cards.Any(c => screen.Ui.Hand.GetCardHolder(c)?.IsVisibleInTree() != true))
            return Wait("card holders");
        waiting = null;

        // Hittable alone includes enemies which can only take area damage.
        var targets = state.HittableEnemies.Where(c => c.CombatId.HasValue &&
            screen.GetCreatureNode(c) is { IsInteractable: true } node && node.IsVisibleInTree() &&
            Hook.ShouldAllowTargeting(state, c, out _)).ToArray();
#if TRANSFER
        if (!Transfer.Ready(screen, state, !projected)) return Wait("visible enemy health and intent");
#endif
        var position = Position(player, state, targets);
        if (pending != null)
        {
            RequireExecution();
            if (pending.Card == null)
            {
                turn++;
                if (pc.TurnNumber != turn || state.RoundNumber != turn)
                    throw new InvalidOperationException("missing next player turn");
                emit("next_turn", new { id = action!.Id, position });
                if (!battle) return true;
            }
            else
            {
                if (pc.Hand.Cards.Contains(pending.Card))
                    throw new InvalidOperationException("played card still in hand");
                var played = (PlayCardAction)action!;
                emit("played", new { id = played.Id, instance = played.NetCombatCard.CombatCardIndex,
                                     target = played.TargetId, position });
            }
            pending = null;
            action = null;
        }
        if (pc.TurnNumber != turn || state.RoundNumber != turn)
            throw new InvalidOperationException("unexpected turn");

        var moves = Moves(targets);
        offered ??= moves;
        if (offered.Length != moves.Length || !offered.Select((m, i) =>
                ReferenceEquals(m.Card, moves[i].Card) && ReferenceEquals(m.Target, moves[i].Target)).All(v => v))
            throw new InvalidOperationException("combat instances changed");
        var nodes = pc.Hand.Cards.Select(c => screen.Ui.Hand.GetCardHolder(c)!.GetInstanceId())
            .Concat(targets.Select(t => screen.GetCreatureNode(t)!.GetInstanceId()))
            .Append(screen.Ui.EndTurnButton.GetInstanceId()).Append(screen.GetInstanceId()).ToArray();
#if TRANSFER
        if (!projected)
        {
            var data = System.Text.Json.JsonSerializer.SerializeToNode(position)!.AsObject();
            data["p1v3"] = Convert.ToBase64String(Transfer.Capture(run, state, screen, moves));
            position = data;
        }
#endif
        if (ask("combat", moves.Select(m => m.Description).ToArray(), nodes, position) is not int index)
            return false;
#if TRANSFER
        projected = true;
#endif
        pending = offered[index];
        offered = null;
        finishedPlays = 0;
        matched = ended = false;
        emit("submit", pending.Description);

        Submit(screen.Ui.EndTurnButton, pending);
        return false;
    }

    private void Submit(NEndTurnButton button, Move move)
    {
        var manager = RunManager.Instance;
        var cardId = move.Card == null ? null : (uint?)NetCombatCard.FromModel(move.Card).CombatCardIndex;
        var targetId = move.Target?.CombatId;
        // Capture exactly the request synchronously enqueued by the native input path.
        var queued = new List<GameAction>();
        void Track(GameAction a)
        {
            if (a is PlayCardAction or EndPlayerTurnAction) queued.Add(a);
        }
        manager.ActionQueueSet.ActionEnqueued += Track;
        try
        {
            if (move.Card == null)
            {
                button.CallReleaseLogic();
            }
            else if (!move.Card.TryManualPlay(move.Target))
                throw new InvalidOperationException("card rejected");
        }
        finally { manager.ActionQueueSet.ActionEnqueued -= Track; }
        action = queued.Single();
        if (action.OwnerId != player.NetId || action.Id == null ||
            (move.Card == null ? action is not EndPlayerTurnAction :
                action is not PlayCardAction submitted ||
                submitted.NetCombatCard.CombatCardIndex != cardId ||
                submitted.TargetId != targetId))
            throw new InvalidOperationException("combat enqueue mismatch");
        emit("queued", new { id = action.Id });
    }

    private void OnEnd(Player owner, bool canBackOut)
    {
        ended = pending is { Card: null } && owner == player && owner.PlayerCombatState?.TurnNumber == turn;
    }
}
#endif
