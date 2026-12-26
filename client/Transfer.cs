#if TRANSFER
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;

namespace SpireObserver;

// Only the first stable decision of the fixed solo opening. The retained
// writer consumes facts. It never sees a live node, card or action handle.
internal static class Transfer
{
    private static string Known(string ns, string id) => DefVocab.Frozen().Id(ns, id) > 0
        ? id : throw new NotSupportedException($"unknown transfer definition: {ns}/{id}");

    internal static bool Ready(NCombatRoom screen, CombatState state, bool first)
    {
        foreach (var enemy in state.Enemies)
        {
            if (!enemy.HpDisplay.ShowsNumbers()) throw new NotSupportedException("enemy health hidden");
            var node = screen.GetCreatureNode(enemy);
            if (node == null || !Observer.Visible(node)) return false;
            var display = node.GetNode<NCreatureStateDisplay>("%HealthBar");
            var bar = display.GetNode<NHealthBar>("%HealthBar");
            var hp = bar.GetNode<Label>("%HpLabel");
            if (!Observer.Visible(display) || !Observer.Visible(bar) || !Observer.Visible(hp) ||
                hp.Text != $"{enemy.CurrentHp}/{enemy.MaxHp}") return false;
            if (!first) continue;
            var container = node.IntentContainer;
            if (container == null || !Observer.Visible(container) || container.GetChildCount() == 0)
                return false;
            foreach (var icon in container.GetChildren())
                if (icon is not NIntent visible || !Observer.Visible(visible) ||
                    !Observer.Visible(visible.GetNode<Control>("%IntentHolder"))) return false;
        }
        return true;
    }

    private static NativeTypedCard Face(CardModel card, string reference, bool deck)
    {
        if (card is not (StrikeDefect or DefendDefect or Dualcast or Zap) ||
            card.Enchantment != null || card.Affliction != null || card.EnergyCost.CostsX)
            throw new NotSupportedException("unsupported starting card");
        var id = Known("card", card.Id.Entry);
        var face = new NativeTypedCard {
            Ref = reference, Id = id, Name = id, IsUpgraded = card.IsUpgraded,
            HasCost = true, Cost = checked((short)card.EnergyCost.GetWithModifiers(CostModifiers.All)),
            ReplayCount = card.BaseReplayCount
        };
        // Match the typed writer's master-deck base values. Non-hand piles
        // have a static face, with no actionable damage/block preview.
        if (deck)
            foreach (var variable in card.DynamicVars.Values)
            {
                if (variable is DamageVar) face = face with { DamageKnown = true, Damage = (float)variable.BaseValue };
                if (variable is BlockVar) face = face with { BlockKnown = true, Block = (float)variable.BaseValue };
                if (variable.Name is "Hits" or "Repeat")
                    face = face with { HitsKnown = true, Hits = checked((short)variable.BaseValue) };
            }
        return face;
    }

    private static NativeTargetPreview Preview(CardModel card, Creature? target, string reference)
    {
        float? damage = null, block = null;
        foreach (var variable in card.DynamicVars.Values)
        {
            if (variable is not (DamageVar or BlockVar)) continue;
            // As in 0.115 UpdateDynamicVarPreview for a hand card. The game
            // evaluates the real owner and target, writing only to our clone.
            var copy = variable.Clone();
            copy.UpdateCardPreview(card, CardPreviewMode.Normal, target, true);
            if (copy is DamageVar) damage = (float)copy.PreviewValue;
            else block = (float)copy.PreviewValue;
        }
        return new(reference, damage.HasValue, damage.GetValueOrDefault(), block.HasValue, block.GetValueOrDefault());
    }

    private static NativeTypedPile Pile(string name, NativeTypedPileRole role, IEnumerable<CardModel> source)
    {
        // Assign aliases only AFTER canonicalizing every public face.
        // Ties have identical encoded fields. No draw indices or native IDs.
        var faces = source.Select(c => Face(c, "", false));
        if (role == NativeTypedPileRole.Draw)
            faces = faces.OrderBy(c => c.Id, StringComparer.Ordinal).ThenBy(c => c.IsUpgraded)
                .ThenBy(c => c.Cost).ThenBy(c => c.ReplayCount);
        return new() { Name = name, Role = role,
            Cards = faces.Select((c, i) => c with { Ref = name + i }).ToArray() };
    }

    private static NativeTypedStatus[] Statuses(Creature c) =>
        c.Powers.Where(p => p.IsVisible).Select(p => new NativeTypedStatus {
            Id = Known("status", p.Id.Entry), Amount = checked((short)p.DisplayAmount),
            LogicalAmountKnown = p.Amount == p.DisplayAmount, LogicalAmount = p.DisplayAmount
        }).ToArray();

    internal static byte[] Capture(RunState run, CombatState state, NCombatRoom screen, CombatDriver.Move[] moves)
    {
        var player = run.Players.Single();
        var pc = player.PlayerCombatState!;
        if (run.CurrentActIndex != 0 || state.RoundNumber != 1 || pc.TurnNumber != 1 ||
            player.PotionSlots.Any(p => p != null) || pc.Pets.Count != 0)
            throw new NotSupportedException("unsupported transfer opening");

        var intents = new List<NativeCapturedIntent>();
        var targets = new Dictionary<Creature, string>(ReferenceEqualityComparer.Instance);
        var enemies = state.Enemies.Select((enemy, i) => {
            string key = "enemy" + i;
            targets.Add(enemy, key);
            var monster = enemy.Monster!;
            var icons = screen.GetCreatureNode(enemy)!.IntentContainer.GetChildren();
            var displayed = monster.NextMove.Intents;
            if (displayed.Count != icons.Count || displayed.Count != 1 || displayed[0] is not AttackIntent attack)
                throw new NotSupportedException("unsupported visible intent");
            var label = attack.GetIntentLabel(state.PlayerCreatures, enemy).GetFormattedText();
            if (string.IsNullOrEmpty(label) || label != icons[0].GetNode<RichTextLabel>("%Value").Text)
                throw new NotSupportedException("intent label mismatch");
            var tip = attack.GetHoverTip(state.PlayerCreatures, enemy);
            var incoming = attack.Repeats > 1 ? attack.GetSingleDamage(state.PlayerCreatures, enemy)
                : attack.GetTotalDamage(state.PlayerCreatures, enemy);
            var intent = new NativeCapturedIntent(key, attack.IntentType.ToString(), label,
                (float)incoming, checked((short)attack.Repeats), checked((short)pc.TurnNumber), true, tip.Title, tip.Description);
            intents.Add(intent);
            var id = Known("enemy", monster.Id.Entry);
            return new NativeTypedEnemy { Ref = key, Id = id, Name = id, Intent = intent,
                Hp = checked((short)enemy.CurrentHp), MaxHp = checked((short)enemy.MaxHp),
                Block = checked((short)enemy.Block), HealthVisible = true, NumbersVisible = true,
                Statuses = Statuses(enemy) };
        }).ToArray();

        var cards = new Dictionary<CardModel, string>(ReferenceEqualityComparer.Instance);
        var hand = pc.Hand.Cards.Select((card, i) => {
            string key = "hand" + i;
            cards.Add(card, key);
            var face = Face(card, key, false);
            var choices = moves.Where(move => ReferenceEquals(move.Card, card)).ToArray();
            var targeted = !card.IsValidTarget(null);
            var previews = choices.Select(m => Preview(card, m.Target,
                m.Target == null ? "" : targets[m.Target])).ToArray();
            var first = previews.FirstOrDefault();
            return face with {
                CanPlay = choices.Length != 0,
                ValidTargets = targeted ? choices.Select(m => targets[m.Target!]).ToArray() : null,
                Previews = previews, DamageKnown = first?.DamageKnown == true, Damage = first?.Damage ?? default,
                BlockKnown = first?.BlockKnown == true, Block = first?.Block ?? default
            };
        }).ToArray();
        var plays = CombatManager.Instance.History.Entries.OfType<CardPlayStartedEntry>()
            .Where(e => e.CardPlay.Player == player).ToArray();
        var markov = new NativeMarkovFacts { TurnNumber = pc.TurnNumber,
            CardsPlayedThisTurn = plays.Length,
            AttacksPlayedThisTurn = plays.Count(e => e.CardPlay.Card.Type == CardType.Attack),
            SkillsPlayedThisTurn = plays.Count(e => e.CardPlay.Card.Type == CardType.Skill),
            PowersPlayedThisTurn = plays.Count(e => e.CardPlay.Card.Type == CardType.Power) };
        var act = run.Act!;
        var source = new NativeTypedState {
            Decision = "combat_play", RoomType = run.CurrentRoom!.RoomType.ToString(),
            Act = run.CurrentActIndex + 1, ActIndex = run.CurrentActIndex, Floor = run.ActFloor,
            TotalFloor = run.TotalFloor, Ascension = run.AscensionLevel,
            ActId = act.Id.Entry, ActName = act.Title.GetFormattedText(),
            Bosses = new[] { act.BossEncounter, act.SecondBossEncounter }.OfType<EncounterModel>()
                .Select((boss, i) => new NativeTypedBoss(boss.Id.Entry, boss.Title.GetFormattedText(), i)).ToArray(),
            Player = new NativeTypedPlayer { Ref = "player", CharacterId = Known("character", player.Character.Id.Entry),
                Name = player.Character.Id.Entry, Hp = checked((short)player.Creature.CurrentHp),
                MaxHp = checked((short)player.Creature.MaxHp), Gold = player.Gold,
                MaxPotions = checked((byte)player.MaxPotionCount), Block = checked((short)player.Creature.Block) },
            PlayerStatuses = Statuses(player.Creature), Enemies = enemies, Intents = intents,
            Hand = hand, Deck = player.Deck.Cards.Select((c, i) => Face(c, "deck" + i, true)).ToArray(),
            Piles = [Pile("draw", NativeTypedPileRole.Draw, pc.DrawPile.Cards),
                     Pile("discard", NativeTypedPileRole.Discard, pc.DiscardPile.Cards),
                     Pile("exhaust", NativeTypedPileRole.Exhaust, pc.ExhaustPile.Cards)],
            Relics = player.Relics.Select((r, i) => new NativeTypedRelic("relic" + i, Known("relic", r.Id.Entry),
                "", r.ShowCounter ? checked((short)r.DisplayAmount) : null)).ToArray(),
            OrbCapacity = pc.OrbQueue.Capacity,
            Orbs = pc.OrbQueue.Orbs.Select((orb, i) => new NativeTypedOrb("orb" + i,
                Known("orb", orb.Id.Entry), "", checked((short)orb.PassiveVal), checked((short)orb.EvokeVal))).ToArray(),
            Markov = markov, EmitCardMarkovFacts = true, Round = state.RoundNumber,
            Energy = checked((short)pc.Energy), IsPlayPhase = true,
            StarsKnown = player.Character.ShouldAlwaysShowStarCounter || pc.Stars > 0, Stars = checked((short)pc.Stars)
        };
        return Encode(source, moves.Select(m => (m.Card == null ? null : cards[m.Card],
            m.Target == null ? null : targets[m.Target])).ToArray());
    }

    internal static byte[] Encode(NativeTypedState source, (string? Card, string? Target)[] bindings)
    {
        var capture = new NativeDirectCapture { Typed = source, Markov = source.Markov, Intents = source.Intents };
        var history = new IntentHistoryTracker();
        history.Observe(capture, true);
        capture.IntentHistory = history.Snapshot();
        var vocab = DefVocab.Frozen();
        // These writer-local handles never control gameplay. Route.Ask binds
        // the live token, exact hand, target nodes and the entire encoded frame.
        using var builder = new P1v3FrameBuilder { VocabVersion = vocab.VersionToken, SnapshotId = 1, ControlToken = 1 };
        var projection = NativeTypedProjector.Project(builder, vocab, source, capture, builder.SnapshotId, builder.ControlToken);
        if (projection.Plans.Count != bindings.Length) throw new InvalidOperationException("wrong action count");
        for (int i = 0; i < bindings.Length; ++i)
        {
            var (card, target) = bindings[i];
            var plan = projection.Plans[i];
            if (plan.Action != (card == null ? "end_turn" : "play_card") ||
                !Equals(plan.Args.GetValueOrDefault("card_ref"), card) ||
                !Equals(plan.Args.GetValueOrDefault("target_ref"), target))
                throw new InvalidOperationException("unbound projected action");
        }
        using var writer = new P1v3WireWriter();
        return writer.Encode(projection.Frame).Bytes.ToArray();
    }
}
#endif
