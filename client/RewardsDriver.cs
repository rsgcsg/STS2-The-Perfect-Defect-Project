#if COMBAT
using Godot;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rewards;

namespace SpireObserver;

// The list belongs to one combat or event. A card reward opens another choice before
// the list's own claim/skip signal. Never expose its cards on the list.
internal sealed class RewardsDriver(NRewardsScreen screen, Player player,
    Action<string, object> emit, Func<string, object[], ulong[], object?, int?> ask, NEventRoom? parent = null)
{
    private Reward? pending;
    private bool leaving, claimed, skipped, answered;
    private CardModel? selected;
    private CardModel[] deck = [];
    private int gold, selectedSlot;
    private bool lastReward;
    private NRewardButton? source;

    internal static object Resources(Player player) => new {
        hp = player.Creature.CurrentHp, relics = player.Relics.Select(r => r.Id.ToString()).ToArray(),
        gold = player.Gold, potions = player.PotionSlots.Select(p => p?.Id.ToString()).ToArray(),
        deck = player.Deck.Cards.Select(c => new { card = c.Id.ToString(), level = c.CurrentUpgradeLevel }).ToArray()
    };

    public bool Tick(IScreenContext? top)
    {
        bool returned = parent != null && ReferenceEquals(top, parent) && Observer.Visible(parent);
        if (returned && pending == null)
        {
            if (!leaving) throw new InvalidOperationException("unexpected reward close");
            emit("event_rewards_closed", new { after = Resources(player) });
            return true;
        }
        if (leaving)
        {
            if (parent != null || top is not NMapScreen { IsOpen: true, IsTravelEnabled: true } map || !Observer.Visible(map))
                return false;
            emit("map_open", Resources(player));
            return true;
        }
        if (top is NCardRewardSelectionScreen cards && pending is CardReward reward)
        {
            if (!answered && Observer.Visible(cards)) ChooseCard(cards, reward);
            return false;
        }
        if (!returned && (!ReferenceEquals(top, screen) || !Observer.Visible(screen))) return false;
        if (pending != null)
        {
            if (!claimed && !skipped) return false;
            VerifyDelivery();
            // Nonterminal rewards close automatically on the final native claim.
            if (returned && (!claimed || !lastReward)) throw new InvalidOperationException("unexpected reward close");
            leaving = returned || (parent != null && claimed && lastReward);
            emit("rewarded", new { claimed, slot = selectedSlot, after = Resources(player) });
            pending = null;
            selected = null;
            source = null;
            claimed = skipped = answered = false;
            return false;
        }

        var proceed = screen.GetNode<NProceedButton>("ProceedButton");
        if (!proceed.IsEnabled || !Observer.Visible(proceed)) return false;
        var buttons = UiHelper.FindAll<NRewardButton>(screen).ToArray();
        if (buttons.Any(b => !b.IsEnabled || !Observer.Visible(b))) return false;
        var options = new List<object>();
        var nodes = new List<ulong>();
        var available = new List<NRewardButton>();
        foreach (var button in buttons)
        {
            var item = button.Reward;
            if (item == null || item.Player != player || item.ParentRewardSet != null ||
                !item.IsPopulated || item.SuccessfullySelected)
                throw new NotSupportedException("unsupported reward set");
            if (item is PotionReward && !player.HasOpenPotionSlots) continue;
            int slot = available.Count;
            options.Add(item switch {
                GoldReward coins => (object)new { slot, action = "gold", amount = coins.Amount },
                PotionReward potion => new { slot, action = "potion", potion = potion.Potion!.Id.ToString() },
                CardReward => new { slot, action = "cards" },
                _ => throw new NotSupportedException("unsupported reward")
            });
            available.Add(button);
            nodes.Add(button.GetInstanceId());
        }
        options.Add(new { action = "leave", remaining = buttons.Length });
        nodes.Add(proceed.GetInstanceId());
        if (ask("reward", options.ToArray(), nodes.ToArray(), Resources(player)) is not int index) return false;
        emit("reward", options[index]);
        if (index == available.Count)
        {
            leaving = true;
            proceed.ForceClick();
            return false;
        }
        selectedSlot = index;
        lastReward = buttons.Length == 1;
        source = available[index];
        pending = source.Reward!;
        gold = player.Gold;
        deck = player.Deck.Cards.ToArray();
        source.RewardClaimed += Claimed;
        source.RewardSkipped += Skipped;
        source.ForceClick();
        return false;
    }

    private void Claimed(NRewardButton button) => claimed = ReferenceEquals(button, source);

    private void Skipped(NRewardButton button)
    {
        // A skipped card reward remains on the list and can be opened again.
        skipped = ReferenceEquals(button, source);
        button.RewardClaimed -= Claimed;
        button.RewardSkipped -= Skipped;
    }

    private void ChooseCard(NCardRewardSelectionScreen cards, CardReward reward)
    {
        var offered = reward.Cards.ToArray();
        var holders = offered.Select(cards.GetCardHolder).ToArray();
        var extras = UiHelper.FindAll<NCardRewardAlternativeButton>(cards).ToArray();
        if (holders.Length == 0 || !holders.All(Observer.Visible) ||
            extras.Any(b => !b.IsEnabled || !Observer.Visible(b))) return;
        var options = offered.Select((c, slot) => (object)new {
            action = "take", slot, card = c.Id.ToString(), level = c.CurrentUpgradeLevel
        }).Concat(extras.Select(b => new {
            action = "alternative", label = b.GetNode<Label>("Label").Text
        })).ToArray();
        var nodes = holders.Select(h => h.GetInstanceId()).Concat(extras.Select(b => b.GetInstanceId())).ToArray();
        if (ask("card_reward", options, nodes, Resources(player)) is not int index) return;
        answered = true;
        emit("card_reward", options[index]);
        if (index >= holders.Length)
            extras[index - holders.Length].ForceClick();
        else
        {
            selected = offered[index];
            holders[index].EmitSignal(NCardHolder.SignalName.Pressed, holders[index]);
        }
    }

    private void VerifyDelivery()
    {
        if (claimed == skipped || claimed != pending!.SuccessfullySelected)
            throw new InvalidOperationException("inconsistent reward signal");
        var cards = player.Deck.Cards;
        bool delivered = pending switch {
            GoldReward coins => claimed && player.Gold == gold + coins.Amount,
            PotionReward potion => claimed && potion.ClaimedPotion != null &&
                player.PotionSlots.Any(p => ReferenceEquals(p, potion.ClaimedPotion)),
            CardReward => answered && (selected == null
                ? skipped && cards.SequenceEqual(deck)
                : claimed && cards.Count == deck.Length + 1 && cards.Contains(selected) &&
                    cards.Where(c => !ReferenceEquals(c, selected)).SequenceEqual(deck)),
            _ => false
        };
        if (!delivered) throw new InvalidOperationException("unverified reward delivery");
    }
}
#endif
