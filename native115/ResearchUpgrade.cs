using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.TestSupport;

namespace Spire.Native115;

// One pending upgrade of a deck card. Return the original reference even for identical IDs.
public sealed class ResearchUpgrade(Player player, Func<IReadOnlyList<int>, int> chooseSlot) : ICardSelector
{
    private CardModel[]? deck;
    private int[]? before;
    public int? Selected { get; private set; }

    public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options,
        int minSelect, int maxSelect)
    {
        TestMode.AssertOn();
        if (deck != null || minSelect != 1 || maxSelect != 1)
            throw new InvalidOperationException("Expected a single one-card choice");

        deck = player.Deck.Cards.ToArray();
        before = deck.Select(c => c.CurrentUpgradeLevel).ToArray();
        var slots = options.Select(c => Array.FindIndex(deck, d => ReferenceEquals(c, d))).ToArray();
        if (slots.Contains(-1) || slots.Length == 0 || slots.Distinct().Count() != slots.Length)
            throw new InvalidOperationException("Missing or duplicate deck reference");

        int slot = chooseSlot(Array.AsReadOnly(slots));
        if (!slots.Contains(slot) || !MatchesDeck(null))
            throw new InvalidOperationException("Upgrade selection outside the offered deck");
        Selected = slot;
        return Task.FromResult<IEnumerable<CardModel>>([deck[slot]]);
    }

    private bool MatchesDeck(int? selected) =>
        deck != null && player.Deck.Cards.Count == deck.Length &&
        deck.Select((c, i) => ReferenceEquals(c, player.Deck.Cards[i]) &&
            c.CurrentUpgradeLevel == before![i] + (selected == i ? 1 : 0)).All(ok => ok);

    public void RequireApplied()
    {
        if (Selected == null || !MatchesDeck(Selected))
            throw new InvalidOperationException("Expected only the chosen instance to upgrade");
    }

    public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options,
        IReadOnlyList<CardRewardAlternative> alternatives) => throw new NotSupportedException();
}
