using Spire.Native115;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.HoverTips;
using MegaCrit.Sts2.Core.Localization;
using System.Runtime.CompilerServices;
using System.Reflection;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Map;

static class UpgradeCheck
{
    public static object Run()
    {
        // No client resources. Use keys as text for incidental tooltip formatting.
        // In particular no event option is supplied by the ancient strings table.
        var loc = RuntimeHelpers.GetUninitializedObject(typeof(LocManager));
        var tables = new Dictionary<string, LocTable>();
        void Table(string name, IEnumerable<string> keys) =>
            tables[name] = new LocTable(name, keys.ToDictionary(k => k, k => k));

        static IEnumerable<string> Entries<T>() => ModelDb.AllAbstractModelSubtypes
            .Where(t => typeof(T).IsAssignableFrom(t)).Select(t => ModelDb.GetId(t).Entry);
        static IEnumerable<string> Text(IEnumerable<string> keys) =>
            keys.SelectMany(k => new[] { k + ".title", k + ".description" });
        Table("potions", Text(Entries<PotionModel>()));
        Table("enchantments", Text(Entries<EnchantmentModel>()));
        Table("cards", Text(Entries<CardModel>()));
        Table("ancients", []);
        Table("relics", Text(Entries<RelicModel>()));
        Table("characters", new[] { "title", "titleObject", "possessiveAdjective", "pronounObject",
                                     "pronounPossessive", "pronounSubject" }.Select(k => "DEFECT." + k));
        Table("static_hover_tips", Text(Enum.GetNames<StaticHoverTip>().Select(StringHelper.Slugify)));
        Table("card_keywords", Text(Enum.GetNames<CardKeyword>().Select(StringHelper.Slugify)));
        const BindingFlags flags = BindingFlags.NonPublic | BindingFlags.Instance;
        typeof(LocManager).GetField("_tables", flags)!.SetValue(loc, tables);
        typeof(LocManager).GetProperty("Instance")!.SetValue(null, loc);
        typeof(LocManager).GetMethod("LoadLocFormatters", flags)!.Invoke(loc, null);
        return new[] { Check(1), Check(3) };
    }

    static object Check(int target)
    {
        var player = Player.CreateForNewRun<Defect>(UnlockState.all, 1);
        var acts = ActModel.GetDefaultList().Select(a => a.ToMutable()).ToArray();
        var state = RunState.CreateForNewRun([player], acts, [], GameMode.Standard, false, 0, "SPIREOPEN7");
        var selectors = new CardSelectorStack(state);
        typeof(RunManager).GetProperty("CardSelectorStack")!.SetValue(RunManager.Instance, selectors);

        // The fixture selects the room, not the generated options.
        state.PushRoom(new EventRoom(ModelDb.Event<Neow>()));
        var neow = ModelDb.Event<Neow>().ToMutable();
        state.AppendToMapPointHistory(MapPointType.Ancient, RoomType.Event, neow.Id);
        neow.BeginEvent(player, null, false).GetAwaiter().GetResult();
        var options = neow.CurrentOptions.Select(o => o.TextKey).ToArray();
        if (!options.SequenceEqual(["NEOW.pages.INITIAL.options.POMANDER",
                                    "NEOW.pages.INITIAL.options.NEW_LEAF",
                                    "NEOW.pages.INITIAL.options.LARGE_CAPSULE"]))
            throw new InvalidOperationException($"Unexpected Neow options: {string.Join(",", options)}");
        var chosen = neow.CurrentOptions[0];
        if (chosen.Relic is not Pomander || chosen.WasChosen || chosen.IsLocked)
            throw new InvalidOperationException("Expected an available Pomander");

        var cards = player.Deck.Cards.ToArray();
        var deck = cards.Select(c => c.Id.ToString()).ToArray();
        if (!deck.SequenceEqual(Enumerable.Repeat("CARD.STRIKE_DEFECT", 4)
            .Concat(Enumerable.Repeat("CARD.DEFEND_DEFECT", 4)).Append("CARD.ZAP").Append("CARD.DUALCAST"))
            || cards.Any(c => c.CurrentUpgradeLevel != 0))
            throw new InvalidOperationException("Unexpected Defect deck");

        int[]? slots = null;
        var selection = new ResearchUpgrade(player, offered =>
        {
            if (!chosen.WasChosen || !offered.SequenceEqual(Enumerable.Range(0, cards.Length)))
                throw new InvalidOperationException("Unexpected upgrade offer");
            slots = offered.ToArray();
            return target;
        });
        using (selectors.UseSelector(player, selection))
            chosen.Chosen().GetAwaiter().GetResult();
        selection.RequireApplied();
        var levels = player.Deck.Cards.Select(c => c.CurrentUpgradeLevel).ToArray();
        var inventory = player.Relics.Select(r => r.Id.ToString()).ToArray();
        if (selection.Selected != target || !neow.IsFinished || selectors.GetSelector(player) != null ||
            !inventory.SequenceEqual(["RELIC.CRACKED_CORE", "RELIC.POMANDER"]) ||
            !ReferenceEquals(player.Relics.Last(), chosen.Relic) ||
            !cards.Select((c, i) => ReferenceEquals(c, player.Deck.Cards[i]) &&
                levels[i] == (i == target ? 1 : 0)).All(ok => ok))
            throw new InvalidOperationException($"Unexpected Neow successor for slot {target}");

        // A filtered option list forces the option index and deck slot to differ.
        // Test the selector in isolation. Do not commit a second action to this run.
        var probe = new ResearchUpgrade(player, _ => 2);
        var other = probe.GetSelectedCards([cards[2], cards[0]], 1, 1).GetAwaiter().GetResult();
        if (!ReferenceEquals(other.Single(), cards[2]))
            throw new InvalidOperationException("Selected by option index instead of deck slot");

        return new {
            seed = state.Rng.StringSeed, character = player.Character.Id.ToString(),
            mode = state.GameMode.ToString(), ascension = state.AscensionLevel, options,
            accepted = chosen.TextKey, deck, slots, selected = selection.Selected, levels,
            inventory, finished = neow.IsFinished
        };
    }
}
