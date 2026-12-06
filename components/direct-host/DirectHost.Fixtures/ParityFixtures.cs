using System.Security.Cryptography;
using System.Text;
using System.Buffers.Binary;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;

namespace DirectHost.Fixtures;

public sealed class ParityFixture
{
    public required string Name { get; init; }
    public required byte[] Bytes { get; init; }
    public required int Entities { get; init; }
    public required int Actions { get; init; }
    public required int Previews { get; init; }
    public required string Note { get; init; }

    public string Sha256 => Convert.ToHexString(SHA256.HashData(Bytes)).ToLowerInvariant();
}

/// <summary>
/// Deterministic public frames used by both the xUnit suite and the Python
/// cross-language parity test.  They are real P1v3 tables (not a test-only
/// schema) and include combat, hidden draw order, shop, event, select, map,
/// unknown definition/action text fallback, a five-target preview and a reward
/// one-to-many lowering.
/// </summary>
public static class ParityFixtures
{
    public static readonly string[] Names =
    {
        "combat", "draw", "draw_mutated", "shop", "event", "select", "map",
        "unknown", "preview5", "reward", "ref_remap",
    };

    private const ulong SnapshotId = 0x51A7_0000_0000_0001UL;
    private const ulong ControlToken = 0xC0DE_0000_0000_0002UL;

    public static IReadOnlyList<ParityFixture> BuildAll() =>
        Names.Select(Build).ToArray();

    public static ParityFixture Build(string name)
    {
        var note = name switch
        {
            "combat" => "combat, targeted+untargeted cards, potion, end turn, 3 previews",
            "draw" => "combat with a six-card hidden draw pile (canonical order)",
            "draw_mutated" => "same public frame with the hidden draw order reversed",
            "shop" => "shop offers, purge and leave",
            "event" => "event options and continue",
            "select" => "card-select pick/confirm/skip",
            "map" => "map move to three available nodes",
            "unknown" => "unknown card definition and unknown action kind keep text",
            "preview5" => "one multi-target action with five uncapped preview rows",
            "reward" => "one reward.take lowered to two take_card alternatives plus skip",
            "ref_remap" => "two objects swap draft order; extension REF follows the target",
            _ => throw new ArgumentException($"unknown fixture {name}", nameof(name)),
        };
        var frame = CreateFrame(name, out var builder);
        using (builder)
        {
            using var writer = new P1v3WireWriter();
            var encoded = writer.Encode(frame);
            return new ParityFixture
            {
                Name = name,
                Bytes = encoded.Bytes.ToArray(),
                Entities = frame.Entities.Length,
                Actions = frame.Actions.Length,
                Previews = frame.Previews.Length,
                Note = note,
            };
        }
    }

    public static P1v3Frame CreateFrame(string name, out P1v3FrameBuilder builder)
    {
        var vocab = DefVocab.Standard();
        builder = new P1v3FrameBuilder { VocabVersion = vocab.VersionToken };
        try
        {
            Populate(name, builder, vocab);
            return builder.Build();
        }
        catch
        {
            builder.Dispose();
            throw;
        }
    }

    public static void Populate(string name, P1v3FrameBuilder builder, DefVocab vocab,
        ulong snapshotId = SnapshotId, ulong controlToken = ControlToken)
    {
        builder.SnapshotId = snapshotId;
        builder.ControlToken = controlToken;
        switch (name)
        {
            case "combat":
                BuildCombat(builder, vocab, drawCount: 4, mutateDraw: false,
                    preview5: false, unknownAction: false);
                break;
            case "draw":
                BuildCombat(builder, vocab, drawCount: 6, mutateDraw: false,
                    preview5: false, unknownAction: false);
                break;
            case "draw_mutated":
                BuildCombat(builder, vocab, drawCount: 6, mutateDraw: true,
                    preview5: false, unknownAction: false);
                break;
            case "preview5":
                BuildCombat(builder, vocab, drawCount: 2, mutateDraw: false,
                    preview5: true, unknownAction: false);
                break;
            case "unknown":
                BuildCombat(builder, vocab, drawCount: 2, mutateDraw: false,
                    preview5: false, unknownAction: true);
                break;
            case "shop":
                BuildShop(builder, vocab);
                break;
            case "event":
                BuildEvent(builder, vocab);
                break;
            case "select":
                BuildSelect(builder, vocab);
                break;
            case "map":
                BuildMap(builder, vocab);
                break;
            case "reward":
                BuildReward(builder, vocab);
                break;
            case "reward_explicit_opcode":
                BuildReward(builder, vocab, NativeActionOpcode.TakeReward);
                break;
            case "ref_remap":
                BuildRefRemap(builder, vocab);
                break;
            default:
                throw new ArgumentException($"unknown fixture {name}", nameof(name));
        }
    }

    // -- combat ----------------------------------------------------------

    private static void BuildCombat(P1v3FrameBuilder builder, DefVocab vocab,
        int drawCount, bool mutateDraw, bool preview5, bool unknownAction)
    {
        var player = AddPlayer(builder, vocab, "IRONCLAD", "Ironclad", 70, 80, 99, 3);
        var hand = new List<int>
        {
            AddCard(builder, vocab, "STRIKE_IRONCLAD", "Strike", "Deal 6 damage.", 1, 6),
            AddCard(builder, vocab, "DEFEND_IRONCLAD", "Defend", "Gain 5 block.", 1, -1, 5),
            AddCard(builder, vocab, "BASH", "Bash", "Deal 8 damage. Apply 2 Vulnerable.",
                2, 8, hits: 1),
            AddCard(builder, vocab, "ZAP", "Zap", "Channel 1 Lightning.", 1),
        };
        var unknownCard = AddCard(builder, vocab, "UNKNOWN_NEW_CARD", "Future Card",
            "A future public card.", -1, -1, flags: 0);
        // Exercise a registered-but-unversioned extension path with the Python
        // encoder's owner convention (0 = none, otherwise entity_idx + 1).
        builder.AddExtension(new ExtensionRow
        {
            FieldId = 0,
            FieldRef = (uint)builder.Texts.Add("$.card.affliction_amount"),
            OwnerEntityIdx = (ushort)(unknownCard + 1),
            DType = ExtensionDType.I64,
            Value = 2,
            TextRef = 0,
        });
        var enemies = new List<int>
        {
            AddEnemy(builder, vocab, "CULTIST", "Cultist", 48, 50, 0,
                IntentKind.Attack, "INCANTATION", 6, 2),
            AddEnemy(builder, vocab, "JAW_WORM", "Jaw Worm", 40, 44, 4,
                IntentKind.Defend, "DEFEND", -1, 0),
            AddEnemy(builder, vocab, "LOUSE", "Louse", 12, 12, 0,
                IntentKind.Attack, "BITE", 3, 1),
        };
        if (preview5)
        {
            for (var index = 3; index < 5; index++)
            {
                enemies.Add(AddEnemy(builder, vocab, "LOUSE", $"Louse {index + 1}",
                    (short)(10 + index), (short)(10 + index), 0, IntentKind.Attack,
                    "BITE", 2, 1));
            }
        }
        var draw = new List<int>();
        var drawOrder = mutateDraw ? Enumerable.Range(0, drawCount).Reverse()
            : Enumerable.Range(0, drawCount);
        foreach (var index in drawOrder)
        {
            var definition = index % 2 == 0 ? "DEFEND_IRONCLAD" : "STRIKE_IRONCLAD";
            var name = index % 2 == 0 ? "Defend" : "Strike";
            draw.Add(AddCard(builder, vocab, definition, $"{name} {index}",
                index % 2 == 0 ? "Gain 5 block." : "Deal 6 damage.", 1,
                index % 2 == 0 ? -1 : 6, index % 2 == 0 ? 5 : -1));
        }
        var discard = new List<int>
        {
            AddCard(builder, vocab, "STRIKE_IRONCLAD", "Discarded Strike", "Deal 6 damage.", 1, 6),
            AddCard(builder, vocab, "DEFEND_IRONCLAD", "Discarded Defend", "Gain 5 block.", 1, -1, 5),
        };
        var exhaust = AddCard(builder, vocab, "ZAP", "Exhausted Zap", "Channel 1 Lightning.", 1);
        var potion = AddPotion(builder, vocab, "FIRE_POTION", "Fire Potion",
            "Deal 20 damage.", 0, 1);
        var relic = AddRelic(builder, vocab, "BURNING_BLOOD", "Burning Blood", "Heal 6 HP.");
        var orb = AddOrb(builder, vocab, "LIGHTNING", "Lightning", 3, 8);
        var companion = AddCompanion(builder, vocab, "GHOST", "Ghost", 10, 2);

        AddScene(builder, SceneFamily.Combat, "combat_turn", "{\"round\":2,\"turn\":3}");
        AddCombat(builder, player, round: 2, turn: 3, energy: 3, stars: 1,
            hp: 60, maxHp: 80, block: 5);
        AddRun(builder, vocab, act: 1, floor: 5, ascension: 10, bosses: 1);
        builder.AddStatus(new StatusRow
        {
            OwnerEntityIdx = (ushort)player,
            DefId = (ushort)vocab.Id("status", "STRENGTH"),
            DefKnown = 1,
            StacksState = TriState.Value,
            Stacks = 2,
            TextRef = (uint)builder.Texts.Add("Strength 2"),
        });
        builder.AddStatus(new StatusRow
        {
            OwnerEntityIdx = (ushort)enemies[0],
            DefId = (ushort)vocab.Id("status", "WEAK"),
            DefKnown = 1,
            StacksState = TriState.Value,
            Stacks = 1,
            TextRef = (uint)builder.Texts.Add("Weak 1"),
        });
        foreach (var target in new[] { enemies[0], enemies[1], enemies[2] })
        {
            builder.AddTarget(new TargetRow
            {
                OwnerEntityIdx = (ushort)hand[0],
                TargetEntityIdx = (ushort)target,
                Flags = (ushort)TargetFlag.LegalTarget,
            });
        }

        for (var index = 0; index < hand.Count; index++)
        {
            builder.AddView(ViewRole.Hand, hand[index], sequence: 0, position: index);
        }
        builder.AddView(ViewRole.Hand, unknownCard, sequence: 0, position: hand.Count);
        for (var index = 0; index < draw.Count; index++)
        {
            builder.AddView(ViewRole.Draw, draw[index], sequence: 1, position: index);
            builder.AddView(ViewRole.Deck, draw[index], sequence: 6, position: index);
        }
        for (var index = 0; index < discard.Count; index++)
        {
            builder.AddView(ViewRole.Discard, discard[index], sequence: 2, position: index);
        }
        builder.AddView(ViewRole.Exhaust, exhaust, sequence: 3, position: 0);
        builder.AddView(ViewRole.UsablePotions, potion, sequence: 4, position: 0);
        builder.AddView(ViewRole.Playable, hand[0], sequence: 5, position: 0);
        builder.AddView(ViewRole.Playable, hand[1], sequence: 5, position: 1);
        // Keep the other entities live so the entity table is a realistic scene.
        _ = relic + orb + companion;

        var catalog = new NativeCatalog
        {
            Entries = BuildCombatCatalog(hand, unknownCard, enemies, player, potion,
                preview5, unknownAction),
        };
        Lower(builder, vocab, catalog);
    }

    private static IReadOnlyList<NativeCatalogEntry> BuildCombatCatalog(
        IReadOnlyList<int> hand, int unknownCard, IReadOnlyList<int> enemies, int player,
        int potion, bool preview5, bool unknownAction)
    {
        var entries = new List<NativeCatalogEntry>();
        if (preview5)
        {
            var previews = enemies.Select(target => new NativePreview(target,
                TriState.Value, 8f, TriState.Value, 2f,
                (ushort)TargetFlag.LegalTarget)).ToArray();
            entries.Add(new NativeCatalogEntry
            {
                Kind = "combat.play_card",
                Label = "Cleave all enemies",
                SubjectDraft = hand[0],
                TargetDrafts = enemies.ToArray(),
                Previews = previews,
                MultiTarget = true,
            });
        }
        else
        {
            for (var index = 0; index < enemies.Count; index++)
            {
                entries.Add(new NativeCatalogEntry
                {
                    Kind = "combat.play_card",
                    Label = $"Strike -> enemy {index + 1}",
                    SubjectDraft = hand[0],
                    TargetDraft = enemies[index],
                    Previews = new[]
                    {
                        new NativePreview(enemies[index], TriState.Value, 6f,
                            TriState.Value, 2f, (ushort)TargetFlag.LegalTarget),
                    },
                });
            }
            entries.Add(new NativeCatalogEntry
            {
                Kind = "combat.play_card",
                Label = "Defend",
                SubjectDraft = hand[1],
            });
            entries.Add(new NativeCatalogEntry
            {
                Kind = "combat.play_card",
                Label = "Bash",
                SubjectDraft = hand[2],
            });
            entries.Add(new NativeCatalogEntry
            {
                Kind = "combat.play_card",
                Label = "Future Card",
                SubjectDraft = unknownCard,
            });
        }
        entries.Add(new NativeCatalogEntry
        {
            Kind = "combat.use_potion",
            Label = "Use Fire Potion",
            SubjectDraft = potion,
            TargetDraft = player,
            Previews = new[]
            {
                new NativePreview(player, TriState.Value, 20f, TriState.Missing, 0f, 0),
            },
        });
        entries.Add(new NativeCatalogEntry
        {
            Kind = "combat.end_turn",
            Label = "End Turn",
        });
        if (unknownAction)
        {
            entries.Add(new NativeCatalogEntry
            {
                Kind = "combat.future_action",
                Label = "Future Action",
                SubjectDraft = unknownCard,
                TargetDraft = enemies[0],
                Mapped = false,
                ExtraJson = "{\"future_field\":{\"nested\":1}}",
            });
        }
        return entries;
    }

    // -- other surfaces --------------------------------------------------

    private static void BuildShop(P1v3FrameBuilder builder, DefVocab vocab)
    {
        _ = AddPlayer(builder, vocab, "IRONCLAD", "Ironclad", 70, 80, 300, 2);
        var card = AddCard(builder, vocab, "SHIV", "Shiv", "Deal 4 damage.", 0, 4);
        var cardOffer = AddOffer(builder, vocab, OfferKind.Card, "SHIV", card, 50, 1, true,
            "Shiv for sale");
        var relicOffer = AddOffer(builder, vocab, OfferKind.Relic, "ANCHOR", -1, 150, 1,
            false, "Anchor for sale");
        var potionOffer = AddOffer(builder, vocab, OfferKind.Potion, "FIRE_POTION", -1, 75,
            2, true, "Fire Potion for sale");
        var purgeOffer = AddOffer(builder, vocab, OfferKind.Purge, null, -1, 75, 1, true,
            "Remove a card");
        AddScene(builder, SceneFamily.Shop, "shop_screen", "{\"available\":true}");
        builder.AddShop(new ShopRow
        {
            PurgeCostState = TriState.Value,
            PurgeCost = 75,
            Available = 1,
            TextRef = (uint)builder.Texts.Add("Shop"),
        });
        AddRun(builder, vocab, act: 1, floor: 5, ascension: 0, bosses: 1);
        foreach (var offer in new[] { cardOffer, relicOffer, potionOffer, purgeOffer })
        {
            builder.AddView(ViewRole.Shop, offer, sequence: 0, position: 0);
        }
        Lower(builder, vocab, new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry
                {
                    Kind = "shop.buy", Label = "Buy Shiv", SubjectDraft = cardOffer,
                    AttachedDraft = card, AttachedRole = OperandRole.Card,
                },
                new NativeCatalogEntry
                {
                    Kind = "shop.buy", Label = "Buy Fire Potion",
                    SubjectDraft = potionOffer,
                },
                new NativeCatalogEntry
                {
                    Kind = "shop.purge", Label = "Remove a card",
                    SubjectDraft = purgeOffer,
                },
                new NativeCatalogEntry { Kind = "shop.leave", Label = "Leave" },
            },
        });
    }

    private static void BuildEvent(P1v3FrameBuilder builder, DefVocab vocab)
    {
        var accept = AddOption(builder, vocab, "ACCEPT", "Accept", "Accept the Trial",
            enabled: true, locked: false, consequence: "FIGHT", continuePhase: true);
        var leave = AddOption(builder, vocab, "LEAVE", "Leave", "Leave the Trial",
            enabled: true, locked: false, consequence: "FIGHT", continuePhase: false);
        AddScene(builder, SceneFamily.Event, "event_option", "{\"title\":\"The Trial\"}");
        builder.AddEvent(new EventRow
        {
            EventDefId = (ushort)vocab.Id("event", "TRIAL"),
            DefKnown = 1,
            Phase = 0,
            Continued = 0,
            NameRef = (uint)builder.Texts.Add("The Trial"),
            TextRef = (uint)builder.Texts.Add("Choose your trial."),
        });
        AddRun(builder, vocab, act: 1, floor: 5, ascension: 0, bosses: 1);
        builder.AddView(ViewRole.Select, accept, sequence: 0, position: 0);
        builder.AddView(ViewRole.Select, leave, sequence: 0, position: 1);
        Lower(builder, vocab, new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry
                {
                    Kind = "event.choose", Label = "Accept", SubjectDraft = accept,
                },
                new NativeCatalogEntry
                {
                    Kind = "event.choose", Label = "Leave", SubjectDraft = leave,
                },
                new NativeCatalogEntry { Kind = "event.continue", Label = "Continue" },
            },
        });
    }

    private static void BuildSelect(P1v3FrameBuilder builder, DefVocab vocab)
    {
        var first = AddCard(builder, vocab, "STRIKE_IRONCLAD", "Strike", "Deal 6 damage.",
            1, 6, flags: (ushort)CardFlag.Selected);
        var second = AddCard(builder, vocab, "DEFEND_IRONCLAD", "Defend", "Gain 5 block.",
            1, -1, 5);
        AddScene(builder, SceneFamily.Select, "deck_transform_selection",
            "{\"stage\":\"selecting\"}");
        builder.AddSelect(new SelectRow
        {
            MinState = TriState.Value,
            Min = 1,
            MaxState = TriState.Value,
            Max = 2,
            SelectedCount = 1,
            CanConfirm = 0,
            CanSkip = 1,
            Mode = SelectMode.DeckTransform,
            TextRef = (uint)builder.Texts.Add("Select a card to transform"),
        });
        builder.AddSelectCandidate(new SelectCandidateRow
        {
            EntityIdx = (ushort)first, Selected = 1, Available = 1, OrderIndex = 0,
        });
        builder.AddSelectCandidate(new SelectCandidateRow
        {
            EntityIdx = (ushort)second, Selected = 0, Available = 1, OrderIndex = 1,
        });
        AddRun(builder, vocab, act: 1, floor: 5, ascension: 0, bosses: 1);
        builder.AddView(ViewRole.Select, first, sequence: 0, position: 0);
        builder.AddView(ViewRole.Select, second, sequence: 0, position: 1);
        Lower(builder, vocab, new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry
                {
                    Kind = "select.pick", Label = "Select Strike", SubjectDraft = first,
                },
                new NativeCatalogEntry
                {
                    Kind = "select.pick", Label = "Select Defend", SubjectDraft = second,
                },
                new NativeCatalogEntry { Kind = "select.confirm", Label = "Finish" },
                new NativeCatalogEntry { Kind = "select.skip", Label = "Skip" },
            },
        });
    }

    private static void BuildMap(P1v3FrameBuilder builder, DefVocab vocab)
    {
        var nodes = new List<int>
        {
            AddNode(builder, vocab, MapNodeKind.Monster, 0, 0, 1, visited: true, available: false),
            AddNode(builder, vocab, MapNodeKind.Shop, 1, 0, 2, visited: true, available: true),
            AddNode(builder, vocab, MapNodeKind.Elite, 0, 1, 2, visited: false, available: true),
            AddNode(builder, vocab, MapNodeKind.Boss, 1, 1, 3, visited: false, available: false),
        };
        AddScene(builder, SceneFamily.Map, "map_select", "{\"act\":1}");
        builder.AddMap(new MapRow
        {
            CurrentEntityIdx = (ushort)nodes[1],
            BootsState = TriState.Value,
            Boots = 2,
            ActState = TriState.Value,
            Act = 1,
            TextRef = (uint)builder.Texts.Add("The Spire"),
        });
        builder.AddMapEdge(new MapEdgeRow
        {
            FromEntityIdx = (ushort)nodes[0], ToEntityIdx = (ushort)nodes[1], Kind = 0,
        });
        builder.AddMapEdge(new MapEdgeRow
        {
            FromEntityIdx = (ushort)nodes[0], ToEntityIdx = (ushort)nodes[2], Kind = 0,
        });
        builder.AddMapEdge(new MapEdgeRow
        {
            FromEntityIdx = (ushort)nodes[1], ToEntityIdx = (ushort)nodes[3], Kind = 0,
        });
        AddRun(builder, vocab, act: 1, floor: 2, ascension: 0, bosses: 1);
        Lower(builder, vocab, new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry
                {
                    Kind = "map.move", Label = "Travel to Shop",
                    TargetDrafts = new[] { nodes[1] },
                },
                new NativeCatalogEntry
                {
                    Kind = "map.move", Label = "Travel to Elite",
                    TargetDrafts = new[] { nodes[2] },
                },
            },
        });
    }

    private static void BuildReward(P1v3FrameBuilder builder, DefVocab vocab,
        NativeActionOpcode nativeOpcode = NativeActionOpcode.Unknown)
    {
        var reward = AddObject(builder, vocab, "reward-owner", "Card Reward");
        var first = AddCard(builder, vocab, "BASH", "Bash", "Deal 8 damage.", 2, 8);
        var second = AddCard(builder, vocab, "ZAP", "Zap", "Channel 1 Lightning.", 1);
        AddScene(builder, SceneFamily.Reward, "card_reward", "{\"is_boss\":false}");
        AddRun(builder, vocab, act: 1, floor: 5, ascension: 0, bosses: 1);
        builder.AddView(ViewRole.Reward, reward, sequence: 0, position: 0);
        builder.AddView(ViewRole.Reward, first, sequence: 0, position: 0);
        builder.AddView(ViewRole.Reward, second, sequence: 0, position: 1);
        Lower(builder, vocab, new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry
                {
                    Kind = "reward.take", Label = "Take a card", SubjectDraft = reward,
                    TargetDrafts = new[] { first, second },
                    NativeOpcode = nativeOpcode,
                },
            },
        });
    }

    private static void BuildRefRemap(P1v3FrameBuilder builder, DefVocab vocab)
    {
        // Insertion order is the reverse of canonical public-key order.  Both
        // objects therefore swap positions during Build(); the extension below
        // is attached to the first-inserted object but references the second.
        var owner = builder.AddEntity(EntityKind.Other, 2UL, "ref-owner");
        builder.AddObject(new ObjectRow
        {
            EntityIdx = (ushort)owner,
            PublicKey = 2UL,
            NameRef = (uint)builder.Texts.Add("Ref Owner"),
            TextRef = (uint)builder.Texts.Add("owner object"),
        });
        var target = builder.AddEntity(EntityKind.Other, 1UL, "ref-target");
        builder.AddObject(new ObjectRow
        {
            EntityIdx = (ushort)target,
            PublicKey = 1UL,
            NameRef = (uint)builder.Texts.Add("Ref Target"),
            TextRef = (uint)builder.Texts.Add("target object"),
        });
        builder.AddExtension(new ExtensionRow
        {
            FieldId = 0,
            FieldRef = (uint)builder.Texts.Add("$.object.ref_target"),
            // Python's extension owner convention: 0 = none, otherwise
            // entity_idx + 1.  The REF payload itself is a raw entity index.
            OwnerEntityIdx = (ushort)(owner + 1),
            DType = ExtensionDType.Ref,
            Value = (ulong)target,
            TextRef = 0,
        });
        AddScene(builder, SceneFamily.Other, "object_reference", "{\"swap\":true}");
        AddRun(builder, vocab, act: 1, floor: 5, ascension: 0, bosses: 1);
        Lower(builder, vocab, new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry { Kind = "shop.leave", Label = "Leave" },
            },
        });
    }

    // -- table helpers ---------------------------------------------------

    private static void Lower(P1v3FrameBuilder builder, DefVocab vocab, NativeCatalog catalog)
    {
        var binding = new ActionBinding(builder.SnapshotId, builder.ControlToken);
        new P1ActionLowering(vocab).Lower(builder, catalog, binding, binding);
    }

    private static void AddScene(P1v3FrameBuilder builder, SceneFamily family,
        string nativeKind, string text)
    {
        builder.AddScene(new SceneRow
        {
            Family = family,
            FamilyRef = (uint)builder.Texts.Add(family.ToString()),
            NativeKindRef = (uint)builder.Texts.Add(nativeKind),
            TextRef = (uint)builder.Texts.Add(text),
        });
    }

    private static void AddRun(P1v3FrameBuilder builder, DefVocab vocab, byte act,
        short floor, byte ascension, int bosses)
    {
        var actId = vocab.Id("event", "ACT_1");
        builder.AddRun(new RunRow
        {
            ActState = TriState.Value,
            Act = act,
            FloorState = TriState.Value,
            Floor = floor,
            AscensionState = TriState.Value,
            Ascension = ascension,
            ActDefId = (ushort)actId,
            ActKnown = actId != 0 ? (byte)1 : (byte)0,
            NameRef = (uint)builder.Texts.Add("The Spire"),
            TextRef = (uint)builder.Texts.Add("Act 1"),
        });
        for (var index = 0; index < bosses; index++)
        {
            var def = index == 0 ? "HEXAGHOST" : "CHAMP";
            var id = vocab.Id("enemy", def);
            builder.AddRunBoss(new RunBossRow
            {
                DefId = (ushort)id,
                DefKnown = id != 0 ? (byte)1 : (byte)0,
                OrderIndex = (byte)(index + 1),
                NameRef = (uint)builder.Texts.Add(def),
            });
        }
    }

    private static void AddCombat(P1v3FrameBuilder builder, int player, short round,
        short turn, short energy, short stars, short hp, short maxHp, short block)
    {
        builder.AddCombat(new CombatRow
        {
            EntityIdx = (ushort)player,
            RoundState = TriState.Value,
            Round = round,
            TurnState = TriState.Value,
            Turn = turn,
            EnergyState = TriState.Value,
            Energy = energy,
            StarsState = TriState.Value,
            Stars = stars,
            HpState = TriState.Value,
            Hp = hp,
            MaxHpState = TriState.Value,
            MaxHp = maxHp,
            BlockState = TriState.Value,
            Block = block,
        });
    }

    private static int AddPlayer(P1v3FrameBuilder builder, DefVocab vocab, string character,
        string name, short hp, short maxHp, int gold, byte maxPotions)
    {
        var characterId = vocab.Id("character", character);
        var key = PublicKey($"{character}|{name}|{hp}|{maxHp}|{gold}|{maxPotions}");
        var draft = builder.AddEntity(EntityKind.Player, key,
            $"{character}|{name}|{hp}|{maxHp}|{gold}|{maxPotions}");
        builder.AddPlayer(new PlayerRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            CharacterDefId = (ushort)characterId,
            CharacterKnown = characterId != 0 ? (byte)1 : (byte)0,
            HpState = TriState.Value,
            Hp = hp,
            MaxHpState = TriState.Value,
            MaxHp = maxHp,
            GoldState = TriState.Value,
            Gold = gold,
            MaxPotionsState = TriState.Value,
            MaxPotions = maxPotions,
            NameRef = (uint)builder.Texts.Add(name),
            TextRef = (uint)builder.Texts.Add($"{name} player"),
        });
        return draft;
    }

    private static int AddCard(P1v3FrameBuilder builder, DefVocab vocab, string definition,
        string name, string description, short cost, float damage = -1, float block = -1,
        short hits = -1, ushort flags = (ushort)CardFlag.Playable)
    {
        var defId = vocab.Id("card", definition);
        var keyBody = $"{definition}|{name}|{description}|{cost}|{damage}|{block}|{hits}|{flags}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Card, key, keyBody);
        builder.AddCard(new CardRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            Upgraded = 0,
            Flags = flags,
            CostState = cost >= 0 ? TriState.Value : TriState.Missing,
            Cost = cost >= 0 ? cost : (short)0,
            DamageState = damage >= 0 ? TriState.Value : TriState.Missing,
            Damage = damage >= 0 ? damage : 0f,
            BlockState = block >= 0 ? TriState.Value : TriState.Missing,
            Block = block >= 0 ? block : 0f,
            HitsState = hits >= 0 ? TriState.Value : TriState.Missing,
            Hits = hits >= 0 ? hits : (short)0,
            EnchantDefId = 0,
            EnchantKnown = 0,
            EnchantAmountState = TriState.NotApplicable,
            EnchantAmount = 0,
            NameRef = (uint)builder.Texts.Add(name),
            TextRef = (uint)builder.Texts.Add(description),
        });
        return draft;
    }

    private static int AddEnemy(P1v3FrameBuilder builder, DefVocab vocab, string definition,
        string name, short hp, short maxHp, short block, IntentKind intentKind,
        string intentDefinition, float incoming, short incomingHits)
    {
        var defId = vocab.Id("enemy", definition);
        var intentId = vocab.Id("intent", intentDefinition);
        var keyBody = $"{definition}|{name}|{hp}|{maxHp}|{block}|{intentKind}|" +
                      $"{intentDefinition}|{incoming}|{incomingHits}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Enemy, key, keyBody);
        builder.AddEnemy(new EnemyRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            HpState = TriState.Value,
            Hp = hp,
            MaxHpState = TriState.Value,
            MaxHp = maxHp,
            BlockState = TriState.Value,
            Block = block,
            IntentKind = intentKind,
            IntentDefId = (ushort)intentId,
            IntentKnown = intentId != 0 ? (byte)1 : (byte)0,
            IncomingState = incoming >= 0 ? TriState.Value : TriState.Missing,
            Incoming = incoming >= 0 ? incoming : 0f,
            IncomingHitsState = incomingHits >= 0 ? TriState.Value : TriState.Missing,
            IncomingHits = incomingHits >= 0 ? incomingHits : (short)0,
            NameRef = (uint)builder.Texts.Add(name),
            TextRef = (uint)builder.Texts.Add($"{name} enemy"),
        });
        return draft;
    }

    private static int AddPotion(P1v3FrameBuilder builder, DefVocab vocab, string definition,
        string name, string description, byte slot, short charges)
    {
        var defId = vocab.Id("potion", definition);
        var keyBody = $"{definition}|{name}|{slot}|{charges}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Potion, key, keyBody);
        builder.AddPotion(new PotionRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            SlotState = TriState.Value,
            Slot = slot,
            ChargesState = TriState.Value,
            Charges = charges,
            TextRef = (uint)builder.Texts.Add(description),
        });
        return draft;
    }

    private static int AddRelic(P1v3FrameBuilder builder, DefVocab vocab, string definition,
        string name, string description)
    {
        var defId = vocab.Id("relic", definition);
        var keyBody = $"{definition}|{name}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Relic, key, keyBody);
        builder.AddRelic(new RelicRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            CounterState = TriState.NotApplicable,
            Counter = 0,
            TextRef = (uint)builder.Texts.Add(description),
        });
        return draft;
    }

    private static int AddOrb(P1v3FrameBuilder builder, DefVocab vocab, string definition,
        string name, short passive, short evoke)
    {
        var defId = vocab.Id("orb", definition);
        var keyBody = $"{definition}|{name}|{passive}|{evoke}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Orb, key, keyBody);
        builder.AddOrb(new OrbRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            PassiveState = TriState.Value,
            Passive = passive,
            EvokeState = TriState.Value,
            Evoke = evoke,
            TextRef = (uint)builder.Texts.Add($"{name} orb"),
        });
        return draft;
    }

    private static int AddCompanion(P1v3FrameBuilder builder, DefVocab vocab,
        string definition, string name, short hp, short block)
    {
        var defId = vocab.Id("companion", definition);
        var keyBody = $"{definition}|{name}|{hp}|{block}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Companion, key, keyBody);
        builder.AddCompanion(new CompanionRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            HpState = TriState.Value,
            Hp = hp,
            BlockState = TriState.Value,
            Block = block,
            TextRef = (uint)builder.Texts.Add($"{name} companion"),
        });
        return draft;
    }

    private static int AddOption(P1v3FrameBuilder builder, DefVocab vocab, string definition,
        string name, string description, bool enabled, bool locked, string consequence,
        bool continuePhase)
    {
        var defId = vocab.Id("option", definition);
        var keyBody = $"{definition}|{name}|{enabled}|{locked}|{consequence}|{continuePhase}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Option, key, keyBody);
        builder.AddEventOption(new EventOptionRow
        {
            EntityIdx = (ushort)draft,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            Enabled = enabled ? (byte)1 : (byte)0,
            Locked = locked ? (byte)1 : (byte)0,
            ConsequenceDefId = (ushort)vocab.Id("event", consequence),
            ContinuePhase = continuePhase ? (byte)1 : (byte)0,
            NameRef = (uint)builder.Texts.Add(name),
            TextRef = (uint)builder.Texts.Add(description),
        });
        return draft;
    }

    private static int AddOffer(P1v3FrameBuilder builder, DefVocab vocab, OfferKind kind,
        string? definition, int card, int price, short stock, bool purchasable, string text)
    {
        var namespaceName = kind switch
        {
            OfferKind.Card => "card",
            OfferKind.Relic => "relic",
            OfferKind.Potion => "potion",
            _ => null,
        };
        var defId = namespaceName is null ? 0 : vocab.Id(namespaceName, definition);
        var keyBody = $"{kind}|{definition}|{card}|{price}|{stock}|{purchasable}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Offer, key, keyBody);
        builder.AddShopOffer(new ShopOfferRow
        {
            EntityIdx = (ushort)draft,
            CardEntityIdx = card >= 0 ? (ushort)card : P1v3Wire.NoneEntity,
            Kind = kind,
            DefId = (ushort)defId,
            DefKnown = defId != 0 ? (byte)1 : (byte)0,
            PriceState = TriState.Value,
            Price = price,
            StockState = TriState.Value,
            Stock = stock,
            Purchasable = purchasable ? (byte)1 : (byte)0,
            TextRef = (uint)builder.Texts.Add(text),
        });
        return draft;
    }

    private static int AddNode(P1v3FrameBuilder builder, DefVocab vocab, MapNodeKind kind,
        short x, short y, short floor, bool visited, bool available)
    {
        var keyBody = $"node|{kind}|{x}|{y}|{floor}|{visited}|{available}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Node, key, keyBody);
        builder.AddMapNode(new MapNodeRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            Kind = kind,
            XState = TriState.Value,
            X = x,
            YState = TriState.Value,
            Y = y,
            FloorState = TriState.Value,
            Floor = floor,
            Visited = visited ? (byte)1 : (byte)0,
            Available = available ? (byte)1 : (byte)0,
            TextRef = (uint)builder.Texts.Add($"{kind} node"),
        });
        return draft;
    }

    private static int AddObject(P1v3FrameBuilder builder, DefVocab vocab, string name,
        string text)
    {
        var keyBody = $"object|{name}|{text}";
        var key = PublicKey(keyBody);
        var draft = builder.AddEntity(EntityKind.Other, key, keyBody);
        builder.AddObject(new ObjectRow
        {
            EntityIdx = (ushort)draft,
            PublicKey = key,
            NameRef = (uint)builder.Texts.Add(name),
            TextRef = (uint)builder.Texts.Add(text),
        });
        return draft;
    }

    private static ulong PublicKey(string canonical)
    {
        Span<byte> hash = stackalloc byte[32];
        SHA256.HashData(Encoding.UTF8.GetBytes(canonical), hash);
        var key = BinaryPrimitives.ReadUInt64LittleEndian(hash);
        return key == 0 ? 1UL : key;
    }
}
