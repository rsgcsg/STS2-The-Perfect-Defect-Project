using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;
using Xunit;

namespace DirectHost.Tests;

public sealed class P1ActionLoweringTests
{
    private static readonly DefVocab Vocab = DefVocab.Standard();

    private static string KindName(P1v3Frame frame, in ActionRow row) =>
        row.KindKnown != 0
            ? Vocab.Identifier("action", row.KindId) ?? "?"
            : frame.Texts.Text((int)row.KindRef);

    [Fact]
    public void RewardTakeSplitsIntoAlternativesPlusSkip()
    {
        var frame = ParityFixtures.CreateFrame("reward", out var builder);
        using (builder)
        {
            Assert.Equal(3, frame.Actions.Length);
            Assert.Equal(new[] { "reward.take_card", "reward.take_card", "reward.skip" },
                Enumerable.Range(0, frame.Actions.Length)
                    .Select(index => KindName(frame, frame.Actions[index])).ToArray());
            Assert.Equal(new ushort[] { 2, 2, 1 },
                Enumerable.Range(0, frame.Actions.Length)
                    .Select(index => frame.Actions[index].OperandCount).ToArray());
            var operand = 0;
            for (var action = 0; action < 2; action++)
            {
                Assert.Equal(OperandRole.Reward, frame.Operands[operand].Role);
                operand++;
                Assert.Equal(OperandRole.Card, frame.Operands[operand].Role);
                operand++;
            }
            Assert.Equal(OperandRole.Reward, frame.Operands[operand].Role);
            Assert.All(frame.Actions.ToArray(),
                row => Assert.Equal(0, row.PreviewCount));
        }
    }

    [Fact]
    public void ExplicitRewardTakeOpcodeNeverBleedsIntoSynthesizedSkip()
    {
        var frame = ParityFixtures.CreateFrame("reward_explicit_opcode", out var builder);
        using (builder)
        {
            Assert.Equal(3, frame.LoweredActions.Count);
            Assert.Equal(new[] { "reward.take_card", "reward.take_card", "reward.skip" },
                frame.LoweredActions.Select(binding => binding.ActionKind).ToArray());
            // The explicit parent opcode names the native take action, but the synthesized
            // sibling reward.skip is a distinct native action and keeps the skip opcode.
            Assert.All(frame.LoweredActions.Take(2),
                binding => Assert.Equal(NativeActionOpcode.TakeReward, binding.NativeOp.Opcode));
            Assert.Equal(NativeActionOpcode.SkipReward, frame.LoweredActions[2].NativeOp.Opcode);
            // Every split still carries the entry's handle and the ordered split ordinal.
            Assert.All(frame.LoweredActions,
                binding => Assert.Equal(frame.LoweredActions[0].NativeOp.Handle, binding.NativeOp.Handle));
            Assert.Equal(new[] { 0, 1, 2 },
                frame.LoweredActions.Select(binding => binding.NativeOp.SplitOrdinal).ToArray());
        }
    }

    [Fact]
    public void CombatPlayCardCoversTargetedUntargetedPotionAndEndTurn()
    {
        var frame = ParityFixtures.CreateFrame("combat", out var builder);
        using (builder)
        {
            Assert.Equal(8, frame.Actions.Length);
            var byKind = Enumerable.Range(0, frame.Actions.Length)
                .GroupBy(index => KindName(frame, frame.Actions[index]))
                .ToDictionary(group => group.Key, group => group.Count());
            Assert.Equal(6, byKind["combat.play_card"]);
            Assert.Equal(1, byKind["combat.use_potion"]);
            Assert.Equal(1, byKind["combat.end_turn"]);
            Assert.Equal(4, frame.Previews.Length);
            var targeted = 0;
            var untargeted = 0;
            var operandCursor = 0;
            for (var index = 0; index < frame.Actions.Length; index++)
            {
                var row = frame.Actions[index];
                if (KindName(frame, row) == "combat.play_card")
                {
                    var roles = new List<OperandRole>();
                    for (var offset = 0; offset < row.OperandCount; offset++)
                    {
                        roles.Add(frame.Operands[operandCursor + offset].Role);
                    }
                    if (roles.Contains(OperandRole.Target)) targeted++;
                    else untargeted++;
                }
                operandCursor += row.OperandCount;
            }
            Assert.Equal(3, targeted);
            Assert.Equal(3, untargeted);
        }
    }

    [Fact]
    public void RelicAndUpgradeSurfacesProduceExactNativeBindings()
    {
        var builder = new P1v3FrameBuilder
        {
            VocabVersion = Vocab.VersionToken,
            SnapshotId = 0x1111_2222_3333_4444UL,
            ControlToken = 0x5555_6666_7777_8888UL,
        };
        using (builder)
        {
            var relic = builder.AddEntity(EntityKind.Relic, 1, "relic");
            var card = builder.AddEntity(EntityKind.Card, 2, "card");
            var potion = builder.AddEntity(EntityKind.Potion, 3, "potion");
            var catalog = new NativeCatalog
            {
                Entries = new[]
                {
                    new NativeCatalogEntry
                    {
                        Kind = "relic.choose", Label = "Choose relic",
                        SubjectDraft = relic,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "relic.skip", Label = "Skip relic",
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "upgrade.choose", Label = "Upgrade card",
                        SubjectDraft = card,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "upgrade.finish", Label = "Confirm upgrade",
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "potion.discard", Label = "Discard potion",
                        SubjectDraft = potion,
                    },
                },
            };
            var binding = new ActionBinding(0x1111_2222_3333_4444UL,
                0x5555_6666_7777_8888UL);
            new P1ActionLowering(Vocab).Lower(builder, catalog, binding, binding);
            var frame = builder.Build();
            Assert.Equal(new[]
            {
                "relic.choose", "relic.skip", "upgrade.choose", "upgrade.finish",
                "potion.discard",
            }, frame.LoweredActions.Select(action => action.ActionKind).ToArray());
            Assert.Equal(OperandRole.Ref, frame.Operands[0].Role);
            Assert.Equal(OperandRole.Card, frame.Operands[1].Role);
            Assert.Equal(OperandRole.Potion, frame.Operands[2].Role);
            Assert.Equal(new ushort[] { 1, 0, 1, 0, 1 },
                frame.Actions.ToArray().Select(action => action.OperandCount).ToArray());
            Assert.All(frame.LoweredActions,
                action => Assert.Equal(NativeActionOpcode.Unknown, action.NativeOp.Opcode));
        }
    }

    [Fact]
    public void MultiTargetPreviewActionKeepsEveryTarget()
    {
        var frame = ParityFixtures.CreateFrame("preview5", out var builder);
        using (builder)
        {
            var index = Enumerable.Range(0, frame.Actions.Length)
                .Single(candidate => frame.Actions[candidate].PreviewCount == 5);
            var row = frame.Actions[index];
            Assert.Equal(6, row.OperandCount);
            var operandCursor = 0;
            for (var prior = 0; prior < index; prior++)
            {
                operandCursor += frame.Actions[prior].OperandCount;
            }
            var targets = new List<ushort>();
            for (var offset = 0; offset < row.OperandCount; offset++)
            {
                var operand = frame.Operands[operandCursor + offset];
                if (operand.Role == OperandRole.Target)
                {
                    targets.Add(operand.EntityIdx);
                }
            }
            Assert.Equal(5, targets.Count);
            Assert.Equal(5, targets.Distinct().Count());
            var previewCursor = 0;
            for (var prior = 0; prior < index; prior++)
            {
                previewCursor += frame.Actions[prior].PreviewCount;
            }
            for (var offset = 0; offset < 5; offset++)
            {
                var preview = frame.Previews[previewCursor + offset];
                Assert.Equal(index, preview.ActionIdx);
                Assert.Equal(8f, preview.Damage);
                Assert.Equal(TriState.Value, preview.DamageState);
            }
        }
    }

    [Fact]
    public void ShopPurgeAndLeaveKeepVariableOperands()
    {
        var frame = ParityFixtures.CreateFrame("shop", out var builder);
        using (builder)
        {
            var kinds = Enumerable.Range(0, frame.Actions.Length)
                .Select(index => KindName(frame, frame.Actions[index])).ToArray();
            Assert.Equal(new[] { "shop.buy", "shop.buy", "shop.purge", "shop.leave" },
                kinds);
            Assert.Equal(2, frame.Actions[0].OperandCount); // offer + visible card
            Assert.Equal(1, frame.Actions[1].OperandCount);
            Assert.Equal(1, frame.Actions[2].OperandCount);
            Assert.Equal(0, frame.Actions[3].OperandCount);
            Assert.Equal(OperandRole.Offer, frame.Operands[0].Role);
            Assert.Equal(OperandRole.Card, frame.Operands[1].Role);
        }
    }

    [Fact]
    public void MapMoveUsesNodeOperands()
    {
        var frame = ParityFixtures.CreateFrame("map", out var builder);
        using (builder)
        {
            Assert.Equal(2, frame.Actions.Length);
            foreach (var row in frame.Actions)
            {
                Assert.Equal("map.move", KindName(frame, row));
                Assert.Equal(1, row.OperandCount);
            }
            Assert.All(frame.Operands.ToArray(),
                operand => Assert.Equal(OperandRole.Node, operand.Role));
        }
    }

    [Fact]
    public void DeckBundleSphereAndAbandonSurfacesKeepTheirExactOperands()
    {
        var builder = new P1v3FrameBuilder
        {
            VocabVersion = Vocab.VersionToken,
            SnapshotId = 0x1111_2222_3333_4444UL,
            ControlToken = 0x5555_6666_7777_8888UL,
        };
        using (builder)
        {
            var card = builder.AddEntity(EntityKind.Card, 1, "card");
            var otherCard = builder.AddEntity(EntityKind.Card, 2, "card2");
            var bundle = builder.AddEntity(EntityKind.Other, 3, "bundle");
            var cell = builder.AddEntity(EntityKind.Other, 4, "cell");
            var control = builder.AddEntity(EntityKind.Other, 5, "control");
            var catalog = new NativeCatalog
            {
                Entries = new[]
                {
                    new NativeCatalogEntry
                    {
                        Kind = "deck.select_card", Label = "Select deck card",
                        SubjectDraft = card, NativeOpcode = NativeActionOpcode.SelectPick,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "deck.deselect_card", Label = "Deselect deck card",
                        SubjectDraft = otherCard,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "deck.confirm", Label = "Confirm deck selection",
                        NativeOpcode = NativeActionOpcode.SelectConfirm,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "upgrade.confirm", Label = "Confirm upgrade",
                        NativeOpcode = NativeActionOpcode.SelectConfirm,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "bundle.select", Label = "Select bundle",
                        SubjectDraft = bundle,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "bundle.preview", Label = "Preview bundle",
                        SubjectDraft = bundle,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "crystal_sphere.click", Label = "Small (1,2)",
                        SubjectDraft = cell,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "run.abandon", Label = "Confirm abandon",
                        SubjectDraft = control,
                    },
                    new NativeCatalogEntry
                    {
                        Kind = "run.abandon_cancel", Label = "Cancel abandon",
                        SubjectDraft = control,
                    },
                },
            };
            var binding = new ActionBinding(0x1111_2222_3333_4444UL,
                0x5555_6666_7777_8888UL);
            new P1ActionLowering(Vocab).Lower(builder, catalog, binding, binding);
            var frame = builder.Build();
            Assert.Equal(new[]
            {
                "deck.select_card", "deck.deselect_card", "deck.confirm",
                "upgrade.confirm", "bundle.select", "bundle.preview",
                "crystal_sphere.click", "run.abandon", "run.abandon_cancel",
            }, frame.LoweredActions.Select(action => action.ActionKind).ToArray());
            Assert.Equal(new ushort[] { 1, 1, 0, 0, 1, 1, 1, 1, 1 },
                frame.Actions.ToArray().Select(action => action.OperandCount).ToArray());
            Assert.Equal(OperandRole.Card, frame.Operands[0].Role);
            Assert.Equal(OperandRole.Card, frame.Operands[1].Role);
            Assert.Equal(OperandRole.Offer, frame.Operands[2].Role);
            Assert.Equal(OperandRole.Offer, frame.Operands[3].Role);
            Assert.Equal(OperandRole.Ref, frame.Operands[4].Role);
            Assert.Equal(OperandRole.Ref, frame.Operands[5].Role);
            Assert.Equal(OperandRole.Ref, frame.Operands[6].Role);
            Assert.Equal(NativeActionOpcode.SelectPick,
                frame.LoweredActions[0].NativeOp.Opcode);
            Assert.Equal(NativeActionOpcode.SelectConfirm,
                frame.LoweredActions[2].NativeOp.Opcode);
            Assert.Equal(NativeActionOpcode.SelectConfirm,
                frame.LoweredActions[3].NativeOp.Opcode);
            Assert.All(frame.LoweredActions,
                action => Assert.Equal(0, action.NativeOp.SplitOrdinal));
        }
    }

    [Fact]
    public void UnknownActionKindKeepsTextFallbackAndMappedFalse()
    {
        var frame = ParityFixtures.CreateFrame("unknown", out var builder);
        using (builder)
        {
            var unknown = Enumerable.Range(0, frame.Actions.Length)
                .Select(index => frame.Actions[index])
                .Single(row => row.KindKnown == 0);
            Assert.Equal(0, unknown.KindId);
            Assert.Equal(0, unknown.Mapped);
            Assert.Equal("combat.future_action", frame.Texts.Text((int)unknown.KindRef));
            Assert.True(unknown.LabelRef != 0);
        }
    }

    [Fact]
    public void SnapshotMismatchRefusesBeforeWritingAnyAction()
    {
        using var builder = new P1v3FrameBuilder();
        var catalog = new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry { Kind = "combat.end_turn", Label = "End Turn" },
            },
        };
        var lowering = new P1ActionLowering(Vocab);
        var error = Assert.Throws<P1ActionLoweringException>(() =>
            lowering.Lower(builder, catalog, new ActionBinding(1, 2), new ActionBinding(9, 2)));
        Assert.Equal("snapshot_mismatch", error.Code);
        Assert.Equal(0, builder.ActionCount);
    }

    [Fact]
    public void ControlTokenMismatchRefusesBeforeWritingAnyAction()
    {
        using var builder = new P1v3FrameBuilder();
        var catalog = new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry { Kind = "combat.end_turn", Label = "End Turn" },
            },
        };
        var lowering = new P1ActionLowering(Vocab);
        var error = Assert.Throws<P1ActionLoweringException>(() =>
            lowering.Lower(builder, catalog, new ActionBinding(1, 2), new ActionBinding(1, 3)));
        Assert.Equal("control_token_mismatch", error.Code);
        Assert.Equal(0, builder.ActionCount);
    }

    [Fact]
    public void NonFinitePreviewRefusesTheWholeCatalog()
    {
        using var builder = new P1v3FrameBuilder();
        var catalog = new NativeCatalog
        {
            Entries = new[]
            {
                new NativeCatalogEntry
                {
                    Kind = "combat.play_card",
                    Label = "Bad",
                    Previews = new[] { new NativePreview(-1, TriState.Value,
                        float.NaN, TriState.Missing, 0f, 0) },
                },
            },
        };
        var lowering = new P1ActionLowering(Vocab);
        var error = Assert.Throws<P1ActionLoweringException>(() =>
            lowering.Lower(builder, catalog, new ActionBinding(1, 2), new ActionBinding(1, 2)));
        Assert.Equal("preview_non_finite", error.Code);
    }

    [Fact]
    public void RewardDeclineGroupLowersWithOptionOperandAndSkipOpcode()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        string? fixture = null;
        while (dir is not null)
        {
            var candidate = Path.Combine(dir.FullName, "components", "direct-host",
                "fixtures", "p1v3_vocab_sts2_v01110.json");
            if (File.Exists(candidate))
            {
                fixture = candidate;
                break;
            }
            dir = dir.Parent;
        }
        Assert.NotNull(fixture);
        var sts2Vocab = DefVocab.LoadJson(File.ReadAllBytes(fixture!));
        var builder = new P1v3FrameBuilder
        {
            VocabVersion = sts2Vocab.VersionToken,
            SnapshotId = 0x1111_2222_3333_4444UL,
            ControlToken = 0x5555_6666_7777_8888UL,
        };
        using (builder)
        {
            var opt = builder.AddEntity(EntityKind.Option, 10, "decline");
            var catalog = new NativeCatalog
            {
                Entries = new[]
                {
                    new NativeCatalogEntry
                    {
                        Kind = "reward.decline_group",
                        Label = "Decline Card Reward",
                        SubjectDraft = opt,
                        NativeHandle = 777UL,
                    },
                },
            };
            var binding = new ActionBinding(0x1111_2222_3333_4444UL, 0x5555_6666_7777_8888UL);
            new P1ActionLowering(sts2Vocab).Lower(builder, catalog, binding, binding);
            var frame = builder.Build();
            var lowered = Assert.Single(frame.LoweredActions);
            Assert.Equal("reward.decline_group", lowered.ActionKind);
            Assert.Equal(NativeActionOpcode.SkipReward, lowered.NativeOp.Opcode);
            Assert.Equal(777UL, lowered.NativeOp.Handle);
            Assert.Equal(1, frame.Actions[0].KindKnown);
            Assert.Equal(sts2Vocab.Id("action", "reward.decline_group"), frame.Actions[0].KindId);
            Assert.Equal(1, frame.Actions[0].OperandCount);
            Assert.Equal(OperandRole.Option, frame.Operands[0].Role);
        }
    }
}
