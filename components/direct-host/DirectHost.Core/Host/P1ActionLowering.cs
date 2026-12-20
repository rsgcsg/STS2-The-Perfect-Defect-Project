using DirectHost.Core.P1v3;

namespace DirectHost.Core.Host;

/// <summary>
/// Projects a native catalog into the P1v3 action catalog.  The lowering is
/// one-to-many where the native game exposes a compound choice (reward take,
/// multi-target card, shop/event/select/map surfaces); every emitted action is
/// an executable P1 action with variable-length (role, entity_ref) operands and
/// complete per-target preview rows (never capped).
///
/// The old Node Host remains the golden parity oracle; this lowering is
/// deliberately small and fail-closed: snapshot/control binding mismatch,
/// missing visible operands or a non-finite preview refuses the whole frame.
/// </summary>
public sealed class P1ActionLowering
{
    private readonly DefVocab _vocab;
    private ulong _snapshotId;
    private ulong _controlToken;
    private int _entryOrdinal;
    private int _splitOrdinal;

    public P1ActionLowering(DefVocab vocab) => _vocab = vocab;

    public void Lower(P1v3FrameBuilder builder, NativeCatalog catalog, ActionBinding binding,
        ActionBinding expected)
    {
        ArgumentNullException.ThrowIfNull(builder);
        ArgumentNullException.ThrowIfNull(catalog);
        binding.Validate();
        expected.Validate();
        if (binding.SnapshotId != expected.SnapshotId)
        {
            throw new P1ActionLoweringException("snapshot_mismatch",
                $"frame snapshot {binding.SnapshotId} != expected {expected.SnapshotId}");
        }
        if (binding.ControlToken != expected.ControlToken)
        {
            throw new P1ActionLoweringException("control_token_mismatch",
                $"frame control token {binding.ControlToken} != expected {expected.ControlToken}");
        }
        _snapshotId = binding.SnapshotId;
        _controlToken = binding.ControlToken;
        for (var index = 0; index < catalog.Entries.Count; index++)
        {
            var entry = catalog.Entries[index];
            if (entry is null)
            {
                throw new P1ActionLoweringException("catalog_null", "catalog entry is null");
            }
            _entryOrdinal = index;
            _splitOrdinal = 0;
            LowerEntry(builder, entry);
        }
    }

    private void LowerEntry(P1v3FrameBuilder builder, NativeCatalogEntry entry)
    {
        if (string.IsNullOrEmpty(entry.Kind))
        {
            throw new P1ActionLoweringException("catalog_kind_missing",
                "catalog entry has no kind");
        }
        switch (entry.Kind)
        {
            case "combat.play_card":
            {
                var targets = TargetsOf(entry);
                if (targets.Count == 0)
                {
                    Emit(builder, entry, "combat.play_card", entry.SubjectDraft,
                        OperandRole.Card, Array.Empty<int>(), entry.Previews);
                    return;
                }
                if (entry.MultiTarget)
                {
                    Emit(builder, entry, "combat.play_card", entry.SubjectDraft,
                        OperandRole.Card, targets, entry.Previews);
                    return;
                }
                for (var index = 0; index < targets.Count; index++)
                {
                    Emit(builder, entry, "combat.play_card", entry.SubjectDraft,
                        OperandRole.Card, new[] { targets[index] },
                        PreviewsFor(entry, targets[index], index));
                }
                return;
            }
            case "combat.use_potion":
            case "potion.use":
            {
                var targets = TargetsOf(entry);
                var previews = entry.Previews;
                if (targets.Count == 0)
                {
                    Emit(builder, entry, "combat.use_potion", entry.SubjectDraft,
                        OperandRole.Potion, Array.Empty<int>(), previews);
                    return;
                }
                for (var index = 0; index < targets.Count; index++)
                {
                    Emit(builder, entry, "combat.use_potion", entry.SubjectDraft,
                        OperandRole.Potion, new[] { targets[index] },
                        PreviewsFor(entry, targets[index], index));
                }
                return;
            }
            case "potion.discard":
                Emit(builder, entry, "potion.discard", entry.SubjectDraft,
                    OperandRole.Potion, Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "combat.end_turn":
                Emit(builder, entry, "combat.end_turn", -1, OperandRole.Subject,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "reward.take":
            case "reward.take_card":
            {
                var alternatives = TargetsOf(entry);
                if (alternatives.Count == 0)
                {
                    alternatives = entry.SubjectDraft >= 0
                        ? new List<int> { entry.SubjectDraft }
                        : new List<int>();
                }
                foreach (var card in alternatives)
                {
                    Emit(builder, entry, "reward.take_card", entry.SubjectDraft,
                        OperandRole.Reward, new[] { card }, entry.Previews,
                        targetRole: OperandRole.Card);
                }
                Emit(builder, entry, "reward.skip", entry.SubjectDraft,
                    OperandRole.Reward, Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            }
            case "reward.decline_group":
                Emit(builder, entry, "reward.decline_group", entry.SubjectDraft,
                    OperandRole.Option, Array.Empty<int>(), entry.Previews);
                return;
            case "shop.buy":
                Emit(builder, entry, "shop.buy", entry.SubjectDraft, OperandRole.Offer,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "shop.purge":
                Emit(builder, entry, "shop.purge", entry.SubjectDraft, OperandRole.Offer,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "shop.leave":
                Emit(builder, entry, "shop.leave", -1, OperandRole.Subject,
                    Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "event.choose":
            {
                var options = TargetsOf(entry);
                if (options.Count == 0)
                {
                    Emit(builder, entry, "event.choose", entry.SubjectDraft,
                        OperandRole.Option, Array.Empty<int>(), entry.Previews);
                    return;
                }
                foreach (var option in options)
                {
                    Emit(builder, entry, "event.choose", entry.SubjectDraft,
                        OperandRole.Option, new[] { option }, entry.Previews);
                }
                return;
            }
            case "event.continue":
                Emit(builder, entry, "event.continue", entry.SubjectDraft,
                    OperandRole.Option, Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "select.pick":
            case "selector.select":
            {
                var candidates = TargetsOf(entry);
                if (candidates.Count == 0)
                {
                    candidates = entry.SubjectDraft >= 0
                        ? new List<int> { entry.SubjectDraft }
                        : new List<int>();
                }
                foreach (var candidate in candidates)
                {
                    Emit(builder, entry, "select.pick", candidate, OperandRole.Card,
                        Array.Empty<int>(), entry.Previews);
                }
                return;
            }
            case "select.confirm":
            case "selector.finish":
                Emit(builder, entry, "select.confirm", -1, OperandRole.Subject,
                    Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "select.skip":
                Emit(builder, entry, "select.skip", -1, OperandRole.Subject,
                    Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "relic.choose":
                Emit(builder, entry, "relic.choose", entry.SubjectDraft,
                    OperandRole.Ref, Array.Empty<int>(), entry.Previews);
                return;
            case "relic.skip":
                Emit(builder, entry, "relic.skip", -1, OperandRole.Subject,
                    Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "upgrade.choose":
                Emit(builder, entry, "upgrade.choose", entry.SubjectDraft,
                    OperandRole.Card, Array.Empty<int>(), entry.Previews);
                return;
            case "upgrade.finish":
            case "upgrade.confirm":
                Emit(builder, entry, entry.Kind, -1, OperandRole.Subject,
                    Array.Empty<int>(), Array.Empty<NativePreview>());
                return;
            case "select.deselect":
            case "deck.select_card":
            case "deck.deselect_card":
                Emit(builder, entry, entry.Kind, entry.SubjectDraft, OperandRole.Card,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "deck.preview":
            case "deck.confirm":
            case "deck.cancel":
            case "deck.cancel_preview":
            case "deck.toggle_view":
            case "upgrade.deselect":
            case "upgrade.cancel":
            case "upgrade.cancel_preview":
            case "upgrade.toggle_view":
                Emit(builder, entry, entry.Kind, -1, OperandRole.Subject,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "bundle.select":
            case "bundle.preview":
            case "bundle.confirm":
            case "bundle.cancel_preview":
                Emit(builder, entry, entry.Kind, entry.SubjectDraft, OperandRole.Offer,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "crystal_sphere.click":
            case "run.abandon":
            case "run.abandon_cancel":
                Emit(builder, entry, entry.Kind, entry.SubjectDraft, OperandRole.Ref,
                    Array.Empty<int>(), entry.Previews);
                return;
            case "map.move":
            case "map.choose":
            {
                var nodes = TargetsOf(entry);
                if (nodes.Count == 0)
                {
                    nodes = entry.SubjectDraft >= 0
                        ? new List<int> { entry.SubjectDraft }
                        : new List<int>();
                }
                foreach (var node in nodes)
                {
                    Emit(builder, entry, "map.move", node, OperandRole.Node,
                        Array.Empty<int>(), entry.Previews);
                }
                return;
            }
            default:
                EmitUnknown(builder, entry);
                return;
        }
    }

    private void EmitUnknown(P1v3FrameBuilder builder, NativeCatalogEntry entry)
    {
        var kindId = _vocab.Id("action", entry.Kind);
        var operands = new List<(OperandRole Role, int Draft)>();
        if (entry.SubjectDraft >= 0)
        {
            operands.Add((OperandRole.Ref, entry.SubjectDraft));
        }
        var targets = TargetsOf(entry);
        foreach (var target in targets)
        {
            operands.Add((OperandRole.Target, target));
        }
        AddAction(builder, entry, entry.Kind, kindId, kindId != 0, entry.Mapped,
            operands, entry.Previews.Select(preview => preview).ToArray(),
            entry.SubjectDraft, targets);
    }

    private void Emit(P1v3FrameBuilder builder, NativeCatalogEntry entry, string kind,
        int subject, OperandRole subjectRole, IReadOnlyList<int> targets,
        IReadOnlyList<NativePreview> previews, OperandRole? attachedRole = null,
        OperandRole targetRole = OperandRole.Target)
    {
        var kindId = _vocab.Id("action", kind);
        var operands = new List<(OperandRole Role, int Draft)>();
        if (subject >= 0 && subjectRole != OperandRole.Subject)
        {
            operands.Add((subjectRole, subject));
        }
        else if (subject >= 0)
        {
            operands.Add((OperandRole.Subject, subject));
        }
        if (entry.AttachedDraft >= 0)
        {
            operands.Add((attachedRole ?? entry.AttachedRole, entry.AttachedDraft));
        }
        foreach (var target in targets)
        {
            operands.Add((targetRole, target));
        }
        var rows = new List<NativePreview>(previews.Count);
        for (var index = 0; index < previews.Count; index++)
        {
            var preview = previews[index];
            if (!float.IsFinite(preview.Damage) || !float.IsFinite(preview.Block))
            {
                throw new P1ActionLoweringException("preview_non_finite",
                    $"preview {index} for {kind} is not finite");
            }
            if ((byte)preview.DamageState > (byte)TriState.Value ||
                (byte)preview.BlockState > (byte)TriState.Value)
            {
                throw new P1ActionLoweringException("preview_tristate",
                    $"preview {index} for {kind} has an invalid tri-state");
            }
            rows.Add(preview);
        }
        AddAction(builder, entry, kind, kindId, kindId != 0, entry.Mapped, operands, rows,
            subject, targets);
    }

    private void AddAction(P1v3FrameBuilder builder, NativeCatalogEntry entry, string kind,
        int kindId, bool known, bool mapped, List<(OperandRole Role, int Draft)> operands,
        IReadOnlyList<NativePreview> previews, int nativeSubject,
        IReadOnlyList<int> nativeTargets)
    {
        var actionIndex = builder.ActionCount;
        if (actionIndex > ushort.MaxValue)
        {
            throw new P1ActionLoweringException("action_overflow", "action catalog exceeds u16");
        }
        var labelRef = builder.Texts.Add(entry.Label);
        var kindRef = known ? 0u : (uint)builder.Texts.Add(kind);
        var extraRef = string.IsNullOrEmpty(entry.ExtraJson)
            ? 0u
            : (uint)builder.Texts.Add(entry.ExtraJson);
        builder.AddAction(new ActionRow
        {
            KindId = (ushort)kindId,
            KindKnown = known ? (byte)1 : (byte)0,
            Mapped = mapped ? (byte)1 : (byte)0,
            LabelRef = (uint)labelRef,
            KindRef = kindRef,
            OperandCount = checked((ushort)operands.Count),
            PreviewCount = checked((ushort)previews.Count),
            ExtraRef = extraRef,
        });
        var bindingOperands = new LoweredActionOperand[operands.Count];
        for (var index = 0; index < operands.Count; index++)
        {
            var (role, draft) = operands[index];
            if (draft < 0)
            {
                throw new P1ActionLoweringException("catalog_operand_missing",
                    $"action {kind} has a missing operand");
            }
            builder.AddOperand(new OperandRow
            {
                Role = role,
                EntityIdx = checked((ushort)draft),
            });
            bindingOperands[index] = new LoweredActionOperand(role, checked((ushort)draft));
        }
        foreach (var preview in previews)
        {
            builder.AddPreview(new PreviewRow
            {
                ActionIdx = checked((ushort)actionIndex),
                TargetEntityIdx = preview.TargetDraft < 0
                    ? P1v3Wire.NoneEntity
                    : checked((ushort)preview.TargetDraft),
                DamageState = preview.DamageState,
                Damage = preview.Damage,
                BlockState = preview.BlockState,
                Block = preview.Block,
                Flags = preview.Flags,
            });
        }

        // An explicit native opcode names the catalog entry's own native action.  A
        // one-to-many lowering may synthesize a distinct sibling kind (reward.take ->
        // reward.skip); that sibling must derive its opcode from its own kind and can
        // never inherit the parent's explicit opcode.  Normalized spellings of the
        // entry's own kind (potion.use -> combat.use_potion) remain the primary action.
        var opcode = entry.NativeOpcode != NativeActionOpcode.Unknown
            && IsPrimaryKind(entry.Kind, kind)
            ? entry.NativeOpcode
            : OpcodeFor(kind);
        var handle = entry.NativeHandle != 0
            ? entry.NativeHandle
            : (ulong)(_entryOrdinal + 1);
        var nativeOp = new NativeActionOp(opcode, handle, _splitOrdinal++, nativeSubject,
            entry.AttachedDraft, nativeTargets);
        builder.AddLoweredAction(new LoweredActionBinding((ushort)actionIndex, nativeOp,
            _snapshotId, _controlToken, kind, bindingOperands));
    }

    /// <summary>True when <paramref name="kind"/> is the entry's own action kind (or its
    /// normalized P1 spelling), never a synthesized sibling alternative.</summary>
    private static bool IsPrimaryKind(string entryKind, string kind) =>
        string.Equals(entryKind, kind, StringComparison.Ordinal)
        || entryKind switch
        {
            "potion.use" => kind == "combat.use_potion",
            "reward.take" => kind == "reward.take_card",
            "selector.select" => kind == "select.pick",
            "selector.finish" => kind == "select.confirm",
            "map.choose" => kind == "map.move",
            _ => false,
        };

    private static NativeActionOpcode OpcodeFor(string kind) => kind switch
    {
        "combat.play_card" => NativeActionOpcode.PlayCard,
        "combat.use_potion" => NativeActionOpcode.UsePotion,
        "combat.end_turn" => NativeActionOpcode.EndTurn,
        "reward.take_card" => NativeActionOpcode.TakeReward,
        "reward.skip" => NativeActionOpcode.SkipReward,
        "reward.decline_group" => NativeActionOpcode.SkipReward,
        "shop.buy" => NativeActionOpcode.ShopBuy,
        "shop.purge" => NativeActionOpcode.ShopPurge,
        "shop.leave" => NativeActionOpcode.ShopLeave,
        "event.choose" => NativeActionOpcode.EventChoose,
        "event.continue" => NativeActionOpcode.EventContinue,
        "select.pick" => NativeActionOpcode.SelectPick,
        "select.confirm" => NativeActionOpcode.SelectConfirm,
        "select.skip" => NativeActionOpcode.SelectSkip,
        "map.move" => NativeActionOpcode.MapMove,
        _ => NativeActionOpcode.Unknown,
    };

    private static List<int> TargetsOf(NativeCatalogEntry entry)
    {
        var targets = new List<int>();
        if (entry.TargetDrafts.Count != 0)
        {
            targets.AddRange(entry.TargetDrafts);
        }
        else if (entry.TargetDraft >= 0)
        {
            targets.Add(entry.TargetDraft);
        }
        return targets;
    }

    private static IReadOnlyList<NativePreview> PreviewsFor(NativeCatalogEntry entry,
        int target, int index)
    {
        foreach (var preview in entry.Previews)
        {
            if (preview.TargetDraft == target)
            {
                return new[] { preview };
            }
        }
        if (index < entry.Previews.Count && entry.Previews.Count == entry.TargetDrafts.Count)
        {
            return new[] { entry.Previews[index] };
        }
        return Array.Empty<NativePreview>();
    }
}
