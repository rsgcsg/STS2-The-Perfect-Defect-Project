using DirectHost.Core.Host;

namespace DirectHost.Core.P1v3;

internal struct EntityMeta
{
    public EntityKind Kind;
    public ulong PublicKey;
    public string CanonicalTag;
}

internal struct ViewDraft
{
    public int EntityDraft;
    public ViewRole Role;
    public int Sequence;
    public int Position;
}

/// <summary>
/// Builds one public decision frame.  Entity refs are draft ids (insertion
/// order); <see cref="Build"/> canonically orders entities by public content and
/// remaps every ref.  A shuffled hidden draw pile therefore cannot change the
/// entity table, card rows, view ranks or text table.
///
/// The builder may allocate on first use (strings, pooled growth); the encoder
/// itself is allocation-free after warmup.  Frames are consumed by exactly one
/// <see cref="P1v3WireWriter"/> and stay valid while the builder is alive.
/// </summary>
public sealed class P1v3FrameBuilder : IDisposable
{
    private readonly PooledList<EntityRow> _entities = new(32);
    private readonly PooledList<EntityMeta> _meta = new(32);
    private readonly PooledList<CardRow> _cards = new(32);
    private readonly PooledList<ViewDraft> _viewDrafts = new(32);
    private readonly PooledList<ViewRow> _views = new(32);
    private readonly PooledList<SceneRow> _scene = new(1);
    private readonly PooledList<CombatRow> _combat = new(1);
    private readonly PooledList<EnemyRow> _enemies = new(8);
    private readonly PooledList<StatusRow> _statuses = new(8);
    private readonly PooledList<OrbRow> _orbs = new(4);
    private readonly PooledList<CompanionRow> _companions = new(2);
    private readonly PooledList<PlayerRow> _players = new(1);
    private readonly PooledList<RelicRow> _relics = new(8);
    private readonly PooledList<PotionRow> _potions = new(4);
    private readonly PooledList<RunRow> _run = new(1);
    private readonly PooledList<RunBossRow> _runBosses = new(4);
    private readonly PooledList<ShopRow> _shop = new(1);
    private readonly PooledList<ShopOfferRow> _shopOffers = new(8);
    private readonly PooledList<EventRow> _event = new(1);
    private readonly PooledList<EventOptionRow> _eventOptions = new(4);
    private readonly PooledList<SelectRow> _select = new(1);
    private readonly PooledList<SelectCandidateRow> _selectCandidates = new(8);
    private readonly PooledList<MapRow> _map = new(1);
    private readonly PooledList<MapNodeRow> _mapNodes = new(16);
    private readonly PooledList<MapEdgeRow> _mapEdges = new(24);
    private readonly PooledList<TargetRow> _targets = new(16);
    private readonly PooledList<ActionRow> _actions = new(16);
    private readonly PooledList<OperandRow> _operands = new(16);
    private readonly PooledList<PreviewRow> _previews = new(16);
    private readonly PooledList<ExtensionRow> _extensions = new(4);
    private readonly PooledList<ObjectRow> _objects = new(4);
    private readonly List<LoweredActionBinding> _loweredActions = new(16);
    private bool _built;

    public TextInterner Texts { get; } = new();

    public ulong VocabVersion { get; set; }

    /// <summary>
    /// Snapshot/control identity the frame is built against.  The host session
    /// sets these before asking the bridge to fill the frame; every lowered
    /// action binding inherits them.
    /// </summary>
    public ulong SnapshotId { get; set; }
    public ulong ControlToken { get; set; }

    public int EntityCount => _meta.Count;

    public int ActionCount => _actions.Count;

    public int AddEntity(EntityKind kind, ulong publicKey, string canonicalTag)
    {
        if (_built)
        {
            throw new InvalidOperationException("frame is already built");
        }
        if (_meta.Count >= P1v3Wire.MaxRows)
        {
            throw new P1v3WireException("wire_bounds", "entity table exceeds u16");
        }
        var draft = _meta.Count;
        _meta.Add(new EntityMeta
        {
            Kind = kind,
            PublicKey = publicKey,
            CanonicalTag = canonicalTag ?? string.Empty,
        });
        _entities.Add(new EntityRow { Kind = kind });
        return draft;
    }

    public void AddCard(in CardRow row) => Add(_cards, row);
    public void AddScene(in SceneRow row) => AddSingle(_scene, row, "scene");
    public void AddCombat(in CombatRow row) => AddSingle(_combat, row, "combat");
    public void AddEnemy(in EnemyRow row) => Add(_enemies, row);
    public void AddStatus(in StatusRow row) => Add(_statuses, row);
    public void AddOrb(in OrbRow row) => Add(_orbs, row);
    public void AddCompanion(in CompanionRow row) => Add(_companions, row);
    public void AddPlayer(in PlayerRow row) => AddSingle(_players, row, "player");
    public void AddRelic(in RelicRow row) => Add(_relics, row);
    public void AddPotion(in PotionRow row) => Add(_potions, row);
    public void AddRun(in RunRow row) => AddSingle(_run, row, "run");
    public void AddRunBoss(in RunBossRow row) => Add(_runBosses, row);
    public void AddShop(in ShopRow row) => AddSingle(_shop, row, "shop");
    public void AddShopOffer(in ShopOfferRow row) => Add(_shopOffers, row);
    public void AddEvent(in EventRow row) => AddSingle(_event, row, "event");
    public void AddEventOption(in EventOptionRow row) => Add(_eventOptions, row);
    public void AddSelect(in SelectRow row) => AddSingle(_select, row, "select");
    public void AddSelectCandidate(in SelectCandidateRow row) => Add(_selectCandidates, row);
    public void AddMap(in MapRow row) => AddSingle(_map, row, "map");
    public void AddMapNode(in MapNodeRow row) => Add(_mapNodes, row);
    public void AddMapEdge(in MapEdgeRow row) => Add(_mapEdges, row);
    public void AddTarget(in TargetRow row) => Add(_targets, row);
    public void AddAction(in ActionRow row) => Add(_actions, row);
    public void AddOperand(in OperandRow row) => Add(_operands, row);
    public void AddPreview(in PreviewRow row) => Add(_previews, row);
    public void AddExtension(in ExtensionRow row) => Add(_extensions, row);
    public void AddObject(in ObjectRow row) => Add(_objects, row);

    /// <summary>
    /// Record the exact native binding for the action that was just appended.
    /// Every action row must have one binding before the frame can be built.
    /// </summary>
    public void AddLoweredAction(LoweredActionBinding binding)
    {
        ArgumentNullException.ThrowIfNull(binding);
        if (_built)
        {
            throw new InvalidOperationException("frame is already built");
        }
        if (binding.ActionIndex != _actions.Count - 1)
        {
            throw new InvalidOperationException(
                $"binding action {binding.ActionIndex} does not match appended action " +
                $"{_actions.Count - 1}");
        }
        _loweredActions.Add(binding);
    }

    public void AddView(ViewRole role, int entityDraft, int sequence, int position = 0)
    {
        if (_built)
        {
            throw new InvalidOperationException("frame is already built");
        }
        _viewDrafts.Add(new ViewDraft
        {
            Role = role,
            EntityDraft = entityDraft,
            Sequence = sequence,
            Position = position,
        });
    }

    private void Add<T>(PooledList<T> list, in T row) where T : struct
    {
        if (_built)
        {
            throw new InvalidOperationException("frame is already built");
        }
        list.Add(row);
    }

    private void AddSingle<T>(PooledList<T> list, in T row, string table) where T : struct
    {
        if (list.Count != 0)
        {
            throw new P1v3WireException("wire_bounds", $"{table} is a single-row surface");
        }
        Add(list, row);
    }

    public P1v3Frame Build()
    {
        if (_built)
        {
            throw new InvalidOperationException("frame is already built");
        }
        var count = _meta.Count;
        if (count > P1v3Wire.MaxRows)
        {
            throw new P1v3WireException("wire_bounds", "entity table exceeds u16");
        }

        var order = new int[count];
        for (var index = 0; index < count; index++)
        {
            order[index] = index;
        }
        Array.Sort(order, (left, right) =>
            CompareEntities(_meta[left], _meta[right], left, right));

        var remap = new ushort[count];
        var sortedEntities = new EntityRow[count];
        for (var final = 0; final < count; final++)
        {
            var draft = order[final];
            remap[draft] = (ushort)final;
            sortedEntities[final] = _entities[draft];
        }
        sortedEntities.AsSpan().CopyTo(_entities.Items);

        RemapCards(remap);
        RemapViews(remap);
        RemapEnemies(remap);
        RemapStatuses(remap);
        RemapOrbs(remap);
        RemapCompanions(remap);
        RemapPlayers(remap);
        RemapRelics(remap);
        RemapPotions(remap);
        RemapShopOffers(remap);
        RemapEventOptions(remap);
        RemapSelectCandidates(remap);
        RemapMap(remap);
        RemapMapNodes(remap);
        RemapMapEdges(remap);
        RemapTargets(remap);
        RemapOperands(remap);
        RemapPreviews(remap);
        RemapExtensions(remap);
        RemapObjects(remap);
        RemapLoweredActions(remap);

        _cards.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _enemies.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _orbs.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _companions.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _relics.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _potions.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _shopOffers.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _eventOptions.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _mapNodes.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _statuses.Items.Sort(static (left, right) =>
        {
            var byOwner = left.OwnerEntityIdx.CompareTo(right.OwnerEntityIdx);
            if (byOwner != 0) return byOwner;
            var byDefinition = left.DefId.CompareTo(right.DefId);
            if (byDefinition != 0) return byDefinition;
            var byState = left.StacksState.CompareTo(right.StacksState);
            if (byState != 0) return byState;
            var byStacks = left.Stacks.CompareTo(right.Stacks);
            if (byStacks != 0) return byStacks;
            return left.TextRef.CompareTo(right.TextRef);
        });
        _selectCandidates.Items.Sort(static (left, right) =>
            left.OrderIndex.CompareTo(right.OrderIndex));
        _targets.Items.Sort(static (left, right) =>
        {
            var byOwner = left.OwnerEntityIdx.CompareTo(right.OwnerEntityIdx);
            if (byOwner != 0) return byOwner;
            var byTarget = left.TargetEntityIdx.CompareTo(right.TargetEntityIdx);
            return byTarget != 0 ? byTarget : left.Flags.CompareTo(right.Flags);
        });
        _mapEdges.Items.Sort(static (left, right) =>
        {
            var byFrom = left.FromEntityIdx.CompareTo(right.FromEntityIdx);
            if (byFrom != 0) return byFrom;
            var byTo = left.ToEntityIdx.CompareTo(right.ToEntityIdx);
            return byTo != 0 ? byTo : left.Kind.CompareTo(right.Kind);
        });
        _objects.Items.Sort(static (left, right) => left.EntityIdx.CompareTo(right.EntityIdx));
        _extensions.Items.Sort(static (left, right) =>
        {
            var byOwner = left.OwnerEntityIdx.CompareTo(right.OwnerEntityIdx);
            if (byOwner != 0) return byOwner;
            var byField = left.FieldId.CompareTo(right.FieldId);
            if (byField != 0) return byField;
            var byRef = left.FieldRef.CompareTo(right.FieldRef);
            if (byRef != 0) return byRef;
            var byType = left.DType.CompareTo(right.DType);
            return byType != 0 ? byType : left.Value.CompareTo(right.Value);
        });

        Texts.Freeze();
        _built = true;
        return new P1v3Frame(this);
    }

    private static int CompareEntities(in EntityMeta left, in EntityMeta right,
        int leftDraft, int rightDraft)
    {
        var byKind = left.Kind.CompareTo(right.Kind);
        if (byKind != 0)
        {
            return byKind;
        }
        var byKey = left.PublicKey.CompareTo(right.PublicKey);
        if (byKey != 0)
        {
            return byKey;
        }
        var byTag = string.CompareOrdinal(left.CanonicalTag, right.CanonicalTag);
        return byTag != 0 ? byTag : leftDraft.CompareTo(rightDraft);
    }

    private void RemapCards(ushort[] remap)
    {
        foreach (ref var row in _cards.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapEnemies(ushort[] remap)
    {
        foreach (ref var row in _enemies.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapStatuses(ushort[] remap)
    {
        foreach (ref var row in _statuses.Items)
        {
            row.OwnerEntityIdx = Map(remap, row.OwnerEntityIdx);
        }
    }

    private void RemapOrbs(ushort[] remap)
    {
        foreach (ref var row in _orbs.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapCompanions(ushort[] remap)
    {
        foreach (ref var row in _companions.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapPlayers(ushort[] remap)
    {
        foreach (ref var row in _players.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapRelics(ushort[] remap)
    {
        foreach (ref var row in _relics.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapPotions(ushort[] remap)
    {
        foreach (ref var row in _potions.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapShopOffers(ushort[] remap)
    {
        foreach (ref var row in _shopOffers.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
            row.CardEntityIdx = MapOptional(remap, row.CardEntityIdx);
        }
    }

    private void RemapEventOptions(ushort[] remap)
    {
        foreach (ref var row in _eventOptions.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapSelectCandidates(ushort[] remap)
    {
        foreach (ref var row in _selectCandidates.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapMap(ushort[] remap)
    {
        foreach (ref var row in _map.Items)
        {
            row.CurrentEntityIdx = MapOptional(remap, row.CurrentEntityIdx);
        }
    }

    private void RemapMapNodes(ushort[] remap)
    {
        foreach (ref var row in _mapNodes.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapMapEdges(ushort[] remap)
    {
        foreach (ref var row in _mapEdges.Items)
        {
            row.FromEntityIdx = Map(remap, row.FromEntityIdx);
            row.ToEntityIdx = Map(remap, row.ToEntityIdx);
        }
    }

    private void RemapTargets(ushort[] remap)
    {
        foreach (ref var row in _targets.Items)
        {
            row.OwnerEntityIdx = Map(remap, row.OwnerEntityIdx);
            row.TargetEntityIdx = Map(remap, row.TargetEntityIdx);
        }
    }

    private void RemapOperands(ushort[] remap)
    {
        foreach (ref var row in _operands.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapPreviews(ushort[] remap)
    {
        foreach (ref var row in _previews.Items)
        {
            row.TargetEntityIdx = MapOptional(remap, row.TargetEntityIdx);
        }
    }

    private void RemapExtensions(ushort[] remap)
    {
        foreach (ref var row in _extensions.Items)
        {
            if (row.OwnerEntityIdx != 0)
            {
                var draft = row.OwnerEntityIdx - 1;
                if (draft >= remap.Length)
                {
                    throw new P1v3WireException("wire_bounds", "extension owner outside the row");
                }
                row.OwnerEntityIdx = (ushort)(remap[draft] + 1);
            }
            if (row.DType == ExtensionDType.Ref)
            {
                if (row.Value >= (ulong)remap.Length)
                {
                    throw new P1v3WireException("wire_bounds",
                        "extension REF target outside the row");
                }
                row.Value = remap[(int)row.Value];
            }
        }
    }

    private void RemapLoweredActions(ushort[] remap)
    {
        if (_loweredActions.Count != _actions.Count)
        {
            throw new P1v3WireException("binding_missing",
                $"{_actions.Count} actions need {_actions.Count} native bindings, " +
                $"found {_loweredActions.Count}");
        }
        for (var index = 0; index < _loweredActions.Count; index++)
        {
            var binding = _loweredActions[index];
            if (binding.ActionIndex != index)
            {
                throw new P1v3WireException("binding_action",
                    $"binding {index} names action {binding.ActionIndex}");
            }
            _loweredActions[index] = binding.Remap(remap);
        }
    }

    private void RemapObjects(ushort[] remap)
    {
        foreach (ref var row in _objects.Items)
        {
            row.EntityIdx = Map(remap, row.EntityIdx);
        }
    }

    private void RemapViews(ushort[] remap)
    {
        _viewDrafts.Items.Sort((left, right) =>
        {
            var byRole = left.Role.CompareTo(right.Role);
            if (byRole != 0)
            {
                return byRole;
            }
            var ordered = P1v3Tables.OrderedViewRoles.Contains((int)left.Role);
            if (ordered)
            {
                var bySequence = left.Sequence.CompareTo(right.Sequence);
                return bySequence != 0 ? bySequence : left.Position.CompareTo(right.Position);
            }
            var leftMeta = _meta[left.EntityDraft];
            var rightMeta = _meta[right.EntityDraft];
            var byKey = leftMeta.PublicKey.CompareTo(rightMeta.PublicKey);
            if (byKey != 0)
            {
                return byKey;
            }
            var byTag = string.CompareOrdinal(leftMeta.CanonicalTag, rightMeta.CanonicalTag);
            return byTag != 0 ? byTag : left.Sequence.CompareTo(right.Sequence);
        });
        _views.Clear();
        Span<int> ranks = stackalloc int[12];
        for (var index = 0; index < _viewDrafts.Count; index++)
        {
            var draft = _viewDrafts[index];
            var role = (byte)draft.Role;
            if (role == 0 || role >= ranks.Length)
            {
                throw new P1v3WireException("wire_enum", "view role is outside ViewRole");
            }
            _views.Add(new ViewRow
            {
                Role = draft.Role,
                EntityIdx = Map(remap, (ushort)draft.EntityDraft),
                OrderIndex = checked((ushort)ranks[role]++),
            });
        }
    }

    private static ushort Map(ushort[] remap, ushort draft)
    {
        if (draft >= remap.Length)
        {
            throw new P1v3WireException("wire_bounds", $"entity draft {draft} outside the row");
        }
        return remap[draft];
    }

    private static ushort MapOptional(ushort[] remap, ushort draft) =>
        draft == P1v3Wire.NoneEntity ? P1v3Wire.NoneEntity : Map(remap, draft);

    internal ReadOnlySpan<EntityRow> EntitySpan => _entities.Items;
    internal ReadOnlySpan<CardRow> CardSpan => _cards.Items;
    internal ReadOnlySpan<ViewRow> ViewSpan => _views.Items;
    internal ReadOnlySpan<SceneRow> SceneSpan => _scene.Items;
    internal ReadOnlySpan<CombatRow> CombatSpan => _combat.Items;
    internal ReadOnlySpan<EnemyRow> EnemySpan => _enemies.Items;
    internal ReadOnlySpan<StatusRow> StatusSpan => _statuses.Items;
    internal ReadOnlySpan<OrbRow> OrbSpan => _orbs.Items;
    internal ReadOnlySpan<CompanionRow> CompanionSpan => _companions.Items;
    internal ReadOnlySpan<PlayerRow> PlayerSpan => _players.Items;
    internal ReadOnlySpan<RelicRow> RelicSpan => _relics.Items;
    internal ReadOnlySpan<PotionRow> PotionSpan => _potions.Items;
    internal ReadOnlySpan<RunRow> RunSpan => _run.Items;
    internal ReadOnlySpan<RunBossRow> RunBossSpan => _runBosses.Items;
    internal ReadOnlySpan<ShopRow> ShopSpan => _shop.Items;
    internal ReadOnlySpan<ShopOfferRow> ShopOfferSpan => _shopOffers.Items;
    internal ReadOnlySpan<EventRow> EventSpan => _event.Items;
    internal ReadOnlySpan<EventOptionRow> EventOptionSpan => _eventOptions.Items;
    internal ReadOnlySpan<SelectRow> SelectSpan => _select.Items;
    internal ReadOnlySpan<SelectCandidateRow> SelectCandidateSpan => _selectCandidates.Items;
    internal ReadOnlySpan<MapRow> MapSpan => _map.Items;
    internal ReadOnlySpan<MapNodeRow> MapNodeSpan => _mapNodes.Items;
    internal ReadOnlySpan<MapEdgeRow> MapEdgeSpan => _mapEdges.Items;
    internal ReadOnlySpan<TargetRow> TargetSpan => _targets.Items;
    internal ReadOnlySpan<ActionRow> ActionSpan => _actions.Items;
    internal ReadOnlySpan<OperandRow> OperandSpan => _operands.Items;
    internal ReadOnlySpan<PreviewRow> PreviewSpan => _previews.Items;
    internal ReadOnlySpan<ExtensionRow> ExtensionSpan => _extensions.Items;
    internal ReadOnlySpan<ObjectRow> ObjectSpan => _objects.Items;
    internal IReadOnlyList<LoweredActionBinding> LoweredActionList => _loweredActions;

    public void Dispose()
    {
        _entities.Dispose();
        _meta.Dispose();
        _cards.Dispose();
        _viewDrafts.Dispose();
        _views.Dispose();
        _scene.Dispose();
        _combat.Dispose();
        _enemies.Dispose();
        _statuses.Dispose();
        _orbs.Dispose();
        _companions.Dispose();
        _players.Dispose();
        _relics.Dispose();
        _potions.Dispose();
        _run.Dispose();
        _runBosses.Dispose();
        _shop.Dispose();
        _shopOffers.Dispose();
        _event.Dispose();
        _eventOptions.Dispose();
        _select.Dispose();
        _selectCandidates.Dispose();
        _map.Dispose();
        _mapNodes.Dispose();
        _mapEdges.Dispose();
        _targets.Dispose();
        _actions.Dispose();
        _operands.Dispose();
        _previews.Dispose();
        _extensions.Dispose();
        _objects.Dispose();
        Texts.Dispose();
    }
}

/// <summary>A built, read-only view over one builder's tables and text table.</summary>
public sealed class P1v3Frame
{
    private readonly P1v3FrameBuilder _owner;

    internal P1v3Frame(P1v3FrameBuilder owner) => _owner = owner;

    public TextInterner Texts => _owner.Texts;

    public ulong VocabVersion
    {
        get => _owner.VocabVersion;
        set => _owner.VocabVersion = value;
    }

    public int EntityCount => _owner.EntitySpan.Length;
    public ReadOnlySpan<EntityRow> Entities => _owner.EntitySpan;
    public ReadOnlySpan<CardRow> Cards => _owner.CardSpan;
    public ReadOnlySpan<ViewRow> Views => _owner.ViewSpan;
    public ReadOnlySpan<SceneRow> Scene => _owner.SceneSpan;
    public ReadOnlySpan<CombatRow> Combat => _owner.CombatSpan;
    public ReadOnlySpan<EnemyRow> Enemies => _owner.EnemySpan;
    public ReadOnlySpan<StatusRow> Statuses => _owner.StatusSpan;
    public ReadOnlySpan<OrbRow> Orbs => _owner.OrbSpan;
    public ReadOnlySpan<CompanionRow> Companions => _owner.CompanionSpan;
    public ReadOnlySpan<PlayerRow> Players => _owner.PlayerSpan;
    public ReadOnlySpan<RelicRow> Relics => _owner.RelicSpan;
    public ReadOnlySpan<PotionRow> Potions => _owner.PotionSpan;
    public ReadOnlySpan<RunRow> Run => _owner.RunSpan;
    public ReadOnlySpan<RunBossRow> RunBosses => _owner.RunBossSpan;
    public ReadOnlySpan<ShopRow> Shop => _owner.ShopSpan;
    public ReadOnlySpan<ShopOfferRow> ShopOffers => _owner.ShopOfferSpan;
    public ReadOnlySpan<EventRow> Event => _owner.EventSpan;
    public ReadOnlySpan<EventOptionRow> EventOptions => _owner.EventOptionSpan;
    public ReadOnlySpan<SelectRow> Select => _owner.SelectSpan;
    public ReadOnlySpan<SelectCandidateRow> SelectCandidates => _owner.SelectCandidateSpan;
    public ReadOnlySpan<MapRow> Map => _owner.MapSpan;
    public ReadOnlySpan<MapNodeRow> MapNodes => _owner.MapNodeSpan;
    public ReadOnlySpan<MapEdgeRow> MapEdges => _owner.MapEdgeSpan;
    public ReadOnlySpan<TargetRow> Targets => _owner.TargetSpan;
    public ReadOnlySpan<ActionRow> Actions => _owner.ActionSpan;
    public ReadOnlySpan<OperandRow> Operands => _owner.OperandSpan;
    public ReadOnlySpan<PreviewRow> Previews => _owner.PreviewSpan;
    public ReadOnlySpan<ExtensionRow> Extensions => _owner.ExtensionSpan;
    public ReadOnlySpan<ObjectRow> Objects => _owner.ObjectSpan;

    /// <summary>Exact native bindings, indexed by action row.</summary>
    public IReadOnlyList<LoweredActionBinding> LoweredActions => _owner.LoweredActionList;

    public LoweredActionBinding? LoweredAction(ushort actionIndex) =>
        actionIndex < _owner.LoweredActionList.Count
            ? _owner.LoweredActionList[actionIndex]
            : null;
}
