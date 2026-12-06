// Column-faithful row structs.  Each struct field appears in wire column order and
// has exactly the Python dtype's width; there is no hidden padding or JSON here.

namespace DirectHost.Core.P1v3;

public struct EntityRow
{
    public EntityKind Kind;
}

public struct CardRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort DefId;
    public byte DefKnown;
    public byte Upgraded;
    public ushort Flags;
    public TriState CostState;
    public short Cost;
    public TriState DamageState;
    public float Damage;
    public TriState BlockState;
    public float Block;
    public TriState HitsState;
    public short Hits;
    public ushort EnchantDefId;
    public byte EnchantKnown;
    public TriState EnchantAmountState;
    public short EnchantAmount;
    public uint NameRef;
    public uint TextRef;
}

public struct ViewRow
{
    public ViewRole Role;
    public ushort EntityIdx;
    public ushort OrderIndex;
}

public struct SceneRow
{
    public SceneFamily Family;
    public uint FamilyRef;
    public uint NativeKindRef;
    public uint TextRef;
}

public struct CombatRow
{
    public ushort EntityIdx;
    public TriState RoundState;
    public short Round;
    public TriState TurnState;
    public short Turn;
    public TriState EnergyState;
    public short Energy;
    public TriState StarsState;
    public short Stars;
    public TriState HpState;
    public short Hp;
    public TriState MaxHpState;
    public short MaxHp;
    public TriState BlockState;
    public short Block;
}

public struct EnemyRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort DefId;
    public byte DefKnown;
    public TriState HpState;
    public short Hp;
    public TriState MaxHpState;
    public short MaxHp;
    public TriState BlockState;
    public short Block;
    public IntentKind IntentKind;
    public ushort IntentDefId;
    public byte IntentKnown;
    public TriState IncomingState;
    public float Incoming;
    public TriState IncomingHitsState;
    public short IncomingHits;
    public uint NameRef;
    public uint TextRef;
}

public struct StatusRow
{
    public ushort OwnerEntityIdx;
    public ushort DefId;
    public byte DefKnown;
    public TriState StacksState;
    public short Stacks;
    public uint TextRef;
}

public struct OrbRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort DefId;
    public byte DefKnown;
    public TriState PassiveState;
    public short Passive;
    public TriState EvokeState;
    public short Evoke;
    public uint TextRef;
}

public struct CompanionRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort DefId;
    public byte DefKnown;
    public TriState HpState;
    public short Hp;
    public TriState BlockState;
    public short Block;
    public uint TextRef;
}

public struct PlayerRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort CharacterDefId;
    public byte CharacterKnown;
    public TriState HpState;
    public short Hp;
    public TriState MaxHpState;
    public short MaxHp;
    public TriState GoldState;
    public int Gold;
    public TriState MaxPotionsState;
    public byte MaxPotions;
    public uint NameRef;
    public uint TextRef;
}

public struct RelicRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort DefId;
    public byte DefKnown;
    public TriState CounterState;
    public short Counter;
    public uint TextRef;
}

public struct PotionRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public ushort DefId;
    public byte DefKnown;
    public TriState SlotState;
    public byte Slot;
    public TriState ChargesState;
    public short Charges;
    public uint TextRef;
}

public struct RunRow
{
    public TriState ActState;
    public byte Act;
    public TriState FloorState;
    public short Floor;
    public TriState AscensionState;
    public byte Ascension;
    public ushort ActDefId;
    public byte ActKnown;
    public uint NameRef;
    public uint TextRef;
}

public struct RunBossRow
{
    public ushort DefId;
    public byte DefKnown;
    public byte OrderIndex;
    public uint NameRef;
}

public struct ShopRow
{
    public TriState PurgeCostState;
    public int PurgeCost;
    public byte Available;
    public uint TextRef;
}

public struct ShopOfferRow
{
    public ushort EntityIdx;
    public ushort CardEntityIdx;
    public OfferKind Kind;
    public ushort DefId;
    public byte DefKnown;
    public TriState PriceState;
    public int Price;
    public TriState StockState;
    public short Stock;
    public byte Purchasable;
    public uint TextRef;
}

public struct EventRow
{
    public ushort EventDefId;
    public byte DefKnown;
    public byte Phase;
    public byte Continued;
    public uint NameRef;
    public uint TextRef;
}

public struct EventOptionRow
{
    public ushort EntityIdx;
    public ushort DefId;
    public byte DefKnown;
    public byte Enabled;
    public byte Locked;
    public ushort ConsequenceDefId;
    public byte ContinuePhase;
    public uint NameRef;
    public uint TextRef;
}

public struct SelectRow
{
    public TriState MinState;
    public ushort Min;
    public TriState MaxState;
    public ushort Max;
    public ushort SelectedCount;
    public byte CanConfirm;
    public byte CanSkip;
    public SelectMode Mode;
    public uint TextRef;
}

public struct SelectCandidateRow
{
    public ushort EntityIdx;
    public byte Selected;
    public byte Available;
    public ushort OrderIndex;
}

public struct MapRow
{
    public ushort CurrentEntityIdx;
    public TriState BootsState;
    public byte Boots;
    public TriState ActState;
    public byte Act;
    public uint TextRef;
}

public struct MapNodeRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public MapNodeKind Kind;
    public TriState XState;
    public short X;
    public TriState YState;
    public short Y;
    public TriState FloorState;
    public short Floor;
    public byte Visited;
    public byte Available;
    public uint TextRef;
}

public struct MapEdgeRow
{
    public ushort FromEntityIdx;
    public ushort ToEntityIdx;
    public byte Kind;
}

public struct TargetRow
{
    public ushort OwnerEntityIdx;
    public ushort TargetEntityIdx;
    public ushort Flags;
}

public struct ActionRow
{
    public ushort KindId;
    public byte KindKnown;
    public byte Mapped;
    public uint LabelRef;
    public uint KindRef;
    public ushort OperandCount;
    public ushort PreviewCount;
    public uint ExtraRef;
}

public struct OperandRow
{
    public OperandRole Role;
    public ushort EntityIdx;
}

public struct PreviewRow
{
    public ushort ActionIdx;
    public ushort TargetEntityIdx;
    public TriState DamageState;
    public float Damage;
    public TriState BlockState;
    public float Block;
    public ushort Flags;
}

public struct ExtensionRow
{
    public ushort FieldId;
    public uint FieldRef;
    public ushort OwnerEntityIdx;
    public ExtensionDType DType;
    public ulong Value;
    public uint TextRef;
}

public struct ObjectRow
{
    public ushort EntityIdx;
    public ulong PublicKey;
    public uint NameRef;
    public uint TextRef;
}
