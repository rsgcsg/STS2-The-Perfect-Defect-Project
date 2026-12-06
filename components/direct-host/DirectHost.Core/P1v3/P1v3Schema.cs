// Exact mirrors of python/stpd/p1/v3/schema.py for stpd/p1-v3-wire-1.
//
// This file owns *structure* only: table order, column order, column width and
// the wire identity constants.  Python remains the contract owner; the C#
// writer is a byte-compatible producer, never a second schema authority.

namespace DirectHost.Core.P1v3;

public enum EntityKind : byte
{
    Unknown = 0,
    Card = 1,
    Enemy = 2,
    Player = 3,
    Orb = 4,
    Companion = 5,
    Potion = 6,
    Relic = 7,
    Option = 8,
    Node = 9,
    Offer = 10,
    Other = 11,
    ReferenceOnly = 12,
}

public enum ViewRole : byte
{
    Hand = 1,
    Draw = 2,
    Discard = 3,
    Exhaust = 4,
    Deck = 5,
    Preview = 6,
    Shop = 7,
    Reward = 8,
    Select = 9,
    UsablePotions = 10,
    Playable = 11,
}

public enum OperandRole : byte
{
    Subject = 1,
    Target = 2,
    Card = 3,
    Potion = 4,
    Option = 5,
    Reward = 6,
    Offer = 7,
    Node = 8,
    Enemy = 9,
    Orb = 10,
    Player = 11,
    Ref = 12,
}

public enum TriState : byte
{
    NotApplicable = 0,
    Missing = 1,
    Value = 2,
}

public enum ExtensionDType : byte
{
    I64 = 1,
    F64 = 2,
    Bool = 3,
    Text = 4,
    Null = 5,
    Empty = 6,
    Ref = 7,
}

public enum SceneFamily : byte
{
    Other = 0,
    Combat = 1,
    Event = 2,
    Shop = 3,
    Select = 4,
    Map = 5,
    Reward = 6,
    Rest = 7,
    Treasure = 8,
    Boss = 9,
}

public enum IntentKind : byte
{
    None = 0,
    Attack = 1,
    Defend = 2,
    Buff = 3,
    Debuff = 4,
    Unknown = 5,
}

public enum OfferKind : byte
{
    Other = 0,
    Card = 1,
    Relic = 2,
    Potion = 3,
    Purge = 4,
}

public enum MapNodeKind : byte
{
    Other = 0,
    Monster = 1,
    Elite = 2,
    Boss = 3,
    Rest = 4,
    Shop = 5,
    Treasure = 6,
    Event = 7,
    Unknown = 8,
}

public enum SelectMode : byte
{
    Other = 0,
    CardSelect = 1,
    DeckTransform = 2,
    PileSelect = 3,
    Reward = 4,
    Purge = 5,
}

[Flags]
public enum CardFlag : ushort
{
    None = 0,
    Sly = 1 << 0,
    Retain = 1 << 1,
    Replay = 1 << 2,
    Afflicted = 1 << 3,
    Selected = 1 << 4,
    Playable = 1 << 5,
    Unplayable = 1 << 6,
    HasEnchant = 1 << 7,
}

[Flags]
public enum TargetFlag : ushort
{
    None = 0,
    LegalTarget = 1 << 0,
    Playable = 1 << 1,
}

[Flags]
public enum NodeFlag : ushort
{
    None = 0,
    Visited = 1 << 0,
    Available = 1 << 1,
}

internal enum ColumnType : byte
{
    U8 = 1,
    U16 = 2,
    U32 = 3,
    U64 = 4,
    I16 = 5,
    I32 = 6,
    I64 = 7,
    F32 = 8,
    F64 = 9,
}

internal readonly record struct ColumnSpec(string Name, ColumnType Type, bool TextRef = false);

internal sealed class TableSpec
{
    internal TableSpec(string name, params ColumnSpec[] columns)
    {
        Name = name;
        Columns = columns;
        IsText = false;
    }

    internal TableSpec(string name)
    {
        Name = name;
        Columns = Array.Empty<ColumnSpec>();
        IsText = true;
    }

    internal string Name { get; }
    internal ColumnSpec[] Columns { get; }
    internal bool IsText { get; }
}

public static class P1v3Wire
{
    public const string Protocol = "stpd/p1-v3-wire-1";
    public const int FormatVersion = 1;
    public const int HeaderBytes = 176;
    public const int TableCount = 30;
    public const byte NumericFormatId = 1;
    public const ushort NoneEntity = 0xFFFF;
    public const int MaxRows = 0xFFFF;

    // Full identities live in python/stpd/p1/v3/schema.py; the wire carries the
    // little-endian 64-bit prefixes below.  These are constants of the contract,
    // never derived from local source bytes.
    public const ulong SchemaHashU64 = 8754799548104304890UL;
    public const ulong EncoderShaU64 = 10504180631868608519UL;

    // Fixed header offsets (HEADER_STRUCT "<4sHHHBBQQQ32s32sIII" + counts + text bytes).
    internal const int MagicOffset = 0;
    internal const int VersionOffset = 4;
    internal const int HeaderBytesOffset = 6;
    internal const int TableCountOffset = 8;
    internal const int NumericFormatOffset = 10;
    internal const int FlagsOffset = 11;
    internal const int SchemaHashOffset = 12;
    internal const int EncoderShaOffset = 20;
    internal const int VocabVersionOffset = 28;
    internal const int ObservationDigestOffset = 36;
    internal const int CatalogDigestOffset = 68;
    internal const int PayloadBytesOffset = 100;
    internal const int TotalBytesOffset = 104;
    internal const int Crc32Offset = 108;
    internal const int CountsOffset = 112;
    internal const int TextBytesOffset = 172;

    internal static int ElementSize(ColumnType type) => type switch
    {
        ColumnType.U8 => 1,
        ColumnType.U16 => 2,
        ColumnType.U32 => 4,
        ColumnType.U64 => 8,
        ColumnType.I16 => 2,
        ColumnType.I32 => 4,
        ColumnType.I64 => 8,
        ColumnType.F32 => 4,
        ColumnType.F64 => 8,
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };
}

internal static class P1v3Tables
{
    private static ColumnSpec C(string name, ColumnType type) => new(name, type);
    private static ColumnSpec T(string name) => new(name, ColumnType.U32, TextRef: true);

    internal static readonly TableSpec[] All =
    {
        new("entities", C("entity_kind", ColumnType.U8)),
        new("cards",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("upgraded", ColumnType.U8), C("flags", ColumnType.U16),
            C("cost_state", ColumnType.U8), C("cost", ColumnType.I16),
            C("damage_state", ColumnType.U8), C("damage", ColumnType.F32),
            C("block_state", ColumnType.U8), C("block", ColumnType.F32),
            C("hits_state", ColumnType.U8), C("hits", ColumnType.I16),
            C("enchant_def_id", ColumnType.U16), C("enchant_known", ColumnType.U8),
            C("enchant_amount_state", ColumnType.U8), C("enchant_amount", ColumnType.I16),
            T("name_ref"), T("text_ref")),
        new("views",
            C("role", ColumnType.U8), C("entity_idx", ColumnType.U16),
            C("order_index", ColumnType.U16)),
        new("scene", C("family", ColumnType.U8), T("family_ref"),
            T("native_kind_ref"), T("text_ref")),
        new("combat",
            C("entity_idx", ColumnType.U16), C("round_state", ColumnType.U8),
            C("round", ColumnType.I16), C("turn_state", ColumnType.U8),
            C("turn", ColumnType.I16), C("energy_state", ColumnType.U8),
            C("energy", ColumnType.I16), C("stars_state", ColumnType.U8),
            C("stars", ColumnType.I16), C("hp_state", ColumnType.U8),
            C("hp", ColumnType.I16), C("max_hp_state", ColumnType.U8),
            C("max_hp", ColumnType.I16), C("block_state", ColumnType.U8),
            C("block", ColumnType.I16)),
        new("enemies",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("hp_state", ColumnType.U8), C("hp", ColumnType.I16),
            C("max_hp_state", ColumnType.U8), C("max_hp", ColumnType.I16),
            C("block_state", ColumnType.U8), C("block", ColumnType.I16),
            C("intent_kind", ColumnType.U8), C("intent_def_id", ColumnType.U16),
            C("intent_known", ColumnType.U8), C("incoming_state", ColumnType.U8),
            C("incoming", ColumnType.F32), C("incoming_hits_state", ColumnType.U8),
            C("incoming_hits", ColumnType.I16), T("name_ref"), T("text_ref")),
        new("statuses",
            C("owner_entity_idx", ColumnType.U16), C("def_id", ColumnType.U16),
            C("def_known", ColumnType.U8), C("stacks_state", ColumnType.U8),
            C("stacks", ColumnType.I16), T("text_ref")),
        new("orbs",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("passive_state", ColumnType.U8), C("passive", ColumnType.I16),
            C("evoke_state", ColumnType.U8), C("evoke", ColumnType.I16), T("text_ref")),
        new("companions",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("hp_state", ColumnType.U8), C("hp", ColumnType.I16),
            C("block_state", ColumnType.U8), C("block", ColumnType.I16), T("text_ref")),
        new("player",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("character_def_id", ColumnType.U16), C("character_known", ColumnType.U8),
            C("hp_state", ColumnType.U8), C("hp", ColumnType.I16),
            C("max_hp_state", ColumnType.U8), C("max_hp", ColumnType.I16),
            C("gold_state", ColumnType.U8), C("gold", ColumnType.I32),
            C("max_potions_state", ColumnType.U8), C("max_potions", ColumnType.U8),
            T("name_ref"), T("text_ref")),
        new("relics",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("counter_state", ColumnType.U8), C("counter", ColumnType.I16), T("text_ref")),
        new("potions",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("slot_state", ColumnType.U8), C("slot", ColumnType.U8),
            C("charges_state", ColumnType.U8), C("charges", ColumnType.I16), T("text_ref")),
        new("run",
            C("act_state", ColumnType.U8), C("act", ColumnType.U8),
            C("floor_state", ColumnType.U8), C("floor", ColumnType.I16),
            C("ascension_state", ColumnType.U8), C("ascension", ColumnType.U8),
            C("act_def_id", ColumnType.U16), C("act_known", ColumnType.U8),
            T("name_ref"), T("text_ref")),
        new("run_bosses",
            C("def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("order_index", ColumnType.U8), T("name_ref")),
        new("shop",
            C("purge_cost_state", ColumnType.U8), C("purge_cost", ColumnType.I32),
            C("available", ColumnType.U8), T("text_ref")),
        new("shop_offers",
            C("entity_idx", ColumnType.U16), C("card_entity_idx", ColumnType.U16),
            C("kind", ColumnType.U8), C("def_id", ColumnType.U16),
            C("def_known", ColumnType.U8), C("price_state", ColumnType.U8),
            C("price", ColumnType.I32), C("stock_state", ColumnType.U8),
            C("stock", ColumnType.I16), C("purchasable", ColumnType.U8), T("text_ref")),
        new("event",
            C("event_def_id", ColumnType.U16), C("def_known", ColumnType.U8),
            C("phase", ColumnType.U8), C("continued", ColumnType.U8),
            T("name_ref"), T("text_ref")),
        new("event_options",
            C("entity_idx", ColumnType.U16), C("def_id", ColumnType.U16),
            C("def_known", ColumnType.U8), C("enabled", ColumnType.U8),
            C("locked", ColumnType.U8), C("consequence_def_id", ColumnType.U16),
            C("continue_phase", ColumnType.U8), T("name_ref"), T("text_ref")),
        new("select",
            C("min_state", ColumnType.U8), C("min", ColumnType.U16),
            C("max_state", ColumnType.U8), C("max", ColumnType.U16),
            C("selected_count", ColumnType.U16), C("can_confirm", ColumnType.U8),
            C("can_skip", ColumnType.U8), C("mode", ColumnType.U8), T("text_ref")),
        new("select_candidates",
            C("entity_idx", ColumnType.U16), C("selected", ColumnType.U8),
            C("available", ColumnType.U8), C("order_index", ColumnType.U16)),
        new("map",
            C("current_entity_idx", ColumnType.U16), C("boots_state", ColumnType.U8),
            C("boots", ColumnType.U8), C("act_state", ColumnType.U8),
            C("act", ColumnType.U8), T("text_ref")),
        new("map_nodes",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            C("kind", ColumnType.U8), C("x_state", ColumnType.U8),
            C("x", ColumnType.I16), C("y_state", ColumnType.U8),
            C("y", ColumnType.I16), C("floor_state", ColumnType.U8),
            C("floor", ColumnType.I16), C("visited", ColumnType.U8),
            C("available", ColumnType.U8), T("text_ref")),
        new("map_edges",
            C("from_entity_idx", ColumnType.U16), C("to_entity_idx", ColumnType.U16),
            C("kind", ColumnType.U8)),
        new("targets",
            C("owner_entity_idx", ColumnType.U16), C("target_entity_idx", ColumnType.U16),
            C("flags", ColumnType.U16)),
        new("actions",
            C("kind_id", ColumnType.U16), C("kind_known", ColumnType.U8),
            C("mapped", ColumnType.U8), T("label_ref"), T("kind_ref"),
            C("operand_count", ColumnType.U16), C("preview_count", ColumnType.U16),
            T("extra_ref")),
        new("operands", C("role", ColumnType.U8), C("entity_idx", ColumnType.U16)),
        new("previews",
            C("action_idx", ColumnType.U16), C("target_entity_idx", ColumnType.U16),
            C("damage_state", ColumnType.U8), C("damage", ColumnType.F32),
            C("block_state", ColumnType.U8), C("block", ColumnType.F32),
            C("flags", ColumnType.U16)),
        new("extensions",
            C("field_id", ColumnType.U16), T("field_ref"),
            C("owner_entity_idx", ColumnType.U16), C("dtype", ColumnType.U8),
            C("value", ColumnType.U64), T("text_ref")),
        new("objects",
            C("entity_idx", ColumnType.U16), C("public_key", ColumnType.U64),
            T("name_ref"), T("text_ref")),
        new("texts"),
    };

    internal static readonly HashSet<string> SingleRowSurfaces = new(StringComparer.Ordinal)
    {
        "scene", "combat", "run", "shop", "event", "select", "map",
    };

    internal static readonly HashSet<int> OrderedViewRoles = new()
    {
        (int)ViewRole.Hand, (int)ViewRole.Discard, (int)ViewRole.Exhaust,
        (int)ViewRole.UsablePotions,
    };
}
