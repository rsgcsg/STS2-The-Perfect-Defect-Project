namespace DirectHost.Core.Host;

/// <summary>
/// Explicit append-only definition registry.  Ids are 1-based positions in a
/// namespace; 0 is always UNKNOWN and keeps a text fallback on the wire.  This
/// is not a Python vocabulary replacement: it is the native producer's local
/// view of the same namespaces, and the wire carries the ids/flags.
/// </summary>
public sealed class DefVocab
{
    public static readonly string[] Namespaces =
    {
        "card", "relic", "potion", "enemy", "event", "orb", "companion", "option",
        "node", "status", "intent", "keyword", "enchant", "action", "character",
        "field",
    };

    private readonly Dictionary<string, Dictionary<string, int>> _index =
        new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<string>> _values =
        new(StringComparer.Ordinal);

    public DefVocab()
    {
        foreach (var name in Namespaces)
        {
            _index[name] = new Dictionary<string, int>(StringComparer.Ordinal);
            _values[name] = new List<string>();
        }
    }

    public static DefVocab Standard()
    {
        var vocab = new DefVocab();
        vocab.Register("card", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "ZAP",
            "SHIV");
        vocab.Register("enemy", "CULTIST", "JAW_WORM", "LOUSE", "HEXAGHOST", "CHAMP");
        vocab.Register("intent", "INCANTATION", "BITE", "DEFEND");
        vocab.Register("status", "STRENGTH", "WEAK");
        vocab.Register("orb", "LIGHTNING");
        vocab.Register("companion", "GHOST");
        vocab.Register("potion", "FIRE_POTION", "BLOCK_POTION");
        vocab.Register("relic", "BURNING_BLOOD");
        vocab.Register("character", "IRONCLAD");
        vocab.Register("event", "ACT_1", "TRIAL", "FIGHT");
        vocab.Register("option", "ACCEPT", "LEAVE");
        vocab.Register("node", "MAP_NODE");
        vocab.Register("enchant", "VENOM");
        vocab.Register("action",
            "combat.play_card", "combat.use_potion", "combat.end_turn",
            "reward.take_card", "reward.skip",
            "shop.buy", "shop.purge", "shop.leave",
            "event.choose", "event.continue",
            "select.pick", "select.confirm", "select.skip",
            "map.move");
        return vocab;
    }

    public void Register(string space, params string[] identifiers)
    {
        if (!_index.TryGetValue(space, out var index))
        {
            throw new ArgumentException($"unknown vocabulary namespace {space}", nameof(space));
        }
        foreach (var identifier in identifiers)
        {
            if (string.IsNullOrEmpty(identifier))
            {
                throw new ArgumentException("definition id must be non-empty", nameof(identifiers));
            }
            if (index.ContainsKey(identifier))
            {
                continue;
            }
            var values = _values[space];
            if (values.Count >= P1v3.P1v3Wire.MaxRows - 1)
            {
                throw new InvalidOperationException($"{space} registry is full");
            }
            values.Add(identifier);
            index[identifier] = values.Count;
        }
    }

    public int Id(string space, string? identifier)
    {
        if (string.IsNullOrEmpty(identifier))
        {
            return 0;
        }
        return _index.TryGetValue(space, out var index) &&
               index.TryGetValue(identifier, out var id)
            ? id
            : 0;
    }

    public bool IsKnown(string space, int id) =>
        _index.ContainsKey(space) && id >= 1 && id <= _values[space].Count;

    public string? Identifier(string space, int id) =>
        IsKnown(space, id) ? _values[space][id - 1] : null;

    public int Count(string space) => _values.TryGetValue(space, out var values)
        ? values.Count
        : throw new ArgumentException($"unknown vocabulary namespace {space}", nameof(space));
}
