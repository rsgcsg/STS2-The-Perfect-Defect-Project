using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DirectHost.Core.Host;

/// <summary>
/// Explicit append-only definition registry.  Ids are 1-based positions in a
/// namespace; 0 is always UNKNOWN and keeps a text fallback on the wire.
///
/// This is the native producer's local view of the same namespaces as
/// <c>python/stpd/p1/v3/vocab.py</c>.  The frozen form carries the exact
/// Python content digest and version token, so a session can bind every P1v3
/// header to one immutable definition table.  The JSON load/save format is the
/// Python <c>Vocabulary.to_json()</c>/<c>Vocabulary.loads()</c> format:
/// canonical UTF-8 JSON, sorted keys, SHA-256 over the body without the digest.
/// </summary>
public sealed class DefVocab
{
    public const string Schema = "stpd/p1-v3-vocab-1";

    public static readonly string[] Namespaces =
    {
        "card", "relic", "potion", "enemy", "event", "orb", "companion", "option",
        "node", "status", "intent", "keyword", "enchant", "action", "character",
        "field",
    };

    private const string EmbeddedResource = "DirectHost.Core.P1v3Vocab.json";
    private static readonly Lazy<DefVocab> FrozenVocabulary =
        new(LoadEmbedded, LazyThreadSafetyMode.ExecutionAndPublication);

    private sealed record Definition(string Id, string? Name, string? Description);

    private readonly Dictionary<string, Dictionary<string, int>> _index =
        new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<Definition>> _values =
        new(StringComparer.Ordinal);
    private readonly int _version;
    private string _digest = string.Empty;
    private byte[] _json = Array.Empty<byte>();
    private bool _frozen;

    public DefVocab() : this(1)
    {
    }

    private DefVocab(int version)
    {
        if (version < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(version),
                "vocabulary version must be a positive integer");
        }
        _version = version;
        foreach (var name in Namespaces)
        {
            _index[name] = new Dictionary<string, int>(StringComparer.Ordinal);
            _values[name] = new List<Definition>();
        }
    }

    /// <summary>
    /// The frozen vocabulary shared by the C# fixtures, the native host and the
    /// Python parity test.  It is embedded verbatim from
    /// <c>components/direct-host/fixtures/p1v3_vocab_v1.json</c>.
    /// </summary>
    public static DefVocab Standard() => Frozen();

    public static DefVocab Frozen() => FrozenVocabulary.Value;

    public bool IsFrozen => _frozen;
    public int Version => _version;

    /// <summary>Lower-case SHA-256 of the canonical vocabulary body.</summary>
    public string Digest
    {
        get
        {
            EnsureFrozen();
            return _digest;
        }
    }

    /// <summary>
    /// Compact non-zero wire header token: the first 64 digest bits interpreted
    /// little-endian, with zero mapped to one exactly like Python.  It is never 0.
    /// </summary>
    public ulong VersionToken
    {
        get
        {
            EnsureFrozen();
            var bytes = Convert.FromHexString(_digest);
            var token = BinaryPrimitives.ReadUInt64LittleEndian(bytes);
            return token == 0 ? 1UL : token;
        }
    }

    public void Register(string space, params string[] identifiers)
    {
        if (_frozen)
        {
            throw new InvalidOperationException("the vocabulary is frozen");
        }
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
            if (values.Count >= P1v3.P1v3Wire.MaxRows)
            {
                throw new InvalidOperationException($"{space} registry is full");
            }
            values.Add(new Definition(identifier, null, null));
            index[identifier] = values.Count;
        }
    }

    /// <summary>Seal the registry and compute its Python-compatible identity.</summary>
    public DefVocab Freeze()
    {
        if (_frozen)
        {
            return this;
        }
        _digest = ComputeDigest();
        _json = BuildJson(includeDigest: true);
        _frozen = true;
        return this;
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
        IsKnown(space, id) ? _values[space][id - 1].Id : null;

    public int Count(string space) => _values.TryGetValue(space, out var values)
        ? values.Count
        : throw new ArgumentException($"unknown vocabulary namespace {space}", nameof(space));

    /// <summary>Canonical UTF-8 JSON, byte-compatible with <c>Vocabulary.dumps()</c>.</summary>
    public byte[] SaveJson()
    {
        EnsureFrozen();
        return (byte[])_json.Clone();
    }

    /// <summary>Load the exact Python <c>Vocabulary</c> JSON format and freeze it.</summary>
    public static DefVocab LoadJson(ReadOnlySpan<byte> raw)
    {
        string text;
        try
        {
            text = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false,
                throwOnInvalidBytes: true).GetString(raw);
        }
        catch (DecoderFallbackException error)
        {
            throw new FormatException("invalid vocabulary JSON", error);
        }

        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(text);
        }
        catch (JsonException error)
        {
            throw new FormatException("invalid vocabulary JSON", error);
        }

        using (document)
        {
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                throw new FormatException("invalid vocabulary JSON");
            }
            var properties = UniqueProperties(root, "vocabulary");
            RejectUnknown(properties, "vocabulary", "schema", "version", "namespaces", "digest");

            if (!properties.TryGetValue("schema", out var schema) ||
                schema.ValueKind != JsonValueKind.String ||
                !string.Equals(schema.GetString(), Schema, StringComparison.Ordinal))
            {
                throw new FormatException("invalid vocabulary schema");
            }
            if (!properties.TryGetValue("version", out var versionElement) ||
                versionElement.ValueKind != JsonValueKind.Number ||
                !versionElement.TryGetInt32(out var version) || version < 1)
            {
                throw new FormatException("invalid vocabulary version");
            }
            if (!properties.TryGetValue("digest", out var digestElement) ||
                digestElement.ValueKind != JsonValueKind.String)
            {
                throw new FormatException("invalid vocabulary digest");
            }
            var expectedDigest = digestElement.GetString() ?? string.Empty;
            if (!properties.TryGetValue("namespaces", out var spaces) ||
                spaces.ValueKind != JsonValueKind.Object)
            {
                throw new FormatException("invalid vocabulary namespaces");
            }

            var vocab = new DefVocab(version);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            foreach (var property in spaces.EnumerateObject())
            {
                if (!seen.Add(property.Name))
                {
                    throw new FormatException($"duplicate vocabulary namespace {property.Name}");
                }
                if (!vocab._values.ContainsKey(property.Name))
                {
                    throw new FormatException($"unknown vocabulary namespace {property.Name}");
                }
                if (property.Value.ValueKind != JsonValueKind.Array)
                {
                    throw new FormatException(
                        $"namespace {property.Name} must be an array");
                }
                foreach (var entry in property.Value.EnumerateArray())
                {
                    vocab.AddLoadedDefinition(property.Name, ReadDefinition(entry));
                }
            }

            var digest = vocab.ComputeDigest();
            if (!string.Equals(expectedDigest, digest, StringComparison.Ordinal))
            {
                throw new FormatException("vocabulary digest mismatch");
            }
            vocab._digest = digest;
            vocab._json = vocab.BuildJson(includeDigest: true);
            vocab._frozen = true;
            return vocab;
        }
    }

    private void AddLoadedDefinition(string space, Definition definition)
    {
        if (_index[space].ContainsKey(definition.Id))
        {
            throw new FormatException(
                $"duplicate {space} definition {definition.Id}");
        }
        var values = _values[space];
        if (values.Count >= P1v3.P1v3Wire.MaxRows)
        {
            throw new FormatException($"{space} registry exceeds the wire limit");
        }
        values.Add(definition);
        _index[space][definition.Id] = values.Count;
    }

    private static Definition ReadDefinition(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.String)
        {
            var identifier = element.GetString();
            if (string.IsNullOrEmpty(identifier))
            {
                throw new FormatException("definition id must be non-empty");
            }
            return new Definition(identifier, null, null);
        }
        if (element.ValueKind != JsonValueKind.Object)
        {
            throw new FormatException("invalid vocabulary definition");
        }
        var properties = UniqueProperties(element, "definition");
        RejectUnknown(properties, "definition", "id", "name", "description");
        if (!properties.TryGetValue("id", out var idElement) ||
            idElement.ValueKind != JsonValueKind.String)
        {
            throw new FormatException("definition id must be a string");
        }
        var id = idElement.GetString();
        if (string.IsNullOrEmpty(id))
        {
            throw new FormatException("definition id must be non-empty");
        }
        return new Definition(id, ReadOptionalText(properties, "name"),
            ReadOptionalText(properties, "description"));
    }

    private static string? ReadOptionalText(IReadOnlyDictionary<string, JsonElement> properties,
        string name)
    {
        if (!properties.TryGetValue(name, out var element) ||
            element.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (element.ValueKind != JsonValueKind.String)
        {
            throw new FormatException($"definition {name} must be a string or null");
        }
        return element.GetString();
    }

    private static Dictionary<string, JsonElement> UniqueProperties(JsonElement element,
        string what)
    {
        var result = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (var property in element.EnumerateObject())
        {
            if (!result.TryAdd(property.Name, property.Value))
            {
                throw new FormatException($"duplicate {what} field {property.Name}");
            }
        }
        return result;
    }

    private static void RejectUnknown(IReadOnlyDictionary<string, JsonElement> properties,
        string what, params string[] allowed)
    {
        var names = new HashSet<string>(allowed, StringComparer.Ordinal);
        foreach (var name in properties.Keys)
        {
            if (!names.Contains(name))
            {
                throw new FormatException($"unknown {what} field {name}");
            }
        }
    }

    private string ComputeDigest()
    {
        var body = BuildJson(includeDigest: false);
        return Convert.ToHexString(SHA256.HashData(body)).ToLowerInvariant();
    }

    private byte[] BuildJson(bool includeDigest)
    {
        var builder = new StringBuilder(4096);
        builder.Append('{');
        if (includeDigest)
        {
            builder.Append("\"digest\":");
            AppendJsonString(builder, _digest);
            builder.Append(',');
        }
        builder.Append("\"namespaces\":{");
        var firstSpace = true;
        foreach (var space in Namespaces.OrderBy(value => value, StringComparer.Ordinal))
        {
            if (!firstSpace)
            {
                builder.Append(',');
            }
            firstSpace = false;
            AppendJsonString(builder, space);
            builder.Append(":[");
            var values = _values[space];
            for (var index = 0; index < values.Count; index++)
            {
                if (index != 0)
                {
                    builder.Append(',');
                }
                AppendDefinition(builder, values[index]);
            }
            builder.Append(']');
        }
        builder.Append("},\"schema\":");
        AppendJsonString(builder, Schema);
        builder.Append(",\"version\":").Append(_version).Append('}');
        return Encoding.UTF8.GetBytes(builder.ToString());
    }

    private static void AppendDefinition(StringBuilder builder, Definition definition)
    {
        builder.Append('{');
        var first = true;
        if (definition.Description is not null)
        {
            builder.Append("\"description\":");
            AppendJsonString(builder, definition.Description);
            first = false;
        }
        if (!first)
        {
            builder.Append(',');
        }
        builder.Append("\"id\":");
        AppendJsonString(builder, definition.Id);
        if (definition.Name is not null)
        {
            builder.Append(",\"name\":");
            AppendJsonString(builder, definition.Name);
        }
        builder.Append('}');
    }

    /// <summary>Python <c>json.dumps(ensure_ascii=False)</c> string escaping.</summary>
    private static void AppendJsonString(StringBuilder builder, string value)
    {
        builder.Append('"');
        foreach (var character in value)
        {
            switch (character)
            {
                case '"':
                    builder.Append("\\\"");
                    break;
                case '\\':
                    builder.Append("\\\\");
                    break;
                case '\b':
                    builder.Append("\\b");
                    break;
                case '\f':
                    builder.Append("\\f");
                    break;
                case '\n':
                    builder.Append("\\n");
                    break;
                case '\r':
                    builder.Append("\\r");
                    break;
                case '\t':
                    builder.Append("\\t");
                    break;
                default:
                    if (character < 0x20)
                    {
                        builder.Append("\\u").Append(((int)character).ToString("x4"));
                    }
                    else
                    {
                        builder.Append(character);
                    }
                    break;
            }
        }
        builder.Append('"');
    }

    private void EnsureFrozen()
    {
        if (!_frozen)
        {
            throw new InvalidOperationException("the vocabulary must be frozen");
        }
    }

    private static DefVocab LoadEmbedded()
    {
        using var stream = typeof(DefVocab).Assembly
            .GetManifestResourceStream(EmbeddedResource)
            ?? throw new InvalidOperationException(
                $"missing embedded vocabulary resource {EmbeddedResource}");
        using var memory = new MemoryStream();
        stream.CopyTo(memory);
        return LoadJson(memory.ToArray());
    }
}
