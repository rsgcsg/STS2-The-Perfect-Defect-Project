using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using DirectHost.Core.Host;
using DirectHost.Core.P1v3;
using DirectHost.Fixtures;

var output = Directory.GetCurrentDirectory();
for (var index = 0; index < args.Length; index++)
{
    switch (args[index])
    {
        case "--output":
        case "--output-dir":
            if (index + 1 >= args.Length)
            {
                Console.Error.WriteLine("--output requires a directory");
                return 2;
            }
            output = args[++index];
            break;
        case "--help":
        case "-h":
            Console.WriteLine("EmitParityFixture --output <dir>");
            return 0;
        default:
            Console.Error.WriteLine($"unknown argument {args[index]}");
            return 2;
    }
}
Directory.CreateDirectory(output);
var vocab = DefVocab.Frozen();
var vocabFile = "p1v3_vocab_v1.json";
var vocabBytes = vocab.SaveJson();
File.WriteAllBytes(Path.Combine(output, vocabFile), vocabBytes);
var vocabSha256 = Convert.ToHexString(SHA256.HashData(vocabBytes)).ToLowerInvariant();
var rows = new List<object>();
foreach (var fixture in ParityFixtures.BuildAll())
{
    var file = fixture.Name + ".bin";
    File.WriteAllBytes(Path.Combine(output, file), fixture.Bytes);
    var header = new P1v3HeaderView(fixture.Bytes);
    rows.Add(new
    {
        name = fixture.Name,
        file,
        bytes = fixture.Bytes.Length,
        sha256 = fixture.Sha256,
        entities = fixture.Entities,
        actions = fixture.Actions,
        previews = fixture.Previews,
        payload_bytes = header.PayloadBytes,
        total_bytes = header.TotalBytes,
        crc32 = header.Crc32,
        observation_sha256 = header.ObservationDigest,
        catalog_sha256 = header.CatalogDigest,
        schema_hash_u64 = header.SchemaHash,
        encoder_sha_u64 = header.EncoderSha,
        vocab_version = header.VocabVersion,
        note = fixture.Note,
    });
}
var manifest = new
{
    protocol = P1v3Wire.Protocol,
    generator = "DirectHost.ParityTool",
    format_version = P1v3Wire.FormatVersion,
    header_bytes = P1v3Wire.HeaderBytes,
    schema_hash_u64 = P1v3Wire.SchemaHashU64,
    encoder_sha_u64 = P1v3Wire.EncoderShaU64,
    vocab_file = vocabFile,
    vocab_version = vocab.VersionToken,
    vocab_digest = vocab.Digest,
    vocab_sha256 = vocabSha256,
    scenarios = rows,
};
var json = JsonSerializer.Serialize(manifest, new JsonSerializerOptions
{
    WriteIndented = true,
});
File.WriteAllText(Path.Combine(output, "manifest.json"), json);
Console.WriteLine($"wrote {rows.Count} parity fixtures to {Path.GetFullPath(output)}");
return 0;

internal sealed class P1v3HeaderView
{
    public P1v3HeaderView(byte[] bytes)
    {
        SchemaHash = BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(12));
        EncoderSha = BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(20));
        VocabVersion = BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(28));
        PayloadBytes = (int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(100));
        TotalBytes = (int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(104));
        Crc32 = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(108));
        ObservationDigest = Convert.ToHexString(bytes.AsSpan(36, 32)).ToLowerInvariant();
        CatalogDigest = Convert.ToHexString(bytes.AsSpan(68, 32)).ToLowerInvariant();
    }

    public ulong SchemaHash { get; }
    public ulong EncoderSha { get; }
    public ulong VocabVersion { get; }
    public int PayloadBytes { get; }
    public int TotalBytes { get; }
    public uint Crc32 { get; }
    public string ObservationDigest { get; }
    public string CatalogDigest { get; }
}
