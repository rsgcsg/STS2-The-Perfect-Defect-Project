using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using DirectHost.Core.P1v3;

namespace DirectHost.Tests;

/// <summary>Minimal independent reader used only to assert the produced bytes.</summary>
internal sealed class WireView
{
    private readonly int[,] _offsets = new int[P1v3Wire.TableCount, 20];
    private int _textOffsets;
    private int _textBlob;

    private WireView(byte[] raw) => Raw = raw;

    public byte[] Raw { get; }
    public int[] Counts { get; } = new int[P1v3Wire.TableCount];
    public int TextBytes { get; private set; }
    public int PayloadBytes => (int)BinaryPrimitives.ReadUInt32LittleEndian(Raw.AsSpan(100));
    public int TotalBytes => (int)BinaryPrimitives.ReadUInt32LittleEndian(Raw.AsSpan(104));
    public uint Crc => BinaryPrimitives.ReadUInt32LittleEndian(Raw.AsSpan(108));
    public ulong SchemaHash => BinaryPrimitives.ReadUInt64LittleEndian(Raw.AsSpan(12));
    public ulong EncoderSha => BinaryPrimitives.ReadUInt64LittleEndian(Raw.AsSpan(20));
    public ulong VocabVersion => BinaryPrimitives.ReadUInt64LittleEndian(Raw.AsSpan(28));
    public ReadOnlySpan<byte> ObservationDigest => Raw.AsSpan(36, 32);
    public ReadOnlySpan<byte> CatalogDigest => Raw.AsSpan(68, 32);
    public ReadOnlySpan<byte> Payload => Raw.AsSpan(P1v3Wire.HeaderBytes);

    public static WireView Parse(byte[] raw)
    {
        if (raw.Length < P1v3Wire.HeaderBytes)
        {
            throw new InvalidDataException("short header");
        }
        var view = new WireView(raw);
        if (!raw.AsSpan(0, 4).SequenceEqual("P1V3"u8))
        {
            throw new InvalidDataException("bad magic");
        }
        if (BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(4)) != 1)
        {
            throw new InvalidDataException("bad version");
        }
        if (BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(6)) != P1v3Wire.HeaderBytes)
        {
            throw new InvalidDataException("bad header size");
        }
        if (BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(8)) != P1v3Wire.TableCount)
        {
            throw new InvalidDataException("bad table count");
        }
        if (raw[10] != P1v3Wire.NumericFormatId || raw[11] != 0)
        {
            throw new InvalidDataException("bad numeric format/flags");
        }
        for (var table = 0; table < P1v3Wire.TableCount; table++)
        {
            view.Counts[table] = BinaryPrimitives.ReadUInt16LittleEndian(
                raw.AsSpan(P1v3Wire.CountsOffset + 2 * table));
        }
        view.TextBytes = (int)BinaryPrimitives.ReadUInt32LittleEndian(
            raw.AsSpan(P1v3Wire.TextBytesOffset));
        var payload = view.Payload;
        if (BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(100)) != payload.Length ||
            BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(104)) != raw.Length)
        {
            throw new InvalidDataException("length mismatch");
        }
        var offset = 0;
        for (var table = 0; table < P1v3Wire.TableCount; table++)
        {
            var spec = P1v3Tables.All[table];
            if (spec.IsText)
            {
                offset = Align(offset, 4);
                view._textOffsets = offset;
                offset += 4 * (view.Counts[table] + 1);
                view._textBlob = offset;
                offset += view.TextBytes;
                continue;
            }
            for (var column = 0; column < spec.Columns.Length; column++)
            {
                var size = P1v3Wire.ElementSize(spec.Columns[column].Type);
                offset = Align(offset, size);
                view._offsets[table, column] = offset;
                offset += size * view.Counts[table];
            }
        }
        if (offset != payload.Length)
        {
            throw new InvalidDataException($"layout {offset} != payload {payload.Length}");
        }
        return view;
    }

    private static int Align(int offset, int alignment) =>
        (offset + alignment - 1) & ~(alignment - 1);

    public byte U8(int table, int column, int row) =>
        Payload[_offsets[table, column] + row];

    public ushort U16(int table, int column, int row) =>
        BinaryPrimitives.ReadUInt16LittleEndian(
            Payload[(_offsets[table, column] + row * 2)..]);

    public short I16(int table, int column, int row) =>
        BinaryPrimitives.ReadInt16LittleEndian(
            Payload[(_offsets[table, column] + row * 2)..]);

    public uint U32(int table, int column, int row) =>
        BinaryPrimitives.ReadUInt32LittleEndian(
            Payload[(_offsets[table, column] + row * 4)..]);

    public ulong U64(int table, int column, int row) =>
        BinaryPrimitives.ReadUInt64LittleEndian(
            Payload[(_offsets[table, column] + row * 8)..]);

    public float F32(int table, int column, int row) =>
        BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(
            Payload[(_offsets[table, column] + row * 4)..]));

    public string Text(uint reference)
    {
        if (reference >= Counts[29])
        {
            throw new InvalidDataException("text ref outside table");
        }
        var start = (int)BinaryPrimitives.ReadUInt32LittleEndian(
            Payload[(_textOffsets + (int)reference * 4)..]);
        var end = (int)BinaryPrimitives.ReadUInt32LittleEndian(
            Payload[(_textOffsets + ((int)reference + 1) * 4)..]);
        return Encoding.UTF8.GetString(Payload.Slice(_textBlob + start, end - start));
    }

    public byte[] RecomputeObservationDigest()
    {
        var actions = ActionsOffset();
        var catalogEnd = CatalogEnd();
        var buffer = new byte[actions + (Payload.Length - catalogEnd)];
        Payload[..actions].CopyTo(buffer);
        Payload[catalogEnd..].CopyTo(buffer.AsSpan(actions));
        return SHA256.HashData(buffer);
    }

    public byte[] RecomputeCatalogDigest()
    {
        return SHA256.HashData(Payload[ActionsOffset()..CatalogEnd()]);
    }

    public int ActionsOffset()
    {
        var offset = 0;
        for (var table = 0; table < P1v3Wire.TableCount; table++)
        {
            var spec = P1v3Tables.All[table];
            if (spec.Name == "actions")
            {
                return Align(offset, 2);
            }
            offset = Advance(offset, spec, table);
        }
        throw new InvalidDataException("actions table missing");
    }

    public int CatalogEnd()
    {
        var offset = 0;
        for (var table = 0; table < P1v3Wire.TableCount; table++)
        {
            var spec = P1v3Tables.All[table];
            if (spec.Name == "extensions")
            {
                var alignment = P1v3Wire.ElementSize(spec.Columns[0].Type);
                return Align(offset, Math.Min(alignment, 8));
            }
            offset = Advance(offset, spec, table);
        }
        throw new InvalidDataException("extensions table missing");
    }

    private int Advance(int offset, TableSpec spec, int table)
    {
        if (spec.IsText)
        {
            offset = Align(offset, 4);
            return offset + 4 * (Counts[table] + 1) + TextBytes;
        }
        foreach (var column in spec.Columns)
        {
            var size = P1v3Wire.ElementSize(column.Type);
            offset = Align(offset, size);
            offset += size * Counts[table];
        }
        return offset;
    }
}
