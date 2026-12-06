using System.Buffers;
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace DirectHost.Core.P1v3;

/// <summary>One encoded row.  Valid until the owning writer encodes again.</summary>
public readonly ref struct P1v3EncodedFrame
{
    internal P1v3EncodedFrame(ReadOnlySpan<byte> bytes, int payloadBytes, uint crc32)
    {
        Bytes = bytes;
        PayloadBytes = payloadBytes;
        Crc32 = crc32;
    }

    public ReadOnlySpan<byte> Bytes { get; }
    public int PayloadBytes { get; }
    public uint Crc32 { get; }
}

/// <summary>
/// Zero-allocation (after warmup) writer for <c>stpd/p1-v3-wire-1</c>.
///
/// Layout is recomputed from the typed tables on every call, matching
/// <c>python/stpd/p1/v3/wire.py::_layout</c> byte for byte: 176-byte header,
/// tables in schema order, natural alignment, zero padding, a CRC-32 over the
/// payload and SHA-256 observation/catalog digests.  The action catalog is the
/// contiguous <c>actions + operands + previews</c> range.
/// </summary>
public sealed class P1v3WireWriter : IDisposable
{
    private byte[] _buffer = Array.Empty<byte>();
    private byte[] _scratch = Array.Empty<byte>();

    public P1v3EncodedFrame Encode(P1v3Frame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        Span<int> counts = stackalloc int[P1v3Wire.TableCount];
        FillCounts(frame, counts);
        Validate(frame, counts);
        frame.Texts.Seal();

        var textCount = frame.Texts.Count;
        var textBytes = frame.Texts.Blob.Length;
        var layout = ComputeLayout(counts, textCount, textBytes);
        var total = checked(P1v3Wire.HeaderBytes + layout.PayloadBytes);
        if (_buffer.Length < total)
        {
            if (_buffer.Length != 0)
            {
                ArrayPool<byte>.Shared.Return(_buffer, clearArray: false);
            }
            _buffer = ArrayPool<byte>.Shared.Rent(total);
        }
        var output = _buffer.AsSpan(0, total);
        output.Clear();

        var payload = output[P1v3Wire.HeaderBytes..];
        var position = new PayloadWriter(payload);
        WritePayload(frame, ref position);
        if (position.Position != layout.PayloadBytes)
        {
            throw new P1v3WireException("wire_layout",
                $"wrote {position.Position} payload bytes, layout expected {layout.PayloadBytes}");
        }

        var crc = Crc32.Compute(payload);
        Span<byte> catalogDigest = stackalloc byte[32];
        SHA256.HashData(payload[layout.ActionsOffset..layout.CatalogEnd], catalogDigest);
        Span<byte> observationDigest = stackalloc byte[32];
        ComputeObservationDigest(payload, layout.ActionsOffset, layout.CatalogEnd,
            observationDigest);

        WriteHeader(output[..P1v3Wire.HeaderBytes], counts, textBytes,
            layout.PayloadBytes, total, crc, observationDigest, catalogDigest,
            frame.VocabVersion);
        return new P1v3EncodedFrame(output, layout.PayloadBytes, crc);
    }

    private void ComputeObservationDigest(ReadOnlySpan<byte> payload, int actionsOffset,
        int catalogEnd, Span<byte> digest)
    {
        var observationBytes = actionsOffset + (payload.Length - catalogEnd);
        if (observationBytes == 0)
        {
            SHA256.HashData(ReadOnlySpan<byte>.Empty, digest);
            return;
        }
        if (_scratch.Length < observationBytes)
        {
            if (_scratch.Length != 0)
            {
                ArrayPool<byte>.Shared.Return(_scratch, clearArray: false);
            }
            _scratch = ArrayPool<byte>.Shared.Rent(observationBytes);
        }
        var scratch = _scratch.AsSpan(0, observationBytes);
        payload[..actionsOffset].CopyTo(scratch);
        payload[catalogEnd..].CopyTo(scratch[actionsOffset..]);
        SHA256.HashData(scratch, digest);
    }

    private static void WriteHeader(Span<byte> header, ReadOnlySpan<int> counts,
        int textBytes, int payloadBytes, int totalBytes, uint crc,
        ReadOnlySpan<byte> observationDigest, ReadOnlySpan<byte> catalogDigest,
        ulong vocabVersion)
    {
        "P1V3"u8.CopyTo(header[P1v3Wire.MagicOffset..]);
        BinaryPrimitives.WriteUInt16LittleEndian(header[P1v3Wire.VersionOffset..],
            P1v3Wire.FormatVersion);
        BinaryPrimitives.WriteUInt16LittleEndian(header[P1v3Wire.HeaderBytesOffset..],
            P1v3Wire.HeaderBytes);
        BinaryPrimitives.WriteUInt16LittleEndian(header[P1v3Wire.TableCountOffset..],
            P1v3Wire.TableCount);
        header[P1v3Wire.NumericFormatOffset] = P1v3Wire.NumericFormatId;
        header[P1v3Wire.FlagsOffset] = 0;
        BinaryPrimitives.WriteUInt64LittleEndian(header[P1v3Wire.SchemaHashOffset..],
            P1v3Wire.SchemaHashU64);
        BinaryPrimitives.WriteUInt64LittleEndian(header[P1v3Wire.EncoderShaOffset..],
            P1v3Wire.EncoderShaU64);
        BinaryPrimitives.WriteUInt64LittleEndian(header[P1v3Wire.VocabVersionOffset..],
            vocabVersion);
        observationDigest.CopyTo(header[P1v3Wire.ObservationDigestOffset..]);
        catalogDigest.CopyTo(header[P1v3Wire.CatalogDigestOffset..]);
        BinaryPrimitives.WriteUInt32LittleEndian(header[P1v3Wire.PayloadBytesOffset..],
            checked((uint)payloadBytes));
        BinaryPrimitives.WriteUInt32LittleEndian(header[P1v3Wire.TotalBytesOffset..],
            checked((uint)totalBytes));
        BinaryPrimitives.WriteUInt32LittleEndian(header[P1v3Wire.Crc32Offset..], crc);
        for (var index = 0; index < counts.Length; index++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(
                header[(P1v3Wire.CountsOffset + 2 * index)..], checked((ushort)counts[index]));
        }
        BinaryPrimitives.WriteUInt32LittleEndian(header[P1v3Wire.TextBytesOffset..],
            checked((uint)textBytes));
    }

    private static void FillCounts(P1v3Frame frame, Span<int> counts)
    {
        counts[0] = frame.Entities.Length;
        counts[1] = frame.Cards.Length;
        counts[2] = frame.Views.Length;
        counts[3] = frame.Scene.Length;
        counts[4] = frame.Combat.Length;
        counts[5] = frame.Enemies.Length;
        counts[6] = frame.Statuses.Length;
        counts[7] = frame.Orbs.Length;
        counts[8] = frame.Companions.Length;
        counts[9] = frame.Players.Length;
        counts[10] = frame.Relics.Length;
        counts[11] = frame.Potions.Length;
        counts[12] = frame.Run.Length;
        counts[13] = frame.RunBosses.Length;
        counts[14] = frame.Shop.Length;
        counts[15] = frame.ShopOffers.Length;
        counts[16] = frame.Event.Length;
        counts[17] = frame.EventOptions.Length;
        counts[18] = frame.Select.Length;
        counts[19] = frame.SelectCandidates.Length;
        counts[20] = frame.Map.Length;
        counts[21] = frame.MapNodes.Length;
        counts[22] = frame.MapEdges.Length;
        counts[23] = frame.Targets.Length;
        counts[24] = frame.Actions.Length;
        counts[25] = frame.Operands.Length;
        counts[26] = frame.Previews.Length;
        counts[27] = frame.Extensions.Length;
        counts[28] = frame.Objects.Length;
        counts[29] = frame.Texts.Count;
    }

    private static WireLayout ComputeLayout(ReadOnlySpan<int> counts, int textCount,
        int textBytes)
    {
        var offset = 0;
        var actionsOffset = 0;
        var catalogEnd = 0;
        for (var tableIndex = 0; tableIndex < P1v3Tables.All.Length; tableIndex++)
        {
            var table = P1v3Tables.All[tableIndex];
            if (table.Name == "actions")
            {
                offset = Align(offset, 2);
                actionsOffset = offset;
            }
            if (table.Name == "extensions")
            {
                // Python uses the first extension column's itemsize (u16), not 8.
                var alignment = P1v3Wire.ElementSize(table.Columns[0].Type);
                offset = Align(offset, Math.Min(alignment, 8));
                catalogEnd = offset;
            }
            if (table.IsText)
            {
                offset = Align(offset, 4);
                offset = checked(offset + 4 * (textCount + 1));
                offset = checked(offset + textBytes);
                continue;
            }
            foreach (var column in table.Columns)
            {
                var size = P1v3Wire.ElementSize(column.Type);
                offset = Align(offset, size);
                offset = checked(offset + size * counts[tableIndex]);
            }
        }
        return new WireLayout(offset, actionsOffset, catalogEnd);
    }

    private static int Align(int offset, int alignment) =>
        (offset + alignment - 1) & ~(alignment - 1);

    private readonly record struct WireLayout(int PayloadBytes, int ActionsOffset,
        int CatalogEnd);

    // -- payload ---------------------------------------------------------

    private static void WritePayload(P1v3Frame frame, ref PayloadWriter writer)
    {
        WriteEntities(frame.Entities, ref writer);
        WriteCards(frame.Cards, ref writer, frame.Texts);
        WriteViews(frame.Views, ref writer);
        WriteScene(frame.Scene, ref writer, frame.Texts);
        WriteCombat(frame.Combat, ref writer);
        WriteEnemies(frame.Enemies, ref writer, frame.Texts);
        WriteStatuses(frame.Statuses, ref writer, frame.Texts);
        WriteOrbs(frame.Orbs, ref writer, frame.Texts);
        WriteCompanions(frame.Companions, ref writer, frame.Texts);
        WritePlayers(frame.Players, ref writer, frame.Texts);
        WriteRelics(frame.Relics, ref writer, frame.Texts);
        WritePotions(frame.Potions, ref writer, frame.Texts);
        WriteRun(frame.Run, ref writer, frame.Texts);
        WriteRunBosses(frame.RunBosses, ref writer, frame.Texts);
        WriteShop(frame.Shop, ref writer, frame.Texts);
        WriteShopOffers(frame.ShopOffers, ref writer, frame.Texts);
        WriteEvent(frame.Event, ref writer, frame.Texts);
        WriteEventOptions(frame.EventOptions, ref writer, frame.Texts);
        WriteSelect(frame.Select, ref writer, frame.Texts);
        WriteSelectCandidates(frame.SelectCandidates, ref writer);
        WriteMap(frame.Map, ref writer, frame.Texts);
        WriteMapNodes(frame.MapNodes, ref writer, frame.Texts);
        WriteMapEdges(frame.MapEdges, ref writer);
        WriteTargets(frame.Targets, ref writer);
        WriteActions(frame.Actions, ref writer, frame.Texts);
        WriteOperands(frame.Operands, ref writer);
        WritePreviews(frame.Previews, ref writer);
        WriteExtensions(frame.Extensions, ref writer, frame.Texts);
        WriteObjects(frame.Objects, ref writer, frame.Texts);
        WriteTexts(frame.Texts, ref writer);
    }

    private static void Column(ref PayloadWriter writer, ColumnType type) =>
        writer.Align(P1v3Wire.ElementSize(type));

    private static void WriteEntities(ReadOnlySpan<EntityRow> rows, ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Kind);
    }

    private static void WriteCards(ReadOnlySpan<CardRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Upgraded);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.Flags);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.CostState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Cost);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.DamageState);
        Column(ref writer, ColumnType.F32);
        foreach (var row in rows) writer.WriteF32(row.Damage);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.BlockState);
        Column(ref writer, ColumnType.F32);
        foreach (var row in rows) writer.WriteF32(row.Block);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.HitsState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Hits);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EnchantDefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.EnchantKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.EnchantAmountState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.EnchantAmount);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteViews(ReadOnlySpan<ViewRow> rows, ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Role);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.OrderIndex);
    }

    private static void WriteScene(ReadOnlySpan<SceneRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Family);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.FamilyRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NativeKindRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteCombat(ReadOnlySpan<CombatRow> rows, ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.RoundState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Round);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.TurnState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Turn);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.EnergyState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Energy);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.StarsState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Stars);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.HpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Hp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.MaxHpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.MaxHp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.BlockState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Block);
    }

    private static void WriteEnemies(ReadOnlySpan<EnemyRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.HpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Hp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.MaxHpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.MaxHp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.BlockState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Block);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.IntentKind);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.IntentDefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.IntentKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.IncomingState);
        Column(ref writer, ColumnType.F32);
        foreach (var row in rows) writer.WriteF32(row.Incoming);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.IncomingHitsState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.IncomingHits);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteStatuses(ReadOnlySpan<StatusRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.OwnerEntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.StacksState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Stacks);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteOrbs(ReadOnlySpan<OrbRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.PassiveState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Passive);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.EvokeState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Evoke);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteCompanions(ReadOnlySpan<CompanionRow> rows,
        ref PayloadWriter writer, TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.HpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Hp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.BlockState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Block);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WritePlayers(ReadOnlySpan<PlayerRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.CharacterDefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.CharacterKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.HpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Hp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.MaxHpState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.MaxHp);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.GoldState);
        Column(ref writer, ColumnType.I32);
        foreach (var row in rows) writer.WriteI32(row.Gold);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.MaxPotionsState);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.MaxPotions);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteRelics(ReadOnlySpan<RelicRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.CounterState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Counter);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WritePotions(ReadOnlySpan<PotionRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.SlotState);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Slot);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.ChargesState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Charges);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteRun(ReadOnlySpan<RunRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.ActState);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Act);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.FloorState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Floor);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.AscensionState);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Ascension);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.ActDefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.ActKnown);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteRunBosses(ReadOnlySpan<RunBossRow> rows,
        ref PayloadWriter writer, TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.OrderIndex);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
    }

    private static void WriteShop(ReadOnlySpan<ShopRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.PurgeCostState);
        Column(ref writer, ColumnType.I32);
        foreach (var row in rows) writer.WriteI32(row.PurgeCost);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Available);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteShopOffers(ReadOnlySpan<ShopOfferRow> rows,
        ref PayloadWriter writer, TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.CardEntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Kind);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.PriceState);
        Column(ref writer, ColumnType.I32);
        foreach (var row in rows) writer.WriteI32(row.Price);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.StockState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Stock);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Purchasable);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteEvent(ReadOnlySpan<EventRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EventDefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Phase);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Continued);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteEventOptions(ReadOnlySpan<EventOptionRow> rows,
        ref PayloadWriter writer, TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.DefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.DefKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Enabled);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Locked);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.ConsequenceDefId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.ContinuePhase);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteSelect(ReadOnlySpan<SelectRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.MinState);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.Min);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.MaxState);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.Max);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.SelectedCount);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.CanConfirm);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.CanSkip);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Mode);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteSelectCandidates(ReadOnlySpan<SelectCandidateRow> rows,
        ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Selected);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Available);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.OrderIndex);
    }

    private static void WriteMap(ReadOnlySpan<MapRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.CurrentEntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.BootsState);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Boots);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.ActState);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Act);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteMapNodes(ReadOnlySpan<MapNodeRow> rows,
        ref PayloadWriter writer, TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Kind);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.XState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.X);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.YState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Y);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.FloorState);
        Column(ref writer, ColumnType.I16);
        foreach (var row in rows) writer.WriteI16(row.Floor);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Visited);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Available);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteMapEdges(ReadOnlySpan<MapEdgeRow> rows,
        ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.FromEntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.ToEntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Kind);
    }

    private static void WriteTargets(ReadOnlySpan<TargetRow> rows, ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.OwnerEntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.TargetEntityIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.Flags);
    }

    private static void WriteActions(ReadOnlySpan<ActionRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.KindId);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.KindKnown);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8(row.Mapped);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.LabelRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.KindRef));
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.OperandCount);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.PreviewCount);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.ExtraRef));
    }

    private static void WriteOperands(ReadOnlySpan<OperandRow> rows,
        ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.Role);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
    }

    private static void WritePreviews(ReadOnlySpan<PreviewRow> rows,
        ref PayloadWriter writer)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.ActionIdx);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.TargetEntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.DamageState);
        Column(ref writer, ColumnType.F32);
        foreach (var row in rows) writer.WriteF32(row.Damage);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.BlockState);
        Column(ref writer, ColumnType.F32);
        foreach (var row in rows) writer.WriteF32(row.Block);
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.Flags);
    }

    private static void WriteExtensions(ReadOnlySpan<ExtensionRow> rows,
        ref PayloadWriter writer, TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.FieldId);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.FieldRef));
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.OwnerEntityIdx);
        Column(ref writer, ColumnType.U8);
        foreach (var row in rows) writer.WriteU8((byte)row.DType);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.Value);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteObjects(ReadOnlySpan<ObjectRow> rows, ref PayloadWriter writer,
        TextInterner texts)
    {
        Column(ref writer, ColumnType.U16);
        foreach (var row in rows) writer.WriteU16(row.EntityIdx);
        Column(ref writer, ColumnType.U64);
        foreach (var row in rows) writer.WriteU64(row.PublicKey);
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.NameRef));
        Column(ref writer, ColumnType.U32);
        foreach (var row in rows) writer.WriteU32(texts.RemapU(row.TextRef));
    }

    private static void WriteTexts(TextInterner texts, ref PayloadWriter writer)
    {
        writer.Align(4);
        foreach (var offset in texts.Offsets)
        {
            writer.WriteU32(offset);
        }
        writer.WriteBytes(texts.Blob);
    }

    // -- validation ------------------------------------------------------

    private static void Validate(P1v3Frame frame, ReadOnlySpan<int> counts)
    {
        var entities = frame.Entities.Length;
        var texts = frame.Texts.Count;
        if (texts < 1)
        {
            throw new P1v3WireException("wire_text", "text table needs index 0");
        }
        for (var index = 0; index < counts.Length; index++)
        {
            if (counts[index] < 0 || counts[index] > P1v3Wire.MaxRows)
            {
                throw new P1v3WireException("wire_bounds",
                    $"{P1v3Tables.All[index].Name} count exceeds u16");
            }
        }
        if (frame.Scene.Length > 1 || frame.Combat.Length > 1 || frame.Run.Length > 1 ||
            frame.Shop.Length > 1 || frame.Event.Length > 1 || frame.Select.Length > 1 ||
            frame.Map.Length > 1)
        {
            throw new P1v3WireException("wire_bounds", "a single-row surface has more than one row");
        }

        foreach (var row in frame.Entities)
        {
            RequireEnum((byte)row.Kind, (int)EntityKind.ReferenceOnly, "entities.entity_kind");
        }
        foreach (var row in frame.Cards)
        {
            RequireEntity(row.EntityIdx, entities, "cards.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "cards.def_id");
            RequireDefinition(row.EnchantDefId, row.EnchantKnown, "cards.enchant_def_id");
            RequireTri(row.CostState, "cards.cost_state");
            RequireTri(row.DamageState, "cards.damage_state");
            RequireTri(row.BlockState, "cards.block_state");
            RequireTri(row.HitsState, "cards.hits_state");
            RequireTri(row.EnchantAmountState, "cards.enchant_amount_state");
            RequireTextRef(row.NameRef, texts, "cards.name_ref");
            RequireTextRef(row.TextRef, texts, "cards.text_ref");
            RequireFinite(row.Damage, "cards.damage");
            RequireFinite(row.Block, "cards.block");
        }
        foreach (var row in frame.Views)
        {
            RequireEnum((byte)row.Role, (int)ViewRole.Playable, "views.role");
            if ((byte)row.Role == 0)
            {
                throw new P1v3WireException("wire_enum", "views.role cannot be zero");
            }
            RequireEntity(row.EntityIdx, entities, "views.entity_idx");
        }
        RequireViewRanks(frame.Views);
        foreach (var row in frame.Scene)
        {
            RequireEnum((byte)row.Family, (int)SceneFamily.Boss, "scene.family");
            RequireTextRef(row.FamilyRef, texts, "scene.family_ref");
            RequireTextRef(row.NativeKindRef, texts, "scene.native_kind_ref");
            RequireTextRef(row.TextRef, texts, "scene.text_ref");
        }
        foreach (var row in frame.Combat)
        {
            RequireEntity(row.EntityIdx, entities, "combat.entity_idx");
            RequireTri(row.RoundState, "combat.round_state");
            RequireTri(row.TurnState, "combat.turn_state");
            RequireTri(row.EnergyState, "combat.energy_state");
            RequireTri(row.StarsState, "combat.stars_state");
            RequireTri(row.HpState, "combat.hp_state");
            RequireTri(row.MaxHpState, "combat.max_hp_state");
            RequireTri(row.BlockState, "combat.block_state");
        }
        foreach (var row in frame.Enemies)
        {
            RequireEntity(row.EntityIdx, entities, "enemies.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "enemies.def_id");
            RequireDefinition(row.IntentDefId, row.IntentKnown, "enemies.intent_def_id");
            RequireEnum((byte)row.IntentKind, (int)IntentKind.Unknown, "enemies.intent_kind");
            RequireTri(row.HpState, "enemies.hp_state");
            RequireTri(row.MaxHpState, "enemies.max_hp_state");
            RequireTri(row.BlockState, "enemies.block_state");
            RequireTri(row.IncomingState, "enemies.incoming_state");
            RequireTri(row.IncomingHitsState, "enemies.incoming_hits_state");
            RequireTextRef(row.NameRef, texts, "enemies.name_ref");
            RequireTextRef(row.TextRef, texts, "enemies.text_ref");
            RequireFinite(row.Incoming, "enemies.incoming");
        }
        foreach (var row in frame.Statuses)
        {
            RequireEntity(row.OwnerEntityIdx, entities, "statuses.owner_entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "statuses.def_id");
            RequireTri(row.StacksState, "statuses.stacks_state");
            RequireTextRef(row.TextRef, texts, "statuses.text_ref");
        }
        foreach (var row in frame.Orbs)
        {
            RequireEntity(row.EntityIdx, entities, "orbs.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "orbs.def_id");
            RequireTri(row.PassiveState, "orbs.passive_state");
            RequireTri(row.EvokeState, "orbs.evoke_state");
            RequireTextRef(row.TextRef, texts, "orbs.text_ref");
        }
        foreach (var row in frame.Companions)
        {
            RequireEntity(row.EntityIdx, entities, "companions.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "companions.def_id");
            RequireTri(row.HpState, "companions.hp_state");
            RequireTri(row.BlockState, "companions.block_state");
            RequireTextRef(row.TextRef, texts, "companions.text_ref");
        }
        foreach (var row in frame.Players)
        {
            RequireEntity(row.EntityIdx, entities, "player.entity_idx");
            RequireDefinition(row.CharacterDefId, row.CharacterKnown, "player.character_def_id");
            RequireTri(row.HpState, "player.hp_state");
            RequireTri(row.MaxHpState, "player.max_hp_state");
            RequireTri(row.GoldState, "player.gold_state");
            RequireTri(row.MaxPotionsState, "player.max_potions_state");
            RequireTextRef(row.NameRef, texts, "player.name_ref");
            RequireTextRef(row.TextRef, texts, "player.text_ref");
        }
        foreach (var row in frame.Relics)
        {
            RequireEntity(row.EntityIdx, entities, "relics.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "relics.def_id");
            RequireTri(row.CounterState, "relics.counter_state");
            RequireTextRef(row.TextRef, texts, "relics.text_ref");
        }
        foreach (var row in frame.Potions)
        {
            RequireEntity(row.EntityIdx, entities, "potions.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "potions.def_id");
            RequireTri(row.SlotState, "potions.slot_state");
            RequireTri(row.ChargesState, "potions.charges_state");
            RequireTextRef(row.TextRef, texts, "potions.text_ref");
        }
        foreach (var row in frame.Run)
        {
            RequireTri(row.ActState, "run.act_state");
            RequireTri(row.FloorState, "run.floor_state");
            RequireTri(row.AscensionState, "run.ascension_state");
            RequireDefinition(row.ActDefId, row.ActKnown, "run.act_def_id");
            RequireTextRef(row.NameRef, texts, "run.name_ref");
            RequireTextRef(row.TextRef, texts, "run.text_ref");
        }
        foreach (var row in frame.RunBosses)
        {
            RequireDefinition(row.DefId, row.DefKnown, "run_bosses.def_id");
            RequireTextRef(row.NameRef, texts, "run_bosses.name_ref");
        }
        foreach (var row in frame.Shop)
        {
            RequireTri(row.PurgeCostState, "shop.purge_cost_state");
            RequireTextRef(row.TextRef, texts, "shop.text_ref");
        }
        foreach (var row in frame.ShopOffers)
        {
            RequireEntity(row.EntityIdx, entities, "shop_offers.entity_idx");
            RequireOptionalEntity(row.CardEntityIdx, entities, "shop_offers.card_entity_idx");
            RequireEnum((byte)row.Kind, (int)OfferKind.Purge, "shop_offers.kind");
            RequireDefinition(row.DefId, row.DefKnown, "shop_offers.def_id");
            RequireTri(row.PriceState, "shop_offers.price_state");
            RequireTri(row.StockState, "shop_offers.stock_state");
            RequireTextRef(row.TextRef, texts, "shop_offers.text_ref");
        }
        foreach (var row in frame.Event)
        {
            RequireDefinition(row.EventDefId, row.DefKnown, "event.event_def_id");
            RequireTextRef(row.NameRef, texts, "event.name_ref");
            RequireTextRef(row.TextRef, texts, "event.text_ref");
        }
        foreach (var row in frame.EventOptions)
        {
            RequireEntity(row.EntityIdx, entities, "event_options.entity_idx");
            RequireDefinition(row.DefId, row.DefKnown, "event_options.def_id");
            RequireTextRef(row.NameRef, texts, "event_options.name_ref");
            RequireTextRef(row.TextRef, texts, "event_options.text_ref");
        }
        foreach (var row in frame.Select)
        {
            RequireTri(row.MinState, "select.min_state");
            RequireTri(row.MaxState, "select.max_state");
            RequireEnum((byte)row.Mode, (int)SelectMode.Purge, "select.mode");
            RequireTextRef(row.TextRef, texts, "select.text_ref");
        }
        var candidateOrder = 0;
        foreach (var row in frame.SelectCandidates)
        {
            RequireEntity(row.EntityIdx, entities, "select_candidates.entity_idx");
            if (row.OrderIndex != candidateOrder)
            {
                throw new P1v3WireException("wire_rank",
                    $"select_candidates order {row.OrderIndex} != {candidateOrder}");
            }
            candidateOrder++;
        }
        foreach (var row in frame.Map)
        {
            RequireOptionalEntity(row.CurrentEntityIdx, entities, "map.current_entity_idx");
            RequireTri(row.BootsState, "map.boots_state");
            RequireTri(row.ActState, "map.act_state");
            RequireTextRef(row.TextRef, texts, "map.text_ref");
        }
        foreach (var row in frame.MapNodes)
        {
            RequireEntity(row.EntityIdx, entities, "map_nodes.entity_idx");
            RequireEnum((byte)row.Kind, (int)MapNodeKind.Unknown, "map_nodes.kind");
            RequireTri(row.XState, "map_nodes.x_state");
            RequireTri(row.YState, "map_nodes.y_state");
            RequireTri(row.FloorState, "map_nodes.floor_state");
            RequireTextRef(row.TextRef, texts, "map_nodes.text_ref");
        }
        foreach (var row in frame.MapEdges)
        {
            RequireEntity(row.FromEntityIdx, entities, "map_edges.from_entity_idx");
            RequireEntity(row.ToEntityIdx, entities, "map_edges.to_entity_idx");
        }
        foreach (var row in frame.Targets)
        {
            RequireEntity(row.OwnerEntityIdx, entities, "targets.owner_entity_idx");
            RequireEntity(row.TargetEntityIdx, entities, "targets.target_entity_idx");
        }
        var operandTotal = 0;
        var previewTotal = 0;
        var operandCursor = 0;
        var previewCursor = 0;
        for (var actionIndex = 0; actionIndex < frame.Actions.Length; actionIndex++)
        {
            var row = frame.Actions[actionIndex];
            RequireDefinition(row.KindId, row.KindKnown, "actions.kind_id");
            if (row.Mapped > 1)
            {
                throw new P1v3WireException("wire_enum", "actions.mapped must be 0/1");
            }
            RequireTextRef(row.LabelRef, texts, "actions.label_ref");
            RequireTextRef(row.KindRef, texts, "actions.kind_ref");
            RequireTextRef(row.ExtraRef, texts, "actions.extra_ref");
            operandTotal += row.OperandCount;
            previewTotal += row.PreviewCount;
            for (var preview = 0; preview < row.PreviewCount; preview++)
            {
                if (previewCursor + preview >= frame.Previews.Length ||
                    frame.Previews[previewCursor + preview].ActionIdx != actionIndex)
                {
                    throw new P1v3WireException("wire_bounds",
                        "previews are not grouped by action");
                }
            }
            previewCursor += row.PreviewCount;
            operandCursor += row.OperandCount;
        }
        if (operandTotal != frame.Operands.Length)
        {
            throw new P1v3WireException("wire_bounds",
                "action operand counts do not sum to operands");
        }
        if (previewTotal != frame.Previews.Length || previewCursor != frame.Previews.Length)
        {
            throw new P1v3WireException("wire_bounds",
                "action preview counts do not sum to previews");
        }
        foreach (var row in frame.Operands)
        {
            RequireEnum((byte)row.Role, (int)OperandRole.Ref, "operands.role");
            if ((byte)row.Role == 0)
            {
                throw new P1v3WireException("wire_enum", "operands.role cannot be zero");
            }
            RequireEntity(row.EntityIdx, entities, "operands.entity_idx");
        }
        foreach (var row in frame.Previews)
        {
            RequireOptionalEntity(row.TargetEntityIdx, entities, "previews.target_entity_idx");
            RequireTri(row.DamageState, "previews.damage_state");
            RequireTri(row.BlockState, "previews.block_state");
            RequireFinite(row.Damage, "previews.damage");
            RequireFinite(row.Block, "previews.block");
        }
        foreach (var row in frame.Extensions)
        {
            RequireEnum((byte)row.DType, (int)ExtensionDType.Ref, "extensions.dtype");
            if ((byte)row.DType == 0)
            {
                throw new P1v3WireException("wire_enum", "extensions.dtype cannot be zero");
            }
            RequireTextRef(row.FieldRef, texts, "extensions.field_ref");
            RequireTextRef(row.TextRef, texts, "extensions.text_ref");
            if (((row.FieldId == 0) == (row.FieldRef == 0)))
            {
                throw new P1v3WireException("wire_extension",
                    "extension needs exactly one field id/ref");
            }
            if (row.OwnerEntityIdx > entities)
            {
                throw new P1v3WireException("wire_bounds",
                    "extension owner is outside the row");
            }
            if ((byte)row.DType == (byte)ExtensionDType.Text &&
                row.TextRef >= texts)
            {
                throw new P1v3WireException("wire_bounds",
                    "extension TEXT ref is outside the row");
            }
            if ((byte)row.DType == (byte)ExtensionDType.Ref && row.Value >= (ulong)entities)
            {
                throw new P1v3WireException("wire_bounds",
                    "extension REF is outside the entity table");
            }
        }
        foreach (var row in frame.Objects)
        {
            RequireEntity(row.EntityIdx, entities, "objects.entity_idx");
            RequireTextRef(row.NameRef, texts, "objects.name_ref");
            RequireTextRef(row.TextRef, texts, "objects.text_ref");
        }
    }

    private static void RequireViewRanks(ReadOnlySpan<ViewRow> views)
    {
        Span<int> seen = stackalloc int[12];
        foreach (var row in views)
        {
            var role = (byte)row.Role;
            if (seen[role] != row.OrderIndex)
            {
                throw new P1v3WireException("wire_rank",
                    $"views role {role} order {row.OrderIndex} is not ranked 0..n-1");
            }
            seen[role]++;
        }
    }

    private static void RequireEnum(int value, int max, string name)
    {
        if (value < 0 || value > max)
        {
            throw new P1v3WireException("wire_enum", $"{name} has a value outside its enum");
        }
    }

    private static void RequireTri(TriState value, string name)
    {
        if ((byte)value > (byte)TriState.Value)
        {
            throw new P1v3WireException("wire_enum", $"{name} has an invalid tri-state");
        }
    }

    private static void RequireEntity(ushort value, int count, string name)
    {
        if (value >= count)
        {
            throw new P1v3WireException("wire_bounds",
                $"{name} references entity {value} >= {count}");
        }
    }

    private static void RequireOptionalEntity(ushort value, int count, string name)
    {
        if (value != P1v3Wire.NoneEntity && value >= count)
        {
            throw new P1v3WireException("wire_bounds",
                $"{name} references an entity outside the row");
        }
    }

    private static void RequireTextRef(uint value, int count, string name)
    {
        if (value >= count)
        {
            throw new P1v3WireException("wire_bounds", $"{name} references text beyond the row");
        }
    }

    private static void RequireDefinition(ushort id, byte known, string name)
    {
        if (known > 1)
        {
            throw new P1v3WireException("wire_enum", $"{name} known flag must be 0/1");
        }
        if ((id != 0) != (known != 0))
        {
            throw new P1v3WireException("wire_definition", $"{name} and its known flag disagree");
        }
    }

    private static void RequireFinite(float value, string name)
    {
        if (!float.IsFinite(value))
        {
            throw new P1v3WireException("wire_number", $"{name} has a non-finite value");
        }
    }

    public void Dispose()
    {
        if (_buffer.Length != 0)
        {
            ArrayPool<byte>.Shared.Return(_buffer, clearArray: false);
            _buffer = Array.Empty<byte>();
        }
        if (_scratch.Length != 0)
        {
            ArrayPool<byte>.Shared.Return(_scratch, clearArray: false);
            _scratch = Array.Empty<byte>();
        }
    }
}

internal ref struct PayloadWriter
{
    private readonly Span<byte> _buffer;

    public PayloadWriter(Span<byte> buffer)
    {
        _buffer = buffer;
        Position = 0;
    }

    public int Position { get; private set; }

    public void Align(int alignment) =>
        Position = (Position + alignment - 1) & ~(alignment - 1);

    public void WriteU8(byte value) => _buffer[Position++] = value;

    public void WriteU16(ushort value)
    {
        BinaryPrimitives.WriteUInt16LittleEndian(_buffer[Position..], value);
        Position += 2;
    }

    public void WriteU32(uint value)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(_buffer[Position..], value);
        Position += 4;
    }

    public void WriteU64(ulong value)
    {
        BinaryPrimitives.WriteUInt64LittleEndian(_buffer[Position..], value);
        Position += 8;
    }

    public void WriteI16(short value)
    {
        BinaryPrimitives.WriteInt16LittleEndian(_buffer[Position..], value);
        Position += 2;
    }

    public void WriteI32(int value)
    {
        BinaryPrimitives.WriteInt32LittleEndian(_buffer[Position..], value);
        Position += 4;
    }

    public void WriteF32(float value)
    {
        BinaryPrimitives.WriteInt32LittleEndian(_buffer[Position..],
            BitConverter.SingleToInt32Bits(value));
        Position += 4;
    }

    public void WriteBytes(ReadOnlySpan<byte> value)
    {
        value.CopyTo(_buffer[Position..]);
        Position += value.Length;
    }
}

internal static class Crc32
{
    private static readonly uint[] Table = BuildTable();

    private static uint[] BuildTable()
    {
        var table = new uint[256];
        for (uint index = 0; index < table.Length; index++)
        {
            var value = index;
            for (var bit = 0; bit < 8; bit++)
            {
                value = (value & 1) != 0 ? 0xEDB88320u ^ (value >> 1) : value >> 1;
            }
            table[index] = value;
        }
        return table;
    }

    public static uint Compute(ReadOnlySpan<byte> data)
    {
        var crc = 0xFFFFFFFFu;
        foreach (var value in data)
        {
            crc = Table[(crc ^ value) & 0xFF] ^ (crc >> 8);
        }
        return crc ^ 0xFFFFFFFFu;
    }
}

internal static class TextInternerExtensions
{
    public static uint RemapU(this TextInterner texts, uint reference) =>
        (uint)texts.Remap((int)reference);
}
