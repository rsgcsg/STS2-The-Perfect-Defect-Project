using System.Buffers;
using System.Text;

namespace DirectHost.Core.P1v3;

public sealed class P1v3WireException : Exception
{
    public P1v3WireException(string code, string detail = "")
        : base(string.IsNullOrEmpty(detail) ? code : $"{code}: {detail}")
    {
        Code = code;
    }

    public string Code { get; }
}

/// <summary>
/// Append-only UTF-8 text interner.  Index 0 is always the empty string.  On
/// seal, refs are sorted by Unicode scalar value and remapped, matching
/// <c>python/stpd/p1/v3/encode.py::_Texts.build_sorted</c>, so interning order
/// (for example, a shuffled hidden draw pile) cannot leak into the bytes.
/// </summary>
public sealed class TextInterner : IDisposable
{
    private readonly List<string> _values = new() { string.Empty };
    private readonly Dictionary<string, int> _index = new(StringComparer.Ordinal)
    {
        [string.Empty] = 0,
    };

    private uint[] _offsets = Array.Empty<uint>();
    private byte[] _blob = Array.Empty<byte>();
    private int[] _remap = Array.Empty<int>();
    private bool _sealed;
    private bool _frozen;

    public int Count => _values.Count;

    public int Add(string? text)
    {
        if (_frozen)
        {
            throw new P1v3WireException("text_frozen",
                "text table is frozen after the frame is built");
        }
        if (string.IsNullOrEmpty(text))
        {
            return 0;
        }
        if (_index.TryGetValue(text, out var known))
        {
            return known;
        }
        if (_values.Count >= P1v3Wire.MaxRows)
        {
            throw new P1v3WireException("text_overflow", "text table exceeds u16 count");
        }
        var reference = _values.Count;
        _values.Add(text);
        _index[text] = reference;
        _sealed = false;
        return reference;
    }

    public string Text(int reference)
    {
        if ((uint)reference >= (uint)_values.Count)
        {
            throw new P1v3WireException("text_ref", $"text ref {reference} out of range");
        }
        return _values[reference];
    }

    public int Remap(int oldReference)
    {
        if (!_sealed)
        {
            throw new InvalidOperationException("text table must be sealed before remap");
        }
        if ((uint)oldReference >= (uint)_remapLength)
        {
            throw new P1v3WireException("text_ref", $"text ref {oldReference} out of range");
        }
        return _remap[oldReference];
    }

    public ReadOnlySpan<uint> Offsets => _offsets.AsSpan(0, _offsetsLength);
    public ReadOnlySpan<byte> Blob => _blob.AsSpan(0, _blobLength);

    public void Freeze()
    {
        Seal();
        _frozen = true;
    }

    public void Seal()
    {
        if (_sealed)
        {
            return;
        }
        var count = _values.Count;
        var order = ArrayPool<int>.Shared.Rent(Math.Max(1, count - 1));
        try
        {
            var length = 0;
            for (var index = 1; index < count; index++)
            {
                order[length++] = index;
            }
            Array.Sort(order, 0, length, new ScalarComparer(_values));

            var remap = ArrayPool<int>.Shared.Rent(Math.Max(1, count));
            var offsets = ArrayPool<uint>.Shared.Rent(Math.Max(2, count + 1));
            remap[0] = 0;
            offsets[0] = 0;
            ulong total = 0;
            for (var newIndex = 1; newIndex < count; newIndex++)
            {
                var oldIndex = order[newIndex - 1];
                var text = _values[oldIndex];
                // Index 0 is the empty string, so offsets[0] and offsets[1] are
                // both zero and the first non-empty text begins at byte 0.
                offsets[newIndex] = (uint)total;
                var byteCount = Encoding.UTF8.GetByteCount(text);
                total += (ulong)byteCount;
                if (total > uint.MaxValue)
                {
                    throw new P1v3WireException("text_overflow", "text blob exceeds u32");
                }
                remap[oldIndex] = newIndex;
            }
            offsets[count] = (uint)total;

            var blob = ArrayPool<byte>.Shared.Rent((int)Math.Max(1, total));
            var position = 0;
            try
            {
                for (var newIndex = 1; newIndex < count; newIndex++)
                {
                    var text = _values[order[newIndex - 1]];
                    var written = Encoding.UTF8.GetBytes(text, blob.AsSpan(position));
                    position += written;
                }
            }
            catch (EncoderFallbackException error)
            {
                throw new P1v3WireException("wire_text", $"text is not valid UTF-16/UTF-8: {error.Message}");
            }

            ReturnOldBuffers();
            _remap = remap;
            _offsets = offsets;
            _blob = blob;
            _remapLength = count;
            _offsetsLength = count + 1;
            _blobLength = position;
            _sealed = true;
        }
        catch
        {
            ArrayPool<int>.Shared.Return(order, clearArray: false);
            throw;
        }
    }

    private int _remapLength;
    private int _offsetsLength;
    private int _blobLength;

    private void ReturnOldBuffers()
    {
        if (_remap.Length != 0)
        {
            ArrayPool<int>.Shared.Return(_remap, clearArray: false);
        }
        if (_offsets.Length != 0)
        {
            ArrayPool<uint>.Shared.Return(_offsets, clearArray: false);
        }
        if (_blob.Length != 0)
        {
            ArrayPool<byte>.Shared.Return(_blob, clearArray: false);
        }
    }

    public void Dispose()
    {
        ReturnOldBuffers();
        _remap = Array.Empty<int>();
        _offsets = Array.Empty<uint>();
        _blob = Array.Empty<byte>();
        _sealed = false;
        _frozen = true;
    }

    private sealed class ScalarComparer : IComparer<int>
    {
        private readonly List<string> _source;

        public ScalarComparer(List<string> source) => _source = source;

        public int Compare(int left, int right) =>
            CompareScalars(_source[left], _source[right]);
    }

    private static int CompareScalars(string left, string right)
    {
        var leftOffset = 0;
        var rightOffset = 0;
        while (leftOffset < left.Length && rightOffset < right.Length)
        {
            var leftStatus = Rune.DecodeFromUtf16(left.AsSpan(leftOffset), out var leftRune,
                out var leftConsumed);
            var rightStatus = Rune.DecodeFromUtf16(right.AsSpan(rightOffset), out var rightRune,
                out var rightConsumed);
            if (leftStatus != OperationStatus.Done || rightStatus != OperationStatus.Done)
            {
                throw new P1v3WireException("wire_text", "text contains an invalid UTF-16 sequence");
            }
            if (leftRune.Value != rightRune.Value)
            {
                return leftRune.Value < rightRune.Value ? -1 : 1;
            }
            leftOffset += leftConsumed;
            rightOffset += rightConsumed;
        }
        return (left.Length - leftOffset).CompareTo(right.Length - rightOffset);
    }
}
