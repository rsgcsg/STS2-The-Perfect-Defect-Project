using System.Buffers;

namespace DirectHost.Core.P1v3;

/// <summary>A growable list over <see cref="ArrayPool{T}"/> storage.</summary>
public sealed class PooledList<T> : IDisposable where T : struct
{
    private T[] _items;
    private int _count;

    public PooledList(int initialCapacity = 64)
    {
        _items = ArrayPool<T>.Shared.Rent(Math.Max(1, initialCapacity));
    }

    public int Count => _count;

    public Span<T> Items => _items.AsSpan(0, _count);

    public ref T this[int index] => ref _items[index];

    public void Add(in T item)
    {
        if (_count == _items.Length)
        {
            Grow();
        }
        _items[_count++] = item;
    }

    public void AddRange(ReadOnlySpan<T> items)
    {
        Ensure(_count + items.Length);
        items.CopyTo(_items.AsSpan(_count));
        _count += items.Length;
    }

    public void Clear() => _count = 0;

    private void Ensure(int size)
    {
        if (size <= _items.Length)
        {
            return;
        }
        var next = ArrayPool<T>.Shared.Rent(Math.Max(size, _items.Length * 2));
        _items.AsSpan(0, _count).CopyTo(next);
        ArrayPool<T>.Shared.Return(_items, clearArray: false);
        _items = next;
    }

    private void Grow() => Ensure(_items.Length * 2);

    public void Dispose()
    {
        var items = _items;
        _items = Array.Empty<T>();
        _count = 0;
        if (items.Length != 0)
        {
            ArrayPool<T>.Shared.Return(items, clearArray: false);
        }
    }
}
