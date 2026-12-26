// Minimal engine surface for type loading and the game's logger in this test process.
namespace Godot;

public struct Color
{
    public Color(string color) {}
}

public static class OS
{
    public static string[] GetCmdlineArgs() => ["--headless"];
    public static bool HasFeature(string feature) => false;
}

public static class GD
{
    public static void Print(string text) => Console.Error.WriteLine(text);
    public static void PrintErr(string text) => Console.Error.WriteLine(text);
}

// Settings migration registration converts controller binding names in both directions.
public sealed class StringName(string value)
{
    public static implicit operator StringName(string s) => new(s);
    public static implicit operator string(StringName s) => s.ToString();
    public override string ToString() => value;
}

public struct Vector2
{
    public Vector2(float x, float y) {}
    public static Vector2 Zero => default;
}
public struct Vector2I {}
public class Node {}
public class Control : Node {}
public class FlowContainer : Control {}
public class Node2D : Node { public Vector2 Position { get; set; } }
public class Window : Node {}
public class GodotObject { public static bool IsInstanceValid(GodotObject o) => o != null; }
public class Resource : GodotObject {}
public class PackedScene : Resource
{
    public enum GenEditState {}
    public T Instantiate<T>(GenEditState state) => throw new NotSupportedException();
}
public class Texture2D : Resource {}
public class CompressedTexture2D : Texture2D {}
public class AtlasTexture : Texture2D {}

// In-memory placeholders for icons used by Neow option tooltips.
public static class ResourceLoader
{
    public enum CacheMode {}
    public static bool Exists(string path, string hint) => false;
    public static T Load<T>(string path, string? hint, CacheMode mode) =>
        path.EndsWith(".png", StringComparison.Ordinal)
            ? (T)(object)new CompressedTexture2D()
            : throw new NotSupportedException(path);
}
