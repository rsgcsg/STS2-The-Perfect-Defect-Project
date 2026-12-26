"""Select only the pure P1v3 projection and the policy vocabulary from pinned material."""
from pathlib import Path

from spire.library import Library
from spire.p1 import Vocabulary

SOURCE = "7043823f59b36ab10cb1a5d991344b2453678bb04c1cf60b999a714218979723"
POLICY = "8c1c08c58f0ebf6f4b43b3b7b4e4176da6e401b41e2bd9b078c520596567feb9"
VOCAB = "d2ea6b6a69d550e5ce700e1bdda7f37ee43ab23da33e1e3ed6a5f441e53227fb"


def projector(library: Library, root: Path):
    source = "source/decisions-111"
    core = "components/direct-host/DirectHost.Core/"
    host = ("DefVocab", "DirectHostContracts", "NativeCatalog", "P1ActionBinding", "P1ActionLowering", "ShadowParity")
    files = [core+"Host/"+name+".cs" for name in host]
    spec = library.read(source, expected_sha256=SOURCE)
    files += [k for k in spec["set"]["files"] if k.startswith(core+"P1v3/") and k.endswith(".cs")]
    files += ["src/Sts2Headless/NativeDirect"+name+".cs" for name in ("Projection", "TypedProjection", "Capture")]
    files += [core+"Host/DirectBinaryTransport.cs", "src/Sts2Headless/Sts2NativeBridge.cs"]
    library.restore(source, root/"writer", expected_sha256=SOURCE, files=files)
    # Retain only the data definitions from this pinned mixed file. The
    # RunSimulator, game-dependent card reader and all host binaries stay out.
    path = root/"writer/src/Sts2Headless/NativeDirectCapture.cs"
    declarations = path.read_text().split("internal sealed class NativeDirectCapture", 1)[1]
    declarations = declarations.split("/// <summary>\n/// Typed card-face reader", 1)[0]
    path.write_text("namespace Sts2Headless;\ninternal sealed class NativeDirectCapture"+declarations)
    path = root/"writer/src/Sts2Headless/Sts2NativeBridge.cs"
    tracker = path.read_text().split("internal sealed class IntentHistoryTracker", 1)[1].split("#endif", 1)[0]
    path.write_text("namespace Sts2Headless;\ninternal sealed class IntentHistoryTracker"+tracker)
    # P1ActionBinding needs this enum. Do not include transport code.
    path = root/"writer"/core/"Host/DirectBinaryTransport.cs"
    enum = path.read_text().split("public enum DirectReceiptStatus", 1)[1].split("}", 1)[0]
    path.write_text("namespace DirectHost.Core.Host;\npublic enum DirectReceiptStatus"+enum+"}")
    # Project only typed combat. Exclude the dictionary oracle, non-combat
    # dispatch, and the old host assembly friendship from the client DLL.
    path = root/"writer/src/Sts2Headless/NativeDirectProjection.cs"
    text = path.read_text()

    def section(start, stop):
        begin = text.index(start)
        return text[begin:text.index(stop, begin)]

    path.write_text(text[:text.index("[assembly:")]
                    + section("namespace Sts2Headless;", "    internal static NativeDirectProjection Project(")
                    + section("    internal static void AddPotionPlans(", "    private static void BuildMapCatalog(")
                    + section("    internal static int LookupDefId(", "    internal static (ushort DefId")
                    + text[text.index("    internal static void AddPlan("):])
    path = root/"writer/src/Sts2Headless/NativeDirectTypedProjection.cs"
    text = path.read_text()
    path.write_text(text[:text.index('        if (state.Decision == "map_select")')]
                    + section('        if (state.Decision != "combat_play")', "internal static class NativeTypedMapProjector")
                    + "#endif\n")
    library.restore("once6-1202", root/"definitions", expected_sha256=POLICY, files=["vocab.json"])
    if Vocabulary.loads((root/"definitions/vocab.json").read_bytes()).digest != VOCAB:
        raise ValueError("wrong transfer vocabulary")
