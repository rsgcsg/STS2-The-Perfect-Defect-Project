"""Check the real writer, reader and actor inputs on a synthetic decision. Never launch the game."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from client.build import HERE, MOD, NAME, PIN
from client.projector import projector
from spire.games import verify_client_copy
from spire.library import Library
from spire.p1 import Vocabulary, wire
from spire.p1.schema import OperandRole, ViewRole
from spire.players.actor import ActorConfig
from spire.players.features import prepare


def public_key(alias):
    # NativeDirectProjector.PublicKey. Only these local ASCII aliases.
    value = 14695981039346656037
    for char in alias:
        value = ((value ^ ord(char)) * 1099511628211) % (1 << 64)
    return value


def check(library, root):
    game = verify_client_copy(library, NAME, expected_sha256=PIN)
    managed = Path(game["copy_root"]) / "SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64"
    projector(library, root)
    client = root/"client"
    client.mkdir()
    for path in [*HERE.glob("*.cs"), HERE/f"{MOD}.csproj", Path(__file__).with_name("Program.cs")]:
        shutil.copyfile(path, client/path.name)
    (root/"native115").mkdir()
    shutil.copyfile(HERE.parent/"native115/TreasureOffer.cs", root/"native115/TreasureOffer.cs")
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_GENERATE_ASPNET_CERTIFICATE="false",
               DOTNET_PROCESSOR_COUNT="1", DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="true")
    subprocess.run(["dotnet", "build", f"client/{MOD}.csproj", "-c", "Release", "-p:OutputType=Exe",
                    "-p:Combat=true", f"-p:ProjectorDir={root}", f"-p:GameDir={managed}", "--nologo",
                    "-v:q"], check=True, cwd=root, env=env)
    subprocess.run(["dotnet", f"client/bin/Release/net9.0/{MOD}.dll"], check=True, cwd=root, env=env)
    frame = (root/"row").read_bytes()
    vocab = Vocabulary.loads((root/"definitions/vocab.json").read_bytes())
    row = wire.unpack_wire_row(frame, vocabulary=vocab)
    hand = row.views.entity_idx[row.views.role == ViewRole.HAND].tolist()
    # Wire entities may be sorted differently from the live target list.
    enemies = dict(zip(row.enemies.public_key.tolist(), row.enemies.entity_idx.tolist()))
    left, right = (enemies[public_key(f"enemy{i}")] for i in range(2))
    cards = dict(zip(row.cards.public_key.tolist(), row.cards.entity_idx.tolist()))
    kinds = [vocab.identifier("action", int(i)) for i in row.actions.kind_id]
    wanted = [hand[0], left, hand[0], right, hand[1], left, hand[1], right, hand[2]]
    if (kinds != ["combat.play_card"]*5 + ["combat.end_turn"]
            or hand != [cards[public_key(f"hand{i}")] for i in range(3)]
            or row.actions.operand_count.tolist() != [2, 2, 2, 2, 1, 0]
            or row.operands.role.tolist() != [OperandRole.CARD, OperandRole.TARGET]*4 + [OperandRole.CARD]
            or row.operands.entity_idx.tolist() != wanted
            or len(set(wanted)) != 5 or row.previews.damage.tolist() != [6, 6, 9, 9]):
        raise ValueError("writer changed the bound card, target or preview")
    batch = prepare(frame, vocab, ActorConfig(), step=0, budget=1)
    if batch.action_valid[0].nonzero().flatten().tolist() != list(range(6)):
        raise ValueError("actor input lost or reordered an action")
    return dict(synthetic=True, actions=len(kinds), wire_bytes=len(frame), rejected_swaps=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path.home()/".local/share/spireagent/retained")
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(check(Library(parser.parse_args().library), Path(temp))))
