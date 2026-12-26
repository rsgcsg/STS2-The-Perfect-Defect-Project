"""Build the offline observer package. Never install it or launch a client."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

from spire.games import verify_client_copy
from spire.library import Library

NAME = "mac-115-5b7e59a8"
PIN = "64b74717ea754327dd1ca9b567234070a646fbece6b0c81c7b3a9a3ddd76795f"
HERE = Path(__file__).resolve().parent
MOD = "SpireObserver"
COMBAT_VERSION = "0.10.2"
POLICY_VERSION = "0.11.0"
SHOP_VERSIONS = ("0.10.0", "0.10.1", COMBAT_VERSION)
TREASURE_VERSIONS = ("0.9.0", *SHOP_VERSIONS)
EVENT_VERSIONS = ("0.8.0", *TREASURE_VERSIONS)
ROOM_VERSIONS = ("0.7.0", *EVENT_VERSIONS)
COMBAT_VERSIONS = ("0.5.0", "0.6.0", POLICY_VERSION, *ROOM_VERSIONS)
CONTROL_VERSIONS = ("0.4.0", *COMBAT_VERSIONS)


def package_id(receipt):
    return sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()


def build(library: Library, *, route=False, combat=False, policy=False) -> Path:
    if policy and not combat:
        raise ValueError("--policy requires --combat")
    if route and combat:
        raise ValueError("select one control package")
    game = verify_client_copy(library, NAME, expected_sha256=PIN)
    managed = Path(game["copy_root"]) / "SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64"
    env = dict(os.environ, DOTNET_GENERATE_ASPNET_CERTIFICATE="false", DOTNET_PROCESSOR_COUNT="1",
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="true")
    with tempfile.TemporaryDirectory() as scratch:
        if policy:
            from client.projector import projector
            projector(library, Path(scratch))
        subprocess.run(["dotnet", "build", f"{MOD}.csproj", "-c", "Release", f"-p:Route={str(route).lower()}",
                        f"-p:Combat={str(combat).lower()}", "--no-incremental",
                        f"-p:ProjectorDir={scratch if policy else ''}",
                        f"-p:GameDir={managed}", "-v:q", "--nologo"], env=env, cwd=HERE, check=True)
    files = {f"{MOD}.dll": (HERE / "bin/Release/net9.0" / f"{MOD}.dll").read_bytes(),
             f"{MOD}.json": (HERE / f"{MOD}.json").read_bytes()}
    if route or combat:
        mod = json.loads(files[f"{MOD}.json"])
        mod.update(version=POLICY_VERSION if policy else COMBAT_VERSION if combat else "0.4.0", affects_gameplay=True,
                   name="Spire Combat Test" if combat else "Spire Route Test",
                   description="Automated offline single-player test. Controls a fresh run.")
        files[f"{MOD}.json"] = json.dumps(mod, indent=2).encode()
    receipt = dict(client=PIN, game=game["game_sha256"], godot=game["godotsharp_sha256"],
                   executable_sha256=game["executable_sha256"],
                   observer=sha256(files[f"{MOD}.dll"]).hexdigest(),
                   manifest_sha256=sha256(files[f"{MOD}.json"]).hexdigest(),
                   version=json.loads(files[f"{MOD}.json"])["version"])
    target = HERE.parent / ".local/client" / package_id(receipt)
    if target.resolve() != target:
        raise ValueError("linked package destination")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / target.name
        (stage / MOD).mkdir(parents=True)
        for name, data in files.items():
            (stage / MOD / name).write_bytes(data)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if not target.exists():
            stage.rename(target)
    read_package(target)
    return target


def read_package(path: Path) -> dict:
    receipt = json.loads((path / "receipt.json").read_bytes())
    if package_id(receipt) != path.name or receipt["client"] != PIN:
        raise ValueError("wrong observer package receipt")
    expected = {f"{MOD}.dll": receipt["observer"], f"{MOD}.json": receipt["manifest_sha256"]}
    folder = path / MOD
    if folder.is_symlink() or {f.name for f in folder.iterdir()} != set(expected):
        raise ValueError("unexpected observer package contents")
    for name, digest in expected.items():
        file = folder / name
        if file.is_symlink() or not file.is_file() or sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"observer package changed: {name}")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path.home() / ".local/share/spireagent/retained")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--combat", action="store_true", help="build the first encounter test")
    mode.add_argument("--route", action="store_true", help="build the separate gameplay test")
    parser.add_argument("--policy", action="store_true", help="project the first combat decision using the pinned P1v3 writer")
    args = parser.parse_args()
    print(build(Library(args.library), route=args.route, combat=args.combat, policy=args.policy))
