"""Run from the project root with python -m tests.native.check [--library DIR]."""
import argparse
import json
import os
from uuid import UUID
from pathlib import Path
import subprocess

from spire.games import verify_client_copy
from spire.library import Library


def compare_opening(native, package, work):
    from client.verify import verify
    report = json.loads((work / "report.json").read_bytes())
    session = UUID(report["session"])
    launch = report["observer"]
    if (work.name != str(session) or report["package"] != package.name
            or not report["ok"] or not report["route"] or not report["shared_unchanged"]
            or not report["restoration_verified"] or not launch["steam_disabled"]):
        raise ValueError("expected a verified isolated session")
    with (work / "observer.stdout").open() as stream:
        recorded = verify(package, stream, launch["pid"], session)
    opening = recorded["opening"]
    if (not opening or not opening["complete"] or launch["replies"] != opening["replies"]
            or native["game_sha256"] != recorded["loaded"]["game"]["sha256"]):
        raise ValueError("unmatched opening or build")
    events = {a["kind"]: a["data"] for a in recorded["actions"]}
    rows = [n for n in native["neow"] if n["selected"] == opening["slot"]]
    if len(rows) != 1:
        raise ValueError("no unique research case for the selected instance")
    observed = dict(**opening["run"], options=events["choose"]["options"],
                    accepted=events["upgrade"]["accepted"], deck=events["upgrade"]["deck"],
                    slots=events["upgrade"]["options"], selected=opening["slot"],
                    levels=opening["levels"], inventory=events["proceed"]["inventory"])
    differences = [k for k, v in observed.items() if rows[0][k] != v]
    if differences or not rows[0]["finished"]:
        raise ValueError(f"unfinished event or different opening fields: {differences}")
    return dict(package=package.name, session=str(session), compared=list(observed),
                selected=opening["slot"], levels=opening["levels"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path,
                        default=Path.home() / ".local/share/spireagent/retained")
    parser.add_argument("--opening", action="append", type=Path, help="isolated client work directory")
    parser.add_argument("--package", type=Path, help="the exact client test package")
    args = parser.parse_args()
    if bool(args.opening) != bool(args.package):
        parser.error("--opening and --package must be given together")
    client = verify_client_copy(
        Library(args.library), "mac-115-5b7e59a8",
        expected_sha256="64b74717ea754327dd1ca9b567234070a646fbece6b0c81c7b3a9a3ddd76795f",
    )
    dll = (Path(client["copy_root"]) / "SlayTheSpire2.app/Contents/Resources"
           / "data_sts2_macos_arm64/sts2.dll")
    env = dict(os.environ, DOTNET_GENERATE_ASPNET_CERTIFICATE="false",
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_PROCESSOR_COUNT="1",
               DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="true")
    here = Path(__file__).resolve().parent
    subprocess.run(["dotnet", "build", "Treasure.csproj", f"-p:GameAssembly={dll}",
                    "--nologo", "-v:q"], cwd=here, env=env, check=True)
    run = subprocess.run(["dotnet", "bin/Debug/net9.0/GodotSharp.dll", dll],
                         cwd=here, env=env, check=True, stdout=subprocess.PIPE, text=True)
    native = json.loads(run.stdout.strip().splitlines()[-1])
    if args.opening:
        native["matched_openings"] = [compare_opening(native, args.package, w) for w in args.opening]
    print(json.dumps(native))


if __name__ == "__main__":
    main()
