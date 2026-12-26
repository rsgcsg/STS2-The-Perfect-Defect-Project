"""Reproduce a retained host without using any of its compiled outputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from spire.library import Library
from . import _BIN, _BUILD, _host_identity
from .target import research_game

_PRODUCTS = tuple(_BIN + f for f in ("GodotSharp.dll", "Sts2Headless.dll",
                                      "Sts2Headless.deps.json", "Sts2Headless.runtimeconfig.json"))


def _build(project, spec, log):
    # MSBuild projects execute code. Only run a source set pinned by the caller.
    revision = spec["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected an upstream revision")
    env = dict(os.environ, DOTNET_CLI_HOME=str(log.parent / ".dotnet"),
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1",
               DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="true",
               NUGET_PACKAGES=str(log.parent / ".nuget"))
    sdk = subprocess.run(["dotnet", "--version"], cwd=project, env=env, capture_output=True, text=True)
    if sdk.returncode or sdk.stdout.strip() != spec["sdk"]:
        raise ValueError(f"select .NET SDK {spec['sdk']} for this host")
    args = ["dotnet", "build", "src/Sts2Headless/Sts2Headless.csproj", "-c", "Release",
            "-p:EnableSourceControlManagerQueries=false", "-p:EmbedUntrackedSources=false",
            "-p:NuGetAudit=false", "-p:UseSharedCompilation=false", "-p:SourceRevisionId=" + revision,
            "--configfile", "NuGet.Config", "-m:1"]
    with log.open("x") as stream:
        code = subprocess.run(args, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    if code:
        raise ValueError(f"host compilation failed, see {log}")
    return args


def rebuild(library: Library, source: str, out: Path, *, pin: str) -> dict:
    if not pin or not source.startswith("source/"):
        raise ValueError("select trusted source/<name> and its set digest")
    material = library.read(source, expected_sha256=pin)
    spec = material["set"]["metadata"]
    if spec["kind"] != "host-source":
        raise ValueError("expected host source")
    host = library.read(spec["target"], expected_sha256=spec["target_sha256"])
    files = host["set"]["files"]
    if not set(_PRODUCTS).issubset(files) or host["set"]["metadata"]["kind"] != "host":
        raise ValueError("expected a complete reference to a retained host")
    if out.resolve().is_relative_to(library.root):
        raise ValueError("build outside the input library")
    out.mkdir(mode=0o700, parents=True)
    project, retained = out / "source", out / "runtime"
    library.restore(source, project, expected_sha256=pin)
    # Only private references, tables and original provenance are needed.
    carried = sorted(files.keys() - set(_PRODUCTS))
    library.restore(host["name"], retained, expected_sha256=host["sha256"], files=carried)
    identity = _host_identity(host, retained)
    research_game(identity)
    for key in ("base_patch_sha256", "stack_patch_sha256"):
        if spec[key] != identity["adapter"][key]:
            raise ValueError(f"source differs from original build: {key}")
    shutil.copytree(retained / "lib", project / "lib")
    args = _build(project, spec, out / "build.log")
    products = {}
    for key in _PRODUCTS:
        path = project / key
        with path.open("rb") as stream:
            products[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if products[key] != files[key]["payload"]["sha256"]:
            raise ValueError(f"rebuilt file differs from retained reference: {key}")
        target = retained / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        target.chmod(0o600 | files[key]["execute"])
    # A new private library, never the existing or daily host. Recreate the
    # entire set including the original receipt only after exact comparison.
    output = Library(out / "library", create=True)
    saved = output._retain(host["name"], host["set"]["metadata"], {k: retained / k for k in files},
                           expected_sha256=host["sha256"])
    result = dict(ok=True, source=source, source_sha256=pin, host=host["name"],
                  host_pin=saved["sha256"], compiled=products, reused=len(carried),
                  original_receipt=_BUILD, sdk=spec["sdk"], command=args)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result
