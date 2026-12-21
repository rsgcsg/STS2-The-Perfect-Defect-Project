#!/usr/bin/env python3
"""STS2 3D Build Manifest & fail-closed MVID patcher (RL6 M1).

Provides one authoritative, version-safe tool for multi-version management
(``v0.111.0`` frozen today, ``v0.115.0+`` later):
  1. ``inspect-dll <sts2.dll>``: pure-Python PE32/PE32+/ECMA-335 CLI metadata
     parser that resolves the exact ``Module`` table row-0 ``Mvid`` 1-based
     ``#GUID`` index (no dotnet required) + SHA-256.
  2. ``patch-mvid <Sts2Headless_src_dir> --target-mvid <guid>``: transactionally
     replaces the exact 8 audited MVID pins across 7 C# files, failing closed
     and rolling back cleanly if any file count mismatches or write fails.
  3. ``emit-manifest``: generates a 3D Build Manifest binding
     ``(game_version, sts2.dll SHA-256 + MVID)`` ×
     ``(adapter patch SHA-256, Headless DLL SHA-256, native .so SHA-256,
        wire schema_hash, dense_contract_sha256, ABI version, direct_baseline)`` ×
     ``(vocab digest + version_token)``.
  4. ``verify-manifest``: fail-closed startup gate verifying the current repo,
     compiled artifacts, and target ``sts2.dll`` match the recorded 3D manifest
     (refuses to silently skip ``sts2.dll`` unless ``--allow-no-dll-local-only``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import struct
import sys
import tomllib
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_MVID = "57785517-0b16-42b9-8b36-bad6fb28384b"

# Exact 8 MVID pin sites across 7 C# files in Sts2Headless (verified in R10–R25 & M1 audit).
AUDITED_MVID_SITES: dict[str, int] = {
    "NativeCardDetailCache.cs": 1,
    "NativeCardPreviewReadQualification.cs": 1,
    "NativeCardRewardAlternativePreview.cs": 2,
    "NativeMapReadProjection.cs": 1,
    "NativeRelicPresentation.cs": 1,
    "NativeRunHookReadQualification.cs": 1,
    "NativeSettledRelicCounter.cs": 1,
}

# Source files that define the wire -> dense feature projection & native ABI semantics.
DENSE_CONTRACT_SOURCES: tuple[str, ...] = (
    "python/stpd/p1/rl6_model.py",
    "python/stpd/p1/v3/batch.py",
    "python/stpd/p1/v3/_p1v3_fast.c",
    "python/stpd/rl6_native/core/abi.h",
    "python/stpd/rl6_native/core/p1v3_compact.cpp",
)

GUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dense_contract_sha256(repo_root: Path = REPO_ROOT) -> str:
    h = hashlib.sha256()
    for rel in DENSE_CONTRACT_SOURCES:
        fpath = repo_root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"missing dense contract source: {fpath}")
        h.update(rel.encode("utf-8") + b"\x00")
        h.update(fpath.read_bytes() + b"\x00")
    return h.hexdigest()


def extract_cli_mvid(dll_path: Path) -> str:
    """Extract the exact .NET ManifestModule MVID via ECMA-335 ``#~`` Module table.

    Reads the ``Module`` table (table 0, row 0) ``Mvid`` column's 1-based index
    into the ``#GUID`` heap per ECMA-335 II.22.30 & II.24.2.6.
    """
    data = dll_path.read_bytes()
    if len(data) < 0x100 or data[:2] != b"MZ":
        raise ValueError(f"not a valid PE file: {dll_path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"missing PE signature: {dll_path}")
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    if opt_magic == 0x10B:  # PE32
        dd_off = opt_off + 96
    elif opt_magic == 0x20B:  # PE32+
        dd_off = opt_off + 112
    else:
        raise ValueError(f"unsupported PE optional header magic 0x{opt_magic:x}")

    cli_rva, cli_size = struct.unpack_from("<II", data, dd_off + 14 * 8)
    if cli_rva == 0 or cli_size < 16:
        raise ValueError(f"PE has no .NET CLI header: {dll_path}")

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        base = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, base + 8)
        sections.append((vaddr, max(vsize, rsize), rptr, rsize))

    def rva_to_off(rva: int) -> int:
        for vaddr, span, rptr, _ in sections:
            if vaddr <= rva < vaddr + span:
                return rptr + (rva - vaddr)
        raise ValueError(f"RVA 0x{rva:x} outside PE sections")

    cli_off = rva_to_off(cli_rva)
    md_rva, _md_size = struct.unpack_from("<II", data, cli_off + 8)
    md_off = rva_to_off(md_rva)
    if data[md_off:md_off + 4] != b"BSJB":
        raise ValueError(f"missing BSJB CLI metadata signature: {dll_path}")

    ver_len = struct.unpack_from("<I", data, md_off + 12)[0]
    streams_hdr = md_off + 16 + ver_len
    num_streams = struct.unpack_from("<H", data, streams_hdr + 2)[0]
    pos = streams_hdr + 4
    streams: dict[str, tuple[int, int]] = {}
    for _ in range(num_streams):
        s_off, s_size = struct.unpack_from("<II", data, pos)
        pos += 8
        name_end = data.index(b"\x00", pos)
        name = data[pos:name_end].decode("ascii", errors="replace")
        pos = (name_end + 1 + 3) & ~3
        streams[name] = (md_off + s_off, s_size)

    if "#GUID" not in streams:
        raise ValueError(f"CLI metadata missing #GUID stream: {dll_path}")
    guid_off, guid_size = streams["#GUID"]

    # Resolve Module table row 0 Mvid 1-based index into #GUID from #~ or #-
    mvid_index = 1
    tables_stream = streams.get("#~") or streams.get("#-")
    if tables_stream is not None:
        t_off, _t_size = tables_stream
        heap_sizes = data[t_off + 6]
        str_idx_bytes = 4 if (heap_sizes & 0x01) else 2
        guid_idx_bytes = 4 if (heap_sizes & 0x02) else 2
        valid_mask = struct.unpack_from("<Q", data, t_off + 8)[0]
        if not (valid_mask & 1):
            raise ValueError(f"CLI metadata #~ missing Module table (0): {dll_path}")
        num_valid_tables = bin(valid_mask).count("1")
        row0_off = t_off + 24 + 4 * num_valid_tables
        # Module row: Generation (2 bytes) + Name (str_idx_bytes) + Mvid (guid_idx_bytes)
        mvid_field_off = row0_off + 2 + str_idx_bytes
        if guid_idx_bytes == 4:
            mvid_index = struct.unpack_from("<I", data, mvid_field_off)[0]
        else:
            mvid_index = struct.unpack_from("<H", data, mvid_field_off)[0]
        if mvid_index < 1:
            raise ValueError(f"invalid Module.Mvid #GUID index {mvid_index}: {dll_path}")

    byte_start = guid_off + (mvid_index - 1) * 16
    if byte_start + 16 > guid_off + guid_size or byte_start + 16 > len(data):
        raise ValueError(f"Module.Mvid #GUID index {mvid_index} out of bounds: {dll_path}")
    return str(uuid.UUID(bytes_le=data[byte_start:byte_start + 16]))


def patch_headless_mvid(
    src_dir: Path,
    *,
    target_mvid: str,
    source_mvid: str = DEFAULT_SOURCE_MVID,
    dry_run: bool = False,
) -> dict[str, int]:
    """Transactionally replace the exact 8 audited MVID pins in ``src/Sts2Headless``."""
    src_norm = source_mvid.strip().lower()
    dst_norm = target_mvid.strip().lower()
    if not GUID_RE.match(src_norm):
        raise ValueError(f"invalid source_mvid: {source_mvid!r}")
    if not GUID_RE.match(dst_norm):
        raise ValueError(f"invalid target_mvid: {target_mvid!r}")

    counts: dict[str, int] = {}
    pending_writes: list[tuple[Path, str, str]] = []
    for rel_name, expected_count in AUDITED_MVID_SITES.items():
        fpath = src_dir / rel_name
        if not fpath.is_file():
            raise FileNotFoundError(f"missing audited MVID source file: {fpath}")
        text = fpath.read_text(encoding="utf-8")
        found = text.lower().count(src_norm)
        if found != expected_count:
            raise RuntimeError(
                f"MVID pin mismatch in {rel_name}: expected {expected_count} "
                f"occurrences of {src_norm}, found {found}"
            )
        counts[rel_name] = found
        if src_norm != dst_norm:
            replaced = re.sub(re.escape(src_norm), dst_norm, text, flags=re.IGNORECASE)
            pending_writes.append((fpath, text, replaced))

    if not dry_run and pending_writes:
        applied: list[tuple[Path, str]] = []
        try:
            for fpath, original, content in pending_writes:
                tmp = fpath.with_name(f".{fpath.name}.mvid.{os.getpid()}.tmp")
                tmp.write_text(content, encoding="utf-8")
                os.replace(tmp, fpath)
                applied.append((fpath, original))
        except Exception:
            # Roll back already-replaced files on any mid-flight I/O failure.
            for fpath, original in reversed(applied):
                try:
                    tmp = fpath.with_name(f".{fpath.name}.rollback.{os.getpid()}.tmp")
                    tmp.write_text(original, encoding="utf-8")
                    os.replace(tmp, fpath)
                except OSError:
                    pass
            raise
    return counts


def target_game(managed: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Select the actual runtime platform, never a historical candidate by version alone."""
    machine = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64"}.get(machine, machine)
    game = managed["exact_game"]
    if (sys.platform, arch) == (game["platform"], game["architecture"]):
        return game, DEFAULT_SOURCE_MVID
    candidates = [
        row for row in managed["platform_baselines"]
        if row["exact_game"]["platform"] == sys.platform
        and row["exact_game"]["architecture"] == arch
        and row["exact_game"]["commit"] == game["commit"]
        and row.get("source_patch_mvid", {}).get("from") == DEFAULT_SOURCE_MVID
        and not row["status"].startswith("historical")
    ]
    if len(candidates) != 1:
        raise ValueError(f"no unique managed direct-host target for {sys.platform}/{arch}")
    row = candidates[0]
    return row["exact_game"], row["source_patch_mvid"]["to"]


def training_baseline(repo_root: Path) -> str:
    with (repo_root / "tools/friday/fastchain/rl6-r25.toml").open("rb") as stream:
        return str(tomllib.load(stream)["rl6"]["direct_baseline"])


def build_manifest(
    *,
    sts2_dll: Path | None,
    game_version: str | None = None,
    headless_dll: Path | None = None,
    native_so: Path | None = None,
    direct_baseline: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    sys.path.insert(0, str(repo_root / "python"))
    from stpd.p1.v3 import schema as p1v3_schema
    from stpd.p1.v3.vocab import Vocabulary
    from stpd.rl6_native import _bridge as native_bridge
    from stpd.rl6_native import learner_source as native_ls

    vocab_path = repo_root / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"
    vocab = Vocabulary.loads(vocab_path.read_bytes())

    me_dir = repo_root / "components/host-runtime/experiments/managed-exact"
    me_manifest = json.loads((me_dir / "manifest.json").read_text(encoding="utf-8"))
    direct = me_manifest["rl6_direct_host"]
    base_patch = me_dir / direct["base_source_patch"]
    stack_patch = me_dir / direct["stack_patch"]

    target, mvid = target_game(me_manifest)
    if game_version is not None and game_version != target["version"]:
        raise ValueError("game.game_version conflicts with managed target")
    baseline = training_baseline(repo_root)
    if direct_baseline is not None and direct_baseline != baseline:
        raise ValueError("adapter.direct_baseline conflicts with frozen training profile")
    dll_info: dict[str, Any] = {
        "game_version": target["version"],
        "platform": sys.platform,
        "machine": platform.machine(),
        "dll_verified_from_disk": sts2_dll is not None,
        "sts2_dll_sha256": target["sts2_dll_sha256"],
        "sts2_mvid": mvid,
    }
    if sts2_dll is not None:
        if sha256_file(sts2_dll) != target["sts2_dll_sha256"]:
            raise ValueError("game.sts2_dll_sha256 conflicts with managed target")
        if extract_cli_mvid(sts2_dll) != mvid:
            raise ValueError("game.sts2_mvid conflicts with managed target")

    adapter: dict[str, Any] = {
        "protocol_rev": "p1-v3-wire-1/m1-unblindfolded",
        "wire_schema": p1v3_schema.PROTOCOL,
        "schema_hash": p1v3_schema.SCHEMA_HASH,
        "encoder_sha": p1v3_schema.ENCODER_SHA,
        "dense_contract_sha256": compute_dense_contract_sha256(repo_root),
        "native_abi_version": int(native_bridge.RL6_NATIVE_ABI_VERSION),
        "entity_num_dim": int(native_ls.RL6_ENTITY_NUM_DIM),
        "global_num_dim": int(native_ls.RL6_GLOBAL_NUM_DIM),
        "base_patch_sha256": sha256_file(base_patch),
        "stack_patch_sha256": sha256_file(stack_patch),
        "direct_baseline": baseline,
    }
    if headless_dll is not None:
        adapter["headless_dll_sha256"] = sha256_file(headless_dll)
    if native_so is not None:
        adapter["native_so_sha256"] = sha256_file(native_so)

    return {
        "schema": "stpd/rl6-3d-build-manifest-2",
        "game": dll_info,
        "adapter": adapter,
        "vocab": {
            "path": "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json",
            "digest": vocab.digest,
            "version_token": int(vocab.version_token),
            "counts": {ns: len(vocab.entries(ns)) for ns in vocab.namespaces},
        },
    }


def verify_manifest(
    manifest_path: Path,
    *,
    sts2_dll: Path | None = None,
    headless_dll: Path | None = None,
    native_so: Path | None = None,
    expected_game_version: str | None = None,
    allow_no_dll_local_only: bool = False,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if sts2_dll is None and not allow_no_dll_local_only:
        errors.append("sts2_dll is required for fail-closed manifest verification")
        return errors
    if expected_game_version is not None:
        rec_ver = recorded.get("game", {}).get("game_version")
        if rec_ver != expected_game_version:
            errors.append(f"game.game_version: {rec_ver!r} != {expected_game_version!r}")

    try:
        current = build_manifest(
            sts2_dll=sts2_dll, game_version=expected_game_version,
            headless_dll=headless_dll, native_so=native_so, repo_root=repo_root,
        )
    except ValueError as exc:
        return [str(exc)]
    if recorded.get("schema") != "stpd/rl6-3d-build-manifest-2":
        errors.append(f"unexpected schema: {recorded.get('schema')!r}")
    for section in ("game", "adapter", "vocab"):
        rec_s = recorded.get(section, {})
        cur_s = current[section]
        for key, expected in cur_s.items():
            if rec_s.get(key) != expected:
                errors.append(f"{section}.{key}: manifest={rec_s.get(key)!r} != repo={expected!r}")
    if "headless_dll_sha256" in recorded.get("adapter", {}) and headless_dll is None:
        errors.append("adapter.headless_dll_sha256 recorded but --headless-dll not provided")
    if "native_so_sha256" in recorded.get("adapter", {}) and native_so is None:
        errors.append("adapter.native_so_sha256 recorded in manifest but --native-so not provided")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL6 3D Build Manifest & MVID tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-dll")
    p_ins.add_argument("dll", type=Path)

    p_patch = sub.add_parser("patch-mvid")
    p_patch.add_argument("src_dir", type=Path)
    p_patch.add_argument("--target-mvid", required=True)
    p_patch.add_argument("--source-mvid", default=DEFAULT_SOURCE_MVID)
    p_patch.add_argument("--dry-run", action="store_true")

    p_emit = sub.add_parser("emit-manifest")
    p_emit.add_argument("--sts2-dll", type=Path, default=None)
    p_emit.add_argument("--headless-dll", type=Path, default=None)
    p_emit.add_argument("--native-so", type=Path, default=None)
    p_emit.add_argument("--game-version", default=None)
    p_emit.add_argument("--direct-baseline", default=None)
    p_emit.add_argument("--out", type=Path, default=None)

    p_ver = sub.add_parser("verify-manifest")
    p_ver.add_argument("manifest", type=Path)
    p_ver.add_argument("--sts2-dll", type=Path, default=None)
    p_ver.add_argument("--headless-dll", type=Path, default=None)
    p_ver.add_argument("--native-so", type=Path, default=None)
    p_ver.add_argument("--expected-game-version", default=None)
    p_ver.add_argument("--allow-no-dll-local-only", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "inspect-dll":
        info = {
            "path": str(args.dll),
            "sha256": sha256_file(args.dll),
            "mvid": extract_cli_mvid(args.dll),
        }
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    if args.cmd == "patch-mvid":
        counts = patch_headless_mvid(
            args.src_dir,
            target_mvid=args.target_mvid,
            source_mvid=args.source_mvid,
            dry_run=args.dry_run,
        )
        print(json.dumps({"patched_sites": counts, "total": sum(counts.values()),
                          "dry_run": args.dry_run}, indent=2, sort_keys=True))
        return 0
    if args.cmd == "emit-manifest":
        doc = build_manifest(
            sts2_dll=args.sts2_dll,
            game_version=args.game_version,
            headless_dll=args.headless_dll,
            native_so=args.native_so,
            direct_baseline=args.direct_baseline,
        )
        text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        return 0
    if args.cmd == "verify-manifest":
        errs = verify_manifest(
            args.manifest,
            sts2_dll=args.sts2_dll,
            headless_dll=args.headless_dll,
            native_so=args.native_so,
            expected_game_version=args.expected_game_version,
            allow_no_dll_local_only=args.allow_no_dll_local_only,
        )
        print(json.dumps({"ok": not errs, "errors": errs}, indent=2, sort_keys=True))
        return 0 if not errs else 2
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as exc:
        raise SystemExit(f"manifest rejected: {exc}") from exc
