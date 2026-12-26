"""Store local retained/v1 sets and their payload indexes without a producer checkout."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath

_PREFIXES = {"": "retained/v1", "report/": "retained/reports/v1",
             "step/": "retained/steps/v1", "source/": "retained/sources/v1",
             "player/": "retained/players/v1", "client/": "retained/client-sessions/v1",
             "exchange/": "retained/exchanges/v1"}
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,79}")
_CHUNK = 8 * 1024 * 1024
_MAX_RECORD = 16 * 1024 * 1024


def _write_chunk(output, data: bytes):
    """Preserve zero-filled reservations without skipping any input checks."""
    if data.lstrip(b"\0"):
        output.write(data)
    else:
        output.seek(len(data), os.SEEK_CUR)


def _canonical(value: object) -> bytes:
    # The final newline is part of the original set digest.
    return (json.dumps(value, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":"), sort_keys=True) + "\n").encode()


def _json(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(_MAX_RECORD + 1)
    if len(raw) > _MAX_RECORD:
        raise ValueError(f"oversized library record: {path.name}")
    value = json.loads(raw)
    if not isinstance(value, dict) or raw != _canonical(value):
        raise ValueError(f"invalid library record: {path.name}")
    return value


def _digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("expected a SHA-256 digest")
    return value


def _relative(name: str) -> Path:
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or str(path) != name or "\\" in name or ":" in name):
        raise ValueError(f"invalid retained path: {name!r}")
    return Path(name)


class Library:
    """Names are local. Pin the set digest before restoring into a new directory."""

    def __init__(self, root: Path, *, create: bool = False) -> None:
        root = root.expanduser()
        self._writable = create
        if create:
            if root.is_symlink():
                raise ValueError("linked library root")
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    def _path(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        if path.resolve() != path:
            raise ValueError(f"linked library path: {path.name}")
        return path

    def names(self) -> list[str]:
        names = []
        for prefix, folder in _PREFIXES.items():
            directory = self._path(folder)
            if directory.exists():
                names.extend(prefix + p.name for p in directory.iterdir()
                             if _NAME.fullmatch(p.name) and not p.is_symlink() and p.is_file())
        return sorted(names)

    def _receipt(self, name: str) -> Path:
        prefix = next((key for key in _PREFIXES if key and name.startswith(key)), "")
        short = name.removeprefix(prefix)
        if not _NAME.fullmatch(short):
            raise ValueError(f"invalid library name: {name!r}")
        return self._path(_PREFIXES[prefix], short)

    @staticmethod
    def _publish(path: Path, data: bytes, *, reuse: bool = False) -> None:
        """Install a complete file without overwriting an existing object or name."""
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as pending:
            pending.write(data)
            pending.flush()
            try:
                os.link(pending.name, path)
            except FileExistsError:
                if not reuse:
                    raise
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"invalid existing object: {path.name}")
                with path.open("rb") as stream:
                    if stream.read(len(data) + 1) != data:
                        raise ValueError(f"damaged existing object: {path.name}")

    def _store_file(self, source: Path) -> dict:
        whole = hashlib.sha256()
        chunks = []
        size = 0
        with source.open("rb") as stream:
            while data := stream.read(_CHUNK):
                key = hashlib.sha256(data).hexdigest()
                self._publish(self._path("objects/sha256", key), data, reuse=True)
                chunks.append(dict(sha256=key, size=len(data)))
                size += len(data)
                whole.update(data)
        digest = whole.hexdigest()
        index = _canonical(dict(schema="stpd/payload-index-v1", sha256=digest,
                                size=size, chunks=chunks))
        if len(index) > _MAX_RECORD:
            raise ValueError("oversized payload index")
        self._publish(self._path("payload-indexes/v1", digest + ".json"), index, reuse=True)
        return dict(execute=source.stat().st_mode & 0o111,
                    payload=dict(role="file", media_type="application/octet-stream",
                                 sha256=digest, size=size))

    def copy_to(self, name: str, destination: Path, *, expected_sha256: str) -> dict:
        """Copy exactly one set. Do not follow its metadata to other sets or local paths."""
        if not expected_sha256:
            raise ValueError("copy requires a set digest")
        ref = self.read(name, expected_sha256=expected_sha256)
        destination = destination.expanduser()
        target = destination.resolve()
        if target.is_relative_to(self.root) or self.root.is_relative_to(target):
            raise ValueError("use two separate private libraries")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "payload"
            self.restore(name, root, expected_sha256=expected_sha256)
            files = {k: root / k for k in ref["set"]["files"]}
            return Library(destination, create=True)._retain(
                name, ref["set"]["metadata"], files, expected_sha256=expected_sha256)

    def _retain(self, name: str, metadata: dict, files: dict[str, Path], *,
                expected_sha256: str | None = None) -> dict:
        """Store a checked private snapshot. Only the last link exposes the set."""
        if not self._writable:
            raise PermissionError("open the target library with create=True")
        path = self._receipt(name)
        if path.exists():
            raise FileExistsError(path)
        entries = {str(_relative(key)): self._store_file(file) for key, file in files.items()}
        content = dict(metadata=metadata, files=entries)
        pin = hashlib.sha256(_canonical(content)).hexdigest()
        if expected_sha256 is not None and expected_sha256 != pin:
            raise ValueError("new set differs from the requested contents")
        record = _canonical(dict(schema="spireagent/local-files-1", name=name,
                                 set=content, sha256=pin))
        if not entries or len(record) > _MAX_RECORD:
            raise ValueError("empty set or oversized library receipt")
        self._publish(path, record)
        return self.read(name, expected_sha256=pin)

    def read(self, name: str, *, expected_sha256: str | None = None) -> dict:
        """Check the receipt and return the original manifest without reading payloads."""
        record = _json(self._receipt(name))
        content = record.get("set")
        if (record.get("schema") != "spireagent/local-files-1" or record.get("name") != name
                or not isinstance(content, dict) or not isinstance(content.get("metadata"), dict)
                or not isinstance(content.get("files"), dict) or not content["files"]
                or record.get("sha256") != hashlib.sha256(_canonical(content)).hexdigest()):
            raise ValueError(f"damaged local receipt: {name}")
        if expected_sha256 is not None and record["sha256"] != expected_sha256:
            raise ValueError(f"selected name has different contents: {name}")
        return record

    def _extract(self, entry: dict, target: Path) -> None:
        payload = entry["payload"]
        if (not isinstance(payload, dict) or set(payload) != {"role", "media_type", "sha256", "size"}
                or payload["role"] != "file" or not isinstance(payload["media_type"], str)
                or type(entry["execute"]) is not int or entry["execute"] & ~0o111):
            raise ValueError(f"invalid file description: {target.name}")
        digest = _digest(payload["sha256"])
        size = payload["size"]
        index = _json(self._path("payload-indexes/v1", digest + ".json"))
        if (set(index) != {"size", "sha256", "schema", "chunks"}
                or type(size) is not int or size < 0 or type(index["size"]) is not int
                or index["size"] != size or index["schema"] != "stpd/payload-index-v1"
                or index["sha256"] != digest or not isinstance(index["chunks"], list)
                or len(index["chunks"]) != (size + _CHUNK - 1) // _CHUNK):
            raise ValueError(f"invalid payload index: {target.name}")

        whole = hashlib.sha256()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            for chunk in index["chunks"]:
                key = _digest(chunk["sha256"])
                required = min(_CHUNK, size - output.tell())
                if (set(chunk) != {"sha256", "size"} or type(chunk["size"]) is not int
                        or chunk["size"] != required):
                    raise ValueError(f"invalid chunk size: {target.name}")
                with self._path("objects/sha256", key).open("rb") as stream:
                    data = stream.read(required + 1)
                if len(data) != required or hashlib.sha256(data).hexdigest() != key:
                    raise ValueError(f"damaged chunk: {target.name}")
                _write_chunk(output, data)
                whole.update(data)
            output.truncate()
        if whole.hexdigest() != digest:
            raise ValueError(f"wrong file contents: {target.name}")
        target.chmod(0o600 | (entry["execute"] & 0o111))

    def restore(self, name: str, destination: Path, *, expected_sha256: str,
                files: tuple[str, ...] | None = None) -> None:
        """Verify only selected files. Publish the directory after all of them pass."""
        record = self.read(name, expected_sha256=_digest(expected_sha256))
        entries = record["set"]["files"]
        selected = tuple(entries) if files is None else files
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("expected a nonempty selection of distinct files")
        for key in selected:
            if key not in entries:
                raise ValueError(f"missing retained file: {key}")
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        if destination.resolve().is_relative_to(self.root):
            raise ValueError("restore outside the library")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as pending:
            for key in selected:
                try:
                    self._extract(entries[key], Path(pending) / _relative(key))
                except (KeyError, TypeError) as error:
                    raise ValueError(f"invalid retained file: {key}") from error
            # POSIX rename can replace an existing empty directory. Reserve our own.
            destination.mkdir(mode=0o700)
            Path(pending).rename(destination)
