"""ctypes bridge for the self-contained C99 p1-v3 wire decoder.

The C source lives next to this module.  On first use it is compiled with
``cc -O3 -shared -fPIC`` (honouring ``$CC`` and trying ``cc``/``clang``/``gcc``)
into a content-SHA256-keyed shared object.  Compilation is atomic and safe for
concurrent DDP workers: every process writes a private temporary file in the
same directory and then ``os.replace``s it over the cache path, so a loader
never observes a partial library.

If no compiler is available the module degrades cleanly: ``fast_bridge_available``
returns ``False`` and :func:`stpd.p1.v3.batch.wire_rows_to_gpu_batch` keeps using
the pure-Python reference.  Every native rejection is re-decoded through that
reference decoder before an exception escapes, so callers see exactly the same
``WireError`` / ``BridgeError`` type and message as before.

The native decoder also reports rows it cannot prove bit-identical (for example
Unicode case-folding in an extension path); those batches are transparently
routed through the reference decoder without changing any semantics.
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# Hard gate: the C layout mirrors this exact schema.  If schema.py changes, the
# content hash below stops matching and the fast path disables itself instead of
# silently decoding with a stale table layout.
_EXPECTED_SCHEMA_HASH = (
    "fae881d8cd4b7f7968fa44b73edae5aa502d77e60a58e95ad20b1aed550bea7b"
)
_SOURCE_PATH = Path(__file__).with_name("_p1v3_fast.c")
_LOCK = threading.Lock()
_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: str | None = None
_LOAD_ATTEMPTED = False
_LIBRARY_PATH: Path | None = None

_ERROR_FALLBACK = "__fast_fallback__"

# R19: below this many rows the native decoder keeps the whole batch in one
# GIL-free C call.  R18+ split every batch >= 32 rows into 4-12 Python thread
# pool slices; a 92-128 row realtime batch then paid 4x pointer construction
# and GIL wakeups for no decode win, because one slice is already a single
# contiguous C loop.  Large learner pages (2048 rows) still parallelise.
_DEFAULT_MIN_PARALLEL_ROWS = 160


def _parallel_min_rows() -> int:
    raw = os.environ.get("RL6_FAST_DECODE_MIN_PARALLEL_ROWS")
    if raw is None:
        return _DEFAULT_MIN_PARALLEL_ROWS
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_MIN_PARALLEL_ROWS
    return value if value > 0 else _DEFAULT_MIN_PARALLEL_ROWS


_MIN_PARALLEL_ROWS = _parallel_min_rows()


class FastBridgeUnavailable(RuntimeError):
    """The native decoder is not built or cannot be loaded."""


class _FastDecodeError(RuntimeError):
    def __init__(self, row: int, code: int, detail: str = "") -> None:
        self.row = int(row)
        self.code = int(code)
        self.detail = detail
        super().__init__(f"native row {row}: {detail or code}")


class _Buffers(ctypes.Structure):
    _fields_ = [
        ("entity_kind", ctypes.c_void_p),
        ("entity_def", ctypes.c_void_p),
        ("entity_aux_def", ctypes.c_void_p),
        ("entity_zone", ctypes.c_void_p),
        ("entity_flags", ctypes.c_void_p),
        ("entity_nums", ctypes.c_void_p),
        ("entity_num_mask", ctypes.c_void_p),
        ("scene_valid", ctypes.c_void_p),
        ("entity_pos", ctypes.c_void_p),
        ("pos_mask", ctypes.c_void_p),
        ("global_nums", ctypes.c_void_p),
        ("global_mask", ctypes.c_void_p),
        ("action_kind", ctypes.c_void_p),
        ("action_src", ctypes.c_void_p),
        ("action_dst", ctypes.c_void_p),
        ("action_nums", ctypes.c_void_p),
        ("action_num_mask", ctypes.c_void_p),
        ("action_valid", ctypes.c_void_p),
        ("floor", ctypes.c_void_p),
        ("bosses", ctypes.c_void_p),
        ("ascension", ctypes.c_void_p),
        ("text_ids", ctypes.c_void_p),
        ("text_counts", ctypes.c_void_p),
        ("text_owners", ctypes.c_void_p),
        ("has_unknown_text", ctypes.c_void_p),
        ("needs_python_fallback", ctypes.c_void_p),
    ]


class _PyBuffer(ctypes.Structure):
    """CPython's ``Py_buffer`` (stable ABI shape)."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_PyBytes_AsString = ctypes.pythonapi.PyBytes_AsString
_PyBytes_AsString.argtypes = [ctypes.py_object]
_PyBytes_AsString.restype = ctypes.c_void_p


_PyObject_GetBuffer = ctypes.pythonapi.PyObject_GetBuffer
_PyObject_GetBuffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer),
                                ctypes.c_int]
_PyObject_GetBuffer.restype = ctypes.c_int
_PyBuffer_Release = ctypes.pythonapi.PyBuffer_Release
_PyBuffer_Release.argtypes = [ctypes.POINTER(_PyBuffer)]
_PyBuffer_Release.restype = None


def _cache_root() -> Path:
    override = os.environ.get("SPIREAGENT_NATIVE_CACHE")
    if override:
        return Path(override)
    try:
        root = Path.home() / ".cache" / "spireagent" / "native"
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".probe-{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return root
    except (OSError, RuntimeError):
        root = Path(tempfile.gettempdir()) / "spireagent-native"
        root.mkdir(parents=True, exist_ok=True)
        return root


def _cache_key(source: bytes) -> str:
    hasher = hashlib.sha256()
    hasher.update(source)
    hasher.update(b"\x00layout-v3-aux-def-fidelity\x00")
    hasher.update(os.environ.get("CC", "cc").encode())
    hasher.update(b"\x00")
    hasher.update(sys.platform.encode())
    hasher.update(b"\x00")
    hasher.update(platform.machine().encode())
    hasher.update(b"\x00")
    hasher.update(str(ctypes.sizeof(ctypes.c_void_p)).encode())
    return hasher.hexdigest()


def _compiler_candidates() -> list[list[str]]:
    candidates: list[list[str]] = []
    configured = os.environ.get("CC")
    if configured:
        with contextlib.suppress(ValueError):
            candidates.append(shlex.split(configured))
    for name in ("cc", "clang", "gcc"):
        candidates.append([name])
    return candidates


def _compile(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for compiler in _compiler_candidates():
        temporary = target.parent / f".{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
        command = [*compiler, "-O3", "-funroll-loops", "-std=c99", "-shared",
                   "-fPIC", "-ffp-contract=off", "-o", str(temporary), str(source)]
        try:
            completed = subprocess.run(command, capture_output=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as error:
            errors.append(f"{' '.join(command)}: {error}")
            temporary.unlink(missing_ok=True)
            continue
        if completed.returncode != 0:
            errors.append(
                f"{' '.join(command)}: {completed.stderr.decode(errors='replace')[:800]}")
            temporary.unlink(missing_ok=True)
            continue
        try:
            os.replace(temporary, target)
        except OSError as error:
            errors.append(f"replace {target}: {error}")
            temporary.unlink(missing_ok=True)
            continue
        return
    raise FastBridgeUnavailable("; ".join(errors) or "no C compiler found")


def _configure(library: ctypes.CDLL) -> None:
    library.p1v3_build_page_artifacts.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32)]
    library.p1v3_build_page_artifacts.restype = ctypes.c_int32
    library.p1v3_scan_batch.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32)]
    library.p1v3_scan_batch.restype = ctypes.c_int32
    library.p1v3_decode_batch_to_dense.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_char_p), ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.POINTER(_Buffers), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32]
    library.p1v3_decode_batch_to_dense.restype = ctypes.c_int32
    library.p1v3_decode_batch_split_to_dense.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),            # frames
        ctypes.POINTER(ctypes.c_size_t),            # lengths
        ctypes.c_int32,                             # batch
        ctypes.c_uint64,                            # expected_schema_hash
        ctypes.c_uint64,                            # expected_vocab_version
        ctypes.c_int32,                             # have_vocab
        ctypes.c_int32,                             # verify_crc
        ctypes.c_int32,                             # verify_digests
        ctypes.POINTER(ctypes.c_int32),             # namespace_sizes
        ctypes.POINTER(ctypes.c_char_p),            # field_paths
        ctypes.c_int32,                             # field_path_count
        ctypes.c_int32,                             # short_scene_len
        ctypes.c_int32,                             # short_action_len
        ctypes.c_int32,                             # long_scene_len
        ctypes.c_int32,                             # long_action_len
        ctypes.c_int32,                             # num_kinds
        ctypes.c_int32,                             # num_zones
        ctypes.c_int32,                             # num_flag_bits
        ctypes.c_int32,                             # vocab_size
        ctypes.c_int32,                             # num_action_kinds
        ctypes.c_int32,                             # max_text_tokens
        ctypes.c_int32,                             # text_capacity
        ctypes.c_int32,                             # short_rows
        ctypes.c_int32,                             # long_rows
        ctypes.POINTER(ctypes.c_int32),             # row_slots
        ctypes.POINTER(ctypes.c_uint8),             # row_is_short
        ctypes.POINTER(_Buffers),                   # short_out
        ctypes.POINTER(_Buffers),                   # long_out
        ctypes.POINTER(ctypes.c_int32),             # out_short_text_count
        ctypes.POINTER(ctypes.c_int32),             # out_long_text_count
        ctypes.POINTER(ctypes.c_int32),             # shared_text_count
        ctypes.POINTER(ctypes.c_int32),             # out_error_row
    ]
    library.p1v3_decode_batch_split_to_dense.restype = ctypes.c_int32
    library.p1v3_error_code.argtypes = [ctypes.c_int32]
    library.p1v3_error_code.restype = ctypes.c_char_p


def _page_artifacts_abi_ok(library: ctypes.CDLL) -> bool:
    """Smoke-test the empty-page ABI of ``p1v3_build_page_artifacts``."""
    index = (ctypes.c_uint8 * 8)()
    sha = (ctypes.c_uint8 * 32)()
    data_crc = ctypes.c_uint32(0)
    index_crc = ctypes.c_uint32(0)
    error_row = ctypes.c_int32(-1)
    code = library.p1v3_build_page_artifacts(
        None, None, 0, None, 0, index, sha,
        ctypes.byref(data_crc), ctypes.byref(index_crc),
        ctypes.byref(error_row))
    if code != 0 or int(error_row.value) != -1:
        return False
    empty_index = b"\x00" * 8
    return (bytes(index) == empty_index
            and int(data_crc.value) == 0
            and int(index_crc.value) == (zlib.crc32(empty_index) & 0xFFFFFFFF)
            and bytes(sha) == hashlib.sha256(empty_index).digest())


def _ensure_loaded() -> ctypes.CDLL | None:
    global _LIBRARY, _LOAD_ERROR, _LOAD_ATTEMPTED, _LIBRARY_PATH
    if _LIBRARY is not None:
        return _LIBRARY
    if _LOAD_ATTEMPTED:
        return None
    with _LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        if _LOAD_ATTEMPTED:
            return None
        _LOAD_ATTEMPTED = True
        try:
            if not _SOURCE_PATH.is_file():
                raise FastBridgeUnavailable(f"missing C source {_SOURCE_PATH}")
            source = _SOURCE_PATH.read_bytes()
            cache_key = _cache_key(source)
            target = _cache_root() / f"p1v3_fast_{cache_key}.so"
            _LIBRARY_PATH = target
            if not target.is_file():
                _compile(_SOURCE_PATH, target)
            try:
                library = ctypes.CDLL(str(target), mode=ctypes.RTLD_LOCAL)
            except OSError:
                # A truncated/foreign cache entry is rebuilt once.
                _compile(_SOURCE_PATH, target)
                library = ctypes.CDLL(str(target), mode=ctypes.RTLD_LOCAL)
            _configure(library)
            # Smoke-test the ABI before declaring the fast path available.
            if library.p1v3_error_code(0) != b"ok":
                raise FastBridgeUnavailable("native error table ABI mismatch")
            if not _page_artifacts_abi_ok(library):
                raise FastBridgeUnavailable("native page artifact builder ABI mismatch")
            _LIBRARY = library
            return library
        except BaseException as error:  # noqa: BLE001 - degrade, never crash import
            _LOAD_ERROR = f"{type(error).__name__}: {error}"
            _LIBRARY = None
            return None


def fast_bridge_available() -> bool:
    """True iff the C99 library was compiled and loaded successfully."""
    from . import schema

    if schema.SCHEMA_HASH != _EXPECTED_SCHEMA_HASH:
        return False
    return _ensure_loaded() is not None


def fast_bridge_error() -> str | None:
    """Diagnostic for a failed compile/load (``None`` when healthy)."""
    return _LOAD_ERROR


def fast_bridge_library_path() -> str | None:
    """The content-addressed cache path, when known."""
    path = _LIBRARY_PATH
    return None if path is None else str(path)


def fast_bridge_source_sha256() -> str:
    return hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()


@contextlib.contextmanager
def _frame_buffers(frames: Sequence[Any]) -> Any:
    addresses = (ctypes.c_void_p * len(frames))()
    lengths = (ctypes.c_size_t * len(frames))()
    held: list[_PyBuffer] = []
    immutable_frames: list[bytes] = []
    try:
        for index, frame in enumerate(frames):
            if type(frame) is bytes:
                # Keep the bytes alive until the native decode jobs finish.
                # Only mutable buffers and views need a Py_buffer export.
                immutable_frames.append(frame)
                addresses[index] = _PyBytes_AsString(frame)
                lengths[index] = len(frame)
                continue
            if not isinstance(frame, (bytes, bytearray, memoryview)):
                raise TypeError(
                    f"fast decoder needs bytes-like frames, got {type(frame).__name__}")
            buffer = _PyBuffer()
            result = _PyObject_GetBuffer(ctypes.py_object(frame),
                                         ctypes.byref(buffer), 0)
            if result != 0:
                raise BufferError("frame is not a contiguous bytes-like buffer")
            held.append(buffer)
            addresses[index] = buffer.buf
            lengths[index] = buffer.len
        yield addresses, lengths
    finally:
        for buffer in held:
            _PyBuffer_release(buffer)


def _PyBuffer_release(buffer: _PyBuffer) -> None:
    _PyBuffer_Release(ctypes.byref(buffer))


def build_page_artifacts(frames: Sequence[Any]) -> tuple[
        memoryview, memoryview, tuple[int, ...], tuple[bytes, ...],
        bytes, int, int] | None:
    """Build a packed page's data, index blob, digests and CRCs GIL-free.

    Returns ``(data_view, index_view, row_offsets, row_digests, page_sha256,
    data_crc32, index_crc32)`` or ``None`` when the native library is
    unavailable or rejects a frame header (the caller then runs the pure-Python
    reference builder so the exact ``PageError``/``BridgeError`` is raised).
    ``data_view``/``index_view`` point into freshly allocated NumPy buffers and
    ``index_view`` is already the exact ``index_blob`` cached on the page.
    """
    library = _ensure_loaded()
    if library is None:
        return None
    from . import schema

    if schema.SCHEMA_HASH != _EXPECTED_SCHEMA_HASH:
        return None
    row_count = len(frames)
    if all(type(frame) is bytes for frame in frames):
        if type(frames) not in (list, tuple):
            frames = list(frames)
        addresses = (ctypes.c_void_p * row_count)()
        lengths = (ctypes.c_size_t * row_count)()
        total = 0
        as_string = _PyBytes_AsString
        for index, frame in enumerate(frames):
            addresses[index] = as_string(frame)
            length = len(frame)
            lengths[index] = length
            total += length
        offsets_bytes = 8 * (row_count + 1)
        index_size = offsets_bytes + 32 * row_count
        data_buf = np.empty(total, dtype=np.uint8)
        index_buf = np.empty(index_size, dtype=np.uint8)
        sha_out = (ctypes.c_uint8 * 32)()
        data_crc = ctypes.c_uint32(0)
        index_crc = ctypes.c_uint32(0)
        error_row = ctypes.c_int32(-1)
        code = library.p1v3_build_page_artifacts(
            addresses, lengths, row_count,
            ctypes.c_void_p(int(data_buf.ctypes.data)), total,
            ctypes.c_void_p(int(index_buf.ctypes.data)),
            ctypes.cast(sha_out, ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(data_crc), ctypes.byref(index_crc),
            ctypes.byref(error_row))
    else:
        with _frame_buffers(frames) as (addresses, lengths):
            total = sum(int(lengths[index]) for index in range(row_count))
            offsets_bytes = 8 * (row_count + 1)
            index_size = offsets_bytes + 32 * row_count
            data_buf = np.empty(total, dtype=np.uint8)
            index_buf = np.empty(index_size, dtype=np.uint8)
            sha_out = (ctypes.c_uint8 * 32)()
            data_crc = ctypes.c_uint32(0)
            index_crc = ctypes.c_uint32(0)
            error_row = ctypes.c_int32(-1)
            code = library.p1v3_build_page_artifacts(
                addresses, lengths, row_count,
                ctypes.c_void_p(int(data_buf.ctypes.data)), total,
                ctypes.c_void_p(int(index_buf.ctypes.data)),
                ctypes.cast(sha_out, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(data_crc), ctypes.byref(index_crc),
                ctypes.byref(error_row))
    if code != 0:
        return None
    data_view = memoryview(data_buf).toreadonly()
    index_view = memoryview(index_buf).toreadonly()
    offsets_array = np.frombuffer(
        index_view, dtype=np.dtype("<u8"), count=row_count + 1)
    offsets = tuple(offsets_array.tolist())
    digest_blob = bytes(index_view[offsets_bytes:])
    digests = tuple(digest_blob[index:index + 32]
                    for index in range(0, 32 * row_count, 32))
    return (data_view, index_view, offsets, digests, bytes(sha_out),
            int(data_crc.value), int(index_crc.value))


_VOCAB_CACHE_LOCK = threading.Lock()
_VOCAB_CACHE: dict[tuple[int, int, int], tuple[ctypes.Array[Any], ctypes.Array[Any]]] = {}
_DECODE_POOL_LOCK = threading.Lock()
_DECODE_POOL: ThreadPoolExecutor | None = None
_DEFAULT_DECODE_WORKERS = min(12, max(4, (os.cpu_count() or 4) // 2))
_DECODE_WORKERS = max(
    1,
    min(16, int(os.environ.get("RL6_FAST_DECODE_THREADS", str(_DEFAULT_DECODE_WORKERS))
                or str(_DEFAULT_DECODE_WORKERS))),
)


def _get_decode_pool() -> ThreadPoolExecutor:
    global _DECODE_POOL
    if _DECODE_POOL is not None:
        return _DECODE_POOL
    with _DECODE_POOL_LOCK:
        if _DECODE_POOL is None:
            _DECODE_POOL = ThreadPoolExecutor(
                max_workers=_DECODE_WORKERS, thread_name_prefix="p1v3-c99")
        return _DECODE_POOL


def _namespace_sizes(vocabulary: Any) -> tuple[ctypes.Array[Any], ctypes.Array[Any]]:
    fields = vocabulary.entries("field")
    key = (id(vocabulary), int(vocabulary.version_token), len(fields))
    with _VOCAB_CACHE_LOCK:
        cached = _VOCAB_CACHE.get(key)
        if cached is not None:
            return cached
    from .vocab import NAMESPACES

    sizes = (ctypes.c_int32 * len(NAMESPACES))()
    for index, namespace in enumerate(NAMESPACES):
        sizes[index] = len(vocabulary.entries(namespace))
    paths = (ctypes.c_char_p * len(fields))()
    for index, definition in enumerate(fields):
        paths[index] = definition.id.encode("utf-8")
    with _VOCAB_CACHE_LOCK:
        if len(_VOCAB_CACHE) >= 32:
            _VOCAB_CACHE.clear()
        _VOCAB_CACHE[key] = (sizes, paths)
    return sizes, paths


def _scan(
        addresses: ctypes.Array[Any], lengths: ctypes.Array[Any], batch: int,
        expected_schema: int) -> tuple[np.ndarray, np.ndarray, int]:
    library = _ensure_loaded()
    if library is None:
        raise FastBridgeUnavailable(_LOAD_ERROR or "native library unavailable")
    entity_counts = np.zeros(batch, dtype=np.int32)
    action_counts = np.zeros(batch, dtype=np.int32)
    capacity = ctypes.c_int32(0)
    error_row = ctypes.c_int32(-1)
    code = library.p1v3_scan_batch(
        addresses, lengths, batch, expected_schema,
        entity_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        action_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(capacity), ctypes.byref(error_row))
    if code != 0:
        library.p1v3_error_code.argtypes = [ctypes.c_int32]
        detail = library.p1v3_error_code(code).decode()
        raise _FastDecodeError(int(error_row.value), int(code), detail)
    return entity_counts, action_counts, int(capacity.value)


def _pointer(array: np.ndarray | None) -> Any:
    if array is None:
        return ctypes.c_void_p()
    if not array.flags.c_contiguous:
        raise ValueError("native output array is not contiguous")
    return ctypes.c_void_p(int(array.ctypes.data))


def decode_frames_to_numpy(
        frames: Sequence[Any], *, bucket_spec: Any, config: Any,
        vocabulary: Any | None = None, verify_digests: bool = True,
        max_text_tokens: int = 512,
        verify_crc: bool = True) -> dict[str, Any] | None:
    """Run the native two-pass decoder and return pre-allocated dense arrays.

    Returns ``None`` when the native decoder is unavailable.  Raises
    :class:`_FastDecodeError` for a native rejection (the caller re-decodes via
    Python) and returns the sentinel string ``"__fast_fallback__"`` when a row
    needs the reference projection.
    """
    library = _ensure_loaded()
    if library is None:
        return None
    from . import schema

    if schema.SCHEMA_HASH != _EXPECTED_SCHEMA_HASH:
        return None
    batch = len(frames)
    if batch == 0:
        return None
    with _frame_buffers(frames) as (addresses, lengths):
        entity_counts, action_counts, capacity = _scan(
            addresses, lengths, batch, int(schema.SCHEMA_HASH_U64))
        if action_counts.size and int(action_counts.min()) <= 0:
            return None
        # A pathological page with a text fallback on nearly every entity must
        # not ask the native path to allocate an unbounded token matrix; the
        # reference path sizes text by its actual maximum row width instead.
        if capacity > 0 and capacity * int(max_text_tokens) > 64_000_000:
            return None
        # BucketSpec is monotone, including the exact-length overflow case.
        scene_len = bucket_spec.scene_bucket(max(1, int(entity_counts.max())))
        action_len = bucket_spec.action_bucket(int(action_counts.max()))
        # The native decoder zero-initialises these outputs (and fills the
        # action_src/dst -1 sentinel) while holding no GIL, so Python only
        # reserves virtual memory here instead of clearing ~2 MB under the GIL.
        entity_kind = np.empty((batch, scene_len), dtype=np.int64)
        entity_def = np.empty((batch, scene_len), dtype=np.int64)
        entity_aux_def = np.empty((batch, scene_len), dtype=np.int64)
        entity_zone = np.empty((batch, scene_len), dtype=np.int64)
        entity_flags = np.empty((batch, scene_len), dtype=np.int64)
        entity_nums = np.empty((batch, scene_len, 36), dtype=np.float32)
        entity_num_mask = np.empty((batch, scene_len, 36), dtype=np.int8)
        scene_valid = np.empty((batch, scene_len), dtype=np.bool_)
        entity_pos = np.empty((batch, scene_len), dtype=np.int64)
        pos_mask = np.empty((batch, scene_len), dtype=np.bool_)
        global_nums = np.empty((batch, 22), dtype=np.float32)
        global_mask = np.empty((batch, 22), dtype=np.int8)
        action_kind = np.empty((batch, action_len), dtype=np.int64)
        action_src = np.empty((batch, action_len), dtype=np.int64)
        action_dst = np.empty((batch, action_len), dtype=np.int64)
        action_nums = np.empty((batch, action_len, 15), dtype=np.float32)
        action_num_mask = np.empty((batch, action_len, 15), dtype=np.int8)
        action_valid = np.empty((batch, action_len), dtype=np.bool_)
        floor = np.empty(batch, dtype=np.int64)
        bosses = np.empty(batch, dtype=np.int64)
        ascension = np.empty(batch, dtype=np.int64)
        has_unknown_text = np.empty(batch, dtype=np.uint8)
        needs_fallback = np.empty(batch, dtype=np.uint8)
        text_ids = (np.empty((capacity, max_text_tokens), dtype=np.int64)
                    if capacity > 0 else None)
        text_counts = np.empty(capacity, dtype=np.int32) if capacity > 0 else None
        text_owners = np.empty(capacity, dtype=np.int64) if capacity > 0 else None
        buffers = _Buffers(
            entity_kind=_pointer(entity_kind), entity_def=_pointer(entity_def),
            entity_aux_def=_pointer(entity_aux_def),
            entity_zone=_pointer(entity_zone), entity_flags=_pointer(entity_flags),
            entity_nums=_pointer(entity_nums), entity_num_mask=_pointer(entity_num_mask),
            scene_valid=_pointer(scene_valid), entity_pos=_pointer(entity_pos),
            pos_mask=_pointer(pos_mask), global_nums=_pointer(global_nums),
            global_mask=_pointer(global_mask), action_kind=_pointer(action_kind),
            action_src=_pointer(action_src), action_dst=_pointer(action_dst),
            action_nums=_pointer(action_nums), action_num_mask=_pointer(action_num_mask),
            action_valid=_pointer(action_valid), floor=_pointer(floor),
            bosses=_pointer(bosses), ascension=_pointer(ascension),
            text_ids=_pointer(text_ids), text_counts=_pointer(text_counts),
            text_owners=_pointer(text_owners),
            has_unknown_text=_pointer(has_unknown_text),
            needs_python_fallback=_pointer(needs_fallback))
        if vocabulary is not None:
            namespace_sizes, field_paths = _namespace_sizes(vocabulary)
            have_vocab = 1
            expected_vocab = int(vocabulary.version_token)
        else:
            namespace_sizes = (ctypes.c_int32 * 16)()
            field_paths = (ctypes.c_char_p * 1)()
            have_vocab = 0
            expected_vocab = 0
        out_entity_counts = np.empty(batch, dtype=np.int32)
        out_action_counts = np.empty(batch, dtype=np.int32)
        out_text_count = ctypes.c_int32(0)
        shared_text_count = ctypes.c_int32(0)
        error_row = ctypes.c_int32(-1)
        ns_ptr = ctypes.cast(namespace_sizes, ctypes.POINTER(ctypes.c_int32))
        fp_ptr = ctypes.cast(field_paths, ctypes.POINTER(ctypes.c_char_p))
        fp_len = len(field_paths)
        schema_u64 = int(schema.SCHEMA_HASH_U64)
        v_crc = 1 if verify_crc else 0
        v_dig = 1 if verify_digests else 0
        n_kinds = int(config.num_kinds)
        n_zones = int(config.num_zones)
        n_flags = int(config.num_flag_bits)
        n_vocab = int(config.vocab_size)
        n_akinds = int(config.num_action_kinds)
        max_tt = int(max_text_tokens)
        cap_i = int(capacity)

        # The native decoder releases the GIL for the whole row range, so a
        # Python thread pool already gives true parallel decode.  Run it for
        # every batch that has enough rows, including batches with unknown-text
        # rows; chunks reserve text slots through one shared atomic cursor.
        use_parallel = batch >= _MIN_PARALLEL_ROWS and _DECODE_WORKERS > 1
        if use_parallel:
            chunks = min(_DECODE_WORKERS, max(1, batch // 16))
            bounds: list[tuple[int, int]] = []
            for ci in range(chunks):
                lo = ci * batch // chunks
                hi = (ci + 1) * batch // chunks
                if hi > lo:
                    bounds.append((lo, hi))
            addr_base = ctypes.addressof(addresses)
            len_base = ctypes.addressof(lengths)
            ptr_size = ctypes.sizeof(ctypes.c_void_p)
            sz_size = ctypes.sizeof(ctypes.c_size_t)

            submission_ready = threading.Event()
            submitted_all = False

            def _decode_slice(lo: int, hi: int) -> tuple[int, int, int]:
                submission_ready.wait()
                # ThreadPoolExecutor may enqueue a job before raising while
                # starting a worker. Such a job has no Future to drain.
                if not submitted_all:
                    return 0, -1, 0
                sub_buf = _Buffers(
                    entity_kind=_pointer(entity_kind[lo:hi]),
                    entity_def=_pointer(entity_def[lo:hi]),
                    entity_aux_def=_pointer(entity_aux_def[lo:hi]),
                    entity_zone=_pointer(entity_zone[lo:hi]),
                    entity_flags=_pointer(entity_flags[lo:hi]),
                    entity_nums=_pointer(entity_nums[lo:hi]),
                    entity_num_mask=_pointer(entity_num_mask[lo:hi]),
                    scene_valid=_pointer(scene_valid[lo:hi]),
                    entity_pos=_pointer(entity_pos[lo:hi]),
                    pos_mask=_pointer(pos_mask[lo:hi]),
                    global_nums=_pointer(global_nums[lo:hi]),
                    global_mask=_pointer(global_mask[lo:hi]),
                    action_kind=_pointer(action_kind[lo:hi]),
                    action_src=_pointer(action_src[lo:hi]),
                    action_dst=_pointer(action_dst[lo:hi]),
                    action_nums=_pointer(action_nums[lo:hi]),
                    action_num_mask=_pointer(action_num_mask[lo:hi]),
                    action_valid=_pointer(action_valid[lo:hi]),
                    floor=_pointer(floor[lo:hi]),
                    bosses=_pointer(bosses[lo:hi]),
                    ascension=_pointer(ascension[lo:hi]),
                    text_ids=_pointer(text_ids),
                    text_counts=_pointer(text_counts),
                    text_owners=_pointer(text_owners),
                    has_unknown_text=_pointer(has_unknown_text[lo:hi]),
                    needs_python_fallback=_pointer(needs_fallback[lo:hi]))
                sub_text = ctypes.c_int32(0)
                sub_err = ctypes.c_int32(-1)
                sub_addr = ctypes.cast(
                    addr_base + lo * ptr_size, ctypes.POINTER(ctypes.c_void_p))
                sub_len = ctypes.cast(
                    len_base + lo * sz_size, ctypes.POINTER(ctypes.c_size_t))
                rc = library.p1v3_decode_batch_to_dense(
                    sub_addr, sub_len, hi - lo, schema_u64, expected_vocab,
                    have_vocab, v_crc, v_dig, ns_ptr, fp_ptr, fp_len,
                    scene_len, action_len, n_kinds, n_zones, n_flags, n_vocab,
                    n_akinds, max_tt, cap_i, ctypes.byref(sub_buf),
                    out_entity_counts[lo:hi].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_action_counts[lo:hi].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.byref(sub_text), ctypes.byref(sub_err),
                    ctypes.byref(shared_text_count) if cap_i > 0 else None, lo)
                return int(rc), lo + int(sub_err.value), int(sub_text.value)

            pool = _get_decode_pool()
            futs = []
            code = 0
            try:
                try:
                    for lo, hi in bounds:
                        futs.append(pool.submit(_decode_slice, lo, hi))
                    submitted_all = True
                finally:
                    submission_ready.set()
                for fut in futs:
                    rc, erow, _ = fut.result()
                    if rc != 0 and code == 0:
                        code = rc
                        error_row.value = erow
            except BaseException:
                # Leave the buffer context only after every submitted native
                # call has stopped reading the borrowed frame pointers.
                for fut in futs:
                    with contextlib.suppress(BaseException):
                        fut.result()
                raise
        else:
            code = library.p1v3_decode_batch_to_dense(
                addresses, lengths, batch, schema_u64,
                expected_vocab, have_vocab, v_crc, v_dig,
                ns_ptr, fp_ptr, fp_len, scene_len, action_len,
                n_kinds, n_zones, n_flags, n_vocab, n_akinds, max_tt,
                cap_i, ctypes.byref(buffers),
                out_entity_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_action_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(out_text_count), ctypes.byref(error_row), None, 0)
        if code != 0:
            detail = library.p1v3_error_code(code).decode()
            raise _FastDecodeError(int(error_row.value), int(code), detail)
        if bool(needs_fallback.any()):
            return _ERROR_FALLBACK  # type: ignore[return-value]
        count = int(shared_text_count.value) if use_parallel else int(
            out_text_count.value)
        text_valid = None
        if count > 0:
            assert text_ids is not None
            assert text_counts is not None
            assert text_owners is not None
            # Parallel chunks reserve text rows in completion order.  Sort them
            # back to the reference's (row, entity) owner order so the returned
            # dense arrays stay bit-for-bit deterministic.
            order = np.argsort(text_owners[:count], kind="stable")
            ids = text_ids[:count][order]
            counts = text_counts[:count][order]
            owners = text_owners[:count][order]
            width = int(counts.max())
            text_ids = np.ascontiguousarray(ids[:, :width])
            text_counts = counts.copy()
            text_owners = owners.copy()
            text_valid = (np.arange(width, dtype=np.int32)[None, :] <
                          text_counts[:, None])
        elif text_ids is not None:
            # The scan over-counts unknown definition rows (for example an
            # unknown action kind has no text row).  Match the reference's
            # "no unknown text" representation exactly: all three fields None.
            text_ids = None
            text_valid = None
            text_owners = None
            text_counts = np.zeros(0, dtype=np.int32)
        return {
            "entity_kind": entity_kind,
            "entity_def": entity_def,
            "entity_aux_def": entity_aux_def,
            "entity_zone": entity_zone,
            "entity_flags": entity_flags,
            "entity_nums": entity_nums,
            "entity_num_mask": entity_num_mask,
            "scene_valid": scene_valid,
            "entity_pos": entity_pos,
            "pos_mask": pos_mask,
            "global_nums": global_nums,
            "global_mask": global_mask,
            "action_kind": action_kind,
            "action_src_idx": action_src,
            "action_dst_idx": action_dst,
            "action_nums": action_nums,
            "action_num_mask": action_num_mask,
            "action_valid": action_valid,
            "floor": floor,
            "bosses_cleared": bosses,
            "ascension": ascension,
            "text_ids": text_ids,
            "text_valid": text_valid,
            "text_owner": text_owners,
            "has_unknown_text": has_unknown_text,
        }


def scan_frames(frames: Sequence[Any]) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Pass-1 scan of raw wire frames: ``(entity_counts, action_counts, capacity)``.

    ``capacity`` is the native upper bound on unknown-definition text rows; it
    sizes the split decoder's shared text pool.  An actual text row is detected
    on pass 2 and makes the split decode fall back, because the capacity is only
    an upper bound (a known-flag miss can emit no text at all).  Returns ``None``
    when the native library is unavailable or the frame list is empty; native
    rejections raise :class:`_FastDecodeError` so the caller can fall back to its
    normal full decode, which owns public error mapping.
    """
    library = _ensure_loaded()
    if library is None:
        return None
    from . import schema

    if schema.SCHEMA_HASH != _EXPECTED_SCHEMA_HASH:
        return None
    batch = len(frames)
    if batch == 0:
        return None
    with _frame_buffers(frames) as (addresses, lengths):
        return _scan(addresses, lengths, batch, int(schema.SCHEMA_HASH_U64))


def _split_dense_arrays(batch: int, scene_len: int,
                        action_len: int) -> dict[str, np.ndarray]:
    """Uninitialised dense halves with the exact reference dtypes.

    ``p1v3_decode_batch_split_to_dense`` clears exactly the
    ``batch x scene_len x action_len`` regions (and fills the -1 action
    source/destination sentinels) inside its GIL-free C pass before decoding.
    """
    return {
        "entity_kind": np.empty((batch, scene_len), dtype=np.int64),
        "entity_def": np.empty((batch, scene_len), dtype=np.int64),
        "entity_aux_def": np.empty((batch, scene_len), dtype=np.int64),
        "entity_zone": np.empty((batch, scene_len), dtype=np.int64),
        "entity_flags": np.empty((batch, scene_len), dtype=np.int64),
        "entity_nums": np.empty((batch, scene_len, 36), dtype=np.float32),
        "entity_num_mask": np.empty((batch, scene_len, 36), dtype=np.int8),
        "scene_valid": np.empty((batch, scene_len), dtype=np.bool_),
        "entity_pos": np.empty((batch, scene_len), dtype=np.int64),
        "pos_mask": np.empty((batch, scene_len), dtype=np.bool_),
        "global_nums": np.empty((batch, 22), dtype=np.float32),
        "global_mask": np.empty((batch, 22), dtype=np.int8),
        "action_kind": np.empty((batch, action_len), dtype=np.int64),
        "action_src": np.empty((batch, action_len), dtype=np.int64),
        "action_dst": np.empty((batch, action_len), dtype=np.int64),
        "action_nums": np.empty((batch, action_len, 15), dtype=np.float32),
        "action_num_mask": np.empty((batch, action_len, 15), dtype=np.int8),
        "action_valid": np.empty((batch, action_len), dtype=np.bool_),
        "floor": np.empty(batch, dtype=np.int64),
        "bosses": np.empty(batch, dtype=np.int64),
        "ascension": np.empty(batch, dtype=np.int64),
        "has_unknown_text": np.empty(batch, dtype=np.uint8),
        "needs_fallback": np.empty(batch, dtype=np.uint8),
    }


def _split_buffers(arrays: dict[str, np.ndarray],
                   text: tuple[np.ndarray | None, np.ndarray | None,
                               np.ndarray | None] = (None, None, None)) -> _Buffers:
    text_ids, text_counts, text_owners = text
    return _Buffers(
        entity_kind=_pointer(arrays["entity_kind"]),
        entity_def=_pointer(arrays["entity_def"]),
        entity_aux_def=_pointer(arrays["entity_aux_def"]),
        entity_zone=_pointer(arrays["entity_zone"]),
        entity_flags=_pointer(arrays["entity_flags"]),
        entity_nums=_pointer(arrays["entity_nums"]),
        entity_num_mask=_pointer(arrays["entity_num_mask"]),
        scene_valid=_pointer(arrays["scene_valid"]),
        entity_pos=_pointer(arrays["entity_pos"]),
        pos_mask=_pointer(arrays["pos_mask"]),
        global_nums=_pointer(arrays["global_nums"]),
        global_mask=_pointer(arrays["global_mask"]),
        action_kind=_pointer(arrays["action_kind"]),
        action_src=_pointer(arrays["action_src"]),
        action_dst=_pointer(arrays["action_dst"]),
        action_nums=_pointer(arrays["action_nums"]),
        action_num_mask=_pointer(arrays["action_num_mask"]),
        action_valid=_pointer(arrays["action_valid"]),
        floor=_pointer(arrays["floor"]),
        bosses=_pointer(arrays["bosses"]),
        ascension=_pointer(arrays["ascension"]),
        text_ids=_pointer(text_ids), text_counts=_pointer(text_counts),
        text_owners=_pointer(text_owners),
        has_unknown_text=_pointer(arrays["has_unknown_text"]),
        needs_python_fallback=_pointer(arrays["needs_fallback"]))


def decode_frames_to_split_batches(
        frames: Sequence[Any], *, short_index: Any, long_index: Any,
        short_scene_len: int, long_scene_len: int, long_action_len: int,
        config: Any, vocabulary: Any | None = None,
        verify_digests: bool = True, max_text_tokens: int = 512,
        text_capacity: int = 0,
        verify_crc: bool = True) -> tuple[Any, Any] | None:
    """R19 one-pass split decode: short rows never touch the wide tensor.

    ``short_index``/``long_index`` partition ``range(len(frames))`` in the
    caller's chosen buckets.  Each native row is fully validated (schema, CRC,
    digests, vocabulary, ranges) and then written into the narrow short half or
    the wide long half in the same GIL-free C loop; the two returned CPU
    :class:`Rl6GpuBatch` objects are byte-identical to slicing the reference
    full-width decode with those indices.

    ``text_capacity`` is the scan's upper bound on unknown-definition text rows;
    both halves share one text pool (as the parallel full decoder does).  Any
    text actually emitted makes this return ``None``: the split path only ever
    serves frames with no unknown text, and the caller's full decode then owns
    the dynamic-text representation.  Returns ``None`` for every other fallback
    condition too; native rejections raise :class:`_FastDecodeError`.
    """
    library = _ensure_loaded()
    if library is None:
        return None
    from . import schema

    if schema.SCHEMA_HASH != _EXPECTED_SCHEMA_HASH:
        return None
    batch = len(frames)
    if batch == 0 or short_scene_len <= 0 or long_scene_len <= 0 \
            or long_action_len <= 0 or text_capacity < 0:
        return None
    if text_capacity > 0 and text_capacity * int(max_text_tokens) > 64_000_000:
        return None
    short_index = np.asarray(short_index, dtype=np.int64).reshape(-1)
    long_index = np.asarray(long_index, dtype=np.int64).reshape(-1)
    short_rows = int(short_index.size)
    long_rows = int(long_index.size)
    if short_rows <= 0 or long_rows <= 0 or short_rows + long_rows != batch:
        return None
    if (short_index.min() < 0 or long_index.min() < 0
            or short_index.max() >= batch or long_index.max() >= batch):
        return None
    seen = np.zeros(batch, dtype=np.uint8)
    seen[short_index] = 1
    seen[long_index] = 2
    if bool((seen == 0).any() or (seen == 3).any()):
        return None
    row_slots = np.empty(batch, dtype=np.int32)
    row_slots[short_index] = np.arange(short_rows, dtype=np.int32)
    row_slots[long_index] = np.arange(long_rows, dtype=np.int32)
    row_is_short = np.zeros(batch, dtype=np.uint8)
    row_is_short[short_index] = 1
    short_arrays = _split_dense_arrays(short_rows, short_scene_len, 16)
    long_arrays = _split_dense_arrays(long_rows, long_scene_len, long_action_len)
    cap_i = int(text_capacity)
    text_ids: np.ndarray | None = None
    text_counts: np.ndarray | None = None
    text_owners: np.ndarray | None = None
    if cap_i > 0:
        text_ids = np.empty((cap_i, int(max_text_tokens)), dtype=np.int64)
        text_counts = np.empty(cap_i, dtype=np.int32)
        text_owners = np.empty(cap_i, dtype=np.int64)
    shared_text = ctypes.c_int32(0)
    short_buffers = _split_buffers(
        short_arrays, (text_ids, text_counts, text_owners))
    long_buffers = _split_buffers(
        long_arrays, (text_ids, text_counts, text_owners))
    if vocabulary is not None:
        namespace_sizes, field_paths = _namespace_sizes(vocabulary)
        have_vocab = 1
        expected_vocab = int(vocabulary.version_token)
    else:
        namespace_sizes = (ctypes.c_int32 * 16)()
        field_paths = (ctypes.c_char_p * 1)()
        have_vocab = 0
        expected_vocab = 0
    short_text = ctypes.c_int32(0)
    long_text = ctypes.c_int32(0)
    error_row = ctypes.c_int32(-1)
    with _frame_buffers(frames) as (addresses, lengths):
        code = library.p1v3_decode_batch_split_to_dense(
            addresses, lengths, batch, int(schema.SCHEMA_HASH_U64),
            expected_vocab, have_vocab, 1 if verify_crc else 0,
            1 if verify_digests else 0,
            ctypes.cast(namespace_sizes, ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(field_paths, ctypes.POINTER(ctypes.c_char_p)),
            len(field_paths), int(short_scene_len), 16, int(long_scene_len),
            int(long_action_len), int(config.num_kinds), int(config.num_zones),
            int(config.num_flag_bits), int(config.vocab_size),
            int(config.num_action_kinds), int(max_text_tokens), cap_i,
            short_rows, long_rows,
            row_slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            row_is_short.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(short_buffers), ctypes.byref(long_buffers),
            ctypes.byref(short_text), ctypes.byref(long_text),
            ctypes.byref(shared_text), ctypes.byref(error_row))
    if code != 0:
        detail = library.p1v3_error_code(code).decode()
        raise _FastDecodeError(int(error_row.value), int(code), detail)
    if (bool(short_arrays["needs_fallback"].any())
            or bool(long_arrays["needs_fallback"].any())):
        return None
    if (bool(short_arrays["has_unknown_text"].any())
            or bool(long_arrays["has_unknown_text"].any())
            or int(short_text.value) or int(long_text.value)
            or int(shared_text.value)):
        # Dynamic text belongs to the full decode's text representation; never
        # serve a split batch that grew one.
        return None
    short_batch = _to_batch(
        _split_parts(short_arrays), config=config, device="cpu",
        pin_memory=False)
    long_batch = _to_batch(
        _split_parts(long_arrays), config=config, device="cpu",
        pin_memory=False)
    return short_batch, long_batch


def _split_parts(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """The public dense names consumed by :func:`_to_batch`."""
    parts: dict[str, Any] = {
        name: arrays[name]
        for name in ("entity_kind", "entity_def", "entity_aux_def", "entity_zone", "entity_flags",
                     "entity_nums", "entity_num_mask", "scene_valid",
                     "entity_pos", "pos_mask", "global_nums", "global_mask",
                     "action_kind", "action_nums", "action_num_mask",
                     "action_valid", "floor", "ascension")
    }
    parts["action_src_idx"] = arrays["action_src"]
    parts["action_dst_idx"] = arrays["action_dst"]
    parts["bosses_cleared"] = arrays["bosses"]
    parts["text_ids"] = None
    parts["text_valid"] = None
    parts["text_owner"] = None
    return parts


def _to_batch(parts: dict[str, Any], *, config: Any, device: str,
              pin_memory: bool, validate_host: bool = False) -> Any:
    import torch

    from stpd.p1.rl6_model import Rl6GpuBatch, validate_batch_host, validate_text_host

    tensors: dict[str, Any] = {}
    for name in ("entity_kind", "entity_def", "entity_aux_def", "entity_zone", "entity_flags",
                 "entity_nums", "entity_num_mask", "scene_valid", "global_nums",
                 "global_mask", "action_kind", "action_src_idx", "action_dst_idx",
                 "action_nums", "action_num_mask", "action_valid", "entity_pos",
                 "pos_mask", "floor", "bosses_cleared", "ascension", "text_ids",
                 "text_valid", "text_owner"):
        value = parts.get(name)
        tensors[name] = None if value is None else torch.from_numpy(value)
    batch_value = Rl6GpuBatch(**tensors)
    # The C99 decoder already validates every schema, mask, range, valid-token,
    # valid-action, ascension, floor and boss bound in a single GIL-free pass;
    # run the 25-pass Python host scan only when the caller explicitly asks for
    # validate=True or when dynamic unknown-definition text is present.
    if validate_host:
        validate_batch_host(batch_value, config)
    elif batch_value.text_ids is not None:
        # The C99 decoder already validated all dense fields; only the dynamic
        # text/owner and scalar progress contract still needs a host check.
        validate_text_host(batch_value, config)
    if pin_memory and torch.cuda.is_available():
        for name in tuple(tensors):
            value = tensors[name]
            if value is not None:
                tensors[name] = value.pin_memory()
        batch_value = Rl6GpuBatch(**tensors)
    return batch_value if device == "cpu" else batch_value.to(device)


def _reference_batch(rows: Any, *, bucket_spec: Any, device: str, config: Any,
                     vocabulary: Any | None, verify_digests: bool,
                     max_text_tokens: int, validate: bool,
                     pin_memory: bool) -> Any:
    from .batch import _wire_rows_to_gpu_batch_python

    return _wire_rows_to_gpu_batch_python(
        rows, bucket_spec, device, config=config, vocabulary=vocabulary,
        verify_digests=verify_digests, max_text_tokens=max_text_tokens,
        validate=validate, pin_memory=pin_memory)


def _frames_of(rows: Any) -> list[Any] | None:
    from .batch import ColumnarWirePage

    if isinstance(rows, ColumnarWirePage):
        return [rows.row(index) for index in range(rows.row_count)]
    if isinstance(rows, (bytes, bytearray, memoryview)):
        return [rows]
    if isinstance(rows, Sequence) and not isinstance(
            rows, (str, bytes, bytearray, memoryview)):
        return list(rows)
    return None


def frames_of(rows: Any) -> list[Any] | None:
    """Public frame view used by the scanner/split entry points."""
    return _frames_of(rows)


def wire_bytes_to_gpu_batch(
        rows: Any, bucket_spec: Any = None, device: str = "cpu", *,
        config: Any = None, vocabulary: Any | None = None,
        verify_digests: bool = True, max_text_tokens: int = 512,
        validate: bool = False, pin_memory: bool = False) -> Any | None:
    """Fast path entry point used by :func:`wire_rows_to_gpu_batch`.

    Returns ``None`` when the input shape is not handled natively.  On a native
    rejection the exact reference error is raised; on a rare unsupported row the
    whole batch is transparently re-decoded by the reference implementation.
    """
    frames = _frames_of(rows)
    if frames is None:
        return None
    if bucket_spec is None:
        from stpd.p1.rl6_forward import BucketSpec

        bucket_spec = BucketSpec.common()
    if config is None:
        from stpd.p1.rl6_model import Rl6ModelConfig

        config = Rl6ModelConfig()
    try:
        parts = decode_frames_to_numpy(
            frames, bucket_spec=bucket_spec, config=config,
            vocabulary=vocabulary, verify_digests=verify_digests,
            max_text_tokens=max_text_tokens)
    except BufferError:
        # A non-contiguous/unsupported buffer view is still valid input for the
        # reference decoder; let it materialise the bytes instead.
        return None
    except _FastDecodeError as error:
        # Delegate to the reference decoder so the public WireError/BridgeError
        # code and message are byte-for-byte the ones callers already handle.
        # A successful reference decode means the native decoder has a bug: fail
        # closed instead of returning a possibly different batch.
        _reference_batch(
            rows, bucket_spec=bucket_spec, device=device, config=config,
            vocabulary=vocabulary, verify_digests=verify_digests,
            max_text_tokens=max_text_tokens, validate=validate,
            pin_memory=pin_memory)
        from .batch import BridgeError

        raise BridgeError(
            "bridge_fast_decode",
            f"native decoder rejected row {error.row} ({error.detail}) "
            "but the Python reference accepted it") from None
    if parts is None:
        return None
    if parts == _ERROR_FALLBACK:
        return _reference_batch(
            rows, bucket_spec=bucket_spec, device=device, config=config,
            vocabulary=vocabulary, verify_digests=verify_digests,
            max_text_tokens=max_text_tokens, validate=validate,
            pin_memory=pin_memory)
    batch_value = _to_batch(parts, config=config, device=device,
                            pin_memory=pin_memory, validate_host=validate)
    if validate:
        batch_value.validate(config)
    return batch_value


__all__ = [
    "FastBridgeUnavailable",
    "build_page_artifacts",
    "decode_frames_to_numpy",
    "decode_frames_to_split_batches",
    "fast_bridge_available",
    "fast_bridge_error",
    "fast_bridge_library_path",
    "fast_bridge_source_sha256",
    "frames_of",
    "scan_frames",
    "wire_bytes_to_gpu_batch",
]
