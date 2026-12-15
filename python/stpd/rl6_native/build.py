"""Native C++17 + C99 shared-library compiler and loader for RL6 R20.

Compiles ``python/stpd/rl6_native/core/*.cpp`` together with the existing
``python/stpd/p1/v3/_p1v3_fast.c`` C99 P1v3 decoder into one cached shared
library (``_rl6_native.so`` / ``_rl6_native.dylib``), hashed by the exact
SHA-256 of every source and header file.

Design rules:
  - Zero dependency on ``Python.h`` (pure ``extern "C"`` ABI loaded via
    ``ctypes.CDLL``, which automatically releases the Python GIL on every call).
  - Works on both macOS Apple Silicon (``clang++`` + ``kqueue``) and Friday
    Linux x86_64 (``g++``/``clang++`` + ``epoll``).
  - Never passes ``-march=native`` in production builds (portable x86_64 /
    arm64; SHA-256 hardware acceleration uses ``_p1v3_fast.c``'s existing
    runtime CPUID dispatch).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

_CORE_DIR = Path(__file__).resolve().parent / "core"
_P1V3_FAST_C = Path(__file__).resolve().parents[1] / "p1" / "v3" / "_p1v3_fast.c"

_BUILD_LOCK = threading.Lock()
_LOADED_LIB: ctypes.CDLL | None = None
_LOADED_PATH: Path | None = None
_LAST_ERROR: str | None = None


def _source_files() -> tuple[list[Path], list[Path], list[Path]]:
    """Return ``(headers, cpp_sources, c_sources)`` for the current platform."""
    is_linux = sys.platform.startswith("linux")
    is_macos = sys.platform == "darwin"
    headers = sorted(list(_CORE_DIR.glob("*.h")) + list(_CORE_DIR.glob("*.hpp")))
    cpp_sources: list[Path] = []
    for path in sorted(_CORE_DIR.glob("*.cpp")):
        name = path.name
        if not is_linux and (name.endswith("_epoll.cpp") or name.endswith("_linux.cpp")):
            continue
        if not is_macos and (name.endswith("_kqueue.cpp") or name.endswith("_macos.cpp")):
            continue
        cpp_sources.append(path)
    c_sources: list[Path] = []
    if _P1V3_FAST_C.is_file():
        c_sources.append(_P1V3_FAST_C)
    return headers, cpp_sources, c_sources


def _compiler_identity(tool: str) -> str:
    which = shutil.which(tool) or tool
    resolved = str(Path(which).resolve()) if Path(which).exists() else which
    try:
        res = subprocess.run(
            [which, "--version"], capture_output=True, text=True, check=False, timeout=5)
        first = (res.stdout or res.stderr or "").splitlines()[:1]
        ver = first[0].strip() if first else ""
    except (OSError, subprocess.SubprocessError):
        ver = ""
    return f"{resolved}|{ver}"


def _compute_build_digest(headers: list[Path], cpp_sources: list[Path],
                          c_sources: list[Path], *, sanitizer: bool = False,
                          compiler_id: str = "") -> str:
    h = hashlib.sha256()
    h.update(
        f"platform={sys.platform}|arch={platform.machine()}|san={int(sanitizer)}|cxx={compiler_id}"
        .encode()
    )
    for p in (*headers, *cpp_sources, *c_sources):
        h.update(p.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:20]


def _cache_dir() -> Path:
    env = os.environ.get("SPIREAGENT_NATIVE_CACHE")
    if env:
        base = Path(env)
    else:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        base = Path(tempfile.gettempdir()) / f"spireagent-rl6-native-u{uid}"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_compilers() -> tuple[str, str]:
    cc = (os.environ.get("CC") or shutil.which("cc")
          or shutil.which("clang") or shutil.which("gcc"))
    cxx = (os.environ.get("CXX") or shutil.which("c++")
           or shutil.which("clang++") or shutil.which("g++"))
    if not cc or not cxx:
        raise RuntimeError(f"rl6_native_missing_compiler: cc={cc!r} cxx={cxx!r}")
    return cc, cxx


def build_native_library(*, force: bool = False, sanitizer: bool = False) -> Path:
    """Compile (or return cached) ``_rl6_native`` shared library."""
    headers, cpp_sources, c_sources = _source_files()
    if not cpp_sources:
        raise RuntimeError(f"rl6_native_no_cpp_sources_in_{_CORE_DIR}")
    cc, cxx = _find_compilers()
    compiler_id = f"{_compiler_identity(cc)}||{_compiler_identity(cxx)}"
    digest = _compute_build_digest(
        headers, cpp_sources, c_sources, sanitizer=sanitizer,
        compiler_id=compiler_id)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    suffix = "-asan" if sanitizer else ""
    out_dir = _cache_dir()
    target = out_dir / f"libstpd_rl6_native-{digest}{suffix}{ext}"
    if target.is_file() and not force:
        return target
    with tempfile.TemporaryDirectory(prefix="rl6-native-build-", dir=out_dir) as tmp:
        tmp_path = Path(tmp)
        objs: list[Path] = []
        common_flags = ["-O3", "-fPIC", "-Wall", "-Wextra", f"-I{_CORE_DIR}"]
        if sanitizer:
            common_flags = ["-O1", "-g", "-fsanitize=address,undefined",
                            "-fno-omit-frame-pointer", "-fPIC", "-Wall", "-Wextra",
                            f"-I{_CORE_DIR}"]

        for idx, c_src in enumerate(c_sources):
            obj = tmp_path / f"c_{idx}_{c_src.stem}.o"
            cmd = [cc, "-std=c99", *common_flags, "-c", str(c_src), "-o", str(obj)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"rl6_native_c_compile_failed ({c_src.name}): {res.stderr[-2000:]}")
            objs.append(obj)

        for idx, cpp_src in enumerate(cpp_sources):
            obj = tmp_path / f"cpp_{idx}_{cpp_src.stem}.o"
            cmd = [cxx, "-std=c++17", *common_flags, "-c", str(cpp_src), "-o", str(obj)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"rl6_native_cpp_compile_failed ({cpp_src.name}): {res.stderr[-2000:]}")
            objs.append(obj)

        tmp_lib = tmp_path / f"tmp_native{ext}"
        link_cmd = [cxx, "-shared", *[str(o) for o in objs], "-o", str(tmp_lib), "-pthread"]
        if sanitizer:
            link_cmd.insert(1, "-fsanitize=address,undefined")
        if sys.platform.startswith("linux"):
            link_cmd.append("-lrt")
        res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"rl6_native_link_failed: {res.stderr[-2000:]}")
        os.replace(tmp_lib, target)
    return target


def load_native_library(*, force_rebuild: bool = False) -> ctypes.CDLL:
    """Load the cached ``_rl6_native`` CDLL (GIL-free ctypes calls)."""
    global _LOADED_LIB, _LOADED_PATH, _LAST_ERROR
    with _BUILD_LOCK:
        if _LOADED_LIB is not None and not force_rebuild:
            return _LOADED_LIB
        try:
            path = build_native_library(force=force_rebuild)
            lib = ctypes.CDLL(str(path))
        except BaseException as exc:  # noqa: BLE001
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            raise
        _LOADED_LIB = lib
        _LOADED_PATH = path
        _LAST_ERROR = None
        return lib


def native_library_path() -> Path | None:
    return _LOADED_PATH


def native_last_error() -> str | None:
    return _LAST_ERROR
