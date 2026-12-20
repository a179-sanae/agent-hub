"""Zstandard decompression helpers with Python 3.14 stdlib and zstandard fallback."""
from __future__ import annotations

import contextlib
import io
import threading
from pathlib import Path

try:
    import zstandard as _zstandard
except ImportError:
    _zstandard = None

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+
except ImportError:
    _stdlib_zstd = None

_THREAD_LOCAL = threading.local()
ZST_SUFFIXES = (".zst", ".zstd")


def has_zstd() -> bool:
    return _zstandard is not None or _stdlib_zstd is not None


def _thread_decompressor():
    dctx = getattr(_THREAD_LOCAL, "dctx", None)
    if dctx is None:
        dctx = _zstandard.ZstdDecompressor()
        _THREAD_LOCAL.dctx = dctx
    return dctx


def _missing_zstd_error(path: Path) -> RuntimeError:
    return RuntimeError(
        f"解析压缩会话需要 zstandard（Python < 3.14），"
        f"请安装可选依赖: pip install 'agent-hub[zstd]' 或 pip install zstandard ({path})"
    )


def read_zstd_bytes(path: Path) -> bytes:
    if _zstandard is not None:
        with open(path, "rb") as f:
            return _thread_decompressor().stream_reader(f).read()
    if _stdlib_zstd is not None:
        with _stdlib_zstd.open(path, "rb") as f:
            return f.read()
    raise _missing_zstd_error(path)


@contextlib.contextmanager
def open_text_maybe_zstd(path: Path):
    """Transparently open plain UTF-8 text or .zst/.zstd compressed files."""
    if path.suffix.lower() in ZST_SUFFIXES:
        if _zstandard is not None:
            dctx = _thread_decompressor()
            with open(path, "rb") as f:
                reader = dctx.stream_reader(f)
                yield io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            return
        if _stdlib_zstd is not None:
            with _stdlib_zstd.open(path, "rt", encoding="utf-8", errors="replace") as f:
                yield f
            return
        raise _missing_zstd_error(path)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        yield f
