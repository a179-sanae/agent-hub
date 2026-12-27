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

_zstd_error_types: list[type[BaseException]] = [RuntimeError, OSError, EOFError]
if _zstandard is not None and hasattr(_zstandard, "ZstdError"):
    _zstd_error_types.append(_zstandard.ZstdError)
if _stdlib_zstd is not None and hasattr(_stdlib_zstd, "ZstdError"):
    _zstd_error_types.append(_stdlib_zstd.ZstdError)
ZSTD_ERRORS: tuple[type[BaseException], ...] = tuple(_zstd_error_types)


def has_zstd() -> bool:
    return _zstandard is not None or _stdlib_zstd is not None


def _thread_decompressor():
    dctx = getattr(_THREAD_LOCAL, "dctx", None)
    if dctx is None:
        dctx = _zstandard.ZstdDecompressor()
        _THREAD_LOCAL.dctx = dctx
    return dctx


def _new_frame_decompressor():
    if _zstandard is not None:
        return _thread_decompressor().decompressobj()
    if _stdlib_zstd is not None:
        return _stdlib_zstd.ZstdDecompressor()
    return None


def _missing_zstd_error(path: Path) -> RuntimeError:
    return RuntimeError(
        "解析压缩会话需要 zstandard（Python < 3.14），"
        f'请安装可选依赖: pip install "agent-hub[zstd]" 或 pip install zstandard ({path})'
    )


class _StrictZstdRawStream(io.RawIOBase):
    """Streaming single/multi-frame zstd reader that raises EOFError on truncated frames."""

    def __init__(self, raw_file: io.BufferedReader, path: Path, read_size: int = 65536):
        self._file = raw_file
        self._path = path
        self._read_size = read_size
        self._pending = b""
        self._out = bytearray()
        self._dobj = None
        self._in_frame = False
        self._eof = False

    def readable(self) -> bool:
        return True

    def _fill(self) -> None:
        while not self._out and not self._eof:
            if not self._pending:
                raw = self._file.read(self._read_size)
                if not raw:
                    if self._in_frame and self._dobj is not None and not self._dobj.eof:
                        raise EOFError(f"zstd 数据帧截断或不完整: {self._path}")
                    self._eof = True
                    return
                self._pending = raw
            if self._dobj is None:
                dobj = _new_frame_decompressor()
                if dobj is None:
                    raise _missing_zstd_error(self._path)
                self._dobj = dobj
                self._in_frame = True
            chunk = self._dobj.decompress(self._pending)
            if chunk:
                self._out.extend(chunk)
            if self._dobj.eof:
                self._pending = getattr(self._dobj, "unused_data", b"") or b""
                self._dobj = None
                self._in_frame = False
            else:
                self._pending = getattr(self._dobj, "unconsumed_tail", b"") or b""

    def readinto(self, buf) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        self._fill()
        if not self._out:
            return 0
        view = memoryview(buf).cast("B")
        count = min(len(view), len(self._out))
        view[:count] = self._out[:count]
        del self._out[:count]
        return count


@contextlib.contextmanager
def _open_binary_maybe_zstd(path: Path):
    if path.suffix.lower() in ZST_SUFFIXES:
        if not has_zstd():
            raise _missing_zstd_error(path)
        with contextlib.ExitStack() as stack:
            raw_file = stack.enter_context(open(path, "rb"))
            strict = stack.enter_context(_StrictZstdRawStream(raw_file, path))
            buffered = stack.enter_context(io.BufferedReader(strict))
            yield buffered
        return
    with open(path, "rb") as f:
        yield f


def read_zstd_bytes(path: Path) -> bytes:
    if not has_zstd():
        raise _missing_zstd_error(path)
    with contextlib.ExitStack() as stack:
        raw_file = stack.enter_context(open(path, "rb"))
        strict = stack.enter_context(_StrictZstdRawStream(raw_file, path))
        buffered = stack.enter_context(io.BufferedReader(strict))
        return buffered.read()


def grep_zstd_chunks(
    path: Path,
    needles: list[bytes],
    *,
    fold_ascii: bool = True,
    chunk_size: int = 524288,
) -> bool:
    """Stream plain or .zst/.zstd bytes in fixed chunks with boundary overlap."""
    prepared = [n.lower() if fold_ascii else n for n in needles if n]
    if not prepared:
        return False
    overlap = max(len(n) for n in prepared) - 1
    with _open_binary_maybe_zstd(path) as stream:
        tail = b""
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                return False
            if fold_ascii:
                chunk = chunk.lower()
            window = tail + chunk
            if any(needle in window for needle in prepared):
                return True
            tail = window[-overlap:] if overlap > 0 else b""


@contextlib.contextmanager
def open_text_maybe_zstd(path: Path):
    """Transparently open plain UTF-8 text or .zst/.zstd compressed files."""
    if path.suffix.lower() in ZST_SUFFIXES:
        if not has_zstd():
            raise _missing_zstd_error(path)
        with contextlib.ExitStack() as stack:
            raw_file = stack.enter_context(open(path, "rb"))
            strict = stack.enter_context(_StrictZstdRawStream(raw_file, path))
            buffered = stack.enter_context(io.BufferedReader(strict))
            text_stream = stack.enter_context(
                io.TextIOWrapper(buffered, encoding="utf-8", errors="replace")
            )
            yield text_stream
        return

    with open(path, encoding="utf-8", errors="replace") as f:
        yield f
