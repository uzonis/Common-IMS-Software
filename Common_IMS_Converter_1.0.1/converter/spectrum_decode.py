"""ctypes bindings for the native V3 file reader and uint64 decoder."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

MAX_BINS = 1 << 24
MAX_COMPRESSED = 128 << 20


class SpectrumDecodeError(ValueError):
    """A compressed block cannot supply the requested spectrum."""


def _load_native(directory=None):
    extension = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = Path(directory or Path(__file__).resolve().parent) / f"ims_native{extension}"
    try:
        library = ctypes.CDLL(str(path))
        p, u64, size = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
        path_arg = ctypes.c_wchar_p if os.name == "nt" else ctypes.c_char_p
        signatures = {
            "ims_version": (ctypes.c_char_p, []),
            "ims_open_file": (p, [path_arg]),
            "ims_close_file": (None, [p]),
            "ims_file_size": (u64, [p]),
            "ims_file_span": (p, [p, u64, u64]),
            "ims_read_metadata": (ctypes.c_int64, [p, ctypes.POINTER(p)]),
            "ims_free_buffer": (None, [p]),
            "ims_read_index": (ctypes.c_int, [p, p, size, ctypes.c_int, p]),
            "ims_decode_spectrum": (ctypes.c_int64, [p, ctypes.c_int64, ctypes.c_int32, p, ctypes.c_int]),
        }
        for name, (restype, argtypes) in signatures.items():
            function = getattr(library, name)
            function.restype, function.argtypes = restype, argtypes
        if library.ims_version().startswith(b"ims_native 0.8.0 ABI3 "):
            return library
    except (OSError, AttributeError):
        pass
    return None


_NATIVE = _load_native()


def require_native():
    if _NATIVE is None:
        raise RuntimeError(
            "The native V3 library is missing or incompatible. Rebuild it with "
            "scripts/build_native_decoder.ps1 on Windows or "
            "scripts/build_native_decoder.sh on Linux."
        )
    return _NATIVE


class NativeFile:
    """Own a read-only mapping of an acquisition file."""

    def __init__(self, path):
        self.path = Path(path)
        self.library = require_native()
        filename = str(self.path.resolve())
        self.handle = self.library.ims_open_file(filename if os.name == "nt" else os.fsencode(filename))
        if not self.handle:
            raise OSError(f"Cannot map V3 file (missing, empty or unreadable): {self.path}")
        self.size = self.library.ims_file_size(self.handle)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.handle:
            self.library.ims_close_file(self.handle)
            self.handle = None

    def span(self, start, end):
        pointer = self.library.ims_file_span(self.handle, start, end)
        if not pointer:
            raise ValueError(f"Invalid V3 byte span {start}..{end} in {self.path.name}.")
        return pointer

    def metadata_bytes(self):
        result = ctypes.c_void_p()
        length = self.library.ims_read_metadata(self.handle, ctypes.byref(result))
        if length < 0:
            raise ValueError(f"Cannot decode V3 metadata {self.path.name} (status {length}).")
        try:
            return ctypes.string_at(result, length)
        finally:
            self.library.ims_free_buffer(result)

    def offsets(self, index_path, count, *, spectrum):
        with NativeFile(index_path) as index:
            if count > index.size // 8:
                raise ValueError(f"{index.path.name}: fewer index entries than the declared {count} records.")
            offsets = np.empty(count + 1, dtype=np.uint64)
            status = self.library.ims_read_index(index.handle, self.handle, count, spectrum, offsets.ctypes.data)
            if status < 0:
                detail = "invalid repeated spectra suffix" if status == -2 else "invalid record offsets"
                raise ValueError(f"{index.path.name}: {detail}.")
        return offsets, bool(status)


def decode_span(pointer, length, count, *, allow_tail=False):
    output = np.empty(count, dtype=np.uint64)
    decoded = require_native().ims_decode_spectrum(pointer, length, count, output.ctypes.data, allow_tail)
    if decoded != count:
        raise SpectrumDecodeError(
            f"Native V3 spectrum decode failed (status {decoded}, expected {count} bins)."
        )
    return output


def decode_spectrum(compressed, count, *, backend="native"):
    """Decode an in-memory gzip/Fibonacci record using the native library."""
    if not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_)) or not 0 < count <= MAX_BINS:
        raise ValueError(f"Bin count must be an integer in 1..{MAX_BINS}.")
    if backend not in {"auto", "native"}:
        raise ValueError(f"Unsupported V3 decoder backend: {backend!r}.")
    view = memoryview(compressed)
    if not 0 < view.nbytes <= MAX_COMPRESSED:
        raise SpectrumDecodeError("Compressed V3 spectrum is empty or exceeds the input ceiling.")
    block = view.tobytes()
    return decode_span(ctypes.cast(ctypes.c_char_p(block), ctypes.c_void_p), len(block), int(count))
