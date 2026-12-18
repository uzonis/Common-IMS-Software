from __future__ import annotations

"""HDF5 compression filter registry: h5py built-ins plus hdf5plugin codecs.

Built-in algorithms (``gzip``, ``lzf``) are readable by every HDF5 client.
Plugin algorithms (``zstd``, ``bitshuffle_zstd``, ``blosc2_zstd``) compress
better and/or much faster but require the reader to have the matching HDF5
filter plugins: in Python that means ``import hdf5plugin`` (the pip package
bundles them); MATLAB and other tools need the plugin libraries on
``HDF5_PLUGIN_PATH``. The bundled ``hdf5plugin`` dependency makes writing and
Python-side reading work out of the box.
"""

import threading

BUILTIN_ALGORITHMS = ("gzip", "lzf")
PLUGIN_ALGORITHMS = ("zstd", "bitshuffle_zstd", "blosc2_zstd")
ALL_ALGORITHMS = BUILTIN_ALGORITHMS + PLUGIN_ALGORITHMS
ALGORITHMS_WITH_LEVEL = ("gzip", "zstd", "bitshuffle_zstd", "blosc2_zstd")

_ALGORITHM_ALIASES = {
    "bshuf_zstd": "bitshuffle_zstd",
    "bitshuffle": "bitshuffle_zstd",
    "bshuf-zstd": "bitshuffle_zstd",
    "blosc2": "blosc2_zstd",
    "blosc2-zstd": "blosc2_zstd",
    "zstandard": "zstd",
}

_plugin_lock = threading.Lock()
_plugin_state = None


def plugin_available() -> bool:
    """True when the hdf5plugin package can be imported (cached)."""
    global _plugin_state
    with _plugin_lock:
        if _plugin_state is None:
            try:
                import hdf5plugin  # noqa: F401
                _plugin_state = True
            except Exception:
                _plugin_state = False
        return _plugin_state


def available_algorithms():
    """Algorithms this installation can write right now."""
    return list(ALL_ALGORITHMS) if plugin_available() else list(BUILTIN_ALGORITHMS)


def normalize_algorithm(name, allowed=None) -> str:
    """Map user input to a known algorithm id, defaulting to gzip."""
    text = str(name or "").strip().lower().replace(" ", "")
    text = _ALGORITHM_ALIASES.get(text, text)
    allowed = tuple(allowed) if allowed else ALL_ALGORITHMS
    return text if text in allowed else "gzip"


def plugin_algorithm(name) -> bool:
    return normalize_algorithm(name) in PLUGIN_ALGORITHMS


def clamp_level(level) -> int:
    try:
        return min(9, max(1, int(level)))
    except (TypeError, ValueError):
        return 4


def resolve(compression, level=4):
    """Return ``(compression, compression_opts)`` for h5py ``create_dataset``.

    ``None``/``""``/``"none"`` means no compression. Plugin algorithms return
    an hdf5plugin filter object (which carries its own level), so the options
    slot stays ``None``; gzip passes its level as an integer.
    """
    raw = str(compression or "").strip().lower()
    if raw in ("", "none"):
        return None, None
    algorithm = normalize_algorithm(raw)
    effort = clamp_level(level)
    if algorithm == "gzip":
        return "gzip", effort
    if algorithm == "lzf":
        return "lzf", None
    import hdf5plugin
    if algorithm == "zstd":
        return hdf5plugin.Zstd(clevel=effort), None
    if algorithm == "bitshuffle_zstd":
        return hdf5plugin.Bitshuffle(cname="zstd", clevel=effort), None
    if algorithm == "blosc2_zstd":
        return hdf5plugin.Blosc2(cname="zstd", clevel=effort), None
    return "gzip", effort
