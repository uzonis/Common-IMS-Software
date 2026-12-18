"""Pixel-aware, peak-preserving level-of-detail for the alignment viewer.

Only drawing indices are reduced.  The original m/z and intensity data are
never rebinned, modified or used at reduced resolution for alignment or export.
Each bin contributes its minimum and maximum in acquisition order, so narrow
peaks remain visible even when millions of points fit into a small plot.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes

import numpy as np

from ..spectrum_decode import _NATIVE
from ..alignment import valid_intensity


_extrema = getattr(_NATIVE, "ims_spectrum_extrema", None)
if _extrema is not None:
    _extrema.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
    _extrema.restype = ctypes.c_size_t


_extrema_u64 = getattr(_NATIVE, "ims_spectrum_extrema_u64", None)
if _extrema_u64 is not None:
    _extrema_u64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
    ]
    _extrema_u64.restype = ctypes.c_size_t


def _native_extrema(values, block):
    raw = np.ma.getdata(values)
    if raw.dtype == np.uint64:
        if _extrema_u64 is None:
            return None
        raw = np.ascontiguousarray(raw)
        mask = np.ma.getmask(values)
        if mask is not np.ma.nomask:
            mask = np.ascontiguousarray(mask)
        indices = np.empty(2 * ((raw.size + block - 1) // block), dtype=np.intp)
        used = _extrema_u64(raw.ctypes.data, None if mask is np.ma.nomask else mask.ctypes.data,
                            raw.size, block, indices.ctypes.data)
    else:
        if _extrema is None:
            return None
        raw = np.ascontiguousarray(raw, dtype=np.float64)
        indices = np.empty(2 * ((raw.size + block - 1) // block), dtype=np.intp)
        used = _extrema(raw.ctypes.data, raw.size, block, indices.ctypes.data)
    return indices if used == indices.size else indices[:used].copy()


def _uint64_extrema(values, block):
    """Exact extrema reference for the optional uint64 drawing kernel."""
    raw = np.ma.getdata(values)
    finite = valid_intensity(values)
    selected = []
    for start in range(0, raw.size, block):
        indices = start + np.flatnonzero(finite[start:start + block])
        if indices.size:
            group = raw[indices]
            selected.extend(sorted((indices[group.argmin()], indices[group.argmax()])))
    return np.asarray(selected, dtype=np.intp)


class SpectrumLOD:
    """Return a bounded number of display indices for a sorted m/z axis.

    Coarse levels are cached lazily, independently for each spectrum.  A small
    LRU avoids keeping large numbers of zoom levels in memory.  Partially
    visible buckets are evaluated from the original points to avoid clipping
    or peak artefacts at the zoom boundaries.
    """

    def __init__(self, mass: np.ndarray, data: np.ndarray):
        self.reset(mass, data)

    def reset(self, mass: np.ndarray, data: np.ndarray) -> None:
        self.mass = np.asarray(mass)
        self.data = np.asanyarray(data)
        self.sorted_mass = bool(
            self.mass.ndim == 1 and self.mass.size > 0
            and np.isfinite(self.mass).all()
            and np.all(self.mass[1:] >= self.mass[:-1])
        )
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._cache_bytes = 0

    def _level(self, spec_idx: int, block: int) -> np.ndarray:
        key = (int(spec_idx), int(block))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        y = self.data[:, spec_idx]
        level = _native_extrema(y, block)
        if level is None:
            level = self._numpy_level(y, block)
        self._cache[key] = level
        self._cache_bytes += level.nbytes
        # Keep levels for many overlaid traces while bounding cache memory.
        while len(self._cache) > 512 or self._cache_bytes > 32 << 20:
            _, removed = self._cache.popitem(last=False)
            self._cache_bytes -= removed.nbytes
        return level

    @staticmethod
    def _numpy_level(y: np.ndarray, block: int) -> np.ndarray:
        if y.dtype == np.uint64:
            return _uint64_extrema(y, block)
        size = y.size
        groups = (size + block - 1) // block
        # Use reduceat for extrema and use the position inside each bucket to
        # retain the *original* sample index rather than an averaged value.
        # Bounded working storage: process ~1M original samples per chunk.
        indices = []
        chunk_groups = max(1, 1_048_576 // block)
        for g0 in range(0, groups, chunk_groups):
            g1 = min(groups, g0 + chunk_groups)
            start = g0 * block
            end = min(size, g1 * block)
            segment = y[start:end]
            # The last block may be incomplete; pad with invalid values.
            width = g1 - g0
            finite = np.isfinite(segment)
            padded_size = width * block
            lo = np.full(padded_size, np.inf, dtype=np.float64)
            hi = np.full(padded_size, -np.inf, dtype=np.float64)
            lo[:segment.size] = np.where(finite, segment, np.inf)
            hi[:segment.size] = np.where(finite, segment, -np.inf)
            lo = lo.reshape(width, block)
            hi = hi.reshape(width, block)
            left = lo.argmin(axis=1)
            right = hi.argmax(axis=1)
            valid = np.isfinite(lo[np.arange(width), left])
            offsets = (np.arange(g0, g1, dtype=np.intp) * block)
            a = offsets[valid] + left[valid]
            b = offsets[valid] + right[valid]
            # Preserve raw x ordering so the line doesn't backtrack in m/z.
            pair = np.stack((np.minimum(a, b), np.maximum(a, b)), axis=1).ravel()
            indices.append(pair)
        return np.concatenate(indices) if indices else np.empty(0, dtype=np.intp)

    def bounds(self, xlim: tuple[float, float] | None) -> tuple[int, int]:
        if xlim is None or not self.sorted_mass:
            return 0, self.mass.size
        low, high = sorted(xlim)
        if not (np.isfinite(low) and np.isfinite(high)):
            return 0, self.mass.size
        return (int(np.searchsorted(self.mass, low, side="left")),
                int(np.searchsorted(self.mass, high, side="right")))

    def indices(self, spec_idx: int, xlim: tuple[float, float] | None,
                pixel_width: float = 1000.0) -> np.ndarray:
        """Get indices appropriate for the visible range and canvas width.

        Zoom far enough and this returns every original finite point.  For
        dense views min/max envelopes keep small peaks rather than skipping
        them as stride sampling would.
        """
        y = self.data[:, spec_idx]
        left, right = self.bounds(xlim)
        if not self.sorted_mass and xlim is not None:
            a, b = sorted(xlim)
            subset = np.flatnonzero(np.isfinite(self.mass) & (self.mass >= a) & (self.mass <= b) & valid_intensity(y))
        else:
            subset = None
        if subset is not None:
            # Non-monotone axes are unusual; fall back to precise visible
            # filtering rather than using incorrect searchsorted bounds.
            if subset.size <= max(500, int(pixel_width * 2.5)):
                return subset
            # Retain global pixel ordering for the fallback by bucketing the
            # visible positions; the chosen values still index raw data.
            return self._extrema_from_indices(y, subset, max(500, int(pixel_width * 2.5)))
        count = right - left
        if count <= 0:
            return np.empty(0, dtype=np.intp)
        target = max(500, min(10000, int(max(1.0, pixel_width) * 2.5)))
        if count <= target:
            idx = np.arange(left, right, dtype=np.intp)
            return idx[valid_intensity(y[left:right])]
        target_bins = max(1, target // 2)
        needed = (count + target_bins - 1) // target_bins
        block = 1 << (needed - 1).bit_length()
        if block < 16:
            native_indices = _native_extrema(y[left:right], needed)
            if native_indices is not None:
                boundary = np.array([0, count - 1], dtype=np.intp)
                boundary = boundary[valid_intensity(y[left + boundary])]
                return np.unique(np.concatenate((native_indices, boundary))) + left
            return self._extrema_from_indices(y, np.arange(left, right, dtype=np.intp), target)
        # Full buckets are retrieved from a reusable global-aligned level.
        complete_start = ((left + block - 1) // block) * block
        complete_end = (right // block) * block
        if complete_start >= complete_end:
            return self._extrema_from_indices(y, np.arange(left, right, dtype=np.intp), target)
        parts = []
        if left < min(complete_start, right):
            parts.append(self._small_extrema(y, left, min(complete_start, right)))
        if complete_start < complete_end:
            level = self._level(spec_idx, block)
            # Sorted sample indices, two entries per global-aligned bucket.
            first = np.searchsorted(level, complete_start, side="left")
            last = np.searchsorted(level, complete_end, side="left")
            parts.append(level[first:last])
        if max(left, complete_end) < right:
            parts.append(self._small_extrema(y, max(left, complete_end), right))
        if not parts:
            return np.empty(0, dtype=np.intp)
        result = np.concatenate(parts)
        return np.unique(result)

    @staticmethod
    def _small_extrema(y: np.ndarray, start: int, end: int) -> np.ndarray:
        values = y[start:end]
        finite = np.flatnonzero(valid_intensity(values))
        if finite.size == 0:
            return np.empty(0, dtype=np.intp)
        first = start + int(finite[0])
        last = start + int(finite[-1])
        lo = start + int(finite[np.argmin(values[finite])])
        hi = start + int(finite[np.argmax(values[finite])])
        return np.unique(np.array([first, lo, hi, last], dtype=np.intp))

    @staticmethod
    def _extrema_from_indices(y: np.ndarray, indices: np.ndarray, target: int) -> np.ndarray:
        """Chunked min/max envelope for short ranges (and unsorted axes)."""
        n = indices.size
        if n <= target:
            return indices[valid_intensity(y[indices])]
        # Avoid expensive Python loops.  Group consecutive source indices,
        # pad only the last group, and preserve the time / m/z ordering.
        groups = max(1, target // 2)
        block = (n + groups - 1) // groups
        padded = ((n + block - 1) // block) * block
        raw = y[indices]
        if raw.dtype == np.uint64:
            positions = _native_extrema(raw, block)
            if positions is None:
                positions = _uint64_extrema(raw, block)
            bounds = np.array([0, n - 1])
            return indices[np.unique(np.concatenate((positions, bounds[valid_intensity(raw[bounds])])))]
        lo = np.full(padded, np.inf)
        hi = np.full(padded, -np.inf)
        finite = np.isfinite(raw)
        lo[:n] = np.where(finite, raw, np.inf)
        hi[:n] = np.where(finite, raw, -np.inf)
        lo = lo.reshape(-1, block)
        hi = hi.reshape(-1, block)
        min_pos = lo.argmin(axis=1)
        max_pos = hi.argmax(axis=1)
        valid = np.isfinite(lo[np.arange(lo.shape[0]), min_pos])
        starts = np.arange(lo.shape[0], dtype=np.intp)[valid] * block
        a = starts + min_pos[valid]
        b = starts + max_pos[valid]
        positions = np.stack((np.minimum(a, b), np.maximum(a, b)), axis=1).ravel()
        # Exact first / last samples improve boundary continuity.
        positions = np.unique(np.concatenate(([0], positions, [n - 1])))
        selected = indices[positions]
        return selected[np.isfinite(y[selected])]
