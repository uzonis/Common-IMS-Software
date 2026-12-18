from __future__ import annotations

"""Shared numerical helpers used by non-vendor readers."""

from typing import Iterable, Sequence, Tuple
import numpy as np

from ..alignment import validate_mass_axis, prepare_linear_resampler, apply_prepared_resampler


def resample_profile(
    source_mz: np.ndarray,
    source_intensity: np.ndarray,
    target_mz: np.ndarray,
) -> np.ndarray:
    source_mz = validate_mass_axis(source_mz, name="source mass axis", min_points=2)
    target_mz = validate_mass_axis(target_mz, name="target mass axis", min_points=2)
    intensity = np.asarray(source_intensity, dtype=np.float64)
    if intensity.ndim != 1 or intensity.size != source_mz.size:
        raise ValueError("Profile intensity and source m/z arrays must have equal length.")
    if source_mz.size == target_mz.size and np.allclose(source_mz, target_mz, rtol=1e-7, atol=1e-7):
        return intensity.astype(np.float64)
    mapping = prepare_linear_resampler(source_mz, target_mz)
    return apply_prepared_resampler(intensity, mapping).astype(np.float64)


def cluster_centroid_axis(
    mz_arrays: Iterable[np.ndarray],
    tolerance_mz: float,
) -> np.ndarray:
    """Build a deterministic global centroid axis from processed spectra.

    Values are sorted and grouped when the next value is within ``tolerance_mz``
    of the running intensity-independent cluster mean.  The output is float32,
    matching the canonical HDF5 schema.
    """
    tolerance = float(tolerance_mz)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Centroid consolidation tolerance must be non-negative.")
    pieces = []
    for values in mz_arrays:
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            pieces.append(arr)
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    values = np.sort(np.concatenate(pieces))
    clusters = []
    running_sum = float(values[0])
    count = 1
    mean = float(values[0])
    for idx in range(1, values.size):
        value = float(values[idx])
        if value - mean <= tolerance:
            running_sum += value
            count += 1
            mean = running_sum / count
        else:
            clusters.append(mean)
            running_sum = value
            count = 1
            mean = value
    clusters.append(mean)
    # The canonical schema stores m/z as float32. Distinct float64 cluster
    # means can occasionally round to the same float32 value at high mass;
    # consolidate those values so the stored centroid axis remains unique and
    # strictly increasing.
    return np.unique(np.asarray(clusters, dtype=np.float32))


def map_centroid_spectrum(
    source_mz: np.ndarray,
    source_intensity: np.ndarray,
    target_mz: np.ndarray,
    tolerance_mz: float,
) -> np.ndarray:
    """Map a centroid spectrum to a dense global axis by nearest-bin summation."""
    src_mz = np.asarray(source_mz, dtype=np.float64)
    src_i = np.asarray(source_intensity, dtype=np.float64)
    target = np.asarray(target_mz, dtype=np.float64)
    if src_mz.ndim != 1 or src_i.ndim != 1 or src_mz.size != src_i.size:
        raise ValueError("Centroid m/z and intensity arrays must be 1-D and equal length.")
    out = np.zeros(target.size, dtype=np.float64)
    if target.size == 0 or src_mz.size == 0:
        return out
    tolerance = float(tolerance_mz)
    positions = np.searchsorted(target, src_mz)
    for idx, pos in enumerate(positions):
        candidates = []
        if pos < target.size:
            candidates.append(int(pos))
        if pos > 0:
            candidates.append(int(pos - 1))
        if not candidates:
            continue
        best = min(candidates, key=lambda j: abs(float(target[j]) - float(src_mz[idx])))
        if tolerance == 0 or abs(float(target[best]) - float(src_mz[idx])) <= tolerance:
            out[best] += np.float64(src_i[idx])
    return out
