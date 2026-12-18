from __future__ import annotations

"""Library-backed signal helpers used by peak detection and external APIs.

The converter's production peak detector performs its own Gaussian smoothing
inside each configured mass range.  There is intentionally no baseline-
correction stage in the conversion workflow.  Savitzky-Golay remains available
as a public utility for external exploratory code, but it is not silently
applied by the converter.
"""

import math
from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.stats import median_abs_deviation

from .alignment import validate_mass_axis


def normalize_smoothing_method(method: str) -> str:
    text = str(method or "gaussian").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "gaussian": "gaussian",
        "gaussian_filter": "gaussian",
        "savitzky_golay": "savitzky_golay",
        "savitzkygolay": "savitzky_golay",
        "savgol": "savitzky_golay",
    }
    if text not in aliases:
        raise ValueError(f"Unsupported smoothing method: {method}")
    return aliases[text]


def _odd_window(window_bins: int, n_points: int, *, minimum: int = 3) -> int:
    if n_points < minimum:
        return max(1, n_points)
    window = max(minimum, min(int(window_bins), n_points))
    if window % 2 == 0:
        window -= 1
    return max(minimum, window)


def gaussian_smooth_spectrum(values: np.ndarray, window_bins: int, sigma_bins: float) -> np.ndarray:
    """Smooth a 1-D spectrum with SciPy's Gaussian filter.

    ``window_bins`` controls the finite support.  SciPy expresses support by
    ``truncate`` in standard deviations, so the requested odd window is mapped
    to a truncate value.  Reflecting boundaries avoid zero-padding artefacts.
    """
    y = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if y.ndim != 1:
        raise ValueError("Spectrum must be one-dimensional.")
    if y.size < 2:
        return y.copy()
    sigma = float(sigma_bins)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian sigma must be a positive finite number.")
    window = _odd_window(window_bins, y.size, minimum=3)
    radius = max(1, (window - 1) // 2)
    truncate = max(float(radius) / sigma, 0.5)
    return np.asarray(
        gaussian_filter1d(y, sigma=sigma, mode="reflect", truncate=truncate),
        dtype=np.float64,
    )


def savitzky_golay_smooth_spectrum(
    values: np.ndarray,
    window_bins: int,
    polynomial_order: int,
) -> np.ndarray:
    """Smooth a 1-D spectrum with ``scipy.signal.savgol_filter``."""
    y = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if y.ndim != 1:
        raise ValueError("Spectrum must be one-dimensional.")
    if y.size < 3:
        return y.copy()
    window = _odd_window(window_bins, y.size, minimum=3)
    polynomial = int(polynomial_order)
    if polynomial < 0 or polynomial >= window:
        raise ValueError("Savitzky-Golay polynomial order must be non-negative and smaller than the window.")
    return np.asarray(
        savgol_filter(y, window_length=window, polyorder=polynomial, mode="interp"),
        dtype=np.float64,
    )


def preprocess_peak_detection_spectrum(
    values: np.ndarray,
    *,
    smoothing_enabled: bool = True,
    smoothing_method: str = "gaussian",
    smoothing_window_bins: int = 31,
    smoothing_sigma_bins: float = 5.0,
    savgol_polynomial_order: int = 3,
    **_ignored_legacy_parameters,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Public exploratory smoothing helper.

    Production peak detection does not call this function; its per-range
    Gaussian smoothing is part of ``detect_peaks_with_qc``.  Legacy baseline
    keyword arguments are ignored for API compatibility and no baseline is
    estimated or subtracted.
    """
    raw = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if raw.ndim != 1:
        raise ValueError("Peak-detection spectrum must be one-dimensional.")
    method = normalize_smoothing_method(smoothing_method)
    processed = raw.copy()
    if smoothing_enabled:
        if method == "gaussian":
            processed = gaussian_smooth_spectrum(processed, smoothing_window_bins, smoothing_sigma_bins)
            backend = "scipy.ndimage.gaussian_filter1d"
        else:
            processed = savitzky_golay_smooth_spectrum(
                processed, smoothing_window_bins, savgol_polynomial_order
            )
            backend = "scipy.signal.savgol_filter"
    else:
        backend = "none"
    return processed, {
        "processing_order": "optional_library_smoothing_only",
        "baseline_correction_applied": False,
        "smoothing_enabled": bool(smoothing_enabled),
        "smoothing_method": method,
        "smoothing_window_bins": int(smoothing_window_bins),
        "smoothing_sigma_bins": float(smoothing_sigma_bins),
        "savgol_polynomial_order": int(savgol_polynomial_order),
        "backend": backend,
        "note": "The converter peak detector uses separate per-range Gaussian parameters.",
    }


def estimate_noise_sigma_first_difference(values: np.ndarray) -> float:
    """Robust Gaussian noise estimate from adjacent differences.

    For independent Gaussian noise, the standard deviation of first differences
    is ``sqrt(2) * sigma``.  ``median_abs_deviation(..., scale='normal')`` is
    used as the robust standard-deviation estimator.
    """
    y = np.asarray(values, dtype=np.float64)
    y = y[np.isfinite(y)]
    if y.size < 3:
        return 0.0
    differences = np.diff(y)
    if differences.size == 0:
        return 0.0
    sigma_diff = float(median_abs_deviation(differences, scale="normal", nan_policy="omit"))
    if not np.isfinite(sigma_diff):
        return 0.0
    return max(0.0, sigma_diff / math.sqrt(2.0))


def mz_decimal_fraction(mz: float) -> float:
    value = float(mz)
    if not np.isfinite(value):
        return float("nan")
    return float(value - math.floor(value))


def decimal_fraction_is_in_bounds(mz: float, lower: float, upper: float) -> bool:
    fraction = mz_decimal_fraction(mz)
    lo = float(lower)
    hi = float(upper)
    if not (np.isfinite(fraction) and np.isfinite(lo) and np.isfinite(hi)):
        return False
    tolerance = 8.0 * np.finfo(np.float64).eps * max(1.0, abs(float(mz)), abs(lo), abs(hi))
    return bool(fraction >= lo - tolerance and fraction <= hi + tolerance)


def fractional_index_to_mz(mass_axis: np.ndarray, index_value: float) -> float:
    axis = validate_mass_axis(mass_axis, name="mass axis", min_points=2)
    return fractional_index_to_mz_validated(axis, index_value)


def fractional_index_to_mz_validated(mass_axis: np.ndarray, index_value: float) -> float:
    """Interpolate an index coordinate on an already validated mass axis.

    This is mathematically equivalent to ``np.interp(index, arange(n), axis)``
    but avoids allocating an ``arange`` vector and re-validating the same mass
    axis inside candidate/peak loops. Callers must validate the axis once before
    entering the loop.
    """
    axis = np.asarray(mass_axis, dtype=np.float64)
    index = float(index_value)
    if not np.isfinite(index):
        return float("nan")
    index = min(max(index, 0.0), float(axis.size - 1))
    lower = int(math.floor(index))
    upper = min(lower + 1, axis.size - 1)
    if upper == lower:
        return float(axis[lower])
    fraction = index - float(lower)
    return float(axis[lower] + fraction * (axis[upper] - axis[lower]))
