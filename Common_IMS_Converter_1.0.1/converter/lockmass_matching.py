"""Reference-relative lock matching on the existing common bin axis.

Only matching patches are compared here; input intensity arrays are never changed.
Correlation removes a constant baseline and an intensity scale. It cannot establish
chemical identity: similarly shaped competing peaks are explicitly ambiguous.
"""
import numpy as np
from scipy.signal import find_peaks, peak_widths
from .alignment import valid_intensity


class LockMatchError(ValueError):
    """A requested lock could not be identified reliably."""


MIN_CORRELATION = 0.80
AMBIGUITY_MARGIN = 0.03
PEAK_POSITION_METHOD = "reference_relative_quadratic_apex"


def _local_peaks(values, lo, hi):
    """Use actual neighbours, including those outside the search window."""
    start, stop = max(0, lo - 1), min(values.size, hi + 1)
    patch = values[start:stop]
    valid = valid_intensity(patch)
    raw = np.ma.getdata(patch)
    if raw.dtype == np.uint64:
        # Compare full-width counts when locating plateau peaks and maxima.
        changes = np.flatnonzero((raw[1:] != raw[:-1]) | (valid[1:] != valid[:-1])) + 1
        a, b = changes[:-1], changes[1:] - 1
        keep = valid[a] & valid[a - 1] & valid[b + 1]
        keep &= (raw[a] > raw[a - 1]) & (raw[b] > raw[b + 1])
        positions = ((a[keep] + b[keep]) // 2) + start
    else:
        positions = find_peaks(np.where(valid, raw, -np.inf))[0] + start
    positions = positions[(positions >= lo) & (positions < hi)]
    return positions[valid_intensity(values[positions - 1])
                     & valid_intensity(values[positions])
                     & valid_intensity(values[positions + 1])]


def _shape_values(values, valid):
    # The shape calculation is relative to a local baseline. Subtract it in
    # integer arithmetic first so adjacent counts above 2^53 remain distinct.
    raw = np.ma.getdata(values)
    if raw.dtype == np.uint64 and valid.any():
        finite = raw[valid]
        relative = np.zeros(raw.shape, dtype=np.float64)
        relative[valid] = finite - finite.min()
        return relative
    return np.where(valid, raw, 0.0).astype(np.float64)


def _apex_offset(values, peak):
    """Fit the three bins around a maximum and return the vertex offset."""
    left, center, right = np.ma.getdata(values[peak - 1:peak + 2]).tolist()
    if center < left or center < right:
        return 0.0
    # Subtract before converting so uint64 counts that differ by one above
    # 2**53 still give different peak slopes.
    left_drop = float(center - left)
    right_drop = float(center - right)
    total_drop = left_drop + right_drop
    if not np.isfinite(total_drop) or total_drop <= 0.0:
        return 0.0
    return 0.5 * ((left_drop - right_drop) / total_drop)


def match_lock_peak(
    mass, reference, moving, target_mz, tolerance, *,
    min_correlation=MIN_CORRELATION, ambiguity_margin=AMBIGUITY_MARGIN,
):
    """Return an auditable match or raise LockMatchError.

    The target remains the user's selected reference coordinate. The returned
    observed coordinate is the corresponding point on the moving peak, including
    the same offset from its refined apex. The same three-point fit is applied
    to both peaks, so identical asymmetric profiles have zero shift.
    """
    if not -1.0 <= min_correlation <= 1.0:
        raise LockMatchError("Minimum correlation must be between -1 and 1.")
    if not 0.0 <= ambiguity_margin <= 2.0:
        raise LockMatchError("Correlation margin must be between 0 and 2.")
    axis = np.asarray(mass, dtype=np.float64)
    ref = np.asanyarray(reference)
    values = np.asanyarray(moving)
    target_mz, tolerance = float(target_mz), float(tolerance)
    if (axis.ndim != 1 or axis.size < 3 or ref.shape != axis.shape
            or values.shape != axis.shape or not np.all(np.isfinite(axis))
            or np.any(np.diff(axis) <= 0)):
        raise LockMatchError('Matching needs equal-length spectra on an increasing finite mass axis')
    if not np.isfinite(target_mz) or not np.isfinite(tolerance) or tolerance <= 0:
        raise LockMatchError('Matching needs a finite target and a positive tolerance')
    if not axis[0] <= target_mz <= axis[-1]:
        raise LockMatchError('Reference lock lies outside the mass axis')
    lo = int(np.searchsorted(axis, target_mz - tolerance, side='left'))
    hi = int(np.searchsorted(axis, target_mz + tolerance, side='right'))
    ref_peaks = _local_peaks(ref, lo, hi)
    if not ref_peaks.size:
        raise LockMatchError('No complete reference peak within tolerance')
    ref_peak = int(min(ref_peaks, key=lambda p: abs(axis[p] - target_mz)))
    # Estimate the local width without scanning across invalid padded bins.
    start, stop = max(0, lo - 1), min(axis.size, hi + 1)
    ref_neighbourhood = ref[start:stop]
    finite_ref = _shape_values(ref_neighbourhood, valid_intensity(ref_neighbourhood))
    width = float(peak_widths(finite_ref, [ref_peak - start])[0][0])
    target_bin = float(np.interp(target_mz, axis, np.arange(axis.size)))
    if abs(target_bin - ref_peak) > max(3.0, width / 2.0):
        raise LockMatchError('Select a reference lock close to the peak apex')
    half = max(3, int(np.ceil(2.0 * width)))
    half = min(half, ref_peak, axis.size - 1 - ref_peak)
    if half < 2:
        raise LockMatchError('Reference peak is too close to the spectrum edge')
    template = ref[ref_peak - half:ref_peak + half + 1]
    template_valid = valid_intensity(template)
    if not np.all(template_valid):
        raise LockMatchError('Reference peak neighbourhood contains missing bins')
    template = _shape_values(template, template_valid)
    template = template - template.mean()
    template_norm = float(np.linalg.norm(template))
    if template_norm <= 0:
        raise LockMatchError('Reference peak has no local intensity variation')
    candidates = []
    for peak in _local_peaks(values, lo, hi):
        peak = int(peak)
        if peak < half or peak + half >= axis.size:
            continue
        patch = values[peak - half:peak + half + 1]
        patch_valid = valid_intensity(patch)
        if not np.all(patch_valid):
            continue
        relative = _shape_values(patch, patch_valid)
        centered = relative - relative.mean()
        norm = float(np.linalg.norm(centered))
        if norm <= 0:
            continue
        score = float(np.clip(np.dot(centered, template) / (norm * template_norm), -1.0, 1.0))
        candidates.append((score, peak))
    if not candidates:
        raise LockMatchError('No complete moving peak within tolerance')
    candidates.sort(key=lambda item: (-item[0], abs(axis[item[1]] - target_mz)))
    score, peak = candidates[0]
    if score < min_correlation:
        raise LockMatchError(f'Weak reference-shape match (correlation {score:.3f})')
    # Multiple noisy maxima on one peak are not separate competing features.
    rivals = [item for item in candidates[1:] if abs(item[1] - peak) >= max(3.0, width)]
    if rivals and score - rivals[0][0] < ambiguity_margin:
        raise LockMatchError('Ambiguous reference-shape match; narrow the tolerance or select another lock')
    reference_offset = _apex_offset(ref, ref_peak)
    moving_offset = _apex_offset(values, peak)
    shift_bins = (peak - ref_peak) + (moving_offset - reference_offset)
    observed_bin = target_bin + shift_bins
    observed = float(np.interp(observed_bin, np.arange(axis.size), axis))
    if not 0 <= observed_bin <= axis.size - 1 or abs(observed - target_mz) > tolerance:
        raise LockMatchError('Matched reference-relative position is outside tolerance')
    return dict(target_mz=target_mz, observed_mz=observed,
                reference_peak_bin=ref_peak, observed_peak_bin=peak,
                reference_apex_bin=ref_peak + reference_offset,
                observed_apex_bin=peak + moving_offset,
                shift_bins=shift_bins,
                template_correlation=score, template_half_width_bins=half,
                candidate_count=len(candidates),
                position_method=PEAK_POSITION_METHOD)
