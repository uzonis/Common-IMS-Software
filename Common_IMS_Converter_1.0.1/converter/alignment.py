from __future__ import annotations
"""Mass-axis validation, interpolation and alignment operations."""
import math, copy
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

def validate_mass_axis(
    mass_axis: np.ndarray,
    *,
    name: str = "mass_axis",
    min_points: int = 2,
) -> np.ndarray:
    axis = np.asarray(mass_axis, dtype=np.float64)
    if axis.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if axis.size < min_points:
        raise ValueError(f"{name} must contain at least {min_points} points.")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} contains non-finite values.")
    if axis.size > 1 and not np.all(np.diff(axis) > 0):
        raise ValueError(f"{name} must be strictly increasing.")
    return axis

def alignment_mass_axis(values, *, min_points=2):
    """Validate that the working float32 axis can represent every mass bin."""
    with np.errstate(over="ignore"):
        axis = np.asarray(values, dtype=np.float32)
    validate_mass_axis(axis, name="float32 alignment mass axis", min_points=min_points)
    return axis


def valid_intensity(values):
    """Find available intensity bins in numeric or masked count arrays."""
    raw = np.ma.getdata(values)
    mask = np.ma.getmask(values)
    if mask is np.ma.nomask:
        return np.isfinite(raw)
    return ~mask if raw.dtype.kind in "iu" else np.isfinite(raw) & ~mask


def alignment_counts(values, *, order="K"):
    """Convert a profile to uint64, keeping missing bins in a separate mask."""
    from .count_storage import storage_counts

    counts = np.ma.getdata(values)
    mask = np.ma.getmask(values)
    if counts.dtype.kind == "f" and np.isnan(counts).any():
        mask = np.logical_or(mask, np.isnan(counts))
    if np.any(mask):
        counts = np.where(mask, 0, counts)
    counts = storage_counts(counts, np.dtype("uint64"), "Alignment intensity")
    return np.ma.array(counts, mask=mask, order=order, copy=True)


def select_mass_window(
    mass_axis: np.ndarray,
    mass_min: Optional[float],
    mass_max: Optional[float],
) -> Tuple[int, int]:
    """Return a half-open index interval contained in the requested mass range."""
    axis = validate_mass_axis(mass_axis)
    if mass_min is not None and not np.isfinite(float(mass_min)):
        raise ValueError("mass_min must be finite.")
    if mass_max is not None and not np.isfinite(float(mass_max)):
        raise ValueError("mass_max must be finite.")
    if mass_min is not None and mass_max is not None and float(mass_max) < float(mass_min):
        raise ValueError("mass_max must be greater than or equal to mass_min.")

    i0 = 0 if mass_min is None else int(np.searchsorted(axis, float(mass_min), side="left"))
    i1 = axis.size if mass_max is None else int(np.searchsorted(axis, float(mass_max), side="right"))
    i0 = max(0, min(i0, axis.size))
    i1 = max(0, min(i1, axis.size))
    if i1 <= i0:
        raise ValueError(
            f"Empty mass window: mass_min={mass_min}, mass_max={mass_max} "
            f"-> indices [{i0}:{i1}] over {axis.size} bins."
        )
    return i0, i1

def source_window_for_reference(source_mass, reference_mass):
    """Include source endpoints rounded to float32 by the reference reader.

    Rounding must not drop the matching first/last source bin before alignment.
    User-entered crop limits still use select_mass_window's exact semantics.
    """
    source = validate_mass_axis(source_mass)
    reference = validate_mass_axis(reference_mass)
    i0 = int(np.searchsorted(source, reference[0], side="left"))
    i1 = int(np.searchsorted(source, reference[-1], side="right"))
    tolerance = np.finfo(np.float32).eps
    if i0 > 0 and np.isclose(source[i0 - 1], reference[0], rtol=tolerance, atol=0):
        i0 -= 1
    if i1 < source.size and np.isclose(source[i1], reference[-1], rtol=tolerance, atol=0):
        i1 += 1
    if i1 <= i0:
        raise ValueError("The reference and source mass windows do not overlap.")
    return i0, i1


def bounded_window(requested: int, n_points: int, *, minimum: int = 1) -> int:
    if n_points <= 0:
        return 0
    return max(minimum, min(int(requested), int(n_points)))


def arrays_close(a: np.ndarray, b: np.ndarray, rtol: float = 1e-7, atol: float = 1e-7) -> bool:
    if a is None or b is None:
        return False
    aa = np.asarray(a)
    bb = np.asarray(b)
    if aa.shape != bb.shape:
        return False
    return bool(np.allclose(aa, bb, rtol=rtol, atol=atol, equal_nan=True))

def prepare_linear_resampler(source_mass: np.ndarray, target_mass: np.ndarray) -> Dict[str, np.ndarray]:
    """Precompute indices and weights for repeated 1-D linear interpolation."""
    source = validate_mass_axis(source_mass, name="source mass axis", min_points=2)
    target = np.asarray(target_mass, dtype=np.float64)
    if target.ndim != 1 or not np.all(np.isfinite(target)):
        raise ValueError("target mass axis must be a finite one-dimensional array.")

    right = np.searchsorted(source, target, side="left")
    valid = (target >= source[0]) & (target <= source[-1])
    right = np.clip(right, 0, source.size - 1)
    left = np.clip(right - 1, 0, source.size - 1)

    exact_first = right == 0
    left[exact_first] = 0
    denom = source[right] - source[left]
    weight = np.zeros(target.shape, dtype=np.float64)
    nonzero = denom != 0
    weight[nonzero] = (target[nonzero] - source[left[nonzero]]) / denom[nonzero]
    weight = np.clip(weight, 0.0, 1.0)
    return {
        "left": left.astype(np.int64),
        "right": right.astype(np.int64),
        "weight": weight,
        "valid": valid,
    }

def apply_prepared_resampler(
    source_intensity: np.ndarray,
    mapping: Dict[str, np.ndarray],
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    raw_values = np.ma.getdata(source_intensity)
    left = mapping["left"]
    right = mapping["right"]
    weight = mapping["weight"]
    valid = mapping["valid"]
    if raw_values.ndim != 1:
        raise ValueError("source_intensity must be one-dimensional.")
    if left.size and (min(left.min(), right.min()) < 0 or max(left.max(), right.max()) >= raw_values.size):
        raise ValueError("Prepared resampler does not match the source spectrum length.")
    if raw_values.dtype == np.uint64:
        from .native_alignment import resample_uint64
        mask = np.ma.getmask(source_intensity)
        if mask is not np.ma.nomask:
            valid = valid & ~(mask[left] | mask[right])
        out = resample_uint64(
            raw_values, np.ascontiguousarray(left, dtype=np.int64),
            np.ascontiguousarray(right, dtype=np.int64),
            np.ascontiguousarray(weight, dtype=np.float64),
            np.ascontiguousarray(valid, dtype=np.bool_),
        )
        return np.ma.array(out, mask=np.ma.nomask if valid.all() else ~valid)
    values = np.asarray(raw_values, dtype=np.float64)
    out = np.full(left.shape, fill_value, dtype=np.float64)
    if np.any(valid):
        lv = values[left[valid]]
        rv = values[right[valid]]
        w = weight[valid]
        out[valid] = lv * (1.0 - w) + rv * w
    return out

def resample_to_reference(
    source_mass: np.ndarray,
    source_intensity: np.ndarray,
    reference_mass: np.ndarray,
) -> np.ndarray:
    source = validate_mass_axis(source_mass, name="source mass axis", min_points=2)
    values = np.asanyarray(source_intensity)
    if values.ndim != 1 or values.size != source.size:
        raise ValueError("Source mass and intensity arrays must have equal lengths.")
    mapping = prepare_linear_resampler(source, reference_mass)
    return apply_prepared_resampler(values, mapping)

def _copy_spectrum(spectrum):
    if np.asanyarray(spectrum).dtype == np.uint64:
        return np.ma.asarray(spectrum).copy()
    return np.asarray(spectrum, dtype=np.float64).copy()


def _pad_deleted_bins(spectrum, keep):
    kept = spectrum[keep]
    if spectrum.dtype == np.uint64:
        new = np.ma.array(np.zeros(spectrum.shape, dtype=np.uint64), mask=True)
    else:
        new = np.full_like(spectrum, np.nan)
    new[:kept.size] = kept
    return new


def delete_bins_shift_pad(spectrum: np.ndarray, bins: List[int]) -> np.ndarray:
    out = _copy_spectrum(spectrum)
    if not bins:
        return out
    n = out.size
    valid_bins = []
    for value in bins:
        b = int(value)
        if not 0 <= b < n:
            raise ValueError(
                f"delete_bins index {b} is outside the {n}-bin spectrum; the recipe was "
                "saved for a different bin window.")
        valid_bins.append(b)
    valid_bins = sorted(set(valid_bins))
    if not valid_bins:
        return out
    keep = np.ones(n, dtype=bool)
    keep[valid_bins] = False
    return _pad_deleted_bins(out, keep)


def insert_bins_shift(spectrum: np.ndarray, bins: List[int], fill: str = "copy_previous") -> np.ndarray:
    """0.7.0 manual alignment: shift content right and insert a new bin at each
    position (duplicates allowed, applied left to right). ``fill="copy_previous"``
    copies the bin to the left of the insertion point; ``fill="zero"`` inserts a
    literal 0. Bin count stays constant — the last element is dropped, the mirror
    of delete_bins_shift_pad."""
    out = _copy_spectrum(spectrum)
    positions = []
    for value in bins:
        p = int(value)
        if not 0 <= p < out.size:
            raise ValueError(
                f"insert_bins position {p} is outside the {out.size}-bin spectrum; "
                "the recipe was saved for a different bin window.")
        if p == 0 and fill == "copy_previous":
            raise ValueError(
                "insert_bins with fill='copy_previous' cannot target bin 0: there is no "
                "left neighbour to copy. Use bin >= 1 or fill='zero'.")
        positions.append(p)
    positions.sort()
    for p in positions:
        prev = out[p - 1] if fill == "copy_previous" else 0
        if p + 1 < out.size:
            out[p + 1:] = out[p:-1]
        out[p] = prev
    return out

def canonicalize_alignment_operation(op: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize old and new recipe keys into one stable operation schema."""
    item = dict(op or {})
    op_type = str(item.get("type", "")).strip()
    if op_type == "delete_bins":
        bins = []
        for value in item.get("bins", []):
            try:
                bins.append(int(value))
            except Exception:
                pass
        item["bins"] = sorted(set(bins))
        masses = item.get("masses", item.get("bin_masses", []))
        if isinstance(masses, str):
            masses = [v for v in masses.replace(";", " ").split() if v]
        parsed_masses = []
        for value in masses or []:
            try:
                parsed_masses.append(float(value))
            except Exception:
                pass
        item["masses"] = parsed_masses
    elif op_type == "insert_bins":
        bins = []
        for value in item.get("bins", []):
            try:
                bins.append(int(value))
            except Exception:
                pass
        item["bins"] = sorted(bins)
        fill = str(item.get("fill", "copy_previous")).strip().lower()
        item["fill"] = "zero" if fill in {"zero", "0", "zeros", "empty"} else "copy_previous"
    elif op_type == "lock_mass":
        if item.get('calibration_model') == 'polynomial':
            from .polynomial_lockmass import validate_polynomial_operation
            validate_polynomial_operation(item)
        coeffs = item.get("coeffs", item.get("coefficients"))
        parsed_coeffs = []
        if isinstance(coeffs, (list, tuple, np.ndarray)):
            for value in list(coeffs)[:2]:
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(parsed):
                    parsed_coeffs.append(parsed)
        if len(parsed_coeffs) == 2:
            item["coeffs"] = parsed_coeffs
        else:
            item.pop("coeffs", None)

        def finite_float_list(values: Any) -> List[float]:
            parsed_values: List[float] = []
            if values is None:
                return parsed_values
            if isinstance(values, str):
                values = [v for v in values.replace(";", " ").replace(",", " ").split() if v]
            try:
                iterator = iter(values)
            except TypeError:
                iterator = iter([values])
            for value in iterator:
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(parsed):
                    parsed_values.append(parsed)
            return parsed_values

        item["target_masses"] = finite_float_list(
            item.get("target_masses", item.get("targets", []))
        )
        item["observed_masses"] = finite_float_list(
            item.get("observed_masses", item.get("observed", []))
        )
        item["residuals"] = finite_float_list(item.get("residuals", []))
        item.pop("targets", None)
        item.pop("observed", None)
        item.pop("coefficients", None)
    item["type"] = op_type
    return item

def compile_alignment_operations(
    mass_axis: np.ndarray,
    operations: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Precompile reusable masks/interpolation maps for per-pixel alignment."""
    axis = validate_mass_axis(mass_axis, name="alignment mass axis", min_points=2)
    compiled: List[Dict[str, Any]] = []
    for raw_op in operations or []:
        op = canonicalize_alignment_operation(raw_op)
        if op.get("type") == "delete_bins":
            bins = [int(b) for b in op.get("bins", [])]
            outside = sorted({b for b in bins if not 0 <= b < axis.size})
            if outside:
                raise ValueError(
                    f"delete_bins indices {outside} are outside the {axis.size}-bin "
                    "alignment axis (the export crop window); the recipe was saved for "
                    "a different m/z range.")
            keep = np.ones(axis.size, dtype=bool)
            keep[bins] = False
            compiled.append({"type": "delete_bins", "keep": keep})
        elif op.get("type") == "insert_bins":
            bins = [int(b) for b in op.get("bins", [])]
            if not bins:
                raise ValueError(
                    "insert_bins operation selected no bins; nothing to insert.")
            outside = sorted({b for b in bins if not 0 <= b < axis.size})
            if outside:
                raise ValueError(
                    f"insert_bins indices {outside} are outside the {axis.size}-bin "
                    "alignment axis (the export crop window); the recipe was saved for "
                    "a different m/z range.")
            fill = op.get("fill", "copy_previous")
            if 0 in bins and fill == "copy_previous":
                raise ValueError(
                    "insert_bins with fill='copy_previous' cannot target bin 0: there "
                    "is no left neighbour to copy. Use bin >= 1 or fill='zero'.")
            compiled.append({"type": "insert_bins",
                             "bins": sorted(bins),
                             "fill": fill})
        elif op.get("type") == "lock_mass":
            model=op.get('calibration_model','linear')
            if model == 'polynomial':
                from .polynomial_lockmass import evaluate_polynomial_curve
                corrected_mass = evaluate_polynomial_curve(axis, op)
                if np.any(np.diff(corrected_mass) <= 0):
                    raise ValueError('Polynomial calibration must remain strictly increasing')
                compiled.append({'type': 'lock_mass', 'mapping': prepare_linear_resampler(corrected_mass, axis)})
                continue
            if model!='linear':raise ValueError(f'Unsupported lock-mass calibration model: {model}')
            coeffs = op.get("coeffs")
            if not coeffs or len(coeffs) < 2:
                continue
            a, b = float(coeffs[0]), float(coeffs[1])
            if not np.isfinite(a) or not np.isfinite(b) or a <= 0:
                raise ValueError(f"Invalid lock-mass coefficients: {coeffs}")
            corrected_mass = a * axis + b
            mapping = prepare_linear_resampler(corrected_mass, axis)
            compiled.append({"type": "lock_mass", "mapping": mapping})
    return compiled

def apply_compiled_alignment(
    spectrum: np.ndarray,
    compiled_operations: Optional[List[Dict[str, Any]]],
) -> np.ndarray:
    out = _copy_spectrum(spectrum)
    for op in compiled_operations or []:
        if op.get("type") == "delete_bins":
            out = _pad_deleted_bins(out, op["keep"])
        elif op.get("type") == "insert_bins":
            out = insert_bins_shift(out, op["bins"], op["fill"])
        elif op.get("type") == "lock_mass":
            out = apply_prepared_resampler(out, op["mapping"])
    return out

def apply_mass_correction_and_resample_to_axis(
    spectrum: np.ndarray,
    mass_axis: np.ndarray,
    coeffs: Tuple[float, float],
) -> np.ndarray:
    if coeffs is None:
        return _copy_spectrum(spectrum)
    compiled = compile_alignment_operations(
        mass_axis,
        [{"type": "lock_mass", "coeffs": coeffs}],
    )
    return apply_compiled_alignment(spectrum, compiled)

def apply_alignment_operations(
    spectrum: np.ndarray,
    mass_axis: np.ndarray,
    operations: Optional[List[Dict[str, Any]]],
) -> np.ndarray:
    if not operations:
        return np.asanyarray(spectrum).copy()
    return apply_compiled_alignment(spectrum, compile_alignment_operations(mass_axis, operations))


# ---------------------------------------------------------------------------
# Fused tap operator: compose resample + alignment ops + final slice into ONE
# gather/weight matrix so per-pixel export alignment costs a single vectorized
# pass per row block instead of one interpolation pass per operation.
# ---------------------------------------------------------------------------

def _compact_alignment_taps(idx: np.ndarray, weights: np.ndarray):
    """Combine repeated source-bin contributions without discarding NaN support.

    Keep even zero-weight source indices: legacy interpolation propagates
    0*NaN. Padding duplicates an existing source index rather than introducing
    unrelated input support. Float64 accumulation limits weight-summing error.
    """
    if idx.shape[1] <= 1 or len(idx) == 0:
        return idx, weights
    order = np.argsort(idx, axis=1, kind="stable")
    sorted_idx = np.take_along_axis(idx, order, axis=1)
    sorted_weights = np.take_along_axis(weights, order, axis=1)
    starts = np.ones(idx.shape, dtype=bool)
    starts[:, 1:] = sorted_idx[:, 1:] != sorted_idx[:, :-1]
    groups = np.cumsum(starts, axis=1) - 1
    width = int(groups.max()) + 1
    compact_idx = np.repeat(sorted_idx[:, :1], width, axis=1)
    compact_weights = np.zeros(compact_idx.shape, dtype=np.float64)
    rows = np.arange(len(idx))[:, None]
    compact_idx[rows, groups] = sorted_idx
    np.add.at(compact_weights, (rows, groups), sorted_weights)
    return compact_idx, compact_weights


def compose_alignment_operator(
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    compiled_operations: Optional[List[Dict[str, Any]]],
    final_i0: int = 0,
    final_i1: Optional[int] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Collapse resample + compiled ops + final slice into one tap operator.

    Returns ``{"idx": (n, k) int64, "wgt": (n, k) float32/float64, "valid": (n,) bool}``
    such that ``apply_tap_operator`` reproduces
    ``apply_prepared_resampler`` + ``apply_compiled_alignment`` + slice,
    including NaN semantics (invalid bins and any bin whose taps touch a NaN
    input bin become NaN). Returns ``None`` for a pure slice (axes match,
    no operations), or when another lock-mass stage would exceed the tap
    budget. Callers retain their slice/compiled sequential fallback then.
    Compaction preserves the linear operation up to floating-point rounding;
    interpolation weights and output retain float64 precision.
    """
    source = validate_mass_axis(source_mass, name="source mass axis", min_points=2)
    target = validate_mass_axis(target_mass, name="target mass axis", min_points=2)
    n = target.size
    if arrays_close(source, target):
        idx = np.arange(n, dtype=np.int64)[:, None]
        wgt = np.ones((n, 1), dtype=np.float64)
        valid = np.ones(n, dtype=bool)
    else:
        mapping = prepare_linear_resampler(source, target)
        idx = np.stack([mapping["left"], mapping["right"]], axis=1).astype(np.int64)
        wgt = np.stack([1.0 - mapping["weight"], mapping["weight"]], axis=1)
        valid = mapping["valid"].astype(bool).copy()
    # Tap invariant: out[j] = sum_t wgt[j,t] * V[idx[j,t]].  An insert shifts
    # output rows (selection), so the inserted row re-gathers whatever the
    # shifted source was — copy_previous needs no extra state, and its NaN
    # semantics follow the source taps. A zero-filled insert zeroes the row's
    # taps so the gathered value is replaced by a literal 0 (valid stays True,
    # matching the manual path where 0 is inserted even on a NaN source).
    for op in compiled_operations or []:
        op_type = op.get("type")
        if op_type == "lock_mass":
            mapping = op["mapping"]
            a_idx = np.stack([mapping["left"], mapping["right"]], axis=1).astype(np.int64)
            a_w = np.stack([1.0 - mapping["weight"], mapping["weight"]], axis=1)
            a_ok = mapping["valid"].astype(bool)
            k = idx.shape[1]
            # Avoid exponential allocation for pathological recipes. The caller
            # already has a compiled sequential fallback with identical ops.
            if k > 16:
                return None
            new_idx = np.empty((n, 2 * k), dtype=np.int64)
            new_w = np.empty((n, 2 * k), dtype=np.float64)
            for j in (0, 1):
                sel = a_idx[:, j]
                new_idx[:, j * k:(j + 1) * k] = idx[sel]
                new_w[:, j * k:(j + 1) * k] = a_w[:, j:j + 1] * wgt[sel]
            # NaN semantics: a tap touching an invalid position yields NaN
            # (0 * NaN = NaN in the current float pipeline), so AND all taps.
            valid = a_ok & valid[a_idx[:, 0]] & valid[a_idx[:, 1]]
            idx, wgt = _compact_alignment_taps(new_idx, new_w)
        elif op_type == "delete_bins":
            keep = np.flatnonzero(op["keep"]).astype(np.int64)
            sel = np.zeros(n, dtype=np.int64)
            copied = min(keep.size, n)
            sel[:copied] = keep[:copied]
            padded_ok = np.zeros(n, dtype=bool)
            padded_ok[:copied] = True
            idx = idx[sel]
            wgt = wgt[sel]
            valid = valid[sel] & padded_ok
        elif op_type == "insert_bins":
            zero_fill = str(op.get("fill", "copy_previous")) == "zero"
            for p in op["bins"]:
                sel = np.arange(n, dtype=np.int64)
                sel[p:] = np.maximum(sel[p:] - 1, 0)
                idx = idx[sel]
                wgt = wgt[sel]
                valid = valid[sel].copy()
                if zero_fill:
                    # Literal 0 at the inserted position regardless of whatever
                    # the gathered source value would have been: drop its taps
                    # and (for a 0 constant) leave the additive term at 0.
                    wgt[p, :] = 0.0
                    valid[p] = True
    i0 = max(0, int(final_i0))
    i1 = n if final_i1 is None else min(n, int(final_i1))
    idx, wgt, valid = idx[i0:i1], wgt[i0:i1], valid[i0:i1]
    if (idx.shape[1] == 1 and bool(valid.all())
            and np.array_equal(idx[:, 0], np.arange(i0, i1, dtype=np.int64))
            and np.all(wgt[:, 0] == 1.0)):
        return None
    return {"idx": idx, "wgt": wgt, "valid": valid}


def apply_tap_operator(block: np.ndarray, operator: Dict[str, np.ndarray], *, backend=None) -> np.ndarray:
    """Apply compact alignment using C when available, or the NumPy reference."""
    from .native_alignment import try_native_alignment
    native = try_native_alignment(block, operator, backend)
    if native is not None:
        return native
    return _apply_tap_operator_numpy(block, operator)


def _apply_tap_operator_numpy(block: np.ndarray, operator: Dict[str, np.ndarray]) -> np.ndarray:
    """Apply a composed tap operator to a 2-D block of spectra (vectorized).

    ``block`` rows are float32/float64 spectra on the operator's source axis.
    Returns float64 ``(rows, n)`` with NaN in invalid bins and wherever a tap
    touched a NaN input bin — matching the per-pixel pipeline's semantics.
    """
    values = np.asarray(block)
    if values.ndim == 1:
        values = values[None, :]
    idx = operator["idx"]
    wgt = operator["wgt"]
    valid = operator["valid"]
    n = idx.shape[0]
    k = idx.shape[1]
    out = np.empty((values.shape[0], n), dtype=np.float64)
    # Keep the float64 accumulator chunk small (~16 MiB) for wide mass axes.
    chunk = max(1, int(16 * 1024 * 1024 // (max(1, n) * 8)))
    for start in range(0, values.shape[0], chunk):
        rows = values[start:start + chunk]
        acc = np.zeros((rows.shape[0], n), dtype=np.float64)
        for tap in range(k):
            acc += np.take(rows, idx[:, tap], axis=1) * wgt[None, :, tap]
        part = acc
        if not valid.all():
            part[:, ~valid] = np.nan
        out[start:start + chunk] = part
    return out

def determine_common_valid_slice(data_matrix: np.ndarray) -> Tuple[int, int]:
    """Return the longest contiguous interval available in every spectrum."""
    data = np.asanyarray(data_matrix)
    if data.ndim != 2 or data.size == 0:
        return 0, 0
    valid_rows = np.all(valid_intensity(data), axis=1)
    if not np.any(valid_rows):
        return 0, 0

    padded = np.concatenate(([False], valid_rows, [False])).astype(np.int8)
    transitions = np.diff(padded)
    starts = np.where(transitions == 1)[0]
    stops = np.where(transitions == -1)[0]
    lengths = stops - starts
    best = int(np.argmax(lengths))
    return int(starts[best]), int(stops[best])


