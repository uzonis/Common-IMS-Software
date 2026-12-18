from __future__ import annotations

"""Flattened Imaging-MS HDF5 with marker-selected format revisions.

New output uses schema 1.3.2, hdf5_layout_tables.LAYOUT_ID, per-layer TIC
spectra and numeric peak tables. The writer supports uint32, uint64 and
float64 intensity and TIC storage. Frozen validators still accept unmarked
historical files. Pixel indices are row-major, y*xpixels+x. See HDF5_SCHEMA.md.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import json
import os
import uuid

import h5py
import numpy as np

from . import filters
from .count_storage import UINT64_MAX, storage_counts, sum_storage_counts
from .settings import HDF5_SCHEMA_VERSION as SCHEMA_VERSION

SCHEMA_NAME = "Common_IMS_HDF5"
SCHEMA_NAME_ATTRIBUTE = "HDF5_name"
SCHEMA_VERSION_ATTRIBUTE = "Common_HDF5_version"





def _safe_json(value: Any) -> str:
    def default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            number = float(obj)
            return number if np.isfinite(number) else None
        if isinstance(obj, np.bool_):
            return bool(obj)
        return str(obj)

    return json.dumps(value, sort_keys=True, default=default)



def _write_root_attribute(h5: h5py.File, name: str, value: Any) -> None:
    """Write portable metadata as a root HDF5 attribute.

    Scalar acquisition values remain native HDF5 scalars. Nested structures are
    encoded as UTF-8 JSON so MATLAB/Python readers can recover them without a
    proliferation of metadata datasets.
    """
    if value is None:
        return
    name = str(name).replace("/", "_")
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind in "iufb":
        h5.attrs[name] = value
    elif isinstance(value, (list, tuple)) and all(isinstance(v, (int, np.integer)) for v in value):
        h5.attrs[name] = np.asarray(value, dtype=np.int32)
    elif isinstance(value, (dict, list, tuple, np.ndarray)):
        h5.attrs[name] = _safe_json(value)
    elif isinstance(value, str):
        h5.attrs[name] = value
    elif isinstance(value, (bool, np.bool_)):
        h5.attrs[name] = np.uint8(bool(value))
    elif isinstance(value, (int, np.integer)):
        h5.attrs[name] = np.int64(value)
    elif isinstance(value, (float, np.floating)):
        h5.attrs[name] = np.float32(value)
    else:
        h5.attrs[name] = str(value)


def _read_metadata_value(h5: h5py.File, name: str, default: Any = None) -> Any:
    """Read v1.1 root metadata, with v1.0 /attributes fallback."""
    if name in h5.attrs:
        return h5.attrs[name]
    legacy = h5.get("attributes")
    if legacy is not None and name in legacy:
        return legacy[name][()]
    return default


def schema_identity(h5):
    """Report the Common IMS metadata names for current and legacy files."""
    return {
        SCHEMA_NAME_ATTRIBUTE: str(h5.attrs.get(SCHEMA_NAME_ATTRIBUTE, h5.attrs.get("schema_name", ""))),
        SCHEMA_VERSION_ATTRIBUTE: str(h5.attrs.get(SCHEMA_VERSION_ATTRIBUTE, h5.attrs.get("schema_version", ""))),
    }


def peak_table_dtype() -> np.dtype:
    """Internal record dtype: public peak columns plus range bookkeeping.

    ``range`` groups records for the per-range tables and for splitting
    individual-range centroid storage; it is deliberately absent from the
    public per-range tables because the range is implied by the HDF5 path.
    """
    return np.dtype([
        ("range", "<i4"),
        ("mz", "<f4"),
        ("peakwidth", "<i4"),
        ("mz_start", "<f4"),
        ("mz_end", "<f4"),
        ("region_support", "<i4"),
        ("image_support", "<i4"),
        ("candidate_count", "<i4"),
        ("snr", "<f4"),
        ("intensity", "<f4"),
    ])


def peak_record_table_dtype() -> np.dtype:
    """Public compound dtype of ``/centroid/peakpicking/range/<n>/peaks``."""
    internal = peak_table_dtype()
    return np.dtype([
        (name, internal.fields[name][0])
        for name in internal.names
        if name != "range"
    ])


def _finite_or(value: Any, fallback: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return out if np.isfinite(out) else float(fallback)


def _assign_range_number(mz: float, ranges: Sequence[Dict[str, Any]]) -> int:
    for index, cfg in enumerate(ranges, start=1):
        lo = _finite_or(cfg.get("mass_min", cfg.get("start_mz")), -np.inf)
        hi = _finite_or(cfg.get("mass_max", cfg.get("end_mz")), np.inf)
        if index == len(ranges):
            match = lo <= mz <= hi
        else:
            match = lo <= mz < hi
        if match:
            return index
    return 1


def build_peak_records(
    peaktable: np.ndarray,
    mzs: np.ndarray,
    mass_axis: np.ndarray,
    peak_stats: Optional[Sequence[Dict[str, Any]]] = None,
    peak_ranges: Optional[Sequence[Dict[str, Any]]] = None,
) -> np.ndarray:
    """Convert the internal six-column peak table to the canonical compound table."""
    table = np.asarray(peaktable, dtype=np.float64)
    mzs = np.asarray(mzs, dtype=np.float64)
    axis = np.asarray(mass_axis, dtype=np.float64)
    if table.ndim != 2 or (table.size and table.shape[1] < 6):
        raise ValueError("Peak table must have shape (n, 6) or wider.")
    if table.shape[0] != mzs.size:
        raise ValueError("Peak table and m/z array have different lengths.")
    stats = list(peak_stats or [])
    ranges = list(peak_ranges or [])
    records = np.zeros(mzs.size, dtype=peak_table_dtype())
    for index, mz in enumerate(mzs):
        row = table[index]
        begin = max(0, min(int(round(row[0])), max(0, axis.size - 1)))
        end = max(0, min(int(round(row[1])), max(0, axis.size - 1)))
        if end < begin:
            begin, end = end, begin
        stat = stats[index] if index < len(stats) else {}
        raw_range = stat.get("range_number")
        if raw_range is None:
            if "range_index" in stat:
                raw_range = int(stat.get("range_index", 0)) + 1
            else:
                raw_range = _assign_range_number(float(mz), ranges)
        range_number = max(1, int(raw_range))
        if ranges and range_number > len(ranges):
            range_number = _assign_range_number(float(mz), ranges)
        default_start = float(axis[begin]) if axis.size else float(mz)
        default_end = float(axis[end]) if axis.size else float(mz)
        mz_start = _finite_or(stat.get("mz_start"), default_start)
        mz_end = _finite_or(stat.get("mz_end"), default_end)
        if mz_end < mz_start:
            mz_start, mz_end = mz_end, mz_start
        snr = stat.get("median_snr", stat.get("snr", np.nan))
        area = stat.get("median_area", stat.get("area", row[4]))
        records[index] = (
            range_number,
            np.float32(mz),
            int(max(1, end - begin + 1)),
            np.float32(mz_start),
            np.float32(mz_end),
            int(stat.get("region_support", 0) or 0),
            int(stat.get("image_support", 0) or 0),
            int(stat.get("candidate_count", 0) or 0),
            np.float32(float(snr) if snr is not None else np.nan),
            np.float32(_finite_or(area, 0.0)),
        )
    return records




def _range_member(container, key: str, child: str):
    """Resolve one split-range member to its dataset.

    0.7.0 schema 1.3 nests each range: ``range<n>`` is a GROUP holding a
    dataset named after the non-split leaf (``mz`` under mass_range,
    ``intensity`` under a layer).  Files written before this layout change
    stored the values directly on the ``range<n>`` key, so those legacy
    datasets are still resolved here - readers and validators accept both.
    """
    member = container.get(key)
    if member is None:
        return None
    if isinstance(member, h5py.Dataset):
        return member
    return member.get(child)


def _check_precision_domain(array, dtype, path):
    """Reject non-finite values and overflow before a floating-point cast."""
    values = np.asarray(array)
    target = np.dtype(dtype)
    if target.kind != "f":
        raise ValueError(f"{path}: precision must be a floating-point dtype.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path} contains non-finite values.")
    if values.size and np.any(np.abs(values.astype(np.longdouble)) > np.finfo(target).max):
        value = values.flat[int(np.argmax(np.abs(values.astype(np.longdouble))))]
        raise ValueError(f"{path} value out of {target.name} range: {value}")


def validate_precision(array, dtype, path):
    """Return a safe cast; m/z paths additionally preserve strict ordering."""
    _check_precision_domain(array, dtype, path)
    converted = np.asarray(array, dtype=dtype)
    if str(path) == "m/z" or str(path).rstrip("/").endswith("/mz"):
        if converted.ndim != 1:
            raise ValueError(f"{path} must be one-dimensional.")
        if converted.size > 1 and not np.all(np.diff(converted.astype(np.float64)) > 0):
            raise ValueError(f"{path} must be strictly increasing after conversion to {np.dtype(dtype).name}.")
    return converted


def validate_precision_array(array, dtype, label):
    """Validate an in-memory array before writing; return the converted array."""
    return validate_precision(array, dtype, label)


def park_failure_diagnostic(partial_path):
    """Return (actual diagnostic path, moved); retain the original on failure."""
    source = Path(partial_path)
    if not source.exists():
        return None, False
    destination = source.parent / "_failed_exports" / source.name
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
        return str(destination), True
    except OSError:
        return str(source), False


def _require_float32(dataset: h5py.Dataset, path: str) -> None:
    if np.dtype(dataset.dtype) != np.dtype(np.float32):
        raise ValueError(f"/{path} must use float32, found {dataset.dtype}.")


def _precision_dtype_label(value: Any) -> str:
    """Resolve the exported precision label from a file's root attribute."""
    label = None
    if isinstance(value, bytes):
        label = value.decode("utf-8", errors="replace")
    elif value is not None:
        label = str(value)
    label = (label or "float32").strip().lower()
    if label in {"", "default"}:
        label = "float32"
    if label not in {"float64", "float32", "float16"}:
        raise ValueError(f"Root attribute 'numeric_precision' must be float64/float32/float16 (found: {label}).")
    return label


def _require_float_precision(dataset: h5py.Dataset, path: str, expected_label: str) -> None:
    if np.dtype(dataset.dtype) != np.dtype(expected_label):
        raise ValueError(f"/{path} must use {expected_label}, found {dataset.dtype}.")
    row_bytes = max(1, int(np.prod(dataset.shape[1:])) * dataset.dtype.itemsize)
    rows = max(1, (8 << 20) // row_bytes)
    for start in range(0, dataset.shape[0], rows):
        _check_precision_domain(dataset[start:start + rows], expected_label, path)


def _require_increasing_mz(dataset: h5py.Dataset, path: str) -> None:
    values = np.asarray(dataset, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"/{path} must be one-dimensional.")
    if values.size and not np.all(np.isfinite(values)):
        raise ValueError(f"/{path} contains non-finite m/z values.")
    if values.size > 1 and not np.all(np.diff(values) > 0):
        raise ValueError(f"/{path} must be strictly increasing.")


def _validate_open_canonical_hdf5_1_2(h5: h5py.File) -> Dict[str, Any]:
    """Validate the frozen 1.0-1.2 canonical layout (root peaktable/peakpicking)."""
    for path in ("sumspectra/intensity", "sumspectra/mz", "peakpicking/peakinfo"):
        if path not in h5:
            raise ValueError(f"Canonical HDF5 is missing /{path}.")
    sums_i = h5["sumspectra/intensity"]
    sums_mz = h5["sumspectra/mz"]
    _require_float32(sums_i, "sumspectra/intensity")
    _require_float32(sums_mz, "sumspectra/mz")
    _require_increasing_mz(sums_mz, "sumspectra/mz")
    if sums_i.ndim != 1 or sums_mz.ndim != 1 or sums_i.shape != sums_mz.shape:
        raise ValueError("/sumspectra/intensity and /sumspectra/mz must be equal-length 1-D arrays.")

    required_metadata = (
        "biasvoltage",
        "cropped_massrange_start",
        "cropped_massrange_end",
        "fov",
        "ionbeam",
        "polarity",
        "pulselength",
        "shotsperpixel",
        "ionoptikav3_version",
        "peak_pick_method",
        "layers",
        "xpixels",
        "ypixels",
    )
    for name in required_metadata:
        if _read_metadata_value(h5, name, None) is None:
            raise ValueError(f"HDF5 root metadata attribute '{name}' is required.")
    xpixels = int(_read_metadata_value(h5, "xpixels"))
    ypixels = int(_read_metadata_value(h5, "ypixels"))
    layers = int(_read_metadata_value(h5, "layers"))
    if xpixels <= 0 or ypixels <= 0 or layers <= 0:
        raise ValueError("Canonical image dimensions and layer count must be positive.")
    n_pixels = xpixels * ypixels

    if "coords" in h5:
        raise ValueError("The canonical flattened schema must not contain /coords.")

    if "continuous" in h5:
        continuous = h5["continuous"]
        if "mz" not in continuous:
            raise ValueError("/continuous/mz is required when /continuous exists.")
        _require_float32(continuous["mz"], "continuous/mz")
        _require_increasing_mz(continuous["mz"], "continuous/mz")
        n_bins = int(continuous["mz"].shape[0])
        for layer in range(1, layers + 1):
            intensity_path = f"continuous/layer/{layer}/intensity"
            tic_path = f"continuous/tic_image/layer/{layer}"
            if intensity_path not in h5 or tic_path not in h5:
                raise ValueError(f"Continuous layer {layer} is incomplete.")
            dataset = h5[intensity_path]
            tic = h5[tic_path]
            _require_float32(dataset, intensity_path)
            _require_float32(tic, tic_path)
            if dataset.shape != (n_pixels, n_bins):
                raise ValueError(f"/{intensity_path} has shape {dataset.shape}; expected {(n_pixels, n_bins)}.")
            if tic.shape != (n_pixels,):
                raise ValueError(f"/{tic_path} has shape {tic.shape}; expected {(n_pixels,)}.")

    if "centroid" in h5:
        centroid = h5["centroid"]
        storage = str(centroid.attrs.get("storage", "combined"))
        if storage == "combined":
            if "mz" not in centroid:
                raise ValueError("Combined centroid storage requires /centroid/mz.")
            _require_float32(centroid["mz"], "centroid/mz")
            _require_increasing_mz(centroid["mz"], "centroid/mz")
            n_features = int(centroid["mz"].shape[0])
            for layer in range(1, layers + 1):
                path = f"centroid/layer/{layer}/intensity"
                if path not in h5:
                    raise ValueError(f"Missing /{path}.")
                dataset = h5[path]
                _require_float32(dataset, path)
                if dataset.shape != (n_pixels, n_features):
                    raise ValueError(f"/{path} has shape {dataset.shape}; expected {(n_pixels, n_features)}.")
        elif storage == "individual_ranges":
            if "mass_range" not in centroid:
                raise ValueError("Individual-range centroid storage requires /centroid/mass_range.")
            range_keys = sorted((str(k) for k in centroid["mass_range"].keys() if str(k).isdigit()), key=int)
            for range_key in range_keys:
                mz_path = f"centroid/mass_range/{range_key}/mz"
                _require_float32(h5[mz_path], mz_path)
                _require_increasing_mz(h5[mz_path], mz_path)
                n_features = int(h5[mz_path].shape[0])
                for layer in range(1, layers + 1):
                    path = f"centroid/layer/{layer}/mass_range/{range_key}/intensity"
                    if path not in h5:
                        raise ValueError(f"Missing /{path}.")
                    dataset = h5[path]
                    _require_float32(dataset, path)
                    if dataset.shape != (n_pixels, n_features):
                        raise ValueError(f"/{path} has shape {dataset.shape}; expected {(n_pixels, n_features)}.")
        else:
            raise ValueError(f"Unsupported centroid storage mode: {storage}.")
        for layer in range(1, layers + 1):
            tic_path = f"centroid/tic_image/layer/{layer}"
            if tic_path not in h5:
                raise ValueError(f"Missing /{tic_path}.")
            _require_float32(h5[tic_path], tic_path)
            if h5[tic_path].shape != (n_pixels,):
                raise ValueError(f"/{tic_path} must have shape {(n_pixels,)}.")
        if "peaktable" not in h5:
            raise ValueError("Centroid output is missing the public /peaktable branch.")
        public = h5["peaktable"]
        public_storage = str(public.attrs.get("storage", storage))
        if public_storage != storage:
            raise ValueError("/peaktable and /centroid storage modes differ.")
        if storage == "combined":
            if "mz" not in public:
                raise ValueError("Combined peak-picked output requires /peaktable/mz.")
            for layer in range(1, layers + 1):
                if f"peaktable/layer/{layer}/intensity" not in h5:
                    raise ValueError(f"Missing /peaktable/layer/{layer}/intensity.")
        else:
            if "mass_range" not in public:
                raise ValueError("Range-separated peak-picked output requires /peaktable/mass_range.")

    range_root = h5.get("peakpicking/range")
    if range_root is None:
        raise ValueError("Canonical HDF5 is missing /peakpicking/range.")
    range_keys = sorted((str(k) for k in range_root.keys() if str(k).isdigit()), key=int)
    if range_keys and range_keys != [str(i) for i in range(1, len(range_keys) + 1)]:
        raise ValueError("Peak-picking range groups must be numbered consecutively from 1.")
    expected_fields = peak_table_dtype().names
    if h5["peakpicking/peakinfo"].dtype.names != expected_fields:
        raise ValueError("/peakpicking/peakinfo has an incompatible compound dtype.")
    for range_key in range_keys:
        peaks = h5.get(f"peakpicking/range/{range_key}/peaks")
        if peaks is None:
            raise ValueError(f"Missing /peakpicking/range/{range_key}/peaks.")
        for field in expected_fields:
            if field == "range":
                continue
            if field not in peaks:
                raise ValueError(f"Missing /peakpicking/range/{range_key}/peaks/{field}.")

    return {
        **schema_identity(h5),
        "xpixels": xpixels,
        "ypixels": ypixels,
        "layers": layers,
        "has_continuous": "continuous" in h5,
        "has_centroid": "centroid" in h5,
        "peak_range_count": len(range_keys),
    }


def _dtype_matches(dtype: np.dtype, expected: np.dtype) -> bool:
    """Compare compound dtypes ignoring byte-order markers h5py normalizes."""
    if dtype.names != expected.names:
        return False
    return all(
        np.dtype(dtype.fields[name][0]).str == np.dtype(expected.fields[name][0]).str
        for name in expected.names
    )


def _validate_open_canonical_hdf5_1_3(h5: h5py.File) -> Dict[str, Any]:
    """Validate the 1.3 canonical layout.

    Peak-picked data lives only below ``/centroid``; the descriptive branch
    ``/centroid/peakpicking`` carries the master peak table and one compound
    record table per detection range and must not duplicate any intensity or
    TIC matrix.
    """
    for path in ("sumspectra/intensity", "sumspectra/mz"):
        if path not in h5:
            raise ValueError(f"Canonical HDF5 is missing /{path}.")
    sums_i = h5["sumspectra/intensity"]
    sums_mz = h5["sumspectra/mz"]
    # Schema 1.3 exports m/z and intensity at the user-chosen precision
    # (float64/float32/float16); TIC folds stay float32.
    numeric_label = _precision_dtype_label(h5.attrs.get("numeric_precision", "float32"))
    _require_float_precision(sums_i, "sumspectra/intensity", numeric_label)
    _require_float_precision(sums_mz, "sumspectra/mz", numeric_label)
    _require_increasing_mz(sums_mz, "sumspectra/mz")
    if sums_i.ndim != 1 or sums_mz.ndim != 1 or sums_i.shape != sums_mz.shape:
        raise ValueError("/sumspectra/intensity and /sumspectra/mz must be equal-length 1-D arrays.")

    required_metadata = (
        "biasvoltage",
        "cropped_massrange_start",
        "cropped_massrange_end",
        "fov",
        "ionbeam",
        "polarity",
        "pulselength",
        "shotsperpixel",
        "ionoptikav3_version",
        "peak_pick_method",
        "layers",
        "xpixels",
        "ypixels",
    )
    for name in required_metadata:
        if _read_metadata_value(h5, name, None) is None:
            raise ValueError(f"HDF5 root metadata attribute '{name}' is required.")
    xpixels = int(_read_metadata_value(h5, "xpixels"))
    ypixels = int(_read_metadata_value(h5, "ypixels"))
    layers = int(_read_metadata_value(h5, "layers"))
    if xpixels <= 0 or ypixels <= 0 or layers <= 0:
        raise ValueError("Canonical image dimensions and layer count must be positive.")
    n_pixels = xpixels * ypixels

    if "coords" in h5:
        raise ValueError("The canonical flattened schema must not contain /coords.")

    if "continuous" in h5:
        continuous = h5["continuous"]
        cont_storage = str(continuous.attrs.get("storage", "combined"))
        if cont_storage not in {"combined", "individual_ranges"}:
            raise ValueError(f"Unsupported continuous storage mode: {cont_storage}.")
        if "mass_range" not in continuous:
            raise ValueError("Continuous output requires /continuous/mass_range.")
        mass_range = continuous["mass_range"]
        if cont_storage == "combined":
            if "mz" not in mass_range:
                raise ValueError("Combined continuous storage requires /continuous/mass_range/mz.")
            _require_float_precision(mass_range["mz"], "continuous/mass_range/mz", numeric_label)
            _require_increasing_mz(mass_range["mz"], "continuous/mass_range/mz")
            n_bins = int(mass_range["mz"].shape[0])
            for layer in range(1, layers + 1):
                intensity_path = f"continuous/layer/{layer}/intensity"
                if intensity_path not in h5:
                    raise ValueError(f"Continuous layer {layer} is incomplete.")
                dataset = h5[intensity_path]
                _require_float_precision(dataset, intensity_path, numeric_label)
                if dataset.shape != (n_pixels, n_bins):
                    raise ValueError(f"/{intensity_path} has shape {dataset.shape}; expected {(n_pixels, n_bins)}.")
        else:
            range_keys = sorted((str(k) for k in mass_range.keys()
                                 if str(k).startswith("range") and str(k)[5:].isdigit()),
                                key=lambda key: int(key[5:]))
            if not range_keys:
                raise ValueError("Split continuous storage requires /continuous/mass_range/range<n>/mz datasets.")
            for range_key in range_keys:
                mz_path = f"continuous/mass_range/{range_key}/mz"
                axis_dataset = _range_member(mass_range, range_key, "mz")
                if axis_dataset is None:
                    raise ValueError(f"Split continuous range {range_key} is missing /{mz_path}.")
                _require_float_precision(axis_dataset, mz_path, numeric_label)
                _require_increasing_mz(axis_dataset, mz_path)
                n_features = int(axis_dataset.shape[0])
                for layer in range(1, layers + 1):
                    path = f"continuous/layer/{layer}/{range_key}/intensity"
                    layer_group = h5.get(f"continuous/layer/{layer}")
                    dataset = _range_member(layer_group, range_key, "intensity") if layer_group is not None else None
                    if dataset is None:
                        raise ValueError(f"Continuous layer {layer} is missing /{path}.")
                    _require_float_precision(dataset, path, numeric_label)
                    if dataset.shape != (n_pixels, n_features):
                        raise ValueError(f"/{path} has shape {dataset.shape}; expected {(n_pixels, n_features)}.")
        for layer in range(1, layers + 1):
            tic_path = f"continuous/layer/{layer}/tic_image"
            if tic_path not in h5:
                raise ValueError(f"Continuous layer {layer} is missing its TIC at /{tic_path}.")
            _require_float32(h5[tic_path], tic_path)
            if h5[tic_path].shape != (n_pixels,):
                raise ValueError(f"/{tic_path} has shape {h5[tic_path].shape}; expected {(n_pixels,)}.")

    peak_range_count = 0
    if "centroid" in h5:
        centroid = h5["centroid"]
        storage = str(centroid.attrs.get("storage", "combined"))
        n_features_total = 0
        if storage == "combined":
            if "mass_range" not in centroid or "mz" not in centroid["mass_range"]:
                raise ValueError("Combined centroid storage requires /centroid/mass_range/mz.")
            _require_float_precision(centroid["mass_range"]["mz"], "centroid/mass_range/mz", numeric_label)
            _require_increasing_mz(centroid["mass_range"]["mz"], "centroid/mass_range/mz")
            n_features_total = int(centroid["mass_range"]["mz"].shape[0])
            for layer in range(1, layers + 1):
                path = f"centroid/layer/{layer}/intensity"
                if path not in h5:
                    raise ValueError(f"Missing /{path}.")
                dataset = h5[path]
                _require_float_precision(dataset, path, numeric_label)
                if dataset.shape != (n_pixels, n_features_total):
                    raise ValueError(f"/{path} has shape {dataset.shape}; expected {(n_pixels, n_features_total)}.")
        elif storage == "individual_ranges":
            if "mass_range" not in centroid:
                raise ValueError("Individual-range centroid storage requires /centroid/mass_range.")
            range_keys = sorted((str(k) for k in centroid["mass_range"].keys()
                                 if str(k).startswith("range") and str(k)[5:].isdigit()),
                                key=lambda key: int(key[5:]))
            if not range_keys:
                raise ValueError("Split centroid storage requires /centroid/mass_range/range<n>/mz datasets.")
            for range_key in range_keys:
                mz_path = f"centroid/mass_range/{range_key}/mz"
                axis_dataset = _range_member(centroid["mass_range"], range_key, "mz")
                if axis_dataset is None:
                    raise ValueError(f"Split centroid range {range_key} is missing /{mz_path}.")
                _require_float_precision(axis_dataset, mz_path, numeric_label)
                _require_increasing_mz(axis_dataset, mz_path)
                n_features = int(axis_dataset.shape[0])
                n_features_total += n_features
                for layer in range(1, layers + 1):
                    path = f"centroid/layer/{layer}/{range_key}/intensity"
                    layer_group = h5.get(f"centroid/layer/{layer}")
                    dataset = _range_member(layer_group, range_key, "intensity") if layer_group is not None else None
                    if dataset is None:
                        raise ValueError(f"Missing /{path}.")
                    _require_float_precision(dataset, path, numeric_label)
                    if dataset.shape != (n_pixels, n_features):
                        raise ValueError(f"/{path} has shape {dataset.shape}; expected {(n_pixels, n_features)}.")
        else:
            raise ValueError(f"Unsupported centroid storage mode: {storage}.")
        for layer in range(1, layers + 1):
            tic_path = f"centroid/layer/{layer}/tic_image"
            if tic_path not in h5:
                raise ValueError(f"Centroid layer {layer} is missing its TIC at /{tic_path}.")
            _require_float32(h5[tic_path], tic_path)
            if h5[tic_path].shape != (n_pixels,):
                raise ValueError(f"/{tic_path} has shape {h5[tic_path].shape}; expected {(n_pixels,)}.")

        picking = centroid.get("peakpicking")
        if picking is None:
            raise ValueError("Centroid output is missing /centroid/peakpicking.")
        if "peaktable" not in picking:
            raise ValueError("Centroid output is missing /centroid/peakpicking/peaktable.")
        master = picking["peaktable"]
        if master.ndim != 2 or master.shape[1] != 6:
            raise ValueError("/centroid/peakpicking/peaktable must have shape (n_peaks, 6).")
        if master.shape[0] != n_features_total:
            raise ValueError(
                f"/centroid/peakpicking/peaktable has {master.shape[0]} rows but the "
                f"centroid branch stores {n_features_total} features."
            )
        range_root = picking.get("range")
        if range_root is None:
            raise ValueError("Centroid output is missing /centroid/peakpicking/range.")
        range_keys = sorted((str(k) for k in range_root.keys() if str(k).isdigit()), key=int)
        if range_keys and range_keys != [str(i) for i in range(1, len(range_keys) + 1)]:
            raise ValueError("Peak-picking range groups must be numbered consecutively from 1.")
        peak_range_count = len(range_keys)
        expected_fields = peak_record_table_dtype()
        covered_rows = 0
        for range_key in range_keys:
            peaks = range_root.get(range_key + "/peaks")
            if peaks is None or not isinstance(peaks, h5py.Dataset):
                raise ValueError(f"Missing table /centroid/peakpicking/range/{range_key}/peaks.")
            if peaks.dtype != expected_fields and not _dtype_matches(peaks.dtype, expected_fields):
                raise ValueError(
                    f"/centroid/peakpicking/range/{range_key}/peaks has an incompatible compound dtype."
                )
            covered_rows += int(peaks.shape[0])
        if master.shape[0] and not range_keys:
            raise ValueError(
                "The master peak table contains peaks but /centroid/peakpicking/range has no range groups."
            )
        if covered_rows != master.shape[0]:
            raise ValueError(
                f"Per-range peak tables cover {covered_rows} rows but the master peak table has {master.shape[0]}."
            )
        source_images = picking.get("source_images")
        if source_images is not None and source_images.shape[0] != n_features_total:
            raise ValueError("/centroid/peakpicking/source_images row count does not match the centroid features.")

    return {
        **schema_identity(h5),
        "xpixels": xpixels,
        "ypixels": ypixels,
        "layers": layers,
        "has_continuous": "continuous" in h5,
        "has_centroid": "centroid" in h5,
        "peak_range_count": peak_range_count,
    }


def _schema_version_tuple(version: str):
    parts = []
    for chunk in str(version).split(".")[:3]:
        digits = ""
        for char in str(chunk):
            if not char.isdigit():
                break
            digits += char
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _validate_open_canonical_hdf5(h5: h5py.File) -> Dict[str, Any]:
    """Validate an already-open canonical HDF5 file against its schema version.

    The layout marker selects the current layout. Unmarked files use the
    historical schema 1.3 or 1.2 validators.
    """
    from .hdf5_layout_tables import LAYOUT_ID, validate_layout
    marker = h5.attrs.get("layout_id")
    if marker == LAYOUT_ID:
        return validate_layout(h5)
    if marker is not None:
        raise ValueError(f"Unsupported HDF5 layout_id: {marker}")
    version = _schema_version_tuple(schema_identity(h5)[SCHEMA_VERSION_ATTRIBUTE])
    if version >= (1, 3):
        return _validate_open_canonical_hdf5_1_3(h5)
    return _validate_open_canonical_hdf5_1_2(h5)


def validate_canonical_hdf5(path: str) -> Dict[str, Any]:
    """Validate a completed or partial canonical HDF5 file and return a summary."""
    with h5py.File(path, "r") as h5:
        return _validate_open_canonical_hdf5(h5)


@dataclass(frozen=True)
class CanonicalHDF5Layout:
    continuous: bool
    centroid: bool
    centroid_storage: str = "combined"  # Legacy split requests are normalized to combined.
    continuous_storage: str = "combined"  # combined | individual_ranges


ENGINE_GROUP = "_engine"
"""Private bookkeeping group used inside V3 extraction staging files.

Staging files carry the canonical payload paths below for pixel data plus
engine-internal artifacts (master peak table, peak metadata, vendor TIC,
quality masks, watchdog counters) under this group.  They are temporary,
never validated, and deleted once streamed into the final canonical file.
"""


def continuous_intensity_path(layer: int, range_number: Optional[int] = None, *, legacy: bool = False) -> str:
    """Public profile matrix path. legacy=True is for private pre-finalization streaming."""
    if range_number is None:
        return f"continuous/layer/{int(layer)}/intensity"
    if legacy:
        return f"continuous/layer/{int(layer)}/range{int(range_number)}/intensity"
    from .hdf5_layout_tables import intensity_path
    return intensity_path("continuous",layer,range_number)


def continuous_tic_path(layer: int) -> str:
    """Canonical path of one layer's profile TIC (schema 1.3: under the layer)."""
    return f"continuous/layer/{int(layer)}/tic_image"


def centroid_intensity_path(layer: int, range_number: Optional[int] = None, *, legacy: bool = False) -> str:
    """Public centroid matrix path. legacy=True is for private pre-finalization streaming."""
    if range_number is None:
        return f"centroid/layer/{int(layer)}/intensity"
    if legacy:
        return f"centroid/layer/{int(layer)}/range{int(range_number)}/intensity"
    from .hdf5_layout_tables import intensity_path
    return intensity_path("centroid",layer,range_number)


def centroid_tic_path(layer: int) -> str:
    """Canonical path of one layer's centroid TIC (schema 1.3: under the layer)."""
    return f"centroid/layer/{int(layer)}/tic_image"


def centroid_axis_path(range_number: Optional[int] = None) -> str:
    """Public centroid axis: mass_range/mz or mass_range/range<n> dataset."""
    if range_number is None:
        return "centroid/mass_range/mz"
    from .hdf5_layout_tables import axis_path
    return axis_path("centroid",range_number)


def continuous_axis_path(range_number: Optional[int] = None) -> str:
    """Public profile axis: mass_range/mz or mass_range/range/<n> dataset."""
    if range_number is None:
        return "continuous/mass_range/mz"
    from .hdf5_layout_tables import axis_path
    return axis_path("continuous",range_number)


class CanonicalHDF5Writer:
    """Incremental, atomic writer for the canonical layout."""

    def __init__(
        self,
        output_path: str,
        *,
        xpixels: int,
        ypixels: int,
        layers: int,
        sumspectrum_mz: np.ndarray,
        sumspectrum_intensity: np.ndarray,
        continuous_mz: Optional[np.ndarray],
        centroid_mz: Optional[np.ndarray],
        peak_records: Optional[np.ndarray],
        peak_ranges: Optional[List[Dict[str, Any]]],
        layout: CanonicalHDF5Layout,
        master_peaktable: Optional[np.ndarray] = None,
        peak_source_details: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
        deleted_peaks: Optional[Sequence[Dict[str, Any]]] = None,
        source_image_index: Optional[Sequence[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        compression: Optional[str] = "gzip",
        compression_level: Optional[int] = 4,
        precision: Optional[str] = None,  # float64|float32|float16 for m/z only
        row_chunk: int = 64,
        source_layer_numbers: Optional[Sequence[int]] = None,
        intensity_dtype: str = "uint32",
        log_callback=None,
    ):
        self.output_path = str(Path(output_path).resolve())
        self.partial_path = f"{self.output_path}.{uuid.uuid4().hex[:8]}.partial.h5"
        self.xpixels = int(xpixels)
        self.ypixels = int(ypixels)
        self.layers = int(layers)
        if self.xpixels <= 0 or self.ypixels <= 0 or self.layers <= 0:
            raise ValueError("Image dimensions and layer count must be positive.")
        self.n_pixels = self.xpixels * self.ypixels
        self.sumspectrum_mz = np.asarray(sumspectrum_mz, dtype=np.float64)
        self.sumspectrum_intensity = np.asarray(sumspectrum_intensity)
        if self.sumspectrum_mz.ndim != 1 or self.sumspectrum_intensity.ndim != 1:
            raise ValueError("SUMSPECTRA arrays must be one-dimensional.")
        if self.sumspectrum_mz.size != self.sumspectrum_intensity.size:
            raise ValueError("SUMSPECTRA m/z and intensity lengths differ.")
        self.continuous_mz = None if continuous_mz is None else np.asarray(continuous_mz, dtype=np.float64)
        self.centroid_mz = None if centroid_mz is None else np.asarray(centroid_mz, dtype=np.float64)
        self.peak_records = None if peak_records is None else np.asarray(peak_records, dtype=peak_table_dtype())
        self.master_peaktable = None if master_peaktable is None else np.asarray(master_peaktable, dtype=np.float64)
        self.peak_ranges = [dict(item) for item in (peak_ranges or [])]
        self.peak_source_details = peak_source_details
        self.deleted_peaks = list(deleted_peaks or [])
        self.source_image_index = list(source_image_index or [])
        self.layout = replace(layout, centroid_storage="combined")
        if self.layout.continuous_storage not in {"combined", "individual_ranges"}:
            raise ValueError("continuous_storage must be 'combined' or 'individual_ranges'.")
        self.metadata = dict(metadata or {})
        # Built-in (gzip/lzf) and plugin (zstd/bitshuffle_zstd/blosc2_zstd)
        # algorithms resolve through converter.filters; plugin filters
        # carry their own level, gzip passes it as compression_opts.
        self.comp, self.comp_opts = filters.resolve(compression, compression_level)
        # Mass-axis precision is independent of intensity and TIC storage.
        label = None if precision is None else str(precision).strip().lower()
        if label in {None, "", "default", "float32"}:
            label = "float32"
        if label not in {"float64", "float32", "float16"}:
            raise ValueError("precision must be 'float64', 'float32' or 'float16'.")
        self.precision_label = label
        self.numeric_dtype = np.dtype(label).type
        self.intensity_dtype = np.dtype(intensity_dtype)
        if self.intensity_dtype.name not in {"uint32", "uint64", "float64"}:
            raise ValueError(f"Unsupported intensity storage: {self.intensity_dtype}")
        self.schema_version = SCHEMA_VERSION
        self._fold_dtype = np.float64 if self.intensity_dtype.kind == "f" else np.uint64
        self.log_callback = log_callback
        self.failure_diagnostic_path = None
        for name, path in (("sumspectrum_mz", "sumspectra/mz"), ("sumspectrum_intensity", "sumspectra/intensity"),
                           ("continuous_mz", "continuous/mz"), ("centroid_mz", "centroid/mz")):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, self._storage_counts(value, path) if name == 'sumspectrum_intensity' else validate_precision_array(value, self.numeric_dtype, path))
        for cfg in self.peak_ranges:
            for key in ("mass_min", "mass_max", "start_mz", "end_mz"):
                if cfg.get(key) is not None:
                    validate_precision_array([cfg[key]], np.float32, key)
            lo, hi = cfg.get("mass_min", cfg.get("start_mz")), cfg.get("mass_max", cfg.get("end_mz"))
            if lo is not None and hi is not None and float(hi) < float(lo):
                raise ValueError("mass_max must be greater than or equal to mass_min.")
        # Shuffle byte-reordering only helps (and is only well defined for)
        # elements >= 4 bytes; float16 datasets keep compression alone.
        self.shuffle_numeric = np.dtype(label).itemsize >= 4
        self.row_chunk = max(1, min(int(row_chunk), self.n_pixels))
        self.source_layer_numbers = list(source_layer_numbers or range(1, self.layers + 1))
        if len(self.source_layer_numbers) != self.layers:
            raise ValueError("source_layer_numbers length must equal output layer count.")
        self._h5: Optional[h5py.File] = None
        self._continuous_range_indices: Dict[int, np.ndarray] = {}
        self._layer_spectra = {}
        self._written_rows = {}

    def _continuous_range_bounds(self, cfg: Dict[str, Any]) -> Tuple[float, float]:
        """Inclusive (mass_min, mass_max) bounds for one configured range."""
        lo = _finite_or(cfg.get("mass_min", cfg.get("start_mz", cfg.get("cropped_massrange_start"))), -np.inf)
        hi = _finite_or(cfg.get("mass_max", cfg.get("end_mz", cfg.get("cropped_massrange_end"))), np.inf)
        if hi < lo:
            lo, hi = hi, lo
        return lo, hi

    def __enter__(self) -> "CanonicalHDF5Writer":
        os.makedirs(str(Path(self.output_path).parent), exist_ok=True)
        self._h5 = h5py.File(self.partial_path, "w", libver="earliest")
        try:
            self._initialize()
        except Exception:
            # ``__exit__`` is not called when ``__enter__`` fails.  Close and
            # remove the incomplete file here so a schema-validation error does
            # not leave an apparently usable partial HDF5 file behind.
            try:
                self._h5.close()
            finally:
                self._h5 = None
                try:
                    os.remove(self.partial_path)
                except FileNotFoundError:
                    pass
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        failure = exc
        try:
            if self._h5 is not None and failure is None:
                from .hdf5_layout_tables import finalize_layout
                for branch,enabled in (("continuous",self.layout.continuous),("centroid",self.layout.centroid)):
                    if enabled:
                        for layer in range(1,self.layers+1):self._fold_state(branch,layer)
                finalize_layout(self)
                _validate_open_canonical_hdf5(self._h5)
                _write_root_attribute(self._h5, "export_complete", np.uint8(1))
                _write_root_attribute(self._h5, "completed_utc", datetime.now(timezone.utc).isoformat())
            if self._h5 is not None:
                self._h5.flush()
        except Exception as error:
            if failure is None:
                failure = error
        finally:
            if self._h5 is not None:
                try:
                    if failure is not None:
                        for key in ("export_complete", "completed_utc"):
                            if key in self._h5.attrs:
                                del self._h5.attrs[key]
                        _write_root_attribute(self._h5, "failure_message", str(failure)[:4096])
                    self._h5.flush()
                except Exception as error:
                    if failure is None:
                        failure = error
                finally:
                    try:
                        self._h5.close()
                    except Exception as error:
                        if failure is None:
                            failure = error
                    self._h5 = None
        if failure is None:
            try:
                os.replace(self.partial_path, self.output_path)
            except OSError as error:
                failure = error
        if failure is not None:
            # Reopen after close/rename failures to clear any success marker.
            try:
                with h5py.File(self.partial_path, "r+") as diagnostic:
                    for key in ("export_complete", "completed_utc"):
                        if key in diagnostic.attrs:
                            del diagnostic.attrs[key]
                    _write_root_attribute(diagnostic, "failure_message", str(failure)[:4096])
            except Exception:
                pass
            self._park_failure_diagnostic()
            if failure is not exc:
                raise failure

    def _park_failure_diagnostic(self) -> None:
        path, moved = park_failure_diagnostic(self.partial_path)
        self.failure_diagnostic_path = path
        if path and self.log_callback:
            try:
                self.log_callback(f"Export failed; diagnostic {'parked at' if moved else 'retained at'}: {path}")
            except Exception:
                pass

    @property
    def h5(self) -> h5py.File:
        if self._h5 is None:
            raise RuntimeError("CanonicalHDF5Writer is not open.")
        return self._h5

    def _initialize(self) -> None:
        h5 = self.h5
        h5.attrs[SCHEMA_NAME_ATTRIBUTE] = SCHEMA_NAME
        h5.attrs[SCHEMA_VERSION_ATTRIBUTE] = self.schema_version
        h5.attrs["numeric_precision"] = self.precision_label

        sums = h5.require_group("sumspectra")
        sums.create_dataset("intensity", data=self.sumspectrum_intensity, dtype=self.intensity_dtype, compression=self.comp, compression_opts=self.comp_opts, shuffle=self.shuffle_numeric)
        sums.create_dataset("mz", data=self.sumspectrum_mz, dtype=self.numeric_dtype, compression=self.comp, compression_opts=self.comp_opts, shuffle=self.shuffle_numeric)
        sums.attrs["meaning"] = "Total signal from all source layers and pixels"

        if self.layout.continuous:
            if self.continuous_mz is None or self.continuous_mz.ndim != 1:
                raise ValueError("Continuous output requires a one-dimensional m/z axis.")
            continuous = h5.require_group("continuous")
            continuous.attrs["storage"] = self.layout.continuous_storage
            split_axis = self.layout.continuous_storage == "individual_ranges"
            axis_root = continuous.require_group("mass_range")
            if not split_axis:
                axis_root.create_dataset(
                    "mz", data=self.continuous_mz, dtype=self.numeric_dtype,
                    compression=self.comp, compression_opts=self.comp_opts, shuffle=self.shuffle_numeric,
                )
            data_layers = continuous.require_group("layer")
            mz_chunk = max(1, min(self.continuous_mz.size, 4096))
            for layer in range(1, self.layers + 1):
                layer_group = data_layers.require_group(str(layer))
                layer_group.attrs["source_layer"] = int(self.source_layer_numbers[layer - 1])
                # Schema 1.3: the layer TIC lives beside the layer intensity,
                # not in its own branch.
                layer_group.create_dataset(
                    "tic_image", shape=(self.n_pixels,), dtype=self.intensity_dtype,
                    chunks=(max(1, min(self.n_pixels, 4096)),), compression=self.comp,
                    compression_opts=self.comp_opts, shuffle=True,
                )
                if not split_axis:
                    layer_group.create_dataset(
                        "intensity", shape=(self.n_pixels, self.continuous_mz.size), dtype=self.intensity_dtype,
                        chunks=(self.row_chunk, mz_chunk), compression=self.comp,
                        compression_opts=self.comp_opts, shuffle=self.shuffle_numeric,
                    )
            if split_axis:
                if not self.peak_ranges:
                    raise ValueError("Range-separated continuous storage requires configured peak-detection ranges.")
                for range_number, cfg in enumerate(self.peak_ranges, start=1):
                    lo, hi = self._continuous_range_bounds(cfg)
                    mask = (self.continuous_mz >= lo) & (self.continuous_mz <= hi)
                    indices = np.flatnonzero(mask).astype(np.int64)
                    self._continuous_range_indices[range_number] = indices
                    range_group = axis_root.require_group(f"range{range_number}")
                    range_group.create_dataset(
                        "mz", data=self.continuous_mz[indices], dtype=self.numeric_dtype,
                        compression=self.comp if indices.size else None,
                        compression_opts=self.comp_opts if indices.size else None,
                    )
                    for layer in range(1, self.layers + 1):
                        range_group = data_layers[str(layer)].require_group(f"range{range_number}")
                        if indices.size:
                            range_group.create_dataset(
                                "intensity", shape=(self.n_pixels, indices.size), dtype=self.intensity_dtype,
                                chunks=(self.row_chunk, min(indices.size, 512)),
                                compression=self.comp, compression_opts=self.comp_opts,
                                shuffle=self.shuffle_numeric,
                            )
                        else:
                            range_group.create_dataset(
                                "intensity", shape=(self.n_pixels, 0), dtype=self.intensity_dtype,
                            )

        if self.layout.centroid:
            if self.centroid_mz is None or self.centroid_mz.ndim != 1:
                raise ValueError("Centroid output requires a one-dimensional m/z axis.")
            centroid = h5.require_group("centroid")
            centroid.attrs["storage"] = self.layout.centroid_storage
            axis_root = centroid.require_group("mass_range")
            axis_root.create_dataset(
                "mz", data=self.centroid_mz, dtype=self.numeric_dtype,
                compression=self.comp if self.centroid_mz.size else None,
                compression_opts=self.comp_opts if self.centroid_mz.size else None,
                shuffle=self.shuffle_numeric and bool(self.centroid_mz.size),
            )
            data_layers = centroid.require_group("layer")
            for layer in range(1, self.layers + 1):
                layer_group = data_layers.require_group(str(layer))
                layer_group.attrs["source_layer"] = int(self.source_layer_numbers[layer - 1])
                layer_group.create_dataset(
                    "tic_image", shape=(self.n_pixels,), dtype=self.intensity_dtype,
                    chunks=(max(1, min(self.n_pixels, 4096)),), compression=self.comp,
                    compression_opts=self.comp_opts, shuffle=True,
                )
                if self.centroid_mz.size:
                    layer_group.create_dataset(
                        "intensity", shape=(self.n_pixels, self.centroid_mz.size), dtype=self.intensity_dtype,
                        chunks=(self.row_chunk, min(self.centroid_mz.size, 512)),
                        compression=self.comp, compression_opts=self.comp_opts, shuffle=self.shuffle_numeric,
                    )
                else:
                    layer_group.create_dataset("intensity", shape=(self.n_pixels, 0), dtype=self.intensity_dtype)

        # Peak-picked data lives only below /centroid.  The descriptive branch
        # /centroid/peakpicking stores the master peak table and one compound
        # record table per detection range.  It never exposes intensity or TIC
        # matrices, so no peak-picked payload is duplicated in the file.
        if self.layout.centroid:
            if self.master_peaktable is None:
                raise ValueError("Centroid output requires the master peak table.")
            master = self.master_peaktable
            if master.ndim != 2 or (master.size and master.shape[1] != 6):
                raise ValueError("Master peak table must have shape (n_peaks, 6).")
            if master.shape[0] != self.centroid_mz.size:
                raise ValueError("Master peak table rows and centroid m/z count differ.")
            peak_group = h5.require_group("centroid/peakpicking")
            source_repr = str(self.metadata.get("source_spectrum_representation", "profile")).lower()
            index_axis_path = "/centroid/mass_range/mz" if source_repr == "centroid" else "/sumspectra/mz"
            index_axis_values = self.centroid_mz if source_repr == "centroid" else self.sumspectrum_mz
            if index_axis_values is None or index_axis_values.size == 0:
                raise ValueError("Master peak table index axis is empty.")
            begin = np.clip(np.rint(master[:, 0]).astype(np.int64), 0, index_axis_values.size - 1)
            end = np.clip(np.rint(master[:, 1]).astype(np.int64), 0, index_axis_values.size - 1)
            public_master = np.empty((master.shape[0], 6), dtype=np.float64)
            public_master[:, 0] = begin
            public_master[:, 1] = end
            public_master[:, 2] = index_axis_values[begin]
            public_master[:, 3] = index_axis_values[end]
            public_master[:, 4] = self.centroid_mz
            public_master[:, 5] = end - begin + 1
            master_ds = peak_group.create_dataset(
                "peaktable", data=public_master, compression=self.comp if public_master.size else None,
                compression_opts=self.comp_opts if public_master.size else None,
            )
            master_ds.attrs["columns"] = np.asarray(
                [
                    "begin_index",
                    "end_index",
                    "begin_mz",
                    "end_mz",
                    "mz",
                    "peakwidth",
                ],
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            master_ds.attrs["index_base"] = 0
            master_ds.attrs["index_axis"] = index_axis_path
            master_ds.attrs["row_order_matches"] = "/centroid/mass_range/mz"
        else:
            peak_group = None

        if peak_group is not None:
            if self.peak_source_details is not None and self.peak_records is not None:
                if len(self.peak_source_details) != self.centroid_mz.size:
                    raise ValueError("Source-image provenance length does not match the centroid features.")
                peak_group.create_dataset(
                    "source_images",
                    data=[json.dumps(item, ensure_ascii=False) for item in self.peak_source_details],
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )
                peak_group["source_images"].attrs["format"] = "JSON array per centroid feature row"
                peak_group["source_images"].attrs["row_order_matches"] = "/centroid/mass_range/mz"
            records_for_output = (
                self.peak_records
                if self.peak_records is not None
                else np.zeros(0, dtype=peak_table_dtype())
            )
            public_names = list(peak_record_table_dtype().names)
            empty_table = np.zeros(0, dtype=peak_record_table_dtype())
            range_root = peak_group.require_group("range")
            for index, cfg in enumerate(self.peak_ranges, start=1):
                group = range_root.require_group(str(index))
                start_mz = _finite_or(cfg.get("mass_min", cfg.get("start_mz")), np.nan)
                end_mz = _finite_or(cfg.get("mass_max", cfg.get("end_mz")), np.nan)
                group.attrs["start_mz"] = np.float32(start_mz)
                group.attrs["end_mz"] = np.float32(end_mz)
                group.attrs["num_peaks_limit"] = int(cfg.get("num_peaks_limit", cfg.get("numpeaks", 0)) or 0)
                detected = int(np.count_nonzero(records_for_output["range"] == index))
                group.attrs["num_peaks_detected"] = detected
                group.attrs["d2window"] = int(cfg.get("d2window", 0) or 0)
                group.attrs["gwindow"] = int(cfg.get("gwindow", 0) or 0)
                group.attrs["gaussian_sigma"] = np.float32(cfg.get("gsigma", 0.0) or 0.0)
                group.attrs["start_decimal"] = np.float32(cfg.get("decimal_lower_bound", 0.0))
                group.attrs["end_decimal"] = np.float32(cfg.get("decimal_upper_bound", 1.0))
                group.attrs["decimal_filter_enabled"] = np.uint8(bool(cfg.get("decimal_filter_enabled", False)))
                group.attrs["minimum_snr"] = np.float32(cfg.get("minimum_snr", 0.0) or 0.0)
                group.attrs["snr_filter_enabled"] = np.uint8(bool(cfg.get("snr_filter_enabled", False)))
                group.attrs["consensus_tolerance_mz"] = np.float32(cfg.get("consensus_tolerance_mz", 0.0) or 0.0)
                group.attrs["minimum_region_support"] = int(cfg.get("consensus_min_region_support", 1) or 1)
                group.attrs["minimum_image_support"] = int(cfg.get("consensus_min_image_support", 1) or 1)
                selected = records_for_output[records_for_output["range"] == index]
                group.create_dataset(
                    "peaks",
                    data=selected[public_names] if selected.size else empty_table,
                    compression=self.comp if selected.size else None,
                    compression_opts=self.comp_opts if selected.size else None,
                )

        from .acquisition_metadata import normalize_metadata
        metadata = normalize_metadata(self.metadata)
        fov_x = _finite_or(metadata.pop("fov_x", None), np.nan)
        fov_y = _finite_or(metadata.pop("fov_y", None), np.nan)
        pixel_size_x = fov_x / self.xpixels if fov_x > 0 else np.nan
        pixel_size_y = fov_y / self.ypixels if fov_y > 0 else np.nan
        for key in ("pixel_size_x", "pixel_size_y", "pixel_size_unit"):
            metadata.pop(key, None)
            metadata.pop(key + "_source", None)

        def value_or_default(value, default):
            return default if value is None else value

        standard = {
            "biasvoltage": value_or_default(metadata.pop("biasvoltage", np.nan), np.nan),
            "cropped_massrange_start": metadata.pop(
                "cropped_massrange_start",
                metadata.pop("cropped_mass_range_start", float(self.sumspectrum_mz[0]) if self.sumspectrum_mz.size else np.nan),
            ),
            "cropped_massrange_end": metadata.pop(
                "cropped_massrange_end",
                metadata.pop("cropped_mass_range_end", float(self.sumspectrum_mz[-1]) if self.sumspectrum_mz.size else np.nan),
            ),
            "ion_dose_density": value_or_default(metadata.pop("ion_dose_density", np.nan), np.nan),
            "ion_beam_current_pA": value_or_default(metadata.pop("ion_beam_current_pA", np.nan), np.nan),
            "ion_beam_current_unit": value_or_default(metadata.pop("ion_beam_current_unit", "pA"), "pA"),
            "analysis_beam": value_or_default(metadata.pop("analysis_beam", ""), ""),
            "ion_beam_anode_keV": value_or_default(metadata.pop("ion_beam_anode_keV", np.nan), np.nan),
            "ion_beam_species": value_or_default(metadata.pop("ion_beam_species", ""), ""),
            "ion_beam_cluster_size": value_or_default(metadata.pop("ion_beam_cluster_size", -1), -1),
            "ion_beam_species_charge": value_or_default(metadata.pop("ion_beam_species_charge", ""), ""),
            "sputter_beam_species": value_or_default(metadata.pop("sputter_beam_species", ""), ""),
            "sputter_beam_anode_keV": value_or_default(metadata.pop("sputter_beam_anode_keV", ""), ""),
            "spot_size": value_or_default(metadata.pop("spot_size", ""), ""),
            "spot_size_unit": value_or_default(metadata.pop("spot_size_unit", ""), ""),
            "pixel_size_x": pixel_size_x,
            "pixel_size_y": pixel_size_y,
            "pixel_size_unit": "µm" if fov_x > 0 or fov_y > 0 else "",
            "source_mass_range_start": value_or_default(metadata.pop("source_mass_range_start", np.nan), np.nan),
            "source_mass_range_end": value_or_default(metadata.pop("source_mass_range_end", np.nan), np.nan),
            "instrument_manufacturer": value_or_default(metadata.pop("instrument_manufacturer", ""), ""),
            "instrument_model": value_or_default(metadata.pop("instrument_model", ""), ""),
            "polarity": value_or_default(metadata.pop("polarity", ""), ""),
            "pulselength": value_or_default(metadata.pop("pulselength", np.nan), np.nan),
            "shotsperpixel": value_or_default(metadata.pop("shotsperpixel", -1), -1),
            "ionoptikav3_version": value_or_default(metadata.pop(
                "ionoptikav3_version", metadata.pop("ionoptika_v3_version", "")
            ), ""),
            "peak_detection_method": value_or_default(metadata.pop("peak_detection_method", "none"), "none"),
            "peak_table_method": value_or_default(metadata.pop("peak_table_method", "none"), "none"),
            "peak_area_method": value_or_default(metadata.pop("peak_area_method", "none"), "none"),
            "fov_x": fov_x,
            "fov_y": fov_y,
            "operator": value_or_default(metadata.pop("operator", ""), ""),
            "sample": value_or_default(metadata.pop("sample", ""), ""),
            "sample_condition": value_or_default(metadata.pop("sample_condition", ""), ""),
            "layers": self.layers,
            "xpixels": self.xpixels,
            "ypixels": self.ypixels,
            "source_layer_numbers": self.source_layer_numbers,
            "pixel_flattening_order": "row-major; pixel_index = y * xpixels + x",
            "coordinates_saved": False,
            "mz_dtype": self.precision_label,
            "intensity_dtype": self.intensity_dtype.name,
            "tic_dtype": self.intensity_dtype.name,
            "count_rounding": "none" if self.intensity_dtype.kind == "f" else "nearest_ties_to_even",
            "count_overflow": "error",
            "count_processing_dtype": "float64",
            SCHEMA_NAME_ATTRIBUTE: SCHEMA_NAME,
            SCHEMA_VERSION_ATTRIBUTE: self.schema_version,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        for name, value in standard.items():
            _write_root_attribute(h5, name, value)
        # Always identify the writer of this output, including HDF5-to-HDF5
        # conversions whose imported metadata may name an older converter.
        from .settings import SCRIPT_VERSION
        metadata['converter_script_version'] = SCRIPT_VERSION
        for name, value in sorted(metadata.items()):
            safe_name = str(name).replace("/", "_")
            if safe_name in h5.attrs:
                continue
            _write_root_attribute(h5, safe_name, value)

    def _storage_counts(self, values, label):
        return storage_counts(values, self.intensity_dtype, label)

    def _sum_counts(self, values, axis):
        return sum_storage_counts(values, axis, self.intensity_dtype)

    def _intensity_datasets(self, branch, layer):
        if branch == "continuous":
            path = continuous_intensity_path
            ranges = self._continuous_range_indices
        else:
            path = centroid_intensity_path
            ranges = {}
        if getattr(self.layout, f"{branch}_storage") == "individual_ranges" and ranges:
            return [(self.h5[path(layer, n, legacy=True)], ranges[n]) for n in sorted(ranges)]
        return [(self.h5[path(layer)], None)]

    def compressed_block_spec(self, branch):
        """Describe a layer's intensity datasets for the V3 compressor processes."""
        from .hdf5_shards import BranchSpec, DatasetSpec, filter_pipeline

        datasets = self._intensity_datasets(branch, 1)
        axis = self.continuous_mz if branch == "continuous" else self.centroid_mz
        return BranchSpec(self.intensity_dtype, len(axis), tuple(
            DatasetSpec(columns, dataset.shape[1], dataset.chunks, dataset.shuffle, filter_pipeline(dataset))
            for dataset, columns in datasets
        ))

    def write_compressed_block(self, branch, layer, start, end, block):
        """Install the worker's HDF5 chunks and fold its checked TIC reductions."""
        if (not 0 <= start < end <= self.n_pixels or start % self.row_chunk
                or end != min(start + self.row_chunk, self.n_pixels)):
            raise ValueError("Compressed block does not match the output chunk grid.")
        key, _ = self._fold_state(branch, layer)
        if self._written_rows[key][start:end].any():
            raise ValueError("Compressed block overlaps rows already written.")
        if block.tic_image.shape != (end - start,) or block.tic_spectrum.shape != self._layer_spectra[key].shape:
            raise ValueError("Compressed block TIC dimensions do not match the output datasets.")
        for (dataset, _), tiles in zip(self._intensity_datasets(branch, layer), block.chunks, strict=True):
            offsets = range(0, dataset.shape[1], dataset.chunks[1]) if dataset.chunks else ()
            for offset, (mask, payload) in zip(offsets, tiles, strict=True):
                dataset.id.write_direct_chunk((start, offset), payload, filter_mask=mask)
        self._commit_layer_tic(key, start, end, block.tic_image, block.tic_spectrum)

    def write_continuous_block(self, layer_number: int, start: int, end: int, matrix: np.ndarray) -> None:
        """Write a flattened profile block into the layer's intensity dataset.

        ``individual_ranges`` writes each configured range's slice into the
        ``range<n>`` dataset that lives beside the layer; both forms feed the
        same per-layer TIC fold. Values are checked against the selected intensity type.
        """
        if not 0 <= int(start) <= int(end) <= self.n_pixels:
            raise ValueError("Block rows are outside the output image.")
        data = self._storage_counts(matrix, "intensity")
        rows = int(end) - int(start)
        expected_cols = int(self.continuous_mz.size if self.continuous_mz is not None else 0)
        if data.shape != (rows, expected_cols):
            raise ValueError("Continuous block shape does not match the target dataset.")
        self._prepare_fold("continuous",layer_number,start,end)
        for dataset, columns in self._intensity_datasets("continuous", layer_number):
            dataset[start:end] = data if columns is None else data[:, columns]
        self._fold_layer_tic("continuous", layer_number, start, end, data)

    def write_centroid_block(self, layer_number: int, start: int, end: int, matrix: np.ndarray) -> None:
        """Write a flattened feature block into the layer's intensity dataset.

        Values and per-pixel TIC use the selected intensity type.
        """
        if not 0 <= int(start) <= int(end) <= self.n_pixels:
            raise ValueError("Block rows are outside the output image.")
        data = self._storage_counts(matrix, "intensity")
        rows = int(end) - int(start)
        expected_features = int(self.centroid_mz.size if self.centroid_mz is not None else 0)
        if data.shape != (rows, expected_features):
            raise ValueError("Centroid block shape does not match the target feature axis.")
        self._prepare_fold("centroid",layer_number,start,end)
        for dataset, columns in self._intensity_datasets("centroid", layer_number):
            dataset[start:end] = data if columns is None else data[:, columns]
        self._fold_layer_tic("centroid", layer_number, start, end, data)

    def _fold_state(self, branch, layer):
        if not 1 <= int(layer) <= self.layers:
            raise ValueError("Layer number is outside the output.")
        key=(branch,int(layer))
        storage=getattr(self.layout,branch+"_storage")
        ranges=self._continuous_range_indices if branch=="continuous" else {}
        columns=np.concatenate([ranges[n] for n in sorted(ranges)]) if storage=="individual_ranges" and ranges else None
        if key not in self._layer_spectra:
            axis=self.continuous_mz if branch=="continuous" else self.centroid_mz
            self._layer_spectra[key]=np.zeros(len(columns) if columns is not None else len(axis),dtype=self._fold_dtype)
            self._written_rows[key]=np.zeros(self.n_pixels,dtype=bool)
        return key,columns

    def _prepare_fold(self, branch, layer, start, end):
        key,columns=self._fold_state(branch,layer)
        overlap=self._written_rows[key][start:end]
        if not overlap.any():return
        # Only overwritten rows need reading. Normal streaming writes never
        # reread the payload to maintain the per-layer spectral accumulator.
        ranges=self._continuous_range_indices if branch=="continuous" else {}
        if columns is not None:
            old=np.concatenate([self.h5[f"{branch}/layer/{int(layer)}/range{n}/intensity"][start:end][overlap]
                                for n in sorted(ranges)],axis=1)
        else:old=self.h5[f"{branch}/layer/{int(layer)}/intensity"][start:end][overlap]
        self._layer_spectra[key]-=self._sum_counts(old, axis=0)

    def _fold_layer_tic(self, branch, layer_number, pixel_start, pixel_end, block):
        key,columns=self._fold_state(branch,layer_number)
        stored=block if columns is None else block[:,columns]
        values = self._storage_counts(self._sum_counts(stored, axis=1), "TIC image")
        self._commit_layer_tic(key, pixel_start, pixel_end, values, self._sum_counts(stored, axis=0))

    def _commit_layer_tic(self, key, pixel_start, pixel_end, values, added):
        branch, layer_number = key
        totals = self._layer_spectra[key]
        if self.intensity_dtype.name == "uint64" and np.any(added > UINT64_MAX - totals):
            raise ValueError("Layer TIC spectrum exceeds uint64.")
        updated = totals + added
        self._storage_counts(updated, "Layer TIC spectrum")
        path = f"{branch}/layer/{int(layer_number)}/tic_image"
        self.h5[path][int(pixel_start):int(pixel_end)] = values
        self._layer_spectra[key][:] = updated
        self._written_rows[key][pixel_start:pixel_end]=True
