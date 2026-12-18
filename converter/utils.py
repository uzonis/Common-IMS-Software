from __future__ import annotations
"""Small filesystem, hashing, serialization and table helpers."""
import os, json, hashlib
from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
import h5py
from .cpu_affinity import allowed_cpu_count

def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> Optional[str]:
    """Return a SHA-256 fingerprint, or None if the file cannot be read."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None

def array_sha256(values: np.ndarray) -> str:
    """Stable SHA-256 fingerprint for a numeric axis stored as little-endian float64."""
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()

def resolve_workers_per_file(
    requested: Optional[int],
    *,
    leave_one_core: bool = True,
    max_units: Optional[int] = None,
) -> int:
    """Resolve the per-file worker count and avoid idle excess processes."""
    cpu_count = allowed_cpu_count()
    if requested is None or int(requested) <= 0:
        workers = max(1, cpu_count - 1) if leave_one_core and cpu_count > 1 else max(1, cpu_count)
    else:
        workers = max(1, min(int(requested), cpu_count))
    if max_units is not None:
        workers = max(1, min(workers, max(1, int(max_units))))
    return workers

def describe_multicore_mode(workers: Optional[int], max_units: Optional[int] = None) -> str:
    resolved = resolve_workers_per_file(workers, max_units=max_units)
    cpu_count = allowed_cpu_count()
    requested_txt = "auto" if workers is None or int(workers) <= 0 else str(int(workers))
    return (
        f"Export worker limit: {resolved} (requested: {requested_txt}, allowed logical CPUs: {cpu_count})."
    )

def make_json_safe(obj: Any) -> Any:
    """Convert numpy values and nested containers into JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return make_json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj

def write_json_dataset(h5: h5py.File, name: str, obj: Any, compression: Optional[str] = None) -> None:
    """Write structured metadata as UTF-8 JSON into an HDF5 dataset."""
    payload = json.dumps(make_json_safe(obj), indent=2, sort_keys=True)
    dt = h5py.string_dtype(encoding="utf-8")
    h5.create_dataset(name, data=payload, dtype=dt)

def read_csv_or_xlsx_table(path: str):
    """Read a CSV/XLSX table with pandas, imported lazily so the GUI starts even if pandas is missing."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("CSV/XLSX import requires pandas. Install with: pip install pandas openpyxl") from exc
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".xlsx":
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table format: {ext}. Use .csv or .xlsx")

def _find_column(columns, *candidates):
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    for c in columns:
        name = str(c).strip().lower()
        for cand in candidates:
            if cand in name:
                return c
    return None

_LARGE_MASTER_METADATA_KEYS = {
    "clusters",
    "rejected_clusters",
    "candidates",
    "local_candidates",
    "region_candidates",
    "regions",
    "grid_regions",
    "roi_regions",
    "per_region",
    "source_regions",
    "peak_stats",
}


def compact_master_source_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return compact master-table provenance suitable for HDF5 attributes.

    Per-region and per-peak details can contain thousands of records.  Peak-level
    details are stored separately below ``/centroid/peakpicking``; this helper keeps
    only configuration, provenance, and aggregate counts in the root metadata.
    """
    source = dict(metadata or {})
    if "deleted_peaks" in source:
        source["deleted_peaks"] = {"record_count": len(source["deleted_peaks"])}

    def compact(value: Any, key: str = "") -> Any:
        if key in {"source_path", "meta_path", "source_image_paths", "path"}:
            return None
        if key in _LARGE_MASTER_METADATA_KEYS:
            if isinstance(value, (list, tuple, dict)):
                return {"record_count": len(value)}
            return None
        if isinstance(value, dict):
            out: Dict[str, Any] = {}
            for child_key, child_value in value.items():
                cleaned = compact(child_value, str(child_key))
                if cleaned is not None:
                    out[str(child_key)] = cleaned
            return out
        if isinstance(value, (list, tuple)):
            # Configuration lists (for example per-range settings) are compact;
            # large record arrays are summarized rather than serialized in full.
            if len(value) > 64:
                return {"record_count": len(value)}
            return [compact(item) for item in value]
        if isinstance(value, np.ndarray):
            if value.size > 64:
                return {"shape": list(value.shape), "record_count": int(value.size)}
            return make_json_safe(value)
        return make_json_safe(value)

    result = compact(source)
    return result if isinstance(result, dict) else {}
