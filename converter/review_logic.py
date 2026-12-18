from __future__ import annotations
"""Fast post-detection filters used by the interactive review workflow."""
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
from .alignment import validate_mass_axis
from .peak_preprocessing import decimal_fraction_is_in_bounds
from .utils import make_json_safe

def _master_peak_metadata_rows(source_metadata: Optional[Dict[str, Any]], n_peaks: int) -> List[Dict[str, Any]]:
    """Return aligned peak-statistics rows for a master table."""
    metadata = source_metadata or {}
    stats = (metadata.get("consensus", {}) or {}).get("clusters")
    if not isinstance(stats, list) or len(stats) != n_peaks:
        stats = metadata.get("clusters")
    if not isinstance(stats, list) or len(stats) != n_peaks:
        stats = metadata.get("peak_stats", [])
    if not isinstance(stats, list) or len(stats) != n_peaks:
        stats = [{} for _ in range(n_peaks)]
    return [dict(x) for x in stats]

def _review_range_index(mz: float, stat: Dict[str, Any], range_settings: List[Dict[str, Any]]) -> int:
    try:
        idx = int(stat.get("range_index", -1))
        if 0 <= idx < len(range_settings):
            return idx
    except Exception:
        pass
    for idx, cfg in enumerate(range_settings):
        lo = float(cfg.get("mass_min", -np.inf))
        hi = float(cfg.get("mass_max", np.inf))
        if idx == len(range_settings) - 1:
            inside = lo <= mz <= hi
        else:
            inside = lo <= mz < hi
        if inside:
            return idx
    return 0 if range_settings else -1

def filter_master_result_for_review(
    result: Dict[str, Any],
    mass_axis: np.ndarray,
    review_ranges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return a filtered copy of a generated master table for interactive review.

    Review filtering is intentionally post-detection: it never rereads V3 pixels and
    does not alter the local-candidate cache. Area, SNR, region support and fractional
    m/z rules can therefore be tuned quickly before committing the final master table.
    """
    table = np.asarray(result.get("peaktable"), dtype=np.float64)
    mzs = np.asarray(result.get("mzs"), dtype=np.float64)
    axis = validate_mass_axis(mass_axis, name="review mass axis", min_points=2)
    if table.ndim != 2 or table.shape[0] != mzs.size:
        raise ValueError("The cached master peak table is invalid or incomplete.")
    stats = _master_peak_metadata_rows(result.get("source_metadata"), len(mzs))
    ranges = [dict(x) for x in (review_ranges or [])]
    if not ranges:
        ranges = [{
            "mass_min": float(axis[0]), "mass_max": float(axis[-1]),
            "min_area": 0.0, "min_snr": 0.0, "min_regions": 0, "min_images": 0,
            "decimal_filter_enabled": False, "decimal_lower_bound": 0.0, "decimal_upper_bound": 1.0,
        }]

    keep = []
    reasons = {"area": 0, "snr": 0, "regions": 0, "images": 0, "decimal": 0, "outside_ranges": 0}
    for i, mz in enumerate(mzs):
        stat = stats[i] if i < len(stats) else {}
        ridx = _review_range_index(float(mz), stat, ranges)
        if ridx < 0 or ridx >= len(ranges):
            reasons["outside_ranges"] += 1
            continue
        cfg = ranges[ridx]
        area = float(stat.get("median_local_area", stat.get("area", table[i, 4])) or 0.0)
        snr_raw = stat.get("median_snr", stat.get("snr"))
        snr = float(snr_raw) if snr_raw is not None else 0.0
        regions_raw = stat.get("region_support")
        regions = int(regions_raw) if regions_raw not in (None, "") else 0
        if area < max(0.0, float(cfg.get("min_area", 0.0))):
            reasons["area"] += 1
            continue
        if snr < max(0.0, float(cfg.get("min_snr", 0.0))):
            reasons["snr"] += 1
            continue
        if regions < max(0, int(cfg.get("min_regions", 0))):
            reasons["regions"] += 1
            continue
        if int(stat.get("image_support") or 0) < max(0, int(cfg.get("min_images", 0))):
            reasons["images"] += 1
            continue
        if bool(cfg.get("decimal_filter_enabled", False)):
            lo = float(cfg.get("decimal_lower_bound", 0.0))
            hi = float(cfg.get("decimal_upper_bound", 1.0))
            if not decimal_fraction_is_in_bounds(float(mz), lo, hi):
                reasons["decimal"] += 1
                continue
        keep.append(i)

    new_result = _subset_review_result(result, keep)
    metadata = new_result["source_metadata"]
    metadata["review_filter"] = {
        "applied_post_detection": True,
        "input_peak_count": int(len(mzs)),
        "output_peak_count": int(len(keep)),
        "excluded_peak_count": int(len(mzs) - len(keep)),
        "excluded_by_reason": reasons,
        "ranges": make_json_safe(ranges),
    }
    return new_result


def _subset_review_result(result, indices):
    """Keep peak rows and their provenance synchronized after review."""
    indices = np.asarray(indices, dtype=np.int64)
    stats = _master_peak_metadata_rows(result.get("source_metadata"), len(result["mzs"]))
    metadata = dict(result.get("source_metadata") or {})
    consensus = dict(metadata.get("consensus") or {})
    n_peaks = len(result["mzs"])
    for container, key in ((metadata, "clusters"), (metadata, "peak_stats"), (consensus, "clusters")):
        rows = container.get(key)
        if isinstance(rows, list) and len(rows) == n_peaks:
            container[key] = [
                {**stats[i], "peak_index": j} for j, i in enumerate(indices)
            ]
    if consensus:
        consensus["accepted_peak_count"] = len(indices)
        metadata["consensus"] = consensus
    return {
        **result,
        "peaktable": np.asarray(result["peaktable"])[indices],
        "mzs": np.asarray(result["mzs"])[indices],
        "source_metadata": metadata,
    }


def delete_review_peaks(result, indices):
    """Commit a deletion while retaining every removed row for peakinfo."""
    mzs = result["mzs"]
    removed = sorted(set(indices))
    if not removed or removed[0] < 0 or removed[-1] >= len(mzs):
        raise ValueError("Select valid peak rows to delete.")
    stats = _master_peak_metadata_rows(result.get("source_metadata"), len(mzs))
    keep = np.ones(len(mzs), dtype=bool)
    keep[removed] = False
    updated = _subset_review_result(result, np.flatnonzero(keep))
    metadata = updated["source_metadata"]
    metadata["deleted_peaks"] = [
        *metadata.get("deleted_peaks", []),
        *(
            {"mz": float(mzs[i]), "row": result["peaktable"][i].tolist(), "stats": stats[i]}
            for i in removed
        ),
    ]
    return updated
