from __future__ import annotations

"""Peak-range configuration, validation and preview cache keys."""

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .alignment import validate_mass_axis
from .models import BatchExportPlan, PeakPickingSettings
from .peak_boundary_shared import BOUNDARY_MODE_DEFAULT, normalize_boundary_mode_shared
from .peak_boundary_shared import DETECTION_MODE_DEFAULT, normalize_detection_mode_shared
from .utils import array_sha256, make_json_safe


def peak_processing_kwargs(settings: PeakPickingSettings) -> Dict[str, Any]:
    """Return algorithm settings used by ``detect_peaks_with_qc``.

    The detector's Gaussian and second-derivative smoothing parameters, SNR
    threshold, peak limit and fractional-mass filter are all range-specific.
    """
    return {
        "snr_filter_enabled": bool(settings.snr_filter_enabled),
        "minimum_snr": float(settings.minimum_snr),
        "decimal_filter_enabled": bool(settings.decimal_filter_enabled),
        "decimal_lower_bound": float(settings.decimal_lower_bound),
        "decimal_upper_bound": float(settings.decimal_upper_bound),
        "peak_range_settings": make_json_safe(settings.peak_range_settings or []),
    }


def _cache_file_signature(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    absolute = os.path.abspath(str(path))
    try:
        stat = os.stat(absolute)
        return {"path": absolute, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    except OSError:
        return {"path": absolute, "missing": True}



def _cache_roi_signature(value: Any) -> Any:
    """Return stable signatures for one or multiple ROI files."""
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        return [_cache_file_signature(str(item)) for item in value]
    return _cache_file_signature(str(value))

def master_table_cache_payload(plan: BatchExportPlan) -> Dict[str, Any]:
    peak = plan.peak
    scientific_peak_settings = {
        "master_table_mode": str(peak.master_table_mode),
        "peak_ranges": make_json_safe(peak.peak_ranges),
        "peak_range_settings": make_json_safe(peak.peak_range_settings),
        "imported_peak_table": _cache_file_signature(peak.imported_peak_table_path),
        "imported_peak_half_width_bins": int(peak.imported_peak_half_width_bins),
        "sampled_grid_size_pixels": int(peak.sampled_grid_size_pixels),
        "sampled_use_alignment": bool(peak.sampled_use_alignment),
        "selected_layer_index": int(plan.export.layer_index),
        "export_all_layers": bool(plan.export.export_all_layers),
        "layer_selection_expression": str(getattr(plan.export, "layer_selection_expression", "all")),
        "roi_files_by_meta": {
            os.path.abspath(str(source)): _cache_roi_signature(roi)
            for source, roi in sorted((peak.roi_files_by_meta or {}).items())
        },
        "roi_coordinate_base": int(peak.roi_coordinate_base),
        "peak_processing": peak_processing_kwargs(peak),
        # Scalar detection/consensus defaults: consulted whenever a configured
        # range dict does not carry its own per-range value (no ranges
        # configured, or older recipes). They change the generated master
        # table and must therefore invalidate a reviewed preview.
        "numpeaks_per_range": int(peak.numpeaks_per_range),
        "consensus_tolerance_mz": float(peak.consensus_tolerance_mz),
        "consensus_min_region_support": int(peak.consensus_min_region_support),
        "consensus_min_image_support": int(peak.consensus_min_image_support),
        # Centroid consolidation tolerance changes per-pixel mapping for
        # generic (imzML/HDF5) sources and therefore the peak tables.
        "imzml_centroid_tolerance_mz": float(plan.export.imzml_centroid_tolerance_mz),
    }
    return {
        "peak_algorithm": "henderson_matlab_68b42fd8_weighted_mz_v1",
        "sources": [_cache_file_signature(path) for path in plan.meta_paths],
        "reference_mass_sha256": array_sha256(plan.reference_mass),
        "final_i0": int(plan.final_i0),
        "final_i1": int(plan.final_i1),
        "alignment_operations": make_json_safe(plan.operations_by_spec),
        "reference_polarity": str(plan.reference_polarity),
        "peak_settings": make_json_safe(scientific_peak_settings),
    }


def master_table_cache_key(plan: BatchExportPlan) -> str:
    encoded = json.dumps(master_table_cache_payload(plan), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reviewed_master_result_for_plan(plan: BatchExportPlan, cache: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not cache or not isinstance(cache.get("result"), dict):
        return None
    if cache.get("key") != master_table_cache_key(plan):
        return None
    result = cache["result"]
    if result.get("peaktable") is None or result.get("mzs") is None:
        return None
    return result



def reviewed_per_file_results_for_plan(
    plan: BatchExportPlan, cache: Optional[Dict[str, Any]]
) -> Optional[List[Dict[str, Any]]]:
    """Return approved per-file tables only when they match the current plan."""
    if not cache or cache.get("key") != master_table_cache_key(plan):
        return None
    if not bool(cache.get("approved")):
        return None
    results = cache.get("results")
    if not isinstance(results, list) or len(results) != len(plan.meta_paths):
        return None
    validated: List[Dict[str, Any]] = []
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            return None
        if result.get("peaktable") is None or result.get("mzs") is None:
            return None
        source_index = int(result.get("source_index", index))
        if source_index != index:
            return None
        source_path = str(result.get("source_path", plan.meta_paths[index]))
        if os.path.abspath(source_path) != os.path.abspath(str(plan.meta_paths[index])):
            return None
        validated.append(result)
    return validated

def spatial_candidate_cache_key(plan: BatchExportPlan) -> str:
    peak = plan.peak
    local_range_settings = []
    for item in peak.peak_range_settings or []:
        local_range_settings.append({
            key: value for key, value in dict(item).items()
            if key not in {
                "consensus_tolerance_mz",
                "consensus_min_region_support",
                "consensus_min_image_support",
            }
        })
    payload = {
        "peak_algorithm": "henderson_matlab_68b42fd8_weighted_mz_v1",
        "sources": [_cache_file_signature(path) for path in plan.meta_paths],
        "reference_mass_sha256": array_sha256(plan.reference_mass),
        "final_i0": int(plan.final_i0),
        "final_i1": int(plan.final_i1),
        "alignment_operations": make_json_safe(plan.operations_by_spec),
        "mode": str(peak.master_table_mode),
        "peak_ranges": make_json_safe(peak.peak_ranges),
        "peak_range_settings": make_json_safe(local_range_settings),
        # Local candidate detection uses the scalar SNR/decimal/limit defaults
        # whenever a range dict omits its own values, so they must be part of
        # this key or a settings change silently reuses stale candidates.
        "snr_filter_enabled": bool(peak.snr_filter_enabled),
        "minimum_snr": float(peak.minimum_snr),
        "decimal_filter_enabled": bool(peak.decimal_filter_enabled),
        "decimal_lower_bound": float(peak.decimal_lower_bound),
        "decimal_upper_bound": float(peak.decimal_upper_bound),
        "numpeaks_per_range": int(peak.numpeaks_per_range),
        "imzml_centroid_tolerance_mz": float(plan.export.imzml_centroid_tolerance_mz),
        "grid_size_pixels": int(peak.sampled_grid_size_pixels),
        "sampled_use_alignment": bool(peak.sampled_use_alignment),
        "selected_layer_index": int(plan.export.layer_index),
        "export_all_layers": bool(plan.export.export_all_layers),
        "layer_selection_expression": str(getattr(plan.export, "layer_selection_expression", "all")),
        "roi_files": {
            os.path.abspath(str(source)): _cache_roi_signature(roi)
            for source, roi in sorted((peak.roi_files_by_meta or {}).items())
        },
        "roi_coordinate_base": int(peak.roi_coordinate_base),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_peak_range_settings(
    peak_ranges: Optional[List[Tuple[float, float, int]]],
    peak_range_settings: Optional[List[Dict[str, Any]]] = None,
    *,
    default_decimal_enabled: bool = False,
    default_decimal_lower: float = 0.0,
    default_decimal_upper: float = 1.0,
    default_consensus_tolerance_mz: float = 0.02,
    default_consensus_min_region_support: int = 2,
    default_consensus_min_image_support: int = 1,
    default_num_peaks_limit: int = 500,
    default_gwindow: int = 30,
    default_gsigma: float = 5.0,
    default_snr_filter_enabled: bool = False,
    default_minimum_snr: float = 0.0,
    default_boundary_mode: str = BOUNDARY_MODE_DEFAULT,
    default_detection_mode: str = DETECTION_MODE_DEFAULT,
) -> List[Dict[str, Any]]:
    ranges = list(peak_ranges or [])
    settings = list(peak_range_settings or [])
    out: List[Dict[str, Any]] = []
    for index, item in enumerate(ranges):
        rmin, rmax, d2window = float(item[0]), float(item[1]), int(item[2])
        extra = dict(settings[index]) if index < len(settings) and isinstance(settings[index], dict) else {}
        decimal_enabled = bool(extra.get("decimal_filter_enabled", default_decimal_enabled))
        decimal_lower = float(extra.get("decimal_lower_bound", default_decimal_lower))
        decimal_upper = float(extra.get("decimal_upper_bound", default_decimal_upper))
        consensus_tolerance = float(extra.get("consensus_tolerance_mz", default_consensus_tolerance_mz))
        minimum_regions = max(1, int(extra.get("consensus_min_region_support", default_consensus_min_region_support)))
        minimum_images = max(1, int(extra.get("consensus_min_image_support", default_consensus_min_image_support)))
        peak_limit = max(0, int(extra.get("num_peaks_limit", extra.get("numpeaks_per_range", default_num_peaks_limit))))
        gwindow = int(extra.get("gwindow", extra.get("g2window", default_gwindow)))
        if gwindow < 1:
            raise ValueError("Gaussian window must be positive.")
        d2window = int(extra.get("d2window", d2window))
        if d2window < 5 or d2window % 2 != 1:
            raise ValueError("Henderson second-derivative window must be odd and at least 5.")
        gsigma = float(extra.get("gsigma", default_gsigma))
        boundary_mode = normalize_boundary_mode_shared(
            extra.get("boundary_mode", default_boundary_mode)
        )
        detection_mode = normalize_detection_mode_shared(
            extra.get("detection_mode", default_detection_mode)
        )
        if boundary_mode == "d2_hybrid_local_baseline" and detection_mode != "d2_zones":
            raise ValueError("Local baseline mode requires the D2 zones detector.")
        snr_enabled = bool(extra.get("snr_filter_enabled", default_snr_filter_enabled))
        minimum_snr = float(extra.get("minimum_snr", default_minimum_snr))
        if not (0.0 <= decimal_lower <= decimal_upper <= 1.0):
            raise ValueError(f"Peak range {index + 1}: decimal bounds must satisfy 0 <= lower <= upper <= 1.")
        if not np.isfinite(consensus_tolerance) or consensus_tolerance < 0:
            raise ValueError(f"Peak range {index + 1}: consensus tolerance must be non-negative.")
        if not np.isfinite(gsigma) or gsigma <= 0:
            raise ValueError(f"Peak range {index + 1}: Gaussian sigma must be positive.")
        if not np.isfinite(minimum_snr) or minimum_snr < 0:
            raise ValueError(f"Peak range {index + 1}: minimum SNR must be non-negative.")
        entry = {
            "range_index": int(index),
            "mass_min": rmin,
            "mass_max": rmax,
            "d2window": max(1, int(extra.get("d2window", d2window))),
            "gwindow": gwindow,
            "gsigma": gsigma,
            "boundary_mode": boundary_mode,
            "detection_mode": detection_mode,
            "num_peaks_limit": peak_limit,
            "snr_filter_enabled": snr_enabled,
            "minimum_snr": minimum_snr,
            "decimal_filter_enabled": decimal_enabled,
            "decimal_lower_bound": decimal_lower,
            "decimal_upper_bound": decimal_upper,
            "consensus_tolerance_mz": consensus_tolerance,
            "consensus_min_region_support": minimum_regions,
            "consensus_min_image_support": minimum_images,
        }
        out.append(entry)
    return out


def peak_range_tuples_from_settings(settings: Optional[List[Dict[str, Any]]]) -> List[Tuple[float, float, int]]:
    return [
        (float(item["mass_min"]), float(item["mass_max"]), int(item.get("d2window", 21)))
        for item in (settings or [])
    ]


def clip_peak_ranges_to_axis(
    peak_ranges: Optional[List[Tuple[float, float, int]]],
    mass_axis: np.ndarray,
) -> List[Tuple[float, float, int]]:
    axis = validate_mass_axis(mass_axis, name="peak-range mass axis", min_points=2)
    if not peak_ranges:
        return [(float(axis[0]), float(axis[-1]), 21)]
    clipped = []
    for rmin, rmax, d2window in peak_ranges:
        lower = max(float(rmin), float(axis[0]))
        upper = min(float(rmax), float(axis[-1]))
        if upper > lower:
            clipped.append((lower, upper, max(1, int(d2window))))
    return clipped


def validate_peak_ranges_against_axis(
    peak_ranges: Optional[List[Tuple[float, float, int]]],
    mass_axis: np.ndarray,
    peak_range_settings: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    warnings: List[str] = []
    if not peak_ranges:
        return warnings
    axis = validate_mass_axis(mass_axis, name="peak-range mass axis", min_points=2)
    configs = normalize_peak_range_settings(peak_ranges, peak_range_settings)
    for index, cfg in enumerate(configs, start=1):
        lower, upper = cfg["mass_min"], cfg["mass_max"]
        if upper <= lower:
            warnings.append(f"Peak range {index} has max <= min.")
            continue
        i0 = int(np.searchsorted(axis, max(lower, float(axis[0])), side="left"))
        i1 = int(np.searchsorted(axis, min(upper, float(axis[-1])), side="right"))
        n_bins = max(0, i1 - i0)
        if n_bins < 5:
            warnings.append(f"Peak range {index} contains only {n_bins} bins.")
        if cfg["gwindow"] > n_bins and n_bins:
            warnings.append(f"Peak range {index} Gaussian window exceeds its {n_bins} bins; MATLAB zero padding is used.")
        if cfg["d2window"] > n_bins and n_bins:
            warnings.append(f"Peak range {index} D2 window exceeds its {n_bins} bins; MATLAB zero padding is used.")
    for left in range(len(configs)):
        for right in range(left + 1, len(configs)):
            if max(configs[left]["mass_min"], configs[right]["mass_min"]) < min(configs[left]["mass_max"], configs[right]["mass_max"]):
                warnings.append(f"Peak ranges {left + 1} and {right + 1} overlap; final exact-centroid duplicates will be removed.")
    return warnings


def spectrum_preparation_cache_key(plan: BatchExportPlan) -> str:
    """Key for the first-spectrum detector-parameter preview.

    D2/Gaussian/SNR/decimal parameters are excluded because they can be tuned
    against the cached raw spectrum without rereading source data.
    """
    peak = plan.peak
    payload = {
        "peak_algorithm": "henderson_matlab_68b42fd8_weighted_mz_v1",
        "sources": [_cache_file_signature(path) for path in plan.meta_paths],
        "reference_mass_sha256": array_sha256(plan.reference_mass),
        "final_i0": int(plan.final_i0),
        "final_i1": int(plan.final_i1),
        "alignment_operations": make_json_safe(plan.operations_by_spec),
        "mode": str(peak.master_table_mode),
        "grid_size_pixels": int(peak.sampled_grid_size_pixels),
        "sampled_use_alignment": bool(peak.sampled_use_alignment),
        "selected_layer_index": int(plan.export.layer_index),
        "export_all_layers": bool(plan.export.export_all_layers),
        "layer_selection_expression": str(getattr(plan.export, "layer_selection_expression", "all")),
        "roi_files": {
            os.path.abspath(str(source)): _cache_roi_signature(roi)
            for source, roi in sorted((peak.roi_files_by_meta or {}).items())
        },
        "roi_coordinate_base": int(peak.roi_coordinate_base),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
