from __future__ import annotations
"""Reusable alignment recipe serialization and strict matching."""
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
from .settings import SCRIPT_VERSION
from .utils import sha256_file, array_sha256, make_json_safe
from .alignment import validate_mass_axis, canonicalize_alignment_operation

def file_signature(path: str) -> Dict[str, Any]:
    """Return a strong file signature for safe alignment-recipe matching."""
    p = Path(path)
    out = {
        "path": str(p),
        "abs_path": str(p.resolve()) if p.exists() else str(p.absolute()),
        "name": p.name,
        "stem": p.stem,
        "suffix": p.suffix,
        "exists_at_export": bool(p.exists()),
        "sha256": sha256_file(str(p)) if p.exists() else None,
    }
    try:
        stat = p.stat()
        out["size_bytes"] = int(stat.st_size)
        out["mtime"] = float(stat.st_mtime)
    except Exception:
        out["size_bytes"] = None
        out["mtime"] = None
    return out

def build_alignment_recipe_payload(
    meta_paths: List[str],
    spectrum_names: List[str],
    reference_mass: np.ndarray,
    operations_by_spec: List[List[Dict[str, Any]]],
    *,
    reference_input_path: Optional[str] = None,
    mass_min: Optional[float] = None,
    mass_max: Optional[float] = None,
    final_n_bins: Optional[int] = None,
    final_i0: Optional[int] = None,
    final_i1: Optional[int] = None,
) -> Dict[str, Any]:
    """Create a reusable, fingerprinted JSON alignment recipe."""
    ref = validate_mass_axis(reference_mass, name="reference mass axis", min_points=2)
    if final_i0 is None:
        final_i0 = 0
    if final_i1 is None:
        final_i1 = int(final_n_bins) if final_n_bins is not None else int(ref.size)
    final_i0 = max(0, min(int(final_i0), int(ref.size)))
    final_i1 = max(final_i0, min(int(final_i1), int(ref.size)))

    files = []
    for i, file_path in enumerate(meta_paths):
        raw_ops = operations_by_spec[i] if i < len(operations_by_spec) else []
        ops = [canonicalize_alignment_operation(op) for op in raw_ops]
        files.append({
            "index": int(i),
            "spectrum_name": str(spectrum_names[i]) if i < len(spectrum_names) else Path(file_path).stem,
            "signature": file_signature(file_path),
            "alignment_operations": make_json_safe(ops),
            "operation_summary": summarize_alignment_operations(ops),
        })

    models = {op.get('calibration_model') for entry in files for op in entry['alignment_operations']}
    if 'polynomial' in models:
        recipe_format, recipe_version = 'V3_SUMSPECTRA_ALIGNMENT_RECIPE_POLYNOMIAL', 4
    else:
        recipe_format, recipe_version = 'V3_SUMSPECTRA_ALIGNMENT_RECIPE', 2
    return {
        "format": recipe_format,
        "format_version": recipe_version,
        "profile_alignment_sampling": "bin_index_no_automatic_resampling",
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "description": "Reusable alignment operations for imaging-MS total spectra and per-pixel spectra.",
        "reference_input_path": str(reference_input_path or (meta_paths[0] if meta_paths else "")),
        "reference_mass": {
            "length": int(ref.size),
            "sha256_float64_le": array_sha256(ref),
            "final_i0": int(final_i0),
            "final_i1": int(final_i1),
            "final_n_bins": int(final_i1 - final_i0),
            "min": float(ref[0]),
            "max": float(ref[-1]),
            "final_min": float(ref[final_i0]) if final_i1 > final_i0 else None,
            "final_max": float(ref[final_i1 - 1]) if final_i1 > final_i0 else None,
            "mass_min_filter": mass_min,
            "mass_max_filter": mass_max,
        },
        "files": files,
    }

def saved_reference_mass_filters(recipe: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Return the exact GUI mass filters saved with a recipe, if present.

    An empty string means an unbounded side of the range.  Older recipes may
    not contain the filter fields; in that case leave the current controls
    unchanged rather than guessing an axis from the saved min/max values.
    """
    metadata = recipe.get("reference_mass", {}) or {}
    if not isinstance(metadata, dict):
        raise ValueError("The alignment recipe's reference-mass metadata is invalid.")
    if "mass_min_filter" not in metadata and "mass_max_filter" not in metadata:
        return None

    def parse_filter(key: str) -> str:
        raw = metadata.get(key)
        if raw is None or raw == "":
            return ""
        if isinstance(raw, bool):
            raise ValueError(f"Invalid saved reference mass filter: {key}.")
        try:
            number = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid saved reference mass filter: {key}.") from exc
        if not np.isfinite(number):
            raise ValueError(f"Non-finite saved reference mass filter: {key}.")
        return repr(number)

    low = parse_filter("mass_min_filter")
    high = parse_filter("mass_max_filter")
    if low and high and float(high) <= float(low):
        raise ValueError("Invalid saved reference m/z range: maximum must exceed minimum.")
    return low, high


def describe_reference_axis_mismatch(
    recipe_reference: Dict[str, Any], current_axis: np.ndarray, reference_input: str,
) -> str:
    """Give actionable diagnostics, without relaxing the strict axis check."""
    axis = np.asarray(current_axis, dtype=np.float64)
    def describe_saved():
        length = recipe_reference.get("length", "unknown")
        low = recipe_reference.get("min")
        high = recipe_reference.get("max")
        return f"{length} bins, {low}–{high} m/z"
    actual = (f"{axis.size} bins, {float(axis[0]):.10g}–{float(axis[-1]):.10g} m/z"
              if axis.size else "empty")
    return (
        "The alignment recipe's reference m/z axis does not match the newly loaded axis.\n"
        f"Reference input: {Path(reference_input).name}\n"
        f"Saved axis: {describe_saved()}\n"
        f"Current axis: {actual}\n\n"
        "The saved m/z filters were restored when present, but the full float64 "
        "axis checksum still differs. Verify that the exact source data and "
        "reader settings are unchanged. The alignment was not applied because "
        "bin-index operations cannot safely be moved to a different axis."
    )


def _norm_recipe_path(path: str) -> str:
    try:
        return os.path.normcase(os.path.abspath(path))
    except Exception:
        return str(path).lower()

def match_alignment_recipe_to_meta_paths(
    recipe: Dict[str, Any],
    meta_paths: List[str],
) -> Tuple[List[List[Dict[str, Any]]], List[str]]:
    """Strictly match recipe entries by path, then SHA-256, then legacy name+size.

    Row-order fallback is intentionally not used because applying bin-index
    operations to the wrong V3 file can silently corrupt the alignment.
    """
    if recipe.get("format") not in {"V3_SUMSPECTRA_ALIGNMENT_RECIPE",
                                    "V3_SUMSPECTRA_ALIGNMENT_RECIPE_POLYNOMIAL"}:
        raise ValueError("Selected file is not a V3 SUMSPECTRA alignment recipe.")
    recipe_files = recipe.get("files", [])
    if not isinstance(recipe_files, list) or not recipe_files:
        raise ValueError("Alignment recipe does not contain any file operations.")

    warnings: List[str] = []
    by_path: Dict[str, Dict[str, Any]] = {}
    by_hash: Dict[str, List[Dict[str, Any]]] = {}
    by_name_size: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
    for item in recipe_files:
        sig = item.get("signature", {}) or {}
        for key in ("abs_path", "path"):
            if sig.get(key):
                by_path[_norm_recipe_path(sig[key])] = item
        if sig.get("sha256"):
            by_hash.setdefault(str(sig["sha256"]), []).append(item)
        name = str(sig.get("name", "")).lower()
        by_name_size.setdefault((name, sig.get("size_bytes")), []).append(item)

    matched: List[List[Dict[str, Any]]] = []
    used_ids = set()
    for file_path in meta_paths:
        current = file_signature(file_path)
        item = by_path.get(_norm_recipe_path(file_path))
        reason = "exact path" if item is not None else None

        if item is None and current.get("sha256"):
            candidates = [
                candidate for candidate in by_hash.get(current["sha256"], [])
                if id(candidate) not in used_ids
            ]
            if len(candidates) == 1:
                item = candidates[0]
                reason = "SHA-256 fingerprint"

        if item is None:
            key = (str(current.get("name", "")).lower(), current.get("size_bytes"))
            candidates = [
                candidate for candidate in by_name_size.get(key, [])
                if id(candidate) not in used_ids
            ]
            if len(candidates) == 1:
                item = candidates[0]
                reason = "legacy file name and size"
                warnings.append(
                    f"Matched {Path(file_path).name} using name and size because a SHA-256 fingerprint was unavailable."
                )

        if item is None:
            raise ValueError(
                "Could not safely match the selected file to the alignment recipe: "
                f"{file_path}. Row-order fallback is disabled."
            )
        if id(item) in used_ids:
            raise ValueError(f"The same recipe entry would be reused for multiple files: {file_path}")
        used_ids.add(id(item))

        ops = item.get("alignment_operations", [])
        if not isinstance(ops, list):
            raise ValueError(f"Recipe operations are invalid for {Path(file_path).name}")
        matched.append([canonicalize_alignment_operation(op) for op in ops])
        if reason != "exact path":
            warnings.append(f"Matched moved file by {reason}: {Path(file_path).name}")

    if len(recipe_files) != len(meta_paths):
        warnings.append(
            f"Recipe contains {len(recipe_files)} file(s), while {len(meta_paths)} file(s) are selected."
        )
    return matched, warnings

def summarize_alignment_operations(operations: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    ops = [canonicalize_alignment_operation(op) for op in (operations or [])]
    delete_ops = [op for op in ops if op.get("type") == "delete_bins"]
    insert_ops = [op for op in ops if op.get("type") == "insert_bins"]
    lock_ops = [op for op in ops if op.get("type") == "lock_mass"]
    deleted_bins = [int(b) for op in delete_ops for b in op.get("bins", [])]
    inserted_bins = [int(b) for op in insert_ops for b in op.get("bins", [])]
    lock_summaries = []
    for op in lock_ops:
        residuals = [float(v) for v in op.get("residuals", [])]
        lock_summaries.append({
            "coefficients": op.get("coeffs"),
            "calibration_model": op.get("calibration_model", "linear"),
            "polynomial_degree": op.get("polynomial_degree"),
            "polynomial_coefficients": op.get("polynomial_coefficients"),
            "normalization_center": op.get("normalization_center"),
            "normalization_scale": op.get("normalization_scale"),
            "n_targets": len(op.get("target_masses", [])),
            "target_masses": op.get("target_masses", []),
            "observed_masses": op.get("observed_masses", []),
            "residuals_after_alignment": residuals,
            "max_abs_residual_after_alignment": max((abs(v) for v in residuals), default=None),
            "search_window": op.get("search_window"),
            "peak_matching_method": op.get("peak_matching_method"),
            "sampled_peak_checks": op.get("sampled_peak_checks", []),
            "rejected_locks": op.get("rejected_locks", []),
        })
    return {
        "operation_count": len(ops),
        "delete_operation_count": len(delete_ops),
        "lock_mass_operation_count": len(lock_ops),
        "deleted_bin_count_total": len(deleted_bins),
        "deleted_bins_unique": sorted(set(deleted_bins)),
        "insert_bins_operation_count": len(insert_ops),
        "inserted_bin_count_total": len(inserted_bins),
        "inserted_bins_unique": sorted(set(inserted_bins)),
        "lock_mass_operations": lock_summaries,
    }
