from __future__ import annotations
"""Per-peak source-image provenance shared by generation, review, and export.

A supporting image means an image with an independently detected matching
peak, *not* merely an input that contributed to a combined SUMSPECTRUM.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np


def image_details(
    image_indices: Sequence[int],
    input_paths: Sequence[str],
    spectrum_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Return deterministic, traceable file identities (no basename dedup)."""
    result = []
    names = list(spectrum_names) if spectrum_names is not None else []
    for image_index in sorted(set(int(v) for v in image_indices)):
        if image_index < 0 or image_index >= len(input_paths):
            continue
        source_path = str(input_paths[image_index])
        result.append({
            "image_index": image_index,
            "name": Path(source_path).name,
            "display_name": names[image_index] if image_index < len(names) else Path(source_path).name,
            "path": source_path,
        })
    return result


def attach_source_images(
    stats: List[Dict[str, Any]],
    input_paths: Sequence[str],
    spectrum_names: Optional[Sequence[str]] = None,
    *,
    single_image_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Add filenames and input paths to source-image index lists.

    In per-file mode every peak is derived from the file being processed.
    In spatial mode, only participating candidate-image indices are included.
    """
    result = []
    for stat in stats:
        row = dict(stat)
        indices = ([single_image_index] if single_image_index is not None
                   else row.get("source_images", []))
        details = image_details(indices, input_paths, spectrum_names)
        row["source_images"] = [item["image_index"] for item in details]
        row["source_image_details"] = details
        row["source_image_names"] = [item["name"] for item in details]
        row["source_image_paths"] = [item["path"] for item in details]
        row["image_support"] = len(details)
        result.append(row)
    return result


def match_individual_spectrum_peaks(
    master_table: np.ndarray,
    master_mzs: np.ndarray,
    aligned_sumspectra: np.ndarray,
    mass_axis: np.ndarray,
    peak_ranges,
    numpeaks_per_range: int,
    processing: Dict[str, Any],
    input_paths: Sequence[str],
    spectrum_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Find which individual aligned total spectra contain each master peak.

    Uses the *same* detector/QC settings that produced the combined master.
    Matching is by accurate m/z within the master peak's integration bounds
    (with at most half a local bin of boundary slack). One local detection is
    assigned to its nearest eligible master centroid, avoiding double counts.
    No imzML/HDF5/source files are reread.
    """
    from .peak_detection import detect_peaks_with_qc

    table = np.asarray(master_table, dtype=np.float64)
    mzs = np.asarray(master_mzs, dtype=np.float64)
    matrix = np.asarray(aligned_sumspectra, dtype=np.float64)
    axis = np.asarray(mass_axis, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if table.shape[0] != mzs.size or matrix.shape[0] != axis.size or matrix.shape[1] != len(input_paths):
        raise ValueError("Master provenance inputs are not aligned with the input image list.")
    supporters: List[set[int]] = [set() for _ in range(len(mzs))]
    if not len(mzs):
        return []
    b = np.clip(np.rint(table[:, 0]).astype(int), 0, len(axis) - 1)
    e = np.clip(np.rint(table[:, 1]).astype(int), 0, len(axis) - 1)
    width = np.maximum(0.0, axis[np.minimum(e + 1, len(axis) - 1)] - axis[np.maximum(b - 1, 0)])
    slack = width / np.maximum(1, np.minimum(e + 1, len(axis) - 1) - np.maximum(b - 1, 0)) / 2
    lo = axis[b] - slack
    hi = axis[e] + slack
    for image_idx in range(matrix.shape[1]):
        signal = np.nan_to_num(matrix[:, image_idx], nan=0.0, posinf=0.0, neginf=0.0)
        local_table, local_mzs, *_ = detect_peaks_with_qc(
            signal, axis, peak_ranges, numpeaks_per_range, **processing,
        )
        # Peak tables are sorted by m/z. Only the neighbouring master centroids
        # need be considered; this avoids an O(local_peaks * master_peaks)
        # array scan for each image in a large batch.
        for local_mz in np.asarray(local_mzs, dtype=np.float64):
            insertion = int(np.searchsorted(mzs, local_mz, side="left"))
            neighbors = (insertion - 1, insertion)
            eligible = [i for i in neighbors if 0 <= i < mzs.size and lo[i] <= local_mz <= hi[i]]
            if eligible:
                best = min(eligible, key=lambda i: abs(float(mzs[i] - local_mz)))
                supporters[best].add(image_idx)
    stats = []
    for image_ids in supporters:
        stats.append({"source_images": sorted(image_ids), "image_support": len(image_ids),
                      "source_evidence": "independently_detected_in_aligned_image_sumspectrum"})
    return attach_source_images(stats, input_paths, spectrum_names)


def peak_source_details(stat: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return saved source details without inventing filenames for old tables."""
    raw = stat.get("source_image_details", [])
    if isinstance(raw, list) and raw:
        return [dict(item) for item in raw if isinstance(item, dict)]
    names = stat.get("source_image_names", [])
    paths = stat.get("source_image_paths", [])
    indices = stat.get("source_images", [])
    if isinstance(names, list) and names:
        return [{"name": str(name),
                 "path": str(paths[i]) if isinstance(paths, list) and i < len(paths) else "",
                 "image_index": indices[i] if isinstance(indices, list) and i < len(indices) else None}
                for i, name in enumerate(names)]
    return []
