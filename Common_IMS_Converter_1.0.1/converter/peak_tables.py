from __future__ import annotations
"""Spatial-consensus construction and reusable master-peak table I/O."""
import os, csv, json, math
from bisect import bisect_left
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
from .settings import SCRIPT_VERSION
from .alignment import validate_mass_axis
from .peak_preprocessing import fractional_index_to_mz, fractional_index_to_mz_validated, mz_decimal_fraction
from .utils import array_sha256, make_json_safe, read_csv_or_xlsx_table, _find_column
from .peak_provenance import peak_source_details

def spatial_candidate_key(candidate):
    """Identify a region's detection on the common axis across reclustering."""
    image = int(candidate.get("image_index", -1))
    region = candidate.get("region_uid") or (image, str(candidate.get("region_name", "region")))
    if isinstance(region, list):
        region = tuple(region)
    center = candidate.get("centroid_index", candidate.get("accurate_centroid_index"))
    return (int(candidate.get("range_index", -1)), image, str(region), int(round(float(center))))


def _finalize_consensus_windows(table, clusters, axis):
    """Keep ordered centroid bins and give each shared bin to one window."""
    order = np.argsort(table[:, 5], kind="stable")
    retained = []
    center_bins = []
    unresolved = []

    def support(index):
        cluster = clusters[index]
        return cluster["image_support"], cluster["region_support"], cluster["median_local_area"]

    for index in order:
        # Two windows cannot both contain the same centroid bin and be disjoint.
        # Keep the stronger detection if the centers cannot be ordered.
        center = int(table[index, 3])
        position = bisect_left(center_bins, center)
        if retained and table[retained[-1], 5] == table[index, 5]:
            position = min(position, len(retained) - 1)
        conflicts = retained[position:]
        if conflicts and support(index) <= max(map(support, conflicts)):
            unresolved.append(index)
            continue
        unresolved.extend(conflicts)
        retained[position:] = [index]
        center_bins[position:] = [center]

    table = table[retained]
    # Measure overlaps before trimming, so a cut on one side of a peak
    # does not move the midpoint of its overlap with the next peak.
    overlap_begin = np.maximum(table[:-1, 0], table[1:, 0])
    overlap_end = np.minimum(table[:-1, 1], table[1:, 1])
    for index in np.flatnonzero(overlap_begin <= overlap_end):
        left, right = table[index:index + 2]
        midpoint = math.floor((overlap_begin[index] + overlap_end[index]) / 2)
        split = max(left[3], min(midpoint, right[3] - 1))
        left[1] = min(left[1], split)
        right[0] = max(right[0], split + 1)

    table[:, 2] = np.rint((table[:, 0] + table[:, 1]) / 2)
    mzs = np.asarray([fractional_index_to_mz_validated(axis, row[5]) for row in table], dtype=np.float64)
    selected = [clusters[index] for index in retained]
    for index, (row, cluster, mz) in enumerate(zip(table, selected, mzs, strict=True)):
        begin, end = int(row[0]), int(row[1])
        cluster.update(peak_index=index, mz=float(mz), begin_index=begin, end_index=end,
                       begin_mz=float(axis[begin]), end_mz=float(axis[end]))
    rejected = [
        {**clusters[index], "reason": "consensus centroids cannot be assigned distinct ordered windows"}
        for index in unresolved
    ]
    return table, mzs, selected, rejected


def build_spatial_consensus_master_peak_table(
    candidates: List[Dict[str, Any]],
    mass_axis: np.ndarray,
    *,
    tolerance_mz: float = 0.02,
    min_region_support: int = 2,
    min_image_support: int = 1,
    peak_range_settings: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build a master table from independently detected local-region peaks.

    Candidates are clustered directly by accurate centroid m/z. A new candidate
    joins the current cluster only when it remains within ``tolerance_mz`` of the
    current cluster's robust median m/z. This keeps the tolerance physically
    interpretable and independent of local mass-axis bin spacing.
    Neighboring accepted peaks use disjoint integration windows.
    """
    axis = validate_mass_axis(mass_axis, name="spatial-consensus mass axis", min_points=2)

    # Cluster independently within each configured mass range when per-range
    # consensus settings are available.
    if peak_range_settings:
        all_tables: List[np.ndarray] = []
        all_meta: List[Dict[str, Any]] = []
        range_summaries: List[Dict[str, Any]] = []
        rejected_clusters = []
        for range_index, cfg in enumerate(peak_range_settings):
            subset = [c for c in (candidates or []) if int(c.get("range_index", -1)) == int(range_index)]
            if not subset:
                range_summaries.append({**dict(cfg), "range_index": int(range_index), "candidate_count": 0, "accepted_peak_count": 0})
                continue
            sub_table, sub_meta = _cluster_spatial_candidates(
                subset, axis,
                tolerance_mz=float(cfg.get("consensus_tolerance_mz", tolerance_mz)),
                min_region_support=int(cfg.get("consensus_min_region_support", min_region_support)),
                min_image_support=int(cfg.get("consensus_min_image_support", min_image_support)),
            )
            for item in sub_meta.get("clusters", []):
                item["range_index"] = int(range_index)
                item["range_min_mz"] = float(cfg.get("mass_min", np.nan))
                item["range_max_mz"] = float(cfg.get("mass_max", np.nan))
            if sub_table.size:
                all_tables.append(sub_table)
                all_meta.extend(sub_meta.get("clusters", []))
            rejected_clusters.extend(
                dict(item, range_index=range_index) for item in sub_meta["rejected_clusters"]
            )
            range_summaries.append({
                **dict(cfg),
                "range_index": int(range_index),
                "candidate_count": int(len(subset)),
                "accepted_peak_count": int(sub_table.shape[0]),
                "rejected_cluster_count": int(sub_meta.get("rejected_cluster_count", 0)),
            })
        table = np.vstack(all_tables) if all_tables else np.empty((0, 6), dtype=np.float64)
        table, mzs, all_meta, unresolved = _finalize_consensus_windows(table, all_meta, axis)
        for item in unresolved:
            summary = range_summaries[item["range_index"]]
            summary["accepted_peak_count"] -= 1
            summary["rejected_cluster_count"] += 1
        rejected_clusters.extend(unresolved)
        return table, mzs, {
            "algorithm": "spatial_consensus_per_mass_range",
            "accepted_peak_count": int(table.shape[0]),
            "candidate_count": int(len(candidates or [])),
            "ranges": range_summaries,
            "clusters": all_meta,
            "rejected_cluster_count": len(rejected_clusters),
            "rejected_clusters": rejected_clusters,
        }

    table, metadata = _cluster_spatial_candidates(
        candidates, axis, tolerance_mz=tolerance_mz,
        min_region_support=min_region_support, min_image_support=min_image_support,
    )
    table, mzs, clusters, unresolved = _finalize_consensus_windows(table, metadata["clusters"], axis)
    metadata["clusters"] = clusters
    metadata["accepted_peak_count"] = len(table)
    metadata["rejected_clusters"].extend(unresolved)
    metadata["rejected_cluster_count"] = len(metadata["rejected_clusters"])
    return table, mzs, metadata


def _cluster_spatial_candidates(candidates, axis, *, tolerance_mz, min_region_support, min_image_support):
    tol = max(0.0, float(tolerance_mz))
    min_regions = max(1, int(min_region_support))
    min_images = max(1, int(min_image_support))

    cleaned: List[Dict[str, Any]] = []
    # Remove duplicate detections of the same centroid within one source region,
    # which can arise from overlapping configured peak-detection ranges.
    best_by_region_centroid: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    for candidate in candidates or []:
        try:
            accurate_idx = float(candidate.get("accurate_centroid_index", candidate.get("centroid_index")))
            centroid_idx = int(round(float(candidate.get("centroid_index", accurate_idx))))
            if not np.isfinite(accurate_idx) or accurate_idx < 0 or accurate_idx > axis.size - 1:
                continue
            key = spatial_candidate_key(candidate)[1:]
            area = float(candidate.get("area", 0.0) or 0.0)
            previous = best_by_region_centroid.get(key)
            if previous is None or area > float(previous.get("area", 0.0) or 0.0):
                row = dict(candidate)
                row["accurate_centroid_index"] = accurate_idx
                row["centroid_index"] = centroid_idx
                best_by_region_centroid[key] = row
        except Exception:
            continue
    cleaned = list(best_by_region_centroid.values())
    cleaned.sort(key=lambda item: float(item["accurate_centroid_index"]))

    raw_clusters: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_mzs: List[float] = []
    for candidate in cleaned:
        candidate_mz_value = candidate.get("accurate_centroid_mz")
        candidate_mz = float(
            candidate_mz_value
            if candidate_mz_value is not None
            else fractional_index_to_mz_validated(axis, candidate["accurate_centroid_index"])
        )
        if not current:
            current = [candidate]
            current_mzs = [candidate_mz]
            continue
        # Candidates arrive in ascending m/z order. Therefore the median of the
        # current cluster can be read directly from the already-sorted list instead
        # of rebuilding an array and calling np.median for every candidate.
        m = len(current_mzs)
        if m % 2:
            center_mz = current_mzs[m // 2]
        else:
            center_mz = 0.5 * (current_mzs[m // 2 - 1] + current_mzs[m // 2])
        if abs(candidate_mz - center_mz) <= tol:
            current.append(candidate)
            current_mzs.append(candidate_mz)
        else:
            raw_clusters.append(current)
            current = [candidate]
            current_mzs = [candidate_mz]
    if current:
        raw_clusters.append(current)

    table_rows: List[List[float]] = []
    cluster_metadata: List[Dict[str, Any]] = []
    rejected_clusters: List[Dict[str, Any]] = []

    for cluster_index, cluster in enumerate(raw_clusters):
        region_ids = {
            (int(item.get("image_index", -1)), str(item.get("region_name", "region")))
            for item in cluster
        }
        image_ids = {int(item.get("image_index", -1)) for item in cluster}
        region_support = len(region_ids)
        image_support = len(image_ids)
        values = np.asarray([float(item["accurate_centroid_index"]) for item in cluster], dtype=np.float64)
        center_bins = np.asarray([
            int(round(float(item.get("centroid_index", item["accurate_centroid_index"]))))
            for item in cluster
        ], dtype=np.int64)
        areas = np.asarray([max(0.0, float(item.get("area", 0.0) or 0.0)) for item in cluster], dtype=np.float64)
        mz_values = np.asarray([
            float(item["accurate_centroid_mz"])
            if item.get("accurate_centroid_mz") is not None
            else fractional_index_to_mz_validated(axis, item["accurate_centroid_index"])
            for item in cluster
        ], dtype=np.float64)

        if region_support < min_regions or image_support < min_images:
            rejected_clusters.append({
                "candidate_count": int(len(cluster)),
                "region_support": int(region_support),
                "image_support": int(image_support),
                "median_mz": float(np.median(mz_values)),
                "reason": "insufficient spatial support",
            })
            continue

        # A consensus peak is the arithmetic average of the contributing local
        # start, centre and end bins. This gives every region equal influence and
        # exactly implements the unique-peak definition exposed in the GUI.
        # Preserve equal regional votes, averaging physical m/z rather than bin
        # coordinates; the two are different on a nonlinear calibration axis.
        accurate_mz = float(mz_values[0]+np.mean(mz_values-mz_values[0]))
        accurate_idx = float(np.interp(accurate_mz,axis,np.arange(axis.size,dtype=np.float64)))
        # The discrete centre bin follows the user's consensus definition exactly:
        # average the contributing local centre bins with equal weight. The
        # fractional centre is retained separately for the most precise m/z value.
        centroid_idx = int(round(float(np.mean(center_bins)))) if center_bins.size else int(round(accurate_idx))
        centroid_idx = max(0, min(centroid_idx, axis.size - 1))
        begins = np.asarray([int(item.get("begin_index", centroid_idx)) for item in cluster], dtype=np.int64)
        ends = np.asarray([int(item.get("end_index", centroid_idx)) for item in cluster], dtype=np.int64)
        begin_idx = int(round(float(np.mean(begins)))) if begins.size else centroid_idx
        end_idx = int(round(float(np.mean(ends)))) if ends.size else centroid_idx
        begin_idx = max(0, min(begin_idx, centroid_idx))
        end_idx = min(axis.size - 1, max(end_idx, centroid_idx))
        midpoint = int(round((begin_idx + end_idx) / 2.0))
        representative_area = float(np.median(areas)) if areas.size else 0.0
        mz = fractional_index_to_mz_validated(axis, accurate_idx)

        table_rows.append([
            float(begin_idx),
            float(end_idx),
            float(midpoint),
            float(centroid_idx),
            representative_area,
            float(accurate_idx),
        ])
        cluster_metadata.append({
            "peak_index": int(len(table_rows) - 1),
            "candidate_count": int(len(cluster)),
            "candidate_keys": [spatial_candidate_key(item) for item in cluster],
            "region_support": int(region_support),
            "image_support": int(image_support),
            "accurate_centroid_index": float(accurate_idx),
            "centroid_index": int(centroid_idx),
            "mz": float(mz),
            "mz_median": float(np.median(mz_values)),
            "mz_std": float(np.std(mz_values)) if mz_values.size > 1 else 0.0,
            "mz_min": float(np.min(mz_values)),
            "mz_max": float(np.max(mz_values)),
            "begin_index": int(begin_idx),
            "end_index": int(end_idx),
            "begin_mz": float(axis[begin_idx]),
            "end_mz": float(axis[end_idx]),
            "median_local_area": representative_area,
            "max_local_area": float(np.max(areas)) if areas.size else 0.0,
            "median_snr": float(np.median([float(item["snr"]) for item in cluster if item.get("snr") is not None])) if any(item.get("snr") is not None for item in cluster) else None,
            "max_snr": float(np.max([float(item["snr"]) for item in cluster if item.get("snr") is not None])) if any(item.get("snr") is not None for item in cluster) else None,
            "median_width_bins": float(np.median(ends - begins + 1)) if begins.size else 1.0,
            "consensus_bin_method": "arithmetic_mean_start_center_end",
            "source_regions": sorted(f"{i}:{r}" for i, r in region_ids),
            "source_images": sorted(int(v) for v in image_ids),
        })

    metadata = {
        "algorithm": "spatial_consensus_reference_axis_mean_boundary_clustering",
        "candidate_count": int(len(cleaned)),
        "raw_cluster_count": int(len(raw_clusters)),
        "accepted_peak_count": len(table_rows),
        "rejected_cluster_count": int(len(rejected_clusters)),
        "tolerance_mz": float(tol),
        "minimum_region_support": int(min_regions),
        "minimum_image_support": int(min_images),
        "clusters": cluster_metadata,
        "rejected_clusters": rejected_clusters,
    }
    return np.asarray(table_rows, dtype=np.float64).reshape(-1, 6), metadata

def export_master_peak_table_to_file(
    path: str,
    peaktable: np.ndarray,
    master_mzs: np.ndarray,
    mass_axis: np.ndarray,
    source_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export a reusable master peak table to CSV or XLSX.

    The exported index columns are zero-based and are accompanied by m/z boundary
    columns plus a complete mass-axis SHA-256 fingerprint. Files produced here are
    directly accepted by ``import_master_peak_table_from_file``.
    """
    table = np.asarray(peaktable, dtype=np.float64)
    mzs = np.asarray(master_mzs, dtype=np.float64)
    axis = validate_mass_axis(mass_axis, name="exported master-table mass axis", min_points=2)
    if table.ndim != 2 or table.shape[1] < 6:
        raise ValueError("Master peak table must have at least six columns.")
    if table.shape[0] != mzs.size:
        raise ValueError("Master peak table and m/z array length mismatch.")

    consensus_block = (source_metadata or {}).get("consensus") or {}
    cluster_meta = consensus_block.get("clusters")
    if cluster_meta is None:
        cluster_meta = (source_metadata or {}).get("clusters")
    if not cluster_meta:
        cluster_meta = (source_metadata or {}).get("peak_stats", [])
    rows: List[Dict[str, Any]] = []
    axis_hash = array_sha256(axis)
    for i, row in enumerate(table):
        b = max(0, min(int(round(row[0])), axis.size - 1))
        e = max(0, min(int(round(row[1])), axis.size - 1))
        c = max(0, min(int(round(row[3])), axis.size - 1))
        meta = cluster_meta[i] if isinstance(cluster_meta, list) and i < len(cluster_meta) else {}
        rows.append({
            "peak_id": int(i + 1),
            "begin": int(b),
            "end": int(e),
            "midpoint": int(round(row[2])),
            "centroid": int(c),
            "accurate_centroid_index": float(row[5]),
            "mz": float(mzs[i]),
            "decimal_fraction": float(mz_decimal_fraction(mzs[i])),
            "begin_mz": float(axis[b]),
            "end_mz": float(axis[e]),
            "area": float(row[4]),
            "region_support": meta.get("region_support"),
            "image_support": meta.get("image_support"),
            "candidate_count": meta.get("candidate_count"),
            "mz_std": meta.get("mz_std"),
            "mz_min": meta.get("mz_min"),
            "mz_max": meta.get("mz_max"),
            "median_width_bins": meta.get("median_width_bins"),
            "median_snr": meta.get("median_snr", meta.get("snr")),
            "max_snr": meta.get("max_snr", meta.get("snr")),
            "peak_height": meta.get("peak_height"),
            "noise_sigma": meta.get("noise_sigma"),
            "source_image_names": json.dumps(meta.get("source_image_names", []), ensure_ascii=False),
            "source_image_paths": json.dumps(meta.get("source_image_paths", []), ensure_ascii=False),
            "source_image_details": json.dumps(peak_source_details(meta), ensure_ascii=False),
            "source_evidence": meta.get("source_evidence", ""),
            "mass_axis_sha256_float64_le": axis_hash,
            "index_base": 0,
            "script_version": SCRIPT_VERSION,
        })

    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Master peak-table export requires pandas/openpyxl. Install with: pip install pandas openpyxl") from exc
    df = pd.DataFrame(rows)
    for float32_col in ("mz", "decimal_fraction", "begin_mz", "end_mz"):
        if float32_col in df.columns:
            df[float32_col] = df[float32_col].astype(np.float32)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ext = output.suffix.lower()
    if ext == ".csv":
        df.to_csv(output, index=False)
    elif ext == ".xlsx":
        df.to_excel(output, index=False)
    else:
        raise ValueError("Final master peak table must be exported as .csv or .xlsx")
    return str(output)

def nearest_mass_index(mass_axis: np.ndarray, mz: float) -> int:
    axis = validate_mass_axis(mass_axis, name="imported-table mass axis", min_points=2)
    pos = int(np.searchsorted(axis, float(mz), side="left"))
    if pos <= 0:
        return 0
    if pos >= axis.size:
        return int(axis.size - 1)
    return pos - 1 if abs(axis[pos - 1] - mz) <= abs(axis[pos] - mz) else pos

def import_master_peak_table_from_file(
    path: str,
    mass_axis: np.ndarray,
    half_width_bins: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Create a strict zero-based master peak table from CSV/XLSX input."""
    axis = validate_mass_axis(mass_axis, name="imported-table mass axis", min_points=2)
    df = read_csv_or_xlsx_table(path)
    if df.empty:
        raise ValueError(f"Imported peak table is empty: {path}")

    cols = list(df.columns)
    begin_col = _find_column(cols, "begin", "start", "min_idx", "start_idx", "begin_idx")
    end_col = _find_column(cols, "end", "stop", "max_idx", "end_idx", "stop_idx")
    centroid_col = _find_column(cols, "centroid", "centroid_idx", "center_idx", "mid_idx")
    accurate_col = _find_column(cols, "accurate_centroid_index", "accurate_centroid_idx")
    mz_col = _find_column(cols, "mz", "m/z", "mass", "centroid_mz", "center_mz")
    begin_mz_col = _find_column(cols, "begin_mz", "start_mz", "min_mz")
    end_mz_col = _find_column(cols, "end_mz", "stop_mz", "max_mz")
    axis_hash_col = _find_column(cols, "mass_axis_sha256_float64_le")
    area_col = _find_column(cols, "area", "intensity", "height")
    details_col = _find_column(cols, "source_image_details")
    names_col = _find_column(cols, "source_image_names")
    paths_col = _find_column(cols, "source_image_paths")
    evidence_col = _find_column(cols, "source_evidence")

    def parsed_list(value):
        if isinstance(value, list):
            return value
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return []
        try:
            parsed = json.loads(str(value))
            return parsed if isinstance(parsed, list) else []
        except (TypeError, ValueError):
            return []

    def provenance_from_row(row):
        details = parsed_list(row[details_col]) if details_col is not None else []
        names = parsed_list(row[names_col]) if names_col is not None else []
        paths = parsed_list(row[paths_col]) if paths_col is not None else []
        if not details and names:
            details = [{"name": str(name), "path": str(paths[j]) if j < len(paths) else ""}
                       for j, name in enumerate(names)]
        details = [dict(item) for item in details if isinstance(item, dict)]
        return {
            "source_image_details": details,
            "source_image_names": [str(item.get("name", "")) for item in details],
            "source_image_paths": [str(item.get("path", "")) for item in details],
            "source_images": [int(item["image_index"]) for item in details
                              if item.get("image_index") is not None],
            "image_support": len(details),
            "source_evidence": str(row[evidence_col]) if evidence_col is not None
                               else "imported_table_provenance" if details else "unknown",
        }

    accepted = []
    accepted_stats = []
    rejected = []
    source_format = "index_columns" if begin_col is not None and end_col is not None else "mz_column"
    axis_min, axis_max = float(axis[0]), float(axis[-1])
    current_axis_hash = array_sha256(axis)
    imported_axis_hash = None
    if axis_hash_col is not None:
        for value in df[axis_hash_col].values:
            text = str(value).strip()
            if text and text.lower() not in {"nan", "none"}:
                imported_axis_hash = text
                break
    remap_index_table_by_mz = bool(
        source_format == "index_columns"
        and imported_axis_hash
        and imported_axis_hash != current_axis_hash
    )
    if remap_index_table_by_mz and not (begin_mz_col is not None and end_mz_col is not None and mz_col is not None):
        raise ValueError(
            "Imported peak table was created on a different mass axis and does not contain begin_mz/end_mz/mz columns for safe remapping."
        )

    if source_format == "index_columns":
        for row_number, (_, row) in enumerate(df.iterrows(), start=2):
            if remap_index_table_by_mz:
                try:
                    begin_mz = float(row[begin_mz_col])
                    end_mz = float(row[end_mz_col])
                    center_mz = float(row[mz_col])
                except Exception:
                    rejected.append({"row": row_number, "reason": "invalid begin_mz/end_mz/mz for axis remapping"})
                    continue
                if not all(np.isfinite(v) for v in (begin_mz, end_mz, center_mz)):
                    rejected.append({"row": row_number, "reason": "non-finite mass boundary for axis remapping"})
                    continue
                if end_mz < begin_mz:
                    begin_mz, end_mz = end_mz, begin_mz
                if end_mz < axis_min or begin_mz > axis_max or center_mz < axis_min or center_mz > axis_max:
                    rejected.append({"row": row_number, "reason": "peak mass range outside current export axis"})
                    continue
                b = int(np.searchsorted(axis, max(begin_mz, axis_min), side="left"))
                e = int(np.searchsorted(axis, min(end_mz, axis_max), side="right")) - 1
                b = max(0, min(b, axis.size - 1))
                e = max(b, min(e, axis.size - 1))
                c = nearest_mass_index(axis, center_mz)
                accurate_idx = float(np.interp(center_mz, axis, np.arange(axis.size, dtype=np.float64)))
            else:
                try:
                    b = int(round(float(row[begin_col])))
                    e = int(round(float(row[end_col])))
                except Exception:
                    rejected.append({"row": row_number, "reason": "invalid begin/end index"})
                    continue
                if e < b:
                    b, e = e, b
                if b < 0 or e >= axis.size:
                    rejected.append({
                        "row": row_number,
                        "reason": "index range outside zero-based mass axis",
                        "begin": b,
                        "end": e,
                    })
                    continue
                c = None
                accurate_idx = None

            if c is None and centroid_col is not None:
                try:
                    c = int(round(float(row[centroid_col])))
                except Exception:
                    rejected.append({"row": row_number, "reason": "invalid centroid index"})
                    continue
                if c < b or c > e:
                    rejected.append({"row": row_number, "reason": "centroid index outside begin/end range"})
                    continue
            elif c is None and mz_col is not None:
                try:
                    mz = float(row[mz_col])
                except Exception:
                    rejected.append({"row": row_number, "reason": "invalid centroid m/z"})
                    continue
                if not np.isfinite(mz) or mz < axis_min or mz > axis_max:
                    rejected.append({"row": row_number, "reason": "centroid m/z outside export axis", "mz": mz})
                    continue
                c = nearest_mass_index(axis, mz)
                if c < b or c > e:
                    rejected.append({"row": row_number, "reason": "centroid m/z maps outside begin/end range", "mz": mz})
                    continue
            elif c is None:
                c = int(round((b + e) / 2.0))

            if accurate_idx is None and accurate_col is not None:
                try:
                    candidate_accurate = float(row[accurate_col])
                    same_axis = imported_axis_hash == current_axis_hash
                    # A consensus midpoint split can move a window past its
                    # fractional centroid. Preserve that mass on the original axis.
                    if (b <= candidate_accurate <= e
                            or (same_axis and 0 <= candidate_accurate <= axis.size - 1)):
                        accurate_idx = candidate_accurate
                except Exception:
                    pass
            if accurate_idx is None:
                accurate_idx = float(c)
            try:
                area = float(row[area_col]) if area_col is not None else 0.0
            except Exception:
                area = 0.0
            accepted.append([b, e, int(round((b + e) / 2.0)), c, area, float(accurate_idx)])
            accepted_stats.append(provenance_from_row(row))
    else:
        if mz_col is None:
            numeric_cols = []
            for col in cols:
                converted = []
                for value in df[col].values:
                    try:
                        converted.append(float(value))
                    except Exception:
                        pass
                if converted:
                    numeric_cols.append(col)
            if not numeric_cols:
                raise ValueError("Could not find a numeric m/z column in the imported peak table.")
            mz_col = numeric_cols[0]

        half = max(0, int(half_width_bins))
        for row_number, (_, row) in enumerate(df.iterrows(), start=2):
            value = row[mz_col]
            try:
                mz = float(value)
            except Exception:
                rejected.append({"row": row_number, "reason": "invalid m/z value"})
                continue
            if not np.isfinite(mz) or mz < axis_min or mz > axis_max:
                rejected.append({"row": row_number, "reason": "m/z outside export axis", "mz": mz})
                continue
            c = nearest_mass_index(axis, mz)
            b = max(0, c - half)
            e = min(axis.size - 1, c + half)
            accepted.append([b, e, int(round((b + e) / 2.0)), c, 0.0, float(c)])
            accepted_stats.append(provenance_from_row(row))

    if not accepted:
        raise ValueError(
            f"No valid in-range peaks were found in imported table: {path}. "
            f"Rejected rows: {len(rejected)}"
        )

    table = np.asarray(accepted, dtype=np.float64)
    order = np.argsort(table[:, 3].astype(np.int64))
    table = table[order]
    accepted_stats = [accepted_stats[int(i)] for i in order]
    before_dedup = table.shape[0]
    _, unique_idx = np.unique(table[:, 3].astype(np.int64), return_index=True)
    unique_idx = np.sort(unique_idx)
    table = table[unique_idx]
    accepted_stats = [accepted_stats[int(i)] for i in unique_idx]
    mzs = np.asarray([fractional_index_to_mz_validated(axis, value) for value in table[:, 5]], dtype=np.float64)
    metadata = {
        "path": str(path),
        "source_format": "index_columns_remapped_by_mz" if remap_index_table_by_mz else source_format,
        "index_base": 0 if source_format == "index_columns" else None,
        "imported_mass_axis_sha256_float64_le": imported_axis_hash,
        "current_mass_axis_sha256_float64_le": current_axis_hash,
        "mass_axis_remapped_by_mz": bool(remap_index_table_by_mz),
        "num_peaks": int(len(mzs)),
        "peak_stats": accepted_stats,
        "accepted_rows_before_deduplication": int(before_dedup),
        "duplicate_centroid_rows_removed": int(before_dedup - len(mzs)),
        "rejected_row_count": int(len(rejected)),
        "rejected_rows_preview": rejected[:100],
        "half_width_bins_for_mz_only": int(half_width_bins),
        "columns": [str(c) for c in cols],
        "mass_axis_min": axis_min,
        "mass_axis_max": axis_max,
    }
    return table, mzs, metadata

def safe_mass_range_dataset_name(idx: int, rmin: float, rmax: float) -> str:
    """Return a stable HDF5 dataset name for one configured peak-detection mass range."""
    def fmt(v):
        return f"{float(v):.6f}".replace("-", "m").replace(".", "p")
    return f"range_{idx + 1:03d}_mz_{fmt(rmin)}_to_{fmt(rmax)}"


