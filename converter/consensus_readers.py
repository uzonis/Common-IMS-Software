from __future__ import annotations

"""Spatial-consensus extraction for public/non-vendor reader backends.

The V3 reader retains its isolated multiprocessing/watchdog path.  imzML,
canonical HDF5 uses this reader-neutral implementation.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import threading

import numpy as np

from .alignment import alignment_counts, apply_alignment_operations, validate_mass_axis
from .count_storage import add_uint64_counts, sum_uint64
from .data_sources import open_data_source
from .models import ConversionCancelled
from .layer_selection import parse_layer_selection
from .peak_detection import detect_peaks_with_qc
from .peak_preprocessing import fractional_index_to_mz
from .roi import generate_grid_regions, read_roi_file, _iter_region_coordinates


def _candidate_rows(
    spectrum: np.ndarray,
    mass_axis: np.ndarray,
    peak_ranges,
    numpeaks_per_range: int,
    peak_processing: Dict[str, Any],
    region_name: str,
) -> List[Dict[str, Any]]:
    table, _mzs, _ranges, stats, _smoothed, _meta = detect_peaks_with_qc(
        spectrum,
        mass_axis,
        peak_ranges,
        numpeaks_per_range,
        **dict(peak_processing or {}),
    )
    rows: List[Dict[str, Any]] = []
    for row_index, row in enumerate(table):
        stat = stats[row_index] if row_index < len(stats) else {}
        begin = max(0, min(int(round(row[0])), mass_axis.size - 1))
        end = max(0, min(int(round(row[1])), mass_axis.size - 1))
        centroid = max(0, min(int(round(row[3])), mass_axis.size - 1))
        accurate = max(0.0, min(float(row[5]), float(mass_axis.size - 1)))
        rows.append({
            "region_name": region_name,
            "begin_index": begin,
            "end_index": end,
            "centroid_index": centroid,
            "accurate_centroid_index": accurate,
            "centroid_mz": float(mass_axis[centroid]),
            "accurate_centroid_mz": fractional_index_to_mz(mass_axis, accurate),
            "begin_mz": float(mass_axis[begin]),
            "end_mz": float(mass_axis[end]),
            "area": float(row[4]),
            "width_bins": int(end - begin + 1),
            "peak_height": stat.get("peak_height"),
            "noise_sigma": stat.get("noise_sigma"),
            "snr": stat.get("snr"),
            "range_index": int(stat.get("range_index", 0)),
            "range_min_mz": stat.get("range_min_mz"),
            "range_max_mz": stat.get("range_max_mz"),
            "decimal_fraction": stat.get("decimal_fraction"),
        })
    return rows


def _tic_normalize(values: np.ndarray) -> Tuple[np.ndarray, float, bool]:
    spectrum = np.nan_to_num(np.asarray(np.ma.filled(values, 0), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tic = float(np.sum(spectrum, dtype=np.float64))
    if not np.isfinite(tic) or tic <= 0:
        return np.zeros(spectrum.size, dtype=np.float32), tic, False
    return (spectrum / tic).astype(np.float32), tic, True


def extract_generic_spatial_peak_candidates(
    source_paths: List[str],
    reference_mass_axis: np.ndarray,
    final_i0: int,
    final_i1: int,
    operations_by_spec: List[List[Dict[str, Any]]],
    *,
    selected_layer_index: int,
    export_all_layers: bool,
    mode: str,
    layer_selection_expression: str = "",
    peak_ranges,
    numpeaks_per_range: int,
    grid_size_pixels: int,
    roi_files_by_source: Optional[Dict[str, str]],
    use_alignment: bool,
    roi_coordinate_base: int,
    peak_processing: Dict[str, Any],
    centroid_tolerance_mz: float = 0.001,
    alignment_reference_axis: Optional[np.ndarray] = None,
    review_spectrum_sum: Optional[np.ndarray] = None,
    cancel_event: Optional[threading.Event] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int, int, int, str, str, int, int], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract and independently peak-pick grid/ROI spectra from generic readers."""
    def log(message: str) -> None:
        if log_callback:
            log_callback(message)

    reference = validate_mass_axis(reference_mass_axis, name="reference mass axis", min_points=2)
    final_i0 = max(0, min(int(final_i0), reference.size))
    final_i1 = max(final_i0, min(int(final_i1), reference.size))
    final_axis = reference[final_i0:final_i1]
    if final_axis.size < 2:
        raise ValueError("Spatial consensus has no usable final m/z interval.")

    all_candidates: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {
        "source_mode": mode,
        "backend": "reader-neutral",
        "use_alignment": bool(use_alignment),
        "grid_size_pixels": int(grid_size_pixels),
        "roi_coordinate_base": int(roi_coordinate_base),
        "files": [],
        "regions_processed": 0,
        "valid_regions": 0,
        "pixels_read": 0,
        "pixels_failed": 0,
        "local_candidate_count": 0,
    }
    roi_files_by_source = roi_files_by_source or {}

    for source_index, source_path in enumerate(source_paths):
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Spatial-consensus extraction cancelled.")
        with open_data_source(source_path, centroid_tolerance_mz=centroid_tolerance_mz) as reader:
            from .bin_alignment import bind_profile_reader
            bind_profile_reader(reader,alignment_reference_axis if alignment_reference_axis is not None else reference)
            info = reader.info
            if info.spectrum_representation != "profile":
                raise ValueError(
                    f"Spatial peak detection requires profile spectra; {Path(source_path).name} is centroided."
                )
            operations = (
                operations_by_spec[source_index]
                if use_alignment and source_index < len(operations_by_spec)
                else []
            )
            if mode == "spatial_consensus_grid":
                base_regions = generate_grid_regions(
                    info.xpixels, info.ypixels, grid_size_pixels
                )
                expression = str(layer_selection_expression or ("all" if export_all_layers else str(int(selected_layer_index) + 1)))
                layers = parse_layer_selection(expression, int(info.layers))
                tasks = [
                    (layer, dict(region), f"{region['name']}_z{layer + 1}")
                    for layer in layers
                    for region in base_regions
                ]
                roi_path = None
            else:
                roi_value = roi_files_by_source.get(source_path) or roi_files_by_source.get(
                    str(Path(source_path))
                )
                if not roi_value:
                    raise ValueError(f"No ROI file assigned for {Path(source_path).name}.")
                roi_paths = [str(roi_value)] if isinstance(roi_value, str) else [str(v) for v in roi_value]
                tasks = []
                for roi_number, roi_path in enumerate(roi_paths, start=1):
                    regions = read_roi_file(roi_path, coordinate_base=roi_coordinate_base, shape=(info.xpixels, info.ypixels, info.layers))
                    for region in regions:
                        item = dict(region)
                        base_name = str(item.get("name", "ROI"))
                        item["name"] = f"roi{roi_number}_{base_name}"
                        tasks.append((None, item, item["name"]))
                roi_path = roi_paths

            file_metadata = {
                "source_path": source_path,
                "source_format": info.format_name,
                "roi_file": roi_path,
                "regions_requested": len(tasks),
                "regions_processed": 0,
                "valid_regions": 0,
                "local_candidate_count": 0,
                "pixels_read": 0,
                "pixels_failed": 0,
            }
            log(
                f"Extracting {len(tasks)} regional spectrum/spectra from {Path(source_path).name} "
                f"with the {info.format_name} reader."
            )

            # Cache one layer matrix at a time. This avoids repeatedly parsing an
            # imzML/HDF5 source for adjacent grid tiles.
            layer_cache: Dict[int, np.ndarray] = {}
            for task_index, (grid_layer, region, region_name) in enumerate(tasks):
                if cancel_event is not None and cancel_event.is_set():
                    raise ConversionCancelled("Spatial-consensus extraction cancelled.")
                pixels_failed = 0
                pixels_used = 0
                count_mode = bool(use_alignment and operations)
                region_sum = np.zeros(reference.size, dtype=np.uint64 if count_mode else np.float64)

                if grid_layer is not None:
                    layer = int(grid_layer)
                    if layer not in layer_cache:
                        layer_cache.clear()
                        layer_cache[layer] = reader.read_layer_matrix(
                            layer,
                            target_mz=reference,
                            centroid_tolerance_mz=centroid_tolerance_mz,
                        )
                    matrix = layer_cache[layer]
                    x0, y0, x1, y1 = [int(v) for v in region["bounds"]]
                    cube = matrix.reshape(info.ypixels, info.xpixels, matrix.shape[1])
                    selected = cube[y0:y1, x0:x1]
                    pixels_used = int(selected.shape[0] * selected.shape[1])
                    if count_mode:
                        selected_counts = alignment_counts(selected.reshape(-1, reference.size)).filled(0)
                        region_sum = sum_uint64(selected_counts, axis=0)
                    else:
                        region_sum = np.sum(selected, axis=(0, 1), dtype=np.float64)
                else:
                    # XYZ ROI coordinates may span multiple source layers.
                    by_layer: Dict[int, List[Tuple[int, int]]] = {}
                    selected_layers = parse_layer_selection(
                        str(layer_selection_expression or ("all" if export_all_layers else str(int(selected_layer_index) + 1))),
                        int(info.layers),
                    )
                    selected_layer_set = set(selected_layers)
                    for x, y, z in _iter_region_coordinates(region):
                        layer = int(z) if z is not None else int(selected_layers[0])
                        if not (0 <= x < info.xpixels and 0 <= y < info.ypixels and 0 <= layer < info.layers) or layer not in selected_layer_set:
                            pixels_failed += 1
                            continue
                        by_layer.setdefault(layer, []).append((x, y))
                    for layer, coordinates in by_layer.items():
                        matrix = reader.read_layer_matrix(
                            layer,
                            target_mz=reference,
                            centroid_tolerance_mz=centroid_tolerance_mz,
                        )
                        indices = np.asarray(
                            [y * info.xpixels + x for x, y in coordinates], dtype=np.int64
                        )
                        if count_mode:
                            add_uint64_counts(region_sum, sum_uint64(alignment_counts(matrix[indices]).filled(0), axis=0))
                        else:
                            region_sum += np.sum(matrix[indices], axis=0, dtype=np.float64)
                        pixels_used += int(indices.size)

                if use_alignment and operations:
                    region_sum = apply_alignment_operations(region_sum, reference, operations)
                final = region_sum[final_i0:final_i1]
                normalized, tic, valid = _tic_normalize(final)
                local_candidates: List[Dict[str, Any]] = []
                if valid:
                    local_candidates = _candidate_rows(
                        normalized,
                        final_axis,
                        peak_ranges,
                        numpeaks_per_range,
                        peak_processing,
                        region_name,
                    )
                    if review_spectrum_sum is not None:
                        review_spectrum_sum += normalized
                    metadata["valid_regions"] += 1
                    file_metadata["valid_regions"] += 1
                for candidate in local_candidates:
                    candidate.update({
                        "image_index": int(source_index),
                        "image_name": Path(source_path).stem,
                        "meta_path": source_path,
                        "region_name": region_name,
                        "region_uid": f"{source_index}:{region_name}",
                    })
                    all_candidates.append(candidate)

                metadata["regions_processed"] += 1
                metadata["pixels_read"] += pixels_used
                metadata["pixels_failed"] += pixels_failed
                metadata["local_candidate_count"] += len(local_candidates)
                file_metadata["regions_processed"] += 1
                file_metadata["pixels_read"] += pixels_used
                file_metadata["pixels_failed"] += pixels_failed
                file_metadata["local_candidate_count"] += len(local_candidates)
                if progress_callback:
                    progress_callback(
                        source_index + 1,
                        len(source_paths),
                        task_index + 1,
                        len(tasks),
                        Path(source_path).name,
                        region_name,
                        len(local_candidates),
                        len(all_candidates),
                    )
            metadata["files"].append(file_metadata)

    if metadata["valid_regions"] == 0:
        raise ValueError("No valid regional spectra were extracted.")
    if not all_candidates:
        raise ValueError("No local peaks were detected in the sampled regions.")
    return all_candidates, metadata


def extract_first_generic_region_spectrum_for_plan(plan, grid_region_index: Optional[int] = None) -> Dict[str, Any]:
    """Extract one representative raw regional spectrum for detector tuning."""
    if not plan.meta_paths:
        raise ValueError("No input files are selected.")
    source_path = plan.meta_paths[0]
    with open_data_source(
        source_path,
        centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
    ) as reader:
        info = reader.info
        if info.spectrum_representation != "profile":
            raise ValueError("Detector tuning is only available for profile spectra.")
        reference = validate_mass_axis(plan.reference_mass, name="reference mass axis", min_points=2)
        operations = plan.operations_by_spec[0] if plan.peak.sampled_use_alignment else []
        count_mode = bool(operations)
        mode = str(plan.peak.master_table_mode)
        if mode == "spatial_consensus_grid":
            regions = generate_grid_regions(
                info.xpixels, info.ypixels, plan.peak.sampled_grid_size_pixels
            )
            if not regions:
                raise ValueError("The image produced no grid regions.")
            region_index = 0 if grid_region_index is None else int(grid_region_index)
            if not (0 <= region_index < len(regions)):
                raise ValueError(f"Grid region {region_index + 1} is outside 1-{len(regions)}.")
            region = regions[region_index]
            layer = int(parse_layer_selection(plan.export.layer_selection_expression, int(info.layers))[0])
            matrix = reader.read_layer_matrix(
                layer,
                target_mz=reference,
                centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
            )
            x0, y0, x1, y1 = [int(v) for v in region["bounds"]]
            cube = matrix.reshape(info.ypixels, info.xpixels, matrix.shape[1])
            selection = cube[y0:y1, x0:x1]
            if count_mode:
                spectrum = sum_uint64(alignment_counts(selection.reshape(-1, reference.size)).filled(0), axis=0)
            else:
                spectrum = np.sum(selection, axis=(0, 1), dtype=np.float64)
            label = f"{Path(source_path).name} / {region['name']} / layer {layer + 1}"
            pixels_used = (x1 - x0) * (y1 - y0)
        elif mode == "spatial_consensus_roi":
            roi_value = (plan.peak.roi_files_by_meta or {}).get(source_path)
            if not roi_value:
                raise ValueError(f"No ROI file assigned for {Path(source_path).name}.")
            roi_paths = [str(roi_value)] if isinstance(roi_value, str) else [str(v) for v in roi_value]
            roi_path = roi_paths[0]
            regions = read_roi_file(roi_path, coordinate_base=plan.peak.roi_coordinate_base, shape=(info.xpixels, info.ypixels, info.layers))
            if not regions:
                raise ValueError("The ROI file contains no valid XYZ coordinates.")
            region = regions[0]
            spectrum = np.zeros(reference.size, dtype=np.uint64 if count_mode else np.float64)
            pixels_used = 0
            by_layer: Dict[int, List[Tuple[int, int]]] = {}
            for x, y, z in _iter_region_coordinates(region):
                layer = int(z) if z is not None else int(plan.export.layer_index)
                if 0 <= x < info.xpixels and 0 <= y < info.ypixels and 0 <= layer < info.layers:
                    by_layer.setdefault(layer, []).append((x, y))
            for layer, coordinates in by_layer.items():
                matrix = reader.read_layer_matrix(
                    layer,
                    target_mz=reference,
                    centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
                )
                indices = [y * info.xpixels + x for x, y in coordinates]
                if count_mode:
                    add_uint64_counts(spectrum, sum_uint64(alignment_counts(matrix[indices]).filled(0), axis=0))
                else:
                    spectrum += np.sum(matrix[indices], axis=0, dtype=np.float64)
                pixels_used += len(indices)
            label = f"{Path(source_path).name} / {region.get('name', 'ROI')}"
        else:
            spectrum = np.asarray(info.sumspectrum)
            source_axis = np.asarray(info.mz_axis, dtype=np.float64)
            if source_axis.size != reference.size or not np.allclose(source_axis, reference):
                spectrum = np.interp(reference, source_axis, spectrum, left=0.0, right=0.0)
            label = f"{Path(source_path).name} / total spectrum"
            pixels_used = info.n_pixels_per_layer * info.layers

        if count_mode:
            spectrum = apply_alignment_operations(alignment_counts(spectrum), reference, operations)
        final = spectrum[plan.final_i0:plan.final_i1]
        normalized, tic, valid = _tic_normalize(final)
        if not valid:
            raise ValueError("The representative spectrum has zero or invalid total intensity.")
        return {
            "mass_axis": reference[plan.final_i0:plan.final_i1].astype(np.float64),
            "raw_spectrum": normalized.astype(np.float64),
            "source_label": label,
            "metadata": {"pixels_used": int(pixels_used), "tic_before_normalization": tic},
        }
