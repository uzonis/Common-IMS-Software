from __future__ import annotations
from .bin_alignment import plan_reference_axis
"""Global peak table orchestration independent of the GUI."""
import threading
from dataclasses import replace
from .resource_scheduler import jobs_for_plan, run_image_waves
from typing import Optional, Dict, Any, Callable
import numpy as np
from .models import BatchExportPlan, ConversionCancelled
from .peak_config import peak_processing_kwargs, spatial_candidate_cache_key
from .peak_detection import detect_peaks_with_qc
from .peak_tables import build_spatial_consensus_master_peak_table, import_master_peak_table_from_file
from .peak_provenance import attach_source_images, match_individual_spectrum_peaks
from .region_workers import extract_spatial_peak_candidates
from .consensus_readers import extract_generic_spatial_peak_candidates

def finalize_generated_master_result(
    result: Dict[str, Any],
    plan: BatchExportPlan,
    *,
    cancel_event: Optional[threading.Event] = None,
    log_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Return the generated global peak table unchanged."""
    return result


def generate_per_file_master_tables_for_plan(
    plan: BatchExportPlan,
    *,
    cancel_event: Optional[threading.Event] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int, str, int], None]] = None,
) -> list[Dict[str, Any]]:
    """Generate one reviewable peak table for every profile input.

    The spectra are already aligned on ``plan.reference_mass``. Each table is
    generated before pixel conversion so the GUI can present all per-file tables
    for inspection and then pass the exact reviewed result to conversion.
    """
    if not plan.peak.enabled:
        return []
    mode = str(plan.peak.master_table_mode)
    allowed = ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi")
    if mode not in allowed:
        raise ValueError("Per-file peak tables require a per-file global-table mode.")
    matrix = np.asarray(
        plan.aligned_sum_data[plan.final_i0:plan.final_i1, :], dtype=np.float64
    )
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.shape[1] != len(plan.meta_paths):
        raise ValueError("The aligned total-spectrum matrix does not match the input-file list.")
    final_mass_axis = np.asarray(
        plan.reference_mass[plan.final_i0:plan.final_i1], dtype=np.float64
    )
    processing = peak_processing_kwargs(plan.peak)
    total = int(matrix.shape[1])
    def compute_one(source_index: int, allocated_workers: int) -> Dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Per-file peak-table generation cancelled.")
        raw = np.nan_to_num(
            np.asarray(matrix[:, source_index], dtype=np.float64),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        if mode == "per_file":
            table, mzs, _ranges, stats, processed, processing_meta = detect_peaks_with_qc(
                raw,
                final_mass_axis,
                plan.peak.peak_ranges,
                plan.peak.numpeaks_per_range,
                **processing,
            )
            spatial_result = None
        else:
            # A singleton plan uses only this image's grid/ROI candidates.
            # No other image contributes to this file's global peak table.
            spatial_mode = mode.removeprefix("per_file_")
            per_range = [
                {**dict(cfg), "consensus_min_image_support": 1}
                for cfg in (plan.peak.peak_range_settings or [])
            ]
            solo_peak = replace(
                plan.peak, master_table_mode=spatial_mode,
                consensus_min_image_support=1, peak_range_settings=per_range,
            )
            solo_plan = replace(
                plan, input_paths=[plan.input_paths[source_index]],
                spectrum_names=[plan.spectrum_names[source_index]],
                aligned_sum_data=plan.aligned_sum_data[:, source_index:source_index + 1],
                operations_by_spec=[plan.operations_by_spec[source_index]],
                input_formats=[plan.input_formats[source_index]] if plan.input_formats else None,
                input_shapes=[plan.input_shapes[source_index]] if plan.input_shapes else None,
                spectrum_representations=[plan.spectrum_representations[source_index]]
                if plan.spectrum_representations else None,
                peak=solo_peak,
                export=replace(plan.export, workers=allocated_workers),
            )
            candidate_cache = {}
            spatial_result = generate_global_master_table_for_plan(
                solo_plan, cancel_event=cancel_event, log_callback=log_callback,
                spatial_candidate_cache=candidate_cache,
            )
            table, mzs = spatial_result["peaktable"], spatial_result["mzs"]
            stats, processed, processing_meta = [], None, {"mode": spatial_mode}
        source_path = str(plan.meta_paths[source_index])
        source_name = (
            str(plan.spectrum_names[source_index])
            if source_index < len(plan.spectrum_names)
            else source_path
        )
        if spatial_result is not None:
            consensus_meta = (spatial_result.get("source_metadata") or {}).get("consensus") or {}
            consensus_meta["clusters"] = attach_source_images(
                consensus_meta.get("clusters", []), [source_path], [source_name],
            )
        else:
            stats = attach_source_images(stats, plan.meta_paths, plan.spectrum_names,
                                         single_image_index=source_index)
        result = finalize_generated_master_result({
            "peaktable": table,
            "mzs": mzs,
            "source_spectrum": processed,
            "review_spectrum": raw if spatial_result is None else spatial_result["review_spectrum"],
            "source_metadata": {
                "source_mode": mode,
                "spatial_consensus": spatial_result.get("source_metadata") if spatial_result else None,
                "consensus": (spatial_result.get("source_metadata") or {}).get("consensus") if spatial_result else None,
                "source_index": int(source_index),
                "source_path": source_path,
                "source_name": source_name,
                "peak_processing": processing_meta,
                "peak_stats": stats,
            },
            "source_label": (
                f"per-file {mode.removeprefix('per_file_')} from {source_name}"
                if spatial_result is not None else f"per-file total spectrum: {source_name}"
            ),
            "source_index": int(source_index),
            "source_path": source_path,
            "source_name": source_name,
        }, plan, cancel_event=cancel_event, log_callback=log_callback)
        if spatial_result is not None:
            # Keep local candidates in-memory for review-time Δm/z reclustering.
            # This private cache is never serialized into output HDF5 metadata.
            result["_candidate_cache"] = candidate_cache
        if log_callback:
            log_callback(
                f"Per-file peak table {source_index + 1}/{total}: "
                f"{result['source_name']} — {len(result['mzs']):,} peaks"
            )
        return result

    if mode == "per_file":
        # Detecting peaks in precomputed SUMSPECTRA is CPU-light and does not
        # benefit from opening multiple source-reader runtimes.
        results = []
        for i in range(total):
            result = compute_one(i, 1)
            results.append(result)
            if progress_callback:
                progress_callback(i + 1, total, result["source_name"], len(result["mzs"]))
        return results

    import threading as _threading
    progress_lock = _threading.Lock()
    completed = 0

    def task(index: int, workers: int):
        nonlocal completed
        result = compute_one(index, workers)
        with progress_lock:
            completed += 1
            if progress_callback:
                progress_callback(completed, total, result["source_name"], len(result["mzs"]))
        return result

    jobs = jobs_for_plan(plan, spatial=True)
    return run_image_waves(
        jobs, cpu_slots=plan.export.workers or 1,
        task=task, cancel_event=cancel_event, logger=log_callback,
    )

def extract_parallel_spatial_candidates_for_plan(
    plan: BatchExportPlan,
    *, mode: str,
    processing: Dict[str, Any],
    cancel_event=None,
    log_callback=None,
    progress_callback=None,
):
    """Extract one image per admitted job, preserving image consensus identity.

    This also schedules a single image through the RAM admission controller.
    Global consensus clustering is still performed once after all candidates
    have been gathered, so the scientific cross-image support rules remain the
    same irrespective of execution order.
    """
    jobs = jobs_for_plan(plan, spatial=True)

    def one_image(source_index: int, allocated_workers: int):
        source_path = plan.input_paths[source_index]
        review_sum = np.zeros(plan.final_i1 - plan.final_i0, dtype=np.float64)
        source_format = plan.input_formats[source_index] if plan.input_formats else ""
        if source_format == "ionoptika_v3":
            candidates, meta = extract_spatial_peak_candidates(
                meta_paths=[source_path], reference_mass_axis=plan.reference_mass,
                final_i0=plan.final_i0, final_i1=plan.final_i1,
                operations_by_spec=[plan.operations_by_spec[source_index]],
                layer_index=plan.export.layer_index,
                export_all_layers=plan.export.export_all_layers,
                mode=mode, peak_ranges=plan.peak.peak_ranges,
                numpeaks_per_range=plan.peak.numpeaks_per_range,
                grid_size_pixels=plan.peak.sampled_grid_size_pixels,
                roi_files_by_meta=plan.peak.roi_files_by_meta,
                use_alignment=plan.peak.sampled_use_alignment,
                workers=allocated_workers,
                roi_coordinate_base=plan.peak.roi_coordinate_base,
                peak_processing=processing,
                cancel_event=cancel_event, log_callback=log_callback,
                progress_callback=(
                    lambda _i, _n, region_i, region_n, image_name, region_name, peaks, count:
                    progress_callback(source_index + 1, len(plan.input_paths), region_i, region_n,
                                      image_name, region_name, peaks, count)
                ) if progress_callback else None,
                layer_selection_expression=plan.export.layer_selection_expression,
                v3_region_reader_mode=plan.export.v3_reader_mode,
                alignment_reference_axis=plan_reference_axis(plan),
                review_spectrum_sum=review_sum,
            )
        else:
            candidates, meta = extract_generic_spatial_peak_candidates(
                alignment_reference_axis=plan_reference_axis(plan),
                review_spectrum_sum=review_sum,
                source_paths=[source_path], reference_mass_axis=plan.reference_mass,
                final_i0=plan.final_i0, final_i1=plan.final_i1,
                operations_by_spec=[plan.operations_by_spec[source_index]],
                selected_layer_index=plan.export.layer_index,
                export_all_layers=plan.export.export_all_layers,
                mode=mode,
                layer_selection_expression=plan.export.layer_selection_expression,
                peak_ranges=plan.peak.peak_ranges,
                numpeaks_per_range=plan.peak.numpeaks_per_range,
                grid_size_pixels=plan.peak.sampled_grid_size_pixels,
                roi_files_by_source=plan.peak.roi_files_by_meta,
                use_alignment=plan.peak.sampled_use_alignment,
                roi_coordinate_base=plan.peak.roi_coordinate_base,
                peak_processing=processing,
                centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
                cancel_event=cancel_event, log_callback=log_callback,
                progress_callback=(
                    lambda _i, _n, region_i, region_n, image_name, region_name, peaks, count:
                    progress_callback(source_index + 1, len(plan.input_paths), region_i, region_n,
                                      image_name, region_name, peaks, count)
                ) if progress_callback else None,
            )
        for candidate in candidates:
            candidate["image_index"] = int(source_index)
            candidate["region_uid"] = f"{source_index}:{candidate['region_name']}"
        for entry in meta.get("files", []):
            if "image_index" in entry:
                entry["image_index"] = int(source_index)
        return candidates, meta, review_sum

    extracted = run_image_waves(
        jobs, cpu_slots=plan.export.workers or 1,
        task=one_image, cancel_event=cancel_event, logger=log_callback,
    )
    all_candidates = []
    merged = {"source_mode": mode, "files": []}
    totals = ("regions_processed", "valid_regions", "pixels_read", "pixels_failed",
              "local_candidate_count", "timed_out_regions")
    review_sum = np.zeros(plan.final_i1 - plan.final_i0, dtype=np.float64)
    review_count = 0
    for candidates, meta, spectrum_sum in extracted:
        review_sum += spectrum_sum
        review_count += int(meta["valid_regions"])
        all_candidates.extend(candidates)
        merged["files"].extend(meta.get("files", []))
        for key in totals:
            merged[key] = int(merged.get(key, 0)) + int(meta.get(key, 0))
        for key in ("backend", "use_alignment", "grid_size_pixels", "roi_coordinate_base"):
            if key in meta:
                merged[key] = meta[key]
    return all_candidates, merged, (review_sum / review_count if review_count else None)


def generate_global_master_table_for_plan(
    plan: BatchExportPlan,
    *,
    cancel_event: Optional[threading.Event] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int, int, int, str, str, int, int], None]] = None,
    spatial_candidate_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate the global table without extracting any per-pixel HDF5 data.

    This is shared by the interactive preview and the conversion itself. Therefore,
    when a preview cache is reused, the exact table reviewed by the user is the one
    applied during image peak integration.
    """
    def log(message: str) -> None:
        if log_callback:
            log_callback(message)
        else:
            print(message)

    if not plan.peak.enabled:
        return {
            "peaktable": None,
            "mzs": None,
            "source_spectrum": None,
            "source_metadata": {"source_mode": "none"},
            "source_label": "none",
        }
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Global peak generation cancelled.")

    mode = str(plan.peak.master_table_mode)
    final_mass_axis = plan.reference_mass[plan.final_i0:plan.final_i1]
    processing = peak_processing_kwargs(plan.peak)

    if mode in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi"):
        return {
            "peaktable": None,
            "mzs": None,
            "source_spectrum": None,
            "source_metadata": {"source_mode": "per_file"},
            "source_label": "per-file aligned SUMSPECTRA",
        }

    if mode == "all_sumspectra":
        aligned_matrix = np.nan_to_num(
            np.asarray(plan.aligned_sum_data[plan.final_i0:plan.final_i1, :], dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        combined_sum = np.sum(aligned_matrix, axis=1)
        table, mzs, _ranges, stats, processed, processing_meta = detect_peaks_with_qc(
            combined_sum,
            final_mass_axis,
            plan.peak.peak_ranges,
            plan.peak.numpeaks_per_range,
            **processing,
        )
        evidence = match_individual_spectrum_peaks(
            table, mzs, aligned_matrix, final_mass_axis,
            plan.peak.peak_ranges, plan.peak.numpeaks_per_range, processing,
            plan.meta_paths, plan.spectrum_names,
        )
        stats = [{**dict(item), **evidence[i]} for i, item in enumerate(stats)]
        metadata = {
            "source_mode": "all_sumspectra",
            "number_of_sumspectra": int(aligned_matrix.shape[1]),
            "peak_processing": processing_meta,
            "peak_stats": stats,
        }
        log(f"Global peak table from all aligned SUMSPECTRA: {len(mzs)} peaks")
        return finalize_generated_master_result({
            "peaktable": table,
            "mzs": mzs,
            "source_spectrum": processed,
            "review_spectrum": combined_sum / aligned_matrix.shape[1],
            "source_metadata": metadata,
            "source_label": "all aligned SUMSPECTRA",
        }, plan, cancel_event=cancel_event, log_callback=log_callback)

    if mode == "imported_table":
        table, mzs, imported_metadata = import_master_peak_table_from_file(
            plan.peak.imported_peak_table_path,
            final_mass_axis,
            half_width_bins=plan.peak.imported_peak_half_width_bins,
        )
        metadata = {
            "source_mode": "imported_table",
            "imported_table": imported_metadata,
            "peak_stats": imported_metadata.get("peak_stats", []),
            "peak_processing": {"applied": False, "reason": "Imported table already defines the global peaks."},
        }
        log(
            f"Imported global peak table: {len(mzs)} peaks; "
            f"rejected rows: {imported_metadata.get('rejected_row_count', 0)}"
        )
        return finalize_generated_master_result({
            "peaktable": table,
            "mzs": mzs,
            "source_spectrum": None,
            "review_spectrum": mean_aligned_sumspectrum_for_plan(plan),
            "source_metadata": metadata,
            "source_label": f"imported peak table: {plan.peak.imported_peak_table_path}",
        }, plan, cancel_event=cancel_event, log_callback=log_callback)

    if mode in ("spatial_consensus_grid", "spatial_consensus_roi"):
        candidate_key = spatial_candidate_cache_key(plan)
        cache_hit = (
            spatial_candidate_cache is not None
            and spatial_candidate_cache.get("key") == candidate_key
            and isinstance(spatial_candidate_cache.get("candidates"), list)
            and isinstance(spatial_candidate_cache.get("region_metadata"), dict)
        )
        if cache_hit:
            candidates = spatial_candidate_cache["candidates"]
            region_metadata = spatial_candidate_cache["region_metadata"]
            review_spectrum = spatial_candidate_cache.get("review_spectrum")
            log(
                f"Reusing {len(candidates):,} cached local spatial peak candidates; "
                "only consensus clustering will be recalculated."
            )
        else:
            candidates, region_metadata, review_spectrum = extract_parallel_spatial_candidates_for_plan(
                plan, mode=mode, processing=processing,
                cancel_event=cancel_event, log_callback=log,
                progress_callback=progress_callback,
            )
            if spatial_candidate_cache is not None:
                spatial_candidate_cache.clear()
                spatial_candidate_cache.update({
                    "key": candidate_key,
                    "candidates": candidates,
                    "region_metadata": region_metadata,
                    "review_spectrum": review_spectrum,
                })
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Global peak generation cancelled before consensus clustering.")
        table, mzs, consensus_metadata = build_spatial_consensus_master_peak_table(
            candidates,
            final_mass_axis,
            tolerance_mz=plan.peak.consensus_tolerance_mz,
            min_region_support=plan.peak.consensus_min_region_support,
            min_image_support=plan.peak.consensus_min_image_support,
            peak_range_settings=plan.peak.peak_range_settings,
        )
        if table.shape[0] == 0:
            raise ValueError(
                "Spatial consensus did not produce any global peaks. Reduce the minimum region/image support, "
                "increase the m/z tolerance if appropriate, lower the SNR threshold, or review the peak ranges."
            )
        consensus_metadata["clusters"] = attach_source_images(
            consensus_metadata.get("clusters", []), plan.meta_paths, plan.spectrum_names,
        )
        metadata = {
            **region_metadata,
            "consensus": consensus_metadata,
            "peak_processing": processing,
        }
        label = (
            "spatial consensus of independently peak-picked grid spectra"
            if mode == "spatial_consensus_grid"
            else "spatial consensus of independently peak-picked ROI spectra"
        )
        log(
            f"Spatial-consensus global peak table: {len(mzs)} peaks from "
            f"{region_metadata.get('valid_regions', 0)} valid regions and "
            f"{region_metadata.get('local_candidate_count', 0)} local candidates."
        )
        return finalize_generated_master_result({
            "peaktable": table,
            "mzs": mzs,
            "source_spectrum": None,
            "review_spectrum": review_spectrum,
            "source_metadata": metadata,
            "source_label": label,
        }, plan, cancel_event=cancel_event, log_callback=log_callback)

    raise ValueError(f"Unsupported global peak table mode: {mode}")

def mean_aligned_sumspectrum_for_plan(plan: BatchExportPlan) -> np.ndarray:
    """Mean aligned total spectrum across the selected images."""
    return combined_aligned_sumspectrum_for_plan(plan) / len(plan.input_paths)


def combined_aligned_sumspectrum_for_plan(plan: BatchExportPlan) -> np.ndarray:
    """Sum aligned total spectra for detector preparation."""
    matrix = np.nan_to_num(
        np.asarray(plan.aligned_sum_data[plan.final_i0:plan.final_i1, :], dtype=np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    if matrix.ndim == 1:
        return matrix.astype(np.float64)
    return np.sum(matrix, axis=1, dtype=np.float64)

def extract_first_peak_preparation_spectrum_for_plan(plan: BatchExportPlan, grid_region_index: Optional[int] = None) -> Dict[str, Any]:
    """Return one representative raw spectrum for detector-parameter tuning.

    Spatial-consensus modes read only the first tile/ROI. Per-file mode uses the
    first aligned total spectrum, and combined mode uses the actual combined total
    spectrum. Imported global tables do not invoke profile peak detection.
    """
    mode = str(plan.peak.master_table_mode)
    final_axis = np.asarray(plan.reference_mass[plan.final_i0:plan.final_i1], dtype=np.float64)
    if mode in ("spatial_consensus_grid", "spatial_consensus_roi"):
        formats = list(plan.input_formats or [])
        all_v3 = bool(formats) and all(value == "ionoptika_v3" for value in formats)
        if all_v3:
            from .region_workers import extract_first_spatial_region_spectrum_for_plan
            return extract_first_spatial_region_spectrum_for_plan(plan, grid_region_index=grid_region_index)
        from .consensus_readers import extract_first_generic_region_spectrum_for_plan
        return extract_first_generic_region_spectrum_for_plan(plan, grid_region_index=grid_region_index)
    if mode.startswith("per_file_spatial_consensus_"):
        solo = replace(
            plan, input_paths=plan.input_paths[:1], spectrum_names=plan.spectrum_names[:1],
            operations_by_spec=plan.operations_by_spec[:1],
            aligned_sum_data=plan.aligned_sum_data[:, :1],
            input_formats=plan.input_formats[:1] if plan.input_formats else None,
            input_shapes=plan.input_shapes[:1] if plan.input_shapes else None,
            peak=replace(plan.peak, master_table_mode=mode.removeprefix("per_file_")),
        )
        return extract_first_peak_preparation_spectrum_for_plan(solo, grid_region_index=grid_region_index)
    if mode == "per_file":
        matrix = np.asarray(plan.aligned_sum_data[plan.final_i0:plan.final_i1, :], dtype=np.float64)
        if matrix.ndim == 1:
            raw = matrix
        else:
            if matrix.shape[1] == 0:
                raise ValueError("No aligned SUMSPECTRA are loaded.")
            raw = matrix[:, 0]
        return {
            "mass_axis": final_axis,
            "raw_spectrum": np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0),
            "source_label": f"first aligned SUMSPECTRA: {plan.spectrum_names[0] if plan.spectrum_names else 'image 1'}",
            "metadata": {"mode": mode},
        }
    if mode == "all_sumspectra":
        return {
            "mass_axis": final_axis,
            "raw_spectrum": combined_aligned_sumspectrum_for_plan(plan),
            "source_label": "combined aligned SUMSPECTRA",
            "metadata": {"mode": mode},
        }
    if mode == "imported_table":
        raise ValueError("Imported global tables do not use spectrum preparation or peak detection.")
    raise ValueError(f"Unsupported global-table mode for preparation preview: {mode}")


def extract_tic_image_for_peak_tuning(plan: BatchExportPlan) -> Dict[str, Any]:
    """Return the first source/layer TIC image used to choose a grid tuning tile."""
    if not plan.meta_paths:
        raise ValueError("No input files are selected.")
    source_path = plan.meta_paths[0]
    from .layer_selection import parse_layer_selection
    formats = list(plan.input_formats or [])
    all_v3 = bool(formats) and formats[0] == "ionoptika_v3"
    if all_v3:
        from .vendor import load_experiment_config
        from .region_workers import extract_v3_tic_image
        cfg = load_experiment_config(source_path)
        selected = parse_layer_selection(plan.export.layer_selection_expression, int(cfg.layers))
        layer = int(selected[0])
        tic = extract_v3_tic_image(source_path, layer)
        return {"tic_image": tic, "layer_index": layer, "source_label": source_path}
    from .data_sources import open_data_source
    with open_data_source(source_path, centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz) as reader:
        selected = parse_layer_selection(plan.export.layer_selection_expression, int(reader.info.layers))
        layer = int(selected[0])
        tic = np.asarray(reader.tic_for_layer(layer), dtype=np.float32).reshape(reader.info.ypixels, reader.info.xpixels)
        return {"tic_image": tic, "layer_index": layer, "source_label": source_path}
