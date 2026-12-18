"""Full command-line interface for the imaging-MS converter.

Mirrors the GUI pipeline headlessly with the exact same building blocks:
input inspection + alignment (``input_alignment_mixin``), plan validation
(``conversion_mixin.build_export_plan``), master peak table generation
(``orchestration``) and per-file canonical HDF5 export.  ``convert`` reads
V3 (.meta) through NativeExperiment with native/Python block decoding, and supported
profile/centroid source (imzML, HDF5 canonical, ...).

Subcommands::

    convert   batch conversion (the default when bare options are given)
    validate  validate one canonical HDF5 output and print its summary
    info      inspect one input file (formats, layers, axes)
    version   print converter and schema versions

Examples::

    python -m converter convert first.ims second.ims -o outdir \
        --peak-picking --continuous --precision float32 \
        --master-source spatial_consensus_grid \
        --peak-range 100 300 500 --gwindow 31 --gsigma 5 --d2window 21
    python -m converter validate outdir/first_Data.h5
"""
from __future__ import annotations
from .bin_alignment import plan_reference_axis
from .reader_settings import normalize_reader_mode, positive_chunk_size, reader_mode_label

import argparse
from contextlib import redirect_stdout
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from .peak_provenance import image_details

from .alignment import (
    alignment_counts,
    alignment_mass_axis,
    apply_alignment_operations,
    arrays_close,
    canonicalize_alignment_operation,
    determine_common_valid_slice,
    resample_to_reference,
    select_mass_window,
    validate_mass_axis,
)
from .alignment_recipe import (
    describe_reference_axis_mismatch,
    match_alignment_recipe_to_meta_paths,
    saved_reference_mass_filters,
)
from .canonical_hdf5 import validate_canonical_hdf5
from .data_sources import open_data_source
from .cpu_affinity import CpuBudget
from .data_sources.factory import deduplicate_input_collections, detect_source_format
from .data_sources.common import cluster_centroid_axis, map_centroid_spectrum
from .generic_conversion import convert_reader_to_canonical_hdf5
from . import filters
from .layer_selection import (
    layer_expression_is_all,
    normalize_layer_expression,
    parse_layer_selection,
)
from .models import BatchExportPlan, ConversionCancelled, ExportSettings, PeakPickingSettings
from .orchestration import (
    generate_global_master_table_for_plan,
    generate_per_file_master_tables_for_plan,
)
from .peak_config import (
    normalize_peak_range_settings,
    peak_range_tuples_from_settings,
    validate_peak_ranges_against_axis,
)
from .peak_tables import export_master_peak_table_to_file, import_master_peak_table_from_file
from .settings import (
    APP_NAME,
    HDF5_SCHEMA_VERSION,
    ROW_BLOCK_TARGET_MIB,
    SCRIPT_VERSION,
)
from .utils import (
    array_sha256,
    describe_multicore_mode,
    make_json_safe,
    resolve_workers_per_file,
)
from .user_settings import load_user_settings
from .packages import scientific_library_versions
from .v3_canonical_conversion import convert_v3_plan_item_to_canonical_hdf5

PER_FILE_MASTER_MODES = ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi")
GLOBAL_MASTER_MODES = ("spatial_consensus_grid", "spatial_consensus_roi", "all_sumspectra", "imported_table")


def _peak_stats_from_master_result(result: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same logic as the GUI mixin's helper, kept inline so the CLI never
    imports tkinter-backed modules."""
    metadata = dict((result or {}).get("source_metadata") or {})
    if isinstance(metadata.get("peak_stats"), list):
        return [dict(item) for item in metadata["peak_stats"]]
    consensus = metadata.get("consensus")
    if isinstance(consensus, dict) and isinstance(consensus.get("clusters"), list):
        return [dict(item) for item in consensus["clusters"]]
    if isinstance(metadata.get("clusters"), list):
        return [dict(item) for item in metadata["clusters"]]
    return []


def _log(message: str) -> None:
    print(message, flush=True)


from .output_paths import reserve_output_path as _noncolliding_output_path

def _parse_mass(text: str) -> Optional[float]:
    text = str(text).strip()
    if not text:
        return None
    value = float(text)
    if not np.isfinite(value):
        raise ValueError(f"Mass bound '{text}' is not finite.")
    return value


def _load_inputs_for_alignment(paths: Sequence[str], mass_min, mass_max, centroid_tolerance_mz: float,
                               reference_index=0, *, count_alignment=True):
    """Headless mirror of ``load_sumspectra_for_alignment``."""
    readers = [open_data_source(path, centroid_tolerance_mz=centroid_tolerance_mz) for path in paths]
    infos = [reader.info for reader in readers]
    representations = [str(info.spectrum_representation) for info in infos]
    if len(set(representations)) > 1:
        raise ValueError(
            "A single batch cannot mix profile and already-centroided inputs. "
            "Convert the two representations in separate batches."
        )
    if representations[0] == "profile":
        ref_info = infos[reference_index]
        ref_i0, ref_i1 = select_mass_window(ref_info.mz_axis, mass_min, mass_max)
        legacy_reference_mass = np.asarray(ref_info.mz_axis[ref_i0:ref_i1])
        reference_mass = (
            alignment_mass_axis(legacy_reference_mass) if count_alignment
            else validate_mass_axis(legacy_reference_mass)
        )
    else:
        reference_mass = np.asarray(
            cluster_centroid_axis(
                [np.asarray(info.mz_axis, dtype=np.float64) for info in infos],
                float(centroid_tolerance_mz),
            ),
            dtype=np.float64,
        )
        if reference_mass.size < 1:
            raise ValueError("The selected centroid inputs contain no features.")
        lo = 0 if mass_min is None else int(np.searchsorted(reference_mass, mass_min, side="left"))
        hi = reference_mass.size if mass_max is None else int(np.searchsorted(reference_mass, mass_max, side="right"))
        reference_mass = reference_mass[max(0, lo):min(reference_mass.size, hi)]
        if reference_mass.size < 1:
            raise ValueError("The selected centroid mass range is empty.")

    spectra = []
    for reader, info in zip(readers, infos):
        source_axis = np.asarray(info.mz_axis, dtype=np.float64)
        source_sum = np.asarray(info.sumspectrum)
        if source_axis.size != source_sum.size:
            raise ValueError(f"Total-spectrum length differs from the m/z axis in {Path(info.path).name}.")
        if info.spectrum_representation == "profile":
            from .bin_alignment import source_sum_by_bins
            reference_sum = source_sum_by_bins(source_axis, source_sum, ref_info.mz_axis, ref_i0, ref_i1)
            if count_alignment:
                reference_sum = alignment_counts(reference_sum)
        else:
            reference_sum = map_centroid_spectrum(
                source_axis, source_sum, reference_mass, float(centroid_tolerance_mz)
            )
        spectra.append(reference_sum)
    profile = representations[0] == "profile"
    return {
        "reference_mass": reference_mass,
        "legacy_reference_mass": legacy_reference_mass if profile else reference_mass,
        "reference_polarity": str(infos[reference_index].polarity or ""),
        "original_sum_data": np.ma.column_stack(spectra) if profile and count_alignment else np.column_stack(spectra),
        "spectrum_names": [Path(info.path).stem for info in infos],
        "input_formats": [str(info.format_name) for info in infos],
        "input_shapes": [
            {"xpixels": int(info.xpixels), "ypixels": int(info.ypixels), "layers": int(info.layers)}
            for info in infos
        ],
        "spectrum_representations": representations,
    }


def _validated_peak_ranges(final_mass_axis: np.ndarray, enabled: bool, configured, log=_log, *, single_mass=False):
    """Headless mirror of ``ConversionMixin._validated_peak_ranges``."""
    if not enabled:
        return []
    configured = [dict(item) for item in configured]
    if not configured:
        configured = [{
            "mass_min": float(final_mass_axis[0]),
            "mass_max": float(final_mass_axis[-1]),
            "num_peaks_limit": 500,
        }]

    axis_lo = float(final_mass_axis[0])
    axis_hi = float(final_mass_axis[-1])
    clipped = []
    for index, config in enumerate(configured, start=1):
        lower = max(float(config["mass_min"]), axis_lo)
        upper = min(float(config["mass_max"]), axis_hi)
        if upper < lower or (upper == lower and not single_mass):
            log(f"Warning: peak-detection range {index} is outside the exported m/z interval and was skipped.")
            continue
        item = dict(config)
        item["mass_min"] = lower
        item["mass_max"] = upper
        clipped.append(item)
    if not clipped:
        raise ValueError("No configured peak-detection range intersects the exported m/z interval.")

    tuples = peak_range_tuples_from_settings(clipped)
    normalized = normalize_peak_range_settings(tuples, clipped, default_num_peaks_limit=500)
    if not single_mass:
        for warning in validate_peak_ranges_against_axis(tuples, final_mass_axis, normalized):
            log("Warning: " + warning)
    for index in range(1, len(normalized)):
        if float(normalized[index]["mass_min"]) < float(normalized[index - 1]["mass_min"]):
            raise ValueError(
                "Peak-detection ranges must be entered in ascending m/z order. "
                f"Range {index + 1} starts below range {index}."
            )
    for left in range(len(normalized)):
        for right in range(left + 1, len(normalized)):
            overlap = max(normalized[left]["mass_min"], normalized[right]["mass_min"]) < min(
                normalized[left]["mass_max"], normalized[right]["mass_max"]
            )
            if overlap:
                raise ValueError(
                    f"Peak-detection ranges {left + 1} and {right + 1} overlap. "
                    "Use adjacent, non-overlapping ranges so every peak belongs to one numbered range."
                )
    return normalized


def _build_plan(args, defaults: Dict[str, Any]) -> BatchExportPlan:
    """Mirror of ``build_export_plan`` driven by parsed arguments instead of tk."""
    paths = deduplicate_input_collections(args.inputs)
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("Missing input file(s):\n" + "\n".join(missing[:10]))
    output_dir = str(args.output)
    if not output_dir:
        raise ValueError("No output folder (-o/--output) given.")
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isdir(output_dir) or not os.access(output_dir, os.W_OK):
        raise ValueError(f"Output folder is not writable: {output_dir}")

    recipe = None
    if args.alignment:
        with open(args.alignment, "r", encoding="utf-8") as handle:
            recipe = json.load(handle)
        if recipe.get('profile_alignment_sampling')!='bin_index_no_automatic_resampling':
            _log('Warning: this alignment recipe predates bin-preserving loading. Recreate or verify it if source calibrations differ.')
        if not isinstance(recipe, dict):
            raise ValueError("Alignment recipe must be a JSON object.")
        saved_filters = saved_reference_mass_filters(recipe)
        if saved_filters is not None and args.mass_min in (None, "") and args.mass_max in (None, ""):
            args.mass_min, args.mass_max = saved_filters
    reference_index = 0
    selector = getattr(args, "reference", None)
    if selector is None and recipe:
        saved_path = str(recipe.get("reference_input_path") or "")
        if saved_path and any(Path(saved_path).resolve() == Path(path) for path in paths):
            selector = saved_path
    if selector:
        matches = [i for i, path in enumerate(paths) if
                   (Path(selector).is_file() and Path(path) == Path(selector).resolve()) or
                   (not Path(selector).is_file() and Path(path).name == selector)]
        if len(matches) != 1:
            raise ValueError(f"Reference selector {selector!r} must match exactly one input; use its full path.")
        reference_index = matches[0]

    mass_min = _parse_mass(args.mass_min)
    mass_max = _parse_mass(args.mass_max)
    centroid_tolerance = float(args.centroid_tolerance_mz)
    loaded = _load_inputs_for_alignment(
        paths, mass_min, mass_max, centroid_tolerance, reference_index=reference_index,
        count_alignment=bool(args.alignment),
    )
    representation = loaded["spectrum_representations"][0]
    reference_mass = loaded["reference_mass"] if args.alignment else loaded["legacy_reference_mass"]

    if representation == "profile":
        final_i0, final_i1 = determine_common_valid_slice(loaded["original_sum_data"])
    else:
        final_i0, final_i1 = 0, int(reference_mass.size)
    if final_i1 - final_i0 <= 0:
        raise ValueError("The selected inputs have no usable common m/z interval.")
    final_mass_axis = np.asarray(reference_mass[final_i0:final_i1], dtype=np.float64)

    do_peak = bool(args.peak_picking)
    save_raw = bool(args.continuous)
    effective_peak_detection = bool(do_peak and representation == "profile")
    if representation == "profile" and not save_raw and not effective_peak_detection:
        raise ValueError("Nothing is selected for export: --peak-picking and/or --continuous required.")

    mode = args.master_source
    if mode not in PER_FILE_MASTER_MODES + GLOBAL_MASTER_MODES:
        raise ValueError(f"Unsupported master-peak source: {mode}")
    imported_path = str(args.imported_peak_table) if args.imported_peak_table else None
    if effective_peak_detection and mode == "imported_table":
        if not imported_path or not os.path.isfile(imported_path):
            raise FileNotFoundError("Select an existing CSV/XLSX reusable master peak table (--imported-peak-table).")
    roi_files_by_input: Dict[str, list] = {}
    if effective_peak_detection and mode in ("spatial_consensus_roi", "per_file_spatial_consensus_roi"):
        for pair in args.roi or []:
            source_part, roi_part = pair
            matches = ([path for path in paths if Path(path).samefile(source_part)]
                       if os.path.isfile(str(source_part))
                       else [path for path in paths
                             if Path(path).name == Path(str(source_part)).name])
            if len(matches) > 1:
                raise ValueError(f"ROI selector {source_part!r} is ambiguous; use a full input path.")
            if not matches:
                raise FileNotFoundError(
                    f"ROI selector '{source_part}' does not match any selected input by "
                    "path or name.")
            if not os.path.isfile(str(roi_part)):
                raise FileNotFoundError(f"Missing ROI coordinate file: {roi_part}")
            roi_files_by_input.setdefault(matches[0], []).append(str(roi_part))
        missing_roi = [path for path in paths if not roi_files_by_input.get(path)]
        if missing_roi:
            raise ValueError(
                "ROI spatial consensus requires at least one ROI coordinate file for every input. Missing for:\n"
                + "\n".join(Path(path).name for path in missing_roi[:10])
            )
        absent = [roi for rois in roi_files_by_input.values() for roi in rois if not os.path.isfile(roi)]
        if absent:
            raise FileNotFoundError("Missing ROI file(s):\n" + "\n".join(absent[:10]))

    range_defaults = {
        "gwindow": int(args.gwindow),
        "gsigma": float(args.gsigma),
        "d2window": int(args.d2window),
        "boundary_mode": str(args.boundary_mode),
        "detection_mode": str(args.detection_mode),
        "snr_filter_enabled": bool(args.minimum_snr > 0.0),
        "minimum_snr": float(args.minimum_snr),
        "decimal_filter_enabled": bool(args.decimal_filter_enabled),
        "decimal_lower_bound": float(args.decimal_lower_bound),
        "decimal_upper_bound": float(args.decimal_upper_bound),
        "consensus_tolerance_mz": float(args.consensus_tolerance_mz),
        "consensus_min_region_support": int(args.consensus_min_region_support),
        "consensus_min_image_support": int(args.consensus_min_image_support),
    }
    configured_ranges: List[Dict[str, Any]] = []
    for entry in args.peak_range or []:
        if len(entry) not in (2, 3):
            raise ValueError("--peak-range requires MASS_MIN MASS_MAX [NUM_PEAKS].")
        values = [float(item) for item in entry]
        if not all(np.isfinite(values)) or values[1] <= values[0]:
            raise ValueError("--peak-range needs finite, increasing mass bounds.")
        if len(values) == 3 and (values[2] < 0 or values[2] != int(values[2])):
            raise ValueError("--peak-range NUM_PEAKS must be a non-negative integer.")
        item = dict(range_defaults)
        item["mass_min"] = values[0]
        item["mass_max"] = values[1]
        if len(values) > 2:
            item["num_peaks_limit"] = int(values[2])
        configured_ranges.append(item)
    if getattr(args, "peak_ranges_json", None):
        if configured_ranges:
            raise ValueError("Use either --peak-range or --peak-ranges-json.")
        with open(args.peak_ranges_json, "r", encoding="utf-8") as handle:
            entries = json.load(handle)
        if not isinstance(entries, list) or not entries:
            raise ValueError("--peak-ranges-json needs a non-empty JSON list of range objects.")
        for entry in entries:
            if not isinstance(entry, dict) or "mass_min" not in entry or "mass_max" not in entry:
                raise ValueError("Each JSON peak range requires mass_min and mass_max.")
            item = {**range_defaults, **entry}
            try:
                lower, upper = float(item["mass_min"]), float(item["mass_max"])
                count = float(item.get("num_peaks_limit", 500))
                if not np.isfinite([lower, upper, count]).all() or upper <= lower or count < 0 or count != int(count):
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError("JSON peak ranges need finite increasing bounds and a non-negative integer peak limit.") from exc
            configured_ranges.append(item)
    if not configured_ranges:
        configured_ranges = [{
            **range_defaults,
            "mass_min": float(final_mass_axis[0]),
            "mass_max": float(final_mass_axis[-1]),
            "num_peaks_limit": int(defaults.get("range_num_peaks_limit", 500)),
        }]
    needs_ranges = bool(effective_peak_detection or representation == "centroid" or save_raw and args.continuous_storage=="individual_ranges")
    single_bif6_mass = final_mass_axis.size == 1 and set(loaded["input_formats"]) == {"iontof_bif6"}
    range_settings = _validated_peak_ranges(final_mass_axis, needs_ranges, configured_ranges, single_mass=single_bif6_mass)
    peak_ranges = peak_range_tuples_from_settings(range_settings) if range_settings else []

    layer_expression = normalize_layer_expression(args.layers)
    selected_layers = []
    for path, shape in zip(paths, loaded["input_shapes"], strict=True):
        selected = parse_layer_selection(layer_expression, shape["layers"])
        if not selected:
            raise ValueError(f"No layers selected for {Path(path).name}.")
        selected_layers.append(selected)
    all_layers = layer_expression_is_all(layer_expression)
    compatibility_layer_index = int(selected_layers[0][0])

    compress = bool(args.compress)
    compression = str(args.compression) if compress else None
    if compression is not None:
        compression = filters.normalize_algorithm(compression)
    requested_workers = None if int(args.workers) == 0 else int(args.workers)
    if int(args.workers) < 0:
        raise ValueError("--workers must be 0 (automatic) or a positive integer.")
    resolved_workers = resolve_workers_per_file(requested_workers)
    _log(describe_multicore_mode(requested_workers))

    export = ExportSettings(
        layer_index=compatibility_layer_index,
        export_all_layers=all_layers,
        layer_selection_expression=layer_expression,
        compression=compression,
        compression_level=int(args.compression_level),
        export_precision=str(args.precision),
        workers=resolved_workers,
        save_continuous=bool(save_raw and representation == "profile"),
        continuous_storage=str(args.continuous_storage),
        v3_reader_mode=args.v3_reader_mode,
        image_chunk_size=positive_chunk_size(args.image_chunk_size),
        row_block_target_mib=ROW_BLOCK_TARGET_MIB,
        imzml_centroid_tolerance_mz=centroid_tolerance,
    )
    first_range = range_settings[0] if range_settings else {}
    peak = PeakPickingSettings(
        enabled=effective_peak_detection,
        master_table_mode=mode,
        peak_ranges=peak_ranges,
        peak_range_settings=range_settings,
        imported_peak_table_path=imported_path,
        imported_peak_half_width_bins=int(args.imported_half_width_bins),
        sampled_grid_size_pixels=int(args.sampled_grid_size_pixels),
        sampled_use_alignment=True,
        roi_files_by_input=roi_files_by_input,
        roi_coordinate_base=int(args.roi_coordinate_base),
        v3_region_reader_mode=export.v3_reader_mode,
        export_final_peak_table=bool(args.export_peak_table),
        export_final_peak_table_format=str(args.peak_table_format).lower(),
        centroid_storage="combined",
        numpeaks_per_range=0,
        consensus_tolerance_mz=float(first_range.get("consensus_tolerance_mz", 0.02)),
        consensus_min_region_support=int(first_range.get("consensus_min_region_support", 2)),
        consensus_min_image_support=int(first_range.get("consensus_min_image_support", 1)),
        snr_filter_enabled=bool(first_range.get("snr_filter_enabled", False)),
        minimum_snr=float(first_range.get("minimum_snr", 0.0)),
        decimal_filter_enabled=bool(first_range.get("decimal_filter_enabled", False)),
        decimal_lower_bound=float(first_range.get("decimal_lower_bound", 0.0)),
        decimal_upper_bound=float(first_range.get("decimal_upper_bound", 1.0)),
    )

    # Apply an alignment recipe exactly like the GUI's import path (verified axis
    # hash + canonicalized operations) so --alignment replays saved corrections.
    operations_by_spec = [[] for _ in paths]
    aligned_sum_data = loaded["original_sum_data"].copy()
    if args.alignment:
        recipe_path = str(args.alignment)
        if not os.path.isfile(recipe_path):
            raise FileNotFoundError(f"Alignment recipe not found: {recipe_path}")
        if representation != "profile":
            raise ValueError("Alignment recipes cannot be applied to centroid data.")
        operations_by_spec, warnings = match_alignment_recipe_to_meta_paths(recipe, paths)
        for warning in warnings:
            _log("Alignment recipe warning: " + str(warning))
        expected_hash = (recipe.get("reference_mass") or {}).get("sha256_float64_le")
        accepted_hashes = {array_sha256(reference_mass), array_sha256(loaded["legacy_reference_mass"])}
        if expected_hash and str(expected_hash) not in accepted_hashes:
            raise ValueError(describe_reference_axis_mismatch(recipe.get("reference_mass") or {}, reference_mass, paths[0]))
        aligned_columns = []
        for index, operations in enumerate(operations_by_spec):
            for operation in operations:
                operation_hash = operation.get("reference_axis_sha256")
                if operation_hash and str(operation_hash) not in accepted_hashes:
                    raise ValueError(
                        f"An operation for {Path(paths[index]).name} was recorded on a different axis."
                    )
            aligned_columns.append(
                apply_alignment_operations(loaded["original_sum_data"][:, index], reference_mass, operations)
            )
        aligned_sum_data = np.ma.column_stack(aligned_columns)
        operations_by_spec = [[canonicalize_alignment_operation(operation) for operation in operations]
                              for operations in operations_by_spec]
        # The slice depends on the aligned (NaN) pattern; recompute like the GUI.
        final_i0, final_i1 = determine_common_valid_slice(aligned_sum_data)
        if final_i1 - final_i0 <= 0:
            raise ValueError("The aligned inputs have no usable common m/z interval.")

    return BatchExportPlan(
        input_paths=paths,
        spectrum_names=loaded["spectrum_names"],
        reference_input_path=paths[reference_index],
        reference_polarity=loaded["reference_polarity"],
        output_dir=output_dir,
        reference_mass=reference_mass.copy(),
        reference_time=np.arange(reference_mass.size, dtype=np.float64),
        aligned_sum_data=aligned_sum_data.copy(),
        operations_by_spec=[[dict(operation) for operation in operations] for operations in operations_by_spec],
        export=export,
        peak=peak,
        final_i0=int(final_i0),
        final_i1=int(final_i1),
        final_n_bins=int(final_i1 - final_i0),
        created_utc=datetime.now(timezone.utc).isoformat(),
        input_formats=loaded["input_formats"],
        input_shapes=loaded["input_shapes"],
        spectrum_representations=loaded["spectrum_representations"],
    )


def _run_conversion(plan: BatchExportPlan, args) -> List[str]:
    """Headless mirror of ``ConversionMixin.run_conversion`` (no review windows)."""
    master_result: Optional[Dict[str, Any]] = None
    per_file_results: Optional[List[Dict[str, Any]]] = None
    if plan.peak.enabled:
        if plan.peak.master_table_mode in PER_FILE_MASTER_MODES:
            _log("Generating per-file master peak tables (non-interactive).")
            per_file_results = generate_per_file_master_tables_for_plan(
                replace(plan, peak=replace(plan.peak, master_table_mode=plan.peak.master_table_mode))
            )
            if not isinstance(per_file_results, list) or len(per_file_results) != len(plan.input_paths):
                raise ValueError("Per-file conversion requires one peak table for every input.")
        else:
            _log("Generating global master peak table.")
            master_result = generate_global_master_table_for_plan(plan)
    final_axis = plan.reference_mass[plan.final_i0:plan.final_i1]

    def export_master_if_selected(result: Optional[Dict[str, Any]], name_prefix: str) -> Optional[str]:
        if not (plan.peak.enabled and plan.peak.export_final_peak_table
                and result is not None and result.get("peaktable") is not None
                and result.get("mzs") is not None):
            return None
        extension = plan.peak.export_final_peak_table_format
        output = Path(plan.output_dir) / (
            f"{name_prefix}_{plan.peak.master_table_mode}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.{extension}"
        )
        exported = export_master_peak_table_to_file(
            str(output),
            result["peaktable"],
            result["mzs"],
            final_axis,
            source_metadata=result.get("source_metadata"),
        )
        _log(f"Exported reusable master peak table: {exported}")
        return exported

    exported_master_path = export_master_if_selected(master_result, "master_peak_table")
    exported_per_file_paths: List[str] = []
    if (plan.peak.enabled and plan.peak.master_table_mode in PER_FILE_MASTER_MODES
            and plan.peak.export_final_peak_table and per_file_results is not None):
        extension = plan.peak.export_final_peak_table_format
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        for file_index, result in enumerate(per_file_results):
            stem = Path(plan.input_paths[file_index]).stem
            output = Path(plan.output_dir) / f"{stem}_peak_table_{timestamp}.{extension}"
            exported_per_file_paths.append(
                export_master_peak_table_to_file(
                    str(output),
                    result["peaktable"],
                    result["mzs"],
                    final_axis,
                    source_metadata=result.get("source_metadata"),
                )
            )
            _log(f"Exported per-file peak table: {exported_per_file_paths[-1]}")

    assigned_output_paths: List[str] = []
    reserved_outputs = set()
    for file_index, source_path in enumerate(plan.input_paths):
        source_format = plan.input_formats[file_index] if plan.input_formats else detect_source_format(source_path)
        candidate = Path(_noncolliding_output_path(source_path, source_format, plan.output_dir, reserved_outputs))
        assigned_output_paths.append(str(candidate))

    h5_outputs: List[str] = []
    total_files = len(plan.input_paths)
    for file_index, source_path in enumerate(plan.input_paths):
        _log("=" * 72)
        _log(f"Converting {file_index + 1}/{total_files}: {source_path}")
        output_path = assigned_output_paths[file_index]
        _log(f"Output: {output_path}")
        source_format = plan.input_formats[file_index] if plan.input_formats else detect_source_format(source_path)
        if plan.peak.enabled and plan.peak.master_table_mode in PER_FILE_MASTER_MODES:
            file_master_result = (per_file_results or [None] * total_files)[file_index]
        else:
            file_master_result = master_result
        worker_plan = replace(plan, export=replace(plan.export, workers=plan.export.workers))
        if source_format == "ionoptika_v3":
            result = convert_v3_plan_item_to_canonical_hdf5(
                worker_plan,
                file_index,
                output_path,
                master_result=file_master_result,
                log_callback=_log,
            )
        else:
            with open_data_source(
                source_path,
                centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
            ) as reader:
                stats = _peak_stats_from_master_result(file_master_result)
                result = convert_reader_to_canonical_hdf5(
                    reader,
                    output_path,
                    source_image_index=image_details(range(len(plan.input_paths)),plan.input_paths,plan.spectrum_names),
                    reference_mass_axis=plan.reference_mass
                    if reader.info.spectrum_representation == "profile" else None,
                    aligned_sumspectrum=plan.aligned_sum_data[:, file_index]
                    if reader.info.spectrum_representation == "profile" else None,
                    alignment_operations=plan.operations_by_spec[file_index],
                    final_i0=plan.final_i0,
                    final_i1=plan.final_i1,
                    mass_min=float(final_axis[0]),
                    mass_max=float(final_axis[-1]),
                    save_continuous=plan.export.save_continuous,
                    do_peak_picking=plan.peak.enabled,
                    peaktable=None if file_master_result is None else file_master_result.get("peaktable"),
                    peak_mzs=None if file_master_result is None else file_master_result.get("mzs"),
                    peak_stats=stats,
                    master_source_metadata=None if file_master_result is None else file_master_result.get("source_metadata"),
                    master_source_label=None if file_master_result is None else file_master_result.get("source_label"),
                    peak_range_settings=plan.peak.peak_range_settings,
                    peak_table_mode=plan.peak.master_table_mode,
                    continuous_storage=plan.export.continuous_storage,
                    compression=plan.export.compression,
                    compression_level=plan.export.compression_level,
                    precision=plan.export.export_precision,
                    aligned_count_storage=any(plan.operations_by_spec),
                    alignment_reference_axis=plan_reference_axis(plan) if reader.info.spectrum_representation=="profile" else None,
                    image_chunk_size=plan.export.image_chunk_size,
                    workers=plan.export.workers,
                    centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
                    log_callback=_log,
                )
        for item in result:
            _log(f"Created HDF5: {item}")
            summary = validate_canonical_hdf5(str(item))
            _log(f"Schema check: {summary['HDF5_name']} {summary['Common_HDF5_version']} OK")
            h5_outputs.append(str(item))
    manifest = {
        "status": "complete",
        "script_version": SCRIPT_VERSION,
        "hdf5_schema_version": HDF5_SCHEMA_VERSION,
        "scientific_libraries": scientific_library_versions(),
        "created_utc": plan.created_utc,
        "input_files": list(plan.input_paths),
        "input_formats": list(plan.input_formats or []),
        "spectrum_representations": list(plan.spectrum_representations or []),
        "export_settings": make_json_safe(plan.export.__dict__),
        "peak_settings": make_json_safe(plan.peak.__dict__),
        "final_master_peak_table_export": exported_master_path,
        "per_file_peak_table_exports": exported_per_file_paths,
        "outputs": h5_outputs,
    }
    manifest_path = Path(plan.output_dir) / f"conversion_manifest_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    _log(f"Conversion manifest: {manifest_path}")
    return h5_outputs


def _add_convert_arguments(parser: argparse.ArgumentParser, defaults: Dict[str, Any]) -> None:
    parser.add_argument("inputs", nargs="+", help="Input files (V3 .meta, IONTOF .BIF6, .imzML, canonical .h5/.hdf5)")
    parser.add_argument("-o", "--output", required=True, help="Output folder for HDF5 results")
    parser.add_argument("--layers", default=str(defaults["layer_selection_expression"]),
                        help="Layer selection expression: all, '1-3', '1,3' (default from saved settings)")
    parser.add_argument("--mass-min", dest="mass_min", default=str(defaults["mass_min"]), help="Crop start m/z")
    parser.add_argument("--mass-max", dest="mass_max", default=str(defaults["mass_max"]), help="Crop end m/z")
    parser.add_argument("--peak-picking", action=argparse.BooleanOptionalAction,
                        default=bool(defaults["enable_peak_picking"]), help="Generate centroid (peak-picked) data")
    parser.add_argument("--continuous", action=argparse.BooleanOptionalAction,
                        default=bool(defaults["save_raw"]), help="Also save continuous/profile spectra as _continuous.h5")
    parser.add_argument("--precision", choices=("float64", "float32", "float16"),
                        default=str(defaults["export_precision"]),
                        help="m/z precision for unaligned exports (default float32). Aligned exports use float32")
    parser.add_argument("--centroid-storage", choices=("combined",), help=argparse.SUPPRESS)
    parser.add_argument("--continuous-storage",choices=("combined","individual_ranges"),
                        default=str(defaults["continuous_storage"]),help="Continuous/profile HDF5 storage layout")
    parser.add_argument("--v3-reader-mode",choices=["single","multi"],default=defaults["v3_reader_mode"],help="V3 readers for regional processing and final conversion (default: single)")
    parser.add_argument("--image-chunk-size",type=int,default=defaults["image_chunk_size"],help="Pixels per written image chunk (default: 100)")
    parser.add_argument("--compression", default=str(defaults["compression"]),
                        choices=filters.available_algorithms(), help="HDF5 compression algorithm")
    parser.add_argument("--compression-level", type=int, default=int(defaults["compression_level"]),
                        help="HDF5 compression level (1-9)")
    parser.add_argument("--compress", dest="compress", action=argparse.BooleanOptionalAction,
                        default=bool(defaults["compress_output"]), help="Apply HDF5 compression at all")
    parser.add_argument("--workers", type=int, default=int(defaults["workers"]),
                        help="Converter-wide logical CPU limit and export worker limit (0 = automatic)")
    parser.add_argument("--master-source", choices=PER_FILE_MASTER_MODES + GLOBAL_MASTER_MODES,
                        default=str(defaults["master_peak_source_mode"]), help="Master peak table source mode")
    parser.add_argument("--imported-peak-table", default=None,
                        help="Reusable master peak table (CSV/XLSX) for --master-source imported_table")
    parser.add_argument("--imported-half-width-bins", type=int,
                        default=int(defaults["imported_peak_half_width_bins"]), help="Imported table half width (bins)")
    parser.add_argument("--export-peak-table", action=argparse.BooleanOptionalAction,
                        default=bool(defaults["export_final_peak_table"]), help="Export reusable master peak table file")
    parser.add_argument("--peak-table-format", choices=("csv", "xlsx"),
                        default=str(defaults["export_final_peak_table_format"]).lower(), help="Peak table export format")
    parser.add_argument("--peak-range", nargs="+", action="append", metavar="ARGS",
                        help="Peak-detection range as 'MASS_MIN MASS_MAX [NUM_PEAKS]' m/z (repeatable)")
    parser.add_argument("--gwindow", type=int, default=None, metavar="BINS", help="Henderson Gaussian window (positive bins; even widths supported)")
    parser.add_argument("--gsigma", type=float, default=None, help="Gaussian smoothing sigma")
    parser.add_argument("--d2window", type=int, default=None, metavar="BINS", help="D2 window (odd bins)")
    parser.add_argument("--boundary-mode", choices=("d2_zone",),
                        default="d2_zone", help="Henderson inflection boundaries and raw integration")
    parser.add_argument("--detection-mode", choices=("d2_zones",),
                        default="d2_zones", help="Peak detection mode")
    parser.add_argument("--minimum-snr", type=float, default=0.0,
                        help="Minimum SNR gate (enables the SNR filter when > 0)")
    parser.add_argument("--decimal-filter-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--decimal-lower-bound", type=float, default=0.0)
    parser.add_argument("--decimal-upper-bound", type=float, default=1.0)
    parser.add_argument("--consensus-tolerance-mz", type=float, default=None)
    parser.add_argument("--consensus-min-region-support", type=int, default=None)
    parser.add_argument("--consensus-min-image-support", type=int, default=None)
    parser.add_argument("--sampled-grid-size-pixels", type=int, default=None)
    parser.add_argument("--roi", nargs=2, action="append", metavar=("INPUT", "ROI_FILE"),
                        help="ROI coordinate file for one input (repeatable; for *-roi master modes)")
    parser.add_argument("--roi-coordinate-base", type=int, default=int(defaults["roi_coordinate_base"]),
                        choices=(0, 1), help="ROI coordinate base (0 or 1)")
    parser.add_argument("--reference", metavar="INPUT", help="Reference input path or unique filename (default: first input, or recipe reference)")
    parser.add_argument("--peak-ranges-json", metavar="FILE", help="JSON list of per-range Henderson and consensus settings")
    parser.add_argument("--alignment", default=None, metavar="FILE",
                        help="Alignment recipe JSON (as saved by the GUI)")
    parser.add_argument("--centroid-tolerance-mz", type=float,
                        default=float(defaults["imzml_centroid_tolerance_mz"]),
                        help="Centroid axis matching tolerance (m/z)")
    parser.add_argument("--validate-outputs", action=argparse.BooleanOptionalAction, default=True,
                        help="Validate every written HDF5 against the canonical schema")


def _main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``python -m converter`` (subcommands; bare call = GUI)."""
    defaults = load_user_settings()
    parser = argparse.ArgumentParser(
        prog="python -m converter",
        description=f"{APP_NAME} v{SCRIPT_VERSION} (HDF5 schema {HDF5_SCHEMA_VERSION}).",
    )
    sub = parser.add_subparsers(dest="command")

    convert_parser = sub.add_parser("convert", help="Batch convert inputs to canonical HDF5")
    _add_convert_arguments(convert_parser, defaults)

    validate_parser = sub.add_parser("validate", help="Validate a canonical HDF5 output")
    validate_parser.add_argument("hdf5", help="HDF5 file to validate")

    info_parser = sub.add_parser("info", help="Inspect an input file")
    info_parser.add_argument("input", help="Input file to inspect")

    sub.add_parser("version", help="Print converter and schema versions")

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in {"convert", "validate", "info", "version", "-h", "--help"}:
        argv.insert(0, "convert")
    if not argv:
        return None  # caller falls back to the GUI
    try:
        namespace = parser.parse_args(argv)
    except SystemExit as exc:  # argparse already printed help/errors
        return int(getattr(exc, "code", 0) or 0)

    command = namespace.command
    if command == "version":
        print(f"{APP_NAME} v{SCRIPT_VERSION}")
        print("Peak detection/integration: Henderson MATLAB; centroid m/z: intensity-weighted mean")
        from .native_reader import decoder_status
        with redirect_stdout(sys.stderr):
            status = decoder_status()
        print(f"V3 acquisition reader: {status['acquisition_reader']}")
        print(f"V3 decoder: {status['decoder']} ({status['library_version'] or 'no shared library loaded'})")
        print(f"V3 library: {status['library_path'] or 'none'}; Ionoptika .NET DLL: not used")
        print(f"converter: {SCRIPT_VERSION} | hdf5 schema: {HDF5_SCHEMA_VERSION}")
        from .hdf5_layout_tables import LAYOUT_ID
        print(f"HDF5 output layout: {LAYOUT_ID}")
        from .native_alignment import alignment_status
        alignment = alignment_status()
        print(f"Alignment: {alignment['backend']} ({alignment['version'] or 'no C alignment kernel loaded'})")
        for name, version in sorted(scientific_library_versions().items()):
            print(f"  {name}: {version}")
        return 0
    if command == "validate":
        summary = validate_canonical_hdf5(str(namespace.hdf5))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if command == "info":
        with redirect_stdout(sys.stderr), open_data_source(str(namespace.input)) as reader:
            info = reader.info
            payload = {
                "path": info.path,
                "format": info.format_name,
                "representation": info.spectrum_representation,
                "xpixels": int(info.xpixels),
                "ypixels": int(info.ypixels),
                "layers": int(info.layers),
                "mz_first": float(info.mz_axis[0]) if info.mz_axis.size else None,
                "mz_last": float(info.mz_axis[-1]) if info.mz_axis.size else None,
                "mz_points": int(info.mz_axis.size),
                "polarity": str(info.polarity or ""),
            }
            if info.format_name == "ionoptika_v3":
                from .native_reader import decoder_status
                payload["v3_reader"] = decoder_status()
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if command == "convert":
        # Fill range/detector defaults the GUI keeps in per-range tk vars.
        namespace.gwindow = int(namespace.gwindow if namespace.gwindow is not None else defaults.get("range_gwindow", 7))
        namespace.gsigma = float(namespace.gsigma if namespace.gsigma is not None else defaults.get("range_gsigma", 1.0))
        namespace.d2window = int(namespace.d2window if namespace.d2window is not None else defaults.get("range_d2window", 21))
        namespace.decimal_filter_enabled = bool(
            namespace.decimal_filter_enabled
            if namespace.decimal_filter_enabled is not None
            else defaults.get("decimal_filter_enabled", False)
        )
        namespace.consensus_tolerance_mz = float(
            namespace.consensus_tolerance_mz
            if namespace.consensus_tolerance_mz is not None
            else defaults.get("consensus_tolerance_mz", 0.02)
        )
        namespace.consensus_min_region_support = int(
            namespace.consensus_min_region_support
            if namespace.consensus_min_region_support is not None
            else defaults.get("consensus_min_region_support", 2)
        )
        namespace.consensus_min_image_support = int(
            namespace.consensus_min_image_support
            if namespace.consensus_min_image_support is not None
            else defaults.get("consensus_min_image_support", 1)
        )
        for key, default_key in (
            ("sampled_grid_size_pixels", "sampled_grid_size_pixels"),
        ):
            if getattr(namespace, key) is None:
                setattr(namespace, key, defaults.get(default_key))
        # Native-only reading must be on for the V3 worker subprocesses too.
        os.environ["IMS_CONVERTER_NATIVE_READER"] = "1"
        try:
            with CpuBudget() as budget:
                requested = namespace.workers
                namespace.workers = budget.apply(requested)
                _log(f"Converter CPU limit: {namespace.workers} logical CPU(s) "
                     f"(requested: {requested or 'auto'}, available at launch: {budget.capacity}).")
                plan = _build_plan(namespace, defaults)
                outputs = _run_conversion(plan, namespace)
        except (ValueError, FileNotFoundError, ConversionCancelled) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Converted {len(plan.input_paths)} input(s) -> {len(outputs)} HDF5 file(s)")
        return 0
    return 0

def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI error boundary, including info/validate and installed entry points."""
    try:
        return _main(argv)
    except (OSError, ValueError, ConversionCancelled) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Conversion interrupted.", file=sys.stderr)
        return 130
