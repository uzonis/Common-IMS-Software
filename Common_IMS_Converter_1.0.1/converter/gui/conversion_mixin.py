from __future__ import annotations
from ..bin_alignment import plan_reference_axis
from ..reader_settings import normalize_reader_mode, positive_chunk_size, reader_mode_label

"""Export-plan validation, conversion dispatch and progress handling."""

import json
import os
import threading
import time
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from ..peak_provenance import image_details
import tkinter as tk
from tkinter import messagebox

from ..alignment import determine_common_valid_slice
from .. import filters
from ..data_sources import open_data_source
from ..data_sources.factory import detect_source_format
from ..generic_conversion import convert_reader_to_canonical_hdf5
from ..orchestration import generate_global_master_table_for_plan
from ..models import BatchExportPlan, ConversionCancelled, ExportSettings, PeakPickingSettings
from ..layer_selection import parse_layer_selection, layer_expression_is_all, normalize_layer_expression
from ..diagnostics import diagnostic_event
from ..peak_config import (
    master_table_cache_key,
    normalize_peak_range_settings,
    peak_range_tuples_from_settings,
    reviewed_master_result_for_plan,
    reviewed_per_file_results_for_plan,
    validate_peak_ranges_against_axis,
)
from ..peak_tables import export_master_peak_table_to_file
from ..packages import scientific_library_versions
from ..settings import HDF5_SCHEMA_VERSION, ROW_BLOCK_TARGET_MIB, SCRIPT_VERSION
from ..utils import array_sha256, describe_multicore_mode, make_json_safe, resolve_workers_per_file
from ..v3_canonical_conversion import convert_v3_plan_item_to_canonical_hdf5
from ..resource_scheduler import jobs_for_plan, run_image_waves


def _peak_stats_from_master_result(result: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metadata = dict((result or {}).get("source_metadata") or {})
    if isinstance(metadata.get("peak_stats"), list):
        return [dict(item) for item in metadata["peak_stats"]]
    consensus = metadata.get("consensus")
    if isinstance(consensus, dict) and isinstance(consensus.get("clusters"), list):
        return [dict(item) for item in consensus["clusters"]]
    if isinstance(metadata.get("clusters"), list):
        return [dict(item) for item in metadata["clusters"]]
    return []


def _output_stem(path: str, source_format: str) -> str:

    return Path(path).stem


from ..output_paths import reserve_output_path as _noncolliding_output_path

class ConversionMixin:
    def _validated_peak_ranges(self, final_mass_axis: np.ndarray, enabled: bool, *, single_mass=False) -> List[Dict[str, Any]]:
        if not enabled:
            return []
        configured = [dict(item) for item in self.peak_ranges]
        if not configured:
            configured = [{
                "mass_min": float(final_mass_axis[0]),
                "mass_max": float(final_mass_axis[-1]),
                "num_peaks_limit": 500,
                "gwindow": 31,
                "gsigma": 5.0,
                "d2window": 21,
                "boundary_mode": "d2_constrained_half_apex",
                "detection_mode": "d2_zones",
                "snr_filter_enabled": False,
                "minimum_snr": 0.0,
                "decimal_filter_enabled": False,
                "decimal_lower_bound": 0.0,
                "decimal_upper_bound": 1.0,
                "consensus_tolerance_mz": 0.02,
                "consensus_min_region_support": 2,
                "consensus_min_image_support": 1,
            }]

        axis_lo = float(final_mass_axis[0])
        axis_hi = float(final_mass_axis[-1])
        clipped: List[Dict[str, Any]] = []
        for index, config in enumerate(configured, start=1):
            lower = max(float(config["mass_min"]), axis_lo)
            upper = min(float(config["mass_max"]), axis_hi)
            if upper < lower or (upper == lower and not single_mass):
                self.log(f"Warning: peak-detection range {index} is outside the exported m/z interval and was skipped.")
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
                self.log("Warning: " + warning)

        # Range numbers are also the concatenation order for individual-range
        # centroid HDF5 data. Require ascending m/z order so the reconstructed
        # feature axis remains strictly increasing for downstream readers.
        for index in range(1, len(normalized)):
            if float(normalized[index]["mass_min"]) < float(normalized[index - 1]["mass_min"]):
                raise ValueError(
                    "Peak-detection ranges must be entered in ascending m/z order. "
                    f"Range {index + 1} starts below range {index}."
                )

        # Overlapping independently configured ranges can create duplicate master
        # features with different thresholds. Require a unique ownership interval.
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

    def build_export_plan(self, do_peak: bool, save_raw: bool) -> BatchExportPlan:
        """Validate GUI state and capture an immutable conversion plan."""
        if self.reference_mass is None or self.aligned_sum_data is None:
            self.load_sumspectra_for_alignment(force=False)
        if not self.meta_paths:
            raise ValueError("No input files are selected.")
        if len(self.meta_paths) != self.aligned_sum_data.shape[1]:
            raise ValueError("Selected inputs no longer match the loaded total-spectrum matrix.")
        if len(self.operations_by_spec) != len(self.meta_paths):
            raise ValueError("Alignment operations are out of sync with the selected inputs.")

        missing = [path for path in self.meta_paths if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError("Missing input file(s):\n" + "\n".join(missing[:10]))
        output_dir = self.output_dir.get().strip()
        if not output_dir:
            raise ValueError("No output folder is selected.")
        os.makedirs(output_dir, exist_ok=True)
        if not os.path.isdir(output_dir) or not os.access(output_dir, os.W_OK):
            raise ValueError(f"Output folder is not writable: {output_dir}")

        representations = list(self.spectrum_representations or [])
        if not representations:
            raise ValueError("Input spectrum representation has not been loaded.")
        representation = representations[0]
        if any(value != representation for value in representations):
            raise ValueError("Profile and centroid inputs must be converted in separate batches.")

        if representation == "profile":
            final_i0, final_i1 = determine_common_valid_slice(self.aligned_sum_data)
        else:
            final_i0, final_i1 = 0, int(self.reference_mass.size)
        if final_i1 - final_i0 <= 0:
            raise ValueError("The selected inputs have no usable common m/z interval.")
        final_mass_axis = np.asarray(self.reference_mass[final_i0:final_i1], dtype=np.float64)

        effective_peak_detection = bool(do_peak and representation == "profile")
        # Already-centroided sources bypass profile peak detection, but the
        # numbered mass ranges still define how their feature columns are
        # partitioned in /centroid/peakpicking/range and optional individual-range
        # centroid matrices.
        continuous_storage = self.continuous_storage.get() if hasattr(self,"continuous_storage") else "combined"
        if continuous_storage not in {"combined","individual_ranges"}:raise ValueError("Invalid continuous storage mode.")
        range_configuration_needed = bool(effective_peak_detection or representation == "centroid" or save_raw and continuous_storage=="individual_ranges")
        single_bif6_mass = final_mass_axis.size == 1 and set(self.input_formats) == {"iontof_bif6"}
        range_settings = self._validated_peak_ranges(final_mass_axis, range_configuration_needed, single_mass=single_bif6_mass)
        peak_ranges = peak_range_tuples_from_settings(range_settings) if range_settings else []

        mode = self._get_master_peak_mode()
        allowed_modes = {
            "spatial_consensus_grid",
            "spatial_consensus_roi",
            "per_file_spatial_consensus_grid",
            "per_file_spatial_consensus_roi",
            "per_file",
            "all_sumspectra",
            "imported_table",
        }
        if mode not in allowed_modes:
            raise ValueError(f"Unsupported master-peak source: {mode}")
        imported_path = self.imported_peak_table_path.get().strip() or None
        if effective_peak_detection and mode == "imported_table":
            if not imported_path or not os.path.isfile(imported_path):
                raise FileNotFoundError("Select an existing CSV/XLSX reusable master peak table.")
        if effective_peak_detection and mode in ("spatial_consensus_roi", "per_file_spatial_consensus_roi"):
            missing_roi = [path for path in self.meta_paths if not self.roi_files_by_meta.get(path)]
            if missing_roi:
                raise ValueError(
                    "ROI spatial consensus requires at least one ROI coordinate file for every input. Missing for:\n"
                    + "\n".join(Path(path).name for path in missing_roi[:10])
                )
            absent = []
            for source_path in self.meta_paths:
                value = self.roi_files_by_meta.get(source_path) or []
                roi_paths = [str(value)] if isinstance(value, str) else [str(v) for v in value]
                absent.extend([roi for roi in roi_paths if not os.path.isfile(roi)])
            if absent:
                raise FileNotFoundError("Missing ROI file(s):\n" + "\n".join(absent[:10]))


        selected_workers = int(self.workers.get())
        if selected_workers < 0:
            raise ValueError("Maximum CPU workers must be 0 (automatic) or a positive integer.")
        requested_workers = None if selected_workers == 0 else selected_workers
        budget = getattr(self, "_cpu_budget", None)
        resolved_workers = len(budget.cpus) if budget is not None else resolve_workers_per_file(requested_workers)
        self.log(describe_multicore_mode(resolved_workers))
        compression = None if not self._compress_output_requested() else self._compression_algorithm()
        compression_level = self._compression_level_requested()
        export_precision = self._export_precision_value()
        if compression and filters.plugin_algorithm(compression):
            self.log(
                f"Note: '{compression}' is an HDF5 plugin filter - readers need the "
                "hdf5plugin package (or plugin libraries on HDF5_PLUGIN_PATH, see MATLAB_HDF5.md)."
            )

        # Validate the human-facing one-based layer expression against every source.
        layer_expression = normalize_layer_expression(self.layer_selection_expression.get())
        selected_by_path = {}
        for path in self.meta_paths:
            with open_data_source(path, centroid_tolerance_mz=float(self.imzml_centroid_tolerance_mz.get())) as reader:
                selected_by_path[path] = parse_layer_selection(layer_expression, int(reader.info.layers))
        first_selected_layers = selected_by_path[self.meta_paths[0]]
        compatibility_all_layers = layer_expression_is_all(layer_expression)
        compatibility_layer_index = int(first_selected_layers[0])

        if representation == "profile" and not save_raw and not effective_peak_detection:
            raise ValueError("Nothing is selected for profile input: enable continuous data and/or peak picking.")

        export = ExportSettings(
            layer_index=compatibility_layer_index,
            export_all_layers=compatibility_all_layers,
            layer_selection_expression=layer_expression,
            compression=compression,
            compression_level=compression_level,
            export_precision=export_precision,
            workers=resolved_workers,
            save_continuous=bool(save_raw and representation == "profile"),
            continuous_storage=continuous_storage,
            v3_reader_mode=normalize_reader_mode(self.v3_reader_mode.get()),
            image_chunk_size=positive_chunk_size(self.image_chunk_size.get()),
            row_block_target_mib=ROW_BLOCK_TARGET_MIB,
            imzml_centroid_tolerance_mz=float(self.imzml_centroid_tolerance_mz.get()),
            acquisition_metadata_overrides={path: dict(values) for path, values in self.acquisition_metadata_overrides.items()},
        )
        first_range = range_settings[0] if range_settings else {}
        peak = PeakPickingSettings(
            enabled=effective_peak_detection,
            master_table_mode=mode,
            peak_ranges=peak_ranges,
            peak_range_settings=range_settings,
            imported_peak_table_path=imported_path,
            imported_peak_half_width_bins=max(0, int(self.imported_peak_half_width_bins.get())),
            sampled_grid_size_pixels=max(1, int(self.sampled_grid_size_pixels.get())),
            sampled_use_alignment=bool(self.sampled_use_alignment.get()),
            roi_files_by_input={path: list(values) if isinstance(values, (list, tuple)) else [str(values)] for path, values in self.roi_files_by_meta.items()},
            roi_coordinate_base=int(self.roi_coordinate_base.get()),
            v3_region_reader_mode=export.v3_reader_mode,
            export_final_peak_table=bool(self.export_final_peak_table.get()),
            export_final_peak_table_format=str(self.export_final_peak_table_format.get()).lower(),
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
        if peak.v3_region_reader_mode not in {"single", "multi"}:
            raise ValueError("V3 reader mode must be Single reader or Multi reader.")
        # 0.7.0: the native ims_native reader is the only V3 read path; worker
        # subprocesses get it via env so they never see a vendor path.
        os.environ["IMS_CONVERTER_NATIVE_READER"] = "1"
        os.environ["IMS_CONVERTER_DIAGNOSTICS"] = "1"
        os.environ["IMS_CONVERTER_VERBOSE_READS"] = "1" if bool(self.diagnostic_verbose_reads.get()) else "0"
        diagnostic_event(
            "export_plan_built",
            "Validated export plan",
            inputs=len(self.meta_paths),
            layer_expression=layer_expression,
            v3_region_reader_mode=peak.v3_region_reader_mode,
            workers=resolved_workers,
        )

        return BatchExportPlan(
            input_paths=list(self.meta_paths),
            spectrum_names=list(self.spectrum_names),
            reference_input_path=str(self.reference_input_path.get() or self.meta_paths[0]),
            reference_polarity=str(self.reference_polarity),
            output_dir=output_dir,
            reference_mass=(
                self.reference_mass if any(self.operations_by_spec) or getattr(self, "_legacy_reference_mass", None) is None
                else self._legacy_reference_mass
            ).copy(),
            reference_time=np.asarray(self.reference_time, dtype=np.float64).copy(),
            aligned_sum_data=self.aligned_sum_data.copy(),
            operations_by_spec=[[dict(operation) for operation in operations] for operations in self.operations_by_spec],
            export=export,
            peak=peak,
            final_i0=int(final_i0),
            final_i1=int(final_i1),
            final_n_bins=int(final_i1 - final_i0),
            created_utc=datetime.now(timezone.utc).isoformat(),
            input_formats=list(self.input_formats),
            input_shapes=[dict(item) for item in self.input_shapes],
            spectrum_representations=representations,
        )

    @staticmethod
    def _region_progress_bar(fraction, width=22):
        """Stable, terminal-inspired percentage bar (no Unicode font requirement)."""
        filled = max(0, min(width, int(round(float(fraction) * width))))
        return "[" + "#" * filled + "-" * (width - filled) + "]"

    def _reset_region_file_rows(self, paths):
        """Populate one row for every input before parallel extraction starts."""
        tree = getattr(self, "region_file_tree", None)
        if tree is None:
            return
        for item in tree.get_children():
            tree.delete(item)
        self._region_display_labels = {}
        for index, path in enumerate(paths, 1):
            name = os.path.basename(str(path)) or str(path)
            self._region_display_labels[index] = name
            tree.insert("", "end", iid=str(index), values=(
                name, "0 / ?", self._region_progress_bar(0) + "   0%", "Queued",
            ))

    def update_region_peak_progress(
        self, image_index, total_images, region_index, total_regions,
        image_name, region_name, local_peak_count, total_candidate_count,
    ):
        if getattr(self, "preview_cancel_event", None) is not None and self.preview_cancel_event.is_set():
            return
        now = time.monotonic()
        fraction = (region_index / total_regions) if total_regions else 0.0
        if not hasattr(self, "_region_file_progress"):
            self._region_file_progress = {}
        self._region_file_progress[int(image_index)] = max(
            self._region_file_progress.get(int(image_index), 0.0),
            max(0.0, min(1.0, fraction)),
        )
        tree = getattr(self, "region_file_tree", None)
        row_id = str(int(image_index))
        if tree is not None:
            if not tree.exists(row_id):
                tree.insert("", "end", iid=row_id)
            fraction_display = self._region_file_progress[int(image_index)]
            name = getattr(self, "_region_display_labels", {}).get(int(image_index), image_name)
            state = "Done" if fraction_display >= 1.0 else ("Working" if region_index > 0 else "Preparing")
            region_text = f"{min(int(region_index), int(total_regions)):,} / {int(total_regions):,}" if total_regions else "0 / ?"
            tree.item(row_id, values=(name, region_text,
                f"{self._region_progress_bar(fraction_display)} {fraction_display*100:3.0f}%", state))
        complete = (len(self._region_file_progress) >= total_images and
                    all(x >= 1.0 for x in self._region_file_progress.values()))
        if not complete and now - self._last_region_progress_update < 0.075:
            return
        self._last_region_progress_update = now
        # Completion events may arrive out of order with parallel images.
        overall = min(1.0, sum(self._region_file_progress.values()) / max(1, int(total_images)))
        self.region_progress["value"] = overall * 100.0
        if region_index <= 0:
            detail = f"Input {image_index}/{total_images}: {image_name} — preparing {total_regions:,} region(s)"
        else:
            detail = (
                f"Input {image_index}/{total_images}: {image_name} | region {region_index:,}/{total_regions:,}: "
                f"{region_name} | local peaks: {local_peak_count:,} | candidates: {total_candidate_count:,} | "
                f"overall {overall * 100:.1f}%"
            )
        self.region_progress_label.config(text=detail)
        self.status_bar.config(text=f"Building spatial-consensus master table: {overall * 100:.1f}%")
        self.root.update_idletasks()

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Human duration for completion log lines (1.5s .. 2h 04m)."""
        seconds = max(0.0, float(seconds))
        if seconds < 10:
            return f"{seconds:.1f}s"
        if seconds < 60:
            return f"{seconds:.0f}s"
        minutes, sec = divmod(int(round(seconds)), 60)
        if minutes < 60:
            return f"{minutes}m {sec:02d}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m"

    @staticmethod
    def _format_remaining(seconds: float) -> str:
        seconds = max(0, int(round(seconds)))
        if seconds >= 3600:
            return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"
        if seconds >= 60:
            return f"{seconds // 60}m {seconds % 60:02d}s"
        return f"{seconds}s"

    def update_progress(self, file_index, total_files, current, total):
        """Report concurrent-file progress and aggregate processing rate/ETA."""
        now = time.monotonic()
        file_index = int(file_index)
        total_files = max(1, int(total_files))
        current = max(0, int(current))
        total = max(1, int(total))
        if not hasattr(self, "_file_conversion_progress"):
            self._file_conversion_progress = {}
            self._conversion_start_monotonic = now
        previous_done = self._file_conversion_progress.get(file_index, (0, total))[0]
        self._file_conversion_progress[file_index] = (max(previous_done, min(current, total)), total)
        # Weight by pixels rather than files so that one tiny finished image
        # does not make a large unfinished image appear nearly complete.
        processed_pixels = sum(done for done, _count in self._file_conversion_progress.values())
        total_pixels = sum(count for _done, count in self._file_conversion_progress.values())
        overall = min(1.0, processed_pixels / max(1, total_pixels))
        complete = overall >= 1.0
        if not complete and now - self._last_progress_update < 0.12:
            return
        self._last_progress_update = now
        elapsed = max(0.001, now - self._conversion_start_monotonic)
        rate = processed_pixels / elapsed
        remaining = elapsed * (1.0 - overall) / overall if overall > 0.001 else None
        eta = self._format_remaining(remaining) if remaining is not None else "calculating…"
        self.progress["value"] = overall * 100.0
        self.progress_label.config(
            text=(
                f"File {file_index}/{total_files}: {current:,}/{total:,} pixels | "
                f"Overall {overall * 100:.1f}% | {rate:,.0f} pixels/s | ETA {eta}"
            )
        )
        started = sum(done > 0 for done, _total in self._file_conversion_progress.values())
        self.status_bar.config(text=f"Converting {started}/{total_files} image(s) started; {overall * 100:.1f}% overall — ETA {eta}")
        self.root.update_idletasks()

    def start_conversion(self):
        if self.is_converting:
            return
        if not self.meta_paths:
            messagebox.showerror("Conversion", "Select at least one imaging-MS input.")
            return
        if not self.output_dir.get().strip():
            messagebox.showerror("Conversion", "Select an output folder.")
            return
        try:
            self.parse_mass_range()
        except ValueError as exc:
            messagebox.showerror("Conversion", str(exc))
            return
        if bool(self.save_raw.get()) and not self.mass_min.get().strip() and not self.mass_max.get().strip():
            if not messagebox.askyesno(
                "No output mass filter",
                "No output m/z filter is set. Continuous profile files can become very large. Continue?",
                icon="warning",
            ):
                return

        do_peak = bool(self.enable_peak_picking.get())
        save_continuous = bool(self.save_raw.get())
        try:
            self.load_sumspectra_for_alignment(force=False)
            plan = self.build_export_plan(do_peak=do_peak, save_raw=save_continuous)
        except Exception as exc:
            messagebox.showerror("Conversion", f"Could not prepare conversion:\n\n{exc}")
            return

        if plan.peak.enabled and plan.peak.master_table_mode in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi"):
            locked_per_file = reviewed_per_file_results_for_plan(plan, self.per_file_peak_preview_cache)
            if locked_per_file is None:
                self.show_page("review")
                self.begin_per_file_review_before_conversion(plan)
                return
            self._begin_conversion(plan, locked_per_file_results=locked_per_file)
            return

        locked_master = None
        if plan.peak.enabled:
            locked_master = reviewed_master_result_for_plan(plan, self.master_peak_preview_cache)
            if locked_master is not None:
                self.log(
                    f"Validated reviewed master table ({len(locked_master.get('mzs', [])):,} peaks). "
                    "Regional/global master-table extraction will be skipped."
                )
            elif self.master_peak_preview_cache is not None:
                self.log("The reviewed master table is stale; a new master table will be generated.")
        self._begin_conversion(plan, locked_reviewed_master=locked_master)

    def _begin_conversion(
        self,
        plan: BatchExportPlan,
        *,
        locked_reviewed_master: Optional[Dict[str, Any]] = None,
        locked_per_file_results: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Start conversion after any required interactive review is complete."""
        if self.is_converting:
            return
        budget = getattr(self, "_cpu_budget", None)
        if budget is not None:
            plan = replace(plan, export=replace(plan.export, workers=len(budget.cpus)))
        self.log_text.delete("1.0", tk.END)
        self.cancel_event.clear()
        self._last_progress_update = 0.0
        self._last_region_progress_update = 0.0
        self._file_conversion_progress = {}
        for index, shape in enumerate(plan.input_shapes or []):
            try:
                layers = parse_layer_selection(
                    plan.export.layer_selection_expression, int(shape["layers"])
                )
                estimated_pixels = (int(shape["xpixels"]) * int(shape["ypixels"]) * len(layers))
                self._file_conversion_progress[index + 1] = (0, max(1, estimated_pixels))
            except (KeyError, ValueError, TypeError):
                pass
        self._region_file_progress = {}
        self._reset_region_file_rows(plan.input_paths)
        self._conversion_start_monotonic = time.monotonic()
        self.is_converting = True
        self.convert_btn.config(state=tk.DISABLED)
        self.cancel_btn.config(state=tk.NORMAL)
        self.region_progress["value"] = 0
        self.region_progress_label.config(text="Master peak table: waiting…")
        self.progress["value"] = 0
        self.progress_label.config(text="Starting batch conversion…")
        self.status_bar.config(text="Conversion in progress…")
        if locked_per_file_results is not None:
            self.log(f"Using {len(locked_per_file_results)} reviewed per-file peak tables.")
        self.conversion_thread = threading.Thread(
            target=self.run_conversion,
            args=(plan, locked_reviewed_master, locked_per_file_results),
            daemon=True,
        )
        self.conversion_thread.start()

    def run_conversion(
        self,
        plan: BatchExportPlan,
        locked_reviewed_master: Optional[Dict[str, Any]] = None,
        locked_per_file_results: Optional[List[Dict[str, Any]]] = None,
    ):
        h5_outputs: List[str] = []
        try:
            master_result = locked_reviewed_master
            if plan.peak.enabled and plan.peak.master_table_mode in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi"):
                if not isinstance(locked_per_file_results, list) or len(locked_per_file_results) != len(plan.input_paths):
                    raise ValueError(
                        "Per-file conversion requires one approved peak table for every input. "
                        "Return to Peak review and inspect all tables."
                    )
                self.root.after(0, self.region_progress.__setitem__, "value", 100)
                self.root.after(
                    0,
                    lambda: self.region_progress_label.config(
                        text=f"Reviewed {len(locked_per_file_results)} per-file peak tables reused."
                    ),
                )
            if plan.peak.enabled and plan.peak.master_table_mode not in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi") and master_result is None:
                master_result = generate_global_master_table_for_plan(
                    plan,
                    cancel_event=self.cancel_event,
                    log_callback=lambda message: self.root.after(0, self.log, message),
                    progress_callback=lambda *values: self.root.after(0, self.update_region_peak_progress, *values),
                    spatial_candidate_cache=self.spatial_candidate_preview_cache,
                )
            elif master_result is not None:
                self.root.after(0, self.log, "Using the reviewed/applied global master peak table.")
                self.root.after(0, self.region_progress.__setitem__, "value", 100)
                self.root.after(
                    0,
                    lambda: self.region_progress_label.config(
                        text="Reviewed master peak table reused; extraction skipped."
                    ),
                )

            final_axis = plan.reference_mass[plan.final_i0:plan.final_i1]
            exported_master_path = None
            if (
                plan.peak.enabled
                and plan.peak.export_final_peak_table
                and master_result is not None
                and master_result.get("peaktable") is not None
                and master_result.get("mzs") is not None
            ):
                extension = plan.peak.export_final_peak_table_format
                output = Path(plan.output_dir) / (
                    f"master_peak_table_{plan.peak.master_table_mode}_"
                    f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.{extension}"
                )
                exported_master_path = export_master_peak_table_to_file(
                    str(output),
                    master_result["peaktable"],
                    master_result["mzs"],
                    final_axis,
                    source_metadata=master_result.get("source_metadata"),
                )
                self.root.after(0, self.log, f"Exported reusable master peak table: {exported_master_path}")

            exported_per_file_paths: List[str] = []
            if (
                plan.peak.enabled
                and plan.peak.master_table_mode in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi")
                and plan.peak.export_final_peak_table
                and locked_per_file_results is not None
            ):
                extension = plan.peak.export_final_peak_table_format
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                for file_index, result in enumerate(locked_per_file_results):
                    stem = Path(plan.input_paths[file_index]).stem
                    output = Path(plan.output_dir) / f"{stem}_peak_table_{timestamp}.{extension}"
                    exported = export_master_peak_table_to_file(
                        str(output),
                        result["peaktable"],
                        result["mzs"],
                        final_axis,
                        source_metadata=result.get("source_metadata"),
                    )
                    exported_per_file_paths.append(exported)
                    self.root.after(0, self.log, f"Exported per-file peak table: {exported}")

            manifest: Dict[str, Any] = {
                "status": "in_progress",
                "script_version": SCRIPT_VERSION,
                "hdf5_schema_version": HDF5_SCHEMA_VERSION,
                "scientific_libraries": scientific_library_versions(),
                "created_utc": plan.created_utc,
                "input_files": list(plan.input_paths),
                "input_formats": list(plan.input_formats or []),
                "spectrum_representations": list(plan.spectrum_representations or []),
                "internal_reference_input": plan.reference_input_path,
                "reference_mass_sha256_float64_le": array_sha256(plan.reference_mass),
                "final_i0": plan.final_i0,
                "final_i1": plan.final_i1,
                "export_settings": make_json_safe(plan.export.__dict__),
                "peak_settings": make_json_safe(plan.peak.__dict__),
                "final_master_peak_table_export": exported_master_path,
                "per_file_peak_table_exports": exported_per_file_paths,
                "outputs": [],
            }

            total_files = len(plan.input_paths)
            # Reserve all output basenames in order before launching concurrent
            # jobs; otherwise two identical source stems might race.
            assigned_output_paths = []
            reserved_outputs = set()
            for file_index, source_path in enumerate(plan.input_paths):
                source_format = (plan.input_formats[file_index] if plan.input_formats
                                 else detect_source_format(source_path))
                candidate = Path(_noncolliding_output_path(source_path, source_format, plan.output_dir, reserved_outputs))
                assigned_output_paths.append(str(candidate))

            def convert_one(file_index: int, allocated_workers: int):
                file_started = time.monotonic()
                if self.cancel_event.is_set():
                    raise ConversionCancelled("Batch conversion cancelled between input files.")
                worker_plan = replace(plan, export=replace(plan.export, workers=allocated_workers))
                source_path = plan.input_paths[file_index]
                source_format = (plan.input_formats[file_index] if plan.input_formats
                                 else detect_source_format(source_path))
                output_path = assigned_output_paths[file_index]
                self.root.after(0, self.log, "=" * 72)
                self.root.after(0, self.log, f"Converting {file_index + 1}/{total_files}: {source_path}")
                self.root.after(0, self.log, f"Output: {output_path}")

                progress = lambda current, total, fi=file_index + 1, tf=total_files: self.root.after(
                    0, self.update_progress, fi, tf, current, total
                )
                file_master_result = (
                    locked_per_file_results[file_index]
                    if plan.peak.enabled and plan.peak.master_table_mode in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi")
                    else master_result
                )
                if source_format == "ionoptika_v3":
                    result = convert_v3_plan_item_to_canonical_hdf5(
                        worker_plan,
                        file_index,
                        output_path,
                        master_result=file_master_result,
                        cancel_event=self.cancel_event,
                        progress_callback=progress,
                        log_callback=lambda message: self.root.after(0, self.log, message),
                    )
                else:
                    with open_data_source(
                        source_path,
                        centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
                    ) as reader:
                        source_layers = parse_layer_selection(plan.export.layer_selection_expression, int(reader.info.layers))
                        stats = _peak_stats_from_master_result(file_master_result)
                        result = convert_reader_to_canonical_hdf5(
                            reader,
                            output_path,
                            source_image_index=image_details(range(len(plan.input_paths)),plan.input_paths,plan.spectrum_names),
                            reference_mass_axis=plan.reference_mass if reader.info.spectrum_representation == "profile" else None,
                            aligned_sumspectrum=plan.aligned_sum_data[:, file_index] if reader.info.spectrum_representation == "profile" else None,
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
                            rows_per_block=8,
                            alignment_reference_axis=plan_reference_axis(plan) if reader.info.spectrum_representation=="profile" else None,
                            image_chunk_size=plan.export.image_chunk_size,
                            workers=allocated_workers,
                            centroid_tolerance_mz=plan.export.imzml_centroid_tolerance_mz,
                            layer_indices=source_layers,
                            metadata_overrides=(plan.export.acquisition_metadata_overrides or {}).get(source_path),
                            cancel_event=self.cancel_event,
                            progress_callback=progress,
                            log_callback=lambda message: self.root.after(0, self.log, message),
                        )
                result_paths = [str(item) for item in result]
                file_elapsed = time.monotonic() - file_started
                for item in result_paths:
                    self.root.after(0, self.log, f"Created HDF5: {item}")
                self.root.after(0, self.log, f"Converted {Path(source_path).stem} in {self._format_duration(file_elapsed)}")
                return {
                    "input": source_path,
                    "hdf5_files": result_paths,
                    "centroid_hdf5": next((item for item in result_paths if not item.endswith("_continuous.h5")), None),
                    "continuous_hdf5": next((item for item in result_paths if item.endswith("_continuous.h5")), None),
                    "per_file_peak_table_export": (
                        exported_per_file_paths[file_index]
                        if file_index < len(exported_per_file_paths) else None
                    ),
                }

            jobs = jobs_for_plan(
                plan, spatial=False,
                peak_results=(locked_per_file_results if locked_per_file_results is not None
                              else [master_result] * len(plan.input_paths) if master_result is not None
                              else None),
            )
            def completed_image(_index, item):
                # Preserve completed outputs if a later image is cancelled or
                # fails; results returned by run_image_waves remain input-ordered.
                manifest["outputs"].append(item)
                h5_outputs.extend(item["hdf5_files"])

            run_image_waves(
                jobs, cpu_slots=plan.export.workers or 1,
                task=convert_one, cancel_event=self.cancel_event,
                logger=lambda line: self.root.after(0, self.log, line),
                on_completed=completed_image,
            )

            manifest["status"] = "complete"
            manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
            manifest_path = Path(plan.output_dir) / f"imaging_ms_batch_manifest_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
            with manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(make_json_safe(manifest), handle, indent=2, sort_keys=True)
            self.root.after(0, self.log, f"Saved batch manifest: {manifest_path}")
            self.root.after(0, self.conversion_complete, h5_outputs, str(manifest_path))
        except ConversionCancelled as exc:
            self.root.after(0, self.conversion_cancelled, str(exc), h5_outputs)
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self.conversion_failed, f"Conversion failed: {exc}")

    def conversion_complete(self, h5_output_paths: List[str], manifest_path: str):
        started = getattr(self, "_conversion_start_monotonic", None)
        total_text = (
            f"Total conversion time: {self._format_duration(time.monotonic() - started)}"
            if started else "Total conversion time: n/a"
        )
        self.log("\n" + "=" * 60)
        self.log("CONVERSION COMPLETED SUCCESSFULLY")
        self.log("=" * 60)
        self.log(total_text)
        self.progress["value"] = 100
        self.progress_label.config(text="Conversion complete")
        self.status_bar.config(text="Conversion completed successfully")
        messagebox.showinfo(
            "Success",
            f"Exported {len(h5_output_paths)} HDF5 file(s).\n\n{total_text}\n\nManifest:\n{manifest_path}",
        )
        self.reset_ui()

    def conversion_cancelled(self, message: str, completed_outputs: List[str]):
        self.log("\n" + "=" * 60)
        self.log("CONVERSION CANCELLED")
        self.log(message)
        self.log(f"Completed HDF5 files retained: {len(completed_outputs)}")
        self.log("=" * 60)
        self.status_bar.config(text="Conversion cancelled")
        self.progress_label.config(text="Conversion cancelled")
        messagebox.showinfo(
            "Cancelled",
            f"{message}\n\nCompleted HDF5 files retained: {len(completed_outputs)}.",
        )
        self.reset_ui()

    def conversion_failed(self, error_msg):
        self.log("\n" + "=" * 60)
        self.log("CONVERSION FAILED")
        self.log(error_msg)
        self.log("=" * 60)
        self.status_bar.config(text="Conversion failed")
        messagebox.showerror("Error", error_msg)
        self.reset_ui()

    def cancel_conversion(self):
        if not self.is_converting:
            return
        self.cancel_event.set()
        self.cancel_btn.config(state=tk.DISABLED)
        self.status_bar.config(text="Cancellation requested; finishing the active operation…")
        self.progress_label.config(text="Cancellation requested…")
        self.log("Cancellation requested by user.")

    def reset_ui(self):
        self.is_converting = False
        self.convert_btn.config(state=tk.NORMAL)
        self.cancel_btn.config(state=tk.DISABLED)
        self.cancel_event.clear()
