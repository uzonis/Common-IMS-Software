from __future__ import annotations
"""Main Tkinter window assembled from focused mixins."""
import os, copy, threading, uuid
from typing import Any, Dict, List, Optional
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from ..settings import APP_NAME, SCRIPT_VERSION, SCRIPT_DIR
from ..cpu_affinity import CpuBudget, allowed_cpu_count
from ..diagnostics import write_session_header
from ..peak_boundary_shared import boundary_mode_label, detection_mode_label
from ..user_settings import load_user_settings
from .ui_mixin import UIMixin
from .review_mixin import ReviewMixin
from .input_alignment_mixin import InputAlignmentMixin
from .conversion_mixin import ConversionMixin

class MassSpecConverterGUI(UIMixin, ReviewMixin, InputAlignmentMixin, ConversionMixin):
    def __init__(self, root, *, cpu_budget=None):
        self.root = root
        self.root.title(f"{APP_NAME} v{SCRIPT_VERSION}")
        self.root.geometry("1180x820")
        self.root.minsize(980, 680)
        self.instance_id = os.environ.get("IMS_CONVERTER_INSTANCE_ID") or uuid.uuid4().hex[:12]
        self.user_defaults = load_user_settings()
        defaults = self.user_defaults

        self.meta_paths: List[str] = []
        self.input_display = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.layer_index = tk.IntVar(value=0)
        self.export_all_layers = tk.BooleanVar(value=True)
        self.layer_selection_expression = tk.StringVar(value=str(defaults["layer_selection_expression"]))
        self.compression = tk.StringVar(value=str(defaults["compression"]))
        self.compress_output = tk.BooleanVar(value=bool(defaults["compress_output"]))
        self.compression_level = tk.IntVar(value=int(defaults["compression_level"]))
        self.workers = tk.IntVar(value=int(defaults["workers"]))
        self._cpu_budget = cpu_budget
        self.cpu_worker_capacity = cpu_budget.capacity if cpu_budget is not None else allowed_cpu_count()
        if cpu_budget is not None:
            self._applied_worker_setting = max(0, self.workers.get())
            self.workers.set(self._applied_worker_setting)
            cpu_budget.apply(self._applied_worker_setting)
        self.mass_min = tk.StringVar(value=str(defaults["mass_min"]))
        self.mass_max = tk.StringVar(value=str(defaults["mass_max"]))
        self.enable_peak_picking = tk.BooleanVar(value=bool(defaults["enable_peak_picking"]))
        self.save_raw = tk.BooleanVar(value=bool(defaults["save_raw"]))
        self.use_global_master_peaks = tk.BooleanVar(value=False)
        self.master_peak_source_mode = tk.StringVar(value=str(defaults["master_peak_source_mode"]))
        self.imported_peak_table_path = tk.StringVar()
        self.imported_peak_half_width_bins = tk.IntVar(value=int(defaults["imported_peak_half_width_bins"]))
        self.sampled_grid_size_pixels = tk.IntVar(value=int(defaults["sampled_grid_size_pixels"]))
        self.sampled_use_alignment = tk.BooleanVar(value=bool(defaults["sampled_use_alignment"]))
        self.roi_coordinate_base = tk.IntVar(value=int(defaults["roi_coordinate_base"]))
        from ..reader_settings import reader_mode_label
        self.v3_reader_mode = tk.StringVar(value=reader_mode_label(defaults['v3_reader_mode']))
        self.v3_region_reader_mode = self.v3_reader_mode  # compatibility for existing review/cache code
        self.image_chunk_size = tk.StringVar(value=str(defaults['image_chunk_size']))
        self.diagnostic_verbose_reads = tk.BooleanVar(value=bool(defaults["diagnostic_verbose_reads"]))
        self.consensus_tolerance_mz = tk.DoubleVar(value=float(defaults["consensus_tolerance_mz"]))
        self.consensus_min_region_support = tk.IntVar(value=int(defaults["consensus_min_region_support"]))
        self.consensus_min_image_support = tk.IntVar(value=int(defaults["consensus_min_image_support"]))
        self.decimal_filter_enabled = tk.BooleanVar(value=bool(defaults["decimal_filter_enabled"]))
        self.decimal_lower_bound = tk.DoubleVar(value=float(defaults["decimal_lower_bound"]))
        self.decimal_upper_bound = tk.DoubleVar(value=float(defaults["decimal_upper_bound"]))
        self.export_final_peak_table = tk.BooleanVar(value=bool(defaults["export_final_peak_table"]))
        self.export_final_peak_table_format = tk.StringVar(value=str(defaults["export_final_peak_table_format"]))
        self.continuous_storage = tk.StringVar(value=str(defaults["continuous_storage"]))
        self.export_precision = tk.StringVar(value=str(defaults["export_precision"]))
        self.imzml_centroid_tolerance_mz = tk.DoubleVar(value=float(defaults["imzml_centroid_tolerance_mz"]))
        self.lock_mass_tolerance_mz = tk.DoubleVar(value=float(defaults["lock_mass_tolerance_mz"]))
        self.tuning_auto_y_scale = tk.BooleanVar(value=bool(defaults["tuning_auto_y_scale"]))

        # Starting values for a new peak-detection mass range. These variables are
        # shared by the Settings and Peak picking pages, so changing a default is
        # immediately visible in the range editor.
        self.range_min_var = tk.StringVar(value=str(defaults.get("range_mass_min", "")))
        self.range_max_var = tk.StringVar(value=str(defaults.get("range_mass_max", "")))
        self.range_peak_limit_var = tk.StringVar(value=str(defaults.get("range_peak_limit", 0)))
        self.range_d2_var = tk.StringVar(value=str(defaults.get("range_d2window", 7)))
        self.range_gwindow_var = tk.StringVar(value=str(defaults.get("range_gwindow", 7)))
        self.range_gsigma_var = tk.StringVar(value=str(defaults.get("range_gsigma", 1.0)))
        self.range_boundary_mode_var = tk.StringVar(
            value=boundary_mode_label(defaults.get("range_boundary_mode"))
        )
        self.range_detection_mode_var = tk.StringVar(
            value=detection_mode_label(defaults.get("range_detection_mode"))
        )
        self.range_snr_enabled_var = tk.BooleanVar(value=bool(defaults.get("range_snr_filter_enabled", False)))
        self.range_minimum_snr_var = tk.StringVar(value=str(defaults.get("range_minimum_snr", 0.0)))
        self.range_decimal_enabled_var = tk.BooleanVar(value=bool(defaults.get("range_decimal_filter_enabled", False)))
        self.range_decimal_lower_var = tk.StringVar(value=str(defaults.get("range_decimal_lower_bound", 0.0)))
        self.range_decimal_upper_var = tk.StringVar(value=str(defaults.get("range_decimal_upper_bound", 1.0)))
        self.range_consensus_tolerance_var = tk.StringVar(value=str(defaults.get("range_consensus_tolerance_mz", 0.02)))
        self.range_consensus_min_regions_var = tk.StringVar(value=str(defaults.get("range_consensus_min_region_support", 2)))
        self.range_consensus_min_images_var = tk.StringVar(value=str(defaults.get("range_consensus_min_image_support", 1)))

        self.reference_input_path = tk.StringVar(value="")
        self.roi_files_by_meta: Dict[str, List[str]] = {}
        self.acquisition_metadata_overrides: Dict[str, Dict[str, Any]] = {}
        self.numpeaks_per_range = tk.IntVar(value=0)  # legacy compatibility; limits are per range
        self.peak_ranges: List[Dict[str, Any]] = copy.deepcopy(defaults.get("peak_ranges") or [])
        self.config = None
        self.input_formats: List[str] = []
        self.input_shapes: List[Dict[str, int]] = []
        self.spectrum_representations: List[str] = []
        self.is_converting = False
        self.conversion_thread = None
        self.cancel_event = threading.Event()
        self._last_progress_update = 0.0
        self._last_region_progress_update = 0.0
        self.master_peak_preview_cache: Optional[Dict[str, Any]] = None
        self.per_file_peak_preview_cache: Optional[Dict[str, Any]] = None
        self.per_file_review_index = 0
        self.per_file_review_viewed = set()
        self.pending_per_file_conversion_plan = None
        self.pending_per_file_start_after_review = False
        # Separate local-candidate cache: consensus tolerance/support changes do not
        # require expensive V3 pixel re-extraction. The cache key automatically
        # invalidates it when any extraction/local-peak setting changes.
        self.spatial_candidate_preview_cache: Dict[str, Any] = {}
        self.preview_thread = None
        self.preview_cancel_event = threading.Event()
        self.review_filter_rows: List[Dict[str, Any]] = []
        self.review_preview_history: List[Dict[str, Any]] = []
        self.review_filter_preview_result: Optional[Dict[str, Any]] = None
        self.review_filter_preview_settings: Optional[List[Dict[str, Any]]] = None
        self.review_filter_preview_target = None
        # Review-only consensus cache. Post-detection area/SNR/region/decimal
        # filtering must never reopen a source file or repeat consensus clustering
        # unless the user actually changes one of the consensus delta-m/z values.
        self.review_consensus_preview_cache: Dict[str, Any] = {}
        self.active_peak_review_window = None
        self.active_spectrum_preparation_window = None
        self.spectrum_preparation_preview_cache: Dict[str, Any] = {}
        self.spectrum_preparation_thread = None
        self.active_tic_grid_selector = None
        self.sidebar_buttons: Dict[str, ttk.Button] = {}
        self.pages: Dict[str, ttk.Frame] = {}

        # Alignment state. All conversion uses these if present.
        self.reference_mass = None
        self._legacy_reference_mass = None
        self.reference_time = None
        self.reference_polarity = ""
        self.original_sum_data = None
        self.aligned_sum_data = None
        self.spectrum_names: List[str] = []
        self.operations_by_spec: List[List[Dict[str, Any]]] = []
        self.alignment_key = None

        self.setup_ui()
        if self._cpu_budget is not None:
            self.workers.trace_add("write", self._update_cpu_limit)
            self.log(f"Converter CPU limit: {len(self._cpu_budget.cpus)} logical CPU(s).")
        self._configure_peak_preview_invalidation()
        self.on_peak_picking_toggle()
        self.root.protocol("WM_DELETE_WINDOW", self.close_application)
        self.log(f"Converter instance: {self.instance_id}")
        self.log("Peak detection/integration: Henderson MATLAB; centroid m/z: intensity-weighted mean.")

    def _update_cpu_limit(self, *_):
        try:
            workers = self.workers.get()
        except tk.TclError:
            return  # The entry can temporarily be blank while being edited.
        if workers == self._applied_worker_setting or workers < 0:
            return
        if self.is_converting or any(
            thread is not None and thread.is_alive()
            for thread in (self.conversion_thread, self.preview_thread, self.spectrum_preparation_thread)
        ):
            self.workers.set(self._applied_worker_setting)
            self.log("The CPU worker setting can be changed when the current task finishes.")
            return
        try:
            limit = self._cpu_budget.apply(workers)
        except OSError as exc:
            self.workers.set(self._applied_worker_setting)
            messagebox.showerror("CPU limit", str(exc), parent=self.root)
            return
        self._applied_worker_setting = workers
        self.log(f"Converter CPU limit: {limit} logical CPU(s).")

    def close_application(self):
        """Close only this GUI instance and its own workers/windows."""
        if self.is_converting:
            if not messagebox.askyesno(
                "Close converter",
                "A conversion is running in this instance. Cancel it and close this window?",
                parent=self.root,
            ):
                return
        self.cancel_event.set()
        self.preview_cancel_event.set()
        for attr in (
            "active_peak_review_window",
            "active_spectrum_preparation_window",
            "active_tic_grid_selector",
        ):
            obj = getattr(self, attr, None)
            window = getattr(obj, "window", None) or getattr(obj, "root", None)
            if window is not None:
                try:
                    window.destroy()
                except Exception:
                    pass
        try:
            self.root.quit()
        finally:
            self.root.destroy()


def main():
    write_session_header()
    root = tk.Tk()
    try:
        root.iconbitmap(str(SCRIPT_DIR / "icon.ico"))
    except Exception:
        pass
    MassSpecConverterGUI(root, cpu_budget=CpuBudget())
    root.mainloop()
