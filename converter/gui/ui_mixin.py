from __future__ import annotations
from ..reader_settings import normalize_reader_mode, positive_chunk_size, reader_mode_label

"""Tkinter sidebar layout and peak-range editing actions."""

import copy
import os
import numpy as np
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

from ..settings import APP_NAME, BEGINNER_HELP_TEXT, SCRIPT_VERSION
from .. import filters
from ..peak_boundary_shared import BOUNDARY_MODE_LABELS, boundary_mode_label, normalize_boundary_mode_shared
from ..peak_boundary_shared import DETECTION_MODE_LABELS, detection_mode_label, normalize_detection_mode_shared
from ..user_settings import FACTORY_DEFAULTS, reset_user_settings, save_user_settings


class UIMixin:
    def _configure_peak_preview_invalidation(self):
        """Invalidate expensive review caches only when scientifically relevant settings change."""
        variables = [
            self.master_peak_source_mode,
            self.imported_peak_table_path,
            self.imported_peak_half_width_bins,
            self.sampled_grid_size_pixels,
            self.sampled_use_alignment,
            self.roi_coordinate_base,
            self.layer_index,
            self.export_all_layers,
            self.layer_selection_expression,
            self.v3_region_reader_mode,
            self.mass_min,
            self.mass_max,
            self.imzml_centroid_tolerance_mz,
        ]
        for variable in variables:
            try:
                variable.trace_add(
                    "write",
                    lambda *_args: (
                        None if getattr(self, "_suspend_peak_preview_invalidation", False)
                        else self._invalidate_peak_preview(
                            "Peak settings changed; regenerate the review."
                        )
                    ),
                )
            except Exception:
                pass

    def _invalidate_peak_preview(self, reason: str = "Peak review is no longer current."):
        had_cache = self.master_peak_preview_cache is not None or self.per_file_peak_preview_cache is not None
        self.master_peak_preview_cache = None
        self.per_file_peak_preview_cache = None
        self.per_file_review_index = 0
        self.per_file_review_viewed = set()
        self.pending_per_file_conversion_plan = None
        self.pending_per_file_start_after_review = False
        self.review_preview_history = []
        self.review_filter_preview_result = None
        self.review_filter_preview_settings = None
        self.review_filter_preview_target = None
        if hasattr(self, "review_consensus_preview_cache"):
            self.review_consensus_preview_cache.clear()
        if hasattr(self, "_set_per_file_review_controls"):
            self._set_per_file_review_controls(False)
        if hasattr(self, "per_file_review_selector"):
            try:
                self.per_file_review_selector.configure(values=[])
                self.per_file_review_selector.set("")
            except Exception:
                pass
        if hasattr(self, "per_file_review_status"):
            self.per_file_review_status.config(
                text="Select per-file mode and generate tables to review each input before conversion."
            )
        if had_cache and hasattr(self, "preview_status"):
            self.preview_status.config(text=reason)

    def setup_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        shell = ttk.Frame(self.root)
        shell.grid(row=0, column=0, sticky="nsew")
        shell.rowconfigure(0, weight=1)
        shell.columnconfigure(1, weight=1)

        sidebar = ttk.Frame(shell, padding=(8, 10), width=220)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_propagate(False)
        ttk.Label(sidebar, text=APP_NAME, font=("Arial", 14, "bold")).pack(
            anchor="w", pady=(0, 2)
        )
        ttk.Label(sidebar, text=SCRIPT_VERSION, foreground="gray").pack(
            anchor="w", pady=(0, 12)
        )

        content = ttk.Frame(shell, padding=(10, 8))
        content.grid(row=0, column=1, sticky="nsew")
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)
        self.content_holder = content

        def add_page(key: str, title: str):
            frame = ttk.Frame(content)
            frame.grid(row=0, column=0, sticky="nsew")
            frame.columnconfigure(0, weight=1)
            self.pages[key] = frame
            button = ttk.Button(
                sidebar,
                text=title,
                command=lambda k=key: self.show_page(k),
                width=25,
            )
            button.pack(fill="x", pady=2)
            self.sidebar_buttons[key] = button
            return frame

        self._build_about_page(add_page("about", "About"))
        settings_page = add_page("settings", "Settings")
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=(4, 8))
        files_page = add_page("files", "1. Files & experiment")
        alignment_page = add_page("alignment", "2. Alignment")
        conversion_page = add_page("conversion", "3. Conversion")
        roi_page = add_page("roi", "4. ROI / sampling")
        peak_page = add_page("peaks", "5. Peak picking")
        review_page = add_page("review", "6. Peak review")
        progress_page = add_page("progress", "7. Progress & log")
        help_page = add_page("help", "8. Help")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=10)
        self.convert_btn = ttk.Button(
            sidebar, text="Start batch conversion", command=self.start_conversion
        )
        self.convert_btn.pack(fill="x", pady=3)
        self.cancel_btn = ttk.Button(
            sidebar, text="Cancel", command=self.cancel_conversion, state=tk.DISABLED
        )
        self.cancel_btn.pack(fill="x", pady=3)

        self.status_bar = ttk.Label(self.root, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.grid(row=1, column=0, sticky="ew")

        # ------------------------------------------------------------------
        # Persistent settings
        # ------------------------------------------------------------------
        ttk.Label(settings_page, text="Default settings", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        ttk.Label(
            settings_page,
            text=("Values edited here are also used by the current session. Save current values as defaults "
                  "captures configurable values from every page, including the complete mass-range list, "
                  "for the next time the converter is opened."),
            wraplength=900, justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(0, 10))
        defaults_frame = ttk.LabelFrame(settings_page, text="Common defaults", padding=10)
        defaults_frame.grid(row=2, column=0, sticky="ew")
        defaults_frame.columnconfigure(1, weight=1)
        default_rows = [
            ("Layer selection", self.layer_selection_expression, "entry"),
            ("Compress output", self.compress_output, "check"),
            ("Compression algorithm", self.compression, tuple(filters.available_algorithms())),
            ("Compression level (1-9; gzip/zstd)", self.compression_level, "gzip_level_spin"),
            ("CPU workers (0 = automatic)", self.workers, "cpu_spin"),
            ("Save continuous/profile data", self.save_raw, "check"),
            ("Generate centroid data", self.enable_peak_picking, "check"),
            ("Grid tile size (pixels)", self.sampled_grid_size_pixels, "spin"),
            ("Continuous storage", self.continuous_storage, ("combined", "individual_ranges")), 
            ("Export m/z precision (unaligned)", self.export_precision, ("float64", "float32", "float16")),
            ("Centroid imzML tolerance (m/z)", self.imzml_centroid_tolerance_mz, "entry"),
            ("Lock-mass search tolerance (m/z)", self.lock_mass_tolerance_mz, "entry"),
            ("Auto-scale tuning Y axis", self.tuning_auto_y_scale, "check"),
        ]
        for row, (label, variable, kind) in enumerate(default_rows):
            ttk.Label(defaults_frame, text=label + ":").grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
            if kind == "check":
                ttk.Checkbutton(defaults_frame, variable=variable).grid(row=row, column=1, sticky="w")
            elif kind == "cpu_spin":
                ttk.Spinbox(defaults_frame, from_=0, to=self.cpu_worker_capacity,
                            textvariable=variable, width=12).grid(row=row, column=1, sticky="w")
            elif kind == "gzip_level_spin":
                ttk.Spinbox(defaults_frame, from_=1, to=9, textvariable=variable, width=12).grid(row=row, column=1, sticky="w")
            elif kind == "spin":
                ttk.Spinbox(defaults_frame, from_=0, to=100000, textvariable=variable, width=12).grid(row=row, column=1, sticky="w")
            elif isinstance(kind, tuple):
                ttk.Combobox(defaults_frame, textvariable=variable, values=kind, state="readonly", width=24).grid(row=row, column=1, sticky="w")
            else:
                ttk.Entry(defaults_frame, textvariable=variable, width=28).grid(row=row, column=1, sticky="w")
        ttk.Label(defaults_frame, text="Intensity and TIC storage: uint32; nearest-integer rounding.").grid(
            row=len(default_rows), column=0, columnspan=2, sticky="w", pady=(6,0))
        reader_frame = ttk.LabelFrame(settings_page, text="Image reading and streaming", padding=10)
        reader_frame.grid(row=3, column=0, sticky="ew", pady=(10,0))
        ttk.Label(reader_frame, text="V3 reader mode:").grid(row=0,column=0,sticky="w")
        self.v3_reader_mode_box = ttk.Combobox(reader_frame,textvariable=self.v3_reader_mode,
            values=["Single reader","Multi reader"],state="readonly",width=22)
        self.v3_reader_mode_box.grid(row=0,column=1,sticky="w",padx=8)
        ttk.Label(reader_frame,text="Controls both regional processing and final V3 conversion.").grid(row=1,column=0,columnspan=2,sticky="w")
        ttk.Label(reader_frame,text="Image chunk size (pixels):").grid(row=2,column=0,sticky="w",pady=(8,0))
        ttk.Entry(reader_frame,textvariable=self.image_chunk_size,width=12).grid(row=2,column=1,sticky="w",padx=8,pady=(8,0))
        ttk.Label(reader_frame,text="Each converted chunk is written and flushed to HDF5. Last chunk may be smaller.").grid(row=3,column=0,columnspan=2,sticky="w")

        range_defaults = ttk.LabelFrame(settings_page, text="New peak-range starting values", padding=10)
        range_defaults.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        for column in (1, 3, 5):
            range_defaults.columnconfigure(column, weight=1)
        self._range_defaults_frame = range_defaults
        self._populate_range_defaults(range_defaults)

        settings_buttons = ttk.Frame(settings_page)
        settings_buttons.grid(row=5, column=0, sticky="w", pady=(12, 0))
        ttk.Button(settings_buttons, text="Save current values as defaults", command=self.save_current_defaults).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(settings_buttons, text="Restore factory defaults", command=self.restore_factory_defaults).pack(side=tk.LEFT, padx=6)
        self.settings_status = ttk.Label(settings_page, text="", foreground="gray", wraplength=900)
        self.settings_status.grid(row=6, column=0, sticky="w", pady=(8, 0))

        # ------------------------------------------------------------------
        # Files & experiment
        # ------------------------------------------------------------------
        ttk.Label(files_page, text="Files & experiment", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        files = ttk.LabelFrame(files_page, text="Input and output", padding=10)
        files.grid(row=1, column=0, sticky="ew")
        files.columnconfigure(1, weight=1)
        ttk.Label(files, text="Imaging-MS input file(s):").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Entry(files, textvariable=self.input_display).grid(
            row=0, column=1, sticky="ew", padx=5
        )
        ttk.Button(files, text="Browse files…", command=self.browse_inputs).grid(
            row=0, column=2, padx=4
        )
        ttk.Button(files, text="Browse folder…", command=self.browse_input_folder).grid(
            row=0, column=3, padx=4
        )
        ttk.Label(files, text="Output folder:").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(files, textvariable=self.output_dir).grid(
            row=1, column=1, sticky="ew", padx=5
        )
        ttk.Button(files, text="Browse…", command=self.browse_output_dir).grid(
            row=1, column=2, padx=4
        )
        ttk.Label(
            files,
            foreground="gray",
            wraplength=900,
            justify="left",
        ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(6, 0))

        infof = ttk.LabelFrame(files_page, text="Selected input information", padding=8)
        infof.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        infof.columnconfigure(0, weight=1)
        infof.rowconfigure(0, weight=1)
        files_page.rowconfigure(2, weight=1)
        self.info_text = tk.Text(
            infof, height=16, wrap=tk.WORD, font=("Courier", 9), state=tk.DISABLED
        )
        self.info_text.grid(row=0, column=0, sticky="nsew")
        info_buttons = ttk.Frame(infof)
        info_buttons.grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Button(info_buttons, text="Load input information", command=self.load_info).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(info_buttons, text="Edit acquisition metadata…", command=self.open_metadata_editor).pack(side=tk.LEFT, padx=5)

        # ------------------------------------------------------------------
        # Alignment
        # ------------------------------------------------------------------
        ttk.Label(alignment_page, text="Mass alignment", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        alignf = ttk.LabelFrame(alignment_page, text="Profile-spectrum alignment", padding=12)
        alignf.grid(row=1, column=0, sticky="ew")
        alignf.columnconfigure(0, weight=1)
        reference_row = ttk.Frame(alignf)
        reference_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(reference_row, text="Reference mass spectrum:").pack(side=tk.LEFT, padx=(0, 6))
        self.reference_input_combo = ttk.Combobox(
            reference_row, textvariable=self.reference_input_path, values=[], state="readonly", width=70
        )
        self.reference_input_combo.pack(side=tk.LEFT, fill="x", expand=True)
        self.reference_input_combo.bind("<<ComboboxSelected>>", lambda _e: self.on_reference_input_changed())
        buttons = ttk.Frame(alignf)
        buttons.grid(row=1, column=0, sticky="w")
        ttk.Button(buttons, text="Align mass spectra", command=self.open_alignment_window).pack(
            side=tk.LEFT, padx=(0, 5)
        )
        ttk.Button(buttons, text="View current alignment", command=self.view_current_alignment).pack(
            side=tk.LEFT, padx=5
        )
        ttk.Button(buttons, text="Save alignment file", command=self.export_alignment_recipe).pack(
            side=tk.LEFT, padx=5
        )
        ttk.Button(buttons, text="Load alignment file", command=self.import_alignment_recipe).pack(
            side=tk.LEFT, padx=5
        )
        self.alignment_status = ttk.Label(
            alignf,
            text=(
                "No alignment loaded. Select the profile spectrum that defines the reference m/z values. "
                "Already-centroided inputs do not use profile alignment."
            ),
            wraplength=900,
            justify="left",
        )
        self.alignment_status.grid(row=2, column=0, sticky="ew", pady=(12, 0))

        # ------------------------------------------------------------------
        # Conversion
        # ------------------------------------------------------------------
        ttk.Label(conversion_page, text="Conversion settings", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        settings = ttk.LabelFrame(conversion_page, text="HDF5 export settings", padding=10)
        settings.grid(row=1, column=0, sticky="ew")
        ttk.Label(settings, text="Layers:").grid(
            row=0, column=0, sticky="w", pady=5
        )
        ttk.Entry(settings, textvariable=self.layer_selection_expression, width=24).grid(
            row=0, column=1, sticky="w", padx=5
        )
        ttk.Label(
            settings,
            text="'all' for all layers, range ('1-20' or '2-10'), list ('1,3,5,7'), or combinations ('1-10,15,20').",
            foreground="gray",
            wraplength=620,
            justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 5))
        ttk.Checkbutton(
            settings,
            text="Compress output",
            variable=self.compress_output,
        ).grid(row=0, column=2, sticky="w", padx=(20, 0))
        ttk.Label(
            settings,
            text="(algorithm/level on Settings page)",
            foreground="gray",
        ).grid(row=0, column=3, sticky="w", padx=5)
        ttk.Label(settings, text="CPU workers per image:").grid(
            row=1, column=2, sticky="w", padx=(20, 0), pady=5
        )
        ttk.Spinbox(settings, from_=0, to=self.cpu_worker_capacity,
                    textvariable=self.workers, width=8).grid(
            row=1, column=3, sticky="w", padx=5
        )
        ttk.Label(
            settings,
            text=("The worker setting limits the logical CPUs shared by all converter threads and processes. "
                  "0 selects the limit automatically. Images are processed in series."),
            wraplength=960, justify="left",
            foreground="gray",
        ).grid(row=3, column=0, columnspan=4, sticky="w")

        outputf = ttk.LabelFrame(conversion_page, text="Data to save", padding=10)
        outputf.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.save_raw_cb = ttk.Checkbutton(
            outputf, text="Save continuous spectra to a separate _continuous.h5 file", variable=self.save_raw
        )
        self.save_raw_cb.grid(row=0, column=0, sticky="w", padx=(0, 20))
        self.enable_pp_cb = ttk.Checkbutton(
            outputf,
            text="Generate peak-picked centroid data",
            variable=self.enable_peak_picking,
            command=self.on_peak_picking_toggle,
        )
        self.enable_pp_cb.grid(row=0, column=1, sticky="w")
        ttk.Label(
            outputf,
            text="Already-centroided imzML data are converted directly to HDF5.",
            foreground="gray",
            wraplength=900,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 0))

        massf = ttk.LabelFrame(conversion_page, text="Continuous mass range (m/z)", padding=10)
        massf.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        massf.columnconfigure(1, weight=1)
        massf.columnconfigure(3, weight=1)
        ttk.Label(massf, text="Minimum:").grid(row=0, column=0, sticky="w")
        ttk.Entry(massf, textvariable=self.mass_min, width=18).grid(
            row=0, column=1, sticky="ew", padx=5
        )
        ttk.Label(massf, text="Maximum:").grid(
            row=0, column=2, sticky="w", padx=(15, 0)
        )
        ttk.Entry(massf, textvariable=self.mass_max, width=18).grid(
            row=0, column=3, sticky="ew", padx=5
        )

        interoperability = ttk.LabelFrame(
            conversion_page, text="Interoperability", padding=10
        )
        interoperability.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(interoperability, text="Processed centroid imzML consolidation tolerance (m/z):").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Spinbox(
            interoperability,
            from_=0.000001,
            to=10.0,
            increment=0.0001,
            textvariable=self.imzml_centroid_tolerance_mz,
            width=10,
        ).grid(row=0, column=1, sticky="w", padx=5)
        # ------------------------------------------------------------------
        # Peak picking
        # ------------------------------------------------------------------
        ttk.Label(peak_page, text="Peak picking", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        peakf = ttk.Frame(peak_page)
        peakf.grid(row=1, column=0, sticky="nsew")
        peak_page.rowconfigure(1, weight=1)
        peakf.columnconfigure(0, weight=1)
        self.peak_frame = peakf

        sourcef = ttk.LabelFrame(peakf, text="Master peak table", padding=9)
        sourcef.grid(row=0, column=0, sticky="ew")
        sourcef.columnconfigure(1, weight=1)
        source_values = [
            "spatial_consensus_grid: Global — spatial consensus from grid tiles",
            "spatial_consensus_roi: Global — spatial consensus from ROI files",
            "all_sumspectra: Global — one table from all aligned total spectra",
            "imported_table: Global — imported reusable CSV/XLSX table",
            "per_file: Per file — one independent table for each input",
            "per_file_spatial_consensus_grid: Per file — grid spatial consensus for each image",
            "per_file_spatial_consensus_roi: Per file — ROI spatial consensus for each image",
        ]
        ttk.Label(sourcef, text="Peak-table mode:").grid(row=0, column=0, sticky="w")
        self.master_source_combo = ttk.Combobox(
            sourcef,
            textvariable=self.master_peak_source_mode,
            values=source_values,
            state="readonly",
        )
        self.master_source_combo.grid(row=0, column=1, columnspan=4, sticky="ew", padx=5)
        selected_mode = str(self.master_peak_source_mode.get()).split(":", 1)[0]
        selected_label = next((value for value in source_values if value.startswith(selected_mode + ":")), source_values[0])
        self.master_source_combo.set(selected_label)
        self.master_peak_source_mode.set(selected_label)
        ttk.Checkbutton(
            sourcef, text="Export final peak table(s)", variable=self.export_final_peak_table
        ).grid(row=2, column=0, sticky="w", pady=(7, 0))
        ttk.Combobox(
            sourcef,
            textvariable=self.export_final_peak_table_format,
            values=["csv", "xlsx"],
            state="readonly",
            width=8,
        ).grid(row=2, column=1, sticky="w", pady=(7, 0))

        detectorf = ttk.LabelFrame(peakf, text="Peak-picking tuning", padding=9)
        detectorf.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.spectrum_prep_preview_btn = ttk.Button(
            detectorf,
            text="Tune peak picking",
            command=self.preview_spectrum_preparation,
        )
        self.spectrum_prep_preview_btn.grid(row=0, column=0, sticky="w")
        ttk.Label(
            detectorf,
            text=(
                "Selects area in image and extracts one representative spectrum to tune peak picking."
                "The preview shows raw signal, detector smoothing, and detected centroids."
            ),
            foreground="gray",
            wraplength=900,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.spectrum_prep_status = ttk.Label(
            detectorf, text="No spectrum for peak detection extracted yet.", foreground="gray"
        )
        self.spectrum_prep_status.grid(row=2, column=0, sticky="w", pady=(5, 0))

        importf = ttk.LabelFrame(peakf, text="Reusable imported peak table", padding=9)
        importf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        importf.columnconfigure(1, weight=1)
        ttk.Label(importf, text="CSV/XLSX:").grid(row=0, column=0, sticky="w")
        ttk.Entry(importf, textvariable=self.imported_peak_table_path).grid(
            row=0, column=1, sticky="ew", padx=5
        )
        ttk.Button(importf, text="Browse…", command=self.browse_imported_peak_table).grid(
            row=0, column=2
        )
        ttk.Label(importf, text="m/z-only half-width bins:").grid(
            row=0, column=3, sticky="w", padx=(12, 3)
        )
        ttk.Spinbox(
            importf, from_=0, to=200, textvariable=self.imported_peak_half_width_bins, width=6
        ).grid(row=0, column=4)

        rangef = ttk.LabelFrame(
            peakf, text="Peak-picking mass ranges and settings", padding=9
        )
        rangef.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        rangef.columnconfigure(0, weight=1)
        controls = ttk.Frame(rangef)
        controls.grid(row=0, column=0, sticky="ew")

        def control(row, column, label, variable, *, kind="entry", choices=()):
            ttk.Label(controls, text=label).grid(row=2 * row, column=column, sticky="w", padx=5, pady=(6, 0))
            if kind == "check":
                widget = ttk.Checkbutton(controls, variable=variable)
            elif kind == "method":
                widget = ttk.Combobox(controls, textvariable=variable, values=choices, state="readonly", width=28)
            else:
                widget = ttk.Entry(controls, textvariable=variable, width=12)
            widget.grid(row=2 * row + 1, column=column, sticky="w", padx=5)
            return widget

        method_combo = control(0, 0, "Peak picking method", self.range_detection_mode_var,
                               kind="method", choices=list(DETECTION_MODE_LABELS.values()))
        method_combo.bind("<<ComboboxSelected>>", lambda _event: self._rebuild_range_method_fields())
        control(0, 1, "Peak integration method", self.range_boundary_mode_var,
                kind="method", choices=list(BOUNDARY_MODE_LABELS.values()))
        control(1, 0, "Mass range start", self.range_min_var)
        control(1, 1, "Mass range end", self.range_max_var)
        control(1, 2, "Peak limit", self.range_peak_limit_var)

        self._range_method_frame = ttk.Frame(controls)
        self._range_method_frame.grid(row=4, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self._range_method_widgets: list = []
        self._rebuild_range_method_fields()

        control(3, 0, "SNR filtering", self.range_snr_enabled_var, kind="check")
        control(3, 1, "Minimum SNR", self.range_minimum_snr_var)
        control(3, 2, "Decimal mass filter", self.range_decimal_enabled_var, kind="check")
        control(3, 3, "Low decimal cutoff", self.range_decimal_lower_var)
        control(3, 4, "High decimal cutoff", self.range_decimal_upper_var)
        control(4, 0, "Minimum supporting regions", self.range_consensus_min_regions_var)
        control(4, 1, "Minimum supporting images", self.range_consensus_min_images_var)
        control(4, 2, "Consensus tolerance (m/z)", self.range_consensus_tolerance_var)

        action_row = ttk.Frame(rangef)
        action_row.grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Button(action_row, text="Add range", command=self.add_range).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(action_row, text="Update selected", command=self.update_selected_range).pack(side=tk.LEFT, padx=4)
        ttk.Button(action_row, text="Load selected", command=self.load_selected_range).pack(side=tk.LEFT, padx=4)
        ttk.Button(action_row, text="Remove", command=self.remove_selected_range).pack(side=tk.LEFT, padx=4)
        ttk.Button(action_row, text="Clear", command=self.clear_ranges).pack(side=tk.LEFT, padx=4)
        self.range_listbox = tk.Listbox(rangef, height=7, selectmode=tk.SINGLE, exportselection=False)
        self.range_listbox.grid(row=2, column=0, sticky="ew", pady=(7, 0))
        self.range_listbox.bind("<Double-Button-1>", lambda _event: self.load_selected_range())
        self._rebuild_range_listbox()

        # ------------------------------------------------------------------
        # ROI / sampling
        # ------------------------------------------------------------------
        ttk.Label(roi_page, text="Spatial sampling / ROI", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        samplef = ttk.LabelFrame(roi_page, text="Grid sampling", padding=10)
        samplef.grid(row=1, column=0, sticky="ew")
        ttk.Label(samplef, text="Square tile size X × X pixels:").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(
            samplef, from_=1, to=10000, textvariable=self.sampled_grid_size_pixels, width=8
        ).grid(row=0, column=1, sticky="w", padx=5)
        ttk.Checkbutton(
            samplef,
            text="Apply each profile image's mass alignment before regional peak detection",
            variable=self.sampled_use_alignment,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(7, 0))
        ttk.Checkbutton(
            samplef,
            text="Very verbose V3 ReadSpectra diagnostics in CMD/log files",
            variable=self.diagnostic_verbose_reads,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))

        roif = ttk.LabelFrame(roi_page, text="ROI coordinate files", padding=10)
        roif.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(roif, text="Assign ROI file(s) to images…", command=self.open_roi_assignment_window).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(roif, text="Coordinate base:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(
            roif, textvariable=self.roi_coordinate_base, values=[0, 1], state="readonly", width=5
        ).grid(row=1, column=1, sticky="w", padx=5, pady=(8, 0))
        ttk.Label(
            roif,
            text=(
                "Each image may have multiple ROI files. Accepted layouts: exactly three columns X, Y, Z; "
                "or one column whose cells contain X,Y,Z. Coordinate base means whether the first pixel is "
                "0,0,0 (0-based) or 1,1,1 (1-based); one-based coordinates are converted internally."
            ),
            foreground="gray",
            wraplength=900,
            justify="left",
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))


        # ------------------------------------------------------------------
        # Review
        # ------------------------------------------------------------------
        ttk.Label(review_page, text="Review detected peaks", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        ttk.Label(
            review_page,
            text=(
                "Generate the peak table(s) before full pixel conversion. Global modes show one shared table; "
                "per-file mode generates one table for every input and requires each to be inspected before conversion. "
            ),
            wraplength=900,
            justify="left",
        ).grid(row=1, column=0, sticky="w")
        review_buttons = ttk.Frame(review_page)
        review_buttons.grid(row=2, column=0, sticky="w", pady=(14, 6))
        self.preview_btn = ttk.Button(
            review_buttons,
            text="Generate peak table(s) for review",
            command=self.preview_master_peak_table,
        )
        self.preview_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.stop_peak_btn = ttk.Button(
            review_buttons, text="Stop peak-table generation",
            command=self.stop_peak_generation, state=tk.DISABLED,
        )
        self.stop_peak_btn.pack(side=tk.LEFT, padx=6)
        self.view_review_btn = ttk.Button(
            review_buttons,
            text="View peak review window",
            command=self.view_master_peak_review_window,
        )
        self.view_review_btn.pack(side=tk.LEFT, padx=6)
        self.preview_status = ttk.Label(
            review_page, text="No peak table has been reviewed yet.", foreground="gray", wraplength=900
        )
        self.preview_status.grid(row=3, column=0, sticky="w")

        self.per_file_review_frame = ttk.LabelFrame(
            review_page, text="Per-file peak-table review", padding=8
        )
        self.per_file_review_frame.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.per_file_review_frame.columnconfigure(2, weight=1)
        self.per_file_previous_btn = ttk.Button(
            self.per_file_review_frame, text="Previous", command=lambda: self.show_adjacent_per_file_review(-1)
        )
        self.per_file_previous_btn.grid(row=0, column=0, padx=(0, 5))
        self.per_file_next_btn = ttk.Button(
            self.per_file_review_frame, text="Next", command=lambda: self.show_adjacent_per_file_review(1)
        )
        self.per_file_next_btn.grid(row=0, column=1, padx=5)
        self.per_file_review_selector = ttk.Combobox(
            self.per_file_review_frame, state="readonly", values=[], width=72
        )
        self.per_file_review_selector.grid(row=0, column=2, sticky="ew", padx=5)
        self.per_file_review_selector.bind(
            "<<ComboboxSelected>>", lambda _event: self.show_selected_per_file_review()
        )
        self.per_file_approve_btn = ttk.Button(
            self.per_file_review_frame, text="Approve all tables", command=self.approve_per_file_tables
        )
        self.per_file_approve_btn.grid(row=0, column=3, padx=5)
        self.per_file_cancel_btn = ttk.Button(
            self.per_file_review_frame, text="Cancel pending conversion", command=self.cancel_per_file_review_workflow
        )
        self.per_file_cancel_btn.grid(row=0, column=4, padx=(5, 0))
        self.per_file_review_status = ttk.Label(
            self.per_file_review_frame,
            text="Select per-file mode and generate tables to review each input before conversion.",
            foreground="gray", wraplength=900, justify="left",
        )
        self.per_file_review_status.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        for widget in (self.per_file_previous_btn, self.per_file_next_btn, self.per_file_review_selector,
                       self.per_file_approve_btn, self.per_file_cancel_btn):
            try:
                widget.state(["disabled"])
            except Exception:
                pass

        review_filter_frame = ttk.LabelFrame(
            review_page, text="Post-peak picking review filtering", padding=8
        )
        review_filter_frame.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        review_filter_frame.columnconfigure(0, weight=1)
        ttk.Label(
            review_filter_frame,
            text=(
                "Area, SNR, region support, decimal filtering, and consensus Δm/z can be adjusted without "
                "rereading V3 pixels. Changing Δm/z reclusters the cached local candidates. Preview is temporary; "
                "Apply commits the reviewed table and its consensus settings for conversion."
            ),
            wraplength=900,
            justify="left",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.review_filter_rows_frame = ttk.Frame(review_filter_frame)
        self.review_filter_rows_frame.grid(row=1, column=0, sticky="ew")
        filter_buttons = ttk.Frame(review_filter_frame)
        filter_buttons.grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Button(filter_buttons, text="Preview filters", command=self.preview_review_filters).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(filter_buttons, text="Undo preview", command=self.undo_review_filter_preview).pack(side=tk.LEFT, padx=5)
        ttk.Button(filter_buttons, text="Apply preview to global table", command=self.apply_review_filter_preview).pack(side=tk.LEFT, padx=5)
        self.review_filter_status = ttk.Label(
            review_filter_frame, text="No review filters previewed.", foreground="gray", wraplength=900
        )
        self.review_filter_status.grid(row=3, column=0, sticky="w", pady=(6, 0))
        self._refresh_review_filter_rows()

        # ------------------------------------------------------------------
        # Progress
        # ------------------------------------------------------------------
        ttk.Label(progress_page, text="Progress & log", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        progf = ttk.LabelFrame(progress_page, text="Progress", padding=10)
        progf.grid(row=1, column=0, sticky="ew")
        progf.columnconfigure(0, weight=1)
        ttk.Label(progf, text="Global peak table:", font=("Arial", 9, "bold")).grid(row=0, column=0, sticky="w")
        self.region_progress = ttk.Progressbar(progf, mode="determinate")
        self.region_progress.grid(row=1, column=0, sticky="ew", pady=4)
        self.region_progress_label = ttk.Label(progf, text="Regional peak picking: idle", wraplength=900)
        self.region_progress_label.grid(row=2, column=0, sticky="w")
        # Pacman-style per-file live status: one stable row per input, not a log stream.
        files_frame = ttk.Frame(progf)
        files_frame.grid(row=3, column=0, sticky="ew", pady=(4, 2))
        files_frame.columnconfigure(0, weight=1)
        self.region_file_tree = ttk.Treeview(
            files_frame, columns=("file", "regions", "progress", "state"),
            show="headings", height=9, selectmode="browse",
        )
        for column, title, width, anchor in (
            ("file", "Input file", 300, "w"),
            ("regions", "Grids", 100, "e"),
            ("progress", "Progress", 230, "w"),
            ("state", "Status", 105, "w"),
        ):
            self.region_file_tree.heading(column, text=title)
            self.region_file_tree.column(column, width=width, anchor=anchor, stretch=column=="file")
        self.region_file_tree.grid(row=0, column=0, sticky="ew")
        region_scroll = ttk.Scrollbar(files_frame, orient="vertical", command=self.region_file_tree.yview)
        region_scroll.grid(row=0, column=1, sticky="ns")
        self.region_file_tree.configure(yscrollcommand=region_scroll.set)
        self._region_display_labels = {}
        ttk.Separator(progf, orient="horizontal").grid(row=4, column=0, sticky="ew", pady=8)
        ttk.Label(progf, text="HDF5 conversion:", font=("Arial", 9, "bold")).grid(row=5, column=0, sticky="w")
        self.progress = ttk.Progressbar(progf, mode="determinate")
        self.progress.grid(row=6, column=0, sticky="ew", pady=4)
        self.progress_label = ttk.Label(progf, text="Ready to convert")
        self.progress_label.grid(row=7, column=0, sticky="w")

        logf = ttk.LabelFrame(progress_page, text="Conversion log", padding=6)
        logf.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        progress_page.rowconfigure(2, weight=1)
        logf.rowconfigure(0, weight=1)
        logf.columnconfigure(0, weight=1)
        self.log_text = scrolledtext.ScrolledText(logf, height=20, wrap=tk.WORD, font=("Courier", 9))
        self.log_text.grid(row=0, column=0, sticky="nsew")

        # Help
        ttk.Label(help_page, text="Quick guide", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        help_text = tk.Text(help_page, wrap=tk.WORD, height=30)
        help_text.grid(row=1, column=0, sticky="nsew")
        help_page.rowconfigure(1, weight=1)
        help_text.insert("1.0", BEGINNER_HELP_TEXT)
        help_text.config(state=tk.DISABLED)

        self.show_page("files")

    def _build_about_page(self, page):
        from importlib.metadata import PackageNotFoundError, distribution
        from pathlib import Path
        import sys

        ttk.Label(page, text=f"{APP_NAME} v{SCRIPT_VERSION}",
                  font=("Arial", 16, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 8))
        page.rowconfigure(1, weight=1)
        about = scrolledtext.ScrolledText(page, wrap="word", padx=8, pady=8)
        about.grid(row=1, column=0, sticky="nsew")
        # Populate on first visit. Some wheels include several bundled notices.
        def load_notices():
            if about.compare("end-1c", "!=", "1.0"):
                return
            root = Path(__file__).resolve().parents[2]
            notices = [
                f"The original {APP_NAME} code is licensed under the MIT License.",
                "The Henderson peak detection and integration port follows Alex Henderson's "
                "sims-peak-detection-matlab. Copyright (c) 2026 Alex Henderson (BSD 3-Clause). "
                "The original peakdetect.m also retains the ChiToolbox notice, "
                "Copyright (c) 2018–2023 Alex Henderson (GPLv3).",
                "The native V3 reader includes zlib 1.3.1, Copyright (c) 1995–2022 "
                "Jean-loup Gailly and Mark Adler, under the zlib license.",
                "The mass spectrum aligner was adapted from the supplied mass_spectrum_aligner v7.1.",
                "Python and Tcl/Tk provide the runtime and GUI. "
                "Python is distributed under the Python Software Foundation license. "
                "Tcl/Tk uses the Tcl/Tk license.",
            ]
            license_paths = [root / "LICENSE.txt", root / "THIRD_PARTY_NOTICES.md"]
            if not (root / "pyproject.toml").is_file():
                try:
                    package = distribution("common-ims-converter")
                except PackageNotFoundError:
                    pass
                else:
                    license_paths = [
                        package.locate_file(relative)
                        for relative in package.files or ()
                        if ".dist-info/licenses/" in relative.as_posix()
                    ]
            for path in license_paths:
                if path.is_file():
                    notices.append(path.read_text(encoding="utf-8", errors="replace"))
            for name in ("numpy", "scipy", "h5py", "matplotlib", "pandas", "openpyxl", "pyimzML", "hdf5plugin"):
                try:
                    package = distribution(name)
                except PackageNotFoundError:
                    continue
                notices.append(f"{name} {package.version}")
                for relative in package.files or ():
                    if relative.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
                        path = package.locate_file(relative)
                        if path.is_file():
                            notices.append(path.read_text(encoding="utf-8", errors="replace"))
            runtime_paths = [
                ("Python license", Path(sys.base_prefix) / "LICENSE.txt"),
                ("Tcl license", Path(str(self.root.tk.call("info", "library"))) / "license.terms"),
                ("Tk license", Path(str(self.root.tk.globalgetvar("tk_library"))) / "license.terms"),
            ]
            for name, path in runtime_paths:
                if path.is_file():
                    notices.extend((name, path.read_text(encoding="utf-8", errors="replace")))
            about.insert("1.0", "\n\n".join(notices))
            about.configure(state="disabled")

        self._load_about_notices = load_notices

    def _compress_output_requested(self) -> bool:
        return bool(self.compress_output.get())

    def _compression_algorithm(self) -> str:
        return filters.normalize_algorithm(self.compression.get(), filters.available_algorithms())

    def _compression_level_requested(self) -> int:
        try:
            return min(9, max(1, int(self.compression_level.get())))
        except (TypeError, ValueError):
            return 4

    def _export_precision_value(self) -> str:
        label = str(self.export_precision.get()).strip().lower()
        return label if label in {"float64", "float32", "float16"} else "float32"

    def _collect_default_settings(self):
        return {
            "layer_selection_expression": self.layer_selection_expression.get(),
            "compress_output": bool(self.compress_output.get()),
            "compression": self._compression_algorithm(),
            "compression_level": self._compression_level_requested(),
            "workers": int(self.workers.get()),
            "mass_min": self.mass_min.get(),
            "mass_max": self.mass_max.get(),
            "enable_peak_picking": bool(self.enable_peak_picking.get()),
            "save_raw": bool(self.save_raw.get()),
            "master_peak_source_mode": self._get_master_peak_mode(),
            "imported_peak_half_width_bins": int(self.imported_peak_half_width_bins.get()),
            "sampled_grid_size_pixels": int(self.sampled_grid_size_pixels.get()),
            "sampled_use_alignment": bool(self.sampled_use_alignment.get()),
            "roi_coordinate_base": int(self.roi_coordinate_base.get()),
            "v3_reader_mode": normalize_reader_mode(self.v3_reader_mode.get()),
            "image_chunk_size": positive_chunk_size(self.image_chunk_size.get()),
            "diagnostic_verbose_reads": bool(self.diagnostic_verbose_reads.get()),
            "consensus_tolerance_mz": float(self.consensus_tolerance_mz.get()),
            "consensus_min_region_support": int(self.consensus_min_region_support.get()),
            "consensus_min_image_support": int(self.consensus_min_image_support.get()),
            "decimal_filter_enabled": bool(self.decimal_filter_enabled.get()),
            "decimal_lower_bound": float(self.decimal_lower_bound.get()),
            "decimal_upper_bound": float(self.decimal_upper_bound.get()),
            "export_final_peak_table": bool(self.export_final_peak_table.get()),
            "export_final_peak_table_format": self.export_final_peak_table_format.get(),
            "continuous_storage": self.continuous_storage.get(),
            "export_precision": self._export_precision_value(),
            "imzml_centroid_tolerance_mz": float(self.imzml_centroid_tolerance_mz.get()),
            "lock_mass_tolerance_mz": float(self.lock_mass_tolerance_mz.get()),
            "tuning_auto_y_scale": bool(self.tuning_auto_y_scale.get()),
            "range_mass_min": self.range_min_var.get(),
            "range_mass_max": self.range_max_var.get(),
            "range_peak_limit": int(float(self.range_peak_limit_var.get() or 0)),
            "range_d2window": int(float(self.range_d2_var.get() or 7)),
            "range_gwindow": int(float(self.range_gwindow_var.get() or 7)),
            "range_gsigma": float(self.range_gsigma_var.get() or 1.0),
            "range_boundary_mode": normalize_boundary_mode_shared(self.range_boundary_mode_var.get()),
            "range_detection_mode": normalize_detection_mode_shared(self.range_detection_mode_var.get()),
            "range_snr_filter_enabled": bool(self.range_snr_enabled_var.get()),
            "range_minimum_snr": float(self.range_minimum_snr_var.get() or 0.0),
            "range_decimal_filter_enabled": bool(self.range_decimal_enabled_var.get()),
            "range_decimal_lower_bound": float(self.range_decimal_lower_var.get() or 0.0),
            "range_decimal_upper_bound": float(self.range_decimal_upper_var.get() or 1.0),
            "range_consensus_tolerance_mz": float(self.range_consensus_tolerance_var.get() or 0.02),
            "range_consensus_min_region_support": int(float(self.range_consensus_min_regions_var.get() or 1)),
            "range_consensus_min_image_support": int(float(self.range_consensus_min_images_var.get() or 1)),
            "peak_ranges": copy.deepcopy(self.peak_ranges),
        }

    def save_current_defaults(self):
        try:
            path = save_user_settings(self._collect_default_settings())
        except Exception as exc:
            messagebox.showerror("Default settings", f"Could not save defaults:\n\n{exc}")
            return
        self.settings_status.config(text=f"Defaults saved to {path}")

    def restore_factory_defaults(self):
        defaults = reset_user_settings()
        assignments = {
            "layer_selection_expression": self.layer_selection_expression,
            "compress_output": self.compress_output,
            "compression": self.compression,
            "compression_level": self.compression_level,
            "workers": self.workers,
            "mass_min": self.mass_min,
            "mass_max": self.mass_max,
            "enable_peak_picking": self.enable_peak_picking,
            "save_raw": self.save_raw,
            "master_peak_source_mode": self.master_peak_source_mode,
            "imported_peak_half_width_bins": self.imported_peak_half_width_bins,
            "sampled_grid_size_pixels": self.sampled_grid_size_pixels,
            "sampled_use_alignment": self.sampled_use_alignment,
            "roi_coordinate_base": self.roi_coordinate_base,
            "v3_reader_mode": self.v3_reader_mode,
            "image_chunk_size": self.image_chunk_size,
            "diagnostic_verbose_reads": self.diagnostic_verbose_reads,
            "consensus_tolerance_mz": self.consensus_tolerance_mz,
            "consensus_min_region_support": self.consensus_min_region_support,
            "consensus_min_image_support": self.consensus_min_image_support,
            "decimal_filter_enabled": self.decimal_filter_enabled,
            "decimal_lower_bound": self.decimal_lower_bound,
            "decimal_upper_bound": self.decimal_upper_bound,
            "export_final_peak_table": self.export_final_peak_table,
            "export_final_peak_table_format": self.export_final_peak_table_format,
            "continuous_storage": self.continuous_storage,
            "export_precision": self.export_precision,
            "imzml_centroid_tolerance_mz": self.imzml_centroid_tolerance_mz,
            "lock_mass_tolerance_mz": self.lock_mass_tolerance_mz,
            "tuning_auto_y_scale": self.tuning_auto_y_scale,
        }
        for key, variable in assignments.items():
            variable.set(reader_mode_label(defaults[key]) if key=="v3_reader_mode" else defaults[key])

        range_assignments = {
            "range_mass_min": self.range_min_var,
            "range_mass_max": self.range_max_var,
            "range_peak_limit": self.range_peak_limit_var,
            "range_d2window": self.range_d2_var,
            "range_gwindow": self.range_gwindow_var,
            "range_gsigma": self.range_gsigma_var,
            "range_snr_filter_enabled": self.range_snr_enabled_var,
            "range_minimum_snr": self.range_minimum_snr_var,
            "range_decimal_filter_enabled": self.range_decimal_enabled_var,
            "range_decimal_lower_bound": self.range_decimal_lower_var,
            "range_decimal_upper_bound": self.range_decimal_upper_var,
            "range_consensus_tolerance_mz": self.range_consensus_tolerance_var,
            "range_consensus_min_region_support": self.range_consensus_min_regions_var,
            "range_consensus_min_image_support": self.range_consensus_min_images_var,
        }
        for key, variable in range_assignments.items():
            variable.set(reader_mode_label(defaults[key]) if key=="v3_reader_mode" else defaults[key])
        self.range_boundary_mode_var.set(boundary_mode_label(defaults.get("range_boundary_mode")))
        self.range_detection_mode_var.set(detection_mode_label(defaults.get("range_detection_mode")))
        self._rebuild_range_method_fields()
        if getattr(self, "_range_defaults_frame", None) is not None:
            self._populate_range_defaults(self._range_defaults_frame)
        self.peak_ranges = copy.deepcopy(defaults.get("peak_ranges") or [])
        self.export_all_layers.set(str(defaults["layer_selection_expression"]).strip().lower() == "all")
        self._rebuild_range_listbox()
        self._refresh_review_filter_rows()
        self.on_peak_picking_toggle()

        # Restore the readable combobox label for the selected source mode.
        mode = str(defaults["master_peak_source_mode"]).split(":", 1)[0]
        values = list(self.master_source_combo.cget("values"))
        label = next((item for item in values if str(item).startswith(mode + ":")), values[0] if values else mode)
        self.master_source_combo.set(label)
        self.master_peak_source_mode.set(label)
        self.settings_status.config(
            text="Factory defaults restored and the saved defaults file was removed."
        )

    def show_page(self, key: str):
        if key not in self.pages:
            return
        if key == "about":
            self._load_about_notices()
        self.pages[key].tkraise()
        for name, button in self.sidebar_buttons.items():
            try:
                button.state(["disabled"] if name == key else ["!disabled"])
            except Exception:
                pass

    def _set_widget_tree_state(self, widget, enabled: bool):
        for child in widget.winfo_children():
            self._set_widget_tree_state(child, enabled)
            if isinstance(child, (ttk.Entry, ttk.Spinbox, ttk.Combobox, ttk.Checkbutton, ttk.Button, ttk.Radiobutton)):
                try:
                    if enabled:
                        if isinstance(child, ttk.Combobox):
                            child.configure(state="readonly")
                        else:
                            child.state(["!disabled"])
                    else:
                        child.state(["disabled"])
                except Exception:
                    pass

    def on_peak_picking_toggle(self):
        enabled = bool(self.enable_peak_picking.get())
        if hasattr(self, "peak_frame") and self.peak_frame is not None:
            self._set_widget_tree_state(self.peak_frame, enabled)
        if hasattr(self, "preview_btn"):
            try:
                self.preview_btn.state(["!disabled"] if enabled else ["disabled"])
            except Exception:
                pass


    def _range_default_rows(self):
        """Settings-page default rows: only the selected method's knobs."""
        rows = [
            ("Minimum m/z", self.range_min_var, "entry"),
            ("Maximum m/z", self.range_max_var, "entry"),
            ("Peak limit (0 = unlimited)", self.range_peak_limit_var, "entry"),
            ("Gaussian window", self.range_gwindow_var, "entry"),
            ("Gaussian sigma", self.range_gsigma_var, "entry"),
            ("D2 window", self.range_d2_var, "entry"),
            ("Peak detector", self.range_detection_mode_var, "detector_combo"),
            ("Peak start/end mode", self.range_boundary_mode_var, "combo"),
            ("Use SNR filter", self.range_snr_enabled_var, "check"),
            ("Minimum SNR", self.range_minimum_snr_var, "entry"),
            ("Use fractional-m/z filter", self.range_decimal_enabled_var, "check"),
            ("Fractional lower bound", self.range_decimal_lower_var, "entry"),
            ("Fractional upper bound", self.range_decimal_upper_var, "entry"),
            ("Consensus tolerance (m/z)", self.range_consensus_tolerance_var, "entry"),
            ("Minimum region support", self.range_consensus_min_regions_var, "entry"),
            ("Minimum image support", self.range_consensus_min_images_var, "entry"),
        ]
        return rows

    def _populate_range_defaults(self, frame):
        """(Re)build the defaults block so it shows the selected method's knobs."""
        for child in frame.winfo_children():
            child.destroy()
        rows = self._range_default_rows()
        for index, (label, variable, kind) in enumerate(rows):
            block = index // 5
            row = index % 5
            label_column = block * 2
            value_column = label_column + 1
            ttk.Label(frame, text=label + ":").grid(
                row=row, column=label_column, sticky="w", padx=(0 if label_column == 0 else 16, 5), pady=3
            )
            if kind == "check":
                ttk.Checkbutton(frame, variable=variable).grid(row=row, column=value_column, sticky="w", pady=3)
            elif kind == "combo":
                ttk.Combobox(
                    frame, textvariable=variable, values=list(BOUNDARY_MODE_LABELS.values()),
                    state="readonly", width=24,
                ).grid(row=row, column=value_column, sticky="w", pady=3)
            elif kind == "detector_combo":
                combo = ttk.Combobox(
                    frame, textvariable=variable, values=list(DETECTION_MODE_LABELS.values()),
                    state="readonly", width=24,
                )
                combo.grid(row=row, column=value_column, sticky="w", pady=3)
                combo.bind("<<ComboboxSelected>>", lambda _event, target=frame: self._populate_range_defaults(target))
            else:
                ttk.Entry(frame, textvariable=variable, width=12).grid(row=row, column=value_column, sticky="w", pady=3)
        ttk.Label(
            frame,
            text=("These values populate the editor when the program starts. The complete configured range list "
                  "is also saved when current values are saved as defaults. The detector parameters shown "
                  "depend on the selected peak detector."),
            foreground="gray", wraplength=900, justify="left",
        ).grid(row=max(5, (len(rows) + 4) // 5), column=0, columnspan=6, sticky="w", pady=(6, 0))

    def _range_method_fields(self):
        """(label, variable) pairs for the currently selected peak picker."""
        return [
            ("Gaussian window", self.range_gwindow_var),
            ("Gaussian sigma", self.range_gsigma_var),
            ("D2 window", self.range_d2_var),
        ]

    def _rebuild_range_method_fields(self):
        """Show only the settings that the selected method reads."""
        frame = getattr(self, "_range_method_frame", None)
        if frame is None:
            return
        for widget in getattr(self, "_range_method_widgets", []):
            widget.destroy()
        widgets = []
        for column, (label, variable) in enumerate(self._range_method_fields()):
            lbl = ttk.Label(frame, text=label)
            lbl.grid(row=0, column=column, sticky="w", padx=5)
            entry = ttk.Entry(frame, textvariable=variable, width=10)
            entry.grid(row=1, column=column, sticky="w", padx=5)
            widgets.extend([lbl, entry])
        self._range_method_widgets = widgets

    def _range_config_from_controls(self):
        try:
            rmin = float(self.range_min_var.get())
            rmax = float(self.range_max_var.get())
            peak_limit = int(float(self.range_peak_limit_var.get()))
            gwindow = int(float(self.range_gwindow_var.get()))
            gsigma = float(self.range_gsigma_var.get())
            d2window = int(float(self.range_d2_var.get()))
            minimum_snr = float(self.range_minimum_snr_var.get())
            decimal_low = float(self.range_decimal_lower_var.get())
            decimal_high = float(self.range_decimal_upper_var.get())
            consensus_tolerance = float(self.range_consensus_tolerance_var.get())
            minimum_regions = int(float(self.range_consensus_min_regions_var.get()))
            minimum_images = int(float(self.range_consensus_min_images_var.get()))
        except ValueError as exc:
            raise ValueError("All mass-range fields must contain valid numeric values.") from exc
        if rmax <= rmin:
            raise ValueError("Range maximum must be greater than minimum.")
        if peak_limit < 0:
            raise ValueError("Peak limit must be zero (unlimited) or a positive integer.")
        if gwindow < 1:
            raise ValueError("Gaussian window must be positive bins.")
        if d2window < 5 or d2window % 2 != 1:
            raise ValueError("Henderson second-derivative window must be odd and at least 5.")
        if not np.isfinite(gsigma) or gsigma <= 0:
            raise ValueError("Gaussian sigma must be positive.")
        if d2window < 1:
            raise ValueError("D2 window must be positive.")
        if not np.isfinite(minimum_snr) or minimum_snr < 0:
            raise ValueError("Minimum SNR must be non-negative.")
        if not 0 <= decimal_low <= decimal_high <= 1:
            raise ValueError("Decimal bounds must satisfy 0 <= lower <= upper <= 1.")
        if not np.isfinite(consensus_tolerance) or consensus_tolerance < 0:
            raise ValueError("Consensus tolerance must be non-negative.")
        if minimum_regions < 1 or minimum_images < 1:
            raise ValueError("Minimum region and image support must be at least one.")
        cfg = {
            "mass_min": rmin,
            "mass_max": rmax,
            "num_peaks_limit": peak_limit,
            "gwindow": gwindow,
            "gsigma": gsigma,
            "d2window": d2window,
            "boundary_mode": normalize_boundary_mode_shared(self.range_boundary_mode_var.get()),
            "detection_mode": normalize_detection_mode_shared(self.range_detection_mode_var.get()),
            "snr_filter_enabled": bool(self.range_snr_enabled_var.get()),
            "minimum_snr": minimum_snr,
            "decimal_filter_enabled": bool(self.range_decimal_enabled_var.get()),
            "decimal_lower_bound": decimal_low,
            "decimal_upper_bound": decimal_high,
            "consensus_tolerance_mz": consensus_tolerance,
            "consensus_min_region_support": minimum_regions,
            "consensus_min_image_support": minimum_images,
        }
        return cfg

    @staticmethod
    def _range_description(index: int, cfg: dict) -> str:
        decimal = (
            f"{cfg['decimal_lower_bound']:.3f}-{cfg['decimal_upper_bound']:.3f}"
            if cfg.get("decimal_filter_enabled") else "off"
        )
        snr = f">={cfg['minimum_snr']:g}" if cfg.get("snr_filter_enabled") else "off"
        limit = cfg.get("num_peaks_limit", 0)
        detector_note = f"Henderson (G={cfg['gwindow']}/{cfg['gsigma']:g}, D2={cfg['d2window']})"
        return (
            f"{index + 1}: {cfg['mass_min']:.6g}-{cfg['mass_max']:.6g} m/z | limit={limit or 'all'} | "
            f"{detector_note} | "
            f"start/end={cfg.get('boundary_mode', 'd2_zone')} | SNR={snr} | "
            f"decimal={decimal} | consensus={cfg['consensus_tolerance_mz']:g} m/z, "
            f"regions>={cfg['consensus_min_region_support']}, images>={cfg['consensus_min_image_support']}"
        )

    def _rebuild_range_listbox(self):
        self.range_listbox.delete(0, tk.END)
        for index, cfg in enumerate(self.peak_ranges):
            self.range_listbox.insert(tk.END, self._range_description(index, cfg))

    def add_range(self):
        try:
            cfg = self._range_config_from_controls()
        except ValueError as exc:
            messagebox.showerror("Peak range", str(exc))
            return
        self.peak_ranges.append(cfg)
        self._rebuild_range_listbox()
        self._refresh_review_filter_rows()
        self._invalidate_peak_preview("Peak ranges changed; regenerate the review.")
        self.range_min_var.set("")
        self.range_max_var.set("")

    def load_selected_range(self):
        selection = self.range_listbox.curselection()
        if not selection:
            return
        cfg = self.peak_ranges[int(selection[0])]
        self.range_min_var.set(str(cfg["mass_min"]))
        self.range_max_var.set(str(cfg["mass_max"]))
        self.range_peak_limit_var.set(str(cfg.get("num_peaks_limit", 500)))
        self.range_gwindow_var.set(str(cfg.get("gwindow", 31)))
        self.range_gsigma_var.set(str(cfg.get("gsigma", 5.0)))
        self.range_d2_var.set(str(cfg.get("d2window", 21)))
        self.range_boundary_mode_var.set(boundary_mode_label(cfg.get("boundary_mode")))
        self.range_detection_mode_var.set(detection_mode_label(cfg.get("detection_mode")))
        self._rebuild_range_method_fields()
        self.range_snr_enabled_var.set(bool(cfg.get("snr_filter_enabled", False)))
        self.range_minimum_snr_var.set(str(cfg.get("minimum_snr", 3.0)))
        self.range_decimal_enabled_var.set(bool(cfg.get("decimal_filter_enabled", False)))
        self.range_decimal_lower_var.set(str(cfg.get("decimal_lower_bound", 0.0)))
        self.range_decimal_upper_var.set(str(cfg.get("decimal_upper_bound", 1.0)))
        self.range_consensus_tolerance_var.set(str(cfg.get("consensus_tolerance_mz", 0.02)))
        self.range_consensus_min_regions_var.set(str(cfg.get("consensus_min_region_support", 2)))
        self.range_consensus_min_images_var.set(str(cfg.get("consensus_min_image_support", 1)))

    def update_selected_range(self):
        selection = self.range_listbox.curselection()
        if not selection:
            messagebox.showinfo("Peak range", "Select a range to update.")
            return
        try:
            cfg = self._range_config_from_controls()
        except ValueError as exc:
            messagebox.showerror("Peak range", str(exc))
            return
        index = int(selection[0])
        self.peak_ranges[index] = cfg
        self._rebuild_range_listbox()
        self.range_listbox.selection_set(index)
        self._refresh_review_filter_rows()
        self._invalidate_peak_preview("Peak ranges changed; regenerate the review.")

    def remove_selected_range(self):
        selection = self.range_listbox.curselection()
        if not selection:
            return
        del self.peak_ranges[int(selection[0])]
        self._rebuild_range_listbox()
        self._refresh_review_filter_rows()
        self._invalidate_peak_preview("Peak ranges changed; regenerate the review.")

    def clear_ranges(self):
        self.peak_ranges = []
        self._rebuild_range_listbox()
        self._refresh_review_filter_rows()
        self._invalidate_peak_preview("Peak ranges changed; regenerate the review.")
