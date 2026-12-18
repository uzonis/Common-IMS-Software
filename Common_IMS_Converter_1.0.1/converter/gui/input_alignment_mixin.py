from __future__ import annotations

"""Input selection, source metadata and profile-spectrum alignment actions."""

import json
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from ..alignment import (
    validate_mass_axis,
    select_mass_window,
    resample_to_reference,
    arrays_close,
    alignment_counts,
    alignment_mass_axis,
    apply_alignment_operations,
    determine_common_valid_slice,
    canonicalize_alignment_operation,
)
from ..alignment_recipe import (
    build_alignment_recipe_payload,
    match_alignment_recipe_to_meta_paths,
    saved_reference_mass_filters,
    describe_reference_axis_mismatch,
)
from ..data_sources import open_data_source
from ..data_sources.common import map_centroid_spectrum, cluster_centroid_axis
from ..data_sources.factory import deduplicate_input_collections, find_supported_inputs_recursive
from ..utils import array_sha256, make_json_safe
from ..acquisition_metadata import METADATA_FIELDS, merge_metadata, normalize_manual_value
from .alignment_window import SumSpectraAlignerWindow


_INPUT_FILETYPES = [
    (
        "Supported imaging-MS files",
        "*.meta *.imzML *.imzml *.h5 *.hdf5 *.BIF6 *.bif6",
    ),
    ("Ionoptika V3 metadata", "*.meta"),
    ("imzML", "*.imzML *.imzml"),
    ("IONTOF BIF6", "*.BIF6 *.bif6"),
    ("Canonical HDF5", "*.h5 *.hdf5"),
    ("All files", "*.*"),
]


class InputAlignmentMixin:
    def _current_alignment_key(self):
        return (
            tuple(self.meta_paths),
            self.reference_input_path.get().strip(),
            self.mass_min.get().strip(),
            self.mass_max.get().strip(),
            float(self.imzml_centroid_tolerance_mz.get()),
        )

    def _invalidate_alignment(self):
        self.reference_mass = None
        self._legacy_reference_mass = None
        self.reference_time = None
        self.reference_polarity = ""
        self.original_sum_data = None
        self.aligned_sum_data = None
        self.spectrum_names = []
        self.operations_by_spec = []
        self.alignment_key = None
        self.input_formats = []
        self.input_shapes = []
        self.spectrum_representations = []
        self.master_peak_preview_cache = None
        self.per_file_peak_preview_cache = None
        self.per_file_review_viewed = set()
        self.pending_per_file_conversion_plan = None
        self.pending_per_file_start_after_review = False
        if hasattr(self, "alignment_status"):
            self.alignment_status.config(
                text=(
                    "No alignment loaded. Select the profile spectrum that defines the reference m/z values. "
                    "Already-centroided inputs do not use profile alignment."
                )
            )

    def _selected_reference_index(self) -> int:
        if not self.meta_paths:
            return 0
        selected = self.reference_input_path.get().strip()
        try:
            return self.meta_paths.index(selected)
        except ValueError:
            return 0

    def _update_reference_selector(self):
        values = list(self.meta_paths)
        if hasattr(self, "reference_input_combo"):
            self.reference_input_combo.configure(values=values)
        current = self.reference_input_path.get().strip()
        if current not in values:
            self.reference_input_path.set(values[0] if values else "")

    def on_reference_input_changed(self):
        self._invalidate_alignment()
        if self.reference_input_path.get():
            self.status_bar.config(text=f"Reference spectrum: {Path(self.reference_input_path.get()).name}")

    def _update_input_display(self):
        if not self.meta_paths:
            self.input_display.set("")
        elif len(self.meta_paths) == 1:
            self.input_display.set(self.meta_paths[0])
        else:
            self.input_display.set(
                f"{len(self.meta_paths)} files selected; first input: {Path(self.meta_paths[0]).name}"
            )

    def _set_inputs(self, paths: List[str]):
        self.meta_paths = deduplicate_input_collections(paths)
        self.roi_files_by_meta = {
            path: list(roi_paths) if isinstance(roi_paths, (list, tuple)) else [str(roi_paths)]
            for path, roi_paths in self.roi_files_by_meta.items()
            if path in self.meta_paths
        }
        self.acquisition_metadata_overrides = {
            path: dict(values) for path, values in self.acquisition_metadata_overrides.items()
            if path in self.meta_paths
        }
        # A single-file selection always writes beside the selected source.
        if len(self.meta_paths) == 1:
            self.output_dir.set(str(Path(self.meta_paths[0]).parent))
        self._update_reference_selector()
        self._invalidate_alignment()
        self._update_input_display()
        self.status_bar.config(text=f"Selected {len(self.meta_paths)} input collection(s)")


    def browse_inputs(self):
        filenames = filedialog.askopenfilenames(
            title="Select one or more imaging-MS inputs",
            filetypes=_INPUT_FILETYPES,
        )
        if filenames:
            self._set_inputs(list(filenames))

    def browse_input_folder(self):
        folder = filedialog.askdirectory(
            title="Select a parent folder containing imaging-MS inputs"
        )
        if not folder:
            return
        paths = find_supported_inputs_recursive(folder)
        if not paths:
            messagebox.showerror(
                "Input files",
                "No supported .meta, imzML, or canonical HDF5 inputs were found recursively.",
            )
            return
        self._set_inputs(paths)
        self.output_dir.set(folder)
        self.log(f"Found {len(paths)} supported input collection(s) recursively under: {folder}")

    def browse_output_dir(self):
        folder = filedialog.askdirectory(title="Select output folder")
        if folder:
            self.output_dir.set(folder)
            self.status_bar.config(text=f"Output folder: {folder}")

    def browse_imported_peak_table(self):
        filename = filedialog.askopenfilename(
            title="Select imported master peak table",
            filetypes=[
                ("CSV/Excel files", "*.csv *.xlsx"),
                ("CSV files", "*.csv"),
                ("Excel files", "*.xlsx"),
                ("All files", "*.*"),
            ],
        )
        if filename:
            self.imported_peak_table_path.set(filename)
            text = "imported_table: Global — imported reusable CSV/XLSX table"
            self.master_source_combo.set(text)
            self.master_peak_source_mode.set(text)
            self.status_bar.config(text=f"Imported peak table selected: {Path(filename).name}")

    def _get_master_peak_mode(self) -> str:
        text = str(self.master_peak_source_mode.get()).strip()
        return text.split(":", 1)[0].strip() if ":" in text else (text or "per_file")

    def open_roi_assignment_window(self):
        if not self.meta_paths:
            messagebox.showerror("ROI files", "Please select input files first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Assign ROI files for spatial-consensus peak detection")
        win.geometry("1040x560")
        outer = ttk.Frame(win, padding=8)
        outer.pack(fill="both", expand=True)
        ttk.Label(
            outer,
            text=(
                "Assign zero, one, or multiple CSV/XLSX ROI coordinate files to each source image. "
                "Each file is treated as one independent ROI. Accepted layouts are exactly three columns "
                "X, Y, Z, or one column whose cells contain X,Y,Z."
            ),
            justify="left",
            wraplength=990,
        ).pack(anchor="w", pady=(0, 6))
        canvas = tk.Canvas(outer, highlightthickness=0)
        scroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.columnconfigure(1, weight=1)
        inner.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        row_vars = {}

        def choose_files(source_path, variable):
            filenames = filedialog.askopenfilenames(
                title=f"Select one or more ROI files for {Path(source_path).name}",
                filetypes=[
                    ("CSV/Excel files", "*.csv *.xlsx"),
                    ("CSV files", "*.csv"),
                    ("Excel files", "*.xlsx"),
                    ("All files", "*.*"),
                ],
            )
            if filenames:
                variable.set(";".join(str(v) for v in filenames))

        for row, source_path in enumerate(self.meta_paths):
            ttk.Label(inner, text=Path(source_path).name, width=34).grid(
                row=row, column=0, sticky="w", padx=(0, 4), pady=2
            )
            existing = self.roi_files_by_meta.get(source_path, [])
            if isinstance(existing, str):
                existing = [existing]
            variable = tk.StringVar(value=";".join(existing))
            row_vars[source_path] = variable
            ttk.Entry(inner, textvariable=variable, width=84).grid(
                row=row, column=1, sticky="ew", padx=4, pady=2
            )
            ttk.Button(
                inner,
                text="Browse multiple…",
                command=lambda p=source_path, v=variable: choose_files(p, v),
            ).grid(row=row, column=2, sticky="w", padx=4, pady=2)

        def apply_and_close():
            from ..roi import read_roi_file

            assignments = {
                path: [value.strip() for value in variable.get().split(";") if value.strip()]
                for path, variable in row_vars.items()
            }
            try:
                for paths in assignments.values():
                    for path in paths:
                        read_roi_file(path, coordinate_base=int(self.roi_coordinate_base.get()))
            except ValueError as exc:
                messagebox.showerror("ROI coordinates", str(exc), parent=win)
                return
            self.roi_files_by_meta = {path: paths for path, paths in assignments.items() if paths}
            text = "spatial_consensus_roi: Global — spatial consensus from ROI files"
            self.master_source_combo.set(text)
            self.master_peak_source_mode.set(text)
            self._invalidate_peak_preview("ROI assignments changed; regenerate the review.")
            total_rois = sum(len(v) for v in self.roi_files_by_meta.values())
            self.status_bar.config(
                text=f"Assigned {total_rois} ROI file(s) across {len(self.roi_files_by_meta)} source(s)"
            )
            win.destroy()

        buttons = ttk.Frame(outer)
        buttons.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Apply", command=apply_and_close).pack(side="right", padx=4)
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="right", padx=4)

    def open_metadata_editor(self):
        """Edit normalized acquisition metadata for one, selected, or all datasets."""
        if not self.meta_paths:
            messagebox.showerror("Acquisition metadata", "Select at least one input first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Acquisition metadata overrides")
        win.geometry("1120x760")
        outer = ttk.Frame(win, padding=8)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(1, weight=1)
        ttk.Label(
            outer,
            text=(
                "Select datasets on the left, edit the desired fields, and apply to the selection or to all datasets. "
                "Clear a previously edited field to restore its source value."
            ),
            wraplength=1050,
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        left = ttk.Frame(outer)
        left.grid(row=1, column=0, sticky="nsw", padx=(0, 10))
        dataset_list = tk.Listbox(left, selectmode=tk.EXTENDED, width=38, height=28, exportselection=False)
        dataset_list.pack(fill="y", expand=True)
        for path in self.meta_paths:
            dataset_list.insert(tk.END, Path(path).name)
        dataset_list.selection_set(0)

        right_canvas = tk.Canvas(outer, highlightthickness=0)
        right_canvas.grid(row=1, column=1, sticky="nsew")
        scroll = ttk.Scrollbar(outer, orient="vertical", command=right_canvas.yview)
        scroll.grid(row=1, column=2, sticky="ns")
        form = ttk.Frame(right_canvas)
        form.columnconfigure(1, weight=1)
        right_canvas.create_window((0, 0), window=form, anchor="nw")
        right_canvas.configure(yscrollcommand=scroll.set)
        form.bind("<Configure>", lambda _e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))

        variables: Dict[str, tk.StringVar] = {}
        for row, (key, label, unit) in enumerate(METADATA_FIELDS):
            text = f"{label} ({unit})" if unit else label
            ttk.Label(form, text=text).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
            var = tk.StringVar()
            variables[key] = var
            ttk.Entry(form, textvariable=var, width=52).grid(row=row, column=1, sticky="ew", pady=3)

        source_cache: Dict[str, Dict[str, Any]] = {}
        status = tk.StringVar(value="")
        ttk.Label(outer, textvariable=status, foreground="gray", wraplength=1000).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(7, 0)
        )

        def source_metadata(path: str) -> Dict[str, Any]:
            if path not in source_cache:
                with open_data_source(path, centroid_tolerance_mz=float(self.imzml_centroid_tolerance_mz.get())) as reader:
                    source_cache[path] = dict(reader.info.metadata or {})
                    source_cache[path].setdefault("polarity", reader.info.polarity)
                    source_cache[path].setdefault("fov_x", reader.info.fov_x_um)
                    source_cache[path].setdefault("fov_y", reader.info.fov_y_um)
            return source_cache[path]

        loaded_values: Dict[str, Any] = {}

        def load_selected(_event=None):
            sel = dataset_list.curselection()
            if not sel:
                return
            path = self.meta_paths[int(sel[0])]
            try:
                merged = merge_metadata(source_metadata(path), self.acquisition_metadata_overrides.get(path))
                loaded_values.clear()
                for key, var in variables.items():
                    value = merged.get(key)
                    loaded_values[key] = normalize_manual_value(value, key)
                    var.set("" if loaded_values[key] is None else str(value))
                status.set(f"Showing source values + overrides for {Path(path).name}")
            except Exception as exc:
                loaded_values.clear()
                for var in variables.values():
                    var.set("")
                status.set(f"Could not read source metadata: {exc}")

        dataset_list.bind("<<ListboxSelect>>", load_selected)
        load_selected()

        def apply_to(indices):
            if not loaded_values or not indices:
                return
            values = {
                key: value for key, var in variables.items()
                if (value := normalize_manual_value(var.get(), key)) != loaded_values[key]
            }
            if not values:
                status.set("No metadata values were changed.")
                return
            pending = {}
            try:
                for idx in indices:
                    path = self.meta_paths[int(idx)]
                    source = merge_metadata(source_metadata(path), None)
                    existing = dict(self.acquisition_metadata_overrides.get(path) or {})
                    for key, value in values.items():
                        if value is None or value == normalize_manual_value(source.get(key), key):
                            existing.pop(key, None)
                        else:
                            existing[key] = value
                    pending[path] = existing
            except Exception as exc:
                status.set(f"Could not read source metadata: {exc}")
                return
            self.acquisition_metadata_overrides.update(pending)
            load_selected()
            self.log(f"Acquisition metadata overrides updated for {len(pending)} dataset(s).")
            status.set(f"Applied {len(values)} changed field(s) to {len(pending)} dataset(s).")

        buttons = ttk.Frame(outer)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Reload source values", command=load_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            buttons, text="Apply to selected", command=lambda: apply_to(dataset_list.curselection())
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            buttons, text="Apply to all", command=lambda: apply_to(range(len(self.meta_paths)))
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Close", command=win.destroy).pack(side=tk.LEFT, padx=4)

    def log(self, message: str):
        self.log_text.insert(tk.END, str(message) + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def update_info_display(self, text: str):
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", text)
        self.info_text.config(state=tk.DISABLED)

    def load_info(self):
        if not self.meta_paths:
            messagebox.showerror("Input information", "Please select at least one input first.")
            return
        lines = [f"Selected inputs: {len(self.meta_paths)}", ""]
        try:
            for index, path in enumerate(self.meta_paths, start=1):
                with open_data_source(
                    path,
                    centroid_tolerance_mz=float(self.imzml_centroid_tolerance_mz.get()),
                ) as reader:
                    summary = reader.inspection_summary()
                    mz_min = summary.get("mz_min")
                    mz_max = summary.get("mz_max")
                    if mz_min is None or mz_max is None:
                        mz_range_text = "unknown"
                    else:
                        mz_range_text = f"{float(mz_min):.6g} - {float(mz_max):.6g}"
                    mz_note = str(summary.get("mz_note") or "").strip()
                    if mz_note:
                        mz_range_text += f" ({mz_note})"
                    lines.extend(
                        [
                            f"[{index}] {Path(path).name}",
                            f"  Format: {summary['format_name']}",
                            f"  Spectrum representation: {summary['spectrum_representation']}",
                            f"  Storage mode: {summary['storage_mode']}",
                            f"  Image: {summary['xpixels']} x {summary['ypixels']} pixels; layers: {summary['layers']}",
                            f"  m/z bins/features: {int(summary.get('n_mz') or 0):,}",
                            f"  m/z range: {mz_range_text}",
                            f"  Polarity: {summary.get('polarity') or 'not specified'}",
                            f"  FOV X/Y (µm): {summary.get('fov_x_um') if summary.get('fov_x_um') is not None else 'unknown'} / "
                            f"{summary.get('fov_y_um') if summary.get('fov_y_um') is not None else 'unknown'}",
                            "",
                        ]
                    )
            self.update_info_display("\n".join(lines))
            self.status_bar.config(text="Input information loaded")
        except Exception as exc:
            messagebox.showerror("Input information", f"Could not inspect input:\n\n{exc}")
            traceback.print_exc()

    def parse_mass_range(self):
        try:
            mass_min = float(self.mass_min.get()) if self.mass_min.get().strip() else None
            mass_max = float(self.mass_max.get()) if self.mass_max.get().strip() else None
        except ValueError as exc:
            raise ValueError("Invalid mass range. Enter numeric m/z values only.") from exc
        if mass_min is not None and mass_max is not None and mass_max <= mass_min:
            raise ValueError("Maximum output m/z must be greater than minimum output m/z.")
        return mass_min, mass_max

    def load_sumspectra_for_alignment(self, force: bool = False):
        """Load source total spectra onto one common review/alignment axis.

        Profile inputs use the user-selected input as the internal reference.
        Already-centroided inputs use the consolidated union of all source
        feature axes so peaks unique to later files are not discarded.
        """
        if not self.meta_paths:
            raise ValueError("Select at least one input first.")
        key = self._current_alignment_key()
        if not force and self.alignment_key == key and self.aligned_sum_data is not None:
            return

        mass_min, mass_max = self.parse_mass_range()
        readers = []
        try:
            for path in self.meta_paths:
                readers.append(open_data_source(
                    path,
                    centroid_tolerance_mz=float(self.imzml_centroid_tolerance_mz.get()),
                ))
            infos = [reader.info for reader in readers]
            representations = [info.spectrum_representation for info in infos]
            if len(set(representations)) > 1:
                raise ValueError(
                    "A single batch cannot mix profile and already-centroided inputs. "
                    "Convert the two representations in separate batches."
                )

            reference_index = self._selected_reference_index()
            reference_info = infos[reference_index]
            if representations[0] == "profile":
                ref_i0, ref_i1 = select_mass_window(reference_info.mz_axis, mass_min, mass_max)
                legacy_reference_mass = np.asarray(reference_info.mz_axis[ref_i0:ref_i1])
                reference_mass = np.asarray(legacy_reference_mass, dtype=np.float32)
            else:
                reference_mass = np.asarray(cluster_centroid_axis(
                    [np.asarray(info.mz_axis, dtype=np.float64) for info in infos],
                    float(self.imzml_centroid_tolerance_mz.get()),
                ), dtype=np.float64)
                if reference_mass.size < 1:
                    raise ValueError("The selected centroid inputs contain no features.")
                lo = 0 if mass_min is None else int(np.searchsorted(reference_mass, mass_min, side="left"))
                hi = reference_mass.size if mass_max is None else int(np.searchsorted(reference_mass, mass_max, side="right"))
                reference_mass = reference_mass[max(0, lo):min(reference_mass.size, hi)]
                if reference_mass.size < 1:
                    raise ValueError("The selected centroid mass range is empty.")

            spectra = []
            names = []
            for source_index, (reader, info) in enumerate(zip(readers, infos)):
                source_axis = np.asarray(info.mz_axis, dtype=np.float64)
                source_sum = np.asarray(info.sumspectrum)
                if source_axis.size != source_sum.size:
                    raise ValueError(
                        f"Total-spectrum length differs from the m/z axis in {Path(info.path).name}."
                    )
                if info.spectrum_representation == "profile":
                    from ..bin_alignment import source_sum_by_bins
                    reference_sum = alignment_counts(
                        source_sum_by_bins(source_axis, source_sum, reference_info.mz_axis, ref_i0, ref_i1)
                    )
                else:
                    reference_sum = map_centroid_spectrum(
                        source_axis,
                        source_sum,
                        reference_mass,
                        float(self.imzml_centroid_tolerance_mz.get()),
                    )
                spectra.append(reference_sum)
                names.append(Path(info.path).stem)
                self.log(
                    f"Loaded total spectrum {source_index + 1}/{len(infos)}: "
                    f"{Path(info.path).name} ({reference_sum.size} reference points)"
                )

            profile = representations[0] == "profile"
            self.reference_mass = reference_mass
            self._legacy_reference_mass = legacy_reference_mass if profile else reference_mass
            self.reference_time = np.arange(reference_mass.size, dtype=np.float64)
            self.reference_polarity = str(reference_info.polarity or "")
            self.original_sum_data = np.ma.column_stack(spectra) if profile else np.column_stack(spectra)
            self.aligned_sum_data = self.original_sum_data.copy()
            self.spectrum_names = names
            self.operations_by_spec = [[] for _ in self.meta_paths]
            self.alignment_key = key
            self.input_formats = [info.format_name for info in infos]
            self.input_shapes = [
                {"xpixels": int(info.xpixels), "ypixels": int(info.ypixels), "layers": int(info.layers)}
                for info in infos
            ]
            self.spectrum_representations = representations
            if representations[0] == "profile":
                common_i0, common_i1 = determine_common_valid_slice(self.aligned_sum_data)
                status = (
                    f"Loaded {len(infos)} profile total spectra on {Path(reference_info.path).name}'s reference axis. "
                    f"Common valid interval: {common_i1 - common_i0} bins."
                )
            else:
                status = (
                    f"Loaded {len(infos)} centroid total spectra on a consolidated union axis "
                    f"({reference_mass.size:,} features). Profile alignment is not applicable."
                )
            self.alignment_status.config(text=status)
        finally:
            for reader in readers:
                try:
                    reader.close()
                except Exception:
                    pass

    def open_alignment_window(self):
        try:
            self.load_sumspectra_for_alignment(force=False)
            if not self.spectrum_representations or self.spectrum_representations[0] != "profile":
                raise ValueError("Mass alignment is available only for profile/continuous spectra.")
            alignment_mass_axis(self.reference_mass)
        except Exception as exc:
            messagebox.showerror("Alignment", str(exc))
            return
        win = tk.Toplevel(self.root)
        SumSpectraAlignerWindow(
            win,
            mass_axis=self.reference_mass,
            data_matrix=self.aligned_sum_data,
            original_data_matrix=self.original_sum_data,
            spectrum_names=self.spectrum_names,
            operations_by_spec=self.operations_by_spec,
            reference_spectrum_index=self._selected_reference_index(),
            lock_search_window=float(self.lock_mass_tolerance_mz.get()),
            on_apply_callback=self.receive_alignment,
            on_reference_change_callback=self.reload_alignment_reference_for_window,
        )

    def view_current_alignment(self):
        """Reopen the applied aligned spectra without regenerating alignment.

        open_alignment_window() honors alignment_key and restores the recorded
        per-spectrum operations rather than resetting the existing alignment.
        """
        if self.aligned_sum_data is None or self.reference_mass is None:
            messagebox.showinfo("View alignment", "Load or align your spectra first.")
            return
        self.open_alignment_window()

    def reload_alignment_reference_for_window(self, reference_index: int) -> Dict[str, Any]:
        """Reload all profile SUMSPECTRA on the newly selected reference file axis."""
        reference_index = int(reference_index)
        if not 0 <= reference_index < len(self.meta_paths):
            raise ValueError("The selected reference spectrum is outside the input list.")
        previous_reference = self.reference_input_path.get().strip()
        try:
            self.reference_input_path.set(self.meta_paths[reference_index])
            self._invalidate_alignment()
            self.load_sumspectra_for_alignment(force=True)
            alignment_mass_axis(self.reference_mass)
        except Exception:
            # Keep the main window consistent if the newly selected source cannot
            # be opened. The aligner will also restore its radio selection.
            self.reference_input_path.set(previous_reference or self.meta_paths[0])
            self._invalidate_alignment()
            try:
                self.load_sumspectra_for_alignment(force=True)
            except Exception:
                pass
            raise
        self._invalidate_peak_preview("Reference spectrum changed; regenerate the peak review.")
        self.status_bar.config(
            text=f"Reference spectrum: {Path(self.meta_paths[reference_index]).name}"
        )
        return {
            "mass_axis": self.reference_mass.copy(),
            "data_matrix": self.aligned_sum_data.copy(),
            "original_data_matrix": self.original_sum_data,
            "spectrum_names": list(self.spectrum_names),
            "operations_by_spec": [[dict(op) for op in ops] for ops in self.operations_by_spec],
        }

    def receive_alignment(
        self,
        aligned_data,
        operations_by_spec,
        reference_spectrum_index: int = None,
        lock_mass_tolerance_mz: float = None,
    ):
        if reference_spectrum_index is not None and self.meta_paths:
            reference_spectrum_index = max(0, min(int(reference_spectrum_index), len(self.meta_paths) - 1))
            self.reference_input_path.set(self.meta_paths[reference_spectrum_index])
        if lock_mass_tolerance_mz is not None:
            try:
                tolerance = float(lock_mass_tolerance_mz)
                if np.isfinite(tolerance) and tolerance > 0:
                    self.lock_mass_tolerance_mz.set(tolerance)
            except (TypeError, ValueError, tk.TclError):
                pass
        self.aligned_sum_data = alignment_counts(aligned_data)
        self.operations_by_spec = [
            [dict(operation) for operation in operations]
            for operations in operations_by_spec
        ]
        operation_count = sum(len(operations) for operations in self.operations_by_spec)
        self._invalidate_peak_preview("Alignment changed; regenerate the peak review.")
        self.alignment_status.config(
            text=(
                f"Alignment applied: {operation_count} operation(s) across "
                f"{len(self.operations_by_spec)} source(s)."
            )
        )
        self.log(f"Alignment applied: {operation_count} total operation(s).")

    def export_alignment_recipe(self):
        if not self.meta_paths:
            messagebox.showerror("Save alignment file", "Please select input files first.")
            return
        try:
            self.load_sumspectra_for_alignment(force=False)
            if self.spectrum_representations[0] != "profile":
                raise ValueError("Alignment recipes are only defined for profile spectra.")
            mass_min, mass_max = self.parse_mass_range()
            final_i0, final_i1 = determine_common_valid_slice(self.aligned_sum_data)
            payload = build_alignment_recipe_payload(
                self.meta_paths,
                self.spectrum_names,
                self.reference_mass,
                self.operations_by_spec,
                reference_input_path=self.reference_input_path.get(),
                mass_min=mass_min,
                mass_max=mass_max,
                final_i0=final_i0,
                final_i1=final_i1,
            )
        except Exception as exc:
            messagebox.showerror("Save alignment file", str(exc))
            return
        save_path = filedialog.asksaveasfilename(
            title="Save reusable alignment file",
            initialfile=f"{Path(self.meta_paths[0]).stem}_alignment_recipe.json",
            defaultextension=".json",
            filetypes=[("Alignment recipe JSON", "*.json"), ("All files", "*.*")],
        )
        if not save_path:
            return
        try:
            with open(save_path, "w", encoding="utf-8") as handle:
                json.dump(make_json_safe(payload), handle, indent=2, sort_keys=True)
        except Exception as exc:
            messagebox.showerror("Save alignment file", f"Could not write file:\n\n{exc}")
            return
        self.log(f"Saved reusable alignment file: {save_path}")
        messagebox.showinfo("Save alignment file", f"Alignment file saved:\n{save_path}")

    def import_alignment_recipe(self):
        if not self.meta_paths:
            messagebox.showerror("Load alignment file", "Please select input files first.")
            return
        recipe_path = filedialog.askopenfilename(
            title="Load reusable alignment file",
            filetypes=[("Alignment recipe JSON", "*.json"), ("All files", "*.*")],
        )
        if not recipe_path:
            return

        # A failed import must not destroy a previously loaded alignment or
        # leave the controls on an axis other than the one shown in the GUI.
        saved_controls = (
            self.reference_input_path.get(), self.mass_min.get(), self.mass_max.get(),
        )
        state_keys = (
            "reference_mass", "reference_time", "reference_polarity",
            "original_sum_data", "aligned_sum_data", "spectrum_names", "_legacy_reference_mass",
            "operations_by_spec", "alignment_key", "input_formats", "input_shapes",
            "spectrum_representations",
        )
        saved_state = {name: getattr(self, name, None) for name in state_keys}
        saved_alignment_status = self.alignment_status.cget("text")
        previous_suspension = getattr(self, "_suspend_peak_preview_invalidation", False)
        self._suspend_peak_preview_invalidation = True
        try:
            with open(recipe_path, "r", encoding="utf-8") as handle:
                recipe = json.load(handle)
            if recipe.get('profile_alignment_sampling')!='bin_index_no_automatic_resampling':
                self.log('Warning: this alignment recipe predates bin-preserving loading. Recreate or verify it if source calibrations differ.')
            operations_by_spec, warnings = match_alignment_recipe_to_meta_paths(
                recipe, self.meta_paths
            )
            recipe_reference = str(recipe.get("reference_input_path") or "")
            if recipe_reference:
                reference_name = Path(recipe_reference).name.casefold()
                matches = [
                    path for path in self.meta_paths
                    if Path(path).name.casefold() == reference_name
                ]
                if len(matches) == 1:
                    self.reference_input_path.set(matches[0])
                elif len(matches) > 1:
                    raise ValueError(
                        "Multiple selected files share the saved reference filename. "
                        "Select a unique set of inputs before loading the recipe."
                    )
                else:
                    raise ValueError(
                        "The saved reference input is not among the selected files: "
                        f"{recipe_reference}"
                    )

            # Previously the JSON stored these values but the loader ignored
            # them.  The same reference file cropped differently produces a
            # different bin-index axis, and therefore a different SHA-256.
            reference_metadata = recipe.get("reference_mass", {}) or {}
            saved_filters = saved_reference_mass_filters(recipe)
            if saved_filters is not None:
                self.mass_min.set(saved_filters[0])
                self.mass_max.set(saved_filters[1])

            self.load_sumspectra_for_alignment(force=True)
            if self.spectrum_representations[0] != "profile":
                raise ValueError("Alignment recipes cannot be applied to centroid data.")
            alignment_mass_axis(self.reference_mass)
            expected_hash = reference_metadata.get("sha256_float64_le")
            accepted_hashes = {
                array_sha256(self.reference_mass),
                array_sha256(self._legacy_reference_mass if self._legacy_reference_mass is not None else self.reference_mass),
            }
            if expected_hash and str(expected_hash) not in accepted_hashes:
                raise ValueError(describe_reference_axis_mismatch(
                    reference_metadata, self.reference_mass,
                    self.reference_input_path.get(),
                ))
            if len(operations_by_spec) != len(self.meta_paths):
                raise ValueError("Recipe operation count does not match the selected input count.")
            aligned_columns = []
            for index, operations in enumerate(operations_by_spec):
                for operation in operations:
                    operation_hash = operation.get("reference_axis_sha256")
                    if operation_hash and str(operation_hash) not in accepted_hashes:
                        raise ValueError(
                            f"An operation for {Path(self.meta_paths[index]).name} "
                            "was recorded on a different axis."
                        )
                aligned_columns.append(
                    apply_alignment_operations(
                        self.original_sum_data[:, index], self.reference_mass, operations
                    )
                )
            aligned_data = np.ma.column_stack(aligned_columns)
            checked_operations = [
                [canonicalize_alignment_operation(operation) for operation in operations]
                for operations in operations_by_spec
            ]
            operation_count = sum(len(operations) for operations in checked_operations)
        except Exception as exc:
            self.reference_input_path.set(saved_controls[0])
            self.mass_min.set(saved_controls[1])
            self.mass_max.set(saved_controls[2])
            for name, value in saved_state.items():
                setattr(self, name, value)
            self.alignment_status.config(text=saved_alignment_status)
            self._suspend_peak_preview_invalidation = previous_suspension
            messagebox.showerror(
                "Load alignment file",
                f"Could not safely load/apply alignment file:\n\n{exc}",
            )
            return

        self._suspend_peak_preview_invalidation = previous_suspension
        self.aligned_sum_data = aligned_data
        self.operations_by_spec = checked_operations
        for warning in warnings:
            self.log("Alignment recipe warning: " + str(warning))
        self._invalidate_peak_preview("Alignment changed; regenerate the peak review.")
        self.alignment_status.config(
            text=(
                f"Loaded {Path(recipe_path).name}; applied {operation_count} operation(s) "
                f"across {len(self.meta_paths)} source(s)."
            )
        )
        messagebox.showinfo("Load alignment file", self.alignment_status.cget("text"))
