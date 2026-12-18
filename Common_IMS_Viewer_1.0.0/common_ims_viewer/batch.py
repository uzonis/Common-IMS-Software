"""Batch extraction across multiple Common HDF5 experiments."""
from __future__ import annotations

import csv
import gc
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional

import numpy as np

from .responsive import OutlineListbox
from .constants import APP_TITLE
from .hdf5_data import CanonicalHDF5


class BatchMixin:
    """UI and extraction routines that apply the active experiment's settings to files."""

    def build_batch_tab(self, parent):
        files_box = ttk.LabelFrame(parent, text="Experiments to process", padding=5)
        files_box.pack(fill=tk.BOTH, expand=True)
        ttk.Label(
            files_box,
            text="Select the HDF5 experiments that should receive the same extraction settings as the current experiment.",
            wraplength=245,
        ).pack(fill=tk.X, pady=(0, 4))
        ttk.Button(files_box, text="Select files", command=self.batch_select_files).pack(fill=tk.X)

        list_frame = ttk.Frame(files_box)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        self.batch_file_list = OutlineListbox(list_frame, selectmode=tk.EXTENDED, height=7)
        yscroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.batch_file_list.yview)
        self.batch_file_list.configure(yscrollcommand=yscroll.set)
        self.batch_file_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        row = ttk.Frame(files_box); row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(row, text="Remove selected files", command=self.batch_remove_selected_files).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row, text="Clear file list", command=self.batch_clear_files).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        settings = ttk.LabelFrame(parent, text="Batch extraction", padding=5)
        settings.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(settings, text="Spatial region:").pack(anchor="w")
        self.batch_roi_combo = ttk.Combobox(settings, textvariable=self.batch_roi_var, state="readonly")
        self.batch_roi_combo.pack(fill=tk.X, pady=(2, 5))
        ttk.Checkbutton(settings, text="Extract selected peak areas from every layer", variable=self.batch_export_peak_areas_var).pack(anchor="w")
        ttk.Checkbutton(settings, text="Export total/TIC spectra from every layer", variable=self.batch_export_total_spectra_var).pack(anchor="w")
        ttk.Checkbutton(settings, text="Export selected ROI spectra from every layer", variable=self.batch_export_roi_spectra_var).pack(anchor="w")
        ttk.Checkbutton(settings, text="Export ion-image intensity matrices for selected peaks", variable=self.batch_export_ion_images_var).pack(anchor="w")
        ttk.Label(
            settings,
            text="The current normalization, peak integration window and ROI spectrum aggregation are used. Batch files are processed one at a time; centroided data is preferred when both representations are present.",
            wraplength=245,
        ).pack(fill=tk.X, pady=(5, 0))

        output = ttk.LabelFrame(parent, text="Output folder", padding=5)
        output.pack(fill=tk.X, pady=(6, 0))
        ttk.Entry(output, textvariable=self.batch_output_dir_var).pack(fill=tk.X)
        ttk.Button(output, text="Select output folder…", command=self.batch_select_output_folder).pack(fill=tk.X, pady=(4, 0))

        ttk.Button(parent, text="Run batch extraction", command=self.run_batch_extraction).pack(fill=tk.X, pady=(7, 0))
        ttk.Label(parent, textvariable=self.batch_status_var, wraplength=245).pack(fill=tk.X, pady=(5, 0))
        self._refresh_batch_roi_choices()

    def _refresh_batch_roi_choices(self):
        if not hasattr(self, "batch_roi_combo"):
            return
        old = self.batch_roi_var.get()
        values = ["Whole image"] + [f"ROI {i+1}: {roi.name}" for i, roi in enumerate(self.rois)]
        self.batch_roi_combo["values"] = values
        if old in values:
            self.batch_roi_var.set(old)
        elif 0 <= self.active_roi < len(self.rois):
            self.batch_roi_var.set(values[self.active_roi + 1])
        else:
            self.batch_roi_var.set("Whole image")

    def batch_select_files(self):
        paths = filedialog.askopenfilenames(
            parent=self,
            title="Select HDF5 experiments for batch processing",
            filetypes=[("HDF5 files", "*.h5 *.H5 *.hdf5 *.HDF5 *.hdf *.HDF"), ("All files", "*.*")],
        )
        if not paths:
            return
        seen = {os.path.normcase(os.path.abspath(p)) for p in self.batch_files}
        for path in paths:
            key = os.path.normcase(os.path.abspath(path))
            if key not in seen:
                self.batch_files.append(path); seen.add(key)
        if not self.batch_output_dir_var.get() and self.batch_files:
            self.batch_output_dir_var.set(os.path.join(os.path.dirname(self.batch_files[0]), "IMS_batch_exports"))
        self._refresh_batch_file_list()
        self.batch_status_var.set(f"{len(self.batch_files)} experiment(s) selected for batch processing.")

    def _refresh_batch_file_list(self):
        if not hasattr(self, "batch_file_list"):
            return
        self.batch_file_list.delete(0, tk.END)
        for path in self.batch_files:
            self.batch_file_list.insert(tk.END, path)

    def batch_remove_selected_files(self):
        if not hasattr(self, "batch_file_list"):
            return
        selected = set(self.batch_file_list.curselection())
        self.batch_files = [p for i, p in enumerate(self.batch_files) if i not in selected]
        self._refresh_batch_file_list()
        self.batch_status_var.set(f"{len(self.batch_files)} experiment(s) selected for batch processing.")

    def batch_clear_files(self):
        self.batch_files = []
        self._refresh_batch_file_list()
        self.batch_status_var.set("Select HDF5 files to process.")

    def batch_select_output_folder(self):
        folder = filedialog.askdirectory(parent=self, title="Select batch output folder")
        if folder:
            self.batch_output_dir_var.set(folder)

    def _batch_roi(self):
        value = self.batch_roi_var.get()
        if value == "Whole image":
            return None
        for i, roi in enumerate(self.rois):
            if value == f"ROI {i+1}: {roi.name}":
                return roi
        return None

    @staticmethod
    def _batch_representation(path: str) -> str:
        reps = CanonicalHDF5.detect_representations(path)
        if "centroid" in reps:
            return "centroid"
        if "continuous" in reps:
            return "continuous"
        raise ValueError("No supported centroided or continuous/profile representation was detected.")

    @staticmethod
    def _safe_stem(path: str) -> str:
        stem = os.path.splitext(os.path.basename(path))[0]
        return "".join(c if c.isalnum() or c in "-_." else "_" for c in stem) or "experiment"

    @staticmethod
    def _batch_write_layer_spectra_csv(path: str, data: CanonicalHDF5, spectra: List[np.ndarray]):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["mz"] + [f"layer_{data.layer_label(i)}_intensity" for i in range(len(data.layers))])
            for j, mz in enumerate(data.mz):
                w.writerow([f"{float(mz):.10g}"] + [f"{float(spec[j]):.10g}" for spec in spectra])

    @staticmethod
    def _target_peak_area(data: CanonicalHDF5, spectrum: np.ndarray, mz: float, width: float, unit: str) -> float:
        idx = data.mz_indices_for_window(float(mz), float(width), unit)
        if not idx.size:
            return float("nan")
        vals = np.asarray(spectrum, dtype=np.float64)[idx]
        if idx.size > 1 and data.representation != "centroid":
            return float(np.trapz(vals, data.mz[idx]))
        return float(np.nansum(vals))

    def _batch_selected_peak_mzs(self):
        out = []
        seen = set()
        for peak in self.selected_peaks:
            key = round(float(peak.mz), 8)
            if key not in seen:
                seen.add(key); out.append(float(peak.mz))
        return out

    def run_batch_extraction(self):
        if not self.batch_files:
            messagebox.showinfo(APP_TITLE, "Click 'Select files' and choose one or more HDF5 experiments first.", parent=self)
            return
        tasks = [
            self.batch_export_peak_areas_var.get(), self.batch_export_total_spectra_var.get(),
            self.batch_export_roi_spectra_var.get(), self.batch_export_ion_images_var.get(),
        ]
        if not any(tasks):
            messagebox.showinfo(APP_TITLE, "Select at least one batch extraction option.", parent=self)
            return
        output_dir = self.batch_output_dir_var.get().strip()
        if not output_dir:
            messagebox.showinfo(APP_TITLE, "Select an output folder for the batch results.", parent=self)
            return
        os.makedirs(output_dir, exist_ok=True)

        peak_mzs = self._batch_selected_peak_mzs()
        if (self.batch_export_peak_areas_var.get() or self.batch_export_ion_images_var.get()) and not peak_mzs:
            messagebox.showinfo(APP_TITLE, "Add peaks to the selected peak list before running peak-area or ion-image batch extraction.", parent=self)
            return
        try:
            _, width, unit = self._parse_ion()
            norm = self._normalization_args()
        except ValueError as exc:
            messagebox.showwarning(APP_TITLE, str(exc), parent=self); return

        source_roi = self._batch_roi()
        if self.batch_export_roi_spectra_var.get() and source_roi is None:
            messagebox.showinfo(APP_TITLE, "Choose an ROI in the Batch tab to export ROI spectra.", parent=self)
            return
        aggregation = self.aggregate_var.get()
        errors = []
        combined_path = os.path.join(output_dir, "batch_results.csv")
        combined_fh = open(combined_path, "w", newline="", encoding="utf-8")
        combined = csv.writer(combined_fh)
        combined.writerow(["result_type","experiment","layer","mz","annotation","region","aggregation","normalization","x_pixel","y_pixel","value"])
        self.set_busy(True, "Running batch extraction…")
        try:
            for file_no, path in enumerate(self.batch_files, start=1):
                self._check_cancelled()
                stem = self._safe_stem(path)
                self.batch_status_var.set(f"Processing {file_no}/{len(self.batch_files)}: {os.path.basename(path)}")
                self.status_var.set(self.batch_status_var.get())
                self.update_idletasks()
                target = None
                try:
                    rep = self._batch_representation(path)
                    target = CanonicalHDF5(path, representation=rep)
                    file_dir = os.path.join(output_dir, stem)
                    os.makedirs(file_dir, exist_ok=True)

                    target_roi_pixels: Optional[np.ndarray] = None
                    if source_roi is not None:
                        if source_roi.mask.shape != (target.ypixels, target.xpixels):
                            raise ValueError(
                                f"ROI '{source_roi.name}' has shape {source_roi.mask.shape[1]}x{source_roi.mask.shape[0]} pixels, "
                                f"but this experiment is {target.xpixels}x{target.ypixels} pixels."
                            )
                        target_roi_pixels = np.flatnonzero(source_roi.mask.ravel(order="C"))

                    total_spectra = None
                    if self.batch_export_total_spectra_var.get() or self.batch_export_peak_areas_var.get():
                        total_spectra = [target.normalized_total_spectrum(li, *norm) for li in range(len(target.layers))]

                    if self.batch_export_total_spectra_var.get():
                        for li, layer in enumerate(target.layers):
                            for j, mz0 in enumerate(target.mz):
                                combined.writerow(["total_spectrum", stem, layer, f"{float(mz0):.10g}", "", "Whole image", "Sum", norm[0], "", "", f"{float(total_spectra[li][j]):.10g}"])

                    roi_spectra = None
                    if self.batch_export_roi_spectra_var.get() or (self.batch_export_peak_areas_var.get() and target_roi_pixels is not None):
                        if target_roi_pixels is None or target_roi_pixels.size == 0:
                            raise ValueError("The selected ROI contains no pixels.")
                        roi_spectra = [target.spectrum_for_pixels(li, target_roi_pixels, *norm, aggregate=aggregation) for li in range(len(target.layers))]

                    if self.batch_export_roi_spectra_var.get():
                        for li, layer in enumerate(target.layers):
                            for j, mz0 in enumerate(target.mz):
                                combined.writerow(["roi_spectrum", stem, layer, f"{float(mz0):.10g}", "", source_roi.name, aggregation, norm[0], "", "", f"{float(roi_spectra[li][j]):.10g}"])

                    if self.batch_export_peak_areas_var.get():
                        spectra_for_area = roi_spectra if target_roi_pixels is not None else total_spectra
                        region_name = source_roi.name if source_roi is not None else "Whole image"
                        agg_name = aggregation if source_roi is not None else "Sum"
                        for mz in peak_mzs:
                            annotation = self.peak_annotations.get(self._peak_key(mz), "")
                            areas = [self._target_peak_area(target, spectrum, mz, width, unit) for spectrum in spectra_for_area]
                            for li, layer in enumerate(target.layers):
                                combined.writerow(["peak_area", stem, layer, f"{mz:.8f}", annotation, region_name, agg_name, norm[0], "", "", f"{areas[li]:.10g}"])

                    if self.batch_export_ion_images_var.get():
                        for mz in peak_mzs:
                            idx = target.mz_indices_for_window(mz, width, unit)
                            annotation = self.peak_annotations.get(self._peak_key(mz), "")
                            for li, layer in enumerate(target.layers):
                                self._check_cancelled()
                                image = target.ion_image(li, idx, *norm)
                                for yy in range(image.shape[0]):
                                    for xx in range(image.shape[1]):
                                        combined.writerow(["ion_image", stem, layer, f"{mz:.8f}", annotation, "Whole image", "", norm[0], xx, yy, f"{float(image[yy,xx]):.10g}"])
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors.append((path, str(exc)))
                finally:
                    target = None
                    gc.collect()
        except InterruptedError:
            self.batch_status_var.set("Batch processing stopped by user.")
        finally:
            combined_fh.close()
            self.set_busy(False)

        if getattr(self, "_cancel_requested", False):
            messagebox.showinfo(APP_TITLE, f"Batch processing stopped. Partial results are in:\n{combined_path}", parent=self)
            return
        if errors:
            detail = "\n".join(f"• {os.path.basename(path)}: {msg}" for path, msg in errors[:8])
            if len(errors) > 8:
                detail += f"\n• …and {len(errors)-8} more"
            self.batch_status_var.set(f"Batch finished with {len(errors)} error(s).")
            messagebox.showwarning(APP_TITLE, f"Batch processing completed, but {len(errors)} experiment(s) could not be fully processed:\n\n{detail}", parent=self)
        else:
            self.batch_status_var.set(f"Batch extraction complete for {len(self.batch_files)} experiment(s).")
            messagebox.showinfo(APP_TITLE, f"Batch extraction complete.\n\nResults were collected in:\n{combined_path}", parent=self)
