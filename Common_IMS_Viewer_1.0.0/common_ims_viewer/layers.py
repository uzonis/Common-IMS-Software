"""Layer switching, cross-layer peak analysis, and layer-spectrum extraction."""
import csv
import json
import math
import os
import tkinter as tk
from dataclasses import asdict
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib import colormaps
from matplotlib.transforms import Affine2D
from PIL import Image, ImageOps

from .constants import APP_TITLE, SESSION_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .utils import _decode, _jsonable, _safe_float, _stick_segments
from .toolbar import ImageNavigationToolbar


class LayersMixin:
    def _layer_changed(self, _event=None):
        if not self.data or self._busy: return
        try: new_layer = self.data.layers.index(self.layer_var.get())
        except ValueError: return
        self.current_layer = new_layer
        self._restore_main_history()
        self._refresh_layer_tree()
        # Preserve the current m/z X view while comparing layers.  Only the data
        # and Y scaling change; this makes layer-to-layer spectral comparison direct.
        self._update_total_spectrum(reset_limits=False)
        self.refresh_peak_list()
        self.update_ion_image()
        self._update_roi_spectra()
        self._refresh_selected_peak_tree()
        self._navigation_changed(record=False)
        self._dp_update_current_experiment_label()
        self.status_var.set(f"Viewing layer {self.data.layer_label(self.current_layer)} of {len(self.data.layers)}. ROI masks are shared across layers.")

    def _step_layer(self, delta: int):
        if not self.data or not self.data.layers:
            return
        target = max(0, min(len(self.data.layers)-1, self.current_layer + int(delta)))
        if target == self.current_layer:
            return
        self.layer_var.set(self.data.layers[target]); self._layer_changed()

    def _refresh_layer_tree(self):
        if not hasattr(self, "layer_tree"):
            return
        self._updating_layer_list = True
        try:
            for item in self.layer_tree.get_children(): self.layer_tree.delete(item)
            if self.data:
                for i, label in enumerate(self.data.layers):
                    self.layer_tree.insert("", "end", iid=str(i), values=(label, "Yes" if i == self.current_layer else ""))
                if 0 <= self.current_layer < len(self.data.layers):
                    self.layer_tree.selection_set(str(self.current_layer)); self.layer_tree.focus(str(self.current_layer)); self.layer_tree.see(str(self.current_layer))
        finally:
            self._updating_layer_list = False

    def _layer_tree_selected(self, _event=None):
        if self._updating_layer_list or not self.data or self._busy:
            return
        sel = self.layer_tree.selection()
        if not sel:
            return
        try: idx = int(sel[0])
        except Exception: return
        if 0 <= idx < len(self.data.layers) and idx != self.current_layer:
            self.layer_var.set(self.data.layers[idx]); self._layer_changed()

    def _tab_changed(self, _event=None):
        if self.notebook.index(self.notebook.select()) == 1 and self.data:
            self._update_metadata()

    def _refresh_layer_analysis_roi_choices(self):
        if not hasattr(self, "layer_analysis_roi_combo"):
            return
        old = self.layer_analysis_roi_var.get()
        values = ["Whole image"]
        self._layer_analysis_roi_map = {}
        for i, roi in enumerate(self.rois):
            label = f"ROI {i+1}: {roi.name}"
            values.append(label); self._layer_analysis_roi_map[label] = i
        self.layer_analysis_roi_combo["values"] = values
        if old in values:
            self.layer_analysis_roi_var.set(old)
        elif 0 <= self.active_roi < len(self.rois):
            self.layer_analysis_roi_var.set(values[self.active_roi + 1])
        else:
            self.layer_analysis_roi_var.set("Whole image")
        if hasattr(self, "_refresh_batch_roi_choices"):
            self._refresh_batch_roi_choices()

    def _clear_layer_analysis_results(self):
        self._layer_analysis_results = []
        if hasattr(self, "layer_analysis_tree"):
            for item in self.layer_analysis_tree.get_children(): self.layer_analysis_tree.delete(item)
            self.layer_analysis_tree["columns"] = ("mz", "annotation")
            self.layer_analysis_tree.heading("mz", text="m/z"); self.layer_analysis_tree.heading("annotation", text="Annotation")
            self.layer_analysis_tree.column("mz", width=90, anchor="e"); self.layer_analysis_tree.column("annotation", width=120)
        if hasattr(self, "layer_analysis_summary_var"):
            self.layer_analysis_summary_var.set("Selected peaks are listed above. Choose a spatial region, then click Extract selected peaks.")

    def _analysis_peak_mzs(self):
        out = []
        seen = set()
        for peak in self.selected_peaks:
            key = self._peak_key(peak.mz)
            if key not in seen:
                seen.add(key); out.append(float(peak.mz))
        return out

    def _peak_area_from_spectrum(self, spectrum, mz, width, unit):
        idx = self.data.mz_indices_for_window(float(mz), float(width), unit)
        if not idx.size:
            return float("nan")
        vals = np.asarray(spectrum, dtype=float)[idx]
        if idx.size > 1 and self.data.representation != "centroid":
            return float(np.trapz(vals, self.data.mz[idx]))
        return float(np.nansum(vals))

    def extract_layer_peak_areas(self):
        if not self.data:
            return
        mzs = self._analysis_peak_mzs()
        if not mzs:
            messagebox.showinfo(APP_TITLE, "Add peaks to the selected peak list first. Use Shift+click in a spectrum, or select rows in the Peaks tab and click 'Add selected Peaks-tab rows to this list'.")
            return
        try:
            _, width, unit = self._parse_ion(); norm = self._normalization_args()
        except ValueError as exc:
            messagebox.showwarning(APP_TITLE, str(exc)); return
        roi_label = self.layer_analysis_roi_var.get()
        roi = None; pixels = None
        if roi_label != "Whole image":
            ri = self._layer_analysis_roi_map.get(roi_label)
            if ri is None or not (0 <= ri < len(self.rois)):
                messagebox.showwarning(APP_TITLE, "Choose a valid ROI for cross-layer analysis."); return
            roi = self.rois[ri]; pixels = np.flatnonzero(roi.mask.ravel(order="C"))
            if not pixels.size:
                messagebox.showinfo(APP_TITLE, f"{roi.name} does not contain any pixels."); return
        aggregation = self.aggregate_var.get() if roi is not None else "Sum"
        results = [{"mz": mz, "annotation": self.peak_annotations.get(self._peak_key(mz), ""), "areas": {}} for mz in mzs]
        self.set_busy(True, "Extracting selected peak areas across layers…")
        try:
            for li, layer in enumerate(self.data.layers):
                self.status_var.set(f"Cross-layer analysis: layer {li+1}/{len(self.data.layers)} ({layer})…")
                self.update_idletasks()
                if roi is None:
                    spectrum = self.data.normalized_total_spectrum(li, *norm)
                else:
                    spectrum = self.data.spectrum_for_pixels(li, pixels, *norm, aggregate=aggregation)
                for row in results:
                    row["areas"][layer] = self._peak_area_from_spectrum(spectrum, row["mz"], width, unit)
            self._layer_analysis_results = results
            columns = ["mz", "annotation"] + [f"layer_{i}" for i in range(len(self.data.layers))]
            self.layer_analysis_tree["columns"] = tuple(columns)
            self.layer_analysis_tree.heading("mz", text="m/z"); self.layer_analysis_tree.column("mz", width=90, anchor="e", stretch=False)
            self.layer_analysis_tree.heading("annotation", text="Annotation"); self.layer_analysis_tree.column("annotation", width=120, stretch=False)
            for i, layer in enumerate(self.data.layers):
                c = f"layer_{i}"; self.layer_analysis_tree.heading(c, text=f"Layer {layer} peak area"); self.layer_analysis_tree.column(c, width=115, anchor="e", stretch=False)
            for item in self.layer_analysis_tree.get_children(): self.layer_analysis_tree.delete(item)
            for row in results:
                vals = [self._format_mz(row["mz"]), row["annotation"]] + [f"{row['areas'][layer]:.8g}" for layer in self.data.layers]
                self.layer_analysis_tree.insert("", "end", values=vals)
            region = "whole image" if roi is None else f"{roi.name} ({pixels.size:,} pixels)"
            self.layer_analysis_summary_var.set(f"{len(mzs)} peak(s) × {len(self.data.layers)} layer(s) | {region} | {aggregation} | {norm[0]} normalization")
            self.status_var.set(f"Extracted {len(mzs)} selected peak area(s) from {len(self.data.layers)} layer(s) using {region}.")
        except Exception as exc:
            self._layer_analysis_results = []
            messagebox.showerror(APP_TITLE, f"Could not extract peak areas across layers:\n\n{exc}")
        finally:
            self.set_busy(False)

    def export_layer_peak_areas_csv(self):
        if not self.data or not self._layer_analysis_results:
            messagebox.showinfo(APP_TITLE, "Click 'Extract selected peaks' first."); return
        path = filedialog.asksaveasfilename(parent=self, title="Export cross-layer peak areas", defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            _, width, unit = self._parse_ion()
            roi_label = self.layer_analysis_roi_var.get()
            aggregation = self.aggregate_var.get() if roi_label != "Whole image" else "Sum"
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["m/z", "annotation", "spatial_region", "normalization", "spectrum_aggregation", "integration_half_width", "integration_unit"] + [f"layer_{x}_peak_area" for x in self.data.layers])
                for row in self._layer_analysis_results:
                    writer.writerow([f"{row['mz']:.9f}", row["annotation"], roi_label, self.normalization_var.get(), aggregation, f"{width:.9g}", unit] + [f"{row['areas'][x]:.12g}" for x in self.data.layers])
            self.status_var.set(f"Exported cross-layer peak-area table to {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not export cross-layer peak areas:\n\n{exc}")

    def _all_layer_spectra(self, roi=None):
        """Return one displayed/normalized spectrum per layer for whole image or ROI."""
        if not self.data:
            return []
        norm = self._normalization_args()
        pixels = None
        aggregation = "Sum"
        if roi is not None:
            pixels = np.flatnonzero(roi.mask.ravel(order="C"))
            if not pixels.size:
                raise ValueError(f"{roi.name} does not contain any pixels.")
            aggregation = self.aggregate_var.get()
        spectra = []
        for li, layer in enumerate(self.data.layers):
            self.status_var.set(f"Extracting spectrum from layer {li+1}/{len(self.data.layers)} ({layer})…")
            self.update_idletasks()
            if roi is None:
                spec = self.data.normalized_total_spectrum(li, *norm)
            else:
                spec = self.data.spectrum_for_pixels(li, pixels, *norm, aggregate=aggregation)
            spectra.append(np.asarray(spec, dtype=np.float64))
        return spectra

    def _write_layer_spectra_csv(self, path, spectra, spatial_region, aggregation):
        annotations = [self.peak_annotations.get(self._peak_key(mz), "") for mz in self.data.mz]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["m/z", "annotation", "spatial_region", "normalization", "spectrum_aggregation"] + [f"layer_{x}_intensity" for x in self.data.layers])
            for i, mz in enumerate(self.data.mz):
                writer.writerow([f"{float(mz):.9f}", annotations[i], spatial_region, self.normalization_var.get(), aggregation] + [f"{float(spec[i]):.12g}" for spec in spectra])

    def export_all_layer_total_spectra_csv(self):
        if not self.data:
            return
        path = filedialog.asksaveasfilename(parent=self, title="Export total/TIC spectra from all layers", defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        self.set_busy(True, "Extracting total/TIC spectra from all layers…")
        try:
            spectra = self._all_layer_spectra(roi=None)
            self._write_layer_spectra_csv(path, spectra, "Whole image", "Sum")
            self.status_var.set(f"Exported total/TIC spectra from {len(spectra)} layers to {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not export total/TIC spectra from all layers:\n\n{exc}")
        finally:
            self.set_busy(False)

    def export_all_layer_roi_spectra_csv(self):
        if not self.data:
            return
        label = self.layer_analysis_roi_var.get()
        ri = self._layer_analysis_roi_map.get(label)
        if ri is None or not (0 <= ri < len(self.rois)):
            messagebox.showinfo(APP_TITLE, "Choose a specific ROI in 'Spatial region used for every layer' before exporting ROI spectra.")
            return
        roi = self.rois[ri]
        path = filedialog.asksaveasfilename(parent=self, title=f"Export {roi.name} spectra from all layers", defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        self.set_busy(True, f"Extracting {roi.name} spectra from all layers…")
        try:
            spectra = self._all_layer_spectra(roi=roi)
            self._write_layer_spectra_csv(path, spectra, roi.name, self.aggregate_var.get())
            self.status_var.set(f"Exported {roi.name} spectra from {len(spectra)} layers to {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not export ROI spectra from all layers:\n\n{exc}")
        finally:
            self.set_busy(False)

