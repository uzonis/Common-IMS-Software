"""Peak table, annotations, selected-peak export list, and peak-area export."""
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


class PeaksMixin:
    def _peak_list_spectrum(self):
        """Return the spectrum used for the Peaks-tab intensity column."""
        source = getattr(self, "peak_intensity_source_var", None)
        source = source.get() if source is not None else "TIC"
        if source == "ROI":
            roi = self._active_roi_obj() if hasattr(self, "_active_roi_obj") else None
            if roi is None:
                return None, "ROI"
            y = self._roi_spectra_by_name.get(roi.name)
            if y is None:
                try:
                    self._update_roi_spectra()
                except Exception:
                    pass
                y = self._roi_spectra_by_name.get(roi.name)
            return (np.asarray(y, dtype=float) if y is not None else None), f"ROI: {roi.name}"
        return np.asarray(self._current_total_spectrum(), dtype=float), "TIC"

    def _set_peak_intensity_source(self, source):
        source = "ROI" if str(source).upper() == "ROI" else "TIC"
        self.peak_intensity_source_var.set(source)
        self.refresh_peak_list()
        if source == "ROI" and self._active_roi_obj() is None:
            self.status_var.set("Peaks intensity source is ROI; select an ROI to display ROI peak intensities.")
        else:
            self.status_var.set(f"Peaks intensity source: {source}.")

    def refresh_peak_list(self):
        if not self.data:return
        for item in self.peak_tree.get_children():self.peak_tree.delete(item)
        peaks=self.data.peak_indices(self.current_layer); y, source_label=self._peak_list_spectrum(); filt=self.peak_filter_var.get().strip()
        try:
            self.peak_tree.heading("intensity", text=f"Intensity ({source_label})")
        except Exception:
            pass
        filter_integer = None
        if filt:
            try:
                filter_integer = int(float(filt))
            except ValueError:
                filter_integer = object()  # invalid text: show no peaks until corrected
        for idx in peaks:
            mz=float(self.data.mz[idx])
            if filt and (not isinstance(filter_integer, int) or int(mz) != filter_integer):
                continue
            key = self._peak_key(mz); meta = self.peak_metadata.get(key, {})
            ppm = meta.get("ppm_error", "")
            try: ppm = f"{float(ppm):+.2f}" if ppm != "" else ""
            except Exception: ppm = str(ppm)
            intensity_text = "" if y is None or int(idx) >= len(y) else f"{float(y[idx]):.6g}"
            self.peak_tree.insert("", "end", iid=str(int(idx)), values=(
                self._format_mz(mz), intensity_text, self.peak_annotations.get(key, ""),
                meta.get("formula", ""), meta.get("adduct", ""), meta.get("database", ""), ppm,
            ))

    def copy_selected_peaks_to_clipboard(self, _event=None):
        """Copy selected Peaks rows as tab-separated text, including headings."""
        if not hasattr(self, "peak_tree"):
            return "break"
        selected = list(self.peak_tree.selection())
        if not selected:
            return "break"
        columns = list(self.peak_tree["columns"])
        headings = [self.peak_tree.heading(c, "text") or c for c in columns]
        rows = ["\t".join(str(x) for x in headings)]
        for item in selected:
            vals = self.peak_tree.item(item, "values")
            rows.append("\t".join(str(v) for v in vals))
        text = "\n".join(rows)
        self.clipboard_clear(); self.clipboard_append(text)
        self.status_var.set(f"Copied {len(selected)} peak row(s) to the clipboard.")
        return "break"

    def _peak_tree_context_menu(self, event):
        item = self.peak_tree.identify_row(event.y)
        if item and item not in self.peak_tree.selection():
            self.peak_tree.selection_set(item); self.peak_tree.focus(item)
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="Copy", command=self.copy_selected_peaks_to_clipboard)
        menu.tk_popup(event.x_root, event.y_root)
        try:
            menu.grab_release()
        except tk.TclError:
            pass
        return "break"

    def _peak_tree_double_click(self, event=None):
        if event is not None and self.peak_tree.identify_column(event.x) == "#3":
            self.edit_selected_peak_annotation()
            return
        self._peak_tree_activate(event)

    def edit_selected_peak_annotation(self):
        sel=self.peak_tree.selection()
        if not sel:
            return
        vals=self.peak_tree.item(sel[0],"values")
        if not vals:
            return
        try:
            idx = int(sel[0])
            mz = float(self.data.mz[idx]) if self.data is not None else float(vals[0])
        except Exception:
            try: mz=float(vals[0])
            except Exception: return
        key=self._peak_key(mz); current=self.peak_annotations.get(key, "")
        text=simpledialog.askstring("Peak annotation", f"Annotation for m/z {self._format_mz(mz)}:", initialvalue=current, parent=self)
        if text is None:
            return
        text=text.strip()
        self.checkpoint("Edit peak annotation")
        if text:
            self.peak_annotations[key]=text
        else:
            self.peak_annotations.pop(key, None)
        self.refresh_peak_list(); self._refresh_selected_peak_tree(); self._select_peak_in_tree(mz); self._update_peak_labels(); self._update_roi_peak_labels(); self.spec_canvas.draw_idle()

    def _peak_tree_mouse_click(self, event):
        """Implement explicit peak-list mouse semantics for imaging/export."""
        row = self.peak_tree.identify_row(event.y)
        if not row:
            return
        state = int(getattr(event, "state", 0) or 0)
        ctrl = bool(state & 0x0004)
        shift = bool(state & 0x0001)
        if ctrl:
            try:
                mz = float(self.data.mz[int(row)])
                self._add_peak_to_export_list(mz, "Total spectrum", "")
                self.status_var.set(f"Added m/z {self._format_mz(mz)} to export list.")
            except Exception:
                pass
            return "break"
        if shift:
            current = list(self.peak_tree.selection())
            if row not in current:
                current.append(row)
            self.peak_tree.selection_set(current)
            self.after_idle(self._image_peak_list_selection)
            return "break"
        self.peak_tree.selection_set(row)
        self.after_idle(self._image_peak_list_selection)
        return "break"

    def _peak_tree_selected_mzs(self):
        out = []
        for item in self.peak_tree.selection():
            try:
                idx = int(item)
                if self.data is not None and 0 <= idx < self.data.mz.size:
                    out.append(float(self.data.mz[idx])); continue
            except Exception:
                pass
            vals = self.peak_tree.item(item, "values")
            if vals:
                try: out.append(float(vals[0]))
                except Exception: pass
        return out

    def _peak_tree_select(self, _event=None):
        mzs = self._peak_tree_selected_mzs()
        if not mzs:
            return
        self.mz_var.set(self._format_mz(mzs[-1])); self._update_mz_marker()
        if len(mzs) == 1:
            mz = mzs[0]
            try: span = max(_safe_float(self.jump_span_var.get(), "view width"), 1e-12)
            except Exception: span = 1.0
            x0, x1 = self.ax_total.get_xlim()
            if mz < min(x0,x1) or mz > max(x0,x1): self.ax_total.set_xlim(mz-span/2, mz+span/2); self._navigation_changed()
        self._image_peak_list_selection()

    def _peak_tree_activate(self, _event=None):
        self._image_peak_list_selection()

    def _image_peak_list_selection(self):
        if not self.data: return
        mzs = self._peak_tree_selected_mzs()
        if not mzs: return
        try:
            _, width, unit = self._parse_ion(); norm = self._normalization_args()
            parts = [self.data.mz_indices_for_window(m, width, unit) for m in mzs]
            indices = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
            image = self.data.ion_image(self.current_layer, indices, *norm)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not create selected-peak image:\n\n{exc}"); return
        if len(mzs) == 1:
            self.current_ion = IonEntry(mzs[0], width, unit); desc = f"Peak m/z {self._format_mz(mzs[0])} — {indices.size} m/z point(s)"
        else:
            self.current_ion = None; desc = f"Summed ion image of {len(mzs)} selected peaks — {indices.size} unique m/z point(s)"
        if norm[0] != "Raw": desc += f" | {norm[0]} normalized"
        context = {"type": "Summed peak image" if len(mzs) > 1 else "Ion image", "ions": mzs if len(mzs) > 1 else None, "mz": mzs[0] if len(mzs) == 1 else None, "window": width, "unit": unit}
        self._set_image(image, self._image_title_from_context(context), context=context); self.status_var.set(desc); self.img_canvas.draw_idle()

    def _add_peak_to_export_list(self, mz, source="Total spectrum", roi_name=""):
        key = (self._peak_key(mz), source, roi_name)
        if not any((self._peak_key(p.mz), p.source, p.roi_name) == key for p in self.selected_peaks):
            self.checkpoint("Add selected peak")
            self.selected_peaks.append(SelectedPeak(float(mz), source, roi_name))
        self._refresh_selected_peak_tree(); self._clear_layer_analysis_results(); self.status_var.set(f"Added m/z {self._format_mz(mz)} from {roi_name or source} to the peak export / cross-layer analysis list.")

    def _spectrum_for_selected_peak_source(self, peak):
        if peak.source == "ROI spectrum" and peak.roi_name:
            y = self._roi_spectra_by_name.get(peak.roi_name)
            if y is not None: return np.asarray(y, dtype=float)
        return np.asarray(self._current_total_spectrum(), dtype=float)

    def _selected_peak_area(self, peak):
        if not self.data: return float("nan")
        try:
            _, width, unit = self._parse_ion(); idx = self.data.mz_indices_for_window(float(peak.mz), width, unit)
        except Exception:
            i = self._nearest_peak_index(float(peak.mz)); idx = np.asarray([i], dtype=np.int64) if i >= 0 else np.zeros(0, dtype=np.int64)
        if not idx.size: return float("nan")
        y = self._spectrum_for_selected_peak_source(peak); vals = np.asarray(y[idx], dtype=float)
        if idx.size > 1 and self.data.representation != "centroid":
            return float(np.trapz(vals, self.data.mz[idx]))
        return float(np.nansum(vals))

    def _refresh_selected_peak_tree(self):
        if hasattr(self, "selected_peak_tree"):
            for item in self.selected_peak_tree.get_children(): self.selected_peak_tree.delete(item)
            for i, peak in enumerate(self.selected_peaks):
                area = self._selected_peak_area(peak) if self.data else float("nan")
                source = peak.roi_name if peak.source == "ROI spectrum" and peak.roi_name else peak.source
                self.selected_peak_tree.insert("", "end", iid=str(i), values=(self._format_mz(peak.mz), source, f"{area:.8g}"))
        self._refresh_layer_selected_peak_list()

    def _refresh_layer_selected_peak_list(self):
        """Mirror selected analysis peaks in the Layers tab immediately."""
        if not hasattr(self, "layer_selected_peak_tree"):
            return
        for item in self.layer_selected_peak_tree.get_children():
            self.layer_selected_peak_tree.delete(item)
        seen = set()
        for peak in self.selected_peaks:
            key = self._peak_key(peak.mz)
            if key in seen:
                continue
            seen.add(key)
            source = peak.roi_name if peak.source == "ROI spectrum" and peak.roi_name else peak.source
            annotation = self.peak_annotations.get(key, "")
            self.layer_selected_peak_tree.insert("", "end", values=(self._format_mz(peak.mz), annotation, source))

    def add_peak_tree_selection_to_export_list(self):
        mzs = self._peak_tree_selected_mzs()
        if not mzs:
            messagebox.showinfo(APP_TITLE, "Select one or more rows in the Peaks tab first."); return
        added = 0
        self.checkpoint("Add selected peaks")
        for mz in mzs:
            key = (self._peak_key(mz), "Peaks tab", "")
            if not any((self._peak_key(p.mz), p.source, p.roi_name) == key for p in self.selected_peaks):
                self.selected_peaks.append(SelectedPeak(float(mz), "Peaks tab", "")); added += 1
        self._refresh_selected_peak_tree(); self._clear_layer_analysis_results()
        self.status_var.set(f"Added {added} peak(s) from the Peaks tab to the export / cross-layer analysis list.")

    def remove_selected_export_peaks(self):
        if self.selected_peak_tree.selection(): self.checkpoint("Remove selected peaks")
        for i in sorted((int(x) for x in self.selected_peak_tree.selection()), reverse=True):
            if 0 <= i < len(self.selected_peaks): self.selected_peaks.pop(i)
        self._refresh_selected_peak_tree(); self._clear_layer_analysis_results()

    def clear_selected_export_peaks(self):
        if self.selected_peaks: self.checkpoint("Clear selected peaks")
        self.selected_peaks = []; self._refresh_selected_peak_tree(); self._clear_layer_analysis_results()

    def export_selected_peaks_csv(self):
        if not self.data or not self.selected_peaks:
            messagebox.showinfo(APP_TITLE, "Shift-click one or more peaks in the total or ROI spectrum first."); return
        path = filedialog.asksaveasfilename(parent=self, title="Export selected peaks", defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not path: return
        try:
            _, width, unit = self._parse_ion()
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh); writer.writerow(["m/z", "peak_area", "annotation", "formula", "adduct", "database", "database_id", "ppm_error", "spectrum_source", "roi", "normalization", "integration_half_width", "integration_unit"])
                for peak in self.selected_peaks:
                    key = self._peak_key(peak.mz); meta = self.peak_metadata.get(key, {})
                    writer.writerow([f"{peak.mz:.9f}", f"{self._selected_peak_area(peak):.12g}", self.peak_annotations.get(key, ""), meta.get("formula",""), meta.get("adduct",""), meta.get("database",""), meta.get("database_id",""), meta.get("ppm_error",""), peak.source, peak.roi_name, self.normalization_var.get(), f"{width:.9g}", unit])
            self.status_var.set(f"Exported {len(self.selected_peaks)} selected peaks to {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not export selected peaks:\n\n{exc}")
