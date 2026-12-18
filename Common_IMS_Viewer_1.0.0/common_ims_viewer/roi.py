"""ROI creation, painting state, overlays, spectra, and statistics."""
import base64
import csv
import json
import math
import os
import tkinter as tk
from dataclasses import asdict
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from .responsive import OutlineTreeview
from .spectrum_limits import set_y_limits
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib import colormaps
from matplotlib.transforms import Affine2D
from PIL import Image, ImageOps

from .constants import APP_TITLE, SESSION_VERSION, ROI_FILE_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .utils import _decode, _jsonable, _safe_float, _stick_segments
from .toolbar import ImageNavigationToolbar


class ROIMixin:
    def _clear_roi_spectrum_display(self):
        """Clear every persistent ROI-spectrum artist when an experiment changes."""
        self._roi_spectra_by_name = {}
        self._roi_difference_spectrum = None
        for line in getattr(self, "roi_lines", []):
            line.set_data([], []); line.set_visible(False); line.set_label("_nolegend_")
        for sticks in getattr(self, "roi_stick_collections", []):
            sticks.set_segments([]); sticks.set_visible(False); sticks.set_label("_nolegend_")
        if hasattr(self, "difference_line"):
            self.difference_line.set_data([], []); self.difference_line.set_visible(False); self.difference_line.set_label("_nolegend_")
        if hasattr(self, "difference_sticks"):
            self.difference_sticks.set_segments([]); self.difference_sticks.set_visible(False); self.difference_sticks.set_label("_nolegend_")
        if hasattr(self, "empty_roi_text"):
            self.empty_roi_text.set_visible(True)
        try:
            legend = self.ax_roi.get_legend()
            if legend is not None:
                legend.remove()
            set_y_limits(self.ax_roi,0.0,1.0)
        except Exception:
            pass
        for art in getattr(self, "_roi_peak_label_artists", []):
            art.set_visible(False)
        if hasattr(self, "_dp_update_roi_empty_text"):
            self._dp_update_roi_empty_text()
        if hasattr(self, "spec_canvas"):
            self.spec_canvas.draw_idle()

    def export_roi_definitions(self):
        """Export ROI masks and display properties to a portable JSON file."""
        if not self.data or not self.rois:
            messagebox.showinfo(APP_TITLE, "There are no ROIs to export.")
            return
        initial = (os.path.splitext(os.path.basename(self.current_file))[0] if self.current_file else "experiment") + "_ROIs.imsrois.json"
        path = filedialog.asksaveasfilename(
            parent=self, title="Export ROI definitions", defaultextension=".imsrois.json",
            initialfile=initial, filetypes=[("IMS ROI definitions", "*.imsrois.json"), ("JSON files", "*.json")],
        )
        if not path:
            return
        payload = {
            "roi_file_version": ROI_FILE_VERSION,
            "xpixels": int(self.data.xpixels), "ypixels": int(self.data.ypixels),
            "source_hdf5": self.current_file,
            "rois": [],
        }
        for roi in self.rois:
            packed = np.packbits(roi.mask.ravel(order="C")).tobytes()
            payload["rois"].append({
                "name": roi.name, "color": roi.color, "visible": bool(roi.visible),
                "opacity": float(roi.opacity), "shape": list(roi.mask.shape),
                "mask_b64": base64.b64encode(packed).decode("ascii"),
            })
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            self.status_var.set(f"Exported {len(self.rois)} ROI definition(s): {path}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not export ROIs:\n\n{exc}")

    def import_roi_definitions(self):
        """Import ROI masks, preserving names, colors, visibility and opacity."""
        if not self.data:
            return
        path = filedialog.askopenfilename(
            parent=self, title="Import ROI definitions",
            filetypes=[("IMS ROI definitions", "*.imsrois.json *.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            xp, yp = int(payload.get("xpixels", 0)), int(payload.get("ypixels", 0))
            if (xp, yp) != (self.data.xpixels, self.data.ypixels):
                raise ValueError(
                    f"ROI image size is {xp}×{yp} pixels, but this experiment is "
                    f"{self.data.xpixels}×{self.data.ypixels} pixels."
                )
            imported = []
            for i, item in enumerate(payload.get("rois", [])):
                shape = tuple(item.get("shape", (yp, xp)))
                if shape != (yp, xp):
                    raise ValueError(f"ROI {i+1} has incompatible mask shape {shape}.")
                raw = base64.b64decode(item["mask_b64"])
                bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:xp*yp]
                mask = bits.reshape((yp, xp)).astype(bool)
                imported.append(ROI(
                    str(item.get("name") or f"ROI {i+1}"),
                    str(item.get("color") or ROI_COLORS[i % len(ROI_COLORS)]),
                    mask, bool(item.get("visible", True)), float(item.get("opacity", 0.42)),
                ))
            if not imported:
                raise ValueError("The ROI file contains no ROI definitions.")
            replace = messagebox.askyesnocancel(
                APP_TITLE,
                f"Import {len(imported)} ROI(s)?\n\nYes: replace current ROIs\nNo: append to current ROIs\nCancel: do nothing",
                parent=self,
            )
            if replace is None:
                return
            self.checkpoint("Import ROIs")
            if replace:
                self.rois = imported
            else:
                self.rois.extend(imported)
            self.active_roi = 0 if replace else max(0, len(self.rois) - len(imported))
            self.roi_opacity_var.set(float(self.rois[self.active_roi].opacity))
            self._roi_changed()
            self.status_var.set(f"Imported {len(imported)} ROI definition(s) from {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not import ROIs:\n\n{exc}")

    def new_roi(self, name: Optional[str]=None, redraw=True):
        if not self.data: return
        if redraw: self.checkpoint("Create ROI")
        if name is None: name = simpledialog.askstring("New ROI", "ROI name:", initialvalue=f"ROI {len(self.rois)+1}", parent=self)
        if not name: return
        color = ROI_COLORS[len(self.rois)%len(ROI_COLORS)]; self.rois.append(ROI(name,color,np.zeros((self.data.ypixels,self.data.xpixels),dtype=bool),True,float(self.roi_opacity_var.get()))); self.active_roi=len(self.rois)-1
        if redraw: self._roi_changed()

    def rename_roi(self):
        roi=self._active_roi_obj();
        if roi is None:return
        name=simpledialog.askstring("Rename ROI","ROI name:",initialvalue=roi.name,parent=self)
        if name: self.checkpoint("Rename ROI"); roi.name=name; self._refresh_roi_tree(); self._refresh_layer_analysis_roi_choices(); self._update_roi_spectra(); self._clear_layer_analysis_results()

    def _roi_opacity_changed(self, _value=None):
        roi = self._active_roi_obj()
        if roi is None:
            return
        try:
            self.checkpoint("Change ROI opacity")
            roi.opacity = max(0.0, min(1.0, float(self.roi_opacity_var.get())))
        except Exception:
            return
        self._update_roi_overlays(); self.img_canvas.draw_idle()

    def change_roi_color(self):
        roi = self._active_roi_obj()
        if roi is None:
            return
        _rgb, color = colorchooser.askcolor(color=roi.color, title=f"Choose color for {roi.name}", parent=self)
        if not color:
            return
        self.checkpoint("Change ROI color")
        roi.color = color
        self._refresh_roi_tree(); self._update_roi_overlays(); self._update_roi_spectra(); self.img_canvas.draw_idle()

    def clear_active_roi(self):
        roi=self._active_roi_obj();
        if roi is None:return
        self.checkpoint("Clear ROI"); roi.mask[:]=False; self._roi_changed()

    def delete_roi(self):
        if not (0<=self.active_roi<len(self.rois)):return
        self.checkpoint("Delete ROI")
        self.rois.pop(self.active_roi); self.active_roi=min(self.active_roi,len(self.rois)-1)
        if not self.rois and self.data:self.new_roi(name="ROI 1",redraw=False)
        self._roi_changed()

    def _roi_changed(self,spectrum=True):
        self._refresh_roi_tree(); self._refresh_layer_analysis_roi_choices(); self._update_roi_overlays(); self.img_canvas.draw_idle()
        if spectrum:self._update_roi_spectra()
        self._clear_layer_analysis_results()
        roi=self._active_roi_obj(); self.status_var.set(f"{roi.name}: {np.count_nonzero(roi.mask):,} pixel(s)" if roi else "No ROI")

    def _refresh_roi_tree(self):
        self._updating_roi_list=True
        for item in self.roi_tree.get_children():self.roi_tree.delete(item)
        for i,roi in enumerate(self.rois):
            self.roi_tree.insert("", "end", iid=str(i), text=roi.name, values=(int(np.count_nonzero(roi.mask)), "yes" if roi.visible else "no"), tags=(f"roi{i}",))
            self.roi_tree.tag_configure(f"roi{i}", foreground=roi.color)
        if 0<=self.active_roi<len(self.rois): self.roi_tree.selection_set(str(self.active_roi)); self.roi_tree.focus(str(self.active_roi))
        self._updating_roi_list=False

    def _roi_selected(self,_event=None):
        if self._updating_roi_list:return
        sel=self.roi_tree.selection()
        if sel:
            self.active_roi=int(sel[0]); self.roi_opacity_var.set(float(self.rois[self.active_roi].opacity)); self.status_var.set(f"Active ROI: {self.rois[self.active_roi].name}")
            if getattr(self, "peak_intensity_source_var", None) is not None and self.peak_intensity_source_var.get() == "ROI":
                self.refresh_peak_list()

    def _toggle_roi_visibility(self,_event=None):
        sel=self.roi_tree.selection()
        if not sel:return
        i=int(sel[0]); self.checkpoint("Toggle ROI visibility"); self.rois[i].visible=not self.rois[i].visible; self._roi_changed()

    def _update_roi_overlays(self):
        # Reuse overlay image artists; one RGBA image per ROI.
        while len(self.roi_overlay_artists)<len(self.rois):
            art=self.ax_img.imshow(np.zeros((2,2,4)),origin="upper",interpolation="nearest",aspect="equal",zorder=4); self.roi_overlay_artists.append(art)
        for i,art in enumerate(self.roi_overlay_artists):
            if i>=len(self.rois): art.set_visible(False); continue
            roi=self.rois[i]
            if not roi.visible or not np.any(roi.mask): art.set_visible(False); continue
            rgba=np.zeros((roi.mask.shape[0],roi.mask.shape[1],4),dtype=float)
            rgb=np.array(to_rgba(roi.color)[:3], dtype=float); rgba[roi.mask,:3]=rgb; rgba[roi.mask,3]=max(0.0,min(1.0,float(roi.opacity)))
            art.set_data(rgba); art.set_extent((-0.5,roi.mask.shape[1]-0.5,roi.mask.shape[0]-0.5,-0.5)); art.set_visible(True)

    def _update_roi_spectra(self):
        if not self.data:
            return
        visible = [r for r in self.rois if r.visible and np.any(r.mask)]
        while len(self.roi_lines) < len(visible):
            line, = self.ax_roi.plot([], [], linewidth=0.9); self.roi_lines.append(line)
            sticks = LineCollection([], linewidths=self._centroid_line_width(), zorder=2); self.ax_roi.add_collection(sticks); self.roi_stick_collections.append(sticks)
        for line in self.roi_lines:
            line.set_visible(False); line.set_label("_nolegend_")
        for sticks in self.roi_stick_collections:
            sticks.set_visible(False); sticks.set_label("_nolegend_")
        self.difference_line.set_visible(False); self.difference_sticks.set_visible(False); self._roi_difference_spectrum = None
        self._roi_spectra_by_name = {}
        self.empty_roi_text.set_visible(not bool(visible))
        if not visible:
            legend = self.ax_roi.get_legend()
            if legend is not None:
                legend.remove()
            if self.roi_auto_y_var.get():
                set_y_limits(self.ax_roi,0.0,1.0)
            self._update_roi_peak_labels(); self._dp_update_roi_empty_text(); self.spec_canvas.draw_idle(); return
        try: norm = self._normalization_args()
        except ValueError: return
        centroid = self.data.representation == "centroid"
        self.set_busy(True, "Reading ROI spectra…")
        try:
            for i, roi in enumerate(visible):
                pixels = np.flatnonzero(roi.mask.ravel(order="C"))
                y = self.data.spectrum_for_pixels(self.current_layer, pixels, *norm, aggregate=self.aggregate_var.get())
                self._roi_spectra_by_name[roi.name] = np.asarray(y, dtype=float)
                label = f"{roi.name} (n={pixels.size})"
                line = self.roi_lines[i]; sticks = self.roi_stick_collections[i]
                line.set_data(self.data.mz, y); line.set_color(roi.color)
                sticks.set_segments(_stick_segments(self.data.mz, y)); sticks.set_color([roi.color])
                if centroid:
                    line.set_visible(False); line.set_label("_nolegend_"); sticks.set_visible(True); sticks.set_label(label)
                else:
                    sticks.set_visible(False); sticks.set_label("_nolegend_"); line.set_visible(True); line.set_label(label)
            self.ax_roi.relim()
            if self.roi_auto_y_var.get(): self._autoscale_roi_y()
            self.ax_roi.legend(loc="best", fontsize=8)
            self.refresh_spectrum_style(draw=False); self._update_roi_peak_labels(); self._refresh_selected_peak_tree(); self._dp_update_roi_empty_text(); self.spec_canvas.draw_idle()
        finally: self.set_busy(False)
        if getattr(self, "peak_intensity_source_var", None) is not None and self.peak_intensity_source_var.get() == "ROI":
            self.refresh_peak_list()

    def show_roi_statistics(self):
        if not self.data or not self.current_ion:
            return
        try:
            center, width, unit = self._parse_ion(); norm = self._normalization_args()
            idx = self.data.mz_indices_for_window(center, width, unit)
            image = self.data.ion_image(self.current_layer, idx, *norm).astype(float)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not calculate ROI statistics:\n\n{exc}")
            return
        win = tk.Toplevel(self); win.title(f"ROI statistics — m/z {center:.6f}"); win.geometry("850x420")
        cols=("pixels","mean","median","sd","cv","min","max")
        tree=OutlineTreeview(win, columns=cols, show="tree headings")
        tree.heading("#0",text="ROI")
        for c in cols: tree.heading(c,text=c.upper() if c=="cv" else c.title()); tree.column(c,width=95,anchor="e")
        tree.pack(fill=tk.BOTH,expand=True,padx=8,pady=8)
        for roi in self.rois:
            vals=image[roi.mask]; vals=vals[np.isfinite(vals)]
            if vals.size:
                mean=float(np.mean(vals)); sd=float(np.std(vals,ddof=1)) if vals.size>1 else 0.0; cv=sd/mean if mean!=0 else float("nan")
                row=(vals.size, f"{mean:.6g}", f"{np.median(vals):.6g}", f"{sd:.6g}", f"{cv:.4g}", f"{np.min(vals):.6g}", f"{np.max(vals):.6g}")
            else: row=(0,"","","","","","")
            tree.insert("","end",text=roi.name,values=row)

    def subtract_selected_rois(self):
        if not self.data: return
        sel=list(self.roi_tree.selection())
        if len(sel)!=2:
            messagebox.showinfo(APP_TITLE,"Select exactly two ROIs. The lower selected ROI will be subtracted from the upper selected ROI."); return
        ordered = sorted((int(sel[0]), int(sel[1])))
        a,b=(self.rois[ordered[0]], self.rois[ordered[1]])
        pa=np.flatnonzero(a.mask.ravel(order="C")); pb=np.flatnonzero(b.mask.ravel(order="C"))
        if not pa.size or not pb.size:
            messagebox.showinfo(APP_TITLE,"Both ROIs must contain pixels."); return
        try: norm=self._normalization_args()
        except ValueError as exc: messagebox.showwarning(APP_TITLE,str(exc)); return
        self.set_busy(True,"Calculating ROI difference…")
        try:
            sa=self.data.spectrum_for_pixels(self.current_layer,pa,*norm,aggregate="Average")
            sb=self.data.spectrum_for_pixels(self.current_layer,pb,*norm,aggregate="Average")
            diff = np.asarray(sa-sb, dtype=float); self._roi_difference_spectrum = diff
            label = f"{a.name} − {b.name}"
            self.difference_line.set_data(self.data.mz,diff)
            self.difference_sticks.set_segments(_stick_segments(self.data.mz,diff))
            if self.data.representation == "centroid":
                self.difference_line.set_visible(False); self.difference_line.set_label("_nolegend_"); self.difference_sticks.set_visible(True); self.difference_sticks.set_label(label)
            else:
                self.difference_sticks.set_visible(False); self.difference_sticks.set_label("_nolegend_"); self.difference_line.set_visible(True); self.difference_line.set_label(label)
            self.ax_roi.relim();
            if self.roi_auto_y_var.get(): self._autoscale_roi_y()
            self.ax_roi.legend(loc="best",fontsize=8); self._update_roi_peak_labels(); self._dp_update_roi_empty_text(); self.spec_canvas.draw_idle()
        finally: self.set_busy(False)

