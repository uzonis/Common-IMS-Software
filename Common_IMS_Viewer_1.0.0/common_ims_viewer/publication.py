"""Publication-oriented figure export."""
from __future__ import annotations

import os
from tkinter import filedialog, messagebox

import numpy as np
from matplotlib.figure import Figure

from .constants import APP_TITLE, DEFAULT_VIEW_SETTINGS


class PublicationExportMixin:
    def _publication_settings(self):
        values = dict(DEFAULT_VIEW_SETTINGS)
        values.update(getattr(self, "_global_settings", {}) or {})
        return values

    def export_publication_ion_image(self):
        if self.last_ion_image is None and not getattr(self, "_overlay_active", False):
            messagebox.showinfo(APP_TITLE, "Display an ion image or overlay first.", parent=self); return
        path = filedialog.asksaveasfilename(parent=self, title="Export publication-quality ion image", defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif *.tiff"), ("SVG", "*.svg"), ("PDF", "*.pdf")])
        if not path: return
        settings = self._publication_settings(); dpi = int(settings.get("publication_dpi", 600))
        title_visible = self.ax_img.title.get_visible(); title_text = self.ax_img.get_title()
        xvis = self.ax_img.xaxis.get_visible(); yvis = self.ax_img.yaxis.get_visible()
        cbvis = self.colorbar.ax.get_visible(); sxvis = self.ax_img_um_x.get_visible(); syvis = self.ax_img_um_y.get_visible()
        scale_requested = bool(settings.get("publication_include_scale_bar", True))
        previous_scale = bool(self.show_scale_bar_var.get()) if hasattr(self, "show_scale_bar_var") else False
        try:
            self.ax_img.title.set_visible(bool(settings.get("publication_include_title", True)))
            axes = bool(settings.get("publication_include_axes", True))
            self.ax_img.xaxis.set_visible(axes); self.ax_img.yaxis.set_visible(axes)
            self.ax_img_um_x.set_visible(axes and sxvis); self.ax_img_um_y.set_visible(axes and syvis)
            self.colorbar.ax.set_visible(bool(settings.get("publication_include_colorbar", True)) and cbvis)
            if hasattr(self, "show_scale_bar_var"):
                self.show_scale_bar_var.set(scale_requested); self._update_scale_bar()
            self.img_fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
            self.status_var.set(f"Saved publication ion image ({dpi} dpi): {path}")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not export publication figure:\n\n{exc}", parent=self)
        finally:
            self.ax_img.title.set_visible(title_visible); self.ax_img.set_title(title_text)
            self.ax_img.xaxis.set_visible(xvis); self.ax_img.yaxis.set_visible(yvis)
            self.ax_img_um_x.set_visible(sxvis); self.ax_img_um_y.set_visible(syvis); self.colorbar.ax.set_visible(cbvis)
            if hasattr(self, "show_scale_bar_var"):
                self.show_scale_bar_var.set(previous_scale); self._update_scale_bar()
            self.img_canvas.draw_idle()

    def _save_spectrum_figure(self, roi=False):
        if not self.data: return
        title = "ROI spectra" if roi else "Total mass spectrum"
        path = filedialog.asksaveasfilename(parent=self, title=f"Export publication-quality {title.lower()}", defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif *.tiff"), ("SVG", "*.svg"), ("PDF", "*.pdf")])
        if not path: return
        settings = self._publication_settings(); dpi = int(settings.get("publication_dpi", 600)); fs = int(self.graph_font_size_var.get())
        fig = Figure(figsize=(7.2, 4.4), dpi=100); ax = fig.add_subplot(111)
        x0,x1 = self.ax_total.get_xlim(); lo,hi = sorted((x0,x1)); mask = (self.data.mz >= lo) & (self.data.mz <= hi)
        x = self.data.mz[mask]
        if roi:
            plotted = 0
            for r in self.rois:
                y = self._roi_spectra_by_name.get(r.name)
                if r.visible and y is not None:
                    if self.data.representation == "centroid": ax.vlines(x, 0, np.asarray(y)[mask], color=r.color, linewidth=self._centroid_line_width(), label=r.name)
                    else: ax.plot(x, np.asarray(y)[mask], color=r.color, linewidth=0.8, label=r.name)
                    plotted += 1
            if plotted: ax.legend(fontsize=max(6,fs-2), frameon=False)
        else:
            y = self._current_total_spectrum()[mask]
            if self.data.representation == "centroid": ax.vlines(x, 0, y, linewidth=self._centroid_line_width())
            else: ax.plot(x, y, linewidth=0.8)
        ax.set_xlabel("m/z", fontsize=fs); ax.set_ylabel(self.ax_total.get_ylabel(), fontsize=fs); ax.tick_params(labelsize=max(6,fs-1)); ax.grid(True, alpha=0.15)
        if settings.get("publication_include_annotations", True):
            y_source = self._current_total_spectrum() if not roi else None
            if y_source is not None:
                for idx in self.data.peak_indices(self.current_layer):
                    mz = float(self.data.mz[idx])
                    if lo <= mz <= hi:
                        ann = self.peak_annotations.get(self._peak_key(mz), "")
                        if ann:
                            ax.annotate(ann, (mz, float(y_source[idx])), xytext=(0, 4), textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize=max(6, fs-2))
        if settings.get("publication_include_title", True): ax.set_title(title, fontsize=fs+1)
        if self.log_var.get(): ax.set_yscale("log")
        fig.tight_layout(); fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        self.status_var.set(f"Saved publication spectrum ({dpi} dpi): {path}")

    def export_publication_total_spectrum(self):
        self._save_spectrum_figure(roi=False)

    def export_publication_roi_spectra(self):
        self._save_spectrum_figure(roi=True)
