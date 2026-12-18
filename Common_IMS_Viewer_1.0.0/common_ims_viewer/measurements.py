"""Ion-image scale bar and spatial measurement tools."""
from __future__ import annotations

import csv
import math
import os
from tkinter import filedialog, messagebox

import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from matplotlib.font_manager import FontProperties

from .constants import APP_TITLE


class MeasurementMixin:
    def _init_measurements(self):
        self.measurements = []
        self._measurement_pending = []
        self._measurement_artists = []
        self._scale_bar_artist = None

    def start_distance_measurement(self):
        if not self.data:
            return
        self.measurement_mode_var.set("Distance")
        self._measurement_pending = []
        self.status_var.set("Distance measurement: click two points in the ion image. Esc cancels.")

    def _measurement_click(self, x, y):
        if self.measurement_mode_var.get() != "Distance":
            return False
        self._measurement_pending.append((float(x), float(y)))
        if len(self._measurement_pending) < 2:
            self.status_var.set("Distance measurement: click the second point.")
            return True
        self.checkpoint("Add distance measurement")
        (x0,y0),(x1,y1) = self._measurement_pending[:2]
        sx = float(getattr(self.data, "pixel_size_x_um", 0) or 0)
        sy = float(getattr(self.data, "pixel_size_y_um", 0) or 0)
        if sx > 0 and sy > 0:
            value = math.hypot((x1-x0)*sx, (y1-y0)*sy); unit = "µm"
        else:
            value = math.hypot(x1-x0, y1-y0); unit = "pixels"
        self.measurements.append({"type":"distance", "x0":x0,"y0":y0,"x1":x1,"y1":y1,"value":value,"unit":unit})
        self._measurement_pending = []; self.measurement_mode_var.set("None")
        self._refresh_measurements(); self.status_var.set(f"Measured distance: {value:.3g} {unit}")
        return True

    def measure_active_roi_area(self):
        roi = self._active_roi_obj()
        if roi is None or not self.data:
            return
        self.checkpoint("Measure ROI area")
        n = int(np.count_nonzero(roi.mask))
        sx = float(getattr(self.data, "pixel_size_x_um", 0) or 0); sy = float(getattr(self.data, "pixel_size_y_um", 0) or 0)
        if sx > 0 and sy > 0:
            value = n * sx * sy; unit = "µm²"
        else:
            value = float(n); unit = "pixels²"
        self.measurements.append({"type":"area", "roi":roi.name, "pixels":n, "value":value, "unit":unit})
        self._refresh_measurements(); self.status_var.set(f"{roi.name} area: {value:.4g} {unit}")

    def clear_measurements(self):
        if not self.measurements:
            return
        self.checkpoint("Clear measurements"); self.measurements = []; self._refresh_measurements()

    def delete_selected_measurement(self):
        if not hasattr(self, "measurement_tree"):
            return
        sel = [int(x) for x in self.measurement_tree.selection()]
        if not sel: return
        self.checkpoint("Delete measurement")
        for i in sorted(sel, reverse=True):
            if 0 <= i < len(self.measurements): self.measurements.pop(i)
        self._refresh_measurements()

    def _refresh_measurements(self):
        if hasattr(self, "measurement_tree"):
            for item in self.measurement_tree.get_children(): self.measurement_tree.delete(item)
            for i, m in enumerate(self.measurements):
                if m.get("type") == "distance": label = "Distance"
                else: label = "ROI area" + (f" ({m.get('roi')})" if m.get("roi") else "")
                self.measurement_tree.insert("", "end", iid=str(i), values=(label, f"{float(m.get('value',0)):.6g}", m.get("unit","")))
        for art in getattr(self, "_measurement_artists", []):
            try: art.remove()
            except Exception: pass
        self._measurement_artists = []
        for m in self.measurements:
            if m.get("type") != "distance": continue
            x0,y0,x1,y1 = (float(m[k]) for k in ("x0","y0","x1","y1"))
            line, = self.ax_img.plot([x0,x1],[y0,y1], color="white", linewidth=1.5, marker="o", markersize=3, zorder=20)
            text = self.ax_img.text((x0+x1)/2, (y0+y1)/2, f"{float(m['value']):.3g} {m['unit']}", color="white", fontsize=8,
                                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2), ha="center", va="bottom", zorder=21)
            self._measurement_artists.extend([line,text])
        self._update_scale_bar()
        if hasattr(self, "img_canvas"): self.img_canvas.draw_idle()

    def _nice_scale_length(self):
        if not self.data: return None
        sx = float(getattr(self.data, "pixel_size_x_um", 0) or 0)
        if sx <= 0: return None
        total = sx * self.data.xpixels
        target = total * 0.20
        if target <= 0: return None
        power = 10 ** math.floor(math.log10(target))
        candidates = [1,2,5,10]
        return min((c*power for c in candidates), key=lambda v: abs(v-target))

    def _scale_bar_value_changed(self, _event=None):
        """Validate scale-bar length and refresh the displayed ion image."""
        text = str(self.scale_bar_um_var.get()).strip()
        try:
            value = float(text)
        except Exception:
            value = -1.0
        if value <= 0:
            auto = self._nice_scale_length()
            if auto is None or auto <= 0:
                auto = 1.0
            self.scale_bar_um_var.set(f"{auto:g}")
        self._update_scale_bar()
        if getattr(self, "last_ion_image", None) is not None or getattr(self, "_overlay_active", False):
            self.refresh_image_display()

    def _redraw_scale_bar(self):
        self._update_scale_bar()
        self.img_canvas.draw_idle()

    def _update_scale_bar(self):
        if getattr(self, "_scale_bar_artist", None) is not None:
            try: self._scale_bar_artist.remove()
            except Exception: pass
            self._scale_bar_artist = None
        if not hasattr(self, "show_scale_bar_var") or not self.show_scale_bar_var.get() or not self.data:
            return
        sx = float(getattr(self.data, "pixel_size_x_um", 0) or 0)
        if sx <= 0:
            return
        try: length_um = float(self.scale_bar_um_var.get())
        except Exception: length_um = -1.0
        if length_um <= 0:
            length_um = self._nice_scale_length() or 1.0
            self.scale_bar_um_var.set(f"{length_um:g}")
        if length_um <= 0: return
        length_px = length_um / sx
        self._scale_bar_artist = AnchoredSizeBar(
            self.ax_img.transData, length_px, f"{length_um:g} µm", "lower left",
            pad=0.4, color="white", frameon=True, size_vertical=max(0.6, self.data.ypixels*0.006),
            fontproperties=FontProperties(size=max(7, int(self.graph_font_size_var.get())-1)),
            borderpad=0.5,
        )
        try: self._scale_bar_artist.patch.set_facecolor("black"); self._scale_bar_artist.patch.set_alpha(0.5); self._scale_bar_artist.patch.set_edgecolor("none")
        except Exception: pass
        self._scale_bar_artist.set_zorder(30); self.ax_img.add_artist(self._scale_bar_artist)

    def export_measurements_csv(self):
        if not self.measurements:
            messagebox.showinfo(APP_TITLE, "There are no measurements to export.", parent=self); return
        path = filedialog.asksaveasfilename(parent=self, title="Export measurements", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path: return
        keys = sorted({k for m in self.measurements for k in m.keys()})
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(self.measurements)
        self.status_var.set(f"Exported measurements: {path}")
