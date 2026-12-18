"""Multi-ion color overlay tools."""
import tkinter as tk
from tkinter import colorchooser, messagebox

import numpy as np
from matplotlib.colors import to_rgb

from .constants import APP_TITLE, OVERLAY_COLORS
from .models import IonEntry


class OverlayMixin:
    def add_current_ion(self, update_first=False):
        """Add the current m/z window to the overlay list."""
        if not self.data:
            return
        try:
            center, width, unit = self._parse_ion()
        except ValueError:
            return
        if update_first:
            center = self._nearest_peak_mz(center)
            self.mz_var.set(self._format_mz(center))
        for i, existing in enumerate(self.ion_history):
            if abs(existing.mz-center) < 1e-12 and existing.width == width and existing.unit == unit:
                self._refresh_ion_list(select_indices=[i])
                return
        color = OVERLAY_COLORS[len(self.ion_history) % len(OVERLAY_COLORS)]
        self.checkpoint("Add overlay ion")
        self.ion_history.append(IonEntry(center, width, unit, color=color, displayed=True))
        self._refresh_ion_list(select_indices=[len(self.ion_history)-1])
        self.status_var.set(f"Added m/z {self._format_mz(center)} to Overlay.")

    def _overlay_selected_indices(self):
        if not hasattr(self, "overlay_tree"):
            return []
        out = []
        for iid in self.overlay_tree.selection():
            try:
                i = int(iid)
            except Exception:
                continue
            if 0 <= i < len(self.ion_history):
                out.append(i)
        return out

    def _refresh_ion_list(self, select_indices=None):
        if not hasattr(self, "overlay_tree"):
            return
        if select_indices is None:
            select_indices = self._overlay_selected_indices()
        for item in self.overlay_tree.get_children():
            self.overlay_tree.delete(item)
        for i, entry in enumerate(self.ion_history):
            tag = f"overlay_{i}"
            self.overlay_tree.insert(
                "", "end", iid=str(i),
                values=("☑" if bool(entry.displayed) else "☐", entry.display(self._mz_decimals()), entry.color),
                tags=(tag,),
            )
            try:
                self.overlay_tree.tag_configure(tag, foreground=entry.color)
            except tk.TclError:
                pass
        valid = [str(i) for i in select_indices if 0 <= i < len(self.ion_history)]
        if valid:
            self.overlay_tree.selection_set(valid)
            self.overlay_tree.focus(valid[0])
        self._overlay_selection_changed()

    def _overlay_tree_click(self, event):
        """Toggle an ion's Display state by clicking its first column."""
        if not hasattr(self, "overlay_tree"):
            return
        row = self.overlay_tree.identify_row(event.y)
        col = self.overlay_tree.identify_column(event.x)
        if not row or col != "#1":
            return
        try:
            idx = int(row)
        except Exception:
            return
        if not (0 <= idx < len(self.ion_history)):
            return
        self.checkpoint("Toggle overlay ion")
        self.ion_history[idx].displayed = not bool(self.ion_history[idx].displayed)
        self._refresh_ion_list(select_indices=[idx])
        # Display state is live: toggling any ion immediately updates the overlay.
        if any(bool(e.displayed) for e in self.ion_history):
            self.display_overlay(silent=True)
        else:
            self._overlay_active = False
            if self.current_ion is not None:
                self.update_ion_image()
        return "break"

    def _overlay_selection_changed(self, _event=None):
        if getattr(self, "_updating_overlay_controls", False):
            return
        sel = self._overlay_selected_indices()
        if not sel:
            return
        entry = self.ion_history[sel[0]]
        self._updating_overlay_controls = True
        try:
            self.overlay_intensity_var.set(float(entry.intensity))
            self.overlay_low_var.set(float(entry.low_cutoff))
            self.overlay_high_var.set(float(entry.high_cutoff))
            if hasattr(self, "overlay_color_label"):
                self.overlay_color_label.configure(text=entry.color)
        finally:
            self._updating_overlay_controls = False

    def _overlay_control_changed(self, _value=None):
        if getattr(self, "_updating_overlay_controls", False):
            return
        sel = self._overlay_selected_indices()
        if not sel:
            return
        try:
            intensity = max(0.0, float(self.overlay_intensity_var.get()))
            low = max(0.0, min(100.0, float(self.overlay_low_var.get())))
            high = max(0.0, min(100.0, float(self.overlay_high_var.get())))
        except Exception:
            return
        if high <= low:
            high = min(100.0, low + 0.1)
        self.checkpoint("Adjust overlay ion")
        for i in sel:
            e = self.ion_history[i]
            e.intensity = intensity
            e.low_cutoff = low
            e.high_cutoff = high
        # Rebuild from every ion whose Display toggle is on, not from the selected
        # editor row(s). This prevents adjusting one ion from hiding the others.
        if getattr(self, "_overlay_active", False) or any(e.displayed for e in self.ion_history):
            self._schedule_overlay_refresh()

    def _schedule_overlay_refresh(self):
        token = getattr(self, "_overlay_refresh_after", None)
        if token is not None:
            try:
                self.after_cancel(token)
            except Exception:
                pass
        self._overlay_refresh_after = self.after(80, lambda: self.display_overlay(silent=True))

    def choose_overlay_ion_color(self):
        sel = self._overlay_selected_indices()
        if not sel:
            messagebox.showinfo(APP_TITLE, "Select one or more overlay ions first.")
            return
        initial = self.ion_history[sel[0]].color
        chosen = colorchooser.askcolor(color=initial, title="Choose overlay ion colour", parent=self)[1]
        if not chosen:
            return
        self.checkpoint("Change overlay colour")
        for i in sel:
            self.ion_history[i].color = chosen
        self._refresh_ion_list(select_indices=sel)
        if getattr(self, "_overlay_active", False):
            self.display_overlay(silent=True)

    def show_selected_history_ion(self):
        sel = self._overlay_selected_indices()
        if not sel:
            return
        e = self.ion_history[sel[0]]
        self.mz_var.set(self._format_mz(e.mz))
        self.window_var.set(str(e.width))
        self.unit_var.set(e.unit)
        self.update_ion_image()

    def remove_history_ion(self):
        sel = self._overlay_selected_indices()
        if sel: self.checkpoint("Remove overlay ion")
        for i in sorted(sel, reverse=True):
            self.ion_history.pop(i)
        self._refresh_ion_list()
        if not self.ion_history or not any(e.displayed for e in self.ion_history):
            self._overlay_active = False
        elif self._overlay_active:
            self.display_overlay(silent=True)

    def display_overlay(self, silent=False):
        """Display all ions whose per-ion Display toggle is enabled."""
        self._overlay_refresh_after = None
        if not self.data:
            return
        selected_entries = [e for e in self.ion_history if bool(getattr(e, "displayed", True))]
        if not selected_entries:
            if not silent:
                messagebox.showinfo(APP_TITLE, "Toggle Display on for at least one ion in the Overlay tab.")
            return
        try:
            norm = self._normalization_args()
        except ValueError as exc:
            if not silent:
                messagebox.showwarning(APP_TITLE, str(exc))
            return

        self.set_busy(True, "Building ion overlay…")
        try:
            rgb = np.zeros((self.data.ypixels, self.data.xpixels, 3), dtype=np.float64)
            for entry in selected_entries:
                idx = self.data.mz_indices_for_window(entry.mz, entry.width, entry.unit)
                arr = np.asarray(self.data.ion_image(self.current_layer, idx, *norm), dtype=np.float64)
                finite = arr[np.isfinite(arr)]
                maxv = float(np.nanmax(finite)) if finite.size else 0.0
                if maxv <= 0:
                    continue
                lo = maxv * (float(entry.low_cutoff) / 100.0)
                hi = maxv * (float(entry.high_cutoff) / 100.0)
                if hi <= lo:
                    hi = lo + max(maxv * 1e-9, 1e-30)
                scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
                scaled[~np.isfinite(scaled)] = 0.0
                scaled *= max(0.0, float(entry.intensity))
                rgb += scaled[..., None] * np.asarray(to_rgb(entry.color), dtype=float)[None, None, :]
            rgb = np.clip(rgb, 0.0, 1.0)
            self._overlay_active = True
            self._last_overlay_indices = [i for i, e in enumerate(self.ion_history) if e.displayed]
            self.last_ion_image = rgb
            self.last_image_context = {"type": "Overlay", "ions": [e.mz for e in selected_entries]}
            self.last_image_title = self._image_title_from_context(self.last_image_context)
            self.ion_artist.set_data(rgb)
            self.ion_artist.set_extent((-0.5, rgb.shape[1]-0.5, rgb.shape[0]-0.5, -0.5))
            self.colorbar.ax.set_visible(False)
            self.ax_img.set_title(self.last_image_title)
            self._fit_image_title()
            self._update_roi_overlays()
            self.update_optical_overlay()
            if hasattr(self, "_update_scale_bar"): self._update_scale_bar()
            self.img_canvas.draw_idle()
            self.status_var.set(f"Displayed overlay from {len(selected_entries)} ion(s).")
        finally:
            self.set_busy(False)

    # Backward-compatible method name used by old sessions/tests.
    def show_rgb_composite(self):
        self.display_overlay()
