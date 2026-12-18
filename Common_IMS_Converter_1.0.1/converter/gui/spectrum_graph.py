from __future__ import annotations
"""Mass-spectrum graph widgets ported from the Imaging-MS viewer (v4.7.1).

This module carries the viewer's TIC mass-spectrum graph code — the total
spectrum panel with an overview minimap, centroid stick/line rendering,
hover readout, visible-range Y autoscaling, wheel zoom, Shift-pan,
Ctrl+wheel Y zoom, horizontal drag-pan, overview viewport dragging,
keyboard navigation and view history — into the converter GUI so every
spectrum plot in the application shares one navigation behaviour.

Ported from:
    imaging_ms_viewer/utils.py       (_stick_segments)
    imaging_ms_viewer/toolbar.py     (CallbackHomeToolbar / SpectrumNavigationToolbar)
    imaging_ms_viewer/ui.py          (_build_viewer_tab spectrum figure, _init_artists)
    imaging_ms_viewer/navigation.py  (NavigationMixin spectrum navigation)
"""
import math

import numpy as np
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


# ---------------------------------------------------------------------------
# Helpers ported verbatim (renamed public) from the viewer.
# ---------------------------------------------------------------------------

def stick_segments(x, y):
    """Return vertical baseline-to-intensity segments for centroid stick spectra."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n == 0:
        return np.empty((0, 2, 2), dtype=float)
    x = x[:n]; y = y[:n]
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]; y = y[keep]
    seg = np.empty((x.size, 2, 2), dtype=float)
    seg[:, 0, 0] = x; seg[:, 0, 1] = 0.0
    seg[:, 1, 0] = x; seg[:, 1, 1] = y
    return seg


class CallbackHomeToolbar(NavigationToolbar2Tk):
    """Toolbar whose Home button delegates to an application reset callback."""

    def __init__(self, canvas, window, home_callback, **kwargs):
        self._home_callback = home_callback
        super().__init__(canvas, window, **kwargs)

    def home(self, *args):
        if self._home_callback is not None:
            self._home_callback()
        else:
            super().home(*args)


class SpectrumNavigationToolbar(CallbackHomeToolbar):
    """Home restores the full mass-spectrum view."""


def _event_key(event) -> str:
    return str(getattr(event, "key", "") or "").lower()


# ---------------------------------------------------------------------------
# Navigation engine (ported from the viewer's NavigationMixin).
# ---------------------------------------------------------------------------

class SpectrumNavigationHelper:
    """Wheel zoom / drag pan / keyboard history for one spectrum axes.

    Mirrors the viewer's spectrum navigation:
      * wheel                    — zoom the m/z axis around the cursor
      * Ctrl+wheel               — zoom Y around the cursor (disables auto-Y)
      * Shift+wheel              — pan horizontally
      * right-button drag        — pan horizontally only (Y is never dragged)
      * double-click / Home key  — reset through ``reset_callback``
      * Backspace / Alt+Left     — previous view;  Alt+Right — next view
      * +/-                      — keyboard zoom around the current centre
    """

    def __init__(self, canvas, ax, *, reset_callback=None, on_navigation=None,
                 auto_y_check=None, auto_y_disable=None, autoscale_callback=None):
        self.canvas = canvas
        self.ax = ax
        self.reset_callback = reset_callback
        self.on_navigation = on_navigation
        self.auto_y_check = auto_y_check          # callable -> bool
        self.auto_y_disable = auto_y_disable      # callable()
        self.autoscale_callback = autoscale_callback  # callable() -> bool handled
        self.pan_state = None
        self.view_history = []
        self.view_history_index = -1
        self._record_view(force=True)

    # -- view history -------------------------------------------------------

    def _view_state(self):
        return (tuple(map(float, self.ax.get_xlim())), tuple(map(float, self.ax.get_ylim())))

    def _record_view(self, force=False):
        state = self._view_state()
        if not force and self.view_history and all(
            abs(a - b) < 1e-12
            for p, q in zip(state, self.view_history[self.view_history_index])
            for a, b in zip(p, q)
        ):
            return
        if self.view_history_index < len(self.view_history) - 1:
            self.view_history = self.view_history[: self.view_history_index + 1]
        self.view_history.append(state)
        self.view_history = self.view_history[-100:]
        self.view_history_index = len(self.view_history) - 1

    def restore_history(self, step):
        if not self.view_history:
            return
        ni = max(0, min(len(self.view_history) - 1, self.view_history_index + step))
        if ni == self.view_history_index:
            return
        self.view_history_index = ni
        xlim, ylim = self.view_history[ni]
        self.ax.set_xlim(*xlim)
        auto_on = bool(self.auto_y_check()) if self.auto_y_check else False
        if not auto_on:
            self.ax.set_ylim(*ylim)
        self.navigation_changed(record=False)

    # -- shared navigation pass ----------------------------------------------

    def navigation_changed(self, record=True):
        # Y autoscaling after navigation must honour the Auto-scale Y toggle:
        # zooming or panning while it is OFF has to leave the manual Y window
        # alone (0.6.0 fix — this used to snap Y back to the data every time).
        if self.autoscale_callback is not None and (
            self.auto_y_check is None or self.auto_y_check()
        ):
            self.autoscale_callback()
        if record:
            self._record_view()
        if self.on_navigation is not None:
            self.on_navigation()
        self.canvas.draw_idle()

    def reset(self):
        if self.reset_callback is not None:
            self.reset_callback()
        self._record_view(force=True)

    # -- event handlers (connect these on the canvas) -------------------------

    def zoom(self, event):
        if event.inaxes is not self.ax:
            return
        key = _event_key(event)
        factor = 0.80 if event.button == "up" else 1.25
        if "shift" in key:
            x0, x1 = self.ax.get_xlim()
            shift = (x1 - x0) * 0.12 * (-1 if event.button == "up" else 1)
            self.ax.set_xlim(x0 + shift, x1 + shift)
            self.navigation_changed()
            return
        if "control" in key or "ctrl" in key:
            if event.ydata is None:
                return
            if self.auto_y_check is not None and self.auto_y_check() and self.auto_y_disable is not None:
                self.auto_y_disable()
            y0, y1 = self.ax.get_ylim()
            cy = float(event.ydata)
            self.ax.set_ylim(cy - (cy - y0) * factor, cy + (y1 - cy) * factor)
            self.navigation_changed()
            return
        if event.xdata is None:
            return
        x0, x1 = self.ax.get_xlim()
        cx = float(event.xdata)
        self.ax.set_xlim(cx - (cx - x0) * factor, cx + (x1 - cx) * factor)
        self.navigation_changed()

    def press(self, event):
        if event.inaxes is not self.ax:
            return
        if event.dblclick and event.button == 1:
            self.reset()
            return True
        if event.button in (2, 3):
            self.pan_state = (float(event.x), float(event.y), tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim()))
            return True
        return False

    def motion(self, event):
        if self.pan_state is None or event.inaxes is not self.ax or event.x is None:
            return False
        # Spectrum drag-panning is intentionally horizontal-only (viewer rule):
        # dragging Y could move the whole spectrum, including the zero baseline,
        # outside the visible axes.
        xpix, ypix, xlim, ylim = self.pan_state
        inv = self.ax.transData.inverted()
        start = inv.transform((xpix, ypix))
        now = inv.transform((float(event.x), float(event.y)))
        dx = now[0] - start[0]
        self.ax.set_xlim(xlim[0] - dx, xlim[1] - dx)
        self.ax.set_ylim(*ylim)
        self.navigation_changed(record=False)
        return True

    def release(self, event):
        if self.pan_state is not None:
            self.pan_state = None
            self.navigation_changed()
            return True
        return False

    def key_press(self, event):
        key = _event_key(event)
        if key == "home":
            self.reset()
        elif key in ("backspace", "alt+left"):
            self.restore_history(-1)
        elif key == "alt+right":
            self.restore_history(1)
        elif key in ("+", "="):
            self.keyboard_zoom(0.8)
        elif key == "-":
            self.keyboard_zoom(1.25)
        else:
            return False
        return True

    def keyboard_zoom(self, factor):
        x0, x1 = self.ax.get_xlim()
        center = sum(self.ax.get_xlim()) / 2.0
        self.ax.set_xlim(center - (center - x0) * factor, center + (x1 - center) * factor)
        self.navigation_changed()


# ---------------------------------------------------------------------------
# Full TIC spectrum panel (main spectrum + overview minimap).
# ---------------------------------------------------------------------------

class SpectrumGraphPanel:
    """The viewer's total-ion-current spectrum graph as a reusable Tk frame.

    Layout, artists and interaction follow the viewer's viewer tab:
    a main spectrum axes with a compact overview axes below it (fixed
    gridspec so panels never reflow during manual Y zoom), a persistent
    line + centroid stick collection, an overview viewport rectangle that
    can be dragged to move/resize the visible m/z window, hover readout,
    visible-range Y autoscaling with label headroom, log-scale support and
    a navigation toolbar whose Home button restores the full view.
    """

    def __init__(self, master, *, figsize=(8.0, 6.0), dpi=100, title="",
                 xlabel="m/z", ylabel="Intensity", overview=True,
                 auto_y=True, log_scale=False, centroid=False,
                 centroid_line_width=1.1, show_controls=True,
                 status_var=None, on_click=None, on_hover=None,
                 pack=True, grid=None):
        self.frame = ttk.Frame(master)
        self.status_var = status_var
        self.on_click = on_click
        self.on_hover = on_hover
        self._centroid_line_width_value = float(centroid_line_width)
        self._auto_y = bool(auto_y)
        self._log = bool(log_scale)
        self._centroid = bool(centroid)
        self._title_text = str(title or "")
        self._spectrum = (np.zeros(0), np.zeros(0))
        self._overview_enabled = bool(overview)
        self._overview_drag = False
        self._overview_drag_mode = None
        self._label_headroom = 0.10
        self._view_initialized = False
        # Full-length intensity arrays (same x grid) that participate in Y
        # autoscaling alongside the main trace — e.g. a smoothed overlay.
        self.extra_autoscale_arrays = []

        # Fixed subplot geometry avoids constrained-layout reflow when labels are
        # clipped by manual Y zoom. This keeps all spectrum panels stationary.
        self.figure = Figure(figsize=figsize, dpi=dpi, constrained_layout=False)
        if self._overview_enabled:
            self.figure.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.075, hspace=0.16)
            gs = self.figure.add_gridspec(2, 1, height_ratios=(4.0, 1.0))
            self.ax = self.figure.add_subplot(gs[0, 0])
            self.ax_overview = self.figure.add_subplot(gs[1, 0], sharex=None)
        else:
            self.figure.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.085)
            self.ax = self.figure.add_subplot(111)
            self.ax_overview = None
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        if pack:
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        if grid is not None:
            self.canvas.get_tk_widget().grid(**grid)

        self.toolbar = SpectrumNavigationToolbar(self.canvas, self.frame, self.reset_view, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT, fill=tk.X)
        if show_controls:
            self.auto_y_var = tk.BooleanVar(value=self._auto_y)
            ttk.Checkbutton(self.frame, text="Auto-scale Y axis", variable=self.auto_y_var,
                            command=self._auto_y_toggled).pack(side=tk.LEFT, padx=(10, 0))
            self.log_var = tk.BooleanVar(value=self._log)
            ttk.Checkbutton(self.frame, text="Logarithmic Y-axis", variable=self.log_var,
                            command=self._log_toggled).pack(side=tk.LEFT, padx=(8, 0))
        else:
            self.auto_y_var = tk.BooleanVar(value=self._auto_y)
            self.log_var = tk.BooleanVar(value=self._log)

        self._init_artists()
        self.navigation = SpectrumNavigationHelper(
            self.canvas, self.ax,
            reset_callback=self.reset_view,
            on_navigation=self._navigation_updated,
            auto_y_check=lambda: bool(self.auto_y_var.get()),
            auto_y_disable=self.auto_y_var.set and (lambda: self.auto_y_var.set(False)),
            autoscale_callback=self.autoscale_y,
        )
        self.canvas.mpl_connect("scroll_event", self.navigation.zoom)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("key_press_event", self.navigation.key_press)
        if self._overview_enabled:
            self.canvas.mpl_connect("draw_event", self._on_first_draw)

    # -- artists --------------------------------------------------------------

    def _init_artists(self):
        # Create persistent artists once. Normal refreshes only update data/properties.
        self._ensure_main_artists()
        if self._overview_enabled:
            self.overview_line, = self.ax_overview.plot([], [], linewidth=0.6)
            self.overview_sticks = LineCollection([], linewidths=self._centroid_line_width(),
                                                  colors=[self.overview_line.get_color()], zorder=2)
            self.ax_overview.add_collection(self.overview_sticks); self.overview_sticks.set_visible(False)
            self.ax_overview.set_ylabel("Overview", fontsize=8)
            self.ax_overview.tick_params(axis="y", labelleft=False)
            self.ax_overview.grid(True, alpha=0.12)
            self.overview_viewport = Rectangle((0, 0), 0, 1, transform=self.ax_overview.get_xaxis_transform(),
                                               fill=True, alpha=0.15, linewidth=1.0, zorder=5)
            self.ax_overview.add_patch(self.overview_viewport)
        self.ax.set_title(self._title_text)
        self.canvas.draw()

    def set_title(self, text):
        self._title_text = str(text or "")
        self.ax.set_title(self._title_text)

    def _ensure_main_artists(self):
        """(Re)create the main trace artists; survives an external ax.clear().

        Colours are pinned so a recreate (or an ax.clear() resetting the
        property cycle) cannot make the mass spectrum or centroid markers
        change colour on refresh — the 0.6.0 colour-cycle flicker bug.
        """
        self.spectrum_line, = self.ax.plot([], [], linewidth=0.8, color="tab:blue")
        self.spectrum_sticks = LineCollection([], linewidths=self._centroid_line_width(),
                                              colors=["tab:blue"], zorder=2)
        self.ax.add_collection(self.spectrum_sticks); self.spectrum_sticks.set_visible(False)
        self.hover_peak_marker, = self.ax.plot([], [], marker="o", linestyle="None", markersize=5,
                                               visible=False, zorder=8, color="tab:red")
        self.hover_annotation = self.ax.annotate("", xy=(0, 0), xytext=(8, 8), textcoords="offset points",
                                                 fontsize=8, bbox=dict(boxstyle="round,pad=0.2", alpha=0.75),
                                                 visible=False, annotation_clip=True)
        self.hover_annotation.set_clip_path(self.ax.patch)

    def _centroid_line_width(self) -> float:
        return self._centroid_line_width_value

    # -- data ------------------------------------------------------------------

    def set_spectrum(self, x, y, *, centroid=None, reset_view=False, title=None):
        """Plot the total spectrum on the main and overview axes."""
        x = np.asarray(x, dtype=float).ravel()
        y = np.nan_to_num(np.asarray(y, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        n = min(x.size, y.size)
        x, y = x[:n], y[:n]
        self._spectrum = (x, y)
        if centroid is not None:
            self._centroid = bool(centroid)
        if title is not None:
            self.set_title(title)
        # An external ax.clear() may have removed our artists — reattach them.
        if self.spectrum_line.axes is not self.ax:
            self.ax.clear()
            self._init_artists_base_only()
        self.spectrum_line.set_data(x, y)
        if self._centroid:
            self.spectrum_sticks.set_segments(stick_segments(x, y))
            self.spectrum_sticks.set_visible(True); self.spectrum_line.set_visible(False)
        else:
            self.spectrum_sticks.set_visible(False); self.spectrum_line.set_visible(True)
        if self._overview_enabled:
            self.overview_line.set_data(x, y)
            if self._centroid:
                seg = stick_segments(x, y)
                self.overview_sticks.set_segments(seg)
                self.overview_sticks.set_visible(True); self.overview_line.set_visible(False)
            else:
                self.overview_sticks.set_visible(False); self.overview_line.set_visible(True)
            self.ax_overview.set_xlim(float(x[0]) if x.size else 0.0, float(x[-1]) if x.size else 1.0)
            self.ax_overview.relim(); self.ax_overview.autoscale_view(scalex=False, scaley=True)
        if reset_view or not self._view_initialized:
            self.reset_view()
            self._view_initialized = True
        self._apply_scale()
        self._update_overview_viewport()

    def _init_artists_base_only(self):
        # After ax.clear() only the main-axis artists are gone; overview artists
        # live on a different axes and are untouched.
        self._ensure_main_artists()

    def set_ylabel(self, text):
        self.ax.set_ylabel(text)

    def set_xlabel(self, text):
        self.ax.set_xlabel(text)

    # -- scaling / navigation ----------------------------------------------------

    def _apply_scale(self):
        scale = "log" if self.log_var.get() else "linear"
        self.ax.set_yscale(scale)

    def _log_toggled(self):
        self._apply_scale()
        self.autoscale_y()
        self.canvas.draw_idle()

    def _auto_y_toggled(self):
        if self.auto_y_var.get():
            self.autoscale_y()
        self.canvas.draw_idle()

    def autoscale_y(self):
        """Autoscale the main spectrum over the currently visible m/z range."""
        x, y = self._spectrum
        if x.size == 0:
            return False
        x0, x1 = sorted(self.ax.get_xlim())
        lo = max(0, int(np.searchsorted(x, x0, side="left")))
        hi = min(x.size, int(np.searchsorted(x, x1, side="right")))
        if hi <= lo:
            return False
        part = y[lo:hi]
        chunks = [part[np.isfinite(part)]]
        for extra in self.extra_autoscale_arrays:
            extra = np.asarray(extra, dtype=float).ravel()
            if extra.size >= hi:
                extra_part = extra[lo:hi]
                if np.any(np.isfinite(extra_part)):
                    chunks.append(extra_part[np.isfinite(extra_part)])
        finite = np.concatenate(chunks)
        if not finite.size:
            return False
        headroom = self._label_headroom
        if self.log_var.get():
            positive = finite[finite > 0]
            if not positive.size:
                return False
            ymin = max(float(np.min(positive)) * 0.8, np.finfo(float).tiny)
            max_positive = float(np.max(positive))
            log_lo = math.log10(ymin)
            log_peak = math.log10(max_positive)
            span_log = max(log_peak - log_lo, 1e-9)
            ymax = 10.0 ** (log_lo + span_log / max(1e-3, 1.0 - headroom))
            if ymax <= ymin:
                ymax = ymin * 10.0
        else:
            ymin_data = float(np.min(finite))
            ymax_data = float(np.max(finite))
            baseline = min(0.0, ymin_data)
            span = max(ymax_data - baseline, abs(ymax_data) * 1e-12, 1e-30)
            ymin = baseline - span * 0.06 if baseline < 0 else 0.0
            ymax = baseline + span / max(1e-3, 1.0 - headroom)
            if ymax <= ymin:
                ymax = ymin + 1.0
        self.ax.set_ylim(ymin, ymax)
        return True

    def reset_view(self):
        """Restore the original full m/z view for both spectrum panels."""
        x, _y = self._spectrum
        if x.size:
            self.ax.set_xlim(float(x[0]), float(x[-1]))
        self.autoscale_y()
        self._update_overview_viewport()
        self.canvas.draw_idle()
        if self.status_var is not None:
            self.status_var.set("Mass-spectrum view reset to the full m/z range.")

    def _navigation_updated(self):
        self._update_overview_viewport()

    def _update_overview_viewport(self):
        if not self._overview_enabled:
            return
        x0, x1 = self.ax.get_xlim()
        self.overview_viewport.set_x(min(x0, x1))
        self.overview_viewport.set_width(abs(x1 - x0))

    def _on_first_draw(self, event):
        self._update_overview_viewport()

    # -- overview viewport dragging (ported from the viewer) ----------------------

    def _move_view_from_overview(self, x):
        x0, x1 = self.ax.get_xlim()
        w = abs(x1 - x0)
        self.ax.set_xlim(x - w / 2, x + w / 2)
        self.navigation.navigation_changed(record=False)

    def _press(self, event):
        if self._overview_enabled and event.inaxes == self.ax_overview and event.button == 1 and event.xdata is not None:
            self._overview_drag = True
            x0, x1 = sorted(self.ax.get_xlim()); px = float(event.x)
            left_px = self.ax_overview.transData.transform((x0, 0))[0]
            right_px = self.ax_overview.transData.transform((x1, 0))[0]
            if abs(px - left_px) <= 10:
                self._overview_drag_mode = "left"
            elif abs(px - right_px) <= 10:
                self._overview_drag_mode = "right"
            else:
                self._overview_drag_mode = "move"
                self._move_view_from_overview(float(event.xdata))
            return
        if self.navigation.press(event):
            return
        if event.inaxes is self.ax and event.button == 1 and event.xdata is not None and self.on_click is not None:
            self.on_click(event)

    def _motion(self, event):
        if self._overview_drag and self._overview_enabled and event.inaxes == self.ax_overview and event.xdata is not None:
            x = float(event.xdata); x0, x1 = sorted(self.ax.get_xlim())
            if self._overview_drag_mode == "left" and x < x1:
                self.ax.set_xlim(x, x1)
            elif self._overview_drag_mode == "right" and x > x0:
                self.ax.set_xlim(x0, x)
            else:
                self._move_view_from_overview(x)
            self.navigation.navigation_changed(record=False)
            return
        if self.navigation.motion(event):
            return
        self._hover(event)

    def _release(self, event):
        if self.navigation.release(event):
            return
        if self._overview_drag:
            self._overview_drag = False; self._overview_drag_mode = None
            self.navigation.navigation_changed()

    def _hover(self, event):
        x, y = self._spectrum
        if (x.size == 0 or event.inaxes is not self.ax or event.xdata is None):
            self.hover_peak_marker.set_visible(False); self.hover_annotation.set_visible(False)
            return
        idx = int(np.argmin(np.abs(x - float(event.xdata))))
        px = float(x[idx]); py = float(y[idx])
        if self.on_hover is not None:
            self.on_hover(px, py, event)
            self.canvas.draw_idle()
            return
        self.hover_peak_marker.set_data([px], [py]); self.hover_peak_marker.set_visible(True)
        self.hover_annotation.xy = (px, py)
        self.hover_annotation.set_text(f"m/z {px:.5f}\n{py:.6g}"); self.hover_annotation.set_visible(True)
        if self.status_var is not None:
            self.status_var.set(f"m/z {px:.5f} | spectrum intensity {py:.6g}")
        self.canvas.draw_idle()
