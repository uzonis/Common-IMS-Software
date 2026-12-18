from __future__ import annotations
"""Interactive TIC-image grid tile selector for detector tuning."""
from typing import Callable, Optional
import numpy as np
import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from ..roi import generate_grid_regions


class TICGridSelectorWindow:
    def __init__(self, parent, tic_image, grid_size_pixels: int, source_label: str,
                 layer_one_based: int, on_select: Callable[[int, dict], None]):
        self.window = tk.Toplevel(parent)
        self.window.title("Select detector-tuning grid region")
        self.window.geometry("900x760")
        self.tic = np.asarray(tic_image, dtype=np.float64)
        if self.tic.ndim != 2:
            raise ValueError("TIC image must be a 2-D array.")
        self.regions = generate_grid_regions(self.tic.shape[1], self.tic.shape[0], int(grid_size_pixels))
        self.on_select = on_select
        self.selected_index: Optional[int] = None

        outer = ttk.Frame(self.window, padding=8)
        outer.pack(fill="both", expand=True)
        ttk.Label(
            outer,
            text=(f"{source_label} — layer {layer_one_based}. Click a grid tile to choose the region "
                  "whose spectrum will be used for detector tuning."),
            wraplength=850,
        ).pack(anchor="w", pady=(0, 6))
        self.status = tk.StringVar(value=f"{len(self.regions)} grid regions; no region selected.")
        ttk.Label(outer, textvariable=self.status, foreground="gray").pack(anchor="w")

        frame = ttk.Frame(outer)
        frame.pack(fill="both", expand=True, pady=(6, 0))
        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, frame)
        toolbar.update()
        self.toolbar = toolbar
        self._draw()
        self.canvas.mpl_connect("button_press_event", self._click)

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Use selected region", command=self._accept).pack(side="right", padx=4)
        ttk.Button(buttons, text="Cancel", command=self.window.destroy).pack(side="right", padx=4)

    def _draw(self):
        self.ax.clear()
        finite = self.tic[np.isfinite(self.tic)]
        vmax = float(np.percentile(finite, 99.5)) if finite.size else None
        self.ax.imshow(self.tic, origin="upper", interpolation="nearest", vmax=vmax)
        for idx, region in enumerate(self.regions):
            x0, y0, x1, y1 = [int(v) for v in region["bounds"]]
            lw = 2.2 if idx == self.selected_index else 0.7
            alpha = 0.95 if idx == self.selected_index else 0.55
            self.ax.plot([x0-.5, x1-.5, x1-.5, x0-.5, x0-.5],
                         [y0-.5, y0-.5, y1-.5, y1-.5, y0-.5],
                         linewidth=lw, alpha=alpha)
        self.ax.set_title("TIC image with peak-picking grid")
        self.ax.set_xlabel("X pixel")
        self.ax.set_ylabel("Y pixel")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _click(self, event):
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None or getattr(self.toolbar, "mode", ""):
            return
        x, y = int(np.floor(event.xdata + 0.5)), int(np.floor(event.ydata + 0.5))
        for idx, region in enumerate(self.regions):
            x0, y0, x1, y1 = [int(v) for v in region["bounds"]]
            if x0 <= x < x1 and y0 <= y < y1:
                self.selected_index = idx
                self.status.set(f"Selected {region.get('name', f'region {idx+1}')} (region {idx+1}/{len(self.regions)}).")
                self._draw()
                return

    def _accept(self):
        if self.selected_index is None:
            self.status.set("Click a grid tile first.")
            return
        idx = int(self.selected_index)
        region = dict(self.regions[idx])
        self.window.destroy()
        self.on_select(idx, region)
